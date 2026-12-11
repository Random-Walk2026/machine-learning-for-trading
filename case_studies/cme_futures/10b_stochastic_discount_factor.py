# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="cme-futures-stochastic-discount-factor-features"></a>
#
# # CME 期货：随机贴现因子特征
#
# 随机贴现因子模型在每一折内从期货品种面板中学习潜在因子，并将其映射到各个已声明期限的远期收益率。训练样本决定所学的表示，验证样本只应用这一变换，无需重新拟合。拟合好的模型、折标识、预测分片和符合条件的验证样本键会一并保存。
#
# 本笔记本运行已声明的随机贴现因子（SDF）配置，并发布相应的目录记录。IC 仍仅用于诊断。配置由 `13_backtest` 中的等权重验证集回测选出。
#
# 阅读下文时要记住一点：这是本案例中理论依据最充分的模型，但它并不因此享有特殊待遇。它的候选记录与线性模型的候选记录经过相同的筛选流程，按同一统计量评选，也可能输给一个完全没有资产定价理论依据的梯度提升配置。即使能更好地解释一个模型为何应该有效，也不能证明它确实有效。
#
# 前置笔记本：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="what-a-stochastic-discount-factor-is"></a>
#
# ## 什么是随机贴现因子
#
# 资产定价有一个值得直截了当说明的核心结论，因为本笔记本的全部工作都以它为出发点。如果价格不允许套利，就存在一个对所有资产都适用的随机变量，记为 `m`。对任意资产，`m` 与该资产收益率的乘积的期望都等于同一个常数。股票、债券、玉米期货等所有资产都可以用这一个变量定价。这个变量就是**随机贴现因子**。
#
# 它的用处在于，把“哪些资产收益更高，为什么”转化为一个只涉及一个量的问题。当资产收益率与 `m` 的协方差为负时，该资产就会获得溢价。也就是说，在 `m` 表明支付格外昂贵的那些状态下，该资产的支付偏低，而投资者恰恰最希望在这些状态下得到保障。按这种观点，风险溢价补偿的并非收益率的方差，而是资产在投资者最需要回报时未能提供回报。
#
# `m` 无法直接观测，但它是一个定义明确的估计对象。用神经网络估计它，无需预先假定其函数形式。这一点很重要，因为长期以来，预设函数形式的经典模型（例如采用市场因子，或线性引入少数几个特征的模型）屡屡被实证数据否定。
#
# <a id="how-this-differs-from-10a-on-two-axes-rather-than-one"></a>
#
# ## 与 `10a` 的差异体现在两个维度
#
# 本阶段的索引指出，两种配置的目标不同。这一点没错，但区别还不止于此：它们使用的数据也不同。这个区别值得说清楚，因为它决定了各自能够发现什么。
#
# **PCA 只使用收益率。** `run_pca_fold` 虽然接收特征面板，但在拟合前就用 `del` 将其丢弃。实际拟合时，PCA 得到的只有各品种的收益率矩阵。
#
# **SDF 同时使用收益率和特征。** `run_sdf_fold` 将 `chars_train` 传给 `_cross_section_batch(chars_train, returns=returns_train)`，所构造的工具变量数量由特征面板的列数决定。因此，持有收益、动量和波动率在这里都是输入，而 `10a` 并不使用这些输入。
#
# 这两方面的差异会叠加。PCA 仅凭收益率寻找最能解释收益率变动的方向。SDF 则按资产的可观测特征赋予权重，寻找最能解释资产间收益率差异的组合。因此，它可以表达“持有收益高、波动率低的品种在这个因子上有载荷”这样的关系。PCA 从结构上就无法做到这一点，因为它从未接触过持有收益数据。
#
# 这正是比较两者有实质意义的原因。如果 SDF 胜出，就有证据表明，除了收益率协方差已经反映的信息，特征还包含额外的定价信息。如果 PCA 胜出，则有证据表明这些特征没有提供额外的定价信息，增加的自由度反而带来了过拟合。

# %%
# 中文说明
# 拟合已声明的 CME 期货随机贴现因子模型集合。
"""Fit the declared CME futures stochastic discount-factor population."""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    model_request_catalog,
    open_study,
    product_universe_table,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_catalog,
    run_resolved_model_requests,
)
from case_studies.research import SUPERSEDES_LIVE, population_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 本次运行要替换的模型集合。`"live"` 指运行开始时生效的那一代；即使有运行发布了新一代，这一指代也不会过时。如果尚无同名集合，例如刚检出代码时，就不指定替换对象，由本次运行写入第一代。
SUPERSEDES_POPULATION: str | None = SUPERSEDES_LIVE

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 已声明的请求
#
# 两个收益率期限都使用指定名称的随机贴现因子配置。拟合前，解析后的计划会列出符合条件的样本行、各折、特征数、检查点安排和标识。
#
# **本模型在 `cuda` 上运行并发布结果，设备由 `setup.yaml` 声明，不通过自动检测确定。** 在用于计算哈希的内容中，`runtime` 和 `numerical_runtime` 都包含设备信息。因此，如果交由 `preferred_latent_device()` 选择设备，GPU 主机和 CPU 主机会解析出不同的训练标识，却都以同一模型集合的名称发布结果。`10a_pca` 将同一项设备声明覆盖为 `cpu`，因为 PCA 没有可供记录的 GPU 实现。
#
# **即使拟合未收敛，这里的流程也不会报错。** 共享运行器只对 IPCA 强制要求收敛，而本案例没有声明 IPCA。对于随机贴现因子，运行器把训练历史和训练结束时的夏普比率作为每折的附加信息保存，但两者都不检查。这是共享代码中的缺口，不在本笔记本中。因此，下文只能确认每个已声明的检查点都已生成并登记，不能断言生成检查点时目标函数已经稳定。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog(
    "latent_factors",
    labels=ALL_LABELS,
    config_names=("sdf",),
)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
)
universe = product_universe_table()
universe

# %%
resolved_model_plan(resolved)

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行与验证
#
# 共享的潜在因子运行器在各自的训练折内拟合每一种表示，保存拟合状态，并要求验证样本键齐全后才发布结果。
#
# <a id="why-checkpoints-are-part-of-what-gets-selected"></a>
#
# ### 为什么检查点也要参与筛选
#
# 神经网络的一次拟合会产生整条训练轨迹，而非单一模型。随着训练推进，网络会经历一系列状态。决定保留哪个状态，与选择网络架构同样重要。`checkpoint_epochs` 声明此配置要发布哪些训练轮次的检查点，每个检查点因此各占一条候选记录。与其他配置一样，`13_backtest` 根据验证集回测的夏普比率从中进行选择。
#
# 如实的做法是把这些检查点全部发布，而不自行挑选一个。如果先根据验证表现选出最佳轮次，再报告该模型的验证表现，那么报告的数值就已经包含了筛选的影响，手工挑选也改变不了这一点。预先声明检查点，能让这一选择与其他选择经过相同的筛选流程，并计入同一个试验总数。下游计算折减夏普比率时，会以这个试验总数为除数。
#
# 这正是它与 `10a` 的具体区别。后者的每一折只有一个拟合状态，无需保存检查点：它有闭式解，因此没有可从中选取某个状态的训练轨迹。
#
# <a id="what-the-fold-discipline-protects"></a>
#
# ### 按折拟合能防范什么
#
# 训练样本决定所学的表示，验证样本只应用这一变换，无需重新拟合。对于同时使用特征和收益率的模型，这一约束要防范两个渠道的信息泄漏：验证集收益率不能影响因子的拟合，验证集特征也不能影响工具变量的权重。无论哪一种泄漏，得到的预测看起来都会很正常，回测也能照常运行。
#
# <a id="why-the-complete-key-set-is-required"></a>
#
# ### 为什么验证样本键必须齐全
#
# 这与 `10a` 要求键齐全的理由相同，根源也同样在于模型的截面结构。缺少一个品种，不只是少了一条预测，还会改变估计出的因子，进而改变该折发布的每一条预测。如果键不齐全，运行器就会拒绝发布，而不会发布残缺的结果。
#
# <a id="where-the-freedom-cuts-against-it"></a>
#
# ### 更大的自由度何时反而不利
#
# SDF 的模型容量远大于协方差矩阵的特征向量所能提供的容量，而这个面板只有三十个品种。在这种规模的面板上，这样的模型既可能拟合真实结构，也同样可能拟合噪声，单凭训练损失无法区分二者。正因如此，`10a` 是一个值得超越的基准，与它比较并非走过场。也正因如此，即使 SDF 以微弱优势胜出，这一结果提供的证据也比领先幅度所暗示的更弱。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name="cme_futures-sdf-validation-v1",
        resolved_requests=resolved,
        supersedes=population_supersedes(
            study, name="cme_futures-sdf-validation-v1", declared=SUPERSEDES_POPULATION
        ),
    )
else:
    if WORKSPACE is None or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, resolved)
    population = None

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "training_hash",
    "prediction_hash",
).sort("label", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("stochastic discount-factor execution returned a partial prediction")
catalog
