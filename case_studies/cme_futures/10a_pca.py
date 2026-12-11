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
# <a id="cme-futures-principal-component-factors"></a>
#
# # CME 期货：主成分因子
#
# PCA 在训练集的**收益率**面板上拟合，得到每一折各自的主成分。拟合只使用训练行，随后复用保存的拟合状态，对同一折的验证行进行变换。两个收益率预测期均显式声明。
#
# 本笔记本发布预测结果及拟合状态的溯源记录。`13_backtest` 采用统一的选择规则，依据验证集夏普比率进行选择。
#
# 前置步骤：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="what-is-factored-and-what-is-not"></a>
#
# ## 对哪些数据做因子分解，哪些不做
#
# 特征面板传入本阶段后会被有意丢弃：
# `case_studies/utils/latent_factors/pca.py::run_pca_fold` 接收 `chars_train` 和 `chars_val`，并在拟合前用 `del` 将二者删除。PCA 的输入只有各品种的收益率矩阵，每列对应一份合约。模块文档字符串写的就是“收益率面板 PCA 基线”，而本笔记本的标题说明在审阅前说的恰好相反。
#
# 这一点正是本阶段与此前各阶段的根本区别，却很容易被读者忽略。这里**不是**对经过特征工程构造的特征做降维，也没有把持有收益、动量和波动率压缩成更少的列。这里对收益率建立因子模型，要回答的是另一个问题：如果只知道这三十个品种过去如何联动，哪些方向能以少数几个就解释其中的大部分变动？
#
# 如果把它理解为“对特征面板做 PCA”，读者就会期待得到能用持有收益或动量解释的主成分，而这种解释从来就不是该方法的产物。
#
# <a id="what-the-components-are-and-what-they-are-not"></a>
#
# ## 主成分代表什么，不代表什么
#
# 期货收益率面板的第一主成分通常接近于“所有品种同向变动”，即水平因子。接下来的几个主成分通常能区分不同板块，因为能源合约之间的联动强于它们与金属合约之间的联动。这些都不是预先设定的：PCA 不接收板块标签或经济结构信息，只寻找方差最大的方向，无论这些方向最终代表什么。
#
# 这也是为什么真正可调的只有因子个数。面板和因子个数一经确定，其余一切也就随之确定：无须选择损失函数，没有优化器或停止规则，也没有能改变结果的随机种子。这在本案例研究中并不常见。该方法的稳健性源于此，其能力上限也由此决定。
#
# 主成分是**收益率空间中没有名称的方向**，按各自解释的方差从大到小排列。这个顺序反映的是面板沿各方向变动的幅度，而非各方向对预测的用处。即使某个主成分完全不带来回报，只要它解释的方差占比最大，就仍会排在首位。
#
# 这里发布的预测先将收益率投影到这些主成分上，再用因子收益率的扩展窗口均值预测其未来收益率。因此，对某个品种的预测取决于整个面板过去沿少数几个方向如何变动，与该品种自身的持有收益无关。正因如此，`13_backtest` 可以将这一不同类型的候选模型与基于特征的模型族进行比较。
#
# <a id="why-the-fit-is-per-fold-and-what-is-reused"></a>
#
# ## 为什么逐折拟合，以及复用的是什么
#
# 每一折都用训练行估计主成分，保存拟合状态，再将主成分原样应用于同一折的验证行，无须重新拟合。如果在验证行上重新拟合，用来评分的收益率就会反过来影响主成分，而这个问题从结果中看不出来：预测看似正常，回测照常运行，报告的策略却利用了对这些合约未来如何联动的预知。任何输出数据表都无法揭示这个问题，因此必须在流程设计上加以防范，不能依靠事后检查。
#
# 因子个数预先声明，不逐折选择。如果逐折按验证表现选择，就会选出最适合各窗口已知结果的个数。况且，与较晚的训练窗口相比，较早的窗口能可靠估计的主成分更少。因此，固定因子个数是有意作出并记录在案的折中，并非求得的最优值。

# %%
# 中文说明
# 拟合已声明的 CME 期货 PCA 因子模型集合。
"""Fit the declared CME futures PCA factor population."""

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
# 本次运行要替换的集合。`"live"` 指向运行开始时生效的那一代，不会因某次运行发布结果而过时。如果尚不存在同名集合，例如刚检出代码时，就没有可供替换的集合，本次运行将写入第一代。
SUPERSEDES_POPULATION: str | None = SUPERSEDES_LIVE

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 已声明的请求
#
# 两个收益率预测期均使用指定名称的 PCA 配置。拟合开始前，解析后的计划会列出符合条件的数据行、交叉验证折、特征数量、检查点安排和运行标识。
#
# **在拟合前确定运行标识，才能在事后核查这次运行。** 该标识通过对完整规范求哈希得到，涵盖配置、各折的窗口划分、输入产物的摘要以及代码声明的行为版本。计算依据是声明，而非运行结果。如果注册表中已有该标识对应的记录，就直接返回，无须重新拟合，因此按同一规范运行两次不可能记录两个不同的结果。在任何拟合开始前就能看到标识，读者也就能区分一次重跑究竟完全复用了已有结果，还是悄然进行了新的拟合。
#
# 计划中的检查点安排值得与另一种模型对照着看，而不宜仅仅视作一项设置。`10b` 发布多个检查点，因为神经网络在拟合过程中会经历一系列状态，保留哪个状态确实是模型选择的一部分。PCA 没有这样的状态序列：它有闭式解，因此每折只有一个拟合状态，无须设置检查点。
#
# **两个预测期都是显式声明的，并非推导而来。** 潜在因子阶段没有需要随标签调整的参数：主成分来自收益率面板，无论预测期多长，使用的都是同一面板，因此两个请求唯一的区别在于因子预测映射到哪个目标收益率。分别声明可以让每个预测期的预测各自形成具有独立标识的集合。如果把同一次拟合挂在两个标签下复用，下游统计的配置数就会出错。
#
# **PCA 在 CPU 上运行并发布结果，所用设备由本笔记本显式指定，而非继承。** `setup.yaml` 为潜在因子模型族声明的设备是 `cuda`，因为 [`10b`](10b_stochastic_discount_factor.ipynb) 中的随机贴现因子采用神经网络模型。这里的 PCA 则不同：`PCAModel` 使用 numpy 和 scipy 进行线性代数运算，其 `fit` 不接受设备参数。如果一次运行记录为 `cuda`，就等于指明了一种计算从未使用的硬件。设备属于参与哈希计算的规范内容，同时计入 `runtime` 和 `numerical_runtime`，因此笔记本指定设备，实际是在选定运行标识，而非仅仅为它加注说明。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog(
    "latent_factors",
    labels=ALL_LABELS,
    config_names=("pca",),
)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": "cpu"},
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
# 共用的潜在因子运行程序在每折的训练集上拟合 PCA，持久化保存变换器，并要求验证集的键全部齐备后才发布结果。
#
# 与按品种单独建模相比，键集合完整对因子模型更为重要。按品种建模时，如果模型在某份合约上失败，只有这份合约缺少预测，缺口仅限于局部。因子模型对每个品种的输出都取决于拟合时使用的整个面板，因此缺少一列并不只是少了一项预测：主成分本身会发生变化，这一折发布的每项预测也都会随之改变。
#
# <a id="why-this-is-the-baseline-the-other-configuration-has-to-beat"></a>
#
# ### 为什么另一种配置必须胜过这条基线
#
# PCA 要估计的量很少，只有协方差矩阵及其主特征向量，而且有闭式解，除因子个数外无须调参。正因如此简约，这里才选用它。`10b` 中基于神经网络的随机贴现因子要灵活得多，而在这种规模的面板上，这种灵活性用来拟合噪声的可能性与拟合真实结构的可能性一样大。正因为比较的一方足够简单，这项比较才有意义。如果复杂方法胜不过协方差矩阵的特征向量，这本身就是研究结果。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name="cme_futures-pca-validation-v1",
        resolved_requests=resolved,
        supersedes=population_supersedes(
            study, name="cme_futures-pca-validation-v1", declared=SUPERSEDES_POPULATION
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
    raise RuntimeError("PCA execution returned a partial prediction")
catalog
