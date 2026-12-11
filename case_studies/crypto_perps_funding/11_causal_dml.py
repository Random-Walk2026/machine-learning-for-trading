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
# <a id="a-different-question-from-the-one-every-other-model-here-asks"></a>
#
# # 这里要问的问题与其他模型都不同
#
# 从 [`06_linear`](06_linear.ipynb) 到 [`10_dl_tcn`](10_dl_tcn.ipynb)，每个笔记本都以不同方式提出同一个问题：**根据目前能看到的信息，对未来 8 小时收益率的最佳预测是什么？** 只要模型能答好这个问题，它就有用，无论其中的特征是否起任何因果作用。特征共线、使用代理变量、关联出于巧合，都可以接受，只要这种关联在样本外依然成立。
#
# 本笔记本问的是另一个问题：**如果溢价的 z 分数更高，而其他已指明的驱动因素保持不变，随后的收益率会有所不同吗？** 这个问题涉及干预，预测再准确也无法回答。两个问题同属一个案例研究，报告时却不能把各自的结果当作同一项发现。正因如此，因果结果以独立标识登记，始终不进入 [`13_backtest`](13_backtest.ipynb) 的候选集合。
#
# <a id="the-estimand-stated-before-anything-is-fitted"></a>
#
# ## 在拟合之前明确因果估计的目标
#
# - **处理变量：** `premium_zscore_14d`，表示溢价在自身近期取值范围内的相对位置。这是连续变量，因此估计的是斜率，即处理变量每增加一个单位，预期收益率变化多少，而非二元处理下两组之间的差异。
# - **结果变量：** `fwd_ret_8h`，即决策时点之后一个结算区间内的收益率。
# - **混杂变量：** `price_vol_14d`、`funding_rate`、`premium_dev_mean_14d`。这里假定这些变量同时影响处理变量和结果变量，因果识别的全部依据就是对它们进行调整。
#
# 这份清单很短，也正因此如实体现了这项分析的局限。**双重机器学习能消除由已指明变量造成的混杂。** 对于未指明的混杂变量，它无能为力，也无法排除因果关系方向相反的可能。列出三个混杂变量，就等于主张相关的混杂变量就是这三个。估计是否可信，取决于这一主张能否成立。
#
# <a id="what-double-machine-learning-actually-does"></a>
#
# ## 双重机器学习具体做什么
#
# 最直接的做法是以处理变量和混杂变量为自变量，对结果变量做回归。只要混杂变量以非线性方式影响结果，处理变量的系数就会有偏，因为线性项未能吸收的影响会被归到处理变量上。DML 将问题拆成两个预测任务，以避免这种偏差：
#
# 1. 仅用混杂变量预测**结果变量**，取其残差。
# 2. 仅用混杂变量预测**处理变量**，取其残差。
# 3. 以结果变量的残差为因变量，对处理变量的残差做回归。此时考察的就是混杂变量无法解释的那部分处理变量与它们无法解释的那部分结果变量之间的关系。
#
# 这两个辅助预测任务都可以使用灵活的学习器，因为具有因果解释的是残差对残差的回归。**交叉拟合**保证了这一步的可信度：每条观测的残差都由未见过该观测的模型算出，因此辅助模型无法因过拟合而制造出残差相关性。这里按时间顺序划分各折，并设置隔离期，因此辅助模型也绝不会用预测时点之后的数据进行拟合。
#
# <a id="why-the-placebo-is-the-part-to-read-carefully"></a>
#
# ## 为什么要仔细看安慰剂检验
#
# 用金融数据做因果估计，无论是否真有效应，都会得到一个数值，因此证伪检验比点估计更重要。安慰剂检验将处理变量的取值置换后重新估计，此时估计值应趋近于零。决定这项检验能否真正发挥作用的是下表讨论的**块大小**：逐根置换 K 线，恰好会破坏使原始效应难以准确估计的序列依赖性。如果安慰剂检验消除了难点，估计结果自然就能轻松过关。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 准确说明要估计的因果量，明确处理变量、结果变量、混杂变量和时间跨度，让他人能够据此提出异议。
# - 解释交叉拟合能防范什么问题，以及在金融标签的时间区间重叠时，为什么适合按时间顺序划分各折并设置隔离期。
# - 说明分块置换安慰剂检验为何需要足够长的块来保留序列依赖性，以及这里的块大小是如何推导出来的，而非任意选定的。
# - 分别报告因果估计和预测结果，并用一句话说明为什么将两者合并会歪曲各自的含义。
#
# **书中对应章节：** 第 15 章，交易研究中的因果推断。
#
# **前置笔记本：** [`03_financial_features`](03_financial_features.ipynb)、[`02_labels`](02_labels.ipynb) 和 [`05_evaluation`](05_evaluation.ipynb) 分别提供特征、收益率标签和前向滚动验证的各折。每一折都已从训练集中剔除标签时间区间与验证期重叠的样本。
#
# **写入内容：** 在 `run_log/registry.db` 中以独立标识登记一项因果结果。[`12_model_analysis`](12_model_analysis.ipynb) 读取这项结果，将它与预测结果**并列报告**，不把它归入预测结果。

# %%
import os

import polars as pl

from case_studies.crypto_perps_funding.research_workflow import open_study
from case_studies.research import causal_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABEL = "fwd_ret_8h"
CONFIG_NAME = "dml"
PREVIEW_REDUCTIONS = {}
OVERRIDES = {}
# 本次运行要停用的因果标识。读者克隆的仓库中没有需要停用的标识，因为仓库不附带 `run_log/`，首次运行时注册表为空。如果注册表中没有该标识，`causal_supersedes` 就不会声明替代关系，因此代码中提交的同一个值适用于这两种情况。如果注册表中*确实*已有记录，却没有指定的前任标识，那么直到登记写入时，这项声明才会被拒绝，而此时 DML 拟合和每一次安慰剂重新拟合的开销都已经付出。
#
# 因果标识中代表源码的部分是 `CAUSAL_RUNNER_VERSION`，即 `case_studies/utils/causal.py` 中声明的一个整数。没有任何步骤对该文件计算哈希。因此，除非手动调高这个常量，否则修改估计器不会改变任何标识。如果修改会改变已登记的数值，却没有调高常量，下次运行就会命中缓存，在新代码下返回旧数值。调高常量后，`CausalResult.one` 仍要求每个标签恰好解析为一个规范标识，因此，如果重新运行时没有指明替代哪个标识，就会留下两个有效标识，下一个笔记本将报错 "resolved to 2 identities"。
# 本次运行停用旧标识的原因是，分块置换证伪检验现在比较的是 HAC t 统计量，而非原始效应值，因此 CAUSAL_RUNNER_VERSION 已变更，所有因果标识也随之改变。这里指明的记录所存的 p 值是根据缩小后的安慰剂效应计算的。本次运行替代这些记录，而非修正它们，因为变化的是统计量，并非算术计算。这些标识取自 2026-09-10 各注册表中每个标签当时的规范标识。
SUPERSEDES_CAUSAL: str = "025f6c2f4e3b"

# %% [markdown]
# <a id="1-resolve-the-estimand-and-the-refutation-contract"></a>
#
# ## 1. 解析目标估计量与证伪检验约定
#
# 下面不做任何拟合。请求会解析为一份规格说明和一个标识，表中列出决定估计值含义的各个字段：干预什么、测量什么、测量的时间跨度有多长、辅助模型如何划分各折，以及如何构造安慰剂检验。只有在拟合前查看这些字段，才能以较低的代价对目标估计量提出异议。
#
# `eligible_rows` 表示纳入分析的观测数，只计入处理变量、结果变量以及每个混杂变量都不缺失的行。说明估计基于多少观测时，应引用这个数值，而非面板总行数。

# %% tags=["results"]
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
request = study.causal(
    method="dml",
    label=LABEL,
    config_name=CONFIG_NAME,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    overrides=OVERRIDES,
    supersedes=causal_supersedes(
        study, SUPERSEDES_CAUSAL, LABEL, labels=[LABEL], execution_tier=EXECUTION_TIER
    ),
)
resolved = request.resolve()
computation = resolved.spec["computation"]
pl.DataFrame(
    {
        "causal_hash": [resolved.identity],
        "outcome": [computation["estimand"]["outcome"]],
        "treatment": [computation["estimand"]["treatment"]],
        "outcome_horizon": [computation["estimand"]["outcome_horizon"]],
        "n_folds": [computation["cv"]["n_folds"]],
        "embargo_periods": [computation["cv"]["embargo_periods"]],
        "block_size": [computation["refutation"]["block_size"]],
        "block_size_basis": [computation["refutation"]["block_size_basis"]],
        "gap_policy": [computation["refutation"]["temporal_gap_policy"]],
        "eligible_rows": [computation["analysis_population"]["n_rows"]],
    }
)

# %% [markdown]
# `block_size` 决定了证伪检验能否成立，因此直接列在表中，而非藏在规格说明里。安慰剂检验在每个交易品种内将连续的观测分块，再打乱各块的顺序。如果每块只有一根 K 线，就相当于按独立同分布假设随机打乱观测，这会破坏安慰剂检验本应保留的序列依赖性，使检验极易通过。这种依赖性有两个来源，块长度取两者中较长的时间跨度：重叠标签覆盖结果变量的时间跨度，而处理变量覆盖其自身的构造窗口。这里的结果只覆盖一根 8 小时 K 线，而 `premium_zscore_14d` 是用 42 根 K 线计算的滚动统计量，因此块大小由处理变量的窗口决定，`block_size_basis` 记录了这一依据。

# %% [markdown]
# <a id="2-execute-and-register-the-result-separately"></a>
#
# ## 2. 执行计算并单独登记结果
#
# 拟合时，先在按时间顺序划分的各折上运行辅助模型，通过残差对残差的回归得到估计值，再为安慰剂检验重新拟合。大部分计算开销都在最后一步，因为每抽取一个安慰剂样本，都要将整个流程重复一次。
#
# 如果结果的*计算定义*与请求解析出的定义不一致，下面的检查就会拒绝该结果。这并非防御性编程：计算定义包含目标估计量、各折的时间划分和证伪检验约定。结果若采用另一套定义，它所描述的就是一套已不再适用的约定。下游笔记本随后会将这个标签解析为两个有效标识，并停止运行。
#
# 检查比较的是 `spec["computation"]`，而非整份规格说明，因为规格说明还包含 `provenance`，即执行拟合时的 git 提交、平台和软件包版本。这些信息记录的是当次运行的具体环境，本来就允许与后来从缓存中读回该记录时的运行环境不同。比较整份规格说明，相当于断言此后没有过任何新提交。这并非估计量的属性，而且会导致笔记本每次从不同的提交重新运行时都抛出异常，与检查的目的正好相反。第二次运行本笔记本时不会做任何拟合，应如实报告这一点，而非抛出异常。
#
# 比较 `result.hash` 与 `resolved.identity` 也达不到目的：两者都是对同一份解析后的规格说明应用 `training_hash_from_spec` 得到的结果，因此这项比较不可能失败，也就什么都验证不了。`etfs/12_causal_dml` 使用相同的检查，理由也相同。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError("causal execution is incomplete")
if result.spec["computation"] != resolved.spec["computation"]:
    raise RuntimeError("the registered causal computation differs from the resolved one")
pl.DataFrame(
    {
        "causal_hash": [result.hash],
        "n_obs": [result.metrics["n_obs"]],
        "complete": [result.complete],
        "execution_tier": [result.execution_tier],
    }
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **这不是交易信号，报告时也绝不能把它当作交易信号。** 这项估计回答的是干预溢价 z 分数后会发生什么。[`13_backtest`](13_backtest.ipynb) 中的回测回答的是策略原本能获得多少收益。把这里的数值引作支持策略的证据，是混淆了两类问题。单独登记正是为了让人只有刻意为之才会犯下这个错误。
# - **调整仅涵盖三个已指明的混杂变量。** DML 消除的是所提供变量造成的偏差。遗漏的共同原因、收益率反过来影响溢价的因果关系，以及混杂变量的测量误差，都不受这一调整的影响，本笔记本中的任何诊断也都无法揭示它们。识别假设需要论证，并非模型的输出。
# - **证伪检验是支撑结论的关键。** 无论是否真有效应可估计，都会得到一个点估计值。要区分这两种情况，既要看安慰剂估计值是否趋近于零，也要看安慰剂检验本身是否足够严格，而检验的严格程度取决于块大小。
# - **标识包含估计器源码的哈希值。** 对 `case_studies/utils/causal.py` 的任何修改都会产生不同的因果标识，无论是否改变了任何数值。这是有意为之：因果主张针对的是一套估计程序。程序一旦改变，就应视为一项新的主张，直到有人证明估计值没有变化。
# - **预览运行不产生规范结果。** 预览运行采用缩减后的样本量和折数，这两项都记录在其标识中，且该运行不能纳入规范结果集合，因此低成本的预览结果绝不会被误认为已发表的估计值。
