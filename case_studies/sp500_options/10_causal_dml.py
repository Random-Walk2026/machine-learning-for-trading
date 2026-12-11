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
# <a id="sp-500-options-causal-dml-execution"></a>
#
# # 标普 500 期权：执行因果双重机器学习（DML）
#
# 本笔记本估计以方差风险溢价为处理变量时，对持有到期收益的影响。请求经由共享因果分析接口声明，执行前展示解析出的估计目标、时间安排、混杂因素、辅助模型、协方差设计及反驳检验方案。
#
# 因果估计由 `11_model_analysis` 解读。这里仅验证计算并发布产物。
#
# 前置笔记本：`03_financial_features`、`04_model_based_features`、`05_evaluation`。

# %%
# 中文说明
# 执行标普 500 期权案例预先声明的因果 DML 请求。
"""Execute the declared S&P 500 options causal DML request."""

import polars as pl

from case_studies.research import causal_supersedes
from case_studies.sp500_options.research_workflow import open_study

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
# 本次运行取代旧版本：分块置换反驳检验现在比较 HAC t 统计量，而非未经标准化的效应。CAUSAL_RUNNER_VERSION 因此变化，所有因果运行标识随之改变。这里列出的旧记录，其 p 值基于分布被压窄的安慰剂效应；本次以新记录取代它们，因为变的是统计量，并非原有算术要纠错。各标识于 2026-09-10 根据各登记库当时每个标签的正式标识读取。
SUPERSEDES_CAUSAL: str = "d034b82943c5"

# %% [markdown]
# <a id="declared-and-resolved-request"></a>
#
# ## 已声明和解析的请求
#
# 预览必须明确声明对样本、标的、折或安慰剂次数所作的缩减。正式执行使用留出期之前的完整分析总体。
#
# <a id="what-supersedes_causal-retires-here"></a>
#
# ### 此处 `SUPERSEDES_CAUSAL` 取代的内容
#
# `CausalResult.one` 要求每个标签只解析为一个正式标识，所以重新拟合必须明确指名取代哪一个，否则登记库会留下两个标识，解析时会被拒绝。被取代的是 `d034b82943c5`。
#
# 改变的是反驳检验的统计量，两版使用相同的拟合。安慰剂循环原先把每次置换的*效应估计*与实际效应比较。分块置换处理变量后，它与控制变量之间原有的关系被打散，第一阶段无法预测它，残差几乎保留全部方差。该残差方差正是第二阶段效应估计的整个分母，因此每个安慰剂效应都除以比实际效应更大的分母，安慰剂分布会比它所代表的零假设分布更窄。偏差只向一个方向，容易使反驳检验看似通过。现在改用 HAC t 统计量比较，它包含相同的分母，能抵消分母膨胀的影响。
#
# 旧标识基于同样的 166,105 个观测拟合，同样报告效应 0.4098、HAC 标准误 0.3509，故不论选哪种反驳统计量，常规估计的 p = 0.243。旧版反驳 p 值却为 0.0099，即 100 次抽样能报告的最小值；该效应自身的 t 统计量才 1.17。结果卡在下界正是问题的迹象。本笔记本登记结果并交付，新记录在 `11_model_analysis` 中读取和解释。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
request_table = pl.DataFrame(
    {
        "method": ["dml"],
        "label": ["ret_to_expiry"],
        "config_name": ["dml"],
        "execution_tier": [EXECUTION_TIER],
    }
)
request_table

# %%
request = study.causal(
    **request_table.row(0, named=True),
    preview_reductions=PREVIEW_REDUCTIONS,
    supersedes=causal_supersedes(
        study,
        SUPERSEDES_CAUSAL,
        "ret_to_expiry",
        labels=["ret_to_expiry"],
        execution_tier=EXECUTION_TIER,
    ),
)
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]
causal_plan = pl.DataFrame(
    {
        "treatment": [estimand["treatment"]],
        "outcome": [estimand["outcome"]],
        "confounders": [", ".join(estimand["confounders"])],
        "treatment_observed_at": [estimand["treatment_observed_at"]],
        "outcome_horizon": [estimand["outcome_horizon"]],
        "folds": [computation["cv"]["n_folds"]],
        "embargo_periods": [computation["cv"]["embargo_periods"]],
        "nuisance_model": [computation["model"]["class"]],
        "covariance": ["HAC with the outcome horizon"],
        "placebo_method": [computation["refutation"]["method"]],
        "placebo_block": [computation["refutation"]["block_size"]],
        "placebo_block_basis": [computation["refutation"]["block_size_basis"]],
        "analysis_rows": [computation["analysis_population"]["n_rows"]],
        "training_hash": [resolved.identity],
    }
)
causal_plan

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行与核验
#
# 如果混杂因素缺失、时间折无效、辅助模型拟合不完整，或 HAC 标准误不是有限数，共享 DML 执行器就会报错。缓存结果也必须与完整解析后的标识一致，方可复用。

# %%
if EXECUTION_TIER == "preview" and (not WORKSPACE or not PREVIEW_REDUCTIONS):
    raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
result = resolved.run()
if not result.complete or result.hash != resolved.identity:
    raise RuntimeError("causal execution did not publish the complete resolved request")

# %% tags=["results"]
artifact = pl.DataFrame(
    {
        "causal_hash": [result.hash],
        "label": [resolved.spec["label"]],
        "execution_tier": [result.execution_tier],
        "complete": [result.complete],
    }
)
artifact

# %% [markdown]
# 已登记的因果产物将交给 `11_model_analysis`。本笔记本不解读估计值或给出实证结论。
