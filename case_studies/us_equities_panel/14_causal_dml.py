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
# <a id="us-equities-panel-a-different-question---does-momentum-cause-the-return-or-predict-it"></a>
#
# # 美国股票面板：换个问题，动量能导致收益，还是能预测收益？
#
# 直到这里，所有笔记本都在回答一个预测问题：给定今天已知的股票信息，随后会产生怎样的收益？能回答好这个问题的模型发现了一种关联，而关联已经足以供交易使用。要据此采取其他干预行动，则还不够。
#
# 这本笔记本问另一个问题：**处理变量改变了结果，还是另有因素同时推动两者？** 此处的处理变量是 `past_ret_12m_skip`，即剔除最近一个月后股票过去一年的收益，这是标准的动量指标。结果变量是前瞻收益。在本案例的面板中，动量一直能够预测收益。但它是否*导致*收益，则是另一项主张。这个区别很重要，因为两个变量可能只是共同响应其他因素，从而表面上具有预测关系。
#
# **同时影响两者的因素称为混杂因素。** 本案例声明了三个：近期波动率、非流动性排名和成交量比率。它们都可能同时影响股票过去一年的表现和下一期收益；若不控制，其作用就可能被归因于动量。
#
# **双重机器学习无需预设关系的函数形式，就能剔除这些因素的影响。** 它分两步。首先，用两个模型分别根据混杂因素预测结果变量和处理变量。这些模型称为**辅助模型**，之所以叫作辅助，是因为我们不关心其预测值本身，而是要把它们减去。其次，从两个模型各自的预测误差估计处理效应：以混杂因素解释不了的处理变量部分为自变量，回归它们解释不了的结果变量部分。在估计效应之前，两端都已经剔除了可由混杂因素解释的部分。
#
# **“双重”说明了为什么这里可以使用机器学习。** 灵活的模型拟合混杂因素时会产生估计误差，该误差也会留在模型未解释的部分。对*两端*都做残差化，再从两列残差估计效应，可以在一阶近似下抵消这类误差的传导。只处理一端，再对另一端的原始值回归，做不到这一点。
#
# **辅助模型采用带隔离期的向前滚动方式拟合**，与本案例其他预测模型一样。若在全样本拟合混杂因素模型，就会剔除一部分从未来学到的信息，后续估计的效应也会受到这种信息泄漏的影响。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 对同一对变量，说明预测性主张与因果性主张的差异，并指出交易回测需要哪一种。
# - 定义什么是混杂因素，并说明遗漏其中一个时，效应估计会怎样。
# - 描述双重机器学习的两个步骤，并说明两次残差化各剔除了什么。
# - 解释为什么辅助模型必须向前滚动拟合，以及全样本拟合会泄漏什么。
# - 列出该估计所依赖的三个假设，并解释为什么很小的 p 值也不能证实其中任何一项。
# - 说明置换反驳检验能排除什么，又有哪些情形无法排除。
#
# **书中对应内容**：第 15 章，第 15.6 节（跨数据集的因果证据）。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`02_labels`](02_labels.ipynb) 已写入结果标签。
#
# **写入内容**：将一项因果估计结果写入 `run_log/registry.db`。
# [`15_model_analysis`](15_model_analysis.ipynb) 会单列一节读取该结果。它回答的是不同的问题，也不提供排序，因此不会与预测得分并列，更不会进入任何预测集合。

# %%
# 中文说明
# 通过共用的双重机器学习（DML）接口估计配置指定的因果效应。
"""Estimate the configured causal effect through the shared DML boundary."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import causal_supersedes, open_study
from utils.modeling import load_configs
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% [markdown]
# <a id="what-this-estimate-rests-on-and-what-it-cannot-establish"></a>
#
# ## 估计依赖什么，又不能证实什么
#
# 因果解释依赖三个假设，仅凭现有数据无法验证其中任何一个：
#
# - **没有未测量的混杂因素。** 所有同时影响处理与结果的变量都在声明清单中。如果漏掉一个，其作用仍会归入动量，而输出不会发出任何提示。
# - **重叠性。** 对于实际出现的每一种混杂因素取值组合，在处理变量的整个取值范围内，都能找到相应的股票。如果做不到，则这些取值处的效应来自外推，缺少样本直接支撑。
# - **无干扰。** 一只股票的处理变量不改变另一只股票的结果。对于在同一市场运行的横截面策略，这是三个假设中最值得怀疑的一项：资金流向动量股，恰好可能成为一只股票的过去收益影响另一只股票未来收益的渠道。
#
# **这里计算两项有时会被误认成上述假设检验的结果。** 第一项是对序列依赖作了校正的不确定性区间，因为相互重叠的前瞻收益并非独立观测值，不作校正会令区间过窄。第二项是**反驳检验**：在每只股票内部按区块置换处理变量，再重新估计，观察破坏处理变量的实际时序后，出现同样大效应的频率。必须置换区块而非单行，因为逐行打乱会破坏检验本要保留的序列依赖，得到的 p 值虽然貌似来自反驳检验，却不能用于这一目的。
#
# **两者检验的都是估计量，无法验证前提假设。** 较小的 p 值说明在置换所构造的原假设下，出现如此大的效应不太可能。它不说明是否遗漏了混杂因素，任何此类反驳检验都做不到这一点，因为被遗漏的变量也不在置换中。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = ""
CONFIG_NAME = "dml"
NUISANCE_OVERRIDES = {}
EXECUTION_TIER = "canonical"
# 留空表示把本次运行的结果写入案例自身的存储，这也是正式生产运行应当采用的位置。无论哪个运行层级，只要填写其他值，写入就会转向指定位置。这样可以全规模演练并与已发布结果比较，同时避免损坏已发布结果。
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_MAX_SAMPLES = 0
PREVIEW_N_FOLDS = 0
PREVIEW_N_PLACEBO = 0
SUPERSEDES_CAUSAL: str = ""

# %% [markdown]
# <a id="configure-the-estimand-and-execution"></a>
#
# ## 配置待估计的因果量及其运行方式
#
# 处理变量和完整的混杂因素清单位于 `config/setup.yaml`，结果变量使用此处选取的标签。`CONFIG_NAME` 选择已发布的 DML 配置。通过 `NUISANCE_OVERRIDES` 可以修改经过校验的 `HistGradientBoostingRegressor` 参数，无需重复填写其他默认值。
#
# 正式运行使用所声明的留出期前完整总体。缩小规模的流程检查必须使用 `EXECUTION_TIER = 'preview'`，并至少明确声明一项缩减。预览所作的缩减会进入不可变的运行标识，其结果不能纳入正式比较或用来下正式结论。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

published_configs = load_configs(CASE_STUDY_ID, label, family="causal_dml")
published_names = [str(config["config_name"]) for config in published_configs]
if CONFIG_NAME not in published_names:
    raise ValueError(f"Unknown DML configuration: {CONFIG_NAME!r}")

causal_config = setup.get("causal") or {}
treatment = causal_config.get("treatment")
confounders = list(causal_config.get("confounders") or [])
if not treatment:
    raise ValueError("config/setup.yaml must declare causal.treatment")
if not confounders:
    raise ValueError("config/setup.yaml must declare at least one causal.confounder")

config_menu = pl.DataFrame(
    {
        "config_name": published_names,
        "selected": [name == CONFIG_NAME for name in published_names],
        "treatment": [str(treatment)] * len(published_names),
        "outcome": [label] * len(published_names),
    }
)
config_menu

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_MAX_SAMPLES:
    preview_reductions["max_samples"] = int(PREVIEW_MAX_SAMPLES)
if PREVIEW_N_FOLDS:
    preview_reductions["n_folds"] = int(PREVIEW_N_FOLDS)
if PREVIEW_N_PLACEBO:
    preview_reductions["n_placebo"] = int(PREVIEW_N_PLACEBO)

# 两个层级都通过 `open_study` 定位案例。它就地读取标签和特征，只将写入重定向，所以预览与正式运行在相同输入上评分，预览不会覆盖正式结果。
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if preview_reductions:
        raise ValueError("Canonical execution cannot declare preview reductions")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if not preview_reductions:
        raise ValueError("Preview execution requires at least one declared reduction")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError("EXECUTION_TIER must be 'canonical' or 'preview'")

request = study.causal(
    method="dml",
    label=label,
    config_name=CONFIG_NAME,
    overrides={"nuisance_params": dict(NUISANCE_OVERRIDES)} if NUISANCE_OVERRIDES else {},
    execution_tier=EXECUTION_TIER,
    preview_reductions=preview_reductions,
    supersedes=causal_supersedes(
        study, SUPERSEDES_CAUSAL, label, labels=[label], execution_tier=EXECUTION_TIER
    ),
)
resolved = request.resolve()

# %% [markdown]
# <a id="inspect-the-resolved-request"></a>
#
# ## 检查解析后的请求
#
# 如果最终数据产物缺少处理变量或任一已配置的混杂因素，流程在拟合前就会报错。下表列出实际要估计的内容：解析出的处理变量和混杂因素清单、用于估计的总体和时间设计、辅助估计器及其拟合参数，以及由所有这些内容计算出的哈希标识。

# %% tags=["results"]
spec = resolved.spec
computation = spec["computation"]
feature_artifacts = computation["feature_artifacts"]
artifact_names = (
    sorted(feature_artifacts)
    if isinstance(feature_artifacts, dict)
    else [str(item) for item in feature_artifacts]
)
resolved_table = pl.DataFrame(
    [
        {
            "config_name": spec["config_name"],
            "label": spec["label"],
            "treatment": computation["estimand"]["treatment"],
            "confounders": computation["estimand"]["confounders"],
            "nuisance_estimator": computation["model"]["class"].rsplit(".", 1)[-1],
            "nuisance_params": computation["model"]["nuisance_params"],
            "feature_artifacts": artifact_names,
            "features": len(computation["feature_names"]),
            "analysis_rows": computation["analysis_population"]["n_rows"],
            "decision_times": computation["analysis_population"]["n_timestamps"],
            "folds": computation["cv"]["n_folds"],
            "placebos": computation["refutation"]["n_placebo"],
            "execution_tier": spec["execution_tier"],
            "causal_hash": resolved.identity,
        }
    ]
)
resolved_table

# %% [markdown]
# <a id="execute-and-validate-the-result"></a>
#
# ## 执行并校验估计结果
#
# 只有当效应估计值和 HAC（异方差与自相关稳健）标准误都为有限值时，才登记结果。因此下表每行都是成功获得的估计，而不只是一次尝试。
#
# 表中有两列正是此方法要进行的比较。**`naive_effect`** 是含截距、未剔除任何因素的前瞻收益对动量回归斜率，给出未经调整的估计。它严格使用第二阶段采用的那些行，因此两个估计在同一样本上获得，不会把样本差异混入比较。**`confounding_bias_pct`** 是两者之差，即 `naive_effect` 减去 `dml_effect`，再表示为调整后估计值绝对值的百分比。它衡量三个已声明混杂因素解释的部分，相对于剔除它们之后剩余效应有多大。数值很大意味着这些混杂因素很重要，但不能说明是否还漏了第四个因素。

# %%
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"Incomplete causal result: {result.hash}")
if result.hash != resolved.identity:
    raise RuntimeError("Causal result identity differs from the resolved request")
if result.execution_tier != EXECUTION_TIER:
    raise RuntimeError("Causal result execution tier differs from the request")

# %% tags=["results"]
result_table = pl.DataFrame(
    [
        {
            "causal_hash": result.hash,
            "observations": result.metrics["n_obs"],
            "dml_effect": result.metrics["dml_effect"],
            "hac_standard_error": result.metrics["dml_se_hac"],
            "hac_p_value": result.metrics["p_value_hac"],
            "naive_effect": result.metrics["naive_effect"],
            "confounding_bias_pct": result.metrics["confounding_bias_pct"],
            "refutation_p_value": result.metrics["refutation_p"],
            "complete": result.complete,
            "execution_tier": result.execution_tier,
        }
    ]
)
result_table

# %% [markdown]
# <a id="what-the-permuted-treatments-produced"></a>
#
# ### 置换处理变量后得到什么
#
# 上面的反驳检验 p 值是根据下列分布得出的一个数字。每次抽样都在各股票内部按区块置换处理变量，并从头重做整套估计。因此，所示抽样结果反映的是：破坏处理变量的实际时序、但保持混杂因素、验证折与辅助模型等其他设置不变时，估计器会给出怎样的值。
#
# **各次抽样得到的是 HAC t 统计量，而非效应值。** 置换处理变量会切断它与控制变量的关系，第一阶段无法再预测它，因此其残差保留了几乎全部方差，而这一方差正是第二阶段效应估计的分母。在效应值尺度上，每个安慰剂估计的分母都比原始观测估计更大，所以安慰剂分布会比它应代表的原假设分布更窄，而且这种偏差总会使反驳检验看起来已经通过。让每次抽样的估计除以自身标准误，即可消除这一影响。
#
# 读图时应看实际 t 统计量相对于大部分置换结果的位置。如果远在尾部，说明仅凭这样的构造难以产生如此大的统计量；如果在密集区内，则说明可以产生。不要把分布的离散程度解读为估计精度：不论样本大小，t 尺度抽样的标准差都接近 1。这是置换检验应有的校准性质，无法说明目标因果量估计得有多精确。

# %% tags=["results"]
# 对各次抽样读取 t 统计量，这与上文计算 p 值的尺度一致。在效应值尺度上，置换分布并不像表面上看起来的那样代表原假设。混杂因素无法再预测置换后的处理变量，其残差因而保留了方差，第二阶段所除的数变大；无论真实效应是否存在，所有安慰剂效应都被拉向零。让每次抽样的估计除以自身标准误就能消除这种影响，因此下方的计数才能与旁边的 p 值对照。
placebo_t_stats = [float(value) for value in result.metrics.get("placebo_t_stats") or []]
if not placebo_t_stats:
    raise RuntimeError(
        "the causal result registered no placebo t-statistics, so the refutation p-value "
        "above has nothing behind it on the scale it was computed on"
    )
observed_t = float(result.metrics["dml_effect"]) / float(result.metrics["dml_se_hac"])

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(placebo_t_stats, bins=25, color=COLORS["recede"], edgecolor="none")
ax.axvline(observed_t, color=COLORS["blue"], lw=1.6)
# 显示文字：HAC t 统计量
ax.set_xlabel("HAC t-statistic")
# 显示文字：置换抽样次数
ax.set_ylabel("Permuted draws")
# 显示文字：基于按区块置换的处理变量估计的 t 统计量
# 显示文字：按区块置换后重新拟合的结果，并标出实际观测的 t 统计量
add_message_title(
    ax,
    "t-statistic estimated from block-permuted treatments",
    subtitle="Block-permuted refits, with the observed t-statistic marked",
)
# 替代文本使用实际计数。实际估计是否极端，正是要回答的问题，应从抽样结果中读取，不能预设结论。
_more_extreme = sum(abs(value) >= abs(observed_t) for value in placebo_t_stats)
# 显示文字：直方图表示对处理变量按区块置换后估计出的 HAC t 统计量，竖线表示根据真实处理变量估计的 t 统计量。在全部 `{len(placebo_t_stats)}` 次置换中，有 `{_more_extreme}` 次所得 t 统计量的绝对值至少与观测值一样大。
show_with_alt(
    fig,
    "A histogram of the HAC t-statistic estimated from block-permuted treatments, with a vertical "
    "line at the t-statistic estimated from the real one. Counted from the draws, "
    f"{_more_extreme} of {len(placebo_t_stats)} permutations produced a t-statistic at least as "
    "large in absolute value as the observed one.",
)

# %% [markdown]
# <a id="downstream-handoff"></a>
#
# ## 向下游传递结果
#
# [`15_model_analysis`](15_model_analysis.ipynb) 将这项结果单独打开，与预测结果分开来看，因为两者回答的问题不同，不能把因果估计与预测评分一同排名。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **估计的可信程度取决于混杂因素清单，而清单来自研究判断。** 这里声明三个变量，是因为每个都可能同时影响股票过去一年的表现和下一期收益。若还有一个谁都没有想到的第四变量，它的作用就会被算进动量效应，本笔记本的所有诊断却仍可能通过。
#
# **因果估计不是交易信号。** 它不给股票做横截面排名，不产生预测，也无法进行策略回测。因此会单独登记，并在 [`15_model_analysis`](15_model_analysis.ipynb) 中独立解读，而不会与预测结果并排评分。
#
# **值得关注的结果未必是很大的效应。** 控制混杂因素后预测关系仍然存在，和因果效应估计接近零，都有信息价值：前者说明动量包含三个混杂因素没有的信息，后者说明表面关联可能源自它们已经包含的信息。
#
# **已知局限。** 这里计算的任何结果都无法证实上述三个假设。在同一个市场中，流入动量股的资金很可能在股票之间传递影响，因此无干扰假设确实值得怀疑。估计只使用开发样本。一种处理变量、一种结果变量和一组混杂因素也只构成一种设定，这里没有探索对三者中任何一项作出其他合理选择时，估计会怎样变化。
