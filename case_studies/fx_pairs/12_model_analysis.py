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
# <a id="model-analysis---fx-pairs"></a>
#
# # 模型分析：外汇货币对
#
# 本笔记本读取全部已登记的验证预测，比较模型族、检查点、各折稳定性、预测一致性与不确定性。这里不挑选用于部署的模型。每个精确模型配置都会进入等权回测，后续才根据验证回测夏普比率作出选择。
#
# **学习目标**
#
# - 按标签、模型族、配置和检查点审计完整预测总体。
# - 比较预测诊断，不用这些指标来选模。
# - 通过正式预测文件评估稳定性和依时间顺序校准的保形覆盖率。
# - 区分因果估计与预测模型族的证据。
#
# **书中位置**：第 11–15 章
#
# **先修条件**：`06_linear`、`07_gbm`、`08_tabular_dl`、`09_dl_tcn`、`10_dl_nlinear` 和 `11_causal_dml`。

# %%
# 中文说明
# 分析完整的外汇验证预测总体。
"""Analyze the complete FX validation-prediction population."""

import plotly.express as px
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.metrics import cross_sectional_ic

import utils.style  # noqa: F401
from case_studies.research import CausalResult, Result, open_study, superseded_members
from case_studies.research.results import PredictionResult
from case_studies.utils.conformal import (
    sizing_conformal_lag,
    walk_forward_conformal_coverage,
)
from utils.modeling import load_configs
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY = "fx_pairs"
N_BUCKETS = 5
# 本笔记本只读取，不拟合也不登记，因此不设预览版：要核查的是完整总体的构成，不是预览总体。不过仍接收这两个参数，因为 WORKSPACE 能让运行读取独立登记表，而非已发布的登记表。此前 Study.open(CASE_STUDY) 从仓库的案例目录解析，只有维护者在工作树的那个位置链接了登记表时才有数据；在其他环境中什么都读不到。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="load-the-canonical-population"></a>
#
# ## 加载正式的预测总体
#
# 能被下游选择的行必须使用当前标识模式、记录精确的覆盖信息与各折指标，并有可读取的预测文件。有意排除因果 DML，因为它估计处理效应，不产生横截面评分。

# %%
case_dir = get_case_study_dir(CASE_STUDY)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
primary_label = setup["labels"]["primary"]
configured_labels = [primary_label, *setup["labels"].get("variants", [])]
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
catalog = study.predictions.table().filter(
    (pl.col("identity_status") == "current")
    & (pl.col("execution_tier") == "canonical")
    & (pl.col("split") == "validation")
)
# `identity_status` 说明行写入时采用的模式版本，无法说明生成者当前仍发布哪个批次。模型重训后，被替代的批次仍以完整、当前有效的状态保存在登记表中，所以只用上面的条件会把退役预测集也纳入分析。来源链才能回答这个问题，`superseded_members` 会读取它，与 `13_backtest` 冻结基准总体前的排除规则一致，确保此处分析的目录和参与回测的目录对应同一组模型。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))

if catalog.is_empty():
    raise RuntimeError("no current canonical validation predictions are registered")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("model analysis requires complete prediction sets")
if catalog.filter(~pl.col("artifact_available")).height:
    raise RuntimeError("model analysis requires every prediction artifact")
if "causal_dml" in set(catalog.get_column("family")):
    raise RuntimeError("causal DML must not enter the predictive catalog")

identity_columns = [
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
]
if catalog.select(identity_columns).n_unique() != catalog.height:
    raise RuntimeError("prediction rows do not retain one complete model identity")

# %% [markdown]
# <a id="compare-the-assembled-population-against-the-configured-menu"></a>
#
# ## 将收集到的总体与配置声明逐项对照
#
# 每本笔记本都会检查是否生成了自己所请求的内容，却没有检查这些请求加起来是否覆盖案例配置。一组内部完全一致的结果，即使少了一个已声明的模型，看起来也会与完整总体无异。因此这里直接将汇总后的总体与配置清单比较。
#
# `deep_learning` 是唯一分散在多份笔记本中的模型族，涉及 `09_dl_tcn`、`10_dl_nlinear` 和 `10a_dl_lstm`。若配置里还有这些文件均不支持的架构，就没有对应笔记本能生成它。应按名称和原因明确列出这类排除项，并逐标签从配置清单推导，避免给从未声明某个架构的标签凭空增加排除记录。目前排除集为空：此前只有 `lstm_h64` 虽被配置却没有任何拟合，`10a_dl_lstm` 已补上。保留推导过程，是为了将来清单扩充时能在这里发现，而不会悄然发布少于声明内容的总体。

# %% tags=["results"]
SEQUENCE_NOTEBOOK_ARCHITECTURES = {"tcn", "nlinear", "lstm_h64"}
EXCLUSION_REASON = "configured but no scoped fx_pairs notebook runs it; coverage decision open"

configured_members = {
    (label, family, config["config_name"])
    for label in configured_labels
    for family in ("linear", "gbm", "tabular_dl", "deep_learning")
    for config in load_configs(CASE_STUDY, label, family=family)
}
excluded_members = {
    (label, family, config_name)
    for label, family, config_name in configured_members
    if family == "deep_learning" and config_name not in SEQUENCE_NOTEBOOK_ARCHITECTURES
}
expected_members = configured_members - excluded_members
present_members = set(catalog.select("label", "family", "config_name").unique().iter_rows())

if excluded_members:
    # 显示文字：声明的排除项（`{EXCLUSION_REASON}`）：
    print(f"Declared exclusions ({EXCLUSION_REASON}):")
    for member in sorted(excluded_members):
        print(f"  {member[0]} / {member[1]} / {member[2]}")

missing_members = sorted(expected_members - present_members)
unexpected_members = sorted(present_members - expected_members)
if missing_members or unexpected_members:
    raise RuntimeError(
        "the assembled population does not match the configured menu; "
        f"missing {missing_members}, unexpected {unexpected_members}"
    )
if set(catalog.get_column("label")) != set(configured_labels):
    raise RuntimeError("the canonical prediction population does not cover every configured label")

# %% tags=["results"]
population_summary = (
    catalog.group_by("label", "family")
    .agg(
        pl.col("config_name").n_unique().alias("configurations"),
        pl.len().alias("checkpoints"),
        pl.col("complete").all().alias("complete"),
        pl.col("ic_mean").is_not_null().sum().alias("diagnosed_checkpoints"),
    )
    .sort("label", "family")
)
population_summary

# %% [markdown]
# <a id="compare-predictive-diagnostics"></a>
#
# ## 比较预测诊断
#
# 在每个决策日跨货币对计算秩相关，再沿时间取平均。下方列出用于作图的代表性结果，只供描述；它们不会筛选正式预测总体，也不决定用哪个检查点回测。

# %% tags=["results"]
diagnosed = catalog.filter(pl.col("ic_mean").is_not_null())
representatives = (
    diagnosed.sort(
        ["label", "family", "ic_mean", "config_name", "checkpoint_value", "prediction_hash"],
        descending=[False, False, True, False, False, False],
        nulls_last=True,
    )
    .group_by("label", "family", maintain_order=True)
    .first()
    .sort("label", "family")
)
representatives.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_t",
    "prediction_hash",
)

# %% tags=["results"]
# 检查点为 `final` 的模型族没有数值型检查点位置，在此坐标轴上没有横坐标，Plotly 会默默丢掉这些行。此处显式按名称排除，并在标题中列出排除数量。
numbered = diagnosed.filter(pl.col("checkpoint_value").is_not_null())
unnumbered = diagnosed.filter(pl.col("checkpoint_value").is_null())
excluded_families = sorted(set(unnumbered.get_column("family"))) if unnumbered.height else []
# 显示文字：编号模型检查点对应的验证秩相关
# 显示文字：（排除 `{', '.join(excluded_families)}` 的 `{unnumbered.height}` 行，其检查点为 `final`，没有数值位置）
figure = px.scatter(
    numbered,
    x="checkpoint_value",
    y="ic_mean",
    color="family",
    facet_row="label",
    hover_data=["config_name", "prediction_hash"],
    title=(
        "Validation rank correlation across numbered model checkpoints"
        + (
            f" (excludes {unnumbered.height} rows from {', '.join(excluded_families)},"
            " whose checkpoint is `final` and has no numeric position)"
            if excluded_families
            else ""
        )
    ),
    labels={"checkpoint_value": "Checkpoint", "ic_mean": "Mean daily rank correlation"},
)
figure.show()

# %% [markdown]
# <a id="load-canonical-prediction-columns"></a>
#
# ## 加载正式预测列
#
# 各生成程序采用 `symbol`、`timestamp`、`fold`、`prediction` 和 `actual`。给每个数据框附加完整目录标识，能避免两个检查点在图例或折数统计中被合并为同一项。

# %%
prediction_frames = []
for row in representatives.iter_rows(named=True):
    result = Result.open(study, row["prediction_hash"])
    if not isinstance(result, PredictionResult):
        raise TypeError(f"{row['prediction_hash']} is not a prediction result")
    frame = result.load()
    required = {"symbol", "timestamp", "fold", "prediction", "actual"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"prediction {result.hash} lacks canonical columns: {sorted(missing)}")
    if frame.select("symbol", "timestamp", "fold").n_unique() != frame.height:
        raise ValueError(f"prediction {result.hash} has duplicate eligible keys")
    prediction_frames.append(
        frame.with_columns(
            pl.lit(row["label"]).alias("label"),
            pl.lit(row["family"]).alias("family"),
            pl.lit(row["config_name"]).alias("config_name"),
            pl.lit(row["checkpoint_value"]).alias("checkpoint_value"),
            pl.lit(row["prediction_hash"]).alias("prediction_hash"),
        )
    )

representative_predictions = pl.concat(prediction_frames, how="diagonal_relaxed")

# %% [markdown]
# <a id="fold-stability"></a>
#
# ## 各折之间的稳定性
#
# 折标识是标签而非日期。下表按各验证窗口最早的时间戳排序，每一行都保留检查点标识。
#
# **不同折之间的差异说明什么？** 五个验证窗口的平均 IC 可以由含义相反的两种结果产生。一项配置如果在每个窗口都取得相近、略为正的数值，说明它捕捉到了在五种不同市场状态下都持续存在的关系。另一项配置若只在一个窗口表现强，其余接近零或为负，也可能得到相同均值，但它找到的只是一段时期的现象。
#
# 第二种结果更常见，也更容易被误读为第一种，因为摘要行完全一样。这恰是步进验证专门要揭示的：每个窗口只用自己的过去拟合，所以如果某配置必须在训练集中看到特定市场状态才奏效，一旦出现未包含该状态的窗口，弱点就会暴露。
#
# 对外汇来说，这一点尤其重要，因为市场状态持续很久。套息和动量都可能连续数年有效，又连续数年失效；从一个十年期内抽取五个验证窗口，期间很可能只经历一次状态转折。在这五折中稳定，门槛比字面上听来要低；连五折都不稳定，则说明一项很低的门槛也没能跨过。

# %% tags=["results"]
fold_rows = []
for keys, frame in representative_predictions.group_by(
    "label", "family", "config_name", "checkpoint_value", "prediction_hash", "fold"
):
    stats = cross_sectional_ic(
        frame.select("symbol", "timestamp", "prediction"),
        frame.select("symbol", "timestamp", "actual"),
        pred_col="prediction",
        ret_col="actual",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=5,
    )
    fold_rows.append(
        {
            "label": keys[0],
            "family": keys[1],
            "config_name": keys[2],
            "checkpoint_value": keys[3],
            "prediction_hash": keys[4],
            "fold": keys[5],
            "validation_start": frame.get_column("timestamp").min(),
            "ic_mean": stats["ic_mean"],
            "n_decision_times": stats["n_periods"],
        }
    )
fold_metrics = pl.DataFrame(fold_rows).sort("label", "validation_start", "family")
fold_metrics

# %% tags=["results"]
fold_figure = px.box(
    fold_metrics,
    x="family",
    y="ic_mean",
    color="family",
    facet_row="label",
    points="all",
    title="Validation rank correlation varies across chronological folds",
    labels={"family": "Model family", "ic_mean": "Fold mean rank correlation"},
)
fold_figure.show()

# %% [markdown]
# <a id="prediction-agreement-and-ranking-shape"></a>
#
# ## 预测的一致性与排名形状
#
# 模型得分之间的相关性表明，不同模型族对货币对的排名是否相似。一张相关矩阵只对应一个标签。针对不同目标拟合的分数不是对同一量的可比排名，因此透视表使用清单声明的主标签，不把全部三个标签混用。收益分组与保形覆盖率无此限制，按每个标签计算。
#
# **为什么要问模型族是否一致？** 本次扫描拟合了线性模型、梯度提升和三种序列模型架构。投入这些复杂度的隐含前提是，它们能从同一份数据中提供不同看法。这里用数据检验这一前提。
#
# 如果得分相关性接近一，各模型族其实在复制彼此的排序，大规模扫描只是名义上的广泛。独立尝试的有效数量远低于行数；最后哪个模型赢得回测，其领先幅度大多来自噪声，集成也没有多少独立误差可供平均。若相关性较低或有高有低，说明各模型族确实对该持有哪些货币对看法不同，在它们之间作出选择就会实际影响回测结果。
#
# 这也影响如何解读最后的赢家。从五项近于相同的配置中选“最好”的，接近在五者之间随机选择。下游采用折减夏普，正是因为尝试越多，最佳结果越会被抬高。该修正要除以试验次数，读者在这里可以判断，这个数指的是独立尝试，还是同一次尝试重复了五遍。

# %% tags=["results"]
primary = representative_predictions.filter(pl.col("label") == primary_label)
# 显示文字：得分一致性在清单声明的主标签 `{primary_label}` 上计算
print(f"Score agreement is computed on {primary_label}, the primary label in the menu")
# 透视表只用正式资格键作索引。在同一键上，`actual` 对所有模型都是同一实现收益，但不同模型族存储该值的浮点表示略有差异。如果把它也纳入索引，就会把各行分成互不重叠的组，每个得分列只在不同的部分有值，最后连对角线在内的所有相关系数都成了 NaN。
wide = primary.pivot(
    on="prediction_hash",
    index=["symbol", "timestamp", "fold"],
    values="prediction",
)
prediction_columns = [
    column for column in wide.columns if column not in {"symbol", "timestamp", "fold"}
]
if wide.height != primary.height // primary.get_column("prediction_hash").n_unique():
    raise RuntimeError("the agreement pivot did not align every representative on the same keys")
if any(wide.get_column(column).null_count() for column in prediction_columns):
    raise RuntimeError("a representative is missing scores at keys the others cover")
agreement = wide.select(prediction_columns).corr()
agreement

# %% tags=["results"]
bucket_rows = []
for keys, frame in representative_predictions.group_by(
    "label", "family", "config_name", "checkpoint_value", "prediction_hash", "timestamp"
):
    if frame.height < N_BUCKETS:
        continue
    ranked = frame.sort("prediction").with_columns(
        ((pl.int_range(pl.len()) * N_BUCKETS) // pl.len())
        .clip(upper_bound=N_BUCKETS - 1)
        .alias("bucket")
    )
    for bucket, values in ranked.group_by("bucket"):
        bucket_rows.append(
            {
                "label": keys[0],
                "family": keys[1],
                "config_name": keys[2],
                "checkpoint_value": keys[3],
                "prediction_hash": keys[4],
                "timestamp": keys[5],
                "bucket": bucket[0],
                "actual": values.get_column("actual").mean(),
            }
        )
bucket_summary = (
    pl.DataFrame(bucket_rows)
    .group_by("label", "family", "config_name", "checkpoint_value", "prediction_hash", "bucket")
    .agg(pl.col("actual").mean().alias("mean_realized_return"))
    .sort("label", "family", "bucket")
)
# 三个标签按 1d、21d、5d 排序，默认可见行数会将中间那个完全藏起来，读者仍然只能看见三分之二的内容，恰好违背了本节补全覆盖的目的。
with pl.Config(tbl_rows=bucket_summary.height):
    display(bucket_summary)

# %% [markdown]
# <a id="coverage-of-the-widths-that-size-positions"></a>
#
# ## 用于确定仓位的区间宽度能达到怎样的覆盖率
#
# **什么是保形宽度，投资组合为什么需要它？** 点预测给出收益可能落在的位置，却没有说明这个预测有多大把握。两个货币对的预测收益可以相同，实际收益围绕预测值的离散程度却可能截然不同。如果两者的仓位一样大，组合就会在没有明确作出这一决定的情况下，对其中一个货币对承担更多风险。
#
# 分割保形法无需假定具体分布，就能给出这个缺失的量。在未用于拟合模型的数据上收集残差，取残差绝对值的一个分位数作为宽度。模型近期的预测误差有多大，区间就相应有多宽。这里既不假定高斯分布，也不使用评估窗口的数据做估计。
#
# 下游资产配置器将宽度用作各货币对的波动率估计，按宽度的倒数确定仓位。因此，模型近期预测误差较大的货币对会获得较小的仓位。虽然决策过程并不读取覆盖水平，这里仍需检查覆盖率。宽度只有在能反映实际离散程度时才适合作为风险代理；如果区间系统性地覆盖不足，相应仓位就会系统性地偏大。
#
# 这里报告的是 `conformal_weighted` 确定仓位时实际使用的宽度。对每个货币对，使用截至 `t - h` 已知的该货币对的全部残差进行校准，其中 `h` 是以数据步数计的标签期限。若某个货币对自身的残差太少，就使用合并样本的分位数。一次决策的残差绝对值落在该半宽度以内，就记为覆盖。
#
# 这里的覆盖率用于诊断残差的离散程度，不能视为覆盖保证。分割保形法的有限样本覆盖保证要求校准残差与评估残差具有可交换性，而外汇收益具有异方差性，且依赖市场状态。资产配置过程不读取预测区间或覆盖水平，只用宽度代替波动率估计。`n_test` 统计能够校准宽度的决策次数。

# %% tags=["results"]
conformal_rows = []
for keys, frame in representative_predictions.group_by(
    "label", "family", "config_name", "checkpoint_value", "prediction_hash"
):
    embargo_steps = sizing_conformal_lag("fx_pairs", keys[0])
    for row in walk_forward_conformal_coverage(frame, embargo_steps=embargo_steps):
        conformal_rows.append(
            {
                "label": keys[0],
                "family": keys[1],
                "config_name": keys[2],
                "checkpoint_value": keys[3],
                "prediction_hash": keys[4],
                **row,
            }
        )
conformal = pl.DataFrame(conformal_rows).sort("label", "nominal_level", "family")
with pl.Config(tbl_rows=conformal.height, tbl_cols=conformal.width, tbl_width_chars=200):
    display(conformal)

# %% [markdown]
# <a id="causal-evidence-remains-separate"></a>
#
# ## 单独看待因果证据
#
# 因果结果回答的是：在对声明的混杂因素进行调整后，预设动量处理是否仍有估计效应。它不计入预测模型族的覆盖，也不进入模型或回测总体。`11_causal_dml` 会为清单声明的每个标签登记一项估计，因此如果这里只点名一个标签，其他结果就会漏报。

# %% tags=["results"]
causal_rows = []
for label in configured_labels:
    causal = CausalResult.one(study, label=label)
    causal_rows.append({"label": label, "causal_hash": causal.hash, **causal.metrics})
causal_summary = (
    pl.DataFrame(causal_rows)
    .select(
        "label",
        "causal_hash",
        "n_obs",
        "dml_effect",
        "dml_se_hac",
        "p_value_hac",
        "naive_effect",
        "confounding_bias_pct",
        "refutation_p",
    )
    .sort("label")
)
causal_summary

# %% [markdown]
# <a id="handoff-to-the-equal-weight-backtest"></a>
#
# ## 向等权回测交接
#
# 每个完整目录行都进入 `13_backtest`，包括所有检查点。回测直接接收这些行，逐行登记一项结果。本笔记本选作描述性示例的行、任何 IC 或因果统计量，都不会改变该总体。

# %%
handoff = catalog.select([*identity_columns, "cv_identity", "complete"]).sort(
    "label", "family", "config_name", "checkpoint_value"
)
handoff

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 模型标识包括标签、模型族、配置、检查点和验证方案。
# - 日度秩相关、各折稳定性、分组形状和保形覆盖率均为诊断指标。
# - 等权验证回测接收完整的预测总体。
# - 因果估计是独立的一种证据。
