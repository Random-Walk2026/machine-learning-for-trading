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
# <a id="model-analysis-sp-500-equity--option-analytics"></a>
#
# # 模型分析：标普 500 股票与期权特征
#
# 本笔记本评估在标普 500 股票与期权案例中训练的模型，分别考察预测方法（第 11–13 章）、结构方法（第 14 章）和因果方法（第 15 章）。目的是在下文所述的不确定性与仅有两折验证的限制下，判断哪些信号值得进入策略模拟。
#
# 本案例从全书最大的已配置股票名单出发，包含日频数据的 633 只当前标普 500 成份股。只有本案例把传统股票特征与期权衍生特征合在一起，包括隐含波动率曲面、看跌与看涨期权比率、隐含波动率偏斜、期限结构，以及隐含与已实现波动率之差。因此核心问题除了“能不能预测”，还包括**期权特征能否增加预测能力？若能，是通过直接预测，还是通过提取潜在因子？**
#
# 标普 500 是全球研究最充分的股票池。在这里直接监督预测未来一周收益（$fwd\_ret\_5d$）很困难。修正后的登记记录显示，结构模型的证据因目标而异：PCA 在 10 日收益与风险调整收益标签上的区间高于零，但在主要周度目标上，没有任何家族的区间高于零。
#
# 只有 2 个扩展窗口折，稳定性分析先天受限。所有逐折结论都应附带同一限制：两次观测无法确立稳健性。统计功效更主要地来自广阔的横截面，每个分组能有数百只股票，却无法证明结果跨时间稳定。
#
# **研究总体**：源股票池是当前成份股名单，并非历史各时点的标普 500 成份股。历史表现描述的是按今天名单回溯得到的总体，无法推广至指数成份演变机制或未来的标普 500 总体。
#
# **学习目标**：
#
# - 将系统化的模型评估流程应用于真实数据集。
# - 比较预测、结构及因果模型分别提供的证据。
# - 检验期权衍生特征能否通过因子提取增加价值。
# - 即使监督学习的 IC 接近零，也能通过十分位数组合分析识别排序能力。
# - 根据明确的证据决定哪些模型应进入回测。
#
# **先修要求**：须已为本案例运行第 11–15 章的模型训练笔记本。线性模型与 GBM 的结果来自登记库；TabM、深度学习、潜在因子与因果 DML 结果来自训练流程。
#
# **对应书中章节**：本笔记本衔接第三部分（模型，第 11–15 章）与第四部分（策略实施，第 16–20 章）。第 11–15 章的章节洞察笔记本在*多个案例之间*比较同一模型家族；这里在*同一数据集内*比较全部家族，尤其关注本例特有的期权特征问题以及结构方法与直接预测的区别。

# %%
# 中文说明
# 比较标普 500 股票与期权案例中的各个模型家族。
"""Compare model families for the S&P 500 equity and option case study."""

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch  # 预加载 cudart；必须在导入 ml4t.diagnostic 之前执行 # noqa: F401
import yaml

from case_studies.research import CausalResult, Study, open_study
from case_studies.utils.latent_factors import load_fold_extras
from case_studies.utils.model_analysis import (
    best_model_per_family_fast,
    fold_performance_matrix,
    load_all_metrics,
    load_fold_metrics_from_registry,
    load_gbm_feature_importance,
    load_predictions,
    prediction_bucket_monotonicity,
    prediction_correlation_matrix,
    regime_conditional_ic,
)
from case_studies.utils.model_viz import (
    plot_bucket_monotonicity,
    plot_correlation_matrix,
    plot_cv_timeline,
    plot_feature_importance_heatmap,
    plot_fold_boxplot,
    plot_fold_heatmap,
    plot_label_horizon_forest,
    plot_learning_curves,
    plot_regime_bars,
)
from case_studies.utils.notebook_contracts import (
    declared_population_members,
    degenerate_prediction_hashes,
    incompletely_registered_predictions,
)
from case_studies.utils.notebook_render import conformal_coverage_diagnostic
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
CASE_STUDY = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PRIMARY_LABEL = "fwd_ret_5d"
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
REGIME_WINDOW = 63
# 第 06 至 11e 本发布的候选总体，使用各笔记本构造的名称作键。不写死哈希，而以名称解析当前生效的代次，因此重新拟合替换前代后，此处无需修改即可读取新一代；所有被替换快照仍能按哈希读取。五个指标家族分布在九个总体中：`deep_learning` 分属两本序列模型笔记本，`latent_factors` 分属五个 `11*` 模型。为后续计数，同时标明各总体所属家族。
POPULATION_FAMILY = {
    "linear": "linear",
    "gbm": "gbm",
    "tabular_dl": "tabular_dl",
    "sequence": "deep_learning",
    "patchtst": "deep_learning",
    "pca": "latent_factors",
    "ipca": "latent_factors",
    "cae": "latent_factors",
    "sdf": "latent_factors",
    "sae": "latent_factors",
}
POPULATIONS = {model: f"{CASE_STUDY}-{model}-validation-v1" for model in POPULATION_FAMILY}

# %% [markdown]
# 本笔记本只读取结果，登记库的打开方式也应反映这一点。通过 `open_study` 的每条路径最终都会调用 `Study.activate()`，改写进程余下部分的 `ML4T_OUTPUT_DIR` 并清除相关缓存，从而使后续 `get_case_study_dir` 的解析目录不同于此前。在标准层级且未指定工作区时，这条路径是 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 均为符号链接，否则拒绝。这在维护者工作树中成立，在干净克隆和 CI 中却不成立。因此标准读取采用 `Study.at`：一个根目录，只读，不激活。
#
# 若给定工作区，则恰好需要这种重定向。此时分析只应读取和报告该工作区登记的行，故需跟随 `ML4T_OUTPUT_DIR` 到工作区，而不能读取发布目录。`activate()` 将 `config`、`labels` 和 `features` 链接进相应目录；下方的 `CASE_DIR` 为执行层级及工作区共同解析出的根目录。
#
# 两个执行层级都读取 `WORKSPACE`。若只在预览分支读取，指定工作区的标准运行仍会报告发布登记库内容，但调用者以为读到的是自己指定的工作区。这是问题 #1100 在读取端的表现。预览仍必须指定工作区，因为它没有其他独立位置。
#
# 预览不能拥有正式发布的候选总体：`_refuse_preview_activation` 按设计禁止缩减运行创建这种总体。下方的解析已能把它与沿革损坏区分开，并退回到比较所有已登记预测集。因此预览不需另写分支，而与测试夹具或干净克隆走同一路径。

# %%
if EXECUTION_TIER == "preview" and not WORKSPACE:
    raise ValueError("preview execution requires WORKSPACE")
if WORKSPACE or EXECUTION_TIER == "preview":
    study = open_study(
        CASE_STUDY,
        execution_tier=EXECUTION_TIER,
        workspace=WORKSPACE or None,
        entry_point="13_model_analysis",
    )
    CASE_DIR = get_case_study_dir(CASE_STUDY)
else:
    CASE_DIR = get_case_study_dir(CASE_STUDY)
    study = Study.at(CASE_DIR, case_study=CASE_STUDY, entry_point="13_model_analysis")

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
n_assets = setup["universe"]["n_assets"]
cost_range = setup["costs"]["per_leg_cost_bps_range"]  # [3, 10]

# 显示文字：案例研究：`{CASE_STUDY}`
print(f"Case Study: {CASE_STUDY}")
# 显示文字：股票池：`{n_assets}` 只标普 500 股票（有挂牌期权）
print(f"  Universe: {n_assets} S&P 500 stocks (with listed options)")
# 显示文字：标签：`{PRIMARY_LABEL}`（未来一周收益）
print(f"  Label: {PRIMARY_LABEL} (weekly forward return)")
# 显示文字：交叉验证：`{n_splits}` 个扩展窗口折，训练期=`{train_size}`，验证期=`{val_size}`
print(f"  CV: {n_splits} expanding-window folds, train={train_size}, val={val_size}")
# 显示文字：留出期：从 `{holdout_start}` 开始
print(f"  Holdout: {holdout_start} onwards")
# 显示文字：交易成本：每边 `{cost_range[0]}`–`{cost_range[1]}` 个基点
print(f"  Trading costs: {cost_range[0]}–{cost_range[1]} bps per leg")

# %% [markdown]
# <a id="1-what-is-the-prediction-problem"></a>
#
# ## 1. 要预测什么？
#
# **主要目标组合**：`fwd_ret_5d`｜回归｜IC｜每周调仓
#
# 预测合格标普 500 成份股未来 5 个交易日的收益，在每周横截面上排序，找出预期短期收益最高的股票。策略买入排名靠前者，每周调仓。
#
# 48 个特征分为三大类：
#
# 1. **股票特征**：多期限动量（5 日至 252 日）、风险调整动量、已实现波动率（20 日和 63 日）、Garman–Klass 波动率、波动率的波动率以及横截面排名。
# 2. **期权衍生特征**：30 天期平值隐含波动率，7 天和 90 天期平值隐含波动率，25 Delta 看跌与看涨期权隐含波动率，风险逆转偏斜，隐含波动率期限结构的斜率与凸性，隐含波动率动量（5 日、21 日）、其 z 分数，以及隐含与已实现波动率之差。
# 3. **基于模型的波动率特征**：GARCH 条件波动率、波动率意外项，以及基于 GARCH 的 IV-RV 差。
#
# 配置名单有 633 只有挂牌期权的当前标普 500 股票。考虑特征和标签的可用性后，当前领先配置的验证样本覆盖 543 至 550 只不同股票。这依然是全书最大的股票横截面，但每个分组包含大量观测并不能替代时间序列证据。每边交易成本为 3–10 个基点，反映标普 500 大盘股较高的流动性。
#
# 评估使用 2 个扩展窗口折，训练期 2 年、验证期 1 年，从 2021 年起为留出期。折数太少构成重要限制，所有逐折结论都要考虑小样本下稳定性不足。

# %% [markdown]
# **候选总体不可变，登记库保留所有代次，直接从库建候选集会将退役成员与现行成员一同纳入。** 修正估计器后重新拟合，会发布替代旧版的快照，新旧都可读取。读取路径本身没有过滤替换关系，`case_studies/utils/registry/queries.py` 中甚至未出现 `supersed`。若不筛选，一项重拟合配置的新旧两代就会以近乎相同的分数作为两个候选参赛，导致公布的领先者看似很多，实际不同策略更少。
#
# 过滤后的成员由 `POPULATIONS` 中的九个名称解析。`OfficialPopulation.one` 对每个名称的沿革只返回尚未被替换的那一代，若沿革分叉则拒绝解析。因此，退役代次不会经由宣布其退役的名称重新出现。
#
# 完全没有发布候选总体是另一种正常状态，例如测试夹具或各组实验尚未运行的干净克隆。`declared_population_members` 会将之与已声明名称却无法解析的情况区分。后者意味着沿革损坏，若该家族有登记行便拒绝继续。没有任何总体声明时，下文会比较全部已登记预测集并说明事实；证据范围虽弱于正式声明的总体，却能明确定义，不能误作全部过滤掉。

# %%
# 阶段 1：加载预计算指标（快速路径，无需读取原始预测）
raw_metrics = load_all_metrics(CASE_STUDY, label=None).filter(pl.col("label").is_not_null())

# %%
# `produced` 按家族统计，因为一条记录究竟属于该家族的哪个总体，须由总体自己声明。只要家族已有记录，却有某个已声明的名称无法解析，就该拒绝，无论失败的是哪个名称。
_family_produced = dict(
    raw_metrics.group_by("family").len().iter_rows()  # (family, count)，依次表示模型家族、数量。
)
_declared, _population_notes = declared_population_members(
    study,
    CASE_DIR,
    POPULATIONS,
    produced={
        model: _family_produced.get(family, 0) for model, family in POPULATION_FAMILY.items()
    },
)
for _note in _population_notes:
    print(_note)

if _declared:
    CURRENT_MEMBERS = frozenset().union(*_declared.values())
    # 过滤至声明成员并不能证明全体成员都已抵达。总体在成员完成拟合前就发布，若运行中断，缺失的成员可能根本没有登记，而非在库中标为未完成。此时过滤只会悄悄产生较短排行榜，所有后续建议都会建立在碰巧完成的子集上。`load_all_metrics` 会移除某一折预测为常数的预测集，因为仅在其余幸存折上计算的汇集 IC 不能作为完整模型结果。这些声明成员本就不应上榜，因此单独计数，不报为缺失。
    _degenerate = degenerate_prediction_hashes(CASE_DIR)
    _arrived = set(raw_metrics.get_column("prediction_hash").unique().to_list())
    _dropped = CURRENT_MEMBERS & _degenerate
    _missing = sorted(CURRENT_MEMBERS - _degenerate - _arrived)
    if _missing:
        raise RuntimeError(
            f"{len(_missing)} declared member(s) never reached the registry: "
            f"{', '.join(_missing[:5])}. The populations were published before their members "
            "finished fitting, so the comparison below would be short without saying so."
        )
    # 已存在也不代表已经完成。覆盖数据、汇总指标、逐折指标和预测 Parquet 分开写入，若在两步之间中断，排行榜可能只按成功写入的折打分，较短窗口又可能更容易；也可能给有登记但下游根本读不到预测的集合排名。逐个成员列明它属于哪种情况。
    _short = incompletely_registered_predictions(CASE_DIR, CURRENT_MEMBERS)
    if _short:
        _named = ", ".join(f"{h}: {why}" for h, why in sorted(_short.items())[:5])
        raise RuntimeError(
            f"{len(_short)} declared member(s) are registered but unfinished: {_named}. "
            "Ranking them would compare a partial run against complete ones."
        )
    # 显示文字：当前生效的候选总体中共有 `{len(CURRENT_MEMBERS):,}` 个预测集
    # 显示文字：；因预测退化而排除 `{len(_dropped):,}` 个
    print(
        f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force"
        + (f"; {len(_dropped):,} excluded as degenerate" if _dropped else "")
    )
    raw_metrics = raw_metrics.filter(pl.col("prediction_hash").is_in(CURRENT_MEMBERS))
else:
    CURRENT_MEMBERS = frozenset(raw_metrics.get_column("prediction_hash").unique().to_list())
    # 显示文字：此处无正式声明的候选总体；比较全部 `{len(CURRENT_MEMBERS):,}` 个已登记预测集
    print(
        f"no populations declared here; comparing all {len(CURRENT_MEMBERS):,} registered "
        "prediction sets"
    )
all_labels_metrics = (
    raw_metrics.with_columns(
        pl.col("ic_n_days").max().over(["family", "label"]).alias("_family_label_days")
    )
    .filter(
        pl.col("ic_n_days").is_not_null(),
        pl.col("ic_n_days") == pl.col("_family_label_days"),
    )
    .drop("_family_label_days")
)
all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
excluded_partial = raw_metrics.height - all_labels_metrics.height
# 显示文字：预计算指标：共 `{all_metrics.height}` 项，覆盖 `{len(families_present)}` 个模型族
print(f"Pre-computed metrics: {all_metrics.height} entries across {len(families_present)} families")
# 显示文字：因覆盖不完整而剔除的变体数：`{excluded_partial}`
print(f"  Excluded partial-coverage variants: {excluded_partial}")

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    best_ic = sub["ic_mean_daily"].max()
    best_ic_text = f"{best_ic:+.4f}" if best_ic is not None else "n/a"
    # 显示文字：`{fam:20s}`　`{configs:3d}` 个配置　`{checkpoints:3d}` 个检查点　最佳 IC = `{best_ic_text}`
    print(
        f"  {fam:20s}  {configs:3d} configs  {checkpoints:3d} checkpoints  best IC={best_ic_text}"
    )

# %% [markdown]
# 统计各家族是否齐全，避免残缺的登记库悄悄成为模型排行榜。

# %%
EXPECTED_METRIC_FAMILIES = {"linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"}
missing = EXPECTED_METRIC_FAMILIES - set(families_present)
if missing:
    n_present = len(families_present)
    # 显示文字：警告：在 `{len(EXPECTED_METRIC_FAMILIES)}` 个预期预测或结构家族中仅有 `{n_present}` 个出现。缺少：`{', '.join(sorted(missing))}`
    print(
        f"\nWARNING: {n_present}/{len(EXPECTED_METRIC_FAMILIES)} predictive/structural "
        f"families present. Missing: {', '.join(sorted(missing))}"
    )
    # 显示文字：补齐缺失的模型族后，下文的建议可能会改变。
    print("  Recommendations below may change when missing families are added.")
else:
    # 显示文字：预测与结构模型覆盖完整，5 个指标家族全部存在。
    print("\nFull predictive/structural coverage: all 5 metric families present.")

# %%
# 各模型族的最佳模型
best_per_family = best_model_per_family_fast(all_metrics)

print("\nBest model per family:")
print(
    best_per_family.select(
        ["family", "config_name", "checkpoint_value", "ic_mean_daily", "ic_se_hac"]
    )
)

# %%
# 阶段 2a：从登记库加载逐折指标（快速路径，无需原始预测）
fold_metrics = load_fold_metrics_from_registry(CASE_STUDY, label=PRIMARY_LABEL)
if fold_metrics.height > 0:
    # 显示文字：登记库中的逐折指标：`{fold_metrics.height}` 条
    print(f"Fold metrics from registry: {fold_metrics.height} entries")
else:
    # 显示文字：没有 fold_metrics 表，将从原始预测计算
    print("No fold_metrics table - will compute from raw predictions")

# %%
# 阶段 2：仅为约 5 个最佳模型加载原始预测，不读取全部 47M+（4700 多万）条预测。
representative_preds = []

for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    preds = load_predictions(
        CASE_STUDY,
        prediction_hash=row["prediction_hash"],
        family=family,
        label=PRIMARY_LABEL,
        config_name=config,
        checkpoint_value=checkpoint,
    )
    if preds.height > 0:
        representative_preds.append(preds)
        # 显示文字：已加载 `{family}`/`{config}`：`{preds.height:,}` 条预测
        print(f"  Loaded {family}/{config}: {preds.height:,} predictions")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    # 显示文字：各模型族代表配置的预测总数：`{best_preds.height:,}`
    print(f"\nTotal representative predictions: {best_preds.height:,}")
else:
    best_preds = pl.DataFrame()
    # 显示文字：警告：未能加载任何原始预测
    print("WARNING: No raw predictions could be loaded")

# %%
# 用于时间线图的各折日期范围
if best_preds.height > 0:
    _date_dtype = best_preds[DATE_COL].dtype
    if _date_dtype == pl.String:
        _date_expr = pl.col(DATE_COL).str.to_datetime(strict=False).cast(pl.Date)
    else:
        _date_expr = pl.col(DATE_COL).cast(pl.Date)
    fold_ranges = (
        best_preds.filter(pl.col("fold_id").is_not_null())
        .with_columns(_date_expr)
        .group_by("fold_id")
        .agg(
            pl.col(DATE_COL).min().alias("val_start"),
            pl.col(DATE_COL).max().alias("val_end"),
        )
        .sort("fold_id")
    )

# %% [markdown]
# <a id="validation-outcomes-stop-before-the-holdout"></a>
#
# ### 验证结果的时间范围止于留出期开始之前

# %%
if best_preds.height > 0 and fold_ranges.height > 0:
    plot_cv_timeline(
        fold_ranges,
        n_splits,
        holdout_start,
        title="Every validation outcome ends before the 2021 holdout",
    )

# %% [markdown]
# 仅有 2 折时，交叉验证设计十分有限。第 0 折以前 2 年训练，在第 3 年验证；第 1 折扩展训练窗口，在更晚一年验证。从 2021 年起的留出期从不参加模型选择。
#
# 2 折不足以区分系统性表现与特定时期的好运。第 1 折有更多训练数据，但如果第 1 折恰好遇到有利于动量（或均值回归）的市场状态，就不能分开更多数据与有利行情的效果。这个限制适用于本笔记本的每项逐折结论。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了哪些模型？
#
# 比较结果之前，先界定哪些结果真正可比。并非所有模型家族都在所有标签上拟合，五个建模章节也提供不同性质的证据。第 11–13 章做预测，第 14 章提取潜在结构，第 15 章估计因果效应。单一排行榜会把对不同问题的答案放在一起比较。

# %%
# 覆盖图：模型族 × 标签 × 证据类型
EVIDENCE_TYPE = {
    "linear": "predictive",
    "gbm": "predictive",
    "tabular_dl": "predictive",
    "deep_learning": "predictive",
    "latent_factors": "structural",
    "causal_dml": "causal",
}
FAMILY_CHAPTER = {
    "linear": "Ch11",
    "gbm": "Ch12",
    "tabular_dl": "Ch12",
    "deep_learning": "Ch13",
    "latent_factors": "Ch14",
    "causal_dml": "Ch15",
}

coverage = (
    raw_metrics.group_by(["family", "label"])
    .agg(pl.col("config_name").n_unique().alias("n_configs"))
    .join(
        all_labels_metrics.group_by(["family", "label"]).agg(
            pl.col("ic_mean_daily").max().alias("best_ic")
        ),
        on=["family", "label"],
        how="left",
    )
    .with_columns(
        chapter=pl.col("family").replace(FAMILY_CHAPTER),
        evidence=pl.col("family").replace(EVIDENCE_TYPE),
    )
    .sort(["family", "label"])
)

# 显示文字：覆盖图：模型族 × 标签
print("Coverage Map: Families × Labels")
print(coverage.select(["chapter", "family", "label", "evidence", "n_configs", "best_ic"]))

# %%
# 主要标签的覆盖情况汇总
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
predictive_families = primary_coverage.filter(pl.col("evidence") == "predictive")[
    "family"
].to_list()
structural_families = primary_coverage.filter(pl.col("evidence") == "structural")[
    "family"
].to_list()
# 覆盖统计只计入能够解析的行。读者无法解析的登记记录不构成覆盖。如果仅凭这样一条记录就把 `causal_dml` 列为一个模型族，覆盖图便会列出一个第 7 节却不展示其证据的模型族。
_causal_db = CASE_DIR / "run_log" / "registry.db"
if _causal_db.exists():
    import sqlite3

    from case_studies.utils.registry.store import current_causal_identities

    # 在此沿读者实际使用的路径一次解析，并在下方第 7 节复用。否则两种检查会逐渐偏离：这里清点身份，证据区只查单个指标，同一行可能在这里算覆盖、在后文却被隐藏。`CausalResult.one` 遇到标签对应两个当前身份会拒绝，不从中任选。`.complete` 规定如何判断记录是否包含本次请求的全部结果，包括有要求时的反证检验。
    try:
        CAUSAL_RESULT = CausalResult.one(study, label=PRIMARY_LABEL)
        CAUSAL_REFUSAL = "" if CAUSAL_RESULT.complete else f"{CAUSAL_RESULT.hash} is incomplete"
    except ValueError as _causal_err:
        CAUSAL_RESULT, CAUSAL_REFUSAL = None, str(_causal_err)
    _causal_primary_count = 0 if CAUSAL_REFUSAL else 1
else:
    CAUSAL_RESULT, CAUSAL_REFUSAL = None, "no registry"
    _causal_primary_count = 0
causal_families = ["causal_dml"] if _causal_primary_count else []
all_labels = sorted(coverage["label"].unique().to_list())

# 显示文字：主要标签（`{PRIMARY_LABEL}`）：
print(f"\nPrimary label ({PRIMARY_LABEL}):")
# 显示文字：预测模型族：`{predictive_families}`
print(f"  Predictive families: {predictive_families}")
# 显示文字：结构模型族：`{structural_families or 'none'}`
print(f"  Structural families: {structural_families or 'none'}")
# 显示文字：因果模型族：`{causal_families or 'none'}`
print(f"  Causal families: {causal_families or 'none'}")
# 显示文字：已训练过的全部标签：`{all_labels}`
print(f"\nAll labels trained: {all_labels}")

# %% [markdown]
# 覆盖图显示训练范围不对称。只有 **GBM 与线性模型**在全部五种标签上训练。TabM 和第 13 章的时序模型只覆盖主要标签。潜在因子覆盖主要标签、10 日收益和风险调整收益。因果 DML 存储在自己的登记表内，留待第 7 节单独评估。
#
# 证据类型分别为 4 个预测家族（linear、GBM、tabular_dl、deep_learning）、1 个结构家族（latent_factors）与 1 个因果家族（causal_dml）。下一节的主要排名只比较主要标签上的预测家族，后文另设专节处理结构与因果证据。

# %% [markdown]
# <a id="3-primary-comparative-view"></a>
#
# ## 3. 主要比较
#
# 本节把信号基准检验与家族排名放在同一视角下。先看是否有模型优于线性基准，然后比较所有家族。

# %% [markdown]
# <a id="is-there-forecastable-signal"></a>
#
# ### 是否存在可预测的信号？
#
# 先建立基准再比较家族。用 48 个股票及期权特征做最简单的 OLS 线性回归，如果 IC 都为零或负值，说明这一横截面上的预测任务可能过于困难。标普 500 是最高效、研究最充分的股票池之一，本来就应预期信号很弱。

# %%
# 线性基准
linear_metrics = all_metrics.filter(pl.col("family") == "linear")
if linear_metrics.height > 0:
    for name in ["ols", "ridge_a0.001", "ridge_a0.01", "ridge"]:
        baseline = linear_metrics.filter(pl.col("config_name") == name)
        if baseline.height > 0:
            ic = baseline["ic_mean_daily"][0]
            se = baseline["ic_se_hac"][0]
            # 显示文字：线性基准（`{name}`）：
            print(f"Linear baseline ({name}):")
            # 显示文字：日度 IC 均值：`{ic:+.4f}`
            # 显示文字：日度 IC 均值：不可用
            print(f"  Daily IC mean: {ic:+.4f}" if ic is not None else "  Daily IC mean: n/a")
            if se is not None and se > 0:
                print(f"  HAC SE:        {se:.4f}")
                # 显示文字：HAC t 统计量：`{ic / se:.1f}`
                print(f"  HAC t-stat:    {ic / se:.1f}")
            break

# %%
# 完整排名（前 15 名）
# 显示文字：完整排名（`{all_metrics.height}` 个模型 × 检查点变体）：
print(f"\nFull ranking ({all_metrics.height} model × checkpoint variants):")
print(
    all_metrics.head(15).select(
        ["family", "config_name", "checkpoint_value", "ic_mean_daily", "ic_se_hac"]
    )
)

# %% [markdown]
# <a id="one-row-per-family-with-the-interval-beside-the-point-estimate"></a>
#
# ### 每个家族保留一行，区间与点估计并列
#
# 上方按配置和检查点排名，检查点多的家族可占许多行。这里每个家族只留 IC 最高的一行，并在点估计旁列出按两倍标准误构造的 HAC 区间。下文均以此比较为依据。
#
# 先读 `covers_zero` 这一列。若每个家族均为真，表示各点估计的排序缺乏推断支持，家族间差距小于任何单项估计的测量误差。本表如此排列，就是为了避免读者从这些数值硬排高下。

# %% tags=["results"]
family_leaders = (
    all_metrics.filter(pl.col("ic_mean_daily").is_not_null() & pl.col("ic_se_hac").is_not_null())
    .filter(pl.col("ic_se_hac") > 0)
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("family", maintain_order=True)
    .first()
    .select(
        "family",
        "config_name",
        "checkpoint_value",
        "ic_mean_daily",
        "ic_se_hac",
        t_hac=pl.col("ic_mean_daily") / pl.col("ic_se_hac"),
        ci_lo=pl.col("ic_mean_daily") - 1.96 * pl.col("ic_se_hac"),
        ci_hi=pl.col("ic_mean_daily") + 1.96 * pl.col("ic_se_hac"),
    )
    .with_columns(covers_zero=(pl.col("ci_lo") <= 0) & (pl.col("ci_hi") >= 0))
    .sort("ic_mean_daily", descending=True)
)
# 显示文字：参与比较的家族数：`{family_leaders.height}`
print(f"families compared: {family_leaders.height}")
# 显示文字：覆盖零的区间数：`{family_leaders.get_column('covers_zero').sum()}`
print(f"intervals covering zero: {family_leaders.get_column('covers_zero').sum()}")
family_leaders

# %% [markdown]
# **与各自估计精度相比，家族间差距很小。** 这是全书信息效率最高的股票池，`fwd_ret_5d` 回归目标尤其能体现这一点：点估计都彼此靠近，也靠近零，各区间高度重叠。
#
# 据此，以下解读需受约束。从区间高度重叠的点估计排出家族次序，只能反映这一特定样本抽到什么，不能作为有关家族优劣的证据。第 6 节对方向的重新定义，以及更长期限和风险调整目标，是用相同特征回答另一些问题，股票与期权特征集的价值应在那里检验。

# %% [markdown]
# <a id="which-model-families-extract-the-most-signal"></a>
#
# ### 哪些模型家族提取出的信号最多？
#
# 主要比较取各家族 IC 最高的配置，同时考察平均 IC 和 2 折之间的一致性。每个家族仅有 2 个数据点，统计结论必然有限。较广横截面可以提高每折内部 IC 估计的精度，但不能提高对其跨时间稳定性的判断能力。

# %%
# 阶段 2c：构建“折 × 家族”的 IC 矩阵，优先采用登记库逐折指标。
if fold_metrics.height > 0:
    # 快速路径：使用登记库预计算的逐折 IC
    _best_keys = best_per_family.select("prediction_hash")
    _fm = fold_metrics.join(
        _best_keys,
        on="prediction_hash",
        how="semi",
    )
    if "ic" in _fm.columns and _fm.height > 0:
        fold_ic = _fm.with_columns(
            (pl.col("family") + "/" + pl.col("config_name")).alias("model_label"),
            pl.col("ic").alias("ic_mean"),
        ).select(["model_label", "fold_id", "ic_mean"])
        # 显示文字：使用登记库 fold_metrics 中的 `{fold_ic.height}` 项逐折记录
        print(f"Using registry fold_metrics: {fold_ic.height} fold entries")
    else:
        fold_ic = (
            fold_performance_matrix(best_preds, date_col=DATE_COL)
            if best_preds.height > 0
            else pl.DataFrame()
        )
else:
    fold_ic = (
        fold_performance_matrix(best_preds, date_col=DATE_COL)
        if best_preds.height > 0
        else pl.DataFrame()
    )

# %% [markdown]
# <a id="fold-signs-vary-across-family-leaders"></a>
#
# ### 不同模型族的领先配置在各验证折上的 IC 符号不尽相同

# %%
if fold_ic.height > 0:
    positive_all_folds = (
        fold_ic.group_by("model_label")
        .agg((pl.col("ic_mean") > 0).all().alias("positive_all"))
        .filter(pl.col("positive_all"))["model_label"]
        .sort()
        .to_list()
    )
    fold_title = (
        f"{', '.join(label.split('/')[0] for label in positive_all_folds)} "
        "stay positive in both folds"
        if positive_all_folds
        else "No family leader stays positive in both validation folds"
    )
    model_labels, fold_cols, matrix = plot_fold_heatmap(
        fold_ic,
        title=fold_title,
    )
else:
    model_labels, fold_cols, matrix = [], [], np.array([])

# %%
# 各模型族的汇总统计量
if fold_ic.height > 0:
    family_stats = (
        fold_ic.group_by("model_label")
        .agg(
            pl.col("ic_mean").mean().alias("mean_ic"),
            pl.col("ic_mean").median().alias("median_ic"),
            pl.col("ic_mean").std().alias("std_ic"),
            pl.col("ic_mean").min().alias("worst_fold"),
            pl.col("ic_mean").max().alias("best_fold"),
            (pl.col("ic_mean") > 0).mean().alias("pct_positive"),
            pl.col("ic_mean").count().alias("n_folds"),
        )
        .sort("mean_ic", descending=True)
    )
    # 显示文字：模型族表现汇总：
    print("Family performance summary:")
    print(family_stats)

# %% [markdown]
# 热力图应与第 3 节的置信区间分层一起解读。目前五个家族领先者均已出现，包括检查点为空的 GBM 和线性模型记录。逐折离散反映出数据集中在零附近。广泛的横截面提高*每个折内部*的精度，但两折不能证明跨时间稳定。总体与第 3 节一致：对 `fwd_ret_5d` 使用 HAC 推断后，各家族中 IC 最高的配置均未表现出可置信的非零效果，不能把热力图解读为家族优势稳定的证据。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 时间稳定性
#
# 只有 2 折时，用四分位距宽度或双峰检测这类传统稳定性分析没有实际意义。仅含 2 个点的箱线图会退化。因此只看两个问题：(1) 各家族是否两折都为正？(2) 家族次序是否在两折之间改变？

# %% [markdown]
# <a id="two-folds-leave-family-rankings-fragile"></a>
#
# ### 仅有两折，家族排名很难稳定

# %%
if fold_ic.height > 0:
    plot_fold_boxplot(
        fold_ic,
        title="Two folds leave model-family rankings fragile",
    )

# %% [markdown]
# 只有两折，最高 IC 的各家族点估计又集中在零附近（第 3 节），所以箱线图信息很少。每个所谓的“分布”只有两个点，不同家族之间几乎完全重叠。五个家族中有四个领先者为正且聚在一起：`tabm_m` 为 0.0155，`pca` 为 0.0099，`lstm_h64` 为 0.0066，`leaves_7_mse` 为 0.0050；线性家族领先者 `enet_f0.08` 略低，为 -0.0022。在此标签上，没有家族在正式统计意义上证明了时间序列稳健性。第 3 节按日汇集、使用完整面板计算的 HAC 置信区间才是推断依据，不能以仅 2 个折汇总值的离散度代替。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 本节集中诊断信号结构、模型复杂度和特征重要性。三个问题值得区分：
#
# 1. **单调性**：预测分数较高的股票是否有较高的实际收益？单调关系支持模型具有排序能力。
# 2. **多样性**：不同家族的股票排名相似还是不同？低相关意味着集成可能有价值，高相关则意味着增加复杂度的边际收益下降。
# 3. **特征**：是什么输入驱动预测？期权衍生特征是否值得为数据付费？

# %%
# 为每个模型族的最佳模型计算预测分组的单调性
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    mask = pl.col("prediction_hash") == row["prediction_hash"]

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    buckets = prediction_bucket_monotonicity(model_preds, N_BUCKETS, DATE_COL)
    if buckets.height > 0:
        bucket_results[family] = buckets

# %% [markdown]
# <a id="tabm-has-the-largest-positive-bucket-spread"></a>
#
# ### TabM 的最高分组与最低分组之间的正收益率差最大

# %%
if bucket_results:
    unconditional_mean = best_preds["y_true"].mean() if best_preds.height > 0 else None
    plot_bucket_monotonicity(
        bucket_results,
        N_BUCKETS,
        unconditional_mean=unconditional_mean,
        cost_range=cost_range,
        title="TabM has the largest positive bucket spread",
    )

# %% [markdown]
# 十分位数组合图应与往返 6–20 个基点的成本范围同看。TabM 的最高组减最低组收益差为 27 个基点，LSTM 与 PCA 分别为 21 和 14 个基点，线性模型为 8 个基点。GBM 虽然平均 IC 为正，分组差却近乎持平，为 -2 个基点。按价差排序并不等于按 IC 排序：LSTM 按 IC 居第三，这里却排第二，这正是十分位价差能衡量而秩相关无法表达的方面。仅有两个验证折，这些毛价差用于诊断，不能视为交易获利的证据。它们再次印证第 3 节的判断：主要标签上的证据较弱，而且取决于从哪个角度衡量。

# %%
# 预测值的两两相关性
corr_matrix, corr_labels = (
    prediction_correlation_matrix(best_preds, date_col=DATE_COL, entity_col=ENTITY_COL)
    if best_preds.height > 0
    else (np.array([]), [])
)
if corr_matrix.size > 0 and len(corr_labels) >= 2:
    off_diagonal = corr_matrix[np.triu_indices(len(corr_labels), k=1)]
    # 显示文字：逐日横截面两两秩相关：均值=`{off_diagonal.mean():.2f}`，范围=[`{off_diagonal.min():.2f}`，`{off_diagonal.max():.2f}`]
    print(
        f"Daily cross-sectional pairwise rank correlation: mean={off_diagonal.mean():.2f}, "
        f"range=[{off_diagonal.min():.2f}, {off_diagonal.max():.2f}]"
    )

# %% [markdown]
# <a id="model-rankings-share-limited-common-signal"></a>
#
# ### 各模型排名共享的信号有限

# %%
if corr_matrix.size > 0 and len(corr_labels) >= 2:
    plot_correlation_matrix(
        corr_matrix,
        corr_labels,
        title="Model rankings share limited common signal",
    )

# %% [markdown]
# 在每个决策时点的横截面内计算预测排名的两两相关系数，再沿时间取平均，这与横截面排序任务一致。各模型族给出的排名并不重复，不过 GBM 与线性模型的排名有中等程度的相似性。由于在 `fwd_ret_5d` 上没有任何模型族的估计得到置信区间支持，实际应将这种集合理解为“彼此正交的弱信号的集成”，而非“强而多样的信号的集成”。不同模型族在不同标签上各有得到置信区间支持的点估计，因此，这一结果对第 6 节按标签分配模型的意义，大于对第 3 节统一取平均的意义。在这组股票波动率、期权隐含波动率曲面、动量及期限结构特征上，结构模型与监督模型的排名存在差异。这与两者采用不同提取机制的解释一致：自编码器通过因子旋转提取结构，监督模型直接将特征映射到收益，两种机制给出了确实不同的排名。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 额外增加模型复杂度有多大帮助？
#
# 对于有检查点数据的模型，我们观察验证 IC 如何随训练推进而变化，据此辨认边际收益何时开始递减，以及增加训练轮次是否导致过拟合。

# %%
# 从预计算指标读取学习曲线（快速路径）
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
if cp_data.height > 0:
    _curve_configs = (
        cp_data.group_by(["family", "config_name"])
        .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
        .filter(pl.col("n_cp") > 1)
        .select("family", "config_name")
    )
    cp_data = cp_data.join(_curve_configs, on=["family", "config_name"], how="semi")
    cp_families = sorted(cp_data["family"].unique().to_list())
else:
    cp_families = []

# 显示文字：提供检查点数据的模型族：`{cp_families}`
print(f"Families with checkpoint data: {cp_families}")

# %% [markdown]
# <a id="checkpoint-sensitivity-differs-across-families"></a>
#
# ### 各家族对检查点的敏感性不同

# %%
if cp_families:
    plot_learning_curves(
        cp_data,
        cp_families,
        titles={family: f"{family} IC across the published checkpoints" for family in cp_families},
    )

# %% [markdown]
# 学习曲线显示会发布逐检查点指标的家族如何优化。最高的逐日汇集 IC 也集中在窄范围（第 3 节），所以曲线绝对高度很小，更有信息的是*形状*：
#
# - **潜在因子**：在较广面板上，IC 在各检查点间振荡；检查点选择不稳，较晚轮次的上限接近较早轮次的最佳值。
# - **表格深度学习（TabM）**：请直接从曲线读训练轮次计划。`08_tabular_dl` 会在声明的间隔上发布预设的全部训练轮次；各配置最高 IC 所在的检查点会随计划变化，把某个轮次写死在说明里就可能描述已不再运行的网格。
#
# 当前 GBM 和第 13 章的每个配置仅保留一个选定检查点，本笔记本不会把不同配置或不同执行中的检查点拼接成虚假的学习曲线；精确对应某次运行的检查点证据见各自训练笔记本。
#
# 总体上，没有家族通过增加晚期检查点的容量，在 `fwd_ret_5d` 上得到有置信区间支持的非零估计。因此，本案例的深度模型适合考虑早停。

# %% [markdown]
# <a id="which-features-drive-the-forecasts"></a>
#
# ### 哪些特征驱动预测？
#
# 特征重要性是本案例最值得关注的小节。核心问题是：隐含波动率、偏斜、期限结构、看跌与看涨期权比率等期权衍生特征是否位列主要预测变量，还是传统股票动量及波动率特征占据主导？若期权特征连排名都不靠前，昂贵的期权数据就看不出增量价值。

# %%
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)
importance_rows = []
merged = pl.DataFrame()

if gbm_importance is None:
    # 显示文字：没有可用的 GBM 提升器文件，改算特征与预测值的相关性……
    print("No GBM booster files available. Computing feature-prediction correlation as fallback...")
    features_path = CASE_DIR / "features" / "financial.parquet"
    if features_path.exists() and best_preds.height > 0:
        features_df = pl.read_parquet(features_path)
        feat_cols = [c for c in features_df.columns if c not in [DATE_COL, ENTITY_COL]]
        linear_preds = best_preds.filter(pl.col("family") == "linear")
        if linear_preds.height > 0:
            left_dtype = linear_preds[DATE_COL].dtype
            right_dtype = features_df[DATE_COL].dtype
            if left_dtype != right_dtype:
                target = pl.Datetime("ms")
                linear_preds = linear_preds.with_columns(pl.col(DATE_COL).cast(target))
                features_df = features_df.with_columns(pl.col(DATE_COL).cast(target))
            merged = linear_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

# %% [markdown]
# 若无法取得提升树的增益数据，改用各折内特征与所选线性模型预测得分的 Spearman 相关性给特征排序。

# %%
if gbm_importance is None and merged.height > 0:
    from scipy.stats import spearmanr

    for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
        fold_data = merged.filter(pl.col("fold_id") == fold)
        for feature in feat_cols:
            values = fold_data[[feature, "y_score"]].drop_nulls()
            if values.height <= 50:
                continue
            correlation, _ = spearmanr(values[feature].to_numpy(), values["y_score"].to_numpy())
            importance_rows.append(
                {
                    "config_name": "linear",
                    "fold_id": int(fold),
                    "feature": feature,
                    "importance": abs(float(correlation)),
                }
            )

# %% [markdown]
# 使用回退方法时，先在每一折内归一化，再保留反复出现最频繁的特征，使原始尺度不同的折也能比较。

# %%
if importance_rows:
    gbm_importance = pl.DataFrame(importance_rows).with_columns(
        (pl.col("importance") / pl.col("importance").max().over(["config_name", "fold_id"])).alias(
            "importance_norm"
        )
    )
    top_features = (
        gbm_importance.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_imp"))
        .sort("mean_imp", descending=True)
        .head(TOP_N_FEATURES)["feature"]
        .to_list()
    )
    gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))
    # 显示文字：已计算 `{len(top_features)}` 个特征在 `{merged['fold_id'].n_unique()}` 个折中的特征－得分相关性
    print(
        f"Computed feature-score correlation for {len(top_features)} features "
        f"across {merged['fold_id'].n_unique()} folds"
    )

if gbm_importance is not None and gbm_importance.height > 0:
    _n_importance_features = gbm_importance["feature"].n_unique()
    _n_importance_folds = gbm_importance["fold_id"].n_unique()
    # 显示文字：特征重要性：`{_n_importance_features}` 个特征 × `{_n_importance_folds}` 折
    print(f"Feature importance: {_n_importance_features} features × {_n_importance_folds} folds")
else:
    # 显示文字：没有可用的特征重要性数据。
    print("Feature importance data not available.")

# %% [markdown]
# <a id="term-structure-slope-is-the-most-stable-feature"></a>
#
# ### 期限结构斜率是最稳定的特征

# %%
if gbm_importance is not None and gbm_importance.height > 0:
    plot_feature_importance_heatmap(
        gbm_importance,
        TOP_N_FEATURES,
        title="Term-structure slope is the most stable feature",
    )

    # 期权特征与股票特征的构成
    option_keywords = [
        "put_call",
        "skew_rr",
        "vega",
        "theta",
        "delta",
        "gamma",
        "term_struct",
        "term_slope",
        "term_ratio",
        "ivrv",
        "implied",
        "oi_",
        "open_interest",
        "option",
    ]
    all_top_features = (
        gbm_importance.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_imp"))
        .sort("mean_imp", descending=True)
        .head(TOP_N_FEATURES)["feature"]
        .to_list()
    )
    opt_in_top = [
        f
        for f in all_top_features
        if f.lower().startswith(("iv_", "ivrv_")) or any(kw in f.lower() for kw in option_keywords)
    ]
    eq_in_top = [f for f in all_top_features if f not in opt_in_top]
    # 显示文字：前 `{TOP_N_FEATURES}` 个特征中，期权衍生特征有 `{len(opt_in_top)}` 个：`{opt_in_top}`
    print(f"\nOption-derived features in top {TOP_N_FEATURES}: {len(opt_in_top)} - {opt_in_top}")
    # 显示文字：前 `{TOP_N_FEATURES}` 个特征中，股票特征有 `{len(eq_in_top)}` 个：`{eq_in_top}`
    print(f"Equity features in top {TOP_N_FEATURES}: {len(eq_in_top)} - {eq_in_top}")

# %% [markdown]
# **股票特征在靠前的名额中略占多数。** 前 15 项中，八项来自股票，七项来自期权。后者包括五项隐含波动率水平（7、30、90 天期以及 25 Delta 看跌和看涨两翼）、30 天期平值隐含波动率在 252 日窗口的 z 分数，以及平值期限比率。八项股票特征是 20 日及 63 日已实现波动率、Garman–Klass 波动率、63 日、126 日与 252 日动量，以及风险调整和跳过最近时段的动量变体。
#
# 在至少四分之三的折中维持前 5 名的，只有 `iv_30_put_25d` 和 `rv_63`。样本只有两折，因此关于持续性的证据很弱。下文据此衡量特征来源的广度，不把结果当成稳固的排序。
#
# 特征重要性呈现出几层含义：
#
# 1. **两类特征中均由波动率占主导**：股票端的已实现波动率和期权端的隐含波动率都是较强的单项预测变量，信号的核心与标的所处波动状态有关。
# 2. **期权特征拓宽了输入来源**：前 15 项占七席，表明预测确实用到期权曲面；但重要性排名不是消融实验，无法识别增量价值。
# 3. **IV-RV 差未上榜**：尽管 ivrv_spread 在理论上或许最值得研究，它没有进入前 15。这可能反映个股层面噪声较大。
# 4. **动量居于次要地位**：63、126 与 252 日动量及 `mom_skip_recent` 都有出现，但均未居首。这提示，在标普 500 每周选股中，单纯价格动量可能不及波动状态重要。
#
# 从特征层面看，股票与期权的联合结构仍值得检验。但这一结果不能解释主要标签上各模型家族的优劣：PCA 是该标签上的潜在因子领先者，而所有家族领先者的置信区间都仍包含零。

# %% [markdown]
# <a id="6-heterogeneity-labels-horizons-and-regimes"></a>
#
# ## 6. 异质性：标签、期限与市场状态
#
# 信号强度可能因预测目标、预测期限及市场状态而异。本节逐项检查这三个维度。

# %% [markdown]
# <a id="multi-label-comparison"></a>
#
# ### 多标签比较
#
# 本案例训练了五个标签：主要的 `fwd_ret_5d`（周度收益回归）、更长期限的回归 `fwd_ret_10d`、风险调整收益 `fwd_ret_risk_adj_5d`，以及两个方向分类变体 `fwd_dir_5d` 和 `fwd_dir_10d`。下方森林图为每个标签、每个家族 IC 最高的配置绘出点估计及 HAC 区间。标为“无运行”的格子表示该家族从未在此标签上训练，这种覆盖缺口本身也是诊断信息。

# %%
multi_rows = []
for lbl in [PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL]:
    lbl_metrics = all_labels_metrics.filter(pl.col("label") == lbl)
    for fam in lbl_metrics["family"].unique().to_list():
        fam_data = lbl_metrics.filter(pl.col("family") == fam)
        rank1 = fam_data.sort("ic_mean_daily", descending=True, nulls_last=True).head(1)
        if rank1.height == 0:
            continue
        r = rank1.row(0, named=True)
        if r.get("ic_mean_daily") is None:
            continue
        multi_rows.append(
            {
                "label": lbl,
                "family": fam,
                "config_name": r["config_name"],
                "ic_mean_daily": r["ic_mean_daily"],
                "ic_ci_lo": r.get("ic_ci_lo"),
                "ic_ci_hi": r.get("ic_ci_hi"),
                "ic_t_hac": r.get("ic_t_hac"),
            }
        )

multi_label_df = pl.DataFrame(multi_rows)
multi_label_df

# %%
plot_label_horizon_forest(
    multi_label_df,
    families=["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors", "causal_dml"],
    labels=[PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL],
    label_display={
        "fwd_ret_5d": "fwd_ret_5d (weekly, primary)",
        "fwd_ret_10d": "fwd_ret_10d (biweekly)",
        "fwd_ret_risk_adj_5d": "fwd_ret_risk_adj_5d (vol-scaled)",
        "fwd_dir_5d": "fwd_dir_5d (binary direction, weekly)",
        "fwd_dir_10d": "fwd_dir_10d (binary direction, biweekly)",
    },
    title="Where each family lands, one panel per label",
)

# %% [markdown]
# 各标签的覆盖并不均匀。在主要标签 `fwd_ret_5d` 上，五个预测和结构模型族都有登记记录，因果 DML 也有一项针对主要标签的估计，在第 7 节单独展示。在 `fwd_ret_10d` 和 `fwd_ret_risk_adj_5d` 上，只有线性模型、GBM 和潜在因子模型有运行记录，TabM、第 13 章的深度模型及 causal_dml 均缺席。在两个方向标签上，只有线性模型和 GBM 有运行记录，深度模型族和潜在因子模型均未针对这两个二元目标重新训练。Causal_dml 在这些标签上同样留白，因为该模型族只在主要标签上估计过一个平均处理效应（ATE）。
#
# **读图时应看哪些区间排除零，不要按点估计的高低判断证据强弱。** 第 3 节中，主要标签上每个模型族的区间都包含零，其他回归标签则未必如此。如果某个区间排除零，这就是本笔记本对预测目标所能给出的最强证据。下表直接统计排除零的区间数，无须目测。
#
# 图中还有两点值得注意。**领先的模型族会随目标变化**：在一个标签上领先的模型族，换一个标签未必仍然领先。这样的变化为按标签选择模型提供了依据，不能据此断定某个模型族普遍占优。**将目标改为预测方向，是另一个问题**：改为预测收益的正负，就改变了预测任务。在某些案例中，一个模型族在回归任务上的估计与零无法区分，改为预测方向后却能检出信号。本案例是否如此，可以从图中判断。

# %% [markdown]
# <a id="regime-sensitivity"></a>
#
# ### 对市场状态的敏感性
#
# 标普 500 股票与期权案例有一个自然的状态变量：VIX，或其代理——横截面收益离散度。本节的假设是，高波动时期隐含波动率曲面包含更多未来收益信息，期权特征应更有预测价值；低波动环境中，期权便宜、隐含波动率曲面平坦，期权数据提供的增量信号则减弱。

# %%
# 计算各市场状态下的条件 IC
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    mask = pl.col("prediction_hash") == row["prediction_hash"]

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_ic = regime_ic.with_columns(pl.lit(family).alias("family"))
        regime_results.append(regime_ic)

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="model-performance-changes-sign-across-volatility-regimes"></a>
#
# ### 波动率状态变化时，模型的 IC 会变号

# %%
if regime_df.height > 0:
    plot_regime_bars(
        regime_df,
        title="Model performance changes sign across volatility regimes",
    )

# %% [markdown]
# **先看不同家族朝同一方向变化，还是向相反方向移动。** 本节的前提是，在隐含波动率曲面信息更丰富时，期权特征应更有用；若此假设成立，大部分家族在高波动组应有所改善。如果不同家族反向变号，更合理的解读是静态家族排名欠稳，而非已经找到按市场状态择时的依据。
#
# 不论出现哪种结果，都有同一限制：仅两个验证折，再拆成波动率组，每组的日期很少。因此变号不足以支持根据市场状态给策略加权。这个现象值得测量，但不宜作为交易依据。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构性证据与因果证据
#
# 并非每个建模章节都提供可比的预测分数。第 14 章的潜在因子方法提取结构，第 15 章的因果 DML 估计处理效应。它们的证据需要分别呈现。

# %% [markdown]
# <a id="latent-factors-ch14"></a>
#
# ### 潜在因子（第 14 章）
#
# 五种潜在因子模型均已在配置的标普 500 股票与期权名单上训练。验证横截面广、期权隐含特征丰富，使这里成为全书对潜在因子最有信息量的案例。在主要标签上，即使监督模型的 IC 区间跨过零，结构变体仍提取到了稳定的因子结构；在 10 日与波动率标准化的收益标签上，区间均达到可信门槛（见第 6 节，两项均为 PCA）。

# %%
# `load_fold_extras` 读取 `run_log/training/<training_hash>/fold_extras.json`，所以输入必须是训练哈希。若误传估计器名称，就会解析到永不存在的目录，所有查询均返回 None。过滤后字典为空，下方每个 `if "<model>" in
# lf_extras` 分支都会默默不打印任何内容，而旁边的文字依然在描述本不存在的图。由于有些模型本来就不保存附加诊断，找不到文件是合法结果，因此不会抛错。
#
# 哈希必须来自已发布的成员。登记库里有 44 次潜在因子训练，全部写有逐折附加诊断；若只按估计器名称任取一次，就可能把已退役拟合的诊断放在当前拟合的评分旁。`_declared` 是各模型当前生效的总体，与上文排行榜的集合一致；实际选择的成员就是概要中打印其 IC 的那一项。
lf_models = ["pca", "ipca", "cae", "sdf", "sae"]


def _published_training_hash(model: str) -> str | None:
    # 中文说明
    # ``model`` 已发布成员中，得分最高者对应的训练运行。
    """The training run behind the best-scoring published member of ``model``."""
    members = _declared.get(model) if _declared else None
    if not members:
        return None
    scored = raw_metrics.filter(
        pl.col("prediction_hash").is_in(list(members)), pl.col("label") == PRIMARY_LABEL
    ).sort("ic_mean_daily", descending=True, nulls_last=True)
    if scored.height == 0:
        return None
    best = scored.row(0, named=True)["prediction_hash"]
    with sqlite3.connect(CASE_DIR / "run_log" / "registry.db") as _db:
        found = _db.execute(
            "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?", (best,)
        ).fetchone()
    return found[0] if found else None


lf_training = {m: _published_training_hash(m) for m in lf_models}
lf_extras = {m: load_fold_extras(CASE_STUDY, h) for m, h in lf_training.items() if h}
lf_extras = {m: e for m, e in lf_extras.items() if e is not None}
_lf_silent = sorted(m for m in lf_models if m not in lf_extras)
if _lf_silent:
    # 明确指出缺失的模型及原因，避免只留一幅空图。若某模型的附加数据无法读取，下方就没有它的诊断，读者应知道原因。
    # 显示文字：以下模型没有可用的逐折附加数据：
    print(
        "No fold extras for: "
        + ", ".join(f"{m} (training {lf_training[m] or 'unresolved'})" for m in _lf_silent)
    )

# 从登记库打印 IC 汇总
lf_metrics = all_labels_metrics.filter(
    pl.col("family") == "latent_factors", pl.col("label") == PRIMARY_LABEL
)
if lf_metrics.height > 0:
    lf_best = (
        lf_metrics.group_by("config_name")
        .agg(ic=pl.col("ic_mean_daily").max())
        .sort("ic", descending=True)
    )
    # 显示文字：潜在因子模型在 `{PRIMARY_LABEL}` 上的 IC：
    print(f"Latent factor IC on {PRIMARY_LABEL}:")
    for row in lf_best.iter_rows(named=True):
        print(f"  {row['config_name']:6s}: {row['ic']:+.4f}")

    # 并列显示最佳监督模型，便于对照
    sup_metrics = all_labels_metrics.filter(
        pl.col("family").is_in(["linear", "gbm", "tabular_dl", "deep_learning"]),
        pl.col("label") == PRIMARY_LABEL,
    )
    if sup_metrics.height > 0:
        sup_best = sup_metrics.sort("ic_mean_daily", descending=True).head(1)
        # 显示文字：最佳监督模型：`{sup_best['family'][0]}`，IC=`{sup_best['ic_mean_daily'][0]:+.4f}`
        print(f"\nBest supervised: {sup_best['family'][0]} IC={sup_best['ic_mean_daily'][0]:+.4f}")

# 显示文字：可用的逐折补充结果：`{list(lf_extras.keys())}`
print(f"\nFold extras available: {list(lf_extras.keys())}")

# %% [markdown]
# <a id="pca-variance-decomposition"></a>
#
# #### PCA 方差分解

# %%
if "pca" in lf_extras:
    var_ratios = [e["explained_variance_ratio"] for e in lf_extras["pca"]]
    mean_var = np.mean(var_ratios, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], layout="tight")
    axes[0].bar(range(1, len(mean_var) + 1), mean_var, color=COLORS["blue"])
    axes[0].set_xlabel("Component")
    # 显示文字：解释方差占比
    axes[0].set_ylabel("Variance Explained")
    # 显示文字：各成分的方差
    axes[0].set_title("Component variance", loc="left")

    axes[1].plot(range(1, len(mean_var) + 1), np.cumsum(mean_var), marker="o", color=COLORS["blue"])
    axes[1].set_xlabel("Components")
    # 显示文字：累计解释方差
    axes[1].set_ylabel("Cumulative Variance")
    axes[1].set_title("Cumulative variance", loc="left")
    axes[1].axhline(0.5, ls="--", color=COLORS["neutral"], alpha=0.5)
    # 显示文字：保留的因子能解释多少验证期方差
    fig.suptitle(
        "How much of the validation variance the retained factors account for",
        x=0.02,
        ha="left",
        fontweight="semibold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    # 显示文字：左右两图。左图为每个保留主成分画一个条形，高度为该成分解释的验证期方差占比，在各折取平均。右图从左向右累计这些占比，以带标记的线表示，并画出二分之一处的虚线参照线。
    show_with_alt(
        fig,
        "Two panels. Left: a bar per retained principal component, height the share of "
        "validation variance that component explains, averaged over folds. Right: the same "
        "shares accumulated left to right as a line with a marker per component, against a "
        "dashed reference line at one half.",
    )

# %% [markdown]
# **解释**：碎石图展示在广阔的股票与期权联合验证横截面中，方差如何集中在主成分上。初段迅速下降说明少数因子占主导，符合已有大量研究记录的标普 500 收益因子结构。累计曲线表明在这一联合特征空间中，需要多少成分才能解释大部分横截面变化。

# %% [markdown]
# <a id="ipca-characteristic-loadings-gamma-matrix"></a>
#
# #### IPCA 特征载荷（$\Gamma$ 矩阵）
#
# $\Gamma$ 矩阵把 48 个股票与期权特征映射为潜在因子载荷。若隐含波动率、偏斜和期限结构等期权隐含特征具有较大载荷，说明模型可能抓住了依赖波动状态的因子结构。

# %%
if "ipca" in lf_extras:
    last_fold = lf_extras["ipca"][-1]
    if "Gamma" in last_fold:
        Gamma = np.array(last_fold["Gamma"])
        n_chars, n_factors = Gamma.shape

        # 加载特征名称
        feat_names = []
        for fname in ["financial.parquet", "model_based.parquet"]:
            fpath = CASE_DIR / "features" / fname
            if fpath.exists():
                cols = pl.scan_parquet(fpath).collect_schema().names()
                feat_names.extend(
                    c
                    for c in cols
                    if c not in {"symbol", "timestamp", "date", "asset"}
                    and not c.startswith("fwd_")
                )

        # 每个因子上载荷绝对值最大的 10 项特征
        n_top = min(10, n_chars)
        panel_count = min(3, n_factors)
        size_key = {1: "single_tall", 2: "dual_h_tall", 3: "triple_h_tall"}[panel_count]
        fig, axes = plt.subplots(1, panel_count, figsize=FIGSIZE[size_key], layout="tight")
        if panel_count == 1:
            axes = [axes]
        for k, ax in enumerate(axes):
            col = Gamma[:, k]
            top_idx = np.argsort(np.abs(col))[-n_top:][::-1]
            labels = [feat_names[i][:25] if i < len(feat_names) else f"feat_{i}" for i in top_idx]
            vals = col[top_idx]
            colors = [COLORS["blue"] if v > 0 else COLORS["negative"] for v in vals]
            ax.barh(range(n_top), vals, color=colors)
            ax.set_yticks(range(n_top))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_title(f"Factor {k + 1}")
            ax.invert_yaxis()
        # 显示文字：IPCA：各因子的主要特征
        fig.suptitle("IPCA: Top Characteristics per Factor")
        fig.tight_layout()
        # 显示文字：每个 IPCA 因子对应一幅水平条形图，列出在该因子上绝对载荷最大的特征，上方条形最长；正载荷为蓝色，负载荷为红色。
        show_with_alt(
            fig,
            "One horizontal bar panel per IPCA factor. Each panel lists the characteristics "
            "with the largest absolute loading on that factor, longest at the top, drawn blue "
            "where the loading is positive and red where it is negative.",
        )

# %% [markdown]
# **解释**：$\Gamma$ 矩阵表明 48 个特征中哪些驱动随时间变化的因子载荷。若隐含波动率水平、偏斜及期限结构等期权特征突出，说明 IPCA 抓住了由波动状态驱动的因子轮动：载荷随隐含波动率曲面变化，形成的因子因而不同于 PCA 的固定成分。

# %% [markdown]
# <a id="cae--sae-training-convergence"></a>
#
# #### CAE 与 SAE 的训练收敛
#
# 在标普 500 股票与期权面板上，CAE 和 SAE 在配置的训练轮次内逐渐收敛；但本例的逐折 IC 轨迹并非单调变化（见第 5 节的学习曲线）。下方损失曲线用于检查不同折的优化过程是否稳定，以分清“优化器没有收敛”和“优化器已收敛，但 IC 在折间波动”。

# %%
for model_name in ["cae", "sae"]:
    if model_name not in lf_extras:
        continue
    loss_curves = []
    for fold in lf_extras[model_name]:
        losses = fold.get("epoch_losses", {})
        if losses:
            epochs = sorted(int(k) for k in losses)
            loss_curves.append((fold["fold_id"], epochs, [losses[str(e)] for e in epochs]))
    if not loss_curves:
        continue
    fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
    for fold_id, epochs, values in loss_curves:
        ax.plot(epochs, values, alpha=0.6, label=f"Fold {fold_id}")
    ax.set_xlabel("Epoch")
    # 显示文字：损失
    ax.set_ylabel("Loss")
    # 显示文字：`{model_name.upper()}` 的损失在可用的各折上收敛
    ax.set_title(f"{model_name.upper()} loss converges across available folds", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    # 显示文字：每个前向滚动折一条线，纵轴为训练损失，横轴为训练轮次，图例标出各折名称。
    show_with_alt(
        fig,
        "One line per walk-forward fold, training loss on the vertical axis against epoch on "
        "the horizontal, with a legend naming the folds.",
    )

# %% [markdown]
# **解释**：只要有损失历史，曲线就能展示自编码器架构的收敛情况。平滑、单调下降通常表示横截面因子结构的学习较稳定；若损失不规则或非单调，则可能对该大股票池中的小批量样本构成敏感，这与上方 IC 学习曲线中观察到的检查点脆弱性一致。

# %% [markdown]
# <a id="sdf-sharpe-ratios"></a>
#
# #### SDF 夏普比率

# %%
if "sdf" in lf_extras:
    sharpes = [e.get("sdf_sharpe", None) for e in lf_extras["sdf"]]
    sharpes = [s for s in sharpes if s is not None]
    if sharpes:
        # 显示文字：各折 SDF 夏普比率：均值=`{np.mean(sharpes):.3f}`，标准差=`{np.std(sharpes):.3f}`
        print(f"SDF Sharpe across folds: mean={np.mean(sharpes):.3f}, std={np.std(sharpes):.3f}")
        print(f"  Range: [{min(sharpes):.3f}, {max(sharpes):.3f}]")

# %% [markdown]
# **解释**：SDF 夏普比率衡量定价核对横截面的定价能力。SDF 以最小化定价误差为目标，与 IC 衡量的横截面排序目标不同。因而 `fwd_ret_5d` 上 SDF 的预测 IC（见上方潜在因子 IC 汇总）弱于其样本内因子夏普比率，是预期中的形态。即便排序 IC 很小，定价核视角仍对第 14 章的无套利分解练习有用。

# %% [markdown]
# <a id="causal-dml-ch15"></a>
#
# ### 因果 DML（第 15 章）

# %%
# 从专门的登记表载入主要标签的因果 DML 证据。
#
# `causal_runs` 以 `causal_hash` 为键，身份包含分折与安慰剂的划分方式、种子、期限、行数上限及开发期截止日。因此用不同设计重跑因果笔记本，会为同一标签写入*第二*行，并不替代第一行。如果只按 `label` 选择，就可能列出两项无法区分的估计，甚至把已被替代的运行也计入某道门槛，尽管当前声明的运行并未通过。`current_causal_identities` 是读者实际使用的解析规则，只保留当前身份版本、层级匹配且未被替代的行，此处据此过滤。
#
# 对解析不到结果的行明确报告。通过 `register_causal_run` 写出的记录没有 `identity_version`；虽能进入表中，却没有任何读者调用可解析到它。若以此作为案例的因果证据，就会使读者以为能查到一个解析器实际并不返回的结果。
import json as _json
import sqlite3

from case_studies.utils.registry.store import IDENTITY_VERSION as CAUSAL_IDENTITY_VERSION
from case_studies.utils.registry.store import current_causal_identities
from case_studies.utils.warning_policy import apply_notebook_warning_policy

apply_notebook_warning_policy()

_db_path = CASE_DIR / "run_log" / "registry.db"
causal_rows = []
causal_unresolvable = []
if _db_path.exists():
    with sqlite3.connect(_db_path) as _con:
        _resolvable = set(current_causal_identities(_con, label=PRIMARY_LABEL))
        _cur = _con.execute(
            "SELECT causal_hash, label, treatment, dml_effect, dml_se_hac, p_value_hac, "
            "naive_effect, confounding_bias_pct, refutation_p, n_obs, embargo, "
            "confounders_json, spec_json, supersedes_hash "
            "FROM causal_runs WHERE label = ? ORDER BY causal_hash",
            (PRIMARY_LABEL,),
        )
        _fetched = _cur.fetchall()
        _cols = [c[0] for c in _cur.description]
        # 列出每条替代记录停用的哈希，使已退役的行能被正确标为退役，而不会被说成缺少身份标记。
        _retired_by = {
            dict(zip(_cols, row))["supersedes_hash"]: dict(zip(_cols, row))["causal_hash"]
            for row in _fetched
            if dict(zip(_cols, row))["supersedes_hash"]
        }
        for row in _fetched:
            d = dict(zip(_cols, row))
            _spec_json, _supersedes = d.pop("spec_json"), d.pop("supersedes_hash")
            d["confounders"] = _json.loads(d.pop("confounders_json"))
            if d["causal_hash"] in _resolvable:
                causal_rows.append(d)
            else:
                causal_unresolvable.append((d["causal_hash"], _spec_json, _supersedes))

# 属于 `current_causal_identities` 是必要条件，却不充分。读者实际调用 `CausalResult.one`，仅当该标签恰好有一个当前身份时才能解析；有歧义就拒绝，不在候选间任选。返回的结果自身还须满足 `complete` 约定。若有两个当前身份，下表会出现两项无从区分的估计，门槛计数也会按两条计算；若记录不完整，也可能被算成因果覆盖。单靠成员检查无法发现这两类问题，因此这里同样执行读者实际使用的解析。上方覆盖图也取自同一次解析，两处不会不一致。
if CAUSAL_REFUSAL or CAUSAL_RESULT is None:
    causal_rows = []
else:
    causal_rows = [row for row in causal_rows if row["causal_hash"] == CAUSAL_RESULT.hash]
if CAUSAL_REFUSAL:
    # 显示文字：未报告因果证据：`{CAUSAL_REFUSAL}`
    print(f"No causal evidence is reported: {CAUSAL_REFUSAL}")

if causal_unresolvable:
    # 逐项说明为何排除，避免所有记录共用一句原因。`current_causal_identities` 剔除行有三种原因，处理方式不同：身份版本过旧，需要将笔记本切换至解析器；预览行对标准读取本来就不可见，无须处理；已被替代的行是后续运行刻意取代的退役证据。混为一谈会让读者修复本来没有问题的地方。
    _why = []
    for _hash, _spec_json, _supersedes in causal_unresolvable:
        _spec = _json.loads(_spec_json or "{}")
        if _hash in _retired_by:
            _why.append(f"{_hash}: superseded by {_retired_by[_hash]}")
        elif _spec.get("identity_version") != CAUSAL_IDENTITY_VERSION:
            _why.append(
                f"{_hash}: identity version {_spec.get('identity_version') or 'absent'}, "
                f"not {CAUSAL_IDENTITY_VERSION} - registered through `register_causal_run`, "
                "which cannot stamp one"
            )
        elif str(_spec.get("execution_tier", "canonical")) != "canonical":
            _why.append(f"{_hash}: {_spec.get('execution_tier')} tier, not canonical")
        else:
            _why.append(f"{_hash}: excluded by the resolver for a reason not classified here")
    # 显示文字：`{PRIMARY_LABEL}` 有 `{len(causal_unresolvable)}` 条因果记录无法解析，故下文不予报告。
    print(
        f"{len(causal_unresolvable)} causal row(s) for {PRIMARY_LABEL} do not resolve and are "
        "not reported below. " + "; ".join(_why) + "."
    )


def _fmt(val, spec):
    return format(val, spec) if val is not None else "n/a"


if causal_rows:
    # 显示文字：因果 DML：共 `{len(causal_rows)}` 次运行：
    print(f"Causal DML - {len(causal_rows)} run(s):")
    for r in causal_rows:
        ate = r["dml_effect"]
        se = r["dml_se_hac"]
        t = ate / se if (ate is not None and se) else None
        # 显示文字：`{r['label']:14s}` 处理=`{r['treatment']:24s}`，ATE=`{_fmt(ate, '+.6f')}`，SE_HAC=`{_fmt(se, '.6f')}`，t=`{_fmt(t, '+.2f')}`，p=`{_fmt(r['p_value_hac'], '.3g')}`，bias%=`{_fmt(r['confounding_bias_pct'], '+.1f')}`，refutation_p=`{_fmt(r['refutation_p'], '.2f')}`
        print(
            f"  {r['label']:14s} treatment={r['treatment']:24s} "
            f"ATE={_fmt(ate, '+.6f')}  SE_HAC={_fmt(se, '.6f')}  "
            f"t={_fmt(t, '+.2f')}  p={_fmt(r['p_value_hac'], '.3g')}  "
            f"bias%={_fmt(r['confounding_bias_pct'], '+.1f')}  "
            f"refutation_p={_fmt(r['refutation_p'], '.2f')}"
        )
else:
    # 显示文字：本案例无可用的因果 DML 结果
    print("No causal DML results available for this case study")

# %% [markdown]
# 因果 DML 在控制已声明的混杂因素后，估计 `ivrv_spread` 对未来一周收益的条件效应。上方一行输出调整后的效应、其 Driscoll–Kraay 标准误、用同一样本估计的朴素系数、两个系数之间带符号的调整幅度，以及分块置换 p 值。
#
# **两项诊断可能给出不同结论，不能把它们当成同一个数来解读。** 面板稳健推断检验该系数能否与零区分。分块置换检验的是，打乱处理与结果之间的时序关系后，原先的 HAC t 统计量是否罕见。这里比较 t 统计量，是因为置换处理变量会保留构成效应估计分母的残差方差。直接比较效应大小会使零分布变窄，让检验更容易通过。一个系数在前一项检验中可能无法与零区分，其 t 统计量在后一项检验中却可能很罕见。两项诊断检验的问题不同，也都无法检验是否存在未观测的混杂。
#
# 解读 `bias%` 尤其需要谨慎。它表示在相同样本行上，朴素系数与调整后系数之间的差额占调整后系数的百分比。该比例接近零，只说明控制已声明的混杂因素后估计值变化很小，不能据此断言没有需要调整的因素。
#
# DML 系数估计的是条件处理效应，与横截面 IC 衡量的量不同，因此不参与上文的模型家族比较。对该系数作因果解释，仍以条件可忽略性、重叠性和 SUTVA 为前提。本节的输出均未检验这些假设。

# %% [markdown]
# <a id="calibration-do-prediction-intervals-reach-their-nominal-coverage"></a>
#
# ### 校准：预测区间能否达到名义覆盖率？
#
# 点估计 IC 衡量平均而言排序是否正确，却无法说明模型的*不确定性*是否校准良好。这里测量 `conformal_weighted` 分配器设置仓位时使用的宽度。按股票分别校准，使用 `t - h` 时点已经可以知道的全部绝对残差；`h` 为标签按数据步数计的期限。若某股自己的残差太少，则退回到汇集所有股票的分位数。当一项决策的绝对残差落入所得半宽内，就算覆盖。`n_uncalibrated` 统计未满足任何预热要求的决策，这些决策不包含在覆盖率中。
#
# 经验覆盖率明显低于名义水平，表明残差尺度估得过于乐观，模型错误的幅度和频率高于训练时的离散度所暗示的程度。宽度用受测结果标准差的比例表示，方便比较收益尺度不同的家族。在相同覆盖率下，宽度越小，区间越紧、参考价值越大。
#
# 它是残差分散程度的诊断。分割保形方法的有限样本覆盖保证（Vovk 等，2005；Lei 等，2018）要求校准与评估的得分可交换，而收益残差通常并不满足。此外，配置路径本身也不读取预测区间或覆盖率，只把宽度当作波动率估计的替代指标。完整保形工具（CQR、ACI）见第 12 章第 12.6 节及 `11_conformal_gbm`。
#
# 每行是该家族在主要标签上 IC 最高的配置。这只是在模型层面作比较。筛选流程各阶段均按验证回测夏普比率排序；此处使用 IC，是因为这项诊断发生在任何回测之前，当时无回测可排序。

# %%
conformal_df = conformal_coverage_diagnostic(CASE_STUDY, label=PRIMARY_LABEL)
conformal_df

# %%
if conformal_df.height > 0:
    pivot = conformal_df.pivot(
        on="nominal_level",
        index=["family", "config_name"],
        values=["empirical_coverage", "mean_interval_width_frac_std"],
    )
    # 显示文字：在名义覆盖率 80/90/95% 下的经验覆盖率和区间宽度（以收益标准差的倍数表示）：
    print("Empirical coverage and width (× std of returns) at 80/90/95% nominal:")
    print(pivot)

# %% [markdown]
# **将每个模型家族的经验覆盖率与同列的名义覆盖率比较，并结合旁边的区间宽度解读。** 覆盖率低于名义水平，说明区间宽度用到后续时段时偏窄：作出决策后实际观测到的残差，比决策前所有已知信息所暗示的更为分散。宽度以评估所用结果变量的标准差为单位。只有在覆盖率相当时，宽度较小才表明该家族给出的区间更紧。
#
# 应关注的是系统性覆盖不足，即每个家族在每个名义水平上的覆盖率都未达标。个别家族未达标不足以得出这一结论。系统性不足反映的是样本性质：用于校准宽度的残差与用于评估宽度的残差不具备可交换性。保形分位数依赖这一假设，而市场状态变化会破坏它。
#
# **系统性覆盖不足能说明什么，又不能说明什么？** 在每个时间戳，`conformal_weighted` 分别在多头侧和空头侧对 `1/width` 进行归一化。如果所有宽度都按同一比例偏小，这个公共比例会在归一化时约掉，每只股票的权重都保持原值。影响组合权重的只有不同股票宽度之间的*相对差异*。本表汇集所有决策，衡量残差相对于宽度的尺度，未衡量这种横截面差异。因此，覆盖不足说明不确定性估计偏乐观，在依赖这些宽度确定仓位前，应先检查各股票宽度的横截面差异。单凭覆盖不足，无法断定任何一个仓位过大。若覆盖不足具有系统性，可采用第 12 章第 12.6 节介绍的在线更新方法。

# %% [markdown]
# <a id="8-pre-backtest-judgment-and-handoff"></a>
#
# ## 8. 回测前判断与交接
#
# 下面汇总证据并提出明确建议。并非所有训练过的模型都值得进入回测；推进不稳定的模型既浪费算力，又可能通过对回测配置的过度拟合制造虚假信心。

# %% [markdown]
# 逐折汇总补充逐日汇集的筛选指标，不把两个折误当成精确的抽样分布。


# %%
def fold_stability(
    family: str, config: str, ic_mean: float, ic_std: float
) -> tuple[float, float, float, float]:
    label_key = f"{family}/{config}"
    fam_folds = (
        fold_ic.filter(pl.col("model_label") == label_key) if fold_ic.height > 0 else pl.DataFrame()
    )
    if fam_folds.height > 0:
        fold_ics = fam_folds["ic_mean"].to_numpy()
        return (
            float(np.median(fold_ics)),
            float(np.std(fold_ics)),
            float((fold_ics > 0).mean()),
            float(np.min(fold_ics)),
        )
    return ic_mean, ic_std, float(ic_mean > 0), ic_mean


# %% [markdown]
# 建议结合每日 IC 符号、两折稳定性和实际分组收益差。它们是验证期诊断，不构成留出期主张。

# %%
synthesis_rows = []
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    ic_mean = row["ic_mean_daily"]
    median_ic, std_ic, pct_pos, worst = fold_stability(
        family, config, ic_mean, row.get("ic_std") or 0
    )
    spread = 0.0
    if family in bucket_results:
        b = bucket_results[family]
        if b.height >= 2:
            spread = (
                b.filter(pl.col("bucket") == N_BUCKETS)["mean_return"][0]
                - b.filter(pl.col("bucket") == 1)["mean_return"][0]
            )
    if median_ic > 0 and pct_pos > 0.6 and spread > 0:
        recommendation = "Backtest"
    elif ic_mean > 0:
        recommendation = "Backtest (marginal)"
    else:
        recommendation = "Exclude"
    synthesis_rows.append(
        {
            "family": family,
            "config": config,
            "ic_mean": round(ic_mean, 4),
            "ic_median": round(median_ic, 4),
            "ic_std": round(std_ic, 4),
            "pct_positive": round(pct_pos, 2),
            "worst_fold": round(worst, 4),
            "spread_bps": round(spread * 10000, 0),
            "recommendation": recommendation,
        }
    )

synthesis = pl.DataFrame(synthesis_rows).sort("ic_mean", descending=True)
# 显示文字：综合表：
print("Synthesis Table:")
print(synthesis)

# %% [markdown]
# <a id="which-label-and-family-pairs-have-an-interval-that-excludes-zero"></a>
#
# ### 哪些标签－家族组合的区间不含零
#
# 整本笔记本最终聚焦这一问题，因此直接计数。HAC 区间排除零，是现有数据能够给出的最强证据。如果区间没有排除零，则只有点估计，其排序差别小于自身不确定性。

# %% tags=["results"]
credible = (
    multi_label_df.filter(pl.col("ic_ci_lo").is_not_null() & pl.col("ic_ci_hi").is_not_null())
    .with_columns(excludes_zero=(pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))
    .sort("ic_mean_daily", descending=True, nulls_last=True)
)
# 显示文字：`{credible.height}` 个标签－家族组合具有可用区间
print(f"{credible.height} label-family pairs carry an interval")
# 显示文字：其中 `{credible.get_column('excludes_zero').sum()}` 个组合的区间不含零
print(f"{credible.get_column('excludes_zero').sum()} of them exclude zero")
credible.select(
    "label", "family", "config_name", "ic_mean_daily", "ic_ci_lo", "ic_ci_hi", "excludes_zero"
)

# %% [markdown]
# <a id="recommendations"></a>
#
# ### 建议
#
# **先读上表，再读下文。** 哪些模型族与标签的组合进入回测，取决于哪些组合的区间排除零，单看点估计的高低无法决定。以下建议取决于这个集合包含哪些组合。
#
# 可分三个层次解读。
#
# **区间排除零的组合**是有证据支持的候选。若主要标签上没有这样的组合，而备选标签上有，就应**按标签分配子策略**，让子策略使用证据支持的标签。案例以主要标签命名，本身不足以成为选用它的理由。原文称，之所以可以这样选择，是因为每个模型族都针对每个已声明的标签进行了拟合，训练范围并不限于实际交易所用的标签。〔译注：这一全覆盖说法与前文列出的运行记录不一致。两个备选回归标签只有线性模型、GBM 和潜在因子模型的记录，两个方向标签只有线性模型和 GBM 的记录。〕
#
# **点估计为正但区间包含零的组合**缺乏确证，也无须据此淘汰。若继续推进，依据应是回测中计入交易成本和换手影响后的实际盈亏，不能只凭秩相关作决定。对于只在主要标签上训练过的模型族，也应如此解读。其他标签上缺少结果，说明训练覆盖有缺口，无法据此判断该模型族在这些标签上的表现。补做相应训练即可填补缺口。
#
# **因果估计回答的是另一个问题，不参与这一排名。** 它估计一个已声明处理变量的条件处理效应，并不提供横截面排序信号。
#
# **解读以上各层时，都要考虑第 7 节的校准结果。** 第 7 节测量的是 `conformal_weighted` 会使用的区间宽度，因此其结论专指这个分配器。该节衡量宽度的总体尺度，而分配器只使用宽度在横截面上的相对差异。如果区间在后续时段覆盖不足，应在依赖这些宽度定仓前检查在线更新校正的效果。单凭覆盖不足，无法判定任何候选不合格。
#
# <a id="forecast-representation"></a>
#
# ### 回测中如何使用预测
#
# 回测中应按以下方式使用预测：
#
# - **按排名选股**：按 `y_score` 排序，取横截面中得分最高的十分位组，与第 5 节十分位组收益差诊断所用的分界一致。
# - **按标签分配子策略**：依据上表，让每个子策略使用自身证据支持的标签，避免让所有模型族统一使用主要标签。
# - **集成**：根据第 5 节的两两秩相关判断取平均是否有益。若各模型族的区间都包含零，较低的秩相关只说明这些弱信号彼此有差异。将弱信号取平均并不会产生强信号。加权应依据保形区间的宽窄，而非点估计的大小。

# %% [markdown]
# <a id="the-option-feature-question"></a>
#
# ### 期权特征是否值得其数据成本？
#
# 本笔记本可以明确证据的边界，却无法就此定案。
#
# **能够展示的内容**：第 5 节的重要性排名中有多少期权衍生特征，以及哪些标签－家族组合的区间排除零。二者均见上方输出。
#
# **尚未展示的内容**：加入这些特征究竟带来多少增益。整个案例没有仅用股票特征的消融实验，也没有让同一模型移除期权曲面后重拟合的对照。某项特征排名很高，只说明模型确实用它，不能证明不用它就会更差；某个相关的股票特征可能免费提供同样信息。
#
# **若读者要决定是否购买数据**：问题仍然开放，能回答它的是消融实验。仅用股票特征拟合已声明的模型菜单，再比较两个候选总体，就能把本段的讨论换成实测结果。
#
# <a id="what-this-analysis-does-not-tell-us"></a>
#
# ### 本分析无法给出的答案
#
# - **保形校正后的仓位配置**：第 7 节五个家族的覆盖率都低于名义值，说明宽度低估了后续时段的残差尺度。宽度原本就用扩展历史估计：每次决策都用当时已知的所有残差重新校准。未决的问题是直接以覆盖率为目标的自适应规则（ACI，第 12 章第 12.6 节）能否更好。此外，第 7 节衡量总体尺度，而 `conformal_weighted` 只使用宽度横截面。在据此定仓前要先测量横截面，不能将覆盖不足当作对某个候选的直接结论。
# - **每周调仓下的交易成本**：十分位组之间的毛收益差绝对值很小，必须足以覆盖流动性较好的标普 500 股票往返 6–20 个基点的成本。每周调仓会使换手带来的成本损耗累积。
# - **期权数据费用**：原文给出 OptionMetrics 或 CBOE 等供应商的标普 500 期权数据费用，每年约 5,000 至 50,000 美元。支持期权特征的现有证据主要来自 PCA 在其他回归标签上的表现；应通过明确的消融实验检验，不能根据周度监督预测作推断。
# - **幸存者偏差**：配置的 633 只股票是从当前标普 500 有挂牌期权的成份股中选出。前瞻构造的股票池应包括那些其后才退出指数的股票。
# - **容量**：原文称标普 500 股票日成交金额超过 1 亿美元（100 million）。按第 3 节较小 IC 隐含的仓位规模，最高十分位组合（当前验证面板约 55 只股票）不会受到容量限制。
#
# **下一步**：在 [`14_backtest`](14_backtest.ipynb) 做策略模拟，在 [`15_portfolio_management`](15_portfolio_management.ipynb) 设置仓位，完整结果见 [`20_strategy_analysis`](20_strategy_analysis.ipynb)。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **看区间，不要只看点估计的排名。** 在主要回归标签上，各模型族点估计之间的差距相对于各自的标准误很小，无法据此判断哪个模型族表现更好。第 8 节的表统计了有多少个标签与模型族的组合其区间排除零。这个数量才是分析结果。
#
# 2. **证据也可能出现在实际交易所用标签以外的标签上。** 原文称，每个模型族都针对每个已声明的标签进行了拟合，因此可以为每个子策略选用其自身证据支持的目标。之所以有这个选择，是因为上游没有预先选定唯一的标签。〔译注：前文的运行记录显示，各模型族对标签的覆盖并不齐全。例如，两个方向标签都只有线性模型和 GBM 的运行记录。〕
#
# 3. **因果估计回答的是另一个问题，不能用作排序信号。** 它估计一个已声明处理变量的条件效应。面板稳健推断与置换诊断可能给出不同结论，两者都不检验因果识别假设。
#
# 4. **只有当信号值得取平均时，预测的多样性才有价值。** 如果各模型族的区间都包含零，那么族间两两秩相关较低，只说明这些弱信号给出的排序有所不同。为各子策略选用有证据支持的标签，比对这些信号取平均更适合作为第 20 章的输入。
#
# 5. **本笔记本不作筛选。** IC 衡量预测排序是否准确，无法说明按该排序交易的策略在计入成本和换手影响后能否盈利。[`14_backtest`](14_backtest.ipynb) 将本笔记本比较的每个模型的每个检查点都纳入筛选，依据验证期回测的夏普比率作出选择。
#
# **下一步**：[`14_backtest`](14_backtest.ipynb) 将这些预测用于模拟交易。
