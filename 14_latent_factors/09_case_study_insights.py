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
# <a id="case-study-insights-latent-factors"></a>
#
# # 案例研究的启示：潜在因子
#
# **目的**：综合九个案例在登记库中保存的潜在因子结果，
# 并在同一份验证样本上比较选定的潜在因子模型与监督模型。
#
# **学习目标**
#
# - 查看每个面板实际包含哪些估计方法，以及各自最高的日均秩 IC
# - 使用统一的排名统计量比较 PCA、IPCA、CAE、SDF 与 SAE
# - 通过逐日期配对的 IC 评估选定的潜在模型和监督模型
# - 测量几个神经网络潜在模型的排序是否提供互补信息
#
# **书中对应内容**：第 14.8 节“案例研究的启示”
#
# **预备条件**：案例流水线已经生成各自的
# `run_log/registry.db` 文件和预测产物。本篇只读取这些不可变产物，不训练模型或写入结果。

# %%
# 中文说明
# 跨案例汇总潜在因子模型的验证结果。
"""Cross-case-study synthesis of latent-factor validation results."""

# case_studies.utils.model_analysis 在模块级导入 lightgbm，必须在加载 ml4t.diagnostic 之前处理该依赖。后者会加载 scikit-learn，两者各自打包 OpenMP 运行时，进程会使用先加载的版本；若顺序错误，LightGBM 在 macOS ARM64 上会发生段错误。本篇只读取登记库，不拟合模型，因此在这里显式确定绑定，避免依赖后续导入的偶然顺序。
import lightgbm  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# 先载入 torch 再载入 ml4t.diagnostic，使 torch 自带的 CUDA 运行时优先。
import torch  # noqa: F401
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from ml4t.diagnostic.metrics import compute_ic_uncertainty

from case_studies.utils.analytics import CASE_STUDY_IDS, PRIMARY_LABELS, SHORT_NAMES
from case_studies.utils.insight_chapter import collect_rank1_per_cs
from case_studies.utils.model_analysis import load_metrics_from_registry, load_predictions
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_diverging,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
FAMILY = "latent_factors"
SUPERVISED_FAMILIES = ("linear", "gbm", "tabular_dl", "deep_learning")
ESTIMATORS = ("pca", "ipca", "cae", "sdf", "sae")
N_BOOT = 1000
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# 登记库中的配置名较简短，显示映射让图表更易读；筛选仍以登记库的原始值为键。

# %%
ESTIMATOR_NAMES = {
    "pca": "PCA",
    "ipca": "IPCA",
    "cae": "CAE",
    "sdf": "SDF",
    "sae": "SAE",
}
FAMILY_NAMES = {
    "linear": "Linear",
    "gbm": "GBM",
    "tabular_dl": "TabM",
    "deep_learning": "Deep learning",
}

# %% [markdown]
# <a id="1-registry-coverage"></a>
#
# ## 1. 登记库覆盖情况
#
# 覆盖情况反映的是冻结登记库中实际存有什么。某个估计器缺失不代表它不适用；空白单元格只表示该估计器在相应面板主标签上没有已登记的验证 IC 记录。

# %%
qualifying_case_studies = [
    cs for cs in CASE_STUDY_IDS if not load_metrics_from_registry(cs, families=[FAMILY]).is_empty()
]
# 显示文字：已载入 `{len(CASE_STUDY_IDS)}` 个案例中 `{len(qualifying_case_studies)}` 个的潜在因子结果。
print(
    f"Loaded latent-factor results for {len(qualifying_case_studies)} of "
    f"{len(CASE_STUDY_IDS)} case studies."
)

# %%
coverage_rows = []
for case_study in qualifying_case_studies:
    metrics = load_metrics_from_registry(
        case_study,
        label=PRIMARY_LABELS[case_study],
        families=[FAMILY],
    )
    available = set(metrics["config_name"].unique().to_list())
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[case_study],
            **{estimator: int(estimator in available) for estimator in ESTIMATORS},
        }
    )
coverage = pl.DataFrame(coverage_rows)

# %% [markdown]
# 覆盖图显示实验网格并不均衡：较宽的面板包含条件模型与神经网络估计器，较窄的面板覆盖方法更少。哪些格子有值，是当前登记库快照的属性。

# %%
coverage_values = coverage.select(ESTIMATORS).to_numpy()
coverage_cmap = ListedColormap([COLORS["silver_muted"], COLORS["blue"]])
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.imshow(coverage_values, cmap=coverage_cmap, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(ESTIMATORS)), [ESTIMATOR_NAMES[e] for e in ESTIMATORS])
ax.set_yticks(range(coverage.height), coverage["case_study"].to_list())
# 显示文字：潜在因子估计器
ax.set_xlabel("Latent-factor estimator")
# 显示文字：案例研究
ax.set_ylabel("Case study")
for row in range(coverage.height):
    for col in range(len(ESTIMATORS)):
        label = "available" if coverage_values[row, col] else "not run"
        color = COLORS["silver"] if coverage_values[row, col] else COLORS["neutral"]
        ax.text(col, row, label, ha="center", va="center", fontsize=8, color=color)
# 显示文字：各案例的潜在因子估计器覆盖图
# 显示文字：各案例主标签上已登记的验证结果
add_message_title(
    ax,
    "Latent-factor estimator coverage by case study",
    subtitle="Registered validation results at each case study's primary label",
)
# 显示文字：网格中每行一个案例，每列一种潜在因子估计器（PCA、IPCA、CAE、SDF、SAE）。若已登记验证结果，单元格用深色并标注“available”（有结果）；否则用浅色并标注“not run”（未运行）。部分案例所有列均有结果，也至少有一个案例仅填了两格。
show_with_alt(
    fig,
    "Grid with one row per case study and one column per latent-factor estimator (PCA, "
    "IPCA, CAE, SDF, SAE). Each cell is shaded dark where a validation result is "
    "registered and pale where it is not, and carries the word 'available' or 'not run'. "
    "Some rows are filled across every column and at least one has only two filled "
    "cells.",
)

# %% [markdown]
# <a id="2-highest-mean-daily-ic-by-case-study"></a>
#
# ## 2. 各案例的最高日均 IC
#
# 选择与报告采用相同的统计量：在每个决策日期的横截面内计算 Spearman 秩 IC，再按日期取平均。误差线是登记库中的 HAC 95% 区间，滞后阶数考虑了标签期限。

# %%
latent_winners = collect_rank1_per_cs(qualifying_case_studies, family=FAMILY).with_columns(
    estimator=pl.col("config_name").replace_strict(
        ESTIMATOR_NAMES,
        default=pl.col("config_name").str.to_uppercase(),
    )
)
latent_winners = latent_winners.sort("ic_mean_daily")
# 显示文字：各案例 IC 最高的潜在因子估计器（主标签，验证期）：
print("Highest-IC latent estimator per case study (primary label, validation):")
for winner in latent_winners.sort("ic_mean_daily", descending=True).iter_rows(named=True):
    print(
        f"  {winner['short_name']:<14} {winner['estimator']:<5} "
        f"IC={winner['ic_mean_daily']:+.4f} "
        f"[{winner['ic_ci_lo']:+.4f}, {winner['ic_ci_hi']:+.4f}]"
    )

# %%
names = latent_winners["short_name"].to_list()
means = latent_winners["ic_mean_daily"].to_numpy()
lower = means - latent_winners["ic_ci_lo"].to_numpy()
upper = latent_winners["ic_ci_hi"].to_numpy() - means
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.errorbar(
    means,
    range(len(names)),
    xerr=np.vstack([lower, upper]),
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    capsize=3,
)
for y, row in enumerate(latent_winners.iter_rows(named=True)):
    ax.annotate(
        f"{row['estimator']}  {row['ic_mean_daily']:+.3f}",
        (row["ic_mean_daily"], y),
        xytext=(5, 6),
        textcoords="offset points",
        fontsize=8,
    )
ax.set_yticks(range(len(names)), names)
ax.set_ylim(-0.6, len(names) - 1 + 0.8)
# 显示文字：日均 Spearman IC（HAC 95% 区间）
ax.set_xlabel("Mean daily Spearman IC (HAC 95% interval)")
# 显示文字：案例研究
ax.set_ylabel("Case study")
zero_line(ax, axis="x")
# 显示文字：各案例的最高验证 IC 及 HAC 区间
# 显示文字：主标签上登记的最高验证 IC
add_message_title(
    ax,
    "Highest validation IC per case study, with HAC intervals",
    subtitle="Highest registered validation IC at the primary label",
)
# 显示文字：水平误差线图每行代表一个案例，日均 Spearman IC 最高者居上。各行以点表示估计值、线表示 HAC 95% 区间，并标明领先估计器名称及 IC。虚线位于零。相对于面板之间的差距，这些区间较宽；得分最低的几行区间跨过零。
show_with_alt(
    fig,
    "Horizontal error-bar chart with one row per case study, ordered so the highest mean "
    "daily Spearman IC is at the top. Each row is a point with its HAC 95% interval, "
    "annotated with the leading estimator's name and its IC, against a dashed line at "
    "zero. The intervals are wide relative to the gaps between panels, and the "
    "lowest-scoring rows have intervals that reach across zero.",
)

# %% [markdown]
# 上方打印的表格列出各面板中领先的估计器，图中同时显示其 HAC 区间。没有一种方法处处领先。应先看区间，再看排序：若区间跨零，该面板的领先者仍不能与完全没有排序能力区分。哪种方法排名最好取决于面板与预测目标，也取决于估计器本身。

# %% [markdown]
# <a id="3-estimators-on-one-panel"></a>
#
# ## 3. 在同一面板内比较估计器
#
# 将数据集和预测目标固定为 US Firms 面板及其主标签，可以排除两项差异，但剩下的并非只有训练目标。IPCA 的敞口是资产特征的线性函数，CAE 使用神经网络映射，SDF 与 SAE 在结构和拟合方法上又各有不同。因此这里比较的是完整的估计器，不能理解为把其他条件保持相同后单独比较目标函数。

# %%
us_firms_metrics = (
    load_metrics_from_registry(
        "us_firm_characteristics",
        label=PRIMARY_LABELS["us_firm_characteristics"],
        families=[FAMILY],
    )
    .filter(pl.col("ic_mean_daily").is_not_null())
    .sort("ic_mean_daily", descending=True)
    .group_by("config_name", maintain_order=True)
    .first()
    .with_columns(
        estimator=pl.col("config_name").replace_strict(
            ESTIMATOR_NAMES,
            default=pl.col("config_name").str.to_uppercase(),
        )
    )
    .sort("ic_mean_daily")
)
# 显示文字：US Firms 面板各估计器的日均 IC（每种方法取最佳检查点）：
print("US Firms estimators by mean daily IC (best checkpoint each):")
for objective in us_firms_metrics.sort("ic_mean_daily", descending=True).iter_rows(named=True):
    print(
        f"  {objective['estimator']:<5} IC={objective['ic_mean_daily']:+.4f} "
        f"[{objective['ic_ci_lo']:+.4f}, {objective['ic_ci_hi']:+.4f}]"
    )

# %%
objective_names = us_firms_metrics["estimator"].to_list()
objective_means = us_firms_metrics["ic_mean_daily"].to_numpy()
objective_lo = objective_means - us_firms_metrics["ic_ci_lo"].to_numpy()
objective_hi = us_firms_metrics["ic_ci_hi"].to_numpy() - objective_means
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.errorbar(
    objective_means,
    range(len(objective_names)),
    xerr=np.vstack([objective_lo, objective_hi]),
    fmt="o",
    color=COLORS["amber"],
    ecolor=COLORS["copper"],
    capsize=3,
)
for y, value in enumerate(objective_means):
    ax.annotate(f"{value:+.3f}", (value, y), xytext=(5, 5), textcoords="offset points")
ax.set_yticks(range(len(objective_names)), objective_names)
ax.set_ylim(-0.6, len(objective_names) - 1 + 0.8)
# 显示文字：日均 Spearman IC（HAC 95% 区间）
ax.set_xlabel("Mean daily Spearman IC (HAC 95% interval)")
ax.set_ylabel("Estimator")
zero_line(ax, axis="x")
# 显示文字：US Firms 面板各潜在因子估计器的验证 IC
# 显示文字：每种估计器的最佳检查点，月频主标签
add_message_title(
    ax,
    "US Firms validation IC by latent-factor estimator",
    subtitle="Best checkpoint per estimator, monthly primary label",
)
# 显示文字：水平误差线图中，每行一种用于 US Firms 面板的潜在因子估计器，最高日均 Spearman IC 位于顶部。各点标出数值并附 HAC 95% 区间，零处为虚线。多数区间跨零，最下方一行的区间完全落在负值一侧。
show_with_alt(
    fig,
    "Horizontal error-bar chart with one row per latent-factor estimator on the US Firms "
    "panel, ordered with the highest mean daily Spearman IC at the top. Each point "
    "carries its value as a label and a HAC 95% interval, against a dashed line at zero. "
    "Most of the intervals span zero; the lowest row is the one that lies entirely on the "
    "negative side.",
)

# %% [markdown]
# 上方列出的排序就是验证结果，图为每种估计器补充了 HAC 区间。区间彼此大量重叠，因此方法之间的可区分程度远低于单看点估计的印象。无论如何，这只是验证集比较，不能将两种估计器的差异归因于它们之间任何单一的不同点。

# %% [markdown]
# <a id="4-latent-factors-versus-supervised-models"></a>
#
# ## 4. 潜在因子模型与监督模型
#
# 先在登记库内为每个监督模型族选择日均 IC 最高的配置，再在各族间选出最高者。每组入选配对都在相同的“时间戳 × 实体”键上内连接预测。两种模型的 IC 及二者之差，都在同一日期、完全相同的横截面上重新计算。
#
# HAC 区间以验证集已经参与选模为条件。它是配对稳定性诊断，不能解释为避免了选择偏差的正式假设检验。

# %% [markdown]
# 标签后缀决定最短的依赖期限。月度目标使用一个月度期间，日频目标使用标签指定的交易日数。


# %%
def label_horizon(label: str) -> int:
    # 中文说明
    # 以该目标的观测周期为单位，返回预测期限。
    """Return the target horizon in its observation periods."""
    suffix = label.rsplit("_", maxsplit=1)[-1]
    digits = "".join(character for character in suffix if character.isdigit())
    return max(1, int(digits)) if digits else 1


# %% [markdown]
# CME 的监督流水线预测产物采用标准的 `product` 标识，旧版潜在因子文件用 `symbol`。两者表示同一期货合约，加载器只在此次比较的数据框内将这两个字段统一为 `entity`。


# %%
def selected_predictions(case_study: str, row: dict, score_name: str) -> pl.DataFrame:
    # 中文说明
    # 载入一组入选的验证预测，并统一实体键。
    #
    # 按唯一标识 `prediction_hash` 找到记录，而不靠用于描述它的四个属性。这些属性并非唯一键：改变估计器参数后重新拟合，同一模型族、标签、配置和检查点可以产生第二组预测；在 `sp500_equity_option_analytics` 中，每一个 `latent_factors/sae` 检查点都有四个代际。早先按这些属性筛选返回了四份记录，同一“时间戳 × 实体”出现四次，触发下方保护检查。这正是保护检查的用途，修复办法是按确切选中的行读取。
    """Load one selected validation prediction set with a common entity key.

    Addressed by `prediction_hash`, which is the identity, rather than by the four
    attributes that describe it. They are not a key: refitting a configuration under a
    changed estimator parameter writes a second prediction set with the same family, label,
    configuration and checkpoint, and `sp500_equity_option_analytics` has four generations
    of every `latent_factors/sae` checkpoint. Selecting on the attributes returned all four,
    so every (timestamp, entity) pair appeared four times and the guard below fired - which
    is what it is for, but the fix is to ask for the row that was selected.
    """
    frame = load_predictions(
        case_study,
        prediction_hash=row["prediction_hash"],
        split="validation",
    )
    entity = "product" if "product" in frame.columns else "symbol"
    selected = frame.select(
        pl.col("timestamp").cast(pl.Datetime("us")),
        pl.col(entity).cast(pl.Utf8).alias("entity"),
        pl.col("y_true").alias(f"{score_name}_target"),
        pl.col("y_score").alias(f"{score_name}_score"),
    )
    if selected.height != selected.unique(["timestamp", "entity"]).height:
        raise ValueError(f"Duplicate validation keys for {case_study} {score_name}")
    return selected


# %% [markdown]
# 配对计算在各日期内分别给两个分数和共同的目标排名，在这些日内排名之间计算 Pearson 相关，即为 Spearman IC。函数返回完整、按时间排序的日度序列，供后续独立估计不确定性。


# %%
def paired_daily_ic(latent: pl.DataFrame, supervised: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在时间戳和实体精确对齐后，计算逐日配对的 IC。
    """Compute paired per-date IC after exact timestamp-entity alignment."""
    joined = latent.join(supervised, on=["timestamp", "entity"], how="inner")
    target_gap = joined.select(
        (pl.col("latent_target") - pl.col("supervised_target")).abs().max()
    ).item()
    # 对同一标签的两次记录，只能保证在该标签自身尺度上的 float32 精度范围内一致，因为一份预测产物可能经过 float32 写入，另一份则没有。故误差界限应当是相对值，而不是此前固定的绝对值 1e-10。后者在目标数值小时能通过，却在 us_firm_characteristics 上失败：其月收益可达 7.0，差距为 2.1e-07。本篇实际配成的四对结果，相对差异分别为 0、1.8e-08、3.0e-08 和 4.2e-08，均低于 float32 的机器精度 1.19e-07。这仍然足以将浮点噪声与保护检查真正要捕获的问题区分开：两个不同标签若被错接在同一键上，差距会达到 1.4 至 6.0。
    magnitude = joined.select(
        pl.max_horizontal(
            pl.col("latent_target").abs().max(), pl.col("supervised_target").abs().max()
        )
    ).item()
    tolerance = float(np.finfo(np.float32).eps) * max(1.0, abs(magnitude or 0.0))
    if target_gap is None or target_gap > tolerance:
        raise ValueError(
            f"Aligned targets disagree: maximum gap {target_gap} exceeds {tolerance:.3g} "
            f"at a target magnitude of {magnitude}"
        )
    ranked = joined.with_columns(
        pl.col("latent_score").rank(method="average").over("timestamp").alias("latent_rank"),
        pl.col("supervised_score")
        .rank(method="average")
        .over("timestamp")
        .alias("supervised_rank"),
        pl.col("latent_target").rank(method="average").over("timestamp").alias("target_rank"),
    )
    return (
        # 无需 maintain_order：调用链最后是 .sort("timestamp")，并且 timestamp 是唯一分组键，聚合后不再重复，排序已经唯一确定顺序。此时再要求 group_by 保留分组顺序，会让维护者误以为这里也发生了第 13 章的缺陷：那里有十处无序的 group_bys，导致五个单元格内显示的结果在不同次执行中顺序变化。本例并无那个问题。
        ranked.group_by("timestamp")
        .agg(
            pl.len().alias("n_obs"),
            pl.corr("latent_rank", "target_rank").alias("latent_ic"),
            pl.corr("supervised_rank", "target_rank").alias("supervised_ic"),
        )
        .filter(pl.col("n_obs") >= 5)
        .with_columns((pl.col("latent_ic") - pl.col("supervised_ic")).alias("delta"))
        .drop_nulls(["latent_ic", "supervised_ic", "delta"])
        .sort("timestamp")
    )


# %% [markdown]
# 为每个面板按 `ic_mean_daily` 选择登记库中最强的监督模型，与选择潜在模型及所有显示排名使用同一列。

# %%
supervised_winners = {}
for case_study in qualifying_case_studies:
    metrics = load_metrics_from_registry(
        case_study,
        label=PRIMARY_LABELS[case_study],
        families=list(SUPERVISED_FAMILIES),
    ).filter(pl.col("ic_mean_daily").is_not_null())
    supervised_winners[case_study] = metrics.sort("ic_mean_daily", descending=True).row(
        0, named=True
    )

# %%
comparison_rows = []
paired_series = {}
for latent_row in latent_winners.iter_rows(named=True):
    case_study = latent_row["case_study"]
    supervised_row = supervised_winners[case_study]
    latent = selected_predictions(case_study, latent_row, "latent")
    supervised = selected_predictions(case_study, supervised_row, "supervised")
    daily = paired_daily_ic(latent, supervised)
    paired_series[case_study] = daily
    uncertainty = compute_ic_uncertainty(
        daily.select(pl.col("delta").alias("ic")),
        horizon=label_horizon(latent_row["label"]),
        n_boot=N_BOOT,
        seed=SEED,
    )
    comparison_rows.append(
        {
            "case_study": case_study,
            "short_name": latent_row["short_name"],
            "latent_name": latent_row["estimator"],
            "supervised_name": FAMILY_NAMES[supervised_row["family"]],
            "latent_ic": daily["latent_ic"].mean(),
            "supervised_ic": daily["supervised_ic"].mean(),
            "delta": uncertainty["mean_ic"],
            "delta_lo": uncertainty["ci_hac_lower"],
            "delta_hi": uncertainty["ci_hac_upper"],
            "n_dates": uncertainty["n_days"],
            "n_common": latent.join(supervised, on=["timestamp", "entity"], how="inner").height,
        }
    )
comparison = pl.DataFrame(comparison_rows).sort("delta")
# 显示文字：潜在模型减监督模型，在共同日期与实体上配对：
print("Latent minus supervised, paired on common dates and entities:")
for pair in comparison.sort("delta", descending=True).iter_rows(named=True):
    # 显示文字：`{pair['short_name']:<14}`：`{pair['latent_name']:<5}` 对 `{pair['supervised_name']:<14}`，差值=`{pair['delta']:+.4f}` [`{pair['delta_lo']:+.4f}`, `{pair['delta_hi']:+.4f}`]，日期数=`{pair['n_dates']}`，行数=`{pair['n_common']:,}`
    print(
        f"  {pair['short_name']:<14} {pair['latent_name']:<5} vs "
        f"{pair['supervised_name']:<14} delta={pair['delta']:+.4f} "
        f"[{pair['delta_lo']:+.4f}, {pair['delta_hi']:+.4f}] "
        f"dates={pair['n_dates']}, rows={pair['n_common']:,}"
    )

# %% [markdown]
# 上图比较配对样本上的平均 IC。下图只看“潜在模型减监督模型”的差值及其 HAC 区间；点估计在零左边表示选中的监督模型更好。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dashboard_2x2"], constrained_layout=False)
fig.subplots_adjust(hspace=0.65, left=0.18, right=0.98, top=0.94, bottom=0.1)
y = np.arange(comparison.height)
for idx, row in enumerate(comparison.iter_rows(named=True)):
    axes[0].plot(
        [row["supervised_ic"], row["latent_ic"]],
        [idx, idx],
        color=COLORS["silver_muted"],
        linewidth=2,
    )
axes[0].scatter(comparison["supervised_ic"], y, color=COLORS["amber"], label="Supervised")
axes[0].scatter(comparison["latent_ic"], y, color=COLORS["blue"], label="Latent")
axes[0].set_yticks(y, comparison["short_name"].to_list())
# 显示文字：日均 Spearman IC
axes[0].set_xlabel("Mean daily Spearman IC")
# 显示文字：案例研究
axes[0].set_ylabel("Case study")
# 图例本身的标记与数据点形状相同，需要放在坐标区空白处，避免遮住最下方那一行。
axes[0].set_ylim(-1.3, comparison.height - 1 + 0.5)
axes[0].legend(loc="lower right", ncol=2)
zero_line(axes[0], axis="x")
# 显示文字：各面板选定潜在模型及监督模型的验证 IC
add_message_title(axes[0], "Selected latent and supervised validation IC by panel")

delta = comparison["delta"].to_numpy()
delta_lo = delta - comparison["delta_lo"].to_numpy()
delta_hi = comparison["delta_hi"].to_numpy() - delta
axes[1].errorbar(
    delta,
    y,
    xerr=np.vstack([delta_lo, delta_hi]),
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    capsize=3,
)
for idx, value in enumerate(delta):
    axes[1].annotate(f"{value:+.3f}", (value, idx), xytext=(4, 5), textcoords="offset points")
axes[1].set_yticks(y, comparison["short_name"].to_list())
axes[1].set_ylim(-0.6, comparison.height - 1 + 0.8)
# 显示文字：潜在模型减监督模型的日均 IC（HAC 95% 区间）
axes[1].set_xlabel("Latent minus supervised mean daily IC (HAC 95% interval)")
axes[1].set_ylabel("Case study")
zero_line(axes[1], axis="x")
# 显示文字：潜在模型 IC 减去监督模型 IC 的差值及其 HAC 95% 区间
add_message_title(axes[1], "Latent minus supervised IC with HAC 95% intervals")
# 显示文字：两幅上下排列的图中均为每个案例一行。上图在同一日均 IC 横轴上将两个模型表示为配对的点，琥珀色表示选中的监督模型，深蓝色表示潜在模型，二者之间以浅色线连接，零处为虚线。部分案例的两点靠近，另一些则明显分开。下图显示各案例“潜在模型减监督模型”的 IC 差、其 HAC 95% 区间与数值标签，并绘制零虚线。有的区间跨零，有的完全位于零的一侧，每个点都标出具体值。
show_with_alt(
    fig,
    "Two stacked panels, one row per case study in both. The upper panel places two "
    "points on a shared mean-daily-IC axis for each case study, amber for the selected "
    "supervised model and navy for the selected latent model, joined by a light line, "
    "against a dashed zero line; on some case studies the two sit close together and on "
    "others they are clearly apart. The lower panel plots the latent-minus-supervised "
    "difference for each case study with its HAC 95% interval and a value label, against "
    "a dashed zero line. Some intervals span zero and some lie wholly to one side of it, "
    "and each point carries its value as a label.",
)

# %% [markdown]
# 潜在模型在部分面板领先，在另一些面板落后。配对比较之所以能解释，是因为每个差值都基于同日同一批资产。但这些区间反映的是选模后的验证不确定性，不能按最终留出集检验来读。

# %% [markdown]
# <a id="5-neural-estimator-agreement-on-us-firms"></a>
#
# ## 5. 神经网络估计器对 US Firms 的排序一致性
#
# 平均秩相关较低意味着两种估计器给公司排出的顺序不同，可能有利于集成中的分散化。先逐月计算相关，再对月份平均，避免横截面较大的月份主导诊断。

# %% [markdown]
# 这个辅助函数在共同观测上对齐一对入选模型，返回其逐月 Spearman 相关系数的均值。


# %%
def mean_daily_score_correlation(left: pl.DataFrame, right: pl.DataFrame) -> float:
    # 中文说明
    # 在双方共有的预测记录上，按观测日期分别计算 Spearman 相关系数，再对各日期的相关系数取平均。
    """Average per-date Spearman correlation on common prediction rows."""
    joined = left.join(right, on=["timestamp", "entity"], how="inner")
    ranked = joined.with_columns(
        pl.col("left_score").rank(method="average").over("timestamp").alias("left_rank"),
        pl.col("right_score").rank(method="average").over("timestamp").alias("right_rank"),
    )
    daily = (
        # 与上面的 `paired_daily_ic` 情形相同：分组键唯一、末尾已排序，调用方只取均值，顺序不会影响计算。
        ranked.group_by("timestamp")
        .agg(pl.len().alias("n_obs"), pl.corr("left_rank", "right_rank").alias("correlation"))
        .filter(pl.col("n_obs") >= 5)
        .drop_nulls("correlation")
        .sort("timestamp")
    )
    return float(daily["correlation"].mean())


# %%
neural_metrics = (
    load_metrics_from_registry(
        "us_firm_characteristics",
        label=PRIMARY_LABELS["us_firm_characteristics"],
        families=[FAMILY],
    )
    .filter(pl.col("config_name").is_in(["cae", "sdf", "sae"]))
    .filter(pl.col("ic_mean_daily").is_not_null())
    .sort("ic_mean_daily", descending=True)
    .group_by("config_name", maintain_order=True)
    .first()
)
neural_predictions = {}
for row in neural_metrics.iter_rows(named=True):
    frame = selected_predictions("us_firm_characteristics", row, "left")
    neural_predictions[row["config_name"]] = frame.select("timestamp", "entity", "left_score")

# %%
neural_names = sorted(neural_predictions)
agreement = np.eye(len(neural_names))
for i, left_name in enumerate(neural_names):
    for j in range(i + 1, len(neural_names)):
        right_name = neural_names[j]
        left = neural_predictions[left_name]
        right = neural_predictions[right_name].rename({"left_score": "right_score"})
        agreement[i, j] = mean_daily_score_correlation(left, right)
        agreement[j, i] = agreement[i, j]

# %%
off_diagonal = agreement[np.triu_indices(len(neural_names), k=1)]
# 显示文字：US Firms 面板上神经网络估计器的一致性：共 `{len(off_diagonal)}` 对，各对的平均月度秩相关介于 `{off_diagonal.min():+.2f}` 与 `{off_diagonal.max():+.2f}` 之间
print(
    f"Neural estimator agreement on US Firms: {len(off_diagonal)} pairs, mean monthly "
    f"rank correlation {off_diagonal.min():+.2f} to {off_diagonal.max():+.2f}"
)

# %%
correlation_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
image = ax.imshow(agreement, cmap=correlation_cmap, vmin=-1, vmax=1)
display_names = [ESTIMATOR_NAMES[name] for name in neural_names]
ax.set_xticks(range(len(display_names)), display_names)
ax.set_yticks(range(len(display_names)), display_names)
# 显示文字：神经网络潜在因子估计器
ax.set_xlabel("Neural latent estimator")
ax.set_ylabel("Neural latent estimator")
for row in range(len(display_names)):
    for col in range(len(display_names)):
        value = agreement[row, col]
        ax.text(
            col,
            row,
            f"{value:+.2f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.6 else COLORS["neutral"],
        )
colorbar = fig.colorbar(image, ax=ax, shrink=0.8)
# 显示文字：月度 Spearman 相关系数的平均值
colorbar.set_label("Mean monthly Spearman correlation")
# 显示文字：不同神经网络潜在估计器之间的排名一致性
# 显示文字：先逐月计算相关系数，再在共同的验证月份取平均
add_message_title(
    ax,
    "Rank agreement between neural latent estimators",
    subtitle="Per-month correlations, averaged over common validation months",
)
# 显示文字：方形热图展示神经网络潜在估计器间月度 Spearman 相关的均值，两轴使用相同的估计器名称。颜色范围从 -1 到 1，配有色条并逐格标值。按构造对角线固定为 +1.00，非对角线各对均为较低的正值，远低于一。
show_with_alt(
    fig,
    "Square heatmap of the mean monthly Spearman correlation between the neural latent "
    "estimators, with the same estimator names on both axes, a diverging color scale from "
    "-1 to 1, a colorbar, and every cell labeled. The diagonal is fixed at +1.00 by "
    "construction. The off-diagonal pairs all sit well short of one, in the low positive "
    "range.",
)

# %% [markdown]
# 打印出来的非对角线相关值范围远低于一，说明三种神经网络估计器并非仅用不同包装给出同一排名。因此值得检验它们作为独立集成输入能否互补。最终组合决策见第 20 章，并遵循该章定义的留出集协议。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 登记库覆盖不均，缺失的单元格不能作为表现结论。
# - 没有一种潜在估计器在全部面板上领先。第 2 部分打印各面板的领先者，结果会随登记库快照变化。
# - 即使固定面板与目标，各估计器仍在架构和拟合方法上有区别，且置信区间大量重叠。因此第 3 部分给出排序，不能将次序归因于某个单一差异。
# - 按日配对的结果显示，潜在或监督模型都没有在所有面板上占优。它们是选模之后的验证诊断。
# - 神经网络估计器给出的公司月度排名有所区别，因此第 20 章可以检验模型多样性的作用，而无需预先假设多样性存在。
#
# **后续阅读**：第 15 章研究因果效应；第 20 章依照其中定义的留出集协议，
# 评估怎样组合这些预测信号。
