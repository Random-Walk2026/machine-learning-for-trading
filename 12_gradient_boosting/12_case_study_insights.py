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
# <a id="case-study-insights-gradient-boosting"></a>
#
# # 案例研究比较：梯度提升
#
# **Docker 镜像**：`ml4t`
#
# **目的**：汇总多个案例中 LightGBM 的表现，并与第 11 章的线性基准和用于表格数据的深度学习模型 TabM 对照。每个案例的深入分析见 `case_studies/{cs}/13_model_analysis.py`；本笔记本横向比较全部九个案例。
#
# **学习目标**
#
# - 针对每个案例，查看主标签上 IC 最高的 GBM 配置，读取其日均 Spearman IC 与 HAC（异方差与自相关一致）置信区间。
# - 比较 GBM 的损失函数、树深及最优迭代次数，找出达到最高 IC 的设置。
# - 查看逐折 IC 分布；若已完成留出集评估所需的重新训练，还要考察从验证集到留出集的 IC 衰减。
# - 按标签分别比较完整覆盖评估样本的 GBM 和线性模型的日均 IC 点估计，同时避免将折级汇总当作不确定性估计。
# - 将比较扩展至不同标签（预测期限视角），并考察分类与回归指标的双向对照。
# - 检查特征重要性相对线性基准的排名变化、各折之间排名的稳定性，以及 TabM、GBM 和线性模型的三方表现。
#
# **对应书中章节**：第 12.6 节，案例研究洞见。
#
# **前置条件**：各案例的 `07_gbm.py` 流程须已将 GBM 系列的结果写入 `run_log/registry.db`。若有 `tabular_dl.py`，它还会添加 TabM 的记录。教学笔记本 NB01–NB11 介绍所用方法。

# %%
# 中文说明
# 案例研究比较：从多个案例的注册表汇总梯度提升结果。
#
# 以下所有比较都只对覆盖相同数据折且评估天数相同的配置进行排名。
"""Case Study Insights: Gradient Boosting cross-case-study registry aggregation.

Every comparison below ranks only configurations that covered the same folds and the
same number of days.
"""

import sqlite3
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ml4t.diagnostic 通过 dlopen 加载 cudart。先加载 torch，使其自带的 CUDA 运行库优先生效。载入优先顺序与 case_studies/utils/model_analysis.py 相同。
import torch  # noqa: F401
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import rankdata
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import roc_auc_score

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    PRIMARY_LABELS,
    SHORT_NAMES,
)
from case_studies.utils.insight_chapter import (
    SYMMETRY_TABLE_SCHEMA,
    collect_fold_ic_per_cs,
    collect_gbm_checkpoint_trajectories,
    collect_grid_per_cs,
    collect_multi_label_per_cs,
    collect_rank1_per_cs,
    discover_symmetry_pairs,
    load_gbm_feature_importance,
    parse_gbm_config,
    plot_cross_cs_forest,
)
from case_studies.utils.model_analysis import (
    load_metrics_from_registry,
    load_predictions,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_with_alt

# 使用数组和 eval_set 拟合时，LightGBM 会记录自动生成的特征名，而预测用的数组没有可供比较的特征名，所以 sklearn 每次预测都会发出警告。仅过滤这一条消息，保留同类其他警告；拟合与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

# %% tags=["parameters"]
FAMILY = "gbm"
BASELINE_FAMILY = "linear"
SEED = 42


# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-scope-and-coverage"></a>
#
# ## 1. 范围与覆盖情况
#
# GBM 网格包含四种树深设置（7／15／31／63 个叶子）与三种回归损失函数（MSE／MAE／Huber）的组合，每种配置在 10 个提升迭代检查点上评估。方向标签另有二元逻辑损失的设置。主要指标是主标签上逐日横截面 Spearman IC 的均值及其 HAC 置信区间（`prediction_metrics.ic_mean_daily`、`ic_ci_lo`、`ic_ci_hi`、`ic_t_hac`）。第 11 章的线性模型系列和 TabM（`tabular_dl`）作为基准一并加载。

# %%
coverage_rows = []
for cs in CASE_STUDY_IDS:
    primary = PRIMARY_LABELS[cs]
    gbm = load_metrics_from_registry(cs, families=[FAMILY])
    tabm = load_metrics_from_registry(cs, families=["tabular_dl"])
    lin = load_metrics_from_registry(cs, families=[BASELINE_FAMILY])
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[cs],
            "primary_label": primary,
            "gbm_labels": gbm["label"].n_unique() if not gbm.is_empty() else 0,
            "gbm_configs_primary": (
                gbm.filter(pl.col("label") == primary)["config_name"].n_unique()
                if not gbm.is_empty()
                else 0
            ),
            "tabm_configs": tabm["config_name"].n_unique() if not tabm.is_empty() else 0,
            "linear_present": not lin.is_empty(),
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
# 显示文字：各案例中 GBM／TabM／线性模型的覆盖情况（主标签及已训练的标签）：
print("GBM / TabM / Linear coverage per case study (primary label and labels trained):")
coverage_df

# %% [markdown]
# <a id="2-cross-cs-forest-of-highest-ic-gbm-configurations"></a>
#
# ## 2. 各案例 IC 最高的 GBM 配置：森林图
#
# 对每个案例，绘制主标签上日均 IC 最高的 GBM 配置及其 HAC 区间。实心标记表示 $|t_{HAC}| > 2$（置信区间不包含零），空心标记表示区间与零重叠。

# %%
gbm_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
)
# 显示文字：各案例 IC 最高的 GBM 配置（主标签，日均 IC 与 HAC 95% 置信区间）：
print(
    "Highest-IC GBM configuration per case study (primary label, average daily IC ± HAC 95 % CI):"
)
gbm_rank1.select(
    "short_name",
    "label",
    "config_name",
    pl.col("checkpoint_value").cast(pl.Int64).alias("trees"),
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_ci_lo").round(4).alias("ci_lo"),
    pl.col("ic_ci_hi").round(4).alias("ci_hi"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
    pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
)

# %%
fig, forest_ax = plot_cross_cs_forest(
    gbm_rank1,
    family=FAMILY,
    title="Highest-IC GBM per case study, with HAC intervals",
)
# 显示文字：日均 IC（HAC 95% 置信区间）
forest_ax.set_xlabel("Average daily IC (HAC 95 % CI)")
# 显示文字：森林图每行对应一个案例的主标签，展示日均 IC 及其 HAC 区间。垂直参考线位于零。实心点表示区间不含零，空心点表示区间包含零。
show_with_alt(
    fig,
    "Forest plot of average daily IC with a HAC interval, one row per case study on its "
    "primary label, against a vertical line at zero. A filled marker is an interval that "
    "excludes zero and an open one an interval that does not.",
)

# %% [markdown]
# 下一个单元根据入选记录生成跨案例结论，只会引用本次实际计算出的案例名称和数值。

# %%
clear_zero = gbm_rank1.filter((pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))[
    "short_name"
].to_list()
overlap_zero = gbm_rank1.filter((pl.col("ic_ci_lo") <= 0) & (pl.col("ic_ci_hi") >= 0))[
    "short_name"
].to_list()
# 显示文字：**计算结果解读。** 在 `{gbm_rank1.height}` 个案例中，`{len(clear_zero)}` 个的 GBM HAC 区间不含零（`{', '.join(clear_zero) or 'none'}`）。区间与零重叠的案例有：`{', '.join(overlap_zero) or 'none'}`。
display(
    Markdown(
        "**Computed reading.** "
        f"The GBM HAC interval excludes zero for {len(clear_zero)} of "
        f"{gbm_rank1.height} case studies ({', '.join(clear_zero) or 'none'}). "
        f"It overlaps zero for {', '.join(overlap_zero) or 'none'}."
    )
)

# %% [markdown]
# <a id="3-within-family-comparison"></a>
#
# ## 3. GBM 系列内部比较
#
# 每项设计选择能使主标签的 IC 改变多少？下面按网格的结构分三节考察损失函数（3a）、树深（3b）和不同检查点下的变化（3c）。每项都配 HAC 区间，以便判断不同设置的结果能否区分。


# %%
grid_primary = collect_grid_per_cs(
    CASE_STUDY_IDS,
    FAMILY,
    config_parser=parse_gbm_config,
)
grid_regression = grid_primary.filter(pl.col("objective_kind") == "regression")
# 显示文字：按（案例、配置）列出的 GBM 网格：共 `{grid_primary.height}` 行，其中 `{grid_regression.height}` 行为回归结果。
print(
    f"Per-(CS, config) GBM grid: {grid_primary.height} rows total, "
    f"{grid_regression.height} regression rows."
)

# %% [markdown]
# <a id="3a-loss-function-mse--mae--huber"></a>
#
# ### 3a. 损失函数（MSE／MAE／Huber）
#
# 对于每个案例，先在采用同一种回归损失函数的配置中选出 IC 最高者，再将三种损失函数对应的 IC 并排绘制，附上各自的 HAC 区间线。

# %%
loss_best = (
    grid_regression.sort("ic_mean_daily", descending=True, nulls_last=True)
    .unique(subset=["case_study", "loss"], keep="first")
    .filter(pl.col("loss").is_in(["mse", "mae", "huber"]))
)

# %%
losses_present = ["mse", "mae", "huber"]
loss_colors = {
    "mse": COLORS["neutral"],
    "mae": COLORS["blue"],
    "huber": COLORS["copper"],
}
cs_order = sorted(loss_best["short_name"].unique().to_list())

# %% [markdown]
# 辅助函数添加柱形和区间，在相邻笔记本单元之间不渲染未完成的图形。


# %%
def add_loss_bars(ax: plt.Axes, x: np.ndarray, width: float) -> None:
    for i, loss in enumerate(losses_present):
        sub = loss_best.filter(pl.col("loss") == loss)
        ic, err_lo, err_hi = [], [], []
        for cs in cs_order:
            row = sub.filter(pl.col("short_name") == cs)
            if row.height == 0:
                ic.append(np.nan)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                r = row.row(0, named=True)
                ic.append(r["ic_mean_daily"])
                err_lo.append(r["ic_mean_daily"] - r["ic_ci_lo"])
                err_hi.append(r["ic_ci_hi"] - r["ic_mean_daily"])
        ax.bar(
            x + (i - 1) * width,
            np.array(ic, dtype=float),
            width=width,
            yerr=np.vstack([err_lo, err_hi]),
            capsize=2,
            color=loss_colors[loss],
            alpha=0.9,
            label=loss.upper(),
        )


# %% [markdown]
# 统一的标签和零参考线使各组置信区间便于比较。

# %%
fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(cs_order))
width = 0.26
add_loss_bars(ax, x, width)
ax.set_xticks(x)
ax.set_xticklabels(cs_order, rotation=35, ha="right")
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
# 显示文字：日均 IC（HAC 95% 置信区间）
ax.set_ylabel("Average daily IC (HAC 95 % CI)")
# 显示文字：各案例、各损失函数下 IC 最高的 GBM
ax.set_title("Highest-IC GBM by loss function and case study")
ax.legend(frameon=False, fontsize=9, loc="best")
# 显示文字：日均 IC 分组柱状图。每个案例为一组，每种损失函数对应一根柱，参考线位于零。
show_with_alt(
    fig,
    "Grouped bars of average daily IC, one group per case study and one bar per loss "
    "function, against a line at zero.",
)

# %%
# 汇总：针对每个案例，三种损失函数中哪一种取得最高 IC？
loss_top_per_cs = (
    loss_best.sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("short_name", maintain_order=True)
    .first()
    .group_by("loss", maintain_order=True)
    .len()
    .rename({"len": "n_cs_with_highest_ic"})
    .sort(["n_cs_with_highest_ic", "loss"], descending=[True, False])
)
# 显示文字：各案例中取得最高 IC 的损失函数（统计主标签为回归目标的案例数）：
print(
    "Loss function achieving the highest IC per case study (count across regression-primary CSs):"
)
loss_top_per_cs

# %%
loss_count_text = ", ".join(
    f"{row['loss'].upper()}: {row['n_cs_with_highest_ic']}"
    for row in loss_top_per_cs.iter_rows(named=True)
)
# 显示文字：**损失函数比较结果。** 各损失函数取得最高 IC 的次数为 `{loss_count_text}`。可结合图上的 HAC 区间判断同一子图中能否区分不同损失函数的表现。
display(
    Markdown(
        f"**Computed loss comparison.** Highest-IC loss counts are {loss_count_text}. "
        "The plotted HAC intervals show whether within-panel loss differences are resolved."
    )
)

# %% [markdown]
# <a id="3b-tree-depth-heatmap"></a>
#
# ### 3b. 树深热力图
#
# 在每个案例内，将 7／15／31／63 个叶子的每种设置所能达到的最高 IC 填入热力图单元格。若子图中出现清晰的对角线结构，说明存在受偏好的深度；若沿叶子数方向几乎没有变化，则在当前信噪比下，调节深度所产生的差别难以辨别。

# %%
depth_pivot = (
    grid_regression.filter(pl.col("leaves").is_not_null())
    .group_by(["short_name", "leaves"], maintain_order=True)
    .agg(pl.col("ic_mean_daily").max().alias("ic"))
    .sort(["short_name", "leaves"])
)
ic_matrix = depth_pivot.pivot(index="short_name", on="leaves", values="ic").sort("short_name")
leaf_cols = sorted(
    [c for c in ic_matrix.columns if c != "short_name"],
    key=lambda s: int(s),
)
matrix_values = ic_matrix.select(leaf_cols).to_numpy()
cs_labels = ic_matrix["short_name"].to_list()

fig, ax = plt.subplots(figsize=(7.5, 5))
vmax = float(np.nanmax(np.abs(matrix_values))) if np.isfinite(matrix_values).any() else 0.05
diverging_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
im = ax.imshow(matrix_values, cmap=diverging_cmap, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(np.arange(len(leaf_cols)))
ax.set_xticklabels([f"{c} leaves" for c in leaf_cols])
ax.set_yticks(np.arange(len(cs_labels)))
ax.set_yticklabels(cs_labels)
for i in range(len(cs_labels)):
    for j in range(len(leaf_cols)):
        v = matrix_values[i, j]
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:+.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color=COLORS["silver"] if abs(v) > 0.6 * vmax else COLORS["neutral"],
            )
# 显示文字：各案例、各叶子数设置下 IC 最高的 GBM
ax.set_title("Highest-IC GBM by leaf profile and case study")
# 显示文字：日均 IC
fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label="Average daily IC")
# 显示文字：日均 IC 热力图，每行代表一个案例，每列代表一种叶子数设置，单元格颜色按色标表示其数值。
show_with_alt(
    fig,
    "Heatmap of average daily IC with one row per case study and one column per leaf "
    "count, each cell shaded by its value against the colour bar.",
)

# %%
depth_spread = (
    depth_pivot.group_by("short_name", maintain_order=True)
    .agg(
        min_ic=pl.col("ic").min(),
        max_ic=pl.col("ic").max(),
        n_leaf_profiles=pl.col("leaves").n_unique(),
    )
    .with_columns(spread=pl.col("max_ic") - pl.col("min_ic"))
    .sort("spread", descending=True)
)
widest_depth = depth_spread.row(0, named=True)
# 显示文字：**深度比较结果。** 在此快照中，`{widest_depth['short_name']}` 不同叶子数设置之间的 IC 极差最大（`{widest_depth['n_leaf_profiles']}` 种设置的 IC 相差 `{widest_depth['spread']:+.4f}`）。应将各极差与相应子图的 HAC 区间对照，不能因某个点估计最大就断定差异已经可以区分。
display(
    Markdown(
        f"**Computed depth comparison.** {widest_depth['short_name']} has the widest "
        f"leaf-profile range in this snapshot ({widest_depth['spread']:+.4f} IC across "
        f"{widest_depth['n_leaf_profiles']} profiles). Read each range against that panel's "
        "HAC interval rather than treating the largest point estimate as a resolved difference."
    )
)

# %% [markdown]
# <a id="3c-checkpoint-dynamics"></a>
#
# ### 3c. 提升迭代检查点的变化
#
# IC 最高的检查点处于提升过程的哪个阶段？对每个案例，选取验证集 IC 最高的 GBM 配置，绘制其平均横截面 IC 随提升迭代检查点变化的曲线（树的数量为 50–500）。曲线来自提升训练程序在训练期间写入的 `learning_curves.parquet`；经早停选出的最终检查点的 IC 将写入 `prediction_metrics` 的入选记录。

# %%
ckpt_df = collect_gbm_checkpoint_trajectories(gbm_rank1)
if ckpt_df.is_empty() or "short_name" not in ckpt_df.columns:
    msg = (
        "collect_gbm_checkpoint_trajectories returned no rows - "
        "learning_curves.parquet is missing for every case study. "
        "Re-run the GBM boosting sweep before this notebook."
    )
    raise RuntimeError(msg)
# 显示文字：`{ckpt_df['short_name'].n_unique()}` 个案例的逐检查点 IC（`{ckpt_df.height}` 行“案例、迭代次数”组合）。
print(
    f"Per-checkpoint IC for {ckpt_df['short_name'].n_unique()} case studies "
    f"({ckpt_df.height} (CS, iteration) rows)."
)

# %%
# 按各案例 IC 达到峰值时的迭代次数排序，次数相同则按峰值大小排序。
peak_table = (
    ckpt_df.group_by("short_name", maintain_order=True)
    .agg(
        pl.col("iteration")
        .filter(pl.col("ic_mean") == pl.col("ic_mean").max())
        .first()
        .alias("argmax_iter"),
        pl.col("ic_mean").max().alias("max_ic"),
    )
    .sort(["argmax_iter", "max_ic"], descending=[False, True])
)
cs_order = peak_table["short_name"].to_list()

# %% [markdown]
# 使用小多图，使各条曲线各有自己的坐标轴，同时共用树数量预算。

# %%
fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True)
for i, cs in enumerate(cs_order):
    ax = axes.flat[i]
    sub = ckpt_df.filter(pl.col("short_name") == cs).sort("iteration")
    cfg = sub["config_name"].first()
    x = sub["iteration"].to_numpy()
    ic = sub["ic_mean"].to_numpy()
    color = COLORS["blue"]
    argmax = int(x[ic.argmax()])
    ax.plot(x, ic, "o-", color=color, linewidth=1.6, markersize=4)
    ax.axvline(argmax, color=color, linewidth=0.6, linestyle=":", alpha=0.7)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.6, linestyle="--")
    ax.set_title(f"{cs}  ({cfg.replace('_', ' ')})", fontsize=9)
    if i % 3 == 0:
        # 显示文字：IC（各折均值）
        ax.set_ylabel("IC (mean across folds)")
    if i // 3 == 2:
        # 显示文字：提升迭代次数
        ax.set_xlabel("Boosting iteration")
min_peak = int(peak_table["argmax_iter"].min())
max_peak = int(peak_table["argmax_iter"].max())
# 显示文字：各案例验证集 IC 随提升迭代次数的变化
fig.suptitle("Validation IC against boosting iteration, per case study", fontsize=10)
# 显示文字：每个案例一个小图，绘制其入选配置的验证集 IC 随提升迭代次数的变化，并标出峰值。
show_with_alt(
    fig,
    "One small panel per case study, each showing validation IC against boosting "
    "iteration for that case study's selected configuration, with the peak marked.",
)

# %%
peak_table

# %%
early_peaks = peak_table.filter(pl.col("argmax_iter") <= 150)["short_name"].to_list()
budget_peaks = peak_table.filter(pl.col("argmax_iter") == max_peak)["short_name"].to_list()
# 显示文字：**检查点结果。** 在全部 `{peak_table.height}` 个子图中，有 `{len(early_peaks)}` 个在树数不超过 150 棵时达到峰值（`{', '.join(early_peaks) or 'none'}`）。在观测到的树数上限 `{max_peak}` 棵处达到峰值的子图有 `{len(budget_peaks)}` 个（`{', '.join(budget_peaks) or 'none'}`）。
display(
    Markdown(
        f"**Computed checkpoint reading.** {len(early_peaks)} of {peak_table.height} panels "
        f"peak by 150 trees ({', '.join(early_peaks) or 'none'}). "
        f"{len(budget_peaks)} peak at the observed {max_peak}-tree boundary "
        f"({', '.join(budget_peaks) or 'none'})."
    )
)

# %% [markdown]
# <a id="4-stability-and-uncertainty"></a>
#
# ## 4. 稳定性与不确定性
#
# 主要指标是日均 IC 及其 HAC 置信区间。逐折 IC 用于诊断稳定性，验证集到留出集的衰减用于诊断泛化能力。

# %% [markdown]
# <a id="4a-per-fold-ic-distribution"></a>
#
# ### 4a. 逐折 IC 分布
#
# 取每个案例 IC 最高的 GBM 配置，用箱线图叠加散点展示其逐折 IC 分布。可与第 11 章第 4 节的线性模型子图对照，理解 GBM 在各折间的稳定性。

# %%
gbm_fold = collect_fold_ic_per_cs(gbm_rank1)
gbm_fold_summary = (
    gbm_fold.group_by(["case_study", "short_name"], maintain_order=True)
    .agg(
        n_folds=pl.col("ic").count(),
        median=pl.col("ic").median(),
        std=pl.col("ic").std(),
        pct_positive=(pl.col("ic") > 0).mean(),
    )
    .sort("median", descending=True)
)
# 显示文字：IC 最高的 GBM 配置的逐折 IC 汇总（主标签）：
print("Per-fold IC summary for the highest-IC GBM configuration (primary label):")
gbm_fold_summary

# %%
order = gbm_rank1.sort("ic_mean_daily", descending=True)["short_name"].to_list()
present = [c for c in order if c in gbm_fold["short_name"].unique().to_list()]

fig, ax = plt.subplots(figsize=(11, 4.5))
data = [gbm_fold.filter(pl.col("short_name") == cs)["ic"].to_numpy() for cs in present]
positions = np.arange(len(present))
ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
for i, arr in enumerate(data):
    if len(arr):
        ax.scatter(np.full(len(arr), i), arr, alpha=0.5, s=14, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_xticks(positions)
ax.set_xticklabels(present, rotation=30, ha="right")
# 显示文字：逐折 Spearman IC
ax.set_ylabel("Per-fold Spearman IC")
# 显示文字：IC 最高的 GBM 配置的逐折 IC
ax.set_title("Per-fold IC of the highest-IC GBM configuration")
# 显示文字：每个案例一个箱线图，表示逐折 Spearman IC。叠加的点代表各折，虚线位于零。
show_with_alt(
    fig,
    "Box plots of per-fold Spearman IC, one box per case study with the individual folds "
    "overlaid as points, against a dashed line at zero.",
)

# %%
gbm_positive_majority = gbm_fold_summary.filter(pl.col("pct_positive") > 0.5)[
    "short_name"
].to_list()
gbm_min_folds = int(gbm_fold_summary["n_folds"].min())
# 显示文字：**逐折诊断结果。** `{gbm_fold_summary.height}` 条入选 GBM 记录中，`{len(gbm_positive_majority)}` 条有超过半数的折取得正 IC（`{', '.join(gbm_positive_majority) or 'none'}`）。按入选配置精确匹配的面板最少包含 `{gbm_min_folds}` 折；统计推断仍应依据日度序列的 HAC 结果。
display(
    Markdown(
        f"**Computed fold diagnostic.** {len(gbm_positive_majority)} of "
        f"{gbm_fold_summary.height} selected GBM rows have a positive-fold majority "
        f"({', '.join(gbm_positive_majority) or 'none'}). The smallest exact fold panel "
        f"contains {gbm_min_folds} folds; inference remains attached to the daily HAC series."
    )
)

# %% [markdown]
# <a id="4b-validation--holdout-decay-dumbbell"></a>
#
# ### 4b. 验证集至留出集的衰减：哑铃图
#
# 当留出集评估所需的重新训练已经完成时，用哑铃图连接验证折 IC 和嵌套留出集 IC。注册表中缺少 GBM 留出集记录的案例会被排除，并明确说明缺口。


# %%
HOLDOUT_QUERY = """
    SELECT p.prediction_hash, t.training_hash, t.config_name,
           pm.ic_mean_daily, pm.ic_ci_lo, pm.ic_ci_hi, pm.ic_n_days
    FROM prediction_metrics pm
    JOIN prediction_sets p ON pm.prediction_hash = p.prediction_hash
    JOIN training_runs t ON p.training_hash = t.training_hash
    WHERE t.family = ? AND t.label = ? AND t.config_name = ? AND p.split = 'holdout'
"""


# %%
def load_selected_holdout(case_study: str, family: str, config_name: str) -> dict | None:
    # 中文说明
    # 为验证集选出的配置加载唯一匹配的留出集记录。
    """Load one unique holdout row for the validation-selected configuration."""
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    primary = PRIMARY_LABELS[case_study]
    rows = db.execute(
        HOLDOUT_QUERY,
        (family, primary, config_name),
    ).fetchall()
    db.close()
    valid = [
        row
        for row in rows
        if row[6] is not None
        and row[6] > 0
        and all(value is not None and np.isfinite(value) for value in row[3:7])
    ]
    if not valid:
        return None
    if len(valid) != 1:
        raise RuntimeError(f"Ambiguous holdout rows for {case_study}/{family}/{config_name}")
    row = valid[0]
    return {
        "case_study": case_study,
        "short_name": SHORT_NAMES[case_study],
        "label": primary,
        "prediction_hash": row[0],
        "training_hash": row[1],
        "config_name": row[2],
        "holdout_ic": row[3],
        "holdout_ci_lo": row[4],
        "holdout_ci_hi": row[5],
        "holdout_n_days": row[6],
    }


# %%
holdout_rows = []
for selected in gbm_rank1.iter_rows(named=True):
    holdout = load_selected_holdout(
        selected["case_study"],
        FAMILY,
        selected["config_name"],
    )
    if holdout is not None:
        holdout_rows.append(holdout)
holdout_df = pl.DataFrame(holdout_rows) if holdout_rows else pl.DataFrame()
# 显示文字：`{gbm_rank1.height}` 个案例中，`{holdout_df.height}` 个可提供验证集所选 GBM 配置的留出集结果。
print(
    f"GBM holdout for the validation-selected configuration is available for "
    f"{holdout_df.height} of {gbm_rank1.height} case studies."
)

# %% [markdown]
# 绘图前，将可用记录与验证集选出的配置对齐。

# %% [markdown]
# 用线段和端点区间展示每项变化的方向和不确定性。

# %%
if not holdout_df.is_empty():
    val_lookup = {r["case_study"]: r for r in gbm_rank1.iter_rows(named=True)}
    decay_rows = []
    for r in holdout_rows:
        v = val_lookup.get(r["case_study"])
        if v is None:
            continue
        decay_rows.append(
            {
                "short_name": r["short_name"],
                "val_ic": v["ic_mean_daily"],
                "val_lo": v["ic_ci_lo"],
                "val_hi": v["ic_ci_hi"],
                "holdout_ic": r["holdout_ic"],
                "holdout_lo": r["holdout_ci_lo"],
                "holdout_hi": r["holdout_ci_hi"],
            }
        )
    decay_df = pl.DataFrame(decay_rows).sort("val_ic", descending=True)


# %% [markdown]
# 用图例区分端点的含义和各线段的方向。


# %%
def holdout_legend() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color=COLORS["blue"], label="Validation"),
        Line2D([0], [0], marker="D", color=COLORS["amber"], label="Holdout"),
        Line2D([0], [0], color=COLORS["positive"], linewidth=2, label="Holdout ≥ Val"),
        Line2D([0], [0], color=COLORS["negative"], linewidth=2, label="Holdout < Val"),
    ]


# %% [markdown]
# 在一个渲染单元里画完整张哑铃图，避免 Jupyter 捕获到未完成的图。


# %%
def plot_holdout_decay(decay_df: pl.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.5 * decay_df.height + 1)))
    y = np.arange(decay_df.height)
    val, ho = decay_df["val_ic"].to_numpy(), decay_df["holdout_ic"].to_numpy()
    val_lo, val_hi = decay_df["val_lo"].to_numpy(), decay_df["val_hi"].to_numpy()
    ho_lo, ho_hi = decay_df["holdout_lo"].to_numpy(), decay_df["holdout_hi"].to_numpy()
    for i in range(decay_df.height):
        color = COLORS["positive"] if ho[i] >= val[i] else COLORS["negative"]
        ax.plot([val[i], ho[i]], [i, i], color=color, linewidth=2.2, zorder=1)
    ax.errorbar(val, y, xerr=[val - val_lo, val_hi - val], fmt="o", color=COLORS["blue"], capsize=3)
    ax.errorbar(ho, y, xerr=[ho - ho_lo, ho_hi - ho], fmt="D", color=COLORS["amber"], capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(decay_df["short_name"].to_list())
    ax.invert_yaxis()
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    # 显示文字：日均 IC（HAC 95% 置信区间）
    ax.set_xlabel("Average daily IC (HAC 95 % CI)")
    # 显示文字：IC 最高的 GBM 配置在验证集与留出集上的 IC
    ax.set_title("Validation and holdout IC for the highest-IC GBM configuration")
    ax.legend(handles=holdout_legend(), loc="best", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# %% [markdown]
# 仅当留出集中有精确对应入选配置的记录时，才渲染完成的图表。

# %%
if holdout_df.is_empty():
    # 显示文字：**没有留出集图表**：本次运行的各个案例均没有入选 GBM 配置的留出集结果，因此没有可与验证集 IC 配对的数值。
    display(
        Markdown(
            "**No holdout chart**: no case study in this run has a holdout result for its "
            "selected GBM configuration, so there is nothing to join a validation IC to."
        )
    )
else:
    fig = plot_holdout_decay(decay_df)
    # 显示文字：每个案例对应一条水平线，连接验证集 IC 与留出集 IC，两端各有一个标记，零位置画有虚线。
    show_with_alt(
        fig,
        "One horizontal line per case study joining its validation IC to its holdout IC, "
        "with a marker at each end, against a dashed line at zero.",
    )

# %%
holdout_names = holdout_df["short_name"].to_list() if not holdout_df.is_empty() else []
# 显示文字：**留出集覆盖结果。** `{gbm_rank1.height}` 个案例中，`{len(holdout_names)}` 个有精确对应验证集所选 GBM 配置的主标签留出集记录（`{', '.join(holdout_names) or 'none'}`）。覆盖稀少时不对总体衰减作结论。
display(
    Markdown(
        f"**Computed holdout coverage.** The validation-selected GBM configuration has an "
        f"exact primary-label holdout row for {len(holdout_names)} of {gbm_rank1.height} "
        f"case studies ({', '.join(holdout_names) or 'none'}). No aggregate decay claim is "
        "made when this coverage is sparse."
    )
)

# %% [markdown]
# <a id="5-gbm-versus-linear"></a>
#
# ## 5. GBM 与线性模型
#
# 相较于完整覆盖评估样本的最优线性配置，每个案例采用 GBM 后，日均 IC 提高了多少？以下从两个角度作描述性比较：主标签上的点估计（5a），以及在不同标签上得到的同一类差值（5b）。两个模型系列各自的 HAC 区间均来自按时间顺序排列的日度 IC 序列；一对折级汇总不能用来估计差值的不确定性。

# %%
linear_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family=BASELINE_FAMILY,
)
linear_fold = collect_fold_ic_per_cs(linear_rank1)


# %% [markdown]
# `select_rank1` 保证一个模型系列内的候选配置具有可比性，即使用相同的折和相同的评估天数，但这个约束只限于系列内部。两个系列可能各自内部可比，彼此的评分窗口却并不相同，下文打印的天数就能揭示这种差异。直接将这样一对结果相减，会把窗口差异归给模型系列，因此剔除这些组合。

# %%
delta_all = (
    gbm_rank1.select(
        "case_study",
        "short_name",
        pl.col("ic_mean_daily").alias("gbm_ic"),
        pl.col("ic_n_days").alias("gbm_days"),
        pl.col("prediction_hash").alias("gbm_prediction_hash"),
    )
    .join(
        linear_rank1.select(
            "case_study",
            pl.col("ic_mean_daily").alias("linear_ic"),
            pl.col("ic_n_days").alias("linear_days"),
            pl.col("prediction_hash").alias("linear_prediction_hash"),
        ),
        on="case_study",
        how="inner",
    )
    .with_columns(delta=pl.col("gbm_ic") - pl.col("linear_ic"))
    .sort("delta", descending=True)
)
delta_excluded = delta_all.filter(pl.col("gbm_days") != pl.col("linear_days"))
delta_primary = delta_all.filter(pl.col("gbm_days") == pl.col("linear_days"))

if not delta_excluded.is_empty():
    # 显示文字：**因覆盖不一致而排除：** 在 `{delta_all.height}` 个案例中，有 `{delta_excluded.height}` 个案例的入选 GBM 与入选线性配置的评分天数不同。两者的差值会将窗口效应混入系列效应，因此下图略去这些案例。
    display(
        Markdown(
            f"**Excluded for unequal coverage:** {delta_excluded.height} of "
            f"{delta_all.height} case studies have a selected GBM and a selected Linear configuration scored "
            "over a different number of days. Their difference would mix a window "
            "effect into a family effect, so they are left out of the chart below."
        )
    )
    display(delta_excluded.select("short_name", "gbm_days", "linear_days"))

if delta_primary.is_empty():
    # 显示文字：**无法比较。** 没有案例同时具备按相同天数评分的入选 GBM 和线性配置，因此没有可报告的匹配主标签差值。
    display(
        Markdown(
            "**No comparison is possible.** No case study has a selected GBM and a "
            "selected Linear configuration scored over the same number of days, so there "
            "is no matched primary-label delta to report."
        )
    )
else:
    # 显示文字：完整覆盖匹配后，GBM 减去线性模型的日均 IC 差值（描述性比较）：
    print("Descriptive GBM minus Linear daily-IC delta at matched full coverage:")
    display(
        delta_primary.select(
            "short_name",
            pl.col("gbm_ic").round(4),
            pl.col("linear_ic").round(4),
            pl.col("delta").round(4),
            "gbm_days",
            "linear_days",
        )
    )

# %%
if not delta_primary.is_empty():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(delta_primary.height)
    delta = delta_primary["delta"].to_numpy()
    colors = [COLORS["blue"] if value >= 0 else COLORS["amber"] for value in delta]
    ax.barh(y, delta, color=colors, alpha=0.9)
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(delta_primary["short_name"].to_list())
    ax.invert_yaxis()
    # 显示文字：日均 IC 点估计之差（GBM − 线性模型）
    ax.set_xlabel("Average daily IC point-estimate delta (GBM - Linear)")
    # 显示文字：主标签上覆盖匹配的 GBM 与线性模型之差
    ax.set_title("Matched-coverage GBM minus Linear at the primary label")
    # 显示文字：水平柱状图显示在评估覆盖匹配的情况下，GBM 与线性模型的日均 IC 之差。每个案例一根柱，零处画有参考线。
    show_with_alt(
        fig,
        "Horizontal bars of the difference in average daily IC between the GBM and the "
        "linear model on matched coverage, one bar per case study, against a line at zero.",
    )

# %%
n_positive = delta_primary.filter(pl.col("delta") > 0).height
# 显示文字：**比较结果。** 两个系列均有入选配置的案例共 `{delta_all.height}` 个，其中 `{delta_primary.height}` 个案例的两种入选配置按相同天数评分，GBM 在其中 `{n_positive}` 个案例取得较高的日均 IC 点估计。本图只作描述性比较：两个系列各自根据日度序列估计 HAC 区间，因此不能为差值给出基于配对折的置信结论。
display(
    Markdown(
        f"**Computed comparison.** GBM has the higher daily-IC point estimate in "
        f"{n_positive} of the {delta_primary.height} case studies whose two selections were "
        f"scored over the same number of days, out of {delta_all.height} with a selection in "
        "both families. This chart is descriptive: the two model families have separate "
        "daily-series HAC intervals, so no paired-fold confidence claim is attached to "
        "their difference."
    )
)

# %% [markdown]
# <a id="5b-gbm-minus-linear-faceted-by-label"></a>
#
# ### 5b. GBM 与线性模型之差，按标签分组展示
#
# 主标签差值对于每个案例只反映一个预测期限。将两个系列都训练过的全部标签分别展示，有助于判断在同一个案例内，GBM 的优势（或缺乏优势）是否在不同期限上一致。


# %%
HORIZON_EXCLUSIONS = {
    (
        "nasdaq100_microstructure",
        "gbm",
        "fwd_ret_5m",
    ): "two complete GBM candidates tie for rank one in the provisional registry",
    (
        "sp500_equity_option_analytics",
        "linear",
        "fwd_ret_risk_adj_5d",
    ): "five complete Linear candidates tie for rank one",
}


def regression_labels(cs: str, family: str) -> list[str]:
    df = load_metrics_from_registry(cs, families=[family])
    if df.is_empty():
        return []
    return [
        lbl
        for lbl in df["label"].unique().to_list()
        if lbl is not None
        and lbl.startswith("fwd_ret_")
        and "spot" not in lbl
        and (cs, family, lbl) not in HORIZON_EXCLUSIONS
    ]


# %% [markdown]
# 两类模型都经过同一套完整覆盖筛选，使各自的入选配置与同系列内其他配置可比；该筛选并不保证两个系列的入选结果彼此可比，因此以下连接操作只保留二者评分天数相同的单元格。

# %%
gbm_horizon = collect_multi_label_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
    labels=lambda cs: regression_labels(cs, FAMILY),
)
lin_horizon = collect_multi_label_per_cs(
    CASE_STUDY_IDS,
    family=BASELINE_FAMILY,
    labels=lambda cs: regression_labels(cs, BASELINE_FAMILY),
)

# %% [markdown]
# 有两个可选的“系列、标签”组合无法唯一确定：纳斯达克 100 的 GBM 在 `fwd_ret_5m` 上有两个完整覆盖且排名第一的候选，标普股票与期权的线性模型在 `fwd_ret_risk_adj_5d` 上有五个。这两个组合都予以排除，避免任意挑选。本笔记本保留主标签及所有可以唯一确定的系列与标签组合。

# %% [markdown]
# 将案例与标签匹配的记录组合起来，形成描述模型系列差异的面板。

# %%
facet_all = (
    gbm_horizon.select(
        "case_study",
        "short_name",
        "label",
        pl.col("ic_mean_daily").alias("gbm_ic"),
        pl.col("ic_n_days").alias("gbm_days"),
    )
    .join(
        lin_horizon.select(
            "case_study",
            "label",
            pl.col("ic_mean_daily").alias("lin_ic"),
            pl.col("ic_n_days").alias("lin_days"),
        ),
        on=["case_study", "label"],
        how="inner",
    )
    .with_columns(delta=pl.col("gbm_ic") - pl.col("lin_ic"))
    .sort(["short_name", "label"])
)
# 沿用 5a 的跨系列覆盖规则：各系列入选配置在各自系列内部可比，并不能由此认定它们彼此可比。
facet_excluded = facet_all.filter(pl.col("gbm_days") != pl.col("lin_days"))
facet_df = facet_all.filter(pl.col("gbm_days") == pl.col("lin_days"))

if not facet_excluded.is_empty():
    # 显示文字：**因覆盖不一致而排除：** `{facet_all.height}` 个（案例、标签）组合中，`{facet_excluded.height}` 个配对中的入选配置评分天数不同。
    display(
        Markdown(
            f"**Excluded for unequal coverage:** {facet_excluded.height} of "
            f"{facet_all.height} (case study, label) cells pair selections scored over a "
            "different number of days."
        )
    )
    display(facet_excluded.select("short_name", "label", "gbm_days", "lin_days"))

if facet_df.is_empty():
    # 显示文字：**无法比较。** 没有任何（案例、标签）组合的入选 GBM 与入选线性配置按相同天数评分。
    display(
        Markdown(
            "**No comparison is possible.** No (case study, label) cell pairs a selected "
            "GBM and a selected Linear configuration scored over the same number of days."
        )
    )
else:
    # 显示文字：`{facet_df.height}` 个评估覆盖匹配的（案例、标签）组合中，GBM 减去线性模型的差值：
    print(f"GBM-minus-Linear deltas across {facet_df.height} matched-coverage (CS, label) cells:")
    display(
        facet_df.select(
            "short_name",
            "label",
            pl.col("gbm_ic").round(4).alias("gbm"),
            pl.col("lin_ic").round(4).alias("lin"),
            pl.col("delta").round(4).alias("delta"),
            "gbm_days",
            "lin_days",
        )
    )

# %%
if not facet_df.is_empty():
    cs_sorted = sorted(facet_df["short_name"].unique().to_list())
    fig, ax = plt.subplots(figsize=(11, max(3.5, 0.45 * facet_df.height + 1.5)))
    y_off = 0
    yticks, ylabels = [], []
    for cs in cs_sorted:
        sub = facet_df.filter(pl.col("short_name") == cs)
        for r in sub.iter_rows(named=True):
            color = COLORS["blue"] if r["delta"] >= 0 else COLORS["amber"]
            ax.barh(y_off, r["delta"], color=color, height=0.65, alpha=0.9)
            yticks.append(y_off)
            ylabels.append(f"{cs} · {r['label']}")
            y_off += 1
        y_off += 0.5  # 案例之间的间距
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    # 显示文字：日均 IC 差值（GBM − 线性模型）
    ax.set_xlabel("Average daily IC delta (GBM − Linear)")
    # 显示文字：各案例内按标签比较 GBM 与线性模型之差
    ax.set_title("GBM minus Linear, by label within each case study")
    # 显示文字：水平柱表示 GBM 与线性模型的 IC 差值，每个标签一根柱，按案例分组，零处有参考线。
    show_with_alt(
        fig,
        "Horizontal bars of the IC difference between the GBM and the linear model, one "
        "bar per label grouped by case study, against a line at zero.",
    )

# %%
if facet_df.is_empty():
    # 显示文字：**无法比较预测期限。** 每个（案例、标签）组合中，两种入选配置的评分天数都不同，因此没有覆盖匹配的 IC 差值范围可报告。
    display(
        Markdown(
            "**No horizon comparison.** Every (case study, label) cell paired selections "
            "scored over a different number of days, so there is no matched range to "
            "report."
        )
    )
else:
    facet_positive = facet_df.filter(pl.col("delta") > 0).height
    largest_facet = facet_df.sort("delta", descending=True).row(0, named=True)
    smallest_facet = facet_df.sort("delta").row(0, named=True)
    # 显示文字：**预测期限比较结果。** 在 `{facet_df.height}` 个覆盖匹配的案例与标签组合中，GBM 在 `{facet_positive}` 个组合取得较高的点估计。差值从 `{smallest_facet['short_name']}` 的 `{smallest_facet['label']}`（`{smallest_facet['delta']:+.4f}`）到 `{largest_facet['short_name']}` 的 `{largest_facet['label']}`（`{largest_facet['delta']:+.4f}`）。
    display(
        Markdown(
            f"**Computed horizon comparison.** GBM has the higher point estimate in "
            f"{facet_positive} of {facet_df.height} matched case-study/label cells. The range "
            f"runs from {smallest_facet['short_name']} {smallest_facet['label']} "
            f"({smallest_facet['delta']:+.4f}) to {largest_facet['short_name']} "
            f"{largest_facet['label']} ({largest_facet['delta']:+.4f})."
        )
    )

# %% [markdown]
# <a id="6-multi-label-horizon-and-metric-symmetry"></a>
#
# ## 6. 多标签的预测期限与指标的双向对照

# %% [markdown]
# <a id="6a-gbm-ic-across-regression-labels-per-case-study"></a>
#
# ### 6a. 各案例中 GBM 在不同回归标签上的 IC

# %%
HORIZON_DAYS = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1.0 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_3m": 63.0,
    "fwd_ret_1m_win": 21.0,
    "fwd_ret_risk_adj_5d": 5.0,
}

# %% [markdown]
# 只有至少有两个已映射预测期限的面板才进入对数坐标上的比较。
#
# 第 13 章的对应图还会剔除评分折仅覆盖案例建模网格一部分的单元格，因为在共同的 IC 轴上将覆盖部分网格的点与覆盖全部网格的点连起来，看起来像同一指标随预测期限发生了变化。`gbm_horizon` 也有同一个 `covers_fold_grid` 列，但本单元没有用它筛选，因为现有 GBM 和线性运行均不会只用部分折：整个项目只有 `us_equities_panel/12_dl_weekly` 把 `MAX_FOLDS` 设为非零，而那是一个深度学习笔记本。如果今后缩减任何 GBM 或线性笔记本的折数，再次解释本图前，就必须像第 13 章一样，将保留的结果与另行报告的结果分开。

# %%
plot_horizon = gbm_horizon.with_columns(
    horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64),
).filter(pl.col("horizon_days").is_not_null())
multi_cs = (
    plot_horizon.group_by("short_name", maintain_order=True)
    .len()
    .filter(pl.col("len") >= 2)["short_name"]
    .to_list()
)
plot_horizon = plot_horizon.filter(pl.col("short_name").is_in(multi_cs))

# %% [markdown]
# 每条线都有自己的 HAC 区间带，标记形状和线型用于补充数量有限的颜色。

# %%
if plot_horizon.height > 0:
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = ml4t_palette(5, categorical=True)
    cs_sorted = sorted(plot_horizon["short_name"].unique().to_list())
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    for idx, cs in enumerate(cs_sorted):
        # 按 (horizon_days, label) 排序：两个目标可能共用一个期限，并列时的顺序决定曲线先到哪个点。以前只按期限排序，导致同一幅图在不同运行之间发生变化。
        sub = plot_horizon.filter(pl.col("short_name") == cs).sort(["horizon_days", "label"])
        if sub.height < 2:
            continue
        x = sub["horizon_days"].to_numpy()
        ic = sub["ic_mean_daily"].to_numpy()
        lo = sub["ic_ci_lo"].to_numpy()
        hi = sub["ic_ci_hi"].to_numpy()
        color = palette[idx % len(palette)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(
            x,
            ic,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            color=color,
            label=cs,
            linewidth=1.6,
            markersize=6,
            alpha=0.9,
        )
    ax.set_xscale("log")
    # 显示文字：预测期限（交易日，对数刻度）
    ax.set_xlabel("Horizon (trading days, log scale)")
    # 显示文字：日均 IC（HAC 95% 置信带）
    ax.set_ylabel("Average daily IC (HAC 95 % CI band)")
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    # 显示文字：各回归预测期限上 IC 最高的 GBM 配置
    ax.set_title("Highest-IC GBM configuration across regression horizons")
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    # 显示文字：以对数刻度表示标签的预测期限，纵轴为日均 IC，每个案例一条线，零处有参考线。
    show_with_alt(
        fig,
        "Average daily IC against label horizon on a log axis, one line per case study, "
        "against a line at zero.",
    )

# %%
horizon_ranges = (
    plot_horizon.group_by("short_name", maintain_order=True)
    .agg(
        n_horizons=pl.len(),
        min_ic=pl.col("ic_mean_daily").min(),
        max_ic=pl.col("ic_mean_daily").max(),
    )
    .with_columns(ic_range=pl.col("max_ic") - pl.col("min_ic"))
    .sort("ic_range", descending=True)
)
# 显示文字：**预测期限覆盖结果。** `{horizon_ranges.height}` 个案例至少有两个可比的回归预测期限。上面列出了其精确 IC 范围；对只有一个期限的面板不判断跨期限趋势。
display(
    Markdown(
        f"**Computed horizon coverage.** {horizon_ranges.height} case studies have at least "
        "two comparable regression horizons. Their exact IC ranges are shown above; no "
        "cross-horizon trend is asserted for single-horizon panels."
    )
)

# %% [markdown]
# <a id="6b-classification--regression-metric-symmetry"></a>
#
# ### 6b. 分类与回归指标的双向对照
#
# 用连续收益标签训练 GBM，可以得到回归得分。同一类模型也可以用相同期限的二元方向标签训练。在具有成对回归标签与二元方向标签的案例中，可以从两个方向提问：
#
# - **方向 A**：把 GBM 分类模型的得分与*连续*收益比较，计算 IC，检验方向分类器是否也能有效进行*横截面排序*。从 `task_type='classification'` 的记录中读取 `prediction_metrics.ic_mean_daily`。
# - **方向 B**：把 GBM 回归模型的得分与*二元*方向比较，计算 AUC，检验连续回归得分是否也能有效用于*二元分类*。这里直接用原始折外预测现场计算。
#
# 配对从注册表自动发现。如果这个模型系列为 `fwd_ret_<horizon>` 标签和同期限的 `fwd_dir_<horizon>` 或 `fwd_class_<horizon>` 标签都登记了验证预测，并且方向标签的实际取值为二元，该案例才满足条件。三元标签需要多分类评分，不在本节范围内；程序检查标签取值域，列出并跳过相应组合，不依赖一张预先写好的名单。之前手写的列表就漏掉了 `us_firm_characteristics`，却将列表自身的长度当成完整计数；此处原来的注释还把 `fwd_class_1m` 称为三元，但其取值域实际为 {0, 1}。这与第 11 章第 6b 节对线性模型系列的处理一致。

# %%
SYMMETRY_PAIRS, SYMMETRY_SKIPS = discover_symmetry_pairs(CASE_STUDY_IDS, FAMILY)
for line in SYMMETRY_SKIPS:
    print(f"  skipped {line}")
# 显示文字：在 `{len(SYMMETRY_PAIRS)}` 个案例中找到 `{sum((len(pairs) for pairs in SYMMETRY_PAIRS.values()))}` 对匹配的标签
print(
    f"{sum(len(pairs) for pairs in SYMMETRY_PAIRS.values())} matched label pairs across "
    f"{len(SYMMETRY_PAIRS)} case studies"
)


# %% [markdown]
# 先按标准时间戳和资产代码对齐二元标签，再将回归得分作为方向分类器进行评估。

# %%


def load_binary_label(cs: str, dir_label: str) -> pl.DataFrame:
    p = get_case_study_dir(cs) / "labels" / f"{dir_label}.parquet"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p)
    return df.rename({dir_label: "y_dir"}).select("timestamp", "symbol", "y_dir")


# %%
def gbm_direction_b_auc(selected: dict, dir_label: str) -> dict | None:
    cs = selected["case_study"]
    reg_label = selected["label"]
    preds = load_predictions(
        cs,
        family=FAMILY,
        label=reg_label,
        config_name=selected["config_name"],
        checkpoint_value=selected["checkpoint_value"],
        split="validation",
    ).filter(pl.col("prediction_hash") == selected["prediction_hash"])
    if preds.height == 0:
        return None
    dir_df = load_binary_label(cs, dir_label)
    if dir_df.is_empty():
        return None
    canonical_types = {"timestamp": pl.Datetime("ms"), "symbol": pl.Utf8}
    for column, dtype in canonical_types.items():
        if preds[column].dtype != dir_df[column].dtype:
            preds = preds.with_columns(pl.col(column).cast(dtype))
            dir_df = dir_df.with_columns(pl.col(column).cast(dtype))
    merged = preds.join(dir_df, on=["timestamp", "symbol"], how="inner")
    domain = set(merged["y_dir"].unique().drop_nulls().to_list())
    if not domain.issubset({0, 1}):
        # 显示文字：跳过 `{cs}`/`{dir_label}`：y_dir 的取值域 `{domain}` 并非二元 {0,1}
        print(f"  SKIP {cs}/{dir_label}: y_dir domain {domain} is not binary {{0,1}}")
        return None
    merged = merged.filter(pl.col("y_dir").is_in([0, 1]) & pl.col("y_score").is_not_null())
    if merged.height == 0 or merged["y_dir"].n_unique() < 2:
        return None
    auc = float(roc_auc_score(merged["y_dir"].to_numpy(), merged["y_score"].to_numpy()))
    return {
        "case_study": cs,
        "short_name": SHORT_NAMES[cs],
        "reg_label": reg_label,
        "dir_label": dir_label,
        "reg_config": selected["config_name"],
        "reg_prediction_hash": selected["prediction_hash"],
        "reg_score_auc": auc,
        "n": merged.height,
    }


# %%
direction_labels = {
    cs: [direction_label for _, direction_label in pairs] for cs, pairs in SYMMETRY_PAIRS.items()
}
direction_rank1 = collect_multi_label_per_cs(
    SYMMETRY_PAIRS,
    family=FAMILY,
    labels=lambda cs: direction_labels[cs],
)

# %% [markdown]
# 方向 A 取自入选分类记录；方向 B 按入选回归预测的确切哈希定位数据，并针对配对的二元标签评估。

# %%
sym_rows = []
for cs, pairs in SYMMETRY_PAIRS.items():
    for reg_lbl, dir_lbl in pairs:
        cls_ic = cls_lo = cls_hi = cls_t = cls_cfg = None
        cls_auc = cls_auc_lo = cls_auc_hi = None
        cls_selected = direction_rank1.filter(
            (pl.col("case_study") == cs) & (pl.col("label") == dir_lbl)
        )
        if not cls_selected.is_empty():
            top = cls_selected.row(0, named=True)
            cls_ic = top["ic_mean_daily"]
            cls_lo = top.get("ic_ci_lo")
            cls_hi = top.get("ic_ci_hi")
            cls_t = top.get("ic_t_hac")
            cls_cfg = top["config_name"]
            # 分类器对自身方向标签的 AUC。这是书中表 12.4 的第三列，与上文的 IC 来自 prediction_metrics 的同一行。直到 2026-09-18，筛选器都未读取这一字段，因而本笔记本刊出的表格一度无法用自身输出复现。
            cls_auc = top.get("auc_mean_daily")
            cls_auc_lo = top.get("auc_ci_lo")
            cls_auc_hi = top.get("auc_ci_hi")
        reg_selected = gbm_horizon.filter(
            (pl.col("case_study") == cs) & (pl.col("label") == reg_lbl)
        )
        b = (
            gbm_direction_b_auc(reg_selected.row(0, named=True), dir_lbl)
            if not reg_selected.is_empty()
            else None
        )
        sym_rows.append(
            {
                "short_name": SHORT_NAMES[cs],
                "reg_label": reg_lbl,
                "dir_label": dir_lbl,
                "cls_config": cls_cfg,
                "cls_score_ic": cls_ic,
                "cls_score_ic_lo": cls_lo,
                "cls_score_ic_hi": cls_hi,
                "cls_score_ic_t": cls_t,
                "cls_score_auc": cls_auc,
                "cls_score_auc_lo": cls_auc_lo,
                "cls_score_auc_hi": cls_auc_hi,
                "reg_config": (b or {}).get("reg_config"),
                "reg_score_auc": (b or {}).get("reg_score_auc"),
                "n_b": (b or {}).get("n"),
            }
        )

# %% [markdown]
# 合并后的表格既展示两个指标方向，也保留相应入选配置的身份信息。

# %%

# 使用完整的字段模式，而非 schema_overrides。自动发现完全可能找不到记录，例如所有声明的配对都被跳过，或注册表中没有该系列的分类运行。若只指定部分类型覆盖并以空列表创建数据框，框中将完全没有字符串列，下面的筛选便会抛出 ColumnNotFoundError，本节原本要向读者展示的跳过原因也不会出现。具有正确列的空数据框会正常显示为空表，这才是应有的结果。
sym_df = pl.DataFrame(sym_rows, schema=SYMMETRY_TABLE_SCHEMA)
# 显示文字：方向 A（GBM 分类得分 → IC）、分类器自身的 AUC，以及方向 B（GBM 回归得分 → AUC）：
print(
    "Direction A (GBM classification score → IC), the classifier's own AUC, "
    "and Direction B (GBM regression score → AUC):"
)
sym_df.select(
    "short_name",
    "reg_label",
    "dir_label",
    pl.col("cls_score_ic").round(4).alias("A_ic"),
    pl.col("cls_score_ic_lo").round(4).alias("A_lo"),
    pl.col("cls_score_ic_hi").round(4).alias("A_hi"),
    pl.col("cls_score_ic_t").round(2).alias("A_t"),
    pl.col("cls_score_auc").round(4).alias("native_auc"),
    pl.col("cls_score_auc_lo").round(4).alias("native_lo"),
    pl.col("cls_score_auc_hi").round(4).alias("native_hi"),
    pl.col("reg_score_auc").round(4).alias("B_auc"),
)

# %%
if sym_df.is_empty():
    raise RuntimeError(
        "no declared regression/direction pair qualified, so there is nothing to compare. "
        f"Skipped: {'; '.join(SYMMETRY_SKIPS) or 'nothing'}"
    )

fig, axes = plt.subplots(1, 2, figsize=(13, 4.0))
labels_y = [f"{r['short_name']} · {r['dir_label']}" for r in sym_df.iter_rows(named=True)]
y = np.arange(sym_df.height)

ax = axes[0]
ic = sym_df["cls_score_ic"].to_numpy()
lo = sym_df["cls_score_ic_lo"].to_numpy()
hi = sym_df["cls_score_ic_hi"].to_numpy()
ax.errorbar(
    ic,
    y,
    xerr=[ic - lo, hi - ic],
    fmt="o",
    color=COLORS["blue"],
    capsize=3,
    lw=1,
)
ax.axvline(0, color=COLORS["neutral"], lw=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(labels_y)
ax.invert_yaxis()
# 显示文字：日均 IC（HAC 95% 置信区间）
ax.set_xlabel("Average daily IC (HAC 95 % CI)")
# 显示文字：分类得分与连续收益的比较
ax.set_title("Classification score against the continuous return")

ax = axes[1]
auc = sym_df["reg_score_auc"].to_numpy()
ax.scatter(auc, y, color=COLORS["copper"], s=60, zorder=3)
ax.axvline(0.5, color=COLORS["neutral"], lw=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels([])
ax.invert_yaxis()
# 显示文字：AUC（回归得分，汇集全部折外预测）
ax.set_xlabel("AUC (regression score, pooled OOF)")
# 显示文字：回归得分与二元方向的比较
ax.set_title("Regression score against the binary direction")

# 显示文字：左图展示分类得分相对于连续收益的 IC，每对标签占一行，附 HAC 区间，参考线位于零。右图展示回归得分相对于二元方向的汇总折外 AUC，参考线位于二分之一。
show_with_alt(
    fig,
    "Two panels. Left: the classification score's IC against the continuous return, one "
    "row per pair with its HAC interval, against a line at zero. Right: the regression "
    "score's pooled out-of-fold AUC against the binary direction, against a line at one "
    "half.",
)

# %%
direction_a_positive = sym_df.filter(pl.col("cls_score_ic") > 0).height
direction_b_valid = sym_df.filter(pl.col("reg_score_auc").is_not_null())
native_valid = sym_df.filter(pl.col("cls_score_auc").is_not_null())
native_clears = native_valid.filter(pl.col("cls_score_auc_lo") > 0.5).height
# 仅统计碰巧存在的配对不能代表整个项目。因此，在同一句中列出跳过的候选项，读者无须回到前面的日志查找。
skip_note = (
    f", with {len(SYMMETRY_SKIPS)} candidate pair(s) skipped ({'; '.join(SYMMETRY_SKIPS)})"
    if SYMMETRY_SKIPS
    else ", with no candidate pair skipped"
)
max_auc_distance = (
    float((direction_b_valid["reg_score_auc"] - 0.5).abs().max())
    if not direction_b_valid.is_empty()
    else float("nan")
)
# 显示文字：**指标双向对照结果。** 配对由注册表自动发现，`{sym_df.height}` 个匹配组合中，`{direction_a_positive}` 个的方向 A 指标为正`{skip_note}`。分类器自身的 AUC 在 `{native_valid.height}` 个组合中的 `{native_clears}` 个超过二分之一。`{direction_b_valid.height}` 个组合有方向 B 的结果，其 AUC 偏离随机水平的最大绝对距离为 `{max_auc_distance:.4f}`。
display(
    Markdown(
        f"**Computed metric symmetry.** Direction A is positive in {direction_a_positive} of "
        f"{sym_df.height} matched cells, discovered from the registry rather than declared"
        f"{skip_note}. The classifier's own AUC clears one half on "
        f"{native_clears} of {native_valid.height} cells. Direction B is available in "
        f"{direction_b_valid.height} cells, with maximum absolute distance from chance of "
        f"{max_auc_distance:.4f}."
    )
)

# %% [markdown]
# <a id="7-interpretability"></a>
#
# ## 7. 可解释性
#
# 以下三项诊断读取各个入选运行在每一折保存的模型：与线性基准比较的特征重要性排名变化（7a）、GBM 特征重要性逐折排名的稳定性（7b），以及 TabM、GBM 与线性模型的三方比较（7c）。


# %%
NON_FEATURE_COLS = {"timestamp", "symbol", "stock_id", "product", "position", "instrument_id"}
IMPORTANCE_CASES = ["etfs", "sp500_options", "us_firm_characteristics", "us_equities_panel"]

# 带惩罚项的拟合可将系数压到恰好为零，模型没有使用的特征也就谈不上排名。若把它们和其余特征一起排序，比较就会被大量只能靠特征名决定先后的并列项淹没。因此移除这些特征，并报告实际保留下来的个数。
ZERO_TOL = 1e-12


def _load_linear_importance(cs: str, training_hash: str) -> dict[str, float]:
    # 中文说明
    # 对一次线性训练运行的所有折，计算每项特征系数绝对值的均值。
    #
    # 流水线将每折拟合好的估计器保存在该次运行的 `models` 目录下。系数存放在估计器对象内，没有单独的系数表。若某个特征在每一折的系数都被模型压到零，则将其移除。
    """Mean absolute coefficient per feature, over the folds of one linear training run.

    The pipeline stores each fold's fitted estimator under the run's `models`
    directory; the coefficients live on the estimator rather than in a table of
    their own. Features the model zeroed in every fold are dropped.
    """
    models_dir = get_case_study_dir(cs) / "run_log" / "training" / training_hash / "models"
    fold_paths = sorted(models_dir.glob("fold_*.joblib")) if models_dir.exists() else []
    rows = []
    for fold_path in fold_paths:
        with warnings.catch_warnings():
            # 这里只读取 `coef_`，从不用该对象预测，因此这里可以读取由不同版本 scikit-learn 序列化的估计器。
            warnings.filterwarnings(
                "ignore", category=InconsistentVersionWarning, module="sklearn.base"
            )
            payload = joblib.load(fold_path)
        names = list(payload["feature_names"])
        coef = np.asarray(payload["model"].coef_, dtype=float).ravel()
        if coef.size != len(names):
            raise RuntimeError(
                f"{cs} {training_hash}: {fold_path.name} carries {coef.size} coefficients "
                f"against {len(names)} feature names, so the two cannot be paired."
            )
        rows.extend(
            {"feature": name, "abs_coef": abs(float(value))}
            for name, value in zip(names, coef, strict=True)
        )
    if not rows:
        return {}
    return dict(
        pl.DataFrame(rows)
        .group_by("feature", maintain_order=True)
        .agg(pl.col("abs_coef").mean())
        .filter(pl.col("abs_coef") > ZERO_TOL)
        .sort("abs_coef", descending=True)
        .iter_rows()
    )


# %% [markdown]
# 两个系列的排名字典使用相同的特征交集。


# %%
def _feature_ranks(
    gbm_imp_df: pl.DataFrame,
    linear_imp: dict[str, float],
) -> tuple[dict[str, int], dict[str, int]]:
    gbm_imp = dict(
        gbm_imp_df.group_by("feature", maintain_order=True)
        .agg(pl.col("importance").mean().alias("imp"))
        .iter_rows()
    )
    # 并列时按特征名决定先后，而非依赖集合的迭代顺序：增益重要性很容易出现并列，而字符串哈希随进程而变，曾导致同一份注册表在不同运行中得到不同排名。
    common = sorted(set(gbm_imp) & set(linear_imp))
    gbm_order = sorted(common, key=lambda feature: (-gbm_imp[feature], feature))
    linear_order = sorted(common, key=lambda feature: (-linear_imp[feature], feature))
    return (
        {feature: rank for rank, feature in enumerate(gbm_order, 1)},
        {feature: rank for rank, feature in enumerate(linear_order, 1)},
    )


# %% [markdown]
# <a id="7a-feature-importance---gbm-versus-the-linear-baseline"></a>
#
# ### 7a. 特征重要性：GBM 与线性基准
#
# 若案例同时保存了提升模型和各折的线性模型，就分别按 GBM 的增益重要性和线性模型的系数绝对值排名，两者都先在各折取均值。排名变化 `linear_rank − gbm_rank` 为正，表示 GBM 把该特征排得比线性模型更高（通常是交互或市场状态特征）；为负，表示线性模型排得更高（通常是单调的预测因子）。基准取验证集选出的线性配置，因此套索回归等稀疏拟合只贡献其保留下来的特征，`n_common_features` 给出最终共同特征的数量。


# %%
def feature_rank_shift(cs: str) -> dict | None:
    gbm_selected = gbm_rank1.filter(pl.col("case_study") == cs)
    linear_selected = linear_rank1.filter(pl.col("case_study") == cs)
    if gbm_selected.is_empty() or linear_selected.is_empty():
        return None
    gbm_row = gbm_selected.row(0, named=True)
    linear_row = linear_selected.row(0, named=True)
    gbm_imp_df = load_gbm_feature_importance(
        cs,
        gbm_row["training_hash"],
        gbm_row["config_name"],
        top_n=50,
        num_iteration=gbm_row["checkpoint_value"],
    )
    if gbm_imp_df.is_empty():
        return None
    linear_imp = _load_linear_importance(cs, linear_row["training_hash"])
    gbm_ranks, linear_ranks = _feature_ranks(gbm_imp_df, linear_imp)
    if not gbm_ranks:
        return None
    shifts = pl.DataFrame(
        [
            {
                "feature": f,
                "gbm_rank": gbm_ranks[f],
                "linear_rank": linear_ranks[f],
                "rank_shift": linear_ranks[f] - gbm_ranks[f],
            }
            for f in gbm_ranks
        ]
    )
    min_shift = shifts["rank_shift"].min()
    return {
        "short_name": SHORT_NAMES[cs],
        "n_common_features": shifts.height,
        "median_abs_shift": float(shifts["rank_shift"].abs().median()),
        "max_gbm_promotion": int(shifts["rank_shift"].max() or 0),
        "max_linear_promotion": int(-min_shift if min_shift else 0),
        "_shifts": shifts,
    }


# %% [markdown]
# 仅在两个入选配置都有精确对应的完整产物时进行比较。

# %%
rank_shift_summary = [
    entry for cs in IMPORTANCE_CASES if (entry := feature_rank_shift(cs)) is not None
]

# 显示文字：已计算 `{len(rank_shift_summary)}` 个案例的 GBM 与线性模型特征排名变化。
print(f"Computed GBM-vs-linear rank shifts for {len(rank_shift_summary)} case studies.")
shift_summary_df = (
    pl.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in rank_shift_summary]
    )
    if rank_shift_summary
    else pl.DataFrame()
)
shift_summary_df

# %%
if not rank_shift_summary:
    # 显示文字：**没有排名提升图**：没有案例同时具备 GBM 重要性产物和各折线性模型，因此没有两套排名可供相减。
    display(
        Markdown(
            "**No promotion chart**: no case study has both a GBM importance artifact and "
            "linear fold models, so there is no pair of rankings to difference."
        )
    )
else:
    # 每个子图按其自身案例的特征排序，纵轴类别不同，不能共用纵轴；否则每个子图的柱形旁边都会显示最后一个子图的特征名称。
    fig, axes = plt.subplots(
        1,
        len(rank_shift_summary),
        figsize=(4.5 * len(rank_shift_summary), 4.5),
    )
    if len(rank_shift_summary) == 1:
        axes = [axes]
    for ax, entry in zip(axes, rank_shift_summary, strict=False):
        # `rank_shift` 是整数，特征很容易并列。如果不另行处理，直接取首尾若干行就会从并列组中任意选一个成员，同样的数据多次执行时可能绘出不同的特征名。
        s = entry["_shifts"].sort(["rank_shift", "feature"], descending=[True, False])
        n_show = min(15, s.height)
        top_promotions = s.head(n_show // 2)
        bot_promotions = s.tail(n_show - top_promotions.height)
        plot_set = pl.concat([top_promotions, bot_promotions]).sort(
            ["rank_shift", "feature"], descending=[False, True]
        )
        y = np.arange(plot_set.height)
        colors = [
            COLORS["blue"] if v > 0 else COLORS["amber"] for v in plot_set["rank_shift"].to_list()
        ]
        ax.barh(y, plot_set["rank_shift"].to_numpy(), color=colors, height=0.6, alpha=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(plot_set["feature"].to_list(), fontsize=7)
        ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
        # 显示文字：线性模型排名 − GBM 排名（正值表示 GBM 排得更高）
        ax.set_xlabel("Linear rank − GBM rank (positive = GBM promotion)")
        ax.set_title(entry["short_name"])
    # 显示文字：线性基准与 GBM 的特征排名之差
    fig.suptitle("Feature rank difference between the linear baseline and the GBM")
    # 显示文字：每个案例一个水平柱状子图，标注各自的特征。各柱长度表示线性基准排名与 GBM 排名之差，零处有参考线；向右的柱表示 GBM 对该特征的排名更高。
    show_with_alt(
        fig,
        "One panel per case study of horizontal bars, each panel labelled with its own "
        "features and each bar's length the difference between that feature's "
        "linear-baseline rank and its GBM rank, against a line at zero; bars to the right "
        "are features the GBM ranks higher.",
    )

# %% [markdown]
# 排名变化用于描述两类模型对共同特征集合的不同用法，不能据此断定某个排名上升的特征造成了 GBM 与线性模型的表现差异。

# %% [markdown]
# <a id="7b-per-fold-feature-rank-stability"></a>
#
# ### 7b. 特征排名的逐折稳定性
#
# 在每个案例中，先按平均增益找出排名前 10 的 GBM 特征，再在每一折内给这些特征重新排名。各折两两之间 Spearman 秩相关系数的均值可以衡量：究竟每折都由相同的特征主导，还是前 N 名会随市场状态轮换。


# %%
def pairwise_rank_correlation(fold_arrays: list[np.ndarray]) -> tuple[float, float] | None:
    # 中文说明
    # 返回各折间两两特征秩相关系数的均值和最小值。
    #
    # 排名须处理并列。连续两次使用 argsort 会给重要性相同的特征分配不同的序号，并以数组位置打破平局，既夸大了只在并列层面一致的折之间的相关性，又使结果依赖行顺序。Spearman 相关的定义使用并列项的平均秩。
    """Return mean and minimum pairwise feature-rank correlation.

    Ranks are tie-aware. A double ``argsort`` assigns distinct ordinals to equal
    importances and breaks those ties by array position, which both overstates
    the correlation between folds that agree only up to a tie and makes the
    result depend on row order. Spearman is defined on average ranks.
    """
    ranks = [rankdata(-values, method="average") for values in fold_arrays]
    pairs = [
        np.corrcoef(ranks[i], ranks[j])[0, 1]
        for i in range(len(ranks))
        for j in range(i + 1, len(ranks))
        if ranks[i].size > 1 and ranks[j].size > 1
    ]
    if not pairs:
        return None
    return float(np.mean(pairs)), float(np.min(pairs))


# %% [markdown]
# 每一行只使用能够精确匹配到入选训练运行的折。


# %%
def feature_rank_stability(cs: str) -> dict | None:
    selected = gbm_rank1.filter(pl.col("case_study") == cs)
    if selected.is_empty():
        return None
    row = selected.row(0, named=True)
    gbm_imp_df = load_gbm_feature_importance(
        cs,
        row["training_hash"],
        row["config_name"],
        top_n=30,
        num_iteration=row["checkpoint_value"],
    )
    if gbm_imp_df.is_empty():
        return None
    top_features = (
        gbm_imp_df.group_by("feature", maintain_order=True)
        .agg(pl.col("importance").mean().alias("mean_imp"))
        .sort(["mean_imp", "feature"], descending=[True, False])
        .head(10)["feature"]
        .to_list()
    )
    sub = (
        gbm_imp_df.filter(pl.col("feature").is_in(top_features))
        .group_by(["feature", "fold_id"], maintain_order=True)
        .agg(pl.col("importance").mean())
    )
    pivot = sub.pivot(index="feature", on="fold_id", values="importance").drop_nulls()
    fold_cols = [c for c in pivot.columns if c != "feature"]
    if len(fold_cols) < 2 or pivot.height < 3:
        return None
    correlations = pairwise_rank_correlation([pivot[c].to_numpy() for c in fold_cols])
    if correlations is None:
        return None
    mean_corr, min_corr = correlations
    return {
        "short_name": SHORT_NAMES[cs],
        "n_folds": len(fold_cols),
        "n_top_features": len(top_features),
        "mean_pairwise_rank_corr": mean_corr,
        "min_pairwise_rank_corr": min_corr,
    }


# %% [markdown]
# 若可用的完整折少于两个，或者排名靠前的可用特征少于三个，则不提供该项诊断。

# %%
stability_rows = [
    entry for cs in IMPORTANCE_CASES if (entry := feature_rank_stability(cs)) is not None
]

stability_df = pl.DataFrame(stability_rows)
if stability_rows:
    # 显示文字：各案例前 10 个 GBM 特征的逐折排名稳定性：
    print("Per-fold feature-rank stability for the top-10 GBM features per case study:")
else:
    # 显示文字：本次没有案例满足此诊断的要求：必须有保存的提升模型，且至少有两个完整折，并有至少三个特征在所有这些折中都有排名。
    print(
        "No case study cleared the bar for this diagnostic: it needs saved boosters, at "
        "least two complete folds and at least three features ranked in all of them."
    )
stability_df

# %%
if not stability_df.is_empty():
    most_stable = stability_df.sort("mean_pairwise_rank_corr", descending=True).row(0, named=True)
    least_stable = stability_df.sort("mean_pairwise_rank_corr").row(0, named=True)
    # 显示文字：**特征稳定性计算结果。** 主要特征的平均两两秩相关从 `{least_stable['mean_pairwise_rank_corr']:+.2f}`（`{least_stable['short_name']}`）到 `{most_stable['mean_pairwise_rank_corr']:+.2f}`（`{most_stable['short_name']}`）。这是对跨市场状态稳定性的诊断，不能用来推断模型性能。
    display(
        Markdown(
            f"**Computed feature stability.** Mean pairwise top-feature rank correlation spans "
            f"{least_stable['mean_pairwise_rank_corr']:+.2f} ({least_stable['short_name']}) to "
            f"{most_stable['mean_pairwise_rank_corr']:+.2f} ({most_stable['short_name']}). "
            "Treat this as a regime-stability diagnostic, not as model-performance inference."
        )
    )
else:
    # 显示文字：**没有稳定性图表**：上表为空，因此没有可报告的秩相关系数。
    display(
        Markdown(
            "**No stability figures**: the table above is empty, so there is no rank "
            "correlation to report."
        )
    )

# %% [markdown]
# <a id="7c-tabm-versus-gbm-versus-linear---three-way-picture"></a>
#
# ### 7c. TabM、GBM 与线性模型的三方比较
#
# TabM（Gorishniy 等，ICLR 2025）是一种采用秩一适配器的多层感知机集成模型，与 GBM 使用相同的二维特征矩阵。对每个案例，在主标签上分别取三个模型系列各自所有配置中的最高日均 IC，并列展示这三个值。

# %%
tabm_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family="tabular_dl",
)

# %% [markdown]
# 沿用前两节的覆盖规则，但将比较从两个系列扩展到三个。各系列的入选配置在本系列内可比，未必能与其他系列直接比较。因此，只有某系列入选配置的评分天数与该案例的入选 GBM 相同时，才绘制该系列。以 GBM 为参照，是因为数据框从 GBM 记录构建，图表也按其排序。天数不匹配的结果记为空值，图中留白，与完全没有结果的情形处理相同。

# %%
three_way = (
    gbm_rank1.select(
        "case_study",
        "short_name",
        pl.col("ic_mean_daily").alias("gbm_ic"),
        pl.col("ic_n_days").alias("gbm_days"),
    )
    .join(
        linear_rank1.select(
            "case_study",
            pl.col("ic_mean_daily").alias("lin_ic"),
            pl.col("ic_n_days").alias("lin_days"),
        ),
        on="case_study",
        how="left",
    )
    .join(
        tabm_rank1.select(
            "case_study",
            pl.col("ic_mean_daily").alias("tabm_ic"),
            pl.col("ic_n_days").alias("tabm_days"),
        ),
        on="case_study",
        how="left",
    )
    .with_columns(
        lin_ic=pl.when(pl.col("lin_days") == pl.col("gbm_days"))
        .then(pl.col("lin_ic"))
        .otherwise(None),
        tabm_ic=pl.when(pl.col("tabm_days") == pl.col("gbm_days"))
        .then(pl.col("tabm_ic"))
        .otherwise(None),
    )
    .sort("gbm_ic", descending=True)
)

_lin_mismatch = pl.col("lin_days").is_not_null() & (pl.col("lin_days") != pl.col("gbm_days"))
_tabm_mismatch = pl.col("tabm_days").is_not_null() & (pl.col("tabm_days") != pl.col("gbm_days"))
coverage_masked = three_way.filter(_lin_mismatch | _tabm_mismatch)
# 按系列单元格计数，而非按行计数。一个案例的线性模型和 TabM 可能都不匹配，按行统计只会算作一个。
n_masked_cells = three_way.select((_lin_mismatch.sum() + _tabm_mismatch.sum()).alias("n")).item()
if not coverage_masked.is_empty():
    # 显示文字：**因覆盖不一致而遮蔽：** 在 `{coverage_masked.height}` 个案例中，`{n_masked_cells}` 个“案例、系列”组合的入选配置与入选 GBM 的评分天数不同，因此留白，不与 GBM 并列绘制。
    display(
        Markdown(
            f"**Masked for unequal coverage:** {n_masked_cells} case study/family "
            f"cells across {coverage_masked.height} case studies have a selection scored over "
            "a different number of days than the GBM selection, so they are left blank rather "
            "than plotted beside it."
        )
    )
    display(coverage_masked.select("short_name", "gbm_days", "lin_days", "tabm_days"))

# 显示文字：各案例中线性模型／GBM／TabM 验证集 IC 最高配置的日均 IC（主标签）：
print("Linear / GBM / TabM highest-validation-IC average daily IC per case study (primary label):")
display(
    three_way.select(
        "short_name",
        pl.col("lin_ic").round(4).alias("linear"),
        pl.col("gbm_ic").round(4).alias("gbm"),
        pl.col("tabm_ic").round(4).alias("tabm"),
        "gbm_days",
    )
)

# %%
fig, ax = plt.subplots(figsize=(11, 5))
cs_sorted = three_way["short_name"].to_list()
x = np.arange(len(cs_sorted))
width = 0.27
fam_colors = {
    "linear": COLORS["blue"],
    "gbm": COLORS["amber"],
    "tabm": COLORS["copper"],
}
ax.bar(
    x - width,
    three_way["lin_ic"].to_numpy(),
    width=width,
    color=fam_colors["linear"],
    label="Linear",
)
ax.bar(x, three_way["gbm_ic"].to_numpy(), width=width, color=fam_colors["gbm"], label="GBM")
ax.bar(
    x + width, three_way["tabm_ic"].to_numpy(), width=width, color=fam_colors["tabm"], label="TabM"
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_xticks(x)
ax.set_xticklabels(cs_sorted, rotation=35, ha="right")
# 显示文字：日均 IC
ax.set_ylabel("Average daily IC")
# 显示文字：按模型系列和案例划分的最高验证集 IC
ax.set_title("Highest validation IC by model family and case study")
ax.legend(frameon=False, fontsize=9, loc="best")
# 显示文字：最高验证集 IC 的分组柱状图，每个案例一组，每个模型系列一根柱，零处有参考线。
show_with_alt(
    fig,
    "Grouped bars of highest validation IC, one group per case study and one bar per "
    "model family, against a line at zero.",
)

# %% [markdown]
# 比较明确区分两类覆盖问题：一个系列根本没有结果时保留空值；若有结果但其入选配置与旁边的 GBM 配置评分天数不同，同样保留空值。两者都不会用其他标签或其他验证时段的结果替代。

# %%
tabm_present = set(tabm_rank1["case_study"].to_list())
tabm_missing = [SHORT_NAMES[cs] for cs in CASE_STUDY_IDS if cs not in tabm_present]
tabm_mismatched = three_way.filter(
    pl.col("tabm_days").is_not_null() & (pl.col("tabm_days") != pl.col("gbm_days"))
)["short_name"].to_list()
tabm_above_gbm = three_way.filter(pl.col("tabm_ic") > pl.col("gbm_ic"))["short_name"].to_list()
# 显示文字：**三个系列的比较结果。** TabM 缺少结果的案例为 `{', '.join(tabm_missing) or 'no case study'}`，因覆盖不一致而隐去结果的案例为 `{', '.join(tabm_mismatched) or 'no case study'}`。在两系列评分天数相同的记录中，TabM 点估计超过 GBM 的案例为 `{', '.join(tabm_above_gbm) or 'none'}`。
display(
    Markdown(
        f"**Computed three-family reading.** TabM has no result for "
        f"{', '.join(tabm_missing) or 'no case study'}, and is masked for unequal coverage "
        f"in {', '.join(tabm_mismatched) or 'no case study'}. Among the rows where both "
        "families were scored over the same number of days, TabM's point estimate exceeds "
        f"GBM for {', '.join(tabm_above_gbm) or 'none'}."
    )
)

# %% [markdown]
# <a id="8-cross-cs-takeaways"></a>
#
# ## 8. 跨案例要点
#
# 以下综合结论根据入选预测的哈希及其对应的完整折面板计算得出。

# %%
if delta_primary.is_empty():
    delta_takeaway = (
        "- No case study has a selected GBM and a selected Linear configuration scored over the same number of "
        "days, so there is no matched primary-label comparison to summarize.\n"
    )
else:
    top_delta = delta_primary.row(0, named=True)
    delta_takeaway = (
        f"- GBM has the higher average-daily-IC point estimate in {n_positive} of "
        f"{delta_primary.height} matched-coverage primary-label comparisons.\n"
        f"- The largest GBM-minus-linear point estimate is {top_delta['short_name']} "
        f"at {top_delta['delta']:+.4f}; family differences remain descriptive without a "
        "registered daily paired-difference estimator.\n"
    )
# 显示文字：**要点回顾**
# 显示文字：- 排除了 `{len(HORIZON_EXCLUSIONS)}` 个存在歧义的可选“模型系列、预测期限”组合，以免任意挑选配置。
# - 可比记录中，TabM 超过 GBM 的有 `{len(tabm_above_gbm)}` 条。TabM 缺少覆盖时保留空值，不用其他结果替代。
#
# **下一步**：第 13 章将时序深度学习架构纳入比较，第 14 章在符合条件的面板上加入潜在因子模型。
display(
    Markdown(
        "**Key takeaways**\n\n"
        + delta_takeaway
        + f"- {len(HORIZON_EXCLUSIONS)} ambiguous optional family-horizon cells are excluded "
        "rather than selected arbitrarily.\n"
        f"- TabM exceeds GBM on {len(tabm_above_gbm)} comparable rows; missing TabM coverage "
        "remains null rather than being substituted.\n\n"
        "**Next**: Ch13 extends the comparison with temporal deep-learning architectures; "
        "Ch14 adds latent-factor models on qualifying panels."
    )
)
