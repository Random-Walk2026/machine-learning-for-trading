# 中文说明
# model_analysis 笔记本共用的可视化辅助函数。
#
# 每个函数绘制一张图，并可打印统计摘要。所有函数都接收预先算好的数据（来自 model_analysis.py 的辅助函数），生成 matplotlib 图。笔记本负责解释研究背景与结果，这些函数负责绘图。
"""Shared visualization helpers for model_analysis notebooks.

Each function renders one figure and optionally prints summary statistics.
All functions accept pre-computed data (from model_analysis.py helpers)
and produce matplotlib figures. The notebooks provide the narrative
context; these functions handle the rendering.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap

from case_studies.utils.notebook_contracts import defined_ic
from utils.style import (
    COLOR_CYCLER,
    COLORS,
    MARKER_CYCLER,
    add_message_title,
    ml4t_diverging,
    ml4t_palette,
    show_with_alt,
)

ML4T_DIVERGING_CMAP = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
ML4T_SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "ml4t_sequential", list(reversed(ml4t_palette(5)))
)

# 每个模型族固定使用一种 ML4T 品牌色。各色相容易区分，在彩色版本和白色背景上都清晰可读；同一模型族在所有模型分析图中的颜色保持一致，包括箱线图、单调性图和森林图。映射键是单独的模型族名称，像“gbm/leaves_31_mse”这样的 model_labels 会按“/”拆开。遇到未知标签就回退到分类调色循环。
FAMILY_COLORS = {
    "linear": COLORS["blue"],  # 藏青色
    "gbm": COLORS["amber"],  # 金色
    "tabular_dl": COLORS["copper"],  # 铜色
    "deep_learning": COLORS["positive"],  # 绿色
    "latent_factors": COLORS["negative"],  # 红色
    "causal": COLORS["neutral"],  # 石板灰
    "causal_dml": COLORS["neutral"],
    "benchmark": COLORS["slate"],
}


def _span(values, fmt: str = "{:+.3f}") -> str:
    # 中文说明
    # 描述图中实际绘出的有限数值范围。
    #
    # 此处的替代文本直接由绘图数据生成，使其始终与图一致，避免描述未实际显示的图表。
    """Describe the range of the finite values a figure actually plots.

    Alt text here is computed from the plotted data rather than written as prose,
    so it cannot drift from the figure and cannot describe a chart nobody saw.
    """
    arr = np.asarray(list(values), dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "no finite values"
    if arr.size == 1:
        return fmt.format(float(arr[0]))
    return f"{fmt.format(float(arr.min()))} to {fmt.format(float(arr.max()))}"


def _family_color(label: str, i: int = 0) -> str:
    # 中文说明
    # 返回模型族对应的品牌色；未匹配时使用分类调色循环。
    """Brand color for a model family; falls back to the categorical cycler."""
    return FAMILY_COLORS.get(label.split("/")[0], COLOR_CYCLER[i % len(COLOR_CYCLER)])


def _sorted_fold_columns(columns: list[str]) -> list[str]:
    # 中文说明
    # 按折号数值的顺序返回透视表中的折列。
    """Return pivoted fold columns in numeric order."""
    return sorted(columns, key=lambda column: int(column))


# ---------------------------------------------------------------------------
# 图 1：交叉验证时间线
# ---------------------------------------------------------------------------


def plot_cv_timeline(
    fold_ranges: pl.DataFrame,
    n_splits: int,
    holdout_start: str | None = None,
    date_col: str = "timestamp",
    title: str = "Walk-forward validation preserves the holdout boundary",
) -> None:
    # 中文说明
    # 用水平条展示向前滚动各折的验证窗口。
    """Plot walk-forward fold validation windows as horizontal bars."""
    if fold_ranges.height == 0:
        return

    fig, ax = plt.subplots(figsize=(12, max(4, n_splits * 0.6)), layout="tight")

    for row in fold_ranges.iter_rows(named=True):
        fold = row["fold_id"]
        vs = row["val_start"]
        ve = row["val_end"]
        # 显示文字：验证集
        ax.barh(
            fold,
            (ve - vs).days,
            left=vs,
            height=0.6,
            color=COLORS.get("amber", "#F59E0B"),
            alpha=0.8,
            label="Validation" if fold == 0 else "",
        )

    # 显示文字：日期
    ax.set_xlabel("Date")
    ax.set_ylabel("Fold")
    ax.set_yticks(range(n_splits))
    ax.set_yticklabels([f"Fold {i}" for i in range(n_splits)])
    ax.invert_yaxis()
    add_message_title(ax, title)

    if holdout_start:
        import pandas as pd

        # 显示文字：留出期起点
        ax.axvline(
            pd.Timestamp(holdout_start),
            color="gray",
            linestyle="--",
            linewidth=1,
            label="Holdout start",
        )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        dict(zip(labels, handles, strict=False)).values(),
        dict(zip(labels, handles, strict=False)).keys(),
        loc="lower right",
    )
    fig.tight_layout()
    starts = fold_ranges["val_start"].to_list()
    ends = fold_ranges["val_end"].to_list()
    alt = (
        f"Horizontal bar chart of {n_splits} walk-forward validation windows, one bar per fold, "
        f"covering {min(starts)} to {max(ends)}."
    )
    if holdout_start:
        alt += f" A dashed vertical line marks the holdout start at {holdout_start}."
    show_with_alt(fig, alt)


# ---------------------------------------------------------------------------
# 图 2：各折与各模型的表现热图
# ---------------------------------------------------------------------------


def plot_fold_heatmap(
    fold_ic: pl.DataFrame,
    title: str = "Validation performance varies across folds",
) -> tuple[list[str], list[str], np.ndarray]:
    # 中文说明
    # 绘制折 × 模型的信息系数（IC）热图，并标注均值。
    #
    # 返回 (model_labels, fold_cols, matrix)，供下游使用。
    """Plot fold × model IC heatmap with mean annotations.

    Returns (model_labels, fold_cols, matrix) for downstream use.
    """
    if fold_ic.height == 0:
        return [], [], np.array([])

    pivot = fold_ic.pivot(on="fold_id", index="model_label", values="ic_mean")
    model_labels = pivot["model_label"].to_list()
    fold_cols = _sorted_fold_columns([c for c in pivot.columns if c != "model_label"])
    matrix = pivot.select(fold_cols).to_numpy()
    row_means = np.nanmean(matrix, axis=1)

    n_models = len(model_labels)
    n_folds = len(fold_cols)

    fig, ax = plt.subplots(figsize=(max(8, n_folds * 1.2), max(4, n_models * 0.8)))

    vmax = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)), 0.01)
    im = ax.imshow(matrix, cmap=ML4T_DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")

    for i in range(n_models):
        for j in range(n_folds):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color=color)

    ax.set_xticks(range(n_folds))
    ax.set_xticklabels([f"Fold {c}" for c in fold_cols], rotation=45, ha="right")
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(model_labels)
    add_message_title(ax, title)

    for i, mean in enumerate(row_means):
        ax.text(
            n_folds + 0.3,
            i,
            f"{mean:+.3f}",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    # 显示文字：均值
    ax.text(n_folds + 0.3, -0.7, "Mean", ha="left", va="center", fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, label="IC", shrink=0.8)
    # 显示文字：信息系数热图：行对应 `{n_models}` 个模型，列对应 `{n_folds}` 个验证折，每个格子都标有实际数值。各格数值范围为 `{_span(matrix)}`，右侧列出的逐模型均值范围为 `{_span(row_means)}`。
    show_with_alt(
        fig,
        f"Heatmap of information coefficient for {n_models} models down the rows and "
        f"{n_folds} validation folds across the columns, each cell annotated with its value. "
        f"Cell values span {_span(matrix)}; the per-model means printed at the right span "
        f"{_span(row_means)}.",
    )

    return model_labels, fold_cols, matrix


# ---------------------------------------------------------------------------
# 图 3：各折表现分布的箱线图
# ---------------------------------------------------------------------------


def plot_fold_boxplot(
    fold_ic: pl.DataFrame,
    title: str = "Fold dispersion limits confidence in family rankings",
) -> None:
    # 中文说明
    # 绘制各模型族在各折的 IC 箱线图，并叠加带少量随机偏移的散点。
    """Boxplot with jittered scatter of fold-level IC per model family."""
    if fold_ic.height == 0:
        return

    families = fold_ic["model_label"].unique().sort().to_list()
    n_families = len(families)

    fig, ax = plt.subplots(figsize=(max(8, n_families * 1.5), 5), layout="tight")

    bp_data = []
    for fam in families:
        vals = fold_ic.filter(pl.col("model_label") == fam)["ic_mean"].to_numpy()
        bp_data.append(vals)

    bp = ax.boxplot(
        bp_data,
        positions=list(range(n_families)),
        widths=0.5,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black"),
    )

    palette = [_family_color(fam, i) for i, fam in enumerate(families)]
    for patch, color in zip(bp["boxes"], palette, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    rng = np.random.default_rng(42)
    for i, (fam, vals) in enumerate(zip(families, bp_data, strict=False)):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(
            np.full_like(vals, i) + jitter,
            vals,
            color=palette[i % len(palette)],
            alpha=0.7,
            s=30,
            zorder=5,
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(list(range(n_families)))
    ax.set_xticklabels([l.split("/")[0] for l in families], rotation=30, ha="right")
    # 显示文字：各折平均 IC
    ax.set_ylabel("Mean IC per Fold")
    add_message_title(ax, title)
    fig.tight_layout()
    n_folds = fold_ic["fold_id"].n_unique()
    # 显示文字：`{n_families}` 个模型族的各折平均 IC 箱线图。每个折的数值以略加偏移的散点叠加显示，均值用菱形表示；`{n_folds}` 个折中所绘数值范围为 `{_span(np.concatenate(bp_data))}`，虚线表示零值。
    show_with_alt(
        fig,
        f"Box plot of mean IC per fold for {n_families} model families, with each fold's value "
        f"overlaid as a jittered point and the mean marked by a diamond. Across "
        f"{n_folds} folds the plotted values span {_span(np.concatenate(bp_data))}, "
        f"against a dashed line at zero.",
    )


# ---------------------------------------------------------------------------
# 图 4：预测分组的单调性
# ---------------------------------------------------------------------------


def plot_bucket_monotonicity(
    bucket_results: dict[str, pl.DataFrame],
    n_buckets: int,
    unconditional_mean: float | None = None,
    label_name: str = "Forward Return",
    cost_range: list[int] | None = None,
    title: str = "Higher scores do not guarantee monotonic realized returns",
) -> None:
    # 中文说明
    # 对每个模型族，绘制各预测分组的平均收益率。
    """Plot mean return per prediction bucket for each model family."""
    if not bucket_results:
        return

    fig, ax = plt.subplots(figsize=(10, 6), layout="tight")

    for i, (label, buckets) in enumerate(bucket_results.items()):
        color = _family_color(label, i)
        marker = MARKER_CYCLER[i % len(MARKER_CYCLER)]
        x = buckets["bucket"].to_numpy()
        y = buckets["mean_return"].to_numpy()
        ax.plot(x, y, marker=marker, label=label, color=color, linewidth=2)

    if unconditional_mean is not None:
        # 显示文字：无条件均值（`{unconditional_mean:.4f}`）
        ax.axhline(
            unconditional_mean,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            label=f"Unconditional mean ({unconditional_mean:.4f})",
        )

    # 显示文字：预测分组（1 为最低组，`{n_buckets}` 为最高组）
    ax.set_xlabel(f"Prediction Bucket (1 = lowest, {n_buckets} = highest)")
    # 显示文字：平均已实现 `{label_name}`
    ax.set_ylabel(f"Mean Realized {label_name}")
    add_message_title(ax, title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    plotted = np.concatenate([b["mean_return"].to_numpy() for b in bucket_results.values()])
    alt = (
        f"Line chart of mean realized {label_name.lower()} against prediction bucket, one line per "
        f"model family, for {len(bucket_results)} families over {n_buckets} buckets ordered lowest "
        f"to highest score. Plotted means span {_span(plotted, '{:+.4f}')}."
    )
    if unconditional_mean is not None:
        alt += f" A dashed line marks the unconditional mean at {unconditional_mean:+.4f}."
    show_with_alt(fig, alt)

    # 交易成本参照
    if cost_range:
        # 显示文字：最高组减最低组的收益差与交易成本比较（每条腿 `{cost_range[0]}`–`{cost_range[1]}` 个基点）：
        print(
            f"\nTop-bottom bucket spread vs trading costs ({cost_range[0]}–{cost_range[1]} bps per leg):"
        )
        for label, buckets in bucket_results.items():
            top = buckets.filter(pl.col("bucket") == n_buckets)["mean_return"][0]
            bottom = buckets.filter(pl.col("bucket") == 1)["mean_return"][0]
            spread = top - bottom
            spread_bps = spread * 10000
            cost_ratio_low = spread_bps / (2 * cost_range[0])
            cost_ratio_high = spread_bps / (2 * cost_range[1])
            # 显示文字：`{label:20s}` 收益差=`{spread_bps:+.0f}` 个基点，优势／成本=`{cost_ratio_low:.1f}`–`{cost_ratio_high:.1f}` 倍
            print(
                f"  {label:20s}  spread={spread_bps:+.0f} bps  "
                f"edge/cost={cost_ratio_low:.1f}–{cost_ratio_high:.1f}x"
            )


# ---------------------------------------------------------------------------
# 图 5：预测相关性热图
# ---------------------------------------------------------------------------


def plot_correlation_matrix(
    corr_matrix: np.ndarray,
    labels: list[str],
    title: str = "Model rankings share limited common signal",
) -> None:
    # 中文说明
    # 绘制各模型预测两两相关的热图。
    """Plot pairwise prediction correlation heatmap."""
    if corr_matrix.size == 0 or len(labels) < 2:
        return

    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, n * 1.2), max(5, n)))

    im = ax.imshow(corr_matrix, cmap=ML4T_SEQUENTIAL_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            val = corr_matrix[i, j]
            color = "white" if val > 0.7 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)

    short_labels = [l.split("/")[0] for l in labels]
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(short_labels)
    add_message_title(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    off_diag = corr_matrix[np.triu_indices(n, k=1)]
    # 显示文字：`{n}` 个模型的两两预测相关性热图，沿对角线对称，并逐格标出相关系数。非对角线上有 `{off_diag.size}` 个不重复的两两相关系数，范围为 `{_span(off_diag, '{:.2f}')}`，均值为 `{float(np.nanmean(off_diag)):.2f}`。
    show_with_alt(
        fig,
        f"Heatmap of pairwise prediction correlation between {n} models, symmetric about the "
        f"diagonal and annotated with each value. The {off_diag.size} distinct off-diagonal "
        f"correlations span {_span(off_diag, '{:.2f}')} and average "
        f"{float(np.nanmean(off_diag)):.2f}.",
    )

    # 显示文字：平均两两相关系数：`{off_diag.mean():.2f}`
    print(f"\nAverage pairwise correlation: {off_diag.mean():.2f}")
    # 显示文字：范围：`{off_diag.min():.2f}` 至 `{off_diag.max():.2f}`
    print(f"Range: {off_diag.min():.2f} to {off_diag.max():.2f}")


# ---------------------------------------------------------------------------
# 图 6：学习曲线
# ---------------------------------------------------------------------------


def plot_learning_curves(
    cp_data: pl.DataFrame,
    cp_families: list[str],
    titles: dict[str, str] | None = None,
) -> None:
    # 中文说明
    # 逐模型族、逐配置绘制 IC 随训练检查点的变化。
    """Plot IC vs checkpoint for each config within each family."""
    if not cp_families or cp_data.height == 0:
        return

    n_panels = len(cp_families)
    plotted_ic: list[np.ndarray] = []
    n_configs = 0
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), squeeze=False, layout="tight")

    for idx, family in enumerate(sorted(cp_families)):
        ax = axes[idx, 0]
        fam_data = cp_data.filter(pl.col("family") == family)

        for config in sorted(fam_data["config_name"].unique().to_list()):
            cfg_data = fam_data.filter(pl.col("config_name") == config).sort("checkpoint_value")
            x = cfg_data["checkpoint_value"].to_numpy()
            y = cfg_data["ic_mean_daily"].to_numpy()

            ax.plot(x, y, marker=".", label=config, linewidth=1.5)
            plotted_ic.append(y)
            n_configs += 1

            if "ic_std" in cfg_data.columns:
                y_std = cfg_data["ic_std"].to_numpy()
                valid = ~np.isnan(y_std)
                if valid.any():
                    ax.fill_between(x[valid], (y - y_std)[valid], (y + y_std)[valid], alpha=0.15)

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        # 显示文字：检查点（训练轮次／树数）
        ax.set_xlabel("Checkpoint (epoch / trees)")
        # 显示文字：平均 IC（跨折）
        ax.set_ylabel("Mean IC (across folds)")
        title = titles.get(family) if titles else None
        add_message_title(ax, title or f"{family} performance changes across checkpoints")
        ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    # 显示文字：纵向排列的 `{n_panels}` 幅折线图，每个模型族（`{', '.join(sorted(cp_families))}`）一幅。图中绘制共 `{n_configs}` 项配置在各训练检查点上的跨折平均 IC，每幅图都用虚线标出零值。图中 IC 范围为 `{_span(np.concatenate(plotted_ic) if plotted_ic else np.array([]))}`。
    show_with_alt(
        fig,
        f"{n_panels} stacked line charts, one per model family "
        f"({', '.join(sorted(cp_families))}), plotting mean IC across folds against the training "
        f"checkpoint for {n_configs} configurations in total, each against a dashed line at zero. "
        f"Plotted IC spans "
        f"{_span(np.concatenate(plotted_ic) if plotted_ic else np.array([]))}.",
    )


# ---------------------------------------------------------------------------
# 图 7：特征重要性稳定性热图
# ---------------------------------------------------------------------------


def plot_feature_importance_heatmap(
    importance_df: pl.DataFrame,
    top_n: int = 15,
    title: str = "A small feature set remains important across folds",
) -> None:
    # 中文说明
    # 用热图展示各折的归一化特征重要性。
    """Plot feature importance (normalized) across folds as a heatmap."""
    if importance_df is None or importance_df.height == 0:
        return

    pivot = (
        importance_df.group_by(["feature", "fold_id"])
        .agg(pl.col("importance_norm").mean())
        .pivot(on="fold_id", index="feature", values="importance_norm")
    )

    fold_cols = _sorted_fold_columns([c for c in pivot.columns if c != "feature"])
    features = pivot["feature"].to_list()
    imp_matrix = pivot.select(fold_cols).to_numpy()
    mean_imp = np.nanmean(imp_matrix, axis=1)
    sort_idx = np.argsort(mean_imp)[::-1]

    n_show = min(top_n, len(features))
    features_sorted = [features[i] for i in sort_idx[:n_show]]
    matrix_sorted = imp_matrix[sort_idx[:n_show]]

    fig, ax = plt.subplots(figsize=(max(8, len(fold_cols)), max(6, n_show * 0.4)))

    im = ax.imshow(matrix_sorted, cmap=ML4T_SEQUENTIAL_CMAP, aspect="auto", vmin=0, vmax=1)
    for i in range(n_show):
        for j in range(len(fold_cols)):
            val = matrix_sorted[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

    ax.set_xticks(range(len(fold_cols)))
    ax.set_xticklabels([f"Fold {c}" for c in fold_cols], rotation=45, ha="right")
    ax.set_yticks(range(n_show))
    ax.set_yticklabels(features_sorted)
    add_message_title(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    # 显示文字：归一化特征重要性热图。各行展示平均重要性最高的 `{n_show}` 项特征，各列对应 `{len(fold_cols)}` 个折，逐格标出数值。颜色刻度从 0 到 1，实际绘出的重要性范围为 `{_span(matrix_sorted, '{:.2f}')}`。
    show_with_alt(
        fig,
        f"Heatmap of normalized feature importance for the {n_show} features with the highest mean "
        f"importance, down the rows, across {len(fold_cols)} folds along the columns, each cell "
        f"annotated with its value. Plotted importances span {_span(matrix_sorted, '{:.2f}')}, on a "
        f"scale from 0 to 1.",
    )

    # 统计各特征在不同折一再入选的情况，沿用绘制上方热图时的聚合方式。
    #
    # `importance_df` 对每个（配置，折，特征）都有一行，因此一个折中数值最高的五条*原始记录*可能只是五个配置一致认为同一项特征最重要。对 `nasdaq100_microstructure` 实测，折 0 的前五行全都是 `time_since_open`。直接计数会使仅在单个折排入前五的特征也超过“多数折均入选”的门槛：若有两个折，门槛为 1.5，同一折中的两个配置就已超过。
    #
    # 因此，先将每个（特征，折）组合的重要性聚合为一个值，再选出每折排名前五的特征，
    # 然后统计每个特征入选的折数，而不是行数。在同一份登记表中，
    # 按行计数识别出两个持续重要的特征，按折计数则识别出三个——
    # `rv_30m` 在两折中都排进了前五，但按原始行计数时漏掉了它。
    n_total_folds = importance_df["fold_id"].n_unique()
    per_fold = importance_df.group_by(["feature", "fold_id"]).agg(
        pl.col("importance_norm").mean().alias("importance_norm")
    )
    top5_per_fold = (
        per_fold.sort(["fold_id", "importance_norm"], descending=[False, True])
        .group_by("fold_id")
        .head(5)
    )
    recurrence = (
        top5_per_fold.group_by("feature")
        .agg(pl.col("fold_id").n_unique().alias("n_folds_top5"))
        .sort("n_folds_top5", descending=True)
    )
    persistent = recurrence.filter(pl.col("n_folds_top5") >= n_total_folds * 0.75)
    if persistent.height > 0:
        # 显示文字：持续入选的特征（在 ≥75% 的折中进入前 5 名）：`{persistent['feature'].to_list()}`
        print(f"\nPersistent features (top-5 in ≥75% of folds): {persistent['feature'].to_list()}")


# ---------------------------------------------------------------------------
# 图 8：按市场状态分组的表现条形图
# ---------------------------------------------------------------------------


def plot_regime_bars(
    regime_df: pl.DataFrame,
    title: str = "Model performance changes sign across volatility regimes",
) -> None:
    # 中文说明
    # 绘制各模型族在不同波动率状态下 IC 的分组条形图。
    """Grouped bar chart of IC by volatility regime per family."""
    if regime_df.height == 0:
        return

    regimes = sorted(regime_df["regime"].unique().to_list())
    families = sorted(regime_df["family"].unique().to_list())
    n_fam = len(families)

    fig, ax = plt.subplots(figsize=(max(8, n_fam * 2), 5), layout="tight")

    x = np.arange(n_fam)
    plotted_ic: list[float] = []
    width = 0.35
    colors_regime = {
        "low_vol": COLORS.get("blue", "#3B82F6"),
        "high_vol": COLORS.get("amber", "#F59E0B"),
    }

    has_hac = "ic_se_hac" in regime_df.columns
    for i, regime in enumerate(regimes):
        regime_data = regime_df.filter(pl.col("regime") == regime)
        ics, ses = [], []
        for fam in families:
            fam_data = regime_data.filter(pl.col("family") == fam)
            if fam_data.height > 0:
                # 若已回填日度不确定性，优先使用 HAC 标准误。只有缺少 HAC 估计时，才回退到折间标准差除以 sqrt(n)。
                if has_hac and fam_data["ic_se_hac"][0] is not None:
                    ic = (
                        fam_data.get_column("ic_mean_daily")[0]
                        if "ic_mean_daily" in fam_data.columns
                        else fam_data["ic_mean"][0]
                    )
                    se = fam_data["ic_se_hac"][0]
                else:
                    ic = fam_data["ic_mean"][0]
                    std = fam_data["ic_std"][0]
                    n = fam_data["n_periods"][0]
                    se = std / np.sqrt(max(n, 1))
                ics.append(ic)
                ses.append(se)
            else:
                ics.append(0)
                ses.append(0)

        plotted_ic.extend(ics)
        offset = (i - 0.5) * width
        bars = ax.bar(
            x + offset,
            ics,
            width,
            yerr=ses,
            label=regime.replace("_", " ").title(),
            color=colors_regime.get(regime, f"C{i}"),
            alpha=0.8,
            capsize=3,
        )

        for j, (bar, ic) in enumerate(zip(bars, ics, strict=False)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{ic:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=30, ha="right")
    # 显示文字：平均 IC
    ax.set_ylabel("Mean IC")
    add_message_title(ax, title)
    ax.legend()
    fig.tight_layout()
    # 显示文字：平均 IC 的分组条形图。横轴有 `{n_fam}` 个模型族，每个波动率状态（`{', '.join((r.replace('_', ' ') for r in regimes))}`）对应一根柱，附误差条，并以虚线标出零值。图中 IC 范围为 `{_span(plotted_ic)}`。
    show_with_alt(
        fig,
        f"Grouped bar chart of mean IC for {n_fam} model families along the x-axis, one bar per "
        f"volatility regime ({', '.join(r.replace('_', ' ') for r in regimes)}), with error bars "
        f"and a dashed line at zero. Plotted IC spans {_span(plotted_ic)}.",
    )


# ---------------------------------------------------------------------------
# 带 HAC 置信区间的排名图与每日 IC 滚动图
# ---------------------------------------------------------------------------


def plot_hac_ci_leaderboard(
    metrics: pl.DataFrame,
    *,
    label_col: str = "config_name",
    family_col: str = "family",
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
    boot_lo_col: str = "ic_boot_lo",
    boot_hi_col: str = "ic_boot_hi",
    title: str = "Daily-pooled IC ± HAC 95% CI",
    top_n: int | None = 25,
) -> None:
    # 中文说明
    # 以点图展示按日汇总的 IC 排名及其 HAC 置信区间。
    #
    # 每行代表一个模型配置。点表示日度 IC 点估计，粗线段为 95% HAC 置信区间；若有自助法区间，则以较淡的外侧线段显示。HAC 区间重叠的配置以浅色背景带归在一起，使读者看清哪些差距处于噪声范围内。
    """Dot-plot leaderboard of daily-pooled IC with HAC CIs.

    Each row is one model config; the dot is the daily-IC point estimate, the
    thick bar is the HAC 95% CI, and a faint outer bar is the bootstrap CI
    when present. Configs with overlapping HAC CIs are visually clustered by
    a faint shaded band so the reader sees which gaps are within noise.
    """
    if metrics.height == 0 or ic_col not in metrics.columns:
        return

    df = metrics.sort(ic_col, descending=True, nulls_last=True)
    if top_n is not None and df.height > top_n:
        df = df.head(top_n)

    n = df.height
    fig, ax = plt.subplots(figsize=(8, max(3.5, n * 0.28)), layout="tight")

    family_order = list(dict.fromkeys(df[family_col].to_list()))
    palette = {
        f: COLORS.get(c, f"C{i}")
        for i, (f, c) in enumerate(
            zip(family_order, ("blue", "amber", "emerald", "violet", "rose", "teal"), strict=False)
        )
    }

    y = np.arange(n)[::-1]  # 从上到下按 IC 从高到低排列
    has_boot = boot_lo_col in df.columns and boot_hi_col in df.columns

    # 用底色表示按置信区间无法区分的组，即区间相互重叠的带。
    if {lo_col, hi_col}.issubset(df.columns):
        ic_vals = df[ic_col].to_numpy()
        lo_vals = df[lo_col].to_numpy()
        hi_vals = df[hi_col].to_numpy()
        running_lo = float("inf")
        band_start = None
        band_idx = 0
        for k in range(n):
            lo, hi = lo_vals[k], hi_vals[k]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            if band_start is None:
                band_start = k
                running_lo = lo
                continue
            if hi >= running_lo:
                running_lo = max(running_lo, lo)
            else:
                if k - band_start >= 2:
                    ax.axhspan(
                        y[k - 1] - 0.45,
                        y[band_start] + 0.45,
                        color=("0.92" if band_idx % 2 == 0 else "0.96"),
                        zorder=0,
                    )
                    band_idx += 1
                band_start = k
                running_lo = lo
        if band_start is not None and n - band_start >= 2:
            ax.axhspan(
                y[n - 1] - 0.45,
                y[band_start] + 0.45,
                color=("0.92" if band_idx % 2 == 0 else "0.96"),
                zorder=0,
            )

    for k in range(n):
        row = df.row(k, named=True)
        fam = row.get(family_col, "?")
        col = palette.get(fam, "0.4")
        ic = row.get(ic_col)
        lo = row.get(lo_col)
        hi = row.get(hi_col)
        if ic is None or not np.isfinite(ic):
            continue
        if has_boot:
            blo = row.get(boot_lo_col)
            bhi = row.get(boot_hi_col)
            if blo is not None and bhi is not None:
                ax.hlines(y[k], blo, bhi, color="0.7", linewidth=1.0, zorder=2)
        if lo is not None and hi is not None:
            ax.hlines(y[k], lo, hi, color=col, linewidth=2.5, zorder=3)
        ax.plot(ic, y[k], "o", color=col, markersize=5, zorder=4)

    ax.axvline(0, color="0.5", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r[family_col]} / {r[label_col]}" for r in df.iter_rows(named=True)],
        fontsize=7,
    )
    # 显示文字：按日汇总的 IC
    ax.set_xlabel("Daily-pooled IC")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3, zorder=0)
    fig.tight_layout()
    ics = df[ic_col].to_numpy().astype(float)
    if {lo_col, hi_col}.issubset(df.columns):
        los = df[lo_col].to_numpy().astype(float)
        his = df[hi_col].to_numpy().astype(float)
        # 上面的绘图循环会跳过点估计缺失或非有限的行。因此，即便区间有效，只要没有 `ic`，该行也不会显示。若此处将它计入，就会在说明文字里描述一条实际上没画出来的线段。
        finite = np.isfinite(los) & np.isfinite(his) & np.isfinite(ics)
        excludes_zero = int(np.sum(finite & ((los > 0) | (his < 0))))
        ci_clause = (
            f" {excludes_zero} of the {int(finite.sum())} intervals drawn exclude zero, "
            f"which a dashed vertical line marks."
        )
    else:
        ci_clause = " A dashed vertical line marks zero."
    # 显示文字：`{n}` 项模型配置的点图，每行一项，按日汇总的 IC 从高到低排列。点表示点估计，线段为相应的 95% HAC 置信区间`{(', with a fainter bootstrap interval behind it' if has_boot else '')}`。点估计的范围为 `{_span(ics, '{:+.4f}')}`。`{ci_clause}`
    show_with_alt(
        fig,
        f"Dot plot of {n} model configurations, one row each, ordered by daily-pooled IC with the "
        f"highest at the top. The dot is the point estimate and the bar is its HAC 95% confidence "
        f"interval"
        f"{', with a fainter bootstrap interval behind it' if has_boot else ''}. "
        f"Point estimates span {_span(ics, '{:+.4f}')}.{ci_clause}",
    )


def plot_label_horizon_forest(
    metrics: pl.DataFrame,
    *,
    families: list[str] | None = None,
    labels: list[str] | None = None,
    label_display: dict[str, str] | None = None,
    family_display: dict[str, str] | None = None,
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
    family_col: str = "family",
    label_col: str = "label",
    title: str = "",
) -> None:
    # 中文说明
    # 一组小型森林图，逐（模型族，标签）展示排名第 1 的 IC 及其 95% HAC 置信区间。
    #
    # 每幅子图对应一个标签／预测期限；模型族按调用方给出的顺序占据固定纵坐标。若某一（模型族，标签）组合没有运行结果，就在零位画一个灰色短标记并注明“无运行结果”，使缺口清晰可见。跨零的区间显示为淡灰色，排除零的区间采用 :data:`utils.style.COLORS` 指定的模型族颜色。
    #
    # 参数
    # ----------
    # metrics
    #     长格式数据框，每个（模型族，标签）组合的排名第 1 配置对应一行。必需列为 ``family_col``、``label_col``、``ic_col``、``lo_col``、``hi_col``。
    # families
    #     模型族在纵轴上的显示顺序，默认使用 ``metrics`` 中去重并排序后的模型族列表。
    # labels
    #     标签在各子图中的显示顺序，默认使用 ``metrics`` 中去重并排序后的标签列表。
    """Small-multiples forest of rank-1 IC ± HAC 95% CI per (family, label).

    Each subplot is one label/horizon; within a subplot, families occupy
    fixed y positions in caller-supplied order. Tiles where a (family, label)
    pair has no run are drawn as a gray "no run" stub at zero so the gap is
    visible. CIs that straddle zero render in muted gray; CIs that exclude
    zero render in the family color from :data:`utils.style.COLORS`.

    Parameters
    ----------
    metrics
        Long-format frame with one row per (family, label) rank-1 config.
        Columns required: ``family_col``, ``label_col``, ``ic_col``,
        ``lo_col``, ``hi_col``.
    families
        Display order for families along the y-axis. Defaults to the unique
        family list as seen in ``metrics`` (sorted).
    labels
        Display order for labels across subplots. Defaults to the unique
        label list as seen in ``metrics`` (sorted).
    """
    if metrics is None or metrics.height == 0 or ic_col not in metrics.columns:
        return

    fams = list(families) if families else sorted(metrics[family_col].unique().to_list())
    lbls = list(labels) if labels else sorted(metrics[label_col].unique().to_list())
    n_lab = len(lbls)
    n_fam = len(fams)
    if n_lab == 0 or n_fam == 0:
        return

    family_palette = {f: _family_color(f) for f in fams}
    label_display = label_display or {}
    family_display = family_display or {}

    fig, axes = plt.subplots(
        1,
        n_lab,
        figsize=(3.2 * n_lab + 0.5, max(2.5, 0.45 * n_fam + 1.2)),
        sharey=True,
        constrained_layout=True,
    )
    if n_lab == 1:
        axes = [axes]

    y_pos = np.arange(n_fam)
    plotted_ic: list[float] = []
    n_drawn = 0
    n_excludes_zero = 0
    for ax, lbl in zip(axes, lbls):
        sub = metrics.filter(pl.col(label_col) == lbl)
        sub_map = {r[family_col]: r for r in sub.iter_rows(named=True)}
        for i, fam in enumerate(fams):
            row = sub_map.get(fam)
            if row is None or row.get(ic_col) is None or not np.isfinite(row.get(ic_col)):
                # 显示文字：无运行结果
                ax.text(
                    0.0,
                    y_pos[i],
                    "no run",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="0.55",
                    style="italic",
                )
                continue
            ic = float(row[ic_col])
            lo = row.get(lo_col)
            hi = row.get(hi_col)
            ci_valid = lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi)
            crosses_zero = bool(ci_valid and lo <= 0 <= hi)
            plotted_ic.append(ic)
            n_drawn += 1
            n_excludes_zero += int(ci_valid and not crosses_zero)
            color = (
                "#999999" if (not ci_valid or crosses_zero) else family_palette.get(fam, "#444444")
            )
            if ci_valid:
                ax.plot([lo, hi], [y_pos[i], y_pos[i]], color=color, linewidth=2.0, alpha=0.85)
            ax.plot(ic, y_pos[i], marker="o", color=color, markersize=6, zorder=3)

        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(label_display.get(lbl, lbl), fontsize=10)
        ax.grid(True, axis="x", linestyle=":", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(
        [family_display.get(f, f) for f in fams],
        fontsize=9,
    )
    axes[0].invert_yaxis()
    # 显示文字：信息系数（按日汇总，95% HAC 置信区间）
    fig.supxlabel("Information Coefficient (daily-pooled, 95% HAC CI)", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    # 显示文字：森林图包含 `{n_lab}` 幅并排子图，每个标签（`{', '.join((label_display.get(l, l) for l in lbls))}`）一幅。在共用纵轴上，各图展示 `{n_fam}` 个模型族按日汇总的 IC 及其 95% HAC 置信区间。全部 `{n_lab * n_fam}` 个模型族－标签组合中，`{n_drawn}` 个有运行结果，其余标为“无运行结果”。已绘制的区间中有 `{n_excludes_zero}` 个排除零，用模型族颜色显示，其余呈灰色。点估计的范围为 `{_span(plotted_ic, '{:+.4f}')}`。
    show_with_alt(
        fig,
        f"Forest plot in {n_lab} side-by-side panels, one per label "
        f"({', '.join(label_display.get(l, l) for l in lbls)}), each showing daily-pooled IC with "
        f"its 95% HAC confidence interval for {n_fam} model families on a shared y-axis. "
        f"{n_drawn} of the {n_lab * n_fam} family-label pairs have a run, the rest marked "
        f"'no run'; {n_excludes_zero} of the drawn intervals exclude zero and are shown in the "
        f"family colour, the remainder in grey. Point estimates span "
        f"{_span(plotted_ic, '{:+.4f}')}.",
    )


def plot_rolling_daily_ic(
    daily_metrics: pl.DataFrame,
    *,
    window: int = 63,
    label: str = "",
) -> None:
    # 中文说明
    # 绘制每日 IC 的滚动均值，用浅色带显示日度噪声。
    #
    # 输入应是带有 ``[fold_id, date, ic, n_obs]`` 列的数据框（即回填流程写出的 `daily_metrics.parquet`）。按 ``date`` 排序后计算滚动均值，从而跨折汇总。
    """Plot rolling mean of daily IC with a faint shaded band for daily noise.

    Expects a frame with columns ``[fold_id, date, ic, n_obs]`` (the
    `daily_metrics.parquet` written by the backfill). Pools across folds by
    sorting on ``date`` and computing the rolling mean.
    """
    if daily_metrics is None or daily_metrics.height == 0 or "ic" not in daily_metrics.columns:
        return

    df = defined_ic(daily_metrics).sort("date")
    if df.height == 0:
        # 上面的条件检查的是输入；`defined_ic` 才会剔除 IC 未定义的日期，而且可能把所有日期都剔除。对空日期数组做归约运算会抛出异常，因此这里直接返回。加入替代文本之前的版本遇到这种情况时会绘制一张空图。
        return
    if df.height < window:
        window = max(5, df.height // 4)

    dates = df["date"].to_numpy()
    ic = df["ic"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 3.2), layout="tight")
    # 显示文字：每日 IC
    ax.plot(dates, ic, color="0.7", linewidth=0.4, alpha=0.6, label="Daily IC")
    if window > 1 and df.height >= window:
        roll_mean = (
            df.with_columns(pl.col("ic").rolling_mean(window).alias("__roll"))
            .get_column("__roll")
            .to_numpy()
        )
        # 显示文字：滚动均值（`{window}` 天）
        ax.plot(
            dates,
            roll_mean,
            color=COLORS.get("blue", "#3B82F6"),
            linewidth=1.6,
            label=f"Rolling mean ({window}d)",
        )

    ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Date")
    # 显示文字：横截面 IC
    ax.set_ylabel("Cross-sectional IC")
    # 显示文字：每日 IC 时间序列`{(' - ' + label if label else '')}`
    ax.set_title(f"Daily IC time series{(' - ' + label) if label else ''}")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    alt = (
        f"Line chart of daily cross-sectional IC over {df.height} days from {dates.min()} to "
        f"{dates.max()}, against a dashed line at zero. Daily values span {_span(ic)}"
    )
    if window > 1 and df.height >= window:
        alt += f", and a {window}-day rolling mean drawn over them spans {_span(roll_mean)}"
    show_with_alt(fig, alt + ".")
