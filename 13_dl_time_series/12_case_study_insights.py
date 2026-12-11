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
# <a id="what-the-architectures-did-across-the-books-case-studies"></a>
#
# # 各种架构在全书案例中的实际表现
#
# **Docker 镜像**：`ml4t`
#
# 本章此前每篇笔记本都只在一个面板的一次切分上演示一种架构，并提醒读者，一次数据切分不足以给架构排名。本篇才真正提出比较排名的问题。在有深度学习流程的案例中，读取注册表中已经保存的前推验证结果，比较 LSTM、NLinear、TSMixer、TCN 和 PatchTST，并与第 11 章的线性基准、第 12 章的梯度提升模型和表格网络 TabM 对照。
#
# 这里不训练任何模型。所有数字都来自此前已经完成的运行。因此本篇成为本章唯一跨数据集进行比较的地方；各案例的具体细节见 `case_studies/{cs}/11_model_analysis.py`。
#
# **阅读时记住两点。** 每项比较仅纳入覆盖相同验证折和相同天数的配置，避免某个模型仅仅因为测试窗口较短或较容易就胜出。各折结果的分布描述的是这些折之间的差异，并非置信区间。不确定性估计来自每日 IC 的 HAC 区间，而非按折展示的小提琴图。
#
# **学习目标**
#
# - 解读平均每日 Spearman IC 及其 HAC 95% 区间，说明区间覆盖的量和无法推断的量。
# - 查看“架构 × 案例”的覆盖图，先留意哪些格子为空，再读有数值的格子。
# - 将各折分布、检查点轨迹和共形覆盖率当作运行诊断指标，理解它们不同于模型评分。
# - 在共享时间戳上比较深度学习与最强表格模型族，说明点估计之差为什么不能直接当作统计检验。
# - 把各架构归入循环、MLP、卷积和注意力类别，检验架构类别是否比单个模型更能解释结果。
#
# **书中对应内容**：第 13.7 节（实务框架）和第 13.9 节（案例研究的启示）。
#
# **前置条件**：各案例分架构的训练笔记本（`dl_lstm.py`、`dl_nlinear.py`、`dl_tsmixer.py`、`dl_tcn.py`、`dl_patchtst.py`）已经将 `deep_learning` 家族的结果写入该案例的 `run_log/registry.db`。线性、GBM 与 TabM 基准来自第 11–12 章的流程。

# %%
# 中文说明
# 案例研究的启示：从注册表汇总跨案例的深度学习结果。
"""Case Study Insights: Deep Learning cross-case-study registry aggregation."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ml4t.diagnostic 会动态加载 cudart。先载入 torch，使它自带的 CUDA 运行库获得优先权。此优先顺序与 case_studies/utils/model_analysis.py 相同。
import torch  # noqa: F401
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# %%
from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    DATASET_META,
    PRIMARY_LABELS,
    SHORT_NAMES,
)
from case_studies.utils.insight_chapter import (
    RegistrySelectionError,
    collect_checkpoint_fold_trajectories,
    collect_fold_ic_per_cs,
    collect_grid_per_cs,
    collect_multi_label_per_cs,
    collect_rank1_per_cs,
    compare_ic_on_shared_timestamps,
    conformal_coverage_for_selected_prediction,
    plot_cross_cs_forest,
    plot_multi_label_horizon,
    plot_per_fold_violin,
)
from case_studies.utils.model_analysis import (
    load_daily_metrics_series,
    load_metrics_from_registry,
)
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_with_alt

# %% [markdown]
# 这里只按消息和模块屏蔽一项警告。提供 `by` 分组后，Polars 无法自行验证表格是否已排序，每次分组执行 `join_asof` 都会提醒。`case_studies/utils/conformal.py` 已在每次联接之前按实体和步数排序，满足警告所指的前提。因此这条警告只是表示 Polars 无法代为执行检查，并非存在实际问题。不管来自该模块还是其他模块，其余所有警告仍会显示。

# %%
warnings.filterwarnings(
    "ignore",
    message="Sortedness of columns cannot be checked",
    category=UserWarning,
    module=r".*case_studies\.utils\.conformal",
)

# %% tags=["parameters"]
SEED = 42
FAMILY = "deep_learning"
TABULAR_BASELINES = ("linear", "gbm", "tabular_dl")
CONFORMAL_LEVEL = 0.90

# %%
set_global_seeds(SEED)


# %% [markdown]
# **架构辅助函数**：把注册表的 `config_name` 值映射为后续所有图表采用的显示名称，使四种 LSTM 变体合并到同一行 `LSTM`，并让各架构的对照表保持一致。


# %%
def architecture(config_name: str) -> str:
    # 中文说明
    # 返回深度学习 config_name 的显示名称（LSTM 变体统一显示为 'LSTM'）。
    """Display name for a DL config_name (LSTM variants collapse to 'LSTM')."""
    if config_name.startswith("lstm"):
        return "LSTM"
    return {"nlinear": "NLinear", "tsmixer": "TSMixer", "tcn": "TCN", "patchtst": "PatchTST"}.get(
        config_name,
        config_name.upper(),
    )


# %% [markdown]
# 架构分类用于汇总比较；完整网格加载器会明确保留缺失的架构。

# %%
ARCH_CLASS = {
    "LSTM": "recurrent",
    "NLinear": "MLP-style",
    "TSMixer": "MLP-style",
    "TCN": "convolutional",
    "PatchTST": "attention",
}

dl_grid = collect_grid_per_cs(
    CASE_STUDY_IDS,
    FAMILY,
)


# %% [markdown]
# 下文只给覆盖相同验证折及相同天数的配置排名，以免模型只因评估窗口较短或较容易便占先。

# %% [markdown]
# <a id="1-scope-and-coverage"></a>
#
# ## 1. 范围与覆盖情况
#
# 各案例覆盖的深度学习架构不同。并非每种架构都在每个面板上训练过，美国公司特征案例（月度横截面）完全没有深度学习模型族的结果。对每个案例，我们以其主标签为预测目标，主要报告每日 Spearman IC 的平均值及其 HAC 95% 置信区间。相关统计量记录在 `prediction_metrics.ic_mean_daily`、`ic_ci_lo`、`ic_ci_hi` 和 `ic_t_hac` 字段中。这里还载入线性模型（第 11 章）、GBM（第 12 章）和 TabM（`tabular_dl`，第 12 章）的基准结果，以便在第 5 节计算差值。

# %%
coverage_rows = []
for cs in CASE_STUDY_IDS:
    primary = PRIMARY_LABELS[cs]
    dl = dl_grid.filter(pl.col("case_study") == cs)
    if dl.is_empty():
        coverage_rows.append(
            {
                "case_study": SHORT_NAMES[cs],
                "primary_label": primary,
                "dl_archs": "-",
                "n_dl_configs": 0,
            }
        )
        continue
    archs = sorted({architecture(c) for c in dl["config_name"].unique().to_list()})
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[cs],
            "primary_label": primary,
            "dl_archs": ", ".join(archs),
            "n_dl_configs": dl["config_name"].n_unique(),
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
# 显示文字：各案例在主标签上的深度学习架构覆盖：
print("DL architecture coverage per case study (primary label):")
coverage_df

# %%
# 主标签下的架构 × 案例可用性矩阵
all_archs_sorted = ["LSTM", "NLinear", "TSMixer", "TCN", "PatchTST"]
avail_rows = []
for cs in CASE_STUDY_IDS:
    dl = dl_grid.filter(pl.col("case_study") == cs)
    if dl.is_empty():
        for arch in all_archs_sorted:
            avail_rows.append({"short_name": SHORT_NAMES[cs], "architecture": arch, "ic": None})
        continue
    by_arch = (
        dl.with_columns(
            architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8)
        )
        # 本篇每个 group_by 都使用 maintain_order。Polars 的 group_by 默认不保留输入顺序，曾导致五个渲染单元在数据相同的情况下每次以不同顺序输出，其中包括两张表和三句按计算结果列出案例名称的文字。难以发现问题的原因正是数值没有改变：从 diff 看，打乱顺序和结果真的变化很相似。
        .group_by("architecture", maintain_order=True)
        .agg(pl.col("ic_mean_daily").max().alias("ic"))
    )
    arch_to_ic = dict(by_arch.iter_rows())
    for arch in all_archs_sorted:
        avail_rows.append(
            {
                "short_name": SHORT_NAMES[cs],
                "architecture": arch,
                "ic": arch_to_ic.get(arch),
            }
        )

avail_df = pl.DataFrame(avail_rows)
avail_pivot = avail_df.pivot(index="short_name", on="architecture", values="ic").sort("short_name")
# 显示文字：各（案例 × 架构）在主标签上 IC 最高的深度学习配置（空白表示本项比较没有符合条件的运行）：
print(
    "Highest-IC DL configuration per (case study × architecture) at the primary label "
    "(blank = no run eligible for the comparison):"
)
avail_pivot.select(["short_name", *all_archs_sorted])

# %% [markdown]
# 架构覆盖只根据覆盖全部日期、精确匹配验证折的候选计算。缺失的模型族保留为空，不用时段较短或过时的候选填补。

# %%
architecture_coverage = (
    dl_grid.with_columns(
        architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8)
    )
    .group_by("architecture", maintain_order=True)
    .agg(n_case_studies=pl.col("case_study").n_unique())
    # 数量相同时按名称排序。NLinear 和 LSTM 都覆盖 8 个案例，TCN 和 PatchTST 都覆盖 3 个。`sort` 不会保留并列行原来的顺序，若不处理，各次运行中表格、图中柱条及据此生成的句子都会换序。
    .sort(["n_case_studies", "architecture"], descending=[True, False])
)
missing_dl = [
    SHORT_NAMES[cs] for cs in CASE_STUDY_IDS if cs not in set(dl_grid["case_study"].to_list())
]
# 显示文字：**实测覆盖情况。** `{len(CASE_STUDY_IDS)}` 个案例中有 `{dl_grid['case_study'].n_unique()}` 个具有覆盖完整的深度学习候选。缺少的案例：`{', '.join(missing_dl) or 'none'}`。
display(
    Markdown(
        "**Computed coverage.** "
        f"{dl_grid['case_study'].n_unique()} of {len(CASE_STUDY_IDS)} case studies have a "
        f"complete DL candidate; missing: {', '.join(missing_dl) or 'none'}."
    )
)
architecture_coverage

# %% [markdown]
# <a id="2-cross-cs-forest-of-highest-ic-dl-configurations"></a>
#
# ## 2. 各案例最高 IC 深度学习配置的森林图
#
# 对每个有深度学习覆盖的案例，选出主标签上平均每日 IC 最高的架构和配置，绘出估计值及其 HAC 95% 置信区间。实心标记代表 $|t_{HAC}| > 2$（区间不含零），空心标记表示区间覆盖零。

# %%
dl_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
)
dl_rank1_display = dl_rank1.with_columns(
    architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8),
)
# 显示文字：各案例 IC 最高的深度学习配置（主标签，平均每日 IC ± HAC 95% 置信区间）：
print("Highest-IC DL configuration per case study (primary label, average daily IC ± HAC 95 % CI):")
dl_rank1_display.select(
    "short_name",
    "label",
    "architecture",
    "config_name",
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_ci_lo").round(4).alias("ci_lo"),
    pl.col("ic_ci_hi").round(4).alias("ci_hi"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
    pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
)

# %%
fig, forest_ax = plot_cross_cs_forest(
    dl_rank1,
    family=FAMILY,
    title="Highest-IC DL per case study, average daily IC with HAC 95 % CI",
)
# 显示文字：平均每日 IC（HAC 95% 置信区间）
forest_ax.set_xlabel("Average daily IC (HAC 95 % CI)")
# 显示文字：森林图每行对应一个案例，最大的值排在最上方。每行是该案例 IC 最高的深度学习配置，以按日汇总的 IC 为中心绘出水平的 HAC 95% 区间。竖直虚线标出零值。HAC t 统计量绝对值大于二时，标记为实心，否则为空心；图例说明了两者的区别。
show_with_alt(
    fig,
    "A forest plot, one row per case study, ordered so the largest value is at the top. Each row "
    "is a horizontal HAC 95 percent interval around the daily-pooled IC of that case study's "
    "highest-IC deep-learning configuration, with a dashed vertical line at zero. The marker is "
    "filled where the absolute HAC t-statistic exceeds two and hollow where it does not; the "
    "legend gives that distinction.",
)

# %%
n_dl_total = dl_rank1.height
n_sig = int((dl_rank1["ic_t_hac"].abs() > 2.0).sum())
# 显示文字：在 `{n_dl_total}` 个有深度学习覆盖的案例中，`{n_sig}` 个的置信区间不含零（{|t_HAC|>2}）。
print(f"DL CI excludes zero ({{|t_HAC|>2}}) on {n_sig} of {n_dl_total} DL-covered case studies.")

# %%
dl_clear_names = dl_rank1.filter(pl.col("ic_t_hac").abs() > 2)["short_name"].to_list()
dl_overlap_names = dl_rank1.filter(pl.col("ic_t_hac").abs() <= 2)["short_name"].to_list()
# 显示文字：**深度学习的推断结果。** 在选出的 `{dl_rank1.height}` 行中，`{len(dl_clear_names)}` 行的 HAC 区间不含零（`{', '.join(dl_clear_names) or 'none'}`），而 `{', '.join(dl_overlap_names) or 'none'}` 的区间覆盖零。
display(
    Markdown(
        f"**Computed DL inference.** The HAC interval excludes zero for {len(dl_clear_names)} "
        f"of {dl_rank1.height} selected rows ({', '.join(dl_clear_names) or 'none'}) and "
        f"overlaps zero for {', '.join(dl_overlap_names) or 'none'}."
    )
)

# %% [markdown]
# <a id="3-within-family-comparison"></a>
#
# ## 3. 深度学习家族内部比较
#
# 分三节考察架构网格：各案例中每种架构达到的最高 IC（3a），各架构取得最高 IC 的案例数（3b），以及各案例最高 IC 配置在不同训练检查点上的 IC 轨迹（3c）。

# %% [markdown]
# <a id="3a-architecture--case-study-heatmap"></a>
#
# ### 3a. 架构 × 案例热力图
#
# 在每个案例内部，以一个格子展示各架构取得的最高 IC。格子为空代表没有符合比较条件的运行，可能是该架构从未在此案例上训练，也可能虽已训练但未覆盖同行其他配置共同的验证折和日期数。两者都反映覆盖缺失，不能将其当作低分，所以留空。

# %%
arch_cols = all_archs_sorted
cs_labels = avail_pivot["short_name"].to_list()
matrix_values = avail_pivot.select(arch_cols).to_numpy()

fig, ax = plt.subplots(figsize=(7.5, 4.5))
finite_vals = matrix_values[np.isfinite(matrix_values.astype(float))]
vmax = float(np.nanmax(np.abs(finite_vals))) if finite_vals.size else 0.05
masked = np.ma.array(matrix_values.astype(float), mask=~np.isfinite(matrix_values.astype(float)))
cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
cmap.set_bad(color=COLORS["silver_muted"])
im = ax.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(np.arange(len(arch_cols)))
ax.set_xticklabels(arch_cols)
ax.set_yticks(np.arange(len(cs_labels)))
ax.set_yticklabels(cs_labels)
for i in range(len(cs_labels)):
    for j in range(len(arch_cols)):
        v = matrix_values[i, j]
        if v is not None and np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:+.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color=COLORS["silver"] if abs(v) > 0.6 * vmax else COLORS["neutral"],
            )
        else:
            ax.text(j, i, "-", ha="center", va="center", fontsize=8, color=COLORS["silver_muted"])
# 显示文字：各（案例 × 架构）中 IC 最高的深度学习配置
ax.set_title("Highest-IC DL configuration per (case study × architecture)")
# 显示文字：平均每日 IC
fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label="Average daily IC")
# 显示文字：热力图每行对应一个案例，每列代表一种架构。发散色阶以零为中心，按照图中最大绝对值对称设置上下限。每格的颜色和文字均表示该架构在对应案例上达到的最高每日 IC。灰格表示无可比较运行：可能从未训练，也可能未覆盖相同的验证折与日期。色条标出对应尺度。
show_with_alt(
    fig,
    "A heatmap with one row per case study and one column per architecture, on a diverging colour "
    "scale centred at zero and symmetric about the largest absolute value present. Each cell is "
    "the highest daily IC that architecture reached on that case study, printed in the cell "
    "as well as shaded; greyed-out cells are pairs with no run eligible for the comparison, "
    "whether because the architecture was not trained there or because its runs did not "
    "cover the same folds and days. A colour bar gives the scale.",
)

# %%
leader_text = ", ".join(
    f"{row['short_name']}: {row['architecture']}"
    for row in dl_rank1_display.sort("short_name").iter_rows(named=True)
)
# 显示文字：**各案例中 IC 最高的架构。** `{leader_text}`。热力图中的空格表示覆盖缺失，统计时按缺失处理。
display(
    Markdown(
        f"**Highest-IC architecture per case study.** {leader_text}. Blank heatmap cells are "
        "coverage gaps, and they are counted as such rather than as a low score."
    )
)

# %% [markdown]
# <a id="3b-aggregate-which-architecture-achieves-the-highest-ic-most-often"></a>
#
# ### 3b. 汇总：哪种架构最常取得最高 IC？
#
# 在有深度学习模型的案例中，统计各架构在主标签上取得最高 IC 的次数。每根柱都标出该架构获胜的那些案例的平均 IC；上表还列出这些案例中的最小值和最大值。IC 的幅度和获胜次数同样重要。

# %%
arch_top_counts = (
    dl_rank1_display.group_by("architecture", maintain_order=True)
    .agg(
        n_cs_with_highest_ic=pl.col("case_study").len(),
        ic_mean=pl.col("ic_mean_daily").mean(),
        ic_min=pl.col("ic_mean_daily").min(),
        ic_max=pl.col("ic_mean_daily").max(),
    )
    .sort(["n_cs_with_highest_ic", "architecture"], descending=[True, False])
)
# 显示文字：主标签上获得最高 IC 的架构（在有深度学习模型的案例中计数）：
print("Architecture achieving the highest IC at the primary label (count across DL-covered CSs):")
arch_top_counts

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.bar(
    arch_top_counts["architecture"].to_list(),
    arch_top_counts["n_cs_with_highest_ic"].to_list(),
    color=COLORS["blue"],
)
ax.set_xlabel("Architecture")
# 显示文字：取得最高 IC 的案例数
ax.set_ylabel("Winning case studies")
# 显示文字：各案例中取得最高 IC 的深度学习架构（次数）
ax.set_title("DL architectures achieving the highest IC per case study (count)")
ax.set_ylim(0, float(arch_top_counts["n_cs_with_highest_ic"].max()) + 0.6)
for i, (n, ic) in enumerate(
    zip(
        arch_top_counts["n_cs_with_highest_ic"].to_list(),
        arch_top_counts["ic_mean"].to_list(),
    )
):
    ax.text(i, n + 0.1, f"IC={ic:+.3f}", ha="center", fontsize=9)
# 显示文字：柱形图每种深度学习架构占一根柱，柱高是该架构取得最高 IC 的案例数，按次数从多到少排列。每根柱上方还标出这些案例的平均 IC，因此若某架构虽然次数多、IC 却很小，也能看得出来。
show_with_alt(
    fig,
    "A bar chart with one bar per deep-learning architecture, its height the number of case "
    "studies where that architecture reached the highest IC, sorted from most to fewest. Each bar "
    "is annotated above with the mean IC across those case studies, so a tall bar built on small "
    "ICs is visible as such.",
)

# %%
architecture_count_text = ", ".join(
    f"{row['architecture']}: {row['n_cs_with_highest_ic']}"
    for row in arch_top_counts.iter_rows(named=True)
)
# 显示文字：**架构领先的次数。** `{architecture_count_text}`。这些次数描述点估计排名第一的情形，不能确立架构在不同面板上普遍优于其他架构。
display(
    Markdown(
        f"**Computed architecture counts.** {architecture_count_text}. Counts describe the "
        "point-estimate leaders; they do not establish superiority across panels."
    )
)

# %% [markdown]
# <a id="3c-checkpoint-dynamics"></a>
#
# ### 3c. 各训练检查点上的变化
#
# 为每个案例 IC 最高的深度学习配置绘制各检查点（训练轮次）的 IC 轨迹，并标出跨验证折的四分位距（IQR）带。曲线有明显峰值时，早停的价值很清楚；曲线平坦则表明，在给定训练预算范围内，选择轮次对优化结果的影响较温和。

# %%
checkpoint_folds = collect_checkpoint_fold_trajectories(dl_rank1)
ckpt_df = (
    checkpoint_folds.group_by(
        ["short_name", "config_name", "checkpoint_value"], maintain_order=True
    )
    .agg(
        ic_median=pl.col("ic").median(),
        ic_q25=pl.col("ic").quantile(0.25),
        ic_q75=pl.col("ic").quantile(0.75),
    )
    .filter(pl.col("checkpoint_value").is_not_null())
    .with_columns(
        architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8),
    )
    .sort(["short_name", "checkpoint_value"])
)

# %%
if not ckpt_df.is_empty():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    palette = ml4t_palette(5, categorical=True)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    line_styles = ["-", "--", "-.", ":"]
    cs_sorted = sorted(ckpt_df["short_name"].unique().to_list())
    for i, cs in enumerate(cs_sorted):
        sub = ckpt_df.filter(pl.col("short_name") == cs).sort("checkpoint_value")
        x = sub["checkpoint_value"].to_numpy()
        med = sub["ic_median"].to_numpy()
        q25 = sub["ic_q25"].to_numpy()
        q75 = sub["ic_q75"].to_numpy()
        color = palette[i % len(palette)]
        arch = sub["architecture"].to_list()[0]
        ax.fill_between(x, q25, q75, color=color, alpha=0.10)
        ax.plot(
            x,
            med,
            color=color,
            marker=markers[i],
            linestyle=line_styles[i % len(line_styles)],
            label=f"{cs} ({arch})",
            linewidth=1.6,
            markersize=4,
            alpha=0.9,
        )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    # 显示文字：训练轮次（检查点）
    ax.set_xlabel("Training epoch (checkpoint)")
    # 显示文字：各折 IC 的中位数（四分位距带）
    ax.set_ylabel("Per-fold IC median (IQR band)")
    # 显示文字：各案例最高 IC 深度学习配置的检查点轨迹
    ax.set_title("Checkpoint dynamics for the highest-IC DL configuration per case study")
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    # 显示文字：共用坐标轴，每个案例画一条线：横轴是已保存检查点的训练轮次，纵轴为各折 IC 的中位数，阴影表示四分位距。每条线采用不同的颜色、标记和线型，水平虚线标出零值，图例给出案例及其架构。
    show_with_alt(
        fig,
        "One set of axes carrying a line per case study: the per-fold median IC against the "
        "training epoch of the saved checkpoint, each line shaded with its interquartile band and "
        "drawn in its own colour, marker and dash pattern. A dashed horizontal line marks zero, "
        "and the legend names each case study with its architecture.",
    )
else:
    # 显示文字：没有可用的深度学习检查点数据。
    print("No DL checkpoint data available.")

# %%
trajectory_peaks = (
    ckpt_df.sort("ic_median", descending=True)
    .group_by("short_name", maintain_order=True)
    .first()
    .select("short_name", "architecture", "checkpoint_value", "ic_median")
    .sort(["checkpoint_value", "short_name"])
)
peak_text = ", ".join(
    f"{row['short_name']}: {int(row['checkpoint_value'])}"
    for row in trajectory_peaks.iter_rows(named=True)
)
# 显示文字：**检查点峰值。** 各入选配置的 IC 中位数峰值出现在 `{peak_text}`。
display(Markdown(f"**Computed checkpoint peaks.** Selected median-IC peaks occur at {peak_text}."))

# %% [markdown]
# <a id="4-stability-and-uncertainty"></a>
#
# ## 4. 稳定性与不确定性
#
# 主要指标是平均每日 IC 及其 HAC 置信区间。各折 IC 用于诊断稳定性，共形覆盖率用于诊断校准情况。

# %% [markdown]
# <a id="4a-per-fold-ic-distribution"></a>
#
# ### 4a. 各验证折的 IC 分布
#
# 对每个有深度学习模型的案例，选出 IC 最高的配置，以箱线图叠加散点展示各折 IC 分布，再按主要 IC 指标从左到右排序。

# %%
dl_fold = collect_fold_ic_per_cs(dl_rank1)
dl_fold_summary = (
    dl_fold.group_by(["case_study", "short_name"], maintain_order=True)
    .agg(
        n_folds=pl.col("ic").count(),
        median=pl.col("ic").median(),
        std=pl.col("ic").std(),
        pct_positive=(pl.col("ic") > 0).mean(),
    )
    .sort("median", descending=True)
)
# 显示文字：各案例 IC 最高的深度学习配置的逐折 IC 汇总（主标签）：
print("Per-fold IC summary for the highest-IC DL configuration (primary label):")
dl_fold_summary

# %%
order = dl_rank1.sort("ic_mean_daily", descending=True)["short_name"].to_list()
fig, _ = plot_per_fold_violin(
    dl_fold,
    order=order,
    title="Per-fold IC of the highest-IC DL configuration, primary label",
)
# 显示文字：箱线图中每个案例对应一个箱体，按平均每日 IC 排列，展示该案例最高 IC 深度学习配置的各折 Spearman IC 分布。每一折还以半透明散点叠加在对应箱体上，水平虚线标出零值。
show_with_alt(
    fig,
    "A box plot with one box per case study, ordered by average daily IC, showing the "
    "distribution of per-fold Spearman ICs for that case study's highest-IC deep-learning "
    "configuration. Every individual fold is also drawn as a semi-transparent point over its box, "
    "and a dashed horizontal line marks zero.",
)

# %% [markdown]
# 各折汇总只能用来诊断稳定性。推断依据仍是按时间排列的每日 IC 序列，不能用少量折的汇总值代替。

# %%
positive_majority = dl_fold_summary.filter(pl.col("pct_positive") > 0.5)["short_name"].to_list()
# 显示文字：**逐折诊断。** 在所选 `{dl_fold_summary.height}` 个深度学习配置中，`{len(positive_majority)}` 个的正 IC 验证折超过半数：`{', '.join(positive_majority) or 'none'}`。
display(
    Markdown(
        f"**Computed fold diagnostic.** {len(positive_majority)} of "
        f"{dl_fold_summary.height} selected DL rows have a positive-fold majority: "
        f"{', '.join(positive_majority) or 'none'}."
    )
)

# %% [markdown]
# <a id="4b-cross-fitted-oof-fold-calibration-at-the-90--nominal-level"></a>
#
# ### 4b. 名义覆盖率为 90% 时的交叉拟合折外（OOF）校准
#
# 这里测量的是 `conformal_weighted` 配置器确定仓位大小时所用的区间宽度。对每个标的，校准使用截至 `t - h` 已知的该标的全部残差。`h` 是确定仓位大小时采用的滞后步数，以数据步为单位，取值为 `max(1, label horizon)`。即使标签期限为零，也要滞后一步，因为在记录结果的那条观测出现之前，仓位就已确定。若某个标的自身的残差太少，就使用汇总所有标的的残差后算出的分位数。若某次决策的残差绝对值不超过区间半宽，就算覆盖。校准良好的深度学习信号应落在对角线附近（经验覆盖率等于名义覆盖率）。线下方的点表示区间过窄，线上方的点表示区间过宽。〔译注：原文写作“对角线”。本图的横轴是平均区间宽度，纵轴是经验覆盖率，因此名义覆盖率在图中对应一条水平虚线。〕各案例均以同一批评估观测中实际收益的标准差为单位报告区间宽度，使收益幅度不同的案例仍可比较。
#
# 这项诊断反映残差的离散程度，不能提供覆盖率保证。分割共形方法的有限样本覆盖保证要求校准残差与评估残差具有可交换性，而收益残差不满足这一条件。各折的折外预测可能来自不同的拟合模型，实际的仓位配置流程也没有任何步骤直接读取区间或覆盖水平。

# %%
conformal_rows = []
conformal_unavailable = []
for selected in dl_rank1.iter_rows(named=True):
    cs = selected["case_study"]
    try:
        df = conformal_coverage_for_selected_prediction(selected)
    except RegistrySelectionError as error:
        if "fewer than 30 rows" not in str(error):
            raise
        conformal_unavailable.append(SHORT_NAMES[cs])
        continue
    sub = df.filter(pl.col("nominal_level") == CONFORMAL_LEVEL)
    if sub.is_empty():
        continue
    r = sub.row(0, named=True)
    conformal_rows.append(
        {
            "short_name": SHORT_NAMES[cs],
            "config_name": r["config_name"],
            "architecture": architecture(r["config_name"]),
            "nominal_level": r["nominal_level"],
            "empirical_coverage": r["empirical_coverage"],
            "interval_width_frac_std": r["mean_interval_width_frac_std"],
            "n_test": r["n_test"],
        }
    )

conformal_df = pl.DataFrame(conformal_rows).sort("short_name")
# 显示文字：名义水平 `{CONFORMAL_LEVEL:.0%}` 下交叉拟合的折外校准；行数不足：`{', '.join(conformal_unavailable) or 'none'}`
print(
    f"Cross-fitted OOF calibration at the {CONFORMAL_LEVEL:.0%} nominal level; "
    f"insufficient rows: {', '.join(conformal_unavailable) or 'none'}"
)
conformal_df.select(
    "short_name",
    "architecture",
    pl.col("empirical_coverage").round(3).alias("empirical_cov"),
    pl.col("interval_width_frac_std").round(3).alias("width_frac_std"),
    "n_test",
)


# %%
def label_placements(x: np.ndarray, y: np.ndarray) -> list[tuple[int, int, str]]:
    # 中文说明
    # 设置各数据点标签的位置偏移（以磅计）和水平对齐方式。
    #
    # 默认把标签放在标记右侧。若一个点与垂直方向上的相邻点在两个轴上都接近，就将它们的标签交替放在左右两侧。若改在竖直方向堆叠标签，多个案例落在很窄的覆盖率范围时便会重叠；如果把每个后续标签推得更高，最上方的标签又会超出坐标轴。
    """Offset in points and horizontal alignment for each point's label.

    Labels are placed to the right of their marker by default. Where a point sits
    close to its vertical neighbour in both axes, the two alternate sides instead:
    stacking them vertically collides once several case studies share a narrow
    coverage band, and pushing each successive label further up walks the topmost
    one off the axes.
    """
    order = sorted(range(len(y)), key=lambda i: y[i])
    y_span = float(np.ptp(y)) or 1.0
    x_span = float(np.ptp(np.log10(x))) or 1.0
    placements: list[tuple[int, int, str]] = [(8, 4, "left")] * len(y)
    side = 0
    for rank, index in enumerate(order):
        if rank:
            previous = order[rank - 1]
            close = abs(y[index] - y[previous]) / y_span < 0.12 and (
                abs(np.log10(x[index]) - np.log10(x[previous])) / x_span < 0.25
            )
            side = 1 - side if close else 0
        placements[index] = (8, 4, "left") if side == 0 else (-8, 4, "right")
    return placements


# %% [markdown]
# 将完整校准图组装在同一个渲染单元内。水平参照线标记的是名义覆盖目标，并非表现门槛。


# %%
def plot_conformal_coverage(conformal_df: pl.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))
    emp = conformal_df["empirical_coverage"].to_numpy()
    width = conformal_df["interval_width_frac_std"].to_numpy()
    names = conformal_df["short_name"].to_list()
    gap = np.abs(emp - CONFORMAL_LEVEL)
    cmap = LinearSegmentedColormap.from_list(
        "ml4t_calibration_gap", [COLORS["silver_muted"], COLORS["amber"]]
    )
    sc = ax.scatter(
        width,
        emp,
        s=90,
        edgecolor=COLORS["silver"],
        c=gap,
        cmap=cmap,
        vmin=0.0,
        vmax=max(0.01, float(gap.max())),
    )
    for (dx, dy, ha), name, xv, yv in zip(
        label_placements(width, emp), names, width, emp, strict=True
    ):
        ax.annotate(name, (xv, yv), textcoords="offset points", xytext=(dx, dy), ha=ha)
    ax.axhline(
        CONFORMAL_LEVEL,
        color=COLORS["neutral"],
        linestyle="--",
        label=f"Nominal {CONFORMAL_LEVEL:.0%}",
    )
    ax.set_xscale("log")
    ax.margins(x=0.25, y=0.12)
    # 显示文字：平均区间宽度，以同一组观测的结果标准差为单位（对数刻度）
    ax.set_xlabel(
        "Mean interval width, as a fraction of the outcome standard deviation over the "
        "same rows (log scale)"
    )
    # 显示文字：经验覆盖率
    ax.set_ylabel("Empirical coverage")
    # 显示文字：在 `{CONFORMAL_LEVEL:.0%}` 水平上进行交叉拟合的折外校准
    ax.set_title(f"Cross-fitted out-of-fold calibration at the {CONFORMAL_LEVEL:.0%} level")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    # 显示文字：覆盖率差距的绝对值
    fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.04, label="Absolute coverage gap")
    return fig


# %%
if not conformal_df.is_empty():
    fig = plot_conformal_coverage(conformal_df)
    # 显示文字：每个案例对应一个带标签的散点。纵轴表示经验覆盖率，横轴为平均区间宽度，采用对数刻度。宽度除以相同评估行中结果的标准差，使收益幅度不同的案例仍可比较。水平虚线标出名义覆盖率，与虚线的竖直距离表示校准误差，颜色按该误差的绝对值映射，右侧色条给出尺度。
    show_with_alt(
        fig,
        "A scatter with one labelled point per case study: empirical coverage on the vertical "
        "axis against mean interval width on the horizontal, on a logarithmic scale, the width "
        "divided by the standard deviation of the outcomes over the same evaluated rows so that "
        "case studies trading different return magnitudes stay comparable. A dashed horizontal "
        "line marks the nominal coverage level, so vertical distance from it is the calibration "
        "error, and each point is shaded by the absolute size of that error against a colour "
        "bar.",
    )

# %%
if not conformal_df.is_empty():
    conformal_gap = conformal_df.with_columns(
        gap=(pl.col("empirical_coverage") - pl.col("nominal_level")).abs()
    ).sort("gap", descending=True)
    furthest = conformal_gap.row(0, named=True)
    nearest = conformal_gap.sort("gap").row(0, named=True)
    # 显示文字：**共形校准诊断。** 最接近名义覆盖率的面板为 `{nearest['short_name']}`（`{nearest['empirical_coverage']:.3f}`），偏离最远的是 `{furthest['short_name']}`（`{furthest['empirical_coverage']:.3f}`）。最早的折外验证折提供校准状态，之后各折外验证折来自不同次拟合。因此该诊断不能保证同一模型的共形覆盖率，也不能保证实际运行时的覆盖率。
    display(
        Markdown(
            f"**Computed conformal diagnostic.** The nearest panel to nominal is "
            f"{nearest['short_name']} ({nearest['empirical_coverage']:.3f}); the furthest is "
            f"{furthest['short_name']} ({furthest['empirical_coverage']:.3f}). The oldest OOF "
            "fold supplies calibration state and later OOF folds come from different fits, so "
            "this diagnostic is not a same-model conformal or operational coverage guarantee."
        )
    )

# %% [markdown]
# <a id="5-dl-versus-tabular-baselines"></a>
#
# ## 5. 深度学习与表格模型基准
#
# 深度学习面临已有模型的竞争。每个案例都将它与线性模型、GBM 和 TabM 中 IC 最高的表格配置作比较。对选定模型，取评估时间戳的精确交集重新评分。本篇没有用少量验证折的汇总值推断不确定性。


# %%
def family_rank1_collect(family: str) -> pl.DataFrame:
    df = collect_rank1_per_cs(
        CASE_STUDY_IDS,
        family=family,
    )
    if df.is_empty():
        return pl.DataFrame()
    return df.select(
        "case_study",
        "short_name",
        "config_name",
        "prediction_hash",
        "training_hash",
        "ic_n_days",
        pl.col("ic_mean_daily").alias(f"{family}_ic"),
    )


# %% [markdown]
# 在各表格模型族中均先用相同规则筛出覆盖完整的候选，再在案例内选取最强的点估计。

# %%
linear_rank1 = family_rank1_collect("linear")
gbm_rank1 = family_rank1_collect("gbm")
tabm_rank1 = family_rank1_collect("tabular_dl")

# %%
ic_lookup = {
    "linear": linear_rank1,
    "gbm": gbm_rank1,
    "tabular_dl": tabm_rank1,
}


def dl_tabular_delta(cs: str) -> dict | None:
    # 中文说明
    # 将选定的深度学习配置与最强表格模型族对应的行作比较。
    """Compare the selected DL row with the strongest tabular family row."""
    dl_row = dl_rank1.filter(pl.col("case_study") == cs)
    if dl_row.is_empty():
        return None
    selected_dl = dl_row.row(0, named=True)
    family_rows = {}
    for fam in TABULAR_BASELINES:
        sub = ic_lookup[fam].filter(pl.col("case_study") == cs)
        if not sub.is_empty():
            family_rows[fam] = sub.row(0, named=True)
    if not family_rows:
        return None
    best_fam = max(family_rows, key=lambda family: family_rows[family][f"{family}_ic"])
    best_row = family_rows[best_fam]
    dl_daily = load_daily_metrics_series(cs, selected_dl["prediction_hash"])
    baseline_daily = load_daily_metrics_series(cs, best_row["prediction_hash"])
    if dl_daily.is_empty() or baseline_daily.is_empty():
        return None
    matched = compare_ic_on_shared_timestamps(dl_daily, baseline_daily)
    return {
        "case_study": cs,
        "short_name": SHORT_NAMES[cs],
        "dl_arch": architecture(selected_dl["config_name"]),
        "dl_ic": matched["left_ic"],
        "dl_prediction_hash": selected_dl["prediction_hash"],
        "best_baseline_family": best_fam,
        "best_baseline_ic": matched["right_ic"],
        "baseline_prediction_hash": best_row["prediction_hash"],
        "matched_timestamps": matched["n_timestamps"],
        "delta": matched["left_ic"] - matched["right_ic"],
    }


# %% [markdown]
# 先在每个模型族内选出完整覆盖的结果，再在共享的评估时间戳上计算两个点估计。表中未估计两模型之差的不确定性。

# %%
delta_rows = [entry for cs in CASE_STUDY_IDS if (entry := dl_tabular_delta(cs)) is not None]

delta_df = pl.DataFrame(delta_rows).sort("delta", descending=True)
# 显示文字：在共享时间戳上，深度学习减去 IC 最高且覆盖完整的表格基准（主标签）：
print("DL minus highest-IC full-coverage tabular baseline on shared timestamps (primary label):")
delta_df.select(
    "short_name",
    "dl_arch",
    "best_baseline_family",
    pl.col("dl_ic").round(4).alias("dl"),
    pl.col("best_baseline_ic").round(4).alias("base"),
    pl.col("delta").round(4),
    "matched_timestamps",
    "dl_prediction_hash",
    "baseline_prediction_hash",
)

# %% [markdown]
# <a id="5a-dl-versus-highest-ic-tabular-baseline---scatter"></a>
#
# ### 5a. 深度学习与最高 IC 表格基准的散点图
#
# 横轴是 IC 最高的表格基准，纵轴是 IC 最高的深度学习配置，每个点代表一个案例。点在对角线上方表示深度学习优于最高 IC 表格基准，在下方则表示表格基准领先。标记的形状表示选中的表格模型族，颜色只表示点估计之差的方向。

# %%
fam_marker = {"linear": "o", "gbm": "s", "tabular_dl": "D"}


def add_scatter_points(ax: plt.Axes, delta_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    xs = delta_df["best_baseline_ic"].to_numpy()
    ys = delta_df["dl_ic"].to_numpy()
    rows = zip(
        xs,
        ys,
        delta_df["short_name"],
        delta_df["dl_arch"],
        delta_df["best_baseline_family"],
        strict=False,
    )
    for x, y, name, arch, family in rows:
        ax.scatter(
            x,
            y,
            s=90,
            marker=fam_marker[family],
            facecolor=COLORS["positive"] if y > x else COLORS["negative"],
            edgecolor=COLORS["blue"],
            linewidth=1.4,
        )
        ax.annotate(f"{name} ({arch})", (x, y), textcoords="offset points", xytext=(8, 4))
    return xs, ys


# %% [markdown]
# 采用相同刻度并画出等值线，以便对照点估计，而不暗示已估计配对差异的不确定性。


# %%
def format_scatter_axes(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray) -> None:
    lo = float(min(np.min(xs), np.min(ys))) - 0.005
    hi = float(max(np.max(xs), np.max(ys))) + 0.005
    ax.plot([lo, hi], [lo, hi], color=COLORS["neutral"], linestyle="--")
    ax.axhline(0, color=COLORS["silver_muted"], linewidth=0.5)
    ax.axvline(0, color=COLORS["silver_muted"], linewidth=0.5)
    # 显示文字：选定表格基准在共享时间戳上的 IC
    ax.set_xlabel("Selected tabular baseline IC on shared timestamps")
    # 显示文字：选定深度学习模型在共享时间戳上的 IC
    ax.set_ylabel("Selected DL IC on shared timestamps")
    # 显示文字：在共享时间戳上比较深度学习与最高 IC 的表格基准
    ax.set_title("DL vs highest-IC tabular baseline on shared timestamps")


# %% [markdown]
# 形状区分选定的表格模型族，填充颜色仅区分实测差异的方向。


# %%
def scatter_legend_elements() -> list[Line2D]:
    family_labels = {"linear": "Linear", "gbm": "GBM", "tabular_dl": "TabM"}
    elements = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color=COLORS["silver"],
            markerfacecolor=COLORS["silver_muted"],
            markeredgecolor=COLORS["blue"],
            markersize=9,
            label=f"Highest-IC tabular = {family_labels[family]}",
        )
        for family, marker in fam_marker.items()
    ]
    for color, label in [
        (COLORS["positive"], "DL point estimate > tabular"),
        (COLORS["negative"], "DL point estimate < tabular"),
    ]:
        elements.append(Line2D([0], [0], marker="o", color=color, label=label))
    elements.append(Line2D([0], [0], color=COLORS["neutral"], linestyle="--", label="DL = tabular"))
    return elements


# %% [markdown]
# 先定义所有绘图辅助函数，再创建图形。

# %%
fig, ax = plt.subplots(figsize=(8.5, 6.5))
xs, ys = add_scatter_points(ax, delta_df)
format_scatter_axes(ax, xs, ys)
ax.legend(handles=scatter_legend_elements(), loc="upper left", frameon=False, fontsize=8)
# 显示文字：每个案例对应一个带标签的点，纵轴为深度学习的每日 IC，横轴为最高 IC 表格模型族的每日 IC，两轴刻度相同。对角虚线代表两者相等。线上方的点填绿色，下方填红色，标记形状表示用于对照的表格模型族。标签给出案例及其深度学习架构。
show_with_alt(
    fig,
    "A scatter with one labelled point per case study: the deep-learning daily IC on the vertical "
    "axis against the highest-IC tabular family's on the horizontal, on a common scale with a "
    "dashed diagonal where the two are equal. Each point is filled green above the diagonal and "
    "red below it, and its marker shape says which tabular family it was compared against. Labels "
    "give the case study and its deep-learning architecture.",
)

# %%
n_above = int((ys > xs).sum())
# 显示文字：在 `{n_above}`/`{len(ys)}` 个案例上，深度学习的点估计高于表格基准。这个差异未附带基于配对验证折的统计推断。
print(
    f"DL > tabular point estimate on {n_above}/{len(ys)} case studies. "
    "No paired-fold inference is attached to this difference."
)

# %% [markdown]
# <a id="5b-when-does-dl-help-diagnostic-table"></a>
#
# ### 5b. 深度学习什么时候有帮助？诊断表
#
# 把同一个差值与面板层面的特征对照，包括数据频率、标的池规模（实体数），以及 IC 最高的表格模型族。各行按“深度学习减表格模型”的点估计差从大到小排序。

# %%
diagnostic_rows = []
for r in delta_df.iter_rows(named=True):
    cs = r["case_study"]
    meta = DATASET_META.get(cs, {})
    diagnostic_rows.append(
        {
            "short_name": r["short_name"],
            "frequency": meta.get("frequency"),
            "entities": meta.get("entities"),
            "best_tabular": r["best_baseline_family"],
            "tab_ic": r["best_baseline_ic"],
            "dl_arch": r["dl_arch"],
            "dl_ic": r["dl_ic"],
            "delta": r["delta"],
            "matched_timestamps": r["matched_timestamps"],
        }
    )

diagnostic_df = pl.DataFrame(diagnostic_rows)
# 显示文字：深度学习优势诊断表（按点估计差从大到小排序）：
print("DL-help diagnostic table (sorted by point-estimate delta, largest first):")
diagnostic_df.select(
    "short_name",
    "frequency",
    "entities",
    "best_tabular",
    "dl_arch",
    pl.col("tab_ic").round(4).alias("tab_ic"),
    pl.col("dl_ic").round(4).alias("dl_ic"),
    pl.col("delta").round(4).alias("delta"),
    "matched_timestamps",
)

# %%
# 显示文字：**基准比较结果。** 在 `{delta_df.height}` 个可比较案例中，`{n_above}` 个案例的深度学习模型在共享时间戳上的点估计较高。此表没有检验这些差异在统计上是否可以区分。
display(
    Markdown(
        f"**Computed baseline comparison.** DL has the higher shared-timestamp point estimate "
        f"in {n_above} of {delta_df.height} comparable case studies. The table does not test "
        "whether these differences are statistically distinguishable."
    )
)

# %% [markdown]
# <a id="6-multi-label-horizon-view"></a>
#
# ## 6. 比较多个标签的预测期限
#
# 只有至少注册了两个完整回归标签的案例才会进入期限比较图。若仅有一个数据点，则剔除该序列，不人为补点。


# %%
def regression_labels(cs: str) -> list[str]:
    df = load_metrics_from_registry(cs, families=[FAMILY])
    if df.is_empty():
        return []
    return [
        lbl
        for lbl in df["label"].unique().to_list()
        if lbl is not None and (lbl.startswith("fwd_ret_") or lbl == "ret_to_expiry")
    ]


# %% [markdown]
# 只有覆盖完整的已注册标签才纳入预测期限统计和图表。“完整”按案例自身的验证折网格判定，而非按单次运行声明的范围判定。`us_equities_panel/12_dl_weekly` 设置了 `MAX_FOLDS = 4`，在以周五为基准进行周频重采样的面板上，只对该案例十六个建模折中的四个评分。因此，它的 `fwd_ret_5d` 点是仅覆盖四分之一网格的周频 IC。如果画在这张图上，该点就会与日频 `fwd_ret_1d` 点在同一条“平均每日 IC”轴上相连，看起来像是同一个量随预测期限而变化。若无法推导某个单元的网格，就保留该单元，因为“未经测量”和“经测量确认覆盖不足”是两种情况。下方的单元格会打印保留的单元中有多少属于前一种情况。
#
# 有两种原因会导致网格无法推导，打印的计数没有区分两者。在作者的工作树中，涉及的是两个日内案例，它们的折边界带有日内时刻，`fold_boundary_date` 不接受这样的边界。第二个原因影响的是使用发布包的读者：`case_studies/*/labels` 被 Git 忽略，发布包只附带 `run_log/`，因此从下载的发布包运行本章时，任何案例的网格都无法推导。此时，每个保留的单元都会显示“无法推导”，筛选不会剔除任何单元，连原本要排除的 `us_equities_panel` 周频点也会保留。如果统计显示“17 个中有 17 个”，说明缺少标签数据，不能解读为已检查十七个网格并逐一确认它们都无法推导。

# %%
dl_horizon_all = collect_multi_label_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
    labels=regression_labels,
)
# 这里的 `!= False` 并非 `== False` 的补集。网格不可推导时该列为 null，两种比较在 null 上都会得到 null，而 `filter` 会删除 null 行。若用取反写法，除一个仅覆盖部分网格的单元之外，还会悄然删去五个日内单元，使统计数从 18 降至 12。
if dl_horizon_all.is_empty():
    partial_grid = dl_horizon_all
    dl_horizon = dl_horizon_all
else:
    partial_grid = dl_horizon_all.filter(pl.col("covers_fold_grid") == False)  # noqa: E712
    dl_horizon = dl_horizon_all.filter(
        pl.col("covers_fold_grid").is_null() | pl.col("covers_fold_grid")
    )
unmeasured = 0 if dl_horizon.is_empty() else dl_horizon["covers_fold_grid"].null_count()
# 显示文字：深度学习的多标签期限覆盖：`{(dl_horizon['case_study'].n_unique() if not dl_horizon.is_empty() else 0)}` 个案例中共有 `{dl_horizon.height}` 个（案例，标签）单元。
print(
    f"DL multi-label horizon coverage: {dl_horizon.height} (CS, label) cells "
    f"across {dl_horizon['case_study'].n_unique() if not dl_horizon.is_empty() else 0} case studies."
)
# 下方排除项只报告网格可推导的单元。应同时说明有多少根本没有测量过，避免把“无排除项”误解为“所有单元都已检查并通过”。
# 显示文字：保留的 `{dl_horizon.height}` 个单元中，有 `{unmeasured}` 个无法推导验证折网格。
print(f"Fold grid not derivable for {unmeasured} of {dl_horizon.height} retained cells.")
if partial_grid.is_empty():
    # 显示文字：因仅覆盖部分验证折而剔除的单元：无
    print("Excluded for scoring part of the fold grid: none")
else:
    for row in partial_grid.iter_rows(named=True):
        # 显示文字：剔除 `{row['short_name']}`/`{row['label']}`：`{row['n_folds_canonical']}` 个建模折中仅有 `{row['n_folds_scored']}` 个已评分
        print(
            f"Excluded {row['short_name']}/{row['label']}: "
            f"{row['n_folds_scored']} of {row['n_folds_canonical']} modelling folds scored"
        )

multi_horizon_cs = (
    dl_horizon.group_by("short_name", maintain_order=True)
    .len()
    .filter(pl.col("len") >= 2)["short_name"]
    .to_list()
)
if multi_horizon_cs:
    fig, horizon_ax = plot_multi_label_horizon(
        dl_horizon,
        title="Highest-IC DL configuration across regression horizons",
    )
    # 显示文字：平均每日 IC（HAC 95% 置信带）
    horizon_ax.set_ylabel("Average daily IC (HAC 95 % CI band)")
    # 显示文字：每个案例一条线，纵轴为按日汇总的 IC，横轴为以交易日计的预测期限，对数刻度。各线以阴影显示 HAC 95% 置信带，并采用独立的颜色、标记与线型。仅显示至少映射到两个期限的案例。水平虚线标出零值。
    show_with_alt(
        fig,
        "A line per case study of daily-pooled IC against forecast horizon in trading days, on a "
        "logarithmic horizontal axis, each line shaded with its HAC 95 percent band and drawn in "
        "its own colour, marker and dash pattern. Only case studies with at least two mapped "
        "horizons appear. A dashed horizontal line marks zero.",
    )
else:
    # 显示文字：没有案例拥有 ≥2 个深度学习标签，本次注册表快照不足以进行期限比较。
    print(
        "No case study has ≥2 DL labels - horizon comparison is degenerate at the registry "
        "snapshot used here."
    )

# %%
# 显示文字：**期限覆盖统计。** `{len(multi_horizon_cs)}` 个案例至少有两个深度学习预测期限被统计保留（`{', '.join(multi_horizon_cs) or 'none'}`）。保留表示该标签覆盖案例的建模折网格，或者无法从现有信息推导其网格；上方打印的计数说明，并非全部都已验证完整。当剩余面板均只有一个训练标签时，不能据此得出跨面板的期限结论。
display(
    Markdown(
        f"**Computed horizon coverage.** {len(multi_horizon_cs)} case studies carry at least "
        f"two DL horizons the census retained ({', '.join(multi_horizon_cs) or 'none'}). "
        "Retained means the label covered the case study's modelling fold grid, or the grid "
        "could not be derived for it - not that every one was checked and found complete, "
        "which the count printed above says it was not. Cross-panel horizon claims remain out "
        "of scope when the remaining panels have only one trained label."
    )
)

# %% [markdown]
# <a id="7-architectural-patterns"></a>
#
# ## 7. 架构类别的规律
#
# 五种架构归为四类：循环（LSTM）、MLP 风格（NLinear、TSMixer）、卷积（TCN）、注意力（PatchTST）。对每个类别，在至少有一个该类配置完成训练的案例上，读取该类达到的最高 IC。


# %%
def architecture_class_rows(cs: str) -> list[dict]:
    # 中文说明
    # 对训练过的每种架构类别，返回覆盖完整且 IC 最高的行。
    """Return highest-IC complete row for each trained architecture class."""
    df = dl_grid.filter(pl.col("case_study") == cs)
    if df.is_empty():
        return []
    df = (
        df.with_columns(
            architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8),
        )
        .with_columns(
            arch_class=pl.col("architecture").replace_strict(ARCH_CLASS, default=None),
        )
        .filter(pl.col("ic_mean_daily").is_not_null() & pl.col("arch_class").is_not_null())
    )
    if df.is_empty():
        return []
    by_class = (
        df.sort("ic_mean_daily", descending=True)
        .group_by("arch_class", maintain_order=True)
        .first()
        .select("arch_class", "ic_mean_daily", "ic_ci_lo", "ic_ci_hi", "ic_t_hac", "config_name")
    )
    return [{"short_name": SHORT_NAMES[cs], **r} for r in by_class.iter_rows(named=True)]


# %% [markdown]
# 缺失的架构类别仍保留空缺，不作插补。

# %%
class_rows = [row for cs in CASE_STUDY_IDS for row in architecture_class_rows(cs)]
class_df = pl.DataFrame(class_rows)
# 显示文字：各（案例 × 架构类别）的最高 IC：
print("Highest IC per (case study × architecture class):")
class_df.sort(["short_name", "arch_class"]).select(
    "short_name",
    "arch_class",
    "config_name",
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
)

# %%
arch_classes = ["recurrent", "MLP-style", "convolutional", "attention"]
class_colors = {
    "recurrent": COLORS["blue"],
    "MLP-style": COLORS["amber"],
    "convolutional": COLORS["copper"],
    "attention": COLORS["positive"],
}

cs_order_class = sorted(class_df["short_name"].unique().to_list())
x = np.arange(len(cs_order_class))
width = 0.20


def add_architecture_bars(ax: plt.Axes) -> None:
    for i, cls in enumerate(arch_classes):
        sub = class_df.filter(pl.col("arch_class") == cls)
        ic, err_lo, err_hi = [], [], []
        for cs in cs_order_class:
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
            x + (i - 1.5) * width,
            np.array(ic, dtype=float),
            width=width,
            yerr=np.vstack([err_lo, err_hi]),
            capsize=2,
            color=class_colors[cls],
            label=cls,
        )


# %% [markdown]
# HAC 区间针对每个选定配置自己的每日 IC 序列，不能充当架构类别之间差异的不确定性估计。

# %%
fig, ax = plt.subplots(figsize=(11, 5))
add_architecture_bars(ax)
ax.set_xticks(x)
ax.set_xticklabels(cs_order_class, rotation=35, ha="right")
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
# 显示文字：平均每日 IC（HAC 95% 置信区间）
ax.set_ylabel("Average daily IC (HAC 95 % CI)")
# 显示文字：各案例中每类架构的最高 IC
ax.set_title("Highest IC per architectural class per case study")
ax.legend(frameon=False, fontsize=9, loc="best", ncol=4)
# 显示文字：每个案例占一个柱形组，每类架构（循环、MLP 风格、卷积、注意力）对应一根柱，表示该类在对应案例上达到的最高每日 IC。各柱带有非对称 HAC 95% 误差棒，水平虚线标出零值，图例说明各颜色对应的类别。
show_with_alt(
    fig,
    "A grouped bar chart with one group per case study and one bar per architectural class - "
    "recurrent, MLP-style, convolutional and attention - each bar the highest daily IC that class "
    "reached on that case study, carrying an asymmetric HAC 95 percent error bar. A dashed "
    "horizontal line marks zero and the legend gives the class colours.",
)

# %%
class_top_per_cs = (
    class_df.sort("ic_mean_daily", descending=True)
    .group_by("short_name", maintain_order=True)
    .first()
    .group_by("arch_class", maintain_order=True)
    .agg(n_cs_with_highest_ic=pl.col("short_name").len())
    .sort(["n_cs_with_highest_ic", "arch_class"], descending=[True, False])
)
# 显示文字：在各案例中取得最高 IC 的架构类别（次数）：
print("Architectural class achieving the highest IC per case study (count):")
class_top_per_cs

# %%
class_count_text = ", ".join(
    f"{row['arch_class']}: {row['n_cs_with_highest_ic']}"
    for row in class_top_per_cs.iter_rows(named=True)
)
# 显示文字：**架构类别领先次数。** `{class_count_text}`。这是点估计领先的次数，不能据此估算某类架构跨案例普遍占优的程度。
display(
    Markdown(
        f"**Computed architecture-class counts.** {class_count_text}. These are "
        "point-estimate counts, not cross-case superiority estimates."
    )
)

# %% [markdown]
# <a id="cross-cs-key-takeaways"></a>
#
# ## 跨案例的要点回顾
#
# 下列综合结论是利用选定的预测哈希及其完整验证折面板计算出的。

# %%
largest_dl_delta = delta_df.row(0, named=True)
# 显示文字：**要点回顾**
#
# - `{dl_rank1.height}` 个案例具有覆盖完整的主标签深度学习候选，其中 `{len(dl_clear_names)}` 个的 HAC 区间排除零。
# - 与最强表格模型族的 `{delta_df.height}` 项比较中，深度学习在 `{n_above}` 项获得较高的完整覆盖点估计。
# - “深度学习减表格模型”的最大点估计出现在 `{largest_dl_delta['short_name']}`，为 `{largest_dl_delta['delta']:+.4f}`。由于没有已注册的每日配对差估计器，本项比较仍属描述性。
#
# **下一步**：第 14 章在满足维度要求的面板上加入潜在因子模型；第 15 章在预测流程上进一步研究因果效应。
display(
    Markdown(
        "**Key takeaways**\n\n"
        f"- {dl_rank1.height} case studies have a complete primary-label DL candidate; "
        f"{len(dl_clear_names)} have HAC intervals that exclude zero.\n"
        f"- DL has the higher full-coverage point estimate in {n_above} of "
        f"{delta_df.height} comparisons with the strongest tabular family.\n"
        f"- The largest DL-minus-tabular point estimate is {largest_dl_delta['short_name']} "
        f"at {largest_dl_delta['delta']:+.4f}; the comparison remains descriptive without a "
        "registered daily paired-difference estimator.\n\n"
        "**Next**: Ch14 adds latent-factor models on panels that satisfy the dimensionality "
        "gate; Ch15 layers causal effects on top of the predictive stack."
    )
)
