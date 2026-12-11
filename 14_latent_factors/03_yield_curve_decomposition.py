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
# <a id="yield-curve-decomposition-level-slope-and-curvature"></a>
#
# # 收益率曲线分解：水平、斜率与曲率
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子**
#
# 本笔记本演示 PCA 最著名的应用之一：将美国国债收益率曲线分解为三个主要因子。
#
# **学习目标：**
# - 对美国国债收益率变动应用 PCA，并解释所得因子
# - 理解 PCA 为何特别适用于收益率曲线（宏观驱动因素的维度较低）
# - 绘制因子载荷和时间序列，并通过图形评估重构质量
# - 将分解结果用于实际的因子对冲
#
# <a id="where-this-fits-in-the-framework"></a>
#
# ## 在框架中的位置
#
# 收益率曲线 PCA 是典型的**阶段 1** 分解（图 14.9）：将各期限收益率的横截面压缩为三个正交因子。
# 本笔记本对收益率曲线的分析基本止于阶段 1：这些因子是可解释的风险维度，用于对冲和风险分解，不用于预测收益。只有将因子用于预测时，才会用到两步框架中的阶段 2 + 阶段 3。该流程在股票面板上的应用见 [`04_ipca`](04_ipca.ipynb)。
# 本笔记本仅使用全样本进行描述性分解和局部敏感度分析。分析不涉及预测目标、模型选择或回测，也不对策略表现作出断言，因此不适用训练集/验证集/测试集划分。
#
# **核心概念（Litterman & Scheinkman，1991）：** 收益率曲线面板的前三个主成分各有可辨认的形态，可以从下方载荷图中逐一核实。
#
# - PC1（水平）：整条曲线向同一方向移动，因此各期限的载荷同号
# - PC2（斜率）：曲线变陡或变平，因此载荷从短端到长端会变号
# - PC3（曲率）：曲线发生蝶式扭转，因此中段载荷与两端载荷异号
#
# 各成分的方差解释比例会随载荷一并输出，并附上自助法区间，因为这些比例是本样本的特征，并非收益率曲线的固有属性。
#
# **先修要求**：先完成 [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)，并备好 FRED 宏观数据。
#
# **数据来源**：FRED 宏观数据 Parquet 文件（标准数据，无需调用 API）。这里使用 8 个固定期限的美国国债收益率序列（1Y、2Y、3Y、5Y、7Y、10Y、20Y、30Y）。期限分布足够密集，可以清楚地呈现经典的水平 / 斜率 / 曲率模式。
#
# **书中对应章节**：第 14 章第 14.4 节（解读收益率曲线）

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 环境设置与模块导入

# %%
# 中文说明
# 收益率曲线分解：用 PCA 提取水平、斜率与曲率。
"""Yield Curve Decomposition: Level, Slope, and Curvature via PCA."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data import load_macro
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    label_line_ends,
    ml4t_palette,
    show_with_alt,
    zero_line,
)

# %%

# 以年为单位的期限，用来确定所有收益率曲线图上的 x 轴位置
MATURITIES_YEARS = [1, 2, 3, 5, 7, 10, 20, 30]
MATURITY_LABELS = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

# %% [markdown]
# <a id="2-data-loading-treasury-yields-from-fred-parquet"></a>
#
# ## 2. 加载数据：从 FRED Parquet 文件读取美国国债收益率
#
# 我们从标准 FRED 宏观数据 Parquet 文件中读取八个固定期限的美国国债收益率序列（DGS1 至 DGS30）。这是 FRED 固定期限序列能提供的最密集的期限网格，八个期限点覆盖了收益率曲线的短端（1Y）至长端（30Y）。

# %% tags=["parameters"]
# 生产环境默认设置（CI 测试时由 Papermill 覆盖）
START_DATE = "2000-01-01"
END_DATE = "2024-12-01"

# %%
# 来自 FRED 的美国国债固定期限收益率序列
YIELD_SERIES = {
    "dgs1": "1Y",
    "dgs2": "2Y",
    "dgs3": "3Y",
    "dgs5": "5Y",
    "dgs7": "7Y",
    "dgs10": "10Y",
    "dgs20": "20Y",
    "dgs30": "30Y",
}

yield_cols = list(YIELD_SERIES.keys())

# %%
fred_data = load_macro(start_date=START_DATE, end_date=END_DATE)

yields = (
    fred_data.select(["timestamp"] + yield_cols)
    .sort("timestamp")
    .rename({c: YIELD_SERIES[c] for c in yield_cols})
    .drop_nulls()
)

yield_names = list(YIELD_SERIES.values())
timestamps = yields["timestamp"].to_numpy()

# %%
# 显示文字：已加载 `{len(yields):,}` 条按日历日记录的观测，日期从 `{timestamps[0]}` 至 `{timestamps[-1]}`，涵盖 `{len(yield_names)}` 个期限。
print(
    f"Loaded {len(yields):,} calendar observations from {timestamps[0]} "
    f"through {timestamps[-1]} across {len(yield_names)} maturities."
)

# %% [markdown]
# <a id="3-yield-curve-visualization"></a>
#
# ## 3. 收益率曲线可视化
#
# 选取不同日期的收益率曲线，可以看到样本期内期限结构如何从互联网泡沫破裂后的时期演变至如今利率较高的市场状态。

# %%
observed_curve_levels = (
    yields.with_columns(
        pl.any_horizontal(pl.col(yield_names).diff() != 0).alias("observed_curve_update")
    )
    .filter(pl.col("observed_curve_update"))
    .drop("observed_curve_update")
)
n_observed_levels = len(observed_curve_levels)
sample_indices = [
    0,
    n_observed_levels // 4,
    n_observed_levels // 2,
    3 * n_observed_levels // 4,
    n_observed_levels - 1,
]

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)

curve_colors = ml4t_palette(4, categorical=True) + [COLORS["neutral"]]
for idx, color in zip(sample_indices, curve_colors, strict=False):
    row = observed_curve_levels.row(idx, named=True)
    curve = [row[c] for c in yield_names]
    label = str(row["timestamp"])
    ax.plot(
        MATURITIES_YEARS,
        curve,
        marker="o",
        color=color,
        label=label,
        linewidth=2,
        markersize=7,
    )

# 显示文字：期限（年）
ax.set_xlabel("Maturity (years)")
# 显示文字：收益率（%）
ax.set_ylabel("Yield (%)")
ax.set_xticks([1, 5, 10, 20, 30])
ax.set_xticklabels(["1Y", "5Y", "10Y", "20Y", "30Y"])
label_line_ends(ax, expand_right=0.16)
# 显示文字：五个选定日期的各期限美国国债收益率
# 显示文字：2000-2024 年间观测到的五条美国国债收益率曲线，每条涵盖八个期限
add_message_title(
    ax,
    "Treasury yield by maturity, on five selected dates",
    subtitle="Five observed Treasury curves across eight maturities, 2000-2024",
)
# 显示文字：折线图以期限（年）为横轴、美国国债收益率（%）为纵轴。每条线代表一个选定日期，日期标在该线右端。各条曲线的水平和形状各异，有些随期限延长而上升，有些则下降。
show_with_alt(
    fig,
    "A line chart of Treasury yield in percent against maturity in years, one line per selected "
    "date, each labelled at its right end with that date. The lines differ in level and in shape, "
    "some rising with maturity and some falling.",
)

# %% [markdown]
# <a id="4-yield-changes-for-pca"></a>
#
# ## 4. 用于 PCA 的收益率变动
#
# PCA 通常用于分析收益率的*变动*而非水平，因为变动序列更为平稳，也能反映我们希望建模的动态特征。

# %%
calendar_changes = yields.with_columns(pl.col(c).diff() for c in yield_names).drop_nulls()

# 宏观面板按日历日记录，并用前值填充 FRED 观测。因此，周末和节假日各行的八个变动值都恰好为零，并不代表新的收益率曲线观测。只保留实际观测；其中某个期限的收益率不变仍属有效观测。
stale_calendar_row = pl.all_horizontal(pl.col(yield_names) == 0)
yield_changes = calendar_changes.filter(~stale_calendar_row)
n_stale_rows = len(calendar_changes) - len(yield_changes)

change_timestamps = yield_changes["timestamp"].to_numpy()

# %%
# 显示文字：保留了 `{len(yield_changes):,}` 条实际观测到的曲线变动，已剔除 `{n_stale_rows:,}` 行因前值填充而变动全为零的日历日记录。
print(
    f"Retained {len(yield_changes):,} observed curve changes after removing "
    f"{n_stale_rows:,} forward-filled zero-change calendar rows."
)

# %% [markdown]
# 我们在 PCA 之前对收益率变动进行标准化（即基于相关矩阵的 PCA）。这样，无论波动率高低，各期限对分析的影响相同。当期限之间的方差差异具有经济意义时，有些从业者会直接对协方差矩阵应用 PCA，例如让波动较大的短端主导第一主成分。经过标准化，各期限对因子结构的贡献相同。

# %%
scaler = StandardScaler()
changes_np = yield_changes.select(yield_names).to_numpy()
changes_scaled = scaler.fit_transform(changes_np)

# %% [markdown]
# <a id="5-pca-on-yield-changes"></a>
#
# ## 5. 对收益率变动应用 PCA
#
# PCA 将收益率变动分解为正交因子：
#
# $$z(\Delta y_i) = \beta_{i,1} f_1 + \beta_{i,2} f_2 + \beta_{i,3} f_3 + \epsilon_i$$
#
# 其中，$z(\Delta y_i)$ 是标准化后的收益率变动，$f_k$ 是主成分得分，$\beta_{i,k}$ 是相应的相关矩阵 PCA 载荷。第 10 节先将拟合的变动换算回基点，再应用关键利率 DV01。
# 有了八个期限，我们预期前三个主成分能够重现 Litterman–Scheinkman（1991）经典的水平 / 斜率 / 曲率模式。

# %%
# svd_solver='full' is default for small matrices; explicit for clarity
pca = PCA(svd_solver="full")
pca.fit(changes_scaled)

var_explained = pca.explained_variance_ratio_
cumvar_explained = np.cumsum(var_explained)

n_meaningful = 3

# %% [markdown]
# 特征向量的符号可以任意选取，$v$ 和 $-v$ 描述的是同一个方向。因此，下面统一规定符号，使各成分的名称与其含义一致：水平因子的载荷全为正，代表曲线平行上移；斜率因子的载荷长端为正、短端为负，正得分代表曲线变陡；曲率因子的中段载荷为正，正得分代表曲线中段相对于两翼抬升。如果不作这一约定，一半的运行会把变平称为变陡。

# %%
loadings = pca.components_[:n_meaningful].copy()  # NumPy 数组（n_meaningful x n_rates）
loading_names = ["PC1 (Level)", "PC2 (Slope)", "PC3 (Curvature)"]
scores_np = pca.transform(changes_scaled)

signs = np.ones(n_meaningful)
if loadings[0].mean() < 0:
    signs[0] = -1.0
if loadings[1, -1] - loadings[1, 0] < 0:
    signs[1] = -1.0
belly = np.array([1, 2, 3, 4, 5])
wings = np.array([0, 6, 7])
if loadings[2, belly].mean() - loadings[2, wings].mean() < 0:
    signs[2] = -1.0
loadings = loadings * signs[:, None]
scores_np[:, :n_meaningful] = scores_np[:, :n_meaningful] * signs

# 存储关键统计量
pc1_variance = var_explained[0] * 100
pc2_variance = var_explained[1] * 100
pc3_variance = var_explained[2] * 100
top3_cumvar = cumvar_explained[2] * 100

# %%
# 显示文字：方差解释比例：水平 `{pc1_variance:.2f}`%，斜率 `{pc2_variance:.2f}`%，曲率 `{pc3_variance:.2f}`%，累计 `{top3_cumvar:.2f}`%。
print(
    f"Variance shares: Level {pc1_variance:.2f}%, Slope {pc2_variance:.2f}%, "
    f"Curvature {pc3_variance:.2f}%; cumulative {top3_cumvar:.2f}%."
)

# %% [markdown]
# **解读**：PC1 解释了大部分方差，PC2 捕捉与 PC1 正交的变陡或变平维度，PC3 捕捉中段相对于两端的曲率扭转。三个成分合计解释了日变动中几乎全部的方差，印证了 Litterman–Scheinkman 的经典发现：收益率曲线的有效维度为三。下文根据载荷确定各因子的经济含义。

# %% [markdown]
# <a id="moving-block-stability-check"></a>
#
# ### 用移动区块自助法检查稳定性
#
# 仅做一次全样本 PCA 无法判断各成分的经济含义是否稳定。我们以连续 21 个观测为一个区块进行重采样，在每个自助样本内重新拟合标准化器和 PCA，再通过调整顺序和符号，将所有成分与全样本的基对齐。所得区间既保留了收益率变动的短期依赖性，又量化了载荷曲线的抽样变异。

# %%
N_BOOTSTRAP = 500
BLOCK_LENGTH = 21
RANDOM_SEED = 42

# %% [markdown]
# 循环索引采样器将随机抽取的连续区块依次拼接，直至达到原样本长度。索引在末尾绕回开头，使样本端点与其他位置得到相同处理。


# %%
def moving_block_indices(
    n_observations: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    # 中文说明
    # 用循环移动区块自助法抽取指定长度的索引序列。
    """Draw a circular moving-block bootstrap index of the requested length."""
    n_blocks = int(np.ceil(n_observations / block_length))
    starts = rng.integers(0, n_observations, size=n_blocks)
    offsets = np.arange(block_length)
    return ((starts[:, None] + offsets) % n_observations).ravel()[:n_observations]


# %% [markdown]
# 自助样本中的主成分可能改变符号或顺序，但经济含义仍然相同。在计算区间之前，先用匈牙利算法进行一对一匹配，将整组标准正交基与参考基对齐。


# %%
def align_to_reference(
    candidate: np.ndarray,
    candidate_variance: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 调整各成分的顺序和符号，使其与参考标准正交基匹配。
    """Match component order and signs to a reference orthonormal basis."""
    similarity = candidate @ reference.T
    candidate_idx, reference_idx = linear_sum_assignment(-np.abs(similarity))
    aligned = np.empty_like(candidate)
    aligned_variance = np.empty_like(candidate_variance)
    aligned_cosine = np.empty_like(candidate_variance)
    for source, target in zip(candidate_idx, reference_idx, strict=True):
        direction = 1.0 if similarity[source, target] >= 0 else -1.0
        aligned[target] = direction * candidate[source]
        aligned_variance[target] = candidate_variance[source]
        aligned_cosine[target] = abs(similarity[source, target])
    return aligned, aligned_variance, aligned_cosine


# %%
rng = np.random.default_rng(RANDOM_SEED)
reference_components = pca.components_.copy()
reference_components[:n_meaningful] = loadings
bootstrap_loadings = np.empty((N_BOOTSTRAP, n_meaningful, len(yield_names)))
bootstrap_variance = np.empty((N_BOOTSTRAP, n_meaningful))
bootstrap_cosine = np.empty((N_BOOTSTRAP, n_meaningful))

for bootstrap_id in range(N_BOOTSTRAP):
    sample_idx = moving_block_indices(len(changes_np), BLOCK_LENGTH, rng)
    sample_scaled = StandardScaler().fit_transform(changes_np[sample_idx])
    sample_pca = PCA(svd_solver="full").fit(sample_scaled)
    aligned, aligned_variance, aligned_cosine = align_to_reference(
        sample_pca.components_, sample_pca.explained_variance_ratio_, reference_components
    )
    bootstrap_loadings[bootstrap_id] = aligned[:n_meaningful]
    bootstrap_variance[bootstrap_id] = aligned_variance[:n_meaningful]
    bootstrap_cosine[bootstrap_id] = aligned_cosine[:n_meaningful]

# %%
loading_ci_low, loading_ci_high = np.percentile(bootstrap_loadings, [2.5, 97.5], axis=0)
variance_ci_low, variance_ci_high = np.percentile(bootstrap_variance * 100, [2.5, 97.5], axis=0)
median_cosine = np.median(bootstrap_cosine, axis=0)

# 显示文字：对齐后载荷向量与参考向量夹角余弦的中位数：
print(
    "Median aligned loading cosine: "
    + ", ".join(
        f"{name.split()[0]} {cosine:.3f}"
        for name, cosine in zip(loading_names, median_cosine, strict=True)
    )
)

# %% [markdown]
# <a id="6-factor-loadings-figure-144"></a>
#
# ## 6. 因子载荷（图 14.4）
#
# 载荷反映各因子在不同期限上的作用。从 1Y 到 30Y 的期限点足够密集，前三个主成分呈现出经典的水平 / 斜率 / 曲率模式。

# %%
loading_messages = [
    "PC1 loading across maturities: the level factor",
    "PC2 loading across maturities: the slope factor",
    "PC3 loading across maturities: the curvature factor",
]
component_colors = ml4t_palette(3, categorical=True)
loading_limit = 1.08 * np.max(np.abs([loading_ci_low, loading_ci_high]))

# %%
fig, axes = plt.subplots(
    3,
    1,
    figsize=FIGSIZE["grid_3x2"],
    sharex=True,
    sharey=True,
    constrained_layout=True,
)

for i, (ax, message, color) in enumerate(
    zip(axes, loading_messages, component_colors, strict=False)
):
    loading = loadings[i]

    zero_line(ax)
    # 显示文字：95% 区块自助法区间
    ax.fill_between(
        MATURITIES_YEARS,
        loading_ci_low[i],
        loading_ci_high[i],
        color=color,
        alpha=0.2,
        label="95% block-bootstrap interval",
    )
    ax.plot(MATURITIES_YEARS, loading, color=color, marker="o", linewidth=2.5, markersize=6)

    ax.set_ylabel("Loading")
    ax.set_ylim(-loading_limit, loading_limit)
    ax.set_xticks([1, 5, 10, 20, 30])
    ax.set_xticklabels(["1Y", "5Y", "10Y", "20Y", "30Y"])
    # 显示文字：点估计及其区块自助法区间
    add_message_title(
        ax,
        message,
        subtitle="Point estimate with its block-bootstrap interval",
    )
# 显示文字：期限（年）
axes[-1].set_xlabel("Maturity (years)")
# 显示文字：三幅子图上下排列，共用以年为单位的期限轴和相同的载荷刻度。每幅图用带标记的折线表示一个主成分在各期限的载荷，线周围的阴影表示区块自助法区间，虚线表示零值。
show_with_alt(
    fig,
    "Three stacked panels sharing a maturity axis in years and a common loading scale. "
    "Each plots one component's loading at each maturity as a marked line, with a "
    "shaded block-bootstrap interval around it and a dashed line at zero.",
)
for i in range(3):
    # 显示文字：PC`{i + 1}`：解释 `{var_explained[i] * 100:.1f}`% 的方差 [95% 置信区间 `{variance_ci_low[i]:.1f}`-`{variance_ci_high[i]:.1f}`%]
    print(
        f"PC{i + 1}: {var_explained[i] * 100:.1f}% of variance "
        f"[95% CI {variance_ci_low[i]:.1f}-{variance_ci_high[i]:.1f}%]"
    )

# %% [markdown]
# **PC1（水平）**：所有期限的载荷均为正且大小近似，代表整条曲线近乎平行地移动。这是收益率变动的主要形式，由通胀预期和整体利率水平的变化驱动。
#
# **PC2（斜率）**：载荷从短期到长期单调递增（短端为负，长端为正）。PC2 得分为正对应曲线*变陡*（长期利率的升幅大于短期利率）。斜率变化反映经济周期的动态：曲线通常在货币政策紧缩周期中变平，在宽松期间变陡。
#
# **PC3（曲率）**：曲线中段与两端的载荷异号，呈现“蝶式”扭转，即中期收益率的变动不同于短端和长端。该因子反映了期限溢价定价中的细微差异以及凸性效应。

# %% [markdown]
# <a id="7-scree-plot"></a>
#
# ## 7. 碎石图

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)

n_components = len(var_explained)

# 各成分分别解释的方差
ax1 = axes[0]
ax1.bar(range(1, n_components + 1), var_explained * 100, color=COLORS["blue"])
# 显示文字：主成分
ax1.set_xlabel("Principal Component")
# 显示文字：方差解释比例（%）
ax1.set_ylabel("Variance Explained (%)")
ax1.set_xticks(range(1, n_components + 1))
# 显示文字：各主成分的方差解释比例
# 显示文字：相关矩阵 PCA 中各成分的方差占比
add_message_title(
    ax1,
    "Variance explained per principal component",
    subtitle="Individual correlation-PCA shares",
)

# 累计解释方差
ax2 = axes[1]
ax2.plot(
    range(1, n_components + 1),
    cumvar_explained * 100,
    color=COLORS["blue"],
    marker="o",
    linewidth=2,
    markersize=8,
)
ax2.axhline(y=95, color=COLORS["amber"], linestyle="--", alpha=0.7, label="95% threshold")
ax2.axhline(y=99, color=COLORS["copper"], linestyle="--", alpha=0.7, label="99% threshold")
# 显示文字：主成分个数
ax2.set_xlabel("Number of Components")
# 显示文字：累计方差解释比例（%）
ax2.set_ylabel("Cumulative Variance Explained (%)")
ax2.set_xticks(range(1, n_components + 1))
ax2.set_ylim(0, 105)
ax2.legend()
# 显示文字：不同主成分个数对应的累计方差解释比例
# 显示文字：虚线标示 95% 和 99% 参考水平
add_message_title(
    ax2,
    "Cumulative variance explained by component count",
    subtitle="With dashed references at the 95% and 99% levels",
)

# 显示文字：两幅子图上下排列。上图是柱状图，横轴为主成分序号，纵轴为各主成分解释的方差占比（以百分比表示）。下图的横轴为保留的主成分个数，纵轴为累计方差解释率，并在百分比刻度 95 和 99 处各画了一条水平参考虚线。
show_with_alt(
    fig,
    "Two stacked panels. The upper is a bar chart of the share of variance each principal "
    "component explains, in percent, against component number. The lower plots the cumulative "
    "share against the number of components retained, with dashed horizontal references at the 95 "
    "and 99 percent levels.",
)

# %% [markdown]
# 第一主成分占主导地位，前三个主成分解释了几乎全部方差，PC3 之后的成分带来的额外解释力可以忽略。收益率曲线的有效维度为三，恰好对应 Litterman & Scheinkman（1991）在美国国债市场记录的水平 / 斜率 / 曲率结构。

# %% [markdown]
# <a id="8-factor-shock-time-series"></a>
#
# ## 8. 因子冲击时间序列
#
# PCA 拟合的是收益率*变动*，因此得分表示每日冲击，而非收益率水平。将各成分的得分除以其拟合标准差，就能在可比的尺度上衡量三个成分。用 63 个观测的滚动均值可以看出近期曲线变动中持续的方向，但这些变动并不表示曲线本身的水平或是否倒挂。

# %%
factor_names = ["Level", "Slope", "Curvature"]
scores_for_plot = scores_np[:, :n_meaningful]
factor_zscores = scores_for_plot / np.sqrt(pca.explained_variance_[:n_meaningful])
ROLLING_WINDOW = 63
rolling_factor_shocks = np.column_stack(
    [
        np.convolve(
            factor_zscores[:, component],
            np.ones(ROLLING_WINDOW) / ROLLING_WINDOW,
            mode="valid",
        )
        for component in range(n_meaningful)
    ]
)
rolling_timestamps = change_timestamps[ROLLING_WINDOW - 1 :]

# %%
fig, axes = plt.subplots(
    n_meaningful,
    1,
    figsize=FIGSIZE["grid_3x2"],
    sharex=True,
    sharey=True,
    constrained_layout=True,
)
shock_messages = [
    "Level factor score over time",
    "Slope factor score over time",
    "Curvature factor score over time",
]
shock_limit = 1.05 * np.max(np.abs(rolling_factor_shocks))

for i, (ax, name, message, color) in enumerate(
    zip(axes, factor_names, shock_messages, component_colors, strict=False)
):
    ax.plot(rolling_timestamps, rolling_factor_shocks[:, i], color=color, linewidth=1.1)
    zero_line(ax)
    ax.set_ylabel(name, fontsize=12)
    ax.set_ylim(-shock_limit, shock_limit)
    ax.tick_params(axis="both", labelsize=11)
    # 显示文字：标准化冲击的 63 个观测滚动均值
    add_message_title(ax, message, subtitle="63-observation mean standardized shock")

# 显示文字：日期
axes[-1].set_xlabel("Date", fontsize=12)
# 显示文字：三幅子图上下排列，共用日期轴。每幅图对应一个主成分，绘出其标准化因子得分随时间的变化，并以零值虚线为参照。
show_with_alt(
    fig,
    "Three stacked panels sharing a date axis, one per component, each plotting that component's "
    "standardized factor score over time against a dashed line at zero.",
)

# %% [markdown]
# 水平因子冲击的滚动均值在快速宽松期间降至较大的负值，在紧缩期间转正。斜率和曲率序列分别提取出近期曲线变陡或变平的方向，以及蝶式扭转的方向。这些序列描述的是变动，不能据此判断经济衰退或估计当前曲线水平。解释任何一段变动的经济成因，都需要这次 PCA 以外的信息。

# %% [markdown]
# <a id="9-reconstruction-quality"></a>
#
# ## 9. 重构质量
#
# 使用前 $K$ 个主成分重构收益率变动：
#
# $$\Delta \hat{y} = F_K \Lambda_K^T$$
#
# 其中，$F_K$ 是维度为 $(T \times K)$ 的得分矩阵，$\Lambda_K$ 是维度为 $(K \times N)$ 的载荷矩阵。
# 由于三个因子解释了几乎全部方差，各期限的重构变动应当都与实际变动十分接近。

# %%
# 用前 3 个主成分重构收益率变动
n_reconstruct = 3
# 得分和载荷统一使用校正符号后的值
scores_3pc = scores_np[:, :n_reconstruct]
reconstructed_scaled = scores_3pc @ loadings[:n_reconstruct]
reconstructed_np = scaler.inverse_transform(reconstructed_scaled)

# 各期限的重构均方根误差（以基点计）
actual_std_bps = changes_np.std(axis=0) * 100
rmse_bps = np.sqrt(((changes_np - reconstructed_np) ** 2).mean(axis=0)) * 100
rmse_ratio_pct = rmse_bps / actual_std_bps * 100

# %%
# 叠加绘制近期实际变动和重构变动，并汇总所有期限的结果
target = "10Y"
target_idx = yield_names.index(target)
recent_observations = 504
recent_slice = slice(-recent_observations, None)
recent_tick_indices = np.linspace(
    len(change_timestamps) - recent_observations, len(change_timestamps) - 1, 3, dtype=int
)
recent_tick_dates = change_timestamps[recent_tick_indices]
recent_tick_labels = [np.datetime_as_string(date, unit="M") for date in recent_tick_dates]

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], constrained_layout=True)
axes[0].plot(
    change_timestamps[recent_slice],
    changes_np[recent_slice, target_idx] * 100,
    color=COLORS["blue"],
    linewidth=0.9,
    label="Actual",
)
# 显示文字：重构值（`{n_reconstruct}` 个主成分）
axes[0].plot(
    change_timestamps[recent_slice],
    reconstructed_np[recent_slice, target_idx] * 100,
    color=COLORS["amber"],
    linewidth=0.9,
    label=f"Reconstructed ({n_reconstruct} PCs)",
)
# 显示文字：日期
axes[0].set_xlabel("Date")
# 显示文字：观测变动（基点）
axes[0].set_ylabel("Observed change (bps)")
axes[0].set_xticks(recent_tick_dates, recent_tick_labels)
axes[0].legend()
# 显示文字：10Y 收益率变动的观测值与三个主成分的重构值
# 显示文字：样本中最近一段时期
add_message_title(
    axes[0],
    "Observed and three-component reconstructed 10Y changes",
    subtitle="The most recent stretch of the sample",
)

rmse_positions = np.arange(len(yield_names))
axes[1].bar(rmse_positions, rmse_ratio_pct, color=COLORS["blue"])
# 显示文字：期限
axes[1].set_xlabel("Maturity")
# 显示文字：RMSE / 观测变动的标准差（%）
axes[1].set_ylabel("RMSE / observed standard deviation (%)")
axes[1].set_ylim(0, 22)
axes[1].set_xticks(rmse_positions, yield_names)
axes[1].tick_params(axis="x", labelsize=8)
for position, ratio in zip(rmse_positions, rmse_ratio_pct, strict=True):
    axes[1].text(position, ratio + 0.5, f"{ratio:.1f}", ha="center", fontsize=7)
# 显示文字：各期限的重构误差
# 显示文字：RMSE 占相应期限收益率变动实际波动率的百分比
add_message_title(
    axes[1],
    "Reconstruction error by maturity",
    subtitle="RMSE as a percentage of that maturity's observed-change volatility",
)

# 显示文字：图分左右两部分。左图以日期为横轴，绘出样本最近一段时期内 10 年期收益率每日变动的观测值（以基点计），并叠加三个主成分的重构值。右图用柱状图表示重构 RMSE 占观测变动波动率的百分比，每根柱对应一个期限，并标有具体数值。
show_with_alt(
    fig,
    "Two panels. The left plots the observed daily change in the 10-year yield in basis points "
    "against date, over the most recent stretch of the sample, with the three-component "
    "reconstruction drawn over it. The right is a bar chart of reconstruction RMSE as a "
    "percentage of observed-change volatility, one bar per maturity, each labelled with its "
    "value.",
)

# %% [markdown]
# **读图方法**：重点看右图的柱高。每根柱表示某一期限的重构误差相对于该期限实际波动幅度的比例。柱子较低，表示三个因子解释了该期限的大部分变动；柱子较高，则说明它们做不到这一点。归一化后，各期限的柱高才具有可比性；直接比较原始 RMSE，只会得到按波动率排列的期限次序。
#
# 左图按日展示同一结果，值得与右图对照观察：某个期限的总体误差即使较小，个别日期的重构值仍可能严重偏离实际值。剩余部分是三因子基无法表示的变动，仅凭 PCA 无法解释其成因。

# %% [markdown]
# <a id="10-practical-application-generalized-duration"></a>
#
# ## 10. 实际应用：广义久期
#
# 低维结构使高效对冲成为可能。投资组合经理无需逐一管理数十只债券的敞口，而可以中和三项因子敞口，即对水平、斜率和曲率的敏感度：
#
# 1. **水平久期**：对曲线平行移动的敏感度（传统 DV01）
# 2. **斜率久期**：对曲线变陡或变平的敏感度
# 3. **曲率久期**：对蝶式扭转的敏感度
#
# 在这一“广义久期”框架下，可以使用流动性高的工具（国债期货、利率互换）针对收益率曲线的特定变动进行更精确的对冲。有关对冲的完整讨论，见第 14 章第 14.4 节。

# %% [markdown]
# 各载荷均以标准化后的收益率变动为尺度，这一单位不适合直接用于对冲。下面将载荷换算回基点，与按每基点金额表示的各期限关键利率 DV01 相匹配。两者相乘即可得到每单位因子得分对应的敞口。

# %%
factor_moves_bps = loadings * scaler.scale_[None, :] * 100

# 示例投资组合在各期限的关键利率 DV01，单位为每基点 $1,000。
portfolio_krd = np.array([0.10, 0.25, 0.40, 0.80, 1.20, 1.60, 1.20, 0.80])
unhedged_factor_exposure = factor_moves_bps @ portfolio_krd

# 使用 2Y、10Y 和 30Y 关键利率工具，形成三个独立的对冲方向。
hedge_indices = np.array([1, 5, 7])
hedge_positions = np.linalg.solve(factor_moves_bps[:, hedge_indices], -unhedged_factor_exposure)
hedged_krd = portfolio_krd.copy()
hedged_krd[hedge_indices] += hedge_positions
hedged_factor_exposure = factor_moves_bps @ hedged_krd

assert np.max(np.abs(hedged_factor_exposure)) < 1e-10

# %%
positions = np.arange(len(yield_names))
factor_positions = np.arange(n_meaningful)
width = 0.36
panel_specs = [
    (
        positions,
        portfolio_krd,
        hedged_krd,
        yield_names,
        "After hedge",
        "Key-rate maturity",
        "Key-rate DV01 ($1,000 per bp)",
        "Key-rate DV01 by maturity, before and after the hedge",
    ),
    (
        factor_positions,
        unhedged_factor_exposure,
        hedged_factor_exposure,
        factor_names,
        "After hedge",
        "Factor",
        "Factor exposure ($1,000 per score unit)",
        "Factor exposure by component, before and after the hedge",
    ),
]

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)
for ax, spec in zip(axes, panel_specs, strict=True):
    x, before, after, tick_labels, after_label, xlabel, ylabel, title = spec
    # 显示文字：对冲前
    ax.bar(x - width / 2, before, width, label="Before hedge", color=COLORS["blue"])
    ax.bar(x + width / 2, after, width, label=after_label, color=COLORS["amber"])
    zero_line(ax)
    if len(x) > 3:
        shown = np.array([0, 1, 3, 5, 7])
        ax.set_xticks(x[shown], np.asarray(tick_labels)[shown])
    else:
        ax.set_xticks(x, tick_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend()
    add_message_title(ax, title)
# 显示文字：两幅子图上下排列，均以成对的柱子比较对冲前后的头寸。上图以零线为参照，给出各期限的关键利率 DV01，单位为千美元/基点。下图给出对三个因子各自的敞口，单位为千美元/单位因子得分。
show_with_alt(
    fig,
    "Two stacked panels comparing the position before and after the hedge, with paired bars in "
    "each. The upper gives key-rate DV01 in thousands of dollars per basis point at each "
    "maturity, against a line at zero; the lower gives exposure to each of the three factors in "
    "thousands of dollars per unit of factor score.",
)

# %% [markdown]
# **结果**：在这个局部线性示例中，配置三种相互独立的关键利率工具头寸，可将三项拟合因子敞口全部降至数值精度下的零。这是通过代数计算匹配敞口，并未进行回测。实际执行对冲时，必须将目标权重换算为具体的期货或互换头寸，并计入凸性、持有收益、基差风险、流动性和交易成本。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **八个期限，三个主要方向。** 累计方差图可用来检验这一判断，输出的方差解释比例则显示三个成分各占多少。载荷曲线呈现出 Litterman 和 Scheinkman 在 1991 年记录的水平、斜率与曲率结构。移动区块自助法可以衡量每条曲线的形态在多大程度上由该样本确定，又在多大程度上随重采样而变动。
#
# 2. **低维宏观驱动因素**：收益率曲线之所以可以压缩，是因为其底层驱动因素（通胀预期、经济周期、期限溢价）本身就是低维的。这与股票市场形成鲜明对比：股票市场除了少数核心系统性因子，还有数以千计的特质因子同时起作用。
#
# 3. **实际对冲**：关键利率示例展示了如何通过三个独立的对冲方向，中和拟合得到的水平、斜率和曲率敞口。这是局部敏感度计算，不能作为实际对冲成效的证据。
#
# **下一步**：参见 [`04_ipca`](04_ipca.ipynb)，了解如何以可观测特征为条件，将 PCA 扩展为时变因子模型。
