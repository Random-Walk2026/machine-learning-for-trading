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
# <a id="pca-on-sector-etfs-with-bootstrap-loading-stability"></a>
#
# # 行业 ETF 的 PCA 分析与载荷稳定性的自助法评估
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子**
# **章节索引**：PCA 理论见第 14.2 节，特征投资组合见第 14.3 节。
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本对行业 ETF 应用 PCA，提取潜在风险因子，并通过自助重采样量化载荷的稳定性。我们将演示 PCA 如何捕捉市场因子和行业轮动因子，以及如何评估因子载荷在统计上是否可靠。
#
# <a id="where-this-fits-in-the-framework"></a>
#
# ## PCA 在框架中的位置
#
# PCA 是两步潜在因子框架（图 14.9）中**阶段 1** 最简单的实现：它通过奇异值分解（SVD），将 $(T \times N)$ 的收益率面板压缩为 $(T \times K)$ 的因子历史序列。本笔记本重点讨论阶段 1 的输出，包括方差分解、载荷和自助法评估的载荷稳定性，并从结构上解读主成分。[`04_ipca`](04_ipca.ipynb) 和 [`05_rp_pca`](05_rp_pca.ipynb) 演示了阶段 1 + 2 + 3 的完整流程，其中阶段 2 的预测模型将因子历史序列转化为资产信号。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - LO1：对行业 ETF 收益率应用 PCA，并解读方差分解结果
# - LO2：利用自助法置信区间量化载荷的稳定性
# - LO3：解读各行业对市场因子和轮动因子的敞口
# - LO4：利用滚动 PCA 分析因子结构随时间的稳定性
#
# <a id="cross-references"></a>
#
# ## 相关章节
# - **前置内容**：第 3 章（ETF 数据加载）
# - **后续应用**：第 16 章（因子投资）、第 18 章（基于因子的回测）
# - **相关内容**：[`02_eigenportfolios`](02_eigenportfolios.ipynb)（个股层面的 PCA）、第 9.5 节（市场状态特征）
#
# <a id="data-source"></a>
#
# ## 数据来源
# ETF Universe 的 Parquet 文件（标准数据，无需调用 API）
#
# **前提条件**：需要 ETF Universe 数据（见第 3 章）。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 环境设置与模块导入

# %%
# 中文说明
# 行业 ETF 的 PCA 分析：方差分解与载荷稳定性的自助法评估。
"""PCA on Sector ETFs - Variance decomposition and bootstrap loading stability."""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from matplotlib.ticker import PercentFormatter
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    show_plotly_with_alt,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
# 生产环境默认值（持续集成测试时由 Papermill 覆盖）
START_DATE = "2010-01-01"
END_DATE = "2024-12-01"
N_BOOTSTRAP = 100
BLOCK_LENGTH = 20
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

SECTOR_ETFS = {
    "XLB": "Materials",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLK": "Technology",
    "XLP": "Staples",
    "XLU": "Utilities",
    "XLV": "Healthcare",
    "XLY": "Discretionary",
}

# 显示文字：行业 PCA：`{len(SECTOR_ETFS)}` 只 ETF，`{START_DATE}` 至 `{END_DATE}`，`{N_BOOTSTRAP}` 个自助样本
print(
    f"PCA Sector: {len(SECTOR_ETFS)} ETFs, {START_DATE} to {END_DATE}, {N_BOOTSTRAP} bootstrap samples"
)

# %% [markdown]
# <a id="2-load-sector-etf-data"></a>
#
# ## 2. 加载行业 ETF 数据
#
# 从 ETF Universe 的标准 Parquet 文件中加载行业 ETF 数据。

# %%
etf_data = load_etfs()

# 按行业 ETF 和日期范围筛选数据
tickers = list(SECTOR_ETFS.keys())
start_dt = date.fromisoformat(START_DATE)
end_dt = date.fromisoformat(END_DATE)
sector_data = (
    etf_data.filter(pl.col("symbol").is_in(tickers))
    .filter(pl.col("timestamp") >= start_dt)
    .filter(pl.col("timestamp") <= end_dt)
    .select(["timestamp", "symbol", "close"])
    .sort(["timestamp", "symbol"])
)

# 通过透视操作转换为宽表
prices = (
    sector_data.pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)

# 确保列顺序与 SECTOR_ETFS 一致
prices = prices[[t for t in tickers if t in prices.columns]]

# 清洗数据
prices = prices.dropna(how="all").ffill()

# 计算收益率
returns = prices.pct_change().dropna()
# 显示文字：已加载：`{prices.shape[0]}` 天，`{prices.shape[1]}` 个行业，`{returns.shape[0]}` 个收益率观测值
print(
    f"Loaded: {prices.shape[0]} days, {prices.shape[1]} sectors, {returns.shape[0]} return observations"
)

# %% [markdown]
# 从日收益率分布可以看出，少数高波动行业是否可能主导基于协方差矩阵的 PCA。
# 通过箱线图的四分位距和须线，就能直观看到各行业波动尺度的差异，无需打印 `describe()` 表。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"], constrained_layout=True)
ax.boxplot(
    (returns * 100).to_numpy(),
    tick_labels=returns.columns,
    showfliers=False,
    boxprops={"color": COLORS["blue"]},
    medianprops={"color": COLORS["amber"], "linewidth": 1.5},
    whiskerprops={"color": COLORS["neutral"]},
    capprops={"color": COLORS["neutral"]},
)
zero_line(ax)
# 显示文字：行业 ETF
ax.set_xlabel("Sector ETF")
# 显示文字：日收益率 (%)
ax.set_ylabel("Daily return (%)")
# 显示文字：各行业 ETF 的日收益率分布
# 显示文字：已隐藏离群值，便于比较各分布的中心区间
add_message_title(
    ax,
    "Daily return distribution by sector ETF",
    subtitle="Outliers hidden so the central ranges are comparable",
)
# 显示文字：纵向箱线图中，横轴上每只行业 ETF 对应一个箱体，纵轴为以百分比表示的日收益率。图中隐藏了离群值，并在零值处绘有虚线。每个箱体的高度表示该行业收益率的四分位距，须线展示中心区间以外更宽的分布范围，便于比较各行业的波动尺度。
show_with_alt(
    fig,
    "A vertical box plot with one box per sector ETF along the horizontal axis and "
    "daily return in percent on the vertical, with outliers hidden and a dashed line "
    "at zero. The height of each box is that sector's interquartile range and the "
    "whiskers give its wider central spread, so the boxes can be compared against each "
    "other for scale.",
)

# %% [markdown]
# <a id="3-pca-on-sector-returns"></a>
#
# ## 3. 对行业收益率进行 PCA
#
# 我们采用**基于相关矩阵的 PCA**（先将收益率标准化），而非基于协方差矩阵的 PCA。将各行业收益率的方差标准化为 1，可以防止能源等高波动行业主导第一主成分。这是股票横截面分析的常规做法，参见第 14.2 节关于尺度敏感性的讨论。
#
# PCA 将协方差矩阵分解为：
#
# $$\Sigma = V \Lambda V^T$$
#
# 其中，$V$ 的各列为特征向量（载荷），$\Lambda$ 是由特征值构成的对角矩阵。

# %%
# 将收益率标准化（基于相关矩阵的 PCA）
scaler = StandardScaler()
returns_scaled = scaler.fit_transform(returns)

# 拟合 PCA：N 较小（9 个行业）时，默认求解器适用
# 当 N > 500 时，使用 svd_solver='randomized'
n_components = min(len(SECTOR_ETFS), 5)
pca = PCA(n_components=n_components, svd_solver="full")
factors = pca.fit_transform(returns_scaled)

# 创建因子 DataFrame
factor_cols = [f"PC{i + 1}" for i in range(n_components)]
factors_df = pd.DataFrame(factors, index=returns.index, columns=factor_cols)

# %% [markdown]
# <a id="variance-decomposition"></a>
#
# ### 方差分解
#
# 第 $k$ 个主成分解释的方差占总方差的比例为：
#
# $$\text{VE}_k = \frac{\lambda_k}{\sum_{i=1}^{N} \lambda_i}$$

# %%
cum_var = np.cumsum(pca.explained_variance_ratio_)
for i, (share, cumulative) in enumerate(
    zip(pca.explained_variance_ratio_, cum_var, strict=True), 1
):
    # 显示文字：PC`{i}`：方差解释率为 `{share:6.1%}`，累计解释率为 `{cumulative:6.1%}`
    print(f"PC{i}: {share:6.1%} of variance, {cumulative:6.1%} cumulative")

# %% [markdown]
# <a id="scree-plot"></a>
#
# ### 碎石图
#
# 碎石图（正文图 14.2）按降序展示特征值。方差解释率开始趋于平缓的“肘部”提示可以保留多少个主成分。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)

# 各主成分方差解释率的柱状图
ax.bar(
    range(1, n_components + 1),
    pca.explained_variance_ratio_,
    alpha=0.7,
    color=COLORS["blue"],
    label="Individual",
)

# 在同一坐标轴上绘制累计解释率曲线
# 显示文字：累计
ax.plot(
    range(1, n_components + 1),
    cum_var,
    "o-",
    color=COLORS["amber"],
    label="Cumulative",
)

# 显示文字：主成分
ax.set_xlabel("Principal Component")
# 显示文字：方差解释率
ax.set_ylabel("Variance Explained")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xticks(range(1, n_components + 1))
ax.legend()
# 显示文字：各主成分的方差解释率
# 显示文字：对行业 ETF 面板进行基于相关矩阵的 PCA
add_message_title(
    ax,
    "Variance explained per principal component",
    subtitle="Correlation-PCA on the sector ETF panel",
)
# 显示文字：柱状图的横轴为主成分编号，纵轴为以百分比表示的方差解释率。每根柱子表示一个主成分自身的解释率，按从大到小排列。叠加在柱子上的折线表示逐项累加的解释率。
show_with_alt(
    fig,
    "A bar chart with component number on the horizontal axis and share of variance "
    "explained, in percent, on the vertical. Each bar is one component's own share, "
    "ordered from largest to smallest, and a line over the bars gives the running "
    "cumulative share.",
)

# %% [markdown]
# **读图**：先比较第一根柱子与其余柱子的高度。在行业收益率面板中，如果一个主成分解释了大部分方差，这就是市场因子的典型表现：各行业走势联动，第一根柱子的高度反映了联动程度。
#
# 累计曲线趋于平缓时，每多保留一个主成分，额外解释的方差就很少。用“肘部”判断保留多少个主成分，依据就在于此。这只是经验法则，不能据此下定论：即使一个主成分解释的方差很少，它仍可能包含系统性结构，而方差解释率也无法说明某个方向是否被定价或具有预测力。本笔记本没有检验这两点。具体比例见图上方的输出，图形则便于观察整体形态。

# %% [markdown]
# <a id="4-loadings-interpretation"></a>
#
# ## 4. 解读载荷
#
# 每个特征向量都定义了一个主成分，它是各行业收益率的线性组合。载荷可以解释为投资组合权重。

# %%
loadings = pd.DataFrame(
    pca.components_.T,
    index=returns.columns,
    columns=factor_cols,
)
loadings["Sector"] = loadings.index.map(SECTOR_ETFS)

# %% [markdown]
# **解读**：PC1 的载荷全部为正，体现了各行业同步变动的典型“市场因子”。PC2 将防御性行业（公用事业、必需消费品，载荷为正）与周期性行业（能源、金融、可选消费品，载荷为负）区分开来，捕捉到了行业轮动这一维度。

# %% [markdown]
# <a id="5-bootstrap-loading-stability"></a>
#
# ## 5. 用自助法评估载荷稳定性
#
# 这些载荷在统计上可靠吗？它们会不会只是估计噪声？我们使用移动区块自助法构造 95% 置信区间，同时保留收益率的短期依赖关系。默认的 `N_BOOTSTRAP=100` 是为教学设置的重采样次数，作最终统计推断时应增加次数。


# %% [markdown]
# <a id="component-matching"></a>
#
# ### 主成分匹配
#
# PCA 中主成分的符号可以任意选取，特征值接近的主成分也可能在不同重采样中交换次序。我们以载荷相似度的绝对值之和最大为准则，将自助样本中的各主成分与全样本的主成分基匹配，再对齐符号。


# %%
def align_components(loadings_new: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # 中文说明
    # 以参考载荷基为准，对齐主成分的顺序和符号。
    """Match component order and signs to a reference loading basis."""
    if loadings_new.shape != reference.shape:
        raise ValueError("Candidate and reference loading bases must have the same shape")
    similarity = np.abs(reference.T @ loadings_new)
    reference_idx, new_idx = linear_sum_assignment(-similarity)
    aligned = np.zeros_like(loadings_new)
    for ref_col, candidate_col in zip(reference_idx, new_idx, strict=True):
        candidate = loadings_new[:, candidate_col]
        sign = np.sign(reference[:, ref_col] @ candidate) or 1.0
        aligned[:, ref_col] = sign * candidate
    return aligned


# %% [markdown]
# <a id="moving-block-resamples"></a>
#
# ### 移动区块重采样
#
# 对历史序列重采样时，使用长度为 20 天的区块来保留局部依赖关系。每次重采样都随机抽取由连续观测值组成的区块，并将其拼接到原样本的长度。


# %%
def moving_block_indices(n_obs: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    # 中文说明
    # 用移动区块自助法抽取一组长度为 `n_obs` 的索引。
    """Draw one moving-block bootstrap index of length `n_obs`."""
    n_blocks = int(np.ceil(n_obs / block_length))
    starts = rng.integers(0, n_obs - block_length + 1, size=n_blocks)
    return np.concatenate([np.arange(start, start + block_length) for start in starts])[:n_obs]


# %% [markdown]
# <a id="bootstrap-confidence-intervals"></a>
#
# ### 自助法置信区间
#
# 对每个重采样样本分别拟合标准化器和 PCA 模型。主成分匹配这一步可以避免将 PC2/PC3 的次序互换误读为载荷的不确定性。


# %%
def bootstrap_pca(
    returns_df: pd.DataFrame,
    reference_components: np.ndarray,
    n_bootstrap: int = 100,
    n_components: int = 2,
    block_length: int = 20,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 使用移动区块自助法估计载荷的不确定性。
    """Estimate loading uncertainty with a moving-block bootstrap."""
    if rng is None:
        rng = np.random.default_rng()
    n_obs = len(returns_df)
    n_features = returns_df.shape[1]
    bootstrap_loadings = np.zeros((n_bootstrap, n_features, n_components))

    for b in range(n_bootstrap):
        idx = moving_block_indices(n_obs, block_length, rng)
        sample = returns_df.iloc[idx]

        sample_scaled = StandardScaler().fit_transform(sample)
        pca_boot = PCA(n_components=n_components, svd_solver="full")
        pca_boot.fit(sample_scaled)

        loadings_boot = pca_boot.components_.T
        reference_loadings = reference_components[:n_components].T
        bootstrap_loadings[b] = align_components(loadings_boot, reference_loadings)

    return bootstrap_loadings


# %%
bootstrap_results = bootstrap_pca(
    returns,
    reference_components=pca.components_,
    n_bootstrap=N_BOOTSTRAP,
    n_components=2,
    block_length=BLOCK_LENGTH,
    rng=rng,
)

# 置信区间
loading_mean = bootstrap_results.mean(axis=0)
loading_lower = np.percentile(bootstrap_results, 2.5, axis=0)
loading_upper = np.percentile(bootstrap_results, 97.5, axis=0)

# %% [markdown]
# <a id="6-visualization-loading-confidence-intervals"></a>
#
# ## 6. 可视化：载荷的置信区间

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=("PC1: market", "PC2: sector rotation"))
for component_idx, color in enumerate((COLORS["blue"], COLORS["copper"])):
    order = loading_mean[:, component_idx].argsort()
    sector_names = [SECTOR_ETFS.get(returns.columns[i], returns.columns[i]) for i in order]
    fig.add_trace(
        go.Scatter(
            x=loading_mean[order, component_idx],
            y=sector_names,
            mode="markers",
            marker={"size": 10, "color": color},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": loading_upper[order, component_idx] - loading_mean[order, component_idx],
                "arrayminus": loading_mean[order, component_idx]
                - loading_lower[order, component_idx],
                "color": COLORS["neutral"],
                "thickness": 1.5,
            },
            showlegend=False,
        ),
        row=1,
        col=component_idx + 1,
    )
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLORS["neutral"],
        row=1,
        col=component_idx + 1,
    )

# %% [markdown]
# 两幅子图采用相同的载荷轴范围，因此相同的区间宽度在两图中含义相同，可以直接目测比较两个主成分。

# %%
# 显示文字：前两个主成分载荷的自助法置信区间
fig.update_layout(
    title="Bootstrap loading intervals for the first two components",
    height=500,
)
loading_limit = 1.1 * max(abs(loading_lower.min()), abs(loading_upper.max()))
fig.update_xaxes(title_text="Loading", range=[-loading_limit, loading_limit])
# 显示文字：行业
fig.update_yaxes(title_text="Sector")
# 显示文字：两幅子图各对应一个主成分，共用载荷轴刻度。每行代表一个行业，图中标出其载荷的自助法点估计和水平置信区间。各行按载荷排序，零值处的竖虚线作为参照。区间宽度反映了不同重采样样本对该行业载荷的估计相差多大。
show_plotly_with_alt(
    fig,
    "Two panels, one per component, sharing a loading axis. Each row is a sector, "
    "drawn as its bootstrap point estimate with a horizontal confidence interval, "
    "sorted by loading, against a dashed vertical line at zero. The width of an "
    "interval is how much the resamples disagreed about that sector's loading.",
)

# %% [markdown]
# **读图**：图中可以同时看出两点。看各行业在某个主成分上的载荷是否都落在零的同一侧，可以判断该成分代表共同方向，还是反映组间差异。如果是组间差异，看两端分别有哪些行业，就能知道它区分的是哪些行业。另一方面，区间宽度反映了各次重采样的估计相差多大。如果区间跨越零，数据就不足以确定该载荷。以此构建投资组合，就意味着所依据的敞口估计在自助法下无法与零敞口区分。

# %% [markdown]
# <a id="7-temporal-stability-rolling-pca"></a>
#
# ## 7. 时间稳定性：滚动 PCA
#
# 因子结构会随时间变化。市场承压时，相关性往往上升，PC1 的方差解释率随之提高；市场平静时，相关性则趋于下降。下图中的每个点都取自一次重新拟合的基于相关矩阵的 PCA，使用的是该点所示日期之前最近的 252 个观测值，不含当日。

# %%
window = 252

rolling_var_explained = []

for i in range(window, len(returns)):
    window_returns = returns.iloc[i - window : i]

    scaled = StandardScaler().fit_transform(window_returns)
    pca_roll = PCA(n_components=2, svd_solver="full")
    pca_roll.fit(scaled)
    rolling_var_explained.append(pca_roll.explained_variance_ratio_)

rolling_var_explained = np.array(rolling_var_explained)

roll_dates = returns.index[window:]

# %% [markdown]
# 用相同的刻度绘制前两个主成分的方差解释率，以便在整个样本期内直观、准确地比较两者的相对重要性。

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=roll_dates, y=rolling_var_explained[:, 0], name="PC1", line=dict(color=COLORS["blue"])
    )
)
fig.add_trace(
    go.Scatter(
        x=roll_dates, y=rolling_var_explained[:, 1], name="PC2", line=dict(color=COLORS["copper"])
    )
)
# 显示文字：滚动窗口中前两个主成分的方差解释率
# 显示文字：日期
# 显示文字：方差解释率
fig.update_layout(
    title="Variance explained by the first two components, rolling window",
    xaxis_title="Date",
    yaxis_title="Variance Explained",
    yaxis_tickformat=".0%",
    height=400,
)
# 显示文字：图中以日期为横轴，两条曲线各对应一个主成分，表示该成分在向前回溯的窗口内解释的方差比例。纵轴以百分比表示。在整个样本期内，第一主成分的解释率波动范围较大，第二主成分的解释率始终远低于第一主成分。
show_plotly_with_alt(
    fig,
    "Two lines against date, one per component, giving the share of variance each "
    "explains within a trailing window. The vertical axis is in percent. The first "
    "component's line moves over a wide range across the sample while the second's "
    "stays much lower.",
)
# 显示文字：PC1 的滚动方差解释率：`{rolling_var_explained[:, 0].min():.1%}` 至 `{rolling_var_explained[:, 0].max():.1%}`；PC2：`{rolling_var_explained[:, 1].min():.1%}` 至 `{rolling_var_explained[:, 1].max():.1%}`
print(
    f"PC1 rolling variance explained: {rolling_var_explained[:, 0].min():.1%} to "
    f"{rolling_var_explained[:, 0].max():.1%}; PC2: "
    f"{rolling_var_explained[:, 1].min():.1%} to {rolling_var_explained[:, 1].max():.1%}"
)

# %% [markdown]
# **读图**：第一主成分的方差解释率表示面板总方差中有多大比例集中在单一线性方向上，因此曲线描绘的是集中程度随时间的变化，不是投资表现。方差集中并不等于各行业同涨同跌。即使在某个窗口内，一组行业每次下跌时另一组都上涨，它们的变动仍沿着同一个方向，只是载荷符号相反，第一主成分的解释率仍会很高。当方差分散到多个相互独立的方向上时，这一比例才会下降。要区分行业同向变动与反向变动，需要查看该窗口自身的载荷，而此处的循环只保留方差解释率。第 4 节的载荷是在全样本上拟合的，无法据此判定某个窗口内发生了什么。因此，曲线上升应解读为方差更加集中，不能直接解读为行业同向变动。市场压力在这里没有唯一的表现：同步抛售和行业轮动可能产生相同的方差解释率。
#
# 每个点都使用截至相应日期的回溯窗口计算，因此曲线描述的是已经发生的情况。这里没有对下一个窗口的数值作出预测。

# %% [markdown]
# <a id="8-factor-score-analysis"></a>
#
# ## 8. 因子得分分析
#
# 基于相关矩阵的 PCA 所得的主成分得分，是标准化收益率投影后得到的均值为零的序列。由于 PCA 对输入做了中心化，不能将这些得分当作投资组合收益率来计算复利。它们*可以*揭示每个主成分捕捉到的横截面结构。我们将所有主成分得分乘以同一个常数，使 PC1 的日标准差与等权行业组合的日标准差一致。这样既保留了特征值决定的相对波动关系（$\sigma_{\text{PC2}}/\sigma_{\text{PC1}} =
# \sqrt{\lambda_2/\lambda_1}$），又使 PC1 的日波动尺度与整体市场一致。

# %%
ew_daily_std = returns.mean(axis=1).std()
score_scale = ew_daily_std / factors_df["PC1"].std()
factor_returns = factors_df * score_scale

# %% [markdown]
# 一个主成分的日波动率为 $\sqrt{\lambda_k}$，因此比值 $\sqrt{\lambda_k / \lambda_1}$ 表示各后续主成分的日波动率相当于第一主成分的多少。
# 具体数值由特征值决定，会随样本变化，因此在下方输出，不在此处列出。

# %%
volatility_ratio = np.sqrt(pca.explained_variance_ / pca.explained_variance_[0])
for i, ratio in enumerate(volatility_ratio, 1):
    # 显示文字：PC`{i}` 的日波动率占 PC1 日波动率的比例：`{ratio:.0%}`
    print(f"PC{i} daily volatility as a share of PC1's: {ratio:.0%}")

# %% [markdown]
# 准备两组诊断用序列：一组用于比较 PC1 与等权市场组合（两者的方差均标准化为 1，因此散点图的回归斜率等于相关系数），另一组为 PC1 与 PC2 的 63 日滚动相关系数（由样本内的正交性可知，其长期均值按构造为零）。

# %%
ew_returns = returns.mean(axis=1)
pc1_z = (factor_returns["PC1"] - factor_returns["PC1"].mean()) / factor_returns["PC1"].std()
ew_z = (ew_returns - ew_returns.mean()) / ew_returns.std()
roll_corr = factor_returns["PC1"].rolling(63).corr(factor_returns["PC2"])
pc1_market_corr = factor_returns["PC1"].corr(ew_returns)
scatter_min = min(ew_z.min(), pc1_z.min())
scatter_max = max(ew_z.max(), pc1_z.max())

# %% [markdown]
# 创建包含两幅子图的网格：左侧为散点图，右侧为时间序列图。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "PC1 vs Equal-Weight Market (standardized)",
        "Rolling 63d PC1-PC2 Correlation",
    ),
    column_widths=[0.45, 0.55],
    horizontal_spacing=0.15,
)

# %% [markdown]
# 在子图网格中添加散点、45° 参考线和滚动相关系数曲线。

# %%
fig.add_trace(
    go.Scatter(
        x=ew_z,
        y=pc1_z,
        mode="markers",
        marker=dict(size=3, color=COLORS["blue"], opacity=0.4),
        name="Daily",
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[scatter_min, scatter_max],
        y=[scatter_min, scatter_max],
        mode="lines",
        line=dict(color=COLORS["neutral"], dash="dash"),
        name="45°",
        showlegend=False,
    ),
    row=1,
    col=1,
)
_ = fig.add_trace(
    go.Scatter(
        x=roll_corr.index,
        y=roll_corr,
        line=dict(color=COLORS["slate"]),
        name="PC1-PC2",
        showlegend=False,
    ),
    row=1,
    col=2,
)

# %% [markdown]
# 绘图前设置坐标轴标签，并将相关系数轴设为完整的取值范围。

# %%
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2)
# 显示文字：等权收益率 (z)
fig.update_xaxes(
    title_text="Equal-weight return (z)", range=[scatter_min, scatter_max], row=1, col=1
)
# 显示文字：PC1 得分 (z)
fig.update_yaxes(title_text="PC1 score (z)", range=[scatter_min, scatter_max], row=1, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=1, col=2)
# 显示文字：63 日相关系数
fig.update_yaxes(title_text="63-day correlation", range=[-1, 1], row=1, col=2)
# 显示文字：PC1 与等权市场组合的比较，以及 PC1 与 PC2 的相关性随时间的变化
fig.update_layout(
    height=420,
    title_text="PC1 against the equal-weight market, and PC1-PC2 correlation over time",
)
# 显示文字：图中有两幅子图。左图以等权行业组合收益率为横轴、第一主成分的日得分为纵轴绘制散点。两者都已标准化，两轴刻度相同，对角线以虚线标出。如果点云落在对角线上，说明两个原始序列仅尺度不同。右图按日期绘制前两个主成分的滚动相关系数，纵轴范围从负一到一，零值处绘有水平线。
show_plotly_with_alt(
    fig,
    "Two panels. The left scatters the first component's daily score against the "
    "equal-weight sector return, both standardized, on equal axes with a dashed "
    "diagonal; a cloud lying on that diagonal means the two are the same series up to "
    "scale. The right plots the rolling correlation between the first two components "
    "against date, on an axis from minus one to one with a line at zero.",
)
# 显示文字：PC1 与等权市场组合的相关系数：`{pc1_market_corr:.3f}`。PC1 与 PC2 的滚动相关系数：均值为 `{roll_corr.mean():+.3f}`，范围为 `{roll_corr.min():+.2f}` 至 `{roll_corr.max():+.2f}`
print(
    f"PC1 against equal-weight market: correlation {pc1_market_corr:.3f}. "
    f"Rolling PC1-PC2 correlation: mean {roll_corr.mean():+.3f}, "
    f"range {roll_corr.min():+.2f} to {roll_corr.max():+.2f}"
)

# %% [markdown]
# **读图**：左图考察的是第一主成分*究竟代表什么*。如果其得分与等权收益率几乎一致，那么 PCA 提取并命名的就是市场因子，没有发现等权组合尚未捕捉到的结构。输出的相关系数给出了具体数值，对角线则让这种关系一目了然。
#
# 右图考察的是一个容易被过度依赖的性质。PCA 保证各主成分*在用于拟合的样本上*正交。这个性质针对整个样本期，并不保证在其中任一窗口内都成立。滚动相关系数显示了短窗口内的相关系数偏离零的程度。凡是依赖主成分互不相关的应用，无论是分解风险，还是用一个主成分对冲另一个，都需要在实际使用的窗口内重新拟合，因为一次全样本分解无法保证主成分在该窗口内正交。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **分解前先做标准化，否则波动最大的行业会占主导。** 基于相关矩阵的 PCA 先将每个行业的收益率方差标准化为 1，使主成分反映行业间的联动，而非哪个行业恰好波动最大。开头的箱线图说明了原因：各行业收益率的离散程度差异足以使这一选择改变分析结果。
# 2. **载荷是估计值，自助法可以评估其可靠性。** 投资组合决策应关注置信区间，而不只看点估计。如果区间跨越零，数据就不足以确认存在该敞口。
# 3. **第一主成分的方差解释率衡量方差集中在一个方向上的程度，这一比例会随时间变化。** 全样本的单一数值掩盖了这种变化，滚动窗口则能将其呈现出来。仅凭这一比例无法判断具体是哪个方向：无论是各行业同步遭遇抛售，还是一组行业与另一组行业走势相反的轮动，大部分方差都可能集中在一个主成分上。要区分两者，需要该窗口自身的载荷，而本笔记本并未保留这些载荷。两种情形都不是市场承压的唯一标志。
# 4. **正交性是拟合样本的性质，未必在其中每个窗口内都成立。** 前两个主成分的滚动相关系数显示了短窗口内的相关系数偏离零的程度。任何以两者相互独立为前提的应用都须考虑这种偏离。
# 5. **这里做的是描述，而非预测。** 对全样本应用 PCA，描述的是过去的协方差结构。要据此预测收益率，还需要第二阶段，这正是 `04_ipca` 和 `05_rp_pca` 讨论的内容。
#
# <a id="pca-in-the-two-step-framework"></a>
#
# ### 两步框架中的 PCA
#
# 以上内容都属于**阶段 1**。要据此预测收益率，还需要阶段 2 的因子溢价预测模型（完整列表见图 14.10）。如果阶段 2 只采用样本均值，结合 PCA 后，得到的模型就等同于用每项资产自身的历史平均收益率作预测。它适合作为检验结果是否合理的基准，却算不上实质意义上的预测模型。只有当阶段 2 以因子的历史路径为条件（采用 AR(1)、EWMA 或更复杂的机器学习预测模型），才能得到非平凡的横截面排序。IPCA 笔记本演示了从头到尾的完整流程。
#
# **后续学习**：
# - 关于如何在更广泛的股票池中构建特征投资组合，见 [`02_eigenportfolios`](02_eigenportfolios.ipynb)
# - 关于如何使用由资产特征决定的载荷走完阶段 1 + 2 + 3 的端到端流程，见 [`04_ipca`](04_ipca.ipynb)
# - 关于如何在生产环境中对 ETF 应用 PCA 并进行滚动前向交叉验证，见 [`11_latent_factors`](../case_studies/etfs/11_latent_factors.ipynb)
