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
# <a id="eigenportfolios-from-us-equities"></a>
#
# # 从美国股票收益率中提取特征投资组合
#
# **Docker 镜像**: `ml4t`
#
# **第 14 章：潜在因子**
# **对应章节**: 第 14.3 节（股票策略中的特征投资组合）
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本对 US Equities 数据集中流动性较强的一组股票应用 PCA，提取潜在风险因子，并构建按总敞口归一化的特征投资组合。内容涵盖标准 PCA、行业载荷分析、分层 PCA（HPCA）、残差诊断、风险分解、载荷稳定性，以及截至样本期末的双速协方差估计。
#
# <a id="where-this-fits-in-the-framework"></a>
#
# ## 在框架中的位置
#
# 本笔记本仅涉及两步潜在因子框架（图 14.9）的**阶段 1**。PCA 分解得到因子 $F$（特征投资组合）和载荷 $B$（因子敞口）。后续笔记本将这些阶段 1 的输出与阶段 2 的预测模型结合，用于预测收益率。特征投资组合本身也很适合作为风险模型的输入，详见统计套利和风险分解两节。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - LO1: 对大规模股票横截面数据应用 PCA，并解读方差分解结果
# - LO2: 通过行业载荷分析解读特征投资组合的经济含义
# - LO3: 实现分层 PCA（HPCA），使因子更易解释
# - LO4: 诊断残差的持续性，分解投资组合风险，同时避免据此得出交易结论
# - LO5: 在滚动 PCA 中区分符号不确定性与子空间漂移
#
# **前置要求**: 完成 [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)，并备好美国股票数据。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **前置内容**: [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)（行业 ETF 的 PCA、自助法稳定性分析）
# - **后续内容**: 第 18 章（基于因子的投资组合构建）
# - **相关内容**: 第 9.5 节（市场状态特征）
#
# <a id="data-source"></a>
#
# ## 数据来源
# US Equities（NASDAQ Data Link），行业 ETF 收益率仅用于生成描述性标签

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 环境设置与库导入

# %%
# 中文说明
# 特征投资组合：用大规模 PCA 从美国股票收益率中提取因子。
"""Eigenportfolios: large-scale PCA factor extraction from US equities."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from data import load_etfs, load_us_equities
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
# 生产环境默认参数（CI 测试时由 Papermill 覆盖）
N_COMPONENTS = 10
MIN_OBSERVATIONS = 252
TOP_N_STOCKS = 500
START_DATE = "2006-01-01"
END_DATE = "2018-03-27"
ROLL_WINDOW = 252
ROLL_STEP = 21
N_ROLL_PCS = 5
FAST_HALFLIFE = 20
SLOW_HALFLIFE = 120
N_PROD_FACTORS = 5
DIAGONAL_SHRINKAGE = 0.10
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

# 显示文字：特征投资组合：排名前 `{TOP_N_STOCKS}` 的股票，`{START_DATE}` 至 `{END_DATE}`，`{N_COMPONENTS}` 个主成分
print(f"Eigenportfolios: top {TOP_N_STOCKS} stocks, {START_DATE} to {END_DATE}, {N_COMPONENTS} PCs")

# %% [markdown]
# <a id="2-load-us-equities-data"></a>
#
# ## 2. 加载美国股票数据
#
# US Equities 包含 3,199 只股票在 1962–2018 年间复权后的开盘价、最高价、最低价、收盘价和成交量（OHLCV）。

# %%
equities = load_us_equities(start_date=START_DATE, end_date=END_DATE)

# 显示文字：原始数据：`{len(equities):,}` 行，`{equities['symbol'].n_unique():,}` 项资产
print(f"Raw data: {len(equities):,} rows, {equities['symbol'].n_unique():,} assets")
# 显示文字：日期范围：`{equities['timestamp'].min()}` 至 `{equities['timestamp'].max()}`
print(f"Date range: {equities['timestamp'].min()} to {equities['timestamp'].max()}")

# %% [markdown]
# <a id="3-universe-selection-top-n-by-dollar-volume"></a>
#
# ## 3. 筛选股票池：按美元成交额取前 N 只
#
# 我们按指定样本期内的平均美元成交额，选出流动性最强的股票。这个股票池根据全样本确定，仅用于描述性分析。由于后期观测值会影响哪些股票入选，不能把它直接用作历史各时点的交易股票池。

# %%
dollar_volume = (
    equities.group_by("symbol")
    .agg(
        pl.col("adj_close").mean().alias("avg_price"),
        pl.col("volume").mean().alias("avg_volume"),
        pl.col("timestamp").count().alias("n_days"),
    )
    .with_columns((pl.col("avg_price") * pl.col("avg_volume")).alias("dollar_volume"))
    .filter(pl.col("n_days") >= MIN_OBSERVATIONS)
    .sort("dollar_volume", descending=True)
)

selected_assets = dollar_volume.head(TOP_N_STOCKS)["symbol"].to_list()
equities_universe = equities.filter(pl.col("symbol").is_in(selected_assets))
# 显示文字：已选出 `{len(selected_assets)}` 项资产（每项至少 `{MIN_OBSERVATIONS}` 天），共 `{len(equities_universe):,}` 行
print(
    f"Selected {len(selected_assets)} assets (min {MIN_OBSERVATIONS} days), {len(equities_universe):,} rows"
)

# %% [markdown]
# <a id="4-compute-returns-and-create-return-matrix"></a>
#
# ## 4. 计算收益率并构建收益率矩阵

# %%
returns_long = (
    equities_universe.sort(["symbol", "timestamp"])
    .with_columns(pl.col("adj_close").pct_change().over("symbol").alias("return"))
    .drop_nulls(subset=["return"])
    .select(["timestamp", "symbol", "return"])
)

all_dates = returns_long.select("timestamp").unique().sort("timestamp")
n_total_days = len(all_dates)

# 要求覆盖率至少达到 90%
min_coverage = int(n_total_days * 0.9)
stock_coverage = (
    returns_long.group_by("symbol")
    .agg(pl.len().alias("n_days"))
    .filter(pl.col("n_days") >= min_coverage)
)
well_covered = stock_coverage["symbol"].to_list()

returns_filtered = returns_long.filter(pl.col("symbol").is_in(well_covered))
returns_wide = returns_filtered.pivot(on="symbol", index="timestamp", values="return").sort(
    "timestamp"
)

dates = returns_wide["timestamp"].to_pandas()
symbol_cols = [c for c in returns_wide.columns if c != "timestamp"]
returns_matrix = returns_wide.select(symbol_cols).to_pandas()

# 记录筛选后仍然缺失的数据比例，然后在估计协方差时明确采用零值填补。
# 对数据有缺口的股票，填零可能会削弱其协方差，不能假定这一影响可以忽略。
missing_share = returns_matrix.isna().to_numpy().mean()
returns_matrix = returns_matrix.fillna(0)
final_symbols = returns_matrix.columns.tolist()

# 显示文字：收益率矩阵：`{returns_matrix.shape[0]:,}` 天 x `{returns_matrix.shape[1]}` 只股票，填零单元格占比：`{missing_share:.2%}`
print(
    f"Return matrix: {returns_matrix.shape[0]:,} days x {returns_matrix.shape[1]} stocks; "
    f"zero-filled cells: {missing_share:.2%}"
)

# %% [markdown]
# **NaN 处理**: 按 90% 的覆盖率门槛筛选后，将缺失收益率填为零。这会削弱数据有缺口的股票的协方差，因此输出的缺失单元格占比也是结果的一部分。在生产环境中估计协方差时，应将这种做法与仅使用完整观测的估计方法或专门处理缺失数据的协方差估计方法进行比较。

# %% [markdown]
# <a id="5-pca-extract-eigenportfolios"></a>
#
# ## 5. PCA：提取特征投资组合

# %%
scaler = StandardScaler()
returns_scaled = scaler.fit_transform(returns_matrix)

pca = PCA(n_components=N_COMPONENTS, random_state=SEED)
pca.fit(returns_scaled)
factor_scores = pca.transform(returns_scaled)

# 标准化空间中的特征向量 v 对应于原始收益率空间中的权重 v / sigma。用总敞口而非带符号权重之和做归一化，并使 PC1 与等权市场组合同向。
raw_weights = pca.components_ / scaler.scale_[None, :]
if raw_weights[0].sum() < 0:
    pca.components_[0] *= -1
    factor_scores[:, 0] *= -1
    raw_weights[0] *= -1
eigenweights = raw_weights / np.abs(raw_weights).sum(axis=1, keepdims=True)
factor_returns = returns_matrix.to_numpy() @ eigenweights.T

# %% [markdown]
# <a id="variance-decomposition"></a>
#
# ### 方差分解

# %%
explained_var = pca.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)

# 显示文字：方差解释率：PC1=`{explained_var[0]:.2%}`，前 5 个=`{cumulative_var[4]:.2%}`，前 10 个=`{cumulative_var[-1]:.2%}`
print(
    f"Variance explained: PC1={explained_var[0]:.2%}; "
    f"first 5={cumulative_var[4]:.2%}; first 10={cumulative_var[-1]:.2%}"
)

# %% [markdown]
# **发现**: PC1 是主导性的市场因子，单凭这一项就能解释总方差的相当一部分。前 5 个主成分合计解释了约一半的横截面变异，PC5 之后各成分新增的解释量逐渐减少。

# %% [markdown]
# <a id="6-scree-plot"></a>
#
# ## 6. 碎石图

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
bars = ax.bar(range(1, N_COMPONENTS + 1), explained_var * 100, color=COLORS["blue"], alpha=0.8)
ax_cumulative = ax.twinx()
(cumulative_line,) = ax_cumulative.plot(
    range(1, N_COMPONENTS + 1),
    cumulative_var * 100,
    "o-",
    color=COLORS["amber"],
    linewidth=2,
)
# 显示文字：主成分
ax.set_xlabel("Principal component")
# 显示文字：单个主成分的方差解释率 (%)
ax.set_ylabel("Individual variance explained (%)")
# 显示文字：累计方差解释率 (%)
ax_cumulative.set_ylabel("Cumulative variance explained (%)")
ax_cumulative.set_ylim(0, 100)
ax.legend([bars, cumulative_line], ["Individual", "Cumulative"], loc="center right")
# 显示文字：各主成分的方差解释率
# 显示文字：左轴为各成分单独解释的比例，右轴为累计比例
add_message_title(
    ax,
    "Variance explained per principal component",
    subtitle="Individual share on the left axis, cumulative on the right",
)
# 显示文字：柱状图的横轴为主成分编号。每根柱表示该成分单独解释的标准化收益率方差占比，按左侧纵轴读取百分比。柱上的折线表示截至各成分的累计占比，按独立的右侧纵轴读取，单位也是百分比。第一根柱远高于其余各柱。
show_with_alt(
    fig,
    "A bar chart with component number on the horizontal axis. Each bar is that "
    "component's own share of standardized-return variance, read against the left "
    "vertical axis in percent, and a line over the bars gives the running cumulative "
    "share against a separate right axis, also in percent. The first bar is far taller "
    "than the rest.",
)
# 显示文字：方差解释率：PC1 为 `{explained_var[0]:.1%}`，前五个主成分累计为 `{cumulative_var[4]:.1%}`
print(
    f"Variance explained: PC1 {explained_var[0]:.1%}, "
    f"first five cumulatively {cumulative_var[4]:.1%}"
)

# %% [markdown]
# <a id="7-eigenportfolio-loadings"></a>
#
# ## 7. 特征投资组合的载荷
#
# PCA 的特征向量决定投资组合权重。正负载荷分别对应多头和空头头寸，从而构成多空因子投资组合。

# %%
loadings = pca.components_  # 标准化空间中的特征向量，形状为（主成分数，股票数）
loadings_df = pd.DataFrame(
    loadings[:5].T, index=final_symbols, columns=[f"PC{i + 1}" for i in range(5)]
)

# %% [markdown]
# 每个特征向量都定义了一组投资组合权重。第 $k$ 个特征投资组合的权重向量为：
#
# $$w_k = \frac{v_k}{\|v_k\|_1}$$
#
# 其中，$v_k$ 已从标准化空间转换到原始收益率空间，$\|w_k\|_1=1$ 将总敞口固定为一。L1 归一化并不意味着带符号的权重之和为一。

# %% [markdown]
# <a id="pc1-market-factor-top-and-bottom-weights"></a>
#
# ### PC1（市场因子）：最高和最低权重

# %%
pc1_weights = pd.Series(eigenweights[0], index=final_symbols).sort_values()
weight_extremes = pd.concat([pc1_weights.head(10), pc1_weights.tail(10)]) * 100
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
bar_colors = [COLORS["negative"] if value < 0 else COLORS["blue"] for value in weight_extremes]
ax.barh(weight_extremes.index, weight_extremes.values, color=bar_colors, alpha=0.85)
zero_line(ax, axis="x")
# 显示文字：按总敞口归一化的投资组合权重 (%)
ax.set_xlabel("Gross-normalized portfolio weight (%)")
# 显示文字：PC1 特征投资组合中最高和最低的权重
# 显示文字：各取十只股票，权重位于原始收益率空间，总敞口归一化为一
add_message_title(
    ax,
    "Largest and smallest PC1 eigenportfolio weights",
    subtitle="Ten of each, in raw-return space, gross exposure normalised to one",
)
# 显示文字：水平条形图列出二十只股票的代码，其中十只的 PC1 权重最低，另十只最高，按权重从下往上递增排列。横轴为按总敞口归一化的投资组合权重，以百分比表示，零处设有参考线。负权重用红色表示，正权重用藏蓝色表示。
show_with_alt(
    fig,
    "A horizontal bar chart of twenty stock tickers, the ten with the smallest PC1 "
    "weight and the ten with the largest, ordered from smallest at the bottom. The "
    "horizontal axis is the gross-normalised portfolio weight in percent, with a line "
    "at zero; bars are coloured red where the weight is negative and navy where it is "
    "positive.",
)

# %% [markdown]
# **解读**: PC1 的权重大多为正，印证了它代表大盘共同变动的作用。这些数值是 PCA 投资组合权重，不是 CAPM 贝塔系数。若要赋予它们经济含义，还需要独立的特征数据或预先设定的市场回归模型。

# %% [markdown]
# <a id="8-sector-loading-heatmap-figure-143"></a>
#
# ## 8. 行业载荷热力图（图 14.3）
#
# 为了解读特征投资组合的经济含义，我们根据股票与各行业 ETF 的收益率相关性，对股票进行近似的 GICS 行业分类。这种数据驱动的方法不需要外部行业对照表。

# %%
# 加载同期行业 ETF 的收益率
sector_etfs = {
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

etf_data = load_etfs(
    symbols=list(sector_etfs.keys()), start_date=START_DATE, end_date=END_DATE
).select(["timestamp", "symbol", "close"])

etf_prices = (
    etf_data.pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
etf_returns = etf_prices.pct_change().dropna()

# %% [markdown]
# <a id="map-stocks-to-sectors-via-correlation"></a>
#
# ### 按相关性确定股票所属行业
#
# 我们用双方都有收益率数据的日期计算相关性，将每只股票归入与其相关性最高的 ETF 所代表的行业，由此得到数据驱动的行业分类。

# %%
# 对齐股票收益率和 ETF 收益率的日期
equities_returns_pd = returns_matrix.copy()
equities_returns_pd.index = dates.values[: len(equities_returns_pd)]

overlap_dates = sorted(set(equities_returns_pd.index) & set(etf_returns.index))
equities_aligned = equities_returns_pd.loc[overlap_dates]
etf_aligned = etf_returns.loc[overlap_dates]

# 向量化计算相关性：corrwith 一次即可算出各列的相关系数
sector_corr = pd.DataFrame(
    {
        etf: equities_aligned.corrwith(etf_aligned[etf])
        for etf in sector_etfs
        if etf in etf_aligned.columns
    }
)

sector_assignment = sector_corr.idxmax(axis=1).map(sector_etfs)
sector_assignment.name = "Sector"

# 显示文字：行业代理标签：`{sector_assignment.notna().sum()}` 只股票，涵盖 `{sector_assignment.nunique()}` 个行业，使用 `{len(overlap_dates)}` 个共同日期
print(
    f"Sector proxy labels: {sector_assignment.notna().sum()} stocks across "
    f"{sector_assignment.nunique()} sectors and {len(overlap_dates)} overlapping dates"
)

# %% [markdown]
# <a id="compute-mean-loadings-by-sector"></a>
#
# ### 按行业计算平均载荷

# %%
# 在载荷表中加入行业，再计算各行业的平均载荷
loadings_with_sector = loadings_df.copy()
loadings_with_sector["Sector"] = sector_assignment.reindex(loadings_with_sector.index)

sector_loadings = loadings_with_sector.groupby("Sector")[["PC1", "PC2", "PC3", "PC4", "PC5"]].mean()

# 按 PC1 载荷对行业排序，便于读图
sector_loadings = sector_loadings.sort_values("PC1", ascending=False)

# %%
# 图 14.3：行业载荷热力图
loading_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
limit = float(np.abs(sector_loadings.to_numpy()).max())
image = ax.imshow(
    sector_loadings.to_numpy(), cmap=loading_cmap, vmin=-limit, vmax=limit, aspect="auto"
)
ax.set_xticks(range(sector_loadings.shape[1]), sector_loadings.columns)
ax.set_yticks(range(sector_loadings.shape[0]), sector_loadings.index)
for row in range(sector_loadings.shape[0]):
    for col in range(sector_loadings.shape[1]):
        value = sector_loadings.iloc[row, col]
        text_color = COLORS["silver"] if abs(value) > 0.55 * limit else COLORS["neutral"]
        ax.text(
            col,
            row,
            f"{value:+.3f}",
            ha="center",
            va="center",
            fontsize=8,
            color=text_color,
        )
# 显示文字：标准化空间中的平均载荷
fig.colorbar(image, ax=ax, label="Mean standardized-space loading")
# 显示文字：各行业在各主成分上的平均载荷
# 显示文字：根据全样本内与 ETF 的相关性近似划分行业
add_message_title(
    ax,
    "Mean component loading by sector",
    subtitle="Full-sample ETF-correlation sector proxies",
)
# 显示文字：热力图以行业为纵轴、主成分为横轴。每个单元格表示该行业股票在相应主成分上的平均载荷，格内标有数值，并按以零为中心的发散色阶着色。旁边的色条给出各颜色对应的数值。
show_with_alt(
    fig,
    "A heatmap with sector on the vertical axis and component on the horizontal, each cell the "
    "mean loading of that sector's stocks on that component, printed in the cell as well as "
    "shaded on a diverging scale centred at zero. A colour bar gives the scale.",
)

# %% [markdown]
# **读图方法**: 逐列观察，问两个问题。各行业的载荷是否都在零的同一侧？还是这一列把行业分成了两组？一列载荷全部同号，表示各行业的共同方向。如果一列载荷有正有负，它反映的就是行业间的对比，载荷最大和最小的行业表明对比的双方是谁。
#
# 这里，第一主成分代表共同方向。每个单元格都标出数值，便于核查看似聚在一起的行业是否确实如此。后续各成分体现的是行业间的对比，哪种对比落在哪个成分上并不固定。主成分按方差排序，恰好在本样本中变动幅度较大的对比就排在幅度较小的对比之前。本节要避免的错误，就是仅凭成分编号套用熟悉的名称。这一排序取决于股票池和样本期：在 2006–2018 年流动性排名前 500 的美国股票面板中，PC2 主要反映大宗商品敞口，因为除大盘之外，能源和原材料行业的收益率还受到一个强有力的共同因素驱动。越往后的主成分，反映的行业倾向就越细微。

# %% [markdown]
# <a id="9-eigenportfolio-score-trajectories"></a>
#
# ## 9. 特征投资组合的得分轨迹
#
# 标准化的 PCA 得分不能当作收益率来计算复利。因此，我们将第 7 节推导出的、在原始收益率空间中按总敞口归一化的权重应用于每日股票收益率。由此得到的是实际的样本内投资组合收益率。从 PC2 开始，其正负方向仍取决于符号约定，这些走势仅作描述，不能用于估计样本外业绩。

# %%
factor_returns_df = pd.DataFrame(
    {f"PC{i + 1}": factor_returns[:, i] for i in range(N_COMPONENTS)},
    index=dates.values[: len(factor_scores)],
)

cum_factors = (1 + factor_returns_df[["PC1", "PC2", "PC3", "PC4", "PC5"]]).cumprod()

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
for i, col in enumerate(cum_factors.columns):
    ax.plot(
        cum_factors.index,
        cum_factors[col],
        label=f"{col} ({explained_var[i]:.1%})",
        linewidth=1.5 if i < 2 else 1,
        color=[
            COLORS["blue"],
            COLORS["amber"],
            COLORS["copper"],
            COLORS["slate"],
            COLORS["positive"],
        ][i],
    )

# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：$1 的累计价值
ax.set_ylabel("Growth of $1")
ax.legend(loc="upper left")
ax.axhline(y=1, color=COLORS["neutral"], linestyle="--", alpha=0.5)
# 显示文字：各特征投资组合的累计收益率
# 显示文字：按总敞口归一化的特征投资组合样本内收益率，2006-2018 年
add_message_title(
    ax,
    "Cumulative return of each eigenportfolio",
    subtitle="In-sample gross-normalized eigenportfolio returns, 2006-2018",
)
# 显示文字：折线图展示一美元随日期变化的累计价值，每条线代表一个主成分，共用同一坐标轴，数值为一处有一条虚线。图例列出各主成分的名称及其方差解释率。
show_with_alt(
    fig,
    "A line chart of the growth of one dollar against date, one line per component, on a shared "
    "axis with a dashed line at one. The legend names each component with its share of variance "
    "explained.",
)

# %% [markdown]
# **发现**: PC1 在原始收益率空间中的权重大多为正，因此其走势跟随股市大盘。PC2 至 PC5 是多空投资组合，其走势取决于主成分符号的任意选择，因此走势的方向不构成经济预测。将市场状态切换模型应用于因子历史序列的方法见第 9.4 节（HMM）。

# %% [markdown]
# <a id="10-factor-characteristics"></a>
#
# ## 10. 因子特征

# %%
factor_stats = pd.DataFrame(
    {
        "Annualized volatility": factor_returns_df.iloc[:, :5].std() * np.sqrt(252),
        "Skew": factor_returns_df.iloc[:, :5].skew(),
        "Excess kurtosis": factor_returns_df.iloc[:, :5].kurtosis(),
    }
)
# 显示文字：特征投资组合的年化波动率：
print(
    "Eigenportfolio annualized volatility: "
    + ", ".join(f"{idx}={value:.1%}" for idx, value in factor_stats.iloc[:, 0].items())
)

# %% [markdown]
# **解读**: 按总敞口归一化后，得到的是有效的投资组合收益率序列。但各成分归一化时的缩放比例不同，因此组合的波动率排序未必与标准化得分对应的特征值排序一致。样本内平均收益率或夏普比率并不构成预测。要预测风险溢价，需要另行设定阶段 2 的因子溢价预测模型，并仅用各时点当时可得的信息进行评估。

# %% [markdown]
# <a id="11-market-factor-validation"></a>
#
# ## 11. 市场因子验证

# %%
market_return = returns_matrix.mean(axis=1).values
pc1_return = factor_returns[:, 0]
market_corr = np.corrcoef(pc1_return, market_return)[0, 1]

# 显示文字：相关系数(PC1, 等权市场组合)：`{market_corr:.4f}`
print(f"Correlation(PC1, Equal-Weight Market): {market_corr:.4f}")
# 显示文字：PC1 的方差解释率：`{explained_var[0]:.1%}`
print(f"PC1 variance explained: {explained_var[0]:.1%}")

# %% [markdown]
# 上面输出的相关系数回答了本节唯一的问题：第一特征投资组合的收益率与等权市场组合的收益率有多大程度同向变动。相关系数衡量线性关联，并不进行分解，因此不会把特征投资组合拆成市场部分和剩余部分。若将其平方，得到的是单一预测变量回归中两者共有的方差占比，这又是一个不同的量。在阅读本笔记本其他地方对 PC1 的解读前，请先看这个相关系数。
#
# 无论相关系数是多少，PCA 载荷衡量的都是共同因子敞口，而非 CAPM 贝塔系数。贝塔系数相对于预先指定的市场组合定义，并通过回归估计。这里得到的则是样本协方差矩阵的特征向量。两者都不能说明这一敞口是否得到定价。

# %% [markdown]
# <a id="12-hierarchical-pca-hpca"></a>
#
# ## 12. 分层 PCA（HPCA）
#
# 标准 PCA 提取的是在全体股票上使方差最大化的因子，但高阶主成分的经济含义可能难以解释。Avellaneda（2019）提出的分层 PCA 通过引入已知的经济结构来解决这一问题。
#
# **步骤 1**: 在各行业内分别进行 PCA，从科技股中提取其主导因子，从金融股中提取金融业的主导因子，其他行业依此类推。
#
# **步骤 2**: 对各行业的因子再进行 PCA，以捕捉跨行业的变动模式。
#
# > **HPCA ≠ HRP。** 分层 PCA（用于发现因子）和分层风险平价
# > （用于构建投资组合，见第 19 章）名称中都有“分层”，用途却不同。

# %%
# 步骤 1：行业内 PCA
sector_factors = {}
sectors_with_data = sector_assignment.dropna().unique()
# 每个行业至少需要 10 只股票，PCA 分析才有意义
valid_sectors = [s for s in sectors_with_data if (sector_assignment == s).sum() >= 10]

for sector in sorted(valid_sectors):
    sector_stocks = sector_assignment[sector_assignment == sector].index.tolist()
    sector_stocks = [s for s in sector_stocks if s in returns_matrix.columns]
    if len(sector_stocks) < 10:
        continue

    sector_returns = returns_matrix[sector_stocks]
    sector_scaled = StandardScaler().fit_transform(sector_returns)

    # 提取各行业内部的第一因子
    sector_pca = PCA(n_components=1, random_state=SEED)
    sector_factor = sector_pca.fit_transform(sector_scaled)
    sector_factors[sector] = sector_factor.flatten()

# 显示文字：HPCA 步骤 1：已为 `{len(sector_factors)}` 个行业提取行业内因子
print(f"HPCA Step 1: Extracted intra-sector factors for {len(sector_factors)} sectors")
# 显示文字：各行业股票数：
print(
    "Sector counts: "
    + ", ".join(
        f"{sector}={(sector_assignment == sector).sum()}" for sector in sorted(valid_sectors)
    )
)

# %%
# 步骤 2：跨行业 PCA
sector_factor_matrix = pd.DataFrame(sector_factors)

# 将行业因子标准化
sector_scaler = StandardScaler()
sector_scaled = sector_scaler.fit_transform(sector_factor_matrix)

# 对行业层面的因子进行 PCA
n_cross = min(5, len(sector_factors))
hpca = PCA(n_components=n_cross, random_state=SEED)
hpca.fit(sector_scaled)

# 显示跨行业载荷
hpca_loadings = pd.DataFrame(
    hpca.components_.T,
    index=sector_factor_matrix.columns,
    columns=[f"HPCA{i + 1}" for i in range(n_cross)],
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
hpca_limit = float(np.abs(hpca_loadings.to_numpy()).max())
image = ax.imshow(
    hpca_loadings.to_numpy(), cmap=loading_cmap, vmin=-hpca_limit, vmax=hpca_limit, aspect="auto"
)
ax.set_xticks(range(n_cross), hpca_loadings.columns)
ax.set_yticks(range(len(hpca_loadings)), hpca_loadings.index)
for row in range(hpca_loadings.shape[0]):
    for col in range(hpca_loadings.shape[1]):
        value = hpca_loadings.iloc[row, col]
        text_color = COLORS["silver"] if abs(value) > 0.55 * hpca_limit else COLORS["neutral"]
        ax.text(col, row, f"{value:+.2f}", ha="center", va="center", color=text_color)
# 显示文字：跨行业载荷
fig.colorbar(image, ax=ax, label="Cross-sector loading")
# 显示文字：各行业在跨行业 HPCA 成分上的载荷
# 显示文字：横轴为步骤 2 提取的成分，纵轴为步骤 1 提取的行业因子
add_message_title(
    ax,
    "Cross-sector HPCA loadings by sector",
    subtitle="Step 2 components over the Step 1 sector factors on the vertical axis",
)
# 显示文字：热力图以行业为纵轴、跨行业 HPCA 成分为横轴。每个单元格表示该行业第一阶段因子在相应成分上的载荷，格内标有数值，并按以零为中心的发散色阶着色，旁边附有色条。
show_with_alt(
    fig,
    "A heatmap with sector on the vertical axis and cross-sector HPCA component on the horizontal. "
    "Each cell is the loading of that sector's first-stage factor on that component, printed in the "
    "cell and shaded on a diverging scale centred at zero, with a colour bar.",
)

# %% [markdown]
# **读图方法**: 每行是一个行业在第一阶段提取的因子，每列是步骤 2 提取的一个成分，因此应沿每列从上往下读。如果一列载荷全部同号，该列就代表各行业共同变动的方向。如果一列有正有负，该列就体现了两组行业之间的对比，格内的数值可以看出哪些行业属于哪一组。与普通 PCA 相比，HPCA 在这里的好处在于更容易给成分命名：每行都有明确的行业名称，不再是一只只行业不明的股票，因此可以直接从图中读出哪些行业相对，无需根据成分股推断。

# %% [markdown]
# <a id="13-statistical-arbitrage-residual-analysis"></a>
#
# ## 13. 统计套利：残差分析
#
# 将个股收益率对前 K 个特征投资组合的收益率做回归，可以分离出残差。这里假设残差会回归均值。我们估计 Ornstein-Uhlenbeck 过程的半衰期：
#
# $$t_{1/2} = -\frac{\ln 2}{\ln |\phi|}$$
#
# 其中，$\phi$ 是 AR(1) 斜率。当斜率满足 $0 < \phi < 1$ 时，可以算出 OU 型半衰期。负斜率意味着符号交替，此时仅报告斜率，不报告 OU 半衰期。
#
# **注意**: 均值回归参数在样本外并不稳定，而且交易成本通常会超过任何理论上的收益优势。

# %%
# 选取少量股票作演示
sample_stocks = rng.choice(final_symbols, size=min(5, len(final_symbols)), replace=False).tolist()
n_factors_regress = 5

# 将每只股票的收益率对前 K 个特征投资组合的收益率做回归
residuals_dict = {}
for stock in sample_stocks:
    y = returns_matrix[stock].values
    X = factor_scores[:, :n_factors_regress]
    reg = LinearRegression().fit(X, y)
    residuals_dict[stock] = y - reg.predict(X)

residuals_df = pd.DataFrame(residuals_dict, index=dates.values[: len(factor_scores)])

# %%
# 根据残差自相关估计 OU 半衰期
halflife_results = []
for stock in sample_stocks:
    resid = residuals_df[stock].values
    # 用带截距项的 OLS 估计 AR(1) 斜率
    resid_lag = resid[:-1]
    resid_cur = resid[1:]
    phi = float(LinearRegression().fit(resid_lag[:, None], resid_cur).coef_[0])
    halflife = -np.log(2) / np.log(phi) if 0 < phi < 1 else np.nan
    halflife_results.append({"Stock": stock, "AR(1) Coeff": phi, "Half-Life (days)": halflife})

halflife_df = pd.DataFrame(halflife_results).set_index("Stock")
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
colors = [
    COLORS["blue"] if value > 0 else COLORS["negative"] for value in halflife_df["AR(1) Coeff"]
]
ax.barh(halflife_df.index, halflife_df["AR(1) Coeff"], color=colors, alpha=0.85)
zero_line(ax, axis="x")
# 显示文字：AR(1) 斜率
ax.set_xlabel("AR(1) slope")
# 显示文字：用固定随机种子抽取的各只股票的残差单日 AR(1) 斜率
# 显示文字：用固定随机种子抽取五只股票，仅作全样本诊断，所得均值回归估计不能作为交易依据
add_message_title(
    ax,
    "One-day AR(1) slope of each seeded stock's residual",
    subtitle="Five seeded stocks; full-sample diagnostic, not a tradable mean-reversion estimate",
)
# 显示文字：水平条形图中，每根条形代表用固定随机种子抽取的一只股票，长度表示该股残差序列的 AR(1) 斜率大小，零处有一条参考虚线。负斜率用红色表示，正斜率用藏蓝色表示。
show_with_alt(
    fig,
    "A horizontal bar chart with one bar per seeded stock, its length the AR(1) slope of that "
    "stock's residual series, against a dashed line at zero. Bars are red where the slope is "
    "negative and navy where it is positive.",
)

# %% [markdown]
# **解读**: 斜率接近零，说明在用固定随机种子抽取的这个样本中，残差的单日持续性很弱。负斜率不适用要求 $\phi$ 为正的 OU 半衰期公式。这里使用全样本拟合，股票是随机选取的，也没有在样本外计入成本进行评估，因此无法得出交易结论。

# %% [markdown]
# <a id="14-risk-decomposition"></a>
#
# ## 14. 风险分解
#
# 任何投资组合的总风险都可以根据它对各个正交特征投资组合的敞口（贝塔系数）进行分解。由此可以从数据中看出驱动风险的潜在因素。

# %%
# 示例：由随机选取的 20 只股票构成的等权投资组合
portfolio_stocks = rng.choice(
    final_symbols, size=min(20, len(final_symbols)), replace=False
).tolist()
portfolio_returns = returns_matrix[portfolio_stocks].mean(axis=1).values

# 将投资组合收益率对五个按总敞口归一化的特征投资组合的实际收益率序列做回归。
X_factors = factor_returns[:, :5]
reg_portfolio = LinearRegression().fit(X_factors, portfolio_returns)

factor_var = np.var(X_factors * reg_portfolio.coef_[None, :], axis=0)
residual_var = np.var(portfolio_returns - reg_portfolio.predict(X_factors))
total_var = np.var(portfolio_returns)

decomp = pd.DataFrame(
    {
        "Beta": reg_portfolio.coef_,
        "Factor Variance Contrib (1e-5)": factor_var * 1e5,
        "% of Total Var": factor_var / total_var * 100,
    },
    index=[f"PC{i + 1}" for i in range(5)],
)
decomp.loc["Residual"] = [np.nan, residual_var * 1e5, residual_var / total_var * 100]

fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.bar(
    decomp.index,
    decomp["% of Total Var"],
    color=[COLORS["blue"]] * 5 + [COLORS["neutral"]],
    alpha=0.85,
)
# 显示文字：占总方差的比例 (%)
ax.set_ylabel("Share of total variance (%)")
# 显示文字：风险成分
ax.set_xlabel("Risk component")
# 显示文字：各风险成分占固定随机种子抽样组合方差的比例
# 显示文字：20 只股票等权组合的样本内方差分解
add_message_title(
    ax,
    "Share of the seeded portfolio's variance by risk component",
    subtitle="In-sample decomposition of an equal-weight 20-stock portfolio",
)
# 显示文字：柱状图中，每个风险成分对应一根柱，最后一根柱代表残差。各柱以百分比表示相应项目占该固定随机种子抽样组合总方差的比例。
show_with_alt(
    fig,
    "A bar chart with one bar per risk component and a final bar for the residual, each bar the "
    "share of the seeded portfolio's total variance in percent.",
)

# %% [markdown]
# **发现**: 在用固定随机种子抽取股票构成的这一组合中，市场因子（PC1）主导了组合风险，对总方差的解释比例最高。这一结果仅是样本内归因，既不意味着该比例普遍在 80-90% 范围内，也不构成对冲建议。残差是前五个拟合成分的线性组合无法解释的变动。

# %% [markdown]
# <a id="15-eigenvector-stability-cosine-similarity-and-procrustes-rotation"></a>
#
# ## 15. 特征向量的稳定性：余弦相似度与 Procrustes 旋转
#
# 当特征值大小接近时，滚动 PCA 的载荷可能在相邻窗口之间“翻转”。这源于数学上的不确定性，并不代表结构发生了变化，却会在后续资产配置中造成虚假的换手需求。我们先用余弦相似度诊断这一问题，再用 Procrustes 旋转加以校正（见第 14.3 节）。

# %%
# 滚动 PCA 每月重新估计一次，每个窗口都在图示月份之前结束。
loading_history = []
loading_dates = []
for end_idx in range(ROLL_WINDOW, len(returns_matrix), ROLL_STEP):
    window = returns_matrix.iloc[end_idx - ROLL_WINDOW : end_idx].values
    valid_cols = ~np.isnan(window).any(axis=0)
    if valid_cols.sum() < N_ROLL_PCS + 5:
        continue
    window_clean = window[:, valid_cols]
    roll_scaler = StandardScaler()
    window_scaled = roll_scaler.fit_transform(window_clean)
    roll_pca = PCA(n_components=N_ROLL_PCS, random_state=SEED)
    roll_pca.fit(window_scaled)
    loading_history.append(roll_pca.components_)
    loading_dates.append(dates.iloc[end_idx])

# 显示文字：滚动 PCA：`{len(loading_history)}` 个窗口，每个窗口 `{N_ROLL_PCS}` 个成分
print(f"Rolling PCA: {len(loading_history)} windows, {N_ROLL_PCS} components each")

# %%
# 计算相邻窗口中相同编号特征向量的带符号余弦相似度及其绝对值。
signed_cosine = np.zeros((len(loading_history) - 1, N_ROLL_PCS))
for t in range(len(loading_history) - 1):
    for k in range(N_ROLL_PCS):
        v1 = loading_history[t][k]
        v2 = loading_history[t + 1][k]
        signed_cosine[t, k] = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

absolute_cosine = np.abs(signed_cosine)
sign_flip_counts = (signed_cosine < 0).sum(axis=0)
low_stability_counts = (absolute_cosine < 0.8).sum(axis=0)
# 显示文字：未经对齐的滚动诊断结果：
print(
    "Raw rolling diagnostics: "
    + ", ".join(
        f"PC{k + 1} flips={sign_flip_counts[k]}, |cos|<0.8={low_stability_counts[k]}"
        for k in range(N_ROLL_PCS)
    )
)

# %% [markdown]
# **发现**: 保留符号的余弦相似度有助于区分任意的符号翻转与真正的载荷不稳定。取绝对值则将 $v$ 与 $-v$ 视为等价。此时，数值低于 0.8 表明发生了旋转或成分互换，仅靠修正符号无法消除这种变化。

# %% [markdown]
# <a id="aligning-each-windows-basis-to-the-one-before-it"></a>
#
# ### 将每个窗口的基与前一窗口的基对齐
#
# Procrustes 旋转可消除坐标的不确定性。每个 `loading_history[t]` 的形状为 (K, N)，行对应主成分，列对应资产。因此，因子基为其转置 $B_t$，形状为 (N, K)。在因子空间中对齐需求解下列最小化问题：
#
# $$\min_{R:\; R^\top R = I_K} \; \lVert B_t R - B_{t-1} \rVert_F$$
#
# 其闭式解为 $R = UV^\top$，可通过对 $B_t^\top B_{t-1}$ 进行奇异值分解得到。注意 $R$ 的形状为 $K \times K$：这是 K 维因子空间内的旋转，并非对资产施加 $N \times N$ 旋转。

# %%
#
# 在后续使用前，还必须对因子得分和因子协方差施加相应的坐标旋转。此处仅用它诊断载荷稳定性。

aligned_bases = [loading_history[0].T]
procrustes_sim = np.zeros((len(loading_history) - 1, N_ROLL_PCS))

for t in range(1, len(loading_history)):
    prev_basis = aligned_bases[-1]
    curr_basis = loading_history[t].T  # (N, K)
    # 将当前因子基映射到此前已对齐的坐标系的 K x K 旋转
    U, _, Vt = np.linalg.svd(curr_basis.T @ prev_basis)
    rotation = U @ Vt  # (K, K)，正交矩阵
    aligned_basis = curr_basis @ rotation  # (N, K)
    aligned_bases.append(aligned_basis)
    for k in range(N_ROLL_PCS):
        v1 = prev_basis[:, k]
        v2 = aligned_basis[:, k]
        procrustes_sim[t - 1, k] = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# %%
# 比较对齐前后的结果
fig, axes = plt.subplots(
    2, 1, figsize=FIGSIZE["dual_v"], sharex=True, sharey=True, constrained_layout=True
)
palette = [
    COLORS["blue"],
    COLORS["amber"],
    COLORS["negative"],
    COLORS["positive"],
    COLORS["copper"],
]
for k in range(N_ROLL_PCS):
    axes[0].plot(loading_dates[1:], signed_cosine[:, k], label=f"PC{k + 1}", color=palette[k])
    axes[1].plot(loading_dates[1:], procrustes_sim[:, k], label=f"PC{k + 1}", color=palette[k])
for ax in axes:
    ax.axhline(0.8, color=COLORS["neutral"], linestyle="--", alpha=0.6)
    zero_line(ax)
    ax.legend(fontsize=8, loc="lower left", ncol=5)
    ax.set_ylim(-1.05, 1.05)
    # 显示文字：带符号余弦相似度
    ax.set_ylabel("Signed cosine")
# 显示文字：窗口结束日期
axes[1].set_xlabel("Window end date")
# 显示文字：相邻窗口中原始特征向量的带符号余弦相似度
# 显示文字：每个窗口取过去 252 天，每隔 21 个观测值重新估计一次
add_message_title(
    axes[0],
    "Signed cosine between adjacent windows, raw eigenvectors",
    subtitle="Trailing 252-day windows, re-estimated every 21 observations",
)
# 显示文字：Procrustes 对齐后相邻窗口间的带符号余弦相似度
# 显示文字：对齐后与 1 的偏差反映了前五个因子张成的子空间的变化
add_message_title(
    axes[1],
    "Signed cosine between adjacent windows, after Procrustes alignment",
    subtitle="Remaining departures from 1 reflect changes in the top-five factor subspace",
)
# 显示文字：上下两幅图共用时间轴，横轴标示窗口结束日期。每幅图都绘出同一主成分的特征向量在相邻窗口间的带符号余弦相似度，每个主成分对应一条线。纵轴从负一到一，零处和一致性阈值处各有一条参考线。上图使用原始特征向量，下图使用经 Procrustes 对齐的特征向量。
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis of window end dates. Each plots the signed cosine "
    "between a component's eigenvector in adjacent windows, one line per component, on a vertical "
    "axis from minus one to one with reference lines at zero and at the agreement threshold. The "
    "upper panel uses the raw eigenvectors and the lower the Procrustes-aligned ones.",
)

# %% [markdown]
# **读图**：Procrustes 旋转是因子空间中的 $K \times K$ 正交变换，
# 并非资产空间中的 $N \times N$ 旋转。对齐相邻窗口可消除保留子空间内符号和旋转的任意性。
# 这种对齐不能证明各个已命名的主成分保持稳定，
# 也不能单凭它确定生产环境中的投资组合权重。下游协方差模型必须对主成分得分和因子协方差
# 施加相应的旋转，并继续监测子空间漂移。

# %% [markdown]
# <a id="16-two-stage-production-pca"></a>
#
# ## 16. 生产环境中的两阶段 PCA
#
# 生产环境中的风险模型区分两种变化速度：波动率变化快（以天计），
# 相关结构变化慢（以月计）。Paleologo（2025，第 7 章）提出的
# 两阶段方法分别处理这两种变化。阶段 1 捕捉短期波动率，
# 阶段 2 估计相关性中稳定的因子结构。

# %%
# 这里估计的是样本结束日的协方差，并非进行历史回测。
ret_np = returns_matrix.values
T_full, N_full = ret_np.shape


def exp_weights(length, half_life):
    ages = np.arange(length)[::-1]
    weights = np.exp(-np.log(2) * ages / half_life)
    return weights / weights.sum()


def weighted_covariance(values, weights):
    mean = np.average(values, axis=0, weights=weights)
    centered = values - mean
    covariance = (centered * np.sqrt(weights[:, None])).T @ (centered * np.sqrt(weights[:, None]))
    return covariance, mean


# 阶段 1：先估计快速衰减加权的协方差，再剔除五个共同成分，计算残差波动率。
fast_weights = exp_weights(T_full, FAST_HALFLIFE)
fast_cov, _ = weighted_covariance(ret_np, fast_weights)
fast_eigenvalues, fast_eigenvectors = np.linalg.eigh(fast_cov)
fast_order = np.argsort(fast_eigenvalues)[::-1]
fast_eigenvalues = fast_eigenvalues[fast_order]
fast_eigenvectors = fast_eigenvectors[:, fast_order]
fast_common = (
    fast_eigenvectors[:, :N_PROD_FACTORS]
    @ np.diag(fast_eigenvalues[:N_PROD_FACTORS])
    @ fast_eigenvectors[:, :N_PROD_FACTORS].T
)
fast_residual_raw = np.clip(np.diag(fast_cov - fast_common), 1e-10, None)
fast_residual_var = (1 - DIAGONAL_SHRINKAGE) * fast_residual_raw + DIAGONAL_SHRINKAGE * np.median(
    fast_residual_raw
)
idio_vol = np.sqrt(fast_residual_var)

# 显示文字：阶段 1：半衰期为 `{FAST_HALFLIFE}` 天；残差波动率中位数=`{np.median(idio_vol):.4%}`
print(
    f"Stage 1: {FAST_HALFLIFE}-day half-life; median residual volatility={np.median(idio_vol):.4%}"
)

# %%
# 阶段 2：用快速更新的残差波动率归一化收益率，再估计慢速衰减加权的协方差。
slow_weights = exp_weights(T_full, SLOW_HALFLIFE)
ret_normalized = ret_np / idio_vol[None, :]
slow_cov, _ = weighted_covariance(ret_normalized, slow_weights)
slow_eigenvalues, slow_eigenvectors = np.linalg.eigh(slow_cov)
slow_order = np.argsort(slow_eigenvalues)[::-1]
slow_eigenvalues = slow_eigenvalues[slow_order]
slow_eigenvectors = slow_eigenvectors[:, slow_order]

# 指数加权后，有效观测数少于实际观测数。用该有效样本量计算基于 BBP 的阈值，
# 然后仅保留特征值超出估计噪声水平的部分。
effective_t = 1 / np.square(slow_weights).sum()
noise_scale = float(np.median(np.diag(slow_cov)))
mp_upper = noise_scale * (1 + np.sqrt(N_full / effective_t)) ** 2
n_above_edge = int((slow_eigenvalues > mp_upper).sum())
n_signal = max(1, min(N_PROD_FACTORS, n_above_edge))
signal_eigenvalues = np.clip(slow_eigenvalues[:n_signal] - noise_scale, 0, None)

# 显示文字：阶段 2：`{n_above_edge}` 个成分超过上界；保留 `{n_signal}` 个；基于 BBP 的上界=`{mp_upper:.2f}`，有效 T=`{effective_t:.1f}`，N=`{N_full}`
print(
    f"Stage 2: {n_above_edge} components clear the edge; {n_signal} retained; "
    f"BBP-informed upper edge={mp_upper:.2f}, effective T={effective_t:.1f}, N={N_full}"
)

# %%
# 重构协方差：Ω = D_σ (B Ω_f B^T + Ω_ε) D_σ
B = slow_eigenvectors[:, :n_signal]
Omega_f = np.diag(signal_eigenvalues)
common_cov = B @ Omega_f @ B.T
omega_eps_raw = np.clip(np.diag(slow_cov - common_cov), 1e-10, None)
omega_eps = (1 - DIAGONAL_SHRINKAGE) * omega_eps_raw + DIAGONAL_SHRINKAGE * np.median(omega_eps_raw)

cov_prod = np.diag(idio_vol) @ (B @ Omega_f @ B.T + np.diag(omega_eps)) @ np.diag(idio_vol)
std_cov = np.cov(ret_np.T)
standard_condition = np.linalg.cond(std_cov)
two_stage_condition = np.linalg.cond(cov_prod)

# 显示文字：条件数：标准估计=`{standard_condition:.0f}`，两阶段估计=`{two_stage_condition:.0f}`；两者之比=`{standard_condition / two_stage_condition:.1f}`x
print(
    f"Condition number: standard={standard_condition:.0f}, two-stage={two_stage_condition:.0f}; "
    f"ratio={standard_condition / two_stage_condition:.1f}x"
)

shown = min(20, len(slow_eigenvalues))
spectrum_colors = [
    COLORS["blue"]
    if i < n_signal
    else COLORS["amber"]
    if slow_eigenvalues[i] > mp_upper
    else COLORS["silver_muted"]
    for i in range(shown)
]

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)
axes[0].bar(
    np.arange(1, shown + 1),
    slow_eigenvalues[:shown],
    color=spectrum_colors,
)
# 显示文字：基于 BBP 的噪声上界
axes[0].axhline(mp_upper, color=COLORS["amber"], linestyle="--", label="BBP-informed edge")
# 显示文字：慢速衰减加权协方差的主成分
axes[0].set_xlabel("Slow-covariance component")
axes[0].set_xlim(0.5, shown + 0.5)
axes[0].set_xticks([1, 5, 10, 15, 20])
axes[0].set_yscale("log")
# 显示文字：特征值（对数刻度）
axes[0].set_ylabel("Eigenvalue (log scale)")
axes[0].legend()
# 显示文字：特征值谱与基于 BBP 的噪声上界
# 显示文字：前 20 个特征值；蓝色表示保留的成分，琥珀色表示超过噪声上界但因五个因子的数量上限而未保留的成分
add_message_title(
    axes[0],
    "Eigenvalue spectrum against the BBP-informed noise edge",
    subtitle="Top 20 eigenvalues; blue retained, amber above edge but beyond the five-factor cap",
)
# 这里使用从零起始的线性轴，上图使用对数轴。在不从零起始的对数轴上，
# 即使两个数值的倍数差距很小，对应的柱高也可能看起来相差很大，
# 读者仅凭柱形无法看出这一点。
axes[1].bar(
    ["Sample", "Two-stage"],
    [standard_condition, two_stage_condition],
    color=[COLORS["neutral"], COLORS["blue"]],
)
axes[1].set_ylim(0, 1.15 * max(standard_condition, two_stage_condition))
# 显示文字：协方差矩阵的条件数
axes[1].set_ylabel("Covariance condition number")
for x, value in enumerate([standard_condition, two_stage_condition]):
    axes[1].text(x, value, f"{value:,.0f}", ha="center", va="bottom")
# 显示文字：样本估计与两阶段估计的协方差矩阵条件数对比
# 显示文字：数值条件性是诊断指标，不能替代样本外验证
add_message_title(
    axes[1],
    "Covariance condition number, sample against two-stage",
    subtitle="Numerical conditioning is a diagnostic, not out-of-sample validation",
)
# 显示文字：上下排列的两幅图。上方柱状图的横轴为成分编号，纵轴以对数刻度显示最大的若干个特征值。柱形颜色区分成分是否保留，水平虚线标出基于 BBP 的噪声上界。下图用两根柱子比较样本估计与两阶段估计所得协方差矩阵的条件数。纵轴为从零起始的线性轴，每根柱子均标有数值，因此柱高之比等于两个条件数之比。
show_with_alt(
    fig,
    "Two stacked panels. The upper is a bar chart of the leading eigenvalues on a logarithmic "
    "axis against component number, coloured by whether the component is retained, with a dashed "
    "horizontal line at the informed edge. The lower is a two-bar chart comparing the covariance "
    "condition number of the sample estimate against the two-stage estimate, on a linear "
    "axis from zero with each bar labelled with its value, so the bars' relative heights "
    "are the ratio between them.",
)

# %% [markdown]
# **发现**：截至期末的估计分别处理快速变化的残差波动率和采用慢速衰减权重估计的因子结构，
# 保留特征值超出基于 BBP 的噪声上界的部分，并将其余方差放在对角线上。
# 所得矩阵的条件数与等权样本协方差矩阵的条件数不同。
# 这一数值诊断不能证明投资组合的实际风险表现更好；基于各时点可得信息的
# 滚动前推比较将在第 17 章讨论。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **第一个特征投资组合反映市场整体的共同波动，上文输出的相关系数表明它
#    与市场走势有多接近。** 这描述的是协方差结构，既不是 CAPM 贝塔，
#    也不表示这一方向获得了风险溢价；这里未检验这两点。
# 2. **哪组板块的对比体现在哪个主成分上，取决于样本。**
#    主成分按方差排序，因此在当前股票池和样本期内，波动较大的板块对比
#    排在波动较小的对比之前。命名前应查看上方热力图，
#    核实每一列实际反映了什么。在这个面板中，
#    常见的防御性板块与周期性板块之间的轮动并未出现在读者可能预期的位置
#    （公用事业、必需消费品和医疗保健的载荷为正，金融、能源和
#    原材料的载荷为负）。如何命名取决于剔除市场因子后，
#    哪些共同驱动因素占主导地位
# 3. **HPCA 使成分更易命名**：两步分层 PCA 能直接揭示具体板块之间的对比，但根据全样本 ETF 相关性得出的
#    板块标签仍是代理标签，并非各时点实际可得的 GICS 分类数据
# 4. **特征向量稳定性**：带符号的余弦相似度可揭示任意的符号翻转，其绝对值可揭示
#    旋转和成分互换。相邻窗口之间的 $K \times K$ Procrustes 对齐消除了坐标的
#    不确定性，但在下游应用中必须对得分和因子协方差施加相应的旋转
# 5. **双速协方差估计**：可以将快速更新的残差波动率、按慢速衰减权重估计的归一化收益率协方差
#    与基于 BBP 的噪声阈值结合使用。仅凭数值条件性改善，不能证明
#    投资组合在样本外的风险表现更好
# 6. **风险分解**：在用固定随机种子选取 20 只股票的示例中，PC1 对方差的贡献最大，
#    但拟合得到的占比取决于具体样本和投资组合
#
# <a id="stage-1-outputs-feed-stage-2"></a>
#
# ### 阶段 1 的输出是阶段 2 的输入
#
# 全样本 PCA、HPCA、残差和风险这几节都属于阶段 1 的描述性分析。
# 最后一个示例将截至期末的协方差估计用于风险估计，仍未预测收益率。
# 两步框架（图 14.9）将拟合得到的因子和载荷用作阶段 2 预测器的输入，
# 由预测器预测因子溢价，再由阶段 3 的映射将预测结果转换为
# 各项资产的信号。将 PCA 与最简单的阶段 2 预测器（样本均值）结合，结果归结为各项资产的历史
# 平均收益率，可用作基准，但预测意义有限。更进一层的阶段 2 预测器（AR(1)、
# EWMA、ML）见 [`04_ipca`](04_ipca.ipynb)。
#
# **后续步骤**：
# - 关于如何使用由特征决定的载荷串联阶段 1 + 2 + 3，实现端到端预测，见 [`04_ipca`](04_ipca.ipynb)
# - 关于如何将 IPCA 和 CAE 应用于公司特征，见 [`08_latent_factors`](../case_studies/us_firm_characteristics/08_latent_factors.ipynb)
# - 关于如何对期货进行跨资产 PCA，见 [`10_latent_factors`](../case_studies/cme_futures/10_latent_factors.ipynb)
