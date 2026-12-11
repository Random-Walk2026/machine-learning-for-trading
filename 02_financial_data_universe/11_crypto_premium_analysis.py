# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="crypto-premium-index-funding-rate-arbitrage-data"></a>
#
# # 加密货币溢价指数：资金费率套利数据
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 探索币安永续合约的溢价指数。该指数衡量每个周期内永续合约价格相对现货价格的偏离程度，并决定每 8 小时结算一次的资金费率。本笔记本分析 19 个以 USDT 为保证金的永续合约在 2020-01 至 2025-12 期间的数据，并将原始溢价序列换算为估算的资金费年化收益率（APY），供资金费率套利案例研究使用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 加载 8 小时频率的溢价指数面板数据，查看其字段和类型。
# - 描述 BTC 溢价的分布和时间序列特征。
# - 比较主流币与山寨币的溢价波动率。
# - 按币安的限幅规则将溢价换算为资金费率，再折算为年化收益率。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第 2 章 §2.2（各资产类别的市场数据——加密货币数据集）。基于该数据集的资金费率套利案例研究位于 `case_studies/crypto_perps_funding/`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - 已在 `ML4T_DATA_PATH` 下生成加密货币永续合约及溢价的 Parquet 文件
#   （`data/crypto/market/download.py`）。
# - 币安公布的资金费率结算数据，第 5 节将据此评估公式的准确性。
#   永续合约下载程序不抓取这些数据，由 `case_studies/crypto_perps_funding/
#   funding_data.py` 抓取。
# - 数据加载器 `data.load_crypto_premium` 和
#   `case_studies.crypto_perps_funding.funding_data.load_funding_rates`。
#
# ---

# %%
# 中文说明
# 加密货币溢价指数——探索资金费率套利数据。
"""Crypto Premium Index — Funding rate arbitrage data exploration."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.crypto_perps_funding.funding_data import load_funding_rates
from data import load_crypto_premium
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数声明
#
# 资金费率常量由币安设定，并非我们自行选取：利率和限幅区间的半宽都是公开的合约条款，结算频率也由这些条款确定。这里集中声明参数，而不把数值直接写入运算式，方便读者在一处查看全部条款，也方便持续集成（CI）流程覆盖任一参数。

# %% tags=["parameters"]
# 币安公布的 USDT 保证金永续合约资金费率条款。
INTEREST_RATE = 0.0001  # 每个结算周期
FUNDING_CLAMP = 0.0005  # 对（利率 - 溢价）限幅时所用区间的半宽
FUNDING_INTERVAL_HOURS = 8
PERIODS_PER_DAY = 24 // FUNDING_INTERVAL_HOURS

# 分析参数。
DEMO_SYMBOL = "BTCUSDT"
ROLLING_WINDOW_DAYS = 30
NOTABLE_PREMIUM = 0.001  # 10 个基点：划分市场状态和统计出现频率时共用的阈值
COLOR_CLIP_BPS = 20
TAIL_CLIP_PCT = 0.5  # 绘制跨资产直方图时，分箱前从两端各剔除的百分比

# %% [markdown]
# ---
#
# <a id="section-1-understanding-the-premium-index"></a>
#
# ## 第 1 节：理解溢价指数
#
# <a id="what-is-the-premium-index"></a>
#
# ### 什么是溢价指数？
#
# **溢价指数**衡量永续合约的交易价格偏离标的指数的程度。可以先把它简单理解为永续合约与现货价格的相对差异，但交易所的实际定义有所不同：
#
# $$\text{Premium Index} = \frac{\max(0,\ \text{Impact Bid} - \text{Price Index}) - \max(0,\ \text{Price Index} - \text{Impact Ask})}{\text{Price Index}}$$
#
# 冲击买价和冲击卖价分别表示在买盘和卖盘上成交固定名义金额所能获得的价格。因此，分子衡量的是永续合约的*可成交*报价偏离标的指数的程度。只要标的指数落在冲击买卖价之间，分子中的两项就都为零。因此，溢价指数有一个宽度等于冲击买卖价差的**死区**，在这个区间内取值恰好为零。
#
# 这一细节直接影响数据的解读。它解释了为什么这一列中有很大一部分值恰好为零，为什么流动性差的合约中零值占比远高于 BTC，也解释了为什么把这些零值当作缺失数据是错误的。`10_crypto_perps_eda` 对这三点都做了量化分析。
#
# <a id="key-properties"></a>
#
# ### 主要性质
#
# 1. **正溢价**：冲击买价高于标的指数，永续合约的可成交报价偏高
# 2. **负溢价**：冲击卖价低于标的指数，可成交报价偏低
# 3. **恰好为零**：标的指数位于冲击买卖价之间
# 4. **资金费率**：根据溢价指数计算，币安每 8 小时结算一次
#
# <a id="who-pays-whom"></a>
#
# ### 谁向谁支付资金费
#
# 单凭溢价的正负无法判断支付方向，两者不一致的情况并不罕见。资金费率为 $F = P + \operatorname{clamp}(I - P)$，其中利率 $I$ 为正，因此只有当溢价低于 $I - c$ 时，资金费率才可能转负。即使溢价为零，多头仍需向空头支付资金费，费率恰好等于利率。第 5 节将推导这一结果，并统计各种情况的出现频率。
#
# 支付方向取决于资金费率：
#
# - **资金费率为正**：多头向空头支付资金费。**做多现货** + **做空永续合约**可收取资金费，同时保持市场中性。
# - **资金费率为负**：空头向多头支付资金费。**做空现货** + **做多永续合约**可收取资金费。

# %%
premium_df = load_crypto_premium(frequency="8h")

# 显示文字：总行数：`{len(premium_df):,}`
print(f"Total rows: {len(premium_df):,}")
print(f"Columns: {premium_df.columns}")
print("\nSchema:")
for col, dtype in premium_df.schema.items():
    print(f"  {col}: {dtype}")

# %%
# 按资产查看数据概况
symbol_stats = (
    premium_df.group_by("symbol")
    .agg(
        [
            pl.col("timestamp").min().alias("start"),
            pl.col("timestamp").max().alias("end"),
            pl.len().alias("rows"),
            pl.col("premium_index_close").mean().alias("avg_premium"),
            pl.col("premium_index_close").std().alias("std_premium"),
        ]
    )
    .sort("rows", descending=True)
)

symbol_stats

# %%
# 样本数据 - BTC 溢价指数
btc_premium = premium_df.filter(pl.col("symbol") == DEMO_SYMBOL).sort("timestamp")

# 显示文字：BTC 溢价指数：`{len(btc_premium):,}` 个 8 小时观测值
print(f"BTC Premium Index: {len(btc_premium):,} 8h observations")
# 显示文字：日期范围：`{btc_premium['timestamp'].min()}` 至 `{btc_premium['timestamp'].max()}`
print(f"Date range: {btc_premium['timestamp'].min()} to {btc_premium['timestamp'].max()}")

btc_premium.head(10)

# %% [markdown]
# ---
#
# <a id="section-2-premium-index-distribution"></a>
#
# ## 第 2 节：溢价指数的分布
#
# 了解溢价的分布对于以下工作至关重要：
# 1. 设定套利交易的入场和出场阈值
# 2. 管理风险（尾部事件）
# 3. 比较不同资产的套利机会

# %%
# BTC 溢价分布
btc_close = btc_premium["premium_index_close"].to_numpy()

# 换算为基点，便于阅读
btc_close_bps = btc_close * 10000

fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=btc_close_bps,
        nbinsx=100,
        name="BTC Premium",
        marker_color=COLORS["copper"],
    )
)

# 添加竖线，标出均值及距均值 +-2 个标准差的位置
mean_val = np.mean(btc_close_bps)
std_val = np.std(btc_close_bps)

fig.add_vline(
    x=mean_val,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text=f"Mean: {mean_val:.1f} bps",
)
fig.add_vline(
    x=mean_val + 2 * std_val,
    line_dash="dot",
    line_color=COLORS["positive"],
    annotation_text=f"+2σ: {mean_val + 2 * std_val:.1f} bps",
)
fig.add_vline(
    x=mean_val - 2 * std_val,
    line_dash="dot",
    line_color=COLORS["positive"],
    annotation_text=f"-2σ: {mean_val - 2 * std_val:.1f} bps",
)

# 显示文字：`{DEMO_SYMBOL}` 溢价指数分布（基点）
# 显示文字：溢价指数（基点）
# 显示文字：频数
fig.update_layout(
    title=f"{DEMO_SYMBOL} premium index distribution, basis points",
    xaxis_title="Premium Index (bps)",
    yaxis_title="Frequency",
    height=400,
)
# 显示文字：直方图以基点为单位，展示每八小时观测一次的溢价指数。竖向虚线标出均值及其两侧各两个标准差的位置。观测值集中在零附近，形成高而窄的峰。两侧尾部细长，左尾比右尾延伸得远得多。
show_plotly_with_alt(
    fig,
    "A histogram of the eight-hourly premium index in basis points, with dashed vertical lines marking the mean and two standard deviations either side. The mass is a tall narrow peak close to zero with long thin tails reaching much further left than right.",
)

# %%
# 显示文字：BTC 溢价统计：
print("BTC Premium Statistics:")
# 显示文字：均值：`{mean_val:.2f}` 基点
print(f"  Mean: {mean_val:.2f} bps")
# 显示文字：标准差：  `{std_val:.2f}` 基点
print(f"  Std:  {std_val:.2f} bps")
# 显示文字：最小值：  `{np.min(btc_close_bps):.2f}` 基点
print(f"  Min:  {np.min(btc_close_bps):.2f} bps")
# 显示文字：最大值：  `{np.max(btc_close_bps):.2f}` 基点
print(f"  Max:  {np.max(btc_close_bps):.2f} bps")
print(f"  Skew: {((btc_close_bps - mean_val) ** 3).mean() / std_val**3:.2f}")

# %% [markdown]
# 下方四幅子图在分箱前，先从分布两端各剔除最外侧的百分之零点五。仅限制坐标轴范围并不够：箱宽由数据的完整范围决定，因此，如果某个合约的溢价曾偏离上千个基点，其分布主体就会全部挤进两个箱里。代码检查数组是否为空，是因为 CI 使用的精简面板数据可能缺少某个交易对，而对空数组计算百分位数会引发异常。

# %%
major_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

fig = make_subplots(rows=2, cols=2, subplot_titles=major_symbols)

colors = ml4t_palette(len(major_symbols), categorical=True)

for idx, (symbol, color) in enumerate(zip(major_symbols, colors, strict=False)):
    row = idx // 2 + 1
    col = idx % 2 + 1

    data = premium_df.filter(pl.col("symbol") == symbol)["premium_index_close"].to_numpy() * 10000

    if data.size:
        lo, hi = np.percentile(data, [TAIL_CLIP_PCT, 100 - TAIL_CLIP_PCT])
        data = data[(data >= lo) & (data <= hi)]

    fig.add_trace(
        go.Histogram(x=data, nbinsx=50, marker_color=color, name=symbol), row=row, col=col
    )

# 显示文字：四个主要合约的溢价指数分布
fig.update_layout(
    title="Premium index distribution, four major contracts",
    height=500,
    showlegend=False,
)
# 显示文字：四幅直方图各对应一个合约，以基点为单位展示溢价指数，分箱前从两端各剔除最外侧百分之零点五的观测值。四个分布的中心都接近零。从流动性最高的合约到流动性最低的合约，分布逐渐变宽。
show_plotly_with_alt(
    fig,
    "Four histogram panels, one per contract, each showing the premium index in basis points with its outermost half percent of observations removed before binning. All four are centred near zero; the panels widen from the most liquid contract to the least.",
)

# %% [markdown]
# ---
#
# <a id="section-3-time-series-analysis"></a>
#
# ## 第 3 节：时间序列分析
#
# 溢价指数随市场情绪而变化。下面分析：
# 1. 长期趋势
# 2. 市场状态的变化（牛市与熊市）
# 3. 溢价指数与价格变动的相关性

# %% [markdown]
# 滚动窗口以天为单位设定，再在这里换算成观测数。该序列每八小时观测一次，如果按行数设定窗口，那么一旦观测频率改变，窗口覆盖的时长也会改变。

# %%
ROLLING_WINDOW_OBS = ROLLING_WINDOW_DAYS * PERIODS_PER_DAY

btc_bps = btc_premium.with_columns(
    (pl.col("premium_index_close") * 10000).alias("premium_bps"),
).with_columns(
    pl.col("premium_index_close")
    .rolling_mean(window_size=ROLLING_WINDOW_OBS)
    .alias("rolling_premium"),
)

# %%
# 绘制原始 8 小时溢价及其 30 天滚动均值
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=[
        "Premium index, 8h observations (bps)",
        f"{ROLLING_WINDOW_DAYS}-day rolling average (bps)",
    ],
)

fig.add_trace(
    go.Scatter(
        x=btc_bps["timestamp"].to_list(),
        y=btc_bps["premium_bps"].to_list(),
        mode="lines",
        name="8h Premium",
        line=dict(color=COLORS["copper"], width=1),
        opacity=0.6,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=btc_bps["timestamp"].to_list(),
        y=(btc_bps["rolling_premium"] * 10000).to_list(),
        mode="lines",
        name="30-Day Rolling Avg",
        line=dict(color=COLORS["negative"], width=2),
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
# 显示文字：`{DEMO_SYMBOL}` 溢价指数的原始值与滚动均值
fig.update_layout(
    height=600,
    showlegend=False,
    title=f"{DEMO_SYMBOL} premium index, raw and rolling average",
)
# 显示文字：溢价（基点）
fig.update_yaxes(title_text="Premium (bps)", row=1, col=1)
fig.update_yaxes(title_text="Premium (bps)", row=2, col=1)
# 显示文字：两幅上下排列的子图共用一条横跨六年的日期轴，各有一条零值虚线。上图以基点为单位绘出每八小时观测一次的原始溢价，数据在零附近形成一条密集带，偶尔出现大幅偏离。下图绘出其滚动均值，曲线平滑得多，在样本早期长时间高于零，随后又长时间低于零。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis across six years, each with a dashed line at zero. "
    "The upper panel plots the raw eight-hourly premium in basis points, a dense band around "
    "zero with occasional large excursions. The lower panel plots its rolling average, a much "
    "smoother line that sits above zero for a long stretch early in the sample and below it "
    "for a long stretch afterwards.",
)

# %%
# 列出实际观测到的 BTC 溢价范围，方便读者确定 y 轴的取值范围。
btc_bps_series = btc_bps["premium_bps"]
# 显示文字：BTC 溢价范围：`{btc_bps_series.min():.1f}` 至 `{btc_bps_series.max():.1f}` 基点
print(f"BTC premium range: {btc_bps_series.min():.1f} to {btc_bps_series.max():.1f} bps")

# %%
# 根据溢价识别市场状态
btc_regimes = btc_premium.with_columns(
    [
        # 按溢价水平划分市场状态
        pl.when(pl.col("premium_index_close") > NOTABLE_PREMIUM)
        .then(pl.lit("High Premium (Bullish)"))
        .when(pl.col("premium_index_close") < -NOTABLE_PREMIUM)
        .then(pl.lit("Low Premium (Bearish)"))
        .otherwise(pl.lit("Neutral"))
        .alias("regime"),
        # 用于分组的年份
        pl.col("timestamp").dt.year().alias("year"),
    ]
)

# 各年度的市场状态分布（按 8 小时周期计数，每个完整年度 ~1095 个周期）
regime_dist = (
    btc_regimes.group_by(["year", "regime"])
    .agg(pl.len().alias("periods_8h"))
    .sort(["year", "regime"])
)

regime_dist.pivot(on="regime", index="year", values="periods_8h").fill_null(0)

# %% [markdown]
# ---
#
# <a id="section-4-cross-asset-premium-comparison"></a>
#
# ## 第 4 节：跨资产溢价比较
#
# 不同加密货币的溢价变化特征有所不同：
# - **BTC/ETH**：波动率较低，溢价区间较窄
# - **山寨币**：波动率较高，溢价波动幅度较大
#
# 这些差异会影响套利机会的选择。

# %%
# 计算所有资产的溢价统计量
premium_stats = (
    premium_df.group_by("symbol")
    .agg(
        [
            pl.col("premium_index_close").mean().alias("mean_premium"),
            pl.col("premium_index_close").std().alias("std_premium"),
            pl.col("premium_index_close").min().alias("min_premium"),
            pl.col("premium_index_close").max().alias("max_premium"),
            # 溢价绝对值 > 10 基点（套利盈利阈值）的时间占比
            (pl.col("premium_index_close").abs() > NOTABLE_PREMIUM)
            .mean()
            .alias("pct_above_notable"),
        ]
    )
    .sort("std_premium", descending=True)
)

# 换算为基点以便展示
premium_stats_bps = premium_stats.with_columns(
    [
        (pl.col("mean_premium") * 10000).round(2).alias("mean_bps"),
        (pl.col("std_premium") * 10000).round(2).alias("std_bps"),
        (pl.col("min_premium") * 10000).round(2).alias("min_bps"),
        (pl.col("max_premium") * 10000).round(2).alias("max_bps"),
        (pl.col("pct_above_notable") * 100).round(1).alias("pct_above_notable"),
    ]
).select(["symbol", "mean_bps", "std_bps", "min_bps", "max_bps", "pct_above_notable"])

premium_stats_bps

# %%
# 散点图：溢价波动率与平均溢价
# 显示文字：各合约的平均溢价与溢价波动率
fig = px.scatter(
    premium_stats_bps.to_pandas(),
    x="std_bps",
    y="mean_bps",
    size="pct_above_notable",
    color="symbol",
    hover_name="symbol",
    title="Mean premium against premium volatility, by contract",
    labels={
        "std_bps": "Premium Volatility (bps)",
        "mean_bps": "Mean Premium (bps)",
        "pct_above_notable": "% of periods beyond the notable level",
    },
)

fig.update_layout(
    height=600,
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.15,
        xanchor="center",
        x=0.5,
    ),
    margin=dict(b=120),
)
# 显示文字：散点图以溢价波动率为横轴、平均溢价为纵轴，两者均以基点计。每个点代表一个合约，点的大小表示溢价绝对值超过指定阈值的频率。所有点的纵坐标都小于或等于零。各点沿波动率轴向右散布，流动性最低的合约位于最右侧。
show_plotly_with_alt(
    fig,
    "A scatter of mean premium against premium volatility, both in basis points, one marked point per contract, sized by how often the premium exceeds the notable level. Every point sits at or below zero on the vertical axis, and they spread rightwards along the volatility axis with the least liquid contracts furthest out.",
)

print("\nInterpretation:")
# 显示文字：- 右上象限：波动率高，平均溢价偏正（市场看涨的山寨币）
print("- Top-right quadrant: High volatility, positive bias (bullish altcoins)")
# 显示文字：- 气泡越大：套利机会越多（溢价绝对值经常 > 10 基点）
print("- Larger bubbles: More arbitrage opportunities (premium often > 10bps)")

# %% [markdown]
# 下方热力图限制了色阶范围。少数合约在个别月份的溢价偏离很大，如果不限制色阶，这些极端值就会决定整个色阶的范围，使其余单元格看起来都是同一种颜色。超出色阶范围的极端值列在图后，以免被图形掩盖。

# %%
monthly_premium = (
    premium_df.with_columns([pl.col("timestamp").dt.strftime("%Y-%m").alias("month")])
    .group_by(["symbol", "month"])
    .agg(pl.col("premium_index_close").mean().alias("avg_premium"))
)

# 为热力图创建透视表
heatmap_data = monthly_premium.pivot(on="month", index="symbol", values="avg_premium").sort(
    "symbol"
)

# 按时间顺序获取月份列
month_cols = sorted([c for c in heatmap_data.columns if c != "symbol"])
assets = heatmap_data["symbol"].to_list()

# 提取热力图所用的数值
z_values = heatmap_data.select(month_cols).to_numpy() * 10000  # 换算为基点

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=z_values,
        x=month_cols,
        y=assets,
        colorscale="RdBu",
        zmid=0,
        zmin=-COLOR_CLIP_BPS,
        zmax=COLOR_CLIP_BPS,
        colorbar=dict(title="Premium (bps)"),
    )
)

# 显示文字：各合约的月均溢价（已限制色阶范围）
# 显示文字：月份
fig.update_layout(
    title="Monthly average premium by contract, colour clipped",
    xaxis_title="Month",
    yaxis_title="Symbol",
    height=600,
)
# 显示文字：热力图的横轴为月份，纵轴为合约。负的平均溢价用一种颜色表示，经零值处的中性色过渡到代表正溢价的另一种颜色，色阶范围已作限制。大多数单元格接近中性色，个别行和列达到负端的饱和色。顶部几行的空白表示相应合约当时尚未上市。
show_plotly_with_alt(
    fig,
    "A heatmap with months across the horizontal axis and contracts up the vertical, shaded from one colour for negative average premium through neutral at zero to another for positive, with the scale clipped. Most cells sit close to neutral; isolated rows and columns saturate at the negative end, and the top rows are blank where a contract had not listed yet.",
)

# 列出超出色阶范围的极端值（图中以饱和色显示）
extremes = (
    monthly_premium.filter(pl.col("avg_premium").abs() * 10000 > COLOR_CLIP_BPS)
    .with_columns((pl.col("avg_premium") * 10000).round(1).alias("avg_bps"))
    .select(["symbol", "month", "avg_bps"])
    .sort("avg_bps")
)
extremes

# %% [markdown]
# ---
#
# <a id="section-5-funding-rate-estimation"></a>
#
# ## 第 5 节：估算资金费率
#
# 计算资金费率正是溢价指数的*用途*：每八小时，市场的一方向另一方支付资金费，费率由该指数算出。币安的公式为
#
# $$F = P + \operatorname{clamp}\!\left(I - P,\ -c,\ +c\right)$$
#
# 其中，$P$ 为溢价指数，$I$ 为利率，$c$ 为限幅区间的半宽。两个常量均由币安在合约条款中公布，在参数单元格中分别声明为 `INTEREST_RATE` 和 `FUNDING_CLAMP`，因此下文计算所用的数值与读者看到的一致。
#
# **限幅作用于利率与溢价之差，而非溢价本身**。这个区别会从根本上改变结果。只要 $|I - P|$ 落在限幅范围内，限幅就不起作用，表达式化简为 $F = P + (I - P) = I$，此时无论溢价处在区间内的哪个位置，资金费率都*恰好*等于利率。只有超出这个区间，溢价变化才会影响资金费率。
#
# 因此，资金费率也有自己的死区，原理与第 1 节的溢价指数相同：输入在某个区间内变化时，公式的输出固定不变。很容易将公式误读为对 $P$ 限幅，即 $\operatorname{clamp}(P) + I$。这种写法会彻底消除死区，使算出的资金费率在实际费率保持不变时仍然波动。
#
# **年化换算：** $\text{APY} = F \times 3 \times 365$，每天结算三次。
#
# <a id="pairing-an-estimate-with-its-settlement"></a>
#
# ### 将估算值与对应的结算记录配对
#
# 检验公式之前，必须先弄清溢价 K 线的时间戳代表什么。币安用 K 线的*开盘*时间作时间戳（归档数据中的 `open_time`，`data/crypto/market/download.py` 将该值直接写入 `timestamp` 列）。因此，时间戳为 00:00 的 8 小时 K 线覆盖 00:00 至 08:00，其收盘值就是这一时段结束时的溢价。交易所对这一时段的溢价取平均，用于**在 08:00** 结算资金费。
#
# 因此，时间戳为 `t` 的一行估算的是 `t + 8h` 的结算费率，而非 `t` 的费率。K 线和结算记录都落在 00:00 / 08:00 / 16:00 这组时点上，直接按原始时间戳连接，两边的行会全部匹配，也不会报错，却会把每个估算值与早一个周期的结算记录进行比较。下面将结算时间单独计算为一列，这样在连接时就必须显式指定该列。

# %%
premium_col = pl.col("premium_index_close")
btc_funding = btc_premium.with_columns(
    (premium_col + (INTEREST_RATE - premium_col).clip(-FUNDING_CLAMP, FUNDING_CLAMP)).alias(
        "est_funding_rate"
    ),
    (premium_col.clip(-FUNDING_CLAMP, FUNDING_CLAMP) + INTEREST_RATE).alias("clamp_on_premium"),
    (pl.col("timestamp") + pl.duration(hours=FUNDING_INTERVAL_HOURS)).alias("settles_at"),
).with_columns(
    (pl.col("est_funding_rate") * PERIODS_PER_DAY * 365 * 100).alias("annualized_pct"),
)

_pinned = btc_funding.filter((pl.col("est_funding_rate") - INTEREST_RATE).abs() < 1e-12).height
# 显示文字：触发限幅的周期数：`{btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height:,}`，共 `{len(btc_funding):,}` 个周期（`{100 * btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height / len(btc_funding):.1f}`%）
print(
    f"Periods where the clamp binds: "
    f"{btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height:,} of "
    f"{len(btc_funding):,} "
    f"({100 * btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height / len(btc_funding):.1f}%)"
)
# 显示文字：资金费率恰好固定在利率上的周期数：`{_pinned:,}`（`{100 * _pinned / len(btc_funding):.1f}`%）
print(
    f"Periods where funding is pinned at exactly the interest rate: {_pinned:,} "
    f"({100 * _pinned / len(btc_funding):.1f}%)"
)

# %% [markdown]
# <a id="checking-the-formula-against-what-was-actually-charged"></a>
#
# ### 用实际结算费率检验公式
#
# 估算值可以用数据验证。币安公布每个周期实际结算的资金费率，案例研究也下载并保留了这些数据，因此可以用交易所自身六年的结算数据核验公式。这样一来，“公式就是这样”便成了一个可以被证伪的判断，而这项检验也能分辨限幅的两种解读哪种正确。

# %%
realized_funding = load_funding_rates(symbols=[DEMO_SYMBOL]).select(
    "timestamp", "symbol", pl.col("funding_rate").cast(pl.Float64).alias("realized")
)

check = btc_funding.join(
    realized_funding,
    left_on=["settles_at", "symbol"],
    right_on=["timestamp", "symbol"],
    how="inner",
)
# 显示文字：同时有估算费率和实际费率的结算次数：`{len(check):,}`
print(f"Settlements with both an estimate and a realized rate: {len(check):,}")
for label, col in [
    ("clamp on (interest - premium)", "est_funding_rate"),
    ("clamp on the premium", "clamp_on_premium"),
]:
    err = (pl.col(col) - pl.col("realized")).abs()
    stats = check.select(err.mean().alias("mae"), (err < 1e-9).mean().alias("exact"))
    # 显示文字：`{label:32s}` 平均绝对误差 `{stats['mae'][0]:.6f}`   精确匹配比例 `{stats['exact'][0]:.1%}`
    print(f"  {label:32s} mean abs error {stats['mae'][0]:.6f}   exact {stats['exact'][0]:.1%}")

_realized_pinned = check.filter((pl.col("realized") - INTEREST_RATE).abs() < 1e-12).height
# 显示文字：实际资金费率恰好等于利率的结算次数：`{_realized_pinned:,}`，共 `{len(check):,}` 次（`{100 * _realized_pinned / len(check):.1f}`%）
print(
    f"Realized funding exactly at the interest rate: {_realized_pinned:,} of {len(check):,} "
    f"({100 * _realized_pinned / len(check):.1f}%)"
)

# %% [markdown]
# <a id="the-alignment-is-a-claim-too-and-the-same-data-tests-it"></a>
#
# ### 时间对齐方式也是一个假设，可用同一组数据检验
#
# 上文使用的八小时偏移量是从下载程序的处理逻辑推断出来的，并未实测。这里即使用错偏移量也不会报错，原因与直接按原始时间戳连接相同：只要偏移量是结算周期的整数倍，偏移后的时间戳就仍会落在结算时点上，几乎所有行都能匹配。区分这些偏移量的依据，是估算费率能在多大程度上跟踪与之配对的实际费率。逐一检验不同偏移量，就能从数据中看出哪一个正确，无须预先认定。

# %%
for offset in (-FUNDING_INTERVAL_HOURS, 0, FUNDING_INTERVAL_HOURS, 2 * FUNDING_INTERVAL_HOURS):
    paired = btc_funding.with_columns(
        (pl.col("timestamp") + pl.duration(hours=offset)).alias("paired_at")
    ).join(
        realized_funding,
        left_on=["paired_at", "symbol"],
        right_on=["timestamp", "symbol"],
        how="inner",
    )
    err = (pl.col("est_funding_rate") - pl.col("realized")).abs()
    stats = paired.select(
        err.mean().alias("mae"),
        (err < 1e-9).mean().alias("exact"),
        pl.corr("est_funding_rate", "realized").alias("corr"),
    )
    # 显示文字：时间戳为 t 的 K 线与 t`{offset:+3d}`h 的结算记录配对：  行数 `{len(paired):,}`   平均绝对误差 `{stats['mae'][0]:.6f}`   精确匹配比例 `{stats['exact'][0]:.1%}`   相关系数 `{stats['corr'][0]:.3f}`
    print(
        f"  bar stamped t paired with settlement t{offset:+3d}h:  rows {len(paired):,}   "
        f"mean abs error {stats['mae'][0]:.6f}   exact {stats['exact'][0]:.1%}   "
        f"correlation {stats['corr'][0]:.3f}"
    )

# %% [markdown]
# 每种偏移量都能完成连接，而且平均绝对误差非常接近，单凭误差无法判断哪种配对正确。相关系数则能给出答案：与晚一个周期的结算记录配对时，相关系数达到峰值，偏移量向两侧变化时，相关系数均下降。正是在这一配对下，估算费率与实际费率依据的是同一段八小时的溢价。错误的配对也有相关性，因为相邻结算周期的资金费率具有持续性。单独看时，这种错位显得完全合理，只有遍历不同偏移量才能将其识别出来。
#
# 配对方式确定后，公式的比较结论也就成立了：与误读的公式相比，公开公式复现交易所费率的误差小到原来的几分之一，而且只有它能复现实际分布中的点质量——超过三分之一的 BTC 实际结算费率恰好等于利率，精确到最后一位小数。若直接对溢价限幅，算出的资金费率序列中几乎不会出现这个值。
#
# 估算值与实际值很接近，但并不完全一致。这种差异有明确原因，不宜简单归为噪声。币安根据结算周期内溢价指数的时间加权平均值计算资金费率，采样频率远高于本笔记本所用的八小时 K 线。这里用 K 线收盘值近似该平均值。在本文件支持的几种近似方法中，收盘值算出的结果最接近交易所费率，K 线均值以及最高值与最低值的中点都逊于它。但收盘值终究只是近似，残差就是采用这种近似的代价。
#
# 因此，估算值足以用来分析资金费率的分布形态。有实际结算序列时，估算序列不能替代它。案例研究采用实际结算费率。

# %%
avg_funding_rate = float(btc_funding["est_funding_rate"].mean())
ann_min = float(btc_funding["annualized_pct"].min())
ann_max = float(btc_funding["annualized_pct"].max())
ann_mean = float(btc_funding["annualized_pct"].mean())
# 显示文字：BTC 资金费率估算结果分析：
print("BTC Estimated Funding Rate Analysis:")
# 显示文字：平均资金费率（每 8 小时）：`{avg_funding_rate * 100:.4f}`%
print(f"  Average funding rate (per 8h): {avg_funding_rate * 100:.4f}%")
# 显示文字：年化收益率（均值）：`{ann_mean:.1f}`%
print(f"  Annualized return (avg): {ann_mean:.1f}%")
# 显示文字：年化收益率（最大值）：`{ann_max:.1f}`%
print(f"  Annualized return (max): {ann_max:.1f}%")
# 显示文字：年化收益率（最小值）：`{ann_min:.1f}`%
print(f"  Annualized return (min): {ann_min:.1f}%")

# %% [markdown]
# <a id="the-clamp-does-not-bound-the-funding-rate"></a>
#
# ### 限幅并未限定资金费率的取值范围
#
# 人们很容易把限幅理解为给资金费率设限：每次结算时，费率最多比利率高或低五个基点，因此 APY 的上限大约是百分之几十。这是从另一个方向误读了同一公式。在死区之外，限幅项达到边界值，表达式变为 $F = P \mp c$，其中 $c$ 为限幅区间的半宽。无论溢价如何变化，资金费率都会随之变化。限幅约束的是资金费率*偏离*溢价的程度，而非资金费率本身的大小。
#
# 检验之前，值得先写出按误读公式推得的上下界，因为两者不关于零对称：$\operatorname{clamp}(P) + I$ 的取值范围从 $I - c$ 到 $I + c$，利率使这一区间的中心偏离了零。如果只用 $|F|$ 与上界比较，就会漏掉低于下界的越界情况。
#
# 实际结算序列给出了明确的答案，差距也相当大。

# %%
realized_all = load_funding_rates().select(
    "symbol", pl.col("funding_rate").cast(pl.Float64).alias("realized")
)

_supposed_floor = INTEREST_RATE - FUNDING_CLAMP
_supposed_ceiling = INTEREST_RATE + FUNDING_CLAMP
_beyond = (pl.col("realized") < _supposed_floor) | (pl.col("realized") > _supposed_ceiling)
_btc_realized = realized_all.filter(pl.col("symbol") == DEMO_SYMBOL)["realized"]
_annualize = PERIODS_PER_DAY * 365 * 100

# 显示文字：如果限幅规定了资金费率的上下界，每次结算的费率范围就会是 `{_supposed_floor:.4f}` 至 `{_supposed_ceiling:.4f}`（APY 为 `{_supposed_floor * _annualize:.1f}`% 至 `{_supposed_ceiling * _annualize:.1f}`%）
print(
    f"If the clamp bounded funding, it would run {_supposed_floor:.4f} to "
    f"{_supposed_ceiling:.4f} per settlement "
    f"({_supposed_floor * _annualize:.1f}% to {_supposed_ceiling * _annualize:.1f}% APY)"
)
# 显示文字：`{DEMO_SYMBOL}` 的实际结算资金费率范围为 `{_btc_realized.min():.4f}` 至 `{_btc_realized.max():.4f}`（APY 为 `{_btc_realized.min() * _annualize:.0f}`% 至 `{_btc_realized.max() * _annualize:.0f}`%）
print(
    f"Realized {DEMO_SYMBOL} funding actually ranges "
    f"{_btc_realized.min():.4f} to {_btc_realized.max():.4f} "
    f"({_btc_realized.min() * _annualize:.0f}% to {_btc_realized.max() * _annualize:.0f}% APY)"
)
# 显示文字：费率超出上述范围的结算占比：`{realized_all.filter(pl.col('symbol') == DEMO_SYMBOL).select(_beyond.mean()).item():.2%}`
print(
    f"  settlements outside those bounds: "
    f"{realized_all.filter(pl.col('symbol') == DEMO_SYMBOL).select(_beyond.mean()).item():.2%}"
)

realized_all.group_by("symbol").agg(
    pl.col("realized").mean().alias("mean_rate"),
    pl.col("realized").min().alias("min_observed"),
    pl.col("realized").max().alias("max_observed"),
    _beyond.mean().alias("share_outside_supposed_bounds"),
).sort("min_observed")

# %% [markdown]
# 资金费率确实有硬性限制，但这是另一套机制，允许的范围宽得多，而且各合约分别设限，并无统一限值。上表没有列出这些限值：各列给出的是每个合约实际结算过的最高和最低费率。这些极值只能从内侧约束实际执行的限值，无法据此确定限值究竟在哪里，也无法判断它在样本期内是否变动。不过，它们已足以说明这里的问题：观测到的极值早已远超限幅区间，而且不同合约的极值相差一个数量级。如果把限幅误当成费率上限，即使在流动性最高的合约上，对资金费率策略尾部风险的估计也会低至实际风险的几分之一；在交易清淡的合约上，低估程度还要大得多。

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=btc_funding["settles_at"].to_list(),
        y=btc_funding["annualized_pct"].to_list(),
        mode="lines",
        name="Annualized Funding Return",
        line=dict(color=COLORS["copper"], width=1),
    )
)

# 添加水平参考线
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_hline(y=20, line_dash="dot", line_color=COLORS["positive"], annotation_text="20% APY")
fig.add_hline(y=-20, line_dash="dot", line_color=COLORS["negative"], annotation_text="-20% APY")

y_padding = 10
# 显示文字：`{DEMO_SYMBOL}` 资金费年化收益率估算值
# 显示文字：日期
# 显示文字：年化收益率（%）
fig.update_layout(
    title=f"{DEMO_SYMBOL} estimated annualized funding return",
    xaxis_title="Date",
    yaxis_title="Annualized Return (%)",
    yaxis=dict(range=[ann_min - y_padding, ann_max + y_padding]),
    height=400,
)
# 显示文字：时间序列以百分比表示六年间估算的资金费年化收益率。零值处绘有虚线，正、负百分之二十处各有一条点状参考线。曲线围绕零波动，长时间处于两条参考线之间，也会向上下两个方向急剧波动，远远越过参考线。
show_plotly_with_alt(
    fig,
    "A time series of the estimated annualized funding return in percent across six years, with a dashed line at zero and dotted reference lines at plus and minus twenty percent. The line oscillates around zero, spending long stretches within the reference lines and spiking well beyond them in both directions.",
)

# 显示文字：资金费年化收益率范围：`{ann_min:.1f}`% 至 `{ann_max:.1f}`%
print(f"Annualized funding return range: {ann_min:.1f}% to {ann_max:.1f}%")

# %% [markdown]
# 还有一项计数，需要仔细标明统计口径。估算 APY 的绝对值超过选定阈值的结算占比，与触发限幅的结算占比是两个不同的量，两者之间的推导关系是单向的。要超过阈值，必须触发限幅，因为未触发限幅时，资金费率固定为利率，折算成年化收益率也远低于任何值得设置的阈值。反过来，触发限幅并不要求 APY 超过阈值：只要溢价与利率的距离超过限幅区间的半宽，就会触发限幅。这种情况很常见，而由此算出的 APY 通常远未达到阈值。

# %%
APY_THRESHOLD_PCT = 20
high_conviction = btc_funding.filter(pl.col("annualized_pct").abs() > APY_THRESHOLD_PCT)
_clamp_binds = btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height

# 显示文字：|APY| 超过 `{APY_THRESHOLD_PCT}`% 的结算次数：`{len(high_conviction):,}`，共 `{len(btc_funding):,}` 次（`{100 * len(high_conviction) / len(btc_funding):.1f}`%）
print(
    f"Settlements with |APY| above {APY_THRESHOLD_PCT}%: {len(high_conviction):,} of "
    f"{len(btc_funding):,} ({100 * len(high_conviction) / len(btc_funding):.1f}%)"
)
# 显示文字：触发限幅的结算次数：       `{_clamp_binds:,}`，共 `{len(btc_funding):,}` 次（`{100 * _clamp_binds / len(btc_funding):.1f}`%）
print(
    f"Settlements where the clamp binds:       {_clamp_binds:,} of {len(btc_funding):,} "
    f"({100 * _clamp_binds / len(btc_funding):.1f}%)"
)
# 显示文字：未触发限幅时，资金费率恰好为 `{INTEREST_RATE:.4f}`，即 APY 为 `{INTEREST_RATE * _annualize:.2f}`%。因此，每次超过阈值的结算都触发了限幅。反之则不成立。
print(
    f"Without a binding clamp funding is exactly {INTEREST_RATE:.4f}, or "
    f"{INTEREST_RATE * _annualize:.2f}% APY, so every settlement above the threshold is one "
    f"where the clamp binds. The converse does not hold."
)

(
    high_conviction.sort("annualized_pct", descending=True)
    .head(10)
    .select(["settles_at", "premium_index_close", "est_funding_rate", "annualized_pct"])
)

# %% [markdown]
# ---
#
# <a id="section-6-loading-this-data-elsewhere"></a>
#
# ## 第 6 节：在其他地方加载这些数据
#
# 上文均通过 `load_crypto_premium` 加载数据，本书其余部分也使用这个加载器。`ml4t-data` 包还提供了 `CryptoDataManager`，这是一个用于访问同一组文件的类接口。案例研究在既需要下载又需要读取数据时使用它。
#
# 前几节已经演示了这里涉及的操作，因此本节只说明该选用哪个入口，无须专门导入接口并打印信息来表明它存在。读取面板数据时使用 `load_crypto_premium`；如果还需要下载数据，则使用 `CryptoDataManager`。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **溢价指数不等于永续合约与现货的价差，两者的区别很重要。** 币安将冲击买价、冲击卖价分别与价格指数比较，
#    据此计算溢价指数。只要价格指数位于这两个报价之间，公式的分子就为零。
#    这个死区解释了为什么溢价指数这一列有大量观测值恰好为零，为什么流动性越低，
#    零值占比越高，也解释了为什么这些零值是有效观测值而非数据缺失。
#    `10_crypto_perps_eda` 对这三点都做了量化分析。
#
# 2. **资金费率公式对利率与溢价之差限幅，而非对溢价本身限幅。** 币安按
#    $F = P + \operatorname{clamp}(I - P)$ 结算。只要溢价与利率之差的绝对值不超过限幅半宽，
#    整个表达式就恰好等于利率。
#    因此，资金费率也有自己的死区。对流动性最高的合约而言，超过三分之一的实际结算费率
#    恰好等于利率。如果改为对溢价本身限幅，集中在这一点的概率质量就会消失，
#    估算交易所实际费率的误差也会增至数倍。上文计算了这两种结果，并用交易所公布的六年费率数据检验了各自的准确性。
#
# 3. **限幅机制并不给资金费率设上限。** 超出死区后，限幅项达到边界值，
#    资金费率随溢价变动，两者保持固定差额，因此这一机制并不限制费率本身的范围。
#    实际结算费率可达限幅机制看似隐含的上限的许多倍。
#    真正的上限按合约单独设定，在这组合约中可相差一个数量级。
#    把限幅误当成费率上限，会严重低估资金费率策略的尾部风险，
#    而尾部风险最大的合约恰恰被低估得最严重。
#
# 4. **同一个标签下有两种不同的计数。** 年化收益率（APY）绝对值超过所选阈值的结算期占比，
#    与限幅实际生效的结算期占比，是两个不同的统计量。两者的推论只在一个方向上成立：
#    超过阈值必然意味着限幅生效，但即使溢价只让 APY 发生极小变化，
#    限幅也常常已经生效。上文列出了这两个占比，
#    两者相差数十个百分点。
#
# 5. **这里明确将估算值视为近似值。** 币安根据结算期内溢价的时间加权平均值计算资金费率。
#    本笔记本使用八小时 K 线，以收盘溢价近似该平均值。
#    在现有数据支持的几种近似方法中，这种方法最准确，但仍有误差。
#    有实际结算费率序列时，应使用实际序列，案例研究也采用了这一做法。
#
# 6. **这组合约的溢价波动率相差超过一个数量级**，而且这种差异集中出现在少数时段，
#    并非一直如此：波动最大的合约之所以标准差大，主要是因为溢价曾有过几次剧烈偏离。
#    为资金费率策略选择合约，就是选择承担哪种尾部风险。
#    上文按交易对列出的统计表提供了选择依据。
#
# <a id="implications-for-the-funding-arbitrage-case-study"></a>
#
# ### 对资金费率套利案例研究的启示
#
# - **方向**：这组面板数据中，每个合约的平均溢价都为负，但几乎所有合约的平均实际资金费率
#   都*为正*。从溢价到资金费率的转换是单调的：溢价越高，资金费率就不会越低。
#   但这一转换不保留正负号：只要溢价与利率的距离不超过限幅半宽，资金费率就固定在利率水平，
#   形成一个平台，而利率为正。这个平台是否足以使均值由负转正，
#   取决于有多大比例的溢价低于平台区间，以及低出多少。答案取决于样本，不能单凭公式推出。
#   在本样本中，均值确实由负转正。判断支付方向时，应查看上方分交易对统计表中的实际资金费率列，
#   切勿根据溢价的正负号判断；两者的符号都只是这个样本窗口的特征，不是普遍规律。
# - **市场状态**：滚动平均溢价会在变号后长时间保持同一符号，因此固定阈值在一种市场状态下会触发信号，
#   在另一种状态下却从不触发。`case_studies/crypto_perps_funding/` 提供了
#   考虑市场状态的策略版本。
# - **并列值**：在流动性最低的合约中，溢价恰好为零的观测值占到三分之一。
#   因此，基于这一列构造百分位数或 z 分数特征时，所标准化的分布中
#   有大量观测值并列在同一取值上。
#
# **下一节**：`12_fx_pairs_eda` 将分析第三个交易时间接近 24/7 的市场数据集——
# 以 4 小时为间隔的 G10 外汇货币对数据，至此完成对全球市场数据的概览。
