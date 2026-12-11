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
# <a id="nasdaq-100-minute-bars---exploratory-data-analysis"></a>
#
# # 纳斯达克 100 指数成分股分钟柱线：探索性数据分析
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 全面探索 AlgoSeek TAQ 分钟柱线数据集。普通 OHLCV 仅给出开高低收与成交量，而这些柱线有 61 个预先计算的列，记录每分钟的报价变化、成交执行、主动方行为和流动性状况。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 用标准加载器载入并验证 TAQ 分钟柱线。
# - 理解数据模式，区分源于报价和源于成交的列。
# - 解释空值模式，理解没有成交的柱线是正常现象。
# - 分析按成交位置分组的字段，衡量主动方行为。
# - 解读压力和价格跳动方向指标。
# - 区分交易所内成交量与经 FINRA 报告的场外成交。
# - 将买卖价差的变化与流动性状况联系起来。
#
# <a id="dataset-overview"></a>
#
# ## 数据集概况
#
# | 属性 | 值 |
# |-----------|-------|
# | **来源** | AlgoSeek TAQ 分钟柱线 |
# | **覆盖** | 纳斯达克 100 指数成分股 |
# | **时期** | 2020–2021 |
# | **频率** | 1 分钟柱线，美东时间 04:00–20:00 连续记录 |
# | **列数** | 61 个预先计算的微观结构字段 |
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.2《现代市场行情源的结构》中 AlgoSeek 分钟柱线条目：61 个预先计算的微观结构字段可供第 7 章的特征工程使用。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - AlgoSeek TAQ 分钟柱线以 Hive 分区方式保存在 `data/equities/nasdaq100/minute_bars/year=YYYY/month=MM.parquet` 下，通过 `load_nasdaq100_bars` 载入。
# - 配套笔记本 `11_algoseek_taq_eda` 研究这些柱线所汇总的底层逐笔事件流。

# %%
# 中文说明
# 纳斯达克 100 分钟柱线的探索性数据分析：了解 AlgoSeek TAQ 的分钟微观结构字段。
"""NASDAQ-100 Minute Bars EDA — exploring AlgoSeek TAQ minute bar microstructure fields."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_nasdaq100_bars
from utils.data_quality import check_ohlc_invariants, describe_coverage, null_rate, per_asset_stats
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
# 总是限制数据量，以免内存耗尽。完整的纳斯达克 100 数据约有 50M 行。
MAX_SYMBOLS = 10
END_DATE = "2020-12-31"

# %%
# 按市值选择排名前 N 的股票。
_ALL_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "GOOG", "AVGO", "COST"]
SAMPLE_TICKERS = _ALL_TICKERS[:MAX_SYMBOLS]

print(f"Tickers: {len(SAMPLE_TICKERS)}")

# %% [markdown]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 载入与初步检查
#
# 纳斯达克 100 指数成分股的分钟柱线存于按 Hive 分区的 Parquet 文件：
# `equities/nasdaq100/minute_bars/year={YYYY}/month={MM}.parquet`

# %% [markdown]
# 这里只载入几只股票一年的数据。完整数据集覆盖一百只股票、两年、每分钟六十一列，共数千万行，超出普通笔记本电脑的内存容量。本例是为了了解数据模式和各字段的分布形态，无需读入全表。

# %%
df = load_nasdaq100_bars(
    symbols=SAMPLE_TICKERS,
    start_date="2020-01-01",
    end_date=END_DATE,
    include_microstructure=True,
)

# 显示文字：=== 纳斯达克 100 指数成分股分钟柱线 ===
print("=== NASDAQ-100 Minute Bars ===")
print(f"Shape: {df.shape}")
print(f"Symbols: {df['symbol'].n_unique()}")
# 显示文字：内存：`{df.estimated_size('mb'):.1f}` MB
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %% [markdown]
# <a id="schema-overview"></a>
#
# ### 数据模式概览
#
# TAQ 分钟柱线含 61 列，可按所衡量的市场机制分为不同字段组。

# %%
# 完整数据模式。
# 显示文字：=== 数据模式（全部 61 列）===
print("\n=== Schema (All 61 Columns) ===")
for i, (col, dtype) in enumerate(df.schema.items()):
    print(f"  {i + 1:2d}. {col}: {dtype}")

# %% [markdown]
# <a id="column-families"></a>
#
# ### 字段分组
#
# 按所衡量的内容，可将 61 列归为 7 组：
#
# | 字段组 | 列 | 衡量什么 |
# |--------|---------|-------------------|
# | **标识符** | date, symbol, time, timestamp | 行键 |
# | **报价 OHLC** | open/high/low/close_bid/ask_price/size/time | NBBO 动态 |
# | **成交 OHLC** | first/high/low/last_trade_price/size/time | 实际成交 |
# | **价差** | min_spread, max_spread | 买卖价差的范围 |
# | **成交量** | volume, finra_volume, total_trades | 交易所内与场外成交 |
# | **成交位置分组** | trade_at_bid/mid/ask, trade_at_cross | 主动方方向 |
# | **压力** | trade_to_mid_vol_weight, uptick/downtick_volume | 方向性强度 |

# %%
# 字段分组：报价的开高低收。
COLUMN_FAMILIES = {
    "Identifiers": ["date", "symbol", "time", "timestamp", "year", "month"],
    "Quote OHLC (Prices)": [
        "open_bid_price",
        "open_ask_price",
        "high_bid_price",
        "high_ask_price",
        "low_bid_price",
        "low_ask_price",
        "close_bid_price",
        "close_ask_price",
    ],
    "Quote OHLC (Sizes)": [
        "open_bid_size",
        "open_ask_size",
        "high_bid_size",
        "high_ask_size",
        "low_bid_size",
        "low_ask_size",
        "close_bid_size",
        "close_ask_size",
    ],
    "Quote OHLC (Times)": [
        "open_bar_time",
        "high_bid_time",
        "high_ask_time",
        "low_bid_time",
        "low_ask_time",
        "close_bar_time",
    ],
}

# %%
# 字段分组：成交的开高低收。
COLUMN_FAMILIES.update(
    {
        "Trade OHLC": [
            "first_trade_price",
            "first_trade_size",
            "first_trade_time",
            "high_trade_price",
            "high_trade_size",
            "high_trade_time",
            "low_trade_price",
            "low_trade_size",
            "low_trade_time",
            "last_trade_price",
            "last_trade_size",
            "last_trade_time",
        ],
        "Spread": ["min_spread", "max_spread"],
        "Volume": ["volume", "finra_volume", "total_trades", "cancel_size"],
    }
)

# %%
# 字段分组：订单流与压力指标。
COLUMN_FAMILIES.update(
    {
        "Trade Buckets": [
            "trade_at_bid",
            "trade_at_bid_mid",
            "trade_at_mid",
            "trade_at_mid_ask",
            "trade_at_ask",
            "trade_at_cross",
        ],
        "Tick Direction": [
            "uptick_volume",
            "downtick_volume",
            "repeat_uptick_volume",
            "repeat_downtick_volume",
            "unknown_tick_volume",
        ],
        "Pressure & VWAP": [
            "vwap",
            "finra_vwap",
            "trade_to_mid_vol_weight",
            "trade_to_mid_vol_weight_rel",
            "time_weight_bid",
            "time_weight_ask",
        ],
        "Quote Count": ["nbbo_quote_count"],
    }
)

# %%
# 显示文字：=== 字段分组 ===
print("\n=== Column Families ===")
for family, cols in COLUMN_FAMILIES.items():
    available = [c for c in cols if c in df.columns]
    print(f"  {family}: {len(available)}/{len(cols)} columns")

# %% [markdown]
# <a id="2-coverage-summary"></a>
#
# ## 2. 数据覆盖概览
#
# TAQ 分钟柱线是**连续的**：美东时间 04:00 至 20:00，每分钟都有一行，即使期间没有成交。逐笔数据则只在事件发生时才新增一行。

# %%
# 总体覆盖情况。
cov = describe_coverage(df, time_col="timestamp", asset_col="symbol")
print("=== Coverage ===")
# 显示文字：总行数：`{cov['rows']:,}`
print(f"  Total rows: {cov['rows']:,}")
print(f"  Symbols: {cov['assets']}")
# 显示文字：时间范围：`{cov['time_min']}` 至 `{cov['time_max']}`
print(f"  Time range: {cov['time_min']} to {cov['time_max']}")
# 显示文字：不同时间戳数：`{cov['unique_times']:,}`
print(f"  Unique timestamps: {cov['unique_times']:,}")

# %%
# 按证券统计。
symbol_stats = per_asset_stats(
    df,
    time_col="timestamp",
    asset_col="symbol",
    price_col="last_trade_price",
    volume_col="volume",
)

print("\nPer-Symbol Statistics:")
print(symbol_stats)

# %% [markdown]
# 柱线涵盖延长交易时段：盘前自 04:00 起，常规时段为 09:30 至 16:00，盘后延续至 20:00，均为美东时间。三个时段的行为差异相当大，跨时段计算的统计量会混合三种市场状态。首先应看柱线在三个时段如何分布。

# %%
df_hours = df.with_columns(pl.col("timestamp").dt.hour().alias("hour"))

hours_dist = (
    df_hours.group_by("hour")
    .agg(pl.len().alias("bars"), pl.col("volume").sum().alias("total_volume"))
    .sort("hour")
)

# 显示文字：=== 按小时统计的柱线（样本）===
print("\n=== Bars by Hour (Sample) ===")
print(hours_dist.filter(pl.col("hour").is_in([4, 9, 10, 12, 15, 16, 19])))

# %% [markdown]
# <a id="3-null-patterns-semantic-not-errors"></a>
#
# ## 3. 空值有其含义
#
# TAQ 分钟柱线中，两类字段的空值含义不同：
#
# | 字段类型 | 何时为空 | 含义 |
# |-------------|-----------|---------|
# | **报价字段** | 很少 | 没有报价活动，极少见 |
# | **成交字段** | 经常 | 该分钟内没有成交 |
#
# 成交字段为空准确表示“这一分钟没有交易活动”，并非丢失数据。这在延长交易时段及流动性较弱的证券上十分常见。

# %%
# 按字段组计算空值率。
quote_cols = ["open_bid_price", "close_ask_price", "min_spread", "max_spread"]
trade_cols = ["first_trade_price", "last_trade_price", "vwap", "trade_to_mid_vol_weight"]

# 显示文字：=== 报价字段空值率（应约为 0%）===
print("=== Null Rates: Quote Fields (Should Be ~0%) ===")
quote_nulls = null_rate(df, [c for c in quote_cols if c in df.columns])
for row in quote_nulls.iter_rows(named=True):
    print(f"  {row['column']}: {row['null_pct']:.2f}%")

# 显示文字：=== 成交字段空值率（计入延长时段时预计约 20%）===
print("\n=== Null Rates: Trade Fields (Expected ~20% with extended hours) ===")
trade_nulls = null_rate(df, [c for c in trade_cols if c in df.columns])
for row in trade_nulls.iter_rows(named=True):
    print(f"  {row['column']}: {row['null_pct']:.1f}%")

# 显示文字：说明：成交字段为空表示该柱线内没有成交，属于正常情况。
print("\nNote: Trade field nulls indicate bars with no trades (normal, not errors)")

# %%
# 按交易时段计算空值率。
df_sessions = df.with_columns(
    pl.when(pl.col("timestamp").dt.hour() < 9)
    .then(pl.lit("Pre-market"))
    .when(
        (pl.col("timestamp").dt.hour() >= 9)
        & ((pl.col("timestamp").dt.hour() > 9) | (pl.col("timestamp").dt.minute() >= 30))
        & (pl.col("timestamp").dt.hour() < 16)
    )
    .then(pl.lit("Regular"))
    .otherwise(pl.lit("Post-market"))
    .alias("session")
)

session_order = ["Pre-market", "Regular", "Post-market"]
session_nulls = (
    df_sessions.group_by("session")
    .agg(
        pl.len().alias("bars"),
        pl.col("last_trade_price").is_null().mean().alias("null_rate"),
    )
    .with_columns(pl.col("session").cast(pl.Enum(session_order)))
    .sort("session")
)

# %% [markdown]
# 无成交柱线的占比是交易时段的一个鲜明特征：延长时段多数分钟没有成交，而常规时段几乎每分钟都有成交。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
sessions = session_nulls["session"].to_list()
null_pct = (session_nulls["null_rate"] * 100).to_numpy()
bars = ax.bar(sessions, null_pct, color=COLORS["slate"])
bars[null_pct.argmax()].set_color(COLORS["amber"])
for x, v in zip(sessions, null_pct):
    ax.text(x, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=COLORS["neutral"])
# 显示文字：无成交柱线占比（%）
ax.set_ylabel("Bars with no trade (%)")
# 显示文字：交易时段
ax.set_xlabel("Trading session")
ax.set_ylim(0, 100)
# 显示文字：各交易时段无成交分钟柱线占比
# 显示文字：各时段最后一笔成交价为空的分钟柱线占比
add_message_title(
    ax,
    "Share of minute bars with no trade, by trading session",
    subtitle="Share of minute bars with a null last trade price, by session",
)
# 显示文字：柱状图中，盘前、常规时段、盘后各对应一根柱；柱高为该时段没有成交价的分钟占比。每根柱标明数值，最大值单独突出。
show_with_alt(
    fig,
    "A bar chart with one bar per trading session - pre-market, regular hours and post-market - giving the percentage of minute bars in that session with no trade price, each bar labelled with its value and the largest highlighted.",
)

# %% [markdown]
# <a id="4-data-quality-ohlc-invariants"></a>
#
# ## 4. 数据质量：OHLC 必须满足的关系
#
# 对成交价格，最高价 ≥ 最低价，最高价 ≥ 开盘价及收盘价，最低价 ≤ 开盘价及收盘价。

# %%
# 检查成交价格的开高低收关系。
invariants = check_ohlc_invariants(
    df,
    open_col="first_trade_price",
    high_col="high_trade_price",
    low_col="low_trade_price",
    close_col="last_trade_price",
    volume_col="volume",
)

# 显示文字：=== OHLC 必须满足的关系（成交价）===
print("=== OHLC Invariants (Trade Prices) ===")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown]
# <a id="5-quote-ohlc-nbbo-dynamics"></a>
#
# ## 5. 报价 OHLC：NBBO 动态
#
# 报价字段记录关键时刻的全美最优买卖报价（NBBO）：
#
# | 字段模式 | 含义 |
# |--------------|---------|
# | `open_bid/ask_price` | 柱线开始时的 NBBO；如无变化，沿用此前报价 |
# | `high_bid/ask_price` | 柱线期间出现的最高买价／卖价 |
# | `low_bid/ask_price` | 柱线期间出现的最低买价／卖价 |
# | `close_bid/ask_price` | 柱线结束时的 NBBO |
#
# 由于 NBBO 会沿用最近一次报价，报价始终有定义，因此这些报价字段**不会为空**。

# %%
# 报价价格统计。
quote_stats = df.select(
    [
        pl.col("open_bid_price").mean().alias("avg_bid"),
        pl.col("open_ask_price").mean().alias("avg_ask"),
        (pl.col("open_ask_price") - pl.col("open_bid_price")).mean().alias("avg_spread"),
        pl.col("open_bid_size").mean().alias("avg_bid_size"),
        pl.col("open_ask_size").mean().alias("avg_ask_size"),
    ]
)

# 显示文字：=== 报价统计 ===
print("=== Quote Statistics ===")
print(quote_stats)

# %%
# 计算报价中点及以基点表示的价差。
df = df.with_columns(
    ((pl.col("open_bid_price") + pl.col("open_ask_price")) / 2).alias("mid_price"),
)
df = df.with_columns(
    pl.when(pl.col("mid_price") > 0)
    .then((pl.col("open_ask_price") - pl.col("open_bid_price")) / pl.col("mid_price") * 10_000)
    .otherwise(None)
    .alias("spread_bps"),
)

# %% [markdown]
# 价差分布呈厚尾：多数分钟只有几个基点，但流动性较弱的延长时段会拉出长尾。因此比起直方图，经验累积分布函数（ECDF）更易读。

# %%
spread = df.select(pl.col("spread_bps").drop_nulls().drop_nans()).to_series().to_numpy()
p99 = np.quantile(spread, 0.99)
spread_sorted = np.sort(spread)
ecdf = np.arange(1, len(spread_sorted) + 1) / len(spread_sorted)
median = float(np.median(spread))

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(spread_sorted, ecdf, color=COLORS["blue"], linewidth=1.5)
ax.axvline(median, color=COLORS["neutral"], linestyle="--", linewidth=1)
# 显示文字：中位数 `{median:.1f}` 基点
ax.text(median, 0.05, f"median {median:.1f} bps", color=COLORS["neutral"], fontsize=9)
ax.set_xlim(0, p99)
# 显示文字：报价价差（基点）
ax.set_xlabel("Quoted spread (bps)")
# 显示文字：柱线累计占比
ax.set_ylabel("Cumulative share of bars")
# 显示文字：分钟柱线的报价价差分布
# 显示文字：报价价差的经验累积分布，横轴截至第 99 百分位
add_message_title(
    ax,
    "Distribution of the quoted spread across minute bars",
    subtitle="Empirical CDF of quoted spread; x-axis clipped at the 99th percentile",
)
# 显示文字：以基点计的报价价差累积分布曲线，自零上升至一。横轴截至第九十九百分位，便于看清分布主体。
show_with_alt(
    fig,
    "A cumulative distribution curve of the quoted spread in basis points, rising from zero to one, with the horizontal axis clipped at the ninety-ninth percentile so the bulk of the distribution is legible.",
)

# %% [markdown]
# <a id="6-trade-ohlc-actual-executions"></a>
#
# ## 6. 成交 OHLC：实际执行价格
#
# 成交字段记录真正发生的交易，其数值可能与报价不同：
#
# | 字段 | 含义 |
# |-------|---------|
# | `first_trade_price/size/time` | 该分钟内的第一笔成交 |
# | `high_trade_price/size/time` | 以最高价达成的成交 |
# | `low_trade_price/size/time` | 以最低价达成的成交 |
# | `last_trade_price/size/time` | 该分钟内最后一笔成交 |
#
# 柱线内没有成交时，成交字段**为空**。这在延长时段十分常见。

# %%
# 成交统计，仅使用非空值。
trade_stats = df.filter(pl.col("last_trade_price").is_not_null()).select(
    [
        pl.col("first_trade_price").mean().alias("avg_open"),
        pl.col("high_trade_price").mean().alias("avg_high"),
        pl.col("low_trade_price").mean().alias("avg_low"),
        pl.col("last_trade_price").mean().alias("avg_close"),
        pl.col("first_trade_size").mean().alias("avg_first_size"),
        pl.col("last_trade_size").mean().alias("avg_last_size"),
    ]
)

# 显示文字：=== 成交统计（有成交的柱线）===
print("=== Trade Statistics (Bars With Trades) ===")
print(trade_stats)

# %%
# 比较成交价与报价中点。
df = df.with_columns(
    pl.when(pl.col("last_trade_price").is_not_null() & (pl.col("mid_price") > 0))
    .then((pl.col("last_trade_price") - pl.col("mid_price")) / pl.col("mid_price") * 10_000)
    .otherwise(None)
    .alias("last_trade_vs_mid_bps"),
)

# 显示文字：=== 最后一笔成交价相对报价中点的差异（基点）===
print("\n=== Last Trade vs Midpoint (bps) ===")
print(
    df.filter(pl.col("last_trade_vs_mid_bps").is_not_null()).select(
        pl.col("last_trade_vs_mid_bps").quantile(0.01).alias("p1"),
        pl.col("last_trade_vs_mid_bps").quantile(0.25).alias("q25"),
        pl.col("last_trade_vs_mid_bps").median().alias("median"),
        pl.col("last_trade_vs_mid_bps").quantile(0.75).alias("q75"),
        pl.col("last_trade_vs_mid_bps").quantile(0.99).alias("p99"),
    )
)

# %% [markdown]
# <a id="7-trade-buckets-aggressor-direction"></a>
#
# ## 7. 按成交位置分组：判断主动方
#
# 以成交当时的 NBBO 为基准，按实际执行价格对每笔成交分组：
#
# | 分组 | 所处位置 | 所示信息 |
# |--------|----------|--------|
# | `trade_at_bid` | 不高于最优买价 | **卖方主动**，打到买盘 |
# | `trade_at_bid_mid` | 买价与中点之间 | 卖方获得价格改善 |
# | `trade_at_mid` | 恰好在中点 | 中性／配对成交 |
# | `trade_at_mid_ask` | 中点与卖价之间 | 买方获得价格改善 |
# | `trade_at_ask` | 不低于最优卖价 | **买方主动**，吃掉卖盘 |
# | `trade_at_cross` | 买卖报价交叉或锁定 | 异常情形，计算不平衡时排除 |
#
# <a id="why-this-matters"></a>
#
# ### 为什么值得关注
#
# **主动方**是愿意跨越价差以便立即成交的一方。跟踪主动订单流有助于识别**知情和非知情订单流的行为特征**：
#
# - **trade_at_ask 较高**：买方更主动，表现为向上压力。
# - **trade_at_bid 较高**：卖方更主动，表现为向下压力。
#
# > **价格改善**：卖方若在买价与中点之间成交，其所得高于买价；买方若在中点与卖价之间成交，支付金额低于卖价。这往往意味着场外撮合或隐蔽流动性。
#
# `trade_at_cross` 一组对应买价 ≥ 卖价的锁定或交叉盘口。此时主动方向没有定义，计算不平衡时排除这一组。

# %%
# 按成交位置分组的统计量。
bucket_cols = [
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
    "trade_at_cross",
]
available_buckets = [c for c in bucket_cols if c in df.columns]

if available_buckets:
    bucket_stats = df.select([pl.col(c).sum().alias(c) for c in available_buckets])
    total = sum(bucket_stats.row(0))
    bucket_pct = {c: 100 * bucket_stats[c][0] / total for c in available_buckets}

# %% [markdown]
# 从卖方主动（在买价成交）依次绘至买方主动（在卖价成交），就能看到成交量在价差内如何分布。中点两侧近似对称是基准；持续偏向买价或卖价才可能形成可交易信号。

# %%
order = ["trade_at_bid", "trade_at_bid_mid", "trade_at_mid", "trade_at_mid_ask", "trade_at_ask"]
order = [c for c in order if c in bucket_pct]
labels = [c.replace("trade_at_", "").replace("_", "-") for c in order]
values = [bucket_pct[c] for c in order]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
colors = [
    COLORS["negative"],
    COLORS["copper"],
    COLORS["neutral"],
    COLORS["amber"],
    COLORS["positive"],
]
ax.barh(labels, values, color=colors[: len(order)])
for y, v in enumerate(values):
    ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=9, color=COLORS["neutral"])
# 显示文字：占已分类成交量的比例（%）
ax.set_xlabel("Share of classified trade volume (%)")
# 显示文字：相对于 NBBO 的成交位置
ax.set_ylabel("Execution location vs NBBO")
ax.invert_yaxis()
# 显示文字：按成交价相对当时报价的位置拆分成交量
# 显示文字：成交位置从卖方主动（买价）排至买方主动（卖价）
add_message_title(
    ax,
    "Traded volume by where the trade printed relative to the quote",
    subtitle="Aggressor buckets ordered seller-aggressive (bid) to buyer-aggressive (ask)",
)
# 显示文字：水平柱状图按成交价相对当时报价的位置统计成交量。依次从最优买价的卖方主动成交，经过中点，排列至最优卖价的买方主动成交。
show_with_alt(
    fig,
    "A horizontal bar chart of traded volume by execution location relative to the prevailing quote, ordered from seller-aggressive at the bid through the midpoint to buyer-aggressive at the ask.",
)

# %% [markdown]
# <a id="order-flow-imbalance"></a>
#
# ### 订单流不平衡
#
# 将主动买入和主动卖出各组的成交量合并为一个带符号的比值，即订单流不平衡：
#
# $$\text{OFI} = \frac{V_\text{buy} - V_\text{sell}}{V_\text{buy} + V_\text{sell}}$$
#
# 其中 $V_\text{buy}$ 是在中点或更高价格成交的量，$V_\text{sell}$ 是在中点或更低价格成交的量。OFI 从 $-1$（全部卖方主动）到 $+1$（全部买方主动）。

# %%
# 计算订单流不平衡（OFI）。
if all(
    c in df.columns
    for c in ["trade_at_bid", "trade_at_bid_mid", "trade_at_ask", "trade_at_mid_ask"]
):
    df = df.with_columns(
        (pl.col("trade_at_ask") + pl.col("trade_at_mid_ask")).alias("buy_aggressor"),
        (pl.col("trade_at_bid") + pl.col("trade_at_bid_mid")).alias("sell_aggressor"),
    )
    df = df.with_columns(
        pl.when((pl.col("buy_aggressor") + pl.col("sell_aggressor")) > 0)
        .then(
            (pl.col("buy_aggressor") - pl.col("sell_aggressor"))
            / (pl.col("buy_aggressor") + pl.col("sell_aggressor"))
        )
        .otherwise(0.0)
        .alias("order_flow_imbalance"),
    )

    # 显示文字：=== 订单流不平衡（OFI）===
    print("=== Order Flow Imbalance (OFI) ===")
    print(
        df.select(
            pl.col("order_flow_imbalance").mean().alias("mean"),
            pl.col("order_flow_imbalance").std().alias("std"),
            pl.col("order_flow_imbalance").quantile(0.25).alias("q25"),
            pl.col("order_flow_imbalance").quantile(0.75).alias("q75"),
        )
    )

# %% [markdown]
# <a id="two-readings-of-the-same-number"></a>
#
# ### 同一数值的两种解读
#
# 对于持续的单边订单流，两种常见解释给出的价格走向恰好相反。两种解释都必须以上文观察到的分布为基础。
#
# **动量解释**认为，主动方持续失衡，是因为知情交易者正在逐步执行一笔订单。在订单执行期间，价格会继续沿订单流的方向移动。
#
# **反转解释**认为，同样的不平衡反映了流动性需求。一旦需求消退，为获得成交而作出的价格让步就会回吐，因此极端订单流预示着价格将向订单流的反方向变动。
#
# 区分这两种解释，要看不平衡的时间尺度和极端程度，单看正负号无法判断。哪种解释适用是一个需要实证检验的问题，本笔记本未给出定论。若需设定阈值，应从该证券实际观测到的订单流不平衡分布中取一个百分位数。随手挑一个看起来整齐的数值缺乏这样的依据，因为同一数值对于交易活跃的证券和交易清淡的证券有不同的含义。

# %% [markdown]
# <a id="8-tick-direction-trade-level-momentum"></a>
#
# ## 8. 价格跳动方向：逐笔成交动量
#
# 跳动方向跟踪每次成交时价格怎样变化：
#
# | 字段 | 含义 |
# |-------|---------|
# | `uptick_volume` | 成交价高于上笔成交价的股数 |
# | `downtick_volume` | 成交价低于上笔成交价的股数 |
# | `repeat_uptick_volume` | 价格上跳后，继续以同价成交的股数 |
# | `repeat_downtick_volume` | 价格下跳后，继续以同价成交的股数 |
# | `unknown_tick_volume` | 当天第一笔成交，没有前一笔供比较 |
#
# <a id="why-this-matters"></a>
#
# ### 为什么值得关注
#
# 跳动方向记录一笔成交价相对前一笔的位置，衡量的是价格变化序列，而非哪一方主动跨越价差。
#
# 下方比率的计算让同价成交继承上一次非零跳动的方向。例如价格上跳后仍以同价交易的量，会归入上涨。这是标准约定，却也意味着该比率不是“价格确实上涨时成交的股数占比”。假设某根柱线内有一股在上跳价成交，随后一百股同价成交，再有十股在下跳价成交；这样算出的上涨占比远过一半，尽管在下降价格上成交的实际股数多过上升价格上的股数。
#
# 这与按主动方向统计股数的订单流不平衡是两个不同的量。两者常常一致，但未必如此：一笔大买单逐档向上扫过多个价位会产生上跳；若完全在一个挂单价位成交，就不会产生上跳。值得研究的恰是两者分歧的情形。

# %%
tick_cols = ["uptick_volume", "downtick_volume", "repeat_uptick_volume", "repeat_downtick_volume"]
if all(c in df.columns for c in tick_cols):
    df = df.with_columns(
        (
            pl.col("uptick_volume")
            + pl.col("repeat_uptick_volume")
            - pl.col("downtick_volume")
            - pl.col("repeat_downtick_volume")
        ).alias("net_uptick_volume"),
    )
    df = df.with_columns(
        pl.when(
            (
                pl.col("uptick_volume")
                + pl.col("downtick_volume")
                + pl.col("repeat_uptick_volume")
                + pl.col("repeat_downtick_volume")
            )
            > 0
        )
        .then(
            (pl.col("uptick_volume") + pl.col("repeat_uptick_volume"))
            / (
                pl.col("uptick_volume")
                + pl.col("downtick_volume")
                + pl.col("repeat_uptick_volume")
                + pl.col("repeat_downtick_volume")
            )
        )
        .otherwise(0.5)
        .alias("uptick_ratio"),
    )

    # 显示文字：=== 价格跳动方向统计 ===
    print("=== Tick Direction Statistics ===")
    print(
        df.select(
            pl.col("uptick_ratio").mean().alias("avg_uptick_ratio"),
            pl.col("uptick_ratio").std().alias("std_uptick_ratio"),
            pl.col("net_uptick_volume").mean().alias("avg_net_uptick"),
        )
    )

# %% [markdown]
# <a id="9-pressure-indicators-directional-intensity"></a>
#
# ## 9. 压力指标：方向性强度
#
# 压力字段衡量成交价离报价中点有多远：
#
# | 字段 | 公式 | 单位 |
# |-------|---------|-------|
# | `trade_to_mid_vol_weight` | Σ(trade_price - mid) × volume / Σ volume | 美元 |
# | `trade_to_mid_vol_weight_rel` | 同上，再除以价差归一化 | 无量纲 |
#
# <a id="why-this-matters"></a>
#
# ### 为什么值得关注
#
# - **压力为正**：成交价高于中点，表示买压。
# - **压力为负**：成交价低于中点，表示卖压。
#
# **相对**指标除以买卖价差，可以跨股票比较：距中点一美分，在两美分价差中很激进，在二十美分价差中则很平常。所除的距离最多为半个价差，所以按此尺度，中点为零，卖价为正二分之一，买价为负二分之一。四分之一表示平均成交价位于中点到卖价的一半处。
#
# OFI 按分组统计股数，而压力衡量价格冲击的**幅度**，即交易者把价格推离公允价值的力度。

# %%
pressure_cols = ["trade_to_mid_vol_weight", "trade_to_mid_vol_weight_rel"]
if all(c in df.columns for c in pressure_cols):
    # 显示文字：=== 压力指标统计 ===
    print("=== Pressure Indicator Statistics ===")
    print(
        df.filter(pl.col("trade_to_mid_vol_weight_rel").is_not_null()).select(
            pl.col("trade_to_mid_vol_weight").mean().alias("avg_absolute"),
            pl.col("trade_to_mid_vol_weight_rel").mean().alias("avg_relative"),
            pl.col("trade_to_mid_vol_weight_rel").std().alias("std_relative"),
            pl.col("trade_to_mid_vol_weight_rel").quantile(0.10).alias("q10"),
            pl.col("trade_to_mid_vol_weight_rel").quantile(0.90).alias("q90"),
        )
    )

# %% [markdown]
# <a id="10-volume-exchange-vs-off-exchange-finra"></a>
#
# ## 10. 成交量：交易所内与场外（FINRA）
#
# 成交量分为公开报价交易所和场外场所两类：
#
# | 字段 | 来源 | 说明 |
# |-------|--------|-------------|
# | `volume` | 公开报价交易所 | NYSE、NASDAQ、BATS 等 |
# | `finra_volume` | 场外 | 暗池、内部撮合商、OTC |
# | `total_trades` | 全部 | 该柱线的成交笔数 |
#
# **总成交量 = volume + finra_volume**
#
# > **数据口径**：FINRA 的成交报告设施（TRF）收集场外交易报告，包括暗池、内部撮合商及 OTC 成交。这些交易被纳入合并成交记录，实际执行地点却在公开报价交易所之外。
#
# <a id="why-this-matters"></a>
#
# ### 为什么值得关注
#
# 报告设施的成交占比说明该柱线有多少成交量没有在公开报价交易所执行。两种大不相同的订单流都会进入这一项：机构为了避免暴露订单量而转入暗池，散户订单则可能由批发做市商内部撮合。两者都会推高场外占比，原因却相反，单凭占比无法区分。
#
# 这条序列更适合用来辨认变化。某根柱线的场外占比若显著偏离自身近期水平，说明订单路由发生了变化。即使不知道是哪种订单流引起，也值得将这种变化作为分析条件。只根据水平高低就贴上“机构”或“散户”标签，超出了该指标所能说明的范围。

# %%
if "finra_volume" in df.columns:
    df = df.with_columns(
        (pl.col("volume") + pl.col("finra_volume")).alias("total_volume"),
    )
    df = df.with_columns(
        pl.when(pl.col("total_volume") > 0)
        .then(pl.col("finra_volume") / pl.col("total_volume"))
        .otherwise(0.0)
        .alias("finra_share"),
    )

    # 显示文字：=== 成交量统计 ===
    print("=== Volume Statistics ===")
    print(
        df.select(
            pl.col("volume").sum().alias("exchange_volume"),
            pl.col("finra_volume").sum().alias("finra_volume"),
            pl.col("total_volume").sum().alias("total_volume"),
            (pl.col("finra_volume").sum() / pl.col("total_volume").sum()).alias("finra_share"),
        )
    )
    # 第 14 节绘制 FINRA 成交占比的日内形态。

# %% [markdown]
# <a id="11-spread-liquidity-conditions"></a>
#
# ## 11. 价差：流动性状况
#
# 价差字段记录买卖价差的动态：
#
# | 字段 | 含义 | 说明 |
# |-------|---------|------|
# | `min_spread` | 柱线内最小价差 | **0 = 锁定或交叉盘口** |
# | `max_spread` | 柱线内最大价差 | 扩大时提示压力 |
#
# **min_spread = 0 是异常状况标志**，不能解释为“免费流动性”。它表示市场承压，出现了买价 ≥ 卖价的锁定或交叉盘口。

# %%
if "min_spread" in df.columns:
    # 价差统计。
    # 显示文字：=== 价差统计 ===
    print("=== Spread Statistics ===")
    print(
        df.select(
            pl.col("min_spread").mean().alias("avg_min_spread"),
            pl.col("max_spread").mean().alias("avg_max_spread"),
            (pl.col("min_spread") == 0).mean().alias("locked_market_rate"),
        )
    )
    # 第 14 节绘制日内价差曲线。

# %% [markdown]
# <a id="12-vwap-and-time-weighted-prices"></a>
#
# ## 12. VWAP 与时间加权价格
#
# | 字段 | 含义 |
# |-------|---------|
# | `vwap` | 交易所内成交的成交量加权平均价格（VWAP） |
# | `finra_vwap` | 场外成交的 VWAP |
# | `time_weight_bid` | 时间加权平均买价 |
# | `time_weight_ask` | 时间加权平均卖价 |

# %%
vwap_cols = ["vwap", "finra_vwap", "time_weight_bid", "time_weight_ask"]
available_vwap = [c for c in vwap_cols if c in df.columns]

if available_vwap:
    # 显示文字：=== VWAP 与时间加权价格 ===
    print("=== VWAP and Time-Weighted Prices ===")
    for col in available_vwap:
        non_null = df.filter(pl.col(col).is_not_null())
        if len(non_null) > 0:
            avg = non_null[col].mean()
            null_pct = 100 * (len(df) - len(non_null)) / len(df)
            if avg is not None:
                # 显示文字：`{col}`：平均值 $`{avg:.2f}`，空值占 `{null_pct:.1f}`%
                print(f"  {col}: avg=${avg:.2f}, {null_pct:.1f}% null")
            else:
                # 显示文字：`{col}`：没有有效值，空值占 `{null_pct:.1f}`%
                print(f"  {col}: no valid values, {null_pct:.1f}% null")
        else:
            # 显示文字：`{col}`：全部为空
            print(f"  {col}: all null")
else:
    # 显示文字：=== 此数据集中没有 VWAP 列 ===
    print("=== VWAP columns not present in this dataset ===")

# %% [markdown]
# <a id="13-visualizations-single-day-deep-dive"></a>
#
# ## 13. 可视化：深入考察一个交易日

# %%
# 选取成交量最大的股票及日期。
vol_col = "total_volume" if "total_volume" in df.columns else "volume"

top_symbol = (
    df.group_by("symbol")
    .agg(pl.col(vol_col).sum().alias("tv"))
    .sort("tv", descending=True)
    .select("symbol")
    .row(0)[0]
)

top_day = (
    df.filter(pl.col("symbol") == top_symbol)
    .with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
    .group_by("timestamp")
    .agg(pl.col(vol_col).sum().alias("day_vol"))
    .sort("day_vol", descending=True)
    .select("timestamp")
    .row(0)[0]
)

df_day = (
    df.filter(pl.col("symbol") == top_symbol)
    .filter(pl.col("timestamp").dt.date() == pl.lit(top_day))
    .sort("timestamp")
)

# 显示文字：=== 深入考察：`{top_symbol}`，`{top_day}`（`{df_day.height:,}` 根柱线）===
print(f"=== Deep Dive: {top_symbol} on {top_day} ({df_day.height:,} bars) ===")

# %%
# 多面板微观结构图：每行对应一种机制，共用时间轴。
fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(FIGSIZE["single"][0], 9), sharex=True)

ts = df_day["timestamp"].to_numpy()

# 面板 1：成交价与报价中点。
if "last_trade_price" in df_day.columns:
    # 显示文字：最后一笔成交
    axes[0].plot(
        ts,
        df_day["last_trade_price"].to_numpy(),
        color=COLORS["blue"],
        linewidth=1,
        label="Last trade",
    )
if "mid_price" in df_day.columns:
    axes[0].plot(
        ts,
        df_day["mid_price"].to_numpy(),
        color=COLORS["neutral"],
        alpha=0.8,
        linewidth=1,
        linestyle="--",
        label="Midpoint",
    )
# 显示文字：价格（美元，$）
axes[0].set_ylabel("Price ($)")
axes[0].legend(loc="upper left")
# 显示文字：五个角度看同一交易时段：`{top_symbol}`，`{top_day}`
# 显示文字：价格、价差、成交量、订单流不平衡与价格跳动方向共用同一时钟
add_message_title(
    axes[0],
    f"A single session in five microstructure views: {top_symbol} on {top_day}",
    subtitle="Price, spread, volume, order-flow imbalance, and tick direction share one clock",
)

# 面板 2：价差。
if "spread_bps" in df_day.columns:
    axes[1].fill_between(ts, df_day["spread_bps"].to_numpy(), color=COLORS["amber"], alpha=0.6)
    # 显示文字：价差（基点）
    axes[1].set_ylabel("Spread (bps)")

# 面板 3：成交量（场内与场外）。
if "volume" in df_day.columns and "finra_volume" in df_day.columns:
    axes[2].bar(
        ts, df_day["volume"].to_numpy(), width=0.0005, label="Exchange", color=COLORS["blue"]
    )
    # 显示文字：场外（FINRA）
    axes[2].bar(
        ts,
        df_day["finra_volume"].to_numpy(),
        width=0.0005,
        bottom=df_day["volume"].to_numpy(),
        label="Off-exchange (FINRA)",
        color=COLORS["copper"],
        alpha=0.9,
    )
    # 显示文字：成交量（股，对数刻度）
    axes[2].set_ylabel("Volume (shares, log)")
    axes[2].set_yscale("log")
    axes[2].legend(loc="upper right")

# 面板 4：订单流不平衡（OFI），买方占主导为绿色，卖方占主导为红色。
if "order_flow_imbalance" in df_day.columns:
    ofi = df_day["order_flow_imbalance"].to_numpy()
    bar_colors = [COLORS["positive"] if x > 0 else COLORS["negative"] for x in ofi]
    axes[3].bar(ts, ofi, width=0.0005, color=bar_colors, alpha=0.8)
    # 显示文字：OFI（-1 至 +1）
    axes[3].set_ylabel("OFI (-1 to +1)")
    axes[3].axhline(y=0, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    axes[3].set_ylim(-1, 1)

# 面板 5：向上跳动比率。
if "uptick_ratio" in df_day.columns:
    axes[4].plot(ts, df_day["uptick_ratio"].to_numpy(), color=COLORS["blue"], alpha=0.9)
    # 显示文字：向上跳动比率
    axes[4].set_ylabel("Uptick ratio")
    axes[4].axhline(y=0.5, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    axes[4].set_ylim(0, 1)
    # 显示文字：时间（美国东部时间）
    axes[4].set_xlabel("Time (ET)")

# 单个交易时段：共享横轴每隔 2 小时使用 HH:MM 标注，sharex 将设置应用至所有面板。
axes[4].xaxis.set_major_locator(mdates.HourLocator(interval=2))
axes[4].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# 显示文字：五幅上下排列的图共用一只证券同一天的钟点横轴，依次绘制成交价、以基点计的报价价差、每分钟成交量、订单流不平衡（正值绿柱，负值红柱），以及向上跳动比率（在二分之一处标出参考线）。
show_with_alt(
    fig,
    "Five stacked panels sharing a clock-time axis over one trading day for one symbol: the traded price, the quoted spread in basis points, traded volume per minute, the order-flow imbalance drawn as bars green above zero and red below, and the uptick ratio with a reference line at one half.",
)

# %% [markdown]
# <a id="14-intraday-patterns"></a>
#
# ## 14. 日内规律
#
# 主要微观结构指标在不同交易时段呈现各自的规律。

# %%
# 计算常规时段（9:30–16:00）各小时的均值。
df_rth_hours = (
    df.filter((pl.col("timestamp").dt.hour() >= 10) & (pl.col("timestamp").dt.hour() < 16))
    .with_columns(pl.col("timestamp").dt.hour().alias("hour"))
    .group_by("hour")
    .agg(
        pl.col("spread_bps").mean().alias("avg_spread"),
        pl.col("volume").sum().alias("total_volume"),
        pl.col("finra_share").mean().alias("avg_finra_share")
        if "finra_share" in df.columns
        else pl.lit(0).alias("avg_finra_share"),
        pl.col("order_flow_imbalance").std().alias("ofi_volatility")
        if "order_flow_imbalance" in df.columns
        else pl.lit(0).alias("ofi_volatility"),
    )
    .sort("hour")
)

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])

hours = df_rth_hours["hour"].to_numpy()

# 价差的日内形态。
axes[0, 0].plot(hours, df_rth_hours["avg_spread"].to_numpy(), marker="o", color=COLORS["amber"])
# 显示文字：小时（美东时间）
axes[0, 0].set_xlabel("Hour (ET)")
# 显示文字：价差（基点）
axes[0, 0].set_ylabel("Spread (bps)")
# 显示文字：平均报价价差
axes[0, 0].set_title("Average quoted spread", loc="left", color=COLORS["blue"])

# 成交量的日内形态。
axes[0, 1].bar(hours, df_rth_hours["total_volume"].to_numpy() / 1e9, color=COLORS["blue"])
axes[0, 1].set_xlabel("Hour (ET)")
# 显示文字：交易所内成交量（十亿股）
axes[0, 1].set_ylabel("Exchange volume (billion shares)")
# 显示文字：成交量
axes[0, 1].set_title("Traded volume", loc="left", color=COLORS["blue"])

# FINRA 占比的日内形态。
if "finra_share" in df.columns:
    axes[1, 0].plot(
        hours, df_rth_hours["avg_finra_share"].to_numpy() * 100, marker="o", color=COLORS["copper"]
    )
    axes[1, 0].set_xlabel("Hour (ET)")
    # 显示文字：场外占比（%）
    axes[1, 0].set_ylabel("Off-exchange share (%)")
    # 显示文字：场外（FINRA）成交占比
    axes[1, 0].set_title("Off-exchange (FINRA) share", loc="left", color=COLORS["blue"])

# OFI 波动率的日内形态。
if "order_flow_imbalance" in df.columns:
    axes[1, 1].plot(
        hours, df_rth_hours["ofi_volatility"].to_numpy(), marker="o", color=COLORS["positive"]
    )
    axes[1, 1].set_xlabel("Hour (ET)")
    # 显示文字：OFI 标准差
    axes[1, 1].set_ylabel("OFI standard deviation")
    # 显示文字：订单流不平衡波动率
    axes[1, 1].set_title("Order-flow imbalance volatility", loc="left", color=COLORS["blue"])

# 显示文字：分交易小时比较的四项分钟柱线指标
fig.suptitle(
    "Four minute-bar measures by hour of the trading session",
    x=0.01,
    ha="left",
    fontsize=13,
    color=COLORS["blue"],
    fontweight="semibold",
)
# 显示文字：四幅图按两行两列排列，横轴均是常规交易时段的小时，每个小时一个标记。四个指标分别为平均报价价差、成交量、场外成交量占比和订单流不平衡的标准差。
show_with_alt(
    fig,
    "Four panels in a two-by-two grid, each plotting one measure against hour of the regular trading session with a marker per hour: the average quoted spread, traded volume, the share of volume printed off-exchange, and the standard deviation of order-flow imbalance.",
)

# %% [markdown]
# <a id="15-trading-mechanism-menu-connecting-fields-to-strategies"></a>
#
# ## 15. 从字段到策略：交易机制一览
#
# TAQ 分钟柱线中的各组微观结构字段与不同的交易机制相联系。
#
# <a id="what-each-family-of-fields-is-evidence-about"></a>
#
# ### 各组字段能为哪些问题提供证据
#
# 该数据集对同一分钟提供了多个独立且预先计算的观察角度。下面说明每个角度能支持哪些推论，以及它的局限。
#
# **主动方方向**（`trade_at_bid`、`trade_at_ask` 及据此计算的不平衡）说明哪一方跨越了买卖价差，可据此判断谁在主动索取流动性。动量解释和反转解释都以此为起点，因而仅凭这一指标无法区分两者。
#
# **价格跳动方向**（`uptick_volume`、`downtick_volume`）说明相邻两笔成交之间价格如何变化。它大多与主动方方向一致。一笔大单全部在同一价位成交、没有逐档扫单时，两者会出现分歧。这种分歧比单独观察任一序列提供的信息更丰富。
#
# **压力**体现平均成交价偏离买卖报价中点有多远。`trade_to_mid_vol_weight` 以美元衡量这一距离，`trade_to_mid_vol_weight_rel` 将该距离除以买卖价差，后者可用于跨股票比较。方向与强度是两个不同的问题，压力衡量的是强度。
#
# **价差和报价次数**（`spread_bps`、`min_spread`、`nbbo_quote_count`）描述订单流所处的市场条件。价差扩大且报价次数下降，意味着做市商正在后撤。`min_spread` 为零表示盘口锁定或交叉，解读这根柱线的其他数据之前，应先识别这种状态。
#
# **场外成交占比**（`finra_volume`）说明该分钟总成交量中，有多大比例在公开报价场所以外成交。它反映订单路由情况，不能据此判断买卖方向。
#
# 上述指标本身都不是策略。要把其中任何一项用于策略，还需要完成本笔记本未做的两项检验：用较早的信号预测随后发生的收益，进行前瞻检验；将策略收益与执行交易的成本比较。第 7 章起会进行这两项工作。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="dataset-structure"></a>
#
# ### 数据集结构
#
# 1. **61 列**划分为 7 组：标识符、报价 OHLC、成交 OHLC、价差、成交量、成交位置分组和压力指标。
# 2. **连续柱线**：美东时间 04:00–20:00 每分钟都有一行，即使没有成交。
# 3. **空值含义**：成交字段为空表示无成交，是正常情况；报价字段沿用最近报价，不会为空。
#
# <a id="quote-vs-trade-fields"></a>
#
# ### 报价字段与成交字段
#
# | 方面 | 报价字段 | 成交字段 |
# |--------|--------------|--------------|
# | 来源 | NBBO 更新 | 实际成交 |
# | 何时为空 | 不会，沿用最近报价 | 柱线内无成交 |
# | 示例 | open_bid_price, close_ask_price | first_trade_price, vwap |
#
# <a id="taq-field-families-and-trading-mechanisms"></a>
#
# ### TAQ 字段组与交易机制
#
# | 字段组 | 关键字段 | 交易机制 |
# |--------|------------|-------------------|
# | **成交位置分组** | trade_at_bid/ask | 主动方方向 → OFI |
# | **价格跳动方向** | uptick/downtick_volume | 逐笔成交动量 |
# | **压力** | trade_to_mid_vol_weight | 方向性强度 |
# | **FINRA** | finra_volume | 机构活动 |
# | **价差** | min/max_spread | 流动性状况 |
#
# <a id="key-microstructure-insights"></a>
#
# ### 主要微观结构认识
#
# 1. **主动方不平衡有界且有方向。** 从全部由卖方发起到全部由买方发起，持续失衡可以有两种方向相反的常见解释，本笔记本没有从中择一。
# 2. **相当一部分成交量从未进入公开报价场所。** 场外序列能说明这部分有多大，但它混合了机构和内部撮合的散户订单流，因此其绝对水平比其变化更难解释。
# 3. **价差有特定的日内形态**，上图展示了这一点。因所在时段而异，同一项逐柱统计量可能是在非常不同的条件下估计出来的。
# 4. **最小价差为零意味着盘口锁定或交叉**，这种状态应专门识别，不能当作普通值混入平均数。
#
# <a id="why-algoseek-taq-is-valuable"></a>
#
# ### AlgoSeek TAQ 的价值
#
# - **从逐笔数据预先计算**：大幅节省处理时间。
# - **信息维度丰富**：除 OHLCV 外，还有主动方、压力及 FINRA 字段。
# - **可供机器学习使用**：既能直接用作特征，也能据此构建其他特征。
#
# <a id="chapter-3-vs-chapter-8-scope"></a>
#
# ### 第 3 章与第 8 章各自的范围
#
# | 本笔记本（第 3 章） | 第 8 章笔记本 |
# |---------------------|---------------------|
# | 理解字段含义 | 构造有预测能力的超额收益因子 |
# | 数据质量与字段语义 | Kyle 的 Lambda、Amihud、VPIN |
# | 解释交易机制 | 特征筛选与正交化 |
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# - **第 3 章 `11_algoseek_taq_eda`**：探索 TAQ 逐笔数据。
# - **第 8 章 `08_financial_features/02_microstructure_features`**：构造超额收益因子（Kyle 的 Lambda、VPIN）。
# - **第 9 章**：评估特征的预测能力。
# - **第 12 章**：用微观结构特征建立机器学习模型。
