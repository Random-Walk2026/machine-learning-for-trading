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
# <a id="algoseek-taq-anatomy-of-a-market-crash"></a>
#
# # AlgoSeek TAQ：解剖市场暴跌的一天
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 逐笔观察 AAPL 在 2020 年 3 月 16 日的成交与报价（TAQ）。当天标普 500 指数下跌约 12%，创下 1987 年以来最糟糕的单日表现。借这次压力事件考察可观察的微观结构：报价多久更新一次、价差有多宽、成交量在各场所如何分布、成交规模多大，以及价格如何变化。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 用 `load_nasdaq100_taq` 载入纳秒精度的 AlgoSeek TAQ 事件流，并筛选常规交易时段。
# - 对照危机前的平静基准和 3 月 16 日的恐慌交易时段，量化报价更新频率、全美最优买卖报价（NBBO）价差和成交记录场所分布的变化。
# - 在同一条 TAQ 消息流中区分成交事件和 NBBO 更新，并解释 TAQ 为什么不能提供完整订单簿深度。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.2《现代市场行情源的结构》中有关 AlgoSeek TAQ 的条目；§3.3 引用本笔记本和 `12_algoseek_taq_lob_reconstruction` 来讨论 2020 年 3 月暴跌期间的逐笔数据特征。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 通过 AlgoSeek 加载器下载的数据保存在 `data/equities/market/microstructure/algoseek_taq/` 下，使用其中的 TAQ Parquet 文件，重点观察 AAPL 在 2020-03-16 的行情。

# %%
# 中文说明
# AlgoSeek TAQ：解剖市场暴跌，逐笔研究 AAPL 在 2020 年 3 月 16 日的市场微观结构。
"""AlgoSeek TAQ: Anatomy of a Market Crash — tick-level microstructure exploration of AAPL on March 16, 2020."""

from datetime import time

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_taq
from utils.style import COLORS, show_plotly_with_alt


def rgba(color: str, alpha: float) -> str:
    # 中文说明
    # 从 ML4T 调色板颜色得到半透明填充色，将十六进制颜色转换为 rgba 字符串。
    """Translucent fill from an ML4T palette color (hex -> rgba string)."""
    h = COLORS[color].lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


# %% tags=["parameters"]
# 正常运行的默认值；持续集成测试通过 Papermill 注入覆盖参数。

# %% [markdown]
# <a id="1-loading-the-data"></a>
#
# ## 1. 载入数据
#
# 读取 AAPL 在 2020 年 3 月 16 日的数据，立即筛选至常规交易时段。盘前和盘后流动性较低、价差极大，容易使分析失真。

# %%
SYMBOL = "AAPL"
DATE = "20200316"
DATE_ISO = f"{DATE[:4]}-{DATE[4:6]}-{DATE[6:]}"

# 常规交易时段（美国东部时间）。
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# 载入并筛选常规交易时段。
taq_raw = load_nasdaq100_taq(symbols=[SYMBOL], start_date=DATE_ISO, end_date=DATE_ISO)

taq = taq_raw.filter(
    (pl.col("timestamp").dt.time() >= MARKET_OPEN) & (pl.col("timestamp").dt.time() <= MARKET_CLOSE)
)

# 显示文字：=== `{SYMBOL}`，2020 年 3 月 16 日 ===
print(f"=== {SYMBOL} on March 16, 2020 ===")
# 显示文字：原始事件数：`{len(taq_raw):,}`
print(f"Raw events: {len(taq_raw):,}")
# 显示文字：常规交易时段：`{len(taq):,}`（`{len(taq) / len(taq_raw) * 100:.1f}`%）
print(f"Regular hours: {len(taq):,} ({len(taq) / len(taq_raw) * 100:.1f}%)")

# %% [markdown]
# 大部分活动都发生在常规时段。已剔除的盘前和盘后记录会在价差分析中产生误导性的离群值。

# %% [markdown]
# TAQ 消息流把成交通知和 NBBO 最优买卖报价更新混在一起。按事件类型计数，可以看到信息更新主要来自哪一部分。

# %%
# 各类事件构成。
event_counts = (
    taq.group_by("event_type")
    .len()
    .with_columns((pl.col("len") / pl.sum("len") * 100).alias("pct"))
    .sort("len", descending=True)
)

# %%
# 突出显示事件数最多的一类，其余采用中性色。
top_event = event_counts["event_type"][0]
bar_colors = [
    COLORS["blue"] if e == top_event else COLORS["neutral"]
    for e in event_counts["event_type"].to_list()
]

fig = go.Figure(
    go.Bar(
        x=event_counts["len"].to_list(),
        y=event_counts["event_type"].to_list(),
        orientation="h",
        marker_color=bar_colors,
        text=[f"{p:.1f}%" for p in event_counts["pct"].to_list()],
        textposition="outside",
        cliponaxis=False,
    )
)
# 显示文字：事件数（常规交易时段）
fig.update_layout(
    title=dict(text="AAPL TAQ event composition, regular hours, March 16, 2020"),
    xaxis_title="Number of events (regular hours)",
    xaxis=dict(range=[0, event_counts["len"].max() * 1.12]),
    yaxis=dict(categoryorder="total ascending"),
    height=400,
    margin=dict(l=150, r=40),
    showlegend=False,
)
# 显示文字：水平柱状图按类型统计当天常规交易时段的 TAQ 事件。事件最多的类别对应最长的柱，每根柱标出其百分比，横轴使用事件的实际条数。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart counting the day's TAQ events by type over regular trading hours, sorted so the most numerous type is the longest bar, each labelled with its percentage. The horizontal axis is a plain count of events.",
)

# %% [markdown]
# **主要观察**：报价更新与成交笔数之比约为 10:1。做市商根据订单流和新信息持续调整报价，价格发现主要发生在报价流中，成交流只是冰山一角。

# %% [markdown]
# <a id="2-the-opening-chaos"></a>
#
# ## 2. 开盘时的混乱
#
# 3 月 16 日开盘即大幅向下跳空，触发全市场第一级熔断。标普 500 指数较前收盘下跌 7% 时，美国所有股票交易场所都会暂停交易。下面观察熔断前后的逐笔行情。

# %% [markdown]
# 从原始交易记录到可供绘图的数据，需要两道筛选。
#
# 条件代码 `80000002` 标记迟报成交。本数据中这些记录全都带着上一交易日收盘价，而非该笔成交实际执行的价格。成交是真实的，所报价格却不能用，因此直接剔除，不尝试修正。
#
# 第二道筛选使用价格区间，捕捉条件代码未能识别的异常。区间依据该证券当日的实际成交价设定，因此只适用于这只证券的这个交易日。更换证券或日期时，需要重新确定。

# %%
trades = taq.filter(
    (pl.col("event_type") == "TRADE")
    & (pl.col("conditions") != "80000002")  # 排除价格错误的迟报成交。
    & (pl.col("price") >= 235)  # 排除低得不合理的价格。
    & (pl.col("price") <= 265)  # 排除错误高价（$277.97 的成交记录）。
)

# 按分钟汇总。
minute_activity = (
    trades.with_columns(pl.col("timestamp").dt.truncate("1m").alias("minute"))
    .group_by("minute")
    .agg(
        pl.len().alias("trade_count"),
        pl.col("quantity").sum().alias("volume"),
        pl.col("price").mean().alias("vwap"),
    )
    .sort("minute")
)

# %%
# 绘制日内交易活动图。
fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.6, 0.4],
    shared_xaxes=True,
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=minute_activity["minute"].to_list(),
        y=minute_activity["trade_count"].to_list(),
        name="Trades/min",
        line=dict(color=COLORS["blue"], width=1),
        fill="tozeroy",
        fillcolor=rgba("blue", 0.3),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Bar(
        x=minute_activity["minute"].to_list(),
        y=minute_activity["volume"].to_list(),
        name="Volume",
        marker_color=COLORS["copper"],
        opacity=0.7,
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=dict(text=f"{SYMBOL} trades and volume per minute, March 16, 2020"),
    height=500,
    showlegend=False,
)
# 显示文字：每分钟成交笔数
fig.update_yaxes(title_text="Trades per Minute", row=1, col=1)
# 显示文字：成交量（股）
fig.update_yaxes(title_text="Volume (shares)", tickformat=",", row=2, col=1)
# 显示文字：时间（美国东部时间）
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

# 显示文字：两幅上下排列的图共用交易时段的钟点横轴。上图给出每分钟的成交笔数，下图给出同一分钟内的成交总股数。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a clock-time axis over the session. The upper counts trades in each minute, the lower sums the shares traded in the same minute.",
)

# %%
# 量化这一日内模式。
open_hour = minute_activity.filter(pl.col("minute").dt.hour() == 9)
midday = minute_activity.filter(pl.col("minute").dt.hour().is_between(11, 14))
close_hour = minute_activity.filter(pl.col("minute").dt.hour() == 15)

# 显示文字：=== 各时段交易强度 ===
print("=== Trading Intensity by Period ===")
# 显示文字：开盘一小时（9:30–10:30）：平均每分钟 `{open_hour['trade_count'].mean():,.0f}` 笔
print(f"Opening hour (9:30-10:30):  {open_hour['trade_count'].mean():,.0f} trades/min avg")
# 显示文字：午间（11:00–14:00）：平均每分钟 `{midday['trade_count'].mean():,.0f}` 笔
print(f"Midday (11:00-14:00):       {midday['trade_count'].mean():,.0f} trades/min avg")
# 显示文字：收盘前一小时（15:00–16:00）：平均每分钟 `{close_hour['trade_count'].mean():,.0f}` 笔
print(f"Closing hour (15:00-16:00): {close_hour['trade_count'].mean():,.0f} trades/min avg")

# %% [markdown]
# **U 形更加突出。** 一般交易日，开盘和收盘时的活动约为午间的 2–3 倍。3 月 16 日开盘尖峰格外极端：隔夜积累的卖压同时涌入市场。最初急升之后短暂的低谷，就是上午 9:34–9:49 的熔断停牌。

# %% [markdown]
# <a id="3-spread-dynamics-the-cost-of-panic"></a>
#
# ## 3. 价差动态：恐慌的成本
#
# 买卖价差是立即成交所付出的价格。平静市场中，AAPL 报价差通常为 1–2 美分（约 1–2 个基点）。3 月 16 日发生了什么？

# %% [markdown]
# 必须从全市场合并报价计算价差。全美最优买卖报价是某一时刻所有美国股票交易场所中的最高买价和最低卖价，市价化订单实际面对的是这对报价。即使某个场所价差很大，全市场价差仍可能很小。
#
# 筛去价格为零的报价。某个场所在一侧没有挂单时，会发布零值而非缺失值。如果把零当成价格，就会算出数百美元的价差。

# %%
nbbo_quotes = (
    taq.filter(
        pl.col("event_type").str.contains("NB")  # 只保留 NBBO 报价。
        & (pl.col("price") > 0)  # 排除零价格报价。
    )
    .select(["timestamp", "event_type", "price"])
    .sort("timestamp")
)

# 透视得到买价和卖价两列，再用最近观测值向前填充。
nbbo_raw = (
    nbbo_quotes.with_columns(
        pl.when(pl.col("event_type") == "QUOTE BID NB").then(pl.col("price")).alias("bid"),
        pl.when(pl.col("event_type") == "QUOTE ASK NB").then(pl.col("price")).alias("ask"),
    )
    .select(["timestamp", "bid", "ask"])
    .with_columns(
        pl.col("bid").forward_fill(),
        pl.col("ask").forward_fill(),
    )
    .drop_nulls()  # 删除尚未同时取得买卖报价的行。
)

# %%
# 为便于绘图，每 1 秒采样一次，取该秒最后一个值。
nbbo = (
    nbbo_raw.group_by_dynamic("timestamp", every="1s")
    .agg(
        pl.col("bid").last(),
        pl.col("ask").last(),
    )
    .with_columns(
        (pl.col("ask") - pl.col("bid")).alias("spread"),
        ((pl.col("ask") - pl.col("bid")) / ((pl.col("ask") + pl.col("bid")) / 2) * 10000).alias(
            "spread_bps"
        ),
        ((pl.col("bid") + pl.col("ask")) / 2).alias("midpoint"),
    )
    .filter(pl.col("spread") > 0)  # 删除买卖价交叉或锁定的报价。
    .filter(pl.col("spread_bps") < 500)  # 剔除离群值，价差超过 5% 视作数据错误。
)

# %%
# 价差统计。
spread_stats = nbbo.select(
    pl.col("spread_bps").mean().alias("mean"),
    pl.col("spread_bps").median().alias("median"),
    pl.col("spread_bps").quantile(0.95).alias("p95"),
    pl.col("spread_bps").max().alias("max"),
)

# 显示文字：=== 价差统计（常规交易时段）===
print("=== Spread Statistics (Regular Hours) ===")
# 显示文字：均值：`{spread_stats['mean'][0]:>6.1f}` 个基点
print(f"  Mean:   {spread_stats['mean'][0]:>6.1f} bps")
# 显示文字：中位数：`{spread_stats['median'][0]:>6.1f}` 个基点
print(f"  Median: {spread_stats['median'][0]:>6.1f} bps")
print(f"  95th:   {spread_stats['p95'][0]:>6.1f} bps")
# 显示文字：最大值：`{spread_stats['max'][0]:>6.1f}` 基点
print(f"  Max:    {spread_stats['max'][0]:>6.1f} bps")

# 与普通交易日对照。
# 显示文字：（AAPL 普通交易日的中位数约为 1–2 个基点）
print("\n  (Normal day median for AAPL: ~1-2 bps)")

# %%
# 绘制价差演变图。
fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.6, 0.4],
    shared_xaxes=True,
    vertical_spacing=0.08,
)

spread_cap = nbbo["spread_bps"].quantile(0.99)

fig.add_trace(
    go.Scatter(
        x=nbbo["timestamp"].to_list(),
        y=nbbo["spread_bps"].clip(upper_bound=spread_cap).to_list(),
        name="Spread",
        line=dict(color=COLORS["copper"], width=1),
        fill="tozeroy",
        fillcolor=rgba("copper", 0.2),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=nbbo["timestamp"].to_list(),
        y=nbbo["midpoint"].to_list(),
        name="Midpoint",
        line=dict(color=COLORS["blue"], width=1),
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=dict(
        text=f"{SYMBOL} consolidated spread and midpoint, one-second samples, March 16, 2020"
    ),
    height=500,
    showlegend=False,
)
# 显示文字：价差（基点，上限 `{spread_cap:.0f}`）
fig.update_yaxes(title_text=f"Spread (bps, capped at {spread_cap:.0f})", row=1, col=1)
# 显示文字：价格（美元，$）
fig.update_yaxes(title_text="Price ($)", row=2, col=1)
# 显示文字：时间（美国东部时间）
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

# 显示文字：两幅上下排列的图共用钟点横轴。上图每秒采样一次全市场买卖价差，以基点计，并按图中注明的上限截断，避免少数极端秒数把其余走势压平。下图显示相同秒数对应的报价中点，单位为美元。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a clock-time axis. The upper plots the consolidated bid-ask spread in basis points, sampled once a second and clipped at a stated cap so a few extreme seconds do not flatten the rest. The lower plots the quote midpoint in dollars over the same seconds.",
)

# %% [markdown]
# **价差反映了什么**
#
# - 开盘时价差飙升。做市商无法判断下一笔成交来自知情者还是噪声交易者，因而扩大报价差来防范逆向选择。
# - 午间波动减弱，做市商恢复信心，价差随之收窄。
# - 上方打印的价差中位数是 AAPL 普通交易时段的数倍。越难判断下一笔交易值多少钱，立即交易的成本就越高。
# - 将上下两图对照：价格跌得最快之处，价差也最宽，是从另一侧看到的同一机制。

# %% [markdown]
# <a id="4-exchange-fragmentation-where-did-liquidity-go"></a>
#
# ## 4. 交易场所分散：流动性去了哪里？
#
# 现代股票市场分散在 16 家以上交易所和数十个暗池。压力时期，流动性是更集中，还是更分散？

# %%
# 成交场所分布。
exchange_dist = (
    trades.group_by("exchange")
    .agg(
        pl.len().alias("trades"),
        pl.col("quantity").sum().alias("volume"),
    )
    .with_columns((pl.col("volume") / pl.sum("volume") * 100).alias("share"))
    .sort("volume", descending=True)
)

# %%
# 绘制成交量最大的 10 个交易场所。
top_exchanges = exchange_dist.head(10)

fig = px.bar(
    top_exchanges.to_pandas(),
    y="exchange",
    x="share",
    orientation="h",
    text="share",
    color_discrete_sequence=[COLORS["blue"]],
)

fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)

# 显示文字：成交量份额（%）
fig.update_layout(
    title=dict(text=f"{SYMBOL} executed volume by venue, ten largest, March 16, 2020"),
    xaxis_title="Volume share (%)",
    xaxis=dict(range=[0, top_exchanges["share"].max() * 1.1]),
    yaxis_title="Exchange",
    yaxis=dict(categoryorder="total ascending"),
    height=400,
    margin=dict(l=90, r=40),
    showlegend=False,
)

# 显示文字：水平柱状图展示成交量份额最大的十个场所，最长的一条排在最上，每根柱标明其百分比。横轴是成交量份额，纵轴列出场所名称。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of the ten venues with the largest share of executed volume, longest bar at the top, each labelled with its percentage. The horizontal axis is share of volume and the vertical axis names the venues.",
)

# %% [markdown]
# 按重要性依次解读这张图：
#
# - **上市交易所的成交量份额居首，但远未过半。** AAPL 在纳斯达克上市。以单个场所计，纳斯达克的成交量份额最大，但仍远低于一半。
# - **FINRA 并非交易所。** 图中 FINRA 对应的柱代表成交报告设施，其中记录了暗池成交和券商内部化成交等场外成交。一根柱实际涵盖多个交易场所。
# - **Cboe 和 NYSE 旗下各有多个场所，分别对应图中的多根柱。** BATS、EDGX、EDGA 和 BATS Y 同属一家运营商，NYSE、NYSE Arca 和 NYSE National 同属另一家。按运营商合并统计，成交量分布显得更集中；按图中列出的各个场所分别统计，则显得更分散。
#
# 在实际交易中，任何单一场所的报价都只能反映局部行情。执行系统若只监控上市交易所，就只能看到当日流动性的一部分。即使市场承压，这一点也依然成立。

# %% [markdown]
# <a id="5-trade-size-distribution-retail-vs-institutional"></a>
#
# ## 5. 成交规模分布：散户与机构
#
# 每笔成交量可帮助判断谁在交易。小于 100 股的零股成交通常让人联想到散户，较大的成交量则提示可能有机构参与。

# %%
# 划分每笔成交量的类别。
size_categories = (
    trades.with_columns(
        pl.when(pl.col("quantity") < 100)
        .then(pl.lit("Odd lot (<100)"))
        .when(pl.col("quantity") <= 500)
        .then(pl.lit("Small (100-500)"))
        .when(pl.col("quantity") <= 2000)
        .then(pl.lit("Medium (501-2000)"))
        .otherwise(pl.lit("Large (>2000)"))
        .alias("category")
    )
    .group_by("category")
    .agg(
        pl.len().alias("count"),
        pl.col("quantity").sum().alias("volume"),
    )
    .with_columns(
        (pl.col("count") / pl.sum("count") * 100).alias("count_pct"),
        (pl.col("volume") / pl.sum("volume") * 100).alias("volume_pct"),
    )
)

# 设置显示顺序。
order = ["Odd lot (<100)", "Small (100-500)", "Medium (501-2000)", "Large (>2000)"]
size_categories = size_categories.with_columns(pl.col("category").cast(pl.Enum(order))).sort(
    "category"
)

# %%
# 绘图比较成交笔数和成交股数的差异。
fig = go.Figure()

fig.add_trace(
    go.Bar(
        name="% of trades",
        x=order,
        y=[size_categories.filter(pl.col("category") == c)["count_pct"][0] for c in order],
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Bar(
        name="% of volume",
        x=order,
        y=[size_categories.filter(pl.col("category") == c)["volume_pct"][0] for c in order],
        marker_color=COLORS["copper"],
    )
)

# 显示文字：每笔成交量类别（股）
fig.update_layout(
    title=dict(text=f"{SYMBOL} trade sizes: share of trades and share of volume, March 16, 2020"),
    xaxis_title="Trade-size category (shares)",
    yaxis_title="Share (%)",
    barmode="group",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

# 显示文字：分组柱状图的横轴按成交股数划分类别。每类有两根柱，一根是该类成交笔数占总笔数的百分比，另一根是该类股数占总成交股数的百分比。
show_plotly_with_alt(
    fig,
    "A grouped bar chart with one pair of bars per trade-size category. One bar in each pair is that category's share of the trade count and the other its share of volume, both as percentages, with the size categories in shares along the horizontal axis.",
)

# %% [markdown]
# 每档并排的两根柱是图的重点，柱高差异正是单看成交笔数会忽略的信息。零股指不足一百股。当时尚未拆股，股价达数百美元，普通金额的订单也买不到一百股。因此按经济价值衡量，零股未必是小额交易。它有两种来源：散户按金额下单，以及机构算法把大单拆成足够小的子单，以免冲击价格。
#
# 另一端，大宗交易的笔数份额几乎可以忽略，但占成交股数的比例却清晰可见。同一天按笔数和按股数排序会得到不同结果。有关交易规模的统计若没说明计量口径，就无法解读。

# %% [markdown]
# <a id="6-the-days-journey-price-action"></a>
#
# ## 6. 回顾全天价格走势
#
# 最后看看价格在这个历史性交易日如何演变。
#
# > **价格说明**：AAPL 于 2020 年 8 月 31 日进行一拆四，时间晚于这里研究的交易日。逐笔数据保留了当时实际报价，因此是多数历史数据库所给拆股调整价格的四倍。比较两者前，应先把当时报价除以四。

# %%
# 从清理后的成交数据构建 5 分钟开高低收量（OHLCV）柱线。
ohlcv = (
    trades.group_by_dynamic("timestamp", every="5m")
    .agg(
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("quantity").sum().alias("volume"),
        pl.len().alias("trade_count"),  # 用于合理性检查。
    )
    .sort("timestamp")
    .filter(pl.col("trade_count") > 0)  # 删除无成交的空柱线。
)

# 全天汇总。
day_open = ohlcv["open"][0]
day_high = ohlcv["high"].max()
day_low = ohlcv["low"].min()
day_close = ohlcv["close"][-1]
day_volume = ohlcv["volume"].sum()

# 显示文字：=== `{SYMBOL}`，2020 年 3 月 16 日汇总 ===
print(f"=== {SYMBOL} - March 16, 2020 Summary ===")
print(f"  Open:   ${day_open:.2f}")
print(f"  High:   ${day_high:.2f}")
print(f"  Low:    ${day_low:.2f}")
# 显示文字：收盘：$`{day_close:.2f}`
print(f"  Close:  ${day_close:.2f}")
# 显示文字：成交量：`{day_volume:,.0f}` 股
print(f"  Volume: {day_volume:,.0f} shares")
# 显示文字：日内价格范围：$`{day_high - day_low:.2f}`（`{(day_high - day_low) / day_open * 100:.1f}`%）
print(
    f"\n  Intraday range: ${day_high - day_low:.2f} ({(day_high - day_low) / day_open * 100:.1f}%)"
)
# 显示文字：当日收益率：`{(day_close / day_open - 1) * 100:+.1f}`%
print(f"  Daily return:   {(day_close / day_open - 1) * 100:+.1f}%")

# %%
# 在同一单元中构建蜡烛图和成交量图，使两个面板一起显示。
fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.7, 0.3],
    shared_xaxes=True,
    vertical_spacing=0.05,
)

fig.add_trace(
    go.Candlestick(
        x=ohlcv["timestamp"].to_list(),
        open=ohlcv["open"].to_list(),
        high=ohlcv["high"].to_list(),
        low=ohlcv["low"].to_list(),
        close=ohlcv["close"].to_list(),
        increasing_line_color=COLORS["positive"],
        decreasing_line_color=COLORS["negative"],
        name="OHLC",
    ),
    row=1,
    col=1,
)

colors = [
    COLORS["positive"] if c >= o else COLORS["negative"]
    for o, c in zip(ohlcv["open"].to_list(), ohlcv["close"].to_list(), strict=False)
]

fig.add_trace(
    go.Bar(
        x=ohlcv["timestamp"].to_list(),
        y=ohlcv["volume"].to_list(),
        marker_color=colors,
        opacity=0.7,
        name="Volume",
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=dict(text=f"{SYMBOL} five-minute bars and volume, March 16, 2020 (pre-split prices)"),
    xaxis_rangeslider_visible=False,
    height=550,
    showlegend=False,
)
# 显示文字：价格（美元，$）
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
# 显示文字：成交量
fig.update_yaxes(title_text="Volume", tickformat=",", row=2, col=1)
# 显示文字：时间（美国东部时间）
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

# 显示文字：上图为整个交易时段的五分钟蜡烛图，下图给出各根柱线的成交股数，两图共用钟点横轴。价格为当时实际报价，尚未按后来的拆股调整。
show_plotly_with_alt(
    fig,
    "A candlestick chart of five-minute bars over the session in the upper panel and the shares traded in each bar in the lower panel, sharing a clock-time axis. Prices are as quoted at the time, before the later split.",
)

# %% [markdown]
# 按时间顺序看图上的四点：
#
# - **开盘跳空。** 第一根 K 线的开盘价远低于上周五的收盘价，这段下跌发生在隔夜，而非当日交易时段内。
# - **开盘后不久的 K 线空档。** 标普 500 指数下跌 7%，触发全市场熔断，美国所有股票交易场所暂停交易 15 分钟。这段时间没有成交，因此也没有 K 线。
# - **较长的盘中整理阶段。** 从上午后段到下午初段，价格逐渐稳定在一个区间内，成交量也从开盘时的水平回落。
# - **收盘价相对开盘价的位置。** 比较最后一根 K 线的收盘价与第一根 K 线的开盘价，就能看出开盘买入并持有至收盘的头寸当天盈亏多少。这一净变动与价格在盘中走过的幅度不同。
#
# 最后这个区别尤其值得记住。AAPL 当天最高价与最低价之差是普通交易日的数倍。日内交易策略面对的是这个区间内的价格波动，而非从前一交易日收盘到当日收盘的净变动。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# **1. 行情中大多数是报价。** 因此第一张图先画事件构成。若只用成交流，会丢掉交易场所发布的大部分信息，而价格发现恰恰发生在被丢掉的报价更新中。
#
# **2. 价差本身是一种价格，压力会推高它。** 越难判断下一笔交易值多少钱，做市商越倾向于加价补偿自己在买卖双方之间提供流动性的风险。就执行成本而言，这一天交易变得更昂贵，同时也更波动。
#
# **3. 市场承压时流动性仍然分散。** 市场下跌没有让图中各场所的份额集中到一处。执行系统仍须同时查看多个地方，还要分清哪些柱代表交易所，哪些是成交报告设施。
#
# **4. 按笔数和按股数会得出不同排序。** 零股成交占绝大多数笔数，股数份额却低得多；大宗成交恰好相反。凡是关于成交规模的统计，都应明确计量口径。
#
# **5. 单个价格水平不能直接拼成价格序列。** 这里使用拆股前报价，是历史数据库中同一天复权价的四倍。若忽略调整直接拼接，就会造出一个看似市场事件的四倍跳变。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只选一只股票的一个特殊交易日，所有结果都描述 2020 年 3 月 16 日的 AAPL。特意选这一天，正因为它不典型。
# - 通过成交条件代码和价格区间排除错价的迟报记录。区间以 AAPL 当日的实际成交价设定，换股票或换交易日都要调整。
# - 场所份额只统计本数据中已执行的成交量。成交报告设施一项把多个场外去向合并为一根柱。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - **重建订单簿**：[`12_algoseek_taq_lob_reconstruction`](12_algoseek_taq_lob_reconstruction.ipynb)，为每次成交重建 NBBO，以进行 Lee–Ready 成交方向分类。
# - **分钟柱线**：[`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)，用预先汇总的数据分析更长的时间尺度。
