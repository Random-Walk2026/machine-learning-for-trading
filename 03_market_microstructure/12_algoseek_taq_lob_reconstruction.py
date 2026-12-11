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
# <a id="taq-lob-reconstruction-measuring-trade-aggression"></a>
#
# # 用 TAQ 重建订单簿：衡量主动成交
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 从 AlgoSeek TAQ 事件构建向前填充的全美最优买卖报价（NBBO）时间线，用 Lee–Ready 算法对 2020-03-16 的每一笔 AAPL 成交判定主动方向。再利用得到的买卖成交流，计算订单不平衡和主动成交指标，描述暴跌当日的市场。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 在纳秒级时间线上交错排列成交和报价事件，用向前填充为每一笔成交匹配当时生效的 NBBO。
# - 依次使用 Lee–Ready 的报价检验和价格跳动检验，读取全天各时段的主动买卖比例。
# - 绘制累计订单不平衡和有效价差图，量化“恐慌中立即成交的代价”。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.2 中的原文为 `Notebooks 15-16 analyze tick-level patterns during the March 2020 crash`，即“笔记本 15–16 分析 2020 年 3 月暴跌期间的逐笔行情规律”；§3.3 讨论更广泛的微观结构典型事实。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 通过 `load_nasdaq100_taq` 访问 AlgoSeek TAQ Parquet 数据（AAPL，2020-03-16）。
#
# <a id="the-lee-ready-algorithm"></a>
#
# ## Lee–Ready 算法
#
# Lee 与 Ready（1991）提出了一条简单规则：
#
# 1. **报价检验**：成交价高于报价中点，判为买方发起；低于中点，判为卖方发起。
# 2. **价格跳动检验**：若恰好在中点成交，则根据价格变化方向判定，上跳为买，下跳为卖。
#
# `15_itch_lee_ready` 用 DataBento 自带的主动方标签衡量这一规则的吻合率；这些标签是交易场所对哪方跨价差成交的记录。本笔记本应用规则，另一册检验规则的准确程度。

# %%
# 中文说明
# 从 TAQ 重建订单簿：用 Lee–Ready 成交分类衡量主动交易。
"""TAQ LOB Reconstruction — measuring trade aggression with Lee-Ready classification."""

from datetime import time

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_taq
from utils.style import COLORS, show_plotly_with_alt

# 在仓库调色板基础上增加四种颜色：两种区分同一坐标轴上的第二、第三组序列，另外用绿色表示买方发起、红色表示卖方发起，符合本章其他部分的约定。
COLORS = {
    **COLORS,
    "accent": "#4A90A4",
    "warm": "#8B4513",
    "buy": "#228B22",
    "sell": "#B22222",
}


# %% tags=["parameters"]
# 正常运行的默认值；持续集成测试通过 Papermill 注入覆盖参数。

# %% [markdown]
# <a id="1-load-and-filter-data"></a>
#
# ## 1. 载入并筛选数据
#
# 只保留常规交易时段（美东时间上午 9:30 至下午 4:00），以避开盘前数据的干扰。盘前流动性稀薄，会产生异常宽的价差，使分析失真。

# %%
SYMBOL = "AAPL"
DATE = "20200316"
DATE_ISO = f"{DATE[:4]}-{DATE[4:6]}-{DATE[6:]}"

MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

taq_raw = load_nasdaq100_taq(symbols=[SYMBOL], start_date=DATE_ISO, end_date=DATE_ISO)

taq = taq_raw.filter(
    (pl.col("timestamp").dt.time() >= MARKET_OPEN) & (pl.col("timestamp").dt.time() <= MARKET_CLOSE)
)

# 显示文字：=== `{SYMBOL}`，2020 年 3 月 16 日 ===
print(f"=== {SYMBOL} on March 16, 2020 ===")
# 显示文字：原始事件数：`{len(taq_raw):,}`
print(f"Raw events: {len(taq_raw):,}")
# 显示文字：常规交易时段：`{len(taq):,}`
print(f"Regular hours: {len(taq):,}")

# %% [markdown]
# <a id="2-build-the-nbbo-timeline"></a>
#
# ## 2. 构建 NBBO 时间线
#
# 需要知道每次成交时生效的 NBBO。困难在于报价与成交在时间上交错出现。用最近一次已知的买卖报价向前填充至每个成交时间戳。

# %%
# 提取报价和成交事件。
bids = (
    taq.filter(pl.col("event_type") == "QUOTE BID")
    .select(["timestamp", pl.col("price").alias("bid"), pl.col("quantity").alias("bid_size")])
    .sort("timestamp")
)

asks = (
    taq.filter(pl.col("event_type") == "QUOTE ASK")
    .select(["timestamp", pl.col("price").alias("ask"), pl.col("quantity").alias("ask_size")])
    .sort("timestamp")
)

trades = (
    taq.filter(pl.col("event_type") == "TRADE")
    .select(
        ["timestamp", pl.col("price").alias("trade_price"), pl.col("quantity").alias("trade_size")]
    )
    .sort("timestamp")
)

# 显示文字：买价报价数：`{len(bids):,}`
print(f"Bid quotes:  {len(bids):,}")
# 显示文字：卖价报价数：`{len(asks):,}`
print(f"Ask quotes:  {len(asks):,}")
# 显示文字：成交笔数：`{len(trades):,}`
print(f"Trades:      {len(trades):,}")

# %%
# 按时间先后合并所有事件。
bids_marked = bids.with_columns(pl.lit("bid").alias("event"))
asks_marked = asks.with_columns(pl.lit("ask").alias("event"))
trades_marked = trades.with_columns(pl.lit("trade").alias("event"))

all_events = pl.concat(
    [
        bids_marked.select(["timestamp", "event", "bid", "bid_size"]),
        asks_marked.select(["timestamp", "event", "ask", "ask_size"]),
        trades_marked.select(["timestamp", "event", "trade_price", "trade_size"]),
    ],
    how="diagonal",
).sort("timestamp")

# 将买卖报价向前填充，得到每个时点的 NBBO。
nbbo_at_trades = (
    all_events.with_columns(
        pl.col("bid").forward_fill(),
        pl.col("bid_size").forward_fill(),
        pl.col("ask").forward_fill(),
        pl.col("ask_size").forward_fill(),
    )
    .filter(pl.col("event") == "trade")
    .drop_nulls(subset=["bid", "ask"])
    .with_columns(
        (pl.col("ask") - pl.col("bid")).alias("spread"),
        ((pl.col("ask") - pl.col("bid")) / ((pl.col("ask") + pl.col("bid")) / 2) * 10000).alias(
            "spread_bps"
        ),
        ((pl.col("bid") + pl.col("ask")) / 2).alias("midpoint"),
    )
    .filter(pl.col("spread") > 0)  # 删除买价高于卖价或买卖价相等的交叉、锁定盘口。
)

# 显示文字：具有有效 NBBO 的成交笔数：`{len(nbbo_at_trades):,}`
print(f"\nTrades with valid NBBO: {len(nbbo_at_trades):,}")

# %% [markdown]
# <a id="3-spread-at-trade-time"></a>
#
# ## 3. 成交时的价差
#
# 对成交分类前，先看看它发生时面对的价差。从被动挂单转为主动成交，价差就是必须支付的“通行费”。

# %%
# 各成交时点的价差统计。
spread_stats = nbbo_at_trades.select(
    pl.col("spread_bps").mean().alias("mean"),
    pl.col("spread_bps").median().alias("median"),
    pl.col("spread_bps").quantile(0.95).alias("p95"),
    pl.col("spread_bps").max().alias("max"),
)

# 显示文字：=== 成交时的价差 ===
print("=== Spread at Trade Time ===")
# 显示文字：均值：`{spread_stats['mean'][0]:.1f}` 个基点
print(f"  Mean:   {spread_stats['mean'][0]:.1f} bps")
# 显示文字：中位数：`{spread_stats['median'][0]:.1f}` 个基点
print(f"  Median: {spread_stats['median'][0]:.1f} bps")
print(f"  95th:   {spread_stats['p95'][0]:.1f} bps")
# 显示文字：最大值：`{spread_stats['max'][0]:.1f}` 基点
print(f"  Max:    {spread_stats['max'][0]:.1f} bps")
# 显示文字：（普通交易日：中位数约 1–2 个基点）
print("\n  (Normal day: ~1-2 bps median)")

# %%
# 价差分布。
fig = px.histogram(
    nbbo_at_trades.filter(pl.col("spread_bps") < 50).to_pandas(),  # 为便于看清图形设置上限。
    x="spread_bps",
    nbins=100,
    color_discrete_sequence=[COLORS["blue"]],
)

fig.add_vline(
    x=spread_stats["median"][0],
    line_dash="dash",
    line_color=COLORS["warm"],
    annotation_text=f"Median: {spread_stats['median'][0]:.1f} bps",
)

# 显示文字：`{SYMBOL}`：2020 年 3 月 16 日每笔成交时的价差
# 显示文字：价差（基点）
fig.update_layout(
    title=f"{SYMBOL}: spread prevailing at each trade, March 16, 2020",
    xaxis_title="Spread (bps)",
    yaxis_title="Count",
    height=400,
)

# 显示文字：直方图展示每笔成交发生时以基点计的买卖价差，横轴截到一定上限，使分布主体清晰可见；竖线标出中位数。
show_plotly_with_alt(
    fig,
    "A histogram of the bid-ask spread in basis points at the moment each trade printed, with the horizontal axis capped so the bulk of the distribution is legible and a vertical annotation marking the median.",
)

# %% [markdown]
# 对照上方统计中的均值与中位数。这一天多数成交面对的报价差依然很窄，但分布尾部很重，以至于均值比中间水平高出一个数量级。停牌前后，报价严重失衡，价差一度高达数千个基点，占价格本身的相当一部分。
#
# 正因为两者相差很大，均值难以概括实际交易成本。下方直方图限制横轴，使分布主体可读，尾部仍会伸出图的右端。要了解尾部，应查看输出的分位数。

# %% [markdown]
# <a id="4-lee-ready-classification"></a>
#
# ## 4. Lee–Ready 成交方向分类
#
# 成交价只要偏离中点，就能用报价检验判断方向，这包括大多数成交。其余成交恰好落在中点，报价无法透露是哪方主动跨价差，此时才用价格跳动检验。下方计数说明当天两种方法各处理了多少成交。

# %%
# 应用 Lee–Ready 算法。
trades_classified = (
    nbbo_at_trades.with_columns(
        # 报价检验：将成交价与报价中点比较。
        pl.when(pl.col("trade_price") > pl.col("midpoint"))
        .then(pl.lit(1))
        .when(pl.col("trade_price") < pl.col("midpoint"))
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("quote_rule"),
        # 价格跳动检验：看成交价变化方向。
        pl.col("trade_price").diff().sign().fill_null(0).alias("tick_rule"),
    )
    .with_columns(
        # 最终分类。
        pl.when(pl.col("quote_rule") != 0)
        .then(pl.col("quote_rule"))
        .otherwise(pl.col("tick_rule"))
        .alias("trade_sign")
    )
    .with_columns(
        pl.when(pl.col("trade_sign") == 1)
        .then(pl.lit("BUY"))
        .when(pl.col("trade_sign") == -1)
        .then(pl.lit("SELL"))
        .otherwise(pl.lit("UNKNOWN"))
        .alias("direction")
    )
)

# %%
# 各分类的统计。
classification = (
    trades_classified.group_by("direction")
    .agg(
        pl.len().alias("count"),
        pl.col("trade_size").sum().alias("volume"),
    )
    .with_columns(
        (pl.col("count") / pl.sum("count") * 100).alias("count_pct"),
        (pl.col("volume") / pl.sum("volume") * 100).alias("volume_pct"),
    )
    .sort("volume", descending=True)
)

# 显示文字：=== Lee–Ready 成交方向分类 ===
print("=== Lee-Ready Classification ===")
for row in classification.iter_rows(named=True):
    # 显示文字：`{row['direction']:7}`：`{row['count']:>10,}` 笔成交（`{row['count_pct']:5.1f}`%），合计 `{row['volume']:>15,}` 股（`{row['volume_pct']:5.1f}`%）
    print(
        f"  {row['direction']:7} {row['count']:>10,} trades ({row['count_pct']:5.1f}%)  "
        f"{row['volume']:>15,} shares ({row['volume_pct']:5.1f}%)"
    )

# %%
# 绘制分类结果。
colors_map = {"BUY": COLORS["buy"], "SELL": COLORS["sell"], "UNKNOWN": COLORS["neutral"]}

fig = make_subplots(
    rows=1,
    cols=2,
    specs=[[{"type": "pie"}, {"type": "pie"}]],
    subplot_titles=("By Trade Count", "By Volume"),
)

fig.add_trace(
    go.Pie(
        labels=classification["direction"].to_list(),
        values=classification["count"].to_list(),
        marker=dict(colors=[colors_map[d] for d in classification["direction"].to_list()]),
        textinfo="label+percent",
        hole=0.4,
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Pie(
        labels=classification["direction"].to_list(),
        values=classification["volume"].to_list(),
        marker=dict(colors=[colors_map[d] for d in classification["direction"].to_list()]),
        textinfo="label+percent",
        hole=0.4,
    ),
    row=1,
    col=2,
)

# 显示文字：`{SYMBOL}`：2020 年 3 月 16 日用 Lee–Ready 规则分类的成交
fig.update_layout(
    title=f"{SYMBOL}: trades classified by the Lee-Ready rule, March 16, 2020",
    height=400,
    showlegend=False,
)

# 显示文字：并排的两张圆环图，都以绿色表示买方发起、红色表示卖方发起，并另列未分类。第一张按全天成交笔数计算占比，第二张按成交量计算。
show_plotly_with_alt(
    fig,
    "Two doughnut charts side by side, both split into buyer-initiated in green, seller-initiated in red and unclassified. The first divides the day's trade count between the three and the second divides its volume.",
)

# %% [markdown]
# **观察结果**：暴跌当日，无论按成交笔数还是成交股数计算，由卖方发起的交易都略占上风。这印证了人们对 3 月 16 日的直观判断：当天出现了恐慌性抛售，主动发起交易的一方压倒性地以要求立即成交的卖方为主。

# %% [markdown]
# <a id="5-order-imbalance-over-time"></a>
#
# ## 5. 订单不平衡随时间的变化
#
# 订单不平衡 =（主动买入量 − 主动卖出量）/ 总成交量
#
# 该信号刻画主动交易的净方向。显著为正表示买压强，为负表示卖压。

# %%
# 按分钟计算订单不平衡。
minute_stats = (
    trades_classified.with_columns(
        (pl.col("trade_size") * pl.col("trade_sign")).alias("signed_volume"),
    )
    .group_by_dynamic("timestamp", every="1m")
    .agg(
        pl.col("trade_price").first().alias("open"),
        pl.col("trade_price").last().alias("close"),
        pl.col("trade_size").sum().alias("volume"),
        pl.col("signed_volume").sum().alias("signed_volume"),
        pl.col("spread_bps").mean().alias("avg_spread"),
        pl.len().alias("trades"),
    )
    .with_columns(
        (pl.col("close") / pl.col("open") - 1).alias("return"),
        (pl.col("signed_volume") / pl.col("volume")).alias("imbalance"),
    )
    .drop_nulls()
)

# 显示文字：分钟柱线数：`{len(minute_stats)}`
print(f"Minute bars: {len(minute_stats)}")

# %%
# 不平衡与收益率的相关性。
corr = minute_stats.select(pl.corr("imbalance", "return"))
# 显示文字：订单不平衡与收益率的相关系数：`{corr[0, 0]:.3f}`
print(f"\nImbalance ↔ Return correlation: {corr[0, 0]:.3f}")

# %% [markdown]
# 这是同期相关：把某一分钟的不平衡与同一分钟的收益率配对。相关为正表示买压和价格上涨往往同时出现。这近乎定义，因为那些把价格推高的成交正是被划为主动买入的成交。
#
# 无法据此实时交易，因为那需要在一分钟结束前就知道这一整分钟的不平衡。可交易的问题是：已观察到的不平衡，能否为*下一时段*的收益率提供信息？用同样两条序列，把不平衡相对收益率滞后一期，而非在同一根柱线内配对，测量的就是另一个量。`09_databento_mbo_analysis` 做了这种测量。

# %% [markdown]
# 把三条序列画在同一张图上并共用时间轴，是为了对照它们的变化。订单流最偏向一侧的那些分钟，价格是否也发生了变动？单边订单流最强的时点、价格发生变动的时点，各自是否与价差最宽的时点重合？

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    row_heights=[0.4, 0.3, 0.3],
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=("Price", "Order Imbalance", "Spread"),
)

fig.add_trace(
    go.Scatter(
        x=minute_stats["timestamp"].to_list(),
        y=minute_stats["close"].to_list(),
        name="Price",
        line=dict(color=COLORS["blue"], width=1),
    ),
    row=1,
    col=1,
)

imbalance_colors = [
    COLORS["buy"] if x > 0 else COLORS["sell"] for x in minute_stats["imbalance"].to_list()
]
fig.add_trace(
    go.Bar(
        x=minute_stats["timestamp"].to_list(),
        y=minute_stats["imbalance"].to_list(),
        name="Imbalance",
        marker_color=imbalance_colors,
    ),
    row=2,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=minute_stats["timestamp"].to_list(),
        y=minute_stats["avg_spread"].to_list(),
        name="Spread",
        line=dict(color=COLORS["warm"], width=1),
        fill="tozeroy",
        fillcolor="rgba(139, 69, 19, 0.2)",
    ),
    row=3,
    col=1,
)

# 显示文字：`{SYMBOL}`：交易时段内的价格、订单不平衡与价差
fig.update_layout(
    title=f"{SYMBOL}: price, order imbalance and spread through the session",
    height=600,
    showlegend=False,
)
# 显示文字：价格（美元，$）
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Imbalance", row=2, col=1)
# 显示文字：价差（基点）
fig.update_yaxes(title_text="Spread (bps)", row=3, col=1)
# 显示文字：时间（美国东部时间）
fig.update_xaxes(title_text="Time (ET)", row=3, col=1)

# 显示文字：三幅上下排列的图共用一个交易时段的钟点横轴。依次绘出以美元计的成交价、围绕零线的每分钟订单不平衡，以及以基点计的生效价差。
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a clock-time axis over one session: the traded price in dollars, the order imbalance per minute about a zero line, and the prevailing spread in basis points.",
)

# %% [markdown]
# **如何读图**
#
# - **上图（价格）**：暴跌的过程依次为跳空低开、熔断停牌、继续抛售，随后价格趋稳。
# - **中图（不平衡）**：早段以红柱为主，表明存在卖压；随后买卖方向更为交错。
# - **下图（价差）**：价格出现错位时，价差急剧扩大；市况平静时，价差收窄。
#
# 三条序列相互关联。当订单不平衡大幅为负（卖压强）时，价格下跌，做市商后撤，价差随之扩大。

# %%
# 散点图：订单不平衡与收益率。
fig = px.scatter(
    minute_stats.to_pandas(),
    x="imbalance",
    y="return",
    color="avg_spread",
    color_continuous_scale="RdYlBu_r",
    opacity=0.6,
)

# 回归线。
x = minute_stats["imbalance"].to_numpy()
y = minute_stats["return"].to_numpy()
mask = ~(np.isnan(x) | np.isnan(y))
if mask.sum() > 2:
    z = np.polyfit(x[mask], y[mask], 1)
    p = np.poly1d(z)
    x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=p(x_line),
            mode="lines",
            name="Trend",
            line=dict(color=COLORS["warm"], width=2, dash="dash"),
        )
    )

# 显示文字：分钟收益率与订单不平衡，按当时价差着色
# 显示文字：订单不平衡
# 显示文字：分钟收益率
fig.update_layout(
    title="Minute return against order imbalance, coloured by the prevailing spread",
    xaxis_title="Order Imbalance",
    yaxis_title="Minute Return",
    yaxis=dict(tickformat=".1%"),
    coloraxis_colorbar_title="Spread (bps)",
    height=450,
)

# 显示文字：每分钟一个点，展示收益率与订单不平衡的关系。点按该分钟内生效的价差着色，从而可以找出价差最宽的那些分钟落在点云何处。
show_plotly_with_alt(
    fig,
    "A scatter of each minute's return against its order imbalance, one point per minute, with the points coloured by the spread prevailing in that minute so the widest-spread minutes can be located within the cloud.",
)

# %% [markdown]
# 看这张散点图有两点。点云倾斜反映上面打印的同期相关，围绕趋势线的离散程度则说明不平衡能解释多少分钟收益变化。倾斜但宽散的点云表示关联较弱，不能解读成“被噪声遮住的强关联”。
#
# 颜色给出第三个变量，标明价差最宽的那些分钟落在何处。如果这些点集中在两个坐标轴的极端位置，价格变动最大、订单流最偏向单侧的分钟，恰好也是交易最贵的时候。这正是不能轻易把关联解读为交易机会的现实理由。

# %% [markdown]
# <a id="6-intraday-imbalance-pattern"></a>
#
# ## 6. 不平衡的日内规律
#
# 不平衡会不会在一天之中系统性变化？下面按小时汇总。

# %%
hourly_imbalance = (
    minute_stats.with_columns(pl.col("timestamp").dt.hour().alias("hour"))
    .group_by("hour")
    .agg(
        pl.col("imbalance").mean().alias("avg_imbalance"),
        pl.col("volume").sum().alias("total_volume"),
        pl.col("avg_spread").mean().alias("avg_spread"),
    )
    .sort("hour")
)

# 显示文字：=== 小时规律 ===
print("=== Hourly Pattern ===")
print(hourly_imbalance)

# %%
fig = make_subplots(specs=[[{"secondary_y": True}]])

fig.add_trace(
    go.Bar(
        x=hourly_imbalance["hour"].to_list(),
        y=hourly_imbalance["avg_imbalance"].to_list(),
        name="Avg Imbalance",
        marker_color=[
            COLORS["buy"] if x > 0 else COLORS["sell"]
            for x in hourly_imbalance["avg_imbalance"].to_list()
        ],
    ),
    secondary_y=False,
)

fig.add_trace(
    go.Scatter(
        x=hourly_imbalance["hour"].to_list(),
        y=hourly_imbalance["avg_spread"].to_list(),
        name="Avg Spread",
        mode="lines+markers",
        line=dict(color=COLORS["warm"], width=2),
        marker=dict(size=8),
    ),
    secondary_y=True,
)

# 显示文字：`{SYMBOL}`：交易时段内各小时的平均订单不平衡与价差
# 显示文字：小时（美东时间）
fig.update_layout(
    title=f"{SYMBOL}: average imbalance and spread by hour of the session",
    xaxis_title="Hour (ET)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)

# 显示文字：平均订单不平衡
fig.update_yaxes(title_text="Avg Order Imbalance", secondary_y=False)
# 显示文字：平均价差（基点）
fig.update_yaxes(title_text="Avg Spread (bps)", secondary_y=True)

# 显示文字：每小时一个点，左纵轴是平均订单不平衡，右纵轴是以基点计的平均价差，用来比较两项指标分别在哪个小时达到极值。
show_plotly_with_alt(
    fig,
    "A chart with one point per hour of the session, plotting the average order imbalance on the left vertical axis and the average spread in basis points on the right, so the hour at which each reaches its extreme can be compared.",
)

# %% [markdown]
# 两条序列的极值出现在不同小时，这就是把它们放在同一图上的原因。如果压力总是在开盘到来并逐步缓解，两项指标都应在第一小时最严重，之后一起改善。请从图中辨认各自实际的极值时点，并检查价差最宽的小时是否也是订单流最偏向单侧的小时。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# **1. 每笔成交必须配上发生时生效的报价。** 把合并行情中的买卖价向前填充至各笔成交时间戳，才能进行后续分类。这里必须按截至该时点的最新值关联：每笔成交只能取发生时或之前的最近一次报价，这是下单者当时有可能看到的报价。
#
# **2. Lee–Ready 有两条规则，第二条尤其值得留意。** 偏离报价中点的成交全由报价检验判定。其余依赖最近一次价格变动的方向，证据弱得多。在信任分类汇总前，值得先问当天有多少成交是由第二条规则判断的。
#
# **3. 同期相关不能直接当交易信号。** 把一分钟的不平衡与同一分钟的收益配对，测到的是共同变化。想据此交易，需要在该分钟结束前就预知它的结果。令不平衡相对收益滞后一期，问的才是可交易的问题，测量方法和答案也都会不同。
#
# **4. 把压力指标一起画出来，检查它们是否同时达到极值。** 价差和不平衡都常被作为压力指标。如果它们的极值出现在不同时段，说明两者衡量的现象有别，笼统用“压力”解释会掩盖差异。
#
# **5. 行情失衡时，平均价差说明不了多少。** 尾部这么重时，均值远高于中位数，二者都不能描述一笔典型交易实际付出的成本。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只观察一只股票的一个特殊交易日，选择它正因为它不典型。
# - Lee–Ready 方向是推断出来的。`15_itch_lee_ready` 将其与交易场所的主动方标签比较；这里的分类本身未经真实标签验证。
# - 所报告的关系均为同期关系。本笔记本没有作预测，相关系数不能作预测性解读。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - **分钟柱线**：[`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)，使用预先汇总的数据分析更长的时间尺度。
# - **特征工程（第 8 章）**：用带主动方向的成交构造机器学习模型的微观结构特征。
# - **VPIN（第 8 章）**：以成交量为同步尺度估计知情交易概率。
