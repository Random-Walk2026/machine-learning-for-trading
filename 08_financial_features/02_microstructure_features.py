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
# <a id="microstructure-features"></a>
#
# # 市场微观结构特征
#
# **第 8 章：特征工程**
# **对应小节**：8.2，由价格推导的特征（微观结构）
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 微观结构特征捕捉日频 OHLCV 看不到的市场动态，为**流动性**、**信息流**及**执行质量**提供代理指标。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 计算基于成交的流动性特征（Kyle λ、Amihud、Roll 价差）。
# 2. 理解订单流不平衡及其预测信息。
# 3. 分清**流量特征**与**状态特征**，这是关键区别。
# 4. 辨别哪些特征可作超额收益信号，哪些适合评估交易可行性或成本。
#
# <a id="feature-categories"></a>
#
# ## 特征类别
#
# | 类别 | 特征 | 所需数据 |
# |----------|----------|---------------|
# | **流动性** | Kyle λ、Amihud、Roll | OHLCV 柱线 |
# | **订单流** | OFI、成交强度 | 成交数据 |
# | **订单簿状态** | 价差、深度 | 限价订单簿快照 |
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 使用**真实的纳斯达克 ITCH 数据**。缺少 ITCH 时会明确报错，而不会代入一份合成的演示面板。

# %%
# 中文说明
# 市场微观结构特征：从逐笔数据生成基于成交的流动性和订单流特征。
"""Microstructure Features: trade-based liquidity and order flow features from tick data."""

from __future__ import annotations

from datetime import time

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 后，ml4t 会成为默认 Plotly 模板。
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="data-loading-with-availability-check"></a>
#
# ## 载入数据并检查可用性
#
# 微观结构分析需要高频数据。ITCH 缺失时，加载器会明确报错，不会默默替换为合成数据。

# %% [markdown]
# 由于缺少 ITCH 时加载器会直接停止，成功运行意味着这里确实读到了真实成交数据。

# %%
from data import load_nasdaq_itch

sample = load_nasdaq_itch(message_types=["P"], symbols=["AAPL"])
if len(sample) < 100:
    raise RuntimeError(
        f"Expected NASDAQ ITCH trade data with >=100 rows for AAPL; got {len(sample)}. "
        "Ensure ML4T_DATA_PATH is set and the ITCH dataset is downloaded."
    )
# 显示文字：ITCH 数据可用：已载入 `{len(sample):,}` 条成交消息
print(f"ITCH data available: {len(sample):,} trade messages loaded")

# %%
trades = load_nasdaq_itch(message_types=["P"], symbols=["AAPL", "MSFT", "TSLA"])

# 将以万分之一美元（1/10,000）为单位的价格换算成美元。
trades = trades.with_columns((pl.col("price") / 10000.0).alias("price"))

# 筛选常规交易时段。
trades = trades.filter(
    (pl.col("timestamp").dt.time() >= time(9, 30)) & (pl.col("timestamp").dt.time() < time(16, 0))
).sort(["stock", "timestamp"])

# 显示文字：已载入 `{trades['stock'].n_unique()}` 只股票的 `{len(trades):,}` 笔成交
print(f"Loaded {len(trades):,} trades across {trades['stock'].n_unique()} stocks")
_days = trades["timestamp"].dt.date().n_unique()
# 显示文字：覆盖 `{_days}` 个交易日：`{trades['timestamp'].min()}` 至 `{trades['timestamp'].max()}`
print(
    f"spanning {_days} trading day(s): {trades['timestamp'].min()} to {trades['timestamp'].max()}"
)

# %% [markdown]
# 看下面的任何数字前，先读上方打印的数据跨度。ITCH 示例只有一个交易日，所以每个统计量都来自单一场所一天的成交。这足以展示如何构建特征、各特征对什么变化有反应，却不足以确立其一般规律。在数值容易引人下结论的地方，正文会说明样本能支持何种解释。

# %% [markdown]
# <a id="aggregate-to-bars"></a>
#
# ## 汇总成柱线
#
# 基于成交的这些特征使用汇总后的柱线。日内常用 1m、5m、15m，横截面分析常用日频。


# %%
from ml4t.engineer.features.microstructure import effective_tick_rule


def aggregate_to_bars(
    trades: pl.DataFrame,
    interval: str = "5m",
    stock_col: str = "stock",
    price_col: str = "price",
    volume_col: str = "shares",
) -> pl.DataFrame:
    # 中文说明
    # 将成交汇总为 OHLCV 柱线，先在逐笔层面划分主动买入与卖出量。
    #
    # 订单流不平衡是*流量*特征：必须先判断每笔成交方向，再汇总。聚合前对每笔成交应用价格跳动规则，将其判为买方或卖方发起，因而每根柱线真正区分了 ``buy_volume`` 和 ``sell_volume``。若改为对柱线的*收盘价*分类，只能得到该柱自身收益率的符号，OFI 退化为 +/-1，无法衡量不平衡程度。
    """Aggregate trades to OHLCV bars with a trade-level buy/sell volume split.

    Order flow imbalance is a *flow* feature: it must be built from the sign of
    individual trades and then aggregated. We classify every trade with the tick
    rule (buyer- vs seller-initiated) BEFORE aggregating, so each bar carries a
    genuine ``buy_volume``/``sell_volume`` split. Classifying the bar *close*
    instead would only recover the sign of the bar's own return, collapsing OFI
    to +/-1 rather than measuring imbalance.
    """
    classified = trades.sort([stock_col, "timestamp"]).with_columns(
        effective_tick_rule(price_col).over(stock_col).alias("trade_sign")
    )
    bars = (
        classified.group_by_dynamic("timestamp", every=interval, group_by=stock_col)
        .agg(
            [
                pl.col(price_col).first().alias("open"),
                pl.col(price_col).max().alias("high"),
                pl.col(price_col).min().alias("low"),
                pl.col(price_col).last().alias("close"),
                pl.col(volume_col).sum().alias("volume"),
                pl.len().alias("trade_count"),
                pl.col(volume_col).filter(pl.col("trade_sign") > 0).sum().alias("buy_volume"),
                pl.col(volume_col).filter(pl.col("trade_sign") < 0).sum().alias("sell_volume"),
            ]
        )
        .sort([stock_col, "timestamp"])
    )

    # 添加收益率、美元成交额及基于实际逐笔方向的柱线 OFI。相减前先把股数之和转成有符号类型：``shares`` 为无符号 UInt32，在净卖出柱线上，直接买量减卖量会静默下溢。
    return bars.with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).over(stock_col) - 1).alias("returns"),
            (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
            pl.when((pl.col("buy_volume") + pl.col("sell_volume")) > 0)
            .then(
                (pl.col("buy_volume").cast(pl.Int64) - pl.col("sell_volume").cast(pl.Int64))
                / (pl.col("buy_volume") + pl.col("sell_volume"))
            )
            .otherwise(0.0)
            .alias("ofi"),
        ]
    )


# 创建 5 分钟柱线。
bars = aggregate_to_bars(trades, interval="5m")
# 显示文字：已汇总成 `{len(bars):,}` 根柱线
print(f"Aggregated to {len(bars):,} bars")
print(f"Columns: {bars.columns}")

# 选择一只股票绘图展示。
FOCUS_STOCK = "AAPL"
focus_bars = bars.filter(pl.col("stock") == FOCUS_STOCK).drop_nulls(["returns"])
print(f"\n{FOCUS_STOCK}: {len(focus_bars):,} bars")

# %% [markdown]
# <a id="trade-based-liquidity-features"></a>
#
# ## 基于成交的流动性特征
#
# 下列特征只需要普遍可得的 OHLCV 柱线，可作为市场流动性与交易成本的代理：
#
# | 特征 | 本例中库实际计算的量 | 解读 |
# |---------|-------------------------------|----------------|
# | Kyle λ | 窗口中 \|r\| / (V / V̄) 的均值 | 每单位*相对*成交量对应的收益幅度 |
# | Amihud | 窗口中 \|r\| / DollarVol × 10⁶ 的均值 | 每成交*一百万*美元对应的收益幅度 |
# | Roll 价差 | 2√(-Cov(ΔP_t, ΔP_{t-1})) | 隐含买卖价差 |
#
# 请特别留意 Kyle 一行：`kyle_lambda` 的 `method` 参数默认为 `"ratio"`，而已安装版本中 `method="regression"` 会抛出 `NotImplementedError`。因此这里计算的是表中的比率近似，不是 Kyle（1985）的回归斜率。两者都叫 Kyle lambda，但只有回归法用到协方差，这里运行的是另一种方法。

# %%
from ml4t.engineer.features.microstructure import (
    amihud_illiquidity,
    kyle_lambda,
    roll_spread_estimator,
    trade_intensity,
)

# 计算基于成交的流动性特征。``ofi`` 已在柱线中，由 aggregate_to_bars 按逐笔买卖方向拆分后构建，因此这里无需重复计算。
PERIOD = 20

features_df = focus_bars.with_columns(
    [
        # 流动性指标。
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_lambda"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud"),
        roll_spread_estimator("close", period=PERIOD).alias("roll_spread"),
        trade_intensity("volume", period=PERIOD).alias("trade_intensity"),
    ]
)

features_df = features_df.drop_nulls(["kyle_lambda", "amihud"])

# 显示文字：已计算基于成交的特征：
print("Trade-based features computed:")
features_df.select(["timestamp", "close", "kyle_lambda", "amihud", "roll_spread", "ofi"]).tail(10)

# %% [markdown]
# **解读**：两项指标都是用绝对收益率除以某种成交量，再在窗口中取平均，因此都没有方向，两者的区别全在分母。Kyle 的比率使用*相对于自身滚动均值的成交量*；Amihud 则使用以美元计的成交额。尽管两者都叫“非流动性”，也不能就此假设它们一致。下一幅图下方的相关系数说明两者在本交易日有多一致。

# %% [markdown]
# <a id="kyle-lambda-price-impact"></a>
#
# ### Kyle lambda（价格冲击）
#
# Kyle λ 较高，表示单位成交量伴随较大的价格变动，即市场**流动性差**，交易冲击较高。
#
# Kyle（1985）把 λ 定义为收益率相对带符号订单流的回归斜率：
#
# $$r_t = \lambda \, S_t + \varepsilon_t$$
#
# 已安装的 `ml4t-engineer` 并未拟合这项回归。默认的 `method="ratio"` 计算每根柱线的比率，并在窗口内取平均，成交量先以自身滚动均值归一化：
#
# $$\lambda_{\text{ratio}} = \text{mean}_{t}\!\left(\frac{|r_t|}{V_t / \bar{V}_t}\right)$$
#
# 下图是由第二个公式生成的，读图时应以它为准。两种方法对“流动性更差”的解释方向一致，统计量却不同：比率使用绝对收益，没有正负方向；回归斜率则有符号。

# %%
# 绘制 Kyle lambda。
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[f"{FOCUS_STOCK} Price", "Kyle Lambda (Price Impact)"],
    vertical_spacing=0.1,
)

# 样本只覆盖一个交易时段，所以这里使用全部柱线，没有再截取尾段。
n = min(len(features_df), 200)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Close",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["kyle_lambda"].to_list()[-n:],
        name="Kyle λ",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

# 显示文字：Kyle lambda：`{FOCUS_STOCK}`
fig.update_layout(height=500, title=f"Kyle Lambda - {FOCUS_STOCK}")
# 显示文字：两幅上下排列的图共用 2020 年 1 月某一交易日下午的时间轴。上图的 AAPL 收盘价在午后初段横盘略降，随后持续上涨，最后一小时收在窗口高点。下图用琥珀色填充零值虚线之上的 Kyle lambda，即每单位成交量的价格冲击。左端值最高，随后下降，两点刚过出现明显台阶式下落，此后在较低水平平稳至收盘。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020. The top panel plots the AAPL close, which drifts "
        "sideways and slightly lower through the early afternoon, then climbs steadily "
        "into the final hour to finish at the high of the window. The bottom panel fills "
        "Kyle lambda, the price impact per unit of volume, in amber above a dashed zero "
        "line. It begins at its highest value on the left and declines through the "
        "session, with a distinct step down shortly after two o'clock, after which it "
        "holds a lower and flatter level to the close."
    ),
)

# %% [markdown]
# <a id="amihud-illiquidity"></a>
#
# ### Amihud 非流动性
#
# Amihud 比率衡量每美元成交额对应的绝对收益。数值越高，表示流动性越差。
#
# $$\text{Amihud} = \frac{1}{N} \sum_t \frac{|r_t|}{\text{DollarVolume}_t}$$

# %%
# 比较 Amihud 与 Kyle。
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Kyle Lambda", "Amihud Illiquidity"],
    vertical_spacing=0.1,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["kyle_lambda"].to_list()[-n:],
        name="Kyle λ",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["amihud"].to_list()[-n:],
        name="Amihud",
    ),
    row=2,
    col=1,
)

# 显示文字：流动性指标比较
fig.update_layout(height=500, title="Liquidity Measures Comparison")
# 显示文字：两幅上下排列的图共用 2020 年 1 月某一交易日下午的时间轴。两项指标单位不同，各用自己的纵轴。上图深蓝线为 Kyle lambda，从左端最高值下行，两点刚过出现台阶式下降，随后在低位趋平。下图琥珀色线为 Amihud 非流动性，同一时段走出了不同路径：由左端上升，在窗口中部形成宽峰，随后在最后一小时回落，收在最低点。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020, each on its own vertical scale because the two measures "
        "are in different units. The top panel plots Kyle lambda in dark blue, declining "
        "from its highest value on the left through a step down shortly after two "
        "o'clock to a lower, flatter level for the rest of the window. The bottom panel "
        "plots Amihud illiquidity in amber, which runs the other way over the same hours: "
        "it rises from the left to a broad peak in the middle of the window, then falls "
        "through the last hour to finish at its lowest point."
    ),
)


# 两种相关系数都算，并写明类型。pl.corr 默认计算 Pearson 系数，衡量数值水平是否共同变化；要问“两项指标是否把相同柱线排在流动性差的一端”，应看 Spearman 秩相关。
def fmt(value: float | None, spec: str = "+.3f", absent: str = "undefined") -> str:
    # 中文说明
    # 格式化可能因样本过短而没有定义的统计量。
    #
    # 例如某列恒定、非空行不足两行或数据表为空时，相关系数或中位数无从计算，Polars 会返回空值。这些值在此为 None，`format` 遇到它们会抛出 TypeError，使能在大样本正常运行的笔记本在小样本上中止。
    """Format a statistic that a short sample can leave undefined.

    polars returns a null, not an error, when a correlation or a median has nothing to
    work with: a constant column, fewer than two non-null rows, an empty frame. Those
    arrive here as None and `format` raises TypeError on them, which stops the notebook
    on a smaller slice of data while working on a larger one.
    """
    return absent if value is None else format(value, spec)


corr_pearson = features_df.select(pl.corr("kyle_lambda", "amihud")).item()
corr_spearman = features_df.select(pl.corr("kyle_lambda", "amihud", method="spearman")).item()
# 显示文字：一个交易日 `{len(features_df)}` 根柱线上 Kyle lambda 与 Amihud 的比较：
print(f"Kyle lambda vs Amihud, over {len(features_df)} bars of one session:")
print(f"  Pearson  {fmt(corr_pearson)}")
print(f"  Spearman {fmt(corr_spearman)}")

# %% [markdown]
# 当天两种相关系数都为负，上图也直接显示了这一点：Kyle lambda 在午后持续下降，Amihud 则先升至午间高点，再逐渐回落。读者原本有理由预期两项指标走势一致，这里却看到它们反向变动。应留意相关系数的符号；单只股票一个交易日的数据不足以确定相关程度有多大。
#
# 可以用一个简单的检验比较两个分母：保持收益率和价格不变，将所有成交量乘以同一个常数。Kyle 比率用成交量除以其自身的滚动均值，常数会抵消。Amihud 用以美元计的成交额作分母，常数的影响会保留下来。下方单元执行这一替换，并分别输出两项指标的新值与原值之比。
#
# 这个检验表明，两项指标对成交量计量单位的变化反应不同。单凭这一点无法解释上面的负相关，因为负相关来自整个交易时段内收益率、价格和成交量的共同变化。后面的跨股票比较会通过分解来解释两项指标为何出现分歧。

# %%
# 将所有成交量乘以同一常数，再重新计算：一项指标不变，另一项会变。
VOLUME_SCALE = 10

_scaled = features_df.with_columns((pl.col("volume") * VOLUME_SCALE).alias("volume")).with_columns(
    [
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_scaled"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud_scaled"),
    ]
)
# 显示文字：所有成交量乘以 `{VOLUME_SCALE}` 后，相对原指标比值的中位数：
print(f"with every volume multiplied by {VOLUME_SCALE}, the median ratio to the original:")
# 显示文字：Kyle lambda 指标：`{fmt((_scaled['kyle_scaled'] / _scaled['kyle_lambda']).median(), '.3f')}`
print(f"  Kyle lambda {fmt((_scaled['kyle_scaled'] / _scaled['kyle_lambda']).median(), '.3f')}")
print(f"  Amihud      {fmt((_scaled['amihud_scaled'] / _scaled['amihud']).median(), '.3f')}")

# %% [markdown]
# 替换的结果是 Kyle 比率不变，Amihud 则按乘数的倒数变化。两者的计量基础不同，为其中一项校准的阈值不能直接用于另一项。

# %% [markdown]
# <a id="order-flow-imbalance-ofi"></a>
#
# ## 订单流不平衡（OFI）
#
# OFI 衡量一根柱内主动买量与卖量的不平衡，是**净订单流**的代理：
#
# $$\text{OFI} = \frac{V_{buy} - V_{sell}}{V_{buy} + V_{sell}}$$
#
# **重要**：若缺少交易所提供的买卖标签，就用**价格跳动规则**（Lee–Ready 中的跳动检验），根据成交价变化的符号推断每笔由买方还是卖方发起。必须先在**逐笔**层面分类，再进行汇总，因此 `aggregate_to_bars` 在此区分 `buy_volume`/`sell_volume`。若只对一根*柱线*的收盘价应用跳动规则，OFI 只剩自身收益率的符号（+/-1），得到的是同义反复。正因为如此，OFI 是需要逐笔成交的**流量**特征，不能仅从柱线 OHLCV 恢复。这也是本章区分流量与状态的具体例子。

# %%
# 绘制 OFI。
ofi_colors = [
    COLORS["positive"] if x > 0 else COLORS["negative"] for x in features_df["ofi"].to_list()[-n:]
]

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price", "Order Flow Imbalance (Tick Rule)"],
    vertical_spacing=0.1,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Close",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["ofi"].to_list()[-n:],
        marker_color=ofi_colors,
        name="OFI",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

# 显示文字：订单流不平衡：`{FOCUS_STOCK}`
fig.update_layout(height=500, title=f"Order Flow Imbalance - {FOCUS_STOCK}")
# 显示文字：两幅上下排列的图共用 2020 年 1 月某交易日下午的时间轴。上图的 AAPL 收盘价前段横盘略低，随后升入最后一小时。下图每根柱代表五分钟的订单流不平衡，零值虚线上方的绿柱表示买方占优，下方的红柱表示卖方占优。符号频繁改变，没有持续单向。最高的绿柱在两点之前，最深的红柱出现在窗口的第一根。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020. The top panel plots the AAPL close, flat to slightly "
        "lower early and climbing into the final hour. The bottom panel draws order flow "
        "imbalance as one bar per five-minute bar, green above a dashed zero line where "
        "buying dominates and red below it where selling does. The bars change sign "
        "frequently rather than persisting in one direction; the tallest green bar sits "
        "just before two o'clock and the deepest red bar is the first of the window."
    ),
)

# %% [markdown]
# <a id="feature-timing-alpha-vs-feasibility"></a>
#
# ## 特征的使用时点：超额收益信号与交易可行性
#
# **关键区别**：有些微观结构特征用作超额收益信号，另一些是交易可行性或成本的状态变量。
#
# | 特征 | 类别 | 对滞后的要求 | 用途 |
# |---------|----------|-----------------|----------|
# | **OFI** | 超额收益信号 | 至少滞后 1 根柱 | 预测下一根柱的收益 |
# | **Kyle λ** | 可行性 | 可用当期值 | 估算执行成本 |
# | **Amihud** | 可行性 | 可用当期值 | 决定仓位 |
# | **成交强度** | 市场背景 | 可用当期值 | 识别状态 |
#
# <a id="alpha-features-must-be-lagged"></a>
#
# ### 用作收益预测信号的特征须滞后
#
# 把 OFI 等流量特征作为**预测变量**时，必须滞后以防前视偏差：
#
# ```python
# # WRONG: using contemporaneous OFI to predict same-bar returns
# df["signal"] = df["ofi"]  # Look-ahead!
#
# # CORRECT: use lagged OFI
# df["signal"] = df["ofi"].shift(1)  # Predicts next bar
# ```
#
# <!-- ml4t-zh-fence:4d5ee3c0533488ef -->
# **代码注释（中文对照）**
#
# - 第 1 行：错误做法：用当期订单流失衡（OFI）预测同一根行情柱的收益率。
# - 第 2 行：这里存在前视偏差！
# - 第 4 行：正确做法：使用滞后一期的 OFI。
# - 第 5 行：预测下一根行情柱的收益率。
# <!-- /ml4t-zh-fence -->

# %%
# 对照会泄漏信息的同期读数与真正的前瞻预测读数。
alpha_df = features_df.with_columns(
    # 以下一根柱线的收益率作为预测目标。
    pl.col("returns").shift(-1).alias("fwd_return"),
)
alpha_df = alpha_df.drop_nulls(["ofi", "returns", "fwd_return"])

# 将同一根柱线的 OFI 和收益率比较，会产生机械的强关系。买方占优的柱线往往上涨，把它用作信号等于偷看了结果。
corr_same = alpha_df.select(pl.corr("ofi", "returns")).item()
# 把同一 OFI 与下一根柱线的收益率比较，才是实际可交易的预测信息。
corr_pred = alpha_df.select(pl.corr("ofi", "fwd_return")).item()


def pearson_interval(r: float | None, n: int, z_crit: float = 1.96) -> tuple[float, float] | None:
    # 中文说明
    # 用 Fisher z 变换计算 Pearson 相关系数的 95% 区间。
    #
    # 相关系数没有定义或观测数少于四个时，区间也无定义，返回 None；观测太少会使变换的标准误无法计算。
    """A 95% interval for a Pearson correlation, via the Fisher z transform.

    None when the interval is not defined: an undefined correlation, or fewer than four
    observations, where the transform's standard error divides by zero.
    """
    if r is None or n < 4:
        return None
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se))


_n = len(alpha_df)
# 显示文字：OFI 的预测信息（n=`{_n}` 根柱线）：
print(f"OFI predictive content (n={_n} bars):")
for _label, _r in (
    ("same-bar OFI vs same-bar return", corr_same),
    ("OFI vs next-bar return", corr_pred),
):
    _interval = pearson_interval(_r, _n)
    if _interval is None:
        # 显示文字：`{_label:<34}` `{fmt(_r, '+.4f')}`；在 `{_n}` 根柱线上区间无定义
        print(f"  {_label:<34} {fmt(_r, '+.4f')}   interval undefined on {_n} bars")
        continue
    _lo, _hi = _interval
    _verdict = "excludes zero" if _lo * _hi > 0 else "includes zero"
    print(f"  {_label:<34} {_r:+.4f}   95% interval ({_lo:+.3f}, {_hi:+.3f}), {_verdict}")

# %% [markdown]
# **解读**：同一根柱线配对算出的相关系数更大，但恰恰不能据此交易。买量占优的柱线往往也就是上涨的柱线，这个系数大部分只是把上涨柱的定义读了一遍。如果用它作策略，就等于假设柱线尚未收完便已知其结果。两相关系数之差说明了本例前视偏差的大小。
#
# 滞后相关才是策略可以利用的关系，而本样本无法证明它非零：其置信区间跨越零，同期相关的区间则不跨零。本笔记本意在演示特征构建及前视偏差大小，这两点从单一时段就能看到。滞后 OFI 是否含有可交易信息，需要多个时段、多只股票来检验。区间宽时，应扩大样本，而不是单报点估计。

# %% [markdown]
# <a id="flow-vs-state-critical-distinction"></a>
#
# ## 区分流量与状态
#
# > **注意：不要混淆流量与状态**
# >
# > 许多实务人员把**流量特征**（窗口内发生的事件）与**状态特征**（一个时点的快照）混为一谈。
#
# | 概念 | 例子 | 正确计算方法 |
# |---------|---------|---------------------|
# | **流量** | 过去 5 分钟的成交笔数 | 统计窗口内事件数 |
# | **状态** | 当前买卖价差 | 读取订单簿状态快照 |
# | **流量** | 成交量不平衡 | 分别汇总买量和卖量 |
# | **状态** | 最优买价的挂单深度 | 读取当前订单簿最优档 |
#
# <a id="order-book-spread-a-state-feature"></a>
#
# ### 订单簿价差是一种状态特征
#
# 买卖价差是当前最优档的**状态**属性，无法仅从订单到达的**流量**计算，原因如下：
#
# 1. 撤单会移除挂单，却不在新增到达量中。
# 2. 成交执行也会移除簿上订单。
# 3. 订单簿保留过去的状态，而只看到达量只能捕捉新增。
#
# **正确做法**：重建完整的限价订单簿状态（见第 3 章）。

# %%
# 演示：从到达流估算的“价差”并非真实买卖价差。
# 显示文字：订单簿状态重建请见第 3 章笔记本。
print("For LOB state reconstruction, see Chapter 3 notebooks.")
# 显示文字：本笔记本侧重基于成交的特征，仅包含流量信息。
print("This notebook focuses on trade-based features (flow only).")

# %% [markdown]
# <a id="composite-liquidity-score"></a>
#
# ## 综合流动性评分
#
# 先分别将多项流动性指标标准化为 z 分数，再相加形成一个综合分数。
#
# <a id="scope-descriptive-composite-construction-not-a-prediction-signal"></a>
#
# ### 适用范围：描述性综合指标
#
# 下方 z 分数使用各指标在整个历史上的**全样本**均值和标准差。综合值*事后*刻画了三种非流动性指标在这个样本上如何结合，正适合下方的展示图。它**不具备防前视性质**：标准化用了包括未来柱线在内的全历史均值和方差，故 `illiquidity_score` 含有其所关联柱线之后的信息。如果把它交给回归模型，拟合结果将部分依赖模型当时不可能知道的信息。
#
# [`06_robustness_sensitivity.py`](06_robustness_sensitivity.ipynb) 演示了不会泄漏未来信息的构造方法，如扩展窗口百分位和滚动 z 分数，用扩展窗口分位数为状态变量划分阈值。`case_studies/*/data/features/` 下的各案例特征管线也演示了如何在滚动向前验证的各折内构建生产特征。

# %%
# 将各特征标准化为 z 分数，为演示而使用全样本。
liquidity_features = ["kyle_lambda", "amihud", "roll_spread"]

for feat in liquidity_features:
    mean_val = features_df[feat].mean()
    std_val = features_df[feat].std()
    if std_val is None or std_val == 0:
        std_val = 1.0
    features_df = features_df.with_columns(
        ((pl.col(feat) - mean_val) / std_val).alias(f"{feat}_z")
    )  # 此处为全样本 z 分数；生产中应使用滚动窗口。

# 综合非流动性评分。
features_df = features_df.with_columns(
    (pl.col("kyle_lambda_z") + pl.col("amihud_z") + pl.col("roll_spread_z")).alias(
        "illiquidity_score"
    )
)

# %%
# 综合图表。
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price", "Illiquidity Score", "Order Flow Imbalance", "Trade Intensity"],
    vertical_spacing=0.05,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Price",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["illiquidity_score"].to_list()[-n:],
        name="Illiquidity",
        fill="tozeroy",
        line=dict(color=COLORS["negative"]),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["ofi"].to_list()[-n:],
        marker_color=ofi_colors,
        name="OFI",
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["trade_intensity"].to_list()[-n:],
        name="Intensity",
        line=dict(color=COLORS["slate"]),
    ),
    row=4,
    col=1,
)
fig.add_hline(y=1.0, line_dash="dash", line_color=COLORS["neutral"], row=4, col=1)

# 显示文字：微观结构综合图：`{FOCUS_STOCK}`
fig.update_layout(height=700, title=f"Microstructure Dashboard - {FOCUS_STOCK}", showlegend=False)
# 显示文字：四幅上下排列的图共用一条时间轴，覆盖 2020 年 1 月某个交易日的下午。第一幅显示 AAPL 的收盘价，前段横盘略降，临近最后一小时时已在上涨。第二幅以零线为基准，用红色填充综合非流动性评分：评分在窗口前段为正，在窗口中部附近见顶，两点半前不久跌破零，随后逐渐下行，收盘时达到最低值。第三幅再次以柱形显示订单流不平衡，买方占优为绿色，卖方占优为红色。第四幅显示成交强度，并在数值 1 处画出水平虚线作为参照。除午后中段出现一次尖峰、窗口最末端有所上升外，成交强度在大部分时间里都接近这条线。
show_plotly_with_alt(
    fig,
    (
        "Four stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020. The first plots the AAPL close, flat to slightly lower "
        "early and climbing into the final hour. The second fills the composite "
        "illiquidity score in red around a zero line: positive through the first part of "
        "the window with a peak near its middle, crossing below zero shortly before half "
        "past two, then drifting down to its most negative value at the close. The third "
        "repeats the order flow imbalance bars, green where buying dominates and red "
        "where selling does. The fourth plots trade intensity against a dashed reference "
        "line at one, close to that line for most of the window apart from a tall spike "
        "in the middle of the afternoon and a rise at the very end."
    ),
)

# %% [markdown]
# <a id="cross-stock-comparison"></a>
#
# ## 跨股票比较
#
# 微观结构特征可帮助识别哪些股票流动性较好、交易成本相应较低。

# %% [markdown]
# 下方汇总同时列出两种估计量及其构成要素，让排序差异有据可查。最后一列取 Amihud 每根柱线上的原始比率，然后在柱线间取中位数；这是比率的中位数。若先分别求中位数再相除，就会抛弃每笔收益与相应美元成交额的配对关系，股票排序可能改变。

# %%
# 为所有股票计算特征。
all_features = bars.with_columns(
    [
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_lambda"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud"),
    ]
).drop_nulls(["kyle_lambda", "amihud"])

# 按股票汇总。
summary = (
    all_features.group_by("stock")
    .agg(
        [
            pl.col("kyle_lambda").median().alias("kyle_median"),
            pl.col("amihud").median().alias("amihud_median"),
            # 构成各估计量的原始数量，见单元下方说明。
            pl.col("returns").abs().median().alias("abs_return_median"),
            (pl.col("close") * pl.col("volume")).median().alias("dollar_volume_median"),
            (pl.col("returns").abs() / (pl.col("close") * pl.col("volume")) * 1e6)
            .median()
            .alias("return_per_mm"),
            pl.len().alias("n_bars"),
        ]
    )
    .sort("kyle_median")
)

# 显示文字：按股票汇总的流动性：
print("Liquidity Summary by Stock:")
print(summary)

print()
# 显示文字：从最小值到最大值的排序：
print("orderings, smallest value first:")
for _col, _label in (
    ("kyle_median", "Kyle lambda"),
    ("amihud_median", "Amihud"),
    ("abs_return_median", "median |return| per bar"),
    ("dollar_volume_median", "median dollar volume per bar"),
    ("return_per_mm", "median |return| per million dollars"),
):
    print(f"  {_label:<36} {' < '.join(summary.sort(_col)['stock'].to_list())}")

# %% [markdown]
# **解读**：解读任一项之前，先比较上方两种排序。这个交易日的差别并非仅限于相近名次的小交换。读两张名单，区分有多少只是顺序调整，又有多少是真正的颠倒。若把一项指标当作唯一流动性排名并据此定仓，相对于另一项指标，仓位就可能正好倒过来。
#
# 两者都没有算错。上方五种排序说明分歧从哪里来。将 Kyle 排序与绝对收益中位数对照，再把 Amihud 排序与每百万美元成交额对应的绝对收益中位数对照。每种估计量都与其中一个原始量的排序一致。
#
# 差别来自分母。Kyle 以成交量相对于自身滚动均值的倍数作分母，一般柱线该倍数接近一，因此在股票之间主要按典型收益幅度排序。Amihud 用以美元计的成交额作分母，而各股票成交额可相差很大，所以它按每美元成交额对应的收益排序。若一只股票的收益幅度最大、成交额也最大，就可能在一张表中最不流动，在另一张表中却最流动。完全反转只是这三只股票在这个时段的表现，并非必然；普遍成立的是两种估计量按不同数量排序，可用上述各表逐一检查。
#
# 因此，实务中使用“非流动性”必须说明具体度量，约束可交易性的规则也应明确用哪项、为什么。一个时段、三只股票不足以回答更广的问题。这些排序仅说明两个代理指标可以相差多远，不能用来估计这三只股票的一般流动性。生产环境会将这些特征输入限制仓位规模的规则（见 `06_robustness_sensitivity`）。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="trade-based-features-ohlcv"></a>
#
# ### 基于成交的特征（OHLCV）
#
# | 特征 | 库函数 | 用途 |
# |---------|------------------|----------|
# | Kyle λ | `kyle_lambda()` | 估计价格冲击 |
# | Amihud | `amihud_illiquidity()` | 非流动性溢价 |
# | Roll 价差 | `roll_spread_estimator()` | 交易成本代理指标 |
# | OFI | `effective_tick_rule()` 加上按柱线汇总主动买量与卖量 | 短期预测 |
# | 成交强度 | `trade_intensity()` | 识别交易活跃状态 |
#
# <a id="critical-distinctions"></a>
#
# ### 关键区别
#
# 1. **超额收益信号与交易可行性**：OFI 用作收益信号时须滞后使用；Kyle λ 用于衡量交易可行性，可直接使用。
# 2. **流量与状态**：逐笔成交事件流不等于订单簿状态，不能由成交流计算“价差”。
# 3. **数据要求**：Kyle λ、Amihud 和 Roll 价差可用 OHLCV 柱线计算。OFI 是流量特征，须先按价格跳动规则对每笔成交分类，再汇总。真正的限价订单簿特征需要订单簿快照。
#
# <a id="integration-with-strategy"></a>
#
# ### 与策略结合
#
# - **交易可行性约束**：用 Kyle λ 和 Amihud 确定仓位规模，筛除流动性差的股票。
# - **成本估计**：在交易成本模型中使用 Roll 价差估计量。
# - **超额收益信号**：用滞后的 OFI 和成交强度进行短期预测。
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - `03_structural_cross_instrument_features`：跨资产、持有收益及期权隐含特征（§8.3）。
# - `04_fundamentals_macro_calendar`：基本面、宏观及日历特征（§8.4）。
