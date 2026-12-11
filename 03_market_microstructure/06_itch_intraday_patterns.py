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
# <a id="intraday-patterns-volume-and-volatility-dynamics"></a>
#
# # 日内模式：成交量与波动率的变化
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用 ITCH 成交数据，量化纳斯达克高、中、低流动性股票的日内成交量 U 形，并生成 §3.1 和 §3.3 引用的 30 分钟分辨率对照图。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成后，你将能够：
#
# - 将逐笔成交重采样为 30 分钟成交量柱，辨认开盘和收盘高峰以及午间低谷。
# - 跨流动性组别比较日内模式（TSLA、中等流动性股票、不活跃股票），量化开盘相对午间的成交量比率。
# - 将 U 形模式与第 8 章的特征设计联系起来，包括日内时段特征与按成交量归一化的信号。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.1 介绍日内订单流，§3.3 的典型事实小节讨论日内 U 形。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 需要 `03_market_microstructure/output/nasdaq_itch/trading_activity/trades.parquet` 中补全字段的统一成交 Parquet，以及配套的 `trade_summary.parquet`（用于选出各流动性组别的证券）。二者均由 `05_itch_trading_activity` 生成。
#
# ---

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 日内模式：从纳斯达克 ITCH 数据观察成交量与波动率的变化。
"""Intraday Patterns — volume and volatility dynamics from NASDAQ ITCH data."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_nasdaq_itch
from utils.paths import display_path, get_output_dir, require_chapter_inputs
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `MIN_TRADES_LOW` 是代表低流动性组的证券必须达到的最低活动水平。一只全天仅有几笔成交的股票在图上可能只有两个点，无法呈现日内形态；设下限后，可选出活跃度最低、但仍足以展示形态的证券。
#
# `PATTERN_TICKERS` 是计算总体 U 形时纳入的最活跃证券数。用太少的证券，一只股票当天的活动就可能左右曲线；把全部证券都纳入，数千只交易极少的股票又可能淹没规律。
#
# `PATTERN_FREQ` 设定汇总时的柱宽。以三十分钟为间隔，一个时段有十三根柱，既能区分开盘、收盘和日中，每根柱也有足够的实际成交量。

# %% tags=["parameters"]
MIN_TRADES_LOW = 500
PATTERN_TICKERS = 20
PATTERN_FREQ = "30m"

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
TRADING_ACTIVITY_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"

# 显示文字：输入目录（消息）：`{display_path(MESSAGE_DIR)}`
print(f"Input directory (messages): {display_path(MESSAGE_DIR)}")
# 显示文字：输入目录（成交汇总）：`{display_path(TRADING_ACTIVITY_DIR)}`
print(f"Input directory (trade summary): {display_path(TRADING_ACTIVITY_DIR)}")

# %% [markdown]
# <a id="2-load-trade-data"></a>
#
# ## 2. 加载成交数据
#
# 读取 `05_itch_trading_activity` 的输出：
#
# - `trade_summary.parquet`：按证券汇总的统计量，用于选取样本。
# - `trades.parquet`：统一逐笔成交明细，用于分析。
#
# `trades.parquet` 是 `05_itch_trading_activity` 将每条 `E` 与 `C` 成交归属到证券后生成的表。直接复用它，两个 Notebook 的成交口径便能一致。

# %%
# 加载 Notebook 05 的成交汇总与统一成交明细
TRADE_SUMMARY_PATH = TRADING_ACTIVITY_DIR / "trade_summary.parquet"
TRADES_PATH = TRADING_ACTIVITY_DIR / "trades.parquet"

# 若用熟悉的代码代替数据中实际交易的证券，程序可能运行结束却无图可画；这里中止并说明缺少什么。
require_chapter_inputs(
    {
        MESSAGE_DIR: "01_itch_parser",
        TRADE_SUMMARY_PATH: "05_itch_trading_activity",
        TRADES_PATH: "05_itch_trading_activity",
    }
)

# 加载成交汇总，用于选择股票
trade_summary = pl.read_parquet(TRADE_SUMMARY_PATH)
# 显式按成交额排序，确保选取正确
trade_summary = trade_summary.sort("total_value", descending=True)
trade_col = next(
    (c for c in ("trade_count", "n_trades", "total_trades") if c in trade_summary.columns),
    None,
)
if trade_col is None:
    # 没有成交笔数列时，改取按成交额排名的前一半
    active_summary = trade_summary.head(len(trade_summary) // 2)
else:
    active_summary = trade_summary.filter(pl.col(trade_col) >= MIN_TRADES_LOW)
num_syms = len(active_summary)
high_sym = active_summary["ticker"][0]  # 仍有交易、成交额最高
mid_sym = active_summary["ticker"][num_syms // 2]  # 活跃范围的中间位置
low_sym = active_summary["ticker"][-1]  # 达到最低活跃门槛后成交额最小
# 显示文字：已载入 `{len(trade_summary)}` 只证券的成交汇总，其中 `{num_syms}` 只超过最低活跃门槛
print(f"Loaded trade summary: {len(trade_summary)} tickers; {num_syms} above min-activity floor")

# 加载统一成交明细，以同一来源定义成交提取口径
all_trades = pl.read_parquet(TRADES_PATH)
# 显示文字：已载入统一成交明细：`{len(all_trades):,}` 笔
print(f"Loaded canonical trades: {len(all_trades):,} trades")
if "msg_type" in all_trades.columns:
    msg_breakdown = all_trades.group_by("msg_type").len().sort("msg_type")
    # 显示文字：消息类型构成：
    print("  Message type breakdown:")
    for row in msg_breakdown.iter_rows():
        print(f"    {row[0]}: {row[1]:>12,}")

# 显示文字：选作分析的证券：
print("\nSelected tickers for analysis:")
# 显示文字：高流动性：`{high_sym}`
print(f"  High liquidity:   {high_sym}")
# 显示文字：中等流动性：`{mid_sym}`
print(f"  Medium liquidity: {mid_sym}")
# 显示文字：低流动性：`{low_sym}`
print(f"  Low liquidity:    {low_sym}")


# %% [markdown]
# <a id="3-intraday-volume-and-price-by-liquidity-tier"></a>
#
# ## 3. 各流动性组的日内成交量与价格
#
# 从高、中、低流动性组各选一只股票，按固定时间间隔汇总各股的逐笔成交，再对照成交量图和价格图，观察两者的日内变化。对低流动性股票采用较长的时间间隔，这样即使成交稀疏，也能看清日内形态。


# %%
def intraday_resample(trades_df: pl.DataFrame, ticker: str, freq: str = "5m") -> pl.DataFrame:
    # 中文说明
    # 筛选单只证券的成交并重采样为日内柱。
    #
    # 参数：
    #     trades_df：Notebook 05 生成的统一成交数据框（trades.parquet）。
    #     ticker：要筛选的证券代码。
    #     freq：柱频率，例如 "5m"、"15m"、"30m"。
    #
    # 返回值：
    #     数据框，列为 timestamp、shares、value、price、vwap、trade_count。
    """
    Filter trades for a single ticker and resample to intraday bars.

    Args:
        trades_df: Canonical trades DataFrame from notebook 05 (trades.parquet)
        ticker: Stock symbol to filter
        freq: Bar frequency (e.g., "5m", "15m", "30m")

    Returns:
        DataFrame with columns: timestamp, shares, value, price, vwap, trade_count
    """
    if trades_df is None or len(trades_df) == 0:
        return pl.DataFrame()

    # 按证券代码筛选
    df = trades_df.filter(pl.col("ticker") == ticker)
    if len(df) == 0:
        return pl.DataFrame()

    # 确保所需列齐备，缺少成交额时计算
    required = ["timestamp", "shares", "price"]
    if not all(c in df.columns for c in required):
        return pl.DataFrame()

    if "value" not in df.columns:
        df = df.with_columns((pl.col("shares") * pl.col("price")).alias("value"))

    df = df.select(["timestamp", "shares", "price", "value"]).sort("timestamp")

    # 使用 group_by_dynamic 重采样生成时间柱
    bars = df.group_by_dynamic("timestamp", every=freq).agg(
        [
            pl.col("shares").sum().alias("shares"),
            pl.col("value").sum().alias("value"),
            pl.col("price").last().alias("price"),
            pl.len().alias("trade_count"),
        ]
    )

    # 计算成交量加权平均价（VWAP）
    bars = bars.with_columns(
        pl.when(pl.col("shares") > 0)
        .then(pl.col("value") / pl.col("shares"))
        .otherwise(None)
        .alias("vwap")
    )

    bars = bars.drop_nulls(subset=["price"])
    return bars


# %% [markdown]
# <a id="plot-intraday-bars"></a>
#
# ### 绘制日内柱
#
# 将单只证券的成交重采样，并列展示成交量与价格模式。


# %%
def plot_intraday_bars(trades_df: pl.DataFrame, ticker: str, freq: str = "5m") -> None:
    # 中文说明
    # 重采样该证券的成交，绘制成交量和价格模式。
    """Resample trades for ticker and plot volume and price patterns."""
    bars = intraday_resample(trades_df, ticker, freq)
    if len(bars) == 0:
        # 显示文字：找不到 `{ticker}` 的成交数据。
        print(f"No trade data found for {ticker}.")
        return

    # 转为 pandas 数据，以供 matplotlib 绘图
    bars_pd = bars.to_pandas()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    # 显示文字：`{ticker}`：以 `{freq}` 为间隔的日内交易
    fig.suptitle(f"{ticker}: intraday trading in {freq} bars", fontsize=14)

    ax1 = axes[0]
    # 显示文字：成交股数
    ax1.bar(
        bars_pd["timestamp"],
        bars_pd["shares"],
        alpha=0.7,
        color=COLORS["blue"],
        label="Shares traded",
    )
    ax1.set_ylabel("Shares traded")
    ax1.legend(loc="upper left")

    ax1_2 = ax1.twinx()
    # 显示文字：成交
    ax1_2.plot(bars_pd["timestamp"], bars_pd["trade_count"], color=COLORS["amber"], label="Trades")
    # 显示文字：成交笔数
    ax1_2.set_ylabel("Number of trades")
    ax1_2.legend(loc="upper right")

    ax2 = axes[1]
    # 显示文字：最后一笔成交价
    ax2.plot(
        bars_pd["timestamp"], bars_pd["price"], label="Last trade price", color=COLORS["slate"]
    )
    # 显示文字：成交量加权平均价
    ax2.plot(
        bars_pd["timestamp"],
        bars_pd["vwap"],
        label="Volume-weighted average price",
        color=COLORS["copper"],
        linestyle="--",
    )
    # 显示文字：价格（美元，$）
    ax2.set_ylabel("Price ($)")
    # 显示文字：时间（US/Eastern）
    ax2.set_xlabel("Time (US/Eastern)")
    ax2.legend()

    # 显示文字：`{ticker}` 的上下两图共用一个交易时段的时间轴。上图以柱形表示每个 `{freq}` 时段的成交股数，另用对应右侧纵轴的折线表示该时段的成交笔数。下图画两条价格线，分别为最后成交价和该柱的成交量加权平均价，后者用虚线。
    show_with_alt(
        fig,
        f"Two stacked panels for {ticker} sharing a clock-time axis over one session. The upper panel is a bar chart of shares traded in each {freq} bar, with a line on a second vertical axis giving the number of trades in the same bar. The lower panel plots two price lines, the last trade price and the volume-weighted average price of the bar, the second dashed.",
    )


# %%
# 显示文字：高成交量证券：`{high_sym}`
print(f"High-Volume Ticker: {high_sym}")
plot_intraday_bars(all_trades, high_sym, freq="5m")

# %%
# 显示文字：中等成交量证券：`{mid_sym}`
print(f"Medium-Volume Ticker: {mid_sym}")
plot_intraday_bars(all_trades, mid_sym, freq="5m")

# %%
# 显示文字：低成交量证券：`{low_sym}`
print(f"Low-Volume Ticker: {low_sym}")
plot_intraday_bars(all_trades, low_sym, freq="15m")  # 稀疏数据使用较长的时间柱


# %% [markdown]
# <a id="4-the-intraday-u-shape"></a>
#
# ## 4. 日内 U 形
#
# 选取交易最活跃的前 20 只证券，先计算每只证券各时段的成交量占其全天成交量的比例，再按时段对这些比例取平均，就能看到典型的 U 形：成交集中在开盘和收盘时段，午间较为清淡。
#
# - **开盘成交量高**：市场进行价格发现，价格逐步反映隔夜信息。
# - **午间成交量低**：机构交易活动减少，形成“午间低谷”。
# - **收盘成交量高**：投资组合再平衡、指数套利和收盘市价单（MOC）推动成交量上升。
#
# 第 8 章依据这一规律构造特征，通过对日内时段直接编码来反映成交量的变化模式。


# %%
def compute_intraday_pattern(
    trades_df: pl.DataFrame, tickers: list[str], freq: str = "30m"
) -> pl.DataFrame:
    # 中文说明
    # 计算多只证券的平均日内模式。
    #
    # 参数：
    #     trades_df：Notebook 05 的统一成交数据框。
    #     tickers：要分析的证券代码列表。
    #     freq：柱频率，例如 "30m"。
    #
    # 返回值：
    #     数据框，含 time_slot、vol_pct、trade_count、ticker。
    """
    Compute average intraday patterns across multiple tickers.

    Args:
        trades_df: Canonical trades DataFrame from notebook 05
        tickers: List of stock symbols to analyze
        freq: Bar frequency (e.g., "30m")

    Returns:
        DataFrame with time_slot, vol_pct, trade_count, ticker
    """
    all_patterns = []

    for ticker in tickers:
        bars = intraday_resample(trades_df, ticker, freq)
        if len(bars) == 0:
            continue

        # 提取小时并计算相对指标
        bars = bars.with_columns(
            pl.col("timestamp").dt.hour().alias("hour"),
            pl.col("timestamp").dt.minute().alias("minute"),
        )

        # 计算日内时段，以小数小时表示，例如 9:30 → 9.5
        bars = bars.with_columns((pl.col("hour") + pl.col("minute") / 60).alias("time_slot"))

        # 把每根柱的成交量表示为该证券全天成交量的比例，使超大盘和中盘股对平均形态的贡献相等，不按体量分配权重。
        total_vol = bars["shares"].sum()
        if total_vol > 0:
            bars = bars.with_columns(
                (pl.col("shares") / total_vol).alias("vol_pct"),
                pl.lit(ticker).alias("ticker"),
            )
            all_patterns.append(bars.select(["time_slot", "vol_pct", "trade_count", "ticker"]))

    if not all_patterns:
        return pl.DataFrame()

    return pl.concat(all_patterns)


# %%
top_tickers = trade_summary.head(PATTERN_TICKERS)["ticker"].to_list()
pattern_df = compute_intraday_pattern(all_trades, top_tickers, freq=PATTERN_FREQ)
assert not pattern_df.is_empty(), (
    f"None of the {len(top_tickers)} most active tickers produced intraday bars; the "
    f"trade table is empty or carries no usable timestamps."
)

hourly_pattern = (
    pattern_df.group_by("time_slot")
    .agg(
        pl.col("vol_pct").mean().alias("avg_vol_pct"),
        pl.col("vol_pct").std().alias("std_vol_pct"),
        pl.col("trade_count").mean().alias("avg_trades"),
    )
    .sort("time_slot")
    # 只取常规交易时段。盘前、盘后有不同的参与者，混在一起会压平要测量的形态。
    .filter((pl.col("time_slot") >= 9.5) & (pl.col("time_slot") <= 16))
)

# %%
times = hourly_pattern["time_slot"].to_numpy()
vol_pct = hourly_pattern["avg_vol_pct"].to_numpy() * 100
vol_std = hourly_pattern["std_vol_pct"].to_numpy() * 100
trades = hourly_pattern["avg_trades"].to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 显示文字：跨证券的 ±1 个标准差
axes[0].fill_between(
    times,
    vol_pct - vol_std,
    vol_pct + vol_std,
    alpha=0.3,
    color=COLORS["blue"],
    label="±1 standard deviation across tickers",
)
# 显示文字：均值
axes[0].plot(times, vol_pct, color=COLORS["blue"], linewidth=2, marker="o", label="Mean")
# 显示文字：日内时刻（US/Eastern，以小时计）
axes[0].set_xlabel("Time of day (US/Eastern, hours)")
# 显示文字：占该证券全天成交量的比例（%）
axes[0].set_ylabel("Share of the ticker's daily volume (%)")
# 显示文字：各时段的成交量分布：最活跃证券的平均值
axes[0].set_title("Volume by time of day, averaged over the most active tickers")
# 显示文字：成交量均匀分布时的水平
axes[0].axhline(
    100 / len(times),
    color=COLORS["negative"],
    linestyle="--",
    label="Even across the session",
)
axes[0].legend()
axes[0].set_xlim(9.5, 16)

axes[1].bar(times, trades, width=0.4, alpha=0.7, color=COLORS["blue"])
axes[1].set_xlabel("Time of day (US/Eastern, hours)")
# 显示文字：每根 `{PATTERN_FREQ}` 柱的平均成交笔数
axes[1].set_ylabel(f"Mean trades per {PATTERN_FREQ} bar")
# 显示文字：同一组证券的分时成交笔数
axes[1].set_title("Number of trades by time of day, the same tickers")
axes[1].set_xlim(9.5, 16)

# 显示文字：左右两图的横轴均从 09:30 开盘到 16:00 收盘。左图用带圆点的折线表示每根柱占该证券全天成交量的平均比例，阴影带为证券间一个标准差，水平虚线标出全时段均分时的水平。右图以柱形表示相同时段内每根柱的平均成交笔数。
show_with_alt(
    fig,
    "Two panels side by side, both against time of day from the 09:30 open to the 16:00 close. The left plots the mean share of a ticker's daily volume falling in each bar as a line with circular markers, inside a shaded band of one standard deviation across tickers, with a dashed horizontal line marking the level an even split across the session would give. The right is a bar chart of the mean number of trades in each bar over the same hours.",
)

# 用时钟时刻标记各柱。柱数取决于 PATTERN_FREQ，中间位置的索引并不代表固定时刻。


def slot_label(slot: float) -> str:
    # 中文说明
    # 把 12.5 等小数小时转为时钟时间。
    """Render a decimal hour such as 12.5 as a clock time."""
    hour, minute = divmod(round(slot * 60), 60)
    return f"{hour:02d}:{minute:02d}"


midday = int(np.argmin(np.abs(times - 12.5)))
# 显示文字：各 `{PATTERN_FREQ}` 柱占全天成交量的比例，对所选证券取平均：
print(f"Share of daily volume by {PATTERN_FREQ} bar, averaged over the selected tickers:")
# 显示文字：开盘柱（`{slot_label(times[0])}`）：`{vol_pct[0]:.1f}`%
print(f"  Opening bar   ({slot_label(times[0])}): {vol_pct[0]:.1f}%")
# 显示文字：午间柱（`{slot_label(times[midday])}`）：`{vol_pct[midday]:.1f}`%
print(f"  Midday bar    ({slot_label(times[midday])}): {vol_pct[midday]:.1f}%")
# 显示文字：收盘柱（`{slot_label(times[-1])}`）：`{vol_pct[-1]:.1f}`%
print(f"  Closing bar   ({slot_label(times[-1])}): {vol_pct[-1]:.1f}%")
# 显示文字：开盘、收盘柱相对午间柱的倍数：`{(vol_pct[0] + vol_pct[-1]) / (2 * vol_pct[midday]):.1f}` 倍
print(
    f"  Opening and closing bars against the midday bar: "
    f"{(vol_pct[0] + vol_pct[-1]) / (2 * vol_pct[midday]):.1f}x"
)


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **成交量在交易时段内分布不均。** 开盘柱和收盘柱的成交量是午间柱的数倍。上图标出了成交量均匀分布时每根柱应占的份额，输出的比值则给出了开盘柱和收盘柱的平均成交量是午间柱的多少倍。按柱估算波动率、价差或平均每笔成交量等统计量时，估算所用的样本量会随柱所在的时段而显著变化。
# 2. **先逐股归一化，再对日内形态取平均。** 将每根柱的成交量表示为该股全天成交量的比例，这样得到的平均值才能反映日内形态，避免结果由成交量最大的股票主导。
# 3. **按实际时刻解读每根柱。** 柱数取决于所选频率。使用 15 分钟柱和 30 分钟柱时，“中间一根”对应的时刻不同，按一种频率标注的时刻用在另一种频率上就会出错。
# 4. **日内时段本身就是特征。** 第 8 章直接对日内时段进行编码，这一特征所反映的成交量规律正如上图所示。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 数据仅覆盖一个交易场所的一个交易日。成交量的日内 U 形分布是已得到广泛验证的规律，这里的单日数据仅用于展示这一规律。
# - 三个流动性层级的面板各展示一只按成交额选出的股票，用于说明不同活跃程度下的日内形态。要检验这种形态是否随流动性系统性变化，需要使用整个股票横截面。
# - 仅使用常规交易时段的数据。盘前和盘后的柱已剔除。
#
# **下一步**：`07_itch_stylized_facts` 讨论买卖价反弹与流动性。
#
# ---
#
# <a id="reference"></a>
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
