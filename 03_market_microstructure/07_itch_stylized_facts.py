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
# <a id="microstructure-stylized-facts-bid-ask-bounce-and-liquidity"></a>
#
# # 市场微观结构的典型事实：买卖价反弹与流动性
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用由 NASDAQ ITCH 生成的成交数据演示 §3.3 的两个典型事实。其一是买卖价反弹，表现为逐笔成交收益率具有负的一阶自相关；其二是股票之间的流动性差异，这也是第 19 章建立价格冲击模型的出发点。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 计算逐笔成交收益率的 1 阶滞后自相关，并用买卖价反弹解释为什么一般股票的该指标为负。
# - 比较高、中、低流动性股票的成交量、成交额、平均每笔成交量和日内波动率。
# - 判断何时该用买卖报价中点收益率替代成交价收益率，以避开微观结构噪声。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.3《从原始消息到限价订单簿》中有关买卖价反弹的典型事实小节。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 标准的补全成交字段的 Parquet 文件 `03_market_microstructure/output/nasdaq_itch/trading_activity/trades.parquet`，以及配套的 `trade_summary.parquet`（用于选股和比较流动性），都由 `05_itch_trading_activity` 生成。
# - 绘制订单到达图需使用 `01_itch_parser` 生成的 ITCH `A`/`F`/`X` 消息 Parquet 文件，标准路径为 `data/equities/market/microstructure/nasdaq_itch/messages/`。
#
# ---

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 微观结构的典型事实：买卖价反弹、订单流的动态变化与流动性的差异。
"""Microstructure Stylized Facts — bid-ask bounce, order flow dynamics, and the liquidity spectrum."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
from IPython.display import display  # noqa: F401

from data.equities.loader import load_nasdaq_itch
from utils.paths import display_path, get_output_dir, require_chapter_inputs
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明的参数
#
# `MIN_TRADES` 是股票入选的最低门槛。最后一节比较三个流动性层级，这里先声明门槛，到划分层级时再解释。

# %% tags=["parameters"]
MIN_TRADES = 500

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")

# 输入：已解析的消息位于加载器使用的标准路径下（不在 output/ 内）。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输入：笔记本 05（trading_activity_overview）生成的成交汇总。
TRADING_ACTIVITY_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"
ENRICHED_DIR = NASDAQ_ITCH_OUTPUT / "enriched"

# 显示文字：输入目录（消息）：`{display_path(MESSAGE_DIR)}`
print(f"Input directory (messages): {display_path(MESSAGE_DIR)}")
# 显示文字：输入目录（成交汇总）：`{display_path(TRADING_ACTIVITY_DIR)}`
print(f"Input directory (trade summary): {display_path(TRADING_ACTIVITY_DIR)}")

# %% [markdown]
# <a id="2-load-trade-data"></a>
#
# ## 2. 载入成交数据
#
# 载入 `05_itch_trading_activity` 的输出：
# - `trade_summary.parquet`：按股票代码汇总的统计量，用于选择标的。
# - `trades.parquet`：标准逐笔成交数据，用于后续分析。
#
# 标准成交文件包含已补全的 E/C 数据，由 `05_itch_trading_activity` 将这些成交归入相应的股票。

# %%
# 加载 Notebook 05 的成交汇总与统一成交明细
TRADE_SUMMARY_PATH = TRADING_ACTIVITY_DIR / "trade_summary.parquet"
TRADES_PATH = TRADING_ACTIVITY_DIR / "trades.parquet"

# 若将数据中实际交易的股票换成几只熟悉的股票，程序虽能跑完，多数图却会是空的。因此在此停止并说明缺哪些数据。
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
num_syms = len(trade_summary)
high_sym = trade_summary["ticker"][0]  # 成交额最高
mid_sym = trade_summary["ticker"][num_syms // 2]  # 居中
low_sym = trade_summary["ticker"][-1]  # 成交额最低
# 显示文字：已载入成交汇总，共 `{num_syms}` 只股票
print(f"Loaded trade summary: {num_syms} tickers")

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
# <a id="intraday-resampling"></a>
#
# ### 日内重采样
#
# 将逐笔成交数据重采样为固定时间间隔的柱线，以分析日内规律。


# %%
def intraday_resample(trades_df: pl.DataFrame, ticker: str, freq: str = "5m") -> pl.DataFrame:
    # 中文说明
    # 筛选单只股票的成交，重采样为日内柱线。
    #
    # 参数：
    #     trades_df：笔记本 05 的标准成交数据表（trades.parquet）
    #     ticker：用于筛选的股票代码
    #     freq：柱线间隔（如 "5m"、"15m"、"30m"、"1s"）
    #
    # 返回：
    #     数据表，含 timestamp、shares、value、price、vwap、trade_count 列。
    """
    Filter trades for a single ticker and resample to intraday bars.

    Args:
        trades_df: Canonical trades DataFrame from notebook 05 (trades.parquet)
        ticker: Stock symbol to filter
        freq: Bar frequency (e.g., "5m", "15m", "30m", "1s")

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
# <a id="3-order-arrivals-and-order-sizes"></a>
#
# ## 3. 订单到达与订单规模
#
# 用新增订单（**Add**）消息（`A`/`F`）研究交易时段内订单的到达及委托量分布，然后计算**部分撤单**（`X`）消息撤去的股数占申报股数的比例。该比例小，原因在于它的定义：`X` 只减少现有订单的数量，而多数订单通过 `D` 删除消息整笔退出订单簿。`04_itch_order_lifecycle_analysis` 衡量两种事件各有多常见，本笔记本仅报告部分撤单量占比，不重复估算撤单频率。


# %%
def load_add_cancel_for_ticker(base_dir: Path, ticker: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 载入单只股票的 'A'（新增）、'F'（附 Mpid 的新增）及 'X'（撤单）消息。
    #
    # 原始 X 消息只有数字型 stock_locate。若有 05_itch_trading_activity 生成的补全文件，应优先使用，其中已关联好股票代码。
    #
    # 返回二元组 (adds_df, cancels_df)。
    """
    Load 'A' (Add), 'F' (Add with Mpid), and 'X' (Cancel) for a single ticker.

    Raw X messages carry only a numeric stock_locate, so the enriched files that
    05_itch_trading_activity writes are preferred where they exist: they carry the
    ticker already joined on.

    Returns tuple of (adds_df, cancels_df)
    """
    add_msgs = []
    for mt in ["A", "F"]:
        folder = base_dir / mt
        if not folder.is_dir():
            continue

        try:
            dset = ds.dataset(folder.as_posix(), format="parquet")

            # 尝试按 ticker 或 stock 字段筛选。
            try:
                subset = dset.to_table(filter=pc.equal(pc.field("ticker"), ticker))
            except Exception:
                try:
                    subset = dset.to_table(filter=pc.equal(pc.field("stock"), ticker))
                except Exception:
                    continue

            if subset.num_rows > 0:
                add_msgs.append(pl.from_arrow(subset))
        except Exception:
            pass

    add_df = pl.concat(add_msgs, how="diagonal_relaxed") if add_msgs else pl.DataFrame()

    # 载入撤单，优先使用带 stock 列的补全 X 文件。
    cancel_df = pl.DataFrame()
    enriched_x = ENRICHED_DIR / "X.parquet"
    x_folder = base_dir / "X"

    if enriched_x.exists():
        # 补全 X 文件含股票代码，原始文件只有 stock_locate。
        try:
            df = pl.read_parquet(enriched_x)
            cancel_df = df.filter(pl.col("stock") == ticker)
        except Exception:
            pass
    elif x_folder.is_dir():
        # 回退到原始 X；原始 X 缺少 ticker 列，按 ticker 或 stock 筛选很可能得到空结果。
        try:
            dset = ds.dataset(x_folder.as_posix(), format="parquet")
            try:
                sub_x = dset.to_table(filter=pc.equal(pc.field("ticker"), ticker))
            except Exception:
                try:
                    sub_x = dset.to_table(filter=pc.equal(pc.field("stock"), ticker))
                except Exception:
                    sub_x = None

            if sub_x and sub_x.num_rows > 0:
                cancel_df = pl.from_arrow(sub_x)
        except Exception:
            pass

    return add_df, cancel_df


# %% [markdown]
# <a id="analyze-order-flow-for-a-ticker"></a>
#
# ### 分析单只股票的订单流
#
# 计算指定股票的委托、撤单和订单规模统计量。


# %%
def analyze_order_flow_for_ticker(base_dir: Path, ticker: str) -> tuple[dict, pl.DataFrame]:
    # 中文说明
    # 分析指定股票的订单流特征。
    #
    # 返回二元组，分别是结果字典和列名标准化的新增订单数据表。
    """
    Analyze order flow patterns for a given ticker.

    Returns tuple of (results dict, standardized add orders DataFrame).
    """
    add_df, cancel_df = load_add_cancel_for_ticker(base_dir, ticker)

    if len(add_df) == 0:
        # 显示文字：`{ticker}`：没有找到新增订单（Add Order）消息。
        print(f"{ticker}: No 'Add Order' messages found.")
        return {}, pl.DataFrame()

    # 原始 X 消息没有股票代码，因此只能使用补全文件计算部分撤单量占比。
    # from the enriched file. Without it the filtered frame is empty and the share is
    # 如果缺少该文件，筛选后得到的零表示缺少数据，不能据此判断没有发生撤单。输出时会区分这两种情况。
    cancel_data_available = (ENRICHED_DIR / "X.parquet").exists()

    results = {"ticker": ticker, "cancel_data_available": cancel_data_available}

    # 用 Polars 向量化操作统一列格式；先转成字符串，以处理字节串和字符串混合的情况。
    if "buy_sell_indicator" in add_df.columns:
        add_df = add_df.with_columns(pl.col("buy_sell_indicator").cast(pl.Utf8).alias("_side_str"))
        add_df = add_df.with_columns(
            pl.when(pl.col("_side_str") == "B")
            .then(1)
            .when(pl.col("_side_str") == "S")
            .then(-1)
            .otherwise(0)
            .alias("side")
        ).drop("_side_str")

    if "shares" in add_df.columns:
        add_df = add_df.with_columns(pl.col("shares").cast(pl.Float64))

    # 计算撤单比例。
    if len(cancel_df) > 0 and "cancelled_shares" in cancel_df.columns:
        total_canceled = cancel_df.select(pl.col("cancelled_shares").sum()).item()
    elif len(cancel_df) > 0 and "canceled_shares" in cancel_df.columns:
        total_canceled = cancel_df.select(pl.col("canceled_shares").sum()).item()
    else:
        total_canceled = 0

    total_shares = add_df.select(pl.col("shares").sum()).item() if "shares" in add_df.columns else 0
    # 部分撤单（X）的股数占申报股数的比例。这仅是 X 消息撤去的量；整笔撤单通过 D/Delete 消息处理，见 04_itch_order_lifecycle_analysis。因此这个比例不能代表总撤单率。
    cancel_rate_proxy = total_canceled / total_shares if total_shares > 0 else 0

    results["total_orders"] = len(add_df)
    results["total_shares_submitted"] = total_shares
    results["total_shares_canceled"] = total_canceled
    results["cancel_rate_proxy"] = cancel_rate_proxy

    return results, add_df


# %% [markdown]
# <a id="print-order-flow-summary"></a>
#
# ### 输出订单流汇总
#
# 显示订单数量、撤单比例及订单规模分布等统计量。


# %%
def print_order_flow_summary(results: dict, add_df: pl.DataFrame) -> None:
    # 中文说明
    # 输出订单流汇总统计。
    """Print order flow summary statistics."""
    if not results:
        return

    # 订单规模分布。
    if "shares" in add_df.columns:
        size_stats = add_df.select(
            [
                pl.col("shares").mean().alias("mean"),
                pl.col("shares").median().alias("median"),
            ]
        ).row(0)
        results["avg_order_size"] = size_stats[0]
        results["median_order_size"] = size_stats[1]

    ticker = results["ticker"]
    print(f"\n{'=' * 50}")
    # 显示文字：订单流分析：`{ticker}`
    print(f"Order Flow Analysis: {ticker}")
    print(f"{'=' * 50}")
    # 显示文字：订单总数：`{results['total_orders']:>12,}`
    print(f"Total Orders:       {results['total_orders']:>12,}")
    # 显示文字：申报总股数：`{results['total_shares_submitted']:>12,.0f}`
    print(f"Shares Submitted:   {results['total_shares_submitted']:>12,.0f}")
    if results.get("cancel_data_available", True):
        # 显示文字：部分撤单（X）的股数：`{results['total_shares_canceled']:>12,.0f}`
        print(f"Partial-cancel (X) shares:{results['total_shares_canceled']:>12,.0f}")
        # 显示文字：占申报总股数的百分比：`{results['cancel_rate_proxy']:>10.1%}`
        print(f"  as % of submitted:      {results['cancel_rate_proxy']:>10.1%}")
        # 显示文字：X 消息减少一笔订单的股数，D 消息删除其余全部股数。两类事件分别多常见，见 04_itch_order_lifecycle_analysis。
        print(
            "  X messages reduce an order; a D removes what is left of one. See "
            "04_itch_order_lifecycle_analysis for how often each happens."
        )
    else:
        # 显示文字：部分撤单（X）的股数：`{'not available':>14}`
        print(f"Partial-cancel (X) shares:{'not available':>14}")
        print(
            "  enriched/X.parquet is absent, so cancels cannot be attributed to a "
            "ticker. Run 05_itch_trading_activity to build it."
        )

    if "avg_order_size" in results:
        # 显示文字：订单规模统计：
        print("\nOrder Size Statistics:")
        # 显示文字：均值：`{results['avg_order_size']:>10,.0f}` 股
        print(f"  Mean:   {results['avg_order_size']:>10,.0f} shares")
        # 显示文字：中位数：`{results['median_order_size']:>10,.0f}` 股
        print(f"  Median: {results['median_order_size']:>10,.0f} shares")


# %% [markdown]
# <a id="plot-order-flow"></a>
#
# ### 绘制订单流
#
# 绘制指定股票各小时新增订单到达数，并列出最常见的委托股数。


# %%
def plot_order_flow(add_df: pl.DataFrame, ticker: str) -> None:
    # 中文说明
    # 绘制每小时新增订单数，并输出最常出现的委托股数。
    """Plot hourly order arrivals and print top order sizes."""
    if len(add_df) == 0:
        return

    # 按时间绘制订单到达数量。
    if "timestamp" in add_df.columns:
        add_with_ts = add_df.filter(pl.col("timestamp").is_not_null())
        if len(add_with_ts) > 0:
            arrivals = (
                add_with_ts.sort("timestamp")
                .group_by_dynamic("timestamp", every="1h")
                .agg(pl.len().alias("count"))
            )

            arrivals_pd = arrivals.to_pandas()
            # 横轴标出实际钟点（HH:MM，美国东部时间），不用 0..N 位置序号。ITCH 时间戳是从当日美东时间午夜起算的纳秒数（交易所当地时钟），用 strftime 即可直接显示钟点。
            hour_labels = [ts.strftime("%H:%M") for ts in arrivals_pd["timestamp"]]
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(range(len(arrivals_pd)), arrivals_pd["count"], color=COLORS["blue"])
            ax.set_xticks(range(len(arrivals_pd)))
            ax.set_xticklabels(hour_labels, rotation=45, ha="right")
            # 显示文字：`{ticker}`：每小时申报订单数
            ax.set_title(f"{ticker}: orders submitted per hour")
            # 显示文字：交易时段钟点（US/Eastern）
            ax.set_xlabel("Hour of session (US/Eastern)")
            # 显示文字：申报订单数
            ax.set_ylabel("Orders submitted")
            # 显示文字：`{ticker}` 的柱状图，每根柱代表交易时段内一小时。横轴为当地钟点，纵轴为该小时提交的新增订单消息数。
            show_with_alt(
                fig,
                f"A bar chart for {ticker} with one bar per hour of the trading session, labelled with clock times along the horizontal axis and counting the add messages submitted in that hour on the vertical axis.",
            )

    # 最常见的委托规模
    if "shares" in add_df.columns:
        size_counts = (
            add_df.group_by("shares")
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
            .head(10)
        )
        # 显示文字：最常见的 10 种委托股数：
        print("\nTop 10 Order Sizes:")
        for row in size_counts.iter_rows():
            # 显示文字：`{row[0]:>8,.0f}` 股：`{row[1]:>6,}` 笔委托
            print(f"  {row[0]:>8,.0f} shares: {row[1]:>6,} orders")


# %%
flow_results, flow_add_df = analyze_order_flow_for_ticker(MESSAGE_DIR, high_sym)
print_order_flow_summary(flow_results, flow_add_df)
plot_order_flow(flow_add_df, high_sym)

# %%
flow_results, flow_add_df = analyze_order_flow_for_ticker(MESSAGE_DIR, mid_sym)
print_order_flow_summary(flow_results, flow_add_df)
plot_order_flow(flow_add_df, mid_sym)

# %% [markdown]
# <a id="4-the-bid-ask-bounce"></a>
#
# ## 4. 买卖价反弹
#
# 这是微观结构的一种基本现象：成交价在买入报价和卖出报价之间来回跳动，使逐笔成交收益率出现**负自相关**。由此可以理解：
# - 为什么更适合使用报价中点收益率。
# - 为什么逐笔成交层面的“动量”信号会失效。
# - 为什么 Roll（1984）的价差估计量能发挥作用。
#
# **对第 8 章的启示**：计算收益率时应始终使用报价中点，而非成交价。


# %%
def compute_tick_autocorrelation(trades_df: pl.DataFrame, ticker: str, max_lags: int = 20) -> dict:
    # 中文说明
    # 计算逐笔成交收益率的自相关，演示买卖价反弹。
    #
    # 说明：这里用 1 秒柱线近似逐笔数据。严格的逐笔分析要用每一笔成交的价格，不过对于流动性好的股票，1 秒频率下仍能看到反弹效应。
    #
    # 参数：
    #     trades_df：笔记本 05 的标准成交数据表
    #     ticker：要分析的股票代码
    #     max_lags：计算自相关的最大滞后阶数
    #
    # 返回：
    #     包含自相关结果的字典。
    """
    Compute autocorrelation of tick-level returns to demonstrate bid-ask bounce.

    Note: We use 1-second bars as a proxy for tick data. True tick-by-tick analysis
    would use individual trade prices, but the bounce effect is still visible at
    1-second resolution for liquid stocks.

    Args:
        trades_df: Canonical trades DataFrame from notebook 05
        ticker: Stock symbol to analyze
        max_lags: Maximum number of lags to compute

    Returns:
        Dict with autocorrelation results
    """
    # 用 1 秒柱线近似逐笔数据；真正逐笔数据的噪声还会更大。
    bars = intraday_resample(trades_df, ticker, freq="1s")
    if len(bars) < 100:
        return {}

    # 以基点计算收益率（1bp = 0.01% = 0.0001）。pct_change() 返回小数（例如 0.01 = 1%），乘以 10000 即换算为基点。
    bars = bars.with_columns(
        (pl.col("price").pct_change() * 10000).alias("return_bps"),
    ).drop_nulls()

    returns = bars["return_bps"].to_numpy()

    # 计算各阶自相关。
    n = len(returns)
    mean_r = np.mean(returns)
    var_r = np.var(returns)

    autocorrs = []
    for lag in range(1, max_lags + 1):
        if n - lag < 10:
            break
        cov = np.mean((returns[lag:] - mean_r) * (returns[:-lag] - mean_r))
        autocorrs.append(cov / var_r if var_r > 0 else 0)

    return {
        "ticker": ticker,
        "autocorrs": autocorrs,
        "n_obs": n,
        "lag1_autocorr": autocorrs[0] if autocorrs else 0,
    }


# %%
# 计算高流动性股票的收益率自相关。
bounce_result = compute_tick_autocorrelation(all_trades, high_sym, max_lags=10)

if bounce_result and bounce_result["autocorrs"]:
    lags = list(range(1, len(bounce_result["autocorrs"]) + 1))
    autocorrs = bounce_result["autocorrs"]

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ["red" if ac < 0 else "blue" for ac in autocorrs]
    ax.bar(lags, autocorrs, color=colors, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(-0.1, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(0.1, color="gray", linestyle="--", alpha=0.5)

    # 显示文字：滞后时间（秒）
    ax.set_xlabel("Lag (seconds)")
    ax.set_ylabel("Autocorrelation")
    # 显示文字：`{high_sym}`：各滞后阶数的成交价收益率自相关
    ax.set_title(f"{high_sym}: autocorrelation of trade-price returns by lag")
    ax.set_xticks(lags)

    # 添加图中注释。
    # 显示文字：滞后 1 期：`{autocorrs[0]:.3f}`
    ax.annotate(
        f"Lag-1: {autocorrs[0]:.3f}",
        xy=(1, autocorrs[0]),
        xytext=(3, autocorrs[0] - 0.1),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=12,
        color="red",
    )

    # 显示文字：柱状图给出 `{high_sym}` 成交价收益率在各个滞后阶数的自相关。水平线标出零值，箭头标注一阶滞后的数值；正文讨论的正是这根柱。
    show_with_alt(
        fig,
        f"A bar chart of the autocorrelation of {high_sym}'s trade-price returns against lag, with a horizontal line at zero and an arrow annotating the value at lag one. The lag-one bar is the one the surrounding text is about.",
    )

    # 显示文字：`{high_sym}` 的成交价收益率自相关：
    print(f"Trade-price return autocorrelation for {high_sym}:")
    # 显示文字：滞后 1 期：`{autocorrs[0]:.4f}`
    print(f"  Lag 1: {autocorrs[0]:.4f}")
    # 显示文字：滞后 1 期的负值源于成交价在买卖报价之间反弹。以报价中点计算的收益率没有这种机械效应。
    print(
        "  A negative value at lag 1 is what the bounce between bid and ask produces; a "
        "return series built on mid prices does not carry it."
    )


# %% [markdown]
# <a id="5-the-liquidity-spectrum-from-blue-chips-to-small-caps"></a>
#
# ## 5. 从蓝筹股到小盘股的流动性差异
#
# 不同股票的**流动性差异极大**，这是市场微观结构研究的重要认识之一。1000 股的委托对 AAPL 的价格影响几乎为零，对缺乏流动性的股票却可能造成 50 个基点以上的价格变动。
#
# 这项比较为第 19 章讨论价格冲击作铺垫。


# %%
def compare_liquidity_metrics(trades_df: pl.DataFrame, tickers: list[str]) -> pl.DataFrame:
    # 中文说明
    # 比较各只股票的主要流动性指标。
    #
    # 参数：
    #     trades_df：笔记本 05 的标准成交数据表
    #     tickers：要比较的股票代码列表
    #
    # 返回：
    #     按股票列出流动性指标的数据表。
    """
    Compare key liquidity metrics across tickers.

    Args:
        trades_df: Canonical trades DataFrame from notebook 05
        tickers: List of stock symbols to compare

    Returns:
        DataFrame with liquidity metrics per ticker
    """
    results = []

    for ticker in tickers:
        bars = intraday_resample(trades_df, ticker, freq="1m")
        if len(bars) < 10:
            continue

        # 计算指标。
        total_volume = bars["shares"].sum()
        total_value = bars["value"].sum()
        avg_trade_size = (
            total_volume / bars["trade_count"].sum() if bars["trade_count"].sum() > 0 else 0
        )

        # 以 1 分钟收益率的标准差衡量波动率，按第 1 和第 99 百分位缩尾。原始 ITCH 成交偶有错误价格，缩尾可避免冷清股票的一笔错价主导估计结果。
        returns_bps = (
            bars.with_columns((pl.col("price").pct_change() * 10000).alias("return_bps"))[
                "return_bps"
            ]
            .drop_nulls()
            .to_numpy()
        )
        if len(returns_bps) >= 5:
            lo, hi = np.percentile(returns_bps, [1, 99])
            volatility = float(np.std(np.clip(returns_bps, lo, hi)))
        else:
            volatility = float("nan")

        # 用第 5 至第 95 百分位之差除以柱线价格中位数来衡量价格范围。直接使用最大值减最小值同样容易被单笔错价扭曲。
        prices = bars["price"].to_numpy()
        price_range = (
            (np.percentile(prices, 95) - np.percentile(prices, 5)) / np.median(prices) * 100
        )

        results.append(
            {
                "ticker": ticker,
                "total_volume": total_volume,
                "total_value": total_value,
                "avg_trade_size": avg_trade_size,
                "volatility_bps": volatility,
                "price_range_pct": price_range,
                "n_trades": bars["trade_count"].sum(),
            }
        )

    return pl.DataFrame(results)


# %% [markdown]
# 比较对象需要有足够多的成交以形成一分钟柱线。本交易时段的成交稀疏股票多达数千只，每只都只有寥寥几笔。如果仅成交两次，就谈不上比较日内形态；所谓波动率只反映两个时点，难以描述这只股票。
#
# 在超过 `MIN_TRADES` 门槛的股票中，按成交额排名，等距取五个位置：首位、三个四分位点和末位。选五只能覆盖整个范围，又能让柱状图易于阅读。按排名位置选择，结果随数据而定，无需人为指定名单。不足五只时就比较实际达标的股票。一只都没有时就不画比较图，解析提前截断便可能如此。如果放宽到本时段全部股票，回答的将是另一个问题。

# %%
tradeable = trade_summary.filter(pl.col("trade_count") >= MIN_TRADES)
n_pool = len(tradeable)
if n_pool >= 5:
    # `tradeable` 已按成交额降序排列，在其中等距选取五个排名位置。
    tier_idx = [0, n_pool // 4, n_pool // 2, 3 * n_pool // 4, n_pool - 1]
    spectrum_tickers = [tradeable["ticker"][i] for i in tier_idx]
elif n_pool > 0:
    spectrum_tickers = tradeable["ticker"].to_list()
else:
    spectrum_tickers = []
    # 显示文字：本样本没有任何股票达到 `{MIN_TRADES:,}` 笔成交，无法比较不同层级的流动性。
    print(
        f"No ticker reached {MIN_TRADES:,} trades in this sample, so there is no "
        f"liquidity spectrum to compare.\n"
    )

liquidity_comparison = (
    compare_liquidity_metrics(all_trades, spectrum_tickers) if spectrum_tickers else pl.DataFrame()
)

kept = liquidity_comparison["ticker"].to_list() if len(liquidity_comparison) else []
dropped = [t for t in spectrum_tickers if t not in kept]
if dropped:
    # 显示文字：说明：已剔除 `{', '.join(dropped)}`，可用的一分钟柱线过少，无法比较。
    print(f"Note: dropped {', '.join(dropped)} (too few one-minute bars to compare).\n")

if len(liquidity_comparison) > 0:
    # 按成交量排序。
    liquidity_comparison = liquidity_comparison.sort("total_volume", descending=True)

    print("=" * 80)
    # 显示文字：流动性比较：从蓝筹股到小盘股
    print("LIQUIDITY SPECTRUM: From Blue Chips to Small Caps")
    print("=" * 80)
    print(
        f"{'Ticker':<8} {'Volume':>12} {'Value ($M)':>12} {'Avg Trade':>10} {'Volatility':>12} {'Price Range':>12}"
    )
    print("-" * 80)

    for row in liquidity_comparison.iter_rows(named=True):
        print(
            f"{row['ticker']:<8} {row['total_volume']:>12,.0f} {row['total_value'] / 1e6:>12.1f} "
            f"{row['avg_trade_size']:>10.0f} {row['volatility_bps']:>11.1f}bp {row['price_range_pct']:>11.2f}%"
        )

# %%
# 绘制流动性比较图。
if len(liquidity_comparison) > 0:
    tickers = liquidity_comparison["ticker"].to_list()
    volumes = liquidity_comparison["total_volume"].to_numpy()
    volatilities = liquidity_comparison["volatility_bps"].to_numpy()
    trade_sizes = liquidity_comparison["avg_trade_size"].to_numpy()
    price_ranges = liquidity_comparison["price_range_pct"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(tickers, volumes, color=COLORS["blue"], alpha=0.7)
    axes[0, 0].set_yscale("log")
    # 显示文字：成交股数（对数刻度）
    axes[0, 0].set_ylabel("Shares traded (log scale)")
    # 显示文字：整个交易时段的成交股数
    axes[0, 0].set_title("Shares traded over the session")
    axes[0, 0].tick_params(axis="x", rotation=45)

    axes[0, 1].bar(tickers, volatilities, color=COLORS["negative"], alpha=0.7)
    # 显示文字：1 分钟收益率标准差（基点）
    axes[0, 1].set_ylabel("Standard deviation of 1-minute returns (bps)")
    # 显示文字：一分钟收益率的波动率
    axes[0, 1].set_title("Volatility of one-minute returns")
    axes[0, 1].tick_params(axis="x", rotation=45)

    axes[1, 0].bar(tickers, trade_sizes, color=COLORS["positive"], alpha=0.7)
    # 显示文字：每笔平均成交股数（股）
    axes[1, 0].set_ylabel("Mean trade size (shares)")
    # 显示文字：平均每笔成交量
    axes[1, 0].set_title("Mean size of a trade")
    axes[1, 0].tick_params(axis="x", rotation=45)

    axes[1, 1].bar(tickers, price_ranges, color=COLORS["amber"], alpha=0.7)
    # 显示文字：价格的第 5 至第 95 百分位之差占中位数的比例（%）
    axes[1, 1].set_ylabel("5th-to-95th percentile spread of prices, over the median (%)")
    # 显示文字：交易时段内价格的波动范围
    axes[1, 1].set_title("How far the price ranged over the session")
    axes[1, 1].tick_params(axis="x", rotation=45)

    # 显示文字：从每个流动性层级选取一只股票，比较四项交易指标
    fig.suptitle("Four measures of trading, for one ticker from each liquidity tier", fontsize=14)
    # 显示文字：四幅柱状图按两行两列排列，每只股票对应一根柱，各横轴采用相同的股票。由左上角开始顺时针依次为：全天成交股数（纵轴用对数刻度）、一分钟收益率标准差（基点）、价格第 5 至第 95 百分位之差占中位数的百分比，以及平均每笔成交股数。只有第一幅图采用对数刻度。
    show_with_alt(
        fig,
        "Four bar charts in a two-by-two grid, each with one bar per ticker and the same tickers along every horizontal axis. Clockwise from the top left: shares traded over the session on a logarithmic vertical axis, the standard deviation of one-minute returns in basis points, the fifth-to-ninety-fifth percentile spread of prices as a percentage of the median, and the mean size of a trade in shares. Only the first uses a logarithmic scale.",
    )

# %%
# 汇总流动性指标的比值。
if len(liquidity_comparison) >= 2:
    share_ratio = volumes[0] / volumes[-1] if volumes[-1] > 0 else float("inf")
    values = liquidity_comparison["total_value"].to_numpy()
    value_ratio = values[0] / values[-1] if values[-1] > 0 else float("inf")

    # 显示文字：在上述股票中，将最活跃股票与最不活跃股票比较：
    print("Most active against least active, among the tickers compared above:")
    # 显示文字：成交股数之比：`{share_ratio:,.0f}` 倍
    print(f"  Ratio of shares traded:      {share_ratio:,.0f}x")
    # 显示文字：美元成交额之比：`{value_ratio:,.0f}` 倍
    print(f"  Ratio of dollars traded:     {value_ratio:,.0f}x")
    # 显示文字：把这两个比值和上面的波动率图放在一起看。交易活跃度与波动率是两个不同维度：成交清淡的股票既可能平静，也可能剧烈波动；可以从图中逐一判断。
    print(
        "\nCompare those two ratios against the volatility panel above. Turnover and "
        "volatility are separate axes: a name can be thinly traded and quiet, or thinly "
        "traded and violent, and the panel says which of these are which."
    )

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 要点回顾
#
# <a id="market-microstructure-insights"></a>
#
# ### 市场微观结构启示
#
# 1. **成交价收益率带有机械性的负自相关。** 相邻的成交轮流打到买价、吃掉卖价，即使内在价值未变，成交价也会在价差两端来回跳动。用成交价收益率拟合模型，模型首先会学到这种锯齿状波动。报价中点收益率没有这个成分，因此本书后续均使用它。
# 2. **交易活跃度和波动率是两个不同维度。** 四幅图并排列出同一批股票的指标，正是为了避免把一个维度当作另一个：流动性层级和波动率层级不能画等号。
# 3. **成交量用对数刻度，收益率用线性刻度。** 在同一股票横截面上，成交股数跨越多个数量级，一分钟收益率却并非如此，不能共用一种刻度。
# 4. **`X` 和 `D` 减少挂单量的方式不同。** `X` 减少一笔订单的数量，`D` 撤去其全部剩余数量。若只用 `X` 统计撤单股数，只算到了退出订单簿的一小部分。完整的衡量见 `04_itch_order_lifecycle_analysis`。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 这里只取一个交易场所、一个时段，以及活跃度排名不同的五只股票。本例演示的是其他研究已确立的规律，不能单凭这个样本验证它们。
# - 价格范围图使用分位数之差除以中位数，并非最高价减最低价。它说明价格通常处于什么区间，无法说明极值有多远。
# - 自相关只基于一只股票的成交序列，不能据此判断该效应如何随价差或最小报价单位变化。
# - 本笔记本没有估算执行成本。价格范围图给出的是范围，价格冲击由第 19 章建模。
#
# <a id="bridge-to-later-chapters"></a>
#
# ### 与后续章节的联系
#
# | 典型事实 | 第 8 章的应用 | 第 19 章的应用 |
# |---------------|----------------------|------------------------|
# | **日内 U 形** | 构造时段特征 | 选择执行时机 |
# | **买卖价反弹** | 以中点收益率为目标 | 交易成本模型 |
# | **流动性差异** | 构造流动性特征 | 估算价格冲击 |
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# - **`04_itch_order_lifecycle_analysis`**：订单撤回有多频繁、撤得有多快。
# - **`02_itch_lob_reconstruction`**：从消息事件构建限价订单簿。
# - **`16_itch_information_bars`**：将逐笔消息转化为机器学习可用的柱线。
#
# ---
#
# **参考文献**：
# - Harris, L. (2003). *Trading and Exchanges: Market Microstructure for Practitioners*（《交易与交易所：实务者的市场微观结构》）。
# - Roll, R. (1984). “A Simple Implicit Measure of the Effective Bid-Ask Spread”（《有效买卖价差的一种简便隐含度量》）。
# - Cont, R., Kukanov, A., & Stoikov, S. (2014). “The Price Impact of Order Book Events”（《订单簿事件的价格冲击》）。
#
# ---
#
# <a id="reference"></a>
#
# ## 参考书目
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*（《交易、报价与价格：显微镜下的金融市场》）。
# 剑桥大学出版社。[https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
