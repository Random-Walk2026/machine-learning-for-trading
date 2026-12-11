# ---
# jupyter:
#   jupytext:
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
# <a id="lob-analysis-stylized-facts-and-predictive-patterns"></a>
#
# # 订单簿分析：典型事实与预测模式
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 见 §3.3《从原始消息到限价订单簿》及图 3.3。
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用 `02_itch_lob_reconstruction` 重建的订单簿回答三个问题：一个交易时段内价差怎样变化，最优买卖档的挂单量如何随之变化，以及买卖压力的不平衡能否解释下一个时间桶的收益。最后一个问题需要跨股票考察，因为单只股票的结果无法区分信号与巧合。
#
# <a id="pipeline-position"></a>
#
# ## 在流程中的位置
#
# ```
# nasdaq_itch_parser (01)
#        ↓
# order_book_reconstruction (02) → LOB snapshots → THIS NOTEBOOK (03)
#        ↓                                              ↓
# order_lifecycle_analysis (04)               Ch8: Feature Engineering
# ```
#
# <!-- ml4t-zh-fence:8a64b69710f659f3 -->
# **围栏内容（中文对照）**
#
# ```text
# nasdaq_itch_parser (01)
#        ↓
# order_book_reconstruction (02) → 限价订单簿快照 → 本笔记本（03）
#        ↓                                              ↓
# order_lifecycle_analysis (04)               第 8 章：特征工程
# ```
# <!-- /ml4t-zh-fence -->
#
# **上游**：`02_itch_lob_reconstruction` 生成的 LOB 快照，保存在 `03_market_microstructure/output/nasdaq_itch/order_book/{SYMBOL}/`。
#
# 完整的 Notebook 目录与学习路径见 **README.md**。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成后，你将能够：
#
# - 从重建的订单簿读取买卖价差，并换算为基点，使价格为 $300 与 $3 的两只股票的宽价差可以比较。
# - 绘制交易时段内价差和最优档深度的走势，描述曲线的形状。
# - 用原始 ITCH 消息构建订单流不平衡，即一侧新增的股数减去移除的股数，再比较两侧。说明这种算法忽略了哪些消息。
# - 先对一只股票计算不平衡与下一桶收益的相关系数，再对五十只股票计算，解读相关系数的分布，而不只看单个值。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - `02_itch_lob_reconstruction` 生成的 LOB 快照，每只证券一个目录。要做第 5 节的横截面分析，须对每只证券分别运行一次。
# - `01_itch_parser` 已解析的 ITCH 消息，第 4 节将用它们构建不平衡指标。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 订单簿分析：在重建的 ITCH 订单簿上研究价差、深度与订单流不平衡。
"""LOB analysis: spread, depth and order-flow imbalance over reconstructed ITCH books."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from data.equities.loader import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `TRADING_DATE` 表示重建订单簿所对应的交易日，仅用于标注图表。每只证券的目录只包含一天的数据，因此其他步骤都不按此参数筛选。
#
# `BUCKET_FREQ` 指定时间桶的长度。订单流不平衡在桶内求和，收益也按同样长度的区间计算。一分钟足够短，订单流与下一次价格变动可能仍有关联；也足够长，一个桶内能容纳许多条消息。
#
# `MIN_BUCKETS` 规定一只证券至少要提供多少个时间桶，才报告其相关系数。仅凭寥寥几个观测点算出的相关系数只会给噪声赋予一个数值。因此，交易清淡、可用时间桶不足的证券会被剔除，以免用缺乏解读价值的估计扩大横截面样本。

# %% tags=["parameters"]
TRADING_DATE = "2020-01-30"
BUCKET_FREQ = "1m"
MIN_BUCKETS = 50

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
OUTPUT_DIR = get_output_dir(3, "lob_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ORDER_BOOK_DIR = NASDAQ_ITCH_OUTPUT / "order_book"
MESSAGES_DIR = load_nasdaq_itch(get_base_path=True)

# %% [markdown]
# <a id="which-symbols-have-a-reconstructed-book"></a>
#
# ### 哪些证券已有重建订单簿
#
# `02_itch_lob_reconstruction` 为处理过的每只证券写出一个目录。列出目录就能知道本 Notebook 可以读取哪些证券。


# %%
def discover_available_symbols(base_dir: Path) -> list[str]:
    # 中文说明
    # 找出所有具有已重建 LOB 数据的证券。
    """Find all symbols with reconstructed LOB data."""
    symbols = []
    if not base_dir.exists():
        return symbols
    for subdir in sorted(base_dir.iterdir()):
        if subdir.is_dir() and (subdir / "lob_snapshots.parquet").exists():
            symbols.append(subdir.name)
    return symbols


AVAILABLE_SYMBOLS = discover_available_symbols(ORDER_BOOK_DIR)

# 显示文字：数据目录：`{display_path(ORDER_BOOK_DIR)}`
print(f"Data directory: {display_path(ORDER_BOOK_DIR)}")
# 显示文字：可用证券：`{(AVAILABLE_SYMBOLS if AVAILABLE_SYMBOLS else 'None (run notebook 02 first)')}`
print(
    f"Available symbols: {AVAILABLE_SYMBOLS if AVAILABLE_SYMBOLS else 'None (run notebook 02 first)'}"
)


# %% [markdown]
# <a id="1-load-reconstructed-lob-data"></a>
#
# ## 1. 加载重建的订单簿数据
#
# `02_itch_lob_reconstruction.py` 产生 LOB 快照并将其保存至 `03_market_microstructure/output/nasdaq_itch/order_book/{SYMBOL}/`。每只证券都有各自的目录，含快照和逐笔委托数据。
#
# 如果缺少数据，先运行 Notebook 02。


# %%
def load_lob_snapshots(symbol: str, base_dir: Path) -> pl.DataFrame | None:
    # 中文说明
    # 从订单簿目录载入某只证券的 LOB 快照。
    """Load LOB snapshots for a symbol from the order book directory."""
    symbol_dir = base_dir / symbol
    snapshot_file = symbol_dir / "lob_snapshots.parquet"

    if snapshot_file.exists():
        df = pl.read_parquet(snapshot_file)
        # 显示文字：`{symbol}`：已加载 `{len(df):,}` 条快照
        print(f"  {symbol}: {len(df):,} snapshots loaded")
        return df

    # 显示文字：`{symbol}`：在 `{snapshot_file}` 未找到
    print(f"  {symbol}: Not found at {snapshot_file}")
    return None


# %%
# 动态查找并读取可用的 LOB 数据
# 显示文字：正在从 order_book_reconstruction 的输出读取 LOB 快照：
print("Loading LOB snapshots from order_book_reconstruction output:")
lob_data = {}

for symbol in AVAILABLE_SYMBOLS:
    df = load_lob_snapshots(symbol, ORDER_BOOK_DIR)
    if df is not None:
        lob_data[symbol] = df

assert lob_data, (
    f"No LOB snapshots found at {ORDER_BOOK_DIR}.\n"
    "This notebook needs LOB data from the ITCH pipeline:\n"
    "  1. Download: uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse:    Run 01_itch_parser.py\n"
    "  3. Reconstruct LOB: Run 02_itch_lob_reconstruction.py\n"
    f"  Expected output: {ORDER_BOOK_DIR}/{{SYMBOL}}/lob_snapshots.parquet"
)
# 显示文字：已载入 `{len(lob_data)}` 只证券供分析。
print(f"\nLoaded {len(lob_data)} symbols for analysis.")

# %% [markdown]
# <a id="2-spread-dynamics-intraday-patterns"></a>
#
# ## 2. 价差动态：日内模式
#
# 价差是最低卖价与最高买价之差，表示先买入再立即卖出的价格成本。美元单位不利于跨股票比较，因此换算为中间价的基点，即百分之一的百分之一。同样是一美分价差，在 $3 和 $300 的股票上意义不同。
#
# 研究常报告价差呈日内 U 形：开盘时隔夜信息仍在计入价格，价差较宽；日中收窄；临近收盘、参与者平仓时再度变宽。下图只取一只股票的一天，用于说明形态，不能以此证明其普遍性。第 8 章根据同一思路构建时段特征。


# %%
def compute_spread_metrics(lob_df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 从 LOB 快照计算价差指标。
    """Compute spread-related metrics from LOB snapshots."""
    result = lob_df.clone()

    # 确保价差字段存在
    if "spread" not in result.columns:
        if "best_ask" in result.columns and "best_bid" in result.columns:
            result = result.with_columns((pl.col("best_ask") - pl.col("best_bid")).alias("spread"))

    # 若无中间价则计算
    if "mid_price" not in result.columns and "best_ask" in result.columns:
        result = result.with_columns(
            ((pl.col("best_ask") + pl.col("best_bid")) / 2).alias("mid_price")
        )

    # 价差按基点表示（仅正价差有意义）
    if "spread" in result.columns and "mid_price" in result.columns:
        result = result.with_columns(
            (pl.col("spread") / pl.col("mid_price") * 10000).alias("spread_bps")
        )

    return result


# %%
# 选取第一只可用股票分析价差动态
SPREAD_SYMBOL = list(lob_data.keys())[0] if lob_data else None

spread_1m = None
mid_1m = None

if lob_data and SPREAD_SYMBOL:
    spread_df = compute_spread_metrics(lob_data[SPREAD_SYMBOL])

    # 仅保留有效的价差
    spread_df = spread_df.filter(pl.col("spread") > 0)

    if len(spread_df) > 10:
        # 将时间戳转换为 pandas 格式，以进行时间序列操作
        spread_pd = spread_df.to_pandas()
        if "timestamp" in spread_pd.columns:
            # Polars 返回微秒，而 pandas 重采样与绘图需要纳秒，显式指定单位，避免推断出错。
            spread_pd["timestamp"] = spread_pd["timestamp"].astype("datetime64[ns]")
            spread_pd = spread_pd.set_index("timestamp")

        # 重采样为 1 分钟，便于看清图形
        if "spread_bps" in spread_pd.columns:
            spread_1m = spread_pd["spread_bps"].resample("1min").mean()
            mid_1m = spread_pd["mid_price"].resample("1min").last()
    else:
        # 显示文字：`{SPREAD_SYMBOL}` 的有效价差数据不足
        print(f"Not enough valid spread data for {SPREAD_SYMBOL}")

# %%
ALT_SPREAD_DYNAMICS = "Two stacked line charts sharing a clock-time axis across one trading session. The upper panel plots the mid price as a single line. The lower panel plots the bid-ask spread in basis points as a thin noisy line with a heavier five-minute rolling mean over it, both on the same axis."

if spread_1m is not None and mid_1m is not None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    mid_clean = mid_1m.dropna()
    axes[0].plot(mid_clean.index, mid_clean.values, color=COLORS["blue"], linewidth=1)
    # 显示文字：`{SPREAD_SYMBOL}` 中间价，每分钟采样
    axes[0].set_title(f"{SPREAD_SYMBOL} mid price, one-minute samples")
    # 显示文字：价格（美元，$）
    axes[0].set_ylabel("Price ($)")
    axes[0].grid(True, alpha=0.3)

    spread_clean = spread_1m.dropna()
    # 显示文字：买卖价差
    axes[1].plot(
        spread_clean.index,
        spread_clean.values,
        color=COLORS["slate"],
        linewidth=1,
        alpha=0.7,
        label="Spread",
    )
    if len(spread_clean) > 5:
        rolling_mean = spread_clean.rolling(window=5, min_periods=1).mean()
        # 显示文字：5 分钟滚动均值
        axes[1].plot(
            rolling_mean.index,
            rolling_mean.values,
            color=COLORS["amber"],
            linewidth=2,
            label="5-minute rolling mean",
        )

    # 显示文字：`{SPREAD_SYMBOL}` 的买卖价差（基点）
    axes[1].set_title(f"{SPREAD_SYMBOL} bid-ask spread in basis points")
    # 显示文字：价差（基点）
    axes[1].set_ylabel("Spread (bps)")
    # 显示文字：时间（US/Eastern）
    axes[1].set_xlabel("Time (US/Eastern)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate()

    # 显示文字：两张上下排列的折线图共用一个交易时段的时间轴。上图的单条折线为中间价，下图以有噪声的细线表示基点价差，在同一坐标轴上叠加较粗的五分钟滚动均线。
    show_with_alt(fig, ALT_SPREAD_DYNAMICS)

    # 显示文字：`{SPREAD_SYMBOL}` 在 `{TRADING_DATE}` 的价差：
    print(f"Spread for {SPREAD_SYMBOL} on {TRADING_DATE}:")
    # 显示文字：均值：`{spread_clean.mean():.2f}` 个基点
    print(f"  Mean:   {spread_clean.mean():.2f} bps")
    # 显示文字：中位数：`{spread_clean.median():.2f}` 个基点
    print(f"  Median: {spread_clean.median():.2f} bps")

# %% [markdown]
# <a id="3-top-of-book-evolution"></a>
#
# ## 3. 最优档随时间的变化
#
# 上图显示跨过最优报价的成本，这张图显示报价的位置及挂单量。每分钟各有一个买价点和一个卖价点，位置是相应价格，颜色深浅按该价位股数的对数编码；颜色越深，深度越大。中间用线画出中间价。
#
# 颜色采用对数尺度很重要。日内最优档深度可以跨越好几个数量级，线性色阶会使最繁忙的几分钟之外的大多数点难以区分。
#
# 这里只保留最优档。`08_databento_lob_reconstruction` 用每侧多个价位绘制同类图。


# %%
def _resample_side_depth(pdf, price_col: str, size_col: str, freq: str) -> list[dict]:
    # 中文说明
    # 对单侧一个价位的深度重采样，生成散点记录。
    """Resample one side's depth at a single level into scatter records."""
    if price_col not in pdf.columns or size_col not in pdf.columns:
        return []
    resampled = (
        pdf[[price_col, size_col]].resample(freq).agg({price_col: "last", size_col: "sum"}).dropna()
    )
    return [
        {"timestamp": ts, "price": row[price_col], "depth": row[size_col]}
        for ts, row in resampled.iterrows()
        if row[size_col] > 0
    ]


# %% [markdown]
# <a id="build-depth-scatter-data"></a>
#
# ### 构建深度散点数据
#
# 将各订单簿档位重采样至固定频率，用于绘制散点图。


# %%
def build_depth_scatter_data(
    lob_df: pl.DataFrame, n_levels: int = 1, resample_freq: str = "1min"
) -> tuple:
    # 中文说明
    # 为最优档／最优买卖报价生成散点图数据。
    #
    # 按指定频率重采样，提取每个所需档位的买卖价格和深度。只有 `lob_df` 中存在相应的逐档价格列（``bid_price_{i}``, ``ask_price_{i}``），``n_levels>1`` 才会返回那些档位的行。对仅含 ITCH 最优报价的数据框，档位 >0 会直接得到空结果。
    #
    # 参数：
    #     lob_df：含买卖价和挂单量列的 LOB 快照数据框。
    #     n_levels：涵盖的档位数（1 = 仅最优档）。
    #     resample_freq：重采样频率，例如 "1min"、"5min"。
    #
    # 返回值：
    #     元组 (mid_prices_df, bid_scatter_df, ask_scatter_df)。
    #     各散点数据框的列为 [timestamp, price, depth, log_depth]。
    """Build scatter plot data for top-of-book / inside-quote visualization.

    Resamples to the specified frequency and extracts bid/ask prices and depths
    at each requested level. ``n_levels>1`` only returns rows where per-level
    price columns (``bid_price_{i}``, ``ask_price_{i}``) are present in
    ``lob_df``; on ITCH inside-quote frames levels >0 degrade silently to
    empty.

    Args:
        lob_df: LOB snapshot DataFrame with bid/ask price and size columns
        n_levels: Number of price levels to include (1 = top-of-book only)
        resample_freq: Resample frequency (e.g., "1min", "5min")

    Returns:
        Tuple of (mid_prices_df, bid_scatter_df, ask_scatter_df)
        Each scatter df has columns: [timestamp, price, depth, log_depth]
    """
    pdf = lob_df.to_pandas()
    pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
    pdf = pdf.set_index("timestamp")

    # 快照用 best_bid/best_ask 表示最优价，而重采样器读取第 0 档的列名，因此为它们设置别名。
    if "bid_price_0" not in pdf.columns and "best_bid" in pdf.columns:
        pdf["bid_price_0"] = pdf["best_bid"]
    if "ask_price_0" not in pdf.columns and "best_ask" in pdf.columns:
        pdf["ask_price_0"] = pdf["best_ask"]

    # 重采样中间价
    if "mid_price" not in pdf.columns:
        pdf["mid_price"] = (pdf["best_bid"] + pdf["best_ask"]) / 2

    mid_prices = pdf["mid_price"].resample(resample_freq).last().dropna()

    # 汇集各档位的买侧与卖侧散点
    bid_records, ask_records = [], []
    for level in range(n_levels):
        bid_records.extend(
            _resample_side_depth(pdf, f"bid_price_{level}", f"bid_size_{level}", resample_freq)
        )
        ask_records.extend(
            _resample_side_depth(pdf, f"ask_price_{level}", f"ask_size_{level}", resample_freq)
        )

    bid_df = pd.DataFrame(bid_records)
    ask_df = pd.DataFrame(ask_records)

    # 计算深度对数，用于颜色映射
    if not bid_df.empty:
        bid_df["log_depth"] = np.log1p(bid_df["depth"])
    if not ask_df.empty:
        ask_df["log_depth"] = np.log1p(ask_df["depth"])

    return mid_prices, bid_df, ask_df


# %%
DEPTH_SYMBOL = list(lob_data.keys())[0] if lob_data else None
mid_prices = None
bid_scatter = None
ask_scatter = None

if lob_data and DEPTH_SYMBOL:
    depth_lob = lob_data[DEPTH_SYMBOL]

    # 每侧只有一个档位，因此能画的就是 n_levels=1。
    mid_prices, bid_scatter, ask_scatter = build_depth_scatter_data(
        depth_lob, n_levels=1, resample_freq="1min"
    )

# %%
if (
    mid_prices is not None
    and len(mid_prices) > 10
    and bid_scatter is not None
    and not bid_scatter.empty
):
    fig, ax = plt.subplots(figsize=(14, 7))

    # 绘图前将两个序列都转为纳秒：重采样索引保留 polars 的微秒，而从字典构建的数据框默认为纳秒。
    mid_ts_numeric = mid_prices.index.astype("datetime64[ns]").astype(np.int64)
    bid_ts_numeric = bid_scatter["timestamp"].astype("datetime64[ns]").astype(np.int64)
    ask_ts_numeric = ask_scatter["timestamp"].astype("datetime64[ns]").astype(np.int64)

    # 用蓝色绘制买侧深度，位于中间价下方
    ax.scatter(
        bid_ts_numeric,
        bid_scatter["price"],
        c=bid_scatter["log_depth"],
        cmap="Blues",
        alpha=0.4,
        s=15,
        label="Bid",
    )

    # 用红色绘制卖侧深度，位于中间价上方
    ax.scatter(
        ask_ts_numeric,
        ask_scatter["price"],
        c=ask_scatter["log_depth"],
        cmap="Reds",
        alpha=0.4,
        s=15,
        label="Ask",
    )

    # 用黑线绘制中间价
    # 显示文字：中间价
    ax.plot(mid_ts_numeric, mid_prices.values, color="black", linewidth=1.5, label="Mid Price")

    # 横轴显示时钟时间，避免出现原始纳秒刻度
    n_ticks = 8
    tick_indices = np.linspace(0, len(mid_prices) - 1, n_ticks, dtype=int)
    tick_positions = mid_ts_numeric[tick_indices]
    tick_labels = [mid_prices.index[i].strftime("%H:%M") for i in tick_indices]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)

    # 显示文字：价格（美元，$）
    ax.set_ylabel("Price ($)", fontsize=12)
    # 显示文字：时间（美国东部时间）
    ax.set_xlabel("Time (ET)", fontsize=12)

    # 加入由色块组成的图例
    blue_patch = mpatches.Patch(color="royalblue", alpha=0.6, label="Bid Depth")
    red_patch = mpatches.Patch(color="indianred", alpha=0.6, label="Ask Depth")
    black_line = plt.Line2D([0], [0], color="black", linewidth=1.5, label="Mid Price")
    ax.legend(handles=[blue_patch, red_patch, black_line], loc="upper left")

    # 显示文字：`{DEPTH_SYMBOL}` 最优买卖报价与挂单深度，`{TRADING_DATE}`
    ax.set_title(f"{DEPTH_SYMBOL} best bid and ask with resting depth, {TRADING_DATE}")
    ax.grid(True, alpha=0.3)

    # 显示文字：散点图覆盖一个交易时段。每分钟各有一个蓝点和红点分别表示最优买价与卖价，纵向位置为相应价格，颜色按挂单股数的对数加深，越深表示挂单越多。两条点带之间的黑线是中间价。横轴为时钟时间，纵轴为美元。
    show_with_alt(
        fig,
        "A scatter chart over one trading session. Blue points trace the best bid and red points the best ask, one of each per minute, positioned at that side's price and shaded by the logarithm of the shares resting there, so darker points carry more depth. A black line runs between the two bands showing the mid price. The horizontal axis is labelled in clock time and the vertical axis in dollars.",
    )
else:
    # 显示文字：快照不足，无法画深度图；请用 02_itch_lob_reconstruction 重建更完整的交易时段。
    print(
        "Not enough snapshots for the depth figure; reconstruct a fuller session in "
        "02_itch_lob_reconstruction."
    )

# %%
# 汇总统计
if (
    mid_prices is not None
    and len(mid_prices) > 10
    and bid_scatter is not None
    and not bid_scatter.empty
):
    # 显示文字：`{DEPTH_SYMBOL}` 的最优档：
    print(f"Top of book for {DEPTH_SYMBOL}:")
    # 显示文字：覆盖时段：`{mid_prices.index.min()}` 至 `{mid_prices.index.max()}`
    print(f"  Session covered: {mid_prices.index.min()} to {mid_prices.index.max()}")
    # 显示文字：中间价范围：$`{mid_prices.min():.2f}` 至 $`{mid_prices.max():.2f}`
    print(f"  Mid price range: ${mid_prices.min():.2f} to ${mid_prices.max():.2f}")
    # 显示文字：绘制的买价点数：`{len(bid_scatter):,}`
    print(f"  Bid points drawn: {len(bid_scatter):,}")
    # 显示文字：绘制的卖价点数：`{len(ask_scatter):,}`
    print(f"  Ask points drawn: {len(ask_scatter):,}")
    if not bid_scatter.empty:
        # 显示文字：平均买侧深度：`{bid_scatter['depth'].mean():,.0f}` 股
        print(f"  Mean bid depth: {bid_scatter['depth'].mean():,.0f} shares")
    if not ask_scatter.empty:
        # 显示文字：平均卖侧深度：`{ask_scatter['depth'].mean():,.0f}` 股
        print(f"  Mean ask depth: {ask_scatter['depth'].mean():,.0f} shares")

# %% [markdown]
# <a id="4-order-flow-imbalance-built-from-raw-messages"></a>
#
# ## 4. 从原始消息计算订单流不平衡
#
# 深度衡量挂着多少，订单流不平衡衡量它在往哪边变化。在每个时间桶内，买侧新增股数减去移除股数，卖侧也做同样计算，再求两侧之差：
#
# $$\text{OFI} = (\text{bid adds} - \text{bid removes}) - (\text{ask adds} - \text{ask removes})$$
#
# 正值表示买盘相对卖盘增长，是买入压力的表现；负值则相反。
#
# **计入哪些变化。** 新增量来自 `A` 和 `F`，移除量来自 `D`、`X`、`E` 和 `C`。此处为便于手工推导，未处理 `U` 替换，因此移到另一价格的订单在此没有贡献。`02_itch_lob_reconstruction` 在重建循环内计算的不平衡包含替换，第 5 节采用该版本。两种数值不会精确到每一股都相同，横截面报告会注明所用来源。

# %% [markdown]
# <a id="build-the-order-registry"></a>
#
# ### 建立委托登记表
#
# 移除消息只指出委托号，不含买卖方向。因此先从新增消息生成登记表，记录当天创建的所有委托引用号及其初始方向、数量与价格。


# %%
def load_order_registry(messages_dir: Path, symbol: str) -> pl.DataFrame:
    # 中文说明
    # 建立委托登记表：order_reference_number → (side, shares, price, timestamp)。
    """Build order registry: order_reference_number → (side, shares, price, timestamp)."""
    orders = []
    for msg_type in ["A", "F"]:
        path = messages_dir / msg_type
        if path.exists():
            df = (
                pl.scan_parquet(path / "*.parquet")
                .filter(pl.col("stock") == symbol)
                .select(
                    ["order_reference_number", "buy_sell_indicator", "shares", "price", "timestamp"]
                )
                .collect()
            )
            if len(df) > 0:
                orders.append(df)
    if not orders:
        return pl.DataFrame()
    return pl.concat(orders).rename({"buy_sell_indicator": "side"})


# %% [markdown]
# <a id="load-the-removals"></a>
#
# ### 读取移除消息
#
# 四类消息会从簿上移除股数：`D` 删除委托剩余部分，`X` 部分撤单，`E` 和 `C` 成交。`C` 比 `E` 多给出成交价和是否可发布的标志，但都不改变 `executed_shares` 的含义，两者要扣的股数相同，漏掉 `C` 会少计成交。
#
# `D` 不带股数，因为它移除剩余全部：初始股数减去此前的部分撤单和成交。若按初始委托量扣减，部分成交的数量会被扣两次，一次在成交时，一次在删除余单时。


# %%
def load_order_removals(messages_dir: Path, order_refs: set) -> pl.DataFrame:
    # 中文说明
    # 加载登记表中各委托对应的撤销、删除及成交消息。
    """Load cancel/delete/execute messages for orders in our registry."""
    removals = []

    # 删除消息（D）：移除整笔委托
    d_path = messages_dir / "D"
    if d_path.exists():
        d_df = (
            pl.scan_parquet(d_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number"])
            .collect()
        )
        if len(d_df) > 0:
            d_df = d_df.with_columns(pl.lit("delete").alias("event_type"))
            removals.append(d_df)

    # 撤销消息（X）：部分撤单
    x_path = messages_dir / "X"
    if x_path.exists():
        x_df = (
            pl.scan_parquet(x_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number", "cancelled_shares"])
            .collect()
        )
        if len(x_df) > 0:
            x_df = x_df.rename({"cancelled_shares": "shares_removed"})
            x_df = x_df.with_columns(pl.lit("cancel").alias("event_type"))
            removals.append(x_df)

    # 成交消息（E）：已成交股数
    e_path = messages_dir / "E"
    if e_path.exists():
        e_df = (
            pl.scan_parquet(e_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number", "executed_shares"])
            .collect()
        )
        if len(e_df) > 0:
            e_df = e_df.rename({"executed_shares": "shares_removed"})
            e_df = e_df.with_columns(pl.lit("execute").alias("event_type"))
            removals.append(e_df)

    # 带价格的成交消息（C）：从簿上扣除成交股数，成交价格单列
    c_path = messages_dir / "C"
    if c_path.exists():
        c_df = (
            pl.scan_parquet(c_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number", "executed_shares"])
            .collect()
        )
        if len(c_df) > 0:
            c_df = c_df.rename({"executed_shares": "shares_removed"})
            c_df = c_df.with_columns(pl.lit("execute").alias("event_type"))
            removals.append(c_df)

    if not removals:
        return pl.DataFrame()
    return pl.concat(removals, how="diagonal")


# %% [markdown]
# <a id="aggregate-into-buckets"></a>
#
# ### 汇总到时间桶
#
# 在各时间桶内按买卖侧分别汇总新增与移除股数，将两侧展开为列，再以得到的四列计算不平衡。


# %%
def _pivot_by_side(
    df: pl.DataFrame, freq: str, value_col: str, bid_name: str, ask_name: str
) -> pl.DataFrame:
    # 中文说明
    # 按时间桶和买卖侧汇总数据框，再透视为宽表。
    """Aggregate a DataFrame by time bucket and side, then pivot to wide format."""
    agg = (
        df.with_columns(pl.col("timestamp").dt.truncate(freq).alias("bucket"))
        .group_by(["bucket", "side"])
        .agg(pl.col(value_col).sum().alias(value_col))
    )
    pivot = agg.pivot(on="side", index="bucket", values=value_col).fill_null(0)
    if "B" in pivot.columns:
        pivot = pivot.rename({"B": bid_name})
    if "S" in pivot.columns:
        pivot = pivot.rename({"S": ask_name})
    return pivot


# %% [markdown]
# <a id="enrich-removals-with-registry-data"></a>
#
# ### 用登记表补充移除消息
#
# 把移除消息与登记表关联，为每次移除恢复买卖方向与股数。


# %%
def _enrich_removals(removals: pl.DataFrame, registry: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将移除消息关联到登记表，按实际剩余挂单股数为每个删除事件定量。
    """Join removals with the registry and size each delete at the shares still resting."""
    removals = removals.join(
        registry.select(["order_reference_number", "side", "shares"]),
        on="order_reference_number",
        how="left",
    )
    if "shares_removed" not in removals.columns:
        removals = removals.with_columns(pl.lit(None, dtype=pl.Int64).alias("shares_removed"))

    # 计算该委托此前已因撤销和成交而扣除的股数。同时间戳的部分扣减必须排在删除之前。polars 不保证相同排序键保持输入顺序，因此显式把删除排在最后。
    sized = pl.col("shares_removed").fill_null(0).cast(pl.Int64)
    removals = removals.sort(
        ["order_reference_number", "timestamp", (pl.col("event_type") == "delete")]
    ).with_columns((sized.cum_sum() - sized).over("order_reference_number").alias("removed_before"))
    return removals.with_columns(
        pl.when(pl.col("shares_removed").is_null())
        .then((pl.col("shares").cast(pl.Int64) - pl.col("removed_before")).clip(lower_bound=0))
        .otherwise(pl.col("shares_removed").cast(pl.Int64))
        .alias("shares_removed")
    ).drop("removed_before")


# %% [markdown]
# <a id="compute-order-flow-imbalance"></a>
#
# ### 计算订单流不平衡
#
# 按给定频率将订单簿变化汇总为带方向的不平衡量。


# %%
def compute_ofi(messages_dir: Path, symbol: str, freq: str) -> pl.DataFrame:
    # 中文说明
    # 从原始 ITCH 消息计算订单流不平衡。
    #
    # 参数：
    #     messages_dir：已解析的 ITCH 消息存储，每类一个目录。
    #     symbol：要计算不平衡的股票。
    #     freq：用 polars 时长字符串表示的桶宽。调用方传入 `BUCKET_FREQ`，确保单只股票与横截面按同一间隔计量。
    """Compute Order Flow Imbalance from raw ITCH messages.

    Args:
        messages_dir: Parsed ITCH message store, one directory per message type.
        symbol: Stock to build the imbalance for.
        freq: Bucket width, as a polars duration string. The caller passes
            `BUCKET_FREQ` so the single stock and the cross-section are measured
            over the same interval.
    """
    # 建立委托登记表
    registry = load_order_registry(messages_dir, symbol)
    if registry.is_empty():
        return pl.DataFrame()

    # 显示文字：`{symbol}`：`{len(registry):,}` 笔委托
    print(f"  {symbol}: {len(registry):,} orders")

    # 加载移除消息并与登记表关联，以取得方向
    removals = load_order_removals(messages_dir, set(registry["order_reference_number"].to_list()))

    if not removals.is_empty():
        removals = _enrich_removals(removals, registry)
        print(f"  {symbol}: {len(removals):,} removals")

    # 按时间桶汇总新增与移除
    add_pivot = _pivot_by_side(registry, freq, "shares", "bid_adds", "ask_adds")
    # 空数据也须指定桶列类型。`pl.DataFrame({"bucket": []})` 会将其设为 Null，随后与日期时间键关联会因模式不符失败。若某天没有移除，本应直接保留新增量。
    rem_pivot = (
        _pivot_by_side(removals, freq, "shares_removed", "bid_removes", "ask_removes")
        if not removals.is_empty()
        else pl.DataFrame(schema={"bucket": add_pivot.schema["bucket"]})
    )

    # 桶内可能只有新增或只有移除，因此关联要保留双方并合并键，不能丢掉任一边。
    ofi_df = add_pivot.join(rem_pivot, on="bucket", how="full", coalesce=True).fill_null(0)

    for col in ["bid_adds", "ask_adds", "bid_removes", "ask_removes"]:
        if col not in ofi_df.columns:
            ofi_df = ofi_df.with_columns(pl.lit(0).alias(col))

    # 股数以无符号整数读入，但不平衡量有正负。须先转换再相减：UInt32 下 100 - 200 会回绕成 4,294,967,196。
    ofi_df = ofi_df.with_columns(
        (
            (pl.col("bid_adds").cast(pl.Int64) - pl.col("bid_removes").cast(pl.Int64))
            - (pl.col("ask_adds").cast(pl.Int64) - pl.col("ask_removes").cast(pl.Int64))
        ).alias("ofi")
    ).sort("bucket")

    return ofi_df


# %% [markdown]
# <a id="imbalance-against-the-next-buckets-return"></a>
#
# ### 不平衡与下一时间桶收益
#
# 将每个桶与桶末中间价对齐，计算下一个桶内的收益，再求相关。把收益向前对齐一个桶，使当期不平衡对应*随后*的变化；只有这种时序才可能衡量预测关系，而非同期关系。


# %%
# 初始化 OFI 分析变量
OFI_SYMBOL = list(lob_data.keys())[0] if lob_data else None
ofi_arr = None
ret_arr = None
corr_raw = None
corr_log = None

# %%
# 计算 OFI，并对齐价格数据
if MESSAGES_DIR.exists() and OFI_SYMBOL:
    # 显示文字：正在计算 `{OFI_SYMBOL}` 的 OFI……
    print(f"Computing OFI for {OFI_SYMBOL}...")
    ofi_df = compute_ofi(MESSAGES_DIR, OFI_SYMBOL, freq=BUCKET_FREQ)

    if not ofi_df.is_empty() and OFI_SYMBOL in lob_data:
        lob_df = lob_data[OFI_SYMBOL]

        if "mid_price" in lob_df.columns:
            # 获取分桶价格
            prices = (
                lob_df.with_columns(pl.col("timestamp").dt.truncate(BUCKET_FREQ).alias("bucket"))
                .group_by("bucket")
                .agg(pl.col("mid_price").last())
            )

            # 统一日期时间单位后关联
            ofi_df = ofi_df.with_columns(pl.col("bucket").dt.cast_time_unit("us"))
            prices = prices.with_columns(pl.col("bucket").dt.cast_time_unit("us"))
            ofi_prices = ofi_df.join(prices, on="bucket", how="inner")

            # 计算下一期收益
            ofi_prices = ofi_prices.sort("bucket").with_columns(
                (pl.col("mid_price").pct_change().shift(-1) * 10000).alias("next_return_bps")
            )

            # 筛选有效观测
            valid = ofi_prices.filter(
                pl.col("ofi").is_not_null() & pl.col("next_return_bps").is_finite()
            )

            if len(valid) >= 5:
                ofi_arr = valid["ofi"].to_numpy()
                ret_arr = valid["next_return_bps"].to_numpy()

                # 带符号的对数变换：sign(x) * log(1 + |x|)
                ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))

                corr_raw = np.corrcoef(ofi_arr, ret_arr)[0, 1]
                corr_log = np.corrcoef(ofi_log, ret_arr)[0, 1]
            else:
                # 显示文字：收益筛选后仅剩 `{len(valid)}` 个桶；样本不足，相关系数难以解读。
                print(
                    f"Only {len(valid)} buckets survived the return filter; a correlation "
                    f"needs more than that to mean anything."
                )
else:
    # 显示文字：未找到已解析的 ITCH 消息，请先运行 01_itch_parser。
    print("No parsed ITCH messages found. Run 01_itch_parser first.")

# %%
# 绘制 OFI 与收益
if ofi_arr is not None and ret_arr is not None:
    ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 面板 1：OFI 时间序列（原始数值，对称对数刻度）
    ofi_scaled = ofi_arr / 1000  # 以千股为单位显示
    axes[0].bar(range(len(ofi_arr)), ofi_scaled, color=COLORS["slate"], alpha=0.7)
    axes[0].axhline(0, color="black", lw=0.5)
    # 显示文字：时间桶（`{BUCKET_FREQ}`）
    axes[0].set_xlabel(f"Time bucket ({BUCKET_FREQ})")
    # 显示文字：OFI（千股）
    axes[0].set_ylabel("OFI (thousands of shares)")
    # 显示文字：每个 `{BUCKET_FREQ}` 时间桶的不平衡
    axes[0].set_title(f"Imbalance per {BUCKET_FREQ} bucket")
    axes[0].set_yscale("symlog", linthresh=1)  # 对带符号数据使用对数刻度
    axes[0].grid(True, alpha=0.3)

    # 面板 2：对数变换后的 OFI 散点图
    axes[1].scatter(ofi_log, ret_arr, alpha=0.7, s=80, color=COLORS["slate"])

    # 为对数变换后的数据拟合趋势线
    z = np.polyfit(ofi_log, ret_arr, 1)
    x_line = np.linspace(ofi_log.min(), ofi_log.max(), 100)
    axes[1].plot(x_line, np.polyval(z, x_line), color=COLORS["amber"], lw=2, label="Trend")

    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].axvline(0, color="black", lw=0.5)
    # 显示文字：OFI（带符号的对数刻度）
    axes[1].set_xlabel("OFI (signed log scale)")
    # 显示文字：下一桶收益（基点）
    axes[1].set_ylabel("Next-bucket return (bps)")
    # 显示文字：下一桶收益与订单流不平衡
    axes[1].set_title("Next-bucket return against order-flow imbalance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 显示文字：`{BUCKET_FREQ}`、`{OFI_SYMBOL}` 的订单流不平衡与下一桶收益
    fig.suptitle(
        f"Order-flow imbalance and next-bucket return over {BUCKET_FREQ}, {OFI_SYMBOL}",
        fontsize=12,
    )

    # 显示文字：两幅图并排。左图的横轴为桶序号，柱形表示每 `{BUCKET_FREQ}` 桶的订单流不平衡，纵轴为对称对数刻度，柱形在零线两侧伸展。右图将同一不平衡量作带符号对数变换，与下一桶以基点计的收益绘成散点，并叠加直线拟合，两个方向均有零值参考线。
    show_with_alt(
        fig,
        f"Two panels side by side. The left is a bar chart of order-flow imbalance per {BUCKET_FREQ} bucket "
        "against bucket number, on a symmetric logarithmic vertical scale with a line at zero, so bars run "
        "both above and below. The right is a scatter of the next bucket's return in basis points against the "
        "signed log of the same imbalance, with a straight fitted trend line through it and reference lines "
        "at zero on both axes.",
    )

    # 显示文字：`{OFI_SYMBOL}` 的订单流不平衡，桶宽 `{BUCKET_FREQ}`：
    print(f"Order-flow imbalance for {OFI_SYMBOL}, {BUCKET_FREQ} buckets:")
    print(f"  Buckets: {len(ofi_arr)}")
    # 显示文字：原始不平衡与下一桶收益的相关系数：`{corr_raw:.4f}`
    print(f"  Correlation with next-bucket return, raw imbalance: {corr_raw:.4f}")
    # 显示文字：带符号对数不平衡与下一桶收益的相关系数：`{corr_log:.4f}`
    print(f"  Correlation with next-bucket return, signed log:    {corr_log:.4f}")
    # 显示文字：不平衡范围：`{ofi_arr.min():,.0f}` 至 `{ofi_arr.max():,.0f}` 股
    print(f"  Imbalance range: {ofi_arr.min():,.0f} to {ofi_arr.max():,.0f} shares")


# %% [markdown]
# <a id="5-the-same-measurement-across-fifty-stocks"></a>
#
# ## 5. 在五十只股票上重复同一测量
#
# 一只股票只给出一个相关系数，无法分辨订单流是否含有信息，或该股当天恰巧存在趋势。将相同方法用于五十只股票，就能考察相关系数的分布。
#
# 这里采用重建时逐秒计算的 OFI，合计到一分钟桶，而不是第 4 节手工构建、忽略替换委托的版本。
#
# 证券至少贡献 `MIN_BUCKETS` 个桶才会入图，因此最多五十个点。单元直接输出本次实际入图的数量。
#
# 样本从当日股票按日消息数分成五层，每层十只，再固定下来，确保重跑仍为同一横截面。若只选交易活跃的证券，回答的问题会过于狭窄。若要重建另一只股票，可设置 `ITCH_SYMBOL` 后运行 `02_itch_lob_reconstruction`。


# %% [markdown]
# <a id="one-stocks-correlation"></a>
#
# ### 单只股票的相关系数
#
# 将每秒 OFI 合计到 `BUCKET_FREQ` 时间桶，以每桶末的中间价计算下一桶收益，再计算二者相关系数。对不平衡作带符号的对数变换，保留方向、压缩幅度，避免几个极端大桶单独决定皮尔逊相关系数。


# %%
def compute_ofi_correlation(lob_df: pl.DataFrame, symbol: str) -> dict | None:
    # 中文说明
    # 计算分桶订单流不平衡与下一桶收益的相关系数。
    #
    # 参数：
    #     lob_df：含 `ofi` 与 `mid_price` 的 LOB 快照。
    #     symbol：报告所用股票代码。
    #
    # 返回值：
    #     字典，含证券代码、桶数、相关系数及不平衡离散程度。若桶数少于 MIN_BUCKETS，返回 None。
    """Correlate bucketed order-flow imbalance against the next bucket's return.

    Args:
        lob_df: LOB snapshots carrying `ofi` and `mid_price`.
        symbol: Stock symbol, for reporting.

    Returns:
        Dictionary with symbol, bucket count, correlation and imbalance dispersion,
        or None when the symbol contributes fewer than MIN_BUCKETS buckets.
    """
    if "ofi" not in lob_df.columns:
        # 显示文字：`{symbol}`：快照不含 ofi 列
        print(f"  {symbol}: snapshots carry no ofi column")
        return None

    # 汇总为 1 分钟桶
    df = (
        lob_df.with_columns(pl.col("timestamp").dt.truncate(BUCKET_FREQ).alias("bucket"))
        .group_by("bucket")
        .agg(
            pl.col("ofi").sum().alias("ofi_bucket"),
            pl.col("mid_price").last().alias("mid_price"),
        )
        .sort("bucket")
    )

    # 计算下一分钟收益
    df = df.with_columns(
        (pl.col("mid_price").pct_change().shift(-1) * 10000).alias("next_return_bps")
    )

    # 筛选有效观测
    valid = df.filter(pl.col("ofi_bucket").is_not_null() & pl.col("next_return_bps").is_finite())

    if len(valid) < MIN_BUCKETS:
        return None

    ofi_arr = valid["ofi_bucket"].to_numpy()
    returns = valid["next_return_bps"].to_numpy()

    ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))
    correlation = np.corrcoef(ofi_log, returns)[0, 1]

    return {
        "symbol": symbol,
        "buckets": len(valid),
        "corr": correlation,
        "ofi_std": float(np.std(ofi_arr)),
    }


# %% [markdown]
# <a id="how-active-each-stock-was"></a>
#
# ### 衡量每只股票的活跃程度
#
# 当天收到的新增委托数直观衡量报价活跃度，因此横截面图以它作为横轴。


# %%
def load_order_counts() -> dict[str, int]:
    # 中文说明
    # 按股票统计新增消息数，合计 A 和 F。
    #
    # F 是含市场参与者标识的新增消息，与 A 一样会创建委托引用号。F 仅占全天所有新增消息的 1%，在某些报价稀疏的证券中却可占三分之一，因此上面的 load_order_registry 会读取两类。
    """Count each stock's add messages, A and F together.

    F is an Add Order carrying the market participant's identifier, so it creates an
    order reference exactly as A does. It is 1% of the day's adds overall but a third of
    them for some thinly quoted names, and load_order_registry above reads both.
    """
    # 每种类型分别扫描。F 有 `attribution` 列，而 A 没有，直接合成一次扫描会因模式不匹配而报错。
    counts: dict[str, int] = {}
    for msg_type in ("A", "F"):
        files = list((MESSAGES_DIR / msg_type).glob("*.parquet"))
        if not files:
            continue
        by_stock = pl.scan_parquet(files).select("stock").group_by("stock").len().collect()
        for row in by_stock.iter_rows(named=True):
            counts[row["stock"]] = counts.get(row["stock"], 0) + row["len"]
    return counts


# %% [markdown]
# <a id="the-cross-section"></a>
#
# ### 横截面
#
# 对每只有重建订单簿的证券重复单股测量，附上当日委托数，排除报价过少、无法估计的证券。


# %%
def analyze_all_stocks_ofi(
    lob_data: dict, order_counts: dict[str, int] | None = None
) -> list[dict]:
    # 中文说明
    # 计算所有可用股票的 OFI 与后续收益相关系数。
    """Compute OFI → return correlation for all available stocks."""
    if order_counts is None:
        order_counts = load_order_counts()

    results = []
    for symbol, df in lob_data.items():
        result = compute_ofi_correlation(df, symbol)
        if result is not None:
            # 在结果中加入当日新增委托消息数，作为更直观的活跃度指标
            result["order_count"] = order_counts.get(symbol, 0)
            results.append(result)
    return sorted(results, key=lambda x: x["corr"], reverse=True)


# %% [markdown]
# <a id="reading-the-cross-section"></a>
#
# ### 解读横截面
#
# 一个点代表一只股票，同时显示当日委托数以及 OFI 与后一桶收益的相关系数。由于各股委托数跨越多个数量级，横轴用对数刻度。重点是点在零线两侧如何分散，以及活跃度升高后分布是否收窄。


# %%
def plot_ofi_vs_returns(results: list[dict], ax=None):
    # 中文说明
    # 绘制各股当日委托数与不平衡–收益相关系数散点图。
    #
    # 参数：
    #     results：每只股票一个字典，含 'symbol'、'order_count' 和 'corr'。
    #     ax：可选坐标轴；为 None 时创建新图。
    """Scatter each stock's daily order count against its imbalance-return correlation.

    Args:
        results: One dict per stock with 'symbol', 'order_count' and 'corr'.
        ax: Optional axis; a new figure is created when None.
    """
    if not results:
        # 显示文字：没有可绘制的结果
        print("No results to plot")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.get_figure()

    # 横轴使用 order_count，比桶数更直观
    order_counts = np.array([r.get("order_count", r.get("buckets", 0)) for r in results])
    corrs = np.array([r["corr"] for r in results])
    symbols = [r["symbol"] for r in results]

    # 负值用蓝色，正值用红色。色阶以零为中心，范围按观测到的最大绝对相关系数设定，使中性色始终对应零。
    color_bound = float(np.max(np.abs(corrs))) if len(corrs) else 1.0
    scatter = ax.scatter(
        order_counts,
        corrs,
        s=150,
        c=corrs,
        cmap="coolwarm",
        vmin=-color_bound,
        vmax=color_bound,
        edgecolor="black",
        linewidth=1.5,
    )

    # 标注每只证券的代码
    for sym, oc, c in zip(symbols, order_counts, corrs, strict=False):
        ax.annotate(
            sym, (oc, c), textcoords="offset points", xytext=(8, 5), fontsize=9, fontweight="bold"
        )

    ax.set_xscale("log")
    # 显示文字：当日收到的新增委托消息数（对数刻度）
    ax.set_xlabel("Add messages received that day (log scale)", fontsize=12)
    # 显示文字：不平衡与下一桶收益的相关系数
    ax.set_ylabel("Correlation, imbalance to next-bucket return", fontsize=12)
    # 显示文字：不同交易活跃度下的不平衡–收益相关系数
    ax.set_title("Imbalance-return correlation by trading activity")
    ax.axhline(0, color="gray", linestyle="-", alpha=0.5, linewidth=1.5)
    ax.grid(True, alpha=0.3)

    # 显示文字：相关系数
    cbar = plt.colorbar(scatter, ax=ax, label="Correlation")
    cbar.ax.axhline(0, color="gray", linewidth=1)
    return fig


# %% [markdown]
# 按当天股票的新增消息数分为以下五层，每层抽取十只后固定。若每次运行都重新抽样，图形会因与订单流无关的原因改变；固定样本可使图形复现。

# %%
HIGH_AND_MID_ACTIVITY = [
    # 第 1 层：高活跃度
    "QQQ",
    "SPY",
    "TQQQ",
    "IWM",
    "AMD",
    "DIA",
    "AAPL",
    "XLK",
    "SH",
    "MSFT",
    # 第 2 层：中高活跃度
    "DBO",
    "NWS",
    "AAWW",
    "TAP",
    "AGRX",
    "RUBI",
    "RETA",
    "FPX",
    "FUT",
    "PRTY",
    # 第 3 层：中等活跃度
    "CDMO",
    "DWX",
    "RYF",
    "OVID",
    "BGR",
    "MITK",
    "PSCU",
    "NWPX",
    "ITRN",
    "AVGR",
]

LOW_ACTIVITY = [
    # 第 4 层：中低活跃度
    "AUG",
    "ISR",
    "ELAT",
    "AFMC",
    "GHG",
    "SBR",
    "PBE",
    "UBP-K",
    "CIK",
    "AIRI",
    # 第 5 层：低活跃度
    "VGI",
    "PMM",
    "WINS",
    "RCON",
    "JOYY",
    "ISIG",
    "BAC-A",
    "CMRE-E",
    "LOAC",
    "BRN",
]

CROSS_SECTION_SYMBOLS = HIGH_AND_MID_ACTIVITY + LOW_ACTIVITY

# %%
cross_section_data = {
    sym: lob_data[sym]
    for sym in CROSS_SECTION_SYMBOLS
    if sym in lob_data and "ofi" in lob_data[sym].columns
}
# 显示文字：横截面：`{len(CROSS_SECTION_SYMBOLS)}` 只证券中有 `{len(cross_section_data)}` 只具有带不平衡指标的重建订单簿
print(
    f"Cross-section: {len(cross_section_data)} of {len(CROSS_SECTION_SYMBOLS)} symbols have "
    f"a reconstructed book with imbalance"
)

cross_section_results = analyze_all_stocks_ofi(cross_section_data)
# 显示文字：其中 `{len(cross_section_results)}` 只贡献至少 `{MIN_BUCKETS}` 个桶，可计算相关系数
print(
    f"Of those, {len(cross_section_results)} contributed at least {MIN_BUCKETS} buckets "
    f"and carry a correlation"
)

if len(cross_section_results) >= 3:
    # 原书图表脚本从保存的横截面重绘本图，无需重跑本章的 ITCH 流程。
    results_df = pl.DataFrame(
        [
            {
                "symbol": r["symbol"],
                "order_count": r.get("order_count", 0),
                "corr": r["corr"],
                "buckets": r.get("buckets", 0),
            }
            for r in cross_section_results
        ]
    )
    results_path = OUTPUT_DIR / "ofi_correlation_cross_section.parquet"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.write_parquet(results_path)
    # 显示文字：横截面已保存至 `{display_path(results_path)}`
    print(f"Saved cross-section to {display_path(results_path)}")

    # 显示文字：横截面：`{len(cross_section_results)}` 只纳斯达克股票
    print(f"Cross-section: {len(cross_section_results)} NASDAQ stocks")
    fig = plot_ofi_vs_returns(cross_section_results)
    # 显示文字：散点图中每个标注代码的点代表一只股票。横轴为当日收到的新增委托消息数，对数刻度跨越多个数量级；纵轴为分桶 OFI 与下一桶收益的相关系数，零处有水平参考线。颜色也代表相关系数，以零为中心由蓝到红变化，右侧色条给出映射。
    show_with_alt(
        fig,
        "A scatter chart with one labelled point per stock. The horizontal axis is the number of add messages the stock received that day, on a logarithmic scale spanning several orders of magnitude; the vertical axis is that stock's correlation between bucketed order-flow imbalance and the next bucket's return, with a horizontal line at zero. Points are shaded blue through red by the same correlation, on a scale centred on zero, and a colour bar to the right gives the mapping.",
    )
else:
    # 显示文字：仅 `{len(cross_section_results)}` 只证券达到桶数门槛；横截面至少需要三只。请用 ITCH_SYMBOL 为其他证券运行 02_itch_lob_reconstruction。
    print(
        f"Only {len(cross_section_results)} symbol(s) cleared the bucket threshold; the "
        f"cross-section needs at least three. Run 02_itch_lob_reconstruction for more "
        f"symbols with ITCH_SYMBOL."
    )

# %% [markdown]
# 下表按相关系数从最正到最负排列，并在表下报告整个横截面的离散程度。

# %%
cross_section_table = pl.DataFrame(
    [
        {
            "symbol": r["symbol"],
            "add_messages": r.get("order_count", 0),
            "buckets": r.get("buckets", 0),
            "correlation": r["corr"],
        }
        for r in cross_section_results
    ]
)
cross_section_table

# %%
if len(cross_section_results) >= 3:
    corrs = np.array([r["corr"] for r in cross_section_results])
    # 显示文字：`{len(corrs)}` 只股票的相关系数：
    print(f"Correlations across {len(corrs)} stocks:")
    # 显示文字：范围：`{corrs.min():.3f}` 至 `{corrs.max():.3f}`
    print(f"  Range:              {corrs.min():.3f} to {corrs.max():.3f}")
    # 显示文字：均值：`{corrs.mean():.3f}`
    print(f"  Mean:               {corrs.mean():.3f}")
    # 显示文字：标准差：`{corrs.std():.3f}`
    print(f"  Standard deviation: {corrs.std():.3f}")
    # 显示文字：正相关：`{len(corrs)}` 只中有 `{(corrs > 0).sum()}` 只
    print(f"  Positive:           {(corrs > 0).sum()} of {len(corrs)}")

# %% [markdown]
# <a id="6-summary-statistics"></a>
#
# ## 6. 汇总统计
#
# 为前面分析过的 LOB 数据计算汇总指标。


# %%
def compute_liquidity_summary(lob_df: pl.DataFrame) -> dict:
    # 中文说明
    # 从 LOB 数据计算流动性汇总指标。
    """Compute liquidity summary metrics from LOB data."""
    metrics = {}

    # 价差指标
    if "spread" in lob_df.columns:
        valid = lob_df.filter(pl.col("spread") > 0)["spread"]
        if len(valid) > 0:
            metrics["mean_spread"] = valid.mean()
            metrics["median_spread"] = valid.median()

    # 价格
    if "mid_price" in lob_df.columns:
        metrics["mean_price"] = lob_df["mid_price"].mean()

    # 最优档深度
    if "bid_size_0" in lob_df.columns:
        metrics["mean_bid_depth"] = lob_df["bid_size_0"].mean()
    if "ask_size_0" in lob_df.columns:
        metrics["mean_ask_depth"] = lob_df["ask_size_0"].mean()

    return metrics


# %%
# 输出可用股票的汇总统计
if lob_data:
    print("\n" + "=" * 60)
    # 显示文字：LOB 分析汇总
    print("LOB Analysis Summary")
    print("=" * 60)

    for symbol, df in lob_data.items():
        metrics = compute_liquidity_summary(df)
        print(f"\n{symbol}:")
        print(f"  Snapshots: {len(df):,}")
        if "mean_price" in metrics:
            # 显示文字：平均价格：$`{metrics['mean_price']:.2f}`
            print(f"  Avg price: ${metrics['mean_price']:.2f}")
        if "mean_spread" in metrics:
            spread_bps = metrics["mean_spread"] / metrics.get("mean_price", 1) * 10000
            # 显示文字：平均价差：$`{metrics['mean_spread']:.4f}`（`{spread_bps:.1f}` 基点）
            print(f"  Avg spread: ${metrics['mean_spread']:.4f} ({spread_bps:.1f} bps)")
        if "mean_bid_depth" in metrics and "mean_ask_depth" in metrics:
            # 显示文字：平均深度：买侧 `{metrics['mean_bid_depth']:,.0f}` 股／卖侧 `{metrics['mean_ask_depth']:,.0f}` 股
            print(
                f"  Avg depth: {metrics['mean_bid_depth']:,.0f} bid / {metrics['mean_ask_depth']:,.0f} ask"
            )


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **用基点表示价差。** 以美元表示的价差混合了交易成本和价格水平，因此无法直接比较不同股票的价差，也无法在价格发生变化的时段内直接比较价差。
# 2. **先压缩，再计算相关系数。** 分桶后的订单流呈重尾分布，用原始值计算的皮尔逊相关系数会由少数几个桶决定。带符号的对数变换保留方向，压缩幅度。本笔记本同时报告变换前后的相关系数，两者之差反映了这种影响的大小。
# 3. **横截面能回答单只股票无法回答的问题。** 单个相关系数缺少参照。横截面给出了相关系数的分布，应当关注这个分布的离散程度。
# 4. **说明使用的是哪一种不平衡指标。** 本章使用两种指标。根据新增和移除委托手工构建的指标忽略了委托替换，订单簿重建过程中计算的指标则计入了替换。两种指标名称相同，数值不同，因此各节都注明了来源。
# 5. **固定横截面样本，使图形可复现。** 如果在每次运行时才确定股票样本，图形就会因与研究问题无关的因素而变化。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 样本仅涵盖一个交易场所的一个交易日。这里的全部活动都发生在同一交易日，且都路由到纳斯达克，因此无法据此确定结论能否推广到其他时段或交易场所。
# - 相关系数直接根据当日数据计算，样本没有划分，所有观测都参与计算。结果描述的是当天的情况，不能用来预测另一个交易日。
# - 报价稀疏的股票因达不到桶数门槛而被排除，因此横截面只涵盖报价足够多、能够进行测量的股票。
# - 订单簿数据仅包含最优报价档，因此这里的深度指最优买价和最优卖价处的挂单量。
#
# <a id="bridge-to-later-chapters"></a>
#
# ### 与后续章节的联系
#
# | 章节 | 与本节内容的联系 |
# |---------|---------------------------|
# | **第 6 章** | 以极端订单流和价差为条件的订单流策略 |
# | **第 8 章** | 特征工程：价差、不平衡、日内时段 |
# | **第 9 章** | 评估微观结构信号的衰减 |
# | **第 19 章** | 利用流动性建立价格冲击模型 |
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

# %%
