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
# <a id="databento-mbo-order-flow-predictability"></a>
#
# # DataBento MBO：订单流的预测能力
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 量化 NVDA 的一分钟订单流不平衡对下一分钟收益率的预测能力。分别以报价中点和决策时可执行的买价或卖价为基准，计算并比较后续价格变动（markout），以揭示 §3.3 提醒读者关注的统计信号与交易盈亏之间的差距。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 根据 `08_databento_lob_reconstruction` 写出的限价订单簿重建结果（Parquet 文件），构造分钟频率的订单流不平衡（OFI）指标。
# - 衡量多个预测期限（1、5、10、30 分钟）上的预测能力，并认识到在这种长度的样本中，相关系数很小，估计噪声很大。
# - 区分以报价中点为基准的 markout 和以可执行报价为基准的 markout，并解释为何在不足一分钟的期限内，买卖价差与订单排队动态主导交易盈亏。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.3《从原始消息到限价订单簿》，“订单簿的典型事实：预测模式”中关于可交易性的提示。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - DataBento XNAS-ITCH 的 MBO Parquet 文件位于 `data/equities/market/microstructure/market_by_order/NVDA/`（2024 年 11 月的 10 个交易日）。
#
# <a id="data-source"></a>
#
# ## 数据来源
#
# DataBento 提供机构级的**逐笔委托（MBO）**数据：
# - 记录每一笔委托的新增、撤销、修改和成交。
# - 提供纳秒级时间戳，包括交易所时间和消息接收时间。
# - 数据已按证券代码筛选，无需进行 ITCH 的 stock_locate 映射。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# DataBento MBO：在逐笔数据中分析 OFI 信号，研究订单流的预测能力。
"""DataBento MBO: Order Flow Predictability — analyzing OFI signals in tick data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from tqdm.auto import tqdm

from data import load_mbo_data
from utils.paths import display_path, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42

# %%
set_global_seeds(SEED)

# 在仓库配色基础上增加两种色调：同轴的第二条序列用较浅的蓝色，另一种采用即使转成灰度也能与前两色区分的棕色。
COLORS = {**COLORS, "accent": "#4A90A4", "warm": "#8B4513"}

# %%
OUTPUT_DIR = get_output_dir(3, "databento")

SYMBOL = "NVDA"

# 从标准加载器取得文件路径。
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DIR = data_files[0].parent if data_files else None

# 正常运行使用所有文件；测试时限制数量。
MAX_FILES = None
MAX_ROWS = None

if SYMBOL_DIR and SYMBOL_DIR.exists():
    data_files = sorted(SYMBOL_DIR.glob("*.parquet"))
    if MAX_FILES:
        data_files = data_files[:MAX_FILES]
    print(f"Symbol: {SYMBOL}")
    # 显示文字：数据文件涵盖 `{len(data_files)}` 天
    print(f"Data files: {len(data_files)} days")
    if data_files:
        dates = [f.stem.split("-")[-1].split(".")[0] for f in data_files]
        # 显示文字：日期范围：`{dates[0]}` 至 `{dates[-1]}`
        print(f"Date range: {dates[0]} to {dates[-1]}")
else:
    # 显示文字：在 `{display_path(SYMBOL_DIR)}` 未找到 DataBento 数据
    print(f"DataBento data not found at {display_path(SYMBOL_DIR)}")
    data_files = []

# %% [markdown]
# <a id="1-understanding-mbo-data"></a>
#
# ## 1. 理解 MBO 数据
#
# 逐笔委托数据记录订单簿的每一次变化：
#
# | 操作 | 含义 | 订单流所示信息 |
# |--------|---------|-------------------|
# | **Add（A）** | 提交新的限价委托 | 被动提供流动性 |
# | **Cancel（C）** | 撤回委托 | 撤走流动性 |
# | **Fill（F）** | 簿上委托获成交 | 主动买入需求或卖出供给 |
# | **Trade（T）** | 报告一笔成交 | 价格发现 |
#
# **side** 字段标明委托原先位于买盘还是卖盘。将操作与方向结合起来，就能看到订单流的动态变化。

# %%
ACTION_MAP = {"A": "Add", "C": "Cancel", "F": "Fill", "M": "Modify", "R": "Clear", "T": "Trade"}
SIDE_MAP = {"A": "Ask", "B": "Bid", "N": "None"}


def load_databento_day(file_path: Path, max_rows: int | None = None) -> pl.DataFrame:
    # 中文说明
    # 载入一天的 DataBento MBO 数据。
    """Load one day of DataBento MBO data."""
    df = pl.read_parquet(file_path)
    if max_rows and len(df) > max_rows:
        df = df.head(max_rows)

    # 如有需要，处理定点数格式的价格。
    if "price" in df.columns and df["price"].max() > 1_000_000:
        df = df.with_columns((pl.col("price") / 1e9).alias("price"))

    return df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))


# %%
sample_df = None
multi_day = None

if data_files:
    sample_df = load_databento_day(data_files[0], max_rows=MAX_ROWS)
    date_str = data_files[0].stem.split("-")[-1].split(".")[0]

    print(f"=== {SYMBOL} on {date_str} ===")
    # 显示文字：消息总数：`{len(sample_df):,}`
    print(f"Total messages: {len(sample_df):,}")

    # 各类消息构成。
    print("\nMessage composition:")
    action_counts = sample_df.group_by("action").len().sort("len", descending=True)
    total = len(sample_df)
    for row in action_counts.iter_rows():
        pct = 100 * row[1] / total
        print(f"  {ACTION_MAP.get(row[0], row[0]):8s} {row[1]:>12,} ({pct:5.1f}%)")

# %% [markdown]
# 上表几乎全由新增和撤单占据，成交通知只占一小部分。值得看的是两者的相对数量：对流动性好的股票而言，两笔相邻成交之间，簿上报价已经更新多次。因此，MBO 行情中的大部分消息记录的是订单簿内部的调整，实际换手的只占少数。这既解释了 MBO 的数据量为何庞大，也说明了它的信息价值：仅含成交的数据看不到这些调整。

# %% [markdown]
# <a id="2-book-pressure-measuring-order-flow-momentum"></a>
#
# ## 2. 订单簿压力：度量订单流动量
#
# 订单簿压力把窗口内的每条消息加权后，汇总为一个有正负号的数值；权重取决于该条消息应有多大影响：
#
# $$P = \sum_i s_i \, w_i \, q_i \, e^{-\lambda d_i}$$
#
# 其中 $q_i$ 是消息涉及的数量，其余各项含义如下：
#
# - $s_i$ 表示方向，买侧为正、卖侧为负。
# - $w_i$ 表示操作。新增委托增加簿上数量，权重为正；撤单移除数量，权重为负。委托获成交取半权重，因为它既使挂单减少，又透露有交易者愿意立即交易，这两种信息的指向相反。
# - $d_i$ 是消息价位到报价中点的距离，$\lambda$ 决定影响随距离衰减得有多快。距市价五美分的订单被撤走，可能无人察觉；下一笔成交则会打到最优报价上的订单。
#
# 总和为正表示在给予近端价位更大权重后，买侧相对卖侧有所增强。它能否预示下一次价格变化，留待后面的数据检验，而非预先假定。


# %%
def compute_book_pressure(
    df: pl.DataFrame,
    decay_lambda: float = 0.01,
    ema_halflife: int = 100,
) -> pl.DataFrame:
    # 中文说明
    # 根据 MBO 消息计算订单簿压力，并用指数移动平均平滑。
    """Compute book pressure from MBO messages with EMA smoothing."""
    book_actions = df.filter(pl.col("action").is_in(["A", "C", "F"]))
    if len(book_actions) == 0:
        return df.with_columns(pl.lit(0.0).alias("book_pressure"))

    # 使用近期成交计算滚动中间价格，避免使用未来信息。
    trades = df.filter(pl.col("action") == "T").select(["timestamp", "price"])

    if len(trades) > 0:
        rolling_mid = trades.with_columns(
            pl.col("price").rolling_mean(window_size=100, min_samples=1).alias("mid_price")
        ).select(["timestamp", "mid_price"])

        df = df.sort("timestamp").join_asof(
            rolling_mid.sort("timestamp"), on="timestamp", strategy="backward"
        )
        df = df.with_columns(pl.col("mid_price").fill_null(rolling_mid["mid_price"][0]))
    else:
        df = df.with_columns(pl.lit(book_actions["price"].median()).alias("mid_price"))

    # 计算订单簿压力的各个分量。
    result = (
        df.with_columns(
            [
                pl.when(pl.col("side") == "B")
                .then(1.0)
                .when(pl.col("side") == "A")
                .then(-1.0)
                .otherwise(0.0)
                .alias("side_sign"),
                pl.when(pl.col("action") == "A")
                .then(1.0)
                .when(pl.col("action") == "C")
                .then(-1.0)
                .when(pl.col("action") == "F")
                .then(0.5)
                .otherwise(0.0)
                .alias("action_weight"),
                (pl.col("price") - pl.col("mid_price")).abs().alias("dist_from_mid"),
            ]
        )
        .with_columns((-decay_lambda * pl.col("dist_from_mid")).exp().alias("decay_weight"))
        .with_columns(
            (
                pl.col("side_sign")
                * pl.col("action_weight")
                * pl.col("size")
                * pl.col("decay_weight")
            ).alias("raw_pressure")
        )
        .with_columns(
            pl.col("raw_pressure").ewm_mean(half_life=ema_halflife).alias("book_pressure")
        )
    )

    return result.select(
        ["timestamp", "action", "side", "price", "size", "order_id", "book_pressure"]
    )


# %%
pressure_df = None
if sample_df is not None and len(sample_df) > 0:
    # 选取上午流动性较好的一个小时（America/New_York 的 10:00–11:00）。保存的时间戳是没有时区标记的 UTC，须先转换再筛选；直接取 UTC 10:00–11:00 会落在美东时间 05:00–06:00 的清淡盘前时段。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    sample_hour = sample_df.filter((_et.dt.hour() >= 10) & (_et.dt.hour() < 11))

    if len(sample_hour) > 1000:
        pressure_df = compute_book_pressure(sample_hour)

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # 上图：成交价。
        trades = pressure_df.filter(pl.col("action") == "T").to_pandas()
        if len(trades) > 0:
            axes[0].plot(
                trades["timestamp"],
                trades["price"],
                ".",
                markersize=1,
                alpha=0.5,
                color=COLORS["blue"],
            )
            # 显示文字：成交价（美元）
            axes[0].set_ylabel("Trade Price ($)")
            # 显示文字：订单簿压力与价格：`{SYMBOL}`（`{date_str}`）
            axes[0].set_title(f"Book Pressure vs Price - {SYMBOL} ({date_str})")

        # 下图：订单簿压力，为便于阅读而截去极端值。
        pressure_pd = pressure_df.to_pandas()
        pressure_clipped = pressure_pd["book_pressure"].clip(
            lower=pressure_pd["book_pressure"].quantile(0.01),
            upper=pressure_pd["book_pressure"].quantile(0.99),
        )
        axes[1].plot(
            pressure_pd["timestamp"], pressure_clipped, linewidth=0.5, color=COLORS["accent"]
        )
        axes[1].axhline(0, color="black", linestyle="--", linewidth=0.5)
        # 显示文字：订单簿压力（按 1%/99% 分位截断）
        axes[1].set_ylabel("Book Pressure (clipped at 1%/99%)")
        # 显示文字：时间（UTC）
        axes[1].set_xlabel("Time (UTC)")
        # 显示文字：买入压力
        axes[1].fill_between(
            pressure_pd["timestamp"],
            pressure_clipped,
            0,
            where=pressure_clipped > 0,
            alpha=0.3,
            color="green",
            label="Buy pressure",
        )
        # 显示文字：卖出压力
        axes[1].fill_between(
            pressure_pd["timestamp"],
            pressure_clipped,
            0,
            where=pressure_clipped < 0,
            alpha=0.3,
            color="red",
            label="Sell pressure",
        )
        axes[1].legend(loc="upper right")

        # 显示文字：两幅上下排列的图共用一小时的时间轴。上图用小点表示逐笔成交价；下图以折线表示订单簿压力，零线上方填色表示买压，零线下方填红色表示卖压。
        show_with_alt(
            fig,
            "Two stacked panels sharing a time axis over one hour of trading. The upper plots individual trade prices as small points. The lower plots book pressure as a line about a zero line, with the area above it shaded for buy pressure and the area below shaded in red for sell pressure.",
        )

        # 统计量。
        # 显示文字：=== 订单簿压力统计 ===
        print("=== Book Pressure Statistics ===")
        # 显示文字：均值：`{pressure_pd['book_pressure'].mean():>10.2f}`
        print(f"Mean:     {pressure_pd['book_pressure'].mean():>10.2f}")
        print(f"Std:      {pressure_pd['book_pressure'].std():>10.2f}")
        print(f"Skewness: {pressure_pd['book_pressure'].skew():>10.2f}")

# %% [markdown]
# **从图上能看到什么**
#
# 按每条消息绘图时，压力曲线十分密集，在零点附近窄幅震荡。绿色的净买入和红色的净卖出几乎连续交替，只有少数时段持续偏向同一侧。直觉上正压力应领先价格上跳，负压力应领先下跌，但图上的信噪比明显较低，原始曲线中看不出稳定的“买入区／卖出区”。
#
# 因此后文不再凭肉眼判断逐笔压力，而是汇总为分钟柱线，直接衡量订单流不平衡与未来收益率的关系。看似存在的信息到底是否真实，要靠下面的相关性分析与 markout 分析判断，不能只靠读图。

# %% [markdown]
# <a id="3-building-minute-bars-with-microstructure-features"></a>
#
# ## 3. 构建含微观结构特征的分钟柱线
#
# 对多数分析而言，逐笔数据噪声过大。这里将其汇总为分钟柱线，同时保留可能具有预测价值的微观结构信息。


# %%
def reconstruct_bbo_bars(df: pl.DataFrame, bar_freq: str = "1m") -> pl.DataFrame:
    # 中文说明
    # 从 MBO 消息流重建最优买卖报价，并在每根柱线记录快照。
    #
    # 反映*可交易盈亏*的 markout 需要使用可立即成交的订单实际会打到的报价，即决策时的最优买价和卖价；成交价代理无法满足要求。重放订单消息，按方向和价格维护挂单量，得到最优档，然后取每根柱线内最后一次报价。
    #
    # 新增（A）加入挂单；撤单（C）移除挂单量；委托成交（F）减少剩余量；修改（M）给订单重新定价；清空（R）清除该侧。以 ``order_id`` 为键，撤单、成交和修改操作就能调整订单实际所在的价位。
    """Reconstruct the best bid/offer from the MBO stream and snapshot it per bar.

    A markout that reflects *tradable* P&L needs the quotes a marketable order
    would actually hit — the best bid and best ask at decision time — not a
    trade-price proxy. We replay the order stream to maintain top of book
    (resting size by price on each side), then take the last quote in each bar.

    Add (A) inserts resting size; Cancel (C) removes it; Fill (F) reduces it;
    Modify (M) re-prices an order; Clear (R) wipes the side. We key on
    ``order_id`` so cancels, fills, and modifies adjust the level the order
    actually rested on.
    """
    orders: dict[int, tuple[str, float, int]] = {}  # order_id →（方向、价格、数量）
    bids: dict[float, int] = {}  # 价格 → 挂单量
    asks: dict[float, int] = {}  # 价格 → 挂单量
    # 增量跟踪最优报价，仅在当前最优档清空时才全面扫描。
    best_bid: float | None = None
    best_ask: float | None = None

    def _book(side: str) -> dict[float, int]:
        return bids if side == "B" else asks

    def _add(side: str, price: float, size: int) -> None:
        nonlocal best_bid, best_ask
        book = _book(side)
        book[price] = book.get(price, 0) + size
        if side == "B":
            if best_bid is None or price > best_bid:
                best_bid = price
        elif best_ask is None or price < best_ask:
            best_ask = price

    def _reduce(side: str, price: float, size: int) -> None:
        nonlocal best_bid, best_ask
        book = _book(side)
        if price in book:
            book[price] -= size
            if book[price] <= 0:
                del book[price]
                # 只有最优档清空时才重新扫描该侧。
                if side == "B" and price == best_bid:
                    best_bid = max(bids) if bids else None
                elif side == "A" and price == best_ask:
                    best_ask = min(asks) if asks else None

    ts_out: list = []
    bid_out: list[float | None] = []
    ask_out: list[float | None] = []

    for ts, action, side, price, size, oid in (
        df.sort("timestamp")
        .select(["timestamp", "action", "side", "price", "size", "order_id"])
        .iter_rows()
    ):
        if action == "A" and side in ("B", "A"):
            orders[oid] = (side, price, size)
            _add(side, price, size)
        elif action == "C":
            if oid in orders:
                s, p, sz = orders.pop(oid)
                _reduce(s, p, sz)
            elif side in ("B", "A"):
                _reduce(side, price, size)
        elif action == "F":
            if oid in orders:
                s, p, sz = orders[oid]
                _reduce(s, p, size)
                if sz - size > 0:
                    orders[oid] = (s, p, sz - size)
                else:
                    orders.pop(oid, None)
            elif side in ("B", "A"):
                _reduce(side, price, size)
        elif action == "M":
            if oid in orders:
                s, p, sz = orders.pop(oid)
                _reduce(s, p, sz)
            if side in ("B", "A"):
                orders[oid] = (side, price, size)
                _add(side, price, size)
        elif action == "R":
            orders.clear()
            bids.clear()
            asks.clear()
            best_bid = best_ask = None
        # 成交报告（T）不改变簿面，配对的委托成交（F）才更新簿面。

        ts_out.append(ts)
        bid_out.append(best_bid)
        ask_out.append(best_ask)

    bbo = pl.DataFrame(
        {"timestamp": ts_out, "best_bid": bid_out, "best_ask": ask_out},
        schema={"timestamp": pl.Datetime("ns"), "best_bid": pl.Float64, "best_ask": pl.Float64},
    )
    # 在每根柱线收盘时记录当时生效的报价，即柱内最后一次更新的报价。
    return bbo.group_by_dynamic("timestamp", every=bar_freq, period=bar_freq).agg(
        pl.col("best_bid").last(), pl.col("best_ask").last()
    )


# %%
def process_day_to_bars(
    file_path: Path, bar_freq: str = "1m", max_rows: int | None = None
) -> pl.DataFrame:
    # 中文说明
    # 将一天的数据汇总为分钟柱线，计算开高低收、成交量及订单流指标。
    """Process one day to minute bars with OHLCV and order flow metrics."""
    df = load_databento_day(file_path, max_rows=max_rows)

    # 用完整消息流重建最优报价，使开盘前仍在簿上的订单延续至盘中，之后再把柱线限制到常规交易时段。
    bbo_bars = reconstruct_bbo_bars(df, bar_freq=bar_freq)

    # 常规交易时段以交易所当地时钟定义，先转换时区再筛选。若用固定 UTC 窗口，一年中约有一半时间会错开一小时。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    df = df.filter(
        ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
        & (_et.dt.hour() < 16)
    )

    if len(df) == 0:
        return pl.DataFrame()

    trades = df.filter(pl.col("action") == "T")
    if len(trades) == 0:
        return pl.DataFrame()

    # 汇总为柱线。
    bars = trades.group_by_dynamic("timestamp", every=bar_freq, period=bar_freq).agg(
        [
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("size").sum().alias("volume"),
            pl.len().alias("trade_count"),
            # 转成有符号类型：``size`` 为无符号；若保持无符号，在净卖出的柱线上，下方用于计算 OFI 的 buy_volume - sell_volume 会下溢为很大的正值。Polars 会静默回绕。
            (pl.when(pl.col("side") == "B").then(pl.col("size")).otherwise(0))
            .sum()
            .cast(pl.Int64)
            .alias("buy_volume"),
            (pl.when(pl.col("side") == "A").then(pl.col("size")).otherwise(0))
            .sum()
            .cast(pl.Int64)
            .alias("sell_volume"),
            (pl.col("price") * pl.col("size")).sum().alias("notional"),
        ]
    )

    # 派生特征。
    bars = bars.with_columns(
        [
            (pl.col("close") / pl.col("open") - 1).alias("return"),
            pl.when(pl.col("buy_volume") + pl.col("sell_volume") > 0)
            .then(
                (pl.col("buy_volume") - pl.col("sell_volume"))
                / (pl.col("buy_volume") + pl.col("sell_volume"))
            )
            .otherwise(0.0)
            .alias("ofi"),
            (pl.col("notional") / pl.col("volume")).alias("vwap"),
        ]
    )

    bars = bars.join(bbo_bars, on="timestamp", how="left")
    bars = bars.with_columns(((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid_quote"))

    return bars


# %%
if data_files:
    all_bars = []
    n_days = MAX_FILES or len(data_files)
    for file in tqdm(data_files[:n_days], desc="Processing days"):
        bars = process_day_to_bars(file, max_rows=MAX_ROWS)
        if len(bars) > 0:
            all_bars.append(bars)

    if all_bars:
        multi_day = pl.concat(all_bars).sort("timestamp")
        # 显示文字：=== 多日数据集 ===
        print("\n=== Multi-Day Dataset ===")
        # 显示文字：分钟柱线数：`{len(multi_day):,}`
        print(f"Minute bars: {len(multi_day):,}")
        # 显示文字：交易日数：`{multi_day['timestamp'].dt.date().n_unique()}`
        print(f"Trading days: {multi_day['timestamp'].dt.date().n_unique()}")
        # 显示文字：日期范围：`{multi_day['timestamp'].min().date()}` 至 `{multi_day['timestamp'].max().date()}`
        print(
            f"Date range: {multi_day['timestamp'].min().date()} to {multi_day['timestamp'].max().date()}"
        )

# %% [markdown]
# <a id="4-the-key-question-does-ofi-predict-returns"></a>
#
# ## 4. 核心问题：OFI 能否预测收益率？
#
# 订单流不平衡（OFI）描述每分钟内主动买入和主动卖出之间的力量对比：
#
# **OFI =（主动买入量 − 主动卖出量）/ 总成交量**
#
# 取值从 -1（全部主动卖出）到 +1（全部主动买入）。在市场有效的假设下，主动买单推动价格上涨，主动卖单推动价格下跌，因而 OFI 应当对短期收益率有预测能力。
#
# 这种关系究竟有多强？能持续多久？


# %% [markdown]
# 在柱线收盘时才算出的信号，不可能在同一根柱线内执行。`LATENCY_BARS` 指定计算信号与执行之间相隔多少根柱线。这里只定义一次，供下方的 markout 计算和绘图单元共同读取；若各写一份，同一假设早晚会出现分歧。

# %%
LATENCY_BARS = 1


def compute_markouts(
    bars: pl.DataFrame, horizons: list | None = None, latency_bars: int = LATENCY_BARS
) -> pl.DataFrame:
    # 中文说明
    # 在每个交易时段内部，计算多个期限的未来收益率。
    """Compute forward returns at multiple horizons within each trading session."""
    if horizons is None:
        horizons = [1, 5, 10, 30]

    result = bars.clone().with_columns(pl.col("timestamp").dt.date().alias("session_date"))

    for h in horizons:
        # 标准 markout：当前至 h 分钟后的价格变动。
        result = result.with_columns(
            (pl.col("mid_quote").shift(-h).over("session_date") / pl.col("mid_quote") - 1).alias(
                f"markout_{h}"
            )
        )

        # 延迟调整：假设执行延迟 1 根柱线。
        p1 = pl.col("mid_quote").shift(-latency_bars).over("session_date")
        p2 = pl.col("mid_quote").shift(-h).over("session_date")
        result = result.with_columns((p2 / p1 - 1).alias(f"markout_{h}_adj"))

        # 可执行 markout：多头在决策时以卖价买入，在 h 根柱线后以买价卖出，模拟可立即成交订单的往返交易。它与中点 markout 的差额等于进场与出场各付一次的半价差之和。
        ask_now = pl.col("best_ask")
        bid_future = pl.col("best_bid").shift(-h).over("session_date")
        result = result.with_columns((bid_future / ask_now - 1).alias(f"markout_{h}_exec"))

    return result


# %%
if multi_day is not None and len(multi_day) > 0:
    multi_day = compute_markouts(multi_day, horizons=[1, 5, 10, 30], latency_bars=LATENCY_BARS)

    # 在各个交易时段内添加滞后 OFI。
    multi_day = multi_day.with_columns(
        [
            pl.col("ofi").shift(1).over("session_date").alias("ofi_lag1"),
            pl.col("ofi")
            .rolling_mean(window_size=5)
            .shift(1)
            .over("session_date")
            .alias("ofi_ma5"),
        ]
    )

    # 此处只筛预测变量。若在这里同时删除缺失 markout 的行，所有期限的样本都会截到最长期限，下方按各期限调用的 dropna() 就无从再筛选。
    pdf = multi_day.drop_nulls(["ofi", "ofi_lag1"]).to_pandas()

    # 显示文字：OFI(t-1) 与随后窗口收益率的相关系数
    print("Correlation of OFI(t-1) with the return over the following window\n")
    # 显示文字：对独立观测，标准误约为 1/sqrt(n)。这里前瞻窗口重叠，实际标准误更大。每个期限有自己的 n：窗口越长，每个交易时段末尾失去的柱线越多。
    print(
        "The standard error is roughly 1/sqrt(n) for independent draws and larger here, "
        "because the forward windows overlap. Each horizon has its own n: a longer "
        "window loses more bars at the end of each session.\n"
    )
    print(f"{'Horizon':<10}{'Bars':>10}{'Correlation':>14}{'In naive SEs':>15}")
    print("-" * 49)

    for h in [1, 5, 10, 30]:
        col = f"markout_{h}"
        if col not in pdf.columns:
            continue
        pair = pdf[["ofi_lag1", col]].dropna()
        if len(pair) < 2:
            continue
        corr = pair["ofi_lag1"].corr(pair[col])
        naive_se = 1 / np.sqrt(len(pair))
        print(f"{h:>3} min   {len(pair):>10,}{corr:>14.4f}{corr / naive_se:>15.1f}")

# %% [markdown]
# 阅读上表应结合最后一列，而不能只看中间列。无论数据如何，皮尔逊相关系数总会给出一个数；问题是，在这样的观测数量下，能否将它与噪声产生的相关区分开来。
#
# 有三点使可靠的标准误大于上方打印的朴素值。首先，相关系数是在分钟柱线面板上计算的，样本量是几千根柱线，而非几百万条消息。其次，未来收益窗口相互重叠：未来十分钟的收益与晚一分钟起算的收益共享九分钟，因此相邻记录包含许多重复信息。再者，同一时段内收益率存在序列相关。这三点都会使有效独立样本数低于柱线数。
#
# 因此，换个期限符号就反转，不能据此认定期限有效应。相关系数距零不足一个标准误，也不能证明没有关系：在这么多数据上，真实但很小的效应同样可能得到不精确的估计。这只能说明样本没能测出线性关系，至于它是否存在、方向如何，仍是开放问题。
#
# 因此，对微观结构信号更值得问的是经济问题：条件收益值多少基点，能否覆盖往返交易成本。经济问题与统计问题在两个方向上都可能有不同答案。本样本里与零无法区分的相关系数，仍可能对应足以覆盖成本的条件收益；估计十分精确的相关系数，也可能只值零点几个基点。接下来的图把以基点计的未来收益放在坐标轴上，便于同成本直接比较。

# %%
if multi_day is not None and len(multi_day) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 两图衡量同一件事，应使用同一组样本，即能计算 5 分钟 markout 的柱线。pdf 保留了各期限各自的样本，必须在此显式配对。
    paired = pdf[["ofi_lag1", "markout_5"]].dropna()

    # 散点图只取部分样本，否则点太密。
    sample = paired.sample(min(10000, len(paired)), random_state=42)

    # 左图：OFI 与 5 分钟收益率的散点及趋势线。
    axes[0].scatter(
        sample["ofi_lag1"],
        sample["markout_5"] * 10000,
        alpha=0.1,
        s=2,
        color=COLORS["blue"],
    )
    # 显示文字：订单流不平衡 OFI（t-1）
    axes[0].set_xlabel("OFI (t-1)")
    # 显示文字：5 分钟收益率（基点）
    axes[0].set_ylabel("5-Minute Return (bps)")
    # 显示文字：OFI 与未来 5 分钟收益率
    axes[0].set_title("OFI vs 5-Minute Forward Returns")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.5)
    axes[0].axvline(0, color="black", linestyle="--", linewidth=0.5)

    z = np.polyfit(sample["ofi_lag1"], sample["markout_5"] * 10000, 1)
    p = np.poly1d(z)
    x_line = np.linspace(-1, 1, 100)
    # 显示文字：趋势线（斜率=`{z[0]:.2f}`）
    axes[0].plot(
        x_line, p(x_line), color=COLORS["warm"], linewidth=2, label=f"Trend (slope={z[0]:.2f})"
    )
    axes[0].legend()

    # 右图：按十分位数组分组分析。
    paired = paired.assign(
        ofi_bin=pd.qcut(paired["ofi_lag1"], q=10, labels=False, duplicates="drop")
    )
    binned = paired.groupby("ofi_bin")["markout_5"].mean() * 10000

    colors = [COLORS["warm"] if v < 0 else COLORS["accent"] for v in binned.values]
    axes[1].bar(range(len(binned)), binned.values, color=colors, edgecolor="black", linewidth=0.5)
    # 显示文字：OFI 十分位组（1=卖出最强，10=买入最强）
    axes[1].set_xlabel("OFI Decile (1=Most Selling, 10=Most Buying)")
    # 显示文字：5 分钟平均收益率（基点）
    axes[1].set_ylabel("Mean 5-Min Return (bps)")
    # 显示文字：各 OFI 十分位组的 5 分钟平均收益率（在噪声范围内）
    axes[1].set_title("Mean 5-Min Return by OFI Decile (Within Noise)")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.5)

    spread = binned.iloc[-1] - binned.iloc[0]
    # 显示文字：首尾组之差：`{spread:.1f}` 基点
    axes[1].annotate(
        f"Spread: {spread:.1f} bps",
        xy=(8.5, binned.iloc[-1]),
        fontsize=10,
        ha="center",
    )

    # 显示文字：`{SYMBOL}`：订单流不平衡与随后收益率的关系
    fig.suptitle(f"{SYMBOL}: order-flow imbalance against the following return", fontsize=12)
    # 显示文字：`{SYMBOL}` 的两幅图。左图横轴为各根柱线的订单流不平衡，纵轴为随后窗口内的收益率，每根柱线对应一个点。右图按不平衡程度将柱线等分为十组，以柱高表示各组平均收益率，并标出最高与最低组的基点差。
    show_with_alt(
        fig,
        f"Two panels for {SYMBOL}. The left scatters each bar's order-flow imbalance against the return over the following window, one point per bar. The right sorts the bars into ten equal groups by imbalance and draws the mean return of each group as a bar, with an annotation giving the difference between the top and bottom groups in basis points.",
    )

# %% [markdown]
# 查看各十分位组的平均收益时，可以依次考察以下三点：
#
# - **组均值是否逐组上升。** 如果订单流包含价格方向信息，平均收益应从卖出最强的一组到买入最强的一组单调上升。把噪声分成十组，也容易看到中间各组的平均收益正负交替。
# - **两端是否比中间突出。** 如果信号集中在极端订单流中，首尾两组的平均收益应明显偏离其余各组。如果中间组的平均收益在幅度上也和两端一样大，这样分组就没有找出信号。
# - **最高组与最低组的平均收益之差是否大于赚取这一差额所需的交易成本。** 对流动性好的美股而言，一次往返交易的执行成本约为一两个基点。如果最高组减去最低组所得的收益差也只有这么大，无论正负，其幅度都只相当于交易成本，构不成优势。
#
# 第三点决定了信号是否具有交易价值。因此，下一幅图直接展示交易成本的影响，说明为什么在本例中，即使相关系数略微偏离零，也无法靠这一信号获得实际交易利润。

# %% [markdown]
# <a id="5-from-price-response-to-tradable-pl-three-markout-types"></a>
#
# ## 5. 从价格反应到可交易盈亏：三种 markout
#
# 上面的相关性是在报价中点上测得的*价格反应*信号。交易台真正能留下的收益要少一些，因为从信号到成交之间有两类摩擦。为区分它们，我们在各个期限上计算三种 markout：
#
# - **中点（p₂ − p₀）**：原始价格反应，从信号时刻到 *h* 根柱线后，计算报价中点的收益率。OFI 相关性基于这个数值，它也是对交易优势最乐观的估计。
# - **延迟调整（p₂ − p₁）**：允许一根柱线的执行延迟后，再计算同一个中点收益率。相对中点 markout 减少的部分，是订单在途期间衰减的超额收益。
# - **可执行（买卖报价）**：多头在决策时付**卖价**买入，在 *h* 根柱线后按**买价**卖出。与中点 markout 的差距，是进出场各支付半个价差。§3.3 提醒，在不足一分钟的期限内，这种摩擦可能把统计信号变为负的交易盈亏。
#
# 三者一起看，可以看清交易优势去了哪里：延迟令它减少，价差甚至可能把它耗尽。

# %% [markdown]
# 三种 markout 的差别在于用什么价格相减。中点 markout 是买卖报价中点的变动，表示完全没有摩擦时的信号。延迟调整后的指标晚一根柱线开始，这是收盘才计算的信号最早能采取行动的时点。可执行指标还计入了价差，那是主动跨价差成交的订单实际付出的代价。比较三种分布可以定位收益会在哪个环节损失，无需预设损失必然发生。

# %%
if multi_day is not None and len(multi_day) > 0:
    summary_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for i, h in enumerate([1, 5, 10, 30]):
        ax = axes[i // 2, i % 2]
        mid_col, adj_col, exec_col = f"markout_{h}", f"markout_{h}_adj", f"markout_{h}_exec"
        pdf_clean = multi_day.drop_nulls([mid_col, exec_col]).to_pandas()

        def _clip_bps(series):
            return series.clip(lower=series.quantile(0.01), upper=series.quantile(0.99)) * 10000

        ax.hist(
            _clip_bps(pdf_clean[mid_col]),
            bins=50,
            alpha=0.5,
            label="Midpoint (p₂-p₀)",
            color=COLORS["blue"],
            density=True,
        )
        # 显示文字：可执行 markout（按买卖报价计算）
        ax.hist(
            _clip_bps(pdf_clean[exec_col]),
            bins=50,
            alpha=0.5,
            label="Executable (bid/ask)",
            color=COLORS["warm"],
            density=True,
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=0.5)
        # 显示文字：Markout（基点）
        ax.set_xlabel("Markout (bps)")
        # 显示文字：密度
        ax.set_ylabel("Density")
        # 显示文字：`{h}` 分钟期限
        ax.set_title(f"{h}-Minute Horizon")
        ax.legend()

        mid_mean = pdf_clean[mid_col].mean() * 10000
        exec_mean = pdf_clean[exec_col].mean() * 10000
        # 显示文字：均值：`{mid_mean:+.1f}` 对 `{exec_mean:+.1f}` 基点
        # 价差成本：`{mid_mean - exec_mean:.1f}` 基点
        ax.annotate(
            f"mean: {mid_mean:+.1f} vs {exec_mean:+.1f} bps\nspread cost: {mid_mean - exec_mean:.1f} bps",
            xy=(0.95, 0.95),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=9,
        )

        # 当 h == LATENCY_BARS 时，延迟调整 markout 比较的是同一个价格，因此按定义等于零。只在更长的期限报告它。
        adj_mean = (
            multi_day.drop_nulls([adj_col])[adj_col].mean() * 10000 if h > LATENCY_BARS else None
        )
        summary_rows.append((h, mid_mean, adj_mean, exec_mean))

    # 显示文字：`{SYMBOL}`：四个期限的中点与可执行 markout
    fig.suptitle(f"{SYMBOL}: midpoint and executable markouts at four horizons", fontsize=12)
    # 显示文字：`{SYMBOL}` 的四幅图按两行两列排列，每幅对应一个未来期限，叠加两种以基点计的收益率分布：按报价中点算出的 markout，以及跨越价差的订单实际可得到的 markout。两种分布之间的差距是进场的半价差加上出场的半价差。
    show_with_alt(
        fig,
        f"Four panels in a two-by-two grid, one per forward horizon, for {SYMBOL}. Each overlays two distributions of returns in basis points: the markout measured on the quote midpoint, and the markout an order that crossed the spread would have realised. The gap between the two distributions is the half-spread paid on entry plus the one paid on exit.",
    )

    # 显示文字：=== 各类 markout 的均值（基点）===
    print("=== Mean markout by type (bps) ===")
    print(f"{'Horizon':<10}{'Midpoint':>12}{'Latency-adj':>14}{'Executable':>14}")
    print("-" * 50)
    for h, mid_mean, adj_mean, exec_mean in summary_rows:
        adj_str = f"{adj_mean:>14.1f}" if adj_mean is not None else f"{'≡ 0':>14}"
        print(f"{h:>3} min   {mid_mean:>12.1f}{adj_str}{exec_mean:>14.1f}")

# %% [markdown]
# **markout 分析的主要发现**
#
# 1. **中点 markout 最为乐观。** 它把全部价格反应算作信号收益，没有计入执行延迟和买卖价差。
#
# 2. **延迟会侵蚀优势。** 延迟一根柱线（p₂ − p₁）就失去最初一分钟内发生的那部分价格变动。在短期限上影响最大，到 30 分钟时总变动占主导，这部分影响已很小。
#
# 3. **价差可能耗尽优势。** 在卖价买入、买价退出，使可执行 markout 分布相对中点 markout 向左移约一个价差。在不足一分钟的期限上，这一差距往往超过信号本身。因此正的中点相关性是实现可交易收益的必要条件，却非充分条件。

# %% [markdown]
# <a id="6-save-results"></a>
#
# ## 6. 保存结果
#
# 导出处理后的分钟柱线，供下游分析使用。

# %%
if multi_day is not None and len(multi_day) > 0:
    output_file = OUTPUT_DIR / f"{SYMBOL}_minute_bars.parquet"
    multi_day.write_parquet(output_file)
    print(f"Saved: {output_file}")
    print(f"Shape: {multi_day.shape}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **把相关系数和标准误放在一起读。** 表中列出样本量、点估计以及用来判断估计值相对标准误有多大的比值。若估计值距零不到一个标准误，问题仍悬而未决：对当前样本过小的真实效应也会呈现这种结果。因此不能解读其正负号，也不能把不同期限间的符号翻转解释为期限效应。
#
# 2. **相互重叠的未来窗口不是独立观测。** 每分钟计算一次十分钟收益，相邻两个收益共享九分钟的信息。有效样本量远低于柱线数，朴素标准误也会低估实际标准误。把这些行视为独立的检验都会夸大置信程度。
#
# 3. **按十分位分组是为了找形态。** 若信号有方向性，各组均值可能呈单调斜坡，或首尾两端明显偏离中间。中间各组正负交替则是噪声排序后常见的模样。
#
# 4. **用交易成本判断微观结构信号的价值。** 如果首尾组的收益差只与往返成本相当，那只够支付费用，算不上微弱的优势。能否覆盖成本才决定信号的价值。因此列出三种 markout：中点是不计摩擦的信号，延迟调整后扣除了等待的损失，可执行指标则扣除了价差。对本来就看不出优势的信号，这些指标是在演示方法，不能用来认定某个实测损失。
#
# 5. **把订单流用作交易过滤条件，比用它直接预测方向更站得住脚。** 避免在强烈的单边订单流下逆势交易，需要的证据少于直接预测方向。本笔记本的数据支持前一种用法，没有为后一种提供支持。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只研究一只股票的一小段交易日。无法从中推论其他股票、时期或场所的规律。
# - 相关系数是无条件估计。这里没有将收益拆成永久与暂时成分，也没有按价差、波动率或时段加条件；这些维度可能含有被无条件平均抹去的结构。
# - 用于对照的成本是流动性较好的美股的常见数量级，并非对这里每笔交易费用的实际测量。
#
# <a id="databento-vs-itch-when-to-use-each"></a>
#
# ### 何时选用 DataBento 或 ITCH
#
# | 方面 | ITCH（免费） | DataBento（约 $10/证券/月） |
# |--------|-------------|----------------------------|
# | 格式 | 二进制，包含全部纳斯达克股票 | Parquet，按证券提供 |
# | 预处理 | 工作量大 | 很少 |
# | 覆盖多个交易所 | 否 | 是 |
# | 适用场景 | 学习、回测 | 生产、研究 |
#
# ---
#
# **下一步**：第 8 章以这些微观结构认识为基础，为机器学习模型构造超额收益因子。
