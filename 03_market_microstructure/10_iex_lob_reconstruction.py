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
# <a id="iex-lob-reconstruction-free-market-data-alternative"></a>
#
# # IEX 限价订单簿重建：免费市场数据方案
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 利用 IEX DEEP 重建按价位汇总的限价订单簿（L2），并与 `02_itch_lob_reconstruction` 中根据 NASDAQ ITCH 逐单重建的订单簿（L3）比较。在这一粒度上，IEX DEEP 是唯一免费且便于再分发的 L2 行情源。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 将 IEX DEEP 的 pcap 二进制数据解析为结构化消息，并说明其 11 种消息类型与 ITCH 约 20 种消息类型的差异。
# - 根据 `PriceLevelUpdate` 消息按价位维护订单簿，并说明仅提供深度的行情有哪些局限：无法跟踪单笔订单，也无法计算逐单撤单率。
# - 验证重建结果（价差为正、深度合理），并量化相较 ITCH 的信息损失，包括排队位置和订单生命周期方面的信息损失。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.2 的行情源分类列有 IEX HIST/DEEP。§3.3 将本笔记本与 ITCH、DataBento 并列，作为第三种订单簿重建实现。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - IEX DEEP pcap 文件位于 `data/equities/market/microstructure/iex/deep/*.pcap.gz`，通过 `data/equities/market/microstructure/iex_download.py --deep --smallest` 下载。
#
# > **重要数据说明**：`--smallest` 选择 IEX 数据量最小的 DEEP 文件，以减少下载量。随书示例所用文件来自一个非交易日，其中只有 IEX 内部的**测试证券代码**（ZIEXT、ZEXIT、ZXIET），价格均为固定的占位值。因此，下面的订单簿重建及价差、深度统计是用 IEX 的合成测试品种验证*解析器和 L2 算法*，**不能**用于描述实际交易证券的微观结构。要在真实股票上复现这些分析，请下载完整交易日的 DEEP 文件（去掉 `--smallest`），再按目标证券代码筛选。所用代码路径完全相同。
#
# <a id="iex-vs-nasdaq-key-differences"></a>
#
# ## IEX 与纳斯达克的主要差异
#
# | 方面 | NASDAQ ITCH | IEX DEEP |
# |--------|-------------|----------|
# | 限价订单簿粒度 | 逐单（L3） | 按价位汇总（L2） |
# | 占美国股票成交量的份额 | 成交量最大的单一交易场所之一 | 占比较小，为低个位数百分比 |
# | 延迟机制（speed bump） | 无 | 延迟 350 微秒 |
# | 消息类型 | 约 20 种 | 11 种 |
# | 数据获取 | 需许可 | 免费公开下载 |
#
# > **必需的来源声明**：数据由 IEX 免费提供。访问或使用 IEX 历史数据，即表示同意 [IEX 历史数据使用条款](https://www.iexexchange.io/legal/hist-data-terms)。
# >
# > **DEEP 说明**：提供各价位的完整深度，但不提供单笔订单 ID。可以看到每个价位的总挂单量，无法知道它由多少笔订单构成。

# %%
# 中文说明
# IEX 限价订单簿重建：使用免费市场数据分析订单簿。
"""IEX LOB Reconstruction — free market data alternative for limit order book analysis."""

from pathlib import Path

import polars as pl

from data import load_iex_hist
from utils.paths import get_output_dir
from utils.style import show_plotly_with_alt

# %% tags=["parameters"]
MAX_MESSAGES = 0  # 0 = all messages
SAVE_PARSED = True  # 将解析后的数据保存至输出目录。

# %%
# 路径。
OUTPUT_DIR = get_output_dir(3, "iex_deep")

# 统一 MAX_MESSAGES 的含义，0 表示不限条数。
if MAX_MESSAGES == 0:
    MAX_MESSAGES = None

# %% [markdown]
# <a id="1-load-raw-iex-hist-data"></a>
#
# ## 1. 载入原始 IEX HIST 数据
#
# IEX 按 T+1 提供 HIST 数据，滚动保存 12 个月的历史记录。用标准加载器寻找已下载的 pcap 文件。
#
# **可用行情**：
# - **TOPS**（最优档）：最优买卖报价及成交。
# - **DEEP**（订单簿深度）：所有价位的深度数据，重建订单簿需要此行情。
#
# 运行以下命令下载数据：
# ```bash
# python data/equities/market/microstructure/iex_download.py --deep --smallest
# ```

# %%
# 从标准位置取得原始 pcap 文件。
deep_files = load_iex_hist(feed="deep", get_raw_files=True)
assert deep_files, (
    "No IEX DEEP data found. Download first:\n"
    "  uv run python data/equities/market/microstructure/iex_download.py --deep --smallest"
)
# 显示文字：找到 `{len(deep_files)}` 个 DEEP 文件：
print(f"Found {len(deep_files)} DEEP file(s):")
for f in deep_files:
    size_mb = f.stat().st_size / 1e6
    print(f"  {f.name} ({size_mb:.1f} MB)")

try:
    tops_files = load_iex_hist(feed="tops", get_raw_files=True)
    # 显示文字：找到 `{len(tops_files)}` 个 TOPS 文件：
    print(f"\nFound {len(tops_files)} TOPS file(s):")
    for f in tops_files:
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name} ({size_mb:.1f} MB)")
except Exception:
    tops_files = []  # TOPS 为可选项。

# %% [markdown]
# <a id="2-parse-iex-tp-protocol"></a>
#
# ## 2. 解析 IEX-TP 协议
#
# IEX 使用自有二进制协议 IEX-TP 封装消息载荷。`iex_parser` 库负责底层解码。
#
# **DEEP 消息类型**：
# - `price_level_update`：各价位的订单簿深度变化。
# - `quote_update`：最优买卖报价变化。
# - `trade_report`：已执行的成交。

# %%
from iex_parser import DEEP_1_0, TOPS_1_6, Parser

# 显示文字：可使用 iex_parser 库
print("iex_parser library available")


# %% [markdown]
# <a id="extract-symbol-from-iex-message"></a>
#
# ### 从 IEX 消息中提取证券代码
#
# 从 IEX 消息的原始字节或字符串中解码证券代码字段。


# %%
def _extract_symbol(msg: dict) -> str:
    # 中文说明
    # 从原始 IEX 消息中解码证券代码，兼容 bytes 和 str。
    """Decode symbol from raw IEX message (handles bytes and str)."""
    symbol_raw = msg.get("symbol", b"")
    if isinstance(symbol_raw, bytes):
        return symbol_raw.decode().strip()
    return str(symbol_raw).strip()


# %% [markdown]
# <a id="normalize-iex-side-field"></a>
#
# ### 统一 IEX 的方向字段
#
# IEX 用多种格式表示订单方向，这里统一为 "bid"（买侧）或 "ask"（卖侧）。


# %%
def _normalize_side(msg: dict, side_debug: set) -> str:
    # 中文说明
    # 将 IEX 方向字段统一为 'bid' 或 'ask'，并记录原始值以便调试。
    """Normalize the IEX side field to 'bid' or 'ask', tracking raw values for debugging."""
    # 方向可能表示为 "B"/"S"、b"B"/b"S"、0/1、"buy"/"sell" 或其他字节形式。
    side_raw_orig = msg.get("side", msg.get("msg_flag", ""))
    side_debug.add((type(side_raw_orig).__name__, repr(side_raw_orig)))

    side_raw = side_raw_orig
    if isinstance(side_raw, bytes):
        side_raw = side_raw.decode()
    side_raw = str(side_raw).upper().strip()
    # IEX 规范规定 0x42='B'（买侧）、0x53='S'（卖侧）。
    is_bid = side_raw in ("B", "BUY", "0", "66")  # 66 = ord('B')
    return "bid" if is_bid else "ask"


# %% [markdown]
# <a id="dispatch-a-single-deep-message"></a>
#
# ### 分发单条 DEEP 消息
#
# 按消息类型把每条已解析消息放入相应的缓冲区。


# %%
def _process_deep_message(msg, symbol_str, trades, quotes, price_levels, side_debug):
    # 中文说明
    # 将单条 DEEP 消息放进相应的累积列表。
    """Dispatch a single DEEP message into the appropriate accumulator list."""
    msg_type = msg.get("type")

    if msg_type == "price_level_update":
        price_levels.append(
            {
                "timestamp": msg["timestamp"],
                "symbol": symbol_str,
                "side": _normalize_side(msg, side_debug),
                "price": float(msg["price"]),
                "size": msg["size"],
            }
        )

    elif msg_type == "quote_update":
        bid = float(msg["bid_price"])
        ask = float(msg["ask_price"])
        if bid > 0 and ask > 0:
            quotes.append(
                {
                    "timestamp": msg["timestamp"],
                    "symbol": symbol_str,
                    "bid_price": bid,
                    "bid_size": msg["bid_size"],
                    "ask_price": ask,
                    "ask_size": msg["ask_size"],
                }
            )

    elif msg_type == "trade_report":
        price = float(msg["price"])
        if price > 0:
            trades.append(
                {
                    "timestamp": msg["timestamp"],
                    "symbol": symbol_str,
                    "price": price,
                    "size": msg["size"],
                }
            )


# %% [markdown]
# <a id="build-result-dataframes"></a>
#
# ### 构建结果数据表
#
# 将累积的消息缓冲区转换为 Polars 数据表，供下游分析。


# %%
def _buffers_to_dataframes(
    trades: list, quotes: list, price_levels: list, total: int, side_debug: set
) -> dict:
    # 中文说明
    # 将累积的消息缓冲区整理为字典，各项值为相应的数据表。
    """Package accumulated message buffers into a result dict of DataFrames."""
    return {
        "trades": pl.DataFrame(trades) if trades else pl.DataFrame(),
        "quotes": pl.DataFrame(quotes) if quotes else pl.DataFrame(),
        "price_levels": pl.DataFrame(price_levels) if price_levels else pl.DataFrame(),
        "total_messages": total,
        "side_debug": side_debug,
    }


# %% [markdown]
# <a id="parse-iex-deep-messages"></a>
#
# ### 解析 IEX DEEP 消息
#
# 从原始 IEX DEEP pcap 文件中提取成交、报价及价位更新。


# %%
def parse_iex_deep(
    pcap_path: Path,
    symbols: list[str] | None = None,
    max_messages: int | None = None,
) -> dict:
    # 中文说明
    # 将 IEX DEEP pcap 文件解析为结构化数据表。
    #
    # DEEP 通过 price_level_update 消息提供订单簿的完整深度，同时包含 TOPS 的所有消息类型（报价、成交）。
    #
    # 参数
    # ----------
    # pcap_path : Path
    #     .pcap.gz 文件路径，须为 DEEP 格式，不能是 TOPS。
    # symbols : list[str]，可选
    #     按指定证券筛选，例如 ['AAPL', 'MSFT']。
    # max_messages : int，可选
    #     读取 N 条消息后停止，便于测试大型文件。
    #
    # 返回值
    # -------
    # 含 'trades'、'quotes'、'price_levels'、'total_messages' 键的字典。
    """
    Parse IEX DEEP pcap file into structured DataFrames.

    DEEP provides full depth of book via price_level_update messages,
    plus all TOPS message types (quotes, trades).

    Parameters
    ----------
    pcap_path : Path
        Path to .pcap.gz file (must be DEEP format, not TOPS)
    symbols : list[str], optional
        Filter to specific symbols (e.g., ['AAPL', 'MSFT'])
    max_messages : int, optional
        Stop after N messages (for testing large files)

    Returns
    -------
    dict with keys: 'trades', 'quotes', 'price_levels', 'total_messages'
    """
    trades = []
    quotes = []
    price_levels = []
    total = 0
    side_debug = set()

    symbols_upper = None
    if symbols:
        symbols_upper = {s.upper().strip() for s in symbols}

    with Parser(str(pcap_path), DEEP_1_0) as reader:
        try:
            msg_iter = iter(reader)
        except Exception:
            msg_iter = reader

        while True:
            try:
                msg = next(msg_iter)
            except StopIteration:
                break
            except (ValueError, OSError, EOFError) as e:
                # scapy 的 pcap 读取器在 Python 3.13+ 或读到 gzip 压缩 pcap 末尾时可能抛出 ValueError，这里按消息流结束处理。
                # 显示文字：[解析器] 已在 `{total:,}` 条消息后停止（`{type(e).__name__}`）
                print(f"\n  [Parser] Stopped after {total:,} messages ({type(e).__name__})")
                break

            total += 1

            symbol_str = _extract_symbol(msg)
            if symbols_upper and symbol_str not in symbols_upper:
                continue

            _process_deep_message(msg, symbol_str, trades, quotes, price_levels, side_debug)

            if max_messages and total >= max_messages:
                break

    return _buffers_to_dataframes(trades, quotes, price_levels, total, side_debug)


# %% [markdown]
# <a id="3-parse-deep-data"></a>
#
# ## 3. 解析 DEEP 数据
#
# 解析下载的 DEEP 文件，提取报价、成交和价位更新。

# %%
if deep_files:
    pcap_file = deep_files[0]
    print(f"Parsing: {pcap_file.name}")

    data = parse_iex_deep(pcap_file, max_messages=MAX_MESSAGES)

    # 显示文字：已解析 `{data['total_messages']:,}` 条消息
    print(f"\nParsed {data['total_messages']:,} messages")
    print(f"  Quotes: {len(data['quotes']):,}")
    # 显示文字：成交：`{len(data['trades']):,}`
    print(f"  Trades: {len(data['trades']):,}")
    # 显示文字：价位记录：`{len(data['price_levels']):,}`
    print(f"  Price Levels: {len(data['price_levels']):,}")

    # 调试：显示实际观察到的原始方向值。
    if data.get("side_debug"):
        # 显示文字：观察到的原始方向值：`{data['side_debug']}`
        print(f"\nRaw side values seen: {data['side_debug']}")

    # 显示各类数据的示例。
    if not data["quotes"].is_empty():
        # 显示文字：报价示例：
        print("\nSample quotes:")
        print(data["quotes"].head(5))

    if not data["trades"].is_empty():
        # 显示文字：成交样本：
        print("\nSample trades:")
        print(data["trades"].head(5))

    if not data["price_levels"].is_empty():
        # 显示文字：价位示例：
        print("\nSample price levels:")
        print(data["price_levels"].head(5))

        # 诊断：买卖方向的分布。
        side_counts = data["price_levels"].group_by("side").agg(pl.len().alias("count"))
        # 显示文字：方向分布：
        print("\nSide distribution:")
        print(side_counts)
else:
    # 显示文字：没有可解析的 DEEP 文件
    print("No DEEP files to parse")
    data = None

# %% [markdown]
# <a id="4-lob-reconstruction-from-price-level-updates"></a>
#
# ## 4. 根据价位更新重建订单簿
#
# IEX DEEP 提供**按价位汇总**的更新，重建过程更加简单：
# - 每条 `price_level_update` 给出该价位新的总挂单量。
# - 数量为 0 表示删除该价位。
# - 无需像 ITCH 那样跟踪单笔订单 ID。


# %%
class IEXOrderBook:
    # 中文说明
    # 使用 IEX DEEP 的价位更新重建简化限价订单簿。
    #
    # ITCH 重建需要跟踪单笔订单。IEX 则直接提供各价位的汇总数量，使状态机更简单。
    """
    Simple limit order book reconstructed from IEX DEEP price level updates.

    Unlike ITCH reconstruction (which tracks individual orders), IEX provides
    aggregated sizes at each price level, simplifying the state machine.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bids: dict[float, int] = {}  # 价格 → 数量
        self.asks: dict[float, int] = {}  # 价格 → 数量
        self.last_update = None

    def update(self, timestamp: int, side: str, price: float, size: int):
        # 中文说明
        # 应用一次价位更新。
        """Apply a price level update."""
        book = self.bids if side == "bid" else self.asks

        if size == 0:
            # 删除价位。
            book.pop(price, None)
        else:
            # 更新该价位的数量。
            book[price] = size

        self.last_update = timestamp

    def best_bid(self) -> tuple[float, int] | None:
        # 中文说明
        # 返回最优买价及其挂单量，即 (price, size)。
        """Return (price, size) of best bid."""
        if not self.bids:
            return None
        price = max(self.bids.keys())
        return (price, self.bids[price])

    def best_ask(self) -> tuple[float, int] | None:
        # 中文说明
        # 返回最优卖价及其挂单量，即 (price, size)。
        """Return (price, size) of best ask."""
        if not self.asks:
            return None
        price = min(self.asks.keys())
        return (price, self.asks[price])

    def spread(self) -> float | None:
        # 中文说明
        # 返回买卖价差。
        """Return bid-ask spread."""
        bid = self.best_bid()
        ask = self.best_ask()
        if bid and ask:
            return ask[0] - bid[0]
        return None

    def midpoint(self) -> float | None:
        # 中文说明
        # 返回报价中点。
        """Return midpoint price."""
        bid = self.best_bid()
        ask = self.best_ask()
        if bid and ask:
            return (bid[0] + ask[0]) / 2
        return None

    def depth(self, levels: int = 5) -> dict:
        # 中文说明
        # 返回买卖两侧各自最优的 N 档。
        """Return top N levels on each side."""
        bid_prices = sorted(self.bids.keys(), reverse=True)[:levels]
        ask_prices = sorted(self.asks.keys())[:levels]

        return {
            "bids": [(p, self.bids[p]) for p in bid_prices],
            "asks": [(p, self.asks[p]) for p in ask_prices],
        }


# %% [markdown]
# <a id="capture-a-single-lob-snapshot"></a>
#
# ### 记录单个订单簿快照
#
# 在指定时间戳记录当前簿面，包括最优买卖价、价差和报价中点。


# %%
def _capture_snapshot(book: IEXOrderBook, timestamp) -> dict:
    # 中文说明
    # 将当前订单簿状态作为快照字典返回。
    """Return a snapshot dict of the current order book state."""
    bid = book.best_bid()
    ask = book.best_ask()
    return {
        "timestamp": timestamp,
        "bid_price": bid[0] if bid else None,
        "bid_size": bid[1] if bid else None,
        "ask_price": ask[0] if ask else None,
        "ask_size": ask[1] if ask else None,
        "spread": book.spread(),
        "midpoint": book.midpoint(),
    }


# %% [markdown]
# <a id="reconstruct-lob-snapshots"></a>
#
# ### 重建订单簿快照
#
# 借助 IEXOrderBook 状态机，从价位更新生成固定间隔的簿面快照。


# %%
def reconstruct_lob_snapshots(
    price_levels: pl.DataFrame,
    symbol: str,
    snapshot_interval_sec: float = 1.0,  # 默认 1 秒。
) -> pl.DataFrame:
    # 中文说明
    # 根据价位更新定期重建订单簿快照。
    #
    # 参数
    # ----------
    # price_levels : pl.DataFrame
    #     单只证券的价位更新。
    # symbol : str
    #     需重建订单簿的证券代码。
    # snapshot_interval_sec : float
    #     快照间隔秒数（默认 1.0）。
    #
    # 返回值
    # -------
    # 含 timestamp、bid_price、bid_size、ask_price、ask_size、spread、midpoint 列的数据表。
    """
    Reconstruct periodic LOB snapshots from price level updates.

    Parameters
    ----------
    price_levels : pl.DataFrame
        Price level updates for a single symbol
    symbol : str
        Symbol to reconstruct
    snapshot_interval_sec : float
        Seconds between snapshots (default: 1.0)

    Returns
    -------
    DataFrame with columns: timestamp, bid_price, bid_size, ask_price, ask_size,
                           spread, midpoint
    """
    from datetime import timedelta

    # 按证券代码筛选并依时间排序。
    df = price_levels.filter(pl.col("symbol") == symbol).sort("timestamp")

    if df.is_empty():
        return pl.DataFrame()

    book = IEXOrderBook(symbol)
    snapshots = []

    # 取得第一个时间戳，可能是日期时间或整数纳秒。
    start_time = df["timestamp"][0]
    snapshot_delta = timedelta(seconds=snapshot_interval_sec)

    # 兼容日期时间和整数纳秒两种表示。
    if isinstance(start_time, int):
        # 将整数纳秒转换为日期时间。
        import datetime as dt

        start_time = dt.datetime.fromtimestamp(start_time / 1e9)
        # 时间戳列也一并转换。
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")).alias("timestamp"))

    next_snapshot = start_time + snapshot_delta

    for row in df.iter_rows(named=True):
        # 若已到设定间隔，则记录快照。
        while row["timestamp"] >= next_snapshot:
            snapshots.append(_capture_snapshot(book, next_snapshot))
            next_snapshot += snapshot_delta

        # 应用更新。
        book.update(row["timestamp"], row["side"], row["price"], row["size"])

    return pl.DataFrame(snapshots)


# %% [markdown]
# <a id="5-reconstruct-lob-for-active-symbols"></a>
#
# ## 5. 为活跃证券重建订单簿

# %%
if data and not data["price_levels"].is_empty():
    # 找出最活跃的证券代码。
    symbol_counts = (
        data["price_levels"]
        .group_by("symbol")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    # 显示文字：最活跃的证券（按价位更新数排名）：
    print("Most active symbols (by price level updates):")
    print(symbol_counts.head(10))

    # 为排名第一的证券重建订单簿。
    top_symbol = symbol_counts["symbol"][0]
    # 显示文字：正在为 `{top_symbol}` 重建订单簿
    print(f"\nReconstructing LOB for: {top_symbol}")

    snapshots = reconstruct_lob_snapshots(
        data["price_levels"],
        top_symbol,
        snapshot_interval_sec=1.0,  # 1 秒
    )

    # 显示文字：已生成 `{len(snapshots):,}` 个快照
    print(f"Generated {len(snapshots):,} snapshots")
    if not snapshots.is_empty():
        # 显示文字：快照示例：
        print("\nSample snapshots:")
        print(snapshots.head(10))
else:
    # 显示文字：没有可供重建的价位数据
    print("No price level data to reconstruct")
    snapshots = pl.DataFrame()
    top_symbol = None

# %%
# 检查数据完整程度。
if not snapshots.is_empty():
    valid_spreads = snapshots.filter(pl.col("spread").is_not_null())
    valid_midpoints = snapshots.filter(pl.col("midpoint").is_not_null())

    # 显示文字：数据完整程度：
    print("Data completeness:")
    # 显示文字：有价差的快照：`{len(valid_spreads):,}`（`{100 * len(valid_spreads) / len(snapshots):.1f}`%）
    print(
        f"  Snapshots with spread: {len(valid_spreads):,} ({100 * len(valid_spreads) / len(snapshots):.1f}%)"
    )
    # 显示文字：有报价中点的快照：`{len(valid_midpoints):,}`（`{100 * len(valid_midpoints) / len(snapshots):.1f}`%）
    print(
        f"  Snapshots with midpoint: {len(valid_midpoints):,} ({100 * len(valid_midpoints) / len(snapshots):.1f}%)"
    )

    if not valid_spreads.is_empty():
        # 显示文字：价差统计：
        print("\nSpread statistics:")
        print(f"  Min: ${valid_spreads['spread'].min():.4f}")
        # 显示文字：均值：$`{valid_spreads['spread'].mean():.4f}`
        print(f"  Mean: ${valid_spreads['spread'].mean():.4f}")
        print(f"  Max: ${valid_spreads['spread'].max():.4f}")
    else:
        # 显示文字：警告：没有有效价差，订单簿可能只有单侧行情
        print("\nWARNING: No valid spread data - order book may be one-sided")

# %% [markdown]
# <a id="6-save-parsed-data-to-canonical-location"></a>
#
# ## 6. 将解析后的数据保存至标准位置
#
# 保存解析结果，之后即可通过 `load_iex_hist()` 直接载入。

# %%
if data and SAVE_PARSED:
    # 从文件名提取日期，例如 20180908_IEXTP1_DEEP1.0.pcap.gz。
    date_str = pcap_file.name.split("_")[0]

    # 将每类数据分别保存至 OUTPUT_DIR。
    for dtype, parsed_df in [
        ("quotes", data["quotes"]),
        ("trades", data["trades"]),
        ("price_levels", data["price_levels"]),
    ]:
        if not parsed_df.is_empty():
            type_dir = OUTPUT_DIR / dtype
            type_dir.mkdir(parents=True, exist_ok=True)
            output_path = type_dir / f"{date_str}.parquet"
            parsed_df.write_parquet(output_path)
            # 显示文字：已将 `{len(parsed_df):,}` 行保存至 `{output_path}`
            print(f"Saved {len(parsed_df):,} rows to {output_path}")

    # 显示文字：数据已保存至 `{OUTPUT_DIR}`
    print(f"\nData saved to: {OUTPUT_DIR}")
else:
    # 显示文字：跳过保存（SAVE_PARSED=False 或无数据）
    print("Skipping save (SAVE_PARSED=False or no data)")

# %% [markdown]
# <a id="7-visualization-lob-evolution"></a>
#
# ## 7. 可视化：订单簿的变化

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.style import COLORS

if not snapshots.is_empty() and top_symbol:
    # 只保留同时有有效中点和价差的行，两项均须有买卖双边报价。
    valid_snapshots = snapshots.filter(
        pl.col("midpoint").is_not_null() & pl.col("spread").is_not_null()
    )

    # 显示文字：快照总数：`{len(snapshots):,}`
    print(f"Total snapshots: {len(snapshots):,}")
    # 显示文字：有效快照（有中点与价差）：`{len(valid_snapshots):,}`
    print(f"Valid snapshots (with midpoint/spread): {len(valid_snapshots):,}")

    if valid_snapshots.is_empty():
        # 显示文字：警告：没有可供绘图的有效快照。
        print("\nWARNING: No valid snapshots to visualize.")
        # 显示文字：订单簿只有买侧或只有卖侧时可能出现这种情况。
        print("This can happen when the order book only has one side (bids or asks, not both).")
        # 显示文字：ZIEXT/ZEXIT 等测试证券可能没有双边报价。
        print("Test symbols like ZIEXT/ZEXIT may not have two-sided markets.")

        # 显示当前实际具备的数据。
        has_bid = snapshots.filter(pl.col("bid_price").is_not_null())
        has_ask = snapshots.filter(pl.col("ask_price").is_not_null())
        # 显示文字：有买侧报价的快照：`{len(has_bid):,}`
        print(f"\nSnapshots with bids: {len(has_bid):,}")
        # 显示文字：有卖侧报价的快照：`{len(has_ask):,}`
        print(f"Snapshots with asks: {len(has_ask):,}")
else:
    # 显示文字：没有可供绘图的快照
    print("No snapshots to visualize")

# %%
if not snapshots.is_empty() and top_symbol:
    valid_snapshots = snapshots.filter(
        pl.col("midpoint").is_not_null() & pl.col("spread").is_not_null()
    )

    if not valid_snapshots.is_empty():
        # 时间戳已是日期时间类型。
        snapshots_plot = valid_snapshots.with_columns(pl.col("timestamp").alias("time"))
    else:
        snapshots_plot = pl.DataFrame()

# %%
if not snapshots.is_empty() and top_symbol and not snapshots_plot.is_empty():
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(f"{top_symbol} Midpoint", "Bid-Ask Spread"),
        vertical_spacing=0.1,
    )

    # 报价中点。
    fig.add_trace(
        go.Scatter(
            x=snapshots_plot["time"].to_list(),
            y=snapshots_plot["midpoint"].to_list(),
            mode="lines",
            name="Midpoint",
            line=dict(color=COLORS["blue"], width=1.5),
        ),
        row=1,
        col=1,
    )

    # 买卖价差
    fig.add_trace(
        go.Scatter(
            x=snapshots_plot["time"].to_list(),
            y=snapshots_plot["spread"].to_list(),
            mode="lines",
            name="Spread",
            line=dict(color=COLORS["amber"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(212, 168, 75, 0.2)",
        ),
        row=2,
        col=1,
    )

# %%
if not snapshots.is_empty() and top_symbol and not snapshots_plot.is_empty():
    # 显示文字：`{top_symbol}`：从 IEX DEEP 重建的报价中点与价差
    fig.update_layout(
        title=f"{top_symbol}: midpoint and spread reconstructed from IEX DEEP",
        height=500,
        showlegend=True,
        template="ml4t",
    )

    # 显示文字：价格（美元，$）
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    # 显示文字：价差（美元）
    fig.update_yaxes(title_text="Spread ($)", row=2, col=1)

    # 显示文字：`{top_symbol}` 的两幅图上下排列、共用时间轴。上图用一条线跟踪整个时段最优买卖报价中点；下图用一条线跟踪以美元计的买卖价差，并对曲线至零线之间的区域填色。
    show_plotly_with_alt(
        fig,
        f"Two stacked panels sharing a time axis for {top_symbol}. The upper traces the midpoint of the best bid and offer through the session as a single line. The lower traces the bid-ask spread in dollars as a single line filled down to zero.",
    )

# %% [markdown]
# <a id="8-key-takeaways-iex-vs-itch"></a>
#
# ## 8. 要点回顾：IEX 与 ITCH
#
# | 概念 | ITCH 的做法 | IEX DEEP 的做法 |
# |---------|---------------|-------------------|
# | **订单簿状态** | 跟踪单笔订单的新增、修改和删除 | 更新按价位汇总的挂单量 |
# | **成交归属** | 将成交执行消息与委托配对 | 直接使用成交报告 |
# | **消息量** | 很高，每天约数百万条 | 较低，每天约 100k–1M 条 |
# | **复杂度** | 较高，跟踪订单生命周期 | 较低，按价位更新 |
# | **使用场景** | 高频交易研究、订单流分析 | 一般微观结构研究、价差分析 |
#
# **结论**：IEX HIST 提供免费且便利再分发的 L2 行情，支持本笔记本的订单簿动态、价差及基础微观结构分析。它没有逐单（L3）粒度，要研究逐单撤单率或排队位置，需要 ITCH 或 DataBento。（请留意开头的数据说明：此处数值来自 `--smallest` 文件中的 IEX 测试证券，用于检验数据处理流程。若要获得真实证券的价差或深度，请换用完整交易日文件重新运行。）
#
# ---
#
# > **来源声明**：数据由 IEX 免费提供。访问或使用 IEX 历史数据，即表示同意 [IEX 历史数据使用条款](https://www.iexexchange.io/legal/hist-data-terms)。

# %% [markdown]
# <a id="references"></a>
#
# ## 参考资料
#
# - [IEX HIST 数据下载](https://iextrading.com/trading/market-data/)
# - [IEX DEEP 规范](https://iextrading.com/docs/IEX%20DEEP%20Specification.pdf)
# - [iex_parser Python 库](https://github.com/rob-blackbourn/iex_parser)
# - [IEX 历史数据条款](https://www.iexexchange.io/legal/hist-data-terms)
