# 中文说明
# 限价订单簿工具
#
# 用于根据 ITCH 消息重建限价订单簿（LOB）的通用函数。
# 以下脚本使用这些函数：
# - 03_market_microstructure/02_itch_lob_reconstruction.py（订单簿快照）
# - 03_market_microstructure/14_itch_bar_sampling.py（Lee-Ready 成交方向分类）
#
# 要点：替换消息（U）也能创建订单，并可形成如下消息链：
# A → U → U → U。消息通过 order_reference_number 引用订单，
# 该编号可能由此前任一新增消息（A/F）或替换消息（U）创建。
#
# 另含适用于生产环境的 Numba 加速版本，支持计算订单流不平衡（OFI）。
"""
Limit Order Book Utilities

Shared functions for LOB reconstruction from ITCH messages.
Used by:
- 03_market_microstructure/02_itch_lob_reconstruction.py (LOB snapshots)
- 03_market_microstructure/14_itch_bar_sampling.py (Lee-Ready trade classification)

Key insight: Orders can be created by Replace (U) messages through chains:
A → U → U → U. Messages reference orders by order_reference_number,
which may have been created by any prior Add (A/F) or Replace (U) message.

Includes Numba-accelerated version for production use with OFI computation.
"""

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numba
import numpy as np
import polars as pl
from numba import float64, int64
from numba.typed import Dict as NumbaDict
from tqdm.auto import tqdm


def get_stock_locate_mapping(itch_dir: Path) -> dict[str, int]:
    # 中文说明
    # 从 R（股票目录）消息加载股票代码 → stock_locate 的映射。
    #
    # R 消息提供股票代码与数值型 stock_locate 标识符之间的官方映射，
    # 其他所有 ITCH 消息都使用这些标识符。
    #
    # 参数
    # ----------
    # itch_dir : Path
    #     存放已解析 ITCH 消息子目录的目录（A/、D/、R/ 等）
    #
    # 返回值
    # -------
    # dict[str, int]
    #     股票代码到 stock_locate ID 的映射
    """Load stock → stock_locate mapping from R (Stock Directory) messages.

    The R message provides the official mapping between stock symbols and
    their numeric stock_locate identifiers used in all other ITCH messages.

    Parameters
    ----------
    itch_dir : Path
        Directory containing parsed ITCH message subdirectories (A/, D/, R/, etc.)

    Returns
    -------
    dict[str, int]
        Mapping from stock symbol to stock_locate ID
    """
    r_dir = itch_dir / "R"
    if not r_dir.exists():
        return {}
    df = pl.scan_parquet(r_dir).collect()
    return dict(zip(df["stock"].to_list(), df["stock_locate"].to_list(), strict=False))


def load_itch_messages(
    itch_dir: Path,
    msg_type: str,
    symbol: str = None,
    stock_locate: int = None,
    max_messages: int = None,
) -> pl.DataFrame | None:
    # 中文说明
    # 从 Parquet 文件加载已解析的 ITCH 消息。
    #
    # 参数
    # ----------
    # itch_dir : Path
    #     存放已解析 ITCH 消息子目录的目录
    # msg_type : str
    #     ITCH 消息类型（A、D、E、X、P、R 等）
    # symbol : str, 可选
    #     按指定股票代码筛选（适用于含 'stock' 列的消息：A、F、P、R）
    # stock_locate : int, 可选
    #     按 stock_locate ID 筛选（适用于无 'stock' 列的消息：D、X、E、U）
    # max_messages : int, 可选
    #     返回的最大消息数（在筛选后应用）
    #
    # 返回值
    # -------
    # pl.DataFrame 或 None
    #     已解析且价格已换算的消息，无数据时返回 None
    #
    # 说明
    # -----
    # 不同类型的 ITCH 消息包含不同的列：
    # - A、F（新增）：含 'stock' 列
    # - D、X、E、U（修改）：标识股票的列只有 'stock_locate'，需使用 stock_locate ID 筛选
    # - P（成交）：含 'stock' 列
    # - R（股票目录）：提供 stock_locate → 股票代码的映射
    """Load parsed ITCH messages from parquet.

    Parameters
    ----------
    itch_dir : Path
        Directory containing parsed ITCH message subdirectories
    msg_type : str
        ITCH message type (A, D, E, X, P, R, etc.)
    symbol : str, optional
        Filter to specific stock symbol (for messages with 'stock' column: A, F, P, R)
    stock_locate : int, optional
        Filter by stock_locate ID (for messages without 'stock' column: D, X, E, U)
    max_messages : int, optional
        Maximum messages to return (applied AFTER filtering)

    Returns
    -------
    pl.DataFrame or None
        Parsed messages with converted price, or None if no data

    Notes
    -----
    ITCH message types have different columns:
    - A, F (Add): Have 'stock' column
    - D, X, E, U (Modify): Only have 'stock_locate' - need stock_locate ID to filter
    - P (Trade): Has 'stock' column
    - R (Stock Directory): Maps stock_locate → stock symbol
    """
    msg_dir = itch_dir / msg_type
    if not msg_dir.exists():
        return None

    # 使用惰性扫描和谓词下推以节省内存
    lf = pl.scan_parquet(msg_dir)

    # 获取表结构以查看可用列
    schema = lf.collect_schema()

    # 若存在股票代码列，则按股票代码筛选（谓词下推）
    if symbol and "stock" in schema:
        lf = lf.filter(pl.col("stock") == symbol)

    # 按 stock_locate ID 筛选（适用于无 'stock' 列的 D、X、E、U 消息）
    if stock_locate is not None and "stock_locate" in schema:
        lf = lf.filter(pl.col("stock_locate") == stock_locate)

    # 在筛选后限制行数
    if max_messages is not None:
        lf = lf.head(max_messages)

    # 应用所有筛选条件后再收集结果（谓词下推优化）
    df = lf.collect()

    # 将 price4 格式的价格换算为实际价格（除以 10000）
    price_cols = ["price", "execution_price"]
    for col in price_cols:
        if col in df.columns:
            df = df.with_columns((pl.col(col) / 10000).alias(col))

    return df


def load_messages_for_symbol(
    itch_dir: Path,
    symbol: str,
    stock_locate: int = None,
    max_messages: int = None,
    start_time: datetime = None,
    end_time: datetime = None,
) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 加载单只股票的所有类型消息。
    #
    # 此便捷函数为指定的股票代码加载 A、F、D、X、E、C、U、P 消息，
    # 若指定了时间条件，则按时间筛选。
    #
    # 参数
    # ----------
    # itch_dir : Path
    #     存放已解析 ITCH 消息子目录的目录
    # symbol : str
    #     股票代码（例如 "AAPL"）
    # stock_locate : int, 可选
    #     股票定位 ID。若为 None，则从 R 消息中查找。
    # max_messages : int, 可选
    #     每种类型的最大消息数
    # start_time : datetime, 可选
    #     保留时间戳 >= 此时间的消息
    # end_time : datetime, 可选
    #     保留时间戳 <= 此时间的消息
    #
    # 返回值
    # -------
    # dict[str, pl.DataFrame]
    #     字典，键为 'A'、'F'、'D'、'X'、'E'、'C'、'U'、'P'，
    #     值为筛选后的 DataFrame
    """Load all message types for a single symbol.

    Convenience function that loads A, F, D, X, E, C, U, P messages
    for a given symbol, applying time filtering if specified.

    Parameters
    ----------
    itch_dir : Path
        Directory containing parsed ITCH message subdirectories
    symbol : str
        Stock symbol (e.g., "AAPL")
    stock_locate : int, optional
        Stock locate ID. If None, will be looked up from R messages.
    max_messages : int, optional
        Maximum messages per type
    start_time : datetime, optional
        Filter messages >= this time
    end_time : datetime, optional
        Filter messages <= this time

    Returns
    -------
    dict[str, pl.DataFrame]
        Dictionary with keys 'A', 'F', 'D', 'X', 'E', 'C', 'U', 'P'
        containing filtered DataFrames
    """
    # 若未提供 stock_locate，则查找该值
    if stock_locate is None:
        mapping = get_stock_locate_mapping(itch_dir)
        stock_locate = mapping.get(symbol)
        if stock_locate is None:
            raise ValueError(f"Symbol {symbol} not found in stock directory")

    messages = {}

    # 含 'stock' 列的消息类型（按股票代码筛选）
    for msg_type in ["A", "F", "P"]:
        df = load_itch_messages(itch_dir, msg_type, symbol=symbol, max_messages=max_messages)
        if df is not None and len(df) > 0:
            if start_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") >= start_time)
            if end_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") <= end_time)
            messages[msg_type] = df
        else:
            messages[msg_type] = pl.DataFrame()

    # 含 'stock_locate' 列的消息类型（按 ID 筛选）
    for msg_type in ["D", "X", "E", "C", "U"]:
        df = load_itch_messages(
            itch_dir, msg_type, stock_locate=stock_locate, max_messages=max_messages
        )
        if df is not None and len(df) > 0:
            if start_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") >= start_time)
            if end_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") <= end_time)
            messages[msg_type] = df
        else:
            messages[msg_type] = pl.DataFrame()

    return messages


def _get_snapshot(book: dict, n_levels: int, timestamp) -> dict | None:
    # 中文说明
    # 从当前订单簿提取买卖两侧各自最优的 N 档。
    #
    # 参数
    # ----------
    # book : dict
    #     订单簿状态，以 'B'（买盘）和 'S'（卖盘）为键，
    #     两侧分别保存价格 -> 挂单量的映射
    # n_levels : int
    #     每侧提取的价格档数
    # timestamp : datetime
    #     此快照的时间戳
    #
    # 返回值
    # -------
    # dict 或 None
    #     包含买卖报价及挂单量的快照，若快照不完整则返回 None
    """Extract top N levels from current book state.

    Parameters
    ----------
    book : dict
        Book state with keys 'B' (bids) and 'S' (asks),
        each mapping price -> size
    n_levels : int
        Number of price levels to extract per side
    timestamp : datetime
        Timestamp for this snapshot

    Returns
    -------
    dict or None
        Snapshot with bid/ask prices and sizes, or None if incomplete
    """
    snapshot = {"timestamp": timestamp}

    # 买盘：最高价排在最前
    bids = sorted(book["B"].items(), key=lambda x: -x[0])[:n_levels]
    for i, (price, size) in enumerate(bids):
        snapshot[f"bid_price_{i}"] = price
        snapshot[f"bid_size_{i}"] = size

    # 卖盘：最低价排在最前
    asks = sorted(book["S"].items(), key=lambda x: x[0])[:n_levels]
    for i, (price, size) in enumerate(asks):
        snapshot[f"ask_price_{i}"] = price
        snapshot[f"ask_size_{i}"] = size

    # 仅当买卖两侧均有报价时才返回快照
    if bids and asks:
        snapshot["best_bid"] = bids[0][0]
        snapshot["best_ask"] = asks[0][0]
        snapshot["spread"] = asks[0][0] - bids[0][0]
        snapshot["mid_price"] = (asks[0][0] + bids[0][0]) / 2
        return snapshot
    return None


def reconstruct_lob(
    add_orders: pl.DataFrame,
    deletes: pl.DataFrame,
    cancels: pl.DataFrame,
    executions: pl.DataFrame,
    executions_c: pl.DataFrame | None = None,
    replaces: pl.DataFrame | None = None,
    n_levels: int = 10,
    snapshot_freq: str = "1s",
    snapshot_start: datetime | None = None,
    show_progress: bool = True,
) -> pl.DataFrame:
    # 中文说明
    # 通过跟踪订单状态，根据 ITCH 消息重建限价订单簿。
    #
    # 此实现沿用 C++ 参考实现（martinobdl/ITCH）和 ML4T 第 2 版的做法，
    # 准确跟踪每笔订单的剩余股数。
    #
    # 要点：处理删除消息（D）时必须使用订单当前的剩余股数，不能使用
    # 新增消息中的初始股数。订单在删除前可能已经部分成交，
    # 也可能已被部分撤销。
    #
    # 参数
    # ----------
    # add_orders : pl.DataFrame
    #     合并后的 A 和 F 消息，记录新增订单
    # deletes : pl.DataFrame
    #     D 消息（删除整笔订单）
    # cancels : pl.DataFrame
    #     X 消息（部分撤单），含 cancelled_shares 字段
    # executions : pl.DataFrame
    #     E 消息（订单成交），含 executed_shares 字段
    # executions_c : pl.DataFrame, 可选
    #     C 消息（含成交价的订单成交消息）
    # replaces : pl.DataFrame, 可选
    #     U 消息（替换订单）
    # n_levels : int
    #     买卖两侧各自跟踪的价格档数
    # snapshot_freq : str
    #     订单簿快照频率（例如 '1s'、'100ms'）
    # snapshot_start : datetime, 可选
    #     仅在此时间之后生成快照
    # show_progress : bool
    #     是否显示进度条
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     订单簿快照时间序列，包含买卖报价及挂单量
    """
    Reconstruct limit order book from ITCH messages using order state tracking.

    This implementation correctly tracks remaining shares per order, following the
    reference C++ implementation (martinobdl/ITCH) and ML4T 2nd edition pattern.

    Key insight: Delete (D) messages must use the CURRENT remaining shares, not
    the original shares from the Add message. An order may have been partially
    executed or cancelled before deletion.

    Parameters
    ----------
    add_orders : pl.DataFrame
        Combined A and F messages with add orders
    deletes : pl.DataFrame
        D messages (full order deletion)
    cancels : pl.DataFrame
        X messages (partial cancellation) - have cancelled_shares
    executions : pl.DataFrame
        E messages (order executions) - have executed_shares
    executions_c : pl.DataFrame, optional
        C messages (order executed with price)
    replaces : pl.DataFrame, optional
        U messages (order replacements)
    n_levels : int
        Number of price levels to track on each side
    snapshot_freq : str
        Frequency for LOB snapshots (e.g., '1s', '100ms')
    snapshot_start : datetime, optional
        Only generate snapshots after this time
    show_progress : bool
        Whether to show progress bar

    Returns
    -------
    pl.DataFrame
        Time series of LOB snapshots with bid/ask prices and sizes
    """
    # 跟踪订单状态，保存 order_ref -> {side, price, shares (remaining)} 的映射
    submitted_orders: dict[int, dict] = {}

    # 按价格档位汇总的订单簿
    book = {"B": Counter(), "S": Counter()}

    # 合并所有消息
    all_messages = []

    # 新增订单（A/F）
    for row in add_orders.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "A",
                "order_ref": row["order_reference_number"],
                "side": row["buy_sell_indicator"],
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 删除订单（D）
    for row in deletes.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "D",
                "order_ref": row["order_reference_number"],
            }
        )

    # 撤销订单（X）
    for row in cancels.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "X",
                "order_ref": row["order_reference_number"],
                "shares": row["cancelled_shares"],
            }
        )

    # 订单成交（E）
    for row in executions.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "E",
                "order_ref": row["order_reference_number"],
                "shares": row["executed_shares"],
            }
        )

    # 订单成交并报告成交价（C）
    if executions_c is not None and len(executions_c) > 0:
        for row in executions_c.iter_rows(named=True):
            all_messages.append(
                {
                    "timestamp": row["timestamp"],
                    "tracking_number": row.get("tracking_number", 0),
                    "type": "C",
                    "order_ref": row["order_reference_number"],
                    "shares": row["executed_shares"],
                }
            )

    # 替换订单（U）
    if replaces is not None and len(replaces) > 0:
        for row in replaces.iter_rows(named=True):
            all_messages.append(
                {
                    "timestamp": row["timestamp"],
                    "tracking_number": row.get("tracking_number", 0),
                    "type": "U",
                    "order_ref": row["new_order_reference_number"],
                    "old_order_ref": row["original_order_reference_number"],
                    "side": row.get("original_side"),
                    "price": row["price"],
                    "shares": row["shares"],
                }
            )

    # 按 (timestamp, tracking_number) 排序，保留交易所的消息顺序
    all_messages.sort(key=lambda x: (x["timestamp"], x["tracking_number"]))
    # 显示文字：待处理的消息总数：`{len(all_messages):,}`
    print(f"Total messages to process: {len(all_messages):,}")

    # 跟踪统计数据
    crossed_count = 0

    # 生成快照
    snapshots = []
    last_snapshot_time = None
    freq_map = {
        "1s": timedelta(seconds=1),
        "100ms": timedelta(milliseconds=100),
        "500ms": timedelta(milliseconds=500),
        "5s": timedelta(seconds=5),
        "10s": timedelta(seconds=10),
        "1min": timedelta(minutes=1),
    }
    snapshot_delta = freq_map.get(snapshot_freq, timedelta(seconds=1))

    iterator = tqdm(all_messages, desc="Reconstructing LOB") if show_progress else all_messages

    for msg in iterator:
        ts = msg["timestamp"]
        msg_type = msg["type"]
        order_ref = msg.get("order_ref")

        if msg_type == "A":
            side = msg["side"]
            price = msg["price"]
            shares = msg["shares"]
            submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
            book[side][price] += shares

        elif msg_type == "D":
            order = submitted_orders.pop(order_ref, None)
            if order:
                side = order["side"]
                price = order["price"]
                remaining = order["shares"]
                book[side][price] -= remaining
                if book[side][price] <= 0:
                    del book[side][price]

        elif msg_type == "X" or msg_type in ("E", "C"):
            shares = msg["shares"]
            order = submitted_orders.get(order_ref)
            if order:
                order["shares"] -= shares
                book[order["side"]][order["price"]] -= shares
                if book[order["side"]][order["price"]] <= 0:
                    del book[order["side"]][order["price"]]
                if order["shares"] <= 0:
                    submitted_orders.pop(order_ref, None)

        elif msg_type == "U":
            old_ref = msg.get("old_order_ref")
            old_order = submitted_orders.pop(old_ref, None)
            if old_order:
                book[old_order["side"]][old_order["price"]] -= old_order["shares"]
                if book[old_order["side"]][old_order["price"]] <= 0:
                    del book[old_order["side"]][old_order["price"]]

            side = msg.get("side") or (old_order["side"] if old_order else None)
            if side:
                price = msg["price"]
                shares = msg["shares"]
                submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
                book[side][price] += shares

        # 检查最优买价是否高于最优卖价
        if book["B"] and book["S"]:
            best_bid = max(book["B"].keys())
            best_ask = min(book["S"].keys())
            if best_bid > best_ask:
                crossed_count += 1

        # 按固定时间间隔记录快照
        should_snapshot = snapshot_start is None or ts >= snapshot_start
        if should_snapshot and (
            last_snapshot_time is None or (ts - last_snapshot_time) >= snapshot_delta
        ):
            snapshot = _get_snapshot(book, n_levels, ts)
            if snapshot:
                snapshots.append(snapshot)
            last_snapshot_time = ts

    # 显示文字：已生成 `{len(snapshots):,}` 个快照
    print(f"Generated {len(snapshots):,} snapshots")
    if crossed_count > 0:
        # 显示文字：警告：检测到 `{crossed_count:,}` 次最优买价高于最优卖价的情况
        print(f"WARNING: {crossed_count:,} crossed book states detected")

    if snapshots:
        return pl.DataFrame(snapshots)
    return pl.DataFrame()


# =============================================================================
# 使用 Numba 加速订单簿重建和 OFI 计算
# =============================================================================

# 供 Numba 使用的消息类型编码
MSG_ADD = 0
MSG_DELETE = 1
MSG_CANCEL = 2
MSG_EXECUTE = 3
MSG_REPLACE = 4

# 买卖方向编码
SIDE_BID = 0
SIDE_ASK = 1


@numba.jit(nopython=True)
def _numba_reconstruct_lob(
    timestamps: np.ndarray,
    tracking_numbers: np.ndarray,
    msg_types: np.ndarray,
    order_refs: np.ndarray,
    old_order_refs: np.ndarray,
    sides: np.ndarray,
    prices: np.ndarray,
    shares: np.ndarray,
    snapshot_interval_ns: int,
) -> tuple:
    # 中文说明
    # 用于重建订单簿并计算 OFI 的 Numba 核心函数。
    #
    # 返回由数组组成的元组，供后续处理时转换为 DataFrame。
    """
    Core Numba kernel for LOB reconstruction with OFI.

    Returns tuple of arrays for post-processing into DataFrame.
    """
    n_messages = len(timestamps)

    # 订单状态：order_ref -> (side, price_int, shares)
    # price_int = price * 10000 (to avoid float keys)
    order_sides = NumbaDict.empty(key_type=int64, value_type=int64)
    order_prices = NumbaDict.empty(key_type=int64, value_type=int64)
    order_shares = NumbaDict.empty(key_type=int64, value_type=int64)

    # 订单簿状态：price_int -> total_shares（买卖两侧分别维护）
    bid_book = NumbaDict.empty(key_type=int64, value_type=int64)
    ask_book = NumbaDict.empty(key_type=int64, value_type=int64)

    # 预先分配快照数组。两个上限同时成立，取其中较小者。
    # 只有距上次记录快照已过一个完整间隔时，才记录下一张快照。
    # 因此，在整个时间跨度内，每个间隔最多记录一张快照，
    # 每条消息也最多产生一张快照。Numba 的 nopython 模式不检查数组边界，
    # 因此，如果仅按消息数确定缓冲区大小，一旦缩短快照间隔，
    # 就会发生越界写入。
    if n_messages == 0:
        span_ns = int64(0)
    else:
        span_ns = timestamps[n_messages - 1] - timestamps[0]
    by_interval = span_ns // snapshot_interval_ns + 2
    max_snapshots = by_interval if by_interval < n_messages + 1 else n_messages + 1
    snap_timestamps = np.zeros(max_snapshots, dtype=np.int64)
    snap_best_bid = np.zeros(max_snapshots, dtype=np.float64)
    snap_best_ask = np.zeros(max_snapshots, dtype=np.float64)
    snap_mid_price = np.zeros(max_snapshots, dtype=np.float64)
    snap_spread = np.zeros(max_snapshots, dtype=np.float64)
    snap_bid_size_0 = np.zeros(max_snapshots, dtype=np.int64)
    snap_ask_size_0 = np.zeros(max_snapshots, dtype=np.int64)

    # 各快照间隔的 OFI 累加器
    snap_ofi = np.zeros(max_snapshots, dtype=np.float64)
    snap_bid_add = np.zeros(max_snapshots, dtype=np.int64)
    snap_bid_remove = np.zeros(max_snapshots, dtype=np.int64)
    snap_ask_add = np.zeros(max_snapshots, dtype=np.int64)
    snap_ask_remove = np.zeros(max_snapshots, dtype=np.int64)

    # 当前间隔的 OFI 累加器
    curr_bid_add = int64(0)
    curr_bid_remove = int64(0)
    curr_ask_add = int64(0)
    curr_ask_remove = int64(0)

    # 跟踪快照和订单簿状态
    n_snapshots = 0
    last_snapshot_ts = int64(-1)
    crossed_count = 0

    for i in range(n_messages):
        ts = timestamps[i]
        msg_type = msg_types[i]
        order_ref = order_refs[i]
        price = prices[i]
        share_count = shares[i]
        side = sides[i]

        price_int = int64(price * 10000 + 0.5)  # 四舍五入以避免浮点精度问题

        if msg_type == MSG_ADD:
            # 将订单加入订单簿
            order_sides[order_ref] = side
            order_prices[order_ref] = price_int
            order_shares[order_ref] = share_count

            if side == SIDE_BID:
                if price_int in bid_book:
                    bid_book[price_int] += share_count
                else:
                    bid_book[price_int] = share_count
                curr_bid_add += share_count
            else:
                if price_int in ask_book:
                    ask_book[price_int] += share_count
                else:
                    ask_book[price_int] = share_count
                curr_ask_add += share_count

        elif msg_type == MSG_DELETE:
            # 删除整笔订单，扣除其剩余股数
            if order_ref in order_sides:
                o_side = order_sides[order_ref]
                o_price = order_prices[order_ref]
                o_shares = order_shares[order_ref]

                if o_side == SIDE_BID:
                    if o_price in bid_book:
                        bid_book[o_price] -= o_shares
                        if bid_book[o_price] <= 0:
                            del bid_book[o_price]
                    curr_bid_remove += o_shares
                else:
                    if o_price in ask_book:
                        ask_book[o_price] -= o_shares
                        if ask_book[o_price] <= 0:
                            del ask_book[o_price]
                    curr_ask_remove += o_shares

                del order_sides[order_ref]
                del order_prices[order_ref]
                del order_shares[order_ref]

        elif msg_type in (MSG_CANCEL, MSG_EXECUTE):
            # 部分撤单或订单成交
            if order_ref in order_sides:
                o_side = order_sides[order_ref]
                o_price = order_prices[order_ref]

                order_shares[order_ref] -= share_count

                if o_side == SIDE_BID:
                    if o_price in bid_book:
                        bid_book[o_price] -= share_count
                        if bid_book[o_price] <= 0:
                            del bid_book[o_price]
                    curr_bid_remove += share_count
                else:
                    if o_price in ask_book:
                        ask_book[o_price] -= share_count
                        if ask_book[o_price] <= 0:
                            del ask_book[o_price]
                    curr_ask_remove += share_count

                if order_shares[order_ref] <= 0:
                    del order_sides[order_ref]
                    del order_prices[order_ref]
                    del order_shares[order_ref]

        elif msg_type == MSG_REPLACE:
            # 替换订单：删除旧订单，加入新订单
            old_ref = old_order_refs[i]
            if old_ref in order_sides:
                o_side = order_sides[old_ref]
                o_price = order_prices[old_ref]
                o_shares = order_shares[old_ref]

                if o_side == SIDE_BID:
                    if o_price in bid_book:
                        bid_book[o_price] -= o_shares
                        if bid_book[o_price] <= 0:
                            del bid_book[o_price]
                    curr_bid_remove += o_shares
                else:
                    if o_price in ask_book:
                        ask_book[o_price] -= o_shares
                        if ask_book[o_price] <= 0:
                            del ask_book[o_price]
                    curr_ask_remove += o_shares

                # 新订单沿用旧订单的买卖方向
                order_sides[order_ref] = o_side
                order_prices[order_ref] = price_int
                order_shares[order_ref] = share_count

                if o_side == SIDE_BID:
                    if price_int in bid_book:
                        bid_book[price_int] += share_count
                    else:
                        bid_book[price_int] = share_count
                    curr_bid_add += share_count
                else:
                    if price_int in ask_book:
                        ask_book[price_int] += share_count
                    else:
                        ask_book[price_int] = share_count
                    curr_ask_add += share_count

                del order_sides[old_ref]
                del order_prices[old_ref]
                del order_shares[old_ref]

        # 检查最优买价是否高于最优卖价
        if len(bid_book) > 0 and len(ask_book) > 0:
            best_bid_int = int64(0)
            for p in bid_book:
                if p > best_bid_int:
                    best_bid_int = p
            best_ask_int = int64(9999999999)
            for p in ask_book:
                if p < best_ask_int:
                    best_ask_int = p
            if best_bid_int > best_ask_int:
                crossed_count += 1

        # 按固定时间间隔记录快照
        if last_snapshot_ts < 0 or (ts - last_snapshot_ts) >= snapshot_interval_ns:
            if len(bid_book) > 0 and len(ask_book) > 0:
                # 查找最优买价和最优卖价
                best_bid_int = int64(0)
                best_bid_size = int64(0)
                for p in bid_book:
                    if p > best_bid_int:
                        best_bid_int = p
                        best_bid_size = bid_book[p]

                best_ask_int = int64(9999999999)
                best_ask_size = int64(0)
                for p in ask_book:
                    if p < best_ask_int:
                        best_ask_int = p
                        best_ask_size = ask_book[p]

                # 将价格转回浮点数
                best_bid = best_bid_int / 10000.0
                best_ask = best_ask_int / 10000.0

                # 计算当前间隔的 OFI
                ofi = float64(curr_bid_add - curr_bid_remove) - float64(
                    curr_ask_add - curr_ask_remove
                )

                # 记录快照。可以证明，按上述上限分配的空间足够使用。
                # 这里保留边界检查，以便将来更改快照触发条件时，
                # 若达到上限就截断结果，避免破坏堆内存。
                if n_snapshots >= max_snapshots:
                    break
                snap_timestamps[n_snapshots] = ts
                snap_best_bid[n_snapshots] = best_bid
                snap_best_ask[n_snapshots] = best_ask
                snap_mid_price[n_snapshots] = (best_bid + best_ask) / 2.0
                snap_spread[n_snapshots] = best_ask - best_bid
                snap_bid_size_0[n_snapshots] = best_bid_size
                snap_ask_size_0[n_snapshots] = best_ask_size
                snap_ofi[n_snapshots] = ofi
                snap_bid_add[n_snapshots] = curr_bid_add
                snap_bid_remove[n_snapshots] = curr_bid_remove
                snap_ask_add[n_snapshots] = curr_ask_add
                snap_ask_remove[n_snapshots] = curr_ask_remove

                n_snapshots += 1
                last_snapshot_ts = ts

                # 重置 OFI 累加器，以便统计下一个间隔
                curr_bid_add = int64(0)
                curr_bid_remove = int64(0)
                curr_ask_add = int64(0)
                curr_ask_remove = int64(0)

    return (
        snap_timestamps[:n_snapshots],
        snap_best_bid[:n_snapshots],
        snap_best_ask[:n_snapshots],
        snap_mid_price[:n_snapshots],
        snap_spread[:n_snapshots],
        snap_bid_size_0[:n_snapshots],
        snap_ask_size_0[:n_snapshots],
        snap_ofi[:n_snapshots],
        snap_bid_add[:n_snapshots],
        snap_bid_remove[:n_snapshots],
        snap_ask_add[:n_snapshots],
        snap_ask_remove[:n_snapshots],
        crossed_count,
    )


def reconstruct_lob_with_ofi(
    add_orders: pl.DataFrame,
    deletes: pl.DataFrame,
    cancels: pl.DataFrame,
    executions: pl.DataFrame,
    executions_c: pl.DataFrame | None = None,
    replaces: pl.DataFrame | None = None,
    snapshot_freq: str = "1s",
    show_progress: bool = True,
) -> pl.DataFrame:
    # 中文说明
    # 在编译后的循环中重建订单簿并计算 OFI。
    #
    # 输出买卖一档快照，包含最优买价、最优卖价及这两个价位各自的
    # 挂单股数。内部订单簿保留所有价位，输出时只写入买卖一档。
    # 在重建订单簿的同一次遍历中计算订单流不平衡（OFI）。
    #
    # OFI = (买盘新增量 - 买盘移除量) - (卖盘新增量 - 卖盘移除量)
    #
    # 该指标反映订单流的净压力：OFI 为正表示买入压力
    # （买盘新增量较多或卖盘移除量较多），为负则表示
    # 卖出压力。
    #
    # 参数
    # ----------
    # add_orders : pl.DataFrame
    #     合并后的 A 和 F 消息，记录新增订单
    # deletes : pl.DataFrame
    #     D 消息（删除整笔订单）
    # cancels : pl.DataFrame
    #     X 消息（部分撤单）
    # executions : pl.DataFrame
    #     E 消息（订单成交）
    # executions_c : pl.DataFrame, 可选
    #     C 消息（含成交价的订单成交消息）
    # replaces : pl.DataFrame, 可选
    #     U 消息（替换订单）
    # snapshot_freq : str
    #     订单簿快照频率（例如 '1s'、'100ms'、'1min'）
    # show_progress : bool
    #     是否显示进度（仅在预处理阶段显示，Numba 执行很快）
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     订单簿快照时间序列，包含以下列：
    #     - timestamp：快照时间
    #     - best_bid, best_ask, mid_price, spread：报价数据
    #     - bid_size_0, ask_size_0：买卖一档深度
    #     - ofi：该间隔内的订单流不平衡
    #     - bid_add, bid_remove, ask_add, ask_remove：OFI 的各个分量
    """
    LOB reconstruction with OFI computation, in a compiled loop.

    Emits top-of-book snapshots: the best bid and ask and the shares resting at
    each. The internal book holds every price level; only the touch is written out.
    Computes Order Flow Imbalance (OFI) during the reconstruction pass.

    OFI = (Bid Adds - Bid Removes) - (Ask Adds - Ask Removes)

    This captures the net order flow pressure: positive OFI indicates
    buying pressure (more bids added/asks removed), negative indicates
    selling pressure.

    Parameters
    ----------
    add_orders : pl.DataFrame
        Combined A and F messages with add orders
    deletes : pl.DataFrame
        D messages (full order deletion)
    cancels : pl.DataFrame
        X messages (partial cancellation)
    executions : pl.DataFrame
        E messages (order executions)
    executions_c : pl.DataFrame, optional
        C messages (order executed with price)
    replaces : pl.DataFrame, optional
        U messages (order replacements)
    snapshot_freq : str
        Frequency for LOB snapshots (e.g., '1s', '100ms', '1min')
    show_progress : bool
        Whether to show progress (pre-processing only, Numba is fast)

    Returns
    -------
    pl.DataFrame
        Time series of LOB snapshots with columns:
        - timestamp: Snapshot time
        - best_bid, best_ask, mid_price, spread: Quote data
        - bid_size_0, ask_size_0: Top-of-book depth
        - ofi: Order Flow Imbalance for the interval
        - bid_add, bid_remove, ask_add, ask_remove: OFI components
    """
    # 将快照频率换算为以纳秒计的时间间隔
    freq_ns_map = {
        "100ms": 100_000_000,
        "500ms": 500_000_000,
        "1s": 1_000_000_000,
        "5s": 5_000_000_000,
        "10s": 10_000_000_000,
        "1min": 60_000_000_000,
    }
    if snapshot_freq not in freq_ns_map:
        raise ValueError(
            f"snapshot_freq={snapshot_freq!r} is not one of {sorted(freq_ns_map)}. "
            "Silently falling back to one second would mislabel every axis that "
            "interpolates the value."
        )
    snapshot_interval_ns = freq_ns_map[snapshot_freq]

    # 构建消息数组
    if show_progress:
        # 显示文字：正在为 Numba 内核准备消息...
        print("Preparing messages for Numba kernel...")

    # 统计消息总数，以便预先分配空间
    n_add = len(add_orders)
    n_del = len(deletes) if deletes is not None else 0
    n_cancel = len(cancels) if cancels is not None else 0
    n_exec = len(executions) if executions is not None else 0
    n_exec_c = len(executions_c) if executions_c is not None and len(executions_c) > 0 else 0
    n_replace = len(replaces) if replaces is not None and len(replaces) > 0 else 0
    n_total = n_add + n_del + n_cancel + n_exec + n_exec_c + n_replace

    # 预先分配数组
    timestamps = np.zeros(n_total, dtype=np.int64)
    tracking_numbers = np.zeros(n_total, dtype=np.int64)
    msg_types = np.zeros(n_total, dtype=np.int64)
    order_refs = np.zeros(n_total, dtype=np.int64)
    old_order_refs = np.zeros(n_total, dtype=np.int64)
    sides = np.zeros(n_total, dtype=np.int64)
    prices = np.zeros(n_total, dtype=np.float64)
    shares_arr = np.zeros(n_total, dtype=np.int64)

    idx = 0

    # 新增订单（A/F）
    if n_add > 0:
        ts_col = add_orders["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_add] = ts_col
        tracking_numbers[idx : idx + n_add] = (
            add_orders["tracking_number"].to_numpy()
            if "tracking_number" in add_orders.columns
            else np.zeros(n_add, dtype=np.int64)
        )
        msg_types[idx : idx + n_add] = MSG_ADD
        order_refs[idx : idx + n_add] = add_orders["order_reference_number"].to_numpy()
        # 转换买卖方向编码：'B' -> 0，'S' -> 1
        side_strs = add_orders["buy_sell_indicator"].to_list()
        sides[idx : idx + n_add] = np.array([SIDE_BID if s == "B" else SIDE_ASK for s in side_strs])
        prices[idx : idx + n_add] = add_orders["price"].to_numpy()
        shares_arr[idx : idx + n_add] = add_orders["shares"].to_numpy()
        idx += n_add

    # 删除订单（D）
    if n_del > 0:
        ts_col = deletes["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_del] = ts_col
        tracking_numbers[idx : idx + n_del] = (
            deletes["tracking_number"].to_numpy()
            if "tracking_number" in deletes.columns
            else np.zeros(n_del, dtype=np.int64)
        )
        msg_types[idx : idx + n_del] = MSG_DELETE
        order_refs[idx : idx + n_del] = deletes["order_reference_number"].to_numpy()
        idx += n_del

    # 撤销订单（X）
    if n_cancel > 0:
        ts_col = cancels["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_cancel] = ts_col
        tracking_numbers[idx : idx + n_cancel] = (
            cancels["tracking_number"].to_numpy()
            if "tracking_number" in cancels.columns
            else np.zeros(n_cancel, dtype=np.int64)
        )
        msg_types[idx : idx + n_cancel] = MSG_CANCEL
        order_refs[idx : idx + n_cancel] = cancels["order_reference_number"].to_numpy()
        shares_arr[idx : idx + n_cancel] = cancels["cancelled_shares"].to_numpy()
        idx += n_cancel

    # 订单成交（E）
    if n_exec > 0:
        ts_col = executions["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_exec] = ts_col
        tracking_numbers[idx : idx + n_exec] = (
            executions["tracking_number"].to_numpy()
            if "tracking_number" in executions.columns
            else np.zeros(n_exec, dtype=np.int64)
        )
        msg_types[idx : idx + n_exec] = MSG_EXECUTE
        order_refs[idx : idx + n_exec] = executions["order_reference_number"].to_numpy()
        shares_arr[idx : idx + n_exec] = executions["executed_shares"].to_numpy()
        idx += n_exec

    # 订单成交并报告成交价（C）
    if n_exec_c > 0:
        ts_col = executions_c["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_exec_c] = ts_col
        tracking_numbers[idx : idx + n_exec_c] = (
            executions_c["tracking_number"].to_numpy()
            if "tracking_number" in executions_c.columns
            else np.zeros(n_exec_c, dtype=np.int64)
        )
        msg_types[idx : idx + n_exec_c] = MSG_EXECUTE
        order_refs[idx : idx + n_exec_c] = executions_c["order_reference_number"].to_numpy()
        shares_arr[idx : idx + n_exec_c] = executions_c["executed_shares"].to_numpy()
        idx += n_exec_c

    # 替换订单（U）
    if n_replace > 0:
        ts_col = replaces["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_replace] = ts_col
        tracking_numbers[idx : idx + n_replace] = (
            replaces["tracking_number"].to_numpy()
            if "tracking_number" in replaces.columns
            else np.zeros(n_replace, dtype=np.int64)
        )
        msg_types[idx : idx + n_replace] = MSG_REPLACE
        order_refs[idx : idx + n_replace] = replaces["new_order_reference_number"].to_numpy()
        old_order_refs[idx : idx + n_replace] = replaces[
            "original_order_reference_number"
        ].to_numpy()
        prices[idx : idx + n_replace] = replaces["price"].to_numpy()
        shares_arr[idx : idx + n_replace] = replaces["shares"].to_numpy()
        idx += n_replace

    # 按 (timestamp, tracking_number) 排序
    sort_idx = np.lexsort((tracking_numbers, timestamps))
    timestamps = timestamps[sort_idx]
    tracking_numbers = tracking_numbers[sort_idx]
    msg_types = msg_types[sort_idx]
    order_refs = order_refs[sort_idx]
    old_order_refs = old_order_refs[sort_idx]
    sides = sides[sort_idx]
    prices = prices[sort_idx]
    shares_arr = shares_arr[sort_idx]

    if show_progress:
        # 显示文字：正在使用 Numba 处理 `{n_total:,}` 条消息...
        print(f"Processing {n_total:,} messages with Numba...")

    # 运行 Numba 内核
    result = _numba_reconstruct_lob(
        timestamps,
        tracking_numbers,
        msg_types,
        order_refs,
        old_order_refs,
        sides,
        prices,
        shares_arr,
        snapshot_interval_ns,
    )

    (
        snap_ts,
        snap_best_bid,
        snap_best_ask,
        snap_mid,
        snap_spread,
        snap_bid_size,
        snap_ask_size,
        snap_ofi,
        snap_bid_add,
        snap_bid_remove,
        snap_ask_add,
        snap_ask_remove,
        crossed_count,
    ) = result

    if show_progress:
        # 显示文字：已生成 `{len(snap_ts):,}` 个快照
        print(f"Generated {len(snap_ts):,} snapshots")
        if crossed_count > 0:
            print(f"WARNING: {crossed_count:,} crossed book states detected")

    if len(snap_ts) == 0:
        return pl.DataFrame()

    # 将时间戳转回 datetime 类型
    timestamps_dt = snap_ts.astype("datetime64[ns]")

    # 构建 DataFrame
    df = pl.DataFrame(
        {
            "timestamp": timestamps_dt,
            "best_bid": snap_best_bid,
            "best_ask": snap_best_ask,
            "mid_price": snap_mid,
            "spread": snap_spread,
            "bid_size_0": snap_bid_size,
            "ask_size_0": snap_ask_size,
            "ofi": snap_ofi,
            "bid_add": snap_bid_add,
            "bid_remove": snap_bid_remove,
            "ask_add": snap_ask_add,
            "ask_remove": snap_ask_remove,
        }
    )

    return df


def classify_trades_lee_ready(
    itch_dir: Path,
    symbol: str,
    start_time: datetime = None,
    end_time: datetime = None,
    show_progress: bool = True,
) -> pl.DataFrame:
    # 中文说明
    # 在正确重建订单簿的基础上，使用 Lee-Ready 算法判定成交方向。
    #
    # Lee-Ready（1991）通过比较成交价与买卖报价中点来判定成交方向：
    # 1. 报价检验：成交价 > 报价中点 → 主动买入，成交价 < 报价中点 → 主动卖出
    # 2. 价格变动检验（备用）：成交价上涨 → 主动买入，成交价下跌 → 主动卖出
    #
    # 本函数在处理成交记录时维护订单簿状态，采用与
    # reconstruct_lob() 相同的重建逻辑，确保正确重建订单簿。
    #
    # 参数
    # ----------
    # itch_dir : Path
    #     存放已解析 ITCH 消息子目录的目录
    # symbol : str
    #     股票代码（例如 "AAPL"）
    # start_time : datetime, 可选
    #     保留成交时间 >= 此时间的记录
    # end_time : datetime, 可选
    #     保留成交时间 <= 此时间的记录
    # show_progress : bool
    #     是否显示进度条
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     成交记录，包含 timestamp、price、shares、side 列
    #     其中 side 为 1（主动买入）、-1（主动卖出）或 0（成交价位于报价中点/方向未知）
    """
    Classify trade direction using Lee-Ready algorithm with proper LOB reconstruction.

    Lee-Ready (1991) classifies trades by comparing trade price to quote midpoint:
    1. Quote test: price > midpoint → buy, price < midpoint → sell
    2. Tick test (fallback): uptick → buy, downtick → sell

    This function maintains LOB state while processing trades, using the same
    correct reconstruction logic as reconstruct_lob().

    Parameters
    ----------
    itch_dir : Path
        Directory containing parsed ITCH message subdirectories
    symbol : str
        Stock symbol (e.g., "AAPL")
    start_time : datetime, optional
        Filter to trades >= this time
    end_time : datetime, optional
        Filter to trades <= this time
    show_progress : bool
        Whether to show progress bar

    Returns
    -------
    pl.DataFrame
        Trades with columns: timestamp, price, shares, side
        where side is 1 (buy), -1 (sell), or 0 (at midpoint/unknown)
    """
    # 加载该股票代码对应的所有消息
    messages = load_messages_for_symbol(itch_dir, symbol, start_time=start_time, end_time=end_time)

    # 合并 A 和 F 两类新增订单消息（F 消息多出的 'attribution' 列在此处用不到）
    add_a = messages.get("A", pl.DataFrame())
    add_f = messages.get("F", pl.DataFrame())
    if len(add_f) > 0 and "attribution" in add_f.columns:
        add_f = add_f.drop("attribution")
    if len(add_a) > 0 and len(add_f) > 0:
        add_orders = pl.concat([add_a, add_f])
    elif len(add_a) > 0:
        add_orders = add_a
    elif len(add_f) > 0:
        add_orders = add_f
    else:
        # 显示文字：未找到新增订单
        print("No add orders found")
        return pl.DataFrame()

    trades = messages.get("P", pl.DataFrame())
    if len(trades) == 0:
        # 显示文字：未找到成交记录
        print("No trades found")
        return pl.DataFrame()

    # 将订单簿消息与成交消息合并为统一的消息流
    all_messages = []

    # 新增订单
    for row in add_orders.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "A",
                "order_ref": row["order_reference_number"],
                "side": row["buy_sell_indicator"],
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 删除订单
    for row in messages.get("D", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "D",
                "order_ref": row["order_reference_number"],
            }
        )

    # 撤销订单
    for row in messages.get("X", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "X",
                "order_ref": row["order_reference_number"],
                "shares": row["cancelled_shares"],
            }
        )

    # 订单成交
    for row in messages.get("E", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "E",
                "order_ref": row["order_reference_number"],
                "shares": row["executed_shares"],
            }
        )

    # 订单成交并报告成交价
    for row in messages.get("C", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "C",
                "order_ref": row["order_reference_number"],
                "shares": row["executed_shares"],
            }
        )

    # 替换订单
    for row in messages.get("U", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "U",
                "order_ref": row["new_order_reference_number"],
                "old_order_ref": row["original_order_reference_number"],
                "side": row.get("original_side"),
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 成交记录（P 消息）
    for row in trades.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "P",
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 按 (timestamp, tracking_number) 排序，保留交易所的消息顺序
    all_messages.sort(key=lambda x: (x["timestamp"], x["tracking_number"]))
    # 显示文字：正在处理 `{len(all_messages):,}` 条消息，以便使用 Lee-Ready 算法判定成交方向...
    print(f"Processing {len(all_messages):,} messages for Lee-Ready classification...")

    # 处理消息并判定成交方向
    submitted_orders: dict[int, dict] = {}
    book = {"B": Counter(), "S": Counter()}
    classified_trades = []
    last_price = None
    last_tick_dir = 0

    iterator = tqdm(all_messages, desc="Lee-Ready") if show_progress else all_messages

    for msg in iterator:
        msg_type = msg["type"]

        if msg_type == "A":
            order_ref = msg["order_ref"]
            side = msg["side"]
            price = msg["price"]
            shares = msg["shares"]
            submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
            book[side][price] += shares

        elif msg_type == "D":
            order_ref = msg["order_ref"]
            order = submitted_orders.pop(order_ref, None)
            if order:
                book[order["side"]][order["price"]] -= order["shares"]
                if book[order["side"]][order["price"]] <= 0:
                    del book[order["side"]][order["price"]]

        elif msg_type == "X" or msg_type in ("E", "C"):
            order_ref = msg["order_ref"]
            shares = msg["shares"]
            order = submitted_orders.get(order_ref)
            if order:
                order["shares"] -= shares
                book[order["side"]][order["price"]] -= shares
                if book[order["side"]][order["price"]] <= 0:
                    del book[order["side"]][order["price"]]
                if order["shares"] <= 0:
                    submitted_orders.pop(order_ref, None)

        elif msg_type == "U":
            old_ref = msg.get("old_order_ref")
            order_ref = msg["order_ref"]
            old_order = submitted_orders.pop(old_ref, None)
            if old_order:
                book[old_order["side"]][old_order["price"]] -= old_order["shares"]
                if book[old_order["side"]][old_order["price"]] <= 0:
                    del book[old_order["side"]][old_order["price"]]

            side = msg.get("side") or (old_order["side"] if old_order else None)
            if side:
                price = msg["price"]
                shares = msg["shares"]
                submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
                book[side][price] += shares

        elif msg_type == "P":
            # 使用 Lee-Ready 算法判定这笔成交的方向
            trade_price = msg["price"]
            trade_shares = msg["shares"]
            trade_ts = msg["timestamp"]

            # 获取当前买卖报价的中点
            if book["B"] and book["S"]:
                best_bid = max(book["B"].keys())
                best_ask = min(book["S"].keys())
                midpoint = (best_bid + best_ask) / 2

                # 报价检验
                if trade_price > midpoint:
                    side = 1  # 主动买入
                elif trade_price < midpoint:
                    side = -1  # 主动卖出
                else:
                    # 成交价位于报价中点时，使用价格变动检验
                    if last_price is not None:
                        if trade_price > last_price:
                            last_tick_dir = 1
                        elif trade_price < last_price:
                            last_tick_dir = -1
                    side = last_tick_dir
            else:
                # 无可用订单簿报价时，仅使用价格变动检验
                if last_price is not None:
                    if trade_price > last_price:
                        side = 1
                    elif trade_price < last_price:
                        side = -1
                    else:
                        side = last_tick_dir
                else:
                    side = 0

            classified_trades.append(
                {
                    "timestamp": trade_ts,
                    "price": trade_price,
                    "shares": trade_shares,
                    "side": side,
                }
            )
            last_price = trade_price

    # 显示文字：已对 `{len(classified_trades):,}` 笔成交进行分类
    print(f"Classified {len(classified_trades):,} trades")

    if classified_trades:
        result = pl.DataFrame(classified_trades)
        # 报告各成交方向的分类统计
        buy_count = (result["side"] == 1).sum()
        sell_count = (result["side"] == -1).sum()
        unknown_count = (result["side"] == 0).sum()
        print(f"  Buys: {buy_count:,} ({100 * buy_count / len(result):.1f}%)")
        print(f"  Sells: {sell_count:,} ({100 * sell_count / len(result):.1f}%)")
        if unknown_count > 0:
            print(f"  Unknown: {unknown_count:,} ({100 * unknown_count / len(result):.1f}%)")
        return result

    return pl.DataFrame()
