# %% [markdown]
# <a id="databento-mbo-limit-order-book-reconstruction"></a>
#
# # DataBento MBO：重建限价订单簿
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 根据 DataBento 的逐笔委托（MBO）消息，为一个交易日的一只证券重建纳斯达克限价订单簿，计算价差和深度特征，并将每个快照写入 Parquet，供柱线采样和成交方向分类笔记本复用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 按照 DataBento MBO `A`/`C`/`M`/`F`/`T`/`R` 消息各自的含义处理消息（`F` 更新簿面，`T` 只记入成交流水）。
# - 搭建模块化的 `OrderState -> PriceLevel -> BookSide -> LOB` 重建引擎，处理场所特例，如 UNDEF_PRICE、未知订单 ID 和只提供最优档的行情。
# - 从快照计算并验证最优买卖价、报价中点、绝对价差和以基点计的价差，以及多档深度等微观结构特征。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.3《从原始消息到限价订单簿》。图 3.2 展示纳斯达克可见报价的价差分布，数据即来自本笔记本。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - DataBento XNAS-ITCH 的 MBO Parquet 文件，路径为 `data/equities/market/microstructure/market_by_order/{SYMBOL}/`。
#
# <a id="why-an-execution-arrives-twice"></a>
#
# ## 为什么一次成交会收到两条消息
#
# DataBento MBO 为**每次执行生成两条消息**：
#
# | 消息 | 更新订单簿？ | 用途 |
# |---------|--------------|---------|
# | **F（Fill，委托获成交）** | 是 | 减少簿上委托的剩余数量 |
# | **T（Trade，成交记录）** | 否 | 记入成交流水，为柱线提供主动成交方向 |
#
# 用 F 更新簿面，用 T 构建柱线（见 `17_databento_bar_sampling`）。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# DataBento MBO：从逐笔委托消息构建模块化限价订单簿重建引擎。
"""DataBento MBO: Limit Order Book Reconstruction — modular LOB engine from MBO messages."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# 导入 MBO 数据加载器。
from data import load_mbo_data

# ML4T 导入：解析文件路径。
from utils.paths import display_path, get_output_dir
from utils.style import show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明的参数
#
# `SYMBOL` 指定要重建订单簿的那只证券。MBO 数据按证券划分，一个订单簿描述一个交易品种，这个参数选择研究对象，并非指定样本量。
#
# `SNAPSHOT_FREQ_MS` 设置记录簿面快照的频率。消息持续更新；每五秒保存一次，既能反映流动性的变化，也能把一段消息归纳成读者可以检查的一帧。
#
# `N_LEVELS` 指定每侧记录多少个价位。一档只给出最优报价，五档则能看到更深的挂单，使深度不局限于最高买价和最低卖价上的数量。下面的深度图正是要观察这一点。

# %% tags=["parameters"]
SYMBOL = "NVDA"
SNAPSHOT_FREQ_MS = 5000
N_LEVELS = 5

# %%
OUTPUT_DIR = get_output_dir(3, "databento")

# 加载器负责解析磁盘布局；该布局曾变更过一次。
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DATA_DIR = data_files[0].parent if data_files else None

# 价格缩放：DataBento 原始格式以纳美元表示（比例 1e9）；我们的 Parquet 文件可能已换算成美元。下方自动检测：价格大于 1e6 时多半是纳美元，否则视作美元。
PRICE_SCALE_NANODOLLARS = 1e9
PRICE_SCALE_DOLLARS = 1.0

# DataBento 记录标志（位掩码）。参见 https://databento.com/docs/standards-and-conventions/common-fields-enums-types
F_LAST = 128  # 本事件的最后一条消息。
F_TOB = 32  # 仅有最优档（IEXG、NYSE National）。
F_SNAPSHOT = 8  # 快照消息。
F_MAYBE_BAD = 2  # 可能有误。

# UNDEF_PRICE 常量（int64 最大值减 1）。
UNDEF_PRICE = 9223372036854775807

# %% [markdown]
# <a id="1-load-mbo-data"></a>
#
# ## 1. 载入 MBO 数据
#
# 读取 DataBento MBO 数据，筛选常规交易时段（RTH）。按 UTC 钟点筛选只是近似做法；生产系统应使用能处理夏令时的市场日历。

# %% [markdown]
# <a id="select-columns-and-cast-timestamps"></a>
#
# ### 选择列、转换时间戳
#
# 仅保留重建订单簿所需的列，并确保时间戳采用纳秒精度。


# %%
MBO_COLUMNS = [
    "ts_event",
    "ts_recv",
    "action",
    "side",
    "price",
    "size",
    "order_id",
    "flags",
    "publisher_id",
]


def _select_and_cast_columns(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 选择 MBO 列，将时间戳转换为纳秒精度的日期时间。
    """Select MBO columns and cast timestamps to nanosecond datetime."""
    cols = [c for c in MBO_COLUMNS if c in df.columns]
    df = df.select(cols)
    if "ts_event" in df.columns:
        df = df.with_columns(pl.col("ts_event").cast(pl.Datetime("ns")))
    if "ts_recv" in df.columns:
        df = df.with_columns(pl.col("ts_recv").cast(pl.Datetime("ns")))
    return df


# %% [markdown]
# <a id="load-filter-and-sort"></a>
#
# ### 载入、筛选与排序
#
# 读取 Parquet，选择所需列，按时间排序，筛选常规交易时段。


# %%
def load_and_filter_mbo(file_path: Path, max_rows: int | None = None) -> pl.DataFrame:
    # 中文说明
    # 载入并预处理 DataBento MBO 数据。
    #
    # 本函数与上方导入的列举文件函数 ``load_mbo_data`` 使用不同名称：它读取单个 Parquet 文件，选取 MBO 列，按时间排序并筛选常规交易时段。
    #
    # 参数：
    #     file_path：Parquet 文件路径
    #     max_rows：最多返回多少行，供测试使用
    #
    # 返回：
    #     筛选至常规交易时段并按时间戳排序的 MBO 消息数据表。
    """Load and preprocess DataBento MBO data.

    Named distinctly from the imported ``load_mbo_data`` file-lister above: this
    reads one parquet, selects the MBO columns, sorts chronologically, and
    filters to Regular Trading Hours.

    Args:
        file_path: Path to parquet file
        max_rows: Maximum rows to return (for testing)

    Returns:
        DataFrame with MBO messages, filtered to RTH and sorted by timestamp
    """
    df = _select_and_cast_columns(pl.read_parquet(file_path))

    # 先按事件时间戳、再按 order_id 排序，以确保次序可重复。
    sort_cols = ["ts_event"] if "ts_event" in df.columns else ["ts_recv"]
    if "order_id" in df.columns:
        sort_cols.append("order_id")
    df = df.sort(sort_cols)

    # 筛选常规交易时段（原例近似采用 UTC 13:30–21:00，对应美东时间 9:30–16:00，未处理夏令时）。生产环境应使用合适的市场日历处理夏令时和节假日。
    ts_col = "ts_event" if "ts_event" in df.columns else "ts_recv"
    df = df.filter(
        (
            (pl.col(ts_col).dt.hour() > 13)
            | ((pl.col(ts_col).dt.hour() == 13) & (pl.col(ts_col).dt.minute() >= 30))
        )
        & (pl.col(ts_col).dt.hour() < 21)
    )

    if max_rows is not None:
        df = df.head(max_rows)

    return df


# %%
# 载入数据。
mbo = None
preprocessed_path = OUTPUT_DIR / f"{SYMBOL}_mbo_rth.parquet"

if preprocessed_path.exists():
    # 显示文字：正从 `{preprocessed_path}` 载入……
    print(f"Loading from {preprocessed_path}...")
    mbo = pl.read_parquet(preprocessed_path)
    print(f"Messages: {len(mbo):,}")
else:
    data_files = sorted(SYMBOL_DATA_DIR.glob("*.parquet")) if SYMBOL_DATA_DIR.exists() else []
    if data_files:
        # 显示文字：正从 `{data_files[0].name}` 载入……
        print(f"Loading from {data_files[0].name}...")
        mbo = load_and_filter_mbo(data_files[0])
        print(f"Messages: {len(mbo):,}")
    else:
        # 显示文字：找不到 DataBento 数据。本笔记本需要 DataBento MBO 数据。
        print("No DataBento data found. This notebook requires DataBento MBO data.")
        # 显示文字：预期位置：`{SYMBOL_DATA_DIR}`
        print(f"Expected location: {SYMBOL_DATA_DIR}")

# %%
# 初步查看数据。
if mbo is not None and len(mbo) > 0:
    # 消息类型分布。
    action_counts = mbo.group_by("action").len().sort("len", descending=True)
    total = len(mbo)

    # 显示文字：=== 消息类型分布 ===
    print("\n=== Message Type Distribution ===")
    for row in action_counts.iter_rows():
        action, count = row
        pct = count / total * 100
        label = {
            "A": "Add",
            "C": "Cancel",
            "M": "Modify",
            "F": "Fill",
            "T": "Trade",
            "R": "Reset",
        }.get(action, action)
        print(f"  {action} ({label:7s}): {count:>10,} ({pct:5.1f}%)")

    # 成交方向归属，构建柱线时需要该字段。
    trades = mbo.filter(pl.col("action") == "T")
    if len(trades) > 0:
        side_counts = trades.group_by("side").len().sort("side")
        total_trades = len(trades)

        # 显示文字：=== 成交方向归属 ===
        print("\n=== Trade Side Attribution ===")
        for row in side_counts.iter_rows():
            side, count = row
            pct = count / total_trades * 100
            label = {"B": "Buy", "A": "Sell", "N": "Unknown"}.get(side, side)
            print(f"  {side}: {count:>10,} ({pct:5.1f}%) - {label}")

        usable = trades.filter(pl.col("side") != "N").height
        # 显示文字：可用于构建不平衡柱线：`{usable:,}`（`{usable / total_trades * 100:.1f}`%）
        print(f"\n  Usable for imbalance bars: {usable:,} ({usable / total_trades * 100:.1f}%)")

# %% [markdown]
# <a id="2-the-reconstruction-engine"></a>
#
# ## 2. 重建引擎
#
# 将订单簿重建拆成若干模块。相较于把全部逻辑写进一个函数，拆开后更易于测试和维护。
#
# <a id="tracking-one-order"></a>
#
# ### 跟踪单笔订单
#
# 为订单簿中的每一笔委托记录其当前状态。


# %%
@dataclass(slots=True)
class OrderState:
    # 中文说明
    # 簿上单笔订单的状态。
    #
    # 属性：
    #     side：'B' 表示买入委托，'A' 表示卖出委托
    #     price：价格，原始纳美元或已缩放的美元
    #     size：当前数量，成交或撤单会使之减少
    #     is_tob：如果是用于表示最优档的合成订单，则为 True
    """State of a single order in the book.

    Attributes:
        side: 'B' for bid, 'A' for ask
        price: Price (raw nanodollars or pre-scaled dollars)
        size: Current size (decremented by fills/cancels)
        is_tob: True if this is a top-of-book synthetic order
    """

    side: str
    price: int | float
    size: int
    is_tob: bool = False


# %% [markdown]
# <a id="aggregating-orders-into-a-price-level"></a>
#
# ### 将订单汇总到各个价位
#
# 在每一个价位上汇总所有同价订单。


# %%
@dataclass(slots=True)
class PriceLevel:
    # 中文说明
    # 单个价位的汇总深度。
    #
    # 属性：
    #     price：价格，原始值或已缩放值
    #     size：该价位全部订单的数量合计
    #     order_count：不同订单的笔数，不含表示最优档的合成委托
    """Aggregated depth at a single price level.

    Attributes:
        price: Price (raw or scaled)
        size: Total size across all orders
        order_count: Number of distinct orders (excluding TOB synthetic orders)
    """

    price: int | float
    size: int = 0
    order_count: int = 0


# %% [markdown]
# <a id="one-side-of-the-book"></a>
#
# ### 订单簿的一侧
#
# 买卖两侧分别管理，各自使用按价格排序的结构。


# %%
@dataclass
class BookSide:
    # 中文说明
    # 限价订单簿的一侧（买方或卖方）。
    #
    # 利用 Counter 以 O(1) 复杂度增删数量，只在查询档位时排序。对于更新频繁而仅偶尔查询最优几档的场景，这比持续维护有序结构更高效。
    #
    # 属性：
    #     levels：价格到总数量的映射
    #     order_ids：本侧订单 ID 的集合，用于计数
    #     is_bid：买方为 True（降序），卖方为 False（升序）
    """One side of the limit order book (bids or asks).

    Uses a Counter for O(1) add/remove and sorts only when querying levels.
    This is more efficient than maintaining a sorted structure for high-frequency
    updates where we only need the top levels occasionally.

    Attributes:
        levels: Price -> total size mapping
        order_ids: Set of order IDs on this side (for count)
        is_bid: True for bid side (descending sort), False for ask (ascending)
    """

    levels: Counter = field(default_factory=Counter)
    order_ids: set = field(default_factory=set)
    is_bid: bool = True

    def add_size(self, price: int | float, size: int, order_id: int | None = None) -> None:
        # 中文说明
        # 在给定价位增加挂单数量。
        """Add size at a price level."""
        self.levels[price] += size
        if order_id is not None:
            self.order_ids.add(order_id)

    def remove_size(self, price: int | float, size: int, order_id: int | None = None) -> None:
        # 中文说明
        # 从给定价位扣减挂单数量，最多扣除该档现有数量。
        """Remove size from a price level (clamped to available)."""
        available = self.levels.get(price, 0)
        decrement = min(size, available)
        self.levels[price] -= decrement
        if self.levels[price] <= 0:
            del self.levels[price]
        if order_id is not None:
            self.order_ids.discard(order_id)

    def clear(self) -> None:
        # 中文说明
        # 清空所有档位，用于最优报价替换或重置。
        """Clear all levels (for TOB replacement or reset)."""
        self.levels.clear()
        self.order_ids.clear()

    def get_top_levels(self, n: int) -> list[PriceLevel]:
        # 中文说明
        # 返回按价格优先原则排序的最优 N 档。
        #
        # 买盘：从最高价开始，降序排列。
        # 卖盘：从最低价开始，升序排列。
        #
        # 说明：没有逐档跟踪 order_count，因此返回 0。生产系统若需要真实的订单笔数，应逐档跟踪委托。
        """Get top N price levels, sorted by price priority.

        For bids: highest prices first (descending)
        For asks: lowest prices first (ascending)

        Note: order_count is not tracked per-level and returns 0.
        For true order counts, production systems should track orders per level.
        """
        if not self.levels:
            return []

        # 按价格优先级排序。
        prices = sorted(self.levels.keys(), reverse=self.is_bid)[:n]

        # order_count=0 indicates we don't track per-level order counts
        # （需要维护订单到价位的映射，此处未实现。）
        return [PriceLevel(price=p, size=self.levels[p], order_count=0) for p in prices]

    def get_best_price(self) -> int | float | None:
        # 中文说明
        # 返回最优档价格；若为空则返回 None。
        """Get the best (top) price, or None if empty."""
        if not self.levels:
            return None
        if self.is_bid:
            return max(self.levels.keys())
        return min(self.levels.keys())

    def get_total_depth(self, n_levels: int | None = None) -> int:
        # 中文说明
        # 返回最优 N 个档位的总深度；传入 None 则计入全部档位。
        """Get total depth across top N levels (or all if None)."""
        if n_levels is None:
            return sum(self.levels.values())
        top = self.get_top_levels(n_levels)
        return sum(level.size for level in top)


# %% [markdown]
# <a id="the-book-itself"></a>
#
# ### 完整订单簿
#
# 将买卖两侧组合为完整的限价订单簿，并计算特征。


# %%
@dataclass
class LimitOrderBook:
    # 中文说明
    # 包含买卖两侧的完整限价订单簿。
    #
    # 负责：
    # - 通过登记表跟踪订单
    # - 处理新增、修改、撤单、委托成交、成交打印及重置
    # - 处理 IEXG 等场所的最优档（TOB）标志
    # - 根据 UNDEF_PRICE 清空买侧或卖侧
    # - 计算价差、深度、深度不平衡等特征
    #
    # 属性：
    #     bids：订单簿买侧
    #     asks：订单簿卖侧
    #     orders：将 order_id 映射至 OrderState 的登记表
    #     price_scale：将原始价格转换为美元时所用的除数
    """Complete limit order book with bid and ask sides.

    Handles:
    - Order tracking via registry
    - Add, Modify, Cancel, Fill, Trade, Reset actions
    - Top-of-book (TOB) flag for venues like IEXG
    - UNDEF_PRICE for clearing sides
    - Feature computation (spread, depth, imbalance)

    Attributes:
        bids: Bid side of the book
        asks: Ask side of the book
        orders: Registry mapping order_id -> OrderState
        price_scale: Divisor to convert raw prices to dollars
    """

    bids: BookSide = field(default_factory=lambda: BookSide(is_bid=True))
    asks: BookSide = field(default_factory=lambda: BookSide(is_bid=False))
    orders: dict[int, OrderState] = field(default_factory=dict)
    price_scale: float = 1.0  # 由重建器检测格式后设置。

    # 诊断计数器。
    unknown_order_count: int = 0
    negative_size_count: int = 0

    def _get_side(self, side: str) -> BookSide:
        # 中文说明
        # 返回对应方向的订单簿。
        """Get the appropriate book side."""
        return self.bids if side == "B" else self.asks


# %% [markdown]
# `apply` 方法逐条处理 MBO 操作（新增、修改、撤单、委托成交、成交打印、重置），据此更新簿面，兼顾全深度和只提供最优档行情的场所。


# %%
def _apply_tob_replace(self, side, price, size, order_id, book_side):
    # 中文说明
    # 对于只提供最优档行情的场所（IEXG、NYSE National），替换一侧的全部挂单。
    """Replace entire side for top-of-book venues (IEXG, NYSE National)."""
    stale_ids = [oid for oid, order in self.orders.items() if order.side == side and order.is_tob]
    for oid in stale_ids:
        del self.orders[oid]
    book_side.clear()
    book_side.add_size(price, size, order_id=None)
    self.orders[order_id] = OrderState(side, price, size, is_tob=True)


LimitOrderBook._apply_tob_replace = _apply_tob_replace

# %% [markdown]
# <a id="cancelfill-handler"></a>
#
# ### 处理撤单和成交
#
# 出现撤单（Cancel）或委托获成交（Fill）时，从簿上扣除相应数量。


# %%
def _apply_cancel_fill(self, size, order_id):
    # 中文说明
    # 处理撤单或成交时，方向取自现有订单，不取当前消息中的方向。
    """Handle Cancel/Fill — use EXISTING order's side, not message side."""
    existing = self.orders.get(order_id)
    if existing is None:
        self.unknown_order_count += 1
        return

    existing_side = self._get_side(existing.side)
    actual_decrement = min(size, existing.size)
    if actual_decrement < size:
        self.negative_size_count += 1

    existing_side.remove_size(existing.price, actual_decrement, None)
    existing.size -= actual_decrement

    if existing.size <= 0:
        del self.orders[order_id]
        existing_side.order_ids.discard(order_id)


LimitOrderBook._apply_cancel_fill = _apply_cancel_fill

# %% [markdown]
# <a id="apply-action-dispatcher"></a>
#
# ### 分发各类操作
#
# 将每项 MBO 操作（新增、撤单、委托成交、修改、成交打印、清空）交给对应的处理方法。


# %%
def _apply(
    self,
    action: str,
    side: str,
    price: int | float,
    size: int,
    order_id: int,
    flags: int = 0,
) -> None:
    # 中文说明
    # 应用一条 MBO 消息，更新订单簿状态。
    #
    # 参数：
    #     action：消息操作（A、M、C、F、T、R、N）
    #     side：委托方向（A=卖、B=买、N=中性）
    #     price：价格，原始纳美元或已缩放的美元
    #     size：数量（股）
    #     order_id：唯一订单标识符
    #     flags：DataBento 标志位掩码
    """Apply an MBO message to update book state.

    Args:
        action: Message action (A, M, C, F, T, R, N)
        side: Order side (A=ask, B=bid, N=neutral)
        price: Price (raw nanodollars or pre-scaled dollars)
        size: Size (shares)
        order_id: Unique order identifier
        flags: DataBento flags bitmask
    """
    if action in ("T", "N"):
        return

    if action == "R":
        self.bids.clear()
        self.asks.clear()
        self.orders.clear()
        return

    if side == "N":
        return

    book_side = self._get_side(side)

    # UNDEF_PRICE 与 TOB 标志并存：清空该侧的全部报价。
    if price == UNDEF_PRICE and (flags & F_TOB):
        book_side.clear()
        return

    if action == "A":
        if flags & F_TOB:
            self._apply_tob_replace(side, price, size, order_id, book_side)
        else:
            self.orders[order_id] = OrderState(side, price, size)
            book_side.add_size(price, size, order_id)

    elif action == "M":
        if flags & F_TOB:
            self._apply_tob_replace(side, price, size, order_id, book_side)
        else:
            existing = self.orders.get(order_id)
            if existing is None:
                self.unknown_order_count += 1
                self.orders[order_id] = OrderState(side, price, size)
                book_side.add_size(price, size, order_id)
            else:
                old_side = self._get_side(existing.side)
                old_side.remove_size(existing.price, existing.size, order_id)
                self.orders[order_id] = OrderState(side, price, size)
                book_side.add_size(price, size, order_id)

    elif action in ("C", "F"):
        self._apply_cancel_fill(size, order_id)


LimitOrderBook.apply = _apply


# %% [markdown]
# <a id="reading-features-off-the-book"></a>
#
# ### 从订单簿读取特征
#
# 为 `LimitOrderBook` 添加方法，提取最优买卖报价（BBO）、价差和深度特征。


# %%
def _get_bbo(self) -> tuple[float | None, float | None]:
    # 中文说明
    # 获取以美元计的最优买价和最优卖价。
    """Get best bid and ask prices in dollars."""
    best_bid = self.bids.get_best_price()
    best_ask = self.asks.get_best_price()
    # 显式判断 None；价格为 0 虽然罕见，技术上仍有效。
    return (
        best_bid / self.price_scale if best_bid is not None else None,
        best_ask / self.price_scale if best_ask is not None else None,
    )


LimitOrderBook.get_bbo = _get_bbo

# %% [markdown]
# <a id="spread-computation"></a>
#
# ### 计算价差
#
# 用当前最优买卖报价计算以基点表示的买卖价差。


# %%
def _get_spread_bps(self) -> float | None:
    # 中文说明
    # 获取以基点表示的买卖价差。
    """Get bid-ask spread in basis points."""
    best_bid, best_ask = self.get_bbo()
    if best_bid is None or best_ask is None:
        return None
    mid = (best_bid + best_ask) / 2
    if mid <= 0:
        return None
    return ((best_ask - best_bid) / mid) * 10000


LimitOrderBook.get_spread_bps = _get_spread_bps

# %% [markdown]
# <a id="feature-extraction"></a>
#
# ### 提取特征
#
# 从当前簿面计算价差、深度和不平衡等微观结构特征。


# %%
def _get_features(self, n_levels: int = 5) -> dict[str, Any]:
    # 中文说明
    # 从当前簿面计算微观结构特征。
    #
    # 参数：
    #     n_levels：计算深度时计入的价位数
    #
    # 返回：
    #     含价差、深度及不平衡特征的字典。
    """Compute microstructure features from current book state.

    Args:
        n_levels: Number of price levels to include in depth

    Returns:
        Dictionary with spread, depth, and imbalance features
    """
    best_bid, best_ask = self.get_bbo()

    if best_bid is None or best_ask is None:
        return {}

    mid_price = (best_bid + best_ask) / 2
    spread = best_ask - best_bid
    spread_bps = (spread / mid_price) * 10000 if mid_price > 0 else 0

    bid_depth = self.bids.get_total_depth(n_levels)
    ask_depth = self.asks.get_total_depth(n_levels)
    total_depth = bid_depth + ask_depth
    depth_imbalance = (bid_depth - ask_depth) / total_depth if total_depth > 0 else 0

    # 逐档挂单数量。
    bid_levels = self.bids.get_top_levels(n_levels)
    ask_levels = self.asks.get_top_levels(n_levels)

    features = {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid_price,
        "spread": spread,
        "spread_bps": spread_bps,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "total_depth": total_depth,
        "depth_imbalance": depth_imbalance,
    }

    # 同时添加每档的数量和价格，档位不足时分别用 0/NaN 补齐。后续步骤（如图 3.2 的生成器）需要逐档价格，才能按价格和数量画出买卖两侧的深度柱状图。
    for i in range(n_levels):
        features[f"bid_size_{i + 1}"] = bid_levels[i].size if i < len(bid_levels) else 0
        features[f"ask_size_{i + 1}"] = ask_levels[i].size if i < len(ask_levels) else 0
        features[f"bid_price_{i + 1}"] = (
            bid_levels[i].price if i < len(bid_levels) else float("nan")
        )
        features[f"ask_price_{i + 1}"] = (
            ask_levels[i].price if i < len(ask_levels) else float("nan")
        )

    return features


LimitOrderBook.get_features = _get_features


# %% [markdown]
# <a id="driving-the-reconstruction"></a>
#
# ### 驱动重建过程
#
# 重建器处理 MBO 消息流，按固定时间间隔记录快照。用 **NumPy 数组**迭代比使用 `to_dicts()` 更高效。


# %%
class LOBReconstructor:
    # 中文说明
    # 处理 MBO 消息以重建限价订单簿，并计算特征。
    #
    # 性能优化：
    # - 将各列提取为 NumPy 数组，避开 to_dicts() 的开销。
    # - 用整数纳秒确定快照时间，省去日期时间转换。
    # - 在紧凑循环中处理消息，减少 Python 开销。
    #
    # 用法：
    #     reconstructor = LOBReconstructor(snapshot_freq_ms=SNAPSHOT_FREQ_MS, n_levels=N_LEVELS)
    #     snapshots_df = reconstructor.process(mbo_dataframe)
    """Processes MBO messages to reconstruct LOB and compute features.

    Performance optimizations:
    - Extracts columns as numpy arrays (avoids to_dicts() overhead)
    - Uses integer nanoseconds for snapshot timing (avoids datetime conversion)
    - Processes messages in a tight loop with minimal Python overhead

    Usage:
        reconstructor = LOBReconstructor(snapshot_freq_ms=SNAPSHOT_FREQ_MS, n_levels=N_LEVELS)
        snapshots_df = reconstructor.process(mbo_dataframe)
    """

    def __init__(
        self,
        snapshot_freq_ms: int = 5000,
        n_levels: int = 5,
        price_scale: float | None = None,
    ):
        # 中文说明
        # 初始化重建器。
        #
        # 参数：
        #     snapshot_freq_ms：快照间隔，单位为毫秒（默认 5000，即 5 秒）
        #     n_levels：深度特征使用的价位数
        #     price_scale：将原始价格换算成美元所用的除数，None 表示自动检测
        """Initialize the reconstructor.

        Args:
            snapshot_freq_ms: Milliseconds between snapshots (default 5000 = 5 sec)
            n_levels: Number of price levels for depth features
            price_scale: Divisor for converting raw prices to dollars (auto-detected if None)
        """
        self.snapshot_freq_ms = snapshot_freq_ms
        self.n_levels = n_levels
        self.price_scale = price_scale  # 设为 None 时自动检测。


# %% [markdown]
# <a id="extract-numpy-arrays"></a>
#
# ### 提取 NumPy 数组
#
# 把选定的 Polars 列转换为 NumPy 数组以加速迭代，速度约为 `to_dicts()` 的 5–10 倍。


# %%
def _mbo_to_numpy(
    messages: pl.DataFrame, ts_col: str
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    # 中文说明
    # 将 MBO 各列提取为 NumPy 数组，供快照循环使用。
    """Extract MBO columns as numpy arrays for the snapshot loop."""
    has_flags = "flags" in messages.columns
    df = messages.select(
        [
            pl.col(ts_col).alias("ts"),
            pl.col("action"),
            pl.col("side"),
            pl.col("price"),
            pl.col("size"),
            pl.col("order_id"),
        ]
        + ([pl.col("flags")] if has_flags else [])
    ).with_columns(pl.col("ts").dt.epoch("ns").alias("ts_ns"))

    return (
        df["ts"].to_numpy(),
        df["ts_ns"].to_numpy(),
        df["action"].to_numpy(),
        df["side"].to_numpy(),
        df["price"].to_numpy(),
        df["size"].to_numpy(),
        df["order_id"].to_numpy(),
        df["flags"].to_numpy() if has_flags else np.zeros(len(df), dtype=np.uint8),
    )


# %% [markdown]
# `process` 方法检查所需列、自动检测价格缩放比例、提取 NumPy 数组以便快速迭代，然后运行快照循环。


# %%
def _prepare_mbo_arrays(
    self, messages: pl.DataFrame
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    # 中文说明
    # 检查所需列、识别价格缩放比例并提取 NumPy 数组。
    """Validate columns, detect price scale, and extract numpy arrays."""
    # 确定时间戳列。
    ts_col = "ts_event" if "ts_event" in messages.columns else "ts_recv"

    # 检查必需列。
    required = [ts_col, "action", "side", "price", "size", "order_id"]
    missing = [c for c in required if c not in messages.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 自动识别价格缩放比例。
    if self.price_scale is None:
        median_price = messages["price"].median()
        if median_price > 1e6:
            price_scale = PRICE_SCALE_NANODOLLARS
            # 显示文字：自动识别的价格格式：纳美元（比例=`{price_scale:.0e}`）
            print(f"  Auto-detected price format: nanodollars (scale={price_scale:.0e})")
        else:
            price_scale = PRICE_SCALE_DOLLARS
            # 显示文字：自动识别的价格格式：美元（无需缩放）
            print("  Auto-detected price format: dollars (no scaling)")
    else:
        price_scale = self.price_scale

    arrays = _mbo_to_numpy(messages, ts_col)
    return arrays + (price_scale,)


LOBReconstructor._prepare_mbo_arrays = _prepare_mbo_arrays

# %% [markdown]
# <a id="process-mbo-messages"></a>
#
# ### 处理 MBO 消息
#
# 遍历消息并逐条应用到订单簿，定期记录快照。


# %%
def _process(self, messages: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 处理 MBO 消息，返回限价订单簿快照。
    #
    # 参数：
    #     messages：含 MBO 消息的数据表，需要以下列：
    #         - ts_event 或 ts_recv（时间戳）
    #         - action、side、price、size、order_id
    #         - flags（可选，用于处理 TOB）
    #
    # 返回：
    #     每个快照一行、包含各项特征的数据表。
    """Process MBO messages and return LOB snapshots.

    Args:
        messages: DataFrame with MBO messages. Required columns:
            - ts_event or ts_recv (timestamp)
            - action, side, price, size, order_id
            - flags (optional, for TOB handling)

    Returns:
        DataFrame with one row per snapshot, containing features
    """
    (
        ts_arr,
        ts_ns_arr,
        action_arr,
        side_arr,
        price_arr,
        size_arr,
        order_id_arr,
        flags_arr,
        price_scale,
    ) = self._prepare_mbo_arrays(messages)

    book = LimitOrderBook(price_scale=price_scale)
    snapshots: list[dict[str, Any]] = []
    snapshot_delta_ns = int(self.snapshot_freq_ms) * 1_000_000
    last_snapshot_ns: int | None = None

    n_messages = len(ts_ns_arr)
    for i in range(n_messages):
        action = str(action_arr[i])
        side = str(side_arr[i])
        price = float(price_arr[i])
        size = int(size_arr[i])
        order_id = int(order_id_arr[i])
        flags = int(flags_arr[i])

        book.apply(action, side, price, size, order_id, flags)

        now_ns = int(ts_ns_arr[i])
        if last_snapshot_ns is None or now_ns >= last_snapshot_ns + snapshot_delta_ns:
            features = book.get_features(self.n_levels)
            if features:
                features["timestamp"] = ts_arr[i]
                snapshots.append(features)
            last_snapshot_ns = now_ns

    # 下列两个计数值得留意。如果观察窗口从盘中开始，两种现象都很常见；换个场景则都值得警惕。
    if book.unknown_order_count > 0:
        # 显示文字：有 `{book.unknown_order_count:,}` 条消息引用了订单簿此前未见新增记录的订单
        print(f"  {book.unknown_order_count:,} messages named an order the book had not seen added")
    if book.negative_size_count > 0:
        # 显示文字：有 `{book.negative_size_count:,}` 条消息原本会使挂单量小于零，已将其限制在零
        print(
            f"  {book.negative_size_count:,} messages would have driven a resting size "
            f"below zero and were clamped"
        )

    return pl.DataFrame(snapshots)


LOBReconstructor.process = _process


# %% [markdown]
# <a id="3-running-it"></a>
#
# ## 3. 运行重建
#
# 用一段 MBO 消息样本重建限价订单簿并分析结果。

# %%
mbo_sample = None
lob = None

if mbo is not None and len(mbo) > 0:
    # 演示只使用最初 10 分钟，完整重建的计算开销较大。
    ts_col = "ts_event" if "ts_event" in mbo.columns else "ts_recv"
    first_ts = mbo.select(pl.col(ts_col).first()).item()
    end_time = first_ts + pl.duration(minutes=10)
    mbo_sample = mbo.filter(pl.col(ts_col) <= end_time)

    # 显示文字：样本时段：10 分钟
    print("Sample period: 10 minutes")
    print(f"Messages: {len(mbo_sample):,}")

    # 显示操作类型分布。
    # 显示文字：操作类型分布：
    print("\nAction distribution:")
    print(mbo_sample.group_by("action").len().sort("action"))

    # 重建限价订单簿。
    print("\nReconstructing LOB...")
    reconstructor = LOBReconstructor(snapshot_freq_ms=SNAPSHOT_FREQ_MS, n_levels=N_LEVELS)
    lob = reconstructor.process(mbo_sample)
    print(f"Snapshots: {len(lob):,}")

    # 显示文字：限价订单簿特征示例：
    print("\nSample LOB features:")
    print(lob.head())

# %% [markdown]
# <a id="4-what-the-spread-did"></a>
#
# ## 4. 价差如何变化
#
# 暂不考虑价格冲击，按卖价买入，再按买价卖出，损失的差额就是一次往返交易的价差成本。下面从四个角度观察价差：它在观察窗口内如何变化、各次快照的价差如何分布、报价中点如何变化，以及价差是否随价格水平变化。
#
# 解读最后一幅图时要留意，两种机制都可能使点云倾斜。以基点表示价差时，价格在分母中。因此，只要美元价差相同，价格越高，折算出的基点数就越小，无论流动性如何变化。美元价差本身也会随流动性变化，这才是研究者希望观察的效应。散点图可以显示价差与价格水平是否有关联，却无法区分这种关联来自哪种机制。
#
# DataBento 使用 UTC 为消息标记时间，此处未做时区转换，因此下图中凡以时间为轴的地方，均采用 UTC，而非交易所当地时间。

# %%
if lob is not None and len(lob) > 0:
    # 显示文字：=== 价差统计 ===
    print("=== Spread Statistics ===\n")
    # 显示文字：平均价差：$`{lob['spread'].mean():.4f}`
    print(f"Mean spread: ${lob['spread'].mean():.4f}")
    # 显示文字：价差中位数：$`{lob['spread'].median():.4f}`
    print(f"Median spread: ${lob['spread'].median():.4f}")
    # 显示文字：平均价差（基点）：`{lob['spread_bps'].mean():.2f}`
    print(f"Mean spread (bps): {lob['spread_bps'].mean():.2f}")
    # 显示文字：价差标准差（基点）：`{lob['spread_bps'].std():.2f}`
    print(f"Std spread (bps): {lob['spread_bps'].std():.2f}")

    # 仅在传给 Matplotlib 绘图时转换成 pandas。
    lob_pd = lob.to_pandas()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 价差随时间的变化。
    ax = axes[0, 0]
    ax.plot(lob_pd["timestamp"], lob_pd["spread_bps"], alpha=0.7, linewidth=0.8)
    # 显示文字：均值
    ax.axhline(lob_pd["spread_bps"].mean(), color="red", linestyle="--", label="Mean", alpha=0.7)
    # 显示文字：观察窗口内的价差走势
    ax.set_title("Spread through the window")
    # 显示文字：时间（UTC）
    ax.set_xlabel("Time (UTC)")
    # 显示文字：价差（基点）
    ax.set_ylabel("Spread (bps)")
    ax.legend()

    # 价差分布。
    ax = axes[0, 1]
    ax.hist(lob_pd["spread_bps"], bins=50, edgecolor="white", alpha=0.7)
    ax.axvline(lob_pd["spread_bps"].mean(), color="red", linestyle="--", label="Mean")
    # 显示文字：中位数
    ax.axvline(lob_pd["spread_bps"].median(), color="green", linestyle="--", label="Median")
    # 显示文字：各快照的价差分布
    ax.set_title("Distribution of the spread across snapshots")
    ax.set_xlabel("Spread (bps)")
    # 显示文字：频数
    ax.set_ylabel("Frequency")
    ax.legend()

    # 买卖报价中点。
    ax = axes[1, 0]
    ax.plot(lob_pd["timestamp"], lob_pd["mid_price"], alpha=0.7, linewidth=0.8)
    # 显示文字：观察窗口内的报价中点走势
    ax.set_title("Mid price through the window")
    ax.set_xlabel("Time (UTC)")
    # 显示文字：价格（美元，$）
    ax.set_ylabel("Price ($)")

    # 价差与价格的关系。
    ax = axes[1, 1]
    ax.scatter(lob_pd["mid_price"], lob_pd["spread_bps"], alpha=0.3, s=10)
    # 显示文字：价差与其对应报价水平的关系
    ax.set_title("Spread against the price level it was quoted at")
    # 显示文字：报价中点（美元）
    ax.set_xlabel("Mid price ($)")
    ax.set_ylabel("Spread (bps)")

    # 显示文字：四幅图按两行两列排列。左上图以细线画出价差（基点）随时间的走势，水平虚线标出均值。右上图是同一组价差的直方图，两条竖直虚线表示均值和中位数。左下图给出报价中点的时间序列。右下图以报价中点（美元）为横轴、价差（基点）为纵轴，每个点代表一次快照。
    show_with_alt(
        fig,
        "Four panels in a two-by-two grid. Top left plots the spread in basis points against time as a thin line with a dashed horizontal line at its mean. Top right is a histogram of the same spreads with dashed vertical lines at the mean and the median. Bottom left plots the mid price against time. Bottom right scatters the spread in basis points against the mid price in dollars, one point per snapshot.",
    )

# %% [markdown]
# <a id="5-what-was-resting-behind-the-touch"></a>
#
# ## 5. 最优报价背后挂着多少量
#
# 深度是各价位上的挂单数量。以买侧深度减卖侧深度，再除以两侧总深度，得到介于负一和正一之间的深度不平衡指标。它是最早用于预测下一次价格变动的候选指标之一：买侧挂单多于卖侧通常被解读为买入意愿强于卖出意愿。
#
# 下方四幅图中的最后一幅检验这种解读。散点将每次快照的不平衡与随后发生的中点价格变动配对。应观察整团点云的形状：若存在关系，点云可能倾斜；若没有关系，可能呈圆团状。单只证券的一个窗口不足以作出定论。
#
# `03_itch_lob_analysis` 在股票横截面上做了相关但不同的检验：用一段时间内新增和移除的股数计算订单流不平衡，并与随后一分钟的收益率比较。这里的深度不平衡反映某个时点已挂在簿上的数量。二者有关联，但预测变量和时间尺度均有不同。

# %%
# 深度统计与数据准备。
if lob is not None and len(lob) > 0:
    # 显示文字：=== 深度统计 ===
    print("=== Depth Statistics ===\n")
    # 显示文字：买侧平均深度：`{lob['bid_depth'].mean():,.0f}`
    print(f"Mean bid depth: {lob['bid_depth'].mean():,.0f}")
    # 显示文字：卖侧平均深度：`{lob['ask_depth'].mean():,.0f}`
    print(f"Mean ask depth: {lob['ask_depth'].mean():,.0f}")
    # 显示文字：平均深度不平衡：`{lob['depth_imbalance'].mean():.4f}`
    print(f"Mean depth imbalance: {lob['depth_imbalance'].mean():.4f}")
    # 显示文字：深度不平衡标准差：`{lob['depth_imbalance'].std():.4f}`
    print(f"Std depth imbalance: {lob['depth_imbalance'].std():.4f}")

    # 添加价格变动列，以分析可预测性。
    lob_pd = lob.to_pandas()
    lob_pd["price_change"] = lob_pd["mid_price"].pct_change() * 10000  # 基点

# %%
# 深度可视化：四幅图分别展示深度、不平衡时间序列、不平衡分布和可预测性。
if lob is not None and len(lob) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    # 显示文字：买侧深度
    ax.fill_between(
        range(len(lob_pd)), lob_pd["bid_depth"], alpha=0.5, label="Bid Depth", color="green"
    )
    # 显示文字：卖侧深度
    ax.fill_between(
        range(len(lob_pd)), -lob_pd["ask_depth"], alpha=0.5, label="Ask Depth", color="red"
    )
    ax.axhline(0, color="black", linewidth=0.5)
    # 显示文字：每次快照中买卖两侧的挂单深度
    ax.set_title("Depth resting on each side, by snapshot")
    # 显示文字：快照序号
    ax.set_xlabel("Snapshot number")
    # 显示文字：深度（股）
    ax.set_ylabel("Depth (shares)")
    ax.legend()

    ax = axes[0, 1]
    colors = ["green" if x > 0 else "red" for x in lob_pd["depth_imbalance"]]
    ax.bar(range(len(lob_pd)), lob_pd["depth_imbalance"], color=colors, alpha=0.5, width=1.0)
    ax.axhline(0, color="black", linewidth=0.5)
    # 显示文字：各快照的深度不平衡
    ax.set_title("Depth imbalance, by snapshot")
    ax.set_xlabel("Snapshot number")
    # 显示文字：（买侧深度 − 卖侧深度）/ 总深度
    ax.set_ylabel("(bid depth - ask depth) / total depth")

    ax = axes[1, 0]
    ax.hist(lob_pd["depth_imbalance"], bins=50, edgecolor="white", alpha=0.7)
    ax.axvline(0, color="black", linestyle="--")
    # 显示文字：深度不平衡的分布
    ax.set_title("Distribution of depth imbalance")
    ax.set_xlabel("Imbalance")
    # 显示文字：频数
    ax.set_ylabel("Frequency")

    ax = axes[1, 1]
    ax.scatter(
        lob_pd["depth_imbalance"].iloc[:-1], lob_pd["price_change"].iloc[1:], alpha=0.3, s=10
    )
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    # 显示文字：深度不平衡与下一次快照的中点变动
    ax.set_title("Depth imbalance against the next snapshot's price change")
    # 显示文字：t 时刻的深度不平衡
    ax.set_xlabel("Depth imbalance at t")
    # 显示文字：从 t 到 t+1 的报价中点变动（基点）
    ax.set_ylabel("Mid-price change from t to t+1 (bps)")

    # 显示文字：四幅图按两行两列排列，以快照序号表示时间。左上图以零线为基准，绿色区域向上表示买侧深度，红色区域向下表示卖侧深度。右上图每根柱代表一个快照的深度不平衡，高于零为绿色，低于零为红色。左下图是不平衡指标的直方图，虚线标出零点。右下图用散点比较本次快照的不平衡与到下次快照的中点价格变动（基点），两轴均画出零值参考线。
    show_with_alt(
        fig,
        "Four panels in a two-by-two grid, indexed by snapshot number rather than clock time. Top left fills bid depth upward in green and ask depth downward in red about a zero line. Top right is a bar chart of depth imbalance per snapshot, each bar coloured green above zero and red below. Bottom left is a histogram of those imbalances with a dashed line at zero. Bottom right scatters the imbalance at one snapshot against the mid-price change to the next, in basis points, with reference lines at zero on both axes.",
    )

# %% [markdown]
# <a id="6-saving-the-snapshots"></a>
#
# ## 6. 保存快照

# %%
if lob is not None:
    output_path = OUTPUT_DIR / f"{SYMBOL}_lob_features.parquet"
    lob.write_parquet(output_path)
    # 显示文字：已将 `{len(lob):,}` 个快照保存至 `{display_path(output_path)}`
    print(f"Saved {len(lob):,} snapshots to {display_path(output_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="mbo-message-semantics"></a>
#
# ### MBO 消息的含义
#
# | 操作 | 含义 | 更新订单簿 |
# |--------|---------|-------------|
# | **A** | 新增委托 | 是 |
# | **M** | 修改委托的价格或数量 | 是 |
# | **C** | 部分或全部撤单 | 是 |
# | **F** | 委托获成交，减少簿上挂单量 | 是 |
# | **T** | 成交记录，供信息披露 | 否 |
# | **R** | 重置、清空订单簿 | 是，清空全部 |
#
# <a id="tob-handling-iexg-nyse-national"></a>
#
# ### 处理只提供最优档的行情（IEXG、NYSE National）
#
# 部分场所只提供最优档数据。当 `flags & F_TOB` 成立时：
# - **Add**：用新的最优档替换该侧的全部报价。
# - **UNDEF_PRICE**：清空该侧，不保留任何深度。
#
# <a id="features-computed"></a>
#
# ### 已计算的特征
#
# | 特征 | 含义 |
# |---------|-------------|
# | `spread_bps` | 买卖价差，单位为基点 |
# | `depth_imbalance` | （买侧深度 bid_depth − 卖侧深度 ask_depth）/ 总深度 total_depth |
# | `bid_size_N`、`ask_size_N` | 第 N 优价位的买侧和卖侧深度 |
#
# <a id="performance-notes"></a>
#
# ### 性能说明
#
# - **遍历数组**的速度约为 `to_dicts()` 的 5–10 倍。
# - **使用整数纳秒**可避免日期时间转换的开销。
# - **各价位使用 Counter**，新增和删除的时间复杂度均为 O(1)，仅在查询时排序。
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# 1. **构建柱线**：见 `17_databento_bar_sampling`。
# 2. **分析订单流不平衡（OFI）**：见 `09_databento_mbo_analysis`。
# 3. **特征工程**：见第 8 章笔记本。
#
# ---
#
# **参考文献**：
# - DataBento MBO 数据模式：https://databento.com/docs/schemas-and-data-formats/mbo
# - DataBento 限价订单簿示例：https://databento.com/docs/examples/order-book/limit-order-book
# - López de Prado (2018)：*Advances in Financial Machine Learning*（《金融机器学习进阶》）。
