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
# <a id="order-book-reconstruction-from-nasdaq-itch-messages"></a>
#
# # 从纳斯达克 ITCH 消息重建订单簿
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 利用纳斯达克 ITCH 逐笔委托（MBO）数据，为某只证券在某个交易日重建**限价订单簿（LOB）**，生成一秒分辨率的最优报价快照，并计算每秒订单流不平衡（OFI）。内部跟踪每笔挂单；每张快照记录最高买价、最低卖价，以及两个价位各自的挂单股数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成后，你将能够：
#
# - 将全天的 `A`/`F`/`D`/`X`/`E`/`C`/`U` 消息还原为订单簿，在任意时刻查出每侧每个价位的挂单股数。
# - 跟踪替换消息（`U`）如何停用原引用号并发出新引用号，解释连续替换为何会让只查新增消息的重建方法失效。
# - 计数买价高于卖价的交叉报价以检查重建结果。这一状态不应出现在真实簿上，因而可用于计数重建错误。
# - 计算每秒订单流不平衡，即买侧净增股数（新增减移除），再减去卖侧净增股数。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 见 §3.3《从原始消息到限价订单簿》。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 下应有已解析的 ITCH 消息 Parquet 文件，由 `01_itch_parser` 或 Rust 解析器生成。
# - 熟悉 §3.2 的数据源分类与 §3.3 的订单簿重建算法。
#
# **输出**：逐秒 LOB 快照保存至 `03_market_microstructure/output/nasdaq_itch/order_book/{SYMBOL}/lob_snapshots.parquet`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 从纳斯达克 ITCH 消息重建订单簿：利用 MBO 数据构建限价订单簿。
"""Order Book Reconstruction from NASDAQ ITCH Messages — build limit order book from MBO data."""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from limit_orderbook import (
    get_stock_locate_mapping,
    load_itch_messages,
    reconstruct_lob_with_ofi,
)

from data.equities.loader import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `SYMBOL` 与 `TRADING_DATE` 选择要重建的证券和交易日。ITCH 覆盖整个交易场所，而一份订单簿只对应一只证券的一个交易日。
#
# `START_TIME` 和 `END_TIME` 限制的是*保留快照*的范围，不限制读取消息的起点。美国股票常规交易时段为东部时间 09:30 至 16:00，一般希望保留这段时间的订单簿。仍须处理 `START_TIME` 前的消息：04:00 盘前新增的委托可能在 09:31 被删除，不能从簿上扣掉从未计入的股数。
#
# `MESSAGE_LIMIT` 限制每种消息的读取数量。AAPL 一整个交易日有数百万条消息，处理约需一分钟；首次试运行设置较小的上限可加快速度，走的仍是相同代码路径。设为 `None` 时读取全部消息，仓库随附运行采用此设置。
#
# `SNAPSHOT_FREQ` 决定多久记录一次订单簿，可选 `100ms`、`500ms`、`1s`、`5s`、`10s` 或 `1min`。其他值会被拒绝，不会默认为一秒。一秒足以看到流动性变化，同时全天数据只有几万行。设为 `100ms` 时，同一天的行数及内存用量均约为前者的十倍。

# %% tags=["parameters"]
SYMBOL = "AAPL"
TRADING_DATE = "2020-01-30"
START_TIME = "09:30:00"
END_TIME = "16:00:00"
MESSAGE_LIMIT = None
SNAPSHOT_FREQ = "1s"

# %% [markdown]
# 批量处理多只证券时，在环境中设置 `ITCH_SYMBOL`，不必编辑上面的单元。未设置环境变量时使用参数默认值。

# %%
symbol = os.environ.get("ITCH_SYMBOL", SYMBOL)

ITCH_DIR = load_nasdaq_itch(get_base_path=True)
OUTPUT_DIR = get_output_dir(3, "nasdaq_itch") / "order_book"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 显示文字：输入消息：`{display_path(ITCH_DIR)}`
print(f"Input messages:   {display_path(ITCH_DIR)}")
# 显示文字：输出目录：`{display_path(OUTPUT_DIR)}`
print(f"Output directory: {display_path(OUTPUT_DIR)}")

# %%
# 验证由 01_itch_parser 或 Rust 解析器生成的 ITCH 数据
assert ITCH_DIR.exists(), (
    f"Parsed ITCH data not found at {ITCH_DIR}.\n"
    "Run the ITCH pipeline first:\n"
    "  1. Download: uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse:    Run 01_itch_parser.py (Section 4) or Rust parser (Section 6)"
)
msg_types = sorted([d.name for d in ITCH_DIR.iterdir() if d.is_dir()])
assert len(msg_types) > 0, f"No message types in {ITCH_DIR} — run 01_itch_parser first"
# 显示文字：可用消息类型：`{msg_types}`
print(f"Available message types: {msg_types}")

# %% [markdown]
# <a id="1-understanding-itch-message-types"></a>
#
# ## 1. 理解 ITCH 消息类型
#
# 纳斯达克 ITCH v5.0 提供逐笔委托（MBO）数据，关键类型如下：
#
# | 类型 | 名称 | 说明 |
# |------|------|-------------|
# | **A** | 新增委托 | 新限价单进入簿中 |
# | **F** | 新增委托（MPID） | 同 A，另含市场参与者标识 |
# | **E** | 委托成交 | 部分或全部成交 |
# | **C** | 带价格的委托成交 | 按其他价格执行（隐藏订单） |
# | **X** | 部分撤单 | 撤销部分数量 |
# | **D** | 删除委托 | 从簿中移除整笔委托 |
# | **U** | 替换委托 | 撤旧加新，修改价格或数量 |
# | **P** | 成交 | 非展示订单的成交 |
#
# **价格格式**：用整数表示，隐含四位小数。例如字段值 3212000 表示 321.20 美元。
#
# **时区**：ITCH 时间戳记录 US/Eastern（交易所当地时间）午夜后的纳秒数。数据本身未标记时区，与其他来源关联前须转换为 America/New_York。


# %% [markdown]
# <a id="2-load-messages-for-target-symbol"></a>
#
# ## 2. 加载目标证券的消息
#
# 加载重建所需的全部消息类型，并**预先关联**，为 D/X/E 消息补充价格与买卖方向。

# %%
# 从 R 消息取得目标证券的 stock_locate 标识
stock_map = get_stock_locate_mapping(ITCH_DIR)
assert symbol in stock_map, f"Symbol {symbol} not found in stock directory"
symbol_locate = stock_map[symbol]
# 显示文字：证券 `{symbol}` 的 stock_locate = `{symbol_locate}`
print(f"Symbol {symbol} has stock_locate = {symbol_locate}")

# %% [markdown]
# 新增委托有两种消息：`A` 不带会员标识，`F` 则包含。重建不使用该标识，因而两类都纳入。完整交易日一定有这两种消息；若存储中没有某类，`load_itch_messages` 返回 None，表明数据不完整，可能是解析提前停止或使用了缩减的样例。此时用已有类型重建。

# %%
# 新增委托（A 和 F）包含 'stock' 列
add_a = load_itch_messages(ITCH_DIR, "A", symbol=symbol, max_messages=MESSAGE_LIMIT)
add_f = load_itch_messages(ITCH_DIR, "F", symbol=symbol, max_messages=MESSAGE_LIMIT)

# 选出共同列并合并 A 与 F
common_cols = [
    "stock_locate",
    "tracking_number",
    "timestamp",
    "order_reference_number",
    "buy_sell_indicator",
    "shares",
    "stock",
    "price",
]
add_frames = [df.select(common_cols) for df in (add_a, add_f) if df is not None]
assert add_frames, (
    f"No add messages of either type for {symbol} in {ITCH_DIR}. The book cannot be built "
    "without them; check that the parse wrote the A and F directories."
)
if add_f is None:
    # 显示文字：此数据中没有 F 类（带参与者标识的新增委托），仅用 A 类建簿
    print("No F (add with attribution) messages in this store; building the book from A alone")
add_orders = pl.concat(add_frames)

# D、X、E、C、U 消息没有 'stock' 列，按 stock_locate 过滤
deletes = load_itch_messages(ITCH_DIR, "D", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT)
cancels = load_itch_messages(ITCH_DIR, "X", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT)
executions = load_itch_messages(
    ITCH_DIR, "E", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT
)
executions_c = load_itch_messages(
    ITCH_DIR, "C", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT
)
replaces = load_itch_messages(ITCH_DIR, "U", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT)

# P 类成交消息含有 'stock' 列
trades = load_itch_messages(ITCH_DIR, "P", symbol=symbol, max_messages=MESSAGE_LIMIT)


def n_messages(frame: pl.DataFrame | None) -> int:
    # 中文说明
    # 返回消息数量。存储中不存在的类型记为 0。
    """Message count, 0 for a type the store does not hold."""
    return 0 if frame is None else len(frame)


def until(frame: pl.DataFrame | None, cutoff: datetime) -> pl.DataFrame | None:
    # 中文说明
    # 保留截至 `cutoff` 的消息；不存在的类型仍返回 None。
    """Messages up to `cutoff`, passing an absent type through as None."""
    return None if frame is None else frame.filter(pl.col("timestamp") <= cutoff)


# %% [markdown]
# <a id="why-the-add-messages-are-not-enough-on-their-own"></a>
#
# ### 为什么只用新增消息不够
#
# `D`、`X` 或 `E` 消息只给委托引用号。要知道它作用在哪个价位，必须找到该引用号对应的委托。如果只在 `A`/`F` 新增消息中查找，就会漏掉当天很大一部分活动，因为替换消息（`U`）会使旧号失效并发出*新号*。经过 `A → U` 后，仍在簿上的委托由 `U` 创建，后来的 `D` 使用的新号从未出现在新增消息中。
#
# 因此，重建时维护自己的有效委托池，随处理进度不断纳入 `U` 的结果。下面的单元测量：对这只证券、这个交易日，如果只在开始时用新增消息解析引用号，会遗漏多少。
#
# 只有完整交易日才能这样解释结果。`MESSAGE_LIMIT` 分别截断各类消息，设置上限时缺少引用号，可能只是对应新增委托落在截断点之后。单元会说明报告的是哪种情况。


# %%
def share_not_in_adds(frame: pl.DataFrame, ref_col: str) -> tuple[int, int]:
    # 中文说明
    # 统计 `ref_col` 中从未由 A/F 新增消息创建的引用号。
    """Count references in `ref_col` that no A/F add message ever created."""
    if frame is None or frame.height == 0:
        return 0, 0
    missing = (
        frame.select(ref_col)
        .join(add_refs, left_on=ref_col, right_on="order_reference_number", how="anti")
        .height
    )
    return missing, frame.height


add_refs = add_orders.select("order_reference_number").unique()
complete_day = MESSAGE_LIMIT is None
u_reason = (
    "came from another U rather than an add"
    if complete_day
    else "is absent from the loaded add sample"
)
dxe_reason = "no add ever created" if complete_day else "absent from the loaded add sample"
if not complete_day:
    # 显示文字：MESSAGE_LIMIT=`{MESSAGE_LIMIT:,}` 分别截断各类消息，因此以下计数只描述当前样本，不能代表全天。
    print(
        f"MESSAGE_LIMIT={MESSAGE_LIMIT:,} truncates each message type separately, so the "
        f"counts below describe this sample, not the day."
    )

missing_u, total_u = share_not_in_adds(replaces, "original_order_reference_number")
if total_u:
    # 显示文字：替换消息（U）：`{total_u:,}`
    print(f"\nReplace (U) messages: {total_u:,}")
    # 显示文字：……其中被替换的委托满足“`{u_reason}`”：`{missing_u:,}`（`{missing_u / total_u * 100:.1f}`%）
    print(f"  ...whose replaced order {u_reason}: {missing_u:,} ({missing_u / total_u * 100:.1f}%)")

missing_dxe, total_dxe = 0, 0
for frame in (deletes, cancels, executions):
    missing, total = share_not_in_adds(frame, "order_reference_number")
    missing_dxe += missing
    total_dxe += total
if total_dxe:
    # 显示文字：D/X/E 消息：`{total_dxe:,}`
    print(f"\nD/X/E messages: {total_dxe:,}")
    # 显示文字：……其中引用的委托满足“`{dxe_reason}`”：`{missing_dxe:,}`（`{missing_dxe / total_dxe * 100:.1f}`%）
    print(
        f"  ...naming an order {dxe_reason}: {missing_dxe:,} ({missing_dxe / total_dxe * 100:.1f}%)"
    )

# %%
print(f"\nSymbol: {symbol}")
# 显示文字：交易日期：`{TRADING_DATE}`
print(f"Trading Date: {TRADING_DATE}")
# 显示文字：各类型的消息数：
print("\nMessage counts:")
# 显示文字：新增委托（A+F）：`{len(add_orders):,}`
print(f"  Add orders (A+F): {len(add_orders):,}")
# 显示文字：删除委托（D）：`{n_messages(deletes):,}`
print(f"  Deletes (D): {n_messages(deletes):,}")
# 显示文字：部分撤单（X）：`{n_messages(cancels):,}`
print(f"  Cancels (X): {n_messages(cancels):,}")
# 显示文字：委托成交（E）：`{n_messages(executions):,}`
print(f"  Executions (E): {n_messages(executions):,}")
# 显示文字：替换委托（U）：`{n_messages(replaces):,}`
print(f"  Replaces (U): {n_messages(replaces):,}")
# 显示文字：成交（P）：`{n_messages(trades):,}`
print(f"  Trades (P): {n_messages(trades):,}")

# %% [markdown]
# 新增消息的前几行展示重建需要的字段：`order_reference_number` 是后续 `D`、`X` 或 `E` 会引用的委托标识；`buy_sell_indicator` 标明买卖方向，`price`、`shares` 标明挂单的价格及数量。

# %%
add_orders.head(5)

# %% [markdown]
# 并非每笔新增委托都意在成交。与市价挂钩的委托，以及挂在远离最优报价处的委托，会使用接近零或高达数十万的占位价格。因此，单看最低和最高挂单价，无法判断这只证券实际在哪些价位成交。第 1 和第 99 百分位数界定了可见挂单量实际集中的价格区间。

# %%
add_prices = add_orders["price"]
# 显示文字：全部价格范围（最低至最高）：$`{add_prices.min():,.2f}` – $`{add_prices.max():,.2f}`
print(f"Price range (min to max):        ${add_prices.min():,.2f} - ${add_prices.max():,.2f}")
# 显示文字：中央价格范围（第 1 至第 99 百分位）：$`{add_prices.quantile(0.01):,.2f}` – $`{add_prices.quantile(0.99):,.2f}`
print(
    f"Central range (1st to 99th pct): "
    f"${add_prices.quantile(0.01):,.2f} - ${add_prices.quantile(0.99):,.2f}"
)

# %% [markdown]
# <a id="3-order-book-reconstruction-algorithm"></a>
#
# ## 3. 订单簿重建算法
#
# <a id="two-structures-and-why-both-are-needed"></a>
#
# ### 为什么需要两套结构
#
# 重建维护**委托池**和**按价位汇总的订单簿**。委托池将有效引用号映射到买卖方向、价格及*剩余*股数；订单簿则记录买卖两侧各个价位的挂单总股数。下例的 B 是买盘，S 是卖盘。
#
# ```
# pool = {order_ref: (side, price, shares_remaining), ...}
# book = {
#     "B": {price: total_shares, ...},  # bids
#     "S": {price: total_shares, ...},  # asks
# }
# ```
#
# <!-- ml4t-zh-fence:7575219cc4725c8b -->
# **代码注释（中文对照）**
#
# - 第 3 行：买盘报价
# - 第 4 行：卖盘报价
# <!-- /ml4t-zh-fence -->
#
# 只有订单簿无法处理消息，因为 `D` 与 `E` 给的是委托号，没有价位。只有委托池则必须扫描才能找出最优报价。因此，每条消息先查委托池定位档位，再在订单簿中增减股数。
#
# | 消息 | 委托池 | 订单簿 |
# |---|---|---|
# | `A`/`F` 新增 | 记录新委托 | 在该价位加入相应股数 |
# | `D` 删除 | 移除委托 | 扣掉尚余的全部股数 |
# | `X` 撤销 | 减少剩余股数 | 扣掉已撤股数 |
# | `E` 成交 | 减少剩余股数 | 扣掉成交股数 |
# | `C` 带价格成交 | 减少剩余股数 | 在原挂单价扣掉成交股数 |
# | `U` 替换 | 停用旧号，记录新号 | 从旧价位扣除，在新价位加回 |
#
# 准确记录剩余股数，才能正确处理 `D`。新增 500 股，已成交 300 股，簿中只剩 200 股，因此删除时只能扣除 200 股。若减去原始的 500 股，该价位就会出现负数。
#
# `limit_orderbook` 模块的 `reconstruct_lob_with_ofi` 在编译好的循环中完成这些操作，`14_itch_bar_sampling` 也调用同一模块。

# %% [markdown]
# <a id="4-run-reconstruction"></a>
#
# ## 4. 运行重建

# %% [markdown]
# 处理从当天开始到 `END_TIME` 的所有消息，只保留 `START_TIME` 以后的快照。第一次记录前委托池必须充分预热：盘前 04:00 新增、05:00 部分成交、09:31 删除的委托，只有三条消息全都处理后才能正确从簿中移除。若从 09:30 才开始读，删除消息对应的委托从未进入池中。

# %%
start_time = datetime.strptime(f"{TRADING_DATE} {START_TIME}", "%Y-%m-%d %H:%M:%S")
end_time = datetime.strptime(f"{TRADING_DATE} {END_TIME}", "%Y-%m-%d %H:%M:%S")

add_all = add_orders.filter(pl.col("timestamp") <= end_time)
del_all = until(deletes, end_time)
can_all = until(cancels, end_time)
exec_all = until(executions, end_time)
exec_c_all = until(executions_c, end_time)
rep_all = until(replaces, end_time)

# 显示文字：用于重建 LOB 的消息（截至 `{end_time.time()}`）：
print(f"Messages for LOB reconstruction (up to {end_time.time()}):")
# 显示文字：新增委托：`{len(add_all):,}`
print(f"  Add orders: {len(add_all):,}")
print(f"  Deletes: {n_messages(del_all):,}")
print(f"  Cancels: {n_messages(can_all):,}")
# 显示文字：成交（E）：`{n_messages(exec_all):,}`
print(f"  Executions (E): {n_messages(exec_all):,}")
# 显示文字：成交（C）：`{n_messages(exec_c_all):,}`
print(f"  Executions (C): {n_messages(exec_c_all):,}")
print(f"  Replaces: {n_messages(rep_all):,}")

# %% [markdown]
# 重建过程在编译后的内核里循环处理消息，同时累积订单流不平衡。因此，建簿与衡量流入该簿的订单流在同一遍扫描里完成。

# %%
lob = reconstruct_lob_with_ofi(
    add_all,
    del_all,
    can_all,
    exec_all,
    executions_c=exec_c_all,
    replaces=rep_all,
    snapshot_freq=SNAPSHOT_FREQ,
)

# 仅保留常规交易时段（RTH）的快照；重建仍从当日开始处处理所有消息
if len(lob) > 0:
    lob = lob.filter(pl.col("timestamp") >= start_time)

assert len(lob) > 0, (
    f"LOB reconstruction returned 0 snapshots for {symbol} on {TRADING_DATE}. "
    "Check that the trading date has parsed ITCH messages on disk."
)

# %%
# 显示文字：LOB 快照：`{len(lob):,}`
print(f"LOB snapshots: {len(lob):,}")

# %%
lob.head()

# %% [markdown]
# <a id="spread-validity"></a>
#
# ### 价差有效性
#
# 最高买价高于最低卖价的快照称为交叉报价。真实簿上这两笔委托本应立即成交，因此每张交叉快照都表明重建有误，例如漏掉消息或从错误档位扣除了股数。下面的计数用来衡量重建自身的错误率。

# %%
valid_count = (lob["spread"] > 0).sum()
crossed_count = (lob["spread"] < 0).sum()
# 显示文字：有效价差（价差 > 0）：`{valid_count:,}`（`{valid_count / len(lob) * 100:.1f}`%）
print(f"Valid spreads (spread > 0): {valid_count:,} ({valid_count / len(lob) * 100:.1f}%)")
# 显示文字：交叉报价（价差 < 0）：`{crossed_count:,}`（`{crossed_count / len(lob) * 100:.1f}`%）
print(f"Crossed quotes (spread < 0): {crossed_count:,} ({crossed_count / len(lob) * 100:.1f}%)")

# %% [markdown]
# <a id="order-flow-imbalance-per-second"></a>
#
# ### 每秒订单流不平衡
#
# OFI =（买侧新增 − 买侧移除）−（卖侧新增 − 卖侧移除），按秒汇总。累计 OFI 表示当日净买入或卖出压力的变化。

# %%
lob.select(
    pl.col("ofi").mean().alias("mean"),
    pl.col("ofi").std().alias("std"),
    pl.col("ofi").quantile(0.5).alias("median"),
    pl.col("ofi").min().alias("min"),
    pl.col("ofi").max().alias("max"),
)

# %% [markdown]
# <a id="5-visualize-order-book-dynamics"></a>
#
# ## 5. 可视化订单簿动态
#
# 价差与不平衡随时间的详细分析见 **`03_itch_lob_analysis`**。这里用市场深度展示重建出的订单簿结构。

# %%
# 为该证券创建输出目录
symbol_dir = OUTPUT_DIR / symbol
symbol_dir.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="market-depth-through-the-session"></a>
#
# ### 交易时段内的市场深度
#
# 上下两图共用当天的时间轴。上图为每分钟带符号的 OFI 合计，下图为最高买价和最低卖价处的挂单股数，取每分钟平均。

# %%
ALT_LOB_DYNAMICS = "Two stacked line charts sharing a time axis across one trading session. The upper panel plots order-flow imbalance per minute as a single dark line oscillating about a dashed zero line, with the vertical range clipped to the first and ninety-ninth percentiles. The lower panel plots two lines, bid depth in green and ask depth in red, showing the shares resting at the top of the book in each minute."

# %%
lob_pd = lob.to_pandas().set_index("timestamp")
ofi_1m = (
    lob_pd[["ofi", "bid_size_0", "ask_size_0"]]
    .resample("1min")
    .agg({"ofi": "sum", "bid_size_0": "mean", "ask_size_0": "mean"})
)

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax1 = axes[0]
ofi_series = ofi_1m["ofi"].fillna(0)
# 显示文字：1 分钟 OFI
ofi_series.plot(ax=ax1, color="#1E3A5F", linewidth=1.0, label="1-min OFI")
ax1.axhline(0, color="gray", linestyle="--", linewidth=0.5)
ofi_values = ofi_series.to_numpy()
if len(ofi_values):
    low, high = np.nanpercentile(ofi_values, [1, 99])
    pad = max(abs(low), abs(high)) * 0.15
    ax1.set_ylim(low - pad, high + pad)
# 显示文字：`{symbol}` 每分钟订单流不平衡
ax1.set_title(f"{symbol} order-flow imbalance per minute")
# 显示文字：OFI（股/分钟）
ax1.set_ylabel("OFI (shares per minute)")
ax1.legend(loc="upper right")

ax2 = axes[1]
# 显示文字：买侧深度（最优档）
ofi_1m["bid_size_0"].plot(ax=ax2, label="Bid depth (top of book)", color="green", alpha=0.7)
# 显示文字：卖侧深度（最优档）
ofi_1m["ask_size_0"].plot(ax=ax2, label="Ask depth (top of book)", color="red", alpha=0.7)
# 显示文字：`{symbol}` 最优买卖价的挂单股数，按分钟统计
ax2.set_title(f"{symbol} shares resting at the best bid and the best ask, per minute")
ax2.set_ylabel("Shares")
# 显示文字：时间（US/Eastern）
ax2.set_xlabel("Time (US/Eastern)")
ax2.legend()

show_with_alt(fig, ALT_LOB_DYNAMICS)

# %% [markdown]
# `03_itch_lob_analysis` 使用这些快照进一步考察深度不平衡，以及订单流能否预示下一次价格变化。

# %% [markdown]
# <a id="6-save-results"></a>
#
# ## 6. 保存结果

# %%
output_file = symbol_dir / "lob_snapshots.parquet"
lob.write_parquet(output_file)
# 显示文字：LOB 快照已保存至：`{display_path(output_file)}`
print(f"Saved LOB snapshots to: {display_path(output_file)}")
# 显示文字：行数：`{lob.height:,}`　列数：`{lob.width}`
print(f"Rows: {lob.height:,}  Columns: {lob.width}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **跟踪委托的剩余股数。** 新增 500 股后分别成交 100 和 200 股，簿中剩 200 股。最后的删除应移除这 200 股。若减去最初数量，该档将变负，错误会持续到交易时段结束。
# 2. **替换就是新委托。** `U` 停用一个引用号，再发出一个新号。若只在新增委托中解析引用，就会漏掉每个被替换的委托。前面的计数给出了这只证券当天受影响的比例。
# 3. **从当日开始处读取，从常规开盘时刻记录快照。** 二者时点不同，因为委托池必须见过后续消息将引用的盘前挂单。
# 4. **`C` 可报告簿上未展示的成交价。** 它自带 `execution_price`，记录实际成交价；应从原挂单价位扣除股数，因为委托展示在该处。`P` 成交从头到尾都未展示，相关订单从未进入可见簿，因而不会改变该簿。
# 5. **交叉报价衡量重建错误率。** 它在真实簿上不应出现，其占比直接检查重建质量，不能当作市场现象解读。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个场所。ITCH 记录路由到纳斯达克的交易活动，此簿不代表所有美国交易场所的综合报价。
# - 快照只保存最优档。委托池涵盖所有价位，但输出为最高买价、最低卖价及其挂单股数。
# - 隐藏流动性按定义不会显示在簿中，只能观察其成交（`P`）。
#
# <a id="next-steps"></a>
#
# ### 后续学习
#
# - **`03_itch_lob_analysis`**：价差动态、OFI 的预测力及流动性谱系。
# - **第 8 章**：用 LOB 指标做特征工程。
# - **第 19 章**：用深度与不平衡建立价格冲击模型。
#
# ---
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018)。*Trades, Quotes and Prices: Financial Markets Under the Microscope*（《交易、报价与价格：显微镜下的金融市场》）。Cambridge University Press。[https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
#
# - Gould, M. D., Porter, M. A., Williams, S., McDonald, M., Fenn, D. J., & Howison, S. D. (2013)。“Limit order books”（《限价订单簿》），*Quantitative Finance*, 13(11), 1709-1742。[https://doi.org/10.1080/14697688.2013.803148](https://doi.org/10.1080/14697688.2013.803148)
