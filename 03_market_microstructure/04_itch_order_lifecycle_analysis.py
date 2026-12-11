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
# <a id="order-lifecycle-analysis-from-submission-to-cancellation-or-execution"></a>
#
# # 委托生命周期：从提交到撤销或成交
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 跟踪纳斯达克每笔限价单从提交到首次终止事件（删除、部分撤单或替换）以及首次成交的过程，量化 ITCH 样本中撤销率与成交率的分布。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成后，你将能够：
#
# - 根据 ITCH 的新增（`A`/`F`）、删除（`D`）、部分撤单（`X`）、替换（`U`）及成交（`E`/`C`）消息重建委托生命周期。
# - 测量委托被撤销与发生过成交的比例，并解释两者为何相加不等于一。
# - 分别测量出现各类结果前委托存活多久，以同一尺度呈现从微秒到数小时的时间。
# - 区分样本结束时仍在簿上的委托和已经成交后又删除的委托，避免对结果重复计数。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.3《从原始消息到限价订单簿》中关于撤销率、撤销等待时间和成交等待时间的实证结果。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 下须有已解析的 ITCH 消息 Parquet，由 `01_itch_parser` 或 Rust 解析器生成。
# - 最后一节读取 `05_itch_trading_activity` 生成的已补充信息的 `E` 与 `C` Parquet 文件。若要在该节看到结果，先运行它。此前各节只需要已解析的消息。
#
# ---

# %% [markdown]
# <a id="what-an-orders-life-story-is-good-for"></a>
#
# ## 委托的生命周期能告诉我们什么
#
# 订单簿显示每个价位挂有多少股，却未告诉你会挂多久，而挂单寿命决定你是否来得及成交。一笔在一毫秒内报出又撤销的委托确实出现过，但较慢的参与者无法利用这笔流动性。
#
# 生命周期直接回答四个问题：
#
# | 问题 | 用生命周期衡量什么 |
# |---|---|
# | 我的被动委托会成交吗？ | 按数量与方向统计至少成交过一次的委托比例 |
# | 多久需要更新报价？ | 委托存续时间的分布 |
# | 订单流是否含有信息？ | 最终成交的委托停留时间较长还是较短 |
# | 跨越价差交易要付多少成本？ | 订单到达时，展示数量还剩多少 |

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 委托生命周期分析：跟踪限价单从提交到撤销或成交的过程。
"""Order Lifecycle Analysis — track limit orders from submission to cancellation or execution."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as ds
from itch_message_specs import MESSAGE_SPECS
from matplotlib.ticker import FuncFormatter

from data import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明的参数
#
# `SYMBOL` 指定要逐笔跟踪委托的那只股票。纳斯达克一个交易日有数亿条消息，单只活跃股票就有数百万条，因此逐笔委托分析只针对一只股票。最后一节将范围重新扩大到该交易场所全天的数据，每条消息只读取两列。
#
# `MAX_ORDERS` 限制按股票代码筛选后读取的行数。设为 `None` 时读取全部行，仓库中提交的运行结果采用的就是这一设置。初次试跑时，可以设一个较小的上限，以便沿相同的代码路径快速运行。

# %% tags=["parameters"]
SYMBOL = "AAPL"
MAX_ORDERS = None

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
OUTPUT_DIR = NASDAQ_ITCH_OUTPUT / "order_lifecycle"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 显示文字：输入目录（消息）：`{display_path(MESSAGE_DIR)}`
print(f"Input directory (messages):  {display_path(MESSAGE_DIR)}")
# 显示文字：输出目录（分析）：`{display_path(OUTPUT_DIR)}`
print(f"Output directory (analysis): {display_path(OUTPUT_DIR)}")
# 显示文字：分析证券：`{SYMBOL}`
print(f"Symbol under analysis: {SYMBOL}")

# %%
if not MESSAGE_DIR.exists():
    # 显示文字：找不到消息目录：`{display_path(MESSAGE_DIR)}`
    print(f"Message directory not found: {display_path(MESSAGE_DIR)}")
    # 显示文字：请先运行 01_itch_parser 解析 ITCH 数据。
    print("Run 01_itch_parser first to parse ITCH data.")
    available = []
else:
    available = sorted([d.name for d in MESSAGE_DIR.iterdir() if d.is_dir()])
    # 显示文字：可用消息类型：`{available}`
    print(f"\nAvailable message types: {available}")

# 检查是否有可供分析的消息数据
HAS_MESSAGE_DATA = len(available) > 0

if not HAS_MESSAGE_DATA:
    raise RuntimeError(
        "No parsed ITCH message data found.\n"
        "This notebook requires output from 01_itch_parser (full parse ~60min).\n"
        f"Expected directory: {MESSAGE_DIR}"
    )

# D、X、E、C 和 U 消息没有证券代码，仅有 R（股票目录）消息分配的数值 stock_locate。因此要先查出证券对应的编号。
r_dir = MESSAGE_DIR / "R"
if r_dir.exists():
    stock_directory = pl.scan_parquet(r_dir).collect()
    symbol_match = stock_directory.filter(pl.col("stock") == SYMBOL)
    if len(symbol_match) > 0:
        STOCK_LOCATE = symbol_match["stock_locate"][0]
        # 显示文字：分析证券：`{SYMBOL}`（stock_locate=`{STOCK_LOCATE}`）
        print(f"\nAnalyzing symbol: {SYMBOL} (stock_locate={STOCK_LOCATE})")
    else:
        raise ValueError(f"Symbol {SYMBOL} not found in R messages")
else:
    raise RuntimeError("R (Stock Directory) messages not found")


# %% [markdown]
# <a id="loading-one-symbols-messages"></a>
#
# ## 加载单只证券的消息
#
# 以下函数从 Parquet 文件读取不同类型的消息。


# %%
def _load_filtered_df(msg_dir, symbol, stock_locate, columns, limit):
    # 中文说明
    # 扫描 Parquet，应用 symbol/stock_locate 过滤条件，选取所需列并收集结果。
    """Scan parquet, apply symbol/stock_locate filter, select columns, and collect."""
    lf = pl.scan_parquet(msg_dir / "*.parquet")
    schema = lf.collect_schema()

    # 先筛选再收集，使谓词可下推到 Parquet 扫描，只读取匹配的行组。
    if "stock" in schema and symbol:
        lf = lf.filter(pl.col("stock") == symbol)
    elif "stock_locate" in schema and stock_locate is not None:
        lf = lf.filter(pl.col("stock_locate") == stock_locate)

    if columns:
        # 只选择实际存在的列
        available_cols = schema.names()
        valid_cols = [c for c in columns if c in available_cols]
        if valid_cols:
            lf = lf.select(valid_cols)

    # 先按证券筛选，再应用行数上限
    if limit:
        lf = lf.head(limit)

    return lf.collect()


# %% [markdown]
# <a id="post-process-message-dataframe"></a>
#
# ### 消息数据框的后处理
#
# 加载后检查时间戳的数据类型，并将 ITCH price4 格式的价格标准化。


# %%
def _postprocess_message_df(df, msg_type):
    # 中文说明
    # 校验时间戳类型，将 ITCH price4 价格格式标准化。
    """Validate timestamp dtypes and normalize ITCH price4 format."""
    # 检查时间戳类型，以确保时长计算正确
    if "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if not isinstance(ts_dtype, pl.Datetime):
            # 如果时间戳是整数（自午夜起的纳秒），则转换为时长
            if ts_dtype in (pl.Int64, pl.UInt64, pl.Int32, pl.UInt32):
                df = df.with_columns(
                    pl.duration(nanoseconds=pl.col("timestamp")).alias("timestamp")
                )
                # 显示文字：警告：`{msg_type}` 的时间戳由整数转换而来，假设单位为纳秒
                print(
                    f"  Warning: {msg_type} timestamps converted from integer (assumed nanoseconds)"
                )

    # ITCH 价格是隐含 4 位小数的整数，将 price4 除以 10000 换算为通常的价格单位
    price_cols = ["price", "execution_price"]
    for col in price_cols:
        if col in df.columns:
            # 经验判断：中位价格若 > 10000，假设尚未转换
            median_price = df.select(pl.col(col).median()).item()
            if median_price is not None and median_price > 10000:
                df = df.with_columns((pl.col(col) / 10000).alias(col))

    return df


# %% [markdown]
# <a id="load-message-type"></a>
#
# ### 加载指定消息类型
#
# 读取指定 ITCH 消息类型，并可按证券筛选、指定列。


# %%
def load_message_type(
    msg_type: str,
    columns: list | None = None,
    limit: int | None = None,
    symbol: str | None = None,
    stock_locate: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 用 Polars 从 Parquet 文件加载指定类型的消息。
    #
    # 参数：
    #     msg_type：消息类型码（A、D、E 等）。
    #     columns：可选，要读取的列名列表。
    #     limit：可选，读取行数上限，适合大文件。
    #     symbol：对含 'stock' 列的 A、F、P、R 消息按证券代码筛选。
    #     stock_locate：对 D、E、X、C、U 消息按 stock_locate 编号筛选。
    #
    # 返回值：
    #     含所需列的数据框，并检查时间戳是否为 Datetime 类型。
    #     若消息类型目录不存在，则返回空数据框。
    #
    # 说明：
    #     ITCH 消息类型使用不同的列：
    #     - A、F、P、R：含 'stock'，按证券代码过滤。
    #     - D、E、X、C、U：仅含 'stock_locate'，按 stock_locate 编号过滤。
    #     应始终按 symbol/stock_locate 筛选，避免读入全市场数据。
    """Load a specific message type from Parquet files using Polars.

    Args:
        msg_type: Message type code (A, D, E, etc.)
        columns: Optional list of columns to select
        limit: Optional row limit (useful with large files)
        symbol: Filter by stock symbol (for A, F, P, R messages with 'stock' column)
        stock_locate: Filter by stock_locate ID (for D, E, X, C, U messages)

    Returns:
        DataFrame with requested columns. Timestamps are validated to be Datetime type.
        Empty DataFrame if message type directory doesn't exist.

    Note:
        ITCH message types have different columns:
        - A, F, P, R: Have 'stock' column - filter by symbol
        - D, E, X, C, U: Only have 'stock_locate' - filter by stock_locate ID
        Always filter by symbol/stock_locate to avoid loading all market data.
    """
    msg_dir = MESSAGE_DIR / msg_type
    if not msg_dir.exists():
        return pl.DataFrame()

    # 未指定上限时使用 MAX_ORDERS
    if limit is None:
        limit = MAX_ORDERS

    # 若未指定，使用全局证券及定位码设置
    if symbol is None:
        symbol = SYMBOL
    if stock_locate is None:
        stock_locate = STOCK_LOCATE

    try:
        df = _load_filtered_df(msg_dir, symbol, stock_locate, columns, limit)
        return _postprocess_message_df(df, msg_type)
    except Exception as e:
        # 显示文字：加载 `{msg_type}` 出错：`{e}`
        print(f"Error loading {msg_type}: {e}")
        return pl.DataFrame()


# %% [markdown]
# <a id="count-messages-by-type"></a>
#
# ### 按类型统计消息数
#
# 跨所有 Parquet 分区汇总消息数。


# %%
def count_messages() -> dict[str, int]:
    # 中文说明
    # 按 ITCH 消息类型统计行数。
    #
    # 解析器为每种消息创建一个目录，其他 Notebook 会在旁边写入派生目录，因此只统计 ITCH 规范所定义的单字母目录名。
    """Count rows per ITCH message type.

    The parser writes one directory per message type, and other notebooks write derived
    directories beside them, so only the single-letter names the ITCH specification
    defines are counted.
    """
    counts = {}
    for path in MESSAGE_DIR.iterdir():
        if not path.is_dir() or path.name not in MESSAGE_SPECS:
            continue
        try:
            dset = ds.dataset(path.as_posix(), format="parquet")
            counts[path.name] = sum(f.metadata.num_rows for f in dset.get_fragments())
        except (OSError, ValueError):
            continue
    return counts


# %% [markdown]
# <a id="1-what-the-day-is-made-of"></a>
#
# ## 1. 观察一天的消息构成
#
# 跟踪单笔委托前先看全天消息构成。新增及删除量很大，时段事件仅寥寥几条，不同类型的数量横跨多个数量级，所以坐标轴用对数刻度。若用线性坐标，只看得清两个条形，其余十七个几乎看不见。

# %%
if HAS_MESSAGE_DATA:
    message_counts = count_messages()
    # 按计数从高到低排序
    message_counts = dict(sorted(message_counts.items(), key=lambda x: -x[1]))

    labelled = {f"{code}  {MESSAGE_SPECS[code]['name']}": n for code, n in message_counts.items()}

    fig, ax = plt.subplots(figsize=(10, 6))
    pd.Series(labelled).sort_values().plot.barh(ax=ax, color=COLORS["blue"])
    ax.set_xscale("log")
    # 显示文字：一个交易日内，各 ITCH 类型发布的消息数
    ax.set_title("Messages published per ITCH message type, one trading day")
    # 显示文字：消息数（对数刻度）
    ax.set_xlabel("Messages (log scale)")
    ax.set_ylabel("")
    # 显示文字：水平条形图中每种 ITCH 消息各占一行，标有字母代码与名称，数量最多的在上、最少的在下。横轴为消息数的对数刻度，从约一条到数亿条；最短者仅个位数，最长者横贯全图。
    show_with_alt(
        fig,
        "A horizontal bar chart with one bar per ITCH message type, each labelled with its letter code and name, sorted with the most numerous type at the top and the rarest at the bottom. The horizontal axis counts messages on a logarithmic scale spanning roughly one to several hundred million, so the shortest bars are single-digit counts and the longest run the full width.",
    )

    # 显示文字：各类型的消息数：
    print("Message counts:")
    for msg_type, count in message_counts.items():
        print(f"  {msg_type} {MESSAGE_SPECS[msg_type]['name']:<28}: {count:>12,}")

# %% [markdown]
# 对照图的两端：新增委托（`A`、`F`）与未成交而离开簿面的委托（`D`、`X`）占一端，成交（`E`、`C`）的数量则远低于它们。交易场所发布的报价活动远多于成交，后续将具体量化其差距。

# %% [markdown]
# <a id="2-what-the-orders-look-like"></a>
#
# ## 2. 委托呈现哪些特征
#
# 加载限价单提交记录（新增委托消息），了解委托特征。

# %%
# 加载并合并新增委托消息
if HAS_MESSAGE_DATA:
    # 读取新增委托，A 为匿名，F 提供参与者标识
    add_a = load_message_type("A")
    add_f = load_message_type("F")

    # 合并两种类型，使用 diagonal_relaxed 适应模式的差异
    if len(add_a) > 0 and len(add_f) > 0:
        limit_orders = pl.concat([add_a, add_f], how="diagonal_relaxed")
    elif len(add_a) > 0:
        limit_orders = add_a
    elif len(add_f) > 0:
        limit_orders = add_f
    else:
        limit_orders = pl.DataFrame()

    if len(limit_orders) > 0:
        # 重命名以统一列名
        rename_map = {
            "order_reference_number": "order",
            "buy_sell_indicator": "side",
            "timestamp": "submitted",
            "stock": "ticker",
        }
        for old, new in rename_map.items():
            if old in limit_orders.columns:
                limit_orders = limit_orders.rename({old: new})

        # 用 Polars 的 when/then 把买卖方向转成数值；先转字符串以兼容字节与字符串混用
        if "side" in limit_orders.columns:
            limit_orders = limit_orders.with_columns(pl.col("side").cast(pl.Utf8).alias("side_str"))
            limit_orders = limit_orders.with_columns(
                pl.when(pl.col("side_str") == "B")
                .then(1)
                .when(pl.col("side_str") == "S")
                .then(-1)
                .otherwise(0)
                .alias("side_num")
            )

        # 显示文字：已加载 `{len(limit_orders):,}` 笔限价单
        print(f"Loaded {len(limit_orders):,} limit orders")
        print(limit_orders.schema)

# %%
# 检查价格是否合理
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and "price" in limit_orders.columns:
    price_stats = limit_orders.select(
        [
            pl.col("price").min().alias("min"),
            pl.col("price").median().alias("median"),
            pl.col("price").max().alias("max"),
        ]
    ).row(0, named=True)
    # 显示文字：价格合理性检查（应为合理的美元价格）：
    print("Price sanity check (should be plausible dollar values):")
    # 显示文字：最低：$`{price_stats['min']:.2f}`，中位：$`{price_stats['median']:.2f}`，最高：$`{price_stats['max']:.2f}`
    print(
        f"  Min: ${price_stats['min']:.2f}, Median: ${price_stats['median']:.2f}, Max: ${price_stats['max']:.2f}"
    )

    # 若价格看起来仍是按比例编码的整数，则发出警告（ITCH 价格通常按 1/10000 的比例换算为美元）。
    if price_stats["median"] > 100000:
        # 显示文字：警告：价格看起来仍是按比例编码的整数，并非美元！
        print("  WARNING: Prices appear to be scaled integers, not dollars!")
        # 显示文字：请检查 ITCH 解析器是否正确转换了价格。
        print("  Check that the ITCH parser normalizes prices correctly.")

# %% [markdown]
# <a id="how-large-a-typical-order-is"></a>
#
# ### 典型委托的规模

# %%
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and "shares" in limit_orders.columns:
    # 最常见的委托规模
    order_sizes = (
        limit_orders.group_by(["shares", "side_num"])
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum()).alias("proportion"))
        .sort("count", descending=True)
    )

    # 显示文字：出现频率最高的 10 种委托规模：
    print("Top 10 Most Common Order Sizes:")
    top_10 = order_sizes.head(10)
    for row in top_10.iter_rows(named=True):
        # 显示文字：`{row['shares']:>8,.0f}` 股（方向=`{row['side_num']:>2}`）：`{row['proportion']:.2%}`
        print(
            f"  {row['shares']:>8,.0f} shares (side={row['side_num']:>2}): {row['proportion']:.2%}"
        )

    # 绘制分布，转为 pandas 后生成透视表
    order_sizes_pd = order_sizes.to_pandas()
    size_by_side = order_sizes_pd.pivot_table(
        index="shares", columns="side_num", values="proportion", aggfunc="sum"
    ).rename(columns={1: "Buy", -1: "Sell"})

    fig, ax = plt.subplots(figsize=(10, 5))
    size_by_side.nlargest(15, "Buy").sort_values("Buy").plot.barh(
        ax=ax, color={"Buy": COLORS["positive"], "Sell": COLORS["negative"]}
    )
    # 显示文字：`{SYMBOL}`：按买卖方向统计最常见的十五种委托规模
    ax.set_title(f"{SYMBOL}: the fifteen most common order sizes, by side")
    # 显示文字：占该侧委托笔数的比例
    ax.set_xlabel("Share of orders")
    # 显示文字：委托规模（股）
    ax.set_ylabel("Order size (shares)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
    ax.legend(title="Side")
    # 显示文字：水平条形图中每种委托规模有一对柱，绿色为买、红色为卖，最常见规模排在顶部。横轴为该规模占该侧委托数的百分比；纵轴列出股数。
    show_with_alt(
        fig,
        "A horizontal bar chart with one pair of bars per order size, green for buys and red for sells, sorted so the most common size is at the top. The horizontal axis is the share of that side's orders, formatted as a percentage; the vertical axis lists the order sizes in shares.",
    )

# %% [markdown]
# 图中有两点值得留意。通常有一种规模单独占很大比例：一百股是美股交易传统上的整手单位，至今也是常见默认委托量。其他规模既有整手也有零散股数，零股十分常见，因此可见簿并非由整齐的交易块组成。
#
# 应在每种规模上比较红柱与绿柱。如果买卖两侧常用同样的规模，委托量多半反映市场惯例，而非方向信号。

# %% [markdown]
# <a id="where-the-dollars-are"></a>
#
# ### 委托金额集中在哪里

# %%
if (
    HAS_MESSAGE_DATA
    and len(limit_orders) > 0
    and "price" in limit_orders.columns
    and "shares" in limit_orders.columns
):
    # 计算每笔委托的美元金额
    limit_orders = limit_orders.with_columns(
        (pl.col("shares").cast(pl.Float64) * pl.col("price").cast(pl.Float64)).alias("value")
    )

    # 按委托规模统计金额贡献
    value_by_size = limit_orders.group_by(["shares", "side_num"]).agg(
        pl.col("value").sum().alias("total_value")
    )

    total_value = value_by_size.select(pl.col("total_value").sum()).item()
    value_by_size = value_by_size.with_columns(
        (pl.col("total_value") / total_value).alias("value_share")
    )

    # 转为 pandas 后绘制透视图
    value_by_size_pd = value_by_size.to_pandas()
    value_pivot = value_by_size_pd.pivot_table(
        index="shares", columns="side_num", values="value_share", aggfunc="sum"
    ).rename(columns={1: "Buy", -1: "Sell"})

    fig, ax = plt.subplots(figsize=(10, 5))
    value_pivot.nlargest(10, "Buy").sort_values("Buy").plot.barh(
        ax=ax, color={"Buy": COLORS["positive"], "Sell": COLORS["negative"]}
    )
    # 显示文字：`{SYMBOL}`：不同委托规模占申报美元总额的比例
    ax.set_title(f"{SYMBOL}: share of submitted dollar value by order size")
    # 显示文字：占委托美元总额的比例
    ax.set_xlabel("Share of total dollar value")
    # 显示文字：委托规模（股）
    ax.set_ylabel("Order size (shares)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
    ax.legend(title="Side")
    # 显示文字：水平条形图中，每种委托规模对应一对条形，绿色表示买单，红色表示卖单。条形显示该规模、该方向的委托金额占全部委托申报美元总额的比例，而非委托笔数占比。纵轴列出委托规模，横轴以百分比表示。
    show_with_alt(
        fig,
        "A horizontal bar chart with one pair of bars per order size, green for buys and red for sells, showing each size's share of the total dollar value submitted rather than its share of the order count. Sizes run down the vertical axis and the horizontal axis is a percentage.",
    )

# %% [markdown]
# <a id="3-orders-that-leave-without-trading"></a>
#
# ## 3. 未成交便从簿上离开的委托
#
# 现代市场的撤单率极高，下面加以量化。
#
# <a id="methodology-note"></a>
#
# ### 方法说明
#
# ITCH 通过多种消息结束或变更委托：
#
# - **D（删除）**：整笔撤销，撤走流动性。
# - **X（撤销）**：部分撤单，减少委托量。
# - **U（替换）**：撤销原委托并创建新单，相当于更新报价。
#
# 本分析采用以下口径：
#
# - 对每笔委托跟踪**到首次终止事件的时间**，不重复统计后续所有事件。
# - 替换（U）终止原委托，同时创建替代委托。
# - 一笔委托可以有多个事件，如先部分撤销再删除。
# - 时长统计使用**首个事件时间戳**。

# %%
# 加载终止事件消息（删除、撤销、替换）
orders_with_cancel = None
orders_with_exec = None
cancelled_orders_df = None
executed_orders_df = None
termination_by_type = None

if HAS_MESSAGE_DATA and len(limit_orders) > 0:
    delete_msgs = load_message_type("D", columns=["order_reference_number", "timestamp"])
    cancel_msgs = load_message_type("X", columns=["order_reference_number", "timestamp"])
    replace_msgs = load_message_type("U", columns=["original_order_reference_number", "timestamp"])

    # 统一各种终止事件的字段
    termination_events = []

    if len(delete_msgs) > 0:
        delete_msgs = delete_msgs.rename(
            {"order_reference_number": "order", "timestamp": "terminated"}
        ).with_columns(pl.lit("delete").alias("termination_type"))
        termination_events.append(delete_msgs.select(["order", "terminated", "termination_type"]))

    if len(cancel_msgs) > 0:
        cancel_msgs = cancel_msgs.rename(
            {"order_reference_number": "order", "timestamp": "terminated"}
        ).with_columns(pl.lit("cancel").alias("termination_type"))
        termination_events.append(cancel_msgs.select(["order", "terminated", "termination_type"]))

    if len(replace_msgs) > 0:
        replace_msgs = replace_msgs.rename(
            {"original_order_reference_number": "order", "timestamp": "terminated"}
        ).with_columns(pl.lit("replace").alias("termination_type"))
        termination_events.append(replace_msgs.select(["order", "terminated", "termination_type"]))

# %%
# 每笔委托只保留首个终止事件，再与限价单关联
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and termination_events:
    all_terminations = pl.concat(termination_events)
    # 显示文字：终止事件总数：`{len(all_terminations):,}`
    print(f"Total termination events: {len(all_terminations):,}")

    # 一笔委托可能被多条终止消息引用，只保留最早一条。若每条都计数，被修改次数越多的委托就会获得越大权重。
    first_termination = (
        all_terminations.sort("terminated")
        .group_by("order")
        .agg(
            [
                pl.col("terminated").first().alias("cancelled"),
                pl.col("termination_type").first().alias("termination_type"),
            ]
        )
    )

    # 显示文字：出现终止事件的不同委托数：`{len(first_termination):,}`
    print(f"Unique orders with termination: {len(first_termination):,}")

    # 统计不同终止方式
    termination_by_type = (
        first_termination.group_by("termination_type")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    # 显示文字：终止方式分解（每笔委托的首个事件）：
    print("\nTermination breakdown (first event per order):")
    for row in termination_by_type.iter_rows(named=True):
        print(f"  {row['termination_type']:>10}: {row['count']:>12,}")

    # 与限价单关联，得到生命周期
    orders_with_cancel = limit_orders.join(first_termination, on="order", how="left")
    # 显示文字：有终止事件数据的委托数：`{len(orders_with_cancel):,}`
    print(f"\nOrders with termination data: {len(orders_with_cancel):,}")

# %% [markdown]
# <a id="how-often-an-order-is-terminated"></a>
#
# ### 委托多常出现终止事件

# %%
if HAS_MESSAGE_DATA and orders_with_cancel is not None and len(orders_with_cancel) > 0:
    # 根据每笔委托的首个事件计算终止率
    total_orders = orders_with_cancel.select(pl.col("order").n_unique()).item()
    terminated_orders = (
        orders_with_cancel.filter(pl.col("cancelled").is_not_null())
        .select(pl.col("order").n_unique())
        .item()
    )

    termination_rate = terminated_orders / total_orders
    remaining = total_orders - terminated_orders

    print("=" * 50)
    print("ORDER TERMINATION ANALYSIS")
    print("=" * 50)
    # 显示文字：不同委托总数：`{total_orders:>12,}`
    print(f"Total unique orders:     {total_orders:>12,}")
    # 显示文字：已终止委托：`{terminated_orders:>12,}`
    print(f"Orders terminated:       {terminated_orders:>12,}")
    # 显示文字：（删除／部分撤销／替换）
    print("  (delete/cancel/replace)")
    # 显示文字：仍有效或结局未知：`{remaining:>12,}`
    print(f"Still live or unknown:   {remaining:>12,}")
    # 显示文字：终止率：`{termination_rate:>12.1%}`
    print(f"Termination rate:        {termination_rate:>12.1%}")
    print("=" * 50)

    # 显示文字：“已终止”按首次引用该委托的删除、部分撤销或替换事件计数。
    print("'Terminated' counts the first Delete, Cancel or Replace to name the order.")
    # 显示文字：“仍有效或未知”包括样本内没有终止消息的委托，其中有些已成交；第 5 节将它们进一步区分。
    print(
        "'Still live or unknown' holds orders with no termination message in the sample, "
        "including ones that executed; Section 5 separates those."
    )

# %% [markdown]
# 读这个比例时要分清三种事件：`D` 全部撤走，`X` 减量，`U` 停用旧引用号并重发新号，从而修改价格或数量。只有第一种是日常意义上的全部撤单。
#
# 这也不等于“从未成交”。一笔委托可先部分成交再删除，会同时计入这里的终止率和后面的成交率。第 5 节将每笔委托归入唯一类别。
#
# 终止率高体现的是低成本、连续的报价活动。挂单是一项持续有效的要约，当其依据的行情变化，发送方可以重新定价；在这套行情协议中，重新定价意味着停用一笔单、再发另一笔。

# %% [markdown]
# <a id="how-long-an-order-lives-before-it-is-terminated"></a>
#
# ### 首次终止前的存续时间
#
# 此处终止指首条引用该委托的 `D`、`X` 或 `U`。之前已有部分成交的委托仍纳入统计。
#
# 使用纳秒差计算存续时间。大量委托不足一秒，若采用整秒函数都会被记为零。这里的中位数、分位数表和两张直方图都关注亚秒区间，截断时长正好会抹去要研究的部分。


# %%
# 计算直至撤销的时间统计
if HAS_MESSAGE_DATA and orders_with_cancel is not None:
    cancelled_orders_df = orders_with_cancel.filter(pl.col("cancelled").is_not_null())

    if len(cancelled_orders_df) > 0:
        cancelled_orders_df = cancelled_orders_df.with_columns(
            ((pl.col("cancelled") - pl.col("submitted")).dt.total_nanoseconds() / 1e9).alias(
                "cancel_time"
            )
        )

        cancel_time_stats = cancelled_orders_df.select(
            [
                pl.col("cancel_time").count().alias("count"),
                pl.col("cancel_time").mean().alias("mean"),
                pl.col("cancel_time").std().alias("std"),
                pl.col("cancel_time").min().alias("min"),
                pl.col("cancel_time").quantile(0.1).alias("10%"),
                pl.col("cancel_time").quantile(0.25).alias("25%"),
                pl.col("cancel_time").quantile(0.5).alias("50%"),
                pl.col("cancel_time").quantile(0.75).alias("75%"),
                pl.col("cancel_time").quantile(0.9).alias("90%"),
                pl.col("cancel_time").quantile(0.95).alias("95%"),
                pl.col("cancel_time").quantile(0.99).alias("99%"),
                pl.col("cancel_time").max().alias("max"),
            ]
        ).row(0, named=True)

        # 显示文字：撤销等待时间（秒）：
        print("Time to Cancellation (seconds):")
        print("-" * 40)
        for stat, value in cancel_time_stats.items():
            print(f"{stat:>10}: {value:>12.4f}")

# %% [markdown]
# 委托寿命从几微秒到整个交易时段不等，因此直方图的时间轴用对数刻度。在线性轴上，几乎所有委托都挤入第一格，其余各格为空，难以辨认分布形态。

# %%
if HAS_MESSAGE_DATA and cancelled_orders_df is not None and len(cancelled_orders_df) > 0:
    lifetimes = cancelled_orders_df.filter(pl.col("cancel_time") > 0)["cancel_time"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5))
    if len(lifetimes):
        edges = np.logspace(np.log10(lifetimes.min()), np.log10(lifetimes.max()), 41)
        ax.hist(lifetimes, bins=edges, edgecolor="none", alpha=0.8, color=COLORS["slate"])
        ax.set_xscale("log")
        median_life = float(np.median(lifetimes))
        # 显示文字：图中委托的中位数：`{median_life:.4g}` 秒
        ax.axvline(
            median_life,
            color="red",
            linestyle="--",
            label=f"Median of the plotted orders: {median_life:.4g} s",
        )
        ax.legend()
    # 显示文字：`{SYMBOL}`：从提交到首次终止的时间
    ax.set_title(f"{SYMBOL}: time from submission to first termination")
    # 显示文字：秒（对数刻度）
    ax.set_xlabel("Seconds (log scale)")
    # 显示文字：委托数
    ax.set_ylabel("Number of orders")
    # 显示文字：委托寿命直方图的横轴使用对数刻度，从远小于一毫秒延伸到完整交易时段。竖虚线标记图中委托的中位数，并以秒标出其值；纵轴为委托数。
    show_with_alt(
        fig,
        "A histogram of order lifetimes on a logarithmic horizontal axis running from well under a millisecond to the length of a trading session. A dashed vertical line marks the median of the plotted orders and is labelled with its value in seconds. The vertical axis counts orders.",
    )

    n_cancelled = len(cancelled_orders_df)
    for label, cutoff in (("1 millisecond", 0.001), ("1 second", 1.0), ("10 seconds", 10.0)):
        share = cancelled_orders_df.filter(pl.col("cancel_time") < cutoff).height / n_cancelled
        # 显示文字：在 `{label}` 内终止：`{share:.1%}`
        print(f"Terminated within {label}: {share:.1%}")
    zero_length = cancelled_orders_df.filter(pl.col("cancel_time") <= 0).height
    # 显示文字：寿命非正的委托（不纳入对数图）：`{n_cancelled:,}` 笔中有 `{zero_length:,}` 笔
    print(
        f"Orders with a non-positive lifetime (excluded from the log-scaled figure): "
        f"{zero_length:,} of {n_cancelled:,}"
    )

# %% [markdown]
# <a id="4-the-orders-that-trade"></a>
#
# ## 4. 发生过成交的委托
#
# 两种消息报告成交：`E` 按委托的展示价格成交；`C` 按不同的价格成交，用来报告隐藏成交或价格改善。两者都引用一笔委托，同一委托分批成交时可能被引用多次，因此先合并两条消息流，再按委托保留首笔成交。
#
# 采用首笔成交使“成交等待时间”有明确口径：它指开始成交前等了多久，不是整笔单完成所需的时间。

# %%
if HAS_MESSAGE_DATA and len(limit_orders) > 0:
    exec_e = load_message_type("E", columns=["order_reference_number", "timestamp"])
    exec_c = load_message_type("C", columns=["order_reference_number", "timestamp"])

    executions = []
    if len(exec_e) > 0:
        exec_e = exec_e.rename({"order_reference_number": "order", "timestamp": "executed"})
        executions.append(exec_e.select(["order", "executed"]))

    if len(exec_c) > 0:
        exec_c = exec_c.rename({"order_reference_number": "order", "timestamp": "executed"})
        executions.append(exec_c.select(["order", "executed"]))

    if executions:
        all_executions = pl.concat(executions)

        # 显示文字：成交事件总数：`{len(all_executions):,}`
        print(f"Total execution events: {len(all_executions):,}")

        # 一笔委托可分批成交，只取最早一次。
        first_execution = (
            all_executions.sort("executed")
            .group_by("order")
            .agg(pl.col("executed").first().alias("executed"))
        )

        # 显示文字：发生过成交的不同委托数：`{len(first_execution):,}`
        print(f"Unique orders with execution: {len(first_execution):,}")

        # 用每笔委托的首次成交记录与限价单关联
        orders_with_exec = limit_orders.join(first_execution, on="order", how="left")

# %% [markdown]
# <a id="how-often-an-order-fills"></a>
#
# ### 委托多常成交

# %%
if HAS_MESSAGE_DATA and orders_with_exec is not None and len(orders_with_exec) > 0:
    # 计算成交率
    total_orders = orders_with_exec.select(pl.col("order").n_unique()).item()
    executed_orders = (
        orders_with_exec.filter(pl.col("executed").is_not_null())
        .select(pl.col("order").n_unique())
        .item()
    )

    exec_rate = executed_orders / total_orders

    print("=" * 50)
    print("EXECUTION RATE ANALYSIS")
    print("=" * 50)
    # 显示文字：不同委托总数：`{total_orders:>12,}`
    print(f"Total unique orders:     {total_orders:>12,}")
    # 显示文字：成交过的委托：`{executed_orders:>12,}`
    print(f"Orders executed:         {executed_orders:>12,}")
    # 显示文字：成交率：`{exec_rate:>12.1%}`
    print(f"Execution rate:          {exec_rate:>12.1%}")
    print("=" * 50)

# %% [markdown]
# <a id="how-long-a-fill-takes-to-arrive"></a>
#
# ### 等到首次成交需要多久

# %%
if HAS_MESSAGE_DATA and orders_with_exec is not None:
    # 计算从提交到成交的时间
    executed_orders_df = orders_with_exec.filter(pl.col("executed").is_not_null())

    if len(executed_orders_df) > 0:
        executed_orders_df = executed_orders_df.with_columns(
            ((pl.col("executed") - pl.col("submitted")).dt.total_nanoseconds() / 1e9).alias(
                "exec_time"
            )
        )

        # 汇总统计
        exec_time_stats = executed_orders_df.select(
            [
                pl.col("exec_time").count().alias("count"),
                pl.col("exec_time").mean().alias("mean"),
                pl.col("exec_time").std().alias("std"),
                pl.col("exec_time").min().alias("min"),
                pl.col("exec_time").quantile(0.1).alias("10%"),
                pl.col("exec_time").quantile(0.25).alias("25%"),
                pl.col("exec_time").quantile(0.5).alias("50%"),
                pl.col("exec_time").quantile(0.75).alias("75%"),
                pl.col("exec_time").quantile(0.9).alias("90%"),
                pl.col("exec_time").quantile(0.95).alias("95%"),
                pl.col("exec_time").quantile(0.99).alias("99%"),
                pl.col("exec_time").max().alias("max"),
            ]
        ).row(0, named=True)

        # 显示文字：成交等待时间（秒）：
        print("Time to Execution (seconds):")
        print("-" * 40)
        for stat, value in exec_time_stats.items():
            print(f"{stat:>10}: {value:>12.4f}")

# %% [markdown]
# <a id="5-one-outcome-per-order"></a>
#
# ## 5. 每笔委托只归入一种结果
#
# **注意**：成交与终止不是互斥事件。一笔委托可以先部分成交再撤销。这里统一分类各笔委托的结果。

# %%
unified = None

if (
    HAS_MESSAGE_DATA
    and orders_with_cancel is not None
    and orders_with_exec is not None
    and len(limit_orders) > 0
):
    # 从全部委托出发，建立统一结果表
    unified = limit_orders.select(["order"]).unique()

    # 增加成交标志
    executed_orders_set = (
        orders_with_exec.filter(pl.col("executed").is_not_null()).select("order").unique()
    )
    # 通过 implode 将 Series 合成一个集合做成员检验。直接传入会使 polars 无法明确意图，并在渲染结果中发出弃用提示。
    unified = unified.with_columns(
        pl.col("order").is_in(executed_orders_set["order"].implode()).alias("has_execution")
    )

    # 添加终止标志
    terminated_orders_set = (
        orders_with_cancel.filter(pl.col("cancelled").is_not_null()).select("order").unique()
    )
    unified = unified.with_columns(
        pl.col("order").is_in(terminated_orders_set["order"].implode()).alias("has_termination")
    )

    # 建立互斥的结果类别
    unified = unified.with_columns(
        pl.when(pl.col("has_execution") & pl.col("has_termination"))
        .then(pl.lit("Executed then Terminated"))
        .when(pl.col("has_execution") & ~pl.col("has_termination"))
        .then(pl.lit("Executed Only"))
        .when(~pl.col("has_execution") & pl.col("has_termination"))
        .then(pl.lit("Terminated Only"))
        .otherwise(pl.lit("Still Live/Unknown"))
        .alias("outcome")
    )

# %%
if unified is not None:
    # 计算各结果的统计量
    outcome_stats = (
        unified.group_by("outcome")
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum()).alias("rate"))
        .sort("count", descending=True)
    )

    print("=" * 60)
    print("UNIFIED ORDER OUTCOME CLASSIFICATION")
    print("=" * 60)
    total_unified = unified.shape[0]
    # 显示文字：不同委托总数：`{total_unified:,}`
    print(f"Total unique orders: {total_unified:,}")
    print("-" * 60)
    for row in outcome_stats.iter_rows(named=True):
        print(f"  {row['outcome']:<25}: {row['count']:>10,} ({row['rate']:>6.1%})")
    print("=" * 60)
    # 显示文字：注：“成交后终止”指部分成交，随后撤销或删除。
    print("\nNote: 'Executed then Terminated' means partial fill then cancel/delete.")
    # 显示文字：通过互斥分类统一核对成交率和终止率。
    print("This reconciles execution and termination rates into exclusive categories.")

# %% [markdown]
# <a id="6-which-happens-sooner-a-withdrawal-or-a-fill"></a>
#
# ## 6. 撤回和成交，哪一种更快发生

# %%
if (
    HAS_MESSAGE_DATA
    and cancelled_orders_df is not None
    and len(cancelled_orders_df) > 0
    and executed_orders_df is not None
    and len(executed_orders_df) > 0
):
    # 建立对照表
    # 显示文字：时间比较：撤销与成交（秒）
    print("Time Comparison: Cancellations vs. Executions (seconds)")
    print("=" * 60)
    print(f"{'Statistic':<15} {'Cancellations':>15} {'Executions':>15}")
    print("-" * 60)
    for stat in ["10%", "25%", "50%", "75%", "90%"]:
        cancel_val = cancel_time_stats.get(stat, 0)
        exec_val = exec_time_stats.get(stat, 0)
        print(f"{stat:<15} {cancel_val:>15.4f} {exec_val:>15.4f}")

# %%
if (
    HAS_MESSAGE_DATA
    and cancelled_orders_df is not None
    and len(cancelled_orders_df) > 0
    and executed_orders_df is not None
    and len(executed_orders_df) > 0
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax, frame, column, colour, label in (
        (
            axes[0],
            cancelled_orders_df,
            "cancel_time",
            COLORS["negative"],
            "termination",
        ),
        (
            axes[1],
            executed_orders_df,
            "exec_time",
            COLORS["positive"],
            "execution",
        ),
    ):
        values = frame.filter(pl.col(column) > 0)[column].to_numpy()
        if len(values):
            edges = np.logspace(np.log10(values.min()), np.log10(values.max()), 41)
            ax.hist(values, bins=edges, alpha=0.8, color=colour, edgecolor="none")
            ax.set_xscale("log")
        # 显示文字：从提交到 `{label}` 的时间
        ax.set_title(f"Time from submission to {label}")
        # 显示文字：秒（对数刻度）
        ax.set_xlabel("Seconds (log scale)")
        # 显示文字：委托数
        ax.set_ylabel("Number of orders")

    # 显示文字：并列的两张直方图均以对数秒数为横轴，范围从远低于一毫秒到整个交易时段。左图为红色，统计委托终止前的寿命；右图为绿色，统计首笔成交前的寿命。两图纵轴各自缩放。
    show_with_alt(
        fig,
        "Two histograms side by side, each on a logarithmic seconds axis running from well under a millisecond to the length of a session. The left panel, in red, counts orders by how long they lived before being terminated; the right, in green, counts orders by how long they lived before their first execution. The two panels have independent vertical scales.",
    )

# %% [markdown]
# <a id="7-what-the-fills-looked-like"></a>
#
# ## 7. 成交的特征
#
# `E` 或 `C` 消息给出委托号和数量，没有买卖方向或原始限价。要判断成交方向、对比成交价与委托方要求的价格，就须回连创建该委托的新增消息。`05_itch_trading_activity` 已完成关联并保存，因此本节读取其输出。若缺少该结果，本节不会输出，其他部分不受影响。

# %%
# 在扫描阶段按 stock_locate 筛选，因为补充完字段的文件覆盖整个交易场所。
ENRICHED_DIR = NASDAQ_ITCH_OUTPUT / "enriched"

if ENRICHED_DIR.exists():
    enriched_e = None
    enriched_c = None

    e_file = ENRICHED_DIR / "E.parquet"
    c_file = ENRICHED_DIR / "C.parquet"

    # 按 stock_locate 过滤，以免全天数据引起内存耗尽
    if e_file.exists():
        lf = pl.scan_parquet(e_file)
        if "stock_locate" in lf.collect_schema().names():
            lf = lf.filter(pl.col("stock_locate") == STOCK_LOCATE)
        enriched_e = lf.collect()
        # 显示文字：已为 `{SYMBOL}` 加载 `{len(enriched_e):,}` 条补充字段后的 E 消息
        print(f"Loaded {len(enriched_e):,} enriched E messages for {SYMBOL}")

    if c_file.exists():
        lf = pl.scan_parquet(c_file)
        if "stock_locate" in lf.collect_schema().names():
            lf = lf.filter(pl.col("stock_locate") == STOCK_LOCATE)
        enriched_c = lf.collect()
        # 显示文字：已为 `{SYMBOL}` 加载 `{len(enriched_c):,}` 条补充字段后的 C 消息
        print(f"Loaded {len(enriched_c):,} enriched C messages for {SYMBOL}")
else:
    # 显示文字：在 `{display_path(ENRICHED_DIR)}` 未找到补充过字段的数据
    print(f"Enriched data not found at {display_path(ENRICHED_DIR)}")
    # 显示文字：请先运行 05_itch_trading_activity 生成补充字段后的 E/C/X Parquet。
    print("Run 05_itch_trading_activity first to generate the enriched E/C/X parquets.")
    enriched_e = None
    enriched_c = None

# %%
# 按方向区分买入和卖出成交
if enriched_e is not None and "side" in enriched_e.columns:
    side_summary = (
        enriched_e.filter(pl.col("side").is_not_null())
        .group_by("side")
        .agg(
            pl.col("executed_shares").sum().alias("total_shares"),
            pl.len().alias("execution_count"),
        )
    )

    # 显示文字：=== 按买卖方向汇总成交（E 消息） ===
    print("\n=== Execution Summary by Side (E messages) ===")
    print(side_summary)

    if len(side_summary) > 0:
        total_exec = side_summary.select(pl.col("execution_count").sum()).item()
        buy_rows = side_summary.filter(pl.col("side") == "B")
        sell_rows = side_summary.filter(pl.col("side") == "S")
        buy_count = buy_rows["execution_count"].item() if len(buy_rows) > 0 else 0
        sell_count = sell_rows["execution_count"].item() if len(sell_rows) > 0 else 0

        # 显示文字：买入成交：`{buy_count:>10,}`（`{buy_count / total_exec:.1%}`）
        print(f"\nBuy executions:  {buy_count:>10,} ({buy_count / total_exec:.1%})")
        # 显示文字：卖出成交：`{sell_count:>10,}`（`{sell_count / total_exec:.1%}`）
        print(f"Sell executions: {sell_count:>10,} ({sell_count / total_exec:.1%})")
    else:
        # 显示文字：没有附方向信息的成交。
        print("  No executions with side information available.")

# %%
# 分析价格改善，仅使用 C 消息
if enriched_c is not None and "price_improvement_raw" in enriched_c.columns:
    # 筛选可用于分析价格改善的有效数据
    valid_pi = enriched_c.filter(
        pl.col("price_improvement_raw").is_not_null() & pl.col("side").is_not_null()
    )

    if len(valid_pi) > 0:
        # 显示文字：=== 价格改善分析（C 消息） ===
        print("\n=== Price Improvement Analysis (C messages) ===")
        # 显示文字：注：C 消息的成交价不同于委托的限价。
        print("Note: C messages are executions at a DIFFERENT price than the order's limit.")
        # 显示文字：这通常发生在隐藏委托或冰山委托中。
        print("Typically for hidden/iceberg orders.")

        # 分买卖分析。买单的 price_improvement_raw 为负表示更有利，即支付价低于限价；卖单的 price_improvement_raw 为正表示更有利，即收入高于限价。
        for side_label, side_code, better_sign in [
            ("Buy", "B", "negative"),
            ("Sell", "S", "positive"),
        ]:
            side_data = valid_pi.filter(pl.col("side") == side_code)
            if len(side_data) == 0:
                continue

            pi = side_data["price_improvement_raw"]
            mean_pi = pi.mean()
            median_pi = pi.median()

            # 从 4 位小数的价格单位换算为美元
            mean_pi_dollars = mean_pi / 10000
            median_pi_dollars = median_pi / 10000

            # 分别计算优于与劣于限价的笔数
            if side_code == "B":
                improved = side_data.filter(pl.col("price_improvement_raw") < 0).height
                worse = side_data.filter(pl.col("price_improvement_raw") > 0).height
            else:
                improved = side_data.filter(pl.col("price_improvement_raw") > 0).height
                worse = side_data.filter(pl.col("price_improvement_raw") < 0).height
            same = side_data.filter(pl.col("price_improvement_raw") == 0).height

            # 显示文字：`{side_label}` 委托（`{len(side_data):,}` 笔成交）：
            print(f"\n{side_label} Orders ({len(side_data):,} executions):")
            # 显示文字：平均价差：$`{mean_pi_dollars:>8.4f}`
            print(f"  Mean price diff:   ${mean_pi_dollars:>8.4f}")
            # 显示文字：价差中位数：$`{median_pi_dollars:>8.4f}`
            print(f"  Median price diff: ${median_pi_dollars:>8.4f}")
            # 显示文字：优于限价：`{improved:>8,}`（`{improved / len(side_data):.1%}`）
            print(f"  Better than limit: {improved:>8,} ({improved / len(side_data):.1%})")
            # 显示文字：等于限价：`{same:>8,}`（`{same / len(side_data):.1%}`）
            print(f"  At limit price:    {same:>8,} ({same / len(side_data):.1%})")
            # 显示文字：劣于限价：`{worse:>8,}`（`{worse / len(side_data):.1%}`）
            print(f"  Worse than limit:  {worse:>8,} ({worse / len(side_data):.1%})")

# %% [markdown]
# <a id="how-to-read-those-two-tables"></a>
#
# ### 怎样阅读这两张表
#
# 按方向计数可看出当日成交是否偏向一侧。笔数与股数可能给出不同结论：两侧笔数接近、成交量却明显偏向一侧，说明两侧成交规模不同，方向性订单流被拆单执行时就可能如此。
#
# 价格改善表将每次 `C` 成交与原委托的限价对比。`C` 本就用于报告偏离展示价格的成交，因此应关心差值是否有利于发送方：买入时付得更少，卖出时收到更多。表中分别列出优于、等于和劣于限价的成交，这能区分多种结果并存与统一偏移，单看均值做不到。

# %% [markdown]
# <a id="8-two-narrower-timings-across-the-whole-venue"></a>
#
# ## 8. 整个交易场所内两项口径较窄的时长统计
#
# 此前的分析只跟踪一只证券。对于该交易场所当天收到的每笔委托，都可以计算两种时长，因为只需读取三列：委托引用号和两个时间戳。只扫描这三列，内存就够用。
#
# 并排比较时，要注意这两项时长与前文的定义不同。本次统计以首次 `D` 删除作为委托寿命的终点，单只证券的分析则以 `D`、`X`、`U` 中最先出现的事件为终点。本次统计以首次 `E` 作为首次成交，单只证券的分析还计入 `C`。因此，对于被替换而未被删除的委托，或首次通过 `C` 成交的委托，这里可能没有相应的时长记录，也可能要算到较晚的事件才结束。这里的两项指标是该场所所有证券从提交委托到删除、从提交委托到首次 `E` 成交的时间。前面的统计只覆盖一只证券，但纳入的事件类型更多。
#
# 缩窄口径是有意为之。`D` 和 `E` 是行情数据流中数量最多的两类消息。正是把统计范围限于这两类事件，才使本次扫描能够在不按证券筛选的情况下处理数亿笔委托。

# %%
if HAS_MESSAGE_DATA:
    # 显示文字：正在加载全场所委托数据（A+F、D、E 消息）……
    print("Loading venue-wide order data (A+F, D, E messages)...")
    started = perf_counter()

    # 全部新增委托（A + F），不筛证券。与第 2 节相同，哪类存在就纳入哪类；完整时段同时包含两类，部分数据未必如此。
    venue_add_scans = [
        pl.scan_parquet(MESSAGE_DIR / code / "*.parquet").select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("submitted"),
        )
        for code in ("A", "F")
        if (MESSAGE_DIR / code).is_dir() and any((MESSAGE_DIR / code).glob("*.parquet"))
    ]
    assert venue_add_scans, f"No A or F add messages under {MESSAGE_DIR}"
    venue_adds = pl.concat(venue_add_scans)
    venue_add_count = venue_adds.select(pl.len()).collect().item()
    # 显示文字：新增委托总数（A+F）：`{venue_add_count:,}`（`{perf_counter() - started:.1f}` 秒）
    print(f"Total Add orders (A+F): {venue_add_count:,} ({perf_counter() - started:.1f}s)")

    # --- 撤销等待时间 ---
    # 显示文字：正在计算撤销等待时间……
    print("\nComputing time-to-cancellation...")
    cancel_started = perf_counter()
    venue_deletes = (
        pl.scan_parquet(MESSAGE_DIR / "D" / "*.parquet")
        .select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("deleted"),
        )
        .group_by("order")
        .agg(pl.col("deleted").min())
    )
    venue_cancel_times = (
        venue_adds.join(venue_deletes, on="order", how="inner")
        .with_columns(
            (pl.col("deleted") - pl.col("submitted")).dt.total_nanoseconds().alias("cancel_ns")
        )
        .select("cancel_ns")
        .collect()
    )
    cancel_seconds = venue_cancel_times["cancel_ns"].cast(pl.Float64) / 1e9
    venue_cancelled = len(venue_cancel_times)
    # 显示文字：发生删除的委托：`{venue_cancelled:,}`（`{perf_counter() - cancel_started:.1f}` 秒）
    print(
        f"Orders with delete events: {venue_cancelled:,} ({perf_counter() - cancel_started:.1f}s)"
    )

    # 序列为空，表示这份数据中的新增委托没有一笔被删除，所以下面各项占比的分母都是零。此时 polars 求均值会返回 None，直接格式化这个值会导致程序报错，无法显示没有可统计结果这一情况。
    if venue_cancelled:
        # 显示文字：全场所删除等待时间（仅 D，`{venue_cancelled:,}` 笔委托）：
        print(f"\nTime to deletion (D only), venue-wide ({venue_cancelled:,} orders):")
        # 显示文字：500 毫秒内：`{(cancel_seconds < 0.5).mean():.1%}`
        print(f"  Within 500 ms:     {(cancel_seconds < 0.5).mean():.1%}")
        # 显示文字：1 秒内：`{(cancel_seconds < 1.0).mean():.1%}`
        print(f"  Within 1 second:   {(cancel_seconds < 1.0).mean():.1%}")
        # 显示文字：10 秒内：`{(cancel_seconds < 10.0).mean():.1%}`
        print(f"  Within 10 seconds: {(cancel_seconds < 10.0).mean():.1%}")
        # 显示文字：中位数：`{cancel_seconds.median():.3f}` 秒
        print(f"  Median:            {cancel_seconds.median():.3f} s")
    else:
        # 显示文字：此存储中没有新增委托被删除，因此没有可统计的删除等待时间。
        print("\nNo add in this store was deleted, so there is no time to deletion.")
    del venue_cancel_times, cancel_seconds

    # --- 成交等待时间 ---
    # 显示文字：正在计算成交等待时间……
    print("\nComputing time-to-execution...")
    exec_started = perf_counter()
    venue_execs = (
        pl.scan_parquet(MESSAGE_DIR / "E" / "*.parquet")
        .select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("executed"),
        )
        .group_by("order")
        .agg(pl.col("executed").min())
    )
    venue_exec_times = (
        venue_adds.join(venue_execs, on="order", how="inner")
        .with_columns(
            (pl.col("executed") - pl.col("submitted")).dt.total_nanoseconds().alias("exec_ns")
        )
        .select("exec_ns")
        .collect()
    )
    exec_seconds = venue_exec_times["exec_ns"].cast(pl.Float64) / 1e9
    venue_executed = len(venue_exec_times)
    # 显示文字：发生过成交事件的委托：`{venue_executed:,}`（`{perf_counter() - exec_started:.1f}` 秒）
    print(
        f"Orders with execution events: {venue_executed:,} ({perf_counter() - exec_started:.1f}s)"
    )

    if venue_executed:
        # 显示文字：全场所首次 E 类成交等待时间（`{venue_executed:,}` 笔委托）：
        print(f"\nTime to first E fill, venue-wide ({venue_executed:,} orders):")
        # 显示文字：1 毫秒内：`{(exec_seconds < 0.001).mean():.1%}`
        print(f"  Within 1 millisecond: {(exec_seconds < 0.001).mean():.1%}")
        # 显示文字：中位数：`{exec_seconds.median():.3f}` 秒
        print(f"  Median:               {exec_seconds.median():.3f} s")
        # 显示文字：超过 40 分钟：`{(exec_seconds > 2400).mean():.1%}`
        print(f"  Over 40 minutes:      {(exec_seconds > 2400).mean():.1%}")
    else:
        # 显示文字：此存储中没有新增委托成交，因此没有可统计的首次成交等待时间。
        print("\nNo add in this store was executed, so there is no time to first fill.")
    del venue_exec_times, exec_seconds

    # 显示文字：总运行时间：`{perf_counter() - started:.1f}` 秒
    print(f"\nTotal runtime: {perf_counter() - started:.1f}s")

# %% [markdown]
# 应对照阅读上面两组统计。被删除的委托往往很快删除；发生过成交的委托通常等得更久，尾部有些要等几乎整个时段。背后的机制是：一旦原有定价所参照的价格变化，发送方可立即撤回；成交却要有人愿意跨越价差，发送方无法控制这个时点。
#
# 两组对象有重叠，因为委托可以先部分成交再删除。它们是同一天的两个视角，且各自以相应事件实际发生为条件：从未删除的不在第一组，从未成交的不在第二组。部分成交后到收盘仍有余单的委托属于第二组，不属于第一组。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **终止与成交不是互补事件。** 一笔委托可以先部分成交再撤回，因此两项比率所涵盖的委托有重叠，两者之和不等于一。要判断有多少委托“从未成交”，须依据统一的结果分类，不能把一项比率当成另一项的补数。
# 2. **替换不等于撤单。** `U` 停用原委托引用号并分配一个新号，行情数据流以这种方式记录报价改价。把替换计作撤单，会高估实际撤出订单簿的流动性。
# 3. **以纳秒为单位计算时长。** 许多委托的寿命不到一秒，按整秒计算会把这些时长记为零，抹去本次分析所关注的那部分分布。
# 4. **用对数轴绘制委托寿命。** 委托寿命从微秒到数小时不等，使用线性轴会把整个分布都挤进第一个区间。
# 5. **单只证券不能代表整个交易场所，两次统计所衡量的事件也不同。** 受处理量限制，逐笔委托分析只跟踪一只证券，涵盖 `D`、`X`、`U`、`E` 和 `C`。覆盖整个交易场所的扫描对所有委托只读取三列，所考察的事件仅限 `D` 和 `E`。两次统计的结果分别报告，结果差异一部分来自样本总体，一部分来自事件定义。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 样本仅涵盖一个交易场所的一个交易时段，只包括当天路由至纳斯达克的委托。
# - 这里的每种结果都是在该交易时段内观察到的。对于收盘时仍在簿上的委托，只能说尚未观察到它终止，不能由此断定它不会终止。仍在簿上的委托也可能属于上述任一组：部分成交后，委托的余量仍然挂在簿上，其首次成交计入成交等待时间统计。部分撤单（`X`）在这里计作终止，未撤销的余量也仍在簿上。
# - 成交等待时间是从提交委托到*首次*成交的时间。一笔委托分多次成交时只取第一次，因此该指标无法说明整笔委托全部成交用了多久。
# - 隐藏委托不会以新增委托消息出现，因此本分析无法描述其生命周期。
#
# <a id="next-steps"></a>
#
# ### 后续学习
#
# - **Notebook 05**：`itch_trading_activity`，消息数量与成交量集中度。
# - **Notebook 06**：`itch_intraday_patterns`，成交量与波动率的日内 U 形模式。
# - **第 8 章**：利用订单流数据构建预测特征。

# %% [markdown]
# ---
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Harris, L. (2003)。*Trading and Exchanges: Market Microstructure for Practitioners*（《交易与交易所：市场微观结构实务》）。Oxford University Press。
# - Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018)。*Trades, Quotes and Prices: Financial Markets Under the Microscope*（《交易、报价与价格：显微镜下的金融市场》）。Cambridge University Press。[https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
