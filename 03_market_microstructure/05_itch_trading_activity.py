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
# <a id="trading-activity-overview-nasdaq-market-structure"></a>
#
# # 交易活动概览：纳斯达克市场结构
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 提供本章全市场 ITCH 数据的背景：各类消息的总体构成、不同证券间美元成交额的集中程度，并生成统一的补充字段成交 Parquet，供 `06_itch_intraday_patterns` 和 `07_itch_stylized_facts` 复用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成后，你将能够：
#
# - 跨多日样本统计 ITCH 消息，比较新增、撤销及成交消息的相对频率。
# - 把 `E`/`C`/`X` 消息与基于 `R` 的 `stock_locate → stock` 目录、`A`/`F` 新增委托属性关联，并沿 `U` 跟踪替换链，从而生成可归属到具体证券的成交表。
# - 在整个证券池中按帕累托曲线衡量美元成交额集中度。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 见 §3.3《从原始消息到限价订单簿》，其中的全市场统计段落引用本 Notebook。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 下的已解析 ITCH 消息 Parquet，由 `01_itch_parser` 或 Rust 解析器生成。
# - Notebook 06 和 07 会读取本 Notebook 在 `03_market_microstructure/output/nasdaq_itch/trading_activity/` 下写出的统一成交表。
#
# ---

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 环境设置与配置

# %%
# 中文说明
# 交易活动概览：利用 TotalView-ITCH 数据观察纳斯达克市场的整体交易活动。
"""Trading Activity Overview — high-level view of NASDAQ trading activity using TotalView-ITCH data."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as ds
from IPython.display import display
from itch_message_specs import MESSAGE_SPECS

from data import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `MAX_ROWS` 决定每类消息最多读取多少行。零表示全部读取，仓库随附的运行采取这一设置。设较小上限，可以在几秒内试跑同一段代码。
#
# `REBUILD_ENRICHED` 决定是否重新补充下文所需字段。生成的文件较大，往往需要几分钟。已有文件的读者可以跳过此步；随附运行会重新构建，因为从缓存读到结果不代表本 Notebook 复现了结果。

# %% tags=["parameters"]
MAX_ROWS = 0
REBUILD_ENRICHED = True

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
OUTPUT_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ENRICHED_DIR = NASDAQ_ITCH_OUTPUT / "enriched"

ROW_LIMIT = MAX_ROWS or None

# 显示文字：输入目录（消息）：`{display_path(MESSAGE_DIR)}`
print(f"Input directory (messages):  {display_path(MESSAGE_DIR)}")
# 显示文字：输出目录（分析）：`{display_path(OUTPUT_DIR)}`
print(f"Output directory (analysis): {display_path(OUTPUT_DIR)}")

if not MESSAGE_DIR.exists():
    # 显示文字：找不到消息目录：`{display_path(MESSAGE_DIR)}`
    print(f"Message directory not found: {display_path(MESSAGE_DIR)}")
    # 显示文字：请先运行 01_itch_parser 解析 ITCH 数据。
    print("Run 01_itch_parser first to parse ITCH data.")
    available = []
else:
    available = sorted([d.name for d in MESSAGE_DIR.iterdir() if d.is_dir()])
    # 显示文字：可用消息类型：`{available}`
    print(f"Available message types: {available}")

# 检查是否有可供分析的消息数据
HAS_MESSAGE_DATA = len(available) > 0

if not HAS_MESSAGE_DATA:
    raise RuntimeError(
        "No parsed ITCH message data found.\n"
        "This notebook requires output from 01_itch_parser (full parse ~60min).\n"
        f"Expected directory: {display_path(MESSAGE_DIR)}"
    )


# %% [markdown]
# <a id="2-counting-messages-by-type"></a>
#
# ## 2. 按类型统计消息
#
# 每种消息各有一个 Parquet 子目录。下面检查数据集中每类各有多少条消息。


# %%
def count_parquet_rows(base_dir: Path) -> dict[str, int]:
    # 中文说明
    # 按 ITCH 消息类型统计行数。
    #
    # 只统计 ITCH 规范定义的单字母类型，以免其他工具在存储目录留下的派生目录被误认为交易场所发布的消息。
    #
    # 参数：
    #     base_dir：包含 A/、C/、E/ 等子目录的目录。
    #
    # 返回值：
    #     消息类型码到总行数的映射。
    """Count rows per ITCH message type.

    Only the single-letter codes the ITCH specification defines are counted, so a
    directory some other tool left in the store cannot appear in the chart as though
    the venue had published it.

    Args:
        base_dir: Directory containing subfolders like A/, C/, E/.

    Returns:
        Mapping from message-type code to total row count.
    """
    message_counts = {}
    for path in sorted(base_dir.iterdir()):
        if not path.is_dir() or path.name not in MESSAGE_SPECS:
            continue
        try:
            dset = ds.dataset(path.as_posix(), format="parquet")
            message_counts[path.name] = sum(frag.metadata.num_rows for frag in dset.get_fragments())
        except (OSError, ValueError) as exc:
            # 显示文字：无法读取 `{path.name}`：`{type(exc).__name__}`：`{exc}`
            print(f"Could not read {path.name}: {type(exc).__name__}: {exc}")
    return message_counts


# %%
if HAS_MESSAGE_DATA:
    message_summary = count_parquet_rows(MESSAGE_DIR)
    labelled = {f"{code}  {MESSAGE_SPECS[code]['name']}": n for code, n in message_summary.items()}

    fig, ax = plt.subplots(figsize=(9, 6))
    pd.Series(labelled).sort_values().plot.barh(ax=ax, color=COLORS["blue"])
    ax.set_xscale("log")
    # 显示文字：各 ITCH 类型发布的消息数
    ax.set_title("Messages published per ITCH message type")
    # 显示文字：消息数（对数刻度）
    ax.set_xlabel("Messages (log scale)")
    ax.set_ylabel("")
    # 显示文字：水平条形图中，每种 ITCH 类型有一个横条，标有字母代码及名称，按数量从上至下递减。横轴为消息数的对数刻度，因此个位数与数亿条可以在同一图上读出。
    show_with_alt(
        fig,
        "A horizontal bar chart with one bar per ITCH message type, labelled with its letter code and name and sorted with the most numerous type at the top and the rarest at the bottom. The horizontal axis counts messages on a logarithmic scale, so single-digit counts and counts in the hundreds of millions are both readable on the same chart.",
    )

    # 显示文字：各类型的消息数：
    print("Message counts:")
    for msg_type, count in sorted(message_summary.items(), key=lambda x: -x[1]):
        print(f"  {msg_type} {MESSAGE_SPECS[msg_type]['name']:<28}: {count:>12,}")

# %% [markdown]
# <a id="message-type-reference"></a>
#
# ### 消息类型速查
#
# | 类型 | 名称 | 说明 |
# |------|------|-------------|
# | **A** | 新增委托 | 新限价单进入订单簿 |
# | **F** | 新增委托（附参与者标识） | 同 A，另含市场参与者编号 |
# | **E** | 委托成交 | 部分或全部成交 |
# | **C** | 带价格的委托成交 | 按不同的价格成交 |
# | **X** | 部分撤单 | 撤去部分数量 |
# | **D** | 删除委托 | 从订单簿完全移除 |
# | **P** | 成交 | 非展示订单成交 |
# | **Q** | 集合竞价成交 | 开盘或收盘集合竞价撮合 |

# %% [markdown]
# <a id="3-execution-attribution-enriching-ec-messages"></a>
#
# ## 3. 成交归属：为 E/C 消息补充字段
#
# E（委托成交）和 C（带价格的委托成交）含有 `stock_locate`，却没有证券代码。通过两次关联补齐：
#
# 1. **R 消息**：`stock_locate → stock` 映射，用于基本的证券归属。
# 2. **A/F 消息**：`order_ref → (price, side)`，用于分析执行质量。
#
# 这样就能按证券代码筛选成交并分析执行质量。
#
# 结果写入 `03_market_microstructure/output/nasdaq_itch/enriched/`，供 `04_itch_order_lifecycle_analysis` 和 `07_itch_stylized_facts` 读取，全章只需关联一次，无需做三次。这里是本章生成的派生数据，应放在章节输出目录；读者在 `ML4T_DATA_PATH` 挂载的消息存储可能是多人共用的检出目录、同步目录，甚至是只读挂载。


# %%
def _build_stock_directory(message_dir: Path) -> pl.DataFrame | None:
    # 中文说明
    # 从 R（股票目录）消息载入 stock_locate → stock 映射。
    """Load stock_locate -> stock mapping from R (Stock Directory) messages."""
    r_path = message_dir / "R"
    if not r_path.exists():
        # 显示文字：未找到 R（股票目录）消息，无法补充字段。
        print("No R (Stock Directory) messages found. Cannot enrich.")
        return None

    # 显示文字：正在根据 R 消息建立 stock_locate → stock 映射……
    print("Building stock_locate -> stock mapping from R messages...")
    stock_directory = (
        pl.scan_parquet(r_path / "*.parquet").select("stock_locate", "stock").collect()
    )
    # 显示文字：目录中有 `{len(stock_directory):,}` 只股票
    print(f"  {len(stock_directory):,} stocks in directory")
    return stock_directory


# %% [markdown]
# <a id="build-order-attributes"></a>
#
# ### 建立委托属性表
#
# 从 A/F 消息建立委托引用号与价格、方向及证券的映射。


# %%
def _build_order_attrs(message_dir: Path) -> pl.DataFrame | None:
    # 中文说明
    # 根据 A/F 消息建立 order_ref → (price, side, stock) 映射。
    """Build order_ref -> (price, side, stock) mapping from A/F messages."""
    # 显示文字：正在从 A/F 消息构建 order_ref 到属性的映射……
    print("Building order_ref -> attributes mapping from A/F messages...")

    a_path = message_dir / "A"
    if not a_path.exists():
        # 显示文字：未找到 A（新增委托）消息，无法补充字段。
        print("No A (Add Order) messages found. Cannot enrich.")
        return None

    orders_a = pl.scan_parquet(a_path / "*.parquet").select(
        "order_reference_number",
        "price",
        "buy_sell_indicator",
        "stock",
    )

    # F 与 A 结构相同，另有市场参与者标识（MPID）
    f_path = message_dir / "F"
    if f_path.exists() and list(f_path.glob("*.parquet")):
        orders_f = pl.scan_parquet(f_path / "*.parquet").select(
            "order_reference_number",
            "price",
            "buy_sell_indicator",
            "stock",
        )
        order_attrs = pl.concat([orders_a, orders_f]).collect()
    else:
        order_attrs = orders_a.collect()

    # 显示文字：已找到 `{len(order_attrs):,}` 笔委托及其属性
    print(f"  {len(order_attrs):,} orders with attributes")
    return order_attrs


# %% [markdown]
# <a id="follow-the-replace-chains"></a>
#
# ### 沿替换链回溯
#
# `U` 消息停用旧委托引用号并发出新号，新号不会出现在新增消息里，因此不能只凭新增消息归属后来的成交。只回溯一层仍不够：在 `A → U → U` 中，若第一个替换尚未解析，第二个 `U` 的父引用就未确定。链可能延续多层。
#
# 若每次扫描只走一步，扫描次数将等于最长链长。整天的数据里最长链约一万层，因为做市商整日反复改报同一笔报价。这里改用指针倍增法：每次将每个引用记录的直接父引用换成*父引用的父引用*，剩余深度减半，一万层只需十四次扫描。
#
# 当各引用均指回起始的新增消息后，从该消息取得方向与证券代码，从 `U` 本身取得替换后的报价。未能解析的记录会单独报告。
#
# 迭代次数上限用于拦住循环引用。每轮指针覆盖深度翻倍，四十轮能覆盖远超过现实订单簿可能出现的链长。若达到上限，就能排除链过长的可能，判定引用已成环。


# %%
MAX_REPLACEMENT_PASSES = 40


def _apply_replacements(message_dir: Path, order_attrs: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 解析 U（替换）链，使每个新引用继承其委托属性。
    #
    # 使用指针倍增压缩链，每增加一倍覆盖深度只需再扫描一次，无需逐跳扫描。
    """Resolve U (Replace) chains so every new order reference inherits its attributes.

    Collapses each chain by pointer doubling, which costs a pass per doubling of the
    depth rather than a pass per hop.
    """
    u_path = message_dir / "U"
    if not (u_path.exists() and list(u_path.glob("*.parquet"))):
        return order_attrs

    # 显示文字：正在处理 U（替换）消息，追溯委托来源……
    print("Processing U (Replace) messages for order lineage...")
    # 每个新引用保留一行，记录被替换者及新报价。若当天重复分配同一编号会破坏调用方检查的唯一性，因此取首次记录。
    links = (
        pl.scan_parquet(u_path / "*.parquet")
        .select(
            pl.col("new_order_reference_number").alias("order_reference_number"),
            pl.col("original_order_reference_number").alias("ancestor"),
            "price",
        )
        .collect()
        .unique(subset="order_reference_number", keep="first")
    )
    total_replacements = links.height

    passes = 0
    while passes < MAX_REPLACEMENT_PASSES:
        doubled = links.join(
            links.select(
                pl.col("order_reference_number").alias("ancestor"),
                pl.col("ancestor").alias("grandparent"),
            ),
            on="ancestor",
            how="left",
        )
        # 若当前祖先本身也是替换后的编号，则还要继续追溯。所有祖先都不是替换引用时，每条链均已指向创建它的新增消息。
        if not doubled["grandparent"].is_not_null().any():
            break
        links = doubled.select(
            "order_reference_number",
            pl.coalesce("grandparent", "ancestor").alias("ancestor"),
            "price",
        )
        passes += 1

    newly = links.join(
        order_attrs.select("order_reference_number", "buy_sell_indicator", "stock"),
        left_on="ancestor",
        right_on="order_reference_number",
        how="inner",
    ).select("order_reference_number", "price", "buy_sell_indicator", "stock")

    unresolved = total_replacements - newly.height
    # 显示文字：经 `{passes}` 次倍增扫描，在 `{total_replacements:,}` 条替换中解析了 `{newly.height:,}` 条
    print(
        f"  {newly.height:,} of {total_replacements:,} replacements "
        f"resolved over {passes} doubling pass(es)"
    )
    if unresolved:
        # 显示文字：有 `{unresolved:,}` 条替换引用了样本中未出现的父委托，保留为未归属
        print(
            f"  {unresolved:,} replacements name a parent this sample never saw and "
            f"stay unattributed"
        )
    return pl.concat([order_attrs, newly])


# %% [markdown]
# <a id="enrich-e-messages"></a>
#
# ### 为 E 消息补充字段
#
# 为委托成交消息加入证券代码和委托属性。


# %%
def _enrich_e_messages(
    message_dir: Path, enriched_dir: Path, stock_directory: pl.DataFrame, order_attrs: pl.DataFrame
) -> int | None:
    # 中文说明
    # 为 E（委托成交）消息补上证券和委托属性。
    """Enrich E (Order Executed) messages with stock and order attributes."""
    e_path = message_dir / "E"
    if not e_path.exists():
        return None

    # 显示文字：正在补充 E（委托成交）消息……
    print("Enriching E (Order Executed) messages...")
    executions_e = pl.scan_parquet(e_path / "*.parquet").collect()

    # 通过 stock_locate 关联取得 stock
    enriched_e = executions_e.join(stock_directory, on="stock_locate", how="left")

    # 关联获得委托属性（价格、方向）
    enriched_e = enriched_e.join(
        order_attrs.select(
            "order_reference_number",
            pl.col("price").alias("order_price"),
            pl.col("buy_sell_indicator").alias("side"),
        ),
        on="order_reference_number",
        how="left",
    )

    # E 消息按委托的限价成交
    enriched_e = enriched_e.with_columns(pl.col("order_price").alias("execution_price"))

    enriched_e.write_parquet(enriched_dir / "E.parquet")
    matched = enriched_e.filter(pl.col("stock").is_not_null()).height
    count = len(enriched_e)
    # 显示文字：已为 `{count:,}` 笔成交补充信息，其中 `{matched:,}` 笔成功匹配证券
    print(f"  {count:,} executions enriched ({matched:,} with stock match)")
    return count


# %% [markdown]
# <a id="enrich-c-messages"></a>
#
# ### 为 C 消息补充字段
#
# 为带价格的委托成交消息加入证券代码和委托属性。


# %%
def _enrich_c_messages(
    message_dir: Path, enriched_dir: Path, stock_directory: pl.DataFrame, order_attrs: pl.DataFrame
) -> int | None:
    # 中文说明
    # 为 C（带价格的委托成交）消息补充字段，包括价格改善。
    """Enrich C (Order Executed with Price) messages — includes price improvement."""
    c_path = message_dir / "C"
    if not c_path.exists():
        return None

    # 显示文字：正在补充 C（带价格的委托成交）消息……
    print("Enriching C (Order Executed with Price) messages...")
    executions_c = pl.scan_parquet(c_path / "*.parquet").collect()

    enriched_c = executions_c.join(stock_directory, on="stock_locate", how="left")

    enriched_c = enriched_c.join(
        order_attrs.select(
            "order_reference_number",
            pl.col("price").alias("order_price"),
            pl.col("buy_sell_indicator").alias("side"),
        ),
        on="order_reference_number",
        how="left",
    )

    # C 消息含 execution_price，可以计算价格改善
    enriched_c = enriched_c.with_columns(
        (pl.col("execution_price").cast(pl.Int64) - pl.col("order_price").cast(pl.Int64)).alias(
            "price_improvement_raw"
        )
    )

    enriched_c.write_parquet(enriched_dir / "C.parquet")
    count = len(enriched_c)
    # 显示文字：已为 `{count:,}` 笔含价格的成交补充字段
    print(f"  {count:,} executions with price enriched")
    return count


# %% [markdown]
# <a id="enrich-x-messages"></a>
#
# ### 为 X 消息补充字段
#
# 为部分撤单消息加入证券代码。


# %%
def _enrich_x_messages(
    message_dir: Path, enriched_dir: Path, stock_directory: pl.DataFrame
) -> int | None:
    # 中文说明
    # 为 X（部分撤单）消息补上证券代码。
    """Enrich X (Order Cancel) messages with stock symbol."""
    x_path = message_dir / "X"
    if not x_path.exists():
        return None

    # 显示文字：正在补充 X（部分撤单）消息……
    print("Enriching X (Order Cancel) messages...")
    cancels = pl.scan_parquet(x_path / "*.parquet").collect()

    enriched_x = cancels.join(stock_directory, on="stock_locate", how="left")

    enriched_x.write_parquet(enriched_dir / "X.parquet")
    count = len(enriched_x)
    # 显示文字：已为 `{count:,}` 条撤单记录补充字段
    print(f"  {count:,} cancellations enriched")
    return count


# %% [markdown]
# <a id="enrich-execution-messages"></a>
#
# ### 统一补充执行消息
#
# 协调 E/C/X 消息的处理，为其加入证券代码及相关委托属性。


# %%
def enrich_execution_messages(message_dir: Path, enriched_dir: Path) -> dict[str, int]:
    # 中文说明
    # 为 E/C/X 消息补充证券代码与委托属性。
    #
    # 生成的 Parquet 文件可用于：
    # - 按证券代码筛选成交；
    # - 分析执行质量（成交价相对限价）；
    # - 按委托特征分析成交率。
    #
    # 参数：
    #     message_dir：解析后的 ITCH 消息存储，只读。
    #     enriched_dir：补充字段后的输出目录，位于本章输出路径。这里生成的是派生数据，若写进数据根目录，就会落到读者自行挂载的位置。
    #
    # 返回按类型统计的补充字段消息数。
    """
    Enrich E/C/X messages with stock symbol and order attributes.

    Creates enriched Parquet files that enable:
    - Filtering executions by stock symbol
    - Execution quality analysis (fill price vs limit price)
    - Fill rate analysis by order characteristics

    Args:
        message_dir: Parsed ITCH message store, read only.
        enriched_dir: Where the enriched files are written. Under the chapter's output
            directory, not beside the messages: this is derived data, and writing it
            into the data root puts it in whatever the reader has mounted there.

    Returns count of enriched messages by type.
    """
    enriched_dir.mkdir(parents=True, exist_ok=True)

    stock_directory = _build_stock_directory(message_dir)
    if stock_directory is None:
        return {}

    order_attrs = _build_order_attrs(message_dir)
    if order_attrs is None:
        return {}
    order_attrs = _apply_replacements(message_dir, order_attrs)

    # 以下步骤都用委托引用号将成交关联到此表。重复键会使成交行在关联时成倍增加，从而抬高所有后续计数与总和。因此须在所有关联开始之前断言键唯一。
    n_refs = order_attrs["order_reference_number"].n_unique()
    assert n_refs == order_attrs.height, (
        f"order attributes hold {order_attrs.height:,} rows for {n_refs:,} distinct order "
        f"references; joining on a duplicated key would multiply executions"
    )

    counts = {}
    for label, fn in [
        ("E", lambda: _enrich_e_messages(message_dir, enriched_dir, stock_directory, order_attrs)),
        ("C", lambda: _enrich_c_messages(message_dir, enriched_dir, stock_directory, order_attrs)),
        ("X", lambda: _enrich_x_messages(message_dir, enriched_dir, stock_directory)),
    ]:
        result = fn()
        if result is not None:
            counts[label] = result

    # 显示文字：补充字段后的文件已保存至：`{display_path(enriched_dir)}`
    print(f"\nEnriched files saved to: {display_path(enriched_dir)}")
    return counts


# %%
if HAS_MESSAGE_DATA and (MESSAGE_DIR / "R").exists():
    already_built = (ENRICHED_DIR / "E.parquet").exists()
    if REBUILD_ENRICHED or not already_built:
        # 显示文字：正在为成交消息补充字段……
        print("Running execution enrichment...")
        enrichment_counts = enrich_execution_messages(MESSAGE_DIR, ENRICHED_DIR)
        # 显示文字：字段补充结果：
        print("\nEnrichment summary:")
        for msg_type, count in enrichment_counts.items():
            print(f"  {msg_type}: {count:,} messages")
    else:
        # 显示文字：复用 `{display_path(ENRICHED_DIR)}` 中已有的补充字段文件。设置 REBUILD_ENRICHED 可从已解析消息重新生成。
        print(
            f"Reusing the enriched files already in {display_path(ENRICHED_DIR)}; set "
            f"REBUILD_ENRICHED to rebuild them from the parsed messages."
        )

# %% [markdown]
# <a id="4-trade-volume-and-value-by-ticker"></a>
#
# ## 4. 按证券统计成交量和成交额
#
# 使用报告真实交易的以下消息分析**成交**：
#
# - `'C'`：带价格的委托成交
# - `'E'`：委托成交
# - `'P'`：普通成交
# - `'Q'`：集合竞价成交


# %%
def _unify_columns(df: pl.DataFrame, msg_type: str) -> pl.DataFrame | None:
    # 中文说明
    # 将不同 ITCH 消息的列名统一为同一套模式。
    """Normalize column names across ITCH message types to a common schema."""
    cols = {c.lower(): c for c in df.columns}

    # 统一 'shares' 列
    if "executed_shares" in cols:
        df = df.with_columns(pl.col(cols["executed_shares"]).cast(pl.Float64).alias("shares"))
    elif "shares" in cols:
        df = df.with_columns(pl.col(cols["shares"]).cast(pl.Float64).alias("shares"))
    else:
        return None

    # 统一 'price' 列
    if "execution_price" in cols:
        df = df.with_columns(pl.col(cols["execution_price"]).cast(pl.Float64).alias("price"))
    elif "cross_price" in cols:
        df = df.with_columns(pl.col(cols["cross_price"]).cast(pl.Float64).alias("price"))
    elif "price" in cols:
        df = df.with_columns(pl.col(cols["price"]).cast(pl.Float64).alias("price"))
    else:
        return None

    # 处理时间戳
    if "timestamp" in cols:
        df = df.with_columns(pl.col(cols["timestamp"]).alias("timestamp"))

    # 处理证券代码，可能名为 'stock' 或 'ticker'
    if "ticker" in cols:
        df = df.with_columns(pl.col(cols["ticker"]).alias("ticker"))
    elif "stock" in cols:
        df = df.with_columns(pl.col(cols["stock"]).alias("ticker"))
    else:
        return None

    df = df.with_columns(pl.lit(msg_type).alias("msg_type"))

    keep_cols = ["timestamp", "ticker", "shares", "price", "msg_type"]
    existing = [c for c in keep_cols if c in df.columns]
    return df.select(existing)


# %% [markdown]
# <a id="load-single-message-type"></a>
#
# ### 加载单一消息类型
#
# 从补充字段后的文件或原始 Parquet 中读取一种 ITCH 成交消息。


# %%
def _load_single_msg_type(
    base_dir: Path, enriched_dir: Path, msg_type: str, max_rows: int | None
) -> pl.DataFrame | None:
    # 中文说明
    # 读取一种 ITCH 成交消息（C、E、P 或 Q）。
    """Load a single ITCH execution message type (C, E, P, or Q)."""
    enriched_file = enriched_dir / f"{msg_type}.parquet"
    msg_folder = base_dir / msg_type

    try:
        if enriched_file.exists():
            lf = pl.scan_parquet(enriched_file)
            if max_rows:
                lf = lf.head(max_rows)
            df = lf.collect()
        elif msg_folder.is_dir():
            lf = pl.scan_parquet(msg_folder / "*.parquet")
            if max_rows:
                lf = lf.head(max_rows)
            df = lf.collect()
        else:
            return None

        if len(df) == 0:
            return None

        return _unify_columns(df, msg_type)

    except (OSError, FileNotFoundError, pl.exceptions.ComputeError) as e:
        # 显示文字：加载 `{msg_type}` 出错：`{e}`
        print(f"Error loading {msg_type}: {e}")
    except Exception as e:
        # 显示文字：加载 `{msg_type}` 时出现意外错误：`{type(e).__name__}`：`{e}`
        print(f"Unexpected error loading {msg_type}: {type(e).__name__}: {e}")
    return None


# %% [markdown]
# <a id="normalize-trades"></a>
#
# ### 统一成交记录
#
# 拼接各成交数据框、清理证券代码、转换 ITCH 价格格式，并计算成交额。


# %%
def _normalize_trades(trades: list[pl.DataFrame], type_counts: dict[str, int]) -> pl.DataFrame:
    # 中文说明
    # 合并成交数据框，清理代码、规范价格并计算成交额。
    """Concat trade DataFrames, clean tickers, normalize prices, compute value."""
    all_trades = pl.concat(trades)
    all_trades = all_trades.drop_nulls(subset=["ticker", "shares", "price"])

    # 删除 ITCH 证券代码的填充空格（定长 8 个字符，尾部补空格）
    all_trades = all_trades.with_columns(pl.col("ticker").str.strip_chars().alias("ticker"))

    # 将 ITCH price4 除以 10000 转换为标准价格，仅当价格中位数 > 10000、看起来仍为整数编码时才转换
    median_price = all_trades.select(pl.col("price").median()).item()
    if median_price is not None and median_price > 10000:
        all_trades = all_trades.with_columns((pl.col("price") / 10000).alias("price"))

    all_trades = all_trades.with_columns((pl.col("shares") * pl.col("price")).alias("value"))

    # 输出各类消息的构成
    if type_counts:
        # 显示文字：成交消息类型构成：
        print("Execution message type breakdown:")
        for mt, count in sorted(type_counts.items()):
            print(f"  {mt}: {count:>12,}")

    return all_trades


# %% [markdown]
# <a id="load-executions"></a>
#
# ### 加载成交
#
# 读取并合并 C、E、P、Q 消息，生成统一的成交数据框。


# %%
def load_executions(
    base_dir: Path, enriched_dir: Path, max_rows: int | None = None
) -> pl.DataFrame:
    # 中文说明
    # 用 Polars 读取 C、E、P、Q 四类成交数据。
    #
    # E 和 C 优先读取含证券代码的补充字段文件。P/Q 本就有证券代码，因此可用原始文件。
    #
    # 返回的数据框含 timestamp、ticker、shares、price、value、msg_type 各列。
    """
    Load execution data from C, E, P, Q message types using Polars.

    For E and C messages, prefers enriched files (with stock symbol).
    Falls back to raw files for P/Q which already have stock.

    Returns DataFrame with columns: timestamp, ticker, shares, price, value, msg_type
    """
    trades = []
    type_counts = {}

    for msg_type in ["C", "E", "P", "Q"]:
        df = _load_single_msg_type(base_dir, enriched_dir, msg_type, max_rows)
        if df is not None:
            type_counts[msg_type] = len(df)
            trades.append(df)

    if not trades:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime,
                "ticker": pl.Utf8,
                "shares": pl.Float64,
                "price": pl.Float64,
                "value": pl.Float64,
                "msg_type": pl.Utf8,
            }
        )

    return _normalize_trades(trades, type_counts)


# %%
if HAS_MESSAGE_DATA:
    trade_df = load_executions(MESSAGE_DIR, ENRICHED_DIR, max_rows=ROW_LIMIT)
    # 显示文字：共载入 `{len(trade_df):,}` 笔成交
    print(f"\nLoaded {len(trade_df):,} trades total")
    print(trade_df.schema)

    # 检查价格合理性。ITCH 原始价格常采用 1/10000 比例，解析器应转换为美元，可通过样本价格核实。
    if "price" in trade_df.columns and len(trade_df) > 0:
        price_stats = trade_df.select(
            [
                pl.col("price").min().alias("min"),
                pl.col("price").median().alias("median"),
                pl.col("price").max().alias("max"),
            ]
        ).row(0, named=True)
        # 显示文字：价格合理性检查（应为合理的美元价格）：
        print("\nPrice sanity check (should be plausible dollar values):")
        # 显示文字：最低：$`{price_stats['min']:.2f}`，中位：$`{price_stats['median']:.2f}`，最高：$`{price_stats['max']:.2f}`
        print(
            f"  Min: ${price_stats['min']:.2f}, Median: ${price_stats['median']:.2f}, Max: ${price_stats['max']:.2f}"
        )
        if price_stats["median"] > 100000:
            # 显示文字：警告：价格似乎仍是缩放后的整数，请核查解析器的转换。
            print("  WARNING: Prices appear scaled - check parser normalization!")

    # 检查时间戳类型
    if "timestamp" in trade_df.columns and len(trade_df) > 0:
        ts_dtype = trade_df.schema["timestamp"]
        # 显示文字：时间戳数据类型：`{ts_dtype}`
        print(f"\nTimestamp dtype: {ts_dtype}")
        # 在 Polars 中可通过比较 base_type 或字符串形式检查数据类型
        is_datetime = (
            ts_dtype.base_type() == pl.Datetime if hasattr(ts_dtype, "base_type") else False
        )
        if not is_datetime:
            # 显示文字：警告：基于时间的分析可能需要先转换时间戳
            print("  WARNING: Timestamps may need conversion for time-based analysis")

    # 显示文字：成交样本：
    print("\nSample trades:")
    display(trade_df.head().to_pandas())

# %% [markdown]
# <a id="which-tickers-the-days-dollars-went-through"></a>
#
# ### 当日成交资金流经哪些证券
#
# 对每只证券分别汇总成交股数和美元成交额。$3 股票的一股与 $300 股票的一股不可等量齐观，因此两种排名不同；按美元排名才能看出当日风险主要在哪里发生转移。

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    trade_summary = trade_df.group_by("ticker").agg(
        [
            pl.col("shares").sum().alias("total_shares"),
            pl.col("value").sum().alias("total_value"),
            pl.col("shares").count().alias("trade_count"),
        ]
    )

    # 计算股数
    total_value = trade_summary.select(pl.col("total_value").sum()).item()
    total_shares = trade_summary.select(pl.col("total_shares").sum()).item()

    trade_summary = trade_summary.with_columns(
        [
            (pl.col("total_value") / total_value).alias("share_of_value"),
            (pl.col("total_shares") / total_shares).alias("share_of_volume"),
        ]
    )

    trade_summary = trade_summary.sort("total_value", descending=True)

    # 显示文字：美元成交额最高的 10 只证券：
    print("Top 10 Tickers by Dollar Volume:")
    display(trade_summary.head(10).to_pandas())

    # 分析集中度
    top_50 = trade_summary.head(50)
    sum_top_50 = top_50.select(pl.col("share_of_value").sum()).item()
    # 显示文字：集中度：前 50 只证券占总美元成交额的 `{sum_top_50:.1%}`
    print(f"\nConcentration: Top 50 tickers account for {sum_top_50:.1%} of total dollar volume")

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    # 绘制累计集中度
    cum_val = trade_summary.select(pl.col("share_of_value").cum_sum()).to_series().to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.arange(len(cum_val)), cum_val, linewidth=2)
    # 显示文字：总成交额的 50%
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.7, label="50% of value")
    # 显示文字：总成交额的 80%
    ax.axhline(0.8, color="orange", linestyle="--", alpha=0.7, label="80% of value")

    # 查找累计占比达到 50% 和 80% 各需要多少只证券
    n_50 = np.searchsorted(cum_val, 0.5) + 1
    n_80 = np.searchsorted(cum_val, 0.8) + 1

    ax.axvline(n_50, color="red", linestyle=":", alpha=0.5)
    ax.axvline(n_80, color="orange", linestyle=":", alpha=0.5)

    # 显示文字：按成交额从高到低排列的证券及其累计占比
    ax.set_title("Cumulative share of traded dollar value by ticker rank")
    # 显示文字：美元成交额累计占比
    ax.set_ylabel("Cumulative share of dollar volume")
    # 显示文字：按成交额排列的证券名次
    ax.set_xlabel("Ticker rank by traded value")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.legend()
    ax.set_xlim(0, min(500, len(cum_val)))
    # 显示文字：累计曲线从原点陡升后逐渐变平。横轴为按当日美元成交额排列的证券名次，只显示前五百名；纵轴为累计成交额百分比。两条水平虚线分别标记百分之五十和百分之八十，在曲线跨过该水平的名次处与垂直点线相交。
    show_with_alt(
        fig,
        "A cumulative curve rising steeply from the origin and then flattening, plotting the running share of the day's traded dollar value against ticker rank, with rank on the horizontal axis truncated at five hundred and the share on the vertical axis as a percentage. Two dashed horizontal reference lines mark the fifty and eighty percent levels, each meeting a dotted vertical line at the rank where the curve crosses it.",
    )

    # 显示文字：达到总成交额 50% 所需证券数：`{n_50}`
    print(f"Tickers reaching 50% of traded value: {n_50}")
    # 显示文字：达到总成交额 80% 所需证券数：`{n_80}`
    print(f"Tickers reaching 80% of traded value: {n_80}")

# %% [markdown]
# 从曲线上读出两个交点对应的排名。曲线下方列出了累计成交额达到全天成交额一半和五分之四时的排名。与该交易场所提供报价的数千只证券相比，这两个排名都很靠前；二者的间距反映了排名越往后，成交额的贡献下降得有多快。
#
# 这对交易有直接意义：按流动性筛选出的证券池涵盖了几乎全部市场成交额。在曲线趋于平坦之后的那些证券上实施策略，面对的交易环境与在此前那些证券上交易时不同。

# %% [markdown]
# <a id="save-output-for-downstream-notebooks"></a>
#
# ## 为下游 Notebook 保存输出
#
# 保存成交汇总，供 `06_itch_intraday_patterns` 和 `07_itch_stylized_facts` 使用。

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    # 为下游 Notebook 保存成交汇总
    output_path = OUTPUT_DIR / "trade_summary.parquet"
    trade_summary.write_parquet(output_path)
    # 显示文字：各证券成交汇总已保存至 `{display_path(output_path)}`
    print(f"Saved per-ticker trade summary to {display_path(output_path)}")

    trades_path = OUTPUT_DIR / "trades.parquet"
    trade_df.write_parquet(trades_path)
    # 显示文字：成交表已保存至 `{display_path(trades_path)}`
    print(f"Saved the trade table to {display_path(trades_path)}")
    # 显示文字：`{trade_df['ticker'].n_unique():,}` 只证券共 `{len(trade_df):,}` 笔成交
    print(f"  {len(trade_df):,} trades across {trade_df['ticker'].n_unique():,} tickers")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **交易场所发布的报价消息远多于成交消息。** 新增和删除委托的消息占大多数，成交消息只占很小一部分。`04_itch_order_lifecycle_analysis` 按委托衡量的也是这一现象。
# 2. **成交消息没有直接给出成交证券的代码。** `E` 和 `C` 消息带有数值型 `stock_locate` 和委托引用号，因此要从 `R` 目录查得证券代码，从最初创建该委托的新增消息查得买卖方向和限价。
# 3. **沿替换链一直追溯到底。** `U` 消息会发出新的委托引用号，而它所替换的引用号也可能来自一条 `U` 消息。只追溯一层，就只能确定部分成交的归属，其余成交会被悄然遗漏。这里反复追溯，直到找不到新的对应关系。
# 4. **左连接前先断言连接键唯一。** 重复的委托引用号会使成交行成倍增加，后续计算的所有计数与总和都会失真，而程序不会报告放大了多少倍。
# 5. **按美元成交额排名。** 按成交股数和按美元成交额得到的排序不同，后者才能反映当日的风险转移集中在哪些证券上。
# 6. **只做一次连接。** 后续三个 Notebook 都读取本 Notebook 写出的已补全字段的文件，这样四个 Notebook 就共用同一套成交归属口径。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 数据只覆盖一个交易场所的一个交易时段，仅包含经纳斯达克路由的交易活动。因此，这里算出的是每只证券在该场所的成交占比，全市场合并统计的占比可能不同。
# - `P` 成交属于非展示成交，没有可供追溯的簿上挂单，因此无法用限价衡量这类成交的执行质量。
# - 如果被替换的委托引用号落在样本之外，相应的替换记录就保留为未归属，并单独输出其数量。
#
# **下一步**：`06_itch_intraday_patterns` 将读取上面写出的成交表。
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
