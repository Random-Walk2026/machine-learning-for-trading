# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# <a id="nasdaq-totalview-itch-order-book-data-parsing"></a>
#
# # 纳斯达克 TotalView-ITCH：解析订单簿数据
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 演示怎样解析纳斯达克 TotalView-ITCH 二进制协议。理解逐笔委托（MBO）消息，是用市场微观结构构建机器学习特征的基础。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成后，你将能够：
#
# - 从二进制文件中读取一条 ITCH v5.0 消息，确定其起始位置、长度，以及它属于二十余种消息中的哪一种。
# - 用 Python 的 `struct` 模块解包各字段，并转换 ITCH 的两种特殊编码：自午夜起算的纳秒偏移，以及以整数保存、隐含四位小数的价格。
# - 解析整个交易日，每种消息各写入一个 Parquet 分区；即使一天的数据放不进内存也能落盘。
# - 载入已经解析的某个交易日，核实每种消息都能读回。
# - 判断哪些任务适合 Python 解析器，哪些适合 Rust 版本。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 见 §3.3《从原始消息到限价订单簿》中的大规模二进制解析小节及表 3.1。§3.2 将 ITCH 与其他行情源进行比较。
#
# <a id="cross-references"></a>
#
# ## 相关 Notebook
#
# - **下游**：`02_itch_lob_reconstruction`（从这些消息构建订单簿）
# - **相关**：`09_databento_mbo_analysis`（另一种 MBO 数据来源）
#
# <a id="data-requirements"></a>
#
# ## 数据要求
#
# 以下两条命令分别列出可用文件、下载默认的 ITCH 样本：
#
# ```bash
# python data/equities/market/microstructure/nasdaq_itch_download.py --list   # List available files
# python data/equities/market/microstructure/nasdaq_itch_download.py          # Download default sample
# ```
#
# <!-- ml4t-zh-fence:4a06bec9d2a9c1cb -->
# **代码注释（中文对照）**
#
# - 第 1 行：列出可用文件
# - 第 2 行：下载默认样本
# <!-- /ml4t-zh-fence -->
#
# 压缩文件约 5GB，来源为 https://emi.nasdaq.com/ITCH/

# %% [markdown]
# <a id="itch-message-types"></a>
#
# ## ITCH 消息类型
#
# [ITCH v5.0 规范](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf)定义了 20 多种消息：
#
# | 类型 | 名称 | 说明 |
# |------|------|-------------|
# | **S** | 系统事件 | 开市、收市等事件 |
# | **R** | 股票目录 | 证券代码及相关属性 |
# | **H** | 交易状态变更 | 停牌、暂停和恢复交易 |
# | **Y** | Reg SHO 限制 | 卖空价格测试限制 |
# | **L** | 市场参与者 | 做市商席位状态 |
# | **V** | 全市场熔断（MWCB）跌幅档位 | 触发全市场熔断的水平 |
# | **W** | MWCB 状态 | 熔断阈值是否被触及 |
# | **A** | 新增委托 | 新限价单进入订单簿 |
# | **F** | 新增委托（MPID） | 同 A，另含市场参与者标识 |
# | **E** | 委托成交 | 簿上已有订单部分或全部成交 |
# | **C** | 带价格的委托成交 | 按不同价格执行（隐藏订单） |
# | **X** | 部分撤单 | 撤销部分剩余数量 |
# | **D** | 删除委托 | 从簿中移除整笔委托 |
# | **U** | 替换委托 | 通过撤旧加新改变价格或数量 |
# | **P** | 成交 | 非展示订单的成交 |
# | **Q** | 集合竞价成交 | 开盘或收盘集合竞价撮合 |
# | **B** | 撤销成交 | 取消一笔已经报告的成交 |
# | **I** | NOII | 集合竞价的净订单不平衡指标 |
# | **J** | LULD 竞价价格区间 | 涨跌幅限制的价格带 |
# | **K** | IPO 报价期 | 首次公开发行的报价时间安排 |
#
# 按时间顺序合并这些消息，即可重建任意时点的订单簿。

# %%
# 中文说明
# 纳斯达克 TotalView-ITCH 订单簿数据解析：将 ITCH 二进制协议解码为结构化消息。
"""NASDAQ TotalView-ITCH: Order Book Data Parsing — parse ITCH binary protocol into structured messages."""

import gzip
import os
import shutil
import struct
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from time import time

import polars as pl
from itch_message_specs import (
    FMT_DICT,
    MESSAGE_SPECS,
    NT_DICT,
    flush_to_parquet,
    parse_price4,
    parse_timestamp,
    print_message_formats,
)
from tqdm.auto import tqdm

from data import load_nasdaq_itch
from utils.paths import display_path

# %% tags=["parameters"]
SKIP_PARSING = False
# 停止前读取的消息数。设为 None 会解析整个交易时段，随附的输出就是这样生成的；第一次试用可设为较小数值。
MAX_MESSAGES = None

# %% [markdown]
# 解析器从一个目录读取，再写入另一个目录。`load_nasdaq_itch(get_base_path=True)` 根据仓库的数据配置定位解析后消息的根目录，避免在这里写死路径，同一 Notebook 因而能在本地检出目录和 Docker 镜像中运行。相邻的 `raw/` 目录存放原始二进制文件，也是下载脚本的写入位置。
#
# `must_exist=False` 允许从空环境开始。对本章其他 Notebook 而言，缺少 `messages/` 目录意味着应先下载数据，此时加载器报错合理。本 Notebook 负责创建它，因此即使目录尚不存在，也需要先取得目标位置。第 4 节即将写入数据时才创建目录。若在此处创建，没有原始行情的机器也会留下空目录，导致加载器不再按预期报错。

# %%
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True, must_exist=False)
ITCH_RAW_DIR = MESSAGE_DIR.parent / "raw"

# 显示文字：原始 ITCH 二进制文件（输入）：`{display_path(ITCH_RAW_DIR)}`
print(f"Raw ITCH binary (input):  {display_path(ITCH_RAW_DIR)}")
# 显示文字：已解析消息（输出）：`{display_path(MESSAGE_DIR)}`
print(f"Parsed messages (output): {display_path(MESSAGE_DIR)}")
raw_present = ITCH_RAW_DIR.exists() and next(ITCH_RAW_DIR.iterdir(), None) is not None
# 显示文字：原始二进制文件是否存在：`{raw_present}`
print(f"Raw binary present: {raw_present}")
if not raw_present:
    print(
        "  Fetch it first: "
        "uv run python data/equities/market/microstructure/nasdaq_itch_download.py"
    )


def message_type_dirs() -> list[Path]:
    # 中文说明
    # 解析后的消息类型子目录，每种均用一个大写字母命名。
    #
    # 第 4 节运行前为空。机器若从未解析过数据，连 `messages/` 本身也不存在，所以列举消息类型的单元都通过这里查询。
    """Parsed message-type subdirectories, one uppercase letter each.

    Empty before Section 4 has run: `messages/` itself does not exist on a machine that
    has never parsed, so every cell that lists message types goes through here.
    """
    if not MESSAGE_DIR.exists():
        return []
    return [
        d
        for d in sorted(MESSAGE_DIR.iterdir())
        if d.is_dir() and len(d.name) == 1 and d.name.isupper()
    ]


# %% [markdown]
# <a id="1-message-specifications"></a>
#
# ## 1. 消息规范
#
# 每种 ITCH 消息的二进制结构固定。`itch_message_specs.py` 使用 Python 的 `struct` 模块定义格式，格式码如下：
#
# - `H` = 无符号短整数（2 字节）
# - `I` = 无符号整数（4 字节）
# - `Q` = 无符号长长整数（8 字节）
# - `s` = 字符（1 字节），`Ns` = N 个字符
# - `>` = 大端字节序

# %%
# 显示消息格式（从 utils/itch_message_specs.py 加载）
print_message_formats()

# %% [markdown]
# <a id="2-binary-parsing-example"></a>
#
# ## 2. 二进制解析示例
#
# 构造并解析一条新增委托（Add Order）消息，观察二进制解析如何工作。

# %% [markdown]
# 手工打包一条消息，最快能看清字段布局。新增委托的格式为 `>HH6sQsI8sI`：大端字节序、两个无符号短整数、六字节时间戳、八字节委托引用号、单字符买卖方向、股数、填充至八个字符的证券代码，以及价格。下面解包取得的正是这些字段。

# %%
sample_add_order = struct.pack(
    ">HH6sQsI8sI",
    1234,  # stock_locate：证券定位码
    5678,  # tracking_number：跟踪编号
    b"\x00\x00\x00\x00\x00\x01",  # 时间戳（1 纳秒）
    9876543210,  # order_reference_number：委托引用号
    b"B",  # buy_sell_indicator：买卖方向标志
    100,  # 股数
    b"AAPL    ",  # 证券代码（填充至 8 个字符）
    1500000,  # 价格：隐含四位小数，此处代表 $150
)

# 显示文字：原始新增委托消息（`{len(sample_add_order)}` 字节）：
print(f"Raw Add Order message ({len(sample_add_order)} bytes):")
print(f"  Hex: {sample_add_order.hex()}")

# %%
# 按已定义的 struct 格式解析二进制数据
parsed = struct.unpack(FMT_DICT["A"], sample_add_order)
add_order = NT_DICT["A"]._make(parsed)

# 显示文字：解析后的新增委托消息：
print("Parsed Add Order Message:")
print("-" * 40)
for field, value in add_order._asdict().items():
    if isinstance(value, bytes):
        value = value.decode("ascii").strip()
    print(f"  {field:25}: {value}")

# %%
# 用 utils.itch_message_specs 中的辅助函数转换字段
ts_ns = parse_timestamp(add_order.timestamp)
price = parse_price4(add_order.price)

# 显示文字：时间戳：`{ts_ns:,}` 纳秒，即午夜后 `{ts_ns / 1000000000.0:.9f}` 秒
print(f"Timestamp: {ts_ns:,} nanoseconds = {ts_ns / 1e9:.9f} seconds after midnight")
# 显示文字：价格：$`{price:.4f}`
print(f"Price: ${price:.4f}")

# %% [markdown]
# <a id="3-what-the-pipeline-holds-right-now"></a>
#
# ## 3. 查看流程当前有哪些数据
#
# 解析前先清点数据。输入是原始二进制文件，输出是按消息类型划分的 Parquet 目录，两者都可能不存在。首次运行时，输出目录为空，直到第 4 节写入才会有内容。第 5 节在确实有数据可读时再加载已解析消息。

# %%
# 检查本地有哪些可用数据
# 显示文字：ITCH 数据流程状态：
print("ITCH Data Pipeline Status:")
print("-" * 50)

# 第 1 步：下载的原始二进制文件
raw_files = []
if ITCH_RAW_DIR.exists():
    raw_files = list(ITCH_RAW_DIR.glob("*.gz")) + list(ITCH_RAW_DIR.glob("*.bin"))
# 显示文字：原始二进制文件数：`{len(raw_files)}`
print(f"Raw binary files: {len(raw_files)}")
for f in raw_files:
    print(f"  {f.name} ({f.stat().st_size / 1e9:.2f} GB)")

# 第 2 步：已解析消息（一个大写字母对应一种消息类型）
parsed_types = message_type_dirs()
parsed_with_data = [d for d in parsed_types if list(d.glob("*.parquet"))]
# 显示文字：已解析的消息类型数：`{len(parsed_with_data)}`
print(f"Parsed message types: {len(parsed_with_data)}")
for msg_dir in parsed_with_data:
    name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
    n_files = len(list(msg_dir.glob("*.parquet")))
    print(f"  {msg_dir.name} ({name}): {n_files} files")

# %% [markdown]
# <a id="4-full-parser-implementation"></a>
#
# ## 4. 完整解析器实现
#
# 以下 Python 解析器重在易读，每次处理一条消息。这样能看清每一步，也意味着一个完整交易日约需二十分钟。第 6 节介绍 Rust 解析器；它输出同一套 Parquet 模式，适合运行多个交易日。


# %% [markdown]
# <a id="parser-helpers"></a>
#
# ### 解析辅助函数
#
# 解析过程分成三个函数。`read_frame` 从文件取出下一条消息，返回类型和原始字节；`decode_message` 将字节转为由 Python 值组成的字典；`parse_itch_file` 负责循环、缓冲已解码消息及分批写出。


# %%
def read_frame(f, pbar) -> tuple[str, bytes] | None:
    # 中文说明
    # 读取一帧 ITCH 消息：2 字节长度、1 字节类型，随后是有效载荷。
    #
    # 成功时返回 (msg_type, payload)；遇到文件结束或帧截断时返回 None。
    """Read one ITCH message frame: 2-byte length + 1-byte type + payload.

    Returns (msg_type, payload) on success, or None on EOF/truncation.
    """
    # 前缀用 2 字节大端整数表示消息长度，包含类型字节
    length_bytes = f.read(2)
    if len(length_bytes) < 2:
        return None
    pbar.update(2)

    msg_size = int.from_bytes(length_bytes, "big")

    # 用 1 字节表示消息类型
    msg_type_byte = f.read(1)
    if len(msg_type_byte) < 1:
        # 显示文字：警告：字节位置 `{f.tell()}` 处消息已截断，缺少预期的类型字节
        print(f"\nWarning: Truncated message at byte {f.tell()}, expected type byte")
        return None
    pbar.update(1)

    msg_type = msg_type_byte.decode("ascii")

    # 有效载荷长度等于 msg_size - 1，因为 msg_size 包含类型字节
    payload = f.read(msg_size - 1)
    if len(payload) < msg_size - 1:
        # 显示文字：警告：类型为 `{msg_type}` 的消息载荷已截断
        print(f"\nWarning: Truncated payload for message type {msg_type}")
        return None
    pbar.update(msg_size - 1)

    return msg_type, payload


# %% [markdown]
# 将二进制有效载荷解码为 Python 字典，把原始时间戳字节转为整数纳秒，把字节串转为去除填充空白的 ASCII 文本。


# %%
def decode_message(msg_type: str, payload: bytes) -> dict | None:
    # 中文说明
    # 将二进制载荷解包为字典，并转换时间戳和字符串。
    #
    # 成功时返回已解析的消息字典；发生 struct 错误时返回 None。
    """Unpack binary payload into a dict, converting timestamps and strings.

    Returns parsed message dict, or None on struct error.
    """
    try:
        parsed = struct.unpack(FMT_DICT[msg_type], payload)
        msg = NT_DICT[msg_type]._make(parsed)._asdict()
    except struct.error:
        return None

    # 转换时间戳，单位为自午夜起的纳秒数
    if "timestamp" in msg:
        msg["timestamp"] = int.from_bytes(msg["timestamp"], "big")

    # 解码字符串字段
    for field, value in msg.items():
        if isinstance(value, bytes):
            msg[field] = value.decode("ascii").strip()

    return msg


# %% [markdown]
# 主解析器按顺序读取二进制文件，先缓冲解码后的消息，再定期写入 Parquet，以限制内存用量。


# %%
def parse_itch_file(
    itch_file: Path,
    trading_day: date,
    output_dir: Path,
    max_buffered_messages: int = 10_000_000,
    max_messages: int | None = None,
) -> dict[str, int]:
    # 中文说明
    # 解析 ITCH 二进制文件，将消息存储为 Parquet。
    #
    # 参数：
    #     itch_file：二进制 ITCH 文件路径（.bin，而非 .gz）。
    #     trading_day：用于构造时间戳的交易日期。
    #     output_dir：Parquet 输出目录，每种消息类型一个子目录。
    #     max_buffered_messages：触发写出的阈值，以缓冲消息总数计。
    #     max_messages：可选的测试消息数上限。
    #
    # 返回值：
    #     记录各消息类型数量的字典。
    """Parse ITCH binary file and store messages as Parquet.

    Args:
        itch_file: Path to binary ITCH file (.bin, not .gz).
        trading_day: Trading date for timestamp construction.
        output_dir: Directory for Parquet output (one subdir per message type).
        max_buffered_messages: Flush threshold (total buffered messages).
        max_messages: Optional limit for testing.

    Returns:
        Dictionary with message type counts.
    """
    # 交易日的午夜时间戳（ITCH 时间戳是以纳秒计的偏移量）
    base_ts = datetime(trading_day.year, trading_day.month, trading_day.day)
    file_counters: dict[str, int] = defaultdict(int)

    buffers = defaultdict(list)
    counts = Counter()
    file_size = itch_file.stat().st_size
    start_time = time()

    with (
        itch_file.open("rb") as f,
        tqdm(total=file_size, desc="Parsing ITCH", unit="B", unit_scale=True) as pbar,
    ):
        while True:
            if max_messages and sum(counts.values()) >= max_messages:
                # 显示文字：已达到上限：`{max_messages:,}` 条消息
                print(f"\nLimit reached: {max_messages:,} messages")
                break

            frame = read_frame(f, pbar)
            if frame is None:
                break
            msg_type, payload = frame
            counts[msg_type] += 1

            if msg_type not in FMT_DICT:
                continue

            msg = decode_message(msg_type, payload)
            if msg is None:
                continue

            # 检查是否已到消息末尾
            if msg_type == "S" and msg.get("event_code") == "C":
                # 显示文字：消息结束
                print("\nEnd of Messages")
                flush_to_parquet(buffers, output_dir, base_ts, file_counters)
                break

            buffers[msg_type].append(msg)

            # 定期写出缓冲区
            if sum(len(v) for v in buffers.values()) >= max_buffered_messages:
                flush_to_parquet(buffers, output_dir, base_ts, file_counters)

    # 最后一次写出缓冲区
    if any(buffers.values()):
        flush_to_parquet(buffers, output_dir, base_ts, file_counters)

    elapsed = time() - start_time
    total = sum(counts.values())
    # 显示文字：已在 `{elapsed:.1f}` 秒内解析 `{total:,}` 条消息，速度为 `{total / elapsed:,.0f}` 条/秒
    print(f"Parsed {total:,} messages in {elapsed:.1f}s ({total / elapsed:,.0f} msg/s)")

    return dict(counts)


# %%
# 查找 ITCH 数据文件；若已设置 SKIP_PARSING 则跳过
if SKIP_PARSING:
    # 显示文字：SKIP_PARSING=True：跳过 ITCH 二进制解析，使用预解析数据
    print("SKIP_PARSING=True: skipping ITCH binary parsing (uses pre-parsed data)")
    itch_file = None
    counts = {}
else:
    # 清除已有解析数据，防止模式冲突（不同版本解析器可能产生不同模式）。若要跳过清理并使用现有数据，设置 ITCH_KEEP_EXISTING=1。
    clear_existing = os.environ.get("ITCH_KEEP_EXISTING", "0") != "1"
    if clear_existing and MESSAGE_DIR.exists() and list(MESSAGE_DIR.glob("*/part-*.parquet")):
        # 显示文字：正在清理 `{MESSAGE_DIR}` 中已有的解析数据
        print(f"Clearing existing parsed data in {MESSAGE_DIR}")
        # 显示文字：（设置 ITCH_KEEP_EXISTING=1 可保留已有数据）
        print("  (Set ITCH_KEEP_EXISTING=1 to keep existing data)")
        shutil.rmtree(MESSAGE_DIR)
        MESSAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 查找已压缩或未压缩的 ITCH 文件
    gz_files = list(ITCH_RAW_DIR.glob("*.gz")) if ITCH_RAW_DIR.exists() else []
    bin_files = list(ITCH_RAW_DIR.glob("*.bin")) if ITCH_RAW_DIR.exists() else []

    if not gz_files and not bin_files:
        raise FileNotFoundError(
            f"No raw ITCH binary found at {ITCH_RAW_DIR}.\n"
            "Download first:\n"
            "  uv run python data/equities/market/microstructure/nasdaq_itch_download.py"
        )

# %%
# 如有需要，先解压，再提取交易日期
if not SKIP_PARSING and (gz_files or bin_files):
    # 优先使用未压缩文件，否则执行解压
    if bin_files:
        itch_file = bin_files[0]
        # 显示文字：找到未压缩文件：`{itch_file.name}`
        print(f"Found uncompressed: {itch_file.name}")
    else:
        gz_file = gz_files[0]
        itch_file = gz_file.with_suffix(".bin")

        if not itch_file.exists():
            print(f"Decompressing {gz_file.name}...")
            with gzip.open(gz_file, "rb") as f_in, open(itch_file, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            # 显示文字：已创建 `{itch_file.name}`（`{itch_file.stat().st_size / 1000000000.0:.1f}` GB）
            print(f"Created: {itch_file.name} ({itch_file.stat().st_size / 1e9:.1f} GB)")
        else:
            print(f"Found: {itch_file.name}")

    # 从文件名提取交易日期（格式为 MMDDYYYY.NASDAQ_ITCH50.bin）
    date_str = itch_file.stem.split(".")[0]
    if len(date_str) == 8 and date_str.isdigit():
        trading_day = date(int(date_str[4:8]), int(date_str[:2]), int(date_str[2:4]))
    else:
        trading_day = date(2020, 1, 30)  # 备用处理

    # 显示文字：交易日：`{trading_day}`
    print(f"Trading day: {trading_day}")

    # 解析 ITCH 文件（参考机器上解析一整天约需 22 分钟）
    if itch_file and itch_file.exists():
        # 此处才创建目录。若在解析路径时就创建，找不到原始二进制文件的运行会留下空的 messages/ 目录，导致本章所有后续 Notebook 的 load_nasdaq_itch 不再报错。
        MESSAGE_DIR.mkdir(parents=True, exist_ok=True)
        counts = parse_itch_file(
            itch_file=itch_file,
            trading_day=trading_day,
            output_dir=MESSAGE_DIR,
            max_messages=MAX_MESSAGES,
        )

        # 显示文字：各类型的消息数：
        print("\nMessage counts:")
        for msg_type, count in sorted(counts.items(), key=lambda x: -x[1]):
            name = MESSAGE_SPECS.get(msg_type, {}).get("name", "Unknown")
            print(f"  {msg_type} ({name:25}): {count:>10,}")

# %% [markdown]
# <a id="5-message-type-analysis"></a>
#
# ## 5. 消息类型分析
#
# 解析器已为每种消息写出一个 Parquet 目录，现在可以读回。下方单元要加载成交消息（`P`），因此先做断言。完整交易时段总会有成交，`P` 目录为空代表解析未完成。这个判断仅适用于完整解析；设定 `MAX_MESSAGES` 后，可能在第一笔成交报告前停止，此时只说明尚未出现成交，后续单元将使用这次试运行实际写出的类型。

# %%
trade_dir = MESSAGE_DIR / "P"
trade_files = sorted(trade_dir.glob("*.parquet")) if trade_dir.exists() else []

if not trade_files and MAX_MESSAGES is not None:
    # 显示文字：`{display_path(trade_dir)}` 下无成交消息：本次解析在 `{MAX_MESSAGES:,}` 条消息后停止，`P` 不一定这么早出现。将 MAX_MESSAGES 设置为 None 可读取整个交易时段。
    print(
        f"No trade messages under {display_path(trade_dir)}: the parse stopped after "
        f"{MAX_MESSAGES:,} messages and a `P` need not appear that early. "
        "Set MAX_MESSAGES to None to read the whole session."
    )
else:
    assert trade_files, (
        f"No parsed trade messages at {trade_dir}.\n"
        "Section 4 writes them from the raw binary. If SKIP_PARSING is True, it was skipped\n"
        "and the store has to have been written by an earlier run or by the Rust parser of\n"
        "Section 6. If the raw binary is missing, fetch it first:\n"
        "  uv run python data/equities/market/microstructure/nasdaq_itch_download.py"
    )

    trades = pl.read_parquet(trade_dir / "*.parquet")
    # 显示文字：已载入 `{len(trades):,}` 条成交消息
    print(f"Loaded {len(trades):,} trade messages")
    print(f"Columns: {trades.columns}")

# %%
# 消息类型分布：用惰性扫描计数，无需载入全部数据
written = [d for d in message_type_dirs() if list(d.glob("*.parquet"))]
# 显示文字：已解析的消息类型：
print("Parsed Message Types:")
print("-" * 50)
if not written:
    # 显示文字：尚无解析数据，第 4 节将从原始二进制文件生成这些数据。
    print("  Nothing parsed yet - Section 4 writes these from the raw binary.")
for msg_dir in written:
    count = pl.scan_parquet(msg_dir / "*.parquet").select(pl.len()).collect().item()
    name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
    print(f"  {msg_dir.name} ({name:25}): {count:>12,} messages")

# %%
# 检查模式兼容性：验证每种消息类型都可以读回
written = [d for d in message_type_dirs() if list(d.glob("*.parquet"))]
# 显示文字：模式兼容性检查：
print("Schema Compatibility Check:")
print("-" * 50)
if not written:
    # 显示文字：尚无解析数据，第 4 节将从原始二进制文件生成这些数据。
    print("  Nothing parsed yet - Section 4 writes these from the raw binary.")
for msg_dir in written:
    try:
        sample = pl.scan_parquet(msg_dir / "*.parquet").head(5).collect()
        name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
        # 显示文字：[OK] `{msg_dir.name}`（`{name:25}`）：列 = `{list(sample.columns)[:4]}`……
        print(f"  [OK] {msg_dir.name} ({name:25}): cols={list(sample.columns)[:4]}...")
    except Exception as e:
        print(f"  [FAIL] {msg_dir.name}: {e}")

# %% [markdown]
# <a id="6-production-parsing-with-rust"></a>
#
# ## 6. 在生产中使用 Rust 解析
#
# 上面的 Python 解析器每次循环解码一条消息，一个交易日有几亿条。Rust 版本处理同一协议时通过内存映射读取文件，对各条消息就地解包，省去了逐条解释执行的开销，也不必把已解码的消息留在内存里。
#
# **代码仓库**：[github.com/ml4t/itch-parser](https://github.com/ml4t/itch-parser)
#
# 书中表 3.1 的对比在一台机器上使用同一个 13 GB 文件：Python 约需二十三分钟和 8 GB 内存；Rust 用时不足五分钟，内存低于 500 MB。实际用时会随磁盘和 CPU 而变化，这些数字应作数量级比较。差距大到足以决定选哪种解析器，却不稳定到可以精确报告两者的倍数。前面输出的吞吐量，是在实际运行本 Notebook 的机器上对 Python 一侧的测量。
#
# <a id="installation"></a>
#
# ### 安装
#
# 下面先克隆仓库，再构建发布版可执行文件。
#
# ```bash
# # Clone the repository
# git clone https://github.com/ml4t/itch-parser.git
# cd itch-parser
#
# # Build release binary
# cargo build --release
# ```
#
# <!-- ml4t-zh-fence:7cb930da799376be -->
# **代码注释（中文对照）**
#
# - 第 1 行：克隆仓库
# - 第 5 行：构建发布版二进制程序
# <!-- /ml4t-zh-fence -->
#
# <a id="usage"></a>
#
# ### 用法
#
# 第一条命令说明语法，既支持 .gz 文件也支持未压缩文件；第二条是具体示例。
#
# ```bash
# # Parse ITCH file (works with .gz or uncompressed)
# ./target/release/itch_parser <input_file> <output_dir> <MMDDYYYY>
#
# # Example
# ./target/release/itch_parser data/01302020.NASDAQ_ITCH50.gz ./messages 01302020
# ```
#
# <!-- ml4t-zh-fence:fd4aa04eb6f2d883 -->
# **代码注释（中文对照）**
#
# - 第 1 行：解析 ITCH 文件（支持 .gz 压缩或未压缩文件）
# - 第 4 行：示例
# <!-- /ml4t-zh-fence -->
#
# 输出与 Python 解析器相同，都是按消息类型分区的 Parquet 文件，兼容本 Notebook 的 Python 代码及下游分析。
#
# <a id="when-to-use-which"></a>
#
# ### 如何选择解析器
#
# | 用途 | 建议 |
# |----------|---------------|
# | 学习协议 | Python（本 Notebook） |
# | 排查解析问题 | Python |
# | 处理单日数据 | 均可 |
# | 多日回测 | **Rust** |
# | 生产流程 | **Rust** |
#
# 两个解析器写出的 Parquet 模式相同，因此无论采用哪一个，当日结果都能原样用于后续所有 Notebook。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **协议按逐笔委托记录。** 每条改变订单簿的消息都标明所操作的具体委托，时间戳精确到纳秒，因此可以重建订单簿。市场事件 `S`、股票目录 `R` 和竞价撮合 `Q` 属于交易时段层面的消息，不带委托引用号，描述的是交易场所而非单笔委托。
# 2. **七种消息维持订单簿。** `A` 与 `F` 新增委托，`E` 与 `C` 对已有委托撮合成交，`X` 部分撤单，`D` 删除委托，`U` 替换委托。
# 3. **数值以编码形式传送。** 价格是隐含四位小数的整数，时间戳是自午夜起算的纳秒偏移，两者都应先转换再使用。
# 4. **解析时分批处理。** 按消息类型缓冲并分批写入 Parquet，使无法一次装入内存的全天数据也能解析。
# 5. **按天数选择解析器。** Python 易读，每天约需二十分钟；Rust 生成相同模式的文件，用时只是其中一小部分。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 这里只覆盖一个交易场所。纳斯达克 ITCH 记录路由至纳斯达克的活动，而非全市场综合成交带。因此，这里的计数只代表该场所在某只证券交易中所占的一部分。
# - 对不在 `FMT_DICT` 中的消息类型，只做计数并跳过，不进行解码。
# - 上文引用的 Rust 耗时源于别处在一台机器上的测量，本 Notebook 只自行计时了 Python 解析过程。
#
# <a id="next-steps"></a>
#
# ### 后续学习
#
# - **订单簿重建**：`02_itch_lob_reconstruction`
# - **交易活动概览**：`05_itch_trading_activity`（包括 E/C 消息补充信息）
#
# ---
#
# <a id="reference"></a>
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*（《交易、报价与价格：显微镜下的金融市场》）。
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
