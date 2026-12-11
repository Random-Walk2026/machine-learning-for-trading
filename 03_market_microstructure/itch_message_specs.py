# 中文说明
# NASDAQ TotalView-ITCH 5.0 消息规范。
#
# 本模块定义了 ITCH 协议的二进制消息格式。
# 教学用的 Python 解析器和生产用的 Rust 解析器都使用这些格式。
#
# 参考资料：https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf
"""NASDAQ TotalView-ITCH 5.0 Message Specifications.

This module defines the binary message formats for the ITCH protocol.
Used by both Python (educational) and Rust (production) parsers.

Reference: https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf
"""

import struct
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import polars as pl

# ITCH 5.0 消息规范
# 每种消息都有固定的二进制结构，由字段名和 struct 格式代码定义。
# 格式代码：H=uint16，I=uint32，Q=uint64，s=char，Ns=N 个字符
MESSAGE_SPECS = {
    "S": {  # 系统事件
        "name": "System Event",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("event_code", "s"),
        ],
    },
    "R": {  # 股票目录
        "name": "Stock Directory",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("market_category", "s"),
            ("financial_status", "s"),
            ("round_lot_size", "I"),
            ("round_lots_only", "s"),
            ("issue_classification", "s"),
            ("issue_subtype", "2s"),
            ("authenticity", "s"),
            ("short_sale_threshold", "s"),
            ("ipo_flag", "s"),
            ("luld_reference_price_tier", "s"),
            ("etp_flag", "s"),
            ("etp_leverage_factor", "I"),
            ("inverse_indicator", "s"),
        ],
    },
    "A": {  # 新增订单（不含 MPID）
        "name": "Add Order",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("buy_sell_indicator", "s"),
            ("shares", "I"),
            ("stock", "8s"),
            ("price", "I"),
        ],
    },
    "F": {  # 新增订单（含 MPID）
        "name": "Add Order MPID",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("buy_sell_indicator", "s"),
            ("shares", "I"),
            ("stock", "8s"),
            ("price", "I"),
            ("attribution", "4s"),
        ],
    },
    "E": {  # 订单成交
        "name": "Order Executed",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("executed_shares", "I"),
            ("match_number", "Q"),
        ],
    },
    "C": {  # 订单成交（含成交价）
        "name": "Order Executed with Price",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("executed_shares", "I"),
            ("match_number", "Q"),
            ("printable", "s"),
            ("execution_price", "I"),
        ],
    },
    "X": {  # 撤销订单
        "name": "Order Cancel",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("cancelled_shares", "I"),
        ],
    },
    "D": {  # 删除订单
        "name": "Order Delete",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
        ],
    },
    "U": {  # 替换订单
        "name": "Order Replace",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("original_order_reference_number", "Q"),
            ("new_order_reference_number", "Q"),
            ("shares", "I"),
            ("price", "I"),
        ],
    },
    "P": {  # 成交（非集合竞价）
        "name": "Trade",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("buy_sell_indicator", "s"),
            ("shares", "I"),
            ("stock", "8s"),
            ("price", "I"),
            ("match_number", "Q"),
        ],
    },
    "Q": {  # 集合竞价成交
        "name": "Cross Trade",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("shares", "Q"),
            ("stock", "8s"),
            ("cross_price", "I"),
            ("match_number", "Q"),
            ("cross_type", "s"),
        ],
    },
    "H": {  # 股票交易状态变更
        "name": "Trading Action",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("trading_state", "s"),
            ("reserved", "s"),
            ("reason", "4s"),
        ],
    },
    "Y": {  # Reg SHO 卖空价格测试限制标志
        "name": "Reg SHO Restriction",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("reg_sho_action", "s"),
        ],
    },
    "L": {  # 市场参与者的做市角色与状态
        "name": "Market Participant Position",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("mpid", "4s"),
            ("stock", "8s"),
            ("primary_market_maker", "s"),
            ("market_maker_mode", "s"),
            ("market_participant_state", "s"),
        ],
    },
    "V": {  # 全市场熔断（MWCB）下跌触发点位
        "name": "MWCB Decline Level",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("level_1", "Q"),
            ("level_2", "Q"),
            ("level_3", "Q"),
        ],
    },
    "W": {  # 全市场熔断（MWCB）状态
        "name": "MWCB Status",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("breached_level", "s"),
        ],
    },
    "J": {  # LULD 集合竞价价格区间
        "name": "LULD Auction Collar",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("auction_collar_reference_price", "I"),
            ("upper_auction_collar_price", "I"),
            ("lower_auction_collar_price", "I"),
            ("auction_collar_extension", "I"),
        ],
    },
    "K": {  # IPO 报价时段更新
        "name": "IPO Quoting Period",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("ipo_quotation_release_time", "I"),
            ("ipo_quotation_release_qualifier", "s"),
            ("ipo_price", "I"),
        ],
    },
    "B": {  # 已撤销的成交
        "name": "Broken Trade",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("match_number", "Q"),
        ],
    },
    "I": {  # NOII（净订单失衡指标）
        "name": "NOII",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("paired_shares", "Q"),
            ("imbalance_shares", "Q"),
            ("imbalance_direction", "s"),
            ("stock", "8s"),
            ("far_price", "I"),
            ("near_price", "I"),
            ("current_reference_price", "I"),
            ("cross_type", "s"),
            ("price_variation_indicator", "s"),
        ],
    },
}

# 系统事件代码（用于 S 型消息）
EVENT_CODES = {
    "O": "Start of Messages",
    "S": "Start of System Hours",
    "Q": "Start of Market Hours",
    "M": "End of Market Hours",
    "E": "End of System Hours",
    "C": "End of Messages",
}

# 从 struct 格式代码到 Polars 数据类型的映射
# 用于在输出 Parquet 文件时显式转换类型
_STRUCT_TO_POLARS = {
    "H": pl.UInt16,  # 无符号短整型（2 字节）
    "I": pl.UInt32,  # 无符号整型（4 字节）
    "Q": pl.UInt64,  # 无符号长长整型（8 字节）
}


def build_parsers(specs: dict | None = None) -> tuple[dict, dict]:
    # 中文说明
    # 为每种消息类型构建具名元组类型和 struct 格式字符串。
    #
    # 参数：
    #     specs: 消息规范字典。默认为 MESSAGE_SPECS。
    #
    # 返回值：
    #     元组 (namedtuples_dict, format_strings_dict)
    """Build namedtuples and struct format strings for each message type.

    Args:
        specs: Message specifications dict. Defaults to MESSAGE_SPECS.

    Returns:
        Tuple of (namedtuples_dict, format_strings_dict)
    """
    if specs is None:
        specs = MESSAGE_SPECS

    namedtuples = {}
    formats = {}

    for msg_type, spec in specs.items():
        fields = [f[0] for f in spec["fields"]]
        fmt_codes = [f[1] for f in spec["fields"]]

        namedtuples[msg_type] = namedtuple(msg_type, fields)
        formats[msg_type] = ">" + "".join(fmt_codes)  # 大端字节序

    return namedtuples, formats


def build_parquet_schemas(specs: dict | None = None) -> dict[str, dict[str, pl.DataType]]:
    # 中文说明
    # 根据消息规范生成 Parquet 模式定义。
    #
    # 仅包含需要显式转换类型的字段（数值类型）。
    # 解析时对字符串字段和时间戳作专门处理。
    #
    # 参数：
    #     specs: 消息规范字典。默认为 MESSAGE_SPECS。
    #
    # 返回值：
    #     字典，键为消息类型，值为列名到数据类型的映射。
    """Generate Parquet schema definitions from message specifications.

    Only includes fields that need explicit casting (numeric types).
    String fields and timestamp are handled specially during parsing.

    Args:
        specs: Message specifications dict. Defaults to MESSAGE_SPECS.

    Returns:
        Dict mapping message type to column->dtype mappings.
    """
    if specs is None:
        specs = MESSAGE_SPECS

    schemas = {}

    for msg_type, spec in specs.items():
        schema = {}
        for field_name, fmt_code in spec["fields"]:
            # 跳过时间戳（单独处理）和字符串字段
            if fmt_code == "6s" or fmt_code.endswith("s"):
                continue

            # 将 struct 格式映射到 Polars 数据类型
            if fmt_code in _STRUCT_TO_POLARS:
                schema[field_name] = _STRUCT_TO_POLARS[fmt_code]

        schemas[msg_type] = schema

    return schemas


# 预先构建解析器和模式，以便直接使用
NT_DICT, FMT_DICT = build_parsers()
PARQUET_SCHEMAS = build_parquet_schemas()


def parse_timestamp(ts_bytes: bytes) -> int:
    # 中文说明
    # 将 6 字节的 ITCH 时间戳转换为自午夜起经过的纳秒数。
    """Convert 6-byte ITCH timestamp to nanoseconds since midnight."""
    return int.from_bytes(ts_bytes, byteorder="big")


def parse_price4(price_int: int) -> float:
    # 中文说明
    # 将 ITCH price4 格式的价格（隐含 4 位小数）转换为浮点数。
    """Convert ITCH price4 format (4 implied decimals) to float."""
    return price_int / 10000


def get_message_size(msg_type: str) -> int:
    # 中文说明
    # 获取指定类型的消息所占的字节数（不含长度前缀）。
    """Get the byte size of a message type (excluding length prefix)."""
    if msg_type not in FMT_DICT:
        raise ValueError(f"Unknown message type: {msg_type}")
    return struct.calcsize(FMT_DICT[msg_type])


def print_message_formats() -> None:
    # 中文说明
    # 打印所有消息的格式及各自的字节数。
    """Print all message formats with their sizes."""
    # 显示文字：ITCH 消息格式：
    print("ITCH Message Formats:\n")
    for msg_type, spec in MESSAGE_SPECS.items():
        fmt = FMT_DICT[msg_type]
        size = struct.calcsize(fmt)
        print(f"  {msg_type} ({spec['name']:25}): {size:2} bytes - {fmt}")


def flush_to_parquet(
    buffers: dict[str, list[dict]],
    output_dir: Path,
    base_ts: datetime,
    file_counters: dict[str, int],
    schemas: dict[str, dict[str, pl.DataType]] | None = None,
) -> None:
    # 中文说明
    # 将消息缓冲区中的数据写入名称各异的 Parquet 文件。
    #
    # 参数：
    #     buffers: 字典，键为消息类型，值为该类型已解析消息的列表，每条消息以字典表示。
    #     output_dir: Parquet 输出目录（每种消息类型对应一个子目录）。
    #     base_ts: 用于转换为日期时间的基准时间戳（午夜）。
    #     file_counters: 可变字典，用于跟踪每种消息类型的文件序号。
    #     schemas: 可选，用于覆盖默认模式。默认为 PARQUET_SCHEMAS。
    """Write message buffers to Parquet files with unique names.

    Args:
        buffers: Dict mapping message type to list of parsed message dicts.
        output_dir: Directory for Parquet output (one subdir per message type).
        base_ts: Base timestamp (midnight) for datetime conversion.
        file_counters: Mutable dict tracking file indices per message type.
        schemas: Optional schema overrides. Defaults to PARQUET_SCHEMAS.
    """

    if schemas is None:
        schemas = PARQUET_SCHEMAS

    for msg_type, records in buffers.items():
        if not records:
            continue
        df = pl.DataFrame(records)

        # 将列转换为相应的数据类型，以匹配 Rust 解析器的模式
        if msg_type in schemas:
            cast_exprs = [
                pl.col(col).cast(dtype)
                for col, dtype in schemas[msg_type].items()
                if col in df.columns
            ]
            if cast_exprs:
                df = df.with_columns(cast_exprs)

        # 将时间戳从自午夜起经过的纳秒数转换为日期时间
        # 使用 Polars 原生的纳秒精度日期时间类型
        if "timestamp" in df.columns:
            df = df.with_columns(
                (
                    pl.lit(base_ts).cast(pl.Datetime("ns"))
                    + pl.duration(nanoseconds=pl.col("timestamp"))
                ).alias("timestamp")
            )

        out_dir = output_dir / msg_type
        out_dir.mkdir(parents=True, exist_ok=True)

        # 每次将缓冲区写入磁盘时使用唯一的文件名，以免覆盖已有文件
        file_idx = file_counters[msg_type]
        df.write_parquet(out_dir / f"part-{file_idx:06d}.parquet")
        file_counters[msg_type] += 1

    buffers.clear()
