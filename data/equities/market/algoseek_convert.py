# 中文说明
# 将 AlgoSeek CSV 压缩包转换为加载器读取的 Parquet 布局。
#
# AlgoSeek 在 https://algoseek.com/ml-for-trading/ 发布了本书使用的三个数据集，
# 通过 Dropbox 直链提供，无需注册，也无需账号。其中两个采用 CSV 格式，而
# ``data/equities/loader.py`` 中的所有加载器都读取按 Hive 布局存放、用 zstd 压缩的 Parquet 文件，
# 因此，读者下载这两个数据集后，必须先运行本脚本，才能运行使用它们的代码。
#
#     nasdaq-100-constituents-taq-ext.zip   5.9 GB    NASDAQ-100 扩展分钟线
#                                                     505 天，2020-01-02 至 2021-12-31
#     options_daily_greeks_sp500.zip       14.1 GB    标普 500 每日期权链 + 希腊字母指标
#                                                     2017-2021 年共 1,259 天，634 个证券代码
#
# 第三个数据集 ``symbol=AAPL.zip``（67 MB，NASDAQ-100 逐笔成交与报价数据）已采用
# Parquet 格式，布局与 ``load_nasdaq100_taq()`` 扫描的布局一致。它无需转换，只需
# 解压到指定位置。解压时请指定要提取的文件：Dropbox 在该压缩包中写入了一个多余的根目录条目，
# 若省略 ``"*.parquet"``，解压命令会发出警告并以状态码 2 退出：
#
#     unzip -q "symbol=AAPL.zip" "*.parquet" \
#         -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"
#
# 本书使用的第四个数据集是标普 500 日线数据，已随本仓库提供，
# 路径为 ``data/equities/market/sp500/daily_bars.parquet``，无需下载或转换。
#
# 在仓库根目录下运行，每个压缩包运行一次：
#
#     uv run python data/equities/market/algoseek_convert.py \
#         --dataset nasdaq100-minute-bars --source ~/Downloads/nasdaq-100-constituents-taq-ext.zip
#
#     uv run python data/equities/market/algoseek_convert.py \
#         --dataset sp500-options --source ~/Downloads/options_daily_greeks_sp500.zip
#
# ``--source`` 可以指向 ``.zip`` 文件，也可以指向已解压的目录。
# 期权压缩包包含 **1,275,314** 个 gzip 文件，先解压再转换更快：
# 直接从 zip 读取时，每打开一个文件都要承担访问压缩包索引的开销，
# 而解压这么多小文件在任何文件系统上都很慢，在 Windows 上尤其慢。
# 先解压也能节省内存：只要压缩包还开着，即使一行数据都还没解析，
# 仅保留索引就要占用 ~0.9 GB 内存。
#
# 输出位于 ``$ML4T_DATA_PATH`` 下：
#
#     equities/market/nasdaq100/minute_bars/year=YYYY/month=MM.parquet
#     equities/market/sp500/options/year=YYYY/YYYYMMDD.parquet
#
# 期权转换输出的是*原始期权链*。下面三个构建脚本以它为输入，
# 生成笔记本实际加载的数据。请在本脚本运行完毕后运行它们：
#
#     uv run python data/equities/market/sp500/build_options_eda.py
#     uv run python data/equities/market/sp500/build_options_straddles_raw.py
#     uv run python data/equities/market/sp500/materialize_options.py
#
# 两种转换都支持断点续跑：已有的输出分区会被跳过，因此中断后可以从停止处继续。
# 转换 NASDAQ-100 数据时，每解析完一天就会暂存当天的数据，
# 因此，即使在某个月的中途被打断，也会从中断的那一天继续，
# 无需从月初重新开始。传入 ``--force`` 可强制重新构建。
#
# 转换时需要保留的数据量很小：解析后一天的数据约占 ~50 MB，合并时每批也只有几百 MB。
# 但 polars 通过 jemalloc 分配内存，后者默认给每个工作线程分配一个独立的内存分配区，
# 已释放的内存页仍映射在其中。对 NASDAQ-100 压缩包的实测表明，仅这些保留页
# 到第四个月就占用了 3.3 GB 匿名内存，此后一直维持在这一水平，
# 而实际在用的数据只有 ~100 MB。这正是转换进程在内存受限的容器中被终止的原因（#558）。
# 下方的初始化代码让 jemalloc 立即归还已释放的内存页。
# 这样，完整的 24 个月转换可在 2 GB 容器内完成，内存峰值为 1.4 GB，
# 写出的 48,880,176 行数据逐字节一致。这段代码必须在导入 polars 之前运行，
# 因为 jemalloc 只在扩展模块加载时读取一次配置。
#
# 代价是解析吞吐量下降：实测解析十天的数据，默认设置耗时 29.4 s，更改设置后耗时 36.1 s，
# 两者的常驻内存分别为 2,330 MB 和 722 MB。``dirty_decay_ms:1000``
# 不损失解析速度，但只能将常驻内存降至 1,610 MB。对于受容器内存限制的读者来说，
# 这一降幅还不足以解决问题。
"""Convert the AlgoSeek CSV archives to the parquet layout the loaders read.

AlgoSeek publishes three datasets for this book at https://algoseek.com/ml-for-trading/,
as plain Dropbox links with no signup and no account. Two of them are CSV, and every
loader in ``data/equities/loader.py`` reads zstd parquet under a Hive layout, so a
reader who downloads those two cannot run anything until this script has run.

    nasdaq-100-constituents-taq-ext.zip   5.9 GB    NASDAQ-100 extended minute bars
                                                    505 days, 2020-01-02 to 2021-12-31
    options_daily_greeks_sp500.zip       14.1 GB    S&P 500 daily option chains + Greeks
                                                    1,259 days 2017-2021, 634 symbols

The third, ``symbol=AAPL.zip`` (67 MB, NASDAQ-100 trade-and-quote ticks), is already
parquet in the layout ``load_nasdaq100_taq()`` scans. It needs no conversion, only
unzipping into place. Name the members: Dropbox writes a stray root entry into that
archive, and unzipping without ``"*.parquet"`` warns and exits 2:

    unzip -q "symbol=AAPL.zip" "*.parquet" \\
        -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"

The fourth dataset the book uses, the S&P 500 daily bars, ships inside this repository
at ``data/equities/market/sp500/daily_bars.parquet``; nothing to download or convert.

Run from the repository root, once per archive:

    uv run python data/equities/market/algoseek_convert.py \\
        --dataset nasdaq100-minute-bars --source ~/Downloads/nasdaq-100-constituents-taq-ext.zip

    uv run python data/equities/market/algoseek_convert.py \\
        --dataset sp500-options --source ~/Downloads/options_daily_greeks_sp500.zip

``--source`` takes either the ``.zip`` or a directory you have already extracted.
Extracting first is faster for the options archive, which holds **1,275,314** gzip
members: reading them out of the zip pays the archive's index on every open, and
unpacking that many small files is slow on any filesystem and slower on Windows.
Extracting also saves memory - holding that index costs ~0.9 GB for as long as the
archive is open, before a single row is parsed.

Output, under ``$ML4T_DATA_PATH``:

    equities/market/nasdaq100/minute_bars/year=YYYY/month=MM.parquet
    equities/market/sp500/options/year=YYYY/YYYYMMDD.parquet

The options output is the *raw chain*. It is the input to the three build scripts
that produce what the notebooks actually load, and they run after this one:

    uv run python data/equities/market/sp500/build_options_eda.py
    uv run python data/equities/market/sp500/build_options_straddles_raw.py
    uv run python data/equities/market/sp500/materialize_options.py

Both conversions resume: an output partition that already exists is skipped, so an
interrupted run continues where it stopped. The NASDAQ-100 conversion also stages each
day as it is parsed, so a run interrupted midway through a month resumes at the day it
stopped on rather than restarting the month. Pass ``--force`` to rebuild.

The data this holds is small - a parsed day is ~50 MB and an assembly batch a few
hundred - but polars allocates through jemalloc, which by default keeps freed pages
mapped in one arena per worker thread. Measured on the NASDAQ-100 archive, that
retention alone reached 3.3 GB of anonymous memory by the fourth month and stayed
there, against ~100 MB of live data, which is what killed the conversion inside a
memory-capped container (#558). The preamble below makes jemalloc return freed pages
immediately. The full 24-month conversion then completes inside a 2 GB container, peaking
at 1.4 GB and writing the same 48,880,176 rows byte for byte. It has to run before polars
is imported: jemalloc reads its configuration once, when the extension module loads.

The cost is parse throughput: ten days measured 29.4 s at the default and 36.1 s with
this setting, against 2,330 MB and 722 MB of resident memory. ``dirty_decay_ms:1000``
is free but only reaches 1,610 MB, which is not enough to matter for a reader whose
container is the constraint.
"""

from __future__ import annotations

import os

# 在 `import polars` 之前执行，原因见上方的模块文档字符串。
os.environ.setdefault("_RJEM_MALLOC_CONF", "dirty_decay_ms:0,muzzy_decay_ms:0")

import argparse
import gzip
import io
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from utils.downloading import print_section, resolve_data_dir

# --------------------------------------------------------------------------------
# NASDAQ-100 扩展分钟线
# --------------------------------------------------------------------------------

# AlgoSeek 提供 90 列，加载器读取其中的 62 列。舍弃的列包括
# 已有对应成交量列保留下来的笔数列（如 TradeAtBidCount）、本书未使用的 FINRA/PRP
# 细分列，以及在标准模式中由 `symbol` 替代的 SecId。
# 左侧是 CSV 列名，右侧是标准列名。
NASDAQ100_COLUMNS: dict[str, str] = {
    "Date": "date",
    "Ticker": "symbol",
    "TimeBarStart": "time",
    "OpenBarTime": "open_bar_time",
    "OpenBidPrice": "open_bid_price",
    "OpenBidSize": "open_bid_size",
    "OpenAskPrice": "open_ask_price",
    "OpenAskSize": "open_ask_size",
    "FirstTradeTime": "first_trade_time",
    "FirstTradePrice": "first_trade_price",
    "FirstTradeSize": "first_trade_size",
    "HighBidTime": "high_bid_time",
    "HighBidPrice": "high_bid_price",
    "HighBidSize": "high_bid_size",
    "HighAskTime": "high_ask_time",
    "HighAskPrice": "high_ask_price",
    "HighAskSize": "high_ask_size",
    "HighTradeTime": "high_trade_time",
    "HighTradePrice": "high_trade_price",
    "HighTradeSize": "high_trade_size",
    "LowBidTime": "low_bid_time",
    "LowBidPrice": "low_bid_price",
    "LowBidSize": "low_bid_size",
    "LowAskTime": "low_ask_time",
    "LowAskPrice": "low_ask_price",
    "LowAskSize": "low_ask_size",
    "LowTradeTime": "low_trade_time",
    "LowTradePrice": "low_trade_price",
    "LowTradeSize": "low_trade_size",
    "CloseBarTime": "close_bar_time",
    "CloseBidPrice": "close_bid_price",
    "CloseBidSize": "close_bid_size",
    "CloseAskPrice": "close_ask_price",
    "CloseAskSize": "close_ask_size",
    "LastTradeTime": "last_trade_time",
    "LastTradePrice": "last_trade_price",
    "LastTradeSize": "last_trade_size",
    "MinSpread": "min_spread",
    "MaxSpread": "max_spread",
    "CancelSize": "cancel_size",
    "VolumeWeightPrice": "vwap",
    "NBBOQuoteCount": "nbbo_quote_count",
    "TradeAtBid": "trade_at_bid",
    "TradeAtBidMid": "trade_at_bid_mid",
    "TradeAtMid": "trade_at_mid",
    "TradeAtMidAsk": "trade_at_mid_ask",
    "TradeAtAsk": "trade_at_ask",
    "TradeAtCrossOrLocked": "trade_at_cross",
    "Volume": "volume",
    "TotalTrades": "total_trades",
    "FinraVolume": "finra_volume",
    "FinraVolumeWeightPrice": "finra_vwap",
    "UptickVolume": "uptick_volume",
    "DowntickVolume": "downtick_volume",
    "RepeatUptickVolume": "repeat_uptick_volume",
    "RepeatDowntickVolume": "repeat_downtick_volume",
    "UnknownTickVolume": "unknown_tick_volume",
    "TradeToMidVolWeight": "trade_to_mid_vol_weight",
    "TradeToMidVolWeightRelative": "trade_to_mid_vol_weight_rel",
    "TimeWeightBid": "time_weight_bid",
    "TimeWeightAsk": "time_weight_ask",
}

# 字符串列原样保留 AlgoSeek 精确到纳秒的日内时间文本（"04:00:57.069651992"），
# 因为任何日期时间类型都无法在往返转换后还原这段文本。其余各列均为数值型。
_NASDAQ100_STRING = {"Ticker", "TimeBarStart"} | {
    c for c in NASDAQ100_COLUMNS if c.endswith("Time")
}
_NASDAQ100_INT = {
    "OpenBidSize",
    "OpenAskSize",
    "FirstTradeSize",
    "HighBidSize",
    "HighAskSize",
    "HighTradeSize",
    "LowBidSize",
    "LowAskSize",
    "LowTradeSize",
    "CloseBidSize",
    "CloseAskSize",
    "LastTradeSize",
    "CancelSize",
    "NBBOQuoteCount",
    "TradeAtBid",
    "TradeAtBidMid",
    "TradeAtMid",
    "TradeAtMidAsk",
    "TradeAtAsk",
    "TradeAtCrossOrLocked",
    "Volume",
    "TotalTrades",
    "FinraVolume",
    "UptickVolume",
    "DowntickVolume",
    "RepeatUptickVolume",
    "RepeatDowntickVolume",
    "UnknownTickVolume",
}


def _nasdaq100_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {}
    for csv_name in NASDAQ100_COLUMNS:
        if csv_name == "Date":
            schema[csv_name] = pl.Int64
        elif csv_name in _NASDAQ100_STRING:
            schema[csv_name] = pl.String
        elif csv_name in _NASDAQ100_INT:
            schema[csv_name] = pl.Int64
        else:
            schema[csv_name] = pl.Float64
    return schema


def parse_nasdaq100_csv(payload: bytes) -> pl.DataFrame:
    # 中文说明
    # 采用标准模式的单个证券单日扩展分钟线。
    """One symbol-day of extended minute bars, in canonical schema."""
    df = pl.read_csv(
        payload,
        columns=list(NASDAQ100_COLUMNS),
        schema_overrides=_nasdaq100_schema(),
        null_values=[""],
    )
    return (
        df.rename(NASDAQ100_COLUMNS)
        .with_columns(
            pl.col("date").cast(pl.String).str.to_date("%Y%m%d"),
        )
        .with_columns(
            # AlgoSeek 以每根分钟线的起始分钟为标签，加载器据此
            # 筛选常规交易时段的数据。
            (pl.col("date").cast(pl.String) + pl.lit(" ") + pl.col("time"))
            .str.to_datetime("%Y-%m-%d %H:%M")
            .alias("timestamp"),
        )
        .select(list(NASDAQ100_COLUMNS.values()) + ["timestamp"])
    )


# --------------------------------------------------------------------------------
# 含希腊字母指标的标普 500 每日期权链
# --------------------------------------------------------------------------------

# 与 sp500_options 案例研究读取的期权链模式按 1:1 映射。舍弃 AlgoSeek 的
# 三个时间戳列（UnderLastMidTime、LastBidTime、LastAskTime），
# 因为后续步骤均不读取它们，而保留它们会使最大的数据集宽度翻倍。
SP500_OPTIONS_COLUMNS: dict[str, str] = {
    "TradeDate": "date",
    "Ticker": "symbol",
    "CallPut": "call_put",
    "OptionStyle": "option_style",
    "Strike": "strike",
    "Expiration": "expiration",
    "YearsToMaturity": "years_to_maturity",
    "DaysToMaturity": "days_to_maturity",
    "UnderLastMidPrice": "underlying_price",
    "LastBidPrice": "bid",
    "LastAskPrice": "ask",
    "LastMidPrice": "mid_price",
    "MidImpliedVol": "implied_vol",
    "MidTheoPrice": "theo_price",
    "MidDelta": "delta",
    "MidGamma": "gamma",
    "MidTheta": "theta",
    "MidVega": "vega",
    "MidRho": "rho",
    "ImpliedVolConvergence": "iv_convergence",
}

_SP500_OPTIONS_SCHEMA: dict[str, pl.DataType] = {
    "TradeDate": pl.Int64,
    "Ticker": pl.String,
    "CallPut": pl.String,
    "OptionStyle": pl.String,
    "Strike": pl.Float64,
    "Expiration": pl.Int64,
    "YearsToMaturity": pl.Float64,
    "DaysToMaturity": pl.Int32,
    "UnderLastMidPrice": pl.Float64,
    "LastBidPrice": pl.Float64,
    "LastAskPrice": pl.Float64,
    "LastMidPrice": pl.Float64,
    "MidImpliedVol": pl.Float64,
    "MidTheoPrice": pl.Float64,
    "MidDelta": pl.Float64,
    "MidGamma": pl.Float64,
    "MidTheta": pl.Float64,
    "MidVega": pl.Float64,
    "MidRho": pl.Float64,
    "ImpliedVolConvergence": pl.String,
}


def parse_sp500_options_csv(payload: bytes) -> pl.DataFrame:
    # 中文说明
    # 采用标准模式的单个证券单日期权链。
    """One symbol-day of option chain, in canonical schema."""
    df = pl.read_csv(
        payload,
        columns=list(SP500_OPTIONS_COLUMNS),
        schema_overrides=_SP500_OPTIONS_SCHEMA,
        null_values=[""],
    )
    return (
        df.rename(SP500_OPTIONS_COLUMNS)
        .with_columns(
            pl.col("date").cast(pl.String).str.to_date("%Y%m%d"),
            pl.col("expiration").cast(pl.String).str.to_date("%Y%m%d"),
        )
        # read_csv 保留文件中的列顺序，其中穿插着时间列，使得中间价列排在卖价列前面。
        # 显式指定选取列的顺序，使布局与交付数据一致。
        .select(list(SP500_OPTIONS_COLUMNS.values()))
    )


# --------------------------------------------------------------------------------
# 从两种压缩包结构中读取单日数据
# --------------------------------------------------------------------------------

_DAY_ZIP = re.compile(r"(?:^|/)(\d{4})/(\d{8})\.zip$")
_OPTIONS_MEMBER = re.compile(r"(?:^|/)(\d{4})/(\d{8})/([^/]+)\.csv\.gz$")
_NASDAQ_MEMBER = re.compile(r"(?:^|/)(\d{8})/[A-Z0-9]/([^/]+)\.csv$", re.IGNORECASE)


class DaySource:
    # 中文说明
    # 压缩包中按日组织的文件，无论是否已解压。
    #
    # ``days()`` 逐次产出 ``(YYYYMMDD, reader)``，调用 ``reader()`` 即可返回
    # 当天各个 CSV 文件的内容。采用延迟读取，
    # 因此断点续跑时，被跳过的日期不会产生读取开销。
    """The per-day members of one archive, whether zipped or already extracted.

    ``days()`` yields ``(YYYYMMDD, reader)``, and calling ``reader()`` returns the
    CSV payloads for that day. Reading is deferred so a resumed run pays nothing
    for the days it skips.
    """

    def __init__(self, path: Path, dataset: str) -> None:
        self.path = path
        self.dataset = dataset

    def days(self) -> Iterator[tuple[str, object]]:
        if self.path.is_dir():
            yield from self._days_from_directory()
        elif zipfile.is_zipfile(self.path):
            yield from self._days_from_zip()
        else:
            msg = f"--source is neither a directory nor a zip archive: {self.path}"
            raise SystemExit(msg)

    # -- 解压后的目录 ------------------------------------------------

    def _days_from_directory(self) -> Iterator[tuple[str, object]]:
        # 解压 NASDAQ-100 压缩包得到的是每日一个 zip 文件，而非 CSV，因为外层
        # zip 封装的是一批 zip 文件。读者只解压一层，再将输入路径指向解压结果，
        # 也是正确的用法，因此两种结构都要能读取。
        day_zips = sorted(
            (p for p in self.path.rglob("*.zip") if "__MACOSX" not in p.parts and _day_of(p)),
            key=lambda p: _day_of(p),
        )
        if day_zips:
            for path in day_zips:
                yield _day_of(path), lambda path=path: _read_day_zip(path)
            return

        suffix = "*.csv.gz" if self.dataset == "sp500-options" else "*.csv"
        by_day: dict[str, list[Path]] = defaultdict(list)
        for file in self.path.rglob(suffix):
            # macOS 生成的 zip 文件含有一棵存放资源分支的 __MACOSX 镜像目录树。
            if "__MACOSX" in file.parts:
                continue
            day = _day_of(file)
            if day:
                by_day[day].append(file)
        for day in sorted(by_day):
            files = sorted(by_day[day])
            yield day, lambda files=files: [_read_file(f) for f in files]

    # -- zip 压缩包 --------------------------------------------------------

    def _days_from_zip(self) -> Iterator[tuple[str, object]]:
        archive = zipfile.ZipFile(self.path)
        # AlgoSeek 目前提供的期权压缩包曾在 macOS 机器上重新打包：
        # 所有内容都放在同一个顶层文件夹下，包中还含有显式的目录条目、
        # __MACOSX 镜像目录树和 .DS_Store 文件。每日文件夹中的目录条目
        # 读出来是零字节，read_csv 会拒绝这样的输入，因此应按后缀匹配
        # 数据文件，不能把每日目录下的所有条目都当作数据。
        suffix = ".csv.gz" if self.dataset == "sp500-options" else ".csv"
        names = [
            info.filename
            for info in archive.infolist()
            if not info.is_dir() and "__MACOSX" not in info.filename
        ]

        # NASDAQ-100：每天一个内层 zip 文件。期权：按日期目录对包内文件分组。
        inner_zips = [n for n in names if _DAY_ZIP.search(n)]
        if inner_zips:
            for name in sorted(inner_zips, key=lambda n: _DAY_ZIP.search(n).group(2)):
                day = _DAY_ZIP.search(name).group(2)
                yield day, lambda name=name: _read_inner_zip(archive, name)
            return

        by_day: dict[str, list[str]] = defaultdict(list)
        for name in names:
            if not name.endswith(suffix):
                continue
            day = _day_of(Path(name))
            if day:
                by_day[day].append(name)
        for day in sorted(by_day):
            members = sorted(by_day[day])
            yield day, lambda members=members: [_read_member(archive, m) for m in members]


def _day_of(path: Path) -> str | None:
    # 中文说明
    # 从包内文件自身的名称或其上级目录名中提取所属日期，格式为 YYYYMMDD。
    """The YYYYMMDD a member belongs to, from its own name or a parent directory."""
    for part in reversed(path.parts):
        stem = part.split(".", 1)[0]
        if len(stem) == 8 and stem.isdigit():
            return stem
    return None


def _read_file(path: Path) -> bytes:
    payload = path.read_bytes()
    return gzip.decompress(payload) if path.suffix == ".gz" else payload


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    payload = archive.read(name)
    return gzip.decompress(payload) if name.endswith(".gz") else payload


def _members_of_day_zip(inner: zipfile.ZipFile) -> list[bytes]:
    return [
        inner.read(m)
        for m in sorted(inner.namelist())
        if _NASDAQ_MEMBER.search(m) and "__MACOSX" not in m
    ]


def _read_inner_zip(archive: zipfile.ZipFile, name: str) -> list[bytes]:
    with zipfile.ZipFile(io.BytesIO(archive.read(name))) as inner:
        return _members_of_day_zip(inner)


def _read_day_zip(path: Path) -> list[bytes]:
    with zipfile.ZipFile(path) as inner:
        return _members_of_day_zip(inner)


# --------------------------------------------------------------------------------
# 转换
# --------------------------------------------------------------------------------


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _parse_day(payloads: list[bytes], parse, workers: int) -> pl.DataFrame | None:
    # 中文说明
    # 解析一天的 CSV 文件。解压和 CSV 解析都会释放 GIL，
    # 因此使用多线程能让一天 504 个文件的处理耗时降到可接受的水平。
    """Parse one day's CSVs. Decompression and CSV parsing both release the GIL,
    so threads are what make a 504-file day tolerable."""
    frames: list[pl.DataFrame] = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            frames = [f for f in pool.map(parse, payloads) if f.height]
    else:
        frames = [f for f in (parse(p) for p in payloads) if f.height]
    if not frames:
        return None
    return pl.concat(frames, how="vertical")


def _write(df: pl.DataFrame, path: Path, compression_level: int = 9) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd", compression_level=compression_level, statistics=True)
    tmp.replace(path)
    return path.stat().st_size / 1024 / 1024


# 将暂存的每日数据合并为月度文件时，每批处理的证券代码数。各批次按证券代码
# 升序写入，因此文件最终按 (symbol, timestamp) 排序，
# 与整月一次排序的结果完全一致，而内存中每次只需保留一个批次。
# 在数据规模为 2.0M x 62 的月份（内存占用约 1.0 GB）上实测，扣除解释器本身的开销后，
# 各批次大小对应的合并内存和耗时为：5 -> 483 MB，耗时 3.7s，10 -> 665 MB，耗时 3.0s，25 -> 1176 MB，耗时 2.4s。
_SYMBOL_BATCH = 10


def _assemble_month(staging: Path, out_path: Path) -> tuple[int, int]:
    # 中文说明
    # 将一个月内暂存的每日数据合并为加载器扫描的单个 Parquet 文件。
    #
    # 一次性对整月数据排序，内存开销约为该月数据量的三倍，因为
    # 暂存的数据帧、拼接结果和排序结果会同时驻留在内存中。
    # 改为每次只读取一批证券代码的数据，就能把内存峰值控制在整月数据量的一小部分。
    # 将每批数据作为独立的行组追加写入，所得结果与整月排序的输出
    # 逐行一致，顺序也完全相同。
    """Combine one month's staged days into the single parquet the loader scans.

    Sorting a whole month at once costs about three times the month in memory - the
    staged frames, the concatenation and the sort result are all live together. Reading
    one batch of symbols at a time instead bounds the peak at a fraction of a month,
    and appending each batch as its own row group reproduces the whole-month sort's
    output row for row, in the same order.
    """
    pattern = str(staging / "*.parquet")
    symbols = (
        pl.scan_parquet(pattern)
        .select("symbol")
        .unique()
        .collect()
        .get_column("symbol")
        .sort()
        .to_list()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    rows = 0
    writer: pq.ParquetWriter | None = None
    try:
        for start in range(0, len(symbols), _SYMBOL_BATCH):
            batch = symbols[start : start + _SYMBOL_BATCH]
            part = (
                pl.scan_parquet(pattern)
                .filter(pl.col("symbol").is_in(batch))
                .sort("symbol", "timestamp")
                .collect()
            )
            rows += part.height
            table = part.to_arrow()
            del part
            if writer is None:
                # pyarrow 默认采用字典编码，适合这份数据：
                # 已发布的转换结果包含 505 天的数据，每天为 95,480 x 62，总共只占 3.5 GB，
                # 即每个 8 字节的值仅占 ~1.2 字节，可见各列的值重复度很高，
                # 浮点数列和字符串列都能从字典编码中受益。对于这类 K 线数据，
                # 它写出的文件比 polars 自带的写入器小 10-20%；
                # 对于均匀噪声，写出的文件则更大，但本数据并非均匀噪声。
                writer = pq.ParquetWriter(
                    tmp,
                    table.schema,
                    compression="zstd",
                    compression_level=9,
                    write_statistics=True,
                )
            writer.write_table(table)
            del table
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(out_path)
    return rows, len(symbols)


def convert_nasdaq100(source: Path, out_root: Path, workers: int, force: bool) -> int:
    # 中文说明
    # 每月一个 Parquet 文件，与 load_nasdaq100_bars() 扫描的布局一致。
    """One parquet per month, matching the layout load_nasdaq100_bars() scans."""
    out_dir = out_root / "equities" / "market" / "nasdaq100" / "minute_bars"
    days = list(DaySource(source, "nasdaq100-minute-bars").days())
    if not days:
        _log(f"No day archives found under {source}")
        return 1

    by_month: dict[tuple[str, str], list[tuple[str, object]]] = defaultdict(list)
    for day, reader in days:
        by_month[(day[:4], day[4:6])].append((day, reader))

    # 将暂存目录放在 minute_bars/ 之外，因为 load_nasdaq100_bars() 会在
    # hive_partitioning=True 时按 `minute_bars/**/*.parquet` 扫描该目录。
    # 否则，进程被终止后留下的暂存目录会被当作数据读入，
    # 其分区键却无法解析。
    staging_root = out_dir.parent / ".minute_bars_staging"

    _log(f"{len(days)} days across {len(by_month)} months -> {out_dir}")
    total_rows = 0
    for (year, month), entries in sorted(by_month.items()):
        out_path = out_dir / f"year={year}" / f"month={month}.parquet"
        staging = staging_root / f"{year}{month}"
        if out_path.exists() and not force:
            # 该月的输出文件已就位，暂存的每日数据已无用处。除了在合并后清理，还要在此处清理，
            # 以防进程恰好在合并完成后、清理之前被终止。
            # 否则，跳过该月会让这些文件永久残留：程序不会再进入该月的处理流程，
            # 也就不会再有其他步骤删除它们。
            shutil.rmtree(staging, ignore_errors=True)
            _log(f"{year}-{month}: already converted, skipping")
            continue

        t0 = time.time()
        # 每天的数据写出后即从内存中释放。一个月有 ~21 天，每天有
        # ~100 个按证券代码划分的文件。如果全部保留在内存中，最后再拼接、排序，
        # 就会同时占用约三份整月数据所需的内存，足以让内存受限的容器
        # 在运行中途终止进程。由于上面的跳过逻辑以月为单位，
        # 进程一旦被终止，此前已解析的每日数据就会全部丢失，重试时只能
        # 从同一个月的开头重新处理，又在同一处被终止。按日暂存的数据则能保留下来。
        staging.mkdir(parents=True, exist_ok=True)
        staged = 0
        for n, (day, reader) in enumerate(entries, start=1):
            day_path = staging / f"{day}.parquet"
            if day_path.exists() and not force:
                _log(f"  {day} ({n}/{len(entries)}): already staged")
                staged += 1
                continue
            df = _parse_day(reader(), parse_nasdaq100_csv, workers)
            if df is None:
                _log(f"  {day} ({n}/{len(entries)}): no rows")
                continue
            height = df.height
            # 此处和合并时都要排序：在这个数据规模下，此处排序没有额外开销，还能让
            # 下方的分批筛选利用行组统计信息跳过整个行组。
            _write(df.sort("symbol", "timestamp"), day_path, compression_level=1)
            del df
            staged += 1
            _log(f"  {day} ({n}/{len(entries)}): {height:,} rows")
        if not staged:
            _log(f"{year}-{month}: nothing to write")
            shutil.rmtree(staging, ignore_errors=True)
            continue

        _log(f"{year}-{month}: assembling {staged} staged days")
        month_rows, n_symbols = _assemble_month(staging, out_path)
        shutil.rmtree(staging, ignore_errors=True)
        total_rows += month_rows
        size_mb = out_path.stat().st_size / 1024 / 1024
        _log(
            f"{year}-{month}: {month_rows:,} rows, {n_symbols} symbols, "
            f"{size_mb:.0f} MB, {time.time() - t0:.0f}s"
        )

    if staging_root.exists() and not any(staging_root.iterdir()):
        staging_root.rmdir()
    _log(f"NASDAQ-100 minute bars: {total_rows:,} rows written")
    return 0


def convert_sp500_options(source: Path, out_root: Path, workers: int, force: bool) -> int:
    # 中文说明
    # 每个交易日一个 Parquet 文件，存放在构建脚本用通配符查找文件的相应年份目录下。
    """One parquet per trading day, under the year the build scripts glob."""
    out_dir = out_root / "equities" / "market" / "sp500" / "options"
    days = list(DaySource(source, "sp500-options").days())
    if not days:
        _log(f"No daily option chains found under {source}")
        return 1

    _log(f"{len(days)} days -> {out_dir}")
    total_rows = 0
    converted = 0
    t_start = time.time()
    for index, (day, reader) in enumerate(days, start=1):
        out_path = out_dir / f"year={day[:4]}" / f"{day}.parquet"
        if out_path.exists() and not force:
            continue

        t0 = time.time()
        df = _parse_day(reader(), parse_sp500_options_csv, workers)
        if df is None:
            _log(f"{day}: no rows")
            continue
        df = df.sort("symbol", "expiration", "call_put", "strike")
        size_mb = _write(df, out_path)
        total_rows += df.height
        converted += 1
        rate = index / max(time.time() - t_start, 1e-9)
        remaining = (len(days) - index) / rate
        _log(
            f"{day} ({index}/{len(days)}): {df.height:,} rows, {df['symbol'].n_unique()} symbols, "
            f"{size_mb:.0f} MB, {time.time() - t0:.0f}s, ~{remaining / 60:.0f} min left"
        )

    _log(f"S&P 500 option chains: {converted} days converted, {total_rows:,} rows written")
    if converted:
        _log("Next, from the repository root:")
        _log("  uv run python data/equities/market/sp500/build_options_eda.py")
        _log("  uv run python data/equities/market/sp500/build_options_straddles_raw.py")
        _log("  uv run python data/equities/market/sp500/materialize_options.py")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert the published AlgoSeek CSV archives to the parquet the loaders read",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["nasdaq100-minute-bars", "sp500-options"],
        help="Which archive to convert",
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="The downloaded .zip, or a directory you have already extracted it to",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Threads used to parse one day's files (default: 8)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild partitions that already exist instead of skipping them",
    )
    args = parser.parse_args()

    source = args.source.expanduser()
    if not source.exists():
        _log(f"--source does not exist: {source}")
        return 1

    out_root = resolve_data_dir(args.data_path)
    print_section(f"ALGOSEEK CONVERSION - {args.dataset}")
    _log(f"Source: {source}")
    _log(f"Output: {out_root}")

    if args.dataset == "nasdaq100-minute-bars":
        return convert_nasdaq100(source, out_root, args.workers, args.force)
    return convert_sp500_options(source, out_root, args.workers, args.force)


if __name__ == "__main__":
    sys.exit(main())
