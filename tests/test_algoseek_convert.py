# 中文说明
# AlgoSeek CSV 转 Parquet 转换器的测试。
#
# AlgoSeek 以 CSV 格式发布本书使用的两个数据集，而
# ``data/equities/loader.py`` 中的每个加载器读取的都是 Parquet。从读者下载数据到笔记本能正常运行，
# 中间只经过 ``algoseek_convert.py`` 这一步，因此转换器必须严格遵守
# *模式约定*：加载器从转换结果中选取的列，其列名、顺序和数据类型
# 都必须准确无误。即使转换器能运行，只要改了一个列名，
# 问题也要到很久以后运行笔记本时才会暴露，而报错既不提转换器，也不说明列名被改过。
#
# 这套映射是用真实归档确定的：将 2020-03 的数据转换后，
# 与 AlgoSeek 在四月交付的数据对比，全部 62 列、所有数据类型，
# 以及交付数据各行中的每个值都吻合。这些测试用测试夹具固定了这一预期结果，
# 以防后续修改在不知不觉中破坏它。
"""Tests for the AlgoSeek CSV to parquet converter.

AlgoSeek publishes both of its book datasets as CSV; every loader in
``data/equities/loader.py`` reads parquet. ``algoseek_convert.py`` is the only
thing between a reader's download and a working notebook, so what it has to get
right is the *schema contract* — the exact column names, order and dtypes the
loaders project out of the result. A converter that runs but renames one column
fails much later, inside a notebook, with an error naming neither.

The mapping was established against the real archives by converting 2020-03 and
comparing to the delivery AlgoSeek shipped in April: all 62 columns, all dtypes,
and every value in the shipped rows matched. These tests pin that outcome
against fixtures so a later edit cannot quietly break it.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import sys
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

import data.download_all as da

CONVERT_PY = Path(da.__file__).parent / "equities" / "market" / "algoseek_convert.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("algoseek_convert", CONVERT_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def convert():
    return _load_module()


# --------------------------------------------------------------------------------
# 与真实归档结构一致的测试夹具
# --------------------------------------------------------------------------------

# AlgoSeek 交付的数据中，加载器不读取这些列。在实际文件中，它们与要保留的列
# 交错排列，因此转换器按列名选取。
_DROPPED = [
    "SecId",
    "TotalVolumeWeightPrice",
    "VolumeWeightPriceExcludePRP",
    "TradeAtBidCount",
    "TotalQuoteCount",
    "OddLotTradeCount",
    "RetailTRFBuySize",
]


def _nasdaq100_csv(convert, symbol: str = "AAPL", day: str = "20200313") -> bytes:
    # 中文说明
    # 单个证券代码一天的数据，待丢弃的列穿插其中，空值以空白字段表示。
    """One symbol-day, with the dropped columns interleaved and blanks for nulls."""
    kept = list(convert.NASDAQ100_COLUMNS)
    header = kept[:5] + _DROPPED[:3] + kept[5:] + _DROPPED[3:]

    def row(minute: str, price: float) -> list[str]:
        values = {name: "" for name in header}
        values.update(
            {
                "Date": day,
                "Ticker": symbol,
                "TimeBarStart": minute,
                "OpenBarTime": f"{minute}:00.000000000",
                "OpenBidPrice": str(price),
                "OpenBidSize": "200",
                "FirstTradePrice": str(price + 0.5),
                "FirstTradeSize": "1785",
                "LastTradePrice": str(price + 1.0),
                "Volume": "7486",
                "TotalTrades": "90",
                "TradeAtBid": "668",
                "TradeAtCrossOrLocked": "0",
                "VolumeWeightPrice": str(price + 0.25),
                "NBBOQuoteCount": "153",
            }
        )
        return [values[name] for name in header]

    lines = [",".join(header), ",".join(row("04:00", 255.1)), ",".join(row("04:01", 259.2))]
    return ("\n".join(lines) + "\n").encode()


def _options_csv(convert, symbol: str = "AAPL", day: str = "20200313") -> bytes:
    # 中文说明
    # 单个标的一天的期权链数据，按 AlgoSeek 的列顺序排列。
    #
    # 实际文件中的时间列穿插在价格列之间，因此转换器不能指望
    # read_csv 保留下来的列顺序可以直接使用。
    """One symbol-day of chain, in AlgoSeek's column order.

    The time columns sit between the price columns in the real file, which is why
    the converter cannot rely on read_csv preserving a usable order.
    """
    header = [
        "TradeDate",
        "Ticker",
        "CallPut",
        "OptionStyle",
        "Strike",
        "Expiration",
        "YearsToMaturity",
        "DaysToMaturity",
        "UnderLastMidPrice",
        "UnderLastMidTime",
        "LastBidPrice",
        "LastBidTime",
        "LastMidPrice",
        "LastAskPrice",
        "LastAskTime",
        "MidImpliedVol",
        "MidTheoPrice",
        "MidDelta",
        "MidGamma",
        "MidTheta",
        "MidVega",
        "MidRho",
        "ImpliedVolConvergence",
    ]
    row = [
        day,
        symbol,
        "C",
        "A",
        "250.0",
        "20200417",
        "0.0959",
        "35",
        "255.5",
        "15:59",
        "12.5",
        "15:59:59.592",
        "13.0",
        "13.5",
        "15:59:59.896",
        "0.55",
        "12.9",
        "0.52",
        "0.01",
        "-0.09",
        "0.28",
        "0.11",
        "Converged",
    ]
    return (",".join(header) + "\n" + ",".join(row) + "\n").encode()


# --------------------------------------------------------------------------------
# 模式约定
# --------------------------------------------------------------------------------

# 以下按顺序列出 load_nasdaq100_bars() 从转换结果中选取的列。一旦偏离这项约定，
# 读者的笔记本就会因缺列而运行失败。
NASDAQ100_EXPECTED = [
    "date",
    "symbol",
    "time",
    "open_bar_time",
    "open_bid_price",
    "open_bid_size",
    "open_ask_price",
    "open_ask_size",
    "first_trade_time",
    "first_trade_price",
    "first_trade_size",
    "high_bid_time",
    "high_bid_price",
    "high_bid_size",
    "high_ask_time",
    "high_ask_price",
    "high_ask_size",
    "high_trade_time",
    "high_trade_price",
    "high_trade_size",
    "low_bid_time",
    "low_bid_price",
    "low_bid_size",
    "low_ask_time",
    "low_ask_price",
    "low_ask_size",
    "low_trade_time",
    "low_trade_price",
    "low_trade_size",
    "close_bar_time",
    "close_bid_price",
    "close_bid_size",
    "close_ask_price",
    "close_ask_size",
    "last_trade_time",
    "last_trade_price",
    "last_trade_size",
    "min_spread",
    "max_spread",
    "cancel_size",
    "vwap",
    "nbbo_quote_count",
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
    "trade_at_cross",
    "volume",
    "total_trades",
    "finra_volume",
    "finra_vwap",
    "uptick_volume",
    "downtick_volume",
    "repeat_uptick_volume",
    "repeat_downtick_volume",
    "unknown_tick_volume",
    "trade_to_mid_vol_weight",
    "trade_to_mid_vol_weight_rel",
    "time_weight_bid",
    "time_weight_ask",
    "timestamp",
]

# 期权链的数据模式，按 sp500_options 案例研究读取各列的顺序排列。
SP500_OPTIONS_EXPECTED = [
    "date",
    "symbol",
    "call_put",
    "option_style",
    "strike",
    "expiration",
    "years_to_maturity",
    "days_to_maturity",
    "underlying_price",
    "bid",
    "ask",
    "mid_price",
    "implied_vol",
    "theo_price",
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
    "iv_convergence",
]


def test_nasdaq100_schema_matches_what_the_loader_projects(convert):
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    assert df.columns == NASDAQ100_EXPECTED


def test_nasdaq100_dtypes(convert):
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    schema = df.schema
    assert schema["date"] == pl.Date
    assert schema["timestamp"] == pl.Datetime("us")
    assert schema["symbol"] == pl.String
    # 日内时刻以纳秒精度的文本表示，任何日期时间类型都无法在往返转换后原样还原这段文本。
    assert schema["open_bar_time"] == pl.String
    assert schema["first_trade_price"] == pl.Float64
    assert schema["volume"] == pl.Int64


def test_nasdaq100_timestamp_is_the_bar_open(convert):
    # 中文说明
    # 加载器用这个时间戳筛选常规交易时段，因此它必须对应分钟线标签所标示的那一分钟。
    """The loader filters regular hours on this, so it has to be the label minute."""
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    assert df["timestamp"].to_list() == [
        datetime(2020, 3, 13, 4, 0),
        datetime(2020, 3, 13, 4, 1),
    ]
    assert df["date"].to_list() == [date(2020, 3, 13)] * 2


def test_nasdaq100_blank_fields_become_null(convert):
    # 中文说明
    # AlgoSeek 会将字段留空，而非填零。这个区别很重要：
    # 没有撤单时，cancel_size 为空值，而不是 0。
    """AlgoSeek leaves a field empty rather than writing a zero, and the difference
    matters: cancel_size is null when nothing was cancelled, not 0."""
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    assert df["cancel_size"].to_list() == [None, None]
    assert df["finra_vwap"].to_list() == [None, None]


def test_nasdaq100_maps_the_columns_that_are_easy_to_confuse(convert):
    # 中文说明
    # TradeAtBid 与 TradeAtBidCount、Volume 与 TotalVolume、VolumeWeightPrice 与
    # TotalVolumeWeightPrice：每对列的名称只差一个词缀，数值却相差一个
    # 数量级，而且选错列也不会报错。
    """TradeAtBid vs TradeAtBidCount, Volume vs TotalVolume, VolumeWeightPrice vs
    TotalVolumeWeightPrice: each pair differs by a suffix and by an order of
    magnitude, and picking the wrong one is silent."""
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    row = df.row(0, named=True)
    assert row["trade_at_bid"] == 668
    assert row["volume"] == 7486
    assert row["total_trades"] == 90
    assert row["vwap"] == pytest.approx(255.35)
    assert row["trade_at_cross"] == 0


def test_sp500_options_schema_and_order(convert):
    # 中文说明
    # read_csv 保留文件中的列顺序，其中 mid 排在 ask 之前。交付数据中的顺序是
    # bid、ask、mid_price，而案例研究有些地方按位置读取列。
    """read_csv keeps the file's order, which puts mid before ask. The delivery has
    bid, ask, mid_price, and the case study reads positionally in places."""
    df = convert.parse_sp500_options_csv(_options_csv(convert))
    assert df.columns == SP500_OPTIONS_EXPECTED
    row = df.row(0, named=True)
    assert (row["bid"], row["ask"], row["mid_price"]) == (12.5, 13.5, 13.0)


def test_sp500_options_dates_are_parsed(convert):
    df = convert.parse_sp500_options_csv(_options_csv(convert))
    row = df.row(0, named=True)
    assert row["date"] == date(2020, 3, 13)
    assert row["expiration"] == date(2020, 4, 17)
    assert df.schema["days_to_maturity"] == pl.Int32


# --------------------------------------------------------------------------------
# 在两种归档结构中查找各日数据
# --------------------------------------------------------------------------------


def test_day_source_reads_the_nested_day_zips(convert, tmp_path):
    # 中文说明
    # NASDAQ-100 归档是一个 ZIP 压缩包，内含按日划分的 ZIP 包，每个日包中是按证券代码划分的 CSV 文件。
    """The NASDAQ-100 archive is a zip of per-day zips of per-symbol CSVs."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("20200313/A/AAPL.csv", _nasdaq100_csv(convert))
        z.writestr("20200313/M/MSFT.csv", _nasdaq100_csv(convert, symbol="MSFT"))
    outer = tmp_path / "nasdaq.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("2020/20200313.zip", inner.getvalue())

    days = list(convert.DaySource(outer, "nasdaq100-minute-bars").days())
    assert [d for d, _ in days] == ["20200313"]
    assert len(days[0][1]()) == 2


def test_day_source_reads_an_extracted_options_tree(convert, tmp_path):
    # 中文说明
    # 即使读者先解压这个含 1.27M 个条目的归档，转换也能正常运行。
    """A reader who unpacks the 1.27M-member archive first still gets a working run."""
    day_dir = tmp_path / "2020" / "20200313"
    day_dir.mkdir(parents=True)
    for symbol in ("AAPL", "MSFT"):
        (day_dir / f"{symbol}.csv.gz").write_bytes(gzip.compress(_options_csv(convert)))
    # macOS 的 ZIP 包中附带一棵存放资源分支的影子目录树，其中的内容不属于数据。
    shadow = tmp_path / "__MACOSX" / "2020" / "20200313"
    shadow.mkdir(parents=True)
    (shadow / "AAPL.csv.gz").write_bytes(b"not data")

    days = list(convert.DaySource(tmp_path, "sp500-options").days())
    assert [d for d, _ in days] == ["20200313"]
    payloads = days[0][1]()
    assert len(payloads) == 2
    assert convert.parse_sp500_options_csv(payloads[0]).height == 1


def test_day_source_reads_the_options_archive_as_algoseek_serves_it(convert, tmp_path):
    # 中文说明
    # 发布的期权 ZIP 包曾在 macOS 上重新打包，导致所有读取程序都无法正常工作。
    #
    # 包内的所有内容都放在同一个顶层文件夹下，还包含显式的目录条目、
    # 一棵 __MACOSX 影子目录树以及 .DS_Store 文件。程序曾把每日文件夹自身的目录条目
    # 也当成当天的数据文件收集起来，读取时得到零字节，
    # 触发了 polars 的 NoDataError，导致转换在处理第一天的数据时就中止了。
    """The published options zip was re-zipped on macOS, and that broke every reader.

    It nests everything under one top-level folder and carries explicit directory
    entries, a __MACOSX shadow tree and .DS_Store files. The directory entry for a
    day's own folder was collected as a member of that day, read back as zero bytes
    and hit polars NoDataError, so the conversion died on the first day it reached.
    """
    archive = tmp_path / "options_daily_greeks_sp500.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("options_daily_greeks_sp500/", b"")
        z.writestr("options_daily_greeks_sp500/.DS_Store", b"\x00")
        z.writestr("__MACOSX/._options_daily_greeks_sp500", b"\x00")
        z.writestr("options_daily_greeks_sp500/2020/", b"")
        z.writestr("options_daily_greeks_sp500/2020/20200313/", b"")
        for symbol in ("AAPL", "MSFT"):
            z.writestr(
                f"options_daily_greeks_sp500/2020/20200313/{symbol}.csv.gz",
                gzip.compress(_options_csv(convert, symbol=symbol)),
            )
            z.writestr(
                f"__MACOSX/options_daily_greeks_sp500/2020/20200313/._{symbol}.csv.gz",
                b"\x00",
            )
        z.writestr("options_daily_greeks_sp500/2020/20200313/.DS_Store", b"\x00")

    days = list(convert.DaySource(archive, "sp500-options").days())
    assert [d for d, _ in days] == ["20200313"]
    payloads = days[0][1]()
    assert len(payloads) == 2
    assert all(convert.parse_sp500_options_csv(p).height == 1 for p in payloads)

    out = tmp_path / "data"
    assert convert.convert_sp500_options(archive, out, workers=1, force=False) == 0
    written = out / "equities" / "market" / "sp500" / "options" / "year=2020" / "20200313.parquet"
    assert pl.read_parquet(written).height == 2


def test_day_source_reads_an_extracted_nasdaq_tree(convert, tmp_path):
    # 中文说明
    # 只解开 NASDAQ-100 归档的外层，得到的是按日划分的 *ZIP 包*，而非 CSV 文件。
    #
    # 外层 ZIP 包中装的是其他 ZIP 包，因此读者解开外层并将
    # --source 指向解压结果时，得到的是 ``2020/20200313.zip`` 这样的目录结构。用通配符查找 CSV 文件
    # 会一无所获，以前程序因此会报告数据源为空。
    """Extracting the NASDAQ-100 archive one level gives day *zips*, not CSVs.

    Its outer archive is a zip of zips, so a reader who unpacks it and points
    --source at the result has an ``2020/20200313.zip`` tree. Globbing for CSVs
    finds nothing there and the run used to report an empty source.
    """
    year_dir = tmp_path / "2020"
    year_dir.mkdir()
    for day in ("20200313", "20200316"):
        with zipfile.ZipFile(year_dir / f"{day}.zip", "w") as z:
            z.writestr(f"{day}/A/AAPL.csv", _nasdaq100_csv(convert, day=day))
            z.writestr(f"{day}/M/MSFT.csv", _nasdaq100_csv(convert, symbol="MSFT", day=day))

    days = list(convert.DaySource(tmp_path, "nasdaq100-minute-bars").days())
    assert [d for d, _ in days] == ["20200313", "20200316"]
    payloads = days[0][1]()
    assert len(payloads) == 2
    assert convert.parse_nasdaq100_csv(payloads[0]).height == 2


def test_extracted_nasdaq_tree_converts_end_to_end(convert, tmp_path):
    year_dir = tmp_path / "archive" / "2020"
    year_dir.mkdir(parents=True)
    with zipfile.ZipFile(year_dir / "20200313.zip", "w") as z:
        z.writestr("20200313/A/AAPL.csv", _nasdaq100_csv(convert))

    out = tmp_path / "data"
    assert convert.convert_nasdaq100(tmp_path / "archive", out, workers=1, force=False) == 0
    written = out / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020"
    assert (written / "month=03.parquet").is_file()


def test_day_source_rejects_a_source_that_is_neither(convert, tmp_path):
    junk = tmp_path / "notes.txt"
    junk.write_text("not an archive")
    with pytest.raises(SystemExit):
        list(convert.DaySource(junk, "sp500-options").days())


def test_the_documented_workflow_works_with_an_external_data_root(convert, tmp_path, monkeypatch):
    # 中文说明
    # 将 ML4T_DATA_PATH 指向仓库外部，先转换，再构建。
    #
    # 转换器一直遵循配置的数据根目录，但三个构建脚本都以自身所在目录为基准解析
    # 输入和输出路径。因此，使用外部根目录时，它们会到没有写入数据的位置查找输入，
    # 又把输出留在加载器都不会读取的位置。
    # 此测试先执行转换，再执行构建，并断言两个步骤的输出都位于
    # 配置的根目录下。
    """Convert, then build, with ML4T_DATA_PATH outside the repository.

    The converter always honored the data root; the three build scripts resolved
    their input and output from their own directory, so with an external root
    they looked where nothing had been written and left their output where no
    loader reads. This walks conversion followed by a build and asserts both
    landed under the configured root.
    """
    import importlib.util

    source = tmp_path / "chains" / "2020" / "20200313"
    source.mkdir(parents=True)
    for symbol in ("AAPL", "MSFT"):
        (source / f"{symbol}.csv.gz").write_bytes(
            gzip.compress(_options_csv(convert, symbol=symbol))
        )

    data_root = tmp_path / "elsewhere"
    assert convert.convert_sp500_options(tmp_path / "chains", data_root, 1, False) == 0
    raw = data_root / "equities" / "market" / "sp500" / "options" / "year=2020" / "20200313.parquet"
    assert raw.is_file(), "the converter must write under the configured data root"

    build_py = Path(da.__file__).parent / "equities" / "market" / "sp500" / "build_options_eda.py"
    spec = importlib.util.spec_from_file_location("build_options_eda_under_test", build_py)
    build = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = build
    spec.loader.exec_module(build)

    monkeypatch.setenv("ML4T_DATA_PATH", str(data_root))
    monkeypatch.setattr(sys, "argv", ["build_options_eda.py", "--data-path", str(data_root)])
    build.main()

    built = data_root / "equities" / "market" / "sp500" / "options_eda" / "year=2020.parquet"
    assert built.is_file(), "the build script must read and write under the same root"
    # 测试夹具中的两个证券代码都在 EDA_SYMBOLS 中，因此筛选后两行都保留下来。
    assert sorted(pl.read_parquet(built)["symbol"].to_list()) == ["AAPL", "MSFT"]


# --------------------------------------------------------------------------------
# 端到端测试
# --------------------------------------------------------------------------------


def test_convert_writes_the_layout_the_loader_scans(convert, tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("20200313/A/AAPL.csv", _nasdaq100_csv(convert))
    archive = tmp_path / "nasdaq.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("2020/20200313.zip", inner.getvalue())

    out = tmp_path / "data"
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0

    written = out / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020"
    assert (written / "month=03.parquet").is_file()
    # 这正是 load_nasdaq100_bars() 读取数据的方式。
    scanned = pl.scan_parquet(written.parent / "**/*.parquet", hive_partitioning=True).collect()
    assert scanned.height == 2
    assert scanned["year"].unique().to_list() == [2020]


def test_convert_resumes_and_force_rebuilds(convert, tmp_path, capsys):
    day_dir = tmp_path / "2020" / "20200313"
    day_dir.mkdir(parents=True)
    (day_dir / "AAPL.csv.gz").write_bytes(gzip.compress(_options_csv(convert)))
    out = tmp_path / "data"

    convert.convert_sp500_options(tmp_path, out, workers=1, force=False)
    written = out / "equities" / "market" / "sp500" / "options" / "year=2020" / "20200313.parquet"
    assert written.is_file()
    first = written.stat().st_mtime_ns

    convert.convert_sp500_options(tmp_path, out, workers=1, force=False)
    assert written.stat().st_mtime_ns == first, "an existing partition must be skipped"

    convert.convert_sp500_options(tmp_path, out, workers=1, force=True)
    assert written.stat().st_mtime_ns != first, "--force must rebuild it"


def test_convert_reports_an_empty_source(convert, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert convert.convert_sp500_options(empty, tmp_path / "data", workers=1, force=False) == 1


def _nasdaq_archive(convert, path: Path, days: list[str], symbols: list[str]) -> Path:
    # 中文说明
    # AlgoSeek 提供的归档结构：外层是一个 ZIP 包，里面每天一个 ZIP 包。
    """The archive as AlgoSeek serves it: an outer zip of one zip per day."""
    with zipfile.ZipFile(path, "w") as outer:
        for day in days:
            inner = io.BytesIO()
            with zipfile.ZipFile(inner, "w") as z:
                for symbol in symbols:
                    z.writestr(
                        f"{day}/{symbol[0]}/{symbol}.csv",
                        _nasdaq100_csv(convert, symbol=symbol, day=day),
                    )
            outer.writestr(f"{day[:4]}/{day}.zip", inner.getvalue())
    return path


def _month_path(out: Path) -> Path:
    return (
        out / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020" / "month=03.parquet"
    )


def _staging_root(out: Path) -> Path:
    return out / "equities" / "market" / "nasdaq100" / ".minute_bars_staging"


def test_nasdaq_month_is_ordered_by_symbol_then_timestamp(convert, tmp_path):
    # 中文说明
    # 整月数据按证券代码分批合并，每次处理一批，因此合并后必须保持
    # 原先对整月数据一次排序所得的顺序。
    """The month is assembled a batch of symbols at a time, so the ordering the
    whole-month sort used to produce has to survive that."""
    days = ["20200311", "20200312", "20200313"]
    # 证券代码的数量超过一批的容量，因此必须跨批次合并。排序要求针对的是
    # 整个文件，而非单次 write_table
    # 调用。测试按预期输出顺序的反序列出这些代码，因此如果程序只是保留输入顺序，
    # 测试就会失败。
    n_symbols = convert._SYMBOL_BATCH * 2 + 3
    symbols = [f"SYM{i:02d}" for i in range(n_symbols)][::-1]
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", days, symbols)
    out = tmp_path / "data"
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0

    df = pl.read_parquet(_month_path(out))
    assert df.equals(df.sort("symbol", "timestamp")), "not ordered by (symbol, timestamp)"
    # 每个证券代码都应保留，各代码按序排列，同一代码的记录连续存放。漏写或重复写入
    # 一批数据，或者把同一代码拆到两个批次中，都会在这里显现出来。
    assert df["symbol"].unique(maintain_order=True).to_list() == sorted(symbols)
    per_symbol = df.height // n_symbols
    assert df.height == per_symbol * n_symbols
    assert df.group_by("symbol").len()["len"].to_list() == [per_symbol] * n_symbols
    assert not _staging_root(out).exists(), "staging must not outlive a finished month"


def test_nasdaq_interrupted_month_resumes_from_the_days_it_staged(convert, tmp_path, monkeypatch):
    # 中文说明
    # 以前，进程一旦被终止，整月的进度就会丢失，只能从头再来。因此，如果内存容不下
    # 整月数据，无论重试多少次，都处理不完一个月。
    """A killed run used to lose the whole month and restart it, so a run that could not
    hold a month could never finish one however often it was retried."""
    days = ["20200311", "20200312", "20200313"]
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", days, ["AAPL"])

    clean = tmp_path / "clean"
    assert convert.convert_nasdaq100(archive, clean, workers=1, force=False) == 0
    expected = pl.read_parquet(_month_path(clean))

    out = tmp_path / "resumed"
    parse_day = convert._parse_day
    parsed = 0
    interrupt_after = 2

    def counting_parse_day(*args, **kwargs):
        nonlocal parsed
        parsed += 1
        if interrupt_after is not None and parsed > interrupt_after:
            raise KeyboardInterrupt("stands in for the OOM kill")
        return parse_day(*args, **kwargs)

    monkeypatch.setattr(convert, "_parse_day", counting_parse_day)
    with pytest.raises(KeyboardInterrupt):
        convert.convert_nasdaq100(archive, out, workers=1, force=False)

    assert not _month_path(out).exists()
    staged = sorted(q.name for q in _staging_root(out).rglob("*.parquet"))
    assert staged == ["20200311.parquet", "20200312.parquet"], "the parsed days must survive"

    interrupt_after = None
    parsed = 0
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0
    assert pl.read_parquet(_month_path(out)).equals(expected)
    assert parsed == 1, "a resumed run re-parses only the day it stopped on"


def test_staged_days_are_not_visible_to_the_loader(convert, tmp_path, monkeypatch):
    # 中文说明
    # load_nasdaq100_bars() 在 hive_partitioning=True 时扫描 minute_bars/**/*.parquet，
    # 因此，如果暂存目录留在该目录下，其中的文件就会被当作数据读入。
    """load_nasdaq100_bars() scans minute_bars/**/*.parquet with hive_partitioning=True,
    so a staging directory left inside it would be read back as data."""
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", ["20200311", "20200312"], ["AAPL"])
    out = tmp_path / "data"

    def die_immediately(*args, **kwargs):
        raise KeyboardInterrupt("stands in for the OOM kill")

    monkeypatch.setattr(convert, "_parse_day", die_immediately)
    with pytest.raises(KeyboardInterrupt):
        convert.convert_nasdaq100(archive, out, workers=1, force=False)

    minute_bars = out / "equities" / "market" / "nasdaq100" / "minute_bars"
    assert _staging_root(out).is_dir(), "the run must have staged somewhere"
    assert list(minute_bars.rglob("*.parquet")) == []


def test_a_skipped_month_clears_staging_a_kill_left_behind(convert, tmp_path):
    # 中文说明
    # 如果进程在发布整月数据之后、删除暂存数据之前被终止，就会留下再也得不到清理的每日文件：
    # 整月文件已存在，以后每次运行都会跳过这个月。
    """A kill between publishing the month and deleting its staging leaves days that
    nothing would ever collect: the month exists, so every later run skips it."""
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", ["20200311", "20200312"], ["AAPL"])
    out = tmp_path / "data"
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0

    # 重现清理中断后会留下的文件和目录。
    orphan = _staging_root(out) / "202003"
    orphan.mkdir(parents=True)
    (orphan / "20200311.parquet").write_bytes(b"stale")

    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0
    assert not _staging_root(out).exists(), "a skipped month must clear its staged days"
