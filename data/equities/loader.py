# 中文说明
# 股票数据加载器：市场数据（OHLCV、期权、市场微观结构）、基本面数据（SEC 申报文件、XBRL）和持仓数据（13F）。
"""Equities loaders: market (OHLCV, options, microstructure), fundamentals (SEC filings, XBRL), and positioning (13F)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH, REPO_ROOT
from utils.data_quality import apply_max_symbols


def _bundled(*parts: str) -> Path:
    # 中文说明
    # 查找随仓库分发的数据集。
    #
    # ML4T_DATA_PATH 默认为 ``<repo>/data``，因此克隆仓库后无需配置即可找到这些数据集。
    # 如果读者将 ML4T_DATA_PATH 指向其他位置的下载目录，改变位置的只是自行下载的
    # 数据集，git 随仓库分发的数据集仍在原处。因此，应回退到仓库中的副本，
    # 以免因找不到已检入仓库的文件而抛出异常。
    """Locate a dataset that ships with the repository.

    ML4T_DATA_PATH defaults to ``<repo>/data``, so a clone finds these with no setup.
    A reader who points ML4T_DATA_PATH at a directory of downloads elsewhere has moved
    the datasets they downloaded, not the ones git delivered, so fall back to the
    repository copy rather than raising on a file that is checked in.
    """
    external = ML4T_DATA_PATH.joinpath(*parts)
    return external if external.exists() else REPO_ROOT.joinpath("data", *parts)


# --------------------------------------------------------------------------------
# AlgoSeek 数据集
# --------------------------------------------------------------------------------
#
# 本书使用四个 AlgoSeek 数据集。其中三个在下方页面公开提供，
# 无需账号或 API 密钥。第四个是标普 500 成分股日线数据，经 AlgoSeek 许可，
# 随本仓库分发（见 data/README.md#attribution）。
#
# 三个可下载的数据集中有两个采用 CSV 格式，而这里的加载器都读取 Parquet，因此这两个数据集的
# 处理流程为：下载 -> algoseek_convert.py ->（期权数据还需运行一个构建脚本）->
# 加载器。逐笔成交与报价数据已采用 Parquet 格式，文件布局也符合加载器的扫描要求，
# 只需解压。读者在数据集缺失时会看到下方说明，因此说明给出了具体操作流程，
# 而不是一个需要写信联系的地址。

ALGOSEEK_PAGE = "https://algoseek.com/ml-for-trading/"
ALGOSEEK_CONVERT = "data/equities/market/algoseek_convert.py"

_NASDAQ100_MINUTE_BARS_INSTRUCTIONS = f"""AlgoSeek publishes this dataset for the book.
No account, no API key, no license request.

  1. Download nasdaq-100-constituents-taq-ext.zip (5.9 GB) from
     {ALGOSEEK_PAGE}
  2. Convert it to the layout this loader reads:
     uv run python {ALGOSEEK_CONVERT} \\
       --dataset nasdaq100-minute-bars --source <path to the zip>

Coverage: 505 trading days, 2020-01-02 to 2021-12-31, extended-hours minute bars."""

_SP500_OPTIONS_INSTRUCTIONS = f"""AlgoSeek publishes this dataset for the book.
No account, no API key, no license request.

  1. Download options_daily_greeks_sp500.zip (14.1 GB) from
     {ALGOSEEK_PAGE}
  2. Convert it to the layout this loader reads:
     uv run python {ALGOSEEK_CONVERT} \\
       --dataset sp500-options --source <path to the zip>

The archive holds 1,275,314 gzipped files, so unpacking it first and pointing
--source at the extracted directory is considerably faster than reading from
the zip.

Coverage: 1,259 trading days 2017-2021, 634 symbols, full daily chains with Greeks."""


def _nasdaq100_taq_instructions(base_path: Path) -> str:
    # 中文说明
    # 逐笔数据的使用说明。数据以 Parquet 格式发布，无需转换。
    """Instructions for the ticks, which are published as parquet and need no conversion."""
    return f"""AlgoSeek publishes this dataset for the book.
No account, no API key, no license request.

  1. Download symbol=AAPL.zip (67 MB) from
     {ALGOSEEK_PAGE}
  2. Unzip it into the partition this loader scans — the archive holds the two
     date=YYYYMMDD.parquet files, not the symbol directory, so name it yourself:
     unzip -q "symbol=AAPL.zip" "*.parquet" -d "{base_path / "symbol=AAPL"}"

Naming the members matters: Dropbox writes a stray root entry into the archive,
and unzipping without "*.parquet" warns and exits 2 having extracted them anyway.

Already parquet in the layout this loader reads, so there is nothing to convert.

Coverage: AAPL on 2020-03-13 and 2020-03-16, trades and NBBO quote events."""


def _derived_from_raw_options(build_script: str) -> str:
    # 中文说明
    # 从原始期权链构建数据集的说明。
    """Instructions for a dataset built out of the raw option chains."""
    return f"""This dataset is derived from the raw S&P 500 option chains.

  1. Obtain the raw chains first — download options_daily_greeks_sp500.zip
     (14.1 GB) from {ALGOSEEK_PAGE} and convert it:
     uv run python {ALGOSEEK_CONVERT} --dataset sp500-options --source <path>
  2. Build this dataset from them:
     uv run python {build_script}"""


def load_sp500_index() -> pl.DataFrame:
    # 中文说明
    # 加载标普 500 指数 OHLCV 数据（随仓库分发）。
    #
    # 此数据集随 ML4T 仓库分发，无需另行下载，也无需 API 密钥。
    # 它提供自 1980 年起的标普 500 指数日度数据。
    #
    # 返回值：
    #     包含以下列的 DataFrame：timestamp, open, high, low, close
    #
    # 示例：
    #     >>> sp500 = load_sp500_index()
    #     >>> sp500.head()
    """Load S&P 500 index OHLCV data (bundled with repository).

    This dataset is shipped with the ML4T repository and does not require
    any download or API keys. It provides daily S&P 500 index data from 1980.

    Returns:
        DataFrame with columns: timestamp, open, high, low, close

    Example:
        >>> sp500 = load_sp500_index()
        >>> sp500.head()
    """
    path = _bundled("equities", "market", "sp500", "sp500.csv")
    if not path.exists():
        msg = f"S&P 500 index data not found at {path}."
        raise FileNotFoundError(msg)

    df = pl.read_csv(path, try_parse_dates=True)
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    return df


def load_us_equities(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 加载美国股票数据集（NASDAQ Data Link，1962-2018）。
    #
    # 数据集涵盖 3,199 家美国公司的股票，包括已退市股票，无幸存者偏差。
    #
    # 参数：
    #     symbols: 可选，按列表中的股票代码筛选（例如 ["AAPL", "MSFT"]）
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）
    #     max_symbols: 仅保留观测次数最多的 N 个股票代码（0 = 全部）。
    #     lazy: 返回尚未执行的查询计划，而非已收集的数据框。这样，调用方自己的
    #         ``select`` 和 ``filter`` 操作可下推至 Parquet 扫描阶段，无需等到
    #         数据框物化后再执行。该面板共有十四列、14.5M 行。2026-09-10 的实测结果显示，
    #         当调用方读取其中六列时，立即收集会生成 1.40 GB 的数据框，
    #         峰值 RSS 为 2.88 GB；延迟收集则生成 0.53 GB 的数据框，
    #         峰值 RSS 为 1.66 GB。
    #
    # 返回值：
    #     DataFrame，包含 timestamp, symbol, open, high, low, close, volume, adj_close
    #     等列；``lazy=True`` 时返回可生成该数据框的 LazyFrame。
    """Load US equities dataset (NASDAQ Data Link, 1962-2018).

    Survivorship-bias free dataset with 3,199 US companies including delisted stocks.

    Args:
        symbols: Optional list of symbols to filter (e.g., ["AAPL", "MSFT"])
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)
        max_symbols: Limit to N most-observed symbols (0 = all).
        lazy: Return the unexecuted plan instead of a collected frame, so a caller's
            own ``select`` and ``filter`` are pushed into the parquet scan rather than
            applied to a frame that has already been materialized. The panel is fourteen
            columns over 14.5M rows: measured on 2026-09-10, a caller that reads six of
            them collects a 1.40 GB frame at 2.88 GB peak RSS eagerly, and a 0.53 GB
            frame at 1.66 GB deferring the collect.

    Returns:
        DataFrame with columns: timestamp, symbol, open, high, low, close, volume, adj_close,
        etc., or the LazyFrame that produces it when ``lazy=True``.
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="US Equities Dataset",
            path=path,
            download_script="data/equities/market/us_equities/download.py",
            requires_api_key="QUANDL_API_KEY",
        )

    # 惰性扫描，将筛选条件下推至 Parquet 读取阶段（行组剪枝）。
    lf = pl.scan_parquet(path)
    schema_names = lf.collect_schema().names()

    symbol_col = "ticker" if "ticker" in schema_names else "symbol"
    # 若两列均存在，优先使用标准列 `timestamp`（旧快照同时包含
    # `date` 和 `timestamp`），否则在筛选后重命名会与现有的
    # `timestamp` 列冲突。处理方式与 load_sp500_daily_bars 一致。
    if "timestamp" in schema_names:
        time_col = "timestamp"
        drop_date = "date" in schema_names
    else:
        time_col = "date"
        drop_date = False
    time_type = lf.collect_schema()[time_col]

    if symbols:
        lf = lf.filter(pl.col(symbol_col).is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) >= lit)
    if end_date:
        if time_type == pl.Date:
            lf = lf.filter(pl.col(time_col) <= pl.lit(end_date).str.to_date())
        else:
            # 对 Datetime 使用半开区间，确保 `end_date` 当天零点以外的
            # 逐笔记录也包含在内（与日内数据加载器一致）。
            lf = lf.filter(
                pl.col(time_col) < pl.lit(end_date).str.to_datetime() + pl.duration(days=1)
            )

    if drop_date:
        lf = lf.drop("date")

    renames = {}
    if symbol_col != "symbol":
        renames[symbol_col] = "symbol"
    if time_col != "timestamp":
        renames[time_col] = "timestamp"
    if renames:
        lf = lf.rename(renames)

    if time_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    lf = apply_max_symbols(lf, max_symbols)
    return lf if lazy else lf.collect()


# group_by_dynamic 的重采样聚合规则
# 重采样后的 vwap 是窗口内各 vwap 按成交量加权的均值，不能按位置取其中一个值。
# 这里的其他列分别取首值、末值、极值或总和，每种做法都适合相应的列。
# 也正因如此，vwap 容易出错：列表的写法很容易让人给第五项也顺手选个聚合操作，
# 而 `.mean()` 看起来就很合适。只有窗口内各时段的成交量相同时，`.mean()` 才正确。
# 日内成交量在整个交易时段呈 U 形，因此开盘和收盘时的误差最大，
# 而这两个时段恰恰是市场微观结构
# 案例最关注的。
#
# 没有成交的分钟不参与计算，也不会拉低权重：当且仅当 `volume` 为 0 时，`vwap` 为
# null。分子和分母求和时都会排除空权重，不会将其算作一股价格为零的股票。
# 如果整个窗口内都没有成交，就没有成交量加权价格，
# 结果为 null，也就避免了除以零。
_VWAP_WEIGHT = pl.when(pl.col("vwap").is_not_null()).then(pl.col("volume")).otherwise(None)
_TRADE_OHLCV_AGGS = [
    pl.col("open").first().alias("open"),
    pl.col("high").max().alias("high"),
    pl.col("low").min().alias("low"),
    pl.col("close").last().alias("close"),
    pl.col("volume").sum().alias("volume"),
    pl.when(_VWAP_WEIGHT.sum() > 0)
    .then((pl.col("vwap") * _VWAP_WEIGHT).sum() / _VWAP_WEIGHT.sum())
    .otherwise(None)
    .alias("vwap"),
]

_QUOTE_OHLCV_AGGS = [
    pl.col("bid_open").first().alias("bid_open"),
    pl.col("bid_high").max().alias("bid_high"),
    pl.col("bid_low").min().alias("bid_low"),
    pl.col("bid_close").last().alias("bid_close"),
    pl.col("ask_open").first().alias("ask_open"),
    pl.col("ask_high").max().alias("ask_high"),
    pl.col("ask_low").min().alias("ask_low"),
    pl.col("ask_close").last().alias("ask_close"),
]

_RESAMPLE_FREQUENCIES = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h"}

# NYSE 和 NASDAQ 使用相同的美国股票交易日历，交易日完全一致，
# 每个交易日的开盘和收盘时间也相同，因此使用任一名称得到的时段边界都相同。
# `config/setup.yaml` 为 nasdaq100_microstructure 指定的是 NYSE。
_SESSION_CALENDAR = "NYSE"


@lru_cache(maxsize=1)
def _exchange_sessions() -> pl.DataFrame:
    # 中文说明
    # 每个交易时段一行，记录日期以及交易所的开盘和收盘时间。
    #
    # AlgoSeek 归档中的时间戳使用不带时区信息的美国东部时间，因此先将时段边界转换为
    # 美国东部时间，再去除时区信息，以便直接与这些时间戳比较。
    """One row per trading session: its date, and the exchange's open and close.

    Timestamps in the AlgoSeek archive are naive Eastern, so the bounds are converted
    to Eastern and stripped of their timezone to compare against them directly.
    """
    import pandas_market_calendars as mcal

    schedule = mcal.get_calendar(_SESSION_CALENDAR).schedule(
        start_date="1990-01-01", end_date="2035-12-31"
    )
    eastern = {
        name: schedule[name].dt.tz_convert("America/New_York").dt.tz_localize(None).to_numpy()
        for name in ("market_open", "market_close")
    }
    return pl.DataFrame(
        {
            "session_date": pl.Series(schedule.index.to_numpy()).cast(pl.Date),
            "session_open": pl.Series(eastern["market_open"], dtype=pl.Datetime("us")),
            "session_close": pl.Series(eastern["market_close"], dtype=pl.Datetime("us")),
        }
    )


def _filter_to_exchange_sessions(lf: pl.LazyFrame) -> pl.LazyFrame:
    # 中文说明
    # 按交易日仅保留交易所开市期间的 K 线。
    #
    # 每年有两个交易日提前收盘，固定使用 09:30-16:00 会出错：感恩节次日和
    # 平安夜，NYSE 和 NASDAQ 均在美国东部时间 13:00 收盘，因此在这些日期，
    # 13:00-16:00 的成交记录曾被当作常规时段的 K 线保留下来。
    # 这些时段成交稀疏：在 nasdaq100_microstructure 开发窗口中，
    # 股票数最少的五个 15 分钟横截面全部来自 2020-11-27 和
    # 2020-12-24 收盘后的 K 线，各截面仅有 40 至 52 只股票，而中位数为 102。
    # 这对分布影响很小，但对整个股票池内的排名，或是对多头和空头两端都必须成交的
    # 多空组合，影响就不可忽略。
    #
    # 出于同样的原因，交易所未开市的日期也会被剔除。
    """Keep the bars the exchange was open for, session by session.

    A fixed 09:30-16:00 clock bound is wrong on the two sessions a year the exchange
    closes early: NYSE and NASDAQ close at 13:00 ET the day after Thanksgiving and on
    Christmas Eve, so the 13:00-16:00 prints on those dates passed as ordinary bars.
    They are thin - the five narrowest 15-minute cross-sections in the
    nasdaq100_microstructure development window are all post-close bars on 2020-11-27
    and 2020-12-24, 40 to 52 symbols against a median of 102 - which is immaterial to a
    distribution and not immaterial to a rank across the universe or a long-short book
    that has to fill both legs.

    A date the exchange did not hold a session drops for the same reason.
    """
    columns = lf.collect_schema().names()
    return (
        lf.with_columns(pl.col("timestamp").dt.date().alias("_session_date"))
        .join(
            _exchange_sessions().lazy(),
            left_on="_session_date",
            right_on="session_date",
            how="inner",
        )
        .filter(
            (pl.col("timestamp") >= pl.col("session_open"))
            & (pl.col("timestamp") < pl.col("session_close"))
        )
        .select(columns)
    )


def load_nasdaq100_bars(
    frequency: str = "1m",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    include_quotes: bool = False,
    include_microstructure: bool = False,
    regular_hours: bool = True,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 加载 AlgoSeek 的 NASDAQ-100 成分股 K 线数据。
    #
    # 默认返回分钟级成交 OHLCV，仅保留交易所实际开市时段的数据。
    # 支持重采样到更低频率，也可选择包含买入和卖出报价的 OHLCV，
    # 或使用保留全部 60 个原始列的微观结构模式。
    #
    # 参数：
    #     frequency: K 线频率。``"1m"`` 返回原始分钟 K 线（不重采样）；
    #         ``"5m"``/``"15m"``/``"30m"``/``"1h"``/``"4h"``
    #         通过 ``group_by_dynamic`` 重采样。
    #         ``include_microstructure=True`` 时忽略此参数。
    #     symbols: 可选，按列表中的股票代码筛选。
    #     start_date: 可选，起始日期（YYYY-MM-DD）。
    #     end_date: 可选，结束日期（YYYY-MM-DD）。
    #     include_quotes: 为 True 时，除成交 OHLCV 外，还包含买入和卖出报价的
    #         OHLCV 列。风险层在按买卖报价执行交易时需要这些列。
    #         ``include_microstructure=True`` 时忽略此参数。
    #     include_microstructure: 为 True 时，返回 AlgoSeek 的全部 60 个原始列，
    #         不做列投影、常规交易时段筛选或重采样。
    #         此选项与 ``frequency != "1m"`` 和
    #         ``include_quotes`` 均互斥。
    #     regular_hours: 为 True（默认值）时，仅保留交易所开市期间的 K 线。
    #         时段边界取自 NYSE 日历记录的开盘和收盘时间，
    #         而非固定的 09:30-16:00。因此，每年在美国东部时间 13:00 收盘的
    #         两个交易日均以 13:00 为截止时间，未开市的日期则会被剔除。
    #         ``include_microstructure=True`` 时忽略此参数。
    #     lazy: 为 True 时，返回 LazyFrame 以延迟执行。
    #     max_symbols: 随机选取 N 个股票代码（0 = 全部）。相同种子产生相同结果。
    #
    # 返回值：
    #     DataFrame（``lazy=True`` 时为 LazyFrame），包含以下列：
    #
    #     - 默认：``[timestamp, symbol, open, high, low, close, volume]``。
    #     - 启用 ``include_quotes`` 时，增加 ``bid_open, bid_high, bid_low,
    #       bid_close, ask_open, ask_high, ask_low, ask_close``。
    #     - 启用 ``include_microstructure`` 时，返回 AlgoSeek 的全部 60 个原始列。
    """Load AlgoSeek NASDAQ-100 bar data.

    Default: minute-frequency trade OHLCV, filtered to the exchange's own session
    hours. Supports resampling to coarser frequencies, optional bid/ask quote
    OHLCV, and a raw 60-column microstructure mode.

    Args:
        frequency: Bar frequency. ``"1m"`` returns raw minute bars (no
            resampling); ``"5m"``/``"15m"``/``"30m"``/``"1h"``/``"4h"``
            resample via ``group_by_dynamic``. Ignored when
            ``include_microstructure=True``.
        symbols: Optional list of symbols to filter.
        start_date: Optional start date (YYYY-MM-DD).
        end_date: Optional end date (YYYY-MM-DD).
        include_quotes: If True, include bid/ask OHLCV columns alongside
            trade OHLCV. Required for bid/ask-aware execution in the risk
            layer. Ignored when ``include_microstructure=True``.
        include_microstructure: If True, return all 60 raw AlgoSeek columns
            without projection, regular-hours filtering, or resampling.
            Mutually exclusive with ``frequency != "1m"`` and
            ``include_quotes``.
        regular_hours: If True (default), keep only the bars the exchange was
            open for, bounded by the session open and close the NYSE calendar
            reports rather than by a fixed 09:30-16:00 clock. The two sessions a
            year that close at 13:00 ET therefore end at 13:00, and a date with
            no session drops. Ignored when ``include_microstructure=True``.
        lazy: If True, return a LazyFrame for deferred execution.
        max_symbols: Limit to N random symbols (0 = all). Seed-deterministic.

    Returns:
        DataFrame (or LazyFrame if ``lazy=True``) with columns:

        - Default: ``[timestamp, symbol, open, high, low, close, volume]``.
        - With ``include_quotes``: adds ``bid_open, bid_high, bid_low,
          bid_close, ask_open, ask_high, ask_low, ask_close``.
        - With ``include_microstructure``: all 60 raw AlgoSeek columns.
    """
    if include_microstructure and (frequency != "1m" or include_quotes):
        msg = (
            "include_microstructure=True returns the raw schema and cannot be "
            "combined with resampling (frequency!='1m') or include_quotes."
        )
        raise ValueError(msg)

    hive_path = ML4T_DATA_PATH / "equities" / "market" / "nasdaq100" / "minute_bars"
    if not hive_path.exists() or not list(hive_path.glob("year=*")):
        raise DataNotFoundError(
            dataset_name="NASDAQ-100 Minute Bars",
            path=hive_path,
            instructions=_NASDAQ100_MINUTE_BARS_INSTRUCTIONS,
        )

    lf = pl.scan_parquet(hive_path / "**/*.parquet", hive_partitioning=True)

    if start_date:
        lf = lf.filter(pl.col("date") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("date") <= pl.lit(end_date).str.to_date())
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))

    if include_microstructure:
        if max_symbols > 0:
            lf = apply_max_symbols(lf, max_symbols)
        return lf if lazy else lf.collect()

    trade_cols = [
        pl.col("timestamp"),
        pl.col("symbol"),
        pl.col("first_trade_price").alias("open"),
        pl.col("high_trade_price").alias("high"),
        pl.col("low_trade_price").alias("low"),
        pl.col("last_trade_price").alias("close"),
        pl.col("volume"),
        # 选取 AlgoSeek 的 `VolumeWeightPrice` 列，因为按 VWAP 成交的回测需要读取成交所在 K 线的 VWAP。
        # 当且仅当 `volume` 为 0，即该分钟没有成交时，这一列为 null。
        # 下方的 OHLC 筛选不会剔除这些行，因为成交价沿用最近一笔成交的价格，
        # 并非空值。因此，向调用方返回空的 vwap 是有意为之：
        # 没有成交的分钟没有成交量加权价格；如果不用空值，
        # 就只能拿沿用的旧收盘价来代替。
        pl.col("vwap"),
    ]
    quote_cols = [
        pl.col("open_bid_price").alias("bid_open"),
        pl.col("high_bid_price").alias("bid_high"),
        pl.col("low_bid_price").alias("bid_low"),
        pl.col("close_bid_price").alias("bid_close"),
        pl.col("open_ask_price").alias("ask_open"),
        pl.col("high_ask_price").alias("ask_high"),
        pl.col("low_ask_price").alias("ask_low"),
        pl.col("close_ask_price").alias("ask_close"),
    ]
    select_cols = trade_cols + quote_cols if include_quotes else trade_cols

    lf = lf.select(select_cols).filter(
        pl.col("open").is_not_null()
        & pl.col("high").is_not_null()
        & pl.col("low").is_not_null()
        & pl.col("close").is_not_null()
    )

    if regular_hours:
        lf = _filter_to_exchange_sessions(lf)

    lf = lf.sort("symbol", "timestamp")

    if frequency != "1m":
        every = _RESAMPLE_FREQUENCIES.get(frequency)
        if every is None:
            msg = (
                f"Unsupported frequency {frequency!r}. Use: {list(_RESAMPLE_FREQUENCIES)} or '1m'."
            )
            raise ValueError(msg)
        aggs = list(_TRADE_OHLCV_AGGS)
        if include_quotes:
            aggs.extend(_QUOTE_OHLCV_AGGS)
        lf = (
            lf.sort("timestamp")
            .group_by_dynamic("timestamp", every=every, group_by="symbol")
            .agg(aggs)
            .filter(pl.col("open").is_not_null())
            .sort("timestamp", "symbol")
        )

    if max_symbols > 0:
        lf = apply_max_symbols(lf, max_symbols)

    return lf if lazy else lf.collect()


def load_sp500_daily_bars(
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: list[str] | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载 AlgoSeek 的标普 500 成分股日线 OHLCV 数据。
    #
    # 参数：
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）
    #     symbols: 可选，按列表中的股票代码筛选
    #     max_symbols: 随机选取 N 个股票代码（0 = 全部）。相同种子产生相同结果。
    #
    # 返回值：
    #     DataFrame，包含以下列：timestamp, symbol, open, high, low, close, volume,
    #     adj_factor（用于拆股调整的累计价格因子）
    #
    # 覆盖范围：635,703 行，638 个股票代码，2017-01-03 至 2021-12-31。
    #
    # 数据随仓库分发，位于 data/equities/market/sp500/daily_bars.parquet，
    # 已经 AlgoSeek 许可再分发，见 data/README.md#attribution。
    """Load AlgoSeek daily OHLCV bars for S&P 500 constituents.

    Args:
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)
        symbols: Optional list of symbols to filter
        max_symbols: Limit to N random symbols (0 = all). Seed-deterministic.

    Returns:
        DataFrame with columns: timestamp, symbol, open, high, low, close, volume,
        adj_factor (cumulative price factor for split adjustment)

    Coverage: 635,703 rows, 638 symbols, 2017-01-03 to 2021-12-31.

    Bundled with the repository at data/equities/market/sp500/daily_bars.parquet and
    redistributed by permission of AlgoSeek; see data/README.md#attribution.
    """
    path = _bundled("equities", "market", "sp500", "daily_bars.parquet")
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Daily Bars",
            path=path,
            instructions=(
                "This dataset ships with the repository at\n"
                "data/equities/market/sp500/daily_bars.parquet, so a missing file means\n"
                "the checkout is incomplete rather than that a download is outstanding.\n"
                "Restore it with:\n"
                "  git checkout -- data/equities/market/sp500/daily_bars.parquet"
            ),
        )

    lf = pl.scan_parquet(path)
    schema_names = lf.collect_schema().names()

    time_col = "date" if "date" in schema_names else "timestamp"
    time_type = lf.collect_schema()[time_col]

    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) <= lit)

    # 统一列结构：重命名 date → timestamp（处理 date 和 timestamp 同时存在的情况）
    if "date" in schema_names and "timestamp" not in schema_names:
        lf = lf.rename({"date": "timestamp"})
    elif "date" in schema_names and "timestamp" in schema_names:
        lf = lf.drop("date")

    # 将保留下来的 timestamp 列转换为 Date 类型（筛选后检查最终数据类型）
    if lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    data = lf.collect()
    return apply_max_symbols(data, max_symbols)


def load_sp500_options(
    symbols: list[str] | None = None,
    option_type: Literal["C", "P", "all"] = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    include_greeks: bool = True,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 加载 AlgoSeek 的标普 500 成分股原始期权希腊字母数据。
    #
    # 警告：原始数据共 347M 行 / 占用磁盘 11GB / 占用内存 ~30GB。
    # 切勿以立即执行方式收集整个数据集。在数据处理流水线中请使用：
    #   - load_sp500_options_surface() — 每日隐含波动率曲面摘要
    #   - load_sp500_options_straddles() — 每日平值跨式组合数据
    # 此加载器仅用于探索性数据分析和深入分析。
    #
    # 采用惰性扫描和 Hive 分区剪枝以提高加载效率。
    # 仅读取与指定日期范围和股票代码匹配的数据。
    #
    # 参数：
    #     symbols: 可选，按列表中的标的股票代码筛选（例如 ["AAPL", "MSFT"]）
    #     option_type: "C" 仅选看涨期权，"P" 仅选看跌期权，"all" 选取两者
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）。默认为最早可用日期
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）。默认为最晚可用日期
    #     include_greeks: 为 True 时，包含 delta, gamma, theta, vega, rho 列
    #     lazy: 为 True 时，返回 LazyFrame 以延迟执行。默认为 False
    #     max_symbols: 随机选取 N 个股票代码（0 = 全部）。相同种子产生相同结果。
    #
    # 返回值：
    #     DataFrame（lazy=True 时为 LazyFrame），包含以下列：
    #         date, symbol, call_put, option_style, strike, expiration,
    #         years_to_maturity, days_to_maturity, underlying_price,
    #         bid, ask, mid_price, implied_vol, theo_price,
    #         delta, gamma, theta, vega, rho（仅当 include_greeks=True 时包含），
    #         iv_convergence
    #
    # 覆盖范围：2017-2021，~500 只标普 500 成分股的所有挂牌期权
    #
    # 示例：
    #     >>> # 加载 AAPL 在 2020 年的看涨期权
    #     >>> calls = load_sp500_options(symbols=["AAPL"], option_type="C",
    #     ...                            start_date="2020-01-01", end_date="2020-12-31")
    #     >>> # 对大型查询使用惰性加载
    #     >>> lf = load_sp500_options(lazy=True)
    #     >>> filtered = lf.filter(pl.col("implied_vol") > 0.5).collect()
    """Load RAW AlgoSeek options Greeks data for S&P 500 constituents.

    WARNING: Raw data is 347M rows / 11GB on disk / ~30GB in RAM.
    Do NOT collect the full dataset eagerly. For pipeline work, use:
      - load_sp500_options_surface() — daily IV surface summary
      - load_sp500_options_straddles() — daily ATM straddle data
    This loader is for EDA and deep-dive analysis only.

    Uses lazy scanning with Hive partition pruning for efficient loading.
    Only reads data matching the requested date range and symbols.

    Args:
        symbols: Optional list of underlying symbols to filter (e.g., ["AAPL", "MSFT"])
        option_type: "C" for calls only, "P" for puts only, "all" for both
        start_date: Optional start date (YYYY-MM-DD format). Default: earliest available
        end_date: Optional end date (YYYY-MM-DD format). Default: latest available
        include_greeks: If True, include delta, gamma, theta, vega, rho columns
        lazy: If True, return LazyFrame for deferred execution. Default: False
        max_symbols: Limit to N random symbols (0 = all). Seed-deterministic.

    Returns:
        DataFrame (or LazyFrame if lazy=True) with columns:
            date, symbol, call_put, option_style, strike, expiration,
            years_to_maturity, days_to_maturity, underlying_price,
            bid, ask, mid_price, implied_vol, theo_price,
            delta, gamma, theta, vega, rho (if include_greeks=True),
            iv_convergence

    Coverage: 2017-2021, ~500 S&P 500 constituents, all listed options

    Example:
        >>> # Load AAPL calls for 2020
        >>> calls = load_sp500_options(symbols=["AAPL"], option_type="C",
        ...                            start_date="2020-01-01", end_date="2020-12-31")
        >>> # Lazy load for large queries
        >>> lf = load_sp500_options(lazy=True)
        >>> filtered = lf.filter(pl.col("implied_vol") > 0.5).collect()
    """
    # 标准路径：采用 Hive 分区的期权数据
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options"
    if not base_path.exists() or not list(base_path.glob("year=*")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options Greeks",
            path=base_path,
            instructions=_SP500_OPTIONS_INSTRUCTIONS,
        )

    # 对 Hive 分区数据使用惰性扫描
    lf = pl.scan_parquet(
        base_path / "**/*.parquet",
        hive_partitioning=True,
    )

    # 统一列结构：重命名 date→timestamp，并转换为 Date 类型
    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    # 使用 timestamp 列按日期筛选
    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    # 按股票代码筛选（谓词下推）
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))

    # 按期权类型筛选
    if option_type != "all":
        lf = lf.filter(pl.col("call_put") == option_type)

    # 若未要求包含希腊字母，则移除相应列
    if not include_greeks:
        greek_cols = ["delta", "gamma", "theta", "vega", "rho"]
        existing = [c for c in greek_cols if c in lf.collect_schema().names()]
        if existing:
            lf = lf.drop(existing)

    # 依次按 timestamp、symbol、expiration、strike 排序
    lf = lf.sort(["timestamp", "symbol", "expiration", "strike"])

    if max_symbols > 0:
        lf = apply_max_symbols(lf, max_symbols)

    return lf if lazy else lf.collect()


def load_sp500_options_eda(
    symbols: list[str] | None = None,
    option_type: Literal["C", "P", "all"] = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    include_greeks: bool = True,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载用于探索性数据分析的标普 500 成分股期权数据集。
    #
    # 数据包含 AAPL、MSFT、GOOGL、AMZN、JPM、BA、XOM、KO 在
    # 2019-2020 年的每日期权链，按年分区，各年度文件可独立下载。
    # 保留 AlgoSeek 的完整字段（希腊字母、隐含波动率、诊断指标）。
    #
    # 参数：
    #     symbols: 可选，从八个可用股票代码中选取的子集。
    #     option_type: "C" 仅选看涨期权，"P" 仅选看跌期权，"all" 选取两者。
    #     start_date: 可选，起始日期（YYYY-MM-DD）。
    #     end_date: 可选，结束日期（YYYY-MM-DD）。
    #     include_greeks: 为 False 时，移除 delta, gamma, theta, vega, rho 列。
    #     max_symbols: 随机选取 N 个股票代码（0 = 全部）。
    #
    # 返回值：
    #     DataFrame，包含以下列：timestamp, symbol, call_put, option_style,
    #     strike, expiration, years_to_maturity, days_to_maturity,
    #     underlying_price, bid, ask, mid_price, implied_vol, theo_price,
    #     delta, gamma, theta, vega, rho, iv_convergence。
    """Load the S&P 500 options EDA dataset.

    Daily option chains for AAPL, MSFT, GOOGL, AMZN, JPM, BA, XOM, KO over
    2019-2020, partitioned by year so the files can be downloaded
    independently. Full AlgoSeek schema (Greeks, implied vol, diagnostics).

    Args:
        symbols: Optional subset of the eight available symbols.
        option_type: "C" for calls only, "P" for puts only, "all" for both.
        start_date: Optional start date (YYYY-MM-DD).
        end_date: Optional end date (YYYY-MM-DD).
        include_greeks: If False, drop delta, gamma, theta, vega, rho.
        max_symbols: Limit to N random symbols (0 = all).

    Returns:
        DataFrame with columns: timestamp, symbol, call_put, option_style,
        strike, expiration, years_to_maturity, days_to_maturity,
        underlying_price, bid, ask, mid_price, implied_vol, theo_price,
        delta, gamma, theta, vega, rho, iv_convergence.
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_eda"
    if not base_path.exists() or not list(base_path.glob("year=*.parquet")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — EDA subset",
            path=base_path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/build_options_eda.py"
            ),
        )

    lf = pl.scan_parquet(base_path / "year=*.parquet", hive_partitioning=True)

    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if option_type != "all":
        lf = lf.filter(pl.col("call_put") == option_type)
    if not include_greeks:
        greek_cols = [
            c
            for c in ("delta", "gamma", "theta", "vega", "rho")
            if c in lf.collect_schema().names()
        ]
        if greek_cols:
            lf = lf.drop(greek_cols)

    df = lf.sort(["timestamp", "symbol", "expiration", "call_put", "strike"]).collect()
    return apply_max_symbols(df, max_symbols)


def load_sp500_options_straddles_raw(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 加载 sp500_options 跨式组合案例使用的平值附近原始期权链，
    # 保留入选合约的完整生命周期。
    #
    # 对于每组 (symbol, strike,
    # expiration)，只要它在 2017-2021 年间任一时点进入 30D 平值跨式组合的候选窗口
    # （DTE ∈ [25, 35]，|delta| ∈ [0.35, 0.65]，隐含波动率求解收敛，买卖价差小），
    # 数据集就包含其从首次挂牌到到期的全部日度观测，涵盖看涨和看跌两条腿。
    #
    # 参数：
    #     symbols: 可选，按列表中的标的股票代码筛选。
    #     start_date: 可选，起始日期（YYYY-MM-DD）。
    #     end_date: 可选，结束日期（YYYY-MM-DD）。
    #     lazy: 为 True 时，返回 LazyFrame 以延迟执行。
    #     max_symbols: 随机选取 N 个股票代码（0 = 全部）。
    #
    # 返回值：
    #     包含 AlgoSeek 期权链全部字段的 DataFrame（或 LazyFrame）。
    """Load the lifecycle-preserving ATM-band raw option chains used by the
    sp500_options straddle case study.

    Contains every daily observation (both legs) of each (symbol, strike,
    expiration) contract that enters the 30D ATM straddle candidate window
    (DTE ∈ [25, 35], |delta| ∈ [0.35, 0.65], converged IV, tight spread) at
    any point during 2017-2021 — from first listing through expiration.

    Args:
        symbols: Optional list of underlying symbols to filter.
        start_date: Optional start date (YYYY-MM-DD).
        end_date: Optional end date (YYYY-MM-DD).
        lazy: If True, return a LazyFrame for deferred execution.
        max_symbols: Limit to N random symbols (0 = all).

    Returns:
        DataFrame (or LazyFrame) with the full AlgoSeek option-chain schema.
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"
    if not base_path.exists() or not list(base_path.glob("year=*.parquet")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — ATM-band straddle raw chains",
            path=base_path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/build_options_straddles_raw.py"
            ),
        )

    lf = pl.scan_parquet(base_path / "year=*.parquet", hive_partitioning=True)

    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))

    lf = lf.sort(["timestamp", "symbol", "expiration", "call_put", "strike"])

    if max_symbols > 0:
        lf = apply_max_symbols(lf, max_symbols)

    return lf if lazy else lf.collect()


def load_sp500_options_surface(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载标普 500 成分股期权的每日隐含波动率曲面摘要。
    #
    # 每个 (symbol, date) 组合一行，包含 7d/30d/90d 期限的平值隐含波动率、
    # 25-delta 风险逆转、期限结构斜率与比率、买卖价差以及
    # 隐含波动率求解的收敛质量。
    #
    # 列：timestamp, symbol, iv_30_atm, iv_7_atm, iv_90_atm,
    # iv_30_put_25d, iv_30_call_25d, skew_rr_30_25d, spread_atm_30,
    # qc_converged_share, term_slope_near_atm, term_slope_far_atm,
    # term_ratio_atm, term_convexity, skew_to_atm_ratio。
    #
    # 隐含波动率由报价反推求得，并非直接报价。数据供应商用 -1 记录求解失败，
    # 而不将其记为缺失值。加载器将这些占位值返回为 null，
    # 由任一占位值衍生的所有曲面指标也返回为 null，
    # 这样调用方就会将无法获得的值识别为缺失值，
    # 而不会误读为负波动率。见 ``_null_unsolved_iv``。
    #
    # sp500_equity_option_analytics/03_financial_features.py 使用此摘要，
    # 并展示了如何从原始期权链计算该摘要。
    """Load the daily IV surface summary for S&P 500 options.

    One row per (symbol, date) with ATM implied vol at 7d/30d/90d tenors,
    25-delta risk reversal, term structure slope/ratio, bid-ask spread, and
    IV convergence quality.

    Columns: timestamp, symbol, iv_30_atm, iv_7_atm, iv_90_atm,
    iv_30_put_25d, iv_30_call_25d, skew_rr_30_25d, spread_atm_30,
    qc_converged_share, term_slope_near_atm, term_slope_far_atm,
    term_ratio_atm, term_convexity, skew_to_atm_ratio.

    An implied volatility is solved for, not quoted, and the vendor records a
    failed solve as -1 rather than as a missing value. Those placeholders are
    returned as nulls, along with every surface measure derived from one, so
    that a caller sees a value it does not have as missing rather than as a
    negative volatility. See ``_null_unsolved_iv``.

    Used by sp500_equity_option_analytics/03_financial_features.py, which
    also shows how this summary is computed from raw option chains.
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_surface_daily.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — Daily IV Surface",
            path=path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/materialize_options.py"
            ),
            derivation_notebook=(
                "case_studies/sp500_equity_option_analytics/03_financial_features.py"
            ),
        )
    df = pl.read_parquet(path)
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if start_date:
        df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    df = apply_max_symbols(df, max_symbols)
    return _null_unsolved_iv(df).sort(["timestamp", "symbol"])


# : 曲面指标及计算各指标所用的隐含波动率，依据
# : ``data/equities/market/sp500/materialize_options.py``。只有输入值均求解成功，
# : 指标才有效，因此将占位值设为空值时，由该值计算的差值
# : 和比率也必须设为空值。
_IV_LEVELS = (
    "iv_30_atm",
    "iv_7_atm",
    "iv_90_atm",
    "iv_30_put_25d",
    "iv_30_call_25d",
)
_IV_DERIVED = {
    "skew_rr_30_25d": ("iv_30_put_25d", "iv_30_call_25d"),
    "term_slope_near_atm": ("iv_30_atm", "iv_7_atm"),
    "term_slope_far_atm": ("iv_90_atm", "iv_30_atm"),
    "term_ratio_atm": ("iv_90_atm", "iv_7_atm"),
    "term_convexity": ("iv_7_atm", "iv_90_atm", "iv_30_atm"),
    "skew_to_atm_ratio": ("iv_30_put_25d", "iv_30_call_25d", "iv_30_atm"),
}


def _null_unsolved_iv(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 隐含波动率求解失败时返回 null，而非 -1。
    #
    # 期权链中每份合约有一个报价，隐含波动率由该报价通过数值方法反推。
    # 求解不收敛时，数据供应商记为
    # -1，而 ``materialize_options.py`` 会将该占位值带入后续计算：
    # 将未求解的一条腿与已求解的另一条腿取平均，得到的值为负，
    # 却已看不出它源于占位值。跨期限或跨行权价计算的每个差值
    # 和比率也都会受到同样的影响。
    #
    # 负的年化标准差对调用方没有可用的含义，而且比缺失值更糟：
    # 它会在 ``drop_nulls`` 后保留下来，在排名中排到底部，
    # 还会被计入均值。在这里统一处理后，
    # 所有读取该数据集的调用方都会得到一致的求解失败结果，
    # 不必各自重新摸索文件如何表示失败。
    """Return a failed implied-volatility solve as a null rather than as -1.

    The option chain carries one quote per contract and the implied volatility is
    recovered from it numerically. Where that does not converge the vendor writes
    -1, and ``materialize_options.py`` carries the placeholder through: averaging
    an unsolved leg with a solved one leaves a value that is negative without
    being recognisably a placeholder, and every difference and ratio taken across
    tenors or strikes inherits it the same way.

    A negative annualized standard deviation is not a quantity a caller can do
    anything with, and it is worse than missing: it survives ``drop_nulls``, it
    sorts to the bottom of a ranking, and it enters a mean. Normalising it here
    means every reader of this dataset gets the same answer to what the file does
    with failure, rather than each one rediscovering it.
    """
    levels = [c for c in _IV_LEVELS if c in df.columns]
    if not levels:
        return df
    df = df.with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in levels)
    derived = [
        pl.when(pl.all_horizontal(pl.col(i).is_not_null() for i in inputs if i in levels))
        .then(pl.col(name))
        .alias(name)
        for name, inputs in _IV_DERIVED.items()
        if name in df.columns and any(i in levels for i in inputs)
    ]
    return df.with_columns(derived) if derived else df


def load_sp500_options_straddles(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载标普 500 成分股期权的每日 30D 平值跨式组合数据集。
    #
    # 每个 (symbol, date) 组合一行，包含行权价和到期日相同的看涨与看跌期权腿的明细，
    # 以及跨式组合层面的汇总指标（中间价、买价/卖价、
    # 买卖价差、delta、gamma、theta、vega、隐含波动率、距到期天数）。
    # sp500_options/04_financial_features.py 使用此数据集。
    """Load the daily 30D ATM straddle dataset for S&P 500 options.

    One row per (symbol, date) with call and put leg details at matched
    strike and expiration, plus straddle-level aggregates (mid, bid/ask,
    spread, delta, gamma, theta, vega, IV, DTE). Used by
    sp500_options/04_financial_features.py.
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_daily.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — Daily 30D ATM Straddles",
            path=path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/materialize_options.py"
            ),
            derivation_notebook="data/equities/market/sp500/materialize_options.py",
        )
    lf = pl.scan_parquet(path)
    schema_names = lf.collect_schema().names()
    time_col = "date" if "date" in schema_names else "timestamp"
    time_type = lf.collect_schema()[time_col]

    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) <= lit)

    if time_col == "date" and "timestamp" not in schema_names:
        lf = lf.rename({"date": "timestamp"})

    df = lf.collect()
    df = apply_max_symbols(df, max_symbols)
    return df.sort(["symbol", "timestamp"])


def load_nasdaq100_taq(
    symbols: list[str] | None = None,
    event_types: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载 2020 年 3 月（新冠疫情引发市场暴跌期间）的 AlgoSeek TAQ 逐笔数据。
    #
    # 数据以微秒精度记录每笔成交和每次全国最佳买卖报价（NBBO）事件，
    # 涵盖第 3 章对比的两个交易日：2020-03-13，以及触发市场熔断的
    # 2020-03-16。
    #
    # 参数：
    #     symbols: 可选，按列表中的股票代码筛选。公开发布的子集仅含
    #             AAPL。完整商业行情数据采用相同的文件布局，因此本地存有
    #             更多股票数据的读者可在此传入相应代码。
    #     event_types: 可选，按列表中的事件类型筛选。可选值：
    #         - "TRADE": 已执行的交易
    #         - "TRADE NB": 非约束性交易
    #         - "TRADE CANCELLED": 成交撤销
    #         - "QUOTE BID" / "QUOTE ASK": NBBO 报价
    #         - "QUOTE BID NB" / "QUOTE ASK NB": 非约束性报价
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）
    #
    # 返回值：
    #     DataFrame，包含以下列：
    #         timestamp（微秒精度）, symbol, event_type,
    #         price, quantity, exchange, conditions
    #
    # 覆盖范围：AAPL 共 21,284,141 个事件，其中 2020-03-13 有 13,651,726 个，
    # 2020-03-16 有 7,632,415 个。
    """Load AlgoSeek TAQ tick data for March 2020 (COVID crash period).

    Individual trade and NBBO quote events at microsecond precision, on the two
    days Chapter 3 contrasts: 2020-03-13, and the circuit-breaker session of
    2020-03-16.

    Args:
        symbols: Optional list of symbols to filter. The published slice holds
                AAPL only; the full commercial feed shares this layout, so a
                reader with more symbols on disk can pass them here.
        event_types: Optional list of event types to filter. Available:
            - "TRADE": Executed trades
            - "TRADE NB": Non-binding trades
            - "TRADE CANCELLED": Trade cancellations
            - "QUOTE BID" / "QUOTE ASK": NBBO quotes
            - "QUOTE BID NB" / "QUOTE ASK NB": Non-binding quotes
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)

    Returns:
        DataFrame with columns:
            timestamp (microsecond precision), symbol, event_type,
            price, quantity, exchange, conditions

    Coverage: 21,284,141 events — 13,651,726 on 2020-03-13 and 7,632,415 on
    2020-03-16 — for AAPL.
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "trade_and_quotes"

    algoseek_instructions = _nasdaq100_taq_instructions(base_path)

    if not base_path.exists() or not list(base_path.glob("symbol=*")):
        raise DataNotFoundError(
            dataset_name="Trade and Quotes Tick Data",
            path=base_path,
            instructions=algoseek_instructions,
        )

    # 按股票代码筛选条件加载数据
    if symbols:
        # 读取指定股票代码的分区
        dfs = []
        for s in symbols:
            pattern = base_path / f"symbol={s}" / "*.parquet"
            files = list(pattern.parent.glob(pattern.name))
            if files:
                df = pl.read_parquet(files).with_columns(pl.lit(s).alias("symbol"))
                dfs.append(df)
        if not dfs:
            raise DataNotFoundError(
                dataset_name="Trade and Quotes Tick Data",
                path=base_path,
                instructions=algoseek_instructions,
            )
        data = pl.concat(dfs, how="diagonal_relaxed")
    else:
        # 使用 Hive 分区读取全部数据（仅按 symbol 分区）
        data = pl.read_parquet(
            base_path / "**/*.parquet",
            hive_partitioning=True,
        )

    # 应用筛选条件
    if event_types:
        data = data.filter(pl.col("event_type").is_in(event_types))
    if start_date:
        data = data.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return data.sort(["symbol", "timestamp"])


def load_mbo_data(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    list_files: bool = False,
) -> pl.DataFrame | list[Path]:
    # 中文说明
    # 加载 DataBento MBO（逐笔委托行情）数据。
    #
    # 高频订单簿数据来自 NASDAQ ITCH，通过 DataBento API 获取。
    # 包含单笔订单消息（新增、撤单、订单成交、修改、交易）。
    #
    # 参数：
    #     symbols: 可选，按列表中的股票代码筛选（例如 ["NVDA"]）
    #             可用代码：NVDA（2024 年 11 月，10 个交易日）
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）
    #     list_files: 为 True 时，仅返回文件路径列表，不加载数据。
    #         适用于需要逐日遍历文件的笔记本。
    #
    # 返回值：
    #     list_files=False（默认）时，返回包含以下列的 DataFrame：
    #         ts_event, symbol, action, side, price, size, order_id, flags
    #     list_files=True 时，返回指向 Parquet 文件的 Path 对象列表
    #
    # 覆盖范围：2024 年 11 月的 10 个交易日，仅含 NVDA
    #
    # 示例：
    #     >>> # 加载全部数据
    #     >>> df = load_mbo_data(symbols=["NVDA"])
    #     >>> # 加载指定日期范围的数据
    #     >>> df = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-08")
    #     >>> # 获取文件路径以便遍历
    #     >>> files = load_mbo_data(symbols=["NVDA"], list_files=True)
    #     >>> for f in files:
    #     ...     day_df = pl.read_parquet(f)
    """Load DataBento MBO (Market-By-Order) tick data.

    High-frequency order book data from NASDAQ ITCH via DataBento API.
    Includes individual order messages (add, cancel, fill, modify, trade).

    Args:
        symbols: Optional list of symbols to filter (e.g., ["NVDA"])
                Available: NVDA (Nov 2024, 10 trading days)
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)
        list_files: If True, return list of file paths instead of loading data.
            Useful for notebooks that need to iterate files day-by-day.

    Returns:
        If list_files=False (default): DataFrame with columns:
            ts_event, symbol, action, side, price, size, order_id, flags
        If list_files=True: List of Path objects to parquet files

    Coverage: 10 trading days in November 2024, NVDA only

    Example:
        >>> # Load all data
        >>> df = load_mbo_data(symbols=["NVDA"])
        >>> # Load date range
        >>> df = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-08")
        >>> # Get file paths for iteration
        >>> files = load_mbo_data(symbols=["NVDA"], list_files=True)
        >>> for f in files:
        ...     day_df = pl.read_parquet(f)
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order"
    if not base_path.exists():
        raise DataNotFoundError(
            dataset_name="DataBento MBO Data",
            path=base_path,
            instructions=(
                "Recommended: manual download from the Databento Download Center.\n"
                "  See data/equities/market/microstructure/MBO_DOWNLOAD.md for step-by-step\n"
                "  instructions (XNAS.ITCH, schema mbo, NVDA, 2024-11-04 to 2024-11-15,\n"
                "  Parquet output, ~$5).\n"
                "\n"
                "Alternative: API script (requires DATABENTO_API_KEY in .env):\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py --estimate-only\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py"
            ),
        )

    # 查找可用的股票代码
    available_symbols = [d.name for d in base_path.iterdir() if d.is_dir()]
    if not available_symbols:
        raise DataNotFoundError(
            dataset_name="DataBento MBO Data",
            path=base_path,
            instructions=(
                "Recommended: manual download from the Databento Download Center.\n"
                "  See data/equities/market/microstructure/MBO_DOWNLOAD.md for step-by-step\n"
                "  instructions (XNAS.ITCH, schema mbo, NVDA, 2024-11-04 to 2024-11-15,\n"
                "  Parquet output, ~$5).\n"
                "\n"
                "Alternative: API script (requires DATABENTO_API_KEY in .env):\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py --estimate-only\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py"
            ),
        )

    # 筛选股票代码
    load_symbols = symbols if symbols else available_symbols
    load_symbols = [s for s in load_symbols if s in available_symbols]

    if not load_symbols:
        available = ", ".join(available_symbols)
        msg = f"No matching symbols found. Available: {available}"
        raise ValueError(msg)

    # 收集文件路径
    all_files = []
    for symbol in load_symbols:
        symbol_dir = base_path / symbol
        all_files.extend(sorted(symbol_dir.glob("*.parquet")))

    if not all_files:
        raise DataNotFoundError(
            dataset_name="DataBento MBO Data",
            path=base_path,
            instructions=(
                "Recommended: manual download from the Databento Download Center.\n"
                "  See data/equities/market/microstructure/MBO_DOWNLOAD.md for step-by-step\n"
                "  instructions (XNAS.ITCH, schema mbo, NVDA, 2024-11-04 to 2024-11-15,\n"
                "  Parquet output, ~$5).\n"
                "\n"
                "Alternative: API script (requires DATABENTO_API_KEY in .env):\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py --estimate-only\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py"
            ),
        )

    # 若调用方要求，则返回文件列表
    if list_files:
        return sorted(all_files)

    # 加载数据
    dfs = []
    for f in all_files:
        df = pl.read_parquet(f)
        # 根据目录结构推断股票代码
        symbol = f.parent.name
        if "symbol" not in df.columns:
            df = df.with_columns(pl.lit(symbol).alias("symbol"))
        dfs.append(df)

    data = pl.concat(dfs, how="diagonal_relaxed")

    # 统一列结构：重命名 ts_event → timestamp
    if "ts_event" in data.columns and "timestamp" not in data.columns:
        data = data.rename({"ts_event": "timestamp"})

    # 按日期筛选
    if start_date:
        data = data.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return data.sort(["symbol", "timestamp"])


def load_nasdaq_itch(
    message_types: list[str] | None = None,
    symbols: list[str] | None = None,
    get_base_path: bool = False,
    must_exist: bool = True,
) -> pl.DataFrame | Path:
    # 中文说明
    # 加载已解析的 NASDAQ ITCH 消息数据。
    #
    # 这些 ITCH 协议消息来自 NASDAQ TotalView-ITCH 行情源，已预先解析。
    # 不同类型的消息分别存放在独立分区中。
    #
    # 参数：
    #     message_types: 可选，按列表中的消息类型筛选。可选值：
    #         - "A": 新增订单（不含市场参与者标识）
    #         - "F": 新增订单（含市场参与者标识）
    #         - "E": 订单成交
    #         - "C": 订单成交（含成交价）
    #         - "X": 撤销订单数量
    #         - "D": 删除订单
    #         - "U": 替换订单
    #         - "P": 成交（非交叉成交）
    #         - "Q": 交叉成交
    #         - "I": 买卖盘不平衡信息
    #         - "S": 系统事件
    #         - "R": 股票目录
    #         - "H": 股票交易状态变更
    #     symbols: 可选，按列表中的股票代码筛选（例如 ["AAPL", "MSFT"]）
    #     get_base_path: 为 True 时，返回解析后的根路径，不加载数据。
    #         适用于需要直接访问各消息类型目录的笔记本。
    #     must_exist: 消息目录缺失时是否报错。所有读取数据的调用方都应使用 True：
    #         数据就在该目录中，目录缺失时应提示如何下载。第 3 章的解析器笔记本
    #         是唯一写入该目录的调用方，它传入 False
    #         以获取写入路径。
    #
    # 返回值：
    #     get_base_path=False（默认）时，返回 DataFrame，其列随消息类型而异。
    #         常见列包括：timestamp, stock, order_reference_number, shares, price
    #     get_base_path=True 时，返回 ITCH 消息目录的路径
    #
    # 注意：
    #     原始 ITCH 文件（每个 ~5GB）必须先用第 3 章笔记本中的 Rust 解析器
    #     或 Python 解析器解析。
    #
    # 示例：
    #     >>> # 加载所有新增订单消息
    #     >>> df = load_nasdaq_itch(message_types=["A", "F"])
    #     >>> # 获取根路径，以便按需访问文件
    #     >>> itch_path = load_nasdaq_itch(get_base_path=True)
    #     >>> add_orders = pl.read_parquet(itch_path / "A")
    """Load parsed NASDAQ ITCH message data.

    Pre-parsed ITCH protocol messages from NASDAQ TotalView-ITCH feed.
    Messages are organized by type in separate partitions.

    Args:
        message_types: Optional list of message types to filter. Available:
            - "A": Add Order (no attribution)
            - "F": Add Order (with attribution)
            - "E": Order Executed
            - "C": Order Executed with Price
            - "X": Order Cancel
            - "D": Order Delete
            - "U": Order Replace
            - "P": Trade (non-cross)
            - "Q": Cross Trade
            - "I": Imbalance
            - "S": System Event
            - "R": Stock Directory
            - "H": Stock Trading Action
        symbols: Optional list of stock symbols to filter (e.g., ["AAPL", "MSFT"])
        get_base_path: If True, return the resolved base path instead of loading data.
            Useful for notebooks that need direct access to message type directories.
        must_exist: Whether an absent messages directory is an error. True is right for
            every reader: the directory is the data, so its absence is the download
            instruction. The parser notebook of Chapter 3 is the one caller that writes
            the directory, and it passes False to be told where to write.

    Returns:
        If get_base_path=False (default): DataFrame with message-type-specific columns.
            Common columns include: timestamp, stock, order_reference_number, shares, price
        If get_base_path=True: Path to ITCH messages directory

    Note:
        Raw ITCH files (~5GB each) must first be parsed using the Rust parser
        or Python parser in Chapter 3 notebooks.

    Example:
        >>> # Load all add orders
        >>> df = load_nasdaq_itch(message_types=["A", "F"])
        >>> # Get base path for custom access
        >>> itch_path = load_nasdaq_itch(get_base_path=True)
        >>> add_orders = pl.read_parquet(itch_path / "A")
    """
    base_path = (
        ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"
    )
    if not must_exist and not get_base_path:
        raise ValueError("must_exist=False only makes sense with get_base_path=True")
    # 空目录也视为缺失。如果解析过程在写入任何数据之前停止，就可能留下空目录。
    # 否则，仅请求路径的调用方会拿到这个空目录的路径，看不到下载说明，
    # 直到后续处理空数据框时才会出错。
    has_messages = base_path.is_dir() and any(
        d.is_dir() and len(d.name) == 1 and d.name.isupper() for d in base_path.iterdir()
    )
    if must_exist and not has_messages:
        raise DataNotFoundError(
            dataset_name="NASDAQ ITCH Parsed Messages",
            path=base_path,
            download_script="data/equities/market/microstructure/nasdaq_itch_download.py",
        )

    # 若调用方要求，则返回根路径
    if get_base_path:
        return base_path

    # 查找可用的消息类型（仅检查以单个大写字母命名的目录）
    available_types = [
        d.name for d in base_path.iterdir() if d.is_dir() and len(d.name) == 1 and d.name.isupper()
    ]
    if not available_types:
        raise DataNotFoundError(
            dataset_name="NASDAQ ITCH Parsed Messages",
            path=base_path,
            download_script="data/equities/market/microstructure/nasdaq_itch_download.py",
        )

    # 筛选消息类型
    load_types = message_types if message_types else available_types
    load_types = [t for t in load_types if t in available_types]

    if not load_types:
        available = ", ".join(sorted(available_types))
        msg = f"No matching message types found. Available: {available}"
        raise ValueError(msg)

    # 加载数据
    dfs = []
    for msg_type in load_types:
        type_dir = base_path / msg_type
        files = sorted(type_dir.glob("*.parquet"))
        if files:
            df = pl.read_parquet(files)
            if "message_type" not in df.columns:
                df = df.with_columns(pl.lit(msg_type).alias("message_type"))
            dfs.append(df)

    if not dfs:
        raise DataNotFoundError(
            dataset_name="NASDAQ ITCH Parsed Messages",
            path=base_path,
            download_script="data/equities/market/microstructure/nasdaq_itch_download.py",
        )

    data = pl.concat(dfs, how="diagonal_relaxed")

    # 若指定了股票代码，则按代码筛选
    if symbols:
        # ITCH 使用 'stock' 列
        stock_col = "stock" if "stock" in data.columns else "symbol"
        if stock_col in data.columns:
            data = data.filter(pl.col(stock_col).is_in(symbols))

    return data


def load_firm_characteristics(
    split: Literal["all", "train", "valid", "test"] = "all",
    include_macro: bool = False,
) -> pl.DataFrame:
    # 中文说明
    # 加载用于机器学习资产定价的公司特征数据集。
    #
    # Chen-Pelger-Zhu (2020) 匿名化数据集包含美国股票的 46 项公司特征
    # （会计比率、基于价格的指标）和月度收益率。
    # 在每个已发布的数据子集内，同一家公司的匿名标识符保持不变。
    #
    # 参数：
    #     split: 要加载的数据子集（"all", "train", "valid", "test"）
    #            - train: 1967-1986
    #            - valid: 1987-1991
    #            - test: 1992-2016
    #     include_macro: 是否包含宏观经济变量列
    #
    # 返回值：
    #     包含 symbol、timestamp、46 项公司特征及收益率的 DataFrame
    """Load firm characteristics dataset for ML-based asset pricing.

    Chen-Pelger-Zhu (2020) anonymized dataset with 46 firm characteristics
    (accounting ratios, price-based measures) and monthly returns for US equities.
    Anonymous identifiers are persistent within each published data split.

    Args:
        split: Which split to load ("all", "train", "valid", "test")
               - train: 1967-1986
               - valid: 1987-1991
               - test: 1992-2016
        include_macro: Whether to include macro columns

    Returns:
        DataFrame with symbol, timestamp, 46 firm characteristics, and returns
    """
    filename = f"firm_characteristics_{split}.parquet"

    path = ML4T_DATA_PATH / "equities" / "firm_characteristics" / filename

    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Firm Characteristics Dataset (Chen-Pelger-Zhu 2020)",
            path=path,
            download_script="data/equities/firm_characteristics/download.py",
        )

    df = pl.read_parquet(path)

    # 将 date 列统一命名为 timestamp，以符合标准列结构。
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    required = {"symbol", "timestamp", "split"}
    if missing := required.difference(df.columns):
        raise ValueError(
            f"Outdated firm-characteristics parquet at {path}: missing {sorted(missing)}. "
            "Re-run data/equities/firm_characteristics/download.py --convert to recover "
            "persistent anonymous identifiers from the published tensors."
        )
    if split != "all":
        df = df.filter(pl.col("split") == split)

    if not include_macro:
        # 如果存在宏观经济变量列，则将其移除
        macro_cols = [c for c in df.columns if c.startswith("macro_")]
        if macro_cols:
            df = df.drop(macro_cols)

    return df


def load_iex_hist(
    feed: Literal["tops", "deep"] = "deep",
    data_type: Literal["quotes", "trades", "price_levels", "all"] = "all",
    symbols: list[str] | None = None,
    dates: list[str] | None = None,
    get_raw_files: bool = False,
) -> pl.DataFrame | list[Path]:
    # 中文说明
    # 加载 IEX HIST 行情数据（IEX 交易所免费公开的数据）。
    #
    # IEX 免费提供最近 12 个月的历史行情数据，覆盖期滚动更新。
    # 必须先使用 iex_hist.py 下载数据，再用
    # iex_lob_reconstruction 笔记本解析。
    #
    # 参数：
    #     feed: 要加载的行情源：
    #         - "deep": 订单簿的全部档位（各价位更新）- 重建限价订单簿（LOB）所需
    #         - "tops": 仅含最高买价和最低卖价所在档位的行情（最优买卖报价和成交）
    #     data_type: 要加载的数据类型：
    #         - "quotes": 最优买卖报价（BBO）更新（买卖双方的报价及挂单量）
    #         - "trades": 成交记录
    #         - "price_levels": 各价位更新（仅 DEEP 提供，用于重建 LOB）
    #         - "all": 所有可用的数据类型
    #     symbols: 可选，按指定的证券代码列表筛选（例如 ["AAPL", "SPY"]）
    #     dates: 可选，按指定的日期列表筛选（YYYYMMDD 格式）
    #     get_raw_files: 若为 True，则返回原始 pcap 文件的路径列表，
    #         不加载已解析的数据。适用于需要自行解析数据的笔记本。
    #
    # 返回值：
    #     若 get_raw_files=False（默认）：包含所请求数据的 DataFrame
    #     若 get_raw_files=True：指向原始 pcap.gz 文件的 Path 对象列表
    #
    # 注意：
    #     原始 pcap 文件必须先解析才能使用。iex_lob_reconstruction
    #     笔记本负责解析并将结果保存到标准位置。
    #
    # 数据来源：
    #     数据由 IEX 免费提供。访问或使用 IEX 历史数据，
    #     即表示您同意《IEX 历史数据使用条款》：
    #     https://www.iexexchange.io/legal/hist-data-terms
    #
    # 示例：
    #     >>> # 加载全部 DEEP 数据
    #     >>> df = load_iex_hist(feed="deep")
    #     >>> # 仅加载指定证券代码的成交记录
    #     >>> trades = load_iex_hist(feed="tops", data_type="trades", symbols=["AAPL"])
    #     >>> # 获取原始文件以便自行解析
    #     >>> raw_files = load_iex_hist(feed="deep", get_raw_files=True)
    """Load IEX HIST market data (free public data from IEX Exchange).

    IEX provides free historical market data with 12 months rolling history.
    Data must be downloaded first using iex_hist.py, then parsed by the
    iex_lob_reconstruction notebook.

    Args:
        feed: Which feed to load:
            - "deep": Full depth of book (price level updates) - required for LOB
            - "tops": Top of book only (BBO quotes and trades)
        data_type: Which data type to load:
            - "quotes": BBO quote updates (bid/ask prices and sizes)
            - "trades": Trade executions
            - "price_levels": Price level updates (DEEP only, for LOB reconstruction)
            - "all": All available data types
        symbols: Optional list of symbols to filter (e.g., ["AAPL", "SPY"])
        dates: Optional list of dates to filter (YYYYMMDD format)
        get_raw_files: If True, return list of raw pcap file paths instead of
            loading parsed data. Useful for notebooks that need to parse data.

    Returns:
        If get_raw_files=False (default): DataFrame with requested data
        If get_raw_files=True: List of Path objects to raw pcap.gz files

    Note:
        Raw pcap files must be parsed before use. The iex_lob_reconstruction
        notebook handles parsing and saves results to the canonical location.

    Attribution:
        Data provided for free by IEX. By accessing or using IEX Historical Data,
        you agree to the IEX Historical Data Terms of Use:
        https://www.iexexchange.io/legal/hist-data-terms

    Example:
        >>> # Load all DEEP data
        >>> df = load_iex_hist(feed="deep")
        >>> # Load only trades for specific symbols
        >>> trades = load_iex_hist(feed="tops", data_type="trades", symbols=["AAPL"])
        >>> # Get raw files for custom parsing
        >>> raw_files = load_iex_hist(feed="deep", get_raw_files=True)
    """
    feed = feed.lower()
    if feed not in ["tops", "deep"]:
        raise ValueError("feed must be 'tops' or 'deep'")

    base_path = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "iex" / feed

    if not base_path.exists():
        raise DataNotFoundError(
            dataset_name=f"IEX HIST {feed.upper()} Data",
            path=base_path,
            download_script=f"data/equities/market/microstructure/iex_download.py --{'deep' if feed == 'deep' else 'smallest'}",
        )

    # 若请求原始 pcap 文件，则返回这些文件
    if get_raw_files:
        raw_files = sorted(base_path.glob("*.pcap.gz"))
        if not raw_files:
            raise DataNotFoundError(
                dataset_name=f"IEX HIST {feed.upper()} Raw Files",
                path=base_path,
                download_script="data/equities/market/microstructure/iex_download.py",
            )
        return raw_files

    # 查找解析后生成的 parquet 文件
    parsed_path = base_path / "parsed"
    if not parsed_path.exists() or not list(parsed_path.glob("**/*.parquet")):
        # 检查原始文件是否存在但尚未解析
        raw_files = list(base_path.glob("*.pcap.gz"))
        if raw_files:
            raise DataNotFoundError(
                dataset_name=f"IEX HIST {feed.upper()} Parsed Data",
                path=parsed_path,
                download_script="See notebook: 16_iex_lob_reconstruction.py (run to parse raw files)",
            )
        raise DataNotFoundError(
            dataset_name=f"IEX HIST {feed.upper()} Data",
            path=base_path,
            download_script="data/equities/market/microstructure/iex_download.py",
        )

    # 确定要加载哪些数据类型
    if data_type == "all":
        if feed == "deep":
            load_types = ["quotes", "trades", "price_levels"]
        else:
            load_types = ["quotes", "trades"]
    else:
        if data_type == "price_levels" and feed == "tops":
            raise ValueError("price_levels only available with DEEP feed")
        load_types = [data_type]

    # 加载数据
    dfs = []
    for dtype in load_types:
        type_path = parsed_path / dtype
        if not type_path.exists():
            continue

        # 查找 parquet 文件，可按日期筛选
        if dates:
            files = []
            for d in dates:
                files.extend(type_path.glob(f"{d}*.parquet"))
        else:
            files = sorted(type_path.glob("*.parquet"))

        if files:
            df = pl.read_parquet(files)
            if "data_type" not in df.columns:
                df = df.with_columns(pl.lit(dtype).alias("data_type"))
            dfs.append(df)

    if not dfs:
        raise DataNotFoundError(
            dataset_name=f"IEX HIST {feed.upper()} {data_type} Data",
            path=parsed_path,
            download_script="See notebook: 16_iex_lob_reconstruction.py",
        )

    data = pl.concat(dfs, how="diagonal_relaxed")

    # 若指定了证券代码，则按代码筛选
    if symbols and "symbol" in data.columns:
        data = data.filter(pl.col("symbol").is_in(symbols))

    return data.sort("timestamp")


# --- 基本面：SEC 申报文件（10-K、10-Q、8-K）+ XBRL ---


def load_sec_filings(
    form_type: str = "10-K",
    universe: str = "sp100",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从汇总后的 parquet 文件中加载 SEC 申报文件的正文。
    #
    # 各类申报表均按以下标准结构返回数据：
    #
    #     symbol, cik, form, filing_date, period_end, accession_no,
    #     company_name, year, text, text_length
    #
    # 参数：
    #     form_type: SEC 申报表类型 — ``"10-K"``、``"10-Q"`` 或 ``"8-K"``。
    #     universe: 股票范围 — ``"sp100"``（10-K/8-K 全文）或
    #         ``"sp500"``（10-Q 中的管理层讨论与分析）。
    #     symbols: 可选，按证券代码筛选。
    #     start_date: 可选，filing_date 的起始日期（``YYYY-MM-DD``）。
    #     end_date: 可选，filing_date 的截止日期（``YYYY-MM-DD``）。
    #
    # 请先下载数据：
    #     python data/equities/fundamentals/filings_download.py \
    #         --form {form_type} --universe {universe}
    """Load SEC filing text from the consolidated aggregate parquet.

    The same canonical schema is returned for every form type:

        symbol, cik, form, filing_date, period_end, accession_no,
        company_name, year, text, text_length

    Args:
        form_type: SEC form type — ``"10-K"``, ``"10-Q"``, or ``"8-K"``.
        universe: Symbol universe — ``"sp100"`` (full-text 10-K/8-K) or
            ``"sp500"`` (10-Q MD&A).
        symbols: Optional symbol filter.
        start_date: Optional filing_date start (``YYYY-MM-DD``).
        end_date: Optional filing_date end (``YYYY-MM-DD``).

    Download first:
        python data/equities/fundamentals/filings_download.py \\
            --form {form_type} --universe {universe}
    """
    form_slug = form_type.lower().replace("-", "")
    path = (
        ML4T_DATA_PATH
        / "equities"
        / "fundamentals"
        / form_slug
        / universe
        / "reference"
        / f"all_{form_slug}_filings.parquet"
    )

    if not path.exists():
        raise DataNotFoundError(
            dataset_name=f"SEC {form_type} Filings ({universe})",
            path=path,
            download_script=f"data/equities/fundamentals/filings_download.py --form {form_type} --universe {universe}",
            readme="data/equities/fundamentals/README.md",
        )

    data = pl.read_parquet(path)

    if symbols:
        data = data.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        data = data.filter(pl.col("filing_date") >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("filing_date") <= pl.lit(end_date).str.to_date())

    return data


def load_sp500_10q_mda(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # ``load_sec_filings("10-Q", "sp500")`` 的便捷封装。
    #
    # 管理层讨论与分析（MD&A）的正文存放在标准列 ``text`` 中；
    # 采用标准结构前引用 ``mda_text`` 的代码应改用 ``text``。
    #
    # 来源：SEC EDGAR（属公有领域，可再分发）。
    # 覆盖范围：2017-2021 年，~600 只标普 500 指数成分股，~9,000 份季度申报文件。
    """Convenience wrapper for ``load_sec_filings("10-Q", "sp500")``.

    The MD&A text lives in the canonical ``text`` column; pre-canonical
    consumers that referenced ``mda_text`` should rename to ``text``.

    Source: SEC EDGAR (public domain, redistributable).
    Coverage: 2017-2021, ~600 S&P 500 constituents, ~9,000 quarterly filings.
    """
    return load_sec_filings(
        form_type="10-Q",
        universe="sp500",
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
    )


def iter_sec_filings(
    form_type: str = "10-K",
    universe: str = "sp100",
    symbols: list[str] | None = None,
):
    # 中文说明
    # 为每份申报文件逐一生成一条 dict 记录，供调用方像遍历文件系统一样迭代。
    #
    # 此生成器取代了按股票代码组织 parquet 文件的旧目录结构。生成的每条
    # 记录都采用标准结构。此前遍历
    # ``{form}/{universe}/{TICKER}/{YEAR}.parquet`` 目录树的代码应改为
    # 遍历此生成器。
    #
    # 参数：
    #     form_type: SEC 申报表类型 — ``"10-K"``、``"10-Q"`` 或 ``"8-K"``。
    #     universe: 股票范围（``"sp100"`` 或 ``"sp500"``）。
    #     symbols: 可选，按证券代码筛选。
    #
    # 逐项生成：
    #     dict，其键为 symbol, cik, form, filing_date, period_end,
    #     accession_no, company_name, year, text, text_length
    """Yield per-filing dict records for filesystem-style iteration.

    Replaces the legacy per-ticker parquet directory layout. Each yielded
    record has the canonical schema — readers that previously walked the
    ``{form}/{universe}/{TICKER}/{YEAR}.parquet`` tree should iterate this
    generator instead.

    Args:
        form_type: SEC form type — ``"10-K"``, ``"10-Q"``, or ``"8-K"``.
        universe: Symbol universe (``"sp100"`` or ``"sp500"``).
        symbols: Optional symbol filter.

    Yields:
        dict with keys: symbol, cik, form, filing_date, period_end,
        accession_no, company_name, year, text, text_length
    """
    df = load_sec_filings(form_type=form_type, universe=universe, symbols=symbols)
    yield from df.iter_rows(named=True)


def load_sec_xbrl_fundamentals(
    concepts: list[str] | None = None,
    years: list[int] | None = None,
    symbols: list[str] | None = None,
    ciks: list[int] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载 SEC XBRL 基本面面板数据（CIK × 季度 × 会计概念）。
    #
    # 由 `data/equities/fundamentals/xbrl_download.py` 生成。数据取自
    # SEC XBRL Frames API（批量横截面快照），并关联
    # Submissions API 提供的申报日期，以确保各时点的数据
    # 符合当时的信息可得性。
    #
    # 参数：
    #     concepts: 可选，指定要保留为数据列的 us-gaap 会计概念名称列表
    #         （不区分大小写，例如 ["Assets", "Revenues"]）。
    #         默认返回已获取的全部概念。
    #     years: 可选，按指定的日历年份列表筛选
    #         `fiscal_quarter_end`。
    #     symbols: 可选，按股票代码筛选。
    #     ciks: 可选，按 CIK 筛选。
    #
    # 返回值：
    #     DataFrame，包含以下列：symbol, cik, entity_name,
    #     fiscal_quarter_end（Date）, announcement_date（Date）, accession，
    #     以及每个所请求概念对应的一列，列名均为小写。
    #
    # 注意：
    #     按历史时点回测时，请使用 `announcement_date`。使用
    #     `fiscal_quarter_end` 会引入前视偏差。
    #
    #     `announcement_date` 是该行中最晚申报的数据项的申报日期，
    #     因此到这一天，该行的所有数值都已公开。
    #     每家公司每季度占一行。Frames API 对每个报告期仅保留
    #     最近一次申报的数值，因此该面板无法显示
    #     财务重述前该报告期的申报值。
    """Load SEC XBRL fundamentals panel (CIK × quarter × concept).

    Produced by `data/equities/fundamentals/xbrl_download.py`. Sourced from
    the SEC XBRL Frames API (cross-sectional bulk snapshots) with
    filing dates joined from the Submissions API for point-in-time
    correctness.

    Args:
        concepts: Optional list of us-gaap concept names to keep as
            columns (case-insensitive, e.g. ["Assets", "Revenues"]).
            Default returns all fetched concepts.
        years: Optional list of calendar years to filter on
            `fiscal_quarter_end`.
        symbols: Optional ticker filter.
        ciks: Optional CIK filter.

    Returns:
        DataFrame with columns: symbol, cik, entity_name,
        fiscal_quarter_end (Date), announcement_date (Date), accession,
        and one lowercase column per requested concept.

    Note:
        Use `announcement_date` for point-in-time backtesting — not
        `fiscal_quarter_end`, which introduces lookahead bias.

        `announcement_date` is the filing date of the last fact in the
        row, so it is the date on which every value in that row was
        public. One row per company-quarter: the Frames API carries only
        the latest filed value for a period, so the panel cannot show
        what a period reported before a restatement.
    """
    path = ML4T_DATA_PATH / "equities" / "fundamentals" / "xbrl" / "fundamentals.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="SEC XBRL Fundamentals",
            path=path,
            download_script="data/equities/fundamentals/xbrl_download.py",
            readme="data/equities/fundamentals/README.md",
        )

    data = pl.read_parquet(path)

    if symbols:
        data = data.filter(pl.col("symbol").is_in(symbols))
    if ciks:
        data = data.filter(pl.col("cik").is_in(ciks))
    if years:
        data = data.filter(pl.col("fiscal_quarter_end").dt.year().is_in(years))

    if concepts:
        wanted = {c.lower() for c in concepts}
        leading = [
            c
            for c in (
                "symbol",
                "cik",
                "entity_name",
                "fiscal_quarter_end",
                "announcement_date",
                "accession",
            )
            if c in data.columns
        ]
        concept_cols = [c for c in data.columns if c not in leading and c in wanted]
        data = data.select(leading + concept_cols)

    return data


# --- 持仓：13F 机构持仓 ---


def load_institutional_holdings_13f(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载第 10 章 / 第 22-23 章笔记本使用的 13F 机构持仓数据。
    #
    # 由 `data/equities/positioning/13f_download.py` 生成。`put_call`
    # 字段保留了 SEC 的证券类型标记，便于使用者区分
    # 股票多头头寸记录与看跌、看涨期权头寸记录。
    """Load 13F institutional holdings for Chapter 10 / Chapter 22-23 notebooks.

    Produced by `data/equities/positioning/13f_download.py`. The `put_call`
    field preserves the SEC security-type marker so consumers can separate
    long-equity rows from put and call positions.
    """
    path = ML4T_DATA_PATH / "equities" / "positioning" / "13f" / "institutional_holdings.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="13F Institutional Holdings",
            path=path,
            download_script="data/equities/positioning/13f_download.py",
            readme="data/equities/positioning/README.md",
        )

    data = pl.read_parquet(path)
    date_columns = [
        pl.col(column).str.to_date(strict=False)
        for column in ("report_date", "filing_date")
        if column in data.columns and data[column].dtype == pl.String
    ]
    if date_columns:
        data = data.with_columns(date_columns)

    if start_date and "filing_date" in data.columns:
        data = data.filter(pl.col("filing_date") >= pl.lit(start_date).str.to_date())
    if end_date and "filing_date" in data.columns:
        data = data.filter(pl.col("filing_date") <= pl.lit(end_date).str.to_date())

    return data


def load_13f_stock_features() -> pl.DataFrame:
    # 中文说明
    # 加载从 13F 持仓数据中提取的个股特征。
    """Load stock-level features derived from 13F holdings."""
    path = ML4T_DATA_PATH / "equities" / "positioning" / "13f" / "stock_features.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="13F Stock Features",
            path=path,
            download_script="data/equities/positioning/13f_download.py",
            readme="data/equities/positioning/README.md",
        )

    return pl.read_parquet(path)


def load_13f_edges() -> pl.DataFrame:
    # 中文说明
    # 加载用于构建图的边列表，每条边由机构指向股票。
    """Load the institution-to-stock edge list for graph construction."""
    path = ML4T_DATA_PATH / "equities" / "positioning" / "13f" / "institution_stock_edges.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="13F Institution-Stock Edges",
            path=path,
            download_script="data/equities/positioning/13f_download.py",
            readme="data/equities/positioning/README.md",
        )

    return pl.read_parquet(path)


def load_13f_bulk_holdings(quarter: str) -> pl.DataFrame:
    # 中文说明
    # 加载 SEC 批量发布的一个季度的 13F 持仓数据（覆盖全部申报机构，~3M 行）。
    #
    # 由 `data/equities/positioning/13f_download.py --mode bulk` 生成。
    # 采用与 `load_institutional_holdings_13f` 相同的标准结构（cik,
    # accession_no, issuer, cusip, value_thousands, shares, put_call,
    # report_date, filing_date, company_name），但覆盖该申报窗口内全部 ~5-7K 家申报机构，
    # 不限于精选机构名单。
    #
    # 参数：
    #     quarter: SEC 申报窗口标签，例如 '2024Q3'。SEC 按
    #         申报日期划分窗口：Q1=三月至五月，Q2=六月至八月，Q3=九月至十一月，Q4=十二月至次年二月。
    """Load one quarter of SEC bulk 13F holdings (full universe, ~3M rows).

    Produced by `data/equities/positioning/13f_download.py --mode bulk`.
    Same canonical schema as `load_institutional_holdings_13f` (cik,
    accession_no, issuer, cusip, value_thousands, shares, put_call,
    report_date, filing_date, company_name) but covers all ~5-7K filers
    in the window instead of the curated institution list.

    Args:
        quarter: SEC filing-window label, e.g. '2024Q3'. SEC labels by
            filing date: Q1=Mar-May, Q2=Jun-Aug, Q3=Sep-Nov, Q4=Dec-Feb.
    """
    path = (
        ML4T_DATA_PATH
        / "equities"
        / "positioning"
        / "13f"
        / "bulk"
        / quarter
        / "institutional_holdings.parquet"
    )
    if not path.exists():
        raise DataNotFoundError(
            dataset_name=f"13F Bulk Holdings ({quarter})",
            path=path,
            download_script=f"data/equities/positioning/13f_download.py --mode bulk --quarters {quarter}",
            readme="data/equities/positioning/README.md",
        )
    return pl.read_parquet(path)
