# 中文说明
# ETF 池数据加载器。
"""ETF universe loader."""

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def list_etfs() -> list[str]:
    # 中文说明
    # 列出本地数据存储中可用的 ETF 代码。
    #
    # 返回值:
    #     已排序的 ETF 代码列表（例如 ``["ACWI", "AGG", ..., "XLK"]``）。
    #
    # 异常:
    #     DataNotFoundError: 找不到 ``etfs/etf_universe.parquet`` 时抛出。
    #
    # 示例:
    #     >>> list_etfs()[:3]
    #     ['ACWI', 'ACWX', 'AGG']
    """List ETF symbols available in the local data store.

    Returns:
        Sorted list of ETF tickers (e.g., ``["ACWI", "AGG", ..., "XLK"]``).

    Raises:
        DataNotFoundError: If ``etfs/etf_universe.parquet`` is missing.

    Example:
        >>> list_etfs()[:3]
        ['ACWI', 'ACWX', 'AGG']
    """
    path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="ETF Universe",
            path=path,
            download_script="data/etfs/market/download.py",
            readme="data/etfs/README.md",
        )
    return pl.scan_parquet(path).select("symbol").unique().collect().to_series().sort().to_list()


def load_etfs(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载动量策略案例研究所用的 ETF 池数据。
    #
    # 参数:
    #     symbols: 可选，要保留的 ETF 代码列表（例如 ["SPY", "QQQ"]）
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）
    #     max_symbols: 仅保留随机选取的 N 个代码（0 = 全部）。相同的随机种子会得到相同的结果。
    #
    # 返回值:
    #     包含以下列的 DataFrame：timestamp, symbol, open, high, low, close, volume
    """Load ETF universe for momentum case study.

    Args:
        symbols: Optional list of symbols to filter (e.g., ["SPY", "QQQ"])
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)
        max_symbols: Limit to N random symbols (0 = all). Seed-deterministic.

    Returns:
        DataFrame with columns: timestamp, symbol, open, high, low, close, volume
    """
    path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="ETF Universe",
            path=path,
            download_script="data/etfs/market/download.py",
            readme="data/etfs/README.md",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]

    # 惰性应用筛选条件（Parquet 谓词下推 / 行组剪枝）
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if ts_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col("timestamp") >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if ts_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col("timestamp") <= lit)

    # 将日频数据的时间戳统一为 Date 类型（在筛选后转换，以便在原始类型上下推筛选条件）
    if ts_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    return apply_max_symbols(lf.collect(), max_symbols)


def load_etfs_unadjusted(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载实际收盘价和成交份额，两者均未经份额拆分和收益分配调整。
    #
    # :func:`load_etfs` 返回复权后的面板数据，正适合计算收益率：
    # 复权通过除法消除收益分配的影响，而把分子和分母除以同一个因子，
    # 比值不变。以美元计的金额没有这样的抵消效应。对于较早的交易日，
    # 复权收盘价远低于基金当时的实际成交价。例如，SPY 在 2006-01-03 的复权收盘价为 $87.23，
    # 实际收盘价为 $126.70。因此，如果用复权数据按成交额筛选，或据此计算按份额收取的佣金，
    # 累积复权因子就会使结果出现偏差，而且回溯得越远，
    # 偏差就越大。
    #
    # 凡是以美元或基金份额为单位的计算，都使用本序列；
    # 凡是以收益率为单位的计算，都使用 :func:`load_etfs`。
    #
    # 参数:
    #     symbols: 可选，要保留的 ETF 代码列表（例如 ["SPY", "QQQ"]）
    #     start_date: 可选，起始日期（YYYY-MM-DD 格式）
    #     end_date: 可选，结束日期（YYYY-MM-DD 格式）
    #
    # 返回值:
    #     包含以下列的 DataFrame：timestamp, symbol, close, volume
    #
    # 异常:
    #     DataNotFoundError: 找不到 ``etfs/etf_universe_unadjusted.parquet`` 时抛出。
    """Load the traded close and share count, unadjusted for splits and distributions.

    :func:`load_etfs` returns an adjusted panel, which is what a return needs: the
    adjustment divides out distributions, and dividing both ends of a ratio by the same
    factor leaves the ratio alone. A dollar amount has no such cancellation. An adjusted
    close on an early session sits well below what the fund traded at - $87.23 against
    $126.70 for SPY on 2006-01-03 - so a turnover screen or a per-share commission read
    off it is wrong by the cumulative adjustment, and wrong by more the further back it
    looks.

    Use this series for anything denominated in dollars or in shares, and
    :func:`load_etfs` for anything denominated in returns.

    Args:
        symbols: Optional list of symbols to filter (e.g., ["SPY", "QQQ"])
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)

    Returns:
        DataFrame with columns: timestamp, symbol, close, volume

    Raises:
        DataNotFoundError: If ``etfs/etf_universe_unadjusted.parquet`` is missing.
    """
    path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe_unadjusted.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="ETF Universe (unadjusted)",
            path=path,
            download_script="data/etfs/market/download.py",
            readme="data/etfs/README.md",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]

    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if ts_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col("timestamp") >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if ts_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col("timestamp") <= lit)

    if ts_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    return lf.collect().sort(["symbol", "timestamp"])
