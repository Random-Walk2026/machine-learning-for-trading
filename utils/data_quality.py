# 中文说明
# 用于数据加载的数据质量检查与筛选工具。
#
# 本模块集中提供以下功能：
# - 汇总数据覆盖情况（行数、证券代码、日期范围）
# - 检查 OHLC 不变量
# - 分析空值率
# - 检测时间序列中的缺口
# - 为测试模式选取证券代码子集
#
# 用法：
#     >>> from utils.data_quality import describe_coverage, check_ohlc_invariants
#     >>> coverage = describe_coverage(df, time_col="timestamp", asset_col="symbol")
#     >>> invariants = check_ohlc_invariants(df)
"""Data quality and filtering utilities for data loading.

This module provides centralized functions for:
- Coverage summaries (rows, symbols, date range)
- OHLC invariant checks
- Null rate analysis
- Gap detection in time series
- Symbol subsetting for test-mode execution

Usage:
    >>> from utils.data_quality import describe_coverage, check_ohlc_invariants
    >>> coverage = describe_coverage(df, time_col="timestamp", asset_col="symbol")
    >>> invariants = check_ohlc_invariants(df)
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Sequence


def top_entities(
    data: pl.DataFrame | pl.LazyFrame,
    max_entities: int,
    entity_col: str = "symbol",
) -> list:
    # 中文说明
    # 取行数最多的 ``max_entities`` 个实体，行数相同时按名称排序。
    #
    # **这是缩减面板数据实体维度的唯一规则**。测试及测试夹具相关流程中，
    # 凡是缩减实体数量，无论从加载器还是从建模辅助函数发起，
    # 都必须使用这条规则。两个调用方将同一面板缩减到相同规模时，必须得到
    # 相同的标的集合，否则两者衡量的就不是同一项研究。若只有一方选中某个标的，
    # 该标的在另一方的特征值就为空，程序虽能正常运行，
    # 结果却是错的。
    #
    # 在统一规则之前，对 nasdaq100_microstructure 的 CI 测试夹具做了实测：
    # ``02_labels`` 和 ``03_financial_features`` 通过加载器
    # 用固定种子随机抽样，选出了 {AAPL, AMD, CMCSA, CSCO, SIRI}，而
    # ``04_model_based_features`` 选取了观测次数最多的五个标的，
    # 即 {AAPL, AMD, AMZN, FB, TSLA}。因此，标签和金融特征覆盖的五个标的中，
    # 有三个完全没有时序特征。
    #
    # 这些面板上经常出现行数相同的情况，测试夹具的十二个标的中，
    # 有五个恰好都有 136,140 根 K 线。若按数据框中的顺序打破平局，不同次运行
    # 或不同调用方得到的结果都不稳定，因此使用实体名称作为次排序键。
    #
    # 生产运行时传入 0，不会执行到这里。
    """The ``max_entities`` entities with the most rows, ties broken by name.

    **This is the one rule for reducing a panel's entity axis**, and every reduction
    in the test and fixture path has to reach it, whether from a loader or from a
    modelling helper. Two callers reducing the same panel to the same size have to
    get the same universe or they are not measuring the same study: a symbol only
    one side chose carries null features on the other, which runs clean and answers
    wrongly.

    Measured on nasdaq100_microstructure's CI fixture before the rules were unified:
    ``02_labels`` and ``03_financial_features`` reduced through the loader to
    {AAPL, AMD, CMCSA, CSCO, SIRI} - a seeded random sample - while
    ``04_model_based_features`` took the five most-observed symbols,
    {AAPL, AMD, AMZN, FB, TSLA}. Three of the five symbols the labels and financial
    features covered therefore had no temporal features at all.

    Row counts tie readily on these panels - five of the twelve fixture symbols sit
    at exactly 136,140 bars - and a tie broken by frame order is not stable across
    runs or across callers, so the entity name is the secondary key.

    Production runs pass 0 and never reach this.
    """
    counts = (
        data.lazy()
        .group_by(entity_col)
        .len()
        .sort(["len", entity_col], descending=[True, False])
        .head(max_entities)
        .collect()
    )
    return counts[entity_col].to_list()


def apply_max_symbols(
    data: pl.DataFrame | pl.LazyFrame,
    max_symbols: int,
    symbol_col: str = "symbol",
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 仅保留观测次数最多的 ``max_symbols`` 个标的的数据，用于快速测试。
    #
    # 这是加载器调用 :func:`top_entities` 的入口；``utils.modeling``
    # 在建模端使用同一规则。此前的做法是对排好序的证券代码列表使用固定种子
    # 随机抽样，选出的标的与所有按观测次数筛选的下游程序都不一致，
    # 而且每当原始证券代码集合发生变化，抽样结果也会改变。
    #
    # 若 max_symbols <= 0，则原样返回数据。
    """Limit data to the ``max_symbols`` most-observed symbols, for fast-path testing.

    The loader-side entry point to :func:`top_entities`; ``utils.modeling`` reaches
    the same rule from the modelling side. It used to be a seeded random sample of
    the sorted symbol list, which disagreed with every consumer that reduced by
    observation count and moved whenever the underlying symbol set changed.

    Returns data unchanged if max_symbols <= 0.
    """
    if max_symbols <= 0:
        return data

    selected = top_entities(data, max_symbols, symbol_col)
    # implode：直接向 is_in 传入相同 dtype 的 Series 存在歧义，polars 已弃用这种写法。
    # 此处要判断的是值是否属于该集合。
    return data.filter(pl.col(symbol_col).is_in(pl.Series(symbol_col, selected).implode()))


def describe_coverage(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
) -> dict:
    # 中文说明
    # 返回数据集覆盖情况摘要。
    #
    # 参数：
    #     df: 含时间列和资产列的 DataFrame
    #     time_col: 时间戳或日期列的名称
    #     asset_col: 资产标识符列的名称
    #
    # 返回值：
    #     包含 rows、assets、time_min、time_max 和 unique_times 的字典
    """Return coverage summary for a dataset.

    Args:
        df: DataFrame with time and asset columns
        time_col: Name of the timestamp/date column
        asset_col: Name of the asset identifier column

    Returns:
        Dictionary with rows, assets, time_min, time_max, unique_times
    """
    return {
        "rows": df.height,
        "assets": df[asset_col].n_unique() if asset_col in df.columns else 0,
        "time_min": df[time_col].min(),
        "time_max": df[time_col].max(),
        "unique_times": df[time_col].n_unique(),
    }


def print_coverage(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
    dataset_name: str = "Dataset",
) -> None:
    # 中文说明
    # 按指定格式打印数据覆盖情况摘要。
    """Print formatted coverage summary."""
    cov = describe_coverage(df, time_col, asset_col)
    print(f"=== {dataset_name} Coverage ===")
    print(f"  Rows: {cov['rows']:,}")
    # 显示文字：资产数：`{cov['assets']:,}`
    print(f"  Assets: {cov['assets']:,}")
    # 显示文字：时间范围：`{cov['time_min']}` 至 `{cov['time_max']}`
    print(f"  Time range: {cov['time_min']} to {cov['time_max']}")
    # 显示文字：不同时间点数：`{cov['unique_times']:,}`
    print(f"  Unique times: {cov['unique_times']:,}")


# 复权价格面板将同一个累计复权因子分别乘到各个 OHLC 字段上，
# 四个乘积的舍入结果并不完全一致。因此，一根 K 线的最高价即使恰好等于收盘价，
# 存储的两个 float64 值也可能在末位相差一两个比特。严格检查 `high >= close` 会将其
# 误报为违反不变量。在 02_financial_data_universe/03_etfs_eda 的 ETF 面板上实测，
# 470,662 行中有 760 行出现这种情况，最大偏差为收盘价的 2.01e-16，
# 而 float64 的机器精度为 2.22e-16。
#
# 采用相对容差，是因为同一面板的收盘价从 5.60 到 862.50 不等。
# 若采用固定的绝对容差，一端会宽松两个数量级，
# 另一端又会过严。两个分别舍入的乘积可能相差 ~1 ulp，四倍机器精度足以覆盖
# 这一差异且留有余量，同时仍比真实数据缺陷造成的最小偏差低 ~11 个数量级。
# 例如，价格为 $100 的 K 线若偏差一美分，相对偏差就是 1e-4。
OHLC_RELATIVE_TOLERANCE = 4 * 2.220446049250313e-16


def check_ohlc_invariants(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    rtol: float = OHLC_RELATIVE_TOLERANCE,
) -> pl.DataFrame:
    # 中文说明
    # 检查 OHLC 数据质量不变量。
    #
    # 验证以下条件：
    # - high >= low
    # - high >= open
    # - high >= close
    # - low <= open
    # - low <= close
    # - volume >= 0（若存在成交量列）
    #
    # 价格大小关系的比较允许误差。每次比较的容差都与所比较数值的大小成正比，
    # 因为在复权价格面板中，即使一根 K 线的最高价恰好等于收盘价，
    # 存储的两个 float64 值也会略有差异。累计复权因子分别作用于各个字段，
    # 所得乘积的舍入结果并不完全一致。严格比较会将这些 K 线误报为
    # 违反不变量，而数据本身并未违反该条件。
    # ``volume >= 0`` 仍采用精确比较，因为零值无须
    # 预留舍入误差范围。
    #
    # 每项检查只考虑所有相关列均非空的行，以免涉及空值的比较
    # 扭曲通过率。这一点对 TAQ 数据尤其重要，
    # 因为没有成交的 K 线所对应的成交数据列可能为空。
    #
    # 参数：
    #     df: 含 OHLC 列的 DataFrame
    #     open_col, high_col, low_col, close_col: OHLC 各列的名称
    #     volume_col: 成交量列的名称（可选）
    #     rtol: 比较大小关系时使用的相对容差。默认值
    #         ``OHLC_RELATIVE_TOLERANCE`` 仅容许 float64 复权运算产生的浮点噪声，
    #         真实数据缺陷产生的偏差均超出此范围。传入 0.0 可进行精确比较。
    #
    # 返回值：
    #     包含检查项名称列和 valid_pct 列的 DataFrame
    """Check OHLC data quality invariants.

    Validates:
    - high >= low
    - high >= open
    - high >= close
    - low <= open
    - low <= close
    - volume >= 0 (if volume column exists)

    The ordering comparisons are inexact. Each is evaluated against a tolerance
    proportional to the magnitudes being compared, because an adjusted price panel
    stores a bar whose high IS its close as two float64 values a bit apart - the
    cumulative adjustment ratio is applied to each field separately and the products
    do not round identically. A strict comparison reports those bars as violations of
    an invariant the data does not break. ``volume >= 0`` stays exact: zero has no
    rounding neighbourhood to allow for.

    For each check, only rows where all relevant columns are non-null are
    considered. This prevents null comparisons from distorting percentages
    (important for TAQ data where trade columns may be null for no-trade bars).

    Args:
        df: DataFrame with OHLC columns
        open_col, high_col, low_col, close_col: Column names for OHLC
        volume_col: Column name for volume (optional)
        rtol: Relative tolerance for the ordering comparisons. The default,
            ``OHLC_RELATIVE_TOLERANCE``, admits float64 adjustment noise and nothing
            a real data defect would produce. Pass 0.0 for exact comparisons.

    Returns:
        DataFrame with check names and valid_pct columns
    """
    results = []
    total_rows = df.height
    cols = set(df.columns)

    def _at_least(greater: str, lesser: str) -> pl.Expr:
        # 中文说明
        # 检查 ``greater >= lesser``，容差按两个值中较大的绝对值乘以 ``rtol`` 计算。
        """``greater >= lesser`` allowing ``rtol`` scaled to the pair's magnitude."""
        slack = rtol * pl.max_horizontal(pl.col(greater).abs(), pl.col(lesser).abs())
        return pl.col(greater) >= pl.col(lesser) - slack

    def _check_invariant(name: str, condition: pl.Expr, required_cols: list[str]) -> None:
        # 中文说明
        # 对所有必需列均非空的行检查不变量。
        """Check an invariant on rows where all required columns are non-null."""
        # 仅保留所有必需列均非空的行
        not_null_filter = pl.all_horizontal([pl.col(c).is_not_null() for c in required_cols])
        applicable = df.filter(not_null_filter)
        n_applicable = applicable.height

        if n_applicable == 0:
            return  # 若无适用行则跳过

        valid_pct = applicable.select(condition.mean()).item() * 100
        results.append(
            {
                "check": name,
                "valid_pct": valid_pct,
                "applicable_rows": n_applicable,
                "total_rows": total_rows,
            }
        )

    # 定义各项检查及其所需的列
    if {high_col, low_col}.issubset(cols):
        _check_invariant(
            "high_gte_low",
            _at_least(high_col, low_col),
            [high_col, low_col],
        )

    if {high_col, open_col}.issubset(cols):
        _check_invariant(
            "high_gte_open",
            _at_least(high_col, open_col),
            [high_col, open_col],
        )

    if {high_col, close_col}.issubset(cols):
        _check_invariant(
            "high_gte_close",
            _at_least(high_col, close_col),
            [high_col, close_col],
        )

    if {low_col, open_col}.issubset(cols):
        _check_invariant(
            "low_lte_open",
            _at_least(open_col, low_col),
            [low_col, open_col],
        )

    if {low_col, close_col}.issubset(cols):
        _check_invariant(
            "low_lte_close",
            _at_least(close_col, low_col),
            [low_col, close_col],
        )

    if volume_col in cols:
        _check_invariant(
            "volume_non_negative",
            pl.col(volume_col) >= 0,
            [volume_col],
        )

    if not results:
        return pl.DataFrame({"check": [], "valid_pct": [], "applicable_rows": [], "total_rows": []})

    return pl.DataFrame(results)


def print_ohlc_invariants(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    show_coverage: bool = False,
) -> None:
    # 中文说明
    # 打印 OHLC 不变量的检查结果。
    #
    # 参数：
    #     show_coverage: 若为 True，则显示每项检查适用的行数
    """Print OHLC invariant check results.

    Args:
        show_coverage: If True, show how many rows each check applies to
    """
    result = check_ohlc_invariants(df, open_col, high_col, low_col, close_col, volume_col)
    # 显示文字：=== OHLC 不变量 ===
    print("=== OHLC Invariants ===")
    for row in result.iter_rows(named=True):
        status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
        coverage = ""
        if show_coverage and row["applicable_rows"] < row["total_rows"]:
            coverage = f" ({row['applicable_rows']:,}/{row['total_rows']:,} rows)"
        print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%{coverage}")


def null_rate(
    df: pl.DataFrame,
    cols: Sequence[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 计算指定列各自的空值率。
    #
    # 参数：
    #     df: 待分析的 DataFrame
    #     cols: 待检查的列（默认为所有列）
    #
    # 返回值：
    #     包含列名和 null_pct 的 DataFrame
    """Calculate null rates for specified columns.

    Args:
        df: DataFrame to analyze
        cols: Columns to check (default: all columns)

    Returns:
        DataFrame with column names and null_pct
    """
    if cols is None:
        cols = df.columns
    else:
        cols = [c for c in cols if c in df.columns]

    if not cols:
        return pl.DataFrame({"column": [], "null_pct": []})

    rates = df.select([pl.col(c).is_null().mean().alias(c) for c in cols])

    return pl.DataFrame(
        {
            "column": list(rates.columns),
            "null_pct": [rates[col].item() * 100 for col in rates.columns],
        }
    )


def print_null_rates(
    df: pl.DataFrame,
    cols: Sequence[str] | None = None,
    threshold: float = 0.0,
) -> None:
    # 中文说明
    # 打印空值率超过阈值的各列的空值率。
    #
    # 参数：
    #     df: 待分析的 DataFrame
    #     cols: 待检查的列（默认为所有列）
    #     threshold: 仅打印满足 null_pct > threshold 的列
    """Print null rates for columns exceeding threshold.

    Args:
        df: DataFrame to analyze
        cols: Columns to check (default: all columns)
        threshold: Only print columns with null_pct > threshold
    """
    result = null_rate(df, cols)
    result = result.filter(pl.col("null_pct") > threshold)
    # 显示文字：=== 空值率 ===
    print("=== Null Rates ===")
    if result.height == 0:
        # 显示文字：未检测到空值
        print("  No nulls detected")
    else:
        for row in result.iter_rows(named=True):
            print(f"  {row['column']}: {row['null_pct']:.2f}%")


def gap_summary(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    group_col: str | None = "symbol",
    expected_delta: timedelta | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 识别时间序列数据中的缺口。
    #
    # 参数：
    #     df: 含时间序列数据的 DataFrame
    #     time_col: 时间戳列的名称
    #     group_col: 用于分组的列（如 symbol）。传入 None 表示不分组。
    #     expected_delta: 相邻行之间的预期时间间隔（如 timedelta(hours=1)）
    #
    # 返回值：
    #     包含缺口统计的 DataFrame，分组时按组统计，否则统计整体情况
    """Identify gaps in time series data.

    Args:
        df: DataFrame with time series data
        time_col: Name of timestamp column
        group_col: Column to group by (e.g., symbol). None for ungrouped.
        expected_delta: Expected time between rows (e.g., timedelta(hours=1))

    Returns:
        DataFrame with gap statistics per group (if grouped) or overall
    """
    df_sorted = df.sort([group_col, time_col] if group_col else [time_col])

    # 计算时间差
    if group_col:
        df_gaps = df_sorted.with_columns(pl.col(time_col).diff().over(group_col).alias("time_diff"))
    else:
        df_gaps = df_sorted.with_columns(pl.col(time_col).diff().alias("time_diff"))

    # 若指定了 expected_delta，则仅保留超过该时长的缺口
    if expected_delta is not None:
        df_gaps = df_gaps.filter(
            (pl.col("time_diff") > expected_delta) | pl.col("time_diff").is_null()
        )

    # 聚合
    if group_col:
        return (
            df_gaps.filter(pl.col("time_diff").is_not_null())
            .group_by(group_col)
            .agg(
                pl.len().alias("gap_count"),
                pl.col("time_diff").max().alias("max_gap"),
            )
            .sort(group_col)
        )
    else:
        gaps = df_gaps.filter(pl.col("time_diff").is_not_null())
        if gaps.height == 0:
            return pl.DataFrame({"gap_count": [0], "max_gap": [None]})
        return pl.DataFrame(
            {
                "gap_count": [gaps.height],
                "max_gap": [gaps["time_diff"].max()],
            }
        )


def per_asset_stats(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
    price_col: str = "close",
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    # 中文说明
    # 计算每项资产的汇总统计量。
    #
    # 参数：
    #     df: 含时间序列数据的 DataFrame
    #     time_col: 时间戳列名
    #     asset_col: 资产标识符列名
    #     price_col: 用于计算均价的价格列
    #     volume_col: 成交量列（可选）
    #
    # 返回值：
    #     包含每项资产的 rows、start、end 和 avg_price 的 DataFrame
    """Calculate per-asset summary statistics.

    Args:
        df: DataFrame with time series data
        time_col: Timestamp column name
        asset_col: Asset identifier column name
        price_col: Price column for mean calculation
        volume_col: Volume column (optional)

    Returns:
        DataFrame with rows, start, end, avg_price per asset
    """
    aggs = [
        pl.len().alias("rows"),
        pl.col(time_col).min().alias("start"),
        pl.col(time_col).max().alias("end"),
        pl.col(price_col).mean().alias("avg_price"),
    ]

    if volume_col and volume_col in df.columns:
        aggs.append(pl.col(volume_col).mean().alias("avg_volume"))

    return df.group_by(asset_col).agg(aggs).sort(asset_col)


# ---------------------------------------------------------------------------
# 建模流程的质量把关
# ---------------------------------------------------------------------------


def validate_prices(
    df: pl.DataFrame,
    price_cols: Sequence[str] = ("open", "high", "low", "close"),
    asset_col: str = "symbol",
    time_col: str = "timestamp",
) -> list[str]:
    # 中文说明
    # 检查价格列中是否存在负值、无穷值和 NaN。
    #
    # 返回由警告或错误消息字符串组成的列表。空列表表示未发现问题。
    """Check price columns for negative values, infinities, and NaN.

    Returns a list of warning/error strings. Empty list = all clean.
    """
    issues: list[str] = []
    cols_present = [c for c in price_cols if c in df.columns]

    for col in cols_present:
        n_neg = df.filter(pl.col(col) < 0).height
        n_inf = df.filter(pl.col(col).is_infinite()).height
        n_nan = df.filter(pl.col(col).is_nan()).height

        if n_neg > 0:
            # 显示哪些资产出现了负价格
            neg_assets = df.filter(pl.col(col) < 0).select(asset_col).unique().to_series().to_list()
            issues.append(
                f"CRITICAL: {col} has {n_neg} negative values "
                f"(assets: {neg_assets[:5]}{'...' if len(neg_assets) > 5 else ''})"
            )
        if n_inf > 0:
            issues.append(f"CRITICAL: {col} has {n_inf} infinite values")
        if n_nan > 0:
            issues.append(f"WARNING: {col} has {n_nan} NaN values")

    return issues


def validate_labels(
    df: pl.DataFrame,
    label_col: str,
    max_abs_return: float = 0.5,
) -> list[str]:
    # 中文说明
    # 检查未来收益率标签是否存在数据质量问题。
    #
    # 参数：
    #     df: 含标签列的 DataFrame
    #     label_col: 未来收益率列的名称
    #     max_abs_return: 收益率绝对值的合理上限（如 0.5 = 50%）
    #
    # 返回由警告或错误消息字符串组成的列表。
    """Check forward return labels for data quality issues.

    Args:
        df: DataFrame containing the label column
        label_col: Name of the forward return column
        max_abs_return: Maximum plausible absolute return (e.g., 0.5 = 50%)

    Returns list of warning/error strings.
    """
    issues: list[str] = []
    vals = df[label_col].drop_nulls()

    n_inf = vals.filter(vals.is_infinite()).len()
    n_nan = vals.filter(vals.is_nan()).len()
    n_extreme = vals.filter(vals.abs() > max_abs_return).len()
    n_total = vals.len()

    if n_inf > 0:
        issues.append(f"CRITICAL: {label_col} has {n_inf} infinite values")
    if n_nan > 0:
        issues.append(f"CRITICAL: {label_col} has {n_nan} NaN values")
    if n_extreme > 0:
        pct = n_extreme / n_total * 100
        issues.append(
            f"WARNING: {label_col} has {n_extreme} values with |ret| > {max_abs_return:.0%} "
            f"({pct:.2f}% of {n_total:,} rows)"
        )

    return issues


def validate_features(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    max_abs_value: float = 1e6,
    allow_missing: bool = False,
) -> list[str]:
    # 中文说明
    # 检查特征列中是否存在无穷值、缺失值和极端值。
    #
    # 这里将 NaN 视为缺失值，不当作数值处理。Polars 将 ``NaN > x`` 判定为
    # True。每个滚动窗口都会在序列开头留下预热期，若不这样处理，就会误报
    # 相应特征中存在超过 ``max_abs_value`` 的值。例如，30 个产品各有 252 个交易日的
    # 预热期，结果检查竟为一个上限远低于十的香农熵特征报告了 7,560 个极端值。
    # 反过来也要考虑整列缺失的情形：全部为 NaN 的列没有任何有效值，
    # 而此前的检查既未将其报告为缺失，
    # 也未将其报告为极端。
    #
    # 若 ``feature_cols`` 指定的某列不在 ``df`` 中，则抛出异常。
    # 找不到检查对象，就不能算通过检查，更不能报告成功。曾经用一个数据框的列名
    # 检查另一个数据框，结果跳过了指定的全部 22 列，
    # 却报告面板数据没有问题。
    # 出于同样的原因，``feature_cols`` 为空时检查也会失败。如果调用方
    # 持有的确实是列名超集，即列名列表涵盖多份数据产物，而每次只检查
    # 其中一份，则传入 ``allow_missing=True``，此时缺少的列名
    # 会以警告形式报告。
    #
    # 参数：
    #     df: 含特征列的 DataFrame
    #     feature_cols: 待验证的特征列名列表
    #     max_abs_value: 用于标记极端值的阈值
    #     allow_missing: 对 ``df`` 中不存在的列发出警告，而不抛出异常。
    #         默认情况下，缺少这些列会导致检查失败。
    #
    # 返回由警告或错误消息字符串组成的列表。
    #
    # 异常：
    #     ValueError: 若 ``feature_cols`` 为空，或其指定的某列不在 ``df`` 中
    #         且 ``allow_missing`` 为 False，则抛出此异常。
    """Check feature columns for infinities, absent values, and extreme values.

    A NaN counts as absent here, not as a number. Polars evaluates ``NaN > x`` as
    True, so a feature carrying the warm-up head every rolling window leaves would
    otherwise be reported as holding values above ``max_abs_value``: a 252-session
    warm-up over 30 products reported 7,560 extreme values for a Shannon entropy
    bounded well below ten. Reading it the other way round also matters - a column
    that is entirely NaN carries no value at all, and was previously reported as
    neither absent nor extreme.

    A column named in ``feature_cols`` that ``df`` does not carry raises. A check
    that cannot find what it is checking has not passed, and reporting success is
    the one thing it must not do: called with one frame's column names against a
    different frame, this skipped all 22 columns it was given and reported the
    panel clean. An empty ``feature_cols`` fails for the same reason. Where a
    caller genuinely holds a superset - a column list spanning several artifacts,
    checked one artifact at a time - pass ``allow_missing=True`` and the absent
    names are reported as a warning instead.

    Args:
        df: DataFrame containing feature columns
        feature_cols: List of feature column names to validate
        max_abs_value: Threshold for flagging extreme values
        allow_missing: Report columns absent from ``df`` as a warning rather than
            raising. The default refuses them.

    Returns list of warning/error strings.

    Raises:
        ValueError: If ``feature_cols`` is empty, or names a column ``df`` does
            not carry and ``allow_missing`` is False.
    """
    issues: list[str] = []

    if not feature_cols:
        raise ValueError(
            "validate_features was given no columns to check. A gate over nothing "
            "reports success without reading a value; pass the columns the frame "
            "carries, or do not call the gate."
        )

    missing = [col for col in feature_cols if col not in df.columns]
    if missing and not allow_missing:
        raise ValueError(
            f"validate_features cannot find {len(missing)} of the {len(feature_cols)} "
            f"columns it was asked to check: {missing[:10]}"
            f"{'...' if len(missing) > 10 else ''}. The frame carries "
            f"{len(df.columns)} columns. Pass the frame these names come from, or "
            f"allow_missing=True if the list deliberately spans several frames."
        )
    if missing:
        issues.append(
            f"WARNING: {len(missing)} of {len(feature_cols)} columns are not in the frame "
            f"and were not checked: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    inf_cols = []
    absent_cols = []
    extreme_cols = []

    for col in feature_cols:
        if col not in df.columns:
            continue

        present = df[col].drop_nulls()
        is_float = present.dtype.is_float()
        if is_float:
            present = present.filter(present.is_not_nan())

        if present.len() == 0:
            absent_cols.append(col)
            continue

        if is_float:
            n_inf = present.filter(present.is_infinite()).len()
            if n_inf > 0:
                inf_cols.append((col, n_inf))
            # 这三种情况分别报告，因此无穷值不会
            # 被重复计入绝对值过大的有限值。
            present = present.filter(present.is_finite())

        n_extreme = present.filter(present.abs() > max_abs_value).len()
        if n_extreme > 0:
            extreme_cols.append((col, n_extreme))

    if inf_cols:
        details = ", ".join(f"{c}({n})" for c, n in inf_cols[:10])
        issues.append(f"CRITICAL: {len(inf_cols)} features have infinite values: {details}")

    if absent_cols:
        issues.append(
            f"WARNING: {len(absent_cols)} features carry no value, null or NaN throughout: "
            f"{absent_cols[:10]}{'...' if len(absent_cols) > 10 else ''}"
        )

    if extreme_cols:
        details = ", ".join(f"{c}({n})" for c, n in extreme_cols[:10])
        issues.append(
            f"WARNING: {len(extreme_cols)} features have values |x| > {max_abs_value:.0e}: {details}"
        )

    return issues


def validate_modeling_inputs(
    features_df: pl.DataFrame,
    label_df: pl.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    join_cols: Sequence[str] = ("timestamp", "symbol"),
    price_cols: Sequence[str] = (),
    asset_col: str = "symbol",
    max_abs_return: float = 0.5,
    max_abs_feature: float = 1e6,
    fail_on_critical: bool = True,
    allow_missing_features: bool = False,
) -> dict:
    # 中文说明
    # 建模前运行所有数据质量检查。
    #
    # 此函数在数据准备（标签 + 特征）和模型训练之间把关。
    # 在评估用的笔记本开头调用此函数。
    #
    # 参数：
    #     features_df: 特征 DataFrame
    #     label_df: 含未来收益率的标签 DataFrame
    #     feature_cols: 待验证的特征列名
    #     label_col: 未来收益率列名
    #     join_cols: 用于连接特征与标签的列
    #     price_cols: 待检查的价格列（若 features_df 中存在这些列）
    #     asset_col: 资产标识符列名
    #     max_abs_return: 标签收益率绝对值的合理上限
    #     max_abs_feature: 特征值绝对值的合理上限
    #     fail_on_critical: 若为 True，则在发现 CRITICAL 级别的问题时抛出 ValueError
    #     allow_missing_features: 传递给 ``validate_features``。默认情况下，
    #         若 ``features_df`` 缺少指定的特征列，检查就会失败，否则
    #         检查会跳过该列，却仍报告面板数据没有问题。
    #
    # 返回值：
    #     包含 'issues'（字符串列表）、'n_critical' 和 'n_warning' 的字典
    #
    # 异常：
    #     ValueError: 若 fail_on_critical=True 且发现任何 CRITICAL 级别的问题，或
    #         ``feature_cols`` 指定了 ``features_df`` 中不存在的列，则抛出此异常
    """Run all data quality checks before modeling.

    This is the gate between data preparation (labels + features) and
    model training. Call this at the start of evaluation notebooks.

    Args:
        features_df: Feature DataFrame
        label_df: Label DataFrame with forward returns
        feature_cols: Feature column names to validate
        label_col: Forward return column name
        join_cols: Columns used to join features and labels
        price_cols: Price columns to check (if present in features_df)
        asset_col: Asset identifier column name
        max_abs_return: Max plausible absolute return for labels
        max_abs_feature: Max plausible absolute feature value
        fail_on_critical: If True, raise ValueError on CRITICAL issues
        allow_missing_features: Passed to ``validate_features``. The default
            refuses a feature column ``features_df`` does not carry, because the
            gate would otherwise skip it and still report the panel clean.

    Returns:
        Dict with 'issues' (list of strings), 'n_critical', 'n_warning'

    Raises:
        ValueError: If fail_on_critical=True and any CRITICAL issues found, or if
            ``feature_cols`` names a column ``features_df`` does not carry
    """
    all_issues: list[str] = []

    # 1. 价格检查（若存在价格列）
    if price_cols:
        all_issues.extend(validate_prices(features_df, price_cols, asset_col=asset_col))

    # 2. 标签检查
    all_issues.extend(validate_labels(label_df, label_col, max_abs_return))

    # 3. 特征检查
    all_issues.extend(
        validate_features(
            features_df,
            feature_cols,
            max_abs_feature,
            allow_missing=allow_missing_features,
        )
    )

    # 汇总问题
    n_critical = sum(1 for i in all_issues if i.startswith("CRITICAL"))
    n_warning = sum(1 for i in all_issues if i.startswith("WARNING"))

    # 打印结果
    if all_issues:
        # 显示文字：数据质量检查：`{n_critical}` 个严重问题，`{n_warning}` 条警告
        print(f"Data Quality Gate: {n_critical} CRITICAL, {n_warning} WARNING")
        for issue in all_issues:
            marker = "[X]" if issue.startswith("CRITICAL") else "[!]"
            print(f"  {marker} {issue}")
    else:
        # 显示文字：数据质量检查：全部通过
        print("Data Quality Gate: ALL CLEAR")

    result = {
        "issues": all_issues,
        "n_critical": n_critical,
        "n_warning": n_warning,
    }

    if fail_on_critical and n_critical > 0:
        raise ValueError(
            f"Data quality gate FAILED: {n_critical} critical issues. "
            f"Fix upstream data before modeling."
        )

    return result
