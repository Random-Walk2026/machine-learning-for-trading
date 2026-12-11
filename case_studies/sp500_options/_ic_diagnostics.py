# 中文说明
# `90_ic_diagnostic` 用于评估各个特征的每日 IC 序列。
#
# 这段逻辑从笔记本中提取出来，便于直接测试导致 IC 序列为空的两种情况。
# 两种情况需要分别处理，但仅凭结果无法区分：
# 如果某日的有效观测数少于 `min_obs`，
# 或者观测数足够，但当天的预测值全部相同或收益率全部相同，
# `cross_sectional_ic_series` 都会将该日的 `ic` 记为空值。删去空值后，两种情况都只留下一个空数据框。
"""The daily IC series `90_ic_diagnostic` measures every feature against.

Extracted from the notebook so the two ways an IC series comes back empty can be tested
directly. They need different answers and the distinction is invisible in the result:
`cross_sectional_ic_series` writes a null `ic` both for a date that carried fewer than
`min_obs` valid observations and for a date that carried enough with every prediction or
every return tied, and dropping the nulls collapses the two into one empty frame.
"""

from __future__ import annotations

import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series


def daily_ic(
    panel: pl.DataFrame,
    *,
    pred_col: str,
    ret_col: str,
    min_symbols_per_date: int,
    described_as: str,
) -> pl.DataFrame:
    # 中文说明
    # 返回已算出 IC 值的每日序列；若序列为空，则抛出异常，指明是哪一种原因导致的。
    #
    # 把相关系数无定义归因于截面宽度不足，会让读者去扩大一个标的数量本已足够的面板，
    # 真正的原因却无人排查，面板的问题也就得不到解决。
    # `n_obs` 可以区分这两种情况，因此函数会报告实际原因。
    """The scored daily IC series, or a refusal naming which of the two causes emptied it.

    Attributing an undefined correlation to insufficient breadth sends a reader to widen a
    panel that is already wide enough, and the panel then stays wrong for a reason nobody is
    looking at. `n_obs` separates the two, so this reports the one that actually happened.
    """
    series = cross_sectional_ic_series(
        panel,
        panel,
        pred_col=pred_col,
        ret_col=ret_col,
        date_col="timestamp",
        entity_col="symbol",
        min_obs=min_symbols_per_date,
    )
    scored = series.drop_nulls("ic")
    if scored.height:
        return scored
    wide_enough = series.filter(pl.col("n_obs") >= min_symbols_per_date).height
    if not wide_enough:
        raise RuntimeError(
            f"no date in the validation panel carries {min_symbols_per_date} names, so "
            f"{described_as} has no daily IC series to average; the panel spans "
            f"{panel['symbol'].n_unique()} names across {series.height} dates in total"
        )
    raise RuntimeError(
        f"{wide_enough} of {series.height} dates carry {min_symbols_per_date} names, so "
        f"breadth is not the problem: the rank correlation for {described_as} is undefined on "
        "every one of them, which is what a feature or a target that is constant within the "
        "date produces"
    )


def lagged_by_sessions(
    panel: pl.DataFrame, column: str, lag: int, *, alias: str, sessions: pl.Series
) -> pl.DataFrame:
    # 中文说明
    # 返回的 ``panel`` 中，``alias`` 列保存各标的在 ``lag`` 个交易日前的 ``column`` 值。
    #
    # ``sessions`` 是市场交易日列表。连接时，先在列表中从当前日期恰好向前数
    # ``lag`` 个交易日，再从对应日期的行取值。因此，如果某个标的在那天没有报价，
    # 就会得到空值，而不会沿用该标的最近一条记录中的值。期权面板中各标的的记录并不连续，
    # 如果按行移位，就无法确定实际向前跨了多少个交易日。
    """``panel`` with ``alias`` holding each symbol's ``column`` from ``lag`` sessions earlier.

    ``sessions`` is the market's session list. The value is joined from the row dated exactly
    ``lag`` entries earlier on that list, so a symbol that did not quote there gets a null rather
    than whatever row it last carried: the options panel is sparse per symbol, and a shift over
    its rows would reach back an unknown number of sessions.
    """
    number = sessions.sort().unique(maintain_order=True).to_frame("timestamp").with_row_index("_n")
    numbered = panel.join(number, on="timestamp", how="left")
    if numbered["_n"].null_count():
        raise ValueError("the panel carries a date that is not on the session list")
    source = numbered.select(
        "symbol", (pl.col("_n") + lag).alias("_n"), pl.col(column).alias(alias)
    )
    return numbered.join(source, on=["symbol", "_n"], how="left", validate="m:1").drop("_n")
