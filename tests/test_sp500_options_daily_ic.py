# 中文说明
# IC 序列为空有两种原因，需要分别处理。
#
# 如果某天的有效观测数少于 `min_obs`，`cross_sectional_ic_series` 会将当天的 `ic` 写为空值；
# 如果观测数足够，但预测值全部相同或收益率全部相同，也会写入空值。
# 删除空值后，两种情况都会得到空数据框。如果实际发生的是第二种情况，却报告
# 第一种原因，读者就会去扩大一个横截面已经足够宽的面板，
# 真正的原因反而无人排查。
#
# `90_ic_diagnostic` 中计算 IC 的两个调用点都会调用这个函数。过去两处的处理方式不同：
# 一处遇到空序列会抛出异常并说明原因，另一处则将空序列直接传给
# `compute_ic_uncertainty`。
"""An empty IC series has two causes and they need different answers.

`cross_sectional_ic_series` writes a null `ic` for a date that carried fewer than `min_obs`
valid observations and for a date that carried enough with every prediction or every return
tied. Dropping the nulls collapses both into an empty frame. Reporting the first when the
second happened sends a reader to widen a panel that is already wide enough, and the real
cause then goes unlooked-at.

Both IC call sites in `90_ic_diagnostic` reach this function. They used to differ: one
raised a stated cause on an empty series and the other handed it straight to
`compute_ic_uncertainty`.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from case_studies.sp500_options._ic_diagnostics import daily_ic

MIN_SYMBOLS = 10


def _panel(n_dates: int, n_symbols: int, *, constant_score: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = n_dates * n_symbols
    return pl.DataFrame(
        {
            "timestamp": np.repeat(
                np.array(
                    [np.datetime64("2024-01-01") + np.timedelta64(d, "D") for d in range(n_dates)]
                ),
                n_symbols,
            ),
            "symbol": [f"S{i:02d}" for i in range(n_symbols)] * n_dates,
            "y_score": np.zeros(rows) if constant_score else rng.normal(size=rows),
            "y_true": rng.normal(size=rows),
        }
    )


def _daily_ic(panel: pl.DataFrame) -> pl.DataFrame:
    return daily_ic(
        panel,
        pred_col="y_score",
        ret_col="y_true",
        min_symbols_per_date=MIN_SYMBOLS,
        described_as="the test panel",
    )


def test_a_wide_enough_panel_returns_one_row_per_scored_date() -> None:
    scored = _daily_ic(_panel(n_dates=6, n_symbols=MIN_SYMBOLS + 2))

    assert scored.height == 6
    assert scored["ic"].null_count() == 0


def test_a_narrow_panel_is_reported_as_breadth() -> None:
    with pytest.raises(RuntimeError, match=r"no date in the validation panel carries 10 names"):
        _daily_ic(_panel(n_dates=6, n_symbols=MIN_SYMBOLS - 2))


def test_a_wide_panel_with_a_constant_feature_is_not_reported_as_breadth() -> None:
    # 中文说明
    # 本文件要防止再次出现的回归问题。
    #
    # 这里每天都有十二只股票，因此问题不在于横截面宽度。特征在每天的横截面上
    # 取值恒定，导致秩相关系数的分母为零。旧报错信息指出了
    # 最低股票数量要求和面板中的股票数量，但这两项都没有问题。
    """The regression this file exists for.

    Every date here carries twelve names, so breadth is not the problem; the feature is
    constant within each date, so the rank correlation has a zero denominator. The old
    message named the floor and the panel's symbol count, both of which are fine.
    """
    with pytest.raises(RuntimeError) as raised:
        _daily_ic(_panel(n_dates=6, n_symbols=MIN_SYMBOLS + 2, constant_score=True))

    message = str(raised.value)
    assert "breadth is not the problem" in message
    assert "6 of 6 dates carry 10 names" in message
    assert "no date in the validation panel carries" not in message


def test_a_mixed_panel_scores_the_dates_that_qualify() -> None:
    # 中文说明
    # 如果只有一天的横截面宽度不足，就剔除该日，不抛出异常。
    """One narrow date among wide ones is dropped, not raised on."""
    wide = _panel(n_dates=3, n_symbols=MIN_SYMBOLS + 2)
    narrow = _panel(n_dates=1, n_symbols=MIN_SYMBOLS - 2).with_columns(
        pl.col("timestamp") + pl.duration(days=100)
    )

    scored = _daily_ic(pl.concat([wide, narrow]))

    assert scored.height == 3
