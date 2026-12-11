# 中文说明
# 比较共同样本上的 IC 时，必须读取 `load_predictions` 实际返回的列。
"""The shared-sample IC comparison must read what `load_predictions` actually returns."""

from datetime import date

import polars as pl
import pytest

from case_studies.utils.model_analysis import common_sample_daily_ic


def _frame(rows):
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.String,
            "timestamp": pl.Date,
            "y_score": pl.Float64,
            "y_true": pl.Float64,
        },
    )


def _rows(dates, symbols, score):
    import datetime as dt

    return [
        {
            "symbol": sym,
            "timestamp": dt.date(2020, 1, day),
            "y_score": score(day, i),
            "y_true": float(i),
        }
        for day in dates
        for i, sym in enumerate(symbols)
    ]


def test_reads_load_predictions_column_names():
    # 中文说明
    # `load_predictions` 返回的数据帧中没有 `prediction`/`actual` 这两列。
    """`prediction`/`actual` do not exist on a `load_predictions` frame."""
    frame = _frame(_rows([1, 2], ["A", "B", "C"], lambda d, i: float(i)))
    ics, n_dates, n_rows = common_sample_daily_ic({"one": frame, "two": frame})
    assert n_dates == 2
    assert n_rows == 6
    # 评分排名与目标值排名完全一致，因此当日 IC 为 +1。
    assert ics["one"] == 1.0


def test_intersects_on_exact_entity_date_keys():
    # 中文说明
    # 即使日期相同，只要当日截面包含的标的不同，就不能直接用整个截面进行比较。
    """A shared date with a different cross-section must not be compared whole."""
    wide = _frame(_rows([1, 2], ["A", "B", "C"], lambda d, i: float(i)))
    narrow = _frame(_rows([1, 2], ["A", "B"], lambda d, i: float(i)))
    _, n_dates, n_rows = common_sample_daily_ic({"wide": wide, "narrow": narrow})
    assert n_dates == 2
    # 只计入两个集合共有的两个标的，不能将较大集合中的三个标的全部计入。
    assert n_rows == 4


def test_disjoint_sets_yield_no_comparison():
    import datetime as dt

    a = _frame(_rows([1], ["A"], lambda d, i: 1.0))
    b = _frame([{"symbol": "Z", "timestamp": dt.date(2021, 5, 5), "y_score": 1.0, "y_true": 1.0}])
    ics, n_dates, n_rows = common_sample_daily_ic({"a": a, "b": b})
    assert ics == {} and n_dates == 0 and n_rows == 0


def test_single_entity_dates_are_dropped():
    # 中文说明
    # 某日只有一个标的时，无法计算截面相关系数，因此该日不计入统计。
    #
    # 日期数应反映计算各个均值时实际使用的日期，而不是两个键集合共有的日期。如果实际参与计算的日期集合为空，却报告共有日期数，就会把一项没有任何观测可供计算的比较连同一个样本量一并发布。
    """One entity on a date carries no cross-sectional correlation, and is not counted.

    The count describes the dates every mean was taken over, not the dates the keys had in
    common. Reporting the second while the first is empty is how a comparison computed on
    nothing gets published with a sample size beside it.
    """
    one = _frame(_rows([1], ["A"], lambda d, i: 1.0))
    ics, n_dates, n_rows = common_sample_daily_ic({"only": one})
    assert ics["only"] != ics["only"]  # NaN：没有日期满足标的数 >= 2 的筛选条件
    assert (n_dates, n_rows) == (0, 0)


def test_a_date_undefined_for_one_model_is_dropped_for_all():
    # 中文说明
    # 第二次取交集：如果某个模型在某日的评分全都相同，该日就不能用于任何模型的 IC 比较。
    #
    # `flat` 在 2020-01-02 给所有标打出的分数都相同，因此它当日的秩相关系数无定义，而 `sloped` 的秩相关系数有定义。如果只对 `flat` 剔除该日，两个均值就会基于不同的样本计算，这恰恰是该函数对键取交集要消除的差异。因此，两个模型都剔除该日，报告的计数也随之调整。
    """The second intersection: constant scores make a date undefined, for every model.

    `flat` scores every entity identically on 2020-01-02, so its rank correlation there is
    undefined while `sloped`'s is not. Dropping that date only from `flat` would leave the two
    means taken over different samples - the exact difference this function removes by
    intersecting the keys - so it is dropped from both, and the reported counts follow it.
    """

    def _score(day, i):
        return 0.0 if day == 2 else float(i)

    flat = _frame(_rows([1, 2, 3], ["A", "B", "C"], _score))
    sloped = _frame(_rows([1, 2, 3], ["A", "B", "C"], lambda d, i: float(i)))
    ics, n_dates, n_rows = common_sample_daily_ic({"flat": flat, "sloped": sloped})
    assert n_dates == 2  # 2020-01-01 和 2020-01-03；`flat` 在中间一天的秩相关系数无定义
    assert n_rows == 6  # 保留下来的两个日期各有三个标的
    assert ics["flat"] == pytest.approx(1.0)
    assert ics["sloped"] == pytest.approx(1.0)


# --- 同一个登记库中，同一交易日有两种表示方式 -------------------------
#
# etfs 的预测文件中，有 277 个以 Date 存储 `timestamp`，另有 123 个以时刻为午夜的 Datetime 存储，这是因为登记这些模型族所用的笔记本是在相隔数月的时间里编写的。连接键的数据类型不同时，Polars 会抛出 SchemaError，而非返回空结果，因此跨模型族比较在 `09_dl_lstm` 处直接失败。存储的预测数据是正确的，出错的只有读取端。


def _pred(as_datetime: bool, *, shift: float = 0.0, hours: int = 0) -> pl.DataFrame:
    days = [date(2024, 1, d) for d in range(1, 6)]
    ts = pl.Series("timestamp", days * 4)
    if as_datetime:
        ts = ts.cast(pl.Datetime("us"))
    frame = pl.DataFrame(
        {
            "symbol": [s for s in "ABCD" for _ in days],
            "timestamp": ts,
            "y_score": [float(i) + shift for i in range(20)],
            "y_true": [float(i % 7) for i in range(20)],
        }
    )
    if hours:
        frame = frame.with_columns(pl.col("timestamp") + pl.duration(hours=hours))
    return frame


def test_date_and_midnight_datetime_intersect_as_the_same_day():
    ics, n_dates, n_rows = common_sample_daily_ic(
        {"flat": _pred(False), "lstm": _pred(True, shift=0.5)}
    )
    assert (n_dates, n_rows) == (5, 20)
    assert set(ics) == {"flat", "lstm"}


def test_a_single_dtype_is_left_alone():
    _, n_dates, n_rows = common_sample_daily_ic({"a": _pred(False), "b": _pred(False, shift=0.5)})
    assert (n_dates, n_rows) == (5, 20)


def test_a_real_time_of_day_is_never_truncated_into_a_match():
    # 中文说明
    # 采用类型拓宽转换正是为了避免这一错误。
    #
    # 如果将 Datetime 缩窄为 Date，就会把 14:00 与午夜视为相同，从而报告一个并不存在的共同截面。对于没有任何共同键的两个预测集，空交集才是正确结果。
    """The failure the widening direction exists to avoid.

    Narrowing Datetime to Date would make 14:00 equal to midnight and report a shared
    cross-section that does not exist. An empty intersection is the true answer about two
    prediction sets that share no key.
    """
    _, n_dates, n_rows = common_sample_daily_ic(
        {"flat": _pred(False), "intraday": _pred(True, hours=14)}
    )
    assert (n_dates, n_rows) == (0, 0)
