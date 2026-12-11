# 中文说明
# ``absent_calendar_sessions`` 能反向核查交易日，发现过滤多余记录时查不到的缺失。
#
# 仓库中的每个面板都只做单向检查：逐一核实面板中的日期是否为交易所的开市日，
# 剔除未开市的日期。如果交易所当天开市，归档数据却没有当天的任何记录，
# 就没有对应的行可供检查。于是检查悄无声息地略过了这一天：
# 没有异常抛出，每次查询都成功，整整一天的记录却不见了。`us_equities_panel` 唯一缺失的
# 交易日是 2017-11-08。之所以能发现它，只是因为对另一个无关的量
# 做了两次计数，结果相差一。
#
# 这里的日期直接写在测试中，而非从归档读取，因此每个测试都明确给出了所检验的情形：
# 完整的一周、缺一个交易日的一周、节假日，或是非交易日的多余记录。测试不依赖于
# 本地检出的是哪个数据版本。
"""``absent_calendar_sessions`` sees the direction a stray-print filter cannot.

Every panel in the repo is checked one way: each date it carries is asked whether the exchange
held a market, and the dates that fail are dropped. A session the exchange held that the archive
never printed leaves no row to ask about, so that check passes over it in silence - nothing
raises, every query succeeds, and one day's rows are gone. `us_equities_panel`'s single missing
session, 2017-11-08, was found only because two counts of an unrelated quantity came out one
apart.

The dates here are written down rather than read from the archive, so each test states the shape
it is about - a complete week, a hole in one, a holiday, a stray print - and does not depend on
which data checkout is present.
"""

from __future__ import annotations

import datetime as dt

from case_studies.utils.coverage import absent_calendar_sessions

# 从 2017-11-06（星期一）到 2017-11-10（星期五）。每天都是纽约证券交易所的交易日。
WEEK = [
    dt.date(2017, 11, 6),
    dt.date(2017, 11, 7),
    dt.date(2017, 11, 8),
    dt.date(2017, 11, 9),
    dt.date(2017, 11, 10),
]
WEDNESDAY = dt.date(2017, 11, 8)


def test_a_complete_week_is_absent_nothing() -> None:
    assert absent_calendar_sessions(WEEK, calendar="NYSE") == []


def test_a_session_the_panel_never_printed_is_returned() -> None:
    without = [d for d in WEEK if d != WEDNESDAY]
    assert absent_calendar_sessions(without, calendar="NYSE") == [WEDNESDAY]


def test_a_declared_absence_is_not_returned() -> None:
    without = [d for d in WEEK if d != WEDNESDAY]
    assert absent_calendar_sessions(without, calendar="NYSE", known_absent=[WEDNESDAY]) == []


def test_declaring_one_session_does_not_hide_another() -> None:
    without_two = [d for d in WEEK if d not in (WEDNESDAY, dt.date(2017, 11, 9))]
    assert absent_calendar_sessions(without_two, calendar="NYSE", known_absent=[WEDNESDAY]) == [
        dt.date(2017, 11, 9)
    ]


def test_a_weekend_or_holiday_is_not_a_missing_session() -> None:
    # 2017 年的感恩节是 23 日，交易所当天休市；24 日开市半天。
    # 这个节假日以及该时段两侧的周末均不得被报为缺失交易日。
    thanksgiving_week = [dt.date(2017, 11, 22), dt.date(2017, 11, 24), dt.date(2017, 11, 27)]
    assert absent_calendar_sessions(thanksgiving_week, calendar="NYSE") == []


def test_only_the_span_between_the_first_and_last_date_is_checked() -> None:
    # 面板无需包含起始日期之前或结束日期之后的交易日。因此，只含一天的面板
    # 不可能缺少交易日。
    assert absent_calendar_sessions([WEDNESDAY], calendar="NYSE") == []


def test_an_empty_panel_reports_nothing_rather_than_raising() -> None:
    assert absent_calendar_sessions([], calendar="NYSE") == []


def test_order_and_duplicates_do_not_change_the_answer() -> None:
    without = [d for d in WEEK if d != WEDNESDAY]
    shuffled = list(reversed(without)) + without
    assert absent_calendar_sessions(shuffled, calendar="NYSE") == [WEDNESDAY]


def test_datetimes_are_accepted_as_well_as_dates() -> None:
    # 02_labels 中 `timestamp` 的类型是 Date，原始归档中则是 Datetime。调用方
    # 传入任一类型都必须得到相同的结果，不能把所有交易日都报为缺失。
    stamps = [dt.datetime.combine(d, dt.time(0, 0)) for d in WEEK if d != WEDNESDAY]
    assert absent_calendar_sessions(stamps, calendar="NYSE") == [WEDNESDAY]
    assert (
        absent_calendar_sessions(stamps, calendar="NYSE", known_absent=[dt.datetime(2017, 11, 8)])
        == []
    )
