# 中文说明
# 决策时间表要根据声明的日内频率构建，不能假定已有现成的时间表。
#
# `resolve_rebalance_timestamps` 过去会原样返回日内面板的时间戳，理由是注释中说数据粒度已经合适。这是一个前提条件，却没有任何代码检查它。nasdaq100_microstructure 就不满足这一前提：其预测面板每分钟都有数据，因此即使声明每十五分钟决策一次，实际仍是每分钟决策一次，回测中的交易频率达到了配置所定频率的十五倍。
"""A declared intraday cadence builds the decision schedule; it does not assume one.

`resolve_rebalance_timestamps` used to return an intraday panel's timestamps unchanged, on
the comment that the data was already at the right granularity. That is a precondition and
nothing checked it. nasdaq100_microstructure did not meet it: its prediction panel carries
every minute, so a declared fifteen-minute cadence produced a decision every minute and the
backtest traded fifteen times more often than its config said.

"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

# 特征计算需要一小时预热，因此特征面板从预热结束后才开始，而非从开盘时开始；提前收盘时，面板覆盖的时间更短。这两种时长都不是 15 或 60 分钟的整数倍，因此按交易时段分别确定时间锚点会直接影响结果。
REGULAR_FIRST, REGULAR_SLOTS = "10:31", 329
EARLY_SLOTS = 149


def _minutes(day: str, first: str, n: int) -> list[datetime]:
    t0 = datetime.fromisoformat(f"{day}T{first}:00")
    return [t0 + timedelta(minutes=i) for i in range(n)]


def _panel() -> pl.Series:
    return pl.Series(
        "ts",
        _minutes("2024-07-01", REGULAR_FIRST, REGULAR_SLOTS)
        + _minutes("2024-07-03", REGULAR_FIRST, EARLY_SLOTS)
        + _minutes("2024-07-05", REGULAR_FIRST, REGULAR_SLOTS),
    )


def test_a_minute_panel_under_a_fifteen_minute_cadence_decides_every_fifteen_minutes() -> None:
    # 中文说明
    # 决策时点由声明的频率决定，而非由面板自身的时间分辨率决定。
    """The declared cadence decides, not the panel's own resolution."""
    schedule = resolve_rebalance_timestamps(_panel(), "15_minute")
    gaps = schedule.diff().drop_nulls().dt.total_seconds().unique().sort().to_list()
    within_session = [g for g in gaps if g < 24 * 3600]
    assert within_session == [900], f"expected only 15-minute gaps inside a session: {gaps}"


def test_the_panel_is_not_the_schedule() -> None:
    # 中文说明
    # 这里检验旧分支曾给出的结果，因此改回 `return ts` 会使此测试失败。
    """The reading the old branch produced, so a revert to `return ts` fails here."""
    panel = _panel()
    assert resolve_rebalance_timestamps(panel, "15_minute").len() < panel.len() / 10


def test_decisions_land_on_the_clock_in_every_session() -> None:
    # 中文说明
    # 无论面板从何时开始，十五分钟的决策频率都应对齐到钟面上的每个刻钟。
    #
    # 这正是 `03_financial_features.py` 已经称为决策网格的时间网格（`minute % DECISION_MINUTES == 0`）。如果改以面板首行为锚点，这个面板的决策时点就会落在 10:31、10:46、11:01，与案例研究中的其他部分都不一致。
    """A fifteen-minute cadence decides on the quarter hour, whatever time the panel starts.

    This is the grid `03_financial_features.py` already calls the decision grid
    (`minute % DECISION_MINUTES == 0`). Anchoring on the panel's first row instead would put
    them at 10:31, 10:46, 11:01 for this panel and agree with nothing else in the case study.
    """
    for cadence, seconds in (("5_minute", 300), ("15_minute", 900), ("60_minute", 3600)):
        schedule = resolve_rebalance_timestamps(_panel(), cadence)
        assert schedule.len() > 0, cadence
        offsets = {t.hour * 3600 + t.minute * 60 + t.second for t in schedule.dt.time().to_list()}
        assert all(o % seconds == 0 for o in offsets), cadence


def test_an_early_close_simply_holds_fewer_decisions() -> None:
    # 中文说明
    # 交易时段较短时，时间网格并不移动，只是该时段能覆盖的网格点更少。
    #
    # 如果从首行开始计数，那么凡是时长不是决策间隔整数倍的交易时段，其首个决策点就会落在不同的日内时刻。而 329 分钟和 149 分钟都不是 5、15 或 60 分钟的整数倍。
    """The grid does not move when a session is short; the session just runs out of it.

    A count anchored on the first row would instead put a different time of day at the head
    of every session whose length is not a multiple of the cadence - and neither 329 nor 149
    minutes is a multiple of 5, 15 or 60.
    """
    schedule = resolve_rebalance_timestamps(_panel(), "60_minute")
    per_session = (
        pl.DataFrame({"ts": schedule})
        .with_columns(d=pl.col("ts").dt.date())
        .group_by("d")
        .agg(pl.col("ts").min().dt.time().alias("first"), pl.len())
        .sort("d")
    )
    # 面板从 10:31 开始，因此每个交易时段内的第一个整点都是 11:00。
    assert per_session.get_column("first").cast(pl.String).to_list() == ["11:00:00"] * 3
    # 完整交易时段取 11:00 至 15:00 的各个整点；在 13:00 提前收盘时，取收盘前的 11:00 和 12:00。
    assert per_session.get_column("len").to_list() == [5, 2, 5]


def test_the_sweep_arms_differ_only_in_the_token() -> None:
    # 中文说明
    # 第 18 章在同一面板上遍历 15/30/60/240 分钟的决策间隔，每组都必须得到各自的时间表。
    """Ch18 sweeps 15/30/60/240 minutes over one panel; each arm must get its own schedule."""
    panel = _panel()
    counts = {
        c: resolve_rebalance_timestamps(panel, c).len()
        for c in ("15_minute", "30_minute", "1_hour", "4_hour")
    }
    assert counts["15_minute"] > counts["30_minute"] > counts["1_hour"] > counts["4_hour"]


def test_a_daily_or_coarser_cadence_is_untouched() -> None:
    # 中文说明
    # 未指定日内间隔的频率标记沿用其他所有案例研究的处理方式。
    """Tokens that name no intraday interval keep the behaviour every other case study has."""
    daily = pl.Series("ts", [datetime(2024, 7, 1, 16, 0) + timedelta(days=i) for i in range(30)])
    for cadence in ("daily_close", "daily_ny_close", "8_hour_funding_aligned"):
        out = resolve_rebalance_timestamps(daily, cadence)
        assert out.len() == daily.len(), cadence


def test_an_eight_hourly_panel_under_its_own_cadence_is_unchanged() -> None:
    # 中文说明
    # crypto_perps_funding 的时间表已定，构建时间表时不能移动其中任何一个时点。
    #
    # 它的频率标记会被解析为日内间隔，因此现在会进入构建时间表的分支。该分支选取面板的一个子集；如果面板本来就按声明的间隔排列，这个子集便是整个面板。即使中间有缺口也一样，因为每个日期都以当天的第一个时点为锚点。
    """crypto_perps_funding is done, and construction must not move a slot of it.

    Its token parses as an intraday interval, so it now takes the constructed branch. That
    branch is a subset, and on a panel already at the declared spacing the subset is the
    whole panel - including across a gap, since each date anchors on its own first slot.
    """
    stamps = [
        datetime(2024, 7, 1) + timedelta(hours=8 * i)
        for i in range(30)
        # 交易场所发生故障，导致缺失一个资金费结算时点
        if i != 11
    ]
    panel = pl.Series("ts", stamps)
    out = resolve_rebalance_timestamps(panel, "8_hour_funding_aligned")
    assert out.to_list() == panel.to_list()


def test_a_stepped_intraday_schedule_does_not_move_when_a_slot_is_missing() -> None:
    # 中文说明
    # crypto_perps_funding 每到第三个资金费结算时点交易一次；故障不能改变这一节奏在钟面上对应的时刻。
    #
    # `gather_every(3)` 按行计数，因此删去一个资金费结算时点，会使之后的每次决策都移到一天中的另一个时刻，并一直保持这一偏移。这样一来，策略在哪个结算时点交易就取决于数据中的缺口。将步长计入时间间隔后，就能按时钟确定每隔 24 小时的决策时点，因此故障只会导致故障期间的决策缺失，不会影响其他决策。RoboRev 作业 #17879。
    """crypto_perps_funding trades every third funding time; an outage must not re-phase it.

    `gather_every(3)` counts rows, so removing one funding time shifts every decision after
    it to a different time of day and leaves it there - which funding time the strategy
    trades then depends on the gaps in the data. Folding the step into the interval resolves
    24 hours on the clock instead, so the outage costs the decisions inside it and nothing
    else. RoboRev job #17879.
    """
    from case_studies.utils.backtest_loaders import resolve_decision_schedule

    complete = [datetime(2024, 7, 1) + timedelta(hours=8 * i) for i in range(30)]
    with_outage = pl.Series("ts", [t for i, t in enumerate(complete) if i != 11])

    chosen = resolve_decision_schedule(with_outage, "8_hour_funding_aligned", 3)
    assert {t.isoformat() for t in chosen.dt.time().to_list()} == {"00:00:00"}

    unaffected = resolve_decision_schedule(pl.Series("ts", complete), "8_hour_funding_aligned", 3)
    assert chosen.to_list() == unaffected.to_list()


def test_a_daily_cadence_still_counts_sessions() -> None:
    # 中文说明
    # 在日频或更粗粒度的网格上，一个时点代表一个交易时段，因此步长在这里按交易时段数计算。
    """A slot on a daily-or-coarser grid is a session, which is what the step means there."""
    from case_studies.utils.backtest_loaders import resolve_decision_schedule

    daily = pl.Series("ts", [datetime(2024, 7, 1, 16, 0) + timedelta(days=i) for i in range(30)])
    assert (
        resolve_decision_schedule(daily, "daily_close", 3).to_list()
        == daily.gather_every(3).to_list()
    )
