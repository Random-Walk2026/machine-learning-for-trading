# 中文说明
# 按标签设置决策频率：如果案例中的标签涵盖不同预测期限，就按各标签自己的时间表交易。
#
# 单一的 ``decision.cadence`` 强制一个案例中的所有标签使用同一套再平衡时间表，因此
# 在按月再平衡的案例中，依据 5 天期预测建立的仓位会持有 21 个交易日，标签衡量的期限与
# 回测实际交易的期限不一致。``decision.cadence_by_label`` 可按标签覆盖默认频率。
# 未单独设置的标签仍沿用原频率，因此每份已登记的回测规格都保持原样。
"""Per-label decision cadence: a case study whose labels span horizons trades each on its own grid.

A single ``decision.cadence`` forced every label of a case study onto one rebalance schedule, so a
5-day forecast in a monthly case study was held for 21 sessions - the label measured one thing and
the backtest traded another. ``decision.cadence_by_label`` overrides the default per label; a label
with no entry is unchanged, which is what keeps every already-registered spec identical.
"""

from datetime import date, datetime

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import BacktestConfig, resolve_rebalance_timestamps


def _weekdays(start: str, end: str) -> pl.Series:
    dates = pl.date_range(
        pl.lit(datetime.strptime(start, "%Y-%m-%d")),
        pl.lit(datetime.strptime(end, "%Y-%m-%d")),
        interval="1d",
        eager=True,
    )
    return pl.DataFrame({"ts": dates}).filter(pl.col("ts").dt.weekday() <= 5)["ts"].sort()


def _config(**over) -> BacktestConfig:
    base = dict(
        case_study_id="etfs",
        primary_label="fwd_ret_21d",
        label_buffer="",
        calendar="NYSE",
        cadence="monthly_month_end",
        execution_delay="next_bar_open",
        commission_bps=1.0,
        slippage_bps=1.0,
        costs_class="material",
        long_short=False,
        holdout_start="2024-01-01",
        holdout_end="2024-12-31",
        n_splits=8,
        raw_costs={},
    )
    base.update(over)
    return BacktestConfig(**base)


class TestCadenceFor:
    def test_no_overrides_every_label_gets_the_case_study_cadence(self):
        cfg = _config()
        assert cfg.cadence_for("fwd_ret_21d") == "monthly_month_end"
        assert cfg.cadence_for("fwd_ret_5d") == "monthly_month_end"
        assert cfg.cadence_for(None) == "monthly_month_end"

    def test_declared_label_gets_its_own_cadence(self):
        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        assert cfg.cadence_for("fwd_ret_5d") == "weekly_friday_close"
        assert cfg.cadence_for("fwd_ret_21d") == "monthly_month_end"

    def test_unlabelled_caller_gets_the_default_not_an_override(self):
        # 中文说明
        # 针对标签设置的覆盖值绝不能影响未指定标签的调用。
        """An override must never leak into a call that did not name a label."""
        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        assert cfg.cadence_for() == "monthly_month_end"
        assert cfg.cadence_for("") == "monthly_month_end"


class TestBiweeklySchedule:
    def test_biweekly_is_half_of_weekly(self):
        ts = _weekdays("2020-01-01", "2020-12-31")
        weekly = resolve_rebalance_timestamps(ts, "weekly_friday_close")
        biweekly = resolve_rebalance_timestamps(ts, "biweekly")
        assert 0 < len(biweekly) < len(weekly)
        assert abs(len(biweekly) - len(weekly) / 2) <= 1

    def test_biweekly_dates_are_a_subset_of_weekly_dates(self):
        ts = _weekdays("2020-01-01", "2020-12-31")
        weekly = set(resolve_rebalance_timestamps(ts, "weekly_friday_close").to_list())
        biweekly = set(resolve_rebalance_timestamps(ts, "biweekly").to_list())
        assert biweekly <= weekly

    def test_biweekly_phase_does_not_depend_on_the_window_loaded(self):
        # 中文说明
        # 两个调用方加载不同的时间窗口时，必须在重叠区间内得到相同的再平衡日期。
        #
        # 如果按日期在解析结果列表中的位置判断奇偶，两套时间表就会交错：晚一周开始的
        # 数据切分恰好会在另一切分跳过的那些周再平衡。这样一来，同一策略会因为
        # 读取的历史数据长短不同而登记两套不同的时间表。
        """Two callers loading different windows must land on the same calendar dates.

        Parity taken on position in the resolved list would interleave the two: a split starting
        one week later would rebalance on exactly the weeks the other skipped, and the same
        strategy would register two different schedules depending on how much history was read.
        """
        full = resolve_rebalance_timestamps(_weekdays("2020-01-01", "2020-12-31"), "biweekly")
        late = resolve_rebalance_timestamps(_weekdays("2020-04-06", "2020-12-31"), "biweekly")
        overlap = [t for t in full.to_list() if t >= date(2020, 4, 6)]
        assert late.to_list() == overlap

    def test_gaps_stay_fourteen_days_across_a_52_week_year_boundary(self):
        # 中文说明
        # 按 ISO 周历，2020 年有 53 周，2021 年和 2022 年各有 52 周。
        #
        # 形如 ``iso_year * 53 + iso_week`` 的计数器，在每个 52 周的年份
        # 结束时都会一次递增二，打乱奇偶交替，使跨年间隔变成 7 天或 21 天。从固定的星期一算起
        # 统计经过的周数，就不会出现这种情况。
        #
        # 窗口跨过两个年界：从有 53 周的 2020 年进入 2021 年，又从有 52 周的 2021 年进入
        # 2022 年。这是因为缺陷出现在有 52 周的年份的年末，而此测试早期版本的窗口
        # 在到达该年界之前就结束了。测试还断言间隔必须恰好为 14 天，而不只检查一个范围：
        # 如果上限为 21 天，缺陷造成的 21 天间隔也在范围内，测试就无法检出它。
        """2020 is a 53-week ISO year; 2021 and 2022 are 52-week ones.

        A counter of the form ``iso_year * 53 + iso_week`` jumps by two at every 52-week
        boundary, which flips the parity and lands a 7-day or 21-day gap there. Elapsed weeks
        since a fixed Monday cannot do that.

        The window spans two boundaries - the 53-week 2020 into 2021 and the 52-week 2021 into
        2022 - because the defect appears at the END of a 52-week year, which an earlier version
        of this test stopped short of. It also asserts exactly 14 rather than a range: a bound of
        21 admits the 21-day gap the defect produces, so the test could not fail on it.
        """
        ts = _weekdays("2020-10-01", "2022-04-01")
        dates = resolve_rebalance_timestamps(ts, "biweekly").to_list()
        gaps = [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]
        assert gaps, "no rebalance dates resolved"
        assert set(gaps) == {14}, sorted(set(gaps))
        assert any(d.year == 2021 and d.month == 12 for d in dates), dates[:5]
        assert any(d.year == 2022 and d.month == 1 for d in dates), dates[:5]

    def test_every_gap_is_two_calendar_weeks_apart_in_monday_terms(self):
        # 中文说明
        # 不变量：相邻两次再平衡恰好相隔 2 个 ISO 周。
        """The invariant: consecutive rebalances sit exactly 2 ISO weeks apart."""
        from datetime import timedelta

        ts = _weekdays("2019-01-01", "2022-12-31")
        dates = resolve_rebalance_timestamps(ts, "biweekly").to_list()
        mondays = [d - timedelta(days=d.weekday()) for d in dates]
        deltas = {(b - a).days for a, b in zip(mondays, mondays[1:], strict=False)}
        assert deltas == {14}, sorted(deltas)

    def test_gaps_are_about_fourteen_days(self):
        # 中文说明
        # 两次再平衡所在周的星期一相隔两周，但再平衡在周内落在哪个交易日可能变化。
        #
        # 再平衡安排在当周最后一个可用交易日。若假期使前一个再平衡周在星期四结束，而下一次再平衡落在星期五，原文称两次再平衡相隔 13 天，而非 14 天。严格不变的是上文所述的两个星期一之间的间隔。本测试限定的是实际交易日历下再平衡间隔的变动范围。
        #
        # 译注：原文此处将方向写反了。两个星期一相隔 14 天时，从前一个再平衡周的星期四到后一个再平衡周的星期五相隔 15 天；从前者的星期五到后者的星期四才相隔 13 天。
        """Two weeks apart in Mondays, but the sessions inside them move.

        The rebalance is the last available session of its week, so a holiday-shortened week
        ends on Thursday and the gap to the next Friday is 13 days rather than 14. The exact
        invariant is the Monday one above; this bounds how far a real calendar can stretch it.
        """
        ts = _weekdays("2020-01-01", "2020-12-31")
        dates = resolve_rebalance_timestamps(ts, "biweekly").to_list()
        gaps = {(b - a).days for a, b in zip(dates, dates[1:], strict=False)}
        assert min(gaps) >= 10 and max(gaps) <= 18, sorted(gaps)


class TestBuildSpecRefusesAnUnlabelledCall:
    def test_declaring_overrides_makes_label_required(self):
        # 中文说明
        # 如果不作提示就使用默认频率，登记的回测规格就会采用错误的再平衡时间表。
        """Silently using the default cadence would register a spec on the wrong grid."""
        from case_studies.utils.backtest_presets import build_backtest_spec

        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        with pytest.raises(ValueError, match="cadence_by_label"):
            build_backtest_spec(
                "etfs",
                cfg,
                prices=pl.DataFrame({"symbol": ["A"], "timestamp": [datetime(2020, 1, 2)]}),
                prediction_hash="h",
                initial_cash=100_000.0,
                signal={"method": "equal_weight_top_k", "top_k": 2},
            )

    def test_no_cadence_override_means_the_case_study_default(self):
        # 中文说明
        # 未按标签声明频率时，解析得到的仍是案例的默认频率。
        #
        # 这里传入标签，是因为只要案例声明了 `labels.rebalance_step`，就必须传入标签，
        # etfs 就声明了这一项。传入标签与该案例是否覆盖频率无关。
        # 这里的断言检查的是频率。
        """Declaring no per-label cadence still resolves to the case-study cadence.

        The label is passed because `labels.rebalance_step` makes it mandatory for every
        case study that declares one - etfs does - not because
        this case study overrides a cadence. What is asserted here is the cadence.
        """
        from case_studies.utils.backtest_presets import build_backtest_spec

        cfg = _config()
        spec = build_backtest_spec(
            "etfs",
            cfg,
            prices=pl.DataFrame(
                {
                    "symbol": ["A", "A"],
                    "timestamp": [datetime(2020, 1, 2), datetime(2020, 1, 3)],
                    "close": [1.0, 1.1],
                }
            ),
            prediction_hash="h",
            initial_cash=100_000.0,
            signal={"method": "equal_weight_top_k", "top_k": 2},
            label="fwd_ret_21d",
        )
        assert spec["strategy"]["rebalance"]["cadence"] == "monthly_month_end"


class TestTwoLabelsTradeDifferentGrids:
    def test_the_cadence_reaches_the_spec_and_separates_the_two(self):
        # 中文说明
        # 这一功能的目的：同一信号配上两个标签，得到两套时间表和两个不同的回测标识。
        """The point of the feature: same signal, two labels, two schedules, two identities."""
        from case_studies.utils.backtest_presets import build_backtest_spec

        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        prices = pl.DataFrame(
            {
                "symbol": ["A", "A"],
                "timestamp": [datetime(2020, 1, 2), datetime(2020, 1, 3)],
                "close": [1.0, 1.1],
            }
        )
        kw = dict(
            prices=prices,
            prediction_hash="h",
            initial_cash=100_000.0,
            signal={"method": "equal_weight_top_k", "top_k": 2},
        )
        long_spec = build_backtest_spec("etfs", cfg, label="fwd_ret_21d", **kw)
        short_spec = build_backtest_spec("etfs", cfg, label="fwd_ret_5d", **kw)
        assert long_spec["strategy"]["rebalance"]["cadence"] == "monthly_month_end"
        assert short_spec["strategy"]["rebalance"]["cadence"] == "weekly_friday_close"
        assert long_spec["strategy"]["rebalance"] != short_spec["strategy"]["rebalance"]


class TestEffectiveScheduleAfterThinning:
    # 中文说明
    # cadence 与 rebalance_step 结合使用，两者共同决定持仓期。
    #
    # 之所以设置 rebalance_step，是因为过去所有标签都共用同一套决策时间表：预测期为 10 个交易日的
    # 标签若按周决策，就必须每隔一次才执行一次，否则持仓期会重叠。
    # 现在每个标签都有自己的时间表，步长要按该标签的时间表计算，即 ceil(horizon / cadence)。
    # 保留原有步长会让已经降低频率的时间表再降一次频。本测试就是为了发现这一问题，
    # 使用的是实际的 setup.yaml，而非测试夹具。
    """cadence and rebalance_step compose; the pair is what decides the holding period.

    rebalance_step exists because the cadence used to be one grid for every label: a 10-session
    label on a weekly grid had to skip every other decision or its holding periods overlapped.
    Now that the label has its own grid the step is ceil(horizon / cadence) against THAT grid,
    and leaving the old value in place thins an already-thinned schedule. This is the check that
    catches it, on the real setup.yaml rather than a fixture.
    """

    def test_seoa_ten_day_labels_end_up_ten_sessions_apart(self):
        from case_studies.utils.backtest_loaders import (
            get_backtest_config,
            get_rebalance_step,
            resolve_rebalance_timestamps,
        )

        cfg = get_backtest_config("sp500_equity_option_analytics")
        ts = _weekdays("2020-01-01", "2020-12-31")
        for label, horizon_sessions in [("fwd_ret_10d", 10), ("fwd_dir_10d", 10)]:
            schedule = resolve_rebalance_timestamps(ts, cfg.cadence_for(label))
            step = get_rebalance_step("sp500_equity_option_analytics", label)
            traded = schedule.to_list()[::step]
            gaps = [(b - a).days for a, b in zip(traded, traded[1:], strict=False)]
            # 10 个交易日约为 14 个日历日，步长翻倍会使间隔接近 28 个日历日。
            assert max(gaps) <= 18, (label, step, sorted(set(gaps)))
            assert horizon_sessions <= max(gaps) <= 18

    def test_seoa_five_day_labels_are_unchanged_at_weekly(self):
        from case_studies.utils.backtest_loaders import get_backtest_config, get_rebalance_step

        cfg = get_backtest_config("sp500_equity_option_analytics")
        for label in ["fwd_ret_5d", "fwd_ret_risk_adj_5d", "fwd_dir_5d"]:
            assert cfg.cadence_for(label) == "weekly_friday_close"
            assert get_rebalance_step("sp500_equity_option_analytics", label) == 1

    def test_etfs_five_day_label_trades_weekly_with_step_one(self):
        from case_studies.utils.backtest_loaders import get_backtest_config, get_rebalance_step

        cfg = get_backtest_config("etfs")
        assert cfg.cadence_for("fwd_ret_5d") == "weekly_friday_close"
        assert cfg.cadence_for("fwd_ret_21d") == "monthly_month_end"
        assert get_rebalance_step("etfs", "fwd_ret_5d") == 1
