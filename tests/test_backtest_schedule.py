# 中文说明
# 测试如何依据日历解析回测时间表，以及如何映射执行延迟。
#
# 这些测试验证了以下问题的修复：
# - 问题 1：按日历命名的调仓频率必须使用实际日历日期，不能按经过的时间推算
# - 问题 2：必须显式映射执行延迟，不能依靠子串匹配
# - 问题 3：必须对 CME 启用交易时段约束
# - 问题 4：向量化执行路径必须使用解析出的时间表，不能使用 gather_every
"""Tests for calendar-aware backtest schedule resolution and execution delay mapping.

These tests validate the fixes for:
- Finding 1: Calendar-named cadences must use actual calendar dates, not elapsed time
- Finding 2: Execution delay mapping must be explicit, not substring-based
- Finding 3: Session enforcement must be enabled for CME
- Finding 4: Vectorized path must use resolved schedule, not gather_every
"""

from datetime import datetime

import polars as pl
import pytest

# ---------------------------------------------------------------------------
# resolve_rebalance_timestamps 测试
# ---------------------------------------------------------------------------


def _make_weekday_series(start: str, end: str) -> pl.Series:
    # 中文说明
    # 创建每日时间戳序列（仅含周一至周五，用于模拟交易日）。
    """Create a daily timestamp series (weekdays only, simulating trading days)."""
    dates = pl.date_range(
        pl.lit(datetime.strptime(start, "%Y-%m-%d")),
        pl.lit(datetime.strptime(end, "%Y-%m-%d")),
        interval="1d",
        eager=True,
    )
    # 只保留工作日（在 Polars 中，周一=1..周五=5）
    df = pl.DataFrame({"ts": dates}).filter(pl.col("ts").dt.weekday() <= 5)
    return df["ts"].sort()


class TestResolveRebalanceTimestamps:
    # 中文说明
    # 测试是否依据日历解析时间表。
    """Test calendar-aware schedule resolution."""

    def test_monthly_month_end_returns_actual_month_ends(self):
        # 中文说明
        # 在 ETF 场景中，monthly_month_end 必须返回每月最后一个交易日。
        """ETF scenario: monthly_month_end must return last session of each month."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2016-01-01", "2016-06-30")
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")
        all_dates = ts.to_list()

        for dt in result.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.year == year and d.month == month and d > dt]
            assert len(later) == 0, f"Month-end {dt} is not the last session in {year}-{month:02d}"

    def test_monthly_month_end_not_every_21_days(self):
        # 中文说明
        # 回归测试：月末调仓日期不应按固定的 21 天间隔排列。
        """Regression: month-end should NOT produce evenly-spaced 21-day intervals."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2016-01-01", "2016-12-31")
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")

        assert 11 <= len(result) <= 12

        gaps = result.diff().drop_nulls().dt.total_seconds() / 86400
        gap_values = set(int(g) for g in gaps.to_list())
        assert len(gap_values) > 1, "Month-end gaps should not all be identical"

    def test_weekly_friday_returns_end_of_week(self):
        # 中文说明
        # 在 CME/SP500 场景中，weekly_friday_close 返回每个 ISO 周的最后一个交易日。
        """CME/SP500 scenario: weekly_friday_close returns last session per ISO week."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2018-08-01", "2018-10-31")
        result = resolve_rebalance_timestamps(ts, "weekly_friday_close")

        # 排除最后一周（如果日期范围在周中结束，这一周可能不完整）
        dates = result.to_list()
        # 每个完整周的最后一个交易日都应是周五
        for dt in dates[:-1]:
            assert dt.weekday() == 4, f"Expected Friday, got {dt} (weekday={dt.weekday()})"

    def test_weekly_friday_holiday_fallback(self):
        # 中文说明
        # 如果缺少周五的数据（遇节假日），应选取当周的周四。
        """If Friday is missing (holiday), should take Thursday of that week."""
        from datetime import date

        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2018-08-27", "2018-09-14")
        # 移除 2018-09-07（周五），模拟节假日
        # ts 包含 date 对象，因此用 date 对象进行比较
        friday_to_remove = date(2018, 9, 7)
        ts_list = [d for d in ts.to_list() if d != friday_to_remove]
        ts_filtered = pl.Series("ts", ts_list)

        result = resolve_rebalance_timestamps(ts_filtered, "weekly_friday_close")

        # 9 月 3-7 日这一周仍应调仓，但调仓日应为 9 月 6 日（周四）
        week_36_dates = [dt for dt in result.to_list() if dt.isocalendar()[1] == 36]
        assert len(week_36_dates) == 1
        assert week_36_dates[0] == date(2018, 9, 6), (
            f"Expected Thursday fallback, got {week_36_dates[0]}"
        )

    def test_daily_returns_all_timestamps(self):
        # 中文说明
        # 按日调仓应返回每个可用的时间戳。
        """Daily cadence should return every available timestamp."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2020-01-01", "2020-01-31")
        for cadence in ("daily", "daily_close", "daily_ny_close"):
            result = resolve_rebalance_timestamps(ts, cadence)
            assert len(result) == len(ts), f"{cadence}: expected all {len(ts)} dates"

    def test_eight_hour_returns_all_timestamps(self):
        # 中文说明
        # 按 8 小时资金费率结算周期调仓应返回所有时间戳。
        """8-hour funding cadence should return all timestamps."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        dates = pl.datetime_range(
            datetime(2020, 1, 1),
            datetime(2020, 1, 31),
            interval="8h",
            eager=True,
        )
        result = resolve_rebalance_timestamps(dates, "8_hour_funding_aligned")
        assert len(result) == len(dates.unique())

    def test_empty_series(self):
        # 中文说明
        # 输入为空时应返回空输出。
        """Empty input should return empty output."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = pl.Series("ts", [], dtype=pl.Datetime("us"))
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")
        assert len(result) == 0


# ---------------------------------------------------------------------------
# 执行延迟映射测试
# ---------------------------------------------------------------------------


class TestExecutionDelayMapping:
    # 中文说明
    # 测试执行延迟 -> ExecutionMode 的显式映射。
    """Test explicit execution delay -> ExecutionMode mapping."""

    def test_next_bar_open_maps_to_next_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("NEXT_BAR_OPEN") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("next_bar_open") == ExecutionMode.NEXT_BAR

    def test_monday_open_maps_to_next_bar(self):
        # 中文说明
        # 回归测试：monday_open 绝不能落入 SAME_BAR 分支。
        """Regression: monday_open must NOT fall through to SAME_BAR."""
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("MONDAY_OPEN") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("monday_open") == ExecutionMode.NEXT_BAR

    def test_next_session_close_maps_to_next_bar(self):
        # 中文说明
        # 回归测试：sp500_options 的标记不能进入静默回退分支。
        #
        # `build_resolved_backtest_config` 通过
        # `.get(fill_timing, "next_bar")` 解析无法识别的标记，即使从未声明该标记，
        # 也会得到正确的模式。此处的断言验证的是显式声明的映射路径。
        """Regression: sp500_options' token must not reach the silent fallback.

        `build_resolved_backtest_config` resolves an unrecognised token through
        `.get(fill_timing, "next_bar")`, which yields the right mode without the
        token ever being declared. This asserts the declared path.
        """
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("NEXT_SESSION_CLOSE") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("next_session_close") == ExecutionMode.NEXT_BAR

    def test_1_bar_maps_to_next_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("1_BAR") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("1_bar") == ExecutionMode.NEXT_BAR

    def test_at_funding_timestamp_maps_to_same_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("AT_FUNDING_TIMESTAMP") == ExecutionMode.SAME_BAR

    def test_unknown_token_raises_value_error(self):
        # 中文说明
        # 遇到未知的执行延迟必须抛出异常，不能静默降级。
        """Unknown execution delay must raise, not silently degrade."""
        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        with pytest.raises(ValueError, match="Unknown execution delay"):
            _resolve_execution_mode("SOME_RANDOM_TOKEN")


# ---------------------------------------------------------------------------
# 向量化抽样测试
# ---------------------------------------------------------------------------


class TestThinToRebalanceDates:
    # 中文说明
    # 测试向量化抽样是否使用按日历确定的调仓时间表。
    """Test that vectorized thinning uses calendar-aware schedule."""

    def test_weekly_friday_keeps_fridays_not_every_5th(self):
        # 中文说明
        # 回归测试：sp500_options 的 weekly_friday 必须保留日历上实际为周五的日期。
        """Regression: sp500_options weekly_friday must keep actual Fridays."""
        from case_studies.utils.backtest_loaders import thin_to_rebalance_dates

        dates = _make_weekday_series("2020-01-01", "2020-02-28")

        preds = pl.DataFrame(
            {
                "timestamp": dates,
                "symbol": ["SPY"] * len(dates),
                "y_score": [0.1] * len(dates),
                "y_true": [0.01] * len(dates),
            }
        )

        # fwd_ret_5d 采用 weekly_friday 调仓时间表：step=1（预测期限 5d <= 调仓间隔 7d）
        result = thin_to_rebalance_dates(preds, cadence="weekly_friday", step=1)

        unique_dates = result["timestamp"].unique().sort()
        # 排除最后一个日期（该日期所在的周可能不完整）
        for dt in unique_dates.to_list()[:-1]:
            assert dt.weekday() in (3, 4), f"Expected Thu/Fri, got {dt} (weekday={dt.weekday()})"

    def test_monthly_month_end_keeps_month_ends(self):
        # 中文说明
        # 回归测试：ETF 的 monthly_month_end 必须保留每月实际的最后一个交易日。
        """Regression: ETFs monthly_month_end must keep actual month-end sessions."""
        from case_studies.utils.backtest_loaders import thin_to_rebalance_dates

        dates = _make_weekday_series("2016-01-01", "2016-06-30")
        all_dates = dates.to_list()

        preds = pl.DataFrame(
            {
                "timestamp": dates,
                "symbol": ["SPY"] * len(dates),
                "y_score": [0.1] * len(dates),
                "y_true": [0.01] * len(dates),
            }
        )

        # fwd_ret_21d 采用 monthly_month_end 调仓时间表：step=1（预测期限 21d <= 调仓间隔 30d）
        result = thin_to_rebalance_dates(preds, cadence="monthly_month_end", step=1)

        unique_dates = result["timestamp"].unique().sort()
        assert 5 <= len(unique_dates) <= 6

        for dt in unique_dates.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.year == year and d.month == month and d > dt]
            assert len(later) == 0, f"{dt} is not the last trading day of {year}-{month:02d}"


# ---------------------------------------------------------------------------
# 查找调仓步长（在各案例的 setup.yaml 中声明）
# ---------------------------------------------------------------------------


class TestGetRebalanceStep:
    # 中文说明
    # 验证是否从 setup.yaml 读取每个标签的抽样步长。
    #
    # 这取代了旧的正则表达式实现。对于任何不含“数字加单位”标记的标签
    # （例如 ``ret_to_expiry``），旧实现都会在没有提示的情况下返回 step=1，
    # 导致持仓批次重叠的策略算出的夏普比率虚高至应有值的 4-5×。
    #
    # 现在，步长是设计时确定的常量，声明在各案例 setup.yaml 的
    # ``labels.rebalance_step`` 下。
    """Verify that per-label thinning steps are read from setup.yaml.

    Replaces the legacy regex-based implementation which silently returned
    step=1 for any label without a digit-unit token (e.g., ``ret_to_expiry``),
    producing 4-5× inflated Sharpe for overlapping-cohort strategies.

    The step is now a design-time constant declared under
    ``labels.rebalance_step`` in each case study's setup.yaml.
    """

    def test_sp500_options_ret_to_expiry_is_5(self):
        # 中文说明
        # 回归测试：对于 ret_to_expiry，必须每 5 个 weekly_friday 持仓批次保留一个。
        #
        # 距到期 30 天，调仓间隔为 7 天 -> ceil(30/7) = 5。修复前，
        # 这里会在没有提示的情况下返回 1（导致 5 个重叠的持仓批次被重复计算）。
        """Regression: ret_to_expiry must thin weekly_friday cohorts by 5.

        30-day DTE on a 7-day schedule -> ceil(30/7) = 5. Pre-fix this
        silently returned 1 (overlapping 5-cohort double-counting).
        """
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("sp500_options", "ret_to_expiry") == 5

    def test_cme_fwd_ret_21d_is_3(self):
        # 中文说明
        # cme_futures 的 fwd_ret_21d 采用 weekly_friday 调仓频率 -> ceil(21/7) = 3。
        """cme_futures fwd_ret_21d on weekly_friday -> ceil(21/7) = 3."""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("cme_futures", "fwd_ret_21d") == 3

    def test_us_firm_fwd_ret_1m_is_1(self):
        # 中文说明
        # 月度标签采用月度调仓时间表 -> step=1。
        """Monthly label on monthly schedule -> step=1."""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("us_firm_characteristics", "fwd_ret_1m") == 1

    def test_nasdaq100_trades_each_label_on_its_own_horizon(self):
        # 中文说明
        # 每个标签声明的调仓间隔都等于其预测期限，因此一个调仓间隔就是一个持有期。
        #
        # 这些步长按 `ceil(horizon / cadence)` 计算，结果都是 1，因为现在的调仓间隔
        # 因标签而异，不再统一默认为十五分钟。变化的是每个时间间隔的含义，
        # 计算方法并没有变：`resolve_rebalance_timestamps` 现在根据声明的调仓频率
        # 生成时间表，而原先会原样返回面板数据，
        # 这份面板每分钟都有一条记录。
        """Each label declares a cadence equal to its horizon, so one slot is one holding.

        These steps read as `ceil(horizon / cadence)` and are all 1 because the cadence now
        varies per label rather than being a single fifteen-minute default. What changed is
        not the arithmetic but what a slot is: `resolve_rebalance_timestamps` builds the
        schedule from the declared cadence instead of returning the panel unchanged, and
        this panel carries every minute.
        """
        from case_studies.utils.backtest_loaders import get_backtest_config, get_rebalance_step

        config = get_backtest_config("nasdaq100_microstructure")
        expected = {
            "fwd_ret_5m": "5_minute",
            "fwd_ret_15m": "15_minute",
            "fwd_dir_15m": "15_minute",
            "fwd_ret_60m": "60_minute",
        }
        for label, cadence in expected.items():
            assert config.cadence_for(label) == cadence, label
            assert get_rebalance_step("nasdaq100_microstructure", label) == 1, label

    def test_nasdaq100_fwd_ret_5m_is_not_read_as_five_months(self):
        # 中文说明
        # 回归测试：`(5, m)` 曾被解析为 5 个月，导致步长接近 10,000。
        #
        # 使用分钟时间网格后，步长从 1 变为 5。此测试确保步长的数量级正确，
        # 因为将分钟误读为月会导致数量级错误。
        """Regression: `(5, m)` once parsed as 5 MONTHS, giving a step near 10,000.

        The value moved from 1 to 5 with the minute grid; what this pins is the order of
        magnitude, which is what the months misreading destroyed.
        """
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("nasdaq100_microstructure", "fwd_ret_5m") < 60

    def test_crypto_fwd_ret_24h_is_3(self):
        # 中文说明
        # 加密货币的 24h 标签采用 8h 调仓时间表 -> ceil(24/8) = 3。
        """crypto 24h label on 8h schedule -> ceil(24/8) = 3."""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("crypto_perps_funding", "fwd_ret_24h") == 3

    def test_unknown_label_raises(self):
        # 中文说明
        # 遇到未知标签时必须抛出 KeyError，并在错误信息中指明 setup.yaml。
        """Unknown label must raise KeyError pointing at setup.yaml."""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        with pytest.raises(KeyError, match="rebalance_step"):
            get_rebalance_step("sp500_options", "fwd_ret_unknown_label")


# ---------------------------------------------------------------------------
# 集成测试：检查日期是否属于引擎的调仓日期集合
# ---------------------------------------------------------------------------


class TestEngineScheduleIntegration:
    # 中文说明
    # 验证引擎执行路径是否构建了正确的调仓日期集合。
    """Verify the engine path builds correct schedule sets."""

    def test_etf_monthly_schedule_matches_month_ends(self):
        # 中文说明
        # ETF 回测应在每月实际的最后一个交易日调仓。
        """ETF backtest should rebalance on actual month-end sessions."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        dates = _make_weekday_series("2015-12-01", "2016-04-30")
        schedule = resolve_rebalance_timestamps(dates, "monthly_month_end")
        all_dates = dates.to_list()

        for dt in schedule.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.month == month and d.year == year and d > dt]
            assert len(later) == 0, f"Rebalance {dt} is not month-end: later dates {later[:3]}"

    def test_cme_weekly_schedule_matches_fridays(self):
        # 中文说明
        # CME 回测应在周五交易时段调仓。
        """CME backtest should rebalance on Friday sessions."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        dates = _make_weekday_series("2018-08-01", "2018-10-26")  # 结束日期为周五
        schedule = resolve_rebalance_timestamps(dates, "weekly_friday_close")

        for dt in schedule.to_list():
            assert dt.weekday() == 4, (
                f"CME rebalance {dt} should be Friday, got weekday={dt.weekday()}"
            )
