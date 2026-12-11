# 中文说明
# ``data/equities/loader.py`` 按交易所日历筛选常规交易时段。
#
# 固定采用 09:30-16:00 这一时段，每年有 250 个交易日是对的，但有两天会出错：
# 感恩节次日和平安夜，NYSE 和 NASDAQ 都在美国东部时间 13:00 收盘，
# 而这些日期午后的成交记录过去却被当作普通 K 线传入了所有下游笔记本。
# `nasdaq100_microstructure` 在阶段 01 至 04 通过该加载器读取数据。
#
# 这里的 K 线是专门构造的，并非从存档中抽样，因此测试可以直接设定所要检查的情形：
# 半日交易、全日交易和节假日，无需依赖存档。
"""The regular-hours filter in ``data/equities/loader.py`` follows the exchange calendar.

A fixed 09:30-16:00 clock bound is right on 250 sessions a year and wrong on two:
NYSE and NASDAQ close at 13:00 ET the day after Thanksgiving and on Christmas Eve, and
the afternoon prints on those dates entered every downstream notebook as ordinary bars.
`nasdaq100_microstructure` reads this loader at stages 01 through 04.

The bars here are constructed rather than sampled, so the test states the shape it is
about - a half day, a full day, a holiday - instead of depending on the archive.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from data.equities.loader import _exchange_sessions, _filter_to_exchange_sessions

HALF_DAYS = [dt.date(2020, 11, 27), dt.date(2020, 12, 24)]
FULL_DAY = dt.date(2020, 11, 25)
HOLIDAY = dt.date(2020, 11, 26)  # 感恩节


def _bars(dates: list[dt.date]) -> pl.LazyFrame:
    # 中文说明
    # 在每个指定日期，从 09:00 至 16:45 每隔 15 分钟生成一根 K 线。
    """One bar every 15 minutes from 09:00 to 16:45 on each date."""
    rows = []
    for date in dates:
        stamp = dt.datetime.combine(date, dt.time(9, 0))
        while stamp.time() <= dt.time(16, 45):
            rows.append({"timestamp": stamp, "symbol": "AAPL", "close": 1.0})
            stamp += dt.timedelta(minutes=15)
    return pl.DataFrame(rows).lazy()


def _kept(dates: list[dt.date]) -> pl.DataFrame:
    return _filter_to_exchange_sessions(_bars(dates)).collect()


class TestSessionBounds:
    def test_a_full_session_runs_to_the_close(self):
        kept = _kept([FULL_DAY])

        assert kept["timestamp"].min().time() == dt.time(9, 30)
        assert kept["timestamp"].max().time() == dt.time(15, 45)

    @pytest.mark.parametrize("half_day", HALF_DAYS)
    def test_an_early_close_ends_the_session(self, half_day: dt.date):
        kept = _kept([half_day])

        assert kept["timestamp"].min().time() == dt.time(9, 30)
        # 13:00 收盘，因此 12:45 的 K 线是交易时段内的最后一根。
        assert kept["timestamp"].max().time() == dt.time(12, 45)
        assert kept.filter(pl.col("timestamp").dt.hour() >= 13).height == 0

    @pytest.mark.parametrize("half_day", HALF_DAYS)
    def test_a_clock_bound_would_keep_the_afternoon(self, half_day: dt.date):
        # 中文说明
        # 这里明确检验过滤器以往的行为，以便在恢复旧实现时让测试报错。
        """What the filter used to do, stated so a revert cannot pass quietly."""
        clock_bound = (
            _bars([half_day])
            .filter(
                (pl.col("timestamp").dt.hour() >= 10)
                | ((pl.col("timestamp").dt.hour() == 9) & (pl.col("timestamp").dt.minute() >= 30))
            )
            .filter(pl.col("timestamp").dt.hour() < 16)
            .collect()
        )

        after_close = clock_bound.filter(pl.col("timestamp").dt.hour() >= 13)
        assert after_close.height == 12, "the market was shut for these twelve bars"
        assert _kept([half_day]).height == clock_bound.height - 12

    def test_a_holiday_keeps_nothing(self):
        assert _kept([HOLIDAY]).height == 0

    def test_the_schema_is_unchanged(self):
        assert _kept([FULL_DAY]).columns == ["timestamp", "symbol", "close"]

    def test_only_the_early_closes_are_shortened(self):
        # 中文说明
        # 这项修复不能影响每年在 16:00 收盘的 250 个交易日。
        """The fix must not touch the 250 sessions a year that close at 16:00."""
        kept = _kept([FULL_DAY, *HALF_DAYS])
        last = (
            kept.group_by(pl.col("timestamp").dt.date().alias("date"))
            .agg(pl.col("timestamp").max().dt.time().alias("last"))
            .sort("date")
        )

        assert dict(zip(last["date"], last["last"], strict=True)) == {
            FULL_DAY: dt.time(15, 45),
            HALF_DAYS[0]: dt.time(12, 45),
            HALF_DAYS[1]: dt.time(12, 45),
        }


class TestThroughTheLoader:
    # 中文说明
    # 只有 `load_nasdaq100_bars` 仍然调用这个辅助函数，辅助函数才有实际作用。
    """The helper is only worth anything if `load_nasdaq100_bars` still calls it."""

    @pytest.fixture
    def archive(self, tmp_path, monkeypatch):
        # 中文说明
        # 按加载器扫描时所用的目录结构组织的分钟 K 线存档。
        """A minute-bar archive in the layout the loader scans."""
        rows = []
        for date in [FULL_DAY, HOLIDAY, *HALF_DAYS]:
            stamp = dt.datetime.combine(date, dt.time(9, 0))
            while stamp.time() <= dt.time(16, 45):
                rows.append(
                    {
                        "timestamp": stamp,
                        "symbol": "AAPL",
                        "date": date,
                        "first_trade_price": 100.0,
                        "high_trade_price": 101.0,
                        "low_trade_price": 99.0,
                        "last_trade_price": 100.5,
                        "volume": 1_000.0,
                        # 存档始终包含这个字段（AlgoSeek 的 `VolumeWeightPrice`），加载器也会
                        # 选取该列，因此缺少它的测试夹具已无法代表真实存档。
                        # 这里特意将其设为不同于其他所有价格的值，这样一来，
                        # 若测试把 vwap 与收盘价或某个成交价混淆，就会失败，
                        # 不会因数值碰巧相同而通过。
                        "vwap": 100.25,
                    }
                )
                stamp += dt.timedelta(minutes=15)

        partition = tmp_path / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020"
        partition.mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(partition / "part.parquet")

        from data.equities import loader

        monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)
        return loader

    def test_regular_hours_stops_at_the_early_close(self, archive):
        bars = archive.load_nasdaq100_bars(regular_hours=True)
        last = (
            bars.group_by(pl.col("timestamp").dt.date().alias("date"))
            .agg(pl.col("timestamp").max().dt.time().alias("last"))
            .sort("date")
        )

        assert dict(zip(last["date"], last["last"], strict=True)) == {
            FULL_DAY: dt.time(15, 45),
            HALF_DAYS[0]: dt.time(12, 45),
            HALF_DAYS[1]: dt.time(12, 45),
        }
        assert HOLIDAY not in last["date"].to_list()

    def test_regular_hours_false_keeps_everything(self, archive):
        bars = archive.load_nasdaq100_bars(regular_hours=False)

        assert bars["timestamp"].min().time() == dt.time(9, 0)
        assert bars["timestamp"].max().time() == dt.time(16, 45)
        assert bars["timestamp"].dt.date().n_unique() == 4


class TestTheSessionTable:
    def test_the_two_early_closes_are_the_only_ones_in_the_window(self):
        sessions = _exchange_sessions().filter(
            pl.col("session_date").is_between(dt.date(2020, 1, 1), dt.date(2021, 7, 1))
        )

        early = sessions.filter(pl.col("session_close").dt.hour() < 16)
        assert early["session_date"].to_list() == HALF_DAYS
        assert sessions.height == 378

    def test_open_and_close_are_naive_eastern(self):
        # 中文说明
        # 存档中的时间戳采用不带时区信息的美国东部时间，交易时段的起止时间也必须与之匹配。
        """The archive's timestamps are naive Eastern; the bounds have to match."""
        sessions = _exchange_sessions()
        full = sessions.filter(pl.col("session_date") == FULL_DAY)

        assert sessions.schema["session_open"] == pl.Datetime("us")
        assert full["session_open"][0].time() == dt.time(9, 30)
        assert full["session_close"][0].time() == dt.time(16, 0)
