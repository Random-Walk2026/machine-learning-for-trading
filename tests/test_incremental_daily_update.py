# 中文说明
# 获取日线数据时，截止日期应排除尚未结束的交易时段。
#
# `02_financial_data_universe/18_data_management` 和 `19_incremental_updates`
# 都曾调用 `DataManager.update(..., provider="yahoo")`，从最后一根已存储的日线一直取到
# `datetime.now(UTC)`。对于交易所当地的当前日期，Yahoo 会返回一行数据，其中成交量不断累积，
# 开盘价、最高价、最低价和收盘价均为空，直到收盘数小时后日线才汇总完成。
# ml4t-data 的数据提供器遇到这一行就会抛出异常：
#
#     DataValidationError: yahoo: Column 'open' contains 1 null values
#
# 这既不是数据供应商某天偶发的不稳定现象，也与 CI 环境无关。这一行在纽约时间 16:00 收盘时出现，
# 并保持这一状态，直到大约六小时后日线汇总完成。在 2026-09-02 和 2026-09-03 这两天，
# `ch02-03` 作业凡是在 02:53Z 至 20:29Z 之间启动的，次次通过；
# 凡是在 23:55Z 至 02:21Z 之间启动的，次次失败。
# 身在欧洲的读者每天早晨都会遇到这个问题。
#
# 修复方法是使用 `utils.downloading.last_complete_daily_bar` 给出的截止日期。
# 这里在不联网的情况下测试这条规则，这样一旦规则失效，测试就能发现，
# 不必等到实际访问数据供应商时才暴露问题。
"""The bound that keeps a daily fetch off the session in progress.

`02_financial_data_universe/18_data_management` and `19_incremental_updates`
both called `DataManager.update(..., provider="yahoo")`, which fetches from the
last stored bar to `datetime.now(UTC)`. Yahoo returns the current exchange date
as a row with accumulating volume and null open/high/low/close until it
consolidates hours after the close, and ml4t-data's provider raises on it:

    DataValidationError: yahoo: Column 'open' contains 1 null values

That is not vendor flakiness on one day and it is not a property of CI. The row
appears at the 16:00 New York close and stays until the daily bar consolidates
some six hours later: across 2026-09-02 and 2026-09-03 the `ch02-03` job was
green on every run started between 02:53Z and 20:29Z and red on every run
started between 23:55Z and 02:21Z. A reader in Europe meets it every morning.

The fix is the bound in `utils.downloading.last_complete_daily_bar`, exercised
here without a network so the rule can fail in a test rather than only against a
live vendor.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest
from ml4t.data.core.exceptions import DataValidationError, NetworkError

from utils.downloading import last_complete_daily_bar, update_through_last_complete_bar

UTC = dt.UTC


def _bars(dates: list[str], close: float = 100.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [dt.datetime.fromisoformat(d).replace(tzinfo=UTC) for d in dates],
            "symbol": ["AAPL"] * len(dates),
            "open": [close] * len(dates),
            "high": [close] * len(dates),
            "low": [close] * len(dates),
            "close": [close] * len(dates),
            "volume": [1_000.0] * len(dates),
        }
    )


class FakeStorage:
    # 中文说明
    # 仅实现 HiveStorage 在这里所需的功能：用一个键读回先前写入的数据。
    """Just enough of HiveStorage: one key, read back what was written."""

    def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
        self.frames = frames
        self.writes: list[tuple[str, dict | None]] = []

    def read(self, key: str) -> pl.LazyFrame:
        return self.frames.get(key, pl.DataFrame()).lazy()

    def write(self, data, key, metadata=None, *, preserve_metadata=False):
        self.frames[key] = data
        self.writes.append((key, metadata))


class FakeManager:
    # 中文说明
    # 记录请求的时间窗口，并返回覆盖该窗口的日线。
    #
    # 只要窗口的截止日期为 ``refuse_through`` 指定的日期或更晚，就会抛出异常，
    # 模拟供应商尚未发布最后一根日线时数据提供器的行为：
    # `FetchManager.fetch_raw` 重新抛出一个普通的 `Exception`，
    # 其 `__cause__` 为原来的 `DataValidationError`。
    """Records the window it was asked for and returns bars covering it.

    ``refuse_through`` makes every window ending on or after that date raise the
    way the provider does when the vendor has not published the last bar:
    `FetchManager.fetch_raw` re-raises as a bare `Exception` with the
    `DataValidationError` on `__cause__`.
    """

    def __init__(
        self,
        response: pl.DataFrame | None = None,
        refuse_through: dt.date | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.response = response if response is not None else _bars([])
        self.refuse_through = refuse_through
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    def fetch(self, symbol, start, end, provider=None):
        self.calls.append((symbol, start, end))
        if self.error is not None:
            raise self.error
        if self.refuse_through and dt.date.fromisoformat(end) >= self.refuse_through:
            cause = DataValidationError("yahoo", "Column 'open' contains 1 null values")
            raise Exception(f"Failed to fetch data for {symbol}: {cause}") from cause
        return self.response


# --- 截止日期 ---------------------------------------------------------------


def test_the_bound_is_the_date_before_the_current_exchange_date() -> None:
    now = dt.datetime(2026, 9, 3, 14, 0, tzinfo=UTC)  # 纽约时间 10:00，交易时段内
    assert last_complete_daily_bar(now) == dt.date(2026, 9, 2)


def test_the_bound_is_taken_in_exchange_time_not_utc() -> None:
    # 中文说明
    # 报出此次故障的 CI 运行时间戳。
    #
    # 2026-09-04T02:02Z 对应纽约当地时间 2026-09-03 22:02。如果按 UTC 日期推算，
    # 截止日期会是 2026-09-03，而 Yahoo 当时尚未完成该交易日的日线汇总，
    # 触发异常的正是这个交易日。
    """The timestamp of the CI run that reported the failure.

    2026-09-04T02:02Z is 22:02 on 2026-09-03 in New York. A bound derived from
    the UTC date would be 2026-09-03 - the session Yahoo had not consolidated,
    and the one that raised.
    """
    now = dt.datetime(2026, 9, 4, 2, 2, tzinfo=UTC)
    assert now.date() - dt.timedelta(days=1) == dt.date(2026, 9, 3)
    assert last_complete_daily_bar(now) == dt.date(2026, 9, 2)


def test_the_bound_never_reaches_the_current_exchange_date() -> None:
    from zoneinfo import ZoneInfo

    for hour in range(24):
        now = dt.datetime(2026, 9, 3, hour, 30, tzinfo=UTC)
        exchange_today = now.astimezone(ZoneInfo("America/New_York")).date()
        assert last_complete_daily_bar(now) < exchange_today


# --- 更新 --------------------------------------------------------------


def test_the_fetch_window_stops_at_the_bound() -> None:
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-20", "2026-08-21"])})
    manager = FakeManager(_bars(["2026-08-24"]))

    update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 8, 25)
    )

    (_, start, end) = manager.calls[0]
    assert end == "2026-08-25"
    assert start == "2026-08-14", "the lookback overlap is refetched, not skipped"


def test_new_bars_are_appended_and_the_row_count_returned() -> None:
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-20", "2026-08-21"])})
    manager = FakeManager(_bars(["2026-08-24", "2026-08-25"]))

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 8, 25)
    )

    assert rows == 4
    stored = storage.frames["equities/daily/AAPL"]
    assert stored["timestamp"].is_sorted()
    assert stored.height == 4


def test_a_bar_the_vendor_revised_replaces_the_stored_one() -> None:
    # 中文说明
    # 回溯窗口保留重叠区间正是为了纳入修订。若出现重复的时间戳，就说明程序有误。
    """The lookback overlap exists for this; a duplicate timestamp would be a bug."""
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-20", "2026-08-21"], close=100.0)})
    manager = FakeManager(_bars(["2026-08-21", "2026-08-24"], close=222.0))

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 8, 25)
    )

    stored = storage.frames["equities/daily/AAPL"]
    assert rows == 3
    revised = stored.filter(pl.col("timestamp") == dt.datetime(2026, 8, 21, tzinfo=UTC))
    assert revised["close"].item() == 222.0


def test_the_written_metadata_describes_the_merged_panel_not_the_load() -> None:
    # 中文说明
    # 所有描述数据时间或内容的字段都要更新，不仅是起止日期。
    #
    # `preserve_metadata=True` 会保留初次加载时的元数据块，因此这里遗漏的字段仍会描述初次加载的数据。
    # `18_data_management` 会打印 `last_updated`，而 `data_range` 与
    # `end_date` 互相矛盾，比两个字段都没有更糟。
    """Every field that says when or what, not just the bounds.

    `preserve_metadata=True` keeps the load's block, so a field left out here still
    describes the initial load. `18_data_management` prints `last_updated`, and a
    `data_range` that disagrees with `end_date` is worse than neither.
    """
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-20"])})
    manager = FakeManager(_bars(["2026-08-24"]))
    before = dt.datetime.now(UTC)

    update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 8, 25)
    )

    (_, metadata) = storage.writes[0]
    assert str(metadata["start_date"]).startswith("2026-08-20")
    assert str(metadata["end_date"]).startswith("2026-08-24")
    assert metadata["data_range"]["start"].startswith("2026-08-20")
    assert metadata["data_range"]["end"].startswith("2026-08-24")
    assert metadata["last_updated"] is None, "cleared so the commit's own stamp wins"
    stale_check = dt.datetime.fromisoformat(metadata["attributes"]["last_update"])
    assert stale_check.astimezone(UTC) >= before, (
        "BulkManager.find_stale_symbols reads attributes.last_update and calls a "
        "symbol with an old one stale"
    )


def test_a_store_already_past_the_bound_fetches_nothing() -> None:
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-20", "2026-08-21"])})
    manager = FakeManager()

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", lookback_days=0, through=dt.date(2026, 8, 20)
    )

    assert rows == 2
    assert manager.calls == [], "no window is left to ask for"


def test_an_empty_store_says_to_load_first() -> None:
    storage = FakeStorage({})
    with pytest.raises(ValueError, match="load it before updating"):
        update_through_last_complete_bar(FakeManager(), storage, "AAPL", provider="yahoo")


def test_the_refreshed_metadata_survives_a_real_storage_round_trip(tmp_path) -> None:
    # 中文说明
    # 模拟存储只记录传入的字典。只有通过真实后端，才能知道实际读到的内容。
    #
    # `HiveStorage.write` 自行计算 `last_updated`，并在
    # `preserve_metadata=True` 时合并传入的元数据块，覆盖初次加载时的同名自定义字段。
    # 因此，传入的 `last_updated` 能否通过 `DataManager.get_metadata()` 读到，
    # 由后端的规则决定，本模块并不控制。如果只对字典做断言，
    # 即使后端忽略了传入的值，测试也会通过。
    """The fake records the dict; only the real backend says what a reader gets.

    `HiveStorage.write` computes `last_updated` itself and, under
    `preserve_metadata=True`, merges the supplied block over the load's custom
    fields - so whether a supplied `last_updated` reaches
    `DataManager.get_metadata()` is the backend's rule, not this module's, and
    asserting the dict alone would pass even if the backend ignored it.
    """
    pytest.importorskip("ml4t.data")
    from ml4t.data import DataManager
    from ml4t.data.storage import HiveStorage
    from ml4t.data.storage.backend import StorageConfig

    storage = HiveStorage(config=StorageConfig(base_path=tmp_path, compression="zstd"))
    manager = DataManager(storage=storage)
    key = "equities/daily/AAPL"
    loaded = _bars(["2026-08-20", "2026-08-21"])
    storage.write(
        loaded,
        key,
        metadata={
            "start_date": "2026-08-20 00:00:00+00:00",
            "end_date": "2026-08-21 00:00:00+00:00",
            "data_range": {
                "start": "2026-08-20 00:00:00+00:00",
                "end": "2026-08-21 00:00:00+00:00",
            },
            "last_updated": "2020-01-01 00:00:00+00:00",
            "attributes": {"last_update": "2020-01-01T00:00:00"},
        },
    )

    rows = update_through_last_complete_bar(
        FakeManager(_bars(["2026-08-24"])),
        storage,
        "AAPL",
        provider="yahoo",
        through=dt.date(2026, 8, 25),
    )

    meta = manager.get_metadata("AAPL")
    assert rows == 3
    assert meta["row_count"] == 3
    assert str(meta["end_date"]).startswith("2026-08-24")
    assert meta["data_range"]["end"].startswith("2026-08-24")
    assert not str(meta["last_updated"]).startswith("2020-01-01"), (
        "last_updated still carries the value the load wrote"
    )
    # 这里验证嵌套字段所支持的行为，而非字段本身。
    assert manager._bulk_manager.get_stale_symbols(max_age_days=1) == [], (
        "the symbol is still reported stale after an update that just wrote it"
    )


# --- 窗口终点要通过尝试确定，不能直接算出 ----------------------------


def test_the_window_retreats_until_the_vendor_publishes_a_complete_bar() -> None:
    # 中文说明
    # 于 2026-09-04T04:20Z 在 Yahoo 实测，AAPL 在 2026-09-03 的日线
    #
    # 在收盘八个半小时后仍为 `NaN, NaN, NaN, NaN, 37197362`，
    # 而将同一窗口的截止日期改为 2026-09-02 后，各列数据都正常。
    # 占位行通常会在数小时内补全，这次却没有。
    # 单凭日期无法区分这两种情况。
    """Measured on Yahoo, 2026-09-04T04:20Z: the 2026-09-03 AAPL daily bar was

    still `NaN, NaN, NaN, NaN, 37197362` eight and a half hours after the close,
    while the same window ending 2026-09-02 was clean on every column. The
    placeholder usually resolves within hours and here it did not, and nothing in
    a date distinguishes the two cases.
    """
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-28"])})
    manager = FakeManager(_bars(["2026-09-02"]), refuse_through=dt.date(2026, 9, 3))

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 9, 3)
    )

    assert [end for _, _, end in manager.calls] == ["2026-09-03", "2026-09-02"]
    assert rows == 2


def test_a_refusal_that_survives_every_candidate_is_raised_as_first_seen() -> None:
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-01"])})
    manager = FakeManager(refuse_through=dt.date(1900, 1, 1))

    with pytest.raises(Exception, match="Column 'open' contains 1 null values"):
        update_through_last_complete_bar(
            manager,
            storage,
            "AAPL",
            provider="yahoo",
            through=dt.date(2026, 9, 3),
            max_retreat_days=2,
        )

    assert len(manager.calls) == 3, "the walk is bounded by max_retreat_days"


def test_a_failure_that_is_not_a_refusal_is_raised_at_once() -> None:
    # 中文说明
    # 缩短窗口无法解决网络错误或证券代码未知的问题。
    """A shorter window is no answer to a network error or an unknown symbol."""
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-28"])})
    manager = FakeManager(error=NetworkError("yahoo", "connection reset"))

    with pytest.raises(NetworkError):
        update_through_last_complete_bar(
            manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 9, 3)
        )

    assert len(manager.calls) == 1, "no retreat on an error the vendor did not refuse"


def test_the_walk_stops_where_it_stops_adding_bars() -> None:
    # 中文说明
    # 如果供应商在窗口*内部*提供了错误的数据行，就必须抛出异常，不能跳过该行。
    #
    # 如果把截止日期退到该行之前，虽然能找到通过校验的窗口，合并时却不会给面板增加任何新数据，
    # 随后写入的元数据还会把面板标记为最新。这样一来，实际什么也没更新，
    # 看起来却更新成功了。因此，回退到最后一根已存储的日线就要停止，
    # 并保留原先的拒绝异常。
    """A row the vendor has wrong *inside* the window must be raised, not stepped over.

    Retreating past it would find a window that validates, merge nothing the panel
    did not already carry, and then write metadata saying the panel is current -
    a silent no-op dressed as a successful update. So the walk stops at the last
    stored bar and the refusal stands.
    """
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-28", "2026-08-31"])})
    manager = FakeManager(refuse_through=dt.date(2026, 8, 30))

    with pytest.raises(Exception, match="null values"):
        update_through_last_complete_bar(
            manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 9, 3)
        )

    assert [end for _, _, end in manager.calls] == [
        "2026-09-03",
        "2026-09-02",
        "2026-09-01",
    ], "the walk stops at 2026-08-31, the last bar already stored"
    assert storage.writes == [], "nothing is written when no window could extend the panel"


def test_a_store_that_already_reaches_the_newest_publishable_bar_fetches_nothing() -> None:
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-09-02", "2026-09-03"])})
    manager = FakeManager()

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 9, 3)
    )

    assert rows == 2
    assert manager.calls == []


def test_a_retreat_that_returns_no_newer_bar_raises_rather_than_writing() -> None:
    # 中文说明
    # 仅凭截止日期无法识别的周末情形。
    #
    # 已存储的数据截至星期五 2026-08-28，而供应商在星期一 2026-08-31 的数据有误。
    # 星期日 2026-08-30 晚于最后一个已存储日期，因此只检查日期会接受这个窗口。
    # 然而，该窗口没有返回星期五之后的数据。如果接受它，
    # 就会跳过星期一的错误数据，还把面板标记为最新。
    """The weekend case a date bound cannot see.

    Storage ends Friday 2026-08-28 and the vendor has 2026-08-31, the Monday,
    wrong. Sunday 2026-08-30 is later than the last stored date, so a date bound
    accepts it - and the window returns nothing past Friday, so accepting it would
    step over the bad Monday and stamp the panel as current.
    """
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-27", "2026-08-28"])})
    manager = FakeManager(_bars(["2026-08-27", "2026-08-28"]), refuse_through=dt.date(2026, 8, 31))

    with pytest.raises(Exception, match="null values"):
        update_through_last_complete_bar(
            manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 9, 1)
        )

    assert [end for _, _, end in manager.calls] == [
        "2026-09-01",
        "2026-08-31",
        "2026-08-30",
    ], "the Sunday window validates and carries nothing past Friday, so it is not an answer"
    assert storage.writes == []


def test_a_vendor_with_nothing_changed_and_no_refusal_writes_nothing() -> None:
    # 中文说明
    # 周末没有数据变化并不表示更新失败，只是这次更新没有需要写入的改动。
    """A quiet weekend is not a failure; it is an update with nothing to apply."""
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-27", "2026-08-28"])})
    manager = FakeManager(_bars(["2026-08-27", "2026-08-28"]))

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 8, 30)
    )

    assert rows == 2
    assert storage.writes == []


def test_a_revision_with_no_newer_bar_is_still_merged() -> None:
    # 中文说明
    # 回溯窗口保留重叠区间正是为了处理这种情况，而且这里没有请求遭到拒绝。
    #
    # 如果周末取回了修正后的星期五收盘价，即使没有更晚的数据，
    # 这也是一次修订，窗口并非为空。
    """The lookback overlap exists for exactly this, and no refusal is in the way.

    A weekend fetch that carries a corrected Friday close and nothing newer is a
    revision, not an empty window.
    """
    storage = FakeStorage({"equities/daily/AAPL": _bars(["2026-08-27", "2026-08-28"], close=100.0)})
    manager = FakeManager(_bars(["2026-08-27", "2026-08-28"], close=222.0))

    rows = update_through_last_complete_bar(
        manager, storage, "AAPL", provider="yahoo", through=dt.date(2026, 8, 30)
    )

    stored = storage.frames["equities/daily/AAPL"]
    assert rows == 2
    assert stored["close"].to_list() == [222.0, 222.0]
    assert len(storage.writes) == 1
