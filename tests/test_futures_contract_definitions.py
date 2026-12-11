# 中文说明
# 验证 ``data/futures/market/databento_individual.py`` 中获取合约定义的步骤。
#
# ``06_futures_continuous`` 会读取 ``futures/market/contract_definitions.parquet``。在加入 ``--definitions`` 之前，仓库的任何步骤都不会生成该文件。此处在 ``get_range`` 和 ``get_cost`` 两个入口用测试替身模拟 Databento，因此运行测试无须密钥，也不会消耗额度。
"""The contract-definitions step of ``data/futures/market/databento_individual.py``.

``06_futures_continuous`` reads ``futures/market/contract_definitions.parquet``,
and until ``--definitions`` existed no step in the repo wrote it. Databento is
stubbed at ``get_range`` and ``get_cost``, so these run without a key or credits.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import data.download_all as da

SCRIPT = Path(da.__file__).parent / "futures" / "market" / "databento_individual.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("futures_individual_download", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


di = _load_module()

UTC = dt.UTC


def _record(symbol, instrument_class, expiration):
    return {
        "ts_recv": dt.datetime(2016, 1, 4, tzinfo=UTC),
        "rtype": 19,
        "instrument_id": abs(hash(symbol)) % 100_000,
        "symbol": symbol,
        "instrument_class": instrument_class,
        "expiration": expiration,
        "unit_of_measure_qty": 50.0,
        "min_price_increment": 0.25,
        "unit_of_measure": "IPNT",
    }


# 以下是 Databento 在其中两个快照日为 ES.FUT 列出的内容。2016 年列出了 2016 年 3 月合约、一份一年后仍挂牌的合约，以及一份日历价差合约。2017 年再次列出了那份仍挂牌的合约。2025 年列出了 2026 年 3 月合约，其交易代码与 2016 年 3 月合约相同。（译注：原文写的是“两个快照日”，但列举的快照涉及三个不同年份。）
SNAPSHOTS = {
    "2016-01-04": [
        _record("ESH6", "F", dt.datetime(2016, 3, 18, 13, 30, tzinfo=UTC)),
        _record("ESH7", "F", dt.datetime(2017, 3, 17, 13, 30, tzinfo=UTC)),
        _record("ESH6-ESM6", "S", dt.datetime(2016, 3, 18, 13, 30, tzinfo=UTC)),
    ],
    "2017-01-03": [
        _record("ESH7", "F", dt.datetime(2017, 3, 17, 13, 30, tzinfo=UTC)),
    ],
    "2025-01-02": [
        _record("ESH6", "F", dt.datetime(2026, 3, 20, 13, 30, tzinfo=UTC)),
    ],
}


class _FakeStore:
    def __init__(self, records):
        self._records = records

    def to_df(self):
        columns = list(_record("X", "F", None))
        return pd.DataFrame(self._records, columns=columns).set_index("ts_recv")


class _FakeClient:
    def __init__(self):
        self.timeseries = self
        self.metadata = self
        self.requests: list[tuple] = []

    def get_cost(self, dataset, symbols, schema, start, end, stype_in):
        return 0.001

    def get_range(self, dataset, symbols, schema, start, end, stype_in):
        assert schema == "definition"
        self.requests.append((tuple(symbols), start, end, stype_in))
        return _FakeStore(SNAPSHOTS.get(start, []))


def _config():
    return di.IndividualConfig.load(di.get_config_path())


def test_a_symbol_reused_a_decade_later_stays_two_contracts():
    # 中文说明
    # 若只按代码去重，就会只保留一个 ESH6，丢掉另一个十年对应的合约。
    """Deduplicating on symbol alone would keep one ESH6 and lose the other decade."""
    defs = di.download_definitions(_FakeClient(), _config(), ["ES"])

    esh6 = defs.filter(pl.col("symbol") == "ESH6").sort("expiration")
    assert esh6["expiration"].dt.year().to_list() == [2016, 2026]


def test_spreads_are_dropped_and_a_contract_seen_twice_is_one_row():
    defs = di.download_definitions(_FakeClient(), _config(), ["ES"])

    assert not defs["symbol"].str.contains("-").any()
    assert defs.filter(pl.col("symbol") == "ESH7").height == 1
    assert defs.height == 3


def test_every_yearly_snapshot_in_the_window_is_requested_once():
    client = _FakeClient()
    di.download_definitions(client, _config(), ["ES"])

    starts = [start for _, start, _, _ in client.requests]
    assert starts == di.snapshot_dates(_config())
    assert len(starts) == 10
    assert {(symbols, stype) for symbols, _, _, stype in client.requests} == {
        (("ES.FUT",), "parent")
    }


def test_the_cli_writes_the_file_the_notebook_reads(tmp_path, monkeypatch):
    # 中文说明
    # 06_futures_continuous 按此路径读取这些列，并筛选 ES。
    """06_futures_continuous reads this path and these columns, filtered to ES."""
    import databento

    monkeypatch.setenv("DATABENTO_API_KEY", "stub")
    monkeypatch.setattr(databento, "Historical", _FakeClient)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), "--definitions", "--product", "ES", "--force", "--data-dir", str(tmp_path)],
    )

    assert di.main() == 0

    written = pl.read_parquet(tmp_path / "futures" / "market" / "contract_definitions.parquet")
    assert written.columns == ["product", "symbol", "expiration", "multiplier", "tick_size", "unit"]
    es = written.filter(pl.col("product") == "ES")
    assert es.height == 3
    assert es.schema["expiration"] == pl.Datetime("ns", "UTC")


def test_no_outright_definitions_is_an_error_not_an_empty_file():
    client = _FakeClient()
    client.get_range = lambda **kw: _FakeStore(
        [_record("ESH6-ESM6", "S", dt.datetime(2016, 3, 18, tzinfo=UTC))]
    )

    with pytest.raises(SystemExit, match="No outright contract definitions"):
        di.download_definitions(client, _config(), ["ES"])


def _run_cli(tmp_path, monkeypatch, *args):
    import databento

    monkeypatch.setenv("DATABENTO_API_KEY", "stub")
    monkeypatch.setattr(databento, "Historical", _FakeClient)
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--definitions", *args, "--data-dir", str(tmp_path)]
    )
    return di.main()


def _defs_file(tmp_path):
    return tmp_path / "futures" / "market" / "contract_definitions.parquet"


def _write_existing(tmp_path, products):
    path = _defs_file(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "product": products,
            "symbol": [f"{p}F6" for p in products],
            "expiration": [dt.datetime(2016, 1, 20, tzinfo=UTC)] * len(products),
            "multiplier": [1000.0] * len(products),
            "tick_size": [0.01] * len(products),
            "unit": ["BBL"] * len(products),
        },
        schema_overrides={"expiration": pl.Datetime("ns", "UTC")},
    ).write_parquet(path)


def test_a_file_holding_other_products_does_not_skip_the_requested_one(tmp_path, monkeypatch):
    # 中文说明
    # 只有 CL 的合约定义文件不能算作已经包含 ES。
    """A definitions file with CL alone must not count as having ES."""
    _write_existing(tmp_path, ["CL"])

    monkeypatch.setattr(di, "databento_acknowledge", lambda _cost, force=False: True)

    assert _run_cli(tmp_path, monkeypatch, "--product", "ES", "--product", "CL") == 0

    written = pl.read_parquet(_defs_file(tmp_path))
    assert set(written["product"]) == {"CL", "ES"}
    assert written.filter(pl.col("product") == "ES").height == 3


def test_a_single_product_download_keeps_the_other_products(tmp_path, monkeypatch):
    # 中文说明
    # 强制更新 ES 时，必须替换 ES 的数据行，同时保留 CL 的数据行。
    """Forcing ES must replace ES's rows and leave CL's alone."""
    _write_existing(tmp_path, ["CL", "ES"])

    assert _run_cli(tmp_path, monkeypatch, "--product", "ES", "--force") == 0

    written = pl.read_parquet(_defs_file(tmp_path))
    assert written.filter(pl.col("product") == "CL")["symbol"].to_list() == ["CLF6"]
    assert written.filter(pl.col("product") == "ES").height == 3, "ES rows must be replaced"


@pytest.mark.parametrize(
    ("start", "end", "first"),
    [
        ("2020-02-01", "2020-12-31", ["2020-01-02"]),
        ("2016-01-01", "2016-12-31", ["2016-01-04"]),
        (
            "2011-01-01",
            "2016-06-30",
            ["2011-01-01", "2012-01-01", "2013-01-01", "2014-01-01", "2015-01-01", "2016-01-04"],
        ),
        ("2024-06-01", "2026-03-31", ["2024-01-02", "2025-01-02", "2026-01-01"]),
        ("2016-03-05", "2016-12-31", ["2016-01-04"]),
        ("2017-01-03", "2017-06-30", ["2017-01-03"]),
    ],
)
def test_a_window_is_covered_from_its_start(start, end, first):
    # 中文说明
    # 如果请求窗口位于两次年度快照之间，也必须取得窗口起始时生效的快照。
    """A window between yearly snapshots must still get the snapshot in force at its start."""
    config = _config()
    config.start, config.end = start, end

    assert di.snapshot_dates(config) == first


def test_an_off_schedule_day_is_requested_over_a_week_and_a_scheduled_one_over_a_day():
    # 中文说明
    # 1 月 1 日是假期，只请求这一天会得不到任何合约定义。
    """1 January is a holiday: a one-day request for it returns no definitions."""
    client = _FakeClient()
    config = _config()
    config.start, config.end = "2015-01-01", "2016-06-30"

    di.download_definitions(client, config, ["ES"])
    spans = {
        start: (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days
        for _, start, end, _ in client.requests
    }

    assert spans == {"2015-01-01": 7, "2016-01-04": 1}


def test_an_inverted_window_is_refused_before_any_request(tmp_path, monkeypatch):
    # 中文说明
    # 过去即使起始日期晚于结束日期，程序仍会选取并下载起始年份的快照。
    """A start after the end used to select the start year's snapshot and download it."""
    import databento

    monkeypatch.setenv("DATABENTO_API_KEY", "stub")
    monkeypatch.setattr(databento, "Historical", lambda: pytest.fail("a client was created"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--definitions",
            "--start-date",
            "2020-12-31",
            "--end-date",
            "2020-01-01",
            "--data-dir",
            str(tmp_path),
        ],
    )

    assert di.main() == 1
    assert not _defs_file(tmp_path).exists()
