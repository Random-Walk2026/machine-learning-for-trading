# 中文说明
# CME 期货下载器（``data/futures/market/download.py``）的回归测试。
#
# 这里的测试覆盖两类会影响读者的缺陷。两者都是一名学生在运行 ``uv run python data/futures/market/download.py`` 时遇到 ``422 symbology_invalid_request / None of the symbols could be
# resolved`` 后发现的。
#
# 1. **配置与数据可用范围** — 如果某个品种的 ``start`` 早于其 GLBX.MDP3 历史数据的实际起点，逐年估算费用时就会在没有数据的时间窗口内请求连续合约代码，DataBento 会以 422 拒绝请求。RTY（E-mini Russell 2000）于 2017-07-10 在 Globex 重新上市（此前在 ICE 交易）。LBR（木材期货）于 2022-08-08 上市，取代了已退市的随机长度木材期货 LBS。这两个品种的历史数据都无法追溯到原先设定的 2011 年。如果以后修改配置，将任一品种的起始日期提前到合约上市之前，这些测试就会失败。
#
# 2. **下载 + 更新往返测试** — 测试涵盖原始 DBN → 标准数据模式的转换、Hive 分区写入，以及增量合并与去重分支（对已有分区重新运行时，行数不能翻倍）。测试调用*实际的* ``download_full_product``，只用桩函数替换 DataBento 的 ``get_range``，因此结果确定且无需联网（无需 API 密钥，也不消耗额度）。
"""Regression tests for the CME futures downloader (``data/futures/market/download.py``).

Two classes of bug are pinned here, both reader-facing and both surfaced by a
student who hit ``422 symbology_invalid_request / None of the symbols could be
resolved`` on ``uv run python data/futures/market/download.py``:

1. **Config vs availability** — a product whose ``start`` predates its actual
   GLBX.MDP3 history makes the per-year cost estimator request continuous
   symbols over empty windows, which DataBento rejects with 422. RTY (E-mini
   Russell 2000) relisted on Globex 2017-07-10 (was on ICE before) and LBR
   (Lumber) launched 2022-08-08 (replaced the delisted Random Length Lumber
   LBS); neither has history back to the old 2011 start. These tests fail if a
   future edit walks either start date back before the contract existed.

2. **Download + update round-trip** — the raw-DBN → canonical-schema transform,
   the Hive partition write, and the incremental merge/dedup branch (re-running
   an existing partition must not double rows). Exercised against the *real*
   ``download_full_product`` with only DataBento's ``get_range`` stubbed, so it
   is deterministic and network-free (no API key, no credits).
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import polars as pl
import pytest

import data.download_all as da

DOWNLOAD_PY = Path(da.__file__).parent / "futures" / "market" / "download.py"
CONFIG_YAML = DOWNLOAD_PY.parent / "config.yaml"


def _load_download_module():
    # 中文说明
    # 将 ``futures/market/download.py``（不是包）作为模块加载。
    #
    # 在执行前将模块注册到 ``sys.modules``，以便其中的 ``@dataclass`` 定义在 Python 3.14 上能解析 ``__module__``。
    """Load ``futures/market/download.py`` (not a package) as a module.

    Registered in ``sys.modules`` before execution so its ``@dataclass``
    definitions can resolve ``__module__`` on Python 3.14.
    """
    spec = importlib.util.spec_from_file_location("futures_market_download", DOWNLOAD_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


dl = _load_download_module()


# ---------------------------------------------------------------------------
# 1. 配置中的起始日期不得早于合约在 GLBX 的历史数据起点
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("product", "earliest_allowed"),
    [
        ("RTY", "2017-07-01"),  # E-mini Russell 2000 于 2017-07-10 在 Globex 重新上市
        ("LBR", "2022-08-01"),  # 木材期货于 2022-08-08 上市（取代了 LBS）
    ],
)
def test_config_start_not_before_contract_existed(product, earliest_allowed):
    # 中文说明
    # RTY/LBR 的起始日期必须设在各自在 CME 上市之日或之后，绝不能改回 2011 年。
    #
    # 如果这里出现回归，读者就会再次遇到 422 合约代码解析错误。
    """RTY/LBR starts must stay at/after their CME launch, never back at 2011.

    A regression here re-introduces the 422 symbology error for readers.
    """
    config = dl.FuturesConfig.load(CONFIG_YAML)
    start = config.get_product_start(product)
    assert start >= earliest_allowed, (
        f"{product} start={start} predates its GLBX.MDP3 history (must be "
        f">= {earliest_allowed}); this re-creates the 422 symbology error."
    )


# ---------------------------------------------------------------------------
# 2. 下载 + 更新往返测试（用桩函数替换 get_range，无需联网）
# ---------------------------------------------------------------------------


class _FakeData:
    # 中文说明
    # 充当 DataBento 的 ``DBNStore``，测试只会用到 ``to_parquet``。
    """Stands in for a DataBento ``DBNStore``; only ``to_parquet`` is used."""

    def __init__(self, df: pl.DataFrame):
        self._df = df

    def to_parquet(self, path):
        self._df.write_parquet(path)


class _FakeClient:
    # 中文说明
    # 记录请求并返回合成的原始 DBN K 线，无需联网，也不消耗额度。
    """Records requests and returns synthetic RAW-DBN bars — no network/credits."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.cost_calls: list[tuple] = []
        self.cost_fails = False
        self.timeseries = self
        self.metadata = self

    def get_cost(self, dataset, symbols, schema, start, end, stype_in):
        if self.cost_fails:
            raise RuntimeError("metadata.get_cost unavailable")
        self.cost_calls.append((tuple(symbols), start, end, stype_in))
        return 1.0

    def get_range(self, dataset, symbols, schema, start, end, stype_in):
        self.calls.append((tuple(symbols), start, end, stype_in))
        base = dt.datetime.fromisoformat(start + "T23:00:00")
        rows = []
        for sym in symbols:  # 例如 "RTY.v.0"
            for h in range(2):
                rows.append(
                    dict(
                        ts_event=base + dt.timedelta(hours=h),
                        symbol=sym,
                        open=100.0 + h,
                        high=101.0 + h,
                        low=99.0 + h,
                        close=100.5 + h,
                        volume=1000 + h,
                        rtype=34,
                        publisher_id=1,
                        instrument_id=42,
                    )
                )
        df = pl.DataFrame(rows).with_columns(pl.col("ts_event").dt.cast_time_unit("ns"))
        return _FakeData(df)


@pytest.fixture
def stub_databento(monkeypatch):
    # 中文说明
    # 临时替换 ``databento.Historical``，让实际的下载器使用模拟客户端。
    """Patch ``databento.Historical`` so the real downloader uses the fake client."""
    import databento

    fake = _FakeClient()
    monkeypatch.setattr(databento, "Historical", lambda: fake)
    return fake


def test_new_download_writes_canonical_partition(tmp_path, stub_databento):
    # 中文说明
    # 首次下载时，按原始 DBN -> 标准数据模式的映射解析数据，并按 Hive 分区写入。
    """A fresh download parses raw DBN -> canonical schema and Hive-partitions it."""
    config = dl.FuturesConfig.load(CONFIG_YAML)
    rows, msg = dl.download_full_product("RTY", config, tmp_path, dry_run=False)

    # 连续合约查询使用了修正后的起始日期。
    assert stub_databento.calls[-1][1] == config.get_product_start("RTY") == "2017-07-01"
    assert stub_databento.calls[-1][3] == "continuous"

    # 3 个合约期限 x 每个期限 2 根合成 K 线 = 6 行，写入 year=2017 分区。
    part = dl.get_partition_path(tmp_path, "RTY", 2017)
    assert part.exists(), f"expected partition at {part}"
    df = pl.read_parquet(part)
    assert rows == df.height == 6
    # 标准数据模式：ts_event -> timestamp，从 symbol 提取 tenor，并用 product 标记品种。
    assert {"timestamp", "open", "high", "low", "close", "volume", "tenor", "product"} <= set(
        df.columns
    )
    assert sorted(df["tenor"].unique().to_list()) == [0, 1, 2]
    assert df["product"].unique().to_list() == ["RTY"]


def test_update_merges_without_duplicating(tmp_path, stub_databento):
    # 中文说明
    # 对已有分区重新运行时，必须合并数据并去重，不能让行数翻倍。
    """Re-running over an existing partition must merge/dedup, not double rows."""
    config = dl.FuturesConfig.load(CONFIG_YAML)
    part = dl.get_partition_path(tmp_path, "RTY", 2017)

    dl.download_full_product("RTY", config, tmp_path, dry_run=False)
    first = pl.read_parquet(part).height

    # 以相同参数运行第二次，测试与已有数据合并的分支。
    dl.download_full_product("RTY", config, tmp_path, dry_run=False)
    second = pl.read_parquet(part).height

    assert first == 6
    assert second == first, "incremental update duplicated rows instead of deduping"


def test_dry_run_writes_nothing(tmp_path, stub_databento):
    # 中文说明
    # ``--dry-run`` 不得调用 API，也不得写入分区。
    """``--dry-run`` must not touch the API or write partitions."""
    config = dl.FuturesConfig.load(CONFIG_YAML)
    rows, msg = dl.download_full_product("RTY", config, tmp_path, dry_run=True)
    assert rows == 0
    assert stub_databento.calls == []
    assert not dl.get_partition_path(tmp_path, "RTY", 2017).exists()


# ---------------------------------------------------------------------------
# 3. 费用估算必须与实际下载请求的范围完全一致
# ---------------------------------------------------------------------------


def test_estimate_covers_the_same_range_the_download_requests(tmp_path, stub_databento):
    # 中文说明
    # 费用估算和付费请求必须覆盖同一时间窗口。
    #
    # ``download_full_product`` 不接受年份列表，而是一次调用就重新请求该品种整个时间范围的数据。因此，只要本地已有该品种的部分数据，仅按*缺失*年份估算就会低估费用，``--max-cost`` 也就会放行实际费用高于核查金额的下载。
    """The estimate and the paid request must span the same window.

    ``download_full_product`` takes no year list: it re-requests the product's
    whole range in one call. An estimate built from the *missing* years alone
    therefore understates the bill whenever a product is partially present, and
    ``--max-cost`` would wave through a download costing more than it checked.
    """
    config = dl.FuturesConfig.load(CONFIG_YAML)

    dl.estimate_cost(config, ["RTY"])
    dl.download_full_product("RTY", config, tmp_path, dry_run=False)

    estimated = stub_databento.cost_calls[-1]
    requested = stub_databento.calls[-1]
    assert estimated == requested, (
        f"estimate covered {estimated[1]}..{estimated[2]} but the paid request "
        f"covered {requested[1]}..{requested[2]}"
    )


def test_unknown_cost_is_not_reported_as_free(stub_databento):
    # 中文说明
    # 估算失败时必须返回 None，绝不能返回 0.0。
    #
    # 0.0 与任何 ``--max-cost`` 上限相比都更低，这会让程序在估算根本没有成功的情况下启动付费下载。
    """A failed estimate must return None, never 0.0.

    0.0 compares below any ``--max-cost`` and would start a paid download on the
    strength of an estimate that never succeeded.
    """
    config = dl.FuturesConfig.load(CONFIG_YAML)
    stub_databento.cost_fails = True

    assert dl.estimate_cost(config, ["RTY"]) is None


def test_request_end_follows_config_default_end(tmp_path, stub_databento):
    # 中文说明
    # ``download_full_product`` 请求数据的截止日期必须是 ``config.default_end``。
    #
    # 这样 ``--end-date`` 才能影响实际费用：下载器直接读取 ``config.default_end``，因此命令行程序会直接调早该字段的日期，而不是另存一个局部截止日期。如果覆盖设置只缩小了覆盖窗口，请求仍会涵盖整个时间范围，费用也仍按全范围计算。
    """``download_full_product`` must request through ``config.default_end``.

    This is what makes ``--end-date`` cost anything: the CLI lowers
    ``config.default_end`` itself rather than keeping a local end date, because
    the download reads that field directly. An override that only narrowed the
    coverage window would leave the request, and the bill, at the full range.
    """
    config = dl.FuturesConfig.load(CONFIG_YAML)
    config.default_end = min(config.default_end, "2018-01-01")

    dl.download_full_product("RTY", config, tmp_path, dry_run=False)
    assert stub_databento.calls[-1][2] == "2018-01-01"


def test_dry_run_survives_an_unknown_cost(tmp_path, stub_databento, monkeypatch, capsys):
    # 中文说明
    # 费用估算失败时，``--dry-run`` 仍须能够运行。
    #
    # 费用未知时必须阻止所有付费操作，但试运行不产生费用，而且正是失败提示建议读者采取的操作。过去程序在进入试运行分支前就退出了，读者无法按提示操作。
    """``--dry-run`` must still run when the estimate fails.

    An unknown cost blocks anything paid, but a dry run buys nothing and is exactly
    what the failure message tells the reader to reach for. Exiting before the
    dry-run branch made that suggestion impossible to follow.
    """
    stub_databento.cost_fails = True
    monkeypatch.setattr(dl, "resolve_data_dir", lambda _: tmp_path)
    monkeypatch.setattr(sys, "argv", ["download.py", "--product", "RTY", "--dry-run", "--force"])

    assert dl.main() == 0
    out = capsys.readouterr().out
    assert "[DRY RUN]" in out
    assert "unknown" in out
    assert stub_databento.calls == [], "a dry run must not request any data"
