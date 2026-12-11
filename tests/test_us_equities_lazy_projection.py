# 中文说明
# `load_us_equities(lazy=True)` 返回的计划必须能生成相同的面板数据，仅仅返回计划还不够。
#
# `04_model_based_features` 读取归档数据十四列中的六列，自行计算这六列的摘要，并断言它与 `02_labels` 记录的摘要一致。只有当延迟执行计划也执行即时路径中的列重命名、日期类型转换和股票池筛选时，才能安全地推迟结果收集，让列投影下推到 Parquet 扫描阶段。惰性数据框即使漏掉其中任何一步，仍然可以收集结果，只是得到的数据会不同。
"""`load_us_equities(lazy=True)` has to hand back the same panel, not merely a plan.

`04_model_based_features` reads six of the archive's fourteen columns and asserts its own
digest of them against the one `02_labels` recorded. Deferring the collect so the projection
reaches the parquet scan is only safe if the deferred plan applies the rename, the date cast
and the universe reduction the eager path applied - a lazy frame that skipped any of them
would still collect, and would collect something else.
"""

from __future__ import annotations

import polars as pl
import pytest

from data.equities import loader

ARCHIVE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ex-dividend",
    "split_ratio",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "adj_volume",
]
# `04_model_based_features` 读取的六列，其摘要也仅涵盖这六列。
READ_COLS = ["symbol", "timestamp", "close", "volume", "adj_close", "adj_volume"]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    # 中文说明
    # 采用归档数据原有模式的面板：列名为 `ticker`/`date`，日期类型为 Datetime，各股票的历史记录长度不一。
    #
    # 历史记录的长度有意设为不同，因为 `max_symbols` 按观测数筛选股票。如果面板中各股票的历史记录等长，就无法分辨筛选是否正确执行，还是仅仅按分组碰巧产生的顺序返回结果。
    """A panel in the archive's own schema: `ticker`/`date`, Datetime, unequal histories.

    The histories are unequal on purpose - `max_symbols` reduces by observation count, so a
    panel of equal-length symbols cannot tell a working reduction from one that returns
    whatever order the group-by produced.
    """
    rows = {"AAA": 40, "BBB": 25, "CCC": 10}
    frames = []
    for i, (ticker, n) in enumerate(rows.items()):
        frames.append(
            pl.DataFrame(
                {
                    "ticker": [ticker] * n,
                    "date": pl.datetime_range(
                        pl.datetime(2020, 1, 1),
                        pl.datetime(2020, 1, 1) + pl.duration(days=n - 1),
                        "1d",
                        eager=True,
                    ),
                    **{c: [float(i * 100 + j) for j in range(n)] for c in ARCHIVE_COLUMNS},
                }
            )
        )
    path = tmp_path / "equities" / "market" / "us_equities"
    path.mkdir(parents=True)
    pl.concat(frames).write_parquet(path / "us_equities.parquet")
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)
    return rows


def test_the_deferred_plan_collects_the_eager_panel(archive):
    # 中文说明
    # 行、列和值都相同，包括列重命名和日期类型转换的结果。
    """Same rows, same columns, same values - the rename and the date cast included."""
    eager = loader.load_us_equities()
    deferred = loader.load_us_equities(lazy=True)

    assert isinstance(deferred, pl.LazyFrame)
    assert isinstance(eager, pl.DataFrame)
    assert deferred.collect().equals(eager)
    # 调用方的 `select` 依赖上述列重命名和类型转换：它指定了 `symbol` 和
    # `timestamp`，而归档数据中没有这两个列名。
    assert eager["timestamp"].dtype == pl.Date
    assert {"symbol", "timestamp"} <= set(eager.columns)


def test_a_projection_through_the_plan_is_the_projection_of_the_panel(archive):
    # 中文说明
    # 04 的摘要校验依赖这一点：将列投影下推到扫描阶段不会改变任何值。
    """The claim 04's digest rests on: pushing the projection into the scan moves no value."""
    pushed = loader.load_us_equities(lazy=True).select(READ_COLS).collect()
    materialized = loader.load_us_equities().select(READ_COLS)

    assert pushed.equals(materialized)
    assert pushed.width == 6
    # 面板中也确实包含它从未读取的那八列。
    assert loader.load_us_equities().width == 14


def test_the_reduction_picks_the_same_universe_on_either_path(archive):
    # 中文说明
    # `max_symbols` 已移到收集结果之前，因此现在筛选操作作用于执行计划，而非已生成的数据框。
    """`max_symbols` moved ahead of the collect, so it now filters a plan rather than a frame."""
    eager = loader.load_us_equities(max_symbols=2)
    deferred = loader.load_us_equities(max_symbols=2, lazy=True).collect()

    assert sorted(eager["symbol"].unique()) == ["AAA", "BBB"]
    assert deferred.equals(eager)
    # CCC 的历史记录最短，因此如果筛选时忽略观测数，就有可能把它留下。
    assert "CCC" not in deferred["symbol"].unique()


def test_a_projected_plan_still_reduces_by_the_full_panels_counts(archive):
    # 中文说明
    # 调用方先做列投影，再筛选股票；观测数不能取决于投影保留了哪些列。
    """A caller projects before reducing; the counts must not depend on which columns survive."""
    projected = (
        loader.load_us_equities(lazy=True)
        .select(READ_COLS)
        .collect()
        .filter(pl.col("symbol") != "")
    )
    reduced = loader.load_us_equities(max_symbols=2, lazy=True).select(READ_COLS).collect()

    assert sorted(reduced["symbol"].unique()) == ["AAA", "BBB"]
    assert reduced.equals(projected.filter(pl.col("symbol").is_in(["AAA", "BBB"])))
