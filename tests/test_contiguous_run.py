# 中文说明
# `contiguous_run` 在每个缺失时间步的位置将同一实体的数据行分段。
#
# 对一个实体的数据行做移位或滚动窗口计算时，计数单位是行。只有当该实体在每个交易时段（或每根价格柱）都有一行记录时，行数才等于交易时段数（或价格柱数）。因此，如果面板因停牌、数据供应商服务中断或交易所将证券代码重新分配给另一家公司而出现缺口，所有跨越缺口的窗口都会在不知不觉中覆盖更长的时间。按实体*和*实体内的连续段共同划定窗口，原本会跨越缺口的窗口就会在缺口之后重新开始。
"""`contiguous_run` splits an entity's rows wherever a step is missing.

A shift or a rolling window over an entity's rows counts rows. It counts sessions (or bars)
only while the entity has a row on every one, so a panel with a gap - a halt, a vendor outage,
a ticker the exchange handed to a different company - silently widens every window that spans
it. Taking the window over the entity *and* its run makes a window that would span a gap
restart after it instead.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from case_studies.utils.feature_engineering import contiguous_run


def _sessions() -> pl.DataFrame:
    # A 在交易时段 0-5 均有交易；B 在 0-1 有交易，缺席 2-3，在 4-6 又有交易，此后没有再缺席。
    return pl.DataFrame(
        {
            "symbol": ["A"] * 6 + ["B"] * 5,
            "session": [0, 1, 2, 3, 4, 5, 0, 1, 4, 5, 6],
            "price": [10.0, 11, 12, 13, 14, 15, 20, 21, 40, 42, 44],
        }
    )


def test_an_unbroken_entity_is_one_run() -> None:
    runs = _sessions().with_columns(contiguous_run("session", "symbol"))
    assert runs.filter(pl.col("symbol") == "A")["run"].unique().to_list() == [0]


def test_a_missing_step_starts_a_new_run() -> None:
    runs = _sessions().with_columns(contiguous_run("session", "symbol"))
    assert runs.filter(pl.col("symbol") == "B")["run"].to_list() == [0, 0, 1, 1, 1]


def test_the_run_does_not_depend_on_row_order() -> None:
    frame = _sessions()
    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=3)
    expected = frame.with_columns(contiguous_run("session", "symbol"))
    got = shuffled.with_columns(contiguous_run("session", "symbol")).sort("symbol", "session")
    assert got.equals(expected)


def test_a_return_over_the_run_is_null_across_the_gap() -> None:
    frame = _sessions().with_columns(contiguous_run("session", "symbol"))
    ret = frame.with_columns(
        (pl.col("price") / pl.col("price").shift(1).over("symbol", "run") - 1).alias("ret")
    )
    b = ret.filter(pl.col("symbol") == "B")
    # 交易时段 1 之后的下一条记录来自时段 4：这 90% 的跳涨跨过了两个缺失的交易时段，并非单日涨幅。
    assert b.filter(pl.col("session") == 4)["ret"].item() is None
    assert b.filter(pl.col("session") == 5)["ret"].item() == 42 / 40 - 1


def test_a_timestamp_step_is_a_duration() -> None:
    start = datetime(2022, 3, 1)
    stamps = [start + timedelta(hours=8 * k) for k in (0, 1, 2, 9, 10)]
    frame = pl.DataFrame({"symbol": ["X"] * 5, "timestamp": stamps})
    runs = frame.with_columns(contiguous_run("timestamp", "symbol", size=timedelta(hours=8)))
    assert runs["run"].to_list() == [0, 0, 0, 1, 1]
