# 中文说明
# ETF 成交价附属文件记录的是每份 ETF 的实际成交价格。
#
# `etf_universe.parquet` 中的价格已针对拆分和收益分配作过调整。计算收益率需要这些调整，计算美元金额则不能使用这种调整后的价格。Yahoo 在 `auto_adjust=False` 时给出的收盘价去除了收益分配调整，但仍保留拆分调整，因此用 `undo_splits` 撤销剩余的拆分调整。
"""The ETF traded-price sidecar carries a price a share actually changed hands at.

`etf_universe.parquet` is adjusted for splits and distributions, which a return needs and
a dollar amount must not use. Yahoo's `auto_adjust=False` close removes the distribution
half and leaves the split half, so `undo_splits` takes the rest off.
"""

from datetime import datetime

import polars as pl

from data.etfs.market.download import undo_splits


def _panel(rows: list[tuple[str, str, float, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [r[0] for r in rows],
            "timestamp": [datetime.fromisoformat(r[1]) for r in rows],
            "close": [r[2] for r in rows],
            "volume": [r[3] for r in rows],
            "split": [r[4] for r in rows],
        }
    ).sort(["symbol", "timestamp"])


def test_forward_split_restores_the_pre_split_price():
    # IVW 在第三个交易日按 4:1 拆分，因此前两个交易日的实际成交价为拆分调整后价格的 4x。
    out = undo_splits(
        _panel(
            [
                ("IVW", "2020-10-15", 60.0, 400.0, 0.0),
                ("IVW", "2020-10-16", 60.0, 400.0, 0.0),
                ("IVW", "2020-10-19", 59.0, 1600.0, 4.0),
            ]
        )
    )
    assert out["close"].to_list() == [240.0, 240.0, 59.0]
    assert out["volume"].to_list() == [100.0, 100.0, 1600.0]


def test_reverse_split_restores_the_pre_split_price():
    # OIH 按 1:20 反向拆分，因此此前的实际成交价为拆分调整后价格的二十分之一。
    out = undo_splits(
        _panel(
            [
                ("OIH", "2020-04-14", 100.0, 50.0, 0.0),
                ("OIH", "2020-04-15", 95.0, 1000.0, 0.05),
            ]
        )
    )
    assert out["close"].to_list() == [5.0, 95.0]
    assert out["volume"].to_list() == [1000.0, 1000.0]


def test_splits_compound_backwards():
    out = undo_splits(
        _panel(
            [
                ("SMH", "2023-05-04", 10.0, 100.0, 0.0),
                ("SMH", "2023-05-05", 10.0, 100.0, 2.0),
                ("SMH", "2024-03-07", 10.0, 100.0, 3.0),
            ]
        )
    )
    # 第一个交易日在两次拆分之前，第二个交易日之后还有一次拆分，第三个交易日之后没有拆分。
    assert out["close"].to_list() == [60.0, 30.0, 10.0]


def test_turnover_is_invariant_under_the_correction():
    panel = _panel(
        [
            ("XLK", "2025-12-04", 250.0, 800.0, 0.0),
            ("XLK", "2025-12-05", 126.0, 1600.0, 2.0),
        ]
    )
    out = undo_splits(panel)
    before = (panel["close"] * panel["volume"]).to_list()
    after = (out["close"] * out["volume"]).to_list()
    assert before == after


def test_a_symbol_without_splits_is_returned_unchanged():
    panel = _panel(
        [
            ("SPY", "2006-01-03", 126.7, 73_256_700.0, 0.0),
            ("SPY", "2006-01-04", 127.3, 51_899_600.0, 0.0),
        ]
    )
    out = undo_splits(panel)
    assert out["close"].to_list() == panel["close"].to_list()
    assert out["volume"].to_list() == panel["volume"].to_list()


def test_each_symbol_carries_only_its_own_splits():
    out = undo_splits(
        _panel(
            [
                ("AAA", "2020-01-02", 10.0, 100.0, 0.0),
                ("AAA", "2020-01-03", 10.0, 100.0, 5.0),
                ("BBB", "2020-01-02", 10.0, 100.0, 0.0),
                ("BBB", "2020-01-03", 10.0, 100.0, 0.0),
            ]
        )
    )
    assert out.filter(pl.col("symbol") == "AAA")["close"].to_list() == [50.0, 10.0]
    assert out.filter(pl.col("symbol") == "BBB")["close"].to_list() == [10.0, 10.0]
