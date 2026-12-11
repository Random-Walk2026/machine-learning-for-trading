# 中文说明
# case_studies/utils/slot_strategy.py 的测试 — 基于持久持仓槽位的标的选择。
#
# 槽位机制是为日内案例研究引入的一种新选取方法。在这些研究中，
# 各标的自身的得分分布和基于信号的平仓都很重要。
# 这些测试明确规定了高层入口
# ``build_persistent_slot_weights_hybrid`` 及其底层机制
# ``_run_slot_simulation`` 的可观察行为：
#
#   - 无论得分如何，持仓时长都不得超过上限
#   - 当当前得分 < 续持阈值时，触发信号平仓
#   - 同时持有的标的数不超过容量上限（max_slots）
#   - 当可用槽位有限时，按得分从高到低开仓
#   - short_only 将权重的符号反转
#   - 开仓前剔除过期的预测行（预测距今的时间超过允许上限）
#   - 输入为空时，返回具有标准列结构的空数据框
"""Tests for case_studies/utils/slot_strategy.py — persistent-slot selection.

The slot mechanism is a new selection method introduced for intraday case
studies where per-symbol score distributions and signal-based exits matter.
These tests pin the observable contracts of the high-level
``build_persistent_slot_weights_hybrid`` entry plus the underlying
``_run_slot_simulation`` mechanism:

  - max-hold caps position age regardless of score
  - signal-exit fires when current score < stay threshold
  - capacity is respected (max_slots concurrent holdings)
  - new entries are score-ordered when capacity is constrained
  - short_only flips the weight sign
  - stale-pred rows (older than freshness tolerance) are dropped before entry
  - empty input returns empty frame with canonical schema
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils.slot_strategy import (
    _align_predictions_to_bars,
    _run_slot_simulation,
    build_persistent_slot_weights_hybrid,
)

# -----------------------------------------------------------------------------
# 测试夹具
# -----------------------------------------------------------------------------


def _bars(n: int, start: datetime | None = None, step: timedelta | None = None) -> list[datetime]:
    # 中文说明
    # 生成 ``n`` 个等间隔的 K 线时间戳。
    """Generate ``n`` evenly spaced bar timestamps."""
    start = start or datetime(2024, 1, 2, 9, 30)
    step = step or timedelta(minutes=15)
    return [start + i * step for i in range(n)]


# -----------------------------------------------------------------------------
# _run_slot_simulation — 槽位机制本身
# -----------------------------------------------------------------------------


def test_simulation_single_symbol_fill_then_maxhold_exit() -> None:
    # 中文说明
    # 一个标的在第 0 根 K 线开仓，当 hold_bars=4 时，必须在第 4 根 K 线平仓。
    """One symbol enters at bar 0, must exit at bar 4 when hold_bars=4."""
    bars = _bars(8)
    signals = {bars[0]: [("AAA", 1.0)]}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=4,
        score_by_ts_sym=None,
        stay_threshold_by_ts_sym=None,
    )
    # 在第 0..3 根 K 线持仓（含两端），在第 4 根 K 线平仓（entry_i=0，i-entry_i=4 >= hold_bars）
    held_ts = weights["timestamp"].to_list()
    assert held_ts == bars[:4]
    assert (weights["symbol"] == "AAA").all()
    assert stats["n_entries"] == 1
    assert stats["n_exits_maxhold"] == 1
    assert stats["n_exits_signal"] == 0


def test_simulation_max_slots_caps_concurrent_holdings() -> None:
    # 中文说明
    # 5 个标的同时发出信号，max_slots=2 时只保留得分最高的 2 个。
    """5 symbols signal simultaneously, max_slots=2 keeps top-2 by score."""
    bars = _bars(3)
    signals = {bars[0]: [(s, sc) for s, sc in zip("ABCDE", [0.1, 0.9, 0.5, 0.7, 0.3])]}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=2,
        weight_per_slot=0.5,
        hold_bars=10,
        score_by_ts_sym=None,
        stay_threshold_by_ts_sym=None,
    )
    held_first_bar = set(weights.filter(pl.col("timestamp") == bars[0])["symbol"].to_list())
    assert held_first_bar == {"B", "D"}  # 排名前 2 的得分为 0.9 和 0.7
    assert stats["n_entries"] == 2


def test_simulation_signal_exit_fires_when_score_below_stay() -> None:
    # 中文说明
    # 当前得分跌破续持阈值时，触发信号平仓。
    """Signal-exit triggers when current score drops below stay threshold."""
    bars = _bars(5)
    signals = {bars[0]: [("AAA", 0.9)]}
    score_lookup = {(bars[i], "AAA"): 0.9 if i < 2 else 0.1 for i in range(5)}
    stay_lookup = {(bars[i], "AAA"): 0.5 for i in range(5)}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=10,
        score_by_ts_sym=score_lookup,
        stay_threshold_by_ts_sym=stay_lookup,
    )
    held_ts = weights["timestamp"].to_list()
    # 在第 0、1 根 K 线持仓。到第 2 根 K 线时，得分 (0.1) < 续持阈值 (0.5) → 在第 2 根 K 线开始时平仓
    assert held_ts == bars[:2]
    assert stats["n_exits_signal"] == 1
    assert stats["n_exits_maxhold"] == 0


def test_simulation_signal_exit_skipped_when_score_unknown() -> None:
    # 中文说明
    # 如果 score_lookup 中缺少某个 (ts,sym)，则不得触发信号平仓。
    """If a (ts,sym) is missing from score_lookup, signal-exit must not fire."""
    bars = _bars(4)
    signals = {bars[0]: [("AAA", 0.9)]}
    score_lookup = {(bars[0], "AAA"): 0.9}  # 仅第 0 根 K 线
    stay_lookup = {(bars[i], "AAA"): 0.5 for i in range(4)}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=10,
        score_by_ts_sym=score_lookup,
        stay_threshold_by_ts_sym=stay_lookup,
    )
    # 第 1、2、3 根 K 线缺少得分 → 始终不触发信号平仓。全部 4 根 K 线均持仓。
    assert weights.height == 4
    assert stats["n_exits_signal"] == 0


def test_simulation_validates_positive_max_slots() -> None:
    with pytest.raises(ValueError, match="max_slots must be positive"):
        _run_slot_simulation(
            signals_by_ts={},
            all_bars_sorted=[],
            max_slots=0,
            weight_per_slot=1.0,
            hold_bars=1,
            score_by_ts_sym=None,
            stay_threshold_by_ts_sym=None,
        )


def test_simulation_validates_weight_per_slot_range() -> None:
    with pytest.raises(ValueError, match="weight_per_slot must be in"):
        _run_slot_simulation(
            signals_by_ts={},
            all_bars_sorted=[],
            max_slots=1,
            weight_per_slot=1.5,
            hold_bars=1,
            score_by_ts_sym=None,
            stay_threshold_by_ts_sym=None,
        )


def test_simulation_empty_signals_returns_empty_frame_with_schema() -> None:
    weights, stats = _run_slot_simulation(
        signals_by_ts={},
        all_bars_sorted=_bars(3),
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=5,
        score_by_ts_sym=None,
        stay_threshold_by_ts_sym=None,
    )
    assert weights.is_empty()
    assert weights.columns == ["timestamp", "symbol", "weight"]
    assert weights.schema["timestamp"] == pl.Datetime("us")
    assert stats["n_entries"] == 0
    assert stats["n_exits_total"] == 0


# -----------------------------------------------------------------------------
# _align_predictions_to_bars — 向过去匹配最近的预测并过滤过期值
# -----------------------------------------------------------------------------


def test_align_drops_predictions_older_than_freshness_tolerance() -> None:
    # 中文说明
    # 滤除距当前 K 线的时间超过 ``pred_freshness_max_min`` 的预测。
    """Predictions older than ``pred_freshness_max_min`` are filtered out."""
    bar_grid = pl.DataFrame(
        {
            "symbol": ["AAA"] * 3,
            "timestamp": _bars(3),  # 09:30, 09:45, 10:00
        }
    )
    # 一条预测在 09:30（仍有效），另一条在 09:20（容许时差为 14m 时，对 09:45 的 K 线已过期）
    preds = pl.DataFrame(
        {
            "symbol": ["AAA", "AAA"],
            "timestamp": [datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 9, 20)],
            "y_score": [0.5, 0.3],
        }
    )
    aligned = _align_predictions_to_bars(
        preds,
        bar_grid,
        pred_freshness_max_min=14,
        score_col="y_score",
        time_col="timestamp",
        asset_col="symbol",
    )
    # 09:30 的 K 线：09:30 的预测（时差 0m） -> 0.5
    # 09:45 的 K 线：09:30 的预测（时差 15m） -> 剔除，09:20 的预测也已过期
    # 10:00 的 K 线：同理，所有预测的时差均 >14m
    aligned_ts = aligned["timestamp"].to_list()
    assert aligned_ts == [datetime(2024, 1, 2, 9, 30)]
    assert aligned["y_score"].to_list() == [0.5]


# -----------------------------------------------------------------------------
# build_persistent_slot_weights_hybrid — 高层入口
# -----------------------------------------------------------------------------


@pytest.fixture
def predictions_dense() -> pl.DataFrame:
    # 中文说明
    # 50 天 × 3 个标的 × 14 根 K 线/天，使用固定随机种子生成可复现的得分。
    """50 days × 3 symbols × 14 bars/day; deterministic seeded scores."""
    rng = np.random.default_rng(7)
    rows = []
    for d in range(50):
        for i in range(14):
            ts = datetime(2024, 1, 2, 9, 30) + timedelta(days=d, minutes=15 * i)
            for sym in ("AAA", "BBB", "CCC"):
                rows.append((ts, sym, float(rng.standard_normal())))
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "y_score"], orient="row").sort(
        "symbol", "timestamp"
    )


def test_build_weights_returns_canonical_schema(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    weights, stats = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.90,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=4,
    )
    assert set(weights.columns) == {"timestamp", "symbol", "weight"}
    assert weights.schema["timestamp"] == pl.Datetime("us")
    # 权重默认为 1/max_slots
    if not weights.is_empty():
        assert (weights["weight"] - 0.5).abs().max() < 1e-9
    assert stats["max_slots"] == 2
    assert stats["direction"] == "long_only"


def test_build_weights_short_only_flips_sign(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    long_w, _ = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=4,
        direction="long_only",
    )
    short_w, _ = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=4,
        direction="short_only",
    )
    assert long_w.shape == short_w.shape
    if not long_w.is_empty():
        # short_only 仅反转权重的符号
        merged = long_w.join(short_w, on=["timestamp", "symbol"], suffix="_s")
        assert (merged["weight"] + merged["weight_s"]).abs().max() < 1e-9


def test_build_weights_rejects_long_short_direction(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    with pytest.raises(ValueError, match="long_short is not supported"):
        build_persistent_slot_weights_hybrid(
            predictions_dense,
            prices,
            long_q=0.80,
            lookback_days=10,
            bars_per_day=14,
            max_slots=2,
            hold_bars=4,
            direction="long_short",  # type: ignore[arg-type]
        )


def test_build_weights_rejects_stay_q_at_or_above_long_q(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    with pytest.raises(ValueError, match="must be < long_q"):
        build_persistent_slot_weights_hybrid(
            predictions_dense,
            prices,
            long_q=0.50,
            lookback_days=10,
            bars_per_day=14,
            max_slots=2,
            hold_bars=4,
            exit_signal_q=0.50,
        )


def test_build_weights_with_stay_threshold_runs_clean(predictions_dense) -> None:
    # 中文说明
    # 启用信号平仓的端到端测试 — 检查数据框结构和统计量是否退化。
    """End-to-end with signal-exit enabled — schema + non-degenerate stats."""
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    _weights, stats = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=8,
        exit_signal_q=0.40,
    )
    assert stats["exit_signal_q"] == 0.40
    # 在很小的合成样本上，两条路径都有可能一次也不开仓，
    # 但该机制不得崩溃，且各项统计结果必须相互一致。
    assert stats["n_exits_total"] == stats["n_exits_maxhold"] + stats["n_exits_signal"]
