# 中文说明
# 用已知结果检验面板自相关和有效样本量。
#
# 这两个统计量都很容易算错，结果却看似合理：计算自相关时，
# 可能会不知不觉地把一个实体的最后一行与下一个实体的第一行配对；
# 计算有效样本量时，可能会在窗口实际上并不重叠时返回行数；
# 计算其中任何一个统计量时，都可能忽略网格中的空缺，
# 把没有任何共同区间的窗口视为相邻。
"""Panel autocorrelation and effective sample size, against known answers.

Both statistics are cheap to compute wrongly in a way that looks plausible: an
autocorrelation that silently pairs one entity's last row with the next entity's
first, an effective sample size that returns the row count when the windows do not
in fact overlap, and either one closing over a hole in the grid so that windows
sharing nothing are counted as adjacent.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from ml4t.engineer.labeling import calculate_label_uniqueness

from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation


def _panel(n_per_symbol: int = 60, symbols: tuple[str, ...] = ("A", "B")) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "symbol": [s for s in symbols for _ in range(n_per_symbol)],
            "timestamp": list(range(n_per_symbol)) * len(symbols),
            "bar": list(range(n_per_symbol)) * len(symbols),
            "x": rng.normal(size=n_per_symbol * len(symbols)),
        }
    )


def test_autocorrelation_of_a_repeating_series_is_one_at_the_period() -> None:
    period = 4
    frame = pl.DataFrame(
        {
            "symbol": ["A"] * 40,
            "timestamp": list(range(40)),
            "bar": list(range(40)),
            "x": [float(i % period) for i in range(40)],
        }
    )
    acf = panel_autocorrelation(frame, "x", max_lag=period, bar_col="bar")
    assert acf[period - 1] == 1.0
    assert acf[0] < 0


def test_level_differences_between_entities_are_not_persistence() -> None:
    # 中文说明
    # A 的取值恒定，B 的取值也恒定，但两者水平不同。每个实体内部都没有变异，
    # 因此没有可报告的自相关。把原始值混在一起计算，
    # 这里就会得到 1.0，把横截面上的水平差异误判为持续性。
    """A is constant and B is constant at another level: there is no within-entity
    variation, so there is no autocorrelation to report. Pooling raw values would
    return 1.0 here, reading the cross-sectional level gap as persistence."""
    frame = pl.DataFrame(
        {
            "symbol": ["A"] * 10 + ["B"] * 10,
            "timestamp": list(range(10)) * 2,
            "bar": list(range(10)) * 2,
            "x": [1.0] * 10 + [5.0] * 10,
        }
    )
    acf = panel_autocorrelation(frame, "x", max_lag=3, bar_col="bar")
    assert np.all(np.isnan(acf)), acf


def test_a_one_session_horizon_loses_no_information() -> None:
    # 中文说明
    # 用这个例子确定计算约定。
    #
    # t 时点的单交易日前瞻收益率仅取决于 t 到 t+1 之间实现的那一期收益率，
    # 而 t+1 时点的前瞻收益率取自下一期。两者没有共用任何一期收益率，
    # 因此每个标签都完全独立于其他标签的收益区间，N_eff 等于 N。如果把期限为 h 的标签视为
    # K 线闭区间 [i, i+h]，它就会跨越 h+1 个单位。这样一来，即使在本例中，相邻标签
    # 也看似共用一个单位，算出的结果便是 N/2。
    """The case that fixes the convention.

    A one-session forward return at t is built from the single return realised
    between t and t+1, and the one at t+1 from the next. They share nothing, so
    every label is fully unique and N_eff equals N. Treating a horizon-h label as
    a closed bar interval [i, i+h] instead makes it span h+1 units, so consecutive
    labels appear to share one even here, and this returns N/2.
    """
    frame = _panel(n_per_symbol=50)
    rows, n_eff = effective_sample_size(frame, horizon=1, bar_col="bar")
    assert rows == 100
    assert n_eff == pytest.approx(rows)


def test_overlapping_windows_shrink_the_effective_count_toward_n_over_h() -> None:
    horizon = 10
    frame = _panel(n_per_symbol=1000)
    rows, n_eff = effective_sample_size(frame, horizon=horizon, bar_col="bar")
    assert rows == 2000
    assert n_eff < rows
    # 一个标签跨越 h 个收益区间，与相邻标签共用其中的 h-1 个，
    # 因此平均唯一性趋近于 1/h，这正是该阶段标准引用的参考值。
    assert n_eff / rows == pytest.approx(1 / horizon, abs=0.005)


@pytest.mark.parametrize(
    ("n", "horizon", "expected"),
    [
        # h=1: each label occupies one return interval and no two coincide, so every
        # 权重均为 1。
        (3, 1, 3.0),
        # n=4, h=2: intervals [0,1], [1,2], [2,3], [3,4] over bars 0..4, so
        # 各区间的并发标签数为 (1, 2, 2, 2, 1)，各标签的权重为 (3/4, 1/2, 1/2, 3/4)。
        (4, 2, 2.5),
        # n=5, h=3: weights (11/18, 7/18, 1/3, 7/18, 11/18).
        (5, 3, 7 / 3),
    ],
)
def test_effective_sample_size_matches_uniqueness_computed_by_hand(
    n: int, horizon: int, expected: float
) -> None:
    # 中文说明
    # 同时锁定两项约定：每个标签覆盖 h 个区间，在边界处也保留完整窗口，
    # 不按行数截断窗口终点。
    """Pins both conventions at once: h intervals per label, and complete windows
    at the boundary rather than endpoints truncated at the row count."""
    frame = _panel(n_per_symbol=n, symbols=("A",))
    rows, n_eff = effective_sample_size(frame, horizon=horizon, bar_col="bar")
    assert rows == n
    assert n_eff == pytest.approx(expected)


def test_the_anchor_bar_is_not_counted_as_consumed() -> None:
    # 中文说明
    # 防止这个辅助函数最初存在的偏一错误再次出现。
    #
    # 把锚点也算进去，会使标签跨越 horizon + 1 个单位。这样一来，
    # 无论期限多长，表观重叠都恰好多出一个区间，使 N_eff
    # 趋近于 N/(h+1)，而非 N/h。
    """Regression guard for the off-by-one this helper was built with.

    Counting the anchor makes a label span horizon + 1 units, which inflates the
    apparent overlap by exactly one interval at every horizon and drives N_eff to
    N/(h+1) instead of N/h.
    """
    n, horizon = 400, 4
    ev = np.arange(n)
    correct = calculate_label_uniqueness(ev, ev + horizon - 1, n_bars=n + horizon - 1).sum()
    with_anchor = calculate_label_uniqueness(ev, ev + horizon, n_bars=n + horizon).sum()
    assert correct / n == pytest.approx(1 / horizon, abs=0.005)
    assert with_anchor / n == pytest.approx(1 / (horizon + 1), abs=0.005)


def _gapped_alternating(blocks: tuple[tuple[int, int], ...]) -> pl.DataFrame:
    # 中文说明
    # 在有空缺的网格上对单个实体采样，按网格位置的奇偶性取值 +1/-1。
    #
    # *blocks* 是由（起始 K 线编号，长度）描述的一系列连续区段，因此两个区段之间的
    # K 线在网格中就不存在，并非只是数据缺失。
    """One entity sampled on a grid with holes, valued +1/-1 by grid parity.

    *blocks* is a sequence of (first bar, length) runs, so the bars between two
    runs are absent from the grid rather than absent from the data.
    """
    bars = [b for start, length in blocks for b in range(start, start + length)]
    return pl.DataFrame(
        {
            "symbol": ["A"] * len(bars),
            "bar": bars,
            "x": [1.0 if b % 2 == 0 else -1.0 for b in bars],
        }
    )


def test_a_hole_in_the_grid_is_not_read_as_adjacency() -> None:
    # 中文说明
    # 这个参数旨在防止以下错误。
    #
    # 序列的取值随网格位置的奇偶性交替，因此其真实的滞后 1 期自相关系数
    # 恰好为 -1。这里每个区段都从偶数编号的 K 线开始，如果按保留下来的各行的
    # 相对位置配对，就会把一个区段的末行与下一个区段的首行配成一对。
    # 这两行在网格中的位置奇偶性相同，于是会报告出按网格计算时
    # 并不存在的持续性。
    """The defect this argument exists to stop.

    The series alternates with grid parity, so its true lag-1 autocorrelation is
    exactly -1. Every run here starts on an even bar, so pairing rows by their
    position among the surviving rows joins the last row of one run to the first of
    the next - two rows of the same parity - and reports persistence where the grid
    says there is none.
    """
    frame = _gapped_alternating(((0, 3), (4, 3), (8, 3), (12, 3)))
    acf = panel_autocorrelation(frame, "x", max_lag=1, bar_col="bar")
    assert acf[0] == pytest.approx(-1.0)

    positional = frame.with_columns(pl.int_range(pl.len()).over("symbol").alias("row"))
    spurious = panel_autocorrelation(positional, "x", max_lag=1, bar_col="row")[0]
    assert spurious == pytest.approx(-4 / 7)  # 十一对中有三对跨越了网格空缺


def test_labels_either_side_of_a_hole_do_not_overlap() -> None:
    # 中文说明
    # 如果两个区段相距足够远，各自的前瞻窗口就没有重叠，因此有效样本量是
    # 单个区段的两倍。若把这六行当成六根连续的 K 线来算，
    # 则会得到偏小的结果。
    """Two runs far enough apart share no forward window, so the effective count is
    twice one run's - not the smaller number that treating the six rows as six
    consecutive bars returns."""
    horizon = 3
    two_runs = _gapped_alternating(((0, 3), (10, 3)))
    one_run = _gapped_alternating(((0, 3),))

    rows, n_eff = effective_sample_size(two_runs, horizon=horizon, bar_col="bar")
    assert rows == 6
    assert n_eff == pytest.approx(
        2 * effective_sample_size(one_run, horizon=horizon, bar_col="bar")[1]
    )
    assert n_eff == pytest.approx(10 / 3)  # 按上述方法手算，每个区段为 5/3

    positional = two_runs.with_columns(pl.int_range(pl.len()).over("symbol").alias("row"))
    contiguous = effective_sample_size(positional, horizon=horizon, bar_col="row")[1]
    assert contiguous == pytest.approx(8 / 3)  # 按六根连续 K 线计算，高估了重叠程度


def test_bars_are_taken_from_the_grid_regardless_of_row_order() -> None:
    # 中文说明
    # 相邻关系由网格列决定，与数据框中的行序无关。
    """The grid column, not the frame's order, decides what is adjacent."""
    frame = _gapped_alternating(((0, 8),))
    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=0)
    assert panel_autocorrelation(shuffled, "x", max_lag=2, bar_col="bar") == pytest.approx(
        panel_autocorrelation(frame, "x", max_lag=2, bar_col="bar")
    )
    assert effective_sample_size(shuffled, horizon=3, bar_col="bar") == pytest.approx(
        effective_sample_size(frame, horizon=3, bar_col="bar")
    )


def test_effective_sample_size_is_computed_per_entity() -> None:
    # 中文说明
    # 单个标的的 2n 行数据所含的独立信息少于两个标的各 n 行数据所含的独立信息，
    # 因为标签的并发只在同一实体内部计算。
    """One symbol of 2n rows carries less independent information than two of n:
    concurrency stops at an entity boundary."""
    horizon = 10
    one = _panel(n_per_symbol=200, symbols=("A",))
    two = _panel(n_per_symbol=100, symbols=("A", "B"))
    assert effective_sample_size(one, horizon=horizon, bar_col="bar")[0] == 200
    assert effective_sample_size(two, horizon=horizon, bar_col="bar")[0] == 200
    assert (
        effective_sample_size(two, horizon=horizon, bar_col="bar")[1]
        > effective_sample_size(one, horizon=horizon, bar_col="bar")[1]
    )


def test_effective_sample_size_sums_entities_in_a_fixed_order() -> None:
    # 中文说明
    # 对同一数据框，每次调用都返回完全相同的浮点数，连最后一个比特也一致。
    #
    # `effective_sample_size` 对每个实体产生的一个浮点数求和。浮点加法不满足结合律，
    # 因此总和接近舍入边界时，结果落在边界的哪一侧，
    # 取决于各组的返回顺序。`sp500_options/02_labels` 在一次生产运行中报告的 N_eff 为 39,746，
    # 下一次却是 39,747，两次的输入完全相同，标签摘要也没有变化。
    # 这里特意让各实体的样本量不等，以显现求和顺序的影响：
    # 排列不同，总和的精确数值就不同，因此固定顺序和不固定顺序的运行
    # 不可能都满足下面的断言。
    """The same frame returns the same float every call, to the last bit.

    `effective_sample_size` accumulates one float per entity, and adding floats is not
    associative, so a total near a rounding boundary lands on either side of it depending
    on the order the groups came back in. `sp500_options/02_labels` reported N_eff 39,746
    on one production run and 39,747 on the next, from identical inputs and unchanged
    label digests. Entities of deliberately unequal size make the summation order visible:
    the exact total differs between permutations, so a run that fixes the order and a run
    that does not cannot both satisfy the assertion below.
    """
    sizes = [4000] + [7] * 120
    symbols = [f"S{i:03d}" for i in range(len(sizes))]
    frame = pl.DataFrame(
        {
            "symbol": [s for s, n in zip(symbols, sizes, strict=True) for _ in range(n)],
            "bar": [b for n in sizes for b in range(n)],
        }
    )
    first = effective_sample_size(frame, horizon=10, bar_col="bar")
    for _ in range(4):
        assert effective_sample_size(frame, horizon=10, bar_col="bar") == first

    # 固定顺序就是实体出现的顺序，因此按这个顺序从左到右累加各实体的结果，
    # 就能精确复现总和。
    by_hand = 0.0
    for symbol in symbols:
        by_hand += effective_sample_size(
            frame.filter(pl.col("symbol") == symbol), horizon=10, bar_col="bar"
        )[1]
    assert first[1] == by_hand
