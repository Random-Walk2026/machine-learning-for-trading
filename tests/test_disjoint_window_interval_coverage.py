# 中文说明
# 用实测确定验证集与留出集之间的差值区间针对什么目标进行了校准，而非仅凭推论。
#
# ``compute_independent_diff_uncertainty`` 在每个窗口内按该窗口自身的长度进行自助抽样，再对两个窗口的抽样结果求差。过去为这种做法提供依据的论断是，两个窗口互不重叠，所以它们的夏普比率相互独立。这个论断是错的，当时一并提出的修正说法（忽略正协方差会高估 ``Var(A - B)``，因而区间偏保守）也错判了偏差的方向。
#
# 在窗口内重采样，相当于以该窗口的已实现收益率为条件，因此每一侧的离散程度反映的都是给定这些收益率时的抽样噪声。由此得到的区间适用于两个窗口之间的实际差距，却无法反映同一市场状态对两个窗口的不同影响，而恰恰是市场状态决定了同一策略优势能否贯穿两个窗口。下面的测试模拟影响两个窗口的市场状态，改变两个窗口共享该状态的程度，并测量区间对各个目标的覆盖率。
"""What the validation-to-holdout interval is calibrated for, measured rather than argued.

``compute_independent_diff_uncertainty`` bootstraps each window over its own length and
takes the difference of those draws. The rule that used to justify it - the windows are
disjoint, so their Sharpes are independent - is false, and the correction that was
proposed alongside it (ignoring a positive covariance inflates ``Var(A - B)``, so the
interval is conservative) is false in the other direction.

Resampling inside a window conditions on that window's realized returns, so each side's
spread is the sampling noise given those returns. That makes the interval right for the
gap between the two windows and blind to a market regime that lands differently on each
- and the regime is exactly what decides whether one edge carried across both. The tests
below simulate a regime common to both windows, vary how much of it the two share, and
measure coverage of each target.
"""

from __future__ import annotations

import numpy as np
import pytest

from case_studies.utils.uncertainty import compute_independent_diff_uncertainty

PERIODS_PER_YEAR = 252
DAILY_VOL = 0.01
EDGE = 0.0005
WINDOW = 126
# 市场状态的偏移幅度为策略优势的四倍，因此其影响远大于 120 次重复模拟的蒙特卡洛误差，下面的断言无需设置很宽的容差范围。
REGIME_VOL = 0.002
REPLICATIONS = 120
DRAWS = 200


def _coverage(regime_correlation: float, seed: int = 7) -> tuple[float, float]:
    # 中文说明
    # 两种目标的覆盖率（两个窗口具有同一策略优势时的夏普比率差，按各窗口自身的夏普比率计算的差值）。
    #
    # ``regime_correlation`` 表示两个窗口共享市场状态偏移的程度：+1 表示两个窗口的市场状态完全相同，0 表示两次独立抽样，-1 表示市场状态在两个窗口的交界处反转。策略优势在每次重复模拟中都相同，因此第一个目标是零差值，第二个目标则是两个窗口在各自实际出现的市场状态下具有的差值。
    """Coverage of (one edge across both windows, each window's own Sharpe).

    ``regime_correlation`` is how much of the regime shift the two windows share: +1 is
    a regime identical in both, 0 two independent draws, -1 a reversal across the
    boundary. The strategy's edge is the same in every replication, so the first target
    is a difference of zero; the second is the difference the two realized windows
    actually carry.
    """
    rng = np.random.default_rng(seed)
    one_edge = 0
    per_window = 0
    for replication in range(REPLICATIONS):
        shift_c = rng.normal(0.0, REGIME_VOL)
        shift_b = regime_correlation * shift_c + np.sqrt(
            max(0.0, 1.0 - regime_correlation**2)
        ) * rng.normal(0.0, REGIME_VOL)
        challenger = rng.normal(EDGE + shift_c, DAILY_VOL, WINDOW)
        baseline = rng.normal(EDGE + shift_b, DAILY_VOL, WINDOW)

        result = compute_independent_diff_uncertainty(
            challenger,
            baseline,
            periods_per_year=PERIODS_PER_YEAR,
            block_length=1,
            n_boot=DRAWS,
            seed=replication,
        )
        lo = result["sharpe_diff_ci95_lo"]
        hi = result["sharpe_diff_ci95_hi"]
        one_edge += lo <= 0.0 <= hi
        realized = (shift_c - shift_b) / DAILY_VOL * np.sqrt(PERIODS_PER_YEAR)
        per_window += lo <= realized <= hi
    return one_edge / REPLICATIONS, per_window / REPLICATIONS


@pytest.mark.parametrize("regime_correlation", [1.0, -1.0])
def test_the_interval_covers_the_gap_between_the_two_windows(
    regime_correlation: float,
) -> None:
    # 中文说明
    # 无论两个窗口共享多少市场状态成分，这个区间都适用于该待估量。
    #
    # 这一点之所以成立，是因为重采样以各窗口的已实现收益率为条件：市场状态的影响已经体现在两个样本中，却没有在任一重采样分布中体现为变异来源，因此不会改变区间对实际差距的覆盖率。
    """The estimand the interval is right for, whatever the windows share.

    Conditioning on each window's realized returns is what makes this hold: the regime
    is inside both samples rather than in either resampling distribution, so it cannot
    push the coverage of the realized gap around.
    """
    _, per_window = _coverage(regime_correlation)
    assert 0.90 <= per_window <= 0.99


def test_a_regime_the_two_windows_share_leaves_nothing_uncovered() -> None:
    # 中文说明
    # 如果两个窗口的市场状态偏移完全相同，就没有非共享成分会被遗漏。
    #
    # 这是下一个测试的前提。如果这里的覆盖率也不足，原因就另有所在，把问题归因于市场状态就是误判。
    """With an identical shift in both windows there is no unshared part to miss.

    This is the premise of the test below. If coverage were short here too, the shortfall
    would be something other than the regime and the diagnosis would be wrong.
    """
    one_edge, _ = _coverage(1.0)
    assert one_edge >= 0.90


def test_a_regime_that_reverses_across_the_boundary_is_not_covered() -> None:
    # 中文说明
    # 各笔记本对区间的解读，以及误差的方向。
    #
    # “策略在两个窗口中具有同一优势，这个差距是噪声吗？”这个区间回答不了这个问题。如果市场状态使两个窗口拉开距离，差值的真实离散程度就会增大，区间却不会随之变宽，因为重采样始终局限在各自的窗口内，无法捕捉这种影响。
    #
    # 这驳斥了这样一种说法：忽略正协方差会高估 ``Var(A - B) = Var A + Var B - 2 Cov(A, B)``，从而使区间偏保守。在这里，按这种解读写出的断言 ``one_edge >= 0.95`` 会失败，实测值为 0.400。以窗口内的收益率为条件，在去掉协方差项的同时，也从两个边际方差中各减去了相同的量，因此偏差只会导致覆盖不足，绝不会导致过度覆盖。
    """The reading the notebooks take, and the direction the error runs.

    "The strategy has one edge; is this gap noise?" is not what the interval answers. A
    regime that moves the two windows apart widens the true spread of the difference and
    the interval does not widen with it, because a resampler that never looks outside
    either window cannot see it.

    The claim this refutes is that ignoring a positive covariance inflates
    ``Var(A - B) = Var A + Var B - 2 Cov(A, B)`` and so makes the interval conservative.
    Asserting that reading here - ``one_edge >= 0.95`` - fails at 0.400. The conditioning
    that drops the covariance term drops the same amount from both marginals, so the
    error runs toward under-coverage and never toward over-coverage.
    """
    one_edge, _ = _coverage(-1.0)
    assert one_edge <= 0.70


def test_the_interval_does_not_widen_for_what_it_cannot_see() -> None:
    # 中文说明
    # 覆盖率下降是因为区间宽度保持不变，而非目标值发生了移动。
    #
    # 如果没有这项检验，就可能把上面的覆盖率不足误解为区间在一种市场状态下理应比在另一种状态下更窄，而忽略了两种情形下的区间其实一样宽。
    """Coverage is lost through the width staying put, not through the target moving.

    Without this, a shortfall above could be read as the interval being correctly
    narrower in one regime than another rather than as the same interval either way.
    """
    widths = {}
    for regime_correlation in (1.0, -1.0):
        rng = np.random.default_rng(7)
        measured = []
        for replication in range(REPLICATIONS):
            shift_c = rng.normal(0.0, REGIME_VOL)
            shift_b = regime_correlation * shift_c + np.sqrt(
                max(0.0, 1.0 - regime_correlation**2)
            ) * rng.normal(0.0, REGIME_VOL)
            result = compute_independent_diff_uncertainty(
                rng.normal(EDGE + shift_c, DAILY_VOL, WINDOW),
                rng.normal(EDGE + shift_b, DAILY_VOL, WINDOW),
                periods_per_year=PERIODS_PER_YEAR,
                block_length=1,
                n_boot=DRAWS,
                seed=replication,
            )
            measured.append(result["sharpe_diff_ci95_hi"] - result["sharpe_diff_ci95_lo"])
        widths[regime_correlation] = float(np.mean(measured))

    assert widths[1.0] == pytest.approx(widths[-1.0], rel=0.05)
