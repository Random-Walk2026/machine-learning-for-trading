# 中文说明
# 分割共形预测的区间半宽取指定秩上的校准分数，或为无穷大。
#
# 分割共形预测的有限样本保证依赖于选取从小到大排列的第 ceil((n + 1) * coverage) 个校准分数。这些测试验证两个性质，以确保取到的是这个确切数值：所取的值是校准集中实际存在、恰好位于该秩的分数；当所需的秩超过集合大小时，则根本没有对应的分数。
#
# 在此辅助函数所替代的笔记本中，这两点都处理错了，而使用 np.quantile 很容易犯这两种错误：它默认在相邻秩之间插值，method="higher" 则把覆盖水平映射到 n - 1 个区间而非 n 个秩，并在所需的秩不可达时取最大分数。
"""The split-conformal half-width is a calibration score at a rank, or unbounded.

Split conformal prediction's finite-sample guarantee rests on taking the
ceil((n + 1) * coverage)-th smallest calibration score. These tests pin the two
properties that make it that number rather than a nearby one: the value is a
score the calibration set actually contains, at exactly that rank, and there is
no value at all when the rank exceeds the set.

Both were wrong in the notebook this helper replaced, in ways np.quantile makes
easy to reach: its default interpolates between ranks, and method="higher" maps
the level onto n - 1 intervals rather than n ranks and clamps an unattainable
rank to the largest score.
"""

import math

import numpy as np
import pytest

from utils.modeling import conformal_quantile


@pytest.mark.parametrize("n", [10, 37, 100, 999, 1000])
@pytest.mark.parametrize("coverage", [0.5, 0.8, 0.9, 0.95, 0.99])
def test_returns_the_score_at_the_ceiling_rank(n, coverage):
    scores = np.sort(np.random.default_rng(n).random(n))
    rank = math.ceil((n + 1) * coverage)
    expected = float("inf") if rank > n else float(scores[rank - 1])
    assert conformal_quantile(scores, coverage) == expected


def test_the_value_is_one_of_the_calibration_scores():
    scores = np.random.default_rng(0).random(250)
    q = conformal_quantile(scores, 0.9)
    assert q in set(scores.tolist())


def test_input_order_does_not_matter():
    scores = np.random.default_rng(1).random(400)
    assert conformal_quantile(scores, 0.9) == conformal_quantile(np.sort(scores)[::-1], 0.9)


def test_unattainable_coverage_is_unbounded_rather_than_the_largest_score():
    # 5 个分数无法保证 90% 的覆盖率：ceil(6 * 0.9) = 6 > 5。返回 max(scores) 就等于声称校准集能够提供一个它并不支持的保证。
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert conformal_quantile(scores, 0.9) == float("inf")
    assert conformal_quantile(scores, 0.5) == 0.3


def test_wider_coverage_never_narrows_the_interval():
    scores = np.random.default_rng(2).random(500)
    widths = [conformal_quantile(scores, c) for c in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)]
    assert widths == sorted(widths)


def test_an_infinite_score_is_ranked_rather_than_dropped():
    # 丢弃无穷大分数会减小 n，返回的区间也会比校准集所能支持的更窄。对于 [0, inf]，50% 覆盖率所需的秩为 2，因此结果是 inf；如果先过滤，就只剩 n=1，结果为 0。
    assert conformal_quantile(np.array([0.0, np.inf]), 0.5) == float("inf")
    scores = np.append(np.random.default_rng(3).random(200), np.inf)
    assert math.isfinite(conformal_quantile(scores, 0.9))
    assert conformal_quantile(scores, 0.999) == float("inf")


def test_a_nan_score_is_refused_rather_than_dropped():
    scores = np.append(np.random.default_rng(4).random(200), np.nan)
    with pytest.raises(ValueError, match="NaN"):
        conformal_quantile(scores, 0.9)


def test_no_calibration_score_is_unbounded():
    assert conformal_quantile(np.array([]), 0.9) == float("inf")


@pytest.mark.parametrize("coverage", [0.0, 1.0, -0.1, 1.5])
def test_coverage_outside_the_open_unit_interval_is_refused(coverage):
    with pytest.raises(ValueError, match="coverage"):
        conformal_quantile(np.array([0.1, 0.2, 0.3]), coverage)
