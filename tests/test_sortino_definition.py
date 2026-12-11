# 中文说明
# 统一索提诺比率的定义，使区间确实描述与它并列显示的数值。
#
# `case_studies/utils/uncertainty.py` 中曾有三种下行偏差：按全部时期计算收益缺口的
# 均方根、仅对负收益率计算均方根，以及计算负收益率围绕其自身均值的
# 标准差。引擎使用第一种定义写入 `backtest_metrics.sortino`，
# 而该指标的自助法区间却使用第二种定义计算。对于
# `us_firm_characteristics` 中验证排名第 1 的结果，99 个月中有 20 个月收益为负，
# 这导致存储的数值 13.876 落在它自身的置信区间 [4.22, 9.65] 之外。两种定义所得比率相差的倍数恰好是
# sqrt(n / n_negative)，因此 §5 绘制森林图时抛出了异常，
# 因为要绘制的区间线段长度为负。
"""One Sortino ratio, so an interval describes the number it is printed beside.

`case_studies/utils/uncertainty.py` held three downside deviations - the shortfall over
all periods, the root mean square of the negative returns alone, and their standard
deviation about their own mean. `backtest_metrics.sortino` is written by the engine using
the first; the bootstrap interval around it was computed with the second. On
`us_firm_characteristics`' validation rank-1 - 99 monthly periods, 20 of them negative -
that put the stored 13.876 outside its own CI of [4.22, 9.65], by exactly the
sqrt(n / n_negative) the two definitions differ by, and the §5 forest plot raised rather
than drawing a bar of negative length.
"""

from __future__ import annotations

import numpy as np

from case_studies.utils.uncertainty import (
    _sample_stats,
    _sortino,
    compute_backtest_uncertainty,
)

# 均值为 0.006，收益缺口 (0, -0.01, 0, -0.02, 0) 的均方为 0.0001，因此下行
# 偏差恰好为 0.01，比率为 0.6 * sqrt(12)。
SERIES = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
SORTINO_AT_12 = 0.6 * np.sqrt(12.0)


def test_the_downside_deviation_averages_over_every_period() -> None:
    # 将两个负收益率的平方和除以 2 而非 5 来求均值，算出的比率为 1.31。
    # 本文件以前就是这样计算的，结果与存储的指标始终不一致。
    assert _sample_stats(SERIES, 12).sortino == float(SORTINO_AT_12)


def test_the_cohort_leader_uses_the_same_ratio() -> None:
    assert _sortino(SERIES, 12) == _sample_stats(SERIES, 12).sortino


def test_the_bootstrap_interval_contains_the_point_estimate() -> None:
    # 中文说明
    # 这里直接表述先前未能满足的性质，无需写成公式。
    #
    # 一般而言，对一个序列重采样得到的百分位数区间不一定包含全样本
    # 估计值，但如果两者对性质良好的序列使用同一个估计量，区间就不可能
    # 完全落在点估计的一侧。先前区间与点估计各用一种下行偏差，
    # 恰好造成了这种情况。
    """The property that broke, stated as the property rather than as the formula.

    A percentile interval from resamples of a series need not contain the full-sample
    estimate in general, but it cannot sit entirely on one side of it when both are the
    same estimator on a well-behaved series - and that is exactly what a different
    downside deviation on each side produced.
    """
    rng = np.random.default_rng(0)
    returns = rng.normal(0.004, 0.02, size=180)
    point = _sample_stats(returns, 12).sortino
    uncertainty = compute_backtest_uncertainty(returns, periods_per_year=12, n_boot=400, seed=1)

    assert uncertainty["sortino_ci95_lo"] <= point <= uncertainty["sortino_ci95_hi"]
    assert uncertainty["sharpe_ci95_lo"] <= _sample_stats(returns, 12).sharpe
