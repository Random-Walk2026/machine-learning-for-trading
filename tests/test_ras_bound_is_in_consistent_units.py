# 中文说明
# 一组策略的 RAS 下界必须先以单期标准化单位计算，再进行年化。
#
# 计算 Paleologo 下界时，先将收益率缩放至单位方差，再从单期夏普比率中减去单期惩罚项。如果传入年化夏普比率，同时用原始收益率衡量复杂度，观测到的比率就会被放大到原来的 sqrt(每年期数) 倍，而数据窥探惩罚项会被缩小到原来的收益率波动率倍。这样存下的下界会让没有预测能力的策略通过检验。
"""The cohort RAS bound must be computed in per-period standardized units, then annualized.

Paleologo's bound subtracts per-period penalties from a per-period Sharpe ratio of returns
scaled to unit variance. Passing it an annualized Sharpe ratio, with the complexity measured on
raw returns, inflates the observed ratio by sqrt(periods per year) and shrinks the data-snooping
penalty by the return volatility, so the stored bound passes strategies that have no skill.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
from ml4t.diagnostic.evaluation.stats import rademacher_complexity, ras_sharpe_adjustment

from case_studies.utils.uncertainty import compute_cohort_metrics

PERIODS = 252


def _cohort(returns: np.ndarray) -> dict[str, pl.DataFrame]:
    days = [date(2000, 1, 1) + timedelta(days=i) for i in range(returns.shape[0])]
    return {
        f"{i:012x}": pl.DataFrame({"timestamp": days, "ret": returns[:, i]})
        for i in range(returns.shape[1])
    }


def _cohort_ras(returns: np.ndarray) -> dict:
    return compute_cohort_metrics(
        _cohort(returns), periods_per_year=PERIODS, rademacher_n_simulations=500
    )


def test_zero_skill_leader_gets_no_positive_bound():
    # 中文说明
    # 100 个策略的真实夏普比率均为零，选出的最优策略的下界不为正。
    """100 strategies with zero true Sharpe: the selected leader's lower bound is not positive."""
    positives = 0
    for seed in range(10):
        returns = np.random.default_rng(seed).normal(0.0, 0.01, (PERIODS, 100))
        positives += _cohort_ras(returns)["ras_leader"] > 0
    assert positives == 0


def test_stored_bound_is_the_annualized_per_period_bound():
    # 中文说明
    # 存储值等于按单期单位手算出的下界乘以 sqrt(P)。
    """The stored value equals the bound computed by hand in per-period units, times sqrt(P)."""
    rng = np.random.default_rng(3)
    returns = rng.normal(0.002, 0.01, (PERIODS, 5)) + rng.normal(0, 0.01, (PERIODS, 1))
    metrics = _cohort_ras(returns)

    standardized = returns / returns.std(axis=0, ddof=1)
    complexity = rademacher_complexity(standardized, n_simulations=500, random_state=0)
    bound = ras_sharpe_adjustment(standardized.mean(axis=0), complexity, PERIODS, 5)
    leader = int(metrics["leader_hash"], 16)

    np.testing.assert_allclose(metrics["ras_complexity"], complexity)
    np.testing.assert_allclose(metrics["ras_leader"], bound[leader] * np.sqrt(PERIODS))


def test_strong_leader_keeps_a_positive_bound():
    # 中文说明
    # 对照情形：单期夏普比率为 0.8，持续十年，所得下界为正。
    """Control: ten years of a per-period Sharpe ratio of 0.8 clears the bound."""
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0, 0.01, (10 * PERIODS, 20))
    returns[:, 7] += 0.008
    metrics = _cohort_ras(returns)
    assert metrics["leader_hash"] == f"{7:012x}"
    assert metrics["ras_leader"] > 0
