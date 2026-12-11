# 中文说明
# 如果一项配置复现了另一项配置的结果，就不能算作第二次试验。
#
# 当正则化网格越过惩罚项不再起约束作用的临界点时，就会出现提交多项配置
# 却只得到一种结果的情况。在 `nasdaq100_microstructure` 上，针对
# `fwd_dir_15m`，分别使用两种求解器，都得到相同的结论：L1 逻辑回归在 C=10 和 C=100 时的对数损失相同到小数点后六位，
# 稀疏程度也精确到单个系数都相同（198 个系数中有 195 个非零）。
# 纵观全部回测，也有同样的现象：在有收益率记录的 15152 次已登记回测中，有 375 次
# 逐比特复现了相同 (stage, label) 下另一次回测的结果，一连最多六项配置的结果完全相同，
# 即 sp500_equity_option_analytics 和 us_firm_characteristics 上从 `ols` 到 `ridge_a10.0` 的配置。
#
# 多重检验校正关心的是，筛选过程中有多少次机会仅凭运气找到高夏普比率。
# 复现另一项配置收益率序列的配置没有提供新的机会。
# 将它计入会高估 K，进而高估由 K 推得的预期最大夏普比率，
# 从而低估以此为基准计算的每个折减夏普比率。
"""A configuration that reproduces another one's result is not a second trial.

A regularisation grid that runs past the point where the penalty stops binding submits
several configurations and produces one result. On `nasdaq100_microstructure`,
`fwd_dir_15m`, L1 logistic at C=10 and C=100 agree to six decimals in log loss and to
the coefficient in sparsity (195 of 198 non-zero), under two solvers independently. The
same shape is in the fleet: 375 of the 15152 registered backtests carrying returns
reproduce another one in the same (stage, label) bit for bit, in runs of up to six -
`ols` through `ridge_a10.0` on sp500_equity_option_analytics and us_firm_characteristics.

The multiple-testing adjustment asks how many chances the selection had to find a high
Sharpe by luck. A configuration that reproduces another one's series supplies no chance,
and counting it inflates K, the expected maximum Sharpe that follows from K, and so
understates every deflated Sharpe below it.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from case_studies.utils.uncertainty import compute_cohort_metrics

PERIODS_PER_YEAR = 252
OBSERVATIONS = 400


def _frame(values: np.ndarray) -> pl.DataFrame:
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(values.size)],
            "ret": values,
        }
    )


def _cohort(*, with_repeat: bool) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 五项彼此不同的配置，可另加一项复现第一项结果的配置。
    #
    # 重复项是精确副本，而非近似副本，这正是网格实际产生的情形：
    # 两项配置若收敛到同一个拟合模型，就会给出相同的预测，
    # 因此所得收益率连最后一个比特都相同。
    """Five configurations that differ, optionally plus one that reproduces the first.

    The repeat is an exact copy rather than a near-copy, which is what the grid actually
    produces: two configurations that converge to the same fitted model emit the same
    predictions and therefore the same returns to the last bit.
    """
    rng = np.random.default_rng(11)
    series = {f"bt_{i}": rng.normal(0.0006, 0.01, OBSERVATIONS) for i in range(5)}
    cohort = {name: _frame(values) for name, values in series.items()}
    if with_repeat:
        cohort["bt_repeat"] = _frame(series["bt_0"].copy())
    return cohort


def test_a_repeated_result_is_counted_once_among_the_trials() -> None:
    # 中文说明
    # 该组包含六项配置，校正时只需计入五次试验。
    """The cohort holds six configurations and the adjustment faces five trials."""
    out = compute_cohort_metrics(_cohort(with_repeat=True), periods_per_year=PERIODS_PER_YEAR)

    assert out["k_variants_submitted"] == 6, "the configurations the cohort holds"
    assert out["k_variants"] == 5, "two configurations, one result, one trial"


def test_a_repeated_result_does_not_move_the_correction() -> None:
    # 中文说明
    # 提交一项不改变结果的配置，不应改变任何已公布的数值。
    #
    # 缺陷就在这里：修复前，第六项配置使 K 从 5 增至 6，
    # 抬高了一组没有预测能力的策略所能达到的预期最大夏普比率，也压低了
    # 据此计算的折减夏普比率，而作为依据的数据丝毫未变。
    """Submitting a configuration that changes nothing must change no published number.

    This is the defect: pre-fix the sixth configuration raised K from 5 to 6, which
    raised the expected maximum Sharpe a zero-skill cohort would reach and lowered the
    deflated Sharpe underneath it, on evidence that had not changed at all.
    """
    without = compute_cohort_metrics(_cohort(with_repeat=False), periods_per_year=PERIODS_PER_YEAR)
    with_repeat = compute_cohort_metrics(
        _cohort(with_repeat=True), periods_per_year=PERIODS_PER_YEAR
    )

    assert with_repeat["leader_hash"] == without["leader_hash"]
    for key in ("dsr_raw", "expected_max_sharpe_raw", "min_trl_periods_raw", "dsr_raw_pvalue"):
        assert with_repeat[key] == without[key], key


def test_a_cohort_with_no_repeat_keeps_every_configuration_as_a_trial() -> None:
    # 中文说明
    # 这一测试验证上述前提：即使合并逻辑把结果不同的配置也合并了，仍可能通过上面的测试。
    """Guards the premise: a collapse that fires on distinct variants would pass the above."""
    out = compute_cohort_metrics(_cohort(with_repeat=False), periods_per_year=PERIODS_PER_YEAR)

    assert out["k_variants_submitted"] == 5
    assert out["k_variants"] == 5


def test_the_repeat_stays_in_the_cohort_it_is_a_member_of() -> None:
    # 中文说明
    # 合并重复试验不等于删除组内成员。
    #
    # `member_digest` 涵盖每个已对齐的成员，`k_variants_submitted` 则统计这些成员的数量。
    # 如果合并试验时也从这两项中移除重复成员，该记录就无法与
    # 读者从注册库中重建的组相匹配，这会造成另一种缺陷，
    # 与当前修复的问题不同。
    """Collapsing trials is not dropping members.

    `member_digest` covers every aligned member, and `k_variants_submitted` counts them.
    A collapse that removed the repeat from those would make the row unmatchable against
    the cohort a reader assembles from the registry, which is a different defect from the
    one being fixed.
    """
    from case_studies.utils.uncertainty import cohort_member_digest

    cohort = _cohort(with_repeat=True)
    out = compute_cohort_metrics(cohort, periods_per_year=PERIODS_PER_YEAR)

    assert out["member_digest"] == cohort_member_digest(cohort.keys())
    assert out["k_variants_submitted"] == 6
    assert out["ras_n_strategies"] == 5.0, "RAS records the trials it adjusted for"


def test_a_cohort_that_tried_one_thing_reports_no_correction() -> None:
    # 中文说明
    # 两项配置总共只产生一种结果，就无从筛选。
    #
    # 如果不加检查，保留这条记录比没有记录更糟：在 K=1 时计算的 `dsr_raw`
    # 就是未经折减的夏普比率，而 MP 和 ER 估计量不接受单一策略，
    # 相邻列因此留下 NULL。读者会把唯一有值的列误当成校正后的数值。
    """Two configurations and one result between them is not a selection.

    Left unguarded the row is worse than absent: `dsr_raw` is computed at K=1, which is
    the undeflated Sharpe, while the MP and ER estimators refuse a single strategy and
    leave NULLs beside it. A reader takes the one populated column for a corrected figure.
    """
    rng = np.random.default_rng(3)
    values = rng.normal(0.0005, 0.01, OBSERVATIONS)
    cohort = {"bt_a": _frame(values), "bt_b": _frame(values.copy())}

    assert compute_cohort_metrics(cohort, periods_per_year=PERIODS_PER_YEAR) == {}
