# 中文说明
# 分块置换证伪检验使用 t 统计量计算，而非原始效应估计值。
#
# 在以往有记录的每次运行中，比较原始 theta 值都使这项检验过于容易拒绝原假设。
# DML 的第二阶段以残差化后的处理变量为自变量，对残差化后的结果变量
# 做回归，因此 ``var(T_res)`` 就是估计量的整个分母。置换
# 处理变量也切断了它与控制变量的联系：第一阶段无法再预测它，
# 其残差保留了它几乎全部的方差，因此每个安慰剂估计值的分母
# 都比观测估计值的分母大得多。单从算术上看，每个安慰剂 theta 值都会因此
# 向零收缩，置换分布比它所代表的零分布更窄，
# 观测效应便比应有的情形更频繁地越过这个分布的临界值。
#
# 这些测试将 theta 严格固定为零，因此只要拒绝原假设，就一定是假阳性，无须另作解释。
# 测试针对的是结构而非某个 p 值：检验使用哪种统计量，两组安慰剂结果是否始终
# 一一对应，以及是否出现该缺陷的特征——安慰剂 theta 分布的离散程度远小于估计量自身的
# 标准误，而与之并列的安慰剂 t 分布
# 没有这种收缩。
"""The block-permutation refutation is computed on t-statistics, not on raw effects.

Comparing raw thetas made this test anti-conservative on every run ever recorded.
DML's second stage regresses the residualized outcome on the
residualized treatment, so ``var(T_res)`` is the estimator's whole denominator. Permuting
the treatment also frees it from the controls: the first stage can no longer predict it,
its residual keeps essentially all of its variance, and each placebo divides by a much
larger number than the observed estimate does. Every placebo theta is therefore shrunk
toward zero by arithmetic, the permutation distribution is narrower than the null it
stands for, and the observed effect clears it more often than it should.

These tests fix theta at exactly zero, so any rejection is a false positive that needs no
interpretation, and they assert the structure rather than a p-value: which statistic the
test is computed on, that the two placebo collections stay in step, and the signature of
the defect - a theta placebo distribution far narrower than the estimator's own standard
error, next to a t placebo distribution that is not.
"""

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.causal import (
    empirical_permutation_p,
    run_dml_analysis,
)

# 取 40，不取 12。只要 1/(n+1) >= 0.05，classify_refutation 就会返回 "Underpowered"，因此成功抽样次数为 19
# 或更少时，还没读取任何数据，判定就已确定，断言结果不是 'Passes' 的测试
# 不可能失败。取 40 时，能报告的最小 p 值为 1/41 = 0.024，
# 因此仍有可能拒绝原假设，下面的断言也有可能失败。
N_PLACEBO = 40
THETA_TRUE = 0.0


def _ar1(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.standard_normal(n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + e[i]
    return out


@pytest.fixture(scope="module")
def analysis() -> dict:
    # 中文说明
    # 在真实处理效应恰好为零的面板上进行一次 DML 分析。
    #
    # 这里特意让控制变量解释处理变量的大部分变异。正是在这种条件下，
    # 分母的作用才凸显出来，这也是每个案例研究中的常见情形，
    # 因为如果没有任何混杂变量能预测处理变量，就无须使用 DML。
    """One DML analysis on a panel whose true treatment effect is exactly zero.

    The controls deliberately explain most of the treatment - that is the condition under
    which the denominator matters, and it is the ordinary case in every case study,
    because a treatment no confounder predicts would not need DML.
    """
    rng = np.random.default_rng(20260910)
    n = 900
    x = np.column_stack([_ar1(n, 0.95, rng) for _ in range(3)])
    t = x @ np.array([0.8, -0.5, 0.3]) + 0.45 * _ar1(n, 0.7, rng)
    y = THETA_TRUE * t + x @ np.array([0.6, 0.4, -0.7]) + 0.9 * _ar1(n, 0.6, rng)

    df = pd.DataFrame(
        {"t": t, "y": y, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]},
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )
    return run_dml_analysis(
        df,
        treatment_col="t",
        outcome_col="y",
        confounder_cols=["x0", "x1", "x2"],
        n_folds=3,
        embargo=5,
        # 这里显式指定滞后阶数，不沿用默认值。否则，第二阶段会退回到不考虑预测期限的
        # 立方根规则。对于持续性这么强的面板，该规则选取的滞后阶数过少，会高估
        # 观测 t 值。带宽等于置换块的长度，也就是安慰剂置换必须保留的
        # 依赖关系的时间尺度。
        hac_maxlags=30,
        n_placebo=N_PLACEBO,
        block_size=30,
        seed=7,
    )


def test_the_refutation_declares_which_statistic_it_used(analysis):
    # 中文说明
    # 读者不应需要自行推断计算 p 值时使用的是哪种统计量尺度。
    """A reader must never have to infer the scale the p-value was computed on."""
    assert analysis["refutation"]["refutation_statistic"] == "t_stat_hac"


def test_the_p_value_is_computed_on_the_placebo_t_statistics(analysis):
    # 中文说明
    # 用已保存的各次抽样 t 值重新计算 p 值，可以精确复现它。
    #
    # 这里要求完全相等，而非近似相等：`empirical_permutation_p` 对已保存的数组进行计数，
    # 因此，报告值与根据已保存数据算出的值之间只要有偏差，就是缺陷，而非噪声。
    """Recomputing the p from the stored t draws reproduces it exactly.

    Exactly, not approximately: `empirical_permutation_p` is a count over a stored array,
    so any drift between what is reported and what is stored is a defect, not noise.
    """
    ref = analysis["refutation"]
    observed_t = analysis["dml_result"]["t_stat_hac"]

    assert ref["observed_t_stat"] == pytest.approx(observed_t)
    assert ref["empirical_p"] == empirical_permutation_p(
        np.asarray(ref["placebo_t_stats"], dtype=float), observed_t
    )


def test_the_two_placebo_collections_stay_in_step(analysis):
    # 中文说明
    # 每次抽样要么同时贡献一个 theta 值和一个 t 统计量，要么两者都不贡献。
    #
    # 如果某次抽样的第二阶段失败，两组结果都会剔除这次抽样。如果两组结果可以
    # 失去对应关系，笔记本绘制的直方图就无法反映图旁所列判定
    # 所依据的分布。
    """One draw contributes one theta and one t-statistic, or neither.

    A draw whose second stage fails is dropped from both. If the collections could drift
    apart, the histogram a notebook renders would not be the distribution behind the
    verdict printed beside it.
    """
    ref = analysis["refutation"]
    assert len(ref["placebo_t_stats"]) == len(ref["placebo_effects"])
    assert len(ref["placebo_t_stats"]) == ref["n_successful"]
    assert len(ref["placebo_n_obs"]) == ref["n_successful"]
    assert np.isfinite(ref["placebo_t_stats"]).all()


def test_the_placebo_thetas_are_narrower_than_the_estimators_own_standard_error(analysis):
    # 中文说明
    # 用断言检验这一缺陷的特征，以免回退改动后测试仍悄然通过。
    #
    # 在效应尺度上，置换零分布的宽度应该与效应估计值抽样分布的宽度
    # 大致相同。实际并非如此：安慰剂 theta 值的离散程度远小于
    # 估计量自身的 HAC 标准误，这恰恰是分母膨大导致的
    # 收缩。安慰剂 t 分布没有这个问题：它的标准差接近一，
    # 因为每次抽样的效应估计值都除以自身的标准误。
    """The defect's signature, asserted so a revert cannot pass quietly.

    A permutation null on the effect scale should be about as wide as the sampling
    distribution of the effect. It is not: the placebo thetas come in far inside the
    estimator's own HAC standard error, which is exactly the shrinkage the inflated
    denominator produces. The t placebo distribution has no such problem - it is close to
    unit spread, because each draw divides by its own standard error.
    """
    ref = analysis["refutation"]
    se_hac = analysis["dml_result"]["se_hac"]

    theta_spread = float(np.std(ref["placebo_effects"]))
    t_spread = float(np.std(ref["placebo_t_stats"]))

    assert theta_spread < 0.5 * se_hac
    assert 0.4 < t_spread < 2.5


def test_the_effect_scale_puts_the_observed_estimate_further_into_the_tail(analysis):
    # 中文说明
    # 用完全相同的抽样结果评判时，效应尺度始终更倾向于给出 "Passes"。
    #
    # 下面的断言检验缺陷造成的偏差方向，而且断言确实有可能失败：对同一组置换使用
    # 两种统计量，基于原始效应的 p 值严格小于基于 t 统计量的 p 值。在十二个面板上
    # 将 theta 固定为零，每个面板抽样 40 次，结果显示，在 5 % 水平下，效应尺度有
    # 11 次拒绝原假设，t 尺度有 5 次；在相同的抽样结果上，效应尺度的 p 值从未
    # 大于 t 尺度的 p 值。
    #
    # 这里没有对拒绝率作断言，也没有用这组测试数据校准任一统计量：对于持续性这么强的面板，DML
    # 点估计本身存在负向偏差，这与此处修正的分母问题
    # 是两个不同的问题。这次改动修正的是收缩，
    # 上面的测试直接度量了这种收缩。
    """Scored on identical draws, the effect scale always reaches further toward "Passes".

    This is the direction of the defect, asserted where it can fail: one set of permutations,
    two statistics, and the raw-effect p-value strictly below the t-statistic one. Measured
    across twelve panels with theta fixed at zero and 40 draws each, the effect scale rejected
    11 times at the 5 % level and the t scale 5; on identical draws the effect-scale p was never
    the larger of the two.

    The rate is not asserted here and neither statistic is calibrated on this fixture: the DML
    point estimate is itself biased negative on a panel this persistent, which is a separate
    problem from the denominator fixed here. What this change
    fixes is the shrinkage, and the test above measures that directly.
    """
    ref = analysis["refutation"]
    dml = analysis["dml_result"]

    p_on_effects = empirical_permutation_p(
        np.asarray(ref["placebo_effects"], dtype=float), dml["theta"]
    )
    p_on_t_stats = empirical_permutation_p(
        np.asarray(ref["placebo_t_stats"], dtype=float), dml["t_stat_hac"]
    )

    assert p_on_effects < p_on_t_stats
    assert ref["empirical_p"] == pytest.approx(p_on_t_stats)
