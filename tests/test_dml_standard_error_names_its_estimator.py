# 中文说明
# `se_hac` 要么是稳健标准误，要么是 NaN，`covariance_type` 指明属于哪种情况。
#
# `manual_dml_timeseries` 曾用 HC0 值初始化 `se_hac`，只有在稳健协方差估计成功时才覆盖该值，异常则由 `except Exception: pass` 忽略。这带来了三个后果：
#
# 1. 一旦回退，程序就会以 `se_hac` 的名义报告 HC0 标准误。对于标签相互重叠的面板数据，这套流程要替换的正是 HC0 估计量。模块自身的注释指出，逐行处理会“低估风险”，而 HC0 会进一步低估风险。因此，估计失败会使结果偏向统计显著，p 值更小，列名却表明这个数值是稳健的。
# 2. `covariance_type` 原先只根据是否提供分组来设置，无论估计是否成功。因此，专门用来标明估计量的字段即使在回退时也会报告 Driscoll-Kraay 估计成功。`hac_maxlags` 同样会报告一个从未使用过的带宽。
# 3. `except Exception` 除了捕获数值计算异常，还会捕获这几行中的所有编程错误。因此，如果这些代码后来出现缺陷，程序就会悄然退回 HC0，而不抛出异常。
#
# 目前已发布的结果都没有错。这里的八种配置都未能触发回退。唯一确实会抛出异常的情形是处理变量为常数时，由于 `add_constant` 会去掉重复列，程序在更早的 `cov_HC0[1, 1]` 处就抛出了 `IndexError`。使用 `15_causal_estimation/04_dml_crypto_regime` 的实际分组结构重复调用 300 次，也没有一次抛出异常。这项修复之所以关键，在于回退最难察觉的场景。由于 `se_hac` 是用 `se_iid` 初始化的，回退得到的 DK/IID 比值即使用完整的浮点精度表示也恰好是 1.0，而随机数据下的比值本来就接近 1.0。因此，如果 300 次安慰剂置换中的某一次发生回退，得到的比值就会混在一批集中于其特征值附近的结果中，从打印出的任何信息都无法将其区分出来。已发布的安慰剂 t 统计量分布正是由这些置换结果构成的。
#
# 还有另一种情形会导致发布错误的标准误，整个过程甚至不会抛出异常。只有一个决策时点时，按组求和的 HAC 估计会返回一个处于舍入精度下限的方差，实测 `se_hac = 5.16e-17`。计算没有抛出异常，这个值通过了 `math.isfinite` 检查，最终登记的 t 统计量大得惊人。`n_valid >= 50` 这项检查无法约束它，因为八十个实体即使共用一个时间戳，也能满足条件。前置条件应当约束 `n_periods`，而不是看标准误有多小，因为给标准误设定一个数值下限并没有可辩护的依据。
"""`se_hac` is a robust standard error or it is NaN, and `covariance_type` says which.

`manual_dml_timeseries` seeded `se_hac` with the HC0 value and overwrote it only if the
robust covariance succeeded, under `except Exception: pass`. Three things followed:

1. A run that fell back reported an HC0 standard error under the name `se_hac`. HC0 on an
   overlapping panel label is the estimator this chain exists to replace - the module's own
   comment says row-wise treatment "understates risk" and HC0 understates it further - so
   the failure direction is toward significance, with a smaller p-value, under a column
   name that says the number is robust.
2. `covariance_type` was set unconditionally from whether groups were supplied, so the one
   field whose job is to name the estimator reported a successful Driscoll-Kraay on the
   fallback path. `hac_maxlags` likewise reported a bandwidth that was never applied.
3. `except Exception` caught every programming error in those lines, not only a numerical
   failure, so a future defect there degraded silently to HC0 instead of raising.

Nothing published is wrong today: the fallback could not be triggered in eight
configurations here, the one case that does raise (`IndexError` on a constant treatment,
because `add_constant` drops the duplicate column) raises earlier at `cov_HC0[1, 1]`, and a
300-call replication against `15_causal_estimation/04_dml_crypto_regime`'s real group
structure produced zero raises. What makes the fix load-bearing is where a fallback would
be least visible. Because `se_hac` was initialized from `se_iid`, a fallback returned a
DK/IID ratio of exactly 1.0 at full float precision, and under random data that ratio
already sits near 1.0 - so a fallback inside one of the 300 placebo permutations landed in
a population clustered on its own signature and nothing printed could separate them. Those
permutations feed the published placebo t-distribution.

There is a second way to publish a wrong standard error that needs no exception at all. At
one decision time the groupsum HAC returns a variance at the rounding floor - measured
`se_hac = 5.16e-17` - without raising, which `math.isfinite` accepts and registers as an
astronomical t-statistic. The `n_valid >= 50` guard does not bound it: eighty entities
sharing one timestamp satisfies it. The precondition is on `n_periods`, not on how small
the standard error looks, because a magnitude floor would be a number nobody can defend.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from case_studies.utils.causal import manual_dml_timeseries

FAILED = "failed"


def _panel(n_periods: int, n_entities: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_periods), n_entities)
    n = groups.size
    treatment = rng.normal(size=n)
    confounders = rng.normal(size=(n, 2))
    outcome = treatment + rng.normal(size=n)
    return outcome, treatment, confounders, groups


def _fit(outcome, treatment, confounders, groups, n_folds: int = 3, embargo: int = 1):
    return manual_dml_timeseries(
        outcome,
        treatment,
        confounders,
        n_folds=n_folds,
        embargo=embargo,
        model_y=DummyRegressor(),
        model_t=DummyRegressor(),
        groups=groups,
    )


def _assert_invariant(result: dict) -> None:
    # 中文说明
    # 当且仅当 `se_hac` 不是稳健标准误时，`covariance_type == "failed"` 成立。
    #
    # 这条不变量在此定义一次，适用于以下所有情形，因为本文件针对的缺陷恰恰是 `covariance_type` 未能反映 `se_hac` 的实际情况。
    """`covariance_type == "failed"` exactly when `se_hac` is not a robust standard error.

    Stated once and applied to every case below, because the defect this file is about was
    precisely a `covariance_type` that did not track `se_hac`.
    """
    failed = result["covariance_type"] == FAILED
    assert failed == bool(np.isnan(result["se_hac"])), result
    if failed:
        assert np.isnan(result["t_stat_hac"]), result
        assert np.isnan(result["p_value_hac"]), result
        assert result["hac_maxlags"] == 0, result


def test_a_successful_panel_fit_names_driscoll_kraay_and_applies_a_bandwidth() -> None:
    result = _fit(*_panel(40, 6))

    assert result["covariance_type"] == "driscoll_kraay"
    assert np.isfinite(result["se_hac"]) and result["se_hac"] > 0
    assert result["hac_maxlags"] >= 1
    _assert_invariant(result)


def test_a_successful_fit_without_groups_names_newey_west() -> None:
    outcome, treatment, confounders, _ = _panel(40, 6)
    result = manual_dml_timeseries(
        outcome,
        treatment,
        confounders,
        n_folds=3,
        embargo=1,
        model_y=DummyRegressor(),
        model_t=DummyRegressor(),
    )

    assert result["covariance_type"] == "newey_west"
    assert np.isfinite(result["se_hac"])
    _assert_invariant(result)


def test_one_decision_time_is_refused_rather_than_returning_a_rounding_floor() -> None:
    # 中文说明
    # 这种情形无需抛出异常就会出错，也是旧代码处理得最差的一种情形。
    #
    # 有两个决策时点时，设置 `n_folds=1` 会用第一个时点训练，用第二个时点测试。因此，只有一个决策时点有有效残差，但 `n_valid = 60` 仍能通过至少 50 行的检查。在加入前置条件之前，用这组测试数据在 `origin/main` 上测得：
    #
    #     covariance_type = "driscoll_kraay"      hac_maxlags = 1
    #     se_iid          = 0.1237                se_hac      = 3.69e-16
    #     t_stat_hac      = 2.28e15               p_value_hac = 2.80e-16
    #
    # 这个结果通过了 `register_causal_run` 的有限性检查。没有异常，没有回退，也没有 NaN，却得到一个看似稳健、比 HC0 标准误小十六个数量级的标准误，以及一个相应极小的 p 值。
    #
    # 已登记的结果都不会出现这种情况。`causal_runs` 中来自七个案例研究的二十条记录在拟合时都使用了 `n_folds=5`，而 `n_periods` 至少等于测试折数。这项检查针对的是这种配置，并非已有记录中的某一条。
    """The case that needs no exception, and the one the old code got most wrong.

    `n_folds=1` over two decision times trains on the first and tests on the second, so the
    residuals are valid at exactly one decision time while `n_valid = 60` clears the
    50-row guard. Measured on this fixture against `origin/main`, before the precondition:

        covariance_type = "driscoll_kraay"      hac_maxlags = 1
        se_iid          = 0.1237                se_hac      = 3.69e-16
        t_stat_hac      = 2.28e15               p_value_hac = 2.80e-16

    and `register_causal_run`'s finiteness check accepted it. No exception, no fallback,
    no NaN - a robust-looking standard error sixteen orders of magnitude below the HC0 one
    and a p-value to match.

    Nothing registered can reach it: all twenty rows in `causal_runs` across seven case
    studies were fitted at `n_folds=5`, and `n_periods` is at least the number of test
    folds. The guard is for the configuration, not for a row that exists.
    """
    outcome, treatment, confounders, groups = _panel(2, 60)

    with pytest.warns(RuntimeWarning, match="at least two decision times"):
        result = _fit(outcome, treatment, confounders, groups, n_folds=1, embargo=0)

    assert result["n_obs"] >= 50
    assert result["n_periods"] == 1
    assert result["covariance_type"] == FAILED
    _assert_invariant(result)
    # HC0 的数值仍然保留，并以能准确标明其含义的名称报告。
    assert np.isfinite(result["se_iid"]) and result["se_iid"] > 0


def test_the_seeded_fallback_would_have_passed_every_downstream_guard() -> None:
    # 中文说明
    # 为什么要用 NaN，而不用标明为 HC0 的数值。
    #
    # 即使给回退结果加上标签，`se_hac` 中仍然存放着一个浮点数，`register_causal_run` 的有限性检查、`t_stat_hac` 和 `p_value_hac` 都会接受它。下面的检查与该有限性检查的做法相同，因此，只要失败路径再次开始返回数值，无论标签写什么，测试都会失败。
    """Why NaN and not a labelled HC0 number.

    A labelled fallback still puts a float in `se_hac`, and `register_causal_run`'s
    finiteness check, `t_stat_hac` and `p_value_hac` all accept it. The check below is what
    that check does, so the test fails if the failure path ever starts returning a number
    again, whatever it is labelled.
    """
    outcome, treatment, confounders, groups = _panel(2, 60)

    with pytest.warns(RuntimeWarning):
        result = _fit(outcome, treatment, confounders, groups, n_folds=1, embargo=0)

    import math

    assert not all(math.isfinite(float(result[name])) for name in ("theta", "se_hac"))


def test_a_numerical_failure_reports_failed_rather_than_the_hc0_value(monkeypatch) -> None:
    outcome, treatment, confounders, groups = _panel(40, 6)
    seen: dict[str, float] = {}

    import statsmodels.regression.linear_model as smlm

    original = smlm.RegressionResults.get_robustcov_results

    def raising(self, *args, **kwargs):
        seen["hc0"] = float(np.sqrt(self.cov_HC0[1, 1]))
        raise np.linalg.LinAlgError("singular matrix")

    monkeypatch.setattr(smlm.RegressionResults, "get_robustcov_results", raising)
    with pytest.warns(RuntimeWarning, match="robust covariance failed"):
        result = _fit(outcome, treatment, confounders, groups)
    monkeypatch.setattr(smlm.RegressionResults, "get_robustcov_results", original)

    assert result["covariance_type"] == FAILED
    _assert_invariant(result)
    # 这个数值与旧代码会以 `se_hac` 的名义报告的值逐位相同，正因如此，当 DK/IID 比值为 1.0 时，回退结果与稳健估计结果无法区分。
    assert result["se_iid"] == pytest.approx(seen["hc0"])


def test_an_unusable_variance_that_does_not_raise_is_still_failed(monkeypatch) -> None:
    # 中文说明
    # 协方差估计未抛出异常却返回非正方差时，也走同一条失败路径。
    #
    # 否则，`covariance_type` 会显示 `driscoll_kraay`，而 `se_hac` 却是 NaN，本文件所依据的不变量就不再成立。
    """A covariance that comes back non-positive without raising takes the same path.

    Otherwise `covariance_type` would say `driscoll_kraay` while `se_hac` was NaN, and the
    invariant this file rests on would not hold.
    """
    outcome, treatment, confounders, groups = _panel(40, 6)

    import statsmodels.regression.linear_model as smlm

    class _Degenerate:
        def cov_params(self):
            return np.array([[1.0, 0.0], [0.0, -1e-12]])

    monkeypatch.setattr(
        smlm.RegressionResults,
        "get_robustcov_results",
        lambda self, *a, **k: _Degenerate(),
    )
    with pytest.warns(RuntimeWarning, match="non-positive variance"):
        result = _fit(outcome, treatment, confounders, groups)

    assert result["covariance_type"] == FAILED
    _assert_invariant(result)


def test_a_programming_error_propagates_instead_of_degrading_to_hc0(monkeypatch) -> None:
    # 中文说明
    # 修复措施中会最先起作用的那一部分。
    #
    # `except Exception` 曾吞掉这几行中的 `TypeError` 或 `AttributeError`，并以稳健标准误的名义返回一个 HC0 值。这个函数出现缺陷时，必须抛出异常。
    """The half of the fix that will fire first.

    `except Exception` swallowed a `TypeError` or an `AttributeError` in those lines and
    returned an HC0 number under the robust name. A defect in this function must raise.
    """
    outcome, treatment, confounders, groups = _panel(40, 6)

    import statsmodels.regression.linear_model as smlm

    def broken(self, *args, **kwargs):
        raise TypeError("get_robustcov_results() got an unexpected keyword argument")

    monkeypatch.setattr(smlm.RegressionResults, "get_robustcov_results", broken)

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _fit(outcome, treatment, confounders, groups)


def test_too_few_rows_to_fit_does_not_name_an_estimator() -> None:
    # 中文说明
    # 提前返回时也有同样的误报：数值结果全是 NaN，`covariance_type` 却仍给出了估计量名称。
    """The early return had the same lie: all-NaN, and `covariance_type` named a estimator."""
    outcome, treatment, confounders, groups = _panel(6, 4)

    result = _fit(outcome, treatment, confounders, groups)

    assert result["n_obs"] < 50
    assert result["covariance_type"] == FAILED
    _assert_invariant(result)


def test_a_failed_observed_covariance_withholds_the_refutation_verdict(monkeypatch) -> None:
    # 中文说明
    # 引入 NaN 会导致的回归问题，也是这项检查不可省略的原因。
    #
    # `empirical_permutation_p` 统计安慰剂抽样结果中至少与观测结果同样极端的次数。与 NaN 进行的每一次 `>=` 比较都返回 False，因此，当观测 t 统计量为 NaN 时，被计为极端的安慰剂结果数为零，检验便会返回它能给出的最小 p 值 `1 / (n + 1)`。移除检查并抽样 24 次后，实测结果为 `empirical_p = 0.04`、`observed_t_stat = nan`、`refutation_class = "Passes"`。据此发布的结论是该效应通过了置换检验，可作为比较基准的观测统计量根本没有定义。安慰剂拟合本身都成功了，因此本次运行的其他部分看起来都很正常。
    #
    # 抽样次数影响这个缺陷的表现。只要 `1 / (n + 1) >= 0.05`，`classify_refutation` 就会返回 "Underpowered"，因此成功抽样不足 20 次时，同一缺陷就会被检验功效不足的结论掩盖。案例研究各抽样 100 次。
    #
    # `run_resolved_causal_request` 会在有限性检查时拒绝这次拟合，使结果无法进入登记表。第 15 章的笔记本直接调用 `run_dml_analysis`，不会在这一步拒绝拟合，因此这些笔记本的读者原本会看到上述结论。
    """The regression the NaN introduces, and the reason the guard is not optional.

    `empirical_permutation_p` counts placebo draws at least as extreme as the observed
    one. Every `>=` comparison against NaN is False, so a NaN observed t-statistic scores
    zero placebos as extreme and the test returns the smallest p-value it can produce,
    `1 / (n + 1)`. Measured with the guard removed and 24 draws: `empirical_p = 0.04`,
    `observed_t_stat = nan`, `refutation_class = "Passes"` - a published verdict that the
    effect survives permutation, computed against an undefined observed statistic. The
    placebo fits themselves succeed, so nothing else in the run looks wrong.

    The draw count matters to what the failure looks like. `classify_refutation` returns
    "Underpowered" whenever `1 / (n + 1) >= 0.05`, so below 20 successful draws the same
    defect is masked by the underpowered answer. The case studies run 100.

    `run_resolved_causal_request` refuses the fit at its finiteness check before this
    reaches a registry. The chapter-15 notebooks call `run_dml_analysis` directly and do
    not, which is who would have read the verdict.
    """
    import pandas as pd

    from case_studies.utils import causal

    real = causal.manual_dml_timeseries
    calls = {"n": 0}

    def observed_fails_placebos_succeed(*args, **kwargs):
        result = real(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] > 1:
            return result
        # 只有观测数据的拟合结果失去协方差估计，每次安慰剂抽样仍保留各自的协方差估计。
        return {
            **result,
            "se_hac": np.nan,
            "t_stat_hac": np.nan,
            "p_value_hac": np.nan,
            "covariance_type": FAILED,
            "hac_maxlags": 0,
        }

    monkeypatch.setattr(causal, "manual_dml_timeseries", observed_fails_placebos_succeed)

    rng = np.random.default_rng(7)
    n_periods, n_entities = 120, 8
    timestamps = pd.to_datetime("2020-01-01") + pd.to_timedelta(
        np.repeat(np.arange(n_periods), n_entities), unit="D"
    )
    n = timestamps.size
    treatment = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": np.tile([f"e{i}" for i in range(n_entities)], n_periods),
            "treat": treatment,
            "conf": rng.normal(size=n),
            "outcome": treatment + rng.normal(size=n),
        }
    )

    with pytest.warns(RuntimeWarning, match="observed t-statistic is not finite"):
        results = causal.run_dml_analysis(
            frame,
            "treat",
            "outcome",
            ["conf"],
            n_folds=3,
            embargo=1,
            n_placebo=24,
            block_size=5,
            horizon=1,
            time_col="timestamp",
            entity_col="symbol",
            model_y=DummyRegressor(),
            model_t=DummyRegressor(),
        )

    assert calls["n"] > 1, "the placebo draws must have run, or the test proves nothing"
    assert results["dml_result"]["covariance_type"] == FAILED
    # 不作任何判定，以免与 NaN 比较后得出最小 p 值。
    assert results["refutation"] == {}


def test_the_permutation_p_value_refuses_a_non_finite_observed_statistic() -> None:
    # 中文说明
    # 同一缺陷也出现在下一层，第 15 章的笔记本会直接调用这一层。
    #
    # `run_dml_analysis` 的检查能保护经由它的调用方。`15_causal_estimation/03_econml_dml.py:579` 和 `04_dml_crypto_regime.py:725` 各自用观测到的 t 统计量直接调用 `empirical_permutation_p`。如果底层函数没有这项检查，那么即使协方差估计失败，这两个笔记本原本也会为该次拟合发布 `1 / (n + 1)` 的 p 值。按它们各自的 100 次抽样计算，该值为 0.0099，足以得到 "Passes" 的判定。
    """The same defect one layer down, where the chapter-15 notebooks reach it.

    `run_dml_analysis`'s guard covers callers that go through it.
    `15_causal_estimation/03_econml_dml.py:579` and `04_dml_crypto_regime.py:725` call
    `empirical_permutation_p` directly with their own observed t-statistic, so they would
    have published `1 / (n + 1)` - 0.0099 at their 100 draws, comfortably "Passes" - on a
    fit whose covariance failed.
    """
    from case_studies.utils.causal import empirical_permutation_p

    placebo = np.linspace(-2.0, 2.0, 40)

    assert empirical_permutation_p(placebo, observed_effect=5.0) == pytest.approx(1 / 41)

    with pytest.raises(ValueError, match="finite observed statistic"):
        empirical_permutation_p(placebo, observed_effect=float("nan"))
    with pytest.raises(ValueError, match="finite observed statistic"):
        empirical_permutation_p(placebo, observed_effect=float("inf"))


def test_the_permutation_p_value_refuses_non_finite_placebo_draws() -> None:
    # 中文说明
    # 抽样结果为 NaN 时，对该结果的比较会返回假，因此它被计为不极端，使分子偏小。两个笔记本都已经只追加有限的抽样结果。过滤应由构建数组的一方负责，如果忘记过滤，出错也不会有任何提示。
    """A NaN draw fails its own comparison and is counted as not extreme, so it shrinks
    the numerator. Both notebooks already append only finite draws; the filtering belongs
    to whoever builds the array and the failure is silent if they forget."""
    from case_studies.utils.causal import empirical_permutation_p

    placebo = np.concatenate([np.linspace(-2.0, 2.0, 39), [np.nan]])

    with pytest.raises(ValueError, match="2 non-finite of 40|1 non-finite of 40"):
        empirical_permutation_p(placebo, observed_effect=0.5)
