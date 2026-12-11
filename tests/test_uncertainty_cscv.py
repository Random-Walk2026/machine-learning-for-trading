# 中文说明
# 测试 case_studies/utils/uncertainty.py 的组合对称交叉验证（CSCV）切分，并对回测过拟合概率（PBO）做基本功能验证。
#
# 覆盖 P2.5 引入的两部分：
#
# 1. ``_cscv_split_pairs``：当 ``n_folds`` 取 {2, 3, 4} 时，检查样本内（IS）和样本外（OOS）的切分形状与平衡性，包括折数为奇数时的不对称情形。
# 2. 传入 ``fold_returns_by_hash`` 参数端到端运行 ``compute_cohort_metrics``，断言 ``pbo``、``pbo_median_oos_rank`` 和 ``pbo_mean_degradation`` 均有值，验证 ``compute_pbo`` 的字段名称及切分逻辑正确衔接。
"""Tests for case_studies/utils/uncertainty.py CSCV partition + PBO smoke.

Covers two pieces P2.5 added:

1. ``_cscv_split_pairs`` — IS/OOS partition shape and balance for
   ``n_folds`` in {2, 3, 4}, including the asymmetric odd-fold case.
2. ``compute_cohort_metrics`` end-to-end with a ``fold_returns_by_hash``
   argument, asserting that ``pbo`` / ``pbo_median_oos_rank`` /
   ``pbo_mean_degradation`` come back populated (i.e. the
   ``compute_pbo`` field-name and partition wiring is intact).
"""

from __future__ import annotations

import json
import warnings
from datetime import date, timedelta
from math import comb
from pathlib import Path

import numpy as np
import polars as pl
import pytest


@pytest.mark.parametrize(
    "n_folds, is_half, oos_half",
    [
        (2, 1, 1),  # 平衡切分
        (3, 1, 2),  # 不对称，样本外（OOS）多分一个折。
        (4, 2, 2),  # 平衡切分
    ],
)
def test_cscv_split_pairs_partition_shape(n_folds: int, is_half: int, oos_half: int) -> None:
    from case_studies.utils.uncertainty import _cscv_split_pairs

    rng = np.random.default_rng(0)
    k_variants = 5
    fold_sharpes = rng.normal(size=(n_folds, k_variants))

    is_perf, oos_perf = _cscv_split_pairs(fold_sharpes)

    expected_n = comb(n_folds, n_folds // 2)
    assert is_perf.shape == (expected_n, k_variants)
    assert oos_perf.shape == (expected_n, k_variants)

    # 对原矩阵，每组划分中样本内一行必须是 `is_half` 个折的均值，样本外一行必须是 `oos_half` 个折的均值。通过还原原始总和验证。
    for row_is, row_oos in zip(is_perf, oos_perf, strict=True):
        # 样本内均值 × is_half + 样本外均值 × oos_half == 所有折之和。
        total = fold_sharpes.sum(axis=0)
        reconstructed = row_is * is_half + row_oos * oos_half
        np.testing.assert_allclose(reconstructed, total, atol=1e-12)


def test_cscv_split_pairs_single_fold_returns_empty() -> None:
    from case_studies.utils.uncertainty import _cscv_split_pairs

    is_perf, oos_perf = _cscv_split_pairs(np.array([[1.0, 2.0, 3.0]]))
    assert is_perf.shape == (0, 3)
    assert oos_perf.shape == (0, 3)


def test_compute_cohort_metrics_populates_pbo_with_fold_returns() -> None:
    # 中文说明
    # 端到端基本验证：若为至少 2 个变体提供 ``fold_returns_by_hash``，且每个变体至少有 2 个折，返回的 PBO 字段都不能为 null。
    #
    # P2.5 之前的代码调用了 ``compute_pbo(fs, fs)``，并读取了错误的 PBOResult 属性名；这两项缺陷都会在此表现为 NULL。
    """End-to-end smoke: PBO fields must come back non-null when
    ``fold_returns_by_hash`` is supplied for >=2 variants with >=2 folds.

    The pre-P2.5 code called ``compute_pbo(fs, fs)`` and read the wrong
    PBOResult attribute names — both bugs would surface here as NULLs.
    """
    from case_studies.utils.uncertainty import compute_cohort_metrics

    rng = np.random.default_rng(7)
    n_periods = 252
    timestamps = pl.datetime_range(
        start=pl.datetime(2020, 1, 1),
        end=pl.datetime(2020, 12, 31),
        interval="1d",
        eager=True,
    ).head(n_periods)

    def _make_frame(mu: float) -> pl.DataFrame:
        ret = rng.normal(loc=mu / 252, scale=0.01, size=n_periods)
        return pl.DataFrame({"timestamp": timestamps, "ret": ret})

    # 三个“变体”分别用哈希形状的键标记。32 个十六进制字符可满足下游的外键格式约定，但本测试只需要稳定的字典键。
    returns_by_hash = {f"{i:032x}": _make_frame(mu=mu) for i, mu in enumerate([0.05, 0.08, 0.12])}

    n_folds = 4
    fold_returns_by_hash = {
        h: rng.normal(loc=0.0, scale=1.0, size=n_folds) for h in returns_by_hash
    }

    out = compute_cohort_metrics(
        returns_by_hash,
        periods_per_year=252,
        fold_returns_by_hash=fold_returns_by_hash,
        rademacher_n_simulations=50,
        rademacher_seed=0,
    )

    assert out, "compute_cohort_metrics returned empty dict — alignment failed"
    assert out["leader_hash"] in returns_by_hash
    assert out["k_variants"] == 3

    # PBO 字段必须有值，这是直接针对原缺陷的检查。
    assert out["pbo"] is not None
    assert 0.0 <= out["pbo"] <= 1.0
    assert out["pbo_n_combinations"] == float(comb(n_folds, n_folds // 2))
    assert out["pbo_median_oos_rank"] is not None
    assert out["pbo_mean_degradation"] is not None
    assert out["pbo_n_folds"] == float(n_folds)


def test_an_overlay_that_sits_out_the_first_sessions_still_gets_a_paired_bootstrap() -> None:
    # 中文说明
    # 风险叠加的目的之一就是在某些时段不入场，这不能导致它失去被比较的资格。
    #
    # 两条序列传入自助抽样时已按时间戳对齐，两边的位置 i 表示同一交易时段。若分别处理两边，就会各自裁掉开头的零值段。基准策略已交易而挑战策略仍处于空仓时，挑战策略会因此变短，使等长条件拒绝这组配对。``17_risk_management`` 曾因这一点对每项风险叠加都报错。应同步裁剪一次，只剔除两边都尚未持仓的共同前缀。
    """A risk overlay exists to sit out sessions, and that must not cost it the comparison.

    The two series reach the bootstrap pre-aligned on the timestamp, so position i is the same
    session on both sides. Coercing each side on its own breaks that: the leading run of zeros
    is trimmed per series, so a challenger that stays flat while its carrier trades comes out
    shorter and the equal-length precondition refuses the pair. ``17_risk_management`` raised on
    every overlay for this reason. The trim has to be taken once, over both sides, so that what
    is dropped is the prefix where neither side had a position.
    """
    from case_studies.utils.uncertainty import compute_paired_uncertainty

    rng = np.random.default_rng(3)
    baseline = rng.normal(0.0004, 0.01, size=60)
    challenger = baseline + rng.normal(0.0, 0.002, size=60)
    # 基准策略最初交易的三个时段，风险叠加策略均未入场。
    challenger[:3] = 0.0

    paired = compute_paired_uncertainty(
        challenger, baseline, n_boot=20, seed=5, challenger_overlays_baseline=True
    )

    assert paired["bootstrap_n"] == 20.0
    assert np.isfinite(paired["sharpe_diff"])
    assert paired["sharpe_diff_ci95_lo"] <= paired["sharpe_diff"] <= paired["sharpe_diff_ci95_hi"]


def test_a_paired_bootstrap_keeps_the_sessions_the_overlay_sat_out() -> None:
    # 中文说明
    # 只剔除开头双方都没有交易的时段。
    #
    # 若基准策略交易而叠加策略选择不参与，正是比较所要衡量的效果可能最大的时段，不论它出现在样本开头还是中间。若要求两边的收益都非零才开始取样，就会删掉这些行，恰好在检验叠加作用的方向上把实测差距拉向零。联合裁剪对应于“首次信号前的行情柱”这一概念：任一方首次持仓，样本即开始。
    """Only the leading sessions on which NEITHER side traded are dropped.

    A session the carrier traded and the overlay sat out is the largest instance of the effect
    the comparison exists to measure, whether it falls at the start of the sample or in the
    middle. Starting the sample where both sides are non-zero would delete exactly those rows
    and pull the measured difference toward zero in the direction the overlay is being tested
    for. The trim is the joint analogue of "bars before the first signal", so the sample starts
    where anything first held a position.
    """
    from case_studies.utils.uncertainty import joint_returns

    # 双方均空仓 | 仅基准策略持仓 | 双方均交易 | 叠加策略不参与
    baseline = np.array([0.0, 0.0, 0.01, 0.02, 0.015, 0.03, -0.01])
    challenger = np.array([0.0, 0.0, 0.00, 0.00, 0.012, 0.03, -0.02])

    c, b = joint_returns(challenger, baseline, challenger_overlays_baseline=True)

    # 删除开头的两个时段，保留只有基准策略交易的两个时段。
    assert c.size == b.size == 5
    np.testing.assert_allclose(b, baseline[2:])
    np.testing.assert_allclose(c, challenger[2:])


def test_an_overlay_flat_for_the_whole_sample_is_compared_rather_than_refused() -> None:
    # 中文说明
    # 整个样本期始终空仓，本身就是风险叠加的结果。
    #
    # 如果要求双方都已交易才开始，这组配对完全没有起始时段，自助抽样会返回空映射，`17_risk_management` 随之报错。实际上，风险叠加策略在每个时段都作了决策，收益都是零。此时两者的夏普差就等于基准策略在其实际交易时段夏普比率的相反数。
    """Holding nothing all sample is an answer about the overlay, not an absence of data.

    Under a both-sides-traded start rule this pair has no starting session at all, so the
    bootstrap returns an empty mapping and `17_risk_management` raises. The overlay did make a
    decision on every one of these sessions; its return was zero. The difference is then the
    carrier's own Sharpe, negated, over the sessions the carrier traded.
    """
    from case_studies.utils.uncertainty import _sample_stats, compute_paired_uncertainty

    rng = np.random.default_rng(7)
    baseline = rng.normal(0.0006, 0.01, size=50)
    challenger = np.zeros(50)

    paired = compute_paired_uncertainty(
        challenger, baseline, n_boot=20, seed=2, challenger_overlays_baseline=True
    )

    assert paired
    assert paired["sharpe_diff"] == pytest.approx(-_sample_stats(baseline, 252).sharpe)


def test_a_strategy_is_not_charged_for_the_sessions_before_its_first_signal() -> None:
    # 中文说明
    # 默认配对必须剔除挑战策略的预热期。
    #
    # 策略回测的日收益从第一根行情柱起记录，往往早于首个信号，所以序列以一串零开头；相比较的等权基准则从第一个对齐时段就已持仓。这些行对策略属于正式样本开始之前，若保留，会在与任一基准比较时压低策略的夏普比率。它与风险叠加恰属相反情形，因此调用方必须明示是哪类配对，不能一条规则包办两者。
    """The default pairing drops the challenger's warmup, and it has to.

    A strategy backtest's daily returns begin at the first bar, not at the first signal, so the
    series carries a leading run of zeros while the equal-weight benchmark it is compared
    against is invested from the first joined session. Those rows are pre-sample for the
    strategy rather than a result, and keeping them would deflate its Sharpe against every
    benchmark. This is the mirror of the risk-overlay case, which is why the caller has to say
    which pair it holds rather than one rule serving both.
    """
    from case_studies.utils.uncertainty import compute_paired_uncertainty, joint_returns

    rng = np.random.default_rng(19)
    benchmark = rng.normal(0.0005, 0.008, size=60)
    strategy = rng.normal(0.0009, 0.011, size=60)
    # 基准已经持仓，而前八个时段内策略还没有发出信号。
    strategy[:8] = 0.0

    c, b = joint_returns(strategy, benchmark)

    assert c.size == b.size == 52
    np.testing.assert_allclose(c, strategy[8:])
    np.testing.assert_allclose(b, benchmark[8:])

    # 自助抽样结果也与其内部执行的规范化处理一致。
    paired = compute_paired_uncertainty(strategy, benchmark, n_boot=20, seed=4)
    overlay_reading = compute_paired_uncertainty(
        strategy, benchmark, n_boot=20, seed=4, challenger_overlays_baseline=True
    )
    assert paired["sharpe_diff"] > overlay_reading["sharpe_diff"]


def test_joint_returns_refuses_a_pair_that_did_not_arrive_aligned() -> None:
    # 中文说明
    # 两边的位置 i 必须事先代表同一时段，这里没有信息可用于恢复时间对齐。
    """Position i must already be the same session; there is no way to recover it here."""
    from case_studies.utils.uncertainty import joint_returns

    with pytest.raises(ValueError, match="must arrive aligned"):
        joint_returns(np.ones(10), np.ones(9))


def test_a_paired_bootstrap_refuses_two_series_of_different_lengths() -> None:
    # 中文说明
    # 若直接按较短一边截取，就会悄然把不同交易时段配成一对。
    """Truncating to the shorter one would silently compare different sessions."""
    from case_studies.utils.uncertainty import compute_paired_uncertainty

    rng = np.random.default_rng(11)
    baseline = rng.normal(0.0004, 0.01, size=40)

    assert compute_paired_uncertainty(baseline[:30], baseline, n_boot=10, seed=1) == {}


def test_bootstrap_uncertainty_uses_seeded_generator() -> None:
    from case_studies.utils.uncertainty import (
        compute_backtest_uncertainty,
        compute_independent_diff_uncertainty,
        compute_paired_uncertainty,
    )

    rng = np.random.default_rng(17)
    baseline = rng.normal(0.0002, 0.01, size=80)
    challenger = baseline + rng.normal(0.0001, 0.002, size=80)

    backtest = compute_backtest_uncertainty(challenger, n_boot=20, seed=41)
    paired = compute_paired_uncertainty(challenger, baseline, n_boot=20, seed=41)
    independent = compute_independent_diff_uncertainty(
        challenger,
        baseline[:60],
        n_boot=20,
        seed=41,
    )

    assert backtest["bootstrap_n"] == 20.0
    assert paired["bootstrap_n"] == 20.0
    assert independent["bootstrap_n"] == 20.0
    assert backtest == compute_backtest_uncertainty(challenger, n_boot=20, seed=41)
    assert paired == compute_paired_uncertainty(challenger, baseline, n_boot=20, seed=41)
    repeated_independent = compute_independent_diff_uncertainty(
        challenger,
        baseline[:60],
        n_boot=20,
        seed=41,
    )
    assert independent.keys() == repeated_independent.keys()
    np.testing.assert_allclose(
        list(independent.values()),
        list(repeated_independent.values()),
        equal_nan=True,
    )


def test_sparse_bootstrap_samples_do_not_emit_correlation_warnings() -> None:
    from case_studies.utils.uncertainty import compute_backtest_uncertainty

    sparse_returns = np.r_[np.zeros(70), np.ones(10) * 0.01]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = compute_backtest_uncertainty(sparse_returns, n_boot=100, seed=0)

    assert result["bootstrap_n"] == 100.0


def test_where_a_benchmark_pair_starts_is_pinned_by_what_it_returns() -> None:
    # 中文说明
    # 只保留一套生成逻辑，直接检验起算规则本身应满足的性质。
    #
    # ``20_strategy_synthesis/01_aggregate_synthesis.py`` 原来有自己的联合规范化函数 ``_joint_coerce``，而 ``case_studies/utils/paired_metrics.py`` 调用的是 ``joint_returns``。两条路径都为相同的阶段转换写入 ``backtest_paired_metrics``。如果只改其中一处，一行的 ``sharpe_diff`` 就会取决于最后执行的是哪条路径。现在重复实现已经移除，第 20 章调用共用的辅助函数，测试也就没有另一份实现可供对照。
    #
    # 原先的测试要保护的是起算规则本身。现在直接检验这条规则：比较策略与基准时，只保留双方收益均为有限值的时段，样本从第一个双方都在交易的时段开始。测试直接对返回结果作断言。如果在测试里再写一份参考算法，只是把重复代码搬到了另一个文件。
    #
    # 测试显式构造配对。决定起算点的边界情形是，较早开始交易的一方在另一方首次入场当天的收益恰好为零。从连续分布随机抽样，抽到这一精确零值的概率为零。
    """One producer, and the start rule stated as a property rather than as an agreement.

    ``20_strategy_synthesis/01_aggregate_synthesis.py`` carried its own copy of the joint
    coercion, ``_joint_coerce``, while ``case_studies/utils/paired_metrics.py`` reached
    ``joint_returns``. Both wrote ``backtest_paired_metrics`` for the same stage
    transitions, so a change to one and not the other made ``sharpe_diff`` for a row depend
    on which producer ran last. The copy is gone and Ch20 calls the shared helper, so there
    is no second implementation left for a test to check the first against.

    What that test was really protecting is the rule itself, and this pins it directly: for
    a strategy against a benchmark the sample keeps only sessions finite on both sides, and
    opens on the first session where both are trading. Asserted on what comes back rather
    than against a second copy of the arithmetic, because a reference implementation in the
    test would be the same duplication one file further away.

    The pairs are built rather than drawn at random, because the session the rule turns on
    is one where the earlier starter posts an exactly zero return on the later starter's
    opening day, and a continuous distribution never produces one.
    """
    from case_studies.utils.uncertainty import joint_returns

    pairs = [
        # 边界情形：挑战策略首次交易的时段，基准策略的收益为零。
        (
            np.array([0.0, 0.0, 0.0, 0.011, 0.018, -0.009, 0.021]),
            np.array([0.01, -0.02, 0.015, 0.0, 0.02, -0.01, 0.03]),
        ),
        # 对称情形：基准策略首次交易的时段，挑战策略的收益为零。
        (
            np.array([0.012, -0.004, 0.0, 0.011, 0.018, -0.009, 0.021]),
            np.array([0.0, 0.0, 0.015, 0.02, 0.02, -0.01, 0.03]),
        ),
        # 双方在同一起始时段的收益都为零。
        (
            np.array([0.0, 0.0, 0.0, 0.011, 0.018]),
            np.array([0.0, 0.0, 0.0, 0.02, -0.01]),
        ),
        # 样本中间出现非有限值，双方同时删除该位置。
        (
            np.array([0.0, 0.01, np.nan, 0.011, 0.018]),
            np.array([0.02, 0.0, 0.005, 0.02, -0.01]),
        ),
    ]
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(5, 40))
        challenger = rng.normal(0.0, 0.01, n)
        baseline = rng.normal(0.0, 0.01, n)
        challenger[: rng.integers(0, 6)] = 0.0
        baseline[: rng.integers(0, 6)] = 0.0
        challenger[rng.integers(0, n)] = 0.0
        baseline[rng.integers(0, n)] = 0.0
        pairs.append((challenger, baseline))

    for challenger, baseline in pairs:
        kept_c, kept_b = joint_returns(challenger, baseline)

        assert kept_c.size == kept_b.size, "a paired bootstrap refuses a misaligned pair"
        assert np.isfinite(kept_c).all() and np.isfinite(kept_b).all()

        finite = np.isfinite(challenger) & np.isfinite(baseline)
        survivors_c = np.asarray(challenger, dtype=np.float64)[finite]
        survivors_b = np.asarray(baseline, dtype=np.float64)[finite]
        both_trading = (survivors_c != 0.0) & (survivors_b != 0.0)

        if not both_trading.any():
            assert kept_c.size == 0, "no session where both traded is no sample"
            continue

        # 样本是双方收益均为有限值的时段序列的一个后缀，从第一个双方都在交易的时段开始。这个后缀内的时段保持原序，全部保留。
        assert kept_c.size == survivors_c.size - int(np.flatnonzero(both_trading)[0])
        np.testing.assert_allclose(kept_c, survivors_c[survivors_c.size - kept_c.size :])
        np.testing.assert_allclose(kept_b, survivors_b[survivors_b.size - kept_b.size :])
        assert kept_c[0] != 0.0 and kept_b[0] != 0.0
        assert not (
            (survivors_c[: survivors_c.size - kept_c.size] != 0.0)
            & (survivors_b[: survivors_b.size - kept_b.size] != 0.0)
        ).any(), "no earlier session had both sides trading"


def test_the_ch20_producer_can_say_which_pairing_it_holds() -> None:
    # 中文说明
    # 原先的副本没有让调用方明确指定起算规则；无法表达区别的生产端必然会算错一种配对。
    #
    # 第 20 章的 ``_joint_coerce`` 写死了双方均已交易的起算规则。策略相比基准时，挑战策略开头的一串零是首个信号出现前的预热，该规则适用。风险叠加相比它自己的基准策略时，挑战策略空仓属于主动持仓选择，正是比较的对象。裁掉这些行会在要检验的方向上把实测差距拉向零，而旧副本无法区分这两种情形。
    #
    # 当前该笔记本只构造第一类配对。重要的是现在可以明确表达第二类，未来增加风险叠加配对只需传一个关键字参数，无须为另一条规则再复制一份规范化实现。
    #
    # 测试直接从笔记本源代码提取第 20 章使用的真实函数。如果只在测试中手工把标志传给共用辅助函数，就无法检查生产方如何传它。
    """The copy took no position, and a producer that cannot say gets one pair type wrong.

    Ch20's ``_joint_coerce`` hard-coded the both-sides-traded rule. That is right for a
    strategy against a benchmark, where the challenger's leading zeros are warmup before its
    first signal, and wrong for a risk overlay against its own carrier, where a flat
    challenger is a position it chose to hold and is the effect the comparison exists to
    measure. Trimming those rows pulls the measured difference toward zero in exactly the
    direction the overlay is under test, and nothing in the copy could express the
    difference.

    Every pair this notebook builds today is the first kind. The point is that the second is
    now sayable, so a future overlay pair is a keyword rather than a second copy of the
    coercion with the other rule in it.

    Ch20's real function is lifted out of the notebook source rather than reimplemented,
    because a test that passes the flag to the shared helper by hand cannot see what the
    producer does with it.
    """
    import ast

    from case_studies.utils.uncertainty import compute_paired_uncertainty, joint_returns

    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "20_strategy_synthesis" / "01_aggregate_synthesis.py").read_text()
    tree = ast.parse(source)
    wanted = {"_populate_pair", "_min_paired_n"}
    definitions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in definitions} == wanted
    namespace: dict = {
        "np": np,
        "pl": pl,
        "joint_returns": joint_returns,
        "compute_paired_uncertainty": compute_paired_uncertainty,
        "compute_independent_diff_uncertainty": lambda *a, **k: {},
    }
    exec(  # noqa: S102 - running the producer itself is the point of the check
        compile(ast.Module(body=definitions, type_ignores=[]), "01_aggregate_synthesis", "exec"),
        namespace,
    )
    populate_pair = namespace["_populate_pair"]

    # 挑战策略开头六个时段保持空仓，基准策略同时在交易。
    rng = np.random.default_rng(5)
    baseline = rng.normal(0.0005, 0.01, 40)
    challenger = baseline + rng.normal(0.0, 0.002, 40)
    challenger[:6] = 0.0
    frames = [
        pl.DataFrame(
            {
                "timestamp": [date(2020, 1, 1) + timedelta(days=i) for i in range(40)],
                "ret": list(values),
            }
        )
        for values in (challenger, baseline)
    ]

    as_benchmark = populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "equal_weight",
        *frames,
        252,
        "fwd_ret_5d",
        challenger_overlays_baseline=False,
    )
    as_overlay = populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "risk_overlay_leader",
        *frames,
        252,
        "fwd_ret_5d",
        challenger_overlays_baseline=True,
    )

    assert as_benchmark["n_overlap"] == 34, "warmup before the challenger's first signal"
    assert as_overlay["n_overlap"] == 40, "six sessions the overlay chose to sit out"
    assert as_benchmark["sharpe_diff"] != as_overlay["sharpe_diff"], (
        "if the two shapes agreed, neither the keyword nor this test would be worth having"
    )


def test_the_overlay_trim_starts_at_the_earlier_of_the_two_first_sessions() -> None:
    # 中文说明
    # 风险叠加采用另一条规则：只要任一方开始持仓，样本随即开始。
    """The overlay rule is the mirror: the sample opens as soon as anything held a position."""
    from case_studies.utils.uncertainty import joint_returns

    baseline = np.array([0.0, 0.0, 0.01, 0.02, 0.0, 0.03])
    challenger = np.array([0.0, 0.012, 0.0, 0.0, 0.0, 0.02])

    c, b = joint_returns(challenger, baseline, challenger_overlays_baseline=True)

    assert c.size == b.size == 5
    np.testing.assert_allclose(c, challenger[1:])
    np.testing.assert_allclose(b, baseline[1:])


def test_a_full_mode_synthesis_refuses_a_registry_set_it_cannot_see() -> None:
    # 中文说明
    # 之前，一次有缺陷的运行从其输出上看与正常运行没有区别。
    #
    # 2026-08-28 的一次综合分析在仅含九个注册表中三个的工作树里运行，却给自己的结果加上生产标记，并在描述九个案例的正文下发布了一个留出期夏普比率。笔记本针对每个缺失的注册表仅打印一行 ``[MISSING]`` 就继续执行，几小时后推送前的检查才发现问题。
    #
    # 拒绝不完整输入的逻辑直接从笔记本提取。若在测试中手工重写条件，就看不到真实生产逻辑如何使用它。
    """The bad run was indistinguishable from a good one in its own output.

    On 2026-08-28 a synthesis run from a worktree carrying three of the nine registries
    stamped itself production and published a holdout Sharpe under prose describing nine
    case studies. The notebook printed a ``[MISSING]`` line per
    absent registry and carried on; the push gate caught it, several hours later.

    The refusal is lifted out of the notebook rather than reimplemented, because a test that
    rebuilds the condition by hand cannot see what the producer does with it.
    """
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "20_strategy_synthesis" / "01_aggregate_synthesis.py").read_text()
    tree = ast.parse(source)
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "refuse_partial_full_mode"
    ]
    assert len(definitions) == 1, "the notebook no longer defines its full-mode precondition"
    namespace: dict = {}
    exec(  # noqa: S102 - running the producer itself is the point of the check
        compile(ast.Module(body=definitions, type_ignores=[]), "01_aggregate_synthesis", "exec"),
        namespace,
    )
    refuse = namespace["refuse_partial_full_mode"]

    nine = [f"cs{i}" for i in range(9)]
    complete = {"expected": nine, "subset": [], "unreadable": [], "empty": []}

    # 这本笔记本原本就用来汇总完整的案例集合。
    refuse(**complete)

    # 注册表文件缺失，或文件存在却为空，任一情形都应中止完整模式的运行，并在消息中逐个指出受影响的案例以及属于哪一种问题。
    for field, offenders in (("unreadable", ["cs3"]), ("empty", ["cs7", "cs8"])):
        with pytest.raises(RuntimeError) as raised:
            refuse(**{**complete, field: offenders})
        for cs in offenders:
            assert cs in str(raised.value)

    # 子集运行是按案例分别驱动的路径，因此同一套不完整注册表仍可通过，不应误判为全量发布。
    refuse(**{**complete, "subset": ["cs0"], "empty": ["cs7"]})

    # 已预填数据的测试注册表不是生产存储，这一例外必须显式选择。
    refuse(**{**complete, "empty": ["cs7"], "enforce": False})


def test_a_subset_synthesis_run_leaves_the_chapter_artifacts_alone(tmp_path: Path) -> None:
    # 中文说明
    # 完整性检查与导出逻辑必须一致，旧版并未做到。
    #
    # 上面的拒绝提示告诉读者，子集模式可只更新一个案例。但导出代码曾无条件写入全章的每张表，因此通过这一路径时，一个案例的内容会覆盖九个案例的整套表格，恰好破坏了完整性检查要保护的读者可见产物。直接对文件作断言，因为实际缺陷就是文件被改写。
    """The completeness check and the export block have to agree, and they did not.

    The refusal above tells a reader that a subset run repopulates one case study. The
    export block wrote every chapter-wide table unconditionally, so taking that route
    replaced nine case studies' worth of tables with one's - the same reader-facing artifact
    the check exists to protect. Asserted on the files, because
    the defect was that the files changed.
    """
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "20_strategy_synthesis" / "01_aggregate_synthesis.py").read_text()
    tree = ast.parse(source)
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "write_chapter_artifacts"
    ]
    assert len(definitions) == 1, "the notebook no longer routes its exports through one writer"
    namespace: dict = {"json": json, "pl": pl, "Path": Path}
    exec(  # noqa: S102 - running the producer itself is the point of the check
        compile(ast.Module(body=definitions, type_ignores=[]), "01_aggregate_synthesis", "exec"),
        namespace,
    )
    write_chapter_artifacts = namespace["write_chapter_artifacts"]

    complete = pl.DataFrame({"case_study": [f"cs{i}" for i in range(9)], "sharpe": [0.1] * 9})
    frames = {"backtest_comparison.parquet": complete, "absent.parquet": None}
    documents = {"all_synthesis.json": {"cs0": 1}}

    written = write_chapter_artifacts(tmp_path, frames, documents, subset=[])
    assert written == ["backtest_comparison.parquet", "all_synthesis.json"]
    assert not (tmp_path / "absent.parquet").exists(), "a None frame writes nothing"
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}

    one = pl.DataFrame({"case_study": ["cs0"], "sharpe": [9.9]})
    assert (
        write_chapter_artifacts(
            tmp_path,
            {"backtest_comparison.parquet": one},
            {"all_synthesis.json": {"cs0": 2}},
            subset=["cs0"],
        )
        == []
    )
    after = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    assert after == before, "a subset run overwrote the artifacts that cover every case study"
