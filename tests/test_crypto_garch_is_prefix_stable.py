# 中文说明
# 加密货币 GJR-GARCH 的输出流程在计算某个时点的值时，不得读取该时点之后的结算数据。
#
# `04_model_based_features` 按计划定期重新拟合 GJR-GARCH，确保计算任一结算时点波动率的参数
# 只来自严格早于该时点的结算数据。拟合得到的特征可能通过两条途径用到未来信息，
# 这样就封住了其中一条。另一条途径是条件信息集，直到滤波器不再调用
# `arch_model(...).fix(params)`，这条途径才被封住。
#
# **在加密货币案例中，这个问题影响最小，也最难察觉。** 笔记本拟合模型时设置了
# `mean="Zero"`，而 `ARCHModel.fix` 用 `self.resids(self.starting_values())` 初始化递推。
# 这些残差按估计均值计算，均值为零时就等于收益率本身。因此，扩展样本时递推初值不会变，
# 对正常拟合结果做截断测试也就发现不了问题。
# 仍会变化的是 `variance_bounds`：其逐行计算的指数加权移动平均值受两个全样本统计量约束，
# 下限为 `np.var(resids) / 1e8`，上限为 `1e7 * (1 + max(resids ** 2))`。两者相差六个数量级，
# 因此只有方差触及边界时，这些约束才会影响输出值。
# 退化拟合恰好会触及边界，而 `arch` 即使得到退化拟合结果，
# 也会照常返回。
#
# 这里的每项测试都直接针对输出流程，而非整个前向滚动过程。
# `walk_forward_feature` 调用 `apply(model, X[:emit_end])` 并保留 `values[fit_end:emit_end]`，
# 而 `emit_end` 来自 `refit_boundaries`，后者只取决于 `burnin` 和 `refit_every`。
# 因此，对于一个已完成的区块，截断运行和完整运行传入的数组逐字节相同，
# 在前向滚动层面截断根本无法检验这条泄漏途径。这一点经过了实测：
# 本文件的早期草稿曾截断前向滚动过程，测试的恰好就是此次改动移除的那条输出路径，
# 结果在 420 个共有行中发现了 0 处差异。
"""The crypto GJR-GARCH emission path must not read settlements after the value it emits.

`04_model_based_features` fits GJR-GARCH on a refit schedule so the parameters behind any
settlement's volatility come from settlements strictly before it. That closes one of the two
channels a fitted feature has into the future. The other is the conditioning set, and it stayed
open until the filter stopped calling `arch_model(...).fix(params)`.

**crypto is the case where that mattered least and was hardest to see.** The notebook fits
`mean="Zero"`, and `ARCHModel.fix` seeds its recursion from `self.resids(self.starting_values())`
- residuals at the ESTIMATED mean - which under a zero mean is just the returns. So the seed
does not move when the sample is extended, and a truncation test over a healthy fit finds
nothing. What still moves is `variance_bounds`: its per-row EWMA is clamped by two whole-sample
quantities, `np.var(resids) / 1e8` below and `1e7 * (1 + max(resids ** 2))` above. Those sit six
orders of magnitude apart, so they reach an emitted value only when the variance reaches a
clamp - which is what a degenerate fit does, and `arch` returns degenerate fits without
complaint.

Every test here is written against the emission path directly rather than against a walk.
`walk_forward_feature` calls `apply(model, X[:emit_end])` and keeps `values[fit_end:emit_end]`,
and `emit_end` comes from `refit_boundaries`, which depends only on `burnin` and `refit_every`.
So a completed block gets a byte-identical array in a truncated run and a full one, and a
walk-level truncation cannot probe this channel at all. That was measured, not assumed: an
earlier draft of this file truncated the walk and reported 420 shared rows with 0 differences
against the very path this conversion removes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.temporal import garch11_conditional_volatility

arch_model = pytest.importorskip("arch").arch_model

ARCH_KW = dict(mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="StudentsT")
CUT = 1500


def _settlements(n: int = 2000, seed: int = 5) -> np.ndarray:
    # 中文说明
    # 结算收益率起初波动平缓，随后在截断点之后的 500 根 K 线中发生连环强平（代码将冲击设在 `tail[250]`）。
    #
    # 这次连环强平是测试的关键。它改变了 `variance_bounds` 使用的两个全样本统计量：`np.var(resids)` 用于设定方差下限，`max(resids ** 2)` 用于设定方差上限。因此，连强平之前各行的方差边界也会受到这次冲击的影响。
    """Quiet settlements, then a liquidation cascade 500 bars past the cut.

    The cascade is the point: it is what moves `np.var(resids)` and `max(resids ** 2)`, the two
    whole-sample quantities inside `variance_bounds`, and therefore the clamp sitting under
    every row that came before it.
    """
    rng = np.random.default_rng(seed)
    quiet = rng.normal(0.0, 0.5, CUT)
    tail = rng.normal(0.0, 0.5, n - CUT)
    tail[250] = 400.0
    return np.concatenate([quiet, tail])


HEALTHY = pd.Series({"omega": 0.02, "alpha[1]": 0.05, "gamma[1]": 0.08, "beta[1]": 0.88, "nu": 5.0})
# alpha + gamma < 0：结算收益率为负时，方差反而会减小，因此递推值会触及
# 下限。`arch` 会返回这种形式的拟合结果，不抛出异常，旧流程也会据此输出结果。
DEGENERATE = pd.Series(
    {"omega": 1e-8, "alpha[1]": 0.02, "gamma[1]": -0.30, "beta[1]": 0.90, "nu": 5.0}
)


def _arch_path(sample: np.ndarray, params: pd.Series) -> np.ndarray:
    # 中文说明
    # 原来的输出流程使用 arch 自身计算的条件波动率，再向前预测一步。
    """The emission path as it was: arch's own conditional volatility, one step advanced."""
    omega, alpha, gamma, beta = (
        float(params[name]) for name in ("omega", "alpha[1]", "gamma[1]", "beta[1]")
    )
    variance = np.asarray(arch_model(sample, **ARCH_KW).fix(params).conditional_volatility) ** 2
    forecast = omega + (alpha + gamma * (sample < 0)) * sample**2 + beta * variance
    return np.sqrt(forecast)


def _helper_path(sample: np.ndarray, params: pd.Series, seed_from: np.ndarray) -> np.ndarray:
    # 中文说明
    # 笔记本当前使用的输出流程，从训练窗口取值来初始化递推。
    """The emission path as the notebook now computes it, seeded from a training window."""
    omega, alpha, gamma, beta = (
        float(params[name]) for name in ("omega", "alpha[1]", "gamma[1]", "beta[1]")
    )
    volatility = arch_model(seed_from, **ARCH_KW).fix(params).model.volatility
    bounds = volatility.variance_bounds(seed_from)
    variance = (
        garch11_conditional_volatility(
            sample,
            mu=0.0,
            omega=omega,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            backcast=float(volatility.backcast(seed_from)),
            bounds=(float(np.min(bounds[:, 0])), float(np.max(bounds[:, 1]))),
        )
        ** 2
    )
    forecast = omega + (alpha + gamma * (sample < 0)) * sample**2 + beta * variance
    return np.sqrt(forecast)


def test_the_emitted_volatility_does_not_move_when_later_settlements_arrive() -> None:
    # 中文说明
    # 用会使旧流程失效的拟合结果检验这一性质。
    """The property, on the fit that breaks the old path."""
    settlements = _settlements()
    training = settlements[:900]  # 按重新拟合计划，训练数据严格早于截断点
    short = _helper_path(settlements[:CUT], DEGENERATE, training)
    full = _helper_path(settlements, DEGENERATE, training)[:CUT]
    # assert_array_equal 将 nan 与 nan 视为相等，因此在比较之前，先断言确实有值
    # 可供比较。对于这一拟合结果，向前一步预测的方差仍可能为负值，这是笔记本中
    # 预测运算造成的，与递推本身无关，两组结果在这些行上都是 nan。
    assert np.isfinite(short).sum() > 500
    np.testing.assert_array_equal(short, full)


def test_it_does_not_move_on_a_healthy_fit_either() -> None:
    settlements = _settlements()
    training = settlements[:900]
    short = _helper_path(settlements[:CUT], HEALTHY, training)
    full = _helper_path(settlements, HEALTHY, training)[:CUT]
    np.testing.assert_array_equal(short, full)


def test_the_previous_path_moved_which_is_why_this_one_exists() -> None:
    # 中文说明
    # 这是阴性对照。没有它，上面的断言什么也证明不了。
    """The negative control. Without it the assertion above is evidence about nothing."""
    settlements = _settlements()
    short = _arch_path(settlements[:CUT], DEGENERATE)
    full = _arch_path(settlements, DEGENERATE)[:CUT]

    assert not np.array_equal(short, full), (
        "arch's fixed-parameter path is prefix-stable on this fit, which contradicts the "
        "measurement the conversion was written for. Re-derive the reason before reverting."
    )
    # 明确限定差异应有的表现，以免程序崩溃或整条路径全为 nan 也能满足上面的断言。
    # 在截断后的方差足够小的行上，向前一步预测的方差会变成负值，
    # 两条路径对其取平方根都得到 nan，因此只比较两者都输出有限值的行。
    both = np.isfinite(short) & np.isfinite(full)
    assert both.sum() > 500, "too few emitted rows for the comparison to say anything"
    relative = np.abs(short[both] - full[both]) / np.maximum(np.abs(full[both]), 1e-30)
    assert np.isfinite(relative).all()
    assert (relative > 1e-9).sum() > 400
    assert relative.max() > 0.1


def test_the_old_path_was_stable_on_a_healthy_fit_which_is_why_this_was_missed() -> None:
    # 中文说明
    # 记录抽查会让旧代码过关的原因。
    #
    # 在 `mean="Zero"` 下，正常拟合的方差始终不会触及边界，因此两条路径的结果
    # 逐位相同，任何针对正常序列编写的测试都发现不了缺陷。
    # 在这里说明原因，是为了避免后来的读者看到同一现象，
    # 就断定这次改动没有必要。
    """Record the reason a spot check would have cleared the old code.

    Under `mean="Zero"` a well-behaved fit never reaches a clamp, so the two paths agree
    bit-for-bit and any test written against a well-behaved series reports no defect. Stating
    it here stops the next reader concluding the conversion was unnecessary from the same
    observation.
    """
    settlements = _settlements()
    np.testing.assert_array_equal(
        _arch_path(settlements[:CUT], HEALTHY), _arch_path(settlements, HEALTHY)[:CUT]
    )


def test_the_helper_refuses_the_degenerate_fit_rather_than_clipping_it() -> None:
    # 中文说明
    # 可以选择截断，但默认不截断，因为 nan 不能充当特征值。
    """Clipping is available and is not the default: a nan is not a feature value."""
    settlements = _settlements()
    with pytest.raises(ValueError, match=r"alpha \+ gamma"):
        garch11_conditional_volatility(
            settlements, mu=0.0, omega=1e-8, alpha=0.02, beta=0.90, gamma=-0.30, backcast=0.25
        )
