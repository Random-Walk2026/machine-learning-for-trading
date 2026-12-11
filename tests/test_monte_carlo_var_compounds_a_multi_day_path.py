import ast
from pathlib import Path

import numpy as np
import pytest
from scipy import stats


# 仅执行笔记本中的函数，跳过顶层的数据处理和绘图单元格。
def _load_function(name, namespace=None):
    path = Path(__file__).resolve().parents[1] / "19_risk_management/01_var_cvar.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np, "stats": stats, "N_MC_SIMULATIONS": 10_000, "SEED": 42}
    ns.update(namespace or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def test_a_multi_period_loss_cannot_exceed_the_capital_at_risk():
    # 中文说明
    # 将简单收益率相加，会在纯多头组合的财富路径上算出 >100% 的亏损。
    #
    # 复利计算本身就将多期收益率的下限限定为 -100%，因为对所有 r > -1，都有 prod(1 + r) >= 0。求和没有这样的下限，因此在期限较长、收益率分布较宽时，算出的亏损会超过投入的资本。
    """Summing simple returns reports a >100% loss on a long-only wealth path.

    Compounding bounds the multi-period return below at -100% by construction, because
    prod(1 + r) >= 0 for every r > -1. Summing has no such bound, so over a long horizon
    with a wide return distribution it reports a loss larger than the capital committed.
    """
    monte_carlo_var = _load_function("monte_carlo_var")
    # 这组序列分布较宽，接近高斯分布。拟合得到的 t 分布自由度较高，因此这里没有一次抽样达到 -100% 的取值下界，新增的检查也就不会触发。但将 100 个这样的抽样值相加，其和的分布在 5% 下尾确实会越过 -100%。
    rng = np.random.default_rng(7)
    returns = rng.normal(0.0, 0.12, size=4_000)
    var = monte_carlo_var(returns, confidence=0.95, n_simulations=10_000, horizon=100)
    assert var < 1.0, f"a 100-day VaR of {var:.4f} is a loss above 100% of capital"


def test_the_support_guard_leaves_an_ordinary_daily_series_alone():
    # 中文说明
    # 这项检查必须只拒绝越过下限的抽样值，笔记本自身的调用应能通过。
    #
    # 如果检查的是累计收益率而非各次抽样值，或者比较条件写错，那么生成图 19.2 的单日调用就会抛出异常。这里的序列与实际数据处于同一数量级：日收益率类似于 SPY，拟合得到的 Student-t 分布具有厚尾，但单日收益率在 -100% 附近没有概率质量。
    """The guard must reject only draws past the floor, not the notebook's own call.

    A guard applied to the cumulative return instead of the draws, or written with the
    wrong comparison, would raise on the one-day call that produces figure 19.2. The
    series here is the real thing's order of magnitude: daily SPY-like returns, whose
    fitted Student-t has heavy tails but no mass near -100% over a single day.
    """
    monte_carlo_var = _load_function("monte_carlo_var")
    rng = np.random.default_rng(0)
    returns = rng.standard_t(5, size=2_000) * 0.01
    for confidence in (0.90, 0.95, 0.99):
        var = monte_carlo_var(returns, confidence=confidence, horizon=1)
        # 对于日波动率为 ~1% 的序列，单日 VaR 应以基点计，远未达到本金全损的程度。
        assert 0.001 < var < 0.10, f"{confidence:.0%} one-day VaR of {var:.4f} is implausible"


def test_a_return_at_or_below_minus_one_is_refused():
    # 中文说明
    # 拟合得到的 Student-t 分布可能抽出低于 -100% 的收益率，按复利计算就会使财富变为负值。
    """A fitted Student-t can draw below -100%, which compounds into a negative wealth."""
    monte_carlo_var = _load_function("monte_carlo_var")
    # 这组序列分布较宽且具有厚尾，使拟合得到的 t 分布抽出了低于 -100% 取值下界的样本。
    returns = np.array([-0.95, 0.95] * 100 + [-3.0, 3.0] * 10)
    with pytest.raises(ValueError, match="at or below -100%"):
        monte_carlo_var(returns, confidence=0.99, n_simulations=200_000, horizon=5)
