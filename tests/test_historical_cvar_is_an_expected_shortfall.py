import ast
from pathlib import Path

import numpy as np
from scipy import stats


# 只执行笔记本中的函数，跳过顶层的数据处理和绘图单元格。
def _load_function(name):
    path = Path(__file__).resolve().parents[1] / "19_risk_management/01_var_cvar.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def _sparse_losers():
    # 中文说明
    # 两个各含 100 天收益率的序列，各有三个亏损日，且亏损日期互不重叠。
    #
    # 在 95% 的置信水平下，尾部概率对应五天，多于三个亏损日，因此每个序列的第 5
    # 百分位数都落在零收益率这个概率质量点上。在这种情况下，
    # 对满足 `returns <= quantile` 的观测值取条件均值会出错。这种情况并不罕见：
    # 任何包含持平日的收益率序列在零处都有概率质量。
    """Two 100-day series with three losing days each, losing on different days.

    Three losses is fewer than the five days of tail mass at 95%, so the 5th
    percentile of each series falls on the atom at zero. That is the case a
    conditional mean over `returns <= quantile` gets wrong, and it is not exotic:
    any series with flat days has an atom.
    """
    a = np.zeros(100)
    b = np.zeros(100)
    a[:3] = -0.10
    b[3:6] = -0.10
    return a, b


def test_historical_cvar_is_subadditive():
    # 中文说明
    # 第 3 节指出 CVaR 具有次可加性，第 10 节据此说明了分散投资的好处。
    #
    # 当分位数落在概率质量点上时，对所有小于或等于该分位数的观测值取平均，不满足次可加性：
    # 单独计算时，两个序列都将全部 100 天纳入平均，各自得到
    # 0.003。两个序列相加后有六个亏损日，分位数越过了零处的质量点，算得的风险为 0.10。
    # 0.10 大于 0.003 + 0.003，因此笔记本中所谓的一致性风险度量，按这种算法其实不满足一致性。
    """Section 3 calls CVaR subadditive and section 10 reads a benefit off that.

    Averaging everything at or below the quantile is not subadditive when the
    quantile sits on an atom: each series alone averages all 100 days and reports
    0.003, while their sum has six losing days, clears the atom, and reports 0.10.
    0.10 exceeds 0.003 + 0.003, so the measure the notebook calls coherent is not.
    """
    historical_cvar = _load_function("historical_cvar")
    a, b = _sparse_losers()
    es_a, es_b, es_sum = historical_cvar(a), historical_cvar(b), historical_cvar(a + b)
    assert es_sum <= es_a + es_b + 1e-12, (
        f"ES(A+B)={es_sum:.6f} exceeds ES(A)+ES(B)={es_a + es_b:.6f}"
    )


def test_historical_cvar_averages_the_tail_mass_not_the_whole_sample():
    # 中文说明
    # 如果阈值处有概率质量点，计算时可能会把所有观测值都悄然纳入尾部。
    #
    # 一百天中最差的五天包括三个亏损 10% 的交易日和两个持平日，
    # 因此 95% 置信水平下的预期损失恰好为 6%。如果按
    # `returns <= 0.0` 取条件均值，就会对全部一百天取平均，得到 0.3%，只有正确值的二十分之一。
    # 读者若直接用这个函数处理亏损日很少的序列，也会得到这样的错误结果。
    """An atom at the threshold silently widens the tail to every observation.

    The worst five days of a hundred are three losses of 10% and two flat days,
    so the 95% expected shortfall is exactly 6%. A conditional mean over
    `returns <= 0.0` averages all hundred days and reports 0.3%, twenty times too
    small - the error a reader inherits by reusing this function on sparse losses.
    """
    historical_cvar = _load_function("historical_cvar")
    a, _ = _sparse_losers()
    assert abs(historical_cvar(a, confidence=0.95) - 0.06) < 1e-12


def test_a_continuous_series_is_unchanged():
    # 中文说明
    # 这个笔记本输出的每个数值都来自连续型收益率序列。
    #
    # 不存在概率质量点时，两种定义的结果一致，差异至多来自边界观测值按比例计入的部分，
    # 因此这项断言在修改前后都成立。如果新估计量使用了错误的权重或排序，
    # 输出的数值就会改变，测试也会失败。
    """Every value this notebook prints comes from a continuous series.

    Without atoms the two definitions agree up to the fractional boundary
    observation, so this holds before and after the change. It fails if the new
    estimator is mis-weighted or mis-sorted, which would move the printed figures.
    """
    historical_cvar = _load_function("historical_cvar")
    rng = np.random.default_rng(0)
    returns = rng.standard_t(5, size=10_000) * 0.01
    cutoff = np.percentile(returns, 5)
    conditional_mean = -returns[returns <= cutoff].mean()
    assert abs(historical_cvar(returns, confidence=0.95) - conditional_mean) < 5e-4
