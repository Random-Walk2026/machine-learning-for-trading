import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.uncertainty import compute_paired_uncertainty

NOTEBOOK = Path(__file__).resolve().parents[1] / "26_mlops_governance/03_safe_model_rollout.py"
SESSIONS = 63


def _run_gate(incumbent_returns: np.ndarray, candidate_returns: np.ndarray) -> dict:
    # 中文说明
    # 运行笔记本自己的晋级检查，从计算影子组合统计量一直执行到作出决定。
    #
    # 执行的是笔记本原有的语句，包括按字面值给出的设置、计算夏普比率与回撤的函数，以及从 `shadow_stats = ...` 到 `failed = ...` 的所有顶层语句，其中略去显示和打印调用。测试只提供影子组合与两个相似度指标，并将这两个指标都设为远高于各自阈值，使晋级决定取决于夏普比率标准。
    """Run the notebook's own gate, from the shadow statistics to the decision.

    The statements executed are the notebook's: its literal settings, its Sharpe and drawdown
    helpers, and every top-level statement from `shadow_stats = ...` to `failed = ...`, minus
    the display and print calls. Only the shadow books and the two similarity measures are
    supplied, and both similarity measures are set well above their thresholds so that the
    Sharpe criteria decide.
    """
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes, in_gate = [], False
    for node in module.body:
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        name = getattr(target, "id", None) or getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if name and name.isupper():
                nodes.append(node)
        elif name in {"annualized_sharpe", "max_drawdown"}:
            nodes.append(node)
        if name == "shadow_stats":
            in_gate = True
        if in_gate and not isinstance(node, ast.Expr):
            nodes.append(node)
        if name == "failed":
            break
    ns = {
        "np": np,
        "pd": pd,
        "dataclass": dataclass,
        "compute_paired_uncertainty": compute_paired_uncertainty,
        "incumbent": "incumbent",
        "candidate": "candidate",
        "shadow_pivot": pd.DataFrame(
            {"incumbent": incumbent_returns, "candidate": candidate_returns}
        ),
        "shadow_dates": list(range(SESSIONS)),
        "signal_correlation": 0.95,
        "position_agreement": [0.9] * SESSIONS,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns


def _with_sharpe_gap(incumbent: np.ndarray, candidate: np.ndarray, gap: float) -> np.ndarray:
    # 中文说明
    # 调整候选策略的平均收益，使其年化夏普比率比现行策略高出 `gap`。
    """Shift the candidate's mean so its annualized Sharpe exceeds the incumbent's by `gap`."""
    scale = np.sqrt(252)
    target = scale * incumbent.mean() / incumbent.std(ddof=1) + gap
    return candidate - candidate.mean() + target * candidate.std(ddof=1) / scale


def test_an_effect_sized_gap_inside_the_paired_noise_is_held():
    # 中文说明
    # 即使夏普比率的提升超过 MIN_SHARPE_IMPROVEMENT，如果配对差值无法与噪声区分，候选策略也不应晋级。
    #
    # 在 63 个交易时段里，如果两个组合日收益率的相关系数接近 0.4，夏普比率配对差值的 95% 区间就会跨越数个单位，1.0 的差距属于噪声。此前的晋级规则把 0.20 的门槛当作噪声检验，结果放行了这个候选策略。
    """A Sharpe gain above MIN_SHARPE_IMPROVEMENT that the paired difference cannot tell
    from noise must not promote.

    Two books with daily-return correlation near 0.4 over 63 sessions have a paired Sharpe
    difference whose 95% interval spans several units, so a gap of 1.0 is noise. The gate
    that justified its 0.20 hurdle as the noise check promoted this candidate.
    """
    rng = np.random.default_rng(4)
    common = rng.normal(0, 0.01, SESSIONS)
    incumbent = 0.0002 + 0.6 * common + 0.8 * rng.normal(0, 0.01, SESSIONS)
    candidate = _with_sharpe_gap(
        incumbent, 0.6 * common + 0.8 * rng.normal(0, 0.01, SESSIONS), gap=1.0
    )
    ns = _run_gate(incumbent, candidate)
    assert ns["sharpe_improvement"] == pytest.approx(1.0)
    assert not ns["promotion_passed"]
    assert ns["failed"] == ["Sharpe difference p-value"]


def test_a_consistent_gain_on_the_same_sessions_still_promotes():
    # 中文说明
    # 对照检查：如果候选策略几乎每个交易时段都比现行策略表现更好，且领先幅度远超自身的跟踪噪声，它就应通过所有标准并晋级。
    """Control: a candidate that beats the incumbent on nearly every session by a margin far
    above its own tracking noise clears every criterion and promotes."""
    rng = np.random.default_rng(1)
    incumbent = rng.normal(0.0002, 0.01, SESSIONS)
    candidate = incumbent + 0.002 + rng.normal(0, 0.0005, SESSIONS)
    ns = _run_gate(incumbent, candidate)
    assert ns["sharpe_improvement"] > 2.0
    assert ns["promotion_passed"], ns["failed"]
