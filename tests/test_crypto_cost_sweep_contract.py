# 中文说明
# 加密货币成本扫描必须对所选策略整体重新定价。
"""The crypto cost sweep must re-price the strategy that was selected, whole."""

from __future__ import annotations

import ast
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "case_studies" / "crypto_perps_funding" / "16_costs.py"
)

# 这三个组成部分共同定义了所选配置。`costs` 是扫描时变化的维度，
# 因此特意将其排除在这个集合之外。其余组成部分在扫描过程中都必须保持不变，
# 否则曲线描述的就是另一个策略。
STRATEGY_COMPONENTS = {"signal", "allocation", "risk"}


def test_cost_sweep_forwards_every_selected_strategy_component() -> None:
    # 中文说明
    # 风险管理先于本阶段运行，因此选中的可能是叠加了风险控制的策略。
    #
    # 如果本阶段丢掉了这层风险控制，测试就会失败。`run_backtests` 将 `risk` 的默认值设为
    # `None`，所以扫描时只要省略这个关键字参数，就会仅按策略的信号和配置方案定价，
    # 漏掉风险控制，还会把由此产生的差异报告为成本效应。
    # 其他检查都发现不了这个问题：运行成功，行数也吻合，
    # 得到的曲线却是错的。
    #
    # 这里用 `ast` 解析代码，这样即使调用跨越多行，或参数本身含有括号，
    # 也能识别出来，而正则表达式可能漏掉这些调用。除了检查有无遗漏，还要对 `checked` 作断言，
    # 否则就无法区分两种情况：检查器没有解析到任何调用，
    # 或者它检查了调用且没有发现问题。
    """Risk management runs before this stage, so a selection can be a risk overlay.

    The stage that fails here is the one that drops it: `run_backtests` defaults `risk` to
    `None`, so a sweep that simply omits the keyword prices the overlay's signal and
    allocation without its control, and reports the resulting difference as a cost effect.
    Nothing else catches that - the run succeeds, the row counts match, and the curve is
    wrong.

    Read with `ast` rather than a regex so a call spanning several lines, or one whose
    arguments contain their own parentheses, is still seen. `checked` is asserted as well as
    the omissions, because a checker that parsed nothing would otherwise be
    indistinguishable from a checker that found nothing wrong.
    """
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    checked = 0
    omissions: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "run_backtests"):
            continue
        checked += 1
        passed = {keyword.arg for keyword in node.keywords}
        missing = STRATEGY_COMPONENTS - passed
        if missing:
            omissions.append(f"{NOTEBOOK.name}:{node.lineno} omits {', '.join(sorted(missing))}")
    assert checked, f"no run_backtests call found in {NOTEBOOK.name}"
    assert not omissions, "\n".join(omissions)
