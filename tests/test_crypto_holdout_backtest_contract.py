# 中文说明
# 加密货币留出集回测必须读取自身的输入，其结果也只能归入自身所属的策略谱系。
"""The crypto holdout must read its own inputs, and be reported only for its own lineage."""

from __future__ import annotations

import ast
from pathlib import Path

CASE_STUDY = Path(__file__).resolve().parents[1] / "case_studies" / "crypto_perps_funding"
NOTEBOOK = CASE_STUDY / "18_holdout_backtest.py"
ANALYSIS = CASE_STUDY / "19_strategy_analysis.py"


def _tree() -> ast.Module:
    return ast.parse(NOTEBOOK.read_text(encoding="utf-8"))


def test_holdout_backtest_settles_funding() -> None:
    # 中文说明
    # 资金费用是本案例研究的主题，而回测程序默认不计入资金费用。
    #
    # ``run_backtest`` 的参数默认为 ``funding_rates=None``，因此调用时省略这个关键字参数，
    # 留出集回测中就完全没有资金费用现金流。回测仍会完成登记、报告夏普比率，
    # 各项行数也都符合预期，但在给永续期货策略定价时，却漏掉了
    # 定义这种合约的支付机制。验证阶段通过 ``run_backtests`` 调用同一个回测引擎，
    # 该函数会自行取得资金费率，因此只有这里的调用也传入资金费率，两者才具有可比性。
    """Funding is this case study's subject, and the runner defaults it to absent.

    ``run_backtest`` takes ``funding_rates=None``, so a call that omits the keyword produces a
    holdout with no funding cashflows at all - registering, reporting a Sharpe, and matching
    every expected row count while pricing a perpetual-futures strategy without the payment
    that defines it. Validation runs reach the same engine through ``run_backtests``, which
    resolves funding itself, so the two are only comparable when this call passes it.
    """
    calls = [
        node
        for node in ast.walk(_tree())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_backtest"
    ]
    assert calls, f"no run_backtest call found in {NOTEBOOK.name}"
    omissions = [
        f"{NOTEBOOK.name}:{node.lineno} omits funding_rates"
        for node in calls
        if "funding_rates" not in {keyword.arg for keyword in node.keywords}
    ]
    assert not omissions, "\n".join(omissions)


def test_holdout_backtest_rebuilds_input_identity() -> None:
    # 中文说明
    # 作为载体的回测记录所登记的规格描述的是验证窗口，因此不能沿用其中的数据摘要值。
    #
    # ``input_identity`` 记录一次运行实际读取的数据的摘要值。对于所有必须保持不变的项目，
    # 留出集回测会复用载体已登记的规格。因此，如果将规格原样照搬，
    # 其中指向的就是验证窗口的价格面板和资金费用结算数据。
    # 下游使用者会将这一项与手头的面板核对，所以沿用旧摘要值
    # 会导致记录有误，而不只是过时。
    """The carrier's spec describes the validation window, so its digests cannot be inherited.

    ``input_identity`` records the digests of the data a run actually read. The holdout reuses
    the carrier's registered specification for everything that must not change, and a spec
    carried across wholesale therefore names the validation price panel and the validation
    funding settlements. Consumers check that entry against the panel they hold, so an
    inherited digest is a record that is wrong rather than merely stale.
    """
    assigned = {
        target.slice.value
        for node in ast.walk(_tree())
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "spec"
        and isinstance(target.slice, ast.Constant)
    }
    assert "input_identity" in assigned, (
        f"{NOTEBOOK.name} never assigns spec['input_identity'], so it inherits the carrier's"
    )


def test_strategy_analysis_reports_only_its_own_holdout() -> None:
    # 中文说明
    # ``stage='holdout'`` 标识的是窗口，无法标识策略谱系。
    #
    # 留出集预测集产生的每一行都带有这个阶段标记，包括在同一窗口采用其他配置算法的回测行，
    # 以及先前选中、后来被替换的方案留下的回测行。因此，如果只按阶段查询指标，
    # 注册表里碰巧有哪些留出集记录，查询就会报告哪些记录，并把它们与本笔记本所选配置的
    # 分析结果列在一起。这是从另一端造成了同样的错误：
    # 把两个策略当成一个来报告。
    #
    # 关联策略谱系的是 ``resolve_solvent_carrier`` 的 ``holdout_backtest_hash``，它根据策略规格
    # 将留出集回测与载体相匹配。查询范围必须限定于这个匹配结果，
    # 因此需要将该值作为查询参数，不能只按阶段筛选。
    """``stage='holdout'`` names a window, not a lineage.

    Every row produced from a holdout prediction set carries that stage, including a run of a
    different allocator over the same window and one left behind by a superseded selection. A
    metrics query keyed on the stage alone therefore reports whatever holdout rows the registry
    happens to hold, beside an analysis of the configuration this notebook selected - which is
    the same failure as reporting two strategies as one, arrived at from the other end.

    The lineage link is ``resolve_solvent_carrier``'s ``holdout_backtest_hash``, which matches
    the holdout backtest to the carrier by strategy specification. The query has to be
    restricted to it, which means being parameterised rather than filtered on the stage alone.
    """
    source = ANALYSIS.read_text(encoding="utf-8")
    assert "holdout_backtest_hash" in source, (
        f"{ANALYSIS.name} never resolves the holdout backtest for the carrier it analyses"
    )
    holdout_queries = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "execute"
        and any(
            isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and "stage = 'holdout'" in arg.value
            for arg in node.args
        )
    ]
    assert holdout_queries, f"{ANALYSIS.name} runs no holdout metrics query to check"
    unrestricted = [
        f"{ANALYSIS.name}:{node.lineno} filters on stage alone"
        for node in holdout_queries
        if len(node.args) < 2
    ]
    assert not unrestricted, "\n".join(unrestricted)
