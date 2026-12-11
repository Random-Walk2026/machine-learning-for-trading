# 中文说明
# 凡是指定承接策略的笔记本，都从共享解析函数取得该策略。
#
# 每个案例研究有三个笔记本要指定承接策略：用于留出集重新拟合的笔记本、用于留出集回测的笔记本，
# 以及报告前两者结果的策略分析笔记本。三者必须指定同一策略，
# 只有都调用同一个函数才能保证这一点。这里对三个笔记本都做检查，
# 因为此前只检查其中一个，使得 `sp500_equity_option_analytics` 的策略分析虽然已改用解析函数，
# 两个留出集笔记本却仍按存储的夏普比率列排序。
# 这种选择分歧会被误报为缺少留出集结果。
#
# 它们通过
# `case_studies.utils.strategy_analysis.resolve_solvent_carrier` 确定承接策略。笔记本自行对夏普比率列排序，
# 等于对同一注册库又做了一次选择。两种方法会得出不同结果，
# 原因与哪个策略更好无关：
#
# * 存储的夏普比率按各配置实际估值的时段计算，因此按这一列排序会偏向评估窗口最有利的候选策略。
#   解析函数只使用所有候选策略都有估值的时间戳，
#   据此对候选策略重新排名；
# * 解析函数应用 `LABEL_RESTRICTIONS`、`UNIVERSE_RESTRICTIONS` 和 `CARRIER_PINS`，
#   只接受该案例研究的候选群体目前仍在发布的结果；
# * 解析函数会排除账户权益曾降至零的承接策略。如果不触发追加保证金要求，多空组合的权益穿过零点后
#   仍会继续按复利计算。因此，报告中的夏普比率是用已不复存在的账户余额算出来的，
#   而且可能高到足以排在首位。
#
# 两种方法的选择不一致时，故障不会报错，还会让人误判原因：策略分析笔记本试图查找某个配置的留出集重放结果，
# 而留出集笔记本从未运行过这个配置。查不到结果，
# 它就报告留出集结果尚未生成。
#
# 读取时应解析源码，避免导入。这些模块都是笔记本，
# 一经导入就会执行。
"""Every notebook that names a carrier takes it from the shared resolver.

Three notebooks per case study name one: the holdout refit, the holdout backtest, and the
strategy analysis that reports what they produced. They have to name the same one, and the
only thing that makes that true is all three asking the same function. This checks all
three, because checking one of them is what let `sp500_equity_option_analytics` route its
analysis through the resolver while its two holdout notebooks still ranked a stored Sharpe
column - a disagreement that would have read as a missing holdout.

They resolve it through
`case_studies.utils.strategy_analysis.resolve_solvent_carrier`. A notebook that ranks a
Sharpe column itself is running a second selection against the same registry, and the two
answer differently for reasons that have nothing to do with which strategy is better:

* a stored Sharpe is computed over whatever span its own configuration priced, so ranking
  the column rewards the most forgiving window. The resolver re-ranks the field on the
  timestamps every candidate prices;
* the resolver applies `LABEL_RESTRICTIONS`, `UNIVERSE_RESTRICTIONS` and `CARRIER_PINS`,
  and admits only what the case study's populations still publish;
* it refuses a carrier whose equity reached zero. A long-short book with no margin call
  keeps compounding through zero, so its reported Sharpe is arithmetic on a balance that
  no longer exists, and it can be high enough to top a ranking.

When the two disagree the failure is quiet and reads as the wrong thing: the notebook asks
for the holdout replay of a configuration the holdout notebooks never ran, finds none, and
reports that the holdout has not been produced.

Read by parsing rather than by importing. These modules are notebooks: importing one
executes it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RESOLVER = "resolve_solvent_carrier"
NOTEBOOKS = sorted(
    path
    for pattern in (
        "case_studies/*/[0-9]*_strategy_analysis.py",
        "case_studies/*/[0-9]*_holdout_predictions.py",
        "case_studies/*/[0-9]*_holdout_backtest.py",
    )
    for path in REPO_ROOT.glob(pattern)
)


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), str(path))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: f"{p.parts[-2]}/{p.stem}")
def test_the_carrier_is_resolved_through_the_shared_resolver(path: Path) -> None:
    # 中文说明
    # 从共享模块导入解析函数，并实际调用它。
    #
    # 两项检查缺一不可。笔记本只导入而不调用，说明它仍在用其他方式选择策略。
    # 如果调用的名称绑定在别处，用的就是另一个同名实现。
    # 正是因为出现过这种情况，才有了
    # `tests/test_holdout_selection_is_single_sourced.py`。
    """Imported from the shared module, and actually called.

    Both halves are needed and neither is redundant. An import with no call is a notebook
    that still selects some other way; a call to a name bound somewhere else is a second
    implementation wearing the right name, which is the arrangement
    `tests/test_holdout_selection_is_single_sourced.py` exists because of.
    """
    tree = _tree(path)
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "case_studies.utils.strategy_analysis"
        for alias in node.names
    }
    assert RESOLVER in imported, (
        f"{path.relative_to(REPO_ROOT)} does not import {RESOLVER} from "
        "case_studies.utils.strategy_analysis, so whatever it reports as the carrier is "
        "not what the holdout notebooks ran"
    )
    called = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == RESOLVER
        for node in ast.walk(tree)
    )
    assert called, (
        f"{path.relative_to(REPO_ROOT)} imports {RESOLVER} and never calls it, so the "
        "carrier it reports still comes from somewhere else"
    )


def test_the_corpus_this_covers_is_not_empty() -> None:
    # 中文说明
    # 检查上述测试本身是否仍然有效。
    #
    # 参数化测试通过通配模式匹配文件。如果重命名后文件不再匹配，上述测试的用例数就会变为零，
    # 整个测试文件即使什么都没检查也能通过。九个案例研究有策略分析笔记本，
    # 其中八个还配有两个留出集笔记本。这两个数量都没有理由减少。
    """Guard the guard.

    The parametrization is a glob, so a rename that no longer matches turns every case
    above into zero cases and the file passes while checking nothing. Nine case studies
    have a strategy analysis and eight of them have the holdout pair, and there is no
    reason for either count to shrink.
    """
    kinds = {
        kind: sorted(p.parts[-2] for p in NOTEBOOKS if p.stem.endswith(kind))
        for kind in ("strategy_analysis", "holdout_predictions", "holdout_backtest")
    }
    assert len(kinds["strategy_analysis"]) >= 9, (
        f"only {len(kinds['strategy_analysis'])} strategy-analysis notebooks matched: "
        f"{kinds['strategy_analysis']}"
    )
    assert len(kinds["holdout_predictions"]) >= 8, (
        f"only {len(kinds['holdout_predictions'])} holdout-prediction notebooks matched: "
        f"{kinds['holdout_predictions']}"
    )
    assert len(kinds["holdout_backtest"]) >= 8, (
        f"only {len(kinds['holdout_backtest'])} holdout-backtest notebooks matched: "
        f"{kinds['holdout_backtest']}"
    )
