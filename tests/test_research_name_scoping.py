# 中文说明
# 隔离缩减运行时，需要隔离整个处理链。
#
# `POPULATION_NAME` 只为运行发布的集合分配了自己的名称，没有为它读取的上游集合分配独立名称。于是 14/15/16 按正式名称解析上游，却用隔离名称发布。若工作区已有正式集合，就会对全部基线进行配置，随后以“已缩减”的名称冻结该结果；新工作区则会报错。因此只有已有数据时才可能发生结果污染。
"""Isolating a narrowed run has to isolate the whole chain, not just what it writes.

`POPULATION_NAME` gave a run its own name for the population it publishes. Nothing gave
it its own name for the population it reads, so 14/15/16 resolved their upstream by the
canonical name while publishing under the isolated one. In a workspace holding the
canonical populations that allocates over the full baselines and freezes the result under
a name that says it is narrowed; in a fresh workspace it raises instead, so the version
that corrupts is the one that only happens where the data already exists.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from case_studies.research import research_name

NOTEBOOKS = Path(__file__).resolve().parents[1] / "case_studies" / "fx_pairs"

CANONICAL = [
    ("fx_pairs", "validation-predictions", "fx_pairs:validation-predictions"),
    ("fx_pairs", "equal-weight-baselines", "fx_pairs:equal-weight-baselines"),
    ("fx_pairs", "allocation-backtests", "fx_pairs:allocation-backtests"),
    ("fx_pairs", "cost-sensitivity-backtests", "fx_pairs:cost-sensitivity-backtests"),
    ("fx_pairs", "risk-overlay-backtests", "fx_pairs:risk-overlay-backtests"),
    ("fx_pairs", "holdout-candidates", "fx_pairs:holdout-candidates"),
    (
        "fx_pairs",
        "fwd_ret_5d:equal-weight-candidates",
        "fx_pairs:fwd_ret_5d:equal-weight-candidates",
    ),
]


@pytest.mark.parametrize(("case_study", "suffix", "expected"), CANONICAL)
def test_an_unscoped_name_is_the_published_name(case_study, suffix, expected) -> None:
    # 中文说明
    # 各名称下的集合不可变，所以这些字符串不能随意改变。改用辅助函数后必须逐字复现，连分隔符变化都会使原名称下所有已发布集合失去可追溯入口。
    """A population is immutable per name, so these strings are not free to move. Routing
    them through a helper must reproduce them exactly; a changed separator would orphan
    every population already published under the old one."""
    assert research_name(case_study, suffix) == expected
    assert research_name(case_study, suffix, scope="") == expected


def test_a_scope_isolates_every_name_it_touches() -> None:
    # 中文说明
    # 原缺陷是同伴名称已隔离但某一名称仍为正式名称，故测试要求应用作用域后无正式名称残留。
    """The defect was a name that stayed canonical while its sibling was isolated, so the
    property under test is that no canonical name survives scoping."""
    scope = "fx_pairs:preflight-baselines"
    scoped = {research_name("fx_pairs", suffix, scope=scope) for _, suffix, _ in CANONICAL}
    canonical = {expected for _, _, expected in CANONICAL}

    assert scoped.isdisjoint(canonical)
    assert len(scoped) == len(CANONICAL), "scoping collapsed two distinct names into one"
    assert all(name.startswith(f"{scope}:") for name in scoped)


def _is_research_name(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "research_name"
    )


def test_every_population_name_in_the_fx_phase_two_chain_is_scoped() -> None:
    # 中文说明
    # 只有跨笔记本检查，才能看出读取端与写入端使用的名称是否一致，因此这里直接读取笔记本。
    #
    # 仅对辅助函数做单元测试发现不了这个缺陷。原文称“两端都调用了一个正确的函数，而其中一端根本没有调用它”。用旧代码运行本检查时，出错之处在于 `14_portfolio_management` 直接解析 `f"{CASE_STUDY_ID}:equal-weight-baselines"`，而 `13_backtest` 发布的是已限定作用域的名称。〔译注：原文关于两端是否都调用了辅助函数的说法自相矛盾。后面的例子表明，辅助函数本身正确，但读取端绕过了它。〕
    #
    # 这里用 `ast` 读取代码。此前使用的正则表达式要求调用的左括号与 `name=` 之间不能出现 `)`，因此完全匹配不到 `OfficialPopulation.one(open_study(...), name=...)`。违规列表于是留空，检查恰好放过了它要捕捉的代码。原文说，什么调用都没找到的检查器“必须与没有发现违规的检查器无法区分”，并据此说明，下面除了对违规项作断言，也对找到的调用数作断言。〔译注：按原文字面，两种情况必须无法区分，但这与所述断言的作用相反。若只看空的违规列表，两种情况确实无法区分；加入调用数断言正是为了区分它们。〕
    """The reader/writer agreement is only observable across notebooks, so this reads them.

    A unit test of the helper cannot see the defect: both sides called a correct function,
    and one of them was not calling it at all. What fails here against the previous code is
    `14_portfolio_management` resolving `f"{CASE_STUDY_ID}:equal-weight-baselines"` directly
    while `13_backtest` published a scoped name.

    Read with `ast` rather than a regex. The regex this replaced required that no `)` appear
    between the call's opening paren and `name=`, so `OfficialPopulation.one(open_study(...),
    name=...)` produced no match at all and the violation list stayed empty - it passed on
    exactly the code it exists to catch. A checker that finds nothing has to be
    indistinguishable from a checker that finds nothing wrong, which is why the count below
    is asserted as well as the violations.
    """
    receivers = {"OfficialPopulation", "CandidateSet"}
    methods = {"one", "create"}
    unscoped: list[str] = []
    checked = 0
    for stem in ("13_backtest", "14_portfolio_management", "15_risk_management", "16_costs"):
        tree = ast.parse((NOTEBOOKS / f"{stem}.py").read_text(encoding="utf-8"))
        # 名称可先绑定到局部变量，但来源仍必须是 `research_name`。这样笔记本只需计算一次名称，再将它同时传给 `create` 和 `population_supersedes`。只承认赋值右侧为 `research_name(` 调用，所以把 f 字符串赋给变量仍会失败。
        from_research_name = {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and _is_research_name(node.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr not in methods:
                continue
            if not (isinstance(func.value, ast.Name) and func.value.id in receivers):
                continue
            name_kw = next((k for k in node.keywords if k.arg == "name"), None)
            if name_kw is None:
                continue
            checked += 1
            expr = name_kw.value
            scoped = _is_research_name(expr) or (
                isinstance(expr, ast.Name) and expr.id in from_research_name
            )
            if not scoped:
                unscoped.append(f"{stem}: {func.value.id}.{func.attr} name={ast.unparse(expr)}")

    assert not unscoped, (
        "a population name that does not go through research_name cannot be isolated, "
        "so a narrowed run reads or writes the canonical one: " + "; ".join(unscoped)
    )
    assert checked >= len(CANONICAL), (
        f"only {checked} population name(s) found across the four notebooks, fewer than the "
        f"{len(CANONICAL)} canonical names they publish and read. The scan is not reaching "
        "the calls, so an unscoped name would not be reported either"
    )
