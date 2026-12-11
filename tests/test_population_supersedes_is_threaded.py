# 中文说明
# 每个写入正式模型集合的函数都必须能够指明它取代的是哪一代。
#
# 除非调用方指明要取代哪一代，否则 `OfficialPopulation.create` 会在写入时拒绝以已有名称写入变更后的成员列表。因此，如果封装函数不接收 `supersedes`，就无法用笔记本参数满足这项写入要求：一旦有任何改动改变了成员标识，扫描就会抛出异常，只有修改模块才能继续。`cme_futures` 的四次回测扫描就遇到了这个问题，这项测试防范的就是这类缺陷。`crypto_perps_funding` 的 `freeze_official_model_population` 也记录了同样的缺漏。
#
# 这里检查源代码，而不检查实际运行的注册表，因为这是一个结构性缺陷：在遇到需要该参数的那次运行之前，封装函数一直都能编译、运行并生成正确的模型集合。直到那次运行，是否逐层传递 `supersedes` 的两种封装函数在运行时才表现出差异，因此无法更早地针对行为差异做断言。
"""Every writer of an official population must be able to name the generation it retires.

`OfficialPopulation.create` refuses a changed member list under an existing name unless the
caller says which generation it replaces, and it refuses at write time. A wrapper that does not
take `supersedes` therefore cannot answer that refusal from a notebook parameter: the first time
anything moves an identity, the sweep raises and the only way forward is to edit the module. That
is what happened to `cme_futures`' four backtest sweeps and it is the class this test closes -
`crypto_perps_funding`'s `freeze_official_model_population` documents the same gap.

The check is over source rather than over a live registry because the defect is structural: the
wrapper compiles, runs, and produces correct populations right up to the run that needs the
parameter. Nothing at runtime distinguishes a wrapper that threads `supersedes` from one that does
not until that run, so there is no earlier behavioural signal to assert on.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((REPO / "case_studies").glob("*/research_workflow.py"))


def _enclosing_function(tree: ast.Module, node: ast.AST) -> ast.FunctionDef | None:
    for candidate in ast.walk(tree):
        if isinstance(candidate, ast.FunctionDef) and node in set(ast.walk(candidate)):
            return candidate
    return None


def _population_creates(tree: ast.Module) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "create"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "OfficialPopulation"
    ]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.parent.name)
def test_every_population_writer_threads_supersedes(path: Path) -> None:
    tree = ast.parse(path.read_text())
    calls = _population_creates(tree)
    if not calls:
        pytest.skip(f"{path.parent.name} writes no official population here")
    for call in calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert "supersedes" in keywords, (
            f"{path.relative_to(REPO)}: OfficialPopulation.create on line {call.lineno} does not "
            "pass supersedes, so no caller can name the generation it retires"
        )
        function = _enclosing_function(tree, call)
        assert function is not None, f"{path.relative_to(REPO)}: create call outside a function"
        parameters = {arg.arg for arg in function.args.args + function.args.kwonlyargs}
        assert "supersedes" in parameters, (
            f"{path.relative_to(REPO)}: {function.name} passes supersedes but does not take it, "
            "so the value cannot come from a notebook parameter"
        )
