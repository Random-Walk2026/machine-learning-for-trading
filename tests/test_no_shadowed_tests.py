# 中文说明
# 任何测试文件都不能重复定义同一个测试。
#
# 在同一作用域内，第二个 `def test_x` 会悄然覆盖第一个定义，导致
# 先前的函数体永远不会执行，测试也不会报错。`us_equities_panel` 发布时，
# `tests/test_research_models.py` 中一个能够通过的测试被重复定义了
# （#601）。最终生效的那份定义用猴子补丁替换了一个已经不存在的属性，
# 却没有做任何断言。pytest 和本仓库配置的静态检查工具都不会报告这个问题，
# 从该文件收集到的测试数量也没有变化，
# 因此需要为此单独设置检查。
#
# 检查范围限于测试集：在其他地方重复定义辅助函数属于代码风格问题，
# 而重复定义测试就等于少了一个测试。
"""No test file defines the same test twice.

A second `def test_x` in the same scope silently replaces the first, so the
earlier body never runs and nothing goes red. `us_equities_panel` shipped a
duplicate definition of a passing test in `tests/test_research_models.py`
(#601), where the surviving copy monkeypatched an attribute that no longer
existed and asserted nothing. Neither pytest nor a linter configured for this
repo reports it, and the file's own count of collected tests does not move,
which is why it needs a check of its own.

Scoped to the test corpus: a duplicate helper elsewhere is a style question,
a duplicate test is a test that does not exist.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _duplicate_definitions(tree: ast.AST) -> list[tuple[str, str, int, int]]:
    # 中文说明
    # 对每个被重复定义的测试，返回（作用域、名称、首次定义的行号、覆盖该定义的行号）。
    """(scope, name, first line, shadowing line) for every redefined test."""
    found: list[tuple[str, str, int, int]] = []
    scopes: list[tuple[str, list[ast.stmt]]] = [("module", tree.body)]  # type: ignore[attr-defined]
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            scopes.append((node.name, node.body))
    for scope, body in scopes:
        seen: dict[str, int] = {}
        for stmt in body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not stmt.name.startswith("test"):
                continue
            if stmt.name in seen:
                found.append((scope, stmt.name, seen[stmt.name], stmt.lineno))
            else:
                seen[stmt.name] = stmt.lineno
    return found


def test_no_test_is_defined_twice() -> None:
    offenders: list[str] = []
    files = sorted(TESTS.glob("test_*.py"))
    assert files, f"no test files found under {TESTS}"
    for path in files:
        for scope, name, first, second in _duplicate_definitions(
            ast.parse(path.read_text(encoding="utf-8"))
        ):
            offenders.append(
                f"{path.name}:{second} redefines {name} (first defined at line {first}"
                f"{'' if scope == 'module' else f', in {scope}'}); the first body never runs"
            )
    assert not offenders, "shadowed test definitions:\n  " + "\n  ".join(offenders)
