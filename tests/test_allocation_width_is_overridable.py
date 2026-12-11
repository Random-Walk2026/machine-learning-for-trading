# 中文说明
# 每个配置笔记本都必须采用启动器传入的宽度。
#
# Papermill 会把收到的所有参数注入一个单独的单元格，因此参数名在运行时总会绑定到值。
# 覆盖值是否生效，取决于笔记本是否读取它。四个配置笔记本无条件调用
# `get_top_n_predictions`，却从未读取 `TOP_N_PREDICTIONS`，所以即使传入了覆盖值，
# 运行时仍按 `setup.yaml` 声明的宽度扫描，只在几百行输出中打印一行
# `Passed unknown parameter` 提示，随后**以退出码 0 结束**。注册表新增了记录，
# 每项标识与隔离检查都通过了，没有任何信息表明宽度毫无变化。
# 2026-09-18，这个问题导致一次完整的规范层级 `sp500_options` 扫描白跑了：
# 启动时宽度设为 999，有 46 个预测集进入该阶段。只是因为一项私有断言
# 记录了一个扫描始终未达到的数值，问题才被发现。
#
# 需要三项断言，因为每一项都可能放过另两项能查出问题的笔记本：
#
# - 参数单元格必须绑定该参数名。Papermill 注入的单元格位于参数单元格之后，
#   因此，如果笔记本自身没有绑定这个名称，就只能靠注入来定义它。任何未传入该参数的运行
#   都会抛出 `NameError`；
# - papermill 的检查器必须能在参数单元格中识别该名称。覆盖值能否生效并不取决于这一点：
#   2026-09-19 的实测表明，包含 `X: int | None = None` 的单元格仍能接收 `X = 111` 并打印其值。
#   但 `Passed unknown parameter` 警告由检查器触发。如果检查器无法解析某个名称，
#   即使笔记本确实采用了这个参数，也会打印这条警告。这是该故障在运行时唯一的提示，
#   而误报比没有提示更糟；
# - `TOP_N_PREDICTIONS` 必须影响读取声明宽度的语句，否则覆盖值绑定后又会被覆盖。
#   这正是缺陷所在。`fx_pairs` 以前就是如此：该名称虽然已绑定，
#   却只有判断是否缩小范围的条件会读取它，实际宽度则来自
#   `TOP_N_CONFIGS`。
"""Every allocation notebook has to honour a width the launcher passes.

Papermill injects every parameter it is given into a cell of its own, so the name is always
bound at run time. What decides whether the override does anything is whether the notebook
reads it. Four allocation notebooks called `get_top_n_predictions` unconditionally and never
read `TOP_N_PREDICTIONS`, so a run that passed one swept the width `setup.yaml` declares,
printed one advisory `Passed unknown parameter` line among a few hundred, and **exited 0** -
the registry gained rows, every identity and isolation check passed, and nothing said the
width had not moved. On 2026-09-18 that cost a full canonical-tier `sp500_options` sweep
launched at 999 against 46 advancing prediction sets, caught only because a private pin
recorded a number the sweep never reached.

Three assertions, because each passes on a notebook the other two catch:

- the parameters cell binds the name. Papermill's injected cell comes after that one, so a
  notebook that does not bind it has the name only from the injection and raises `NameError`
  on any run that does not pass it;
- papermill's inspector can see it there. This is not what makes the override land - measured
  2026-09-19, a cell holding `X: int | None = None` still receives `X = 111` and prints it -
  but the inspector drives the `Passed unknown parameter` warning, so a name it cannot parse
  makes that line fire on a parameter the notebook does honour. The warning is the only
  runtime signal this failure has, and a false one is worse than none;
- `TOP_N_PREDICTIONS` reaches the statement that reads the declared width, or the override is
  bound and then overwritten. That is the defect itself, and the shape `fx_pairs` had, where
  the name was bound, read only by the narrowing guard, and the width came from
  `TOP_N_CONFIGS`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.pm_helpers import (
    PARAMETERS_CELL_MARKER,
    _papermill_visible,
    _percent_cell_bounds,
    parameters_cell_names,
)

CASE_STUDIES = Path(__file__).resolve().parents[1] / "case_studies"
WIDTH_PARAMETER = "TOP_N_PREDICTIONS"
DECLARED_WIDTH_HELPER = "get_top_n_predictions"


def _allocation_notebooks() -> list[Path]:
    return sorted(CASE_STUDIES.glob("*/*_portfolio_management.py"))


def _parameter_cell_spans(source: str) -> list[tuple[int, int]]:
    return [
        (lo, hi)
        for header, lo, hi in _percent_cell_bounds(source)
        if PARAMETERS_CELL_MARKER in header
    ]


def _depends_on_the_override(tree: ast.Module, call: ast.Call) -> bool:
    # 中文说明
    # `TOP_N_PREDICTIONS` 是否影响读取声明宽度的语句。
    #
    # 一种情况是外层 `if` 对该参数作判断，声明宽度只用作后备值；另一种情况是参数出现在
    # 赋值表达式本身，声明宽度只是其中一个分支的取值。如果调用既不受该参数控制，
    # 也不引用它，启动器传入的值就会被覆盖。
    """Whether `TOP_N_PREDICTIONS` reaches the statement that reads the declared width.

    Either an enclosing `if` tests it, so the declared width is the fallback, or it is in the
    assigned expression itself, so the declared width is one branch of it. A call that neither
    guards on it nor mentions it overwrites whatever the launcher passed.
    """
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]

    def mentions(node: ast.AST | None) -> bool:
        return node is not None and any(
            isinstance(name, ast.Name) and name.id == WIDTH_PARAMETER for name in ast.walk(node)
        )

    current: ast.AST | None = call
    while current is not None:
        if isinstance(current, ast.If) and mentions(current.test):
            return True
        if isinstance(current, (ast.Assign, ast.AnnAssign)) and mentions(current.value):
            return True
        current = getattr(current, "parent", None)
    return False


def test_every_case_study_has_an_allocation_notebook_to_check() -> None:
    # 中文说明
    # 下方所有检查都针对通配模式匹配到的文件；如果一个文件都没匹配到，这些检查就会全部通过。
    """The glob is the subject of everything below, so an empty one would pass it all."""
    found = {path.parent.name for path in _allocation_notebooks()}
    expected = {path.name for path in CASE_STUDIES.iterdir() if (path / "config").is_dir()}
    assert found == expected, f"allocation notebooks missing for {sorted(expected - found)}"


@pytest.mark.parametrize(
    "notebook", _allocation_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_the_parameters_cell_binds_the_width(notebook: Path) -> None:
    assert WIDTH_PARAMETER in parameters_cell_names(notebook), (
        f"{notebook.parent.name}/{notebook.name} does not bind {WIDTH_PARAMETER} in its "
        "parameters cell, so papermill drops an override and the sweep runs at the width "
        "setup.yaml declares while exiting 0"
    )


@pytest.mark.parametrize(
    "notebook", _allocation_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_papermill_can_see_the_width(notebook: Path) -> None:
    # 中文说明
    # 这样，`Passed unknown parameter` 才能准确提示未知参数，不会对笔记本实际采用的参数误报。
    """So `Passed unknown parameter` stays a true signal, not one fired on a honoured name."""
    assert notebook.with_suffix(".ipynb").exists(), f"{notebook} has no paired notebook"
    visible = _papermill_visible(notebook)
    assert visible is not None, (
        f"papermill could not inspect {notebook.with_suffix('.ipynb').name} at all, which is a "
        "malformed or unreadable notebook rather than a missing parameter"
    )
    assert WIDTH_PARAMETER in visible, (
        f"papermill's inspector cannot see {WIDTH_PARAMETER} in {notebook.parent.name}/"
        f"{notebook.name}; it splits the parameters cell on '=' line by line, so a PEP 604 "
        "annotation or a trailing comment containing '=' hides a name that is bound in plain "
        "Python, and every run that passes the width is told it was unknown"
    )


@pytest.mark.parametrize(
    "notebook", _allocation_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_the_declared_width_is_only_a_fallback(notebook: Path) -> None:
    source = notebook.read_text(encoding="utf-8")
    spans = _parameter_cell_spans(source)
    assert spans, f"{notebook} has no parameters cell"
    tree = ast.parse(source, filename=str(notebook))
    reads_outside_the_cell = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == WIDTH_PARAMETER
        and isinstance(node.ctx, ast.Load)
        and not any(lo <= node.lineno <= hi for lo, hi in spans)
    ]
    assert reads_outside_the_cell, (
        f"{notebook.parent.name}/{notebook.name} binds {WIDTH_PARAMETER} and never reads it, "
        "so an override is accepted and discarded"
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == DECLARED_WIDTH_HELPER
    ]
    assert calls, f"{notebook} never reads the declared width, so nothing sets a default"
    for call in calls:
        assert _depends_on_the_override(tree, call), (
            f"{notebook.parent.name}/{notebook.name} reads the declared width at line "
            f"{call.lineno} without {WIDTH_PARAMETER} reaching that statement, so an override "
            "is accepted and the sweep runs at the width setup.yaml declares"
        )
