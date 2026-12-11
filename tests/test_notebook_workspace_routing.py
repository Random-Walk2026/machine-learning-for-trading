# 中文说明
# 凡是提供 WORKSPACE 参数的笔记本，都必须在两个执行层级使用该参数。
#
# 规范运行未指定工作区时，`open_study` 会通过 `Study.regenerate` 处理，后者沿生成产物的符号链接写入已发布的案例目录。因此，如果笔记本只在预览分支读取 `WORKSPACE`，它就会接受参数，报告所请求的工作区，却把数据行登记到已发布的数据存储中，既不抛出异常，也不发出警告。2026-09-15，这一问题在 `sp500_options` 中留下了 60 行配置分配记录和 201 个文件，而运行的退出状态却显示它已在冻结检查处拒绝执行。
#
# 引发问题的写法是调用 `open_study` 时传入工作区，却将执行层级硬编码为 `execution_tier="preview"`。现在整套笔记本都传入 `EXECUTION_TIER` 参数，使规范运行分支也能将数据写入指定工作区；这里要求每个笔记本都遵循这一写法。
"""Every notebook that offers a WORKSPACE parameter must honour it at both tiers.

`open_study` answers a canonical run with no workspace through `Study.regenerate`, which
writes through the generated-artifact symlinks to the released case directory. A notebook that
reads `WORKSPACE` only on its preview branch therefore accepts the parameter, reports the
workspace it was asked for, and registers its rows in the published store - with no exception
and no warning. On 2026-09-15 that left 60 allocation rows and 201 files in `sp500_options`,
and the run's exit status said it had refused at the freeze.

The shape that does it is an `open_study` call taking a workspace under a hardcoded
`execution_tier="preview"`. The whole fleet passes the `EXECUTION_TIER` parameter instead, so
the canonical branch routes too, and this asks every notebook for that.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CASE_STUDIES = REPO_ROOT / "case_studies"


def _workspace_notebooks() -> list[Path]:
    return sorted(
        path
        for path in CASE_STUDIES.glob("*/[0-9]*.py")
        if 'WORKSPACE: str = ""' in path.read_text()
    )


def unrouted_open_study_calls(source: str) -> list[str]:
    # 中文说明
    # 报告每一处传入工作区却硬编码执行层级的 `open_study` 调用。
    #
    # 调用必须通过笔记本自身的 `EXECUTION_TIER` 参数接收执行层级。在这里使用字符串字面量会把调用固定在一个层级，而实际被固定的只有预览层级。缺陷就在这里：这样一来，规范运行分支就永远不会继续传递工作区参数。
    """Report every `open_study` call that takes a workspace under a hardcoded tier.

    The tier has to reach the call as the notebook's own `EXECUTION_TIER` parameter. A string
    literal there pins the call to one tier, and the only tier anybody pins it to is the
    preview - which is the defect: the canonical branch then never passes the workspace on.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name != "open_study":
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        if "workspace" not in keywords:
            continue
        tier = keywords.get("execution_tier")
        if isinstance(tier, ast.Constant):
            found.append(f"line {node.lineno}: execution_tier={tier.value!r}")
    return found


@pytest.mark.parametrize("path", _workspace_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_a_notebook_offering_a_workspace_routes_it_at_both_tiers(path: Path) -> None:
    unrouted = unrouted_open_study_calls(path.read_text())
    assert not unrouted, (
        f"{path.relative_to(REPO_ROOT)} declares a WORKSPACE parameter and opens its study with "
        f"a hardcoded tier: {'; '.join(unrouted)}. A canonical run given a workspace then falls "
        "through to Study.regenerate and registers in the released case directory while the "
        "caller reads the workspace. Pass execution_tier=EXECUTION_TIER and "
        "workspace=WORKSPACE or None."
    )


def test_the_checker_reports_the_shape_it_exists_to_catch() -> None:
    # 中文说明
    # 阴性对照：#1100 之前的写法，每个已修复的笔记本都曾使用过。
    """Negative control: the pre-#1100 shape, which every fixed notebook used to carry."""
    unrouted = unrouted_open_study_calls(
        'WORKSPACE: str = ""\n'
        'if EXECUTION_TIER == "preview":\n'
        "    study = open_study(\n"
        "        CASE_STUDY_ID,\n"
        '        execution_tier="preview",\n'
        "        workspace=WORKSPACE,\n"
        "    )\n"
    )
    assert unrouted == ["line 3: execution_tier='preview'"]


def test_the_checker_passes_the_shape_the_fleet_uses() -> None:
    assert not unrouted_open_study_calls(
        'WORKSPACE: str = ""\n'
        "study = open_study(\n"
        "    CASE_STUDY_ID,\n"
        "    execution_tier=EXECUTION_TIER,\n"
        "    workspace=WORKSPACE or None,\n"
        ")\n"
    )


def test_every_case_study_with_a_workspace_parameter_is_covered() -> None:
    # 中文说明
    # 检查器如果什么都没选中，也会直接通过，因此要明确它选中了哪些对象。
    """A checker that selects nothing passes vacuously, so say what it selected."""
    notebooks = _workspace_notebooks()
    case_studies = {path.parent.name for path in notebooks}
    assert len(notebooks) > 100, f"only {len(notebooks)} notebooks declare a WORKSPACE parameter"
    assert len(case_studies) == 9, sorted(case_studies)
