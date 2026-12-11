# 中文说明
# 在每个案例研究中，只要给正式运行指定了工作区，它就必须写入该工作区。
#
# 五个案例研究都在 ``research_workflow.py`` 中定义了自己的 ``open_study``，没有使用共享实现，而且对工作区的处理并不一致。``sp500_options`` 和 ``sp500_equity_option_analytics`` 只在预览分支上处理工作区参数。正式运行传入工作区时，会从该工作区读取数据，却返回 ``Study.regenerate``，后者会将数据写入已发布的案例目录。这两个案例都没有抛出异常，也没有发出警告。2026-09-15，一次使用私有注册表的演练就这样在已发布的 ``sp500_options`` 存储中留下了 60 条配置记录和 60 个产物目录，而运行自身的退出状态却表明操作已在冻结环节被拒绝。
#
# 这类问题值得专门编写测试，而不只是修复一次。错误发生时没有任何提示，而且各个案例研究的实现彼此独立，下游也无法区分工作区运行写入的记录和发布流程写入的记录。这里对每个具有 ``open_study`` 的案例研究都验证同一约定，因此下次新增的案例也在测试范围内，无需有人记得在这里补充用例。
"""A canonical run given a workspace must write into it, in every case study.

Five case studies define their own ``open_study`` in ``research_workflow.py`` rather than using
the shared one, and they did not agree on what a workspace means. ``sp500_options`` and
``sp500_equity_option_analytics`` read it on the preview branch only: a canonical run that passed
one read from the workspace and returned ``Study.regenerate``, which writes to the released case
directory. Neither raised and neither warned. On 2026-09-15 a rehearsal against a private registry
left 60 allocation rows and 60 artifact directories in the published ``sp500_options`` store that
way, and the run's own exit status said it had refused at the freeze.

The shape is what makes it worth a test rather than a fix: the wrong behaviour is silent, it is
per case study, and nothing downstream distinguishes a row a workspace run wrote from one the
released path wrote. This asserts the contract across every case study that has an ``open_study``,
so the next one added is covered without anyone remembering to add a case here.
"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest

# 这里列出所有在 research_workflow 中自行定义 open_study 的案例研究。共享的 case_studies.research.open_study 以位置参数接收案例研究，由 tests/test_research_workspace.py 测试。这五个案例使用各自的同名函数覆盖了共享函数。
LOCAL_OPEN_STUDY = [
    "cme_futures",
    "crypto_perps_funding",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_firm_characteristics",
]


def _seed_workspace(workspace: Path, case_study: str) -> Path:
    # 中文说明
    # 写入 `Study.open` 会查找的清单文件，使它直接采用现有工作区，无需复制发布版本。
    #
    # 如果没有这份清单，`Study.open` 就会运行 `create_experiment`，实际复制正式版本的特征和标签。这要耗费数分钟时间和数 GB 空间，而验证这项约定根本用不到这些数据。
    """Write the manifest `Study.open` looks for, so it adopts rather than copying the release.

    Without it `Study.open` runs `create_experiment`, which physically copies the canonical
    features and labels - minutes and gigabytes for a contract this can establish without them.
    """
    target = workspace / case_study
    (target / "config").mkdir(parents=True)
    (target / ".study.json").write_text(
        json.dumps({"schema_version": 1, "case_study": case_study}) + "\n"
    )
    return target


@pytest.mark.parametrize("case_study", LOCAL_OPEN_STUDY)
def test_canonical_with_a_workspace_writes_into_it(case_study, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    workspace = tmp_path / "private"
    target = _seed_workspace(workspace, case_study)

    module = importlib.import_module(f"case_studies.{case_study}.research_workflow")
    study = module.open_study(execution_tier="canonical", workspace=workspace)

    assert study.storage_root("canonical") == target, (
        f"{case_study}.open_study ignored the workspace on a canonical run and would have "
        f"written to {study.storage_root('canonical')}"
    )


def _study_bindings(source: Path) -> list[tuple[int, ast.Call]]:
    # 中文说明
    # 找出笔记本中每一处 ``study = open_study(...)`` 及其所在行号。
    #
    # 变量名就是约定。九个案例研究中共有 142 处这样的绑定，另有四处 ``_workspace_study = open_study(...)``，除此之外没有其他绑定研究对象的方式。笔记本使用 ``study`` 进行计算和登记。以下划线开头的变量是辅助句柄，对应的调用总会传入工作区，随后还会显式检查 ``storage_root``，拒绝从一个注册表读取却向另一个注册表写入的运行。
    """Every ``study = open_study(...)`` in a notebook, with the line it is on.

    The name is the contract. Across the nine case studies there are 142 of these and four
    ``_workspace_study = open_study(...)``, and nothing else binds a study. ``study`` is the one
    the notebook computes and registers with; the underscore-prefixed ones are secondary handles
    that pass a workspace unconditionally and are followed by an explicit ``storage_root`` guard
    refusing a run that reads one registry and writes another.
    """
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "study" for t in node.targets):
            continue
        for inner in ast.walk(node.value):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "open_study"
            ):
                calls.append((inner.lineno, inner))
    return calls


NOTEBOOKS_BINDING_A_STUDY = sorted(
    path
    for path in (Path(__file__).resolve().parents[1] / "case_studies").glob("*/[0-9]*.py")
    if _study_bindings(path)
)


@pytest.mark.parametrize(
    "notebook", NOTEBOOKS_BINDING_A_STUDY, ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_every_notebook_decides_where_its_study_writes(notebook: Path) -> None:
    # 中文说明
    # 即使 ``open_study`` 实现正确，也无法弥补调用处从未传入工作区的问题。
    #
    # 上面的测试检查函数，这个测试检查调用方，两者可以各自独立失败。``us_equities_panel`` 通过共享的 ``open_study`` 打开研究对象。只要传入工作区，共享函数就能将正式运行的读写导向正确位置，但该案例有五个笔记本只在预览分支传入工作区。2026-09-19，一次演练就这样在已发布的存储中登记了五条配置记录、七个总体和 35 个产物目录，还将官方配置总体替换成了一个有六十个成员的总体，其中五十五个成员从未经过计算。
    #
    # 测试直接读取源码，因为要在运行时触发这种行为就必须执行笔记本，每个案例研究都要花数小时。另一个原因是缺陷就出在调用处：预览层级测试永远不会进入的那个分支少传了一个关键字参数。显式传入 ``workspace=None`` 表明调用方做出了选择，因此可以通过检查。省略参数则没有做出选择。
    """A correct ``open_study`` does not help a call site that never passes the workspace.

    The test above covers the function; this covers the caller, and the two fail separately.
    ``us_equities_panel`` opens its study through the shared ``open_study``, which routes a
    canonical run correctly when it is given a workspace, and five of its notebooks passed one on
    the preview branch only. On 2026-09-19 a rehearsal lane registered five allocation rows, seven
    populations and 35 artifact directories in the published store that way, and replaced the
    official allocation population with sixty members of which fifty-five had never been computed.

    It reads the source rather than running the notebook because the behaviour is reachable only
    by executing one, which is hours per case study, and because the defect is the call site: an
    absent keyword, in the branch a preview-tier test never enters. ``workspace=None`` is a
    decision and passes; saying nothing is not a decision.
    """
    missing = [
        lineno
        for lineno, call in _study_bindings(notebook)
        if not any(keyword.arg == "workspace" for keyword in call.keywords)
    ]
    assert not missing, (
        f"{notebook.parent.name}/{notebook.name} binds its study without a workspace at "
        f"line(s) {', '.join(str(n) for n in missing)}. A canonical-tier run that sets one "
        "would read it and write to the published store instead."
    )
