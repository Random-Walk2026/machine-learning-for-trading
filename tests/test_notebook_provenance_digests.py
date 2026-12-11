# 中文说明
# 溯源标记记录本次运行产生的结果，以及产生这些结果的代码。
#
# `source_py_blob` 回答一个问题：自上次有人为这个笔记本写入标记以来，配对的 `.py` 文件是否改动过？
# 读者看到的内容中，有两项不在它的覆盖范围内。
#
# **输出。** 只要 `.py` 文件未改动，笔记本即使保留着此前任意一次运行的输出，也能通过过期检查。
# 确实有一份过时的结果就是这样通过检查的：在 `nohup ... &` 下运行
# `nbconvert --execute --inplace` 时，命令以退出码 0 结束，却没有重写笔记本。
# 于是，写入标记的文件里仍是上一次运行的图表，
# 而仓库中的所有检查都让它通过了。
#
# **库代码。** 案例研究中的数值由 `case_studies/utils/*.py` 中的代码计算，
# 而标记从未覆盖这些代码。#606 一次性修改了全部九个案例研究共用的 `causal.py`。
# 在 `cme_futures` 中，靠人工检查才发现，已提交的输出对应的代码已不在当前代码树中：
# 对于 `fwd_ret_5d`，`analysis_rows` 的变化为 88695 -> 88633，每个 `request_hash` 也随之改变。
# 仓库中没有任何机制能回答“这次运行用的是现在这里的代码吗？”
#
# 现在，写入标记时会记录这两项的摘要，`check` 会重新计算它们。输出摘要不匹配会导致检查失败，
# 因为这意味着笔记本的输出与它声称记录的那次运行不符。库摘要不匹配只会报告，不会导致检查失败。
# 根据 #917 中的测量结果，如果将其列为失败条件，改动生效当天就会阻断三个案例研究中的至少五个笔记本。
# 让这种差异可见是一回事，是否据此判定检查失败需要另行决定。
#
# 在这两个字段出现之前写入的标记，两项都没有。检查只统计这类标记的数量，不判为失败。
# 这项改动生效时共有 423 个。
"""The stamp records what the run produced, and the code that produced it.

`source_py_blob` answers one question: has the paired `.py` changed since somebody
stamped this notebook. Two things a reader sees are outside it.

**The outputs.** A notebook whose `.py` is untouched passes the staleness check
carrying outputs from any earlier run. That is a path a superseded result actually
took: `nbconvert --execute --inplace` under `nohup ... &` exits 0 without rewriting
the notebook, so the stamp goes on a file still holding the previous run's figures,
and every check in the repository passes it.

**The library.** The numbers in a case study are computed in `case_studies/utils/*.py`,
which the stamp never covered. #606 changed `causal.py` under all nine case studies at
once; `cme_futures` found by hand that its committed outputs described code no longer in
the tree - `analysis_rows` 88695 -> 88633 on `fwd_ret_5d`, and every `request_hash` with
it. Nothing in the repository could answer "did this run use the code that is here now".

Both are recorded at stamp time and recomputed by `check`. The outputs digest fails the
gate, because a mismatch means the notebook is not the run it claims. The library digest
is reported and does not fail: on the measurement in #917 it would block at least five
notebooks across three case studies on the day it landed, and turning it into a failure
is a separate decision from being able to see it.

A stamp written before either field existed has neither, and is counted rather than
failed - 423 of them at the time this landed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

pytestmark = pytest.mark.usefixtures("tmp_repo")

import notebook_provenance  # noqa: E402
from notebook_provenance import (  # noqa: E402
    check_all,
    library_digest,
    outputs_digest,
    repo_local_sources,
    stamp_notebook,
)


def _code_cell(source: str, outputs: list[dict], execution_count: int | None = 1) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source,
        "outputs": outputs,
        "execution_count": execution_count,
    }


def _stream(text: str) -> dict:
    return {"output_type": "stream", "name": "stdout", "text": [text]}


def _notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


# -----------------------------------------------------------------------------
# outputs_digest
# -----------------------------------------------------------------------------


def test_a_changed_output_changes_the_digest():
    # 中文说明
    # 这项测试的目的就是确保标记也覆盖已保存的结果。
    """The whole point: the stored result is part of what the stamp covers."""
    before = _notebook([_code_cell("print(sharpe)", [_stream("0.81\n")])])
    after = _notebook([_code_cell("print(sharpe)", [_stream("0.42\n")])])

    assert outputs_digest(before) != outputs_digest(after)


def test_re_running_the_same_cells_renumbers_without_moving_the_digest():
    # 中文说明
    # `execution_count` 是内核的计数器，不是运行结果。
    #
    # 笔记本重新执行后，如果得到的值相同，摘要就必须保持不变，否则每次重跑
    # 都会被判为结果变化，这类报告也就成了噪声。
    """`execution_count` is the kernel's counter, not a result.

    A notebook re-executed to the same values must keep its digest, or every
    re-run would read as a changed result and the class would be noise.
    """
    outputs = [_stream("0.81\n")]
    first = _notebook([_code_cell("print(sharpe)", outputs, execution_count=1)])
    second = _notebook([_code_cell("print(sharpe)", outputs, execution_count=7)])

    assert outputs_digest(first) == outputs_digest(second)


def test_an_execution_count_inside_an_output_is_ignored_too():
    # 中文说明
    # `execute_result` 自带一个计数器，嵌套在下一层。
    """`execute_result` carries its own counter, nested one level down."""
    result = {"output_type": "execute_result", "data": {"text/plain": ["3"]}}
    first = _notebook([_code_cell("1 + 2", [{**result, "execution_count": 1}])])
    second = _notebook([_code_cell("1 + 2", [{**result, "execution_count": 9}])])

    assert outputs_digest(first) == outputs_digest(second)


def test_papermills_injected_cell_does_not_move_the_digest():
    # 中文说明
    # `nb-run.sh` 先写入标记，再删除该单元格，因此计算摘要时必须忽略它。
    #
    # 删除单元格的前后顺序都有约束：标记程序要用注入的单元格核对自身的参数声明，
    # 所以必须先运行标记程序，随后必须删除该单元格，以免
    # `jupytext --sync` 将实参值写入配对的 `.py` 文件。因此，如果把该单元格计入摘要，
    # 摘要描述的就是一个从未提交的笔记本版本。过去每次带参数的生产运行都会对一个
    # 未经任何编辑的文件报告 OUTPUTS CHANGED。
    """`nb-run.sh` stamps before dropping that cell, so the digest must not see it.

    The ordering is fixed at both ends: the stamper cross-checks its parameter declaration
    against the injected cell, so it has to run first, and the cell has to go before
    `jupytext --sync` can bake the argument values into the paired `.py`. A digest that
    counted the cell therefore described a notebook that is never committed, and every
    parameterized production run reported OUTPUTS CHANGED on a file nothing had edited.
    """
    committed = _notebook([_code_cell("print(sharpe)", [_stream("0.81\n")])])
    executed = _notebook(
        [
            {
                "cell_type": "code",
                "metadata": {"tags": ["injected-parameters"]},
                "source": "REPLACE_HOLDOUT = True\n",
                "outputs": [],
                "execution_count": None,
            },
            _code_cell("print(sharpe)", [_stream("0.81\n")]),
        ]
    )

    assert outputs_digest(executed) == outputs_digest(committed)


def test_the_parameters_cell_itself_is_still_covered():
    # 中文说明
    # 只排除 papermill 遗留的单元格，笔记本自身的参数单元格仍要计入摘要。
    #
    # 参数单元格包含读者会编辑的源码，也可以包含输出。如果将它排除在摘要之外，
    # 带标记的笔记本就能改变其声明的内容，而检查却无法察觉。
    """Only papermill's fossil is excluded, not the notebook's own parameters cell.

    That cell is source a reader edits and can carry output; dropping it from the digest
    would let a stamped notebook change what it declares without the gate noticing.
    """
    before = _notebook(
        [
            {
                "cell_type": "code",
                "metadata": {"tags": ["parameters"]},
                "source": "LABEL = 'fwd_ret_5d'\n",
                "outputs": [_stream("fwd_ret_5d\n")],
                "execution_count": 1,
            }
        ]
    )
    after = _notebook(
        [
            {
                "cell_type": "code",
                "metadata": {"tags": ["parameters"]},
                "source": "LABEL = 'fwd_ret_5d'\n",
                "outputs": [_stream("fwd_ret_21d\n")],
                "execution_count": 1,
            }
        ]
    )

    assert outputs_digest(before) != outputs_digest(after)


def test_editing_prose_does_not_change_the_digest():
    # 中文说明
    # `sync-prose` 的目的就是让编辑 Markdown 无需重跑笔记本，这项测试确保这一点始终成立。
    """`sync-prose` exists so a markdown edit costs no re-run; this keeps it true."""
    code = _code_cell("print(sharpe)", [_stream("0.81\n")])
    before = _notebook([{"cell_type": "markdown", "metadata": {}, "source": "## A"}, code])
    after = _notebook([{"cell_type": "markdown", "metadata": {}, "source": "## B"}, code])

    assert outputs_digest(before) == outputs_digest(after)


def test_the_digest_is_over_the_parsed_notebook_not_its_bytes(tmp_path: Path):
    # 中文说明
    # 重新排版 JSON 不应被判为结果变化。
    """Reformatting the JSON must not read as a changed result."""
    nb = _notebook([_code_cell("print(sharpe)", [_stream("0.81\n")])])
    compact = json.loads(json.dumps(nb, separators=(",", ":")))
    spaced = json.loads(json.dumps(nb, indent=4))

    assert outputs_digest(compact) == outputs_digest(spaced)


# -----------------------------------------------------------------------------
# library_digest
# -----------------------------------------------------------------------------


def test_a_case_study_notebook_reaches_the_helpers_that_compute_its_numbers():
    # 中文说明
    # 这就是提交 #917 所依据的具体案例。
    #
    # 因果分析笔记本中的数值来自 `case_studies/utils/causal.py`，
    # 而这个文件恰好不在 `source_py_blob` 的覆盖范围内。
    """The concrete case #917 was filed from.

    `case_studies/utils/causal.py` is where a causal notebook's numbers come from,
    and it is exactly what `source_py_blob` does not cover.
    """
    py = REPO_ROOT / "case_studies/etfs/12_causal_dml.py"
    if not py.exists():
        pytest.skip("the etfs causal notebook is not in this tree")

    reached = {p.relative_to(REPO_ROOT).as_posix() for p in repo_local_sources(py)}

    assert "case_studies/utils/causal.py" in reached


def test_the_import_graph_is_transitive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 笔记本间接导入的模块也要计入摘要。
    #
    # 对于通过 `case_studies/research/` 间接导入 `causal.py` 的笔记本，
    # 只扫描一层依赖会完全漏掉该文件，而大多数笔记本正是通过这条路径导入它的。
    """A module the notebook imports indirectly still counts.

    A one-level scan would miss `causal.py` entirely for any notebook that reaches
    it through `case_studies/research/`, which is how most of them do.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    (tmp_path / "leaf.py").write_text("VALUE = 1\n")
    (tmp_path / "middle.py").write_text("import leaf\n")
    entry = tmp_path / "entry.py"
    entry.write_text("import middle\n")

    reached = {p.name for p in repo_local_sources(entry)}

    assert reached == {"middle.py", "leaf.py"}


def test_a_module_imported_by_name_from_a_package_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # `from case_studies.utils import causal` 将模块名放在导入别名节点中。
    #
    # 这里的 `node.module` 是包名，因此只解析它就会在找到
    # `__init__.py` 后停止，离实际改动的文件还差一步。
    """`from case_studies.utils import causal` names the module in the alias.

    `node.module` is the package there, so resolving only that finds
    `__init__.py` and stops - one short of the file that actually changed.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "causal.py").write_text("EFFECT = 1\n")
    entry = tmp_path / "entry.py"
    entry.write_text("from pkg import causal\n")

    reached = {p.relative_to(tmp_path).as_posix() for p in repo_local_sources(entry)}

    assert "pkg/causal.py" in reached


def test_an_installed_package_is_not_repo_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 第三方依赖的版本由 uv.lock 锁定，由 check_env_matches_lock 检查。
    """Third-party versions are uv.lock's business, and check_env_matches_lock's."""
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    entry = tmp_path / "entry.py"
    entry.write_text("import json\nimport numpy as np\nfrom pathlib import Path\n")

    assert repo_local_sources(entry) == []


def test_moving_a_module_is_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 摘要同时取决于文件路径和内容。
    #
    # 两个文件即使逐字节相同，只要路径不同，对应的导入图就不同。
    # 如果重命名改变了笔记本实际导入的文件，摘要就必须反映这一变化。
    """The digest is keyed by path as well as content.

    Two files with identical bytes at different paths are not the same import
    graph, and a rename that changes what a notebook resolves must show.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    (tmp_path / "helper.py").write_text("VALUE = 1\n")
    entry = tmp_path / "entry.py"
    entry.write_text("import helper\n")
    before = library_digest(entry)

    (tmp_path / "helper.py").rename(tmp_path / "renamed.py")
    entry.write_text("import renamed\n")

    assert library_digest(entry) != before


def test_a_notebook_with_no_repo_imports_still_has_a_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 必须能区分“未导入仓库内的模块”和“未记录”。
    """ "No repo-local imports" and "not recorded" must not look the same."""
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    entry = tmp_path / "entry.py"
    entry.write_text("import json\n")

    assert library_digest(entry)


# -----------------------------------------------------------------------------
# 溯源检查
# -----------------------------------------------------------------------------


def _seed_stamped_pair(root: Path, source: str = "print(1)\n") -> tuple[Path, Path]:
    py = root / "nb.py"
    py.write_text(f"# %%\n{source}")
    nb_path = root / "nb.ipynb"
    nb_path.write_text(json.dumps(_notebook([_code_cell(source, [_stream("1\n")])])))
    stamp_notebook(nb_path, executor="test", parameters={})
    return py, nb_path


def test_replacing_the_outputs_fails_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 带标记的笔记本保存着它从未在任何一次运行中产生过的输出。
    #
    # 这就是 `--execute --inplace` 的故障表现：标记声称记录了一次运行，`.py` 文件
    # 没有改动，所以过期检查通过，但笔记本中的图表仍然来自
    # 上一次运行。
    """A stamped notebook holding outputs no run of it produced.

    This is the `--execute --inplace` failure: the stamp claims a run, the `.py`
    is untouched so the staleness check passes, and the figures are the previous
    run's.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])
    _, nb_path = _seed_stamped_pair(tmp_path)
    assert check_all().outputs_changed == []

    nb = json.loads(nb_path.read_text())
    nb["cells"][0]["outputs"] = [_stream("999\n")]
    nb_path.write_text(json.dumps(nb))

    result = check_all()
    assert result.outputs_changed == ["nb.ipynb"]
    assert result.stale == [], "the .py is untouched, which is the whole problem"


def test_moving_an_imported_module_is_reported_but_does_not_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 检测到库代码变动时会明确列出并打印报告，暂不据此判定检查失败；这正是 #917 规定的实施顺序。
    """Library drift is named and printed, not enforced - #917's own sequencing."""
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])
    (tmp_path / "helper.py").write_text("EFFECT = 1\n")
    _seed_stamped_pair(tmp_path, source="import helper\nprint(helper.EFFECT)\n")
    assert check_all().library_drift == []

    (tmp_path / "helper.py").write_text("EFFECT = 2\n")

    result = check_all()
    assert result.library_drift == ["nb.ipynb"]
    assert result.outputs_changed == [], "the stored outputs are untouched"
    assert result.stale == [], "and so is the .py"


def test_a_stamp_predating_the_digests_is_counted_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 这项改动之前写入的每个标记都缺少这两个字段。
    #
    # 如果将这些标记判为失败，所有分支的检查都会立刻因一个实际不存在的缺陷而报错。
    # 只统计数量，就能持续看到还有多少标记需要补填。
    """Every stamp written before this change lacks both fields.

    Failing them would turn every branch red at once for a defect none of them
    has. Counting them keeps the backfill visible instead.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])
    _, nb_path = _seed_stamped_pair(tmp_path)

    nb = json.loads(nb_path.read_text())
    stamp = nb["metadata"][notebook_provenance.STAMP_KEY]
    del stamp["outputs_digest"]
    del stamp["library_digest"]
    nb["cells"][0]["outputs"] = [_stream("anything at all\n")]
    nb_path.write_text(json.dumps(nb))

    result = check_all()
    assert result.undigested == ["nb.ipynb"]
    assert result.outputs_changed == []
    assert result.library_drift == []


def test_stamping_records_both_digests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    _, nb_path = _seed_stamped_pair(tmp_path)

    stamp = json.loads(nb_path.read_text())["metadata"][notebook_provenance.STAMP_KEY]

    assert stamp["outputs_digest"] and stamp["library_digest"]


def test_folding_prose_in_keeps_the_outputs_digest_valid(tmp_path: Path, monkeypatch):
    # 中文说明
    # `sync-prose` 必须继续做到无需重跑，这正是它存在的理由。
    #
    # 它会重写 `source_py_blob`，同时保留执行所得的输出。如果这一操作会使输出摘要失效，
    # 每次同步正文修改都会被报告为结果变化，
    # 仓库中代价最小的修正也会再次需要重跑笔记本，
    # 而这正是设计 sync-prose 时要省去的开销。
    """`sync-prose` must stay free, which is the whole reason it exists.

    It rewrites `source_py_blob` and keeps the executed outputs. If the outputs
    digest did not survive that, every prose fold would be reported as a changed
    result and the cheapest correction in the repository would cost a re-run
    again - the exact cost sync-prose was built to remove.
    """
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])

    py = tmp_path / "nb.py"
    py.write_text("# %% [markdown]\n# A paragraph.\n\n# %%\nprint(1)\n")
    subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--output", "nb.ipynb", "nb.py"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    nb_path = tmp_path / "nb.ipynb"
    nb = json.loads(nb_path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = 1
            cell["outputs"] = [_stream("1\n")]
    nb_path.write_text(json.dumps(nb, indent=1) + "\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    stamp_notebook(nb_path, executor="test", parameters={})
    assert check_all().outputs_changed == []

    py.write_text(
        "# %% [markdown]\n# A rewritten paragraph, and a second sentence.\n\n# %%\nprint(1)\n"
    )
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    notebook_provenance.sync_prose(nb_path)

    result = check_all()
    assert result.outputs_changed == []
    assert result.stale == [], "sync-prose re-points the blob, so nothing is stale"


# -----------------------------------------------------------------------------
# 摘要旨在识别、且只有在写入标记时才能发现的故障
# -----------------------------------------------------------------------------


def test_stamping_a_run_that_never_wrote_the_notebook_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 在 `nohup ... &` 下运行 `--execute --inplace` 时，命令以退出码 0 结束，却没有重写文件。
    #
    # 摘要根据写入标记时磁盘上的内容计算，因此一旦写入这样的标记，
    # 后续每次检查都会得到与标记一致的结果，再也无从发现异常。
    # 只有在决定拒绝写入标记的这一刻，仍能看出问题：源码已经改变，
    # 输出却与上一次运行的完全相同。
    """`--execute --inplace` under `nohup ... &` exits 0 without rewriting the file.

    The digests are computed from whatever is on disk at stamp time, so once such a
    stamp is written every later check agrees with itself and nothing is left to
    disagree. This refusal is the only place the state is still visible: the source
    moved and the outputs are exactly the previous run's.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    py, nb_path = _seed_stamped_pair(tmp_path)

    py.write_text("# %%\nprint(2)\n")
    with pytest.raises(SystemExit) as exc:
        stamp_notebook(nb_path, executor="test", parameters={})

    assert "never wrote this file" in str(exc.value)


def test_a_refusal_about_a_notebook_outside_the_repo_prints_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 三种拒绝写入标记的提示都会指明笔记本，而笔记本可能位于 REPO_ROOT 之外。
    #
    # 遇到根目录以外的路径时，`relative_to` 会抛出异常。于是，最需要提示的调用方，也就是
    # 被拒绝的一方，看到的却是错误处理过程中产生的 `ValueError` 回溯，而非原本的错误提示。
    # `clear` 早已在相应位置用 `try`/`except` 处理这种情况，说明它确实会发生，
    # 并非仅仅是推测。只要在别处执行笔记本，它就位于工作树之外，
    # 例如运行临时副本，或在 `/tmp` 下的暂存路径中运行。
    """The three refusals name the notebook, and a notebook may not be under REPO_ROOT.

    `relative_to` raises for a path outside the root, so the caller who most needs the
    message - the one being refused - got a `ValueError` traceback out of the error path
    instead of the error. `clear` already carried a local `try`/`except` for this, which is
    what says it happens rather than that it might. A notebook is outside the worktree
    whenever it is executed somewhere else: a scratch copy, a staging path under `/tmp`.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path / "repo")
    (tmp_path / "repo").mkdir()

    py = outside / "nb.py"
    py.write_text("# %%\nprint(1)\n")
    nb_path = outside / "nb.ipynb"
    nb_path.write_text(json.dumps(_notebook([_code_cell("print(1)\n", [], execution_count=None)])))

    with pytest.raises(SystemExit) as exc:
        stamp_notebook(nb_path, executor="test", parameters={})

    message = str(exc.value)
    assert "nothing in it was executed" in message
    assert str(nb_path) in message


def test_a_deterministic_notebook_can_say_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 拒绝写入标记依据的是启发式判断，因此调用方必须能够明确推翻这一判断。
    #
    # 源码改动后，笔记本打印的内容确实可能毫无变化。
    # 有了这个例外选项，就需要有人明确确认这一点，而不会默默放行。
    """The refusal is a heuristic, so it has to be answerable.

    A source change that genuinely alters nothing the notebook prints is possible;
    the escape hatch makes that a statement someone made rather than a silence.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    py, nb_path = _seed_stamped_pair(tmp_path)
    py.write_text("# %%\nprint(2)\n")

    stamp = stamp_notebook(nb_path, executor="test", parameters={}, allow_unchanged_outputs=True)

    assert stamp["source_py_blob"] == notebook_provenance.git_blob(py)


def test_re_stamping_unchanged_source_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 重新运行同一个 `.py` 文件并得到相同的值，无法说明笔记本文件是否被重写。
    #
    # 如果在这种情况下触发拒绝，确定性笔记本每次正常重写标记都会报错，
    # 这样的检查自然会被人忽略。
    """Re-running the same `.py` to the same values says nothing about the write.

    Firing here would make every ordinary re-stamp of a deterministic notebook an
    error, which is how a check earns being ignored.
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    _, nb_path = _seed_stamped_pair(tmp_path)

    assert stamp_notebook(nb_path, executor="test", parameters={})["outputs_digest"]


# -----------------------------------------------------------------------------
# 摘要检查必须保留的两种例外
# -----------------------------------------------------------------------------


def test_correcting_figure_alt_text_does_not_read_as_a_changed_result():
    # 中文说明
    # `alt_text_only_drift` 允许只修改 `.py` 文件中的替代文本，但这一流程
    # 要求同时修正对应的输出元数据。只有当“笔记本输出元数据中的每个替代文本都已经等于
    # 其所在单元格中的字面量”时，才会接受这项变动。
    # 如果把替代文本计入哈希，原本应通过这项例外免于重跑的修正反而会导致检查失败：
    # 对于 `nasdaq100_microstructure/04`，仅仅改写四句话，重跑就要耗费 90 分钟和 43 GB。
    """`alt_text_only_drift` forgives an alt-only `.py` edit, and that workflow
    requires the matching output metadata to be corrected too - it accepts the drift
    only when "every alt in the notebook's output metadata already equals the literal
    in its own cell". Hashing the alt would fail exactly the correction the exception
    was built to make free: `nasdaq100_microstructure/04` is 90 minutes and 43 GB to
    restate four sentences.
    """

    def figure(alt: str) -> dict:
        return {
            "output_type": "display_data",
            "data": {"image/png": "AAAA"},
            "metadata": {"image/png": {"alt": alt}},
        }

    before = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("A blue line.")])])
    after = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("A rising blue line.")])])

    assert outputs_digest(before) == outputs_digest(after)


def test_the_image_behind_the_alt_text_is_still_hashed():
    # 中文说明
    # 清空替代文本时，不能把它描述的图也清空。
    """Blanking the alt must not blank the figure it describes."""

    def figure(png: str) -> dict:
        return {
            "output_type": "display_data",
            "data": {"image/png": png},
            "metadata": {"image/png": {"alt": "A blue line."}},
        }

    before = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("AAAA")])])
    after = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("BBBB")])])

    assert outputs_digest(before) != outputs_digest(after)


def test_a_package_inside_a_chapter_directory_is_reached():
    # 中文说明
    # `17_portfolio_construction/deepm/` 是一个通过点分名称导入的实际 Python 包。
    #
    # 过去只从仓库根目录解析点分名称，导致摘要漏掉了
    # 计算该章投资组合配置的代码，因此即使这些代码发生变化，
    # 也完全不会报告库代码变动。
    """`17_portfolio_construction/deepm/` is a real package, imported dotted.

    Resolving dotted names from the repo root alone left the code that computes
    that chapter's allocations out of the digest, so a change to it produced no
    drift report at all.
    """
    py = REPO_ROOT / "17_portfolio_construction/13_deepm_regime_robust.py"
    if not py.exists():
        pytest.skip("the deepm notebook is not in this tree")

    reached = {p.relative_to(REPO_ROOT).as_posix() for p in repo_local_sources(py)}

    assert "17_portfolio_construction/deepm/model.py" in reached
    assert "17_portfolio_construction/deepm/train.py" in reached
