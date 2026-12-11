# 中文说明
# 仅修改说明文字不应要求重新运行笔记本，也绝不能让代码改动蒙混过关。
#
# `notebook_provenance.py` 会在笔记本的溯源标记中记录生成它的 `.py` 文件所对应的 blob，因此
# 只要修改 `.py`，笔记本就会被判定为过期。原先的检查已经允许在原 Markdown 单元格内调整措辞，
# 却不允许改变文字的组织结构，例如删除一个单元格、合并两个单元格或新增一个单元格。
# 而要让笔记本符合“三个带标签的结果单元格”这项规则，恰恰需要调整这种结构。
# 这项检查比实际需要更严格：Markdown 单元格在 `.py` 中是一段注释，
# 每个代码单元格都有自己的 `# %%` 标记，而且 Markdown 不产生输出。
#
# `sync-prose` 将新文字合入已执行的笔记本，更新溯源标记指向的 blob，
# 整个过程无需执行任何代码。这些测试验证了保证这种做法可靠的两个条件：
# 原有输出得以保留，对代码单元格的任何改动都会被拒绝。
"""A prose-only edit must not cost a re-run, and must not be able to hide a code change.

`notebook_provenance.py` stamps a notebook with the `.py` blob that produced it, so any
edit to the `.py` reads as stale. Rewording a markdown cell in place was already forgiven;
changing the SHAPE of the prose - deleting a cell, merging two, adding one - was not, and
that is exactly what bringing a notebook under the three-tagged-results-cells rule needs.
The gate was stricter than the physics: a markdown cell is a comment block in the `.py`,
each code cell carries its own `# %%` marker, and markdown produces no outputs.

`sync-prose` folds the new prose into the executed notebook and re-points the stamp,
without executing anything. These tests pin the two properties that make that honest: the
outputs survive, and any change to a code cell is refused.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("tmp_repo")

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "notebook_provenance", REPO / ".github" / "scripts" / "notebook_provenance.py"
)
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)


PY_BEFORE = """# %% [markdown]
# # A notebook
# Some prose.

# %% [markdown]
# A second paragraph, in its own cell.

# %%
total = 1 + 1
total

# %%
print(total)
"""


def _write_pair(root: Path, py_source: str) -> tuple[Path, Path]:
    py = root / "demo.py"
    py.write_text(py_source, encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupytext",
            "--to",
            "ipynb",
            "--output",
            str(root / "demo.ipynb"),
            str(py),
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    nb_path = root / "demo.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    # 模拟一次执行：填入实际的输出和执行计数。
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            n += 1
            cell["execution_count"] = n
            cell["outputs"] = [
                {
                    "output_type": "execute_result",
                    "execution_count": n,
                    "data": {"text/plain": "2"},
                    "metadata": {},
                }
            ]
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return py, nb_path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    # 中文说明
    # 使用临时 Git 仓库，因为溯源标记记录了一个 blob 的标识，工具需要据此读回该对象。
    """A throwaway git repo, because the stamp names a blob and the tool reads it back."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(provenance, "REPO_ROOT", tmp_path)
    return tmp_path


def _stamp(nb_path: Path, py: Path) -> None:
    # `git cat-file` 从对象库读取数据，仅计算文件的哈希值并不会将文件存入对象库。
    # 在项目仓库中，.py 文件已经提交，对应的 blob 已经存在。在这里则必须先添加该文件。
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["metadata"][provenance.STAMP_KEY] = {
        "source_py_blob": provenance.git_blob(py),
        "executed_at": "2026-08-01T00:00:00+00:00",
        "executor": "ml4t-gpu",
        "production": True,
        "parameters": {},
    }
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def test_deleting_a_markdown_cell_keeps_the_outputs_and_the_stamp(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    before = json.loads(nb_path.read_text())
    n_outputs = sum(len(c.get("outputs", [])) for c in before["cells"])
    assert n_outputs == 2

    py.write_text(
        PY_BEFORE.replace("# %% [markdown]\n# A second paragraph, in its own cell.\n\n", "")
    )
    provenance.sync_prose(nb_path)

    after = json.loads(nb_path.read_text())
    assert sum(len(c.get("outputs", [])) for c in after["cells"]) == n_outputs
    stamp = after["metadata"][provenance.STAMP_KEY]
    assert stamp["source_py_blob"] == provenance.git_blob(py)
    # 当时确实是由记录中的执行器完成了这次执行。只有标记指向的 blob 发生变化。
    assert stamp["executed_at"] == "2026-08-01T00:00:00+00:00"
    assert stamp["executor"] == "ml4t-gpu"
    assert "without re-executing" in stamp["notes"]


def test_merging_two_markdown_cells_is_a_prose_edit(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(
        PY_BEFORE.replace(
            "# Some prose.\n\n# %% [markdown]\n# A second paragraph, in its own cell.\n",
            "# Some prose.\n#\n# A second paragraph, folded in.\n",
        )
    )
    provenance.sync_prose(nb_path)
    after = json.loads(nb_path.read_text())
    assert sum(len(c.get("outputs", [])) for c in after["cells"]) == 2
    assert "folded in" in "".join(
        "".join(c["source"]) for c in after["cells"] if c["cell_type"] == "markdown"
    )


def test_a_changed_constant_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE.replace("total = 1 + 1", "total = 1 + 2"))
    with pytest.raises(SystemExit, match="not a prose-only edit"):
        provenance.sync_prose(nb_path)


def test_an_added_code_cell_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE + "\n# %%\nprint('extra')\n")
    with pytest.raises(SystemExit, match="code cells in the executed source"):
        provenance.sync_prose(nb_path)


def test_retagging_a_code_cell_is_refused(repo):
    # 中文说明
    # 单元格标记中包含标签，而标签决定一个单元格是否为参数单元格。
    """The marker carries the tags, and a tag decides whether a cell is a parameters cell."""
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(
        PY_BEFORE.replace("# %%\ntotal = 1 + 1", '# %% tags=["parameters"]\ntotal = 1 + 1')
    )
    with pytest.raises(SystemExit, match="not a prose-only edit"):
        provenance.sync_prose(nb_path)


def test_an_unstamped_notebook_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    with pytest.raises(SystemExit, match="no provenance stamp"):
        provenance.sync_prose(nb_path)


def test_a_partial_loss_of_outputs_is_caught(repo, monkeypatch):
    # 中文说明
    # 只要有一个单元格有输出，`was_executed` 就为 True，因此用它来检查输出是否保留并不合适。
    #
    # 如果一次更新只保留第一个单元格的输出，丢掉其余输出，仍然能通过原来的检查。
    # 随后，笔记本会被重新标记为已完整执行，尽管大部分输出显示为空白。
    # 现在的检查会逐个比较各代码单元格的输出。
    """`was_executed` is True as soon as ONE cell has an output, so it was the wrong guard.

    An update that keeps the first cell's outputs and drops the rest would have passed it,
    and the notebook would then be re-stamped as a complete execution while most of it
    renders blank. The guard compares outputs per code cell instead.
    """
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE.replace("# Some prose.", "# Some other prose."))

    real_run = subprocess.run

    def strip_second_cell(*args, **kwargs):
        result = real_run(*args, **kwargs)
        nb = json.loads(nb_path.read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        code[-1]["outputs"] = []
        nb_path.write_text(json.dumps(nb, indent=1) + "\n")
        return result

    monkeypatch.setattr(provenance.subprocess, "run", strip_second_cell)
    with pytest.raises(SystemExit, match=r"lost theirs"):
        provenance.sync_prose(nb_path)


# --- 检查发现不可放行的差异时会报告什么 -------------------------
#
# `sync-prose` 一直都可用，但 `check` 过去对所有差异给出的答复都是“在标准环境中
# 重新运行”。作者哪怕只移动了一个标题，也会收到重新运行的提示。对于
# `us_equities_panel`，这意味着要花 52 小时。有差异仍然不能通过检查，因为已提交的
# .ipynb 保留着旧文字，必须更新。但两种修复方式中该选哪一种是可以判定的，
# 因此报告会直接指出适用的修复方式。


def test_prose_only_drift_is_classified_as_prose(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_BEFORE + "\n# %% [markdown]\n# A heading added after the run.\n", encoding="utf-8"
    )
    assert provenance.drift_is_prose_only(stamped, py) is True


def test_a_changed_constant_is_not_classified_as_prose(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(PY_BEFORE.replace("total = 1 + 1", "total = 1 + 2"), encoding="utf-8")
    assert provenance.drift_is_prose_only(stamped, py) is False


def test_added_code_cell_is_not_classified_as_prose(repo):
    # 中文说明
    # 判断是否仅修改了文字时，绝不能让夹在新增文字旁的新代码蒙混过关。
    """The failure a prose classifier must not have: new code smuggled in beside new prose."""
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_BEFORE + "\n# %% [markdown]\n# New prose.\n\n# %%\nprint('and new code')\n",
        encoding="utf-8",
    )
    assert provenance.drift_is_prose_only(stamped, py) is False


def test_classification_agrees_with_what_sync_prose_will_accept(repo):
    # 中文说明
    # 报告给出的修复方式必须能处理它所报告的差异。
    #
    # `sync-prose` 用同样的比较来决定是否接受修改，所以凡是报告判定为仅涉及文字的差异，
    # 这条命令都必须能实际解决。
    """The report must not promise a remedy that then refuses.

    `sync-prose` gates itself on the same comparison, so a drift the report calls prose-only
    has to be one this command actually resolves.
    """
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_BEFORE + "\n# %% [markdown]\n# A heading added after the run.\n", encoding="utf-8"
    )
    assert provenance.drift_is_prose_only(stamped, py) is True
    provenance.sync_prose(nb_path)  # 如果与报告的判断不一致，就抛出 SystemExit
    assert (
        provenance.git_blob(py)
        == (json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"])
    )


def test_missing_stamped_blob_is_not_called_prose(repo):
    # 中文说明
    # 无法比较就不能放宽判定：缺少 blob 时，绝不能认定差异仅涉及文字。
    """Cannot compare means cannot soften: an absent blob must not read as prose-only."""
    py, _ = _write_pair(repo, PY_BEFORE)
    assert provenance.drift_is_prose_only("0" * 40, py) is False


PY_WITH_ALT = """# %% [markdown]
# # A notebook with a figure

# %%
show_plotly_with_alt(fig, "The first description.")
"""


def test_changed_alt_text_is_not_classified_as_prose(repo):
    # 中文说明
    # 比较时将替代文本置空会留下的漏洞。
    #
    # `_comparable` 将替代文本的字符串字面量置空，使 `alt_text_only_drift` 可以放行对描述的修正。
    # 不过，这条处理路径在置空的同时，还会检查笔记本的输出元数据是否已经包含新的替代文本。
    # 判断修改是否仅涉及说明文字时，并没有这项检查，而且会保留原有输出。
    # 因此，如果这里也将替代文本置空，仅在源文件中修正替代文本就会被报告为只改动了说明文字，
    # `sync-prose` 会接受这项修改，笔记本也会被标记为最新，
    # 但实际显示的仍然是旧描述。
    """The hole a blanked-alt comparison would open.

    `_comparable` blanks alt literals so that `alt_text_only_drift` can forgive a corrected
    description - but that path pairs the blanking with a check that the notebook's OUTPUT
    metadata already carries the new alt. Prose classification has no such check and keeps
    the outputs, so if it blanked alts too, a source-only alt correction would be reported
    as prose-only, `sync-prose` would accept it, and the notebook would be stamped current
    while still rendering the old description.
    """
    py, nb_path = _write_pair(repo, PY_WITH_ALT)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_WITH_ALT.replace("The first description.", "A corrected description."),
        encoding="utf-8",
    )
    # 替代文本作为第二个位置参数传入，这是 `_blank_alts` 唯一会置空的形式。
    # 如果使用关键字参数 `alt=`，两种比较都会在转储结果中保留它，因此测试虽然会通过，
    # 却根本没有检验置空逻辑。
    before = provenance._comparable(PY_WITH_ALT)
    after = provenance._comparable(py.read_text(encoding="utf-8"))
    assert before == after, "blanked comparison must not see the change - else this is vacuous"

    assert provenance.drift_is_prose_only(stamped, py) is False
    with pytest.raises(SystemExit):
        provenance.sync_prose(nb_path)
