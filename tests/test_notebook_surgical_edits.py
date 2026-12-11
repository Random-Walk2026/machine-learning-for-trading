# 中文说明
# 检查关卡必须指出哪条命令能以最低成本使它所验证的条件重新成立。
#
# `source_py_blob` 比较整个 blob 对象，所以只要编辑了 `.py` 文件，就会判为过期。报告随后必须说明如何处理。在这次改动之前，它只给出两种处理方式：如果只有 Markdown 有变动，就运行 `sync-prose`；其余情况一律“在规范环境中重新运行”。改写图的替代文本并将结果移入带标签的单元格，*正是*让笔记本符合图描述规则所需的修改，却被归入第二类，得为此完整执行一次笔记本。这类修改应使用 `sync-alt`，而 `sync-alt` 本来就能处理它，只有报告给作者指错了路。
#
# 两个分类器只差一个参数。`drift_is_prose_only` 在比较时保留替代文本字面量，`drift_is_alt_and_prose_only` 则将其置空，因此后者检查的是代码单元格中是否有*替代文本字面量以外*的内容发生了变化。两者都允许任意修改 Markdown，因为比较时都会排除纯 Markdown 单元格。添加、删除、合并这类单元格或更改其标签，都不会改变代码单元格的计算内容。
#
# 下面的测试关注哪些改动必须继续判定为不通过。更改常量、移动两个代码单元格之间的 `# %%` 边界以及新增语句，都属于可执行代码的变动。即使将替代文本字面量置空，这些变动仍然存在。
"""The gate has to name the cheapest command that makes its own claim true again.

`source_py_blob` compares whole blobs, so every `.py` edit reads as stale. The report then
has to say what to do about it, and until this landed it had two answers: `sync-prose` when
nothing but markdown moved, and "re-run in the canonical env" for everything else. A pass
that rewrites figure alt text and moves results into tagged cells - which is what conforming
a notebook to the figure-description rule *is* - fell into the second bucket and was priced
at a full execution. It is a `sync-alt`, and `sync-alt` already accepted it; only the report
sent the author somewhere else.

The two classifiers differ in one argument. `drift_is_prose_only` compares with the alt
literals left in, `drift_is_alt_and_prose_only` blanks them, and the second therefore asks
whether anything *other than* an alt literal moved in a code cell. Markdown is free in both,
because both drop the pure-markdown cells: adding, deleting, merging or retagging one cannot
change what a code cell computes.

What must keep failing is the point of the tests below. A changed constant, a moved `# %%`
boundary between two code cells, and a new statement are all executable drift, and blanking
alt literals does not make them anything else.
"""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

import notebook_provenance  # noqa: E402
from notebook_provenance import (  # noqa: E402
    drift_is_alt_and_prose_only,
    drift_is_prose_only,
)

EXECUTED = """# %% [markdown] tags=[]
# # A heading
#
# A paragraph of prose.

# %% tags=[]
import pandas as pd

THRESHOLD = 21

# %% [markdown] tags=[]
# Another paragraph.

# %% tags=[]
fig = make_figure(THRESHOLD)
show_plotly_with_alt(
    fig,
    "A line of the count per year. It rises steadily and then falls away sharply.",
)
"""


def _blob(text: str) -> str:
    # 中文说明
    # 将 *text* 写入对象库，并返回其哈希值，也就是戳记中会记录的值。
    """Write *text* into the object store and return its hash, as a stamp would have."""
    out = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=REPO_ROOT,
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def stamped() -> str:
    return _blob(EXECUTED)


def _py(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "nb.py"
    path.write_text(text, encoding="utf-8")
    return path


# --- 新类别必须接受的改动 -------------------------------------------------

ALT_ONLY = EXECUTED.replace(
    '"A line of the count per year. It rises steadily and then falls away sharply.",',
    '"A line of the count of distinct symbols per year, with the year on the horizontal axis.",',
)

ALT_PLUS_MARKDOWN = ALT_ONLY.replace(
    "# %% [markdown] tags=[]\n# Another paragraph.\n",
    '# %% [markdown] tags=["results"]\n# ### Results\n#\n# The reading goes here.\n\n'
    "# %% [markdown] tags=[]\n# Another paragraph, reworded.\n",
)

RETAG_ONLY = EXECUTED.replace(
    "# %% [markdown] tags=[]\n# Another paragraph.",
    '# %% [markdown] tags=["results"]\n# Another paragraph.',
)


@pytest.mark.parametrize(
    "edited",
    [
        pytest.param(ALT_ONLY, id="alt literal alone"),
        pytest.param(ALT_PLUS_MARKDOWN, id="alt plus a new results cell and a reworded one"),
    ],
)
def test_alt_bucket_accepts(stamped: str, tmp_path: Path, edited: str) -> None:
    assert drift_is_alt_and_prose_only(stamped, _py(tmp_path, edited))


def test_markdown_alone_is_prose_not_alt(stamped: str, tmp_path: Path) -> None:
    # 中文说明
    # 仅修改 Markdown 时，应使用两条命令中成本较低的 `sync-prose`。
    #
    # 两个分类器都接受这种修改，而报告会先询问 `drift_is_prose_only`，因此会引导作者使用完全不动输出元数据的那条命令。
    """A markdown-only edit belongs to `sync-prose`, the cheaper of the two.

    Both classifiers accept it, and the report asks `drift_is_prose_only` first, so the
    author is sent to the command that does not touch output metadata at all.
    """
    py = _py(tmp_path, RETAG_ONLY)
    assert drift_is_prose_only(stamped, py)
    assert drift_is_alt_and_prose_only(stamped, py)


def test_alt_change_is_not_prose_only(stamped: str, tmp_path: Path) -> None:
    # 中文说明
    # 这两个类别在关键处没有重叠：`sync-prose` 必须拒绝替代文本的改动。
    #
    # 它会保留现有输出。如果接受这种改动，输出元数据尚未包含的新替代文本就会被标记为最新，而笔记本仍然显示旧句子。
    """The buckets do not overlap where it matters: `sync-prose` must refuse an alt edit.

    It keeps the outputs, so an alt the output metadata does not carry would be stamped as
    current while the notebook still renders the old sentence.
    """
    assert not drift_is_prose_only(stamped, _py(tmp_path, ALT_ONLY))


# --- 仍然必须重新运行的情形 ----------------------------------------------------

CONSTANT_MOVED = ALT_ONLY.replace("THRESHOLD = 21", "THRESHOLD = 42")
STATEMENT_ADDED = ALT_ONLY.replace("import pandas as pd\n", "import pandas as pd\nimport numpy\n")
BOUNDARY_MOVED = ALT_ONLY.replace(
    "import pandas as pd\n\nTHRESHOLD", "import pandas as pd\n\n# %% tags=[]\nTHRESHOLD"
)
SEMICOLON_ADDED = ALT_ONLY.replace("fig = make_figure(THRESHOLD)", "fig = make_figure(THRESHOLD);")


@pytest.mark.parametrize(
    "edited",
    [
        pytest.param(CONSTANT_MOVED, id="a constant changed"),
        pytest.param(STATEMENT_ADDED, id="a statement added"),
        pytest.param(BOUNDARY_MOVED, id="a code-cell boundary moved"),
        pytest.param(SEMICOLON_ADDED, id="display suppression changed"),
    ],
)
def test_alt_bucket_refuses_executable_drift(stamped: str, tmp_path: Path, edited: str) -> None:
    # 中文说明
    # 将替代文本字面量置空时，仍须检出代码单元格中的任何其他改动。
    """Blanking the alt literals must not forgive anything else in a code cell."""
    py = _py(tmp_path, edited)
    assert not drift_is_alt_and_prose_only(stamped, py)
    assert not drift_is_prose_only(stamped, py)


def test_a_missing_stamped_blob_is_never_forgiven(tmp_path: Path) -> None:
    # 中文说明
    # 没有可供比较的对象时，报告不得放宽要求。这里只有 40 位十六进制数字，没有对应的对象。
    """With nothing to compare against, the report must not soften. 40 hex digits, no object."""
    assert not drift_is_alt_and_prose_only("0" * 40, _py(tmp_path, ALT_ONLY))


# --- 正文提取步骤 ------------------------------------------------------


def test_prose_prints_markdown_and_no_code(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    # 中文说明
    # 这些命令服务于这样的审阅工作：只读正文，不碰代码。
    """The review pass the commands exist to serve: read the writing, touch no code."""
    py = _py(tmp_path, EXECUTED)
    args = type("Args", (), {"notebooks": [str(py)], "all": False})()
    assert notebook_provenance._cmd_prose(args) == 0
    out = capsys.readouterr().out
    assert "A paragraph of prose." in out
    assert "Another paragraph." in out
    assert "markdown cell 1" in out and "markdown cell 2" in out
    assert "THRESHOLD" not in out
    assert "show_plotly_with_alt" not in out


def test_prose_reports_a_cells_tags(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    # 中文说明
    # 编辑者将结果移入带标签的单元格时，必须能看出哪些单元格已有标签。
    """An editor moving results into tagged cells has to see which cells are already tagged."""
    py = _py(tmp_path, RETAG_ONLY)
    args = type("Args", (), {"notebooks": [str(py)], "all": False})()
    notebook_provenance._cmd_prose(args)
    assert 'tags=["results"]' in capsys.readouterr().out


# --- 只有戳记所指的 blob 对象存在，才能执行上述任何操作 ---------------


def _in_object_store(sha: str) -> bool:
    return (
        subprocess.run(
            ["git", "cat-file", "-e", sha], cwd=REPO_ROOT, capture_output=True
        ).returncode
        == 0
    )


def test_a_recorded_blob_is_in_the_object_store(tmp_path: Path) -> None:
    # 中文说明
    # 上述每个分类器都要读取戳记所指的 blob 对象，因此，如果记录了一个尚未存入对象库的对象，整条低成本处理路径就都走不通，失败时还会提示“重新运行”。
    #
    # ``nb-run`` 执行的是工作树中的代码，因此在任务进行期间，某个 ``.py`` 文件已经执行、实际运行的版本却从未提交，是很常见的情况。第二种情形会让问题连续出现：同步成功后会更新戳记，使其指向新的 blob 对象，于是同一会话中的下一次同步会因为上一次刚写入的 SHA 值而拒绝执行。2026-09-11，有两个组各自遇到了这个问题。
    """Every classifier above fetches the stamped blob, so recording one that is not stored
    makes the whole cheap path unreachable - and the message it fails with says "Re-run it".

    ``nb-run`` executes the working tree, so an executed ``.py`` that was never committed at
    the version that ran is the normal mid-task state. The second form bites twice: a
    successful sync re-stamps to the new blob, so the next sync in the same session refuses on
    the sha the previous one just wrote. Two bands hit it independently on 2026-09-11.
    """
    # 每次运行都使用不同的内容。`git hash-object` 根据内容计算哈希值，与路径无关。如果正文固定不变，第一次运行就会把它留在对象库中，此后“未存储”这一半检查就会失去检验作用而直接通过，测试从第二次调用起就不可能失败。
    py = _py(tmp_path, f"{EXECUTED}\n# never committed: {uuid.uuid4()}\n")
    assert not _in_object_store(notebook_provenance.git_blob(py))
    assert _in_object_store(notebook_provenance.git_blob(py, write=True))


def test_a_stored_blob_resolves_for_the_classifiers(tmp_path: Path) -> None:
    # 中文说明
    # 存储对象的目的在于：计算一个版本的哈希值，修改文件，再以该版本为参照对改动进行分类。
    """The end the storing exists for: hash one version, edit, and classify against it."""
    py = _py(tmp_path, EXECUTED)
    stamped = notebook_provenance.git_blob(py, write=True)
    py.write_text(ALT_PLUS_MARKDOWN, encoding="utf-8")
    assert drift_is_alt_and_prose_only(stamped, py)


# --- prose 必须按原有层级呈现正文，不能将其展平 --------------------

INDENTED = """# ---
# jupyter:
#   jupytext:
#     text_representation:
#       format_name: percent
# ---

# %% [markdown]
# # A heading
#
# ```yaml
# features:
#   - name: rsi
#     params:
#       period: 14
# ```
#
# - a list item
#   - nested under it

# %%
x = 1
"""


def test_prose_keeps_markdown_indentation(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    # 中文说明
    # 行首空白在 Markdown 中有含义，因此只应去掉前缀。
    #
    # 对 `#` 后的内容调用 `lstrip()` 会抹掉围栏内 YAML 代码块和每个嵌套列表的缩进。审阅者遇到的就是真实案例：`10_ml4t_library_ecosystem` 中有一个深达四层的 `features:` 块，显示时却没有了层级，导致 `prose` 展示的正文与笔记本中的实际内容不符。
    """Leading whitespace carries meaning in markdown, so only the prefix comes off.

    `lstrip()` after the `#` flattens a fenced YAML block and every nested list, and the
    reviewer's case is real: `10_ml4t_library_ecosystem` has a `features:` block four levels
    deep that rendered flat, so `prose` was showing prose the notebook does not contain.
    """
    args = type("Args", (), {"notebooks": [str(_py(tmp_path, INDENTED))], "all": False})()
    notebook_provenance._cmd_prose(args)
    out = capsys.readouterr().out
    assert "  - name: rsi" in out
    assert "      period: 14" in out
    assert "  - nested under it" in out
    assert "- name: rsi" in out and "\n- name: rsi" not in out


def test_prose_does_not_count_the_jupytext_header(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    # 中文说明
    # `_percent_cells` 的第一项是没有单元格标记的文件头，它并不是单元格。
    #
    # 将其计入会使 `--all` 显示的每个单元格序号和总数都多出一。INDENTED 在文件头之后恰好有两个单元格，第一个是 Markdown 单元格。
    """`_percent_cells` opens with a markerless entry for the header, and it is not a cell.

    Counting it inflated every `--all` position and the total by one. INDENTED has exactly two
    cells after the header, the markdown one first.
    """
    args = type("Args", (), {"notebooks": [str(_py(tmp_path, INDENTED))], "all": True})()
    notebook_provenance._cmd_prose(args)
    assert "(cell 1 of 2)" in capsys.readouterr().out
