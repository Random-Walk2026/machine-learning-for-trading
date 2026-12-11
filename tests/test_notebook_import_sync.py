# 中文说明
# 第四个同步层级：删除一条未被任何代码引用的导入语句，无需重新运行笔记本。
#
# `source_py_blob` 比较的是完整的 blob 对象，因此删除 `import numpy` 就会被判为过期，
# 报告也会要求重新运行。AGENTS.md 的规则 6 已经说明，这种修改无需重新运行，任何不改变计算值的修复
# 都无需重新运行。然而，规则的要求与提交检查的实际行为是两回事。提交检查会拒绝这次提交，
# 规则 5 又规定绝不能绕过钩子。没有专门的同步层级，就根本无法提交对一个有 734 项输出的笔记本中
# 无用导入的清理。在 etfs/13_model_analysis 上实测：修改 .py，用 `jupytext --update` 更新
# 配对文件，所有输出均未改动，`check` 仍以退出码 1 结束，并报告 STALE。
#
# 与前三个层级不同，这个层级的处理方式本身并不能保证安全。Markdown 单元格在 .py 中是注释块；
# 替代文本字面量作为元数据进入输出，不影响图像字节；清理后的路径则与清理程序自身的输出进行比较。
# 未被引用的导入可能通过副作用改变代码单元格的计算结果。无论怎样阅读源码，都无法将这种情况
# 与真正无用的导入区分开来。例如，为了控制 cudart 的符号顺序而写的 `import torch`，本来就不会有
# 任何引用。下面的拒绝条件限定了适用范围：带有 `# noqa: F401` 的导入、带有任何其他注释的导入、
# 新增而非删除的导入、删除后会让 Jupyter 显示单元格末尾表达式的导入，
# 以及代码单元格中的任何其他改动。
"""The fourth sync tier: removing an import nothing references is not a re-run.

`source_py_blob` compares whole blobs, so deleting `import numpy` reads as stale and the
report says re-run. AGENTS.md rule 6 already says it does not owe one - a fix that changes
no computed value never does - but the obligation and the gate are two different things.
The gate refuses the commit, rule 5 says never bypass a hook, and without a tier the dead
import in a 734-output notebook cannot land at all. Measured on etfs/13_model_analysis:
fix the .py, `jupytext --update` the pair, outputs untouched, and `check` still exits 1
with STALE.

What this tier is NOT is safe by construction, and that is the difference from the three
before it. A markdown cell is a comment block in the .py; an alt literal reaches the output
as metadata the image bytes never see; a sanitized path is compared against the sanitizer's
own output. An unreferenced import can change what a code cell computes, by side effect,
and no amount of reading the source separates that case from a dead one - `import torch`
for cudart symbol ordering has zero references by construction. The refusals below are the
narrowing: an import carrying `# noqa: F401`, an import carrying any other comment, an
import that was added rather than removed, an import whose removal exposes a trailing
expression to Jupyter's display, and anything else in a code cell.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

import notebook_provenance  # noqa: E402
from notebook_provenance import (  # noqa: E402
    _comparable,
    _ends_in_an_expression,
    _unused_imports_removed,
    code_cells_only,
    drift_is_prose_only,
    drift_is_unused_import_only,
)

EXECUTED = """# %% [markdown] tags=[]
# # A heading
#
# A paragraph of prose.

# %% tags=[]
import json
from pathlib import Path

import pandas as pd

THRESHOLD = 21

# %% [markdown] tags=[]
# Another paragraph.

# %% tags=[]
frame = pd.DataFrame({"n": [THRESHOLD]})
show_with_alt(frame, "A one-row table of the threshold.")
"""

CLEANED = EXECUTED.replace("import json\nfrom pathlib import Path\n\n", "")


def _blob(text: str) -> str:
    # 中文说明
    # 将 *text* 写入对象库并返回其哈希值，与溯源标记会记录的值一致。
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


# --- 规范化器 ------------------------------------------------------------------


def test_normalizer_ignores_the_repository_config() -> None:
    # 中文说明
    # `--isolated` 必不可少，因为 pyproject.toml 在整个仓库中禁用了 F401。
    #
    # 如果读取该配置，规范化器就会原样返回输入，每项比较都会自然成立，
    # 分类器也就会把真正改变可执行代码的修改当作删除导入而放行。
    """`--isolated` is load-bearing: pyproject.toml switches F401 off repo-wide.

    Reading that config would return the input unchanged, every comparison would trivially
    hold, and the classifier would accept a genuinely executable drift as an import removal.
    """
    assert "F401" in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    normalized = _unused_imports_removed(EXECUTED)
    assert "import json" not in normalized
    assert "from pathlib import Path" not in normalized
    # 往后数两个单元格就会引用 pandas，因此这条导入确实有用，必须保留。
    assert "import pandas as pd" in normalized


def test_normalizer_keeps_a_suppressed_import() -> None:
    # 中文说明
    # 带有 `# noqa: F401` 的导入在规范化后仍然保留，正因如此，删除它才会被检测到。
    """A `# noqa: F401` import survives normalization, which is what makes its removal visible."""
    source = EXECUTED.replace("import json\n", "import torch  # noqa: F401\n")
    assert "import torch  # noqa: F401" in _unused_imports_removed(source)


# --- 本层级必须接受的修改 -------------------------------------------------------

CLEANED_PLUS_MARKDOWN = CLEANED.replace(
    "# %% [markdown] tags=[]\n# Another paragraph.",
    '# %% [markdown] tags=["results"]\n# ### Results\n#\n# The reading goes here.',
)


@pytest.mark.parametrize(
    "edited,expected",
    [
        pytest.param(CLEANED, ["Path", "json"], id="two unreferenced imports removed"),
        pytest.param(
            CLEANED_PLUS_MARKDOWN, ["Path", "json"], id="removal plus a retagged markdown cell"
        ),
    ],
)
def test_tier_accepts(stamped: str, tmp_path: Path, edited: str, expected: list[str]) -> None:
    ok, removed = drift_is_unused_import_only(stamped, _py(tmp_path, edited))
    assert ok
    assert sorted(removed) == expected


def test_prose_tier_refuses_an_import_removal(stamped: str, tmp_path: Path) -> None:
    # 中文说明
    # 各层级的适用范围互不重叠。删除导入会改变 AST，因此 sync-prose 必须拒绝这种修改。
    """The tiers do not overlap. An import removal changes an AST, so sync-prose must refuse."""
    assert not drift_is_prose_only(stamped, _py(tmp_path, CLEANED))


def test_tier_refuses_a_markdown_only_edit(stamped: str, tmp_path: Path) -> None:
    # 中文说明
    # 没有删除任何导入，因此这项修改应由 sync-prose 处理，报告必须指明这一点。
    """Nothing was removed, so this belongs to sync-prose and the report must send it there."""
    edited = EXECUTED.replace("# Another paragraph.", "# Another paragraph, reworded.")
    ok, removed = drift_is_unused_import_only(stamped, _py(tmp_path, edited))
    assert not ok
    assert removed == []


# --- 仍须重新运行的情况 ------------------------------------------------------
#
# 每个用例都同时给出实际执行过的源码和修改后的源码，因为其中两项拒绝条件取决于
# 溯源标记所记录的源码原本包含什么。此前，所有用例都复用同一个带标记的测试夹具，
# 导致两个带注释的用例都退化成了只清理部分导入的情况。于是，拒绝带注释导入的逻辑
# 虽然通过了测试，却没有起任何作用：在变异测试中删除这段逻辑，
# 所有结果都照旧。

ONE_DEAD = EXECUTED.replace("from pathlib import Path\n", "")
ANNOTATED_NOQA = ONE_DEAD.replace("import json\n", "import torch  # noqa: F401\n")
ANNOTATED_PROSE = ONE_DEAD.replace("import json\n", "import json  # kept for the next stage\n")

CASES = [
    pytest.param(
        EXECUTED,
        EXECUTED.replace("import json\n", ""),
        id="one dead import removed and another left behind",
    ),
    pytest.param(
        ANNOTATED_NOQA,
        ANNOTATED_NOQA.replace("import torch  # noqa: F401\n", ""),
        id="a noqa-suppressed import removed",
    ),
    pytest.param(
        ANNOTATED_PROSE,
        ANNOTATED_PROSE.replace("import json  # kept for the next stage\n", ""),
        id="an import carrying any other comment removed",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace("import pandas as pd\n", "import pandas as pd\nimport numpy\n"),
        id="an unreferenced import added",
    ),
    pytest.param(
        EXECUTED, CLEANED.replace("import pandas as pd\n\n", ""), id="a referenced import removed"
    ),
    pytest.param(
        EXECUTED, CLEANED.replace("THRESHOLD = 21", "THRESHOLD = 42"), id="a constant changed"
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace("THRESHOLD = 21", "THRESHOLD = 21\nOFFSET = 3\nprint(OFFSET)"),
        id="a statement added",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace(
            "import pandas as pd\n\nTHRESHOLD", "import pandas as pd\n\n# %% tags=[]\nTHRESHOLD"
        ),
        id="a code-cell boundary moved",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace(
            'show_with_alt(frame, "A one-row table of the threshold.")',
            'show_with_alt(frame, "A one-row table of the threshold.");',
        ),
        id="display suppression changed",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace(
            "# %% tags=[]\nframe = pd.DataFrame", '# %% tags=["results"]\nframe = pd.DataFrame'
        ),
        id="a code cell retagged",
    ),
]


@pytest.mark.parametrize("executed,edited", CASES)
def test_tier_refuses(tmp_path: Path, executed: str, edited: str) -> None:
    ok, _removed = drift_is_unused_import_only(_blob(executed), _py(tmp_path, edited))
    assert not ok


def test_a_ruff_that_cannot_be_imported_is_a_refusal_not_a_no_op(
    monkeypatch, tmp_path: Path
) -> None:
    # 中文说明
    # 缺少 ruff 时，退出码为 1，与静态检查发现问题时完全相同。不能将其解读为“没有需要修复的问题”。
    #
    # `test-unit` 没有安装 ruff。在该环境中，`python -m ruff` 会以退出码 1 结束，并提示“No module named ruff”。
    # 最初的规范化器却据此认定运行已经完成，重新读入未修改的文件，再将每处差异都报告为可执行代码的变化。
    # 这个层级已经失效，却没有任何提示。唯一的迹象是本文件中有三个断言失败；如果某个作业没有运行这些测试，
    # 就连这个迹象也不会有：`sync-imports` 会拒绝每个笔记本，提示代码单元格的位置发生了变化，
    # 看起来和有正当理由的拒绝完全一样。
    """A missing ruff exits 1, exactly as a lint finding does. It must not read as "nothing to fix".

    `test-unit` installed no ruff. `python -m ruff` there exits 1 with "No module named ruff",
    and the first normaliser accepted that as a completed run, read the unmodified file back,
    and reported every drift as executable. The tier was inert and nothing said so - three
    assertion failures in this file were the only symptom, and in a job that did not run them
    there would have been none: `sync-imports` would refuse every notebook with a message about
    code cells having moved, which reads exactly like a correct refusal.
    """
    real = importlib.util.find_spec

    monkeypatch.setattr(
        notebook_provenance.importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "ruff" else real(name, *a, **k),
    )
    assert _unused_imports_removed(EXECUTED) is None
    ok, removed = drift_is_unused_import_only(_blob(EXECUTED), _py(tmp_path, CLEANED))
    assert not ok
    assert removed == []


def test_a_warning_on_stderr_does_not_disarm_the_normalizer(monkeypatch) -> None:
    # 中文说明
    # 即使 Ruff 确实运行并成功完成检查，也会向 stderr 写入警告，因此不能用 stderr 是否为空来判断。
    #
    # 在 ruff 0.15.14 上实测，`check --no-cache <empty dir>` 以退出码 0 结束，在 stderr 中提示“No Python files found
    # under the given path(s)”。`check --isolated --select D203,D211,F401` 则以退出码 1 结束，
    # 在 stdout 中输出十二行实际诊断信息，同时在 stderr 中输出规则不兼容的警告。
    # 本函数使用的 argv 不会触发这两种情况：`--select` 只选一项，不会产生冲突，
    # 而且给出的路径明确指向一个已存在的文件。但只要改一个选项，或换一个 ruff 版本，这两种情况就可能出现。
    # 规范化器如果一看到 stderr 有输出就拒绝处理，就会再次悄然失效。
    """Ruff writes warnings to stderr from runs that ran and succeeded, so emptiness is not the test.

    Measured on ruff 0.15.14: `check --no-cache <empty dir>` exits 0 with "No Python files found
    under the given path(s)" on stderr, and `check --isolated --select D203,D211,F401` exits 1
    with twelve lines of real diagnostics on stdout AND an incompatible-rules warning on stderr.
    Neither can fire under the argv this function uses - one `--select` cannot conflict, the path
    is an explicit existing file - but both are one flag or one ruff release away, and a
    normaliser that refused on any stderr would go inert in the silent direction again.
    """
    real_run = notebook_provenance.subprocess.run

    def warn_but_work(cmd, *args, **kwargs):
        result = real_run(cmd, *args, **kwargs)
        if len(cmd) > 2 and cmd[1:3] == ["-m", "ruff"]:
            return subprocess.CompletedProcess(
                cmd, result.returncode, result.stdout, "warning: something ruff felt like saying\n"
            )
        return result

    monkeypatch.setattr(notebook_provenance.subprocess, "run", warn_but_work)
    normalized = _unused_imports_removed(EXECUTED)
    assert normalized is not None
    assert "import json" not in normalized
    assert "import pandas as pd" in normalized


def test_tier_refuses_a_stamped_blob_that_is_gone(tmp_path: Path) -> None:
    # 中文说明
    # 没有已存储的源码就无法比较，不能因为读不到比较所需的内容就放宽报告的判定。
    """No stored source means no comparison, and an unreadable comparison never softens a report."""
    ok, removed = drift_is_unused_import_only("0" * 40, _py(tmp_path, CLEANED))
    assert not ok
    assert removed == []


# --- 因显示结果改变而拒绝 --------------------------------------------------------------
#
# 删除导入可以在不改变计算结果的情况下改变笔记本的输出，这里就是一种情形，
# 其他比较均无法发现：两边规范化后得到相同的源码，代码单元格的 AST 也一致，
# 而且只要没有重新运行笔记本，无论删除导入会不会改变显示结果，
# 现有输出的数量都会保持不变。

TRAILING_IMPORT = """# %% [markdown] tags=[]
# # A heading

# %% tags=[]
import pandas as pd

frame = pd.DataFrame({"n": [21]})
frame
import json
"""

LEADING_IMPORT = """# %% [markdown] tags=[]
# # A heading

# %% tags=[]
import json

import pandas as pd

frame = pd.DataFrame({"n": [21]})
frame
"""

NO_IMPORT = """# %% [markdown] tags=[]
# # A heading

# %% tags=[]
import pandas as pd

frame = pd.DataFrame({"n": [21]})
frame
"""


def test_tier_refuses_a_removal_that_exposes_a_trailing_expression(tmp_path: Path) -> None:
    # 中文说明
    # `frame` 后面跟着 `import json` 时什么都不显示，删掉这条导入就会显示一张表。
    #
    # 已提交的笔记本保存的是该单元格上次执行时的输出，当时最后一条语句是导入。因此，如果接受这项修改，
    # 就会给源码重新打上标记，而这份源码下次执行时会产生 .ipynb 中没有的输出。
    # 本层级的其他所有比较在这对源码上都会通过，因此必须单独检查并拒绝这种情况，
    # 不能指望其他检查顺带发现它。
    """`frame` then `import json` displays nothing; drop the import and it renders a table.

    The committed notebook holds the cell's outputs from an execution where the import was
    final, so accepting this would restamp a source whose next execution produces an output
    the .ipynb does not have. Every other comparison the tier makes passes on this pair,
    which is why the refusal has to be its own check rather than a consequence of one.
    """
    ok, removed = drift_is_unused_import_only(_blob(TRAILING_IMPORT), _py(tmp_path, NO_IMPORT))
    assert not ok
    assert removed == []


def test_tier_accepts_a_removal_in_front_of_a_trailing_expression(tmp_path: Path) -> None:
    # 中文说明
    # 删除导入前后，最后一条语句都是 `frame`，因此显示结果不变。
    #
    # 这是该拒绝规则不应触发的一面。没有这个用例，即使检查一律拒绝以表达式结尾的单元格，
    # 也仍能通过那个应当拒绝的测试。这样的做法只是保守，
    # 并不能判定具体情况是否应当拒绝。
    """`frame` is the final statement before and after, so the display does not change.

    The negative half of the rule. Without it the guard could refuse every cell that ends
    in an expression and still pass its positive test, which is conservative rather than
    decidable.
    """
    ok, removed = drift_is_unused_import_only(_blob(LEADING_IMPORT), _py(tmp_path, NO_IMPORT))
    assert ok
    assert removed == ["json"]


def test_nothing_the_tier_compares_separates_the_two_display_cases() -> None:
    # 中文说明
    # 分类器所做的比较无法区分应拒绝的那对源码和应接受的那对源码。
    #
    # 这个测试明确了单独设置拒绝条件的原因。两份带溯源标记的源码经规范化后，代码单元格的 AST 相同：
    # 导入放在末尾和放在开头，两者所含的语句相同，只是顺序不同，而修复后两边的这条导入都消失了。
    # 因此，要拒绝其中一种情况并接受另一种，必须单独检查，不能靠 AST 比较来区分。
    # 如果今后的改动让 AST 比较能够区分这两种情况，这个测试就会失败，届时便可以重新审视
    # 显示检查是否还有必要，以免将它留在原处，重复判断其他检查已经能判断的事情。
    """The comparison the classifier makes cannot tell the refused pair from the accepted one.

    Pins what the refusal is for. Both stamped sources normalize to code cells with the same
    AST - a trailing import and a leading one are the same statements in a different order,
    and both are gone after the fix - so the check that rejects one and accepts the other has
    to be its own, not a consequence of the AST comparison. If a later change makes that
    comparison distinguish these, this fails and the display check can be re-examined rather
    than left in place answering a question something else now answers.
    """
    trailing = code_cells_only(_comparable(_unused_imports_removed(TRAILING_IMPORT)))
    leading = code_cells_only(_comparable(_unused_imports_removed(LEADING_IMPORT)))
    assert trailing is not None
    assert trailing == leading


@pytest.mark.parametrize(
    "body,expected",
    [
        pytest.param("frame = 1\nframe", True, id="a trailing expression"),
        pytest.param("frame = 1\nframe\nimport json", False, id="a trailing import"),
        pytest.param("frame = 1", False, id="a trailing assignment"),
        pytest.param("frame = 1\nframe;", True, id="a semicolon does not change the statement"),
        pytest.param("", False, id="an empty cell"),
        pytest.param("frame =", None, id="a body that does not parse"),
    ],
)
def test_the_display_predicate(body: str, expected: bool | None) -> None:
    # 中文说明
    # Jupyter 根据最后一条语句的类型决定渲染什么，单元格的其他内容与这个判断无关。
    #
    # 分号会在运行时抑制显示，但不改变语句本身，因此这里的判定结果是 True。
    # `_comparable` 单独记录分号标志，而文本同步层级已经会拒绝这些标志发生变化的情况。
    """What Jupyter renders is the last statement's kind, and nothing else about the cell.

    A semicolon suppresses the display at run time without changing the statement, so it is
    True here; `_comparable` carries the semicolon flags separately and the prose tier
    already refuses a change to them.
    """
    assert _ends_in_an_expression(body) is expected
