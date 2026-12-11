# 中文说明
# 修正图表说明必须无需重新运行笔记本，也必须有证据可供核验。
#
# 这项机制分为两部分，直到 2026-09-08，其中也只有一部分已经实现。
#
# `alt_text_only_drift` 判断 `.py` 文件与其溯源标记所记录的版本是否仅在替代文本上有差异。
# 检查的后半部分本应要求磁盘上的输出已经包含修正后的字符串，这样，“改了 .py，
# 但执行结果中的替代文本仍是旧内容”就仍会被判为过期。原先，检查从笔记本自身的单元格源码中
# 读取那些替代文本，而这些输出恰好就是由这份源码生成的。因此，它实际上是在用一次执行的结果
# 与其自身比较，对每个执行过的笔记本都返回真，却完全无法判断当前这次修改。实测发现，
# 在 `cme_futures/03_financial_features.py` 中给以普通字符串字面量写成的替代文本追加一句话，
# 检查就会报告 ALT-TEXT ONLY 并允许提交，此时渲染结果中的替代文本仍是旧内容。
#
# 检查真正生效后，只改了源码中的替代文本，输出就确实会被判为过期。这个判断是正确的，
# 但单靠它还起不了作用：当时没有任何机制能把新字符串写入输出元数据，因此始终用不上文档所述的
# 低成本处理方式。`sync-alt` 补上了这一部分。这样做可靠，是因为 `show_plotly_with_alt` 从
# `fig._repr_mimebundle_()` 获取图像，而后者从不接触替代文本字符串，所以同步生成的文件与重新运行
# 所生成的文件逐字节相同。
"""Correcting a figure description must not cost a re-run, and must not be free of proof.

Two halves, and until 2026-09-08 only one of them existed.

`alt_text_only_drift` decides whether a `.py` that drifted from its stamp drifted only in
alt text. Its second half is meant to require that the outputs on disk already carry the
corrected string, so "edited the .py and left the executed alt saying the old thing" stays
stale. It read those alts out of the NOTEBOOK's own cell source, which is the source that
produced those very outputs - so it compared an execution against itself, was true of every
executed notebook, and said nothing about the edit under adjudication. Measured: appending a
sentence to a plain-literal alt in `cme_futures/03_financial_features.py` was reported
ALT-TEXT ONLY and allowed to commit, with the rendered alt still saying the old thing.

Making that check real leaves the corrected alt genuinely stale, which is correct and, on
its own, useless: nothing could write the new string into the output metadata, so the
documented cheap path could never be reached. `sync-alt` is that half. It is sound because
`show_plotly_with_alt` takes the image from `fig._repr_mimebundle_()`, which never sees the
alt string, so the file it produces is byte-for-byte the file a re-run would produce.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("tmp_repo")

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "notebook_provenance", REPO / ".github" / "scripts" / "notebook_provenance.py"
)
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)

PLAIN = """# %% [markdown]
# # A notebook

# %%
from utils.style import show_plotly_with_alt

show_plotly_with_alt(fig, "Bars sorted from tallest at the left to shortest at the right.")
"""

KEYWORD = """# %% [markdown]
# # A notebook

# %%
from utils.style import show_plotly_with_alt

show_plotly_with_alt(fig, alt="Bars sorted from tallest at the left to shortest at the right.")
"""


COMPUTED = """# %% [markdown]
# # A notebook

# %%
from utils.style import show_plotly_with_alt

show_plotly_with_alt(fig, f"IC of {ic:.3f} over {n} folds.")
"""


def _write_pair(root: Path, py_source: str, alt: str) -> tuple[Path, Path]:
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
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        n += 1
        cell["execution_count"] = n
        cell["outputs"] = [
            {
                "output_type": "display_data",
                "data": {"image/png": "iVBOR"},
                "metadata": {"image/png": {"alt": alt}},
            }
        ]
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return py, nb_path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(provenance, "REPO_ROOT", tmp_path)
    return tmp_path


def _stamp(nb_path: Path, py: Path) -> str:
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    blob = provenance.git_blob(py)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["metadata"][provenance.STAMP_KEY] = {
        "source_py_blob": blob,
        "executed_at": "2026-08-01T00:00:00+00:00",
        "executor": "ml4t-gpu",
        "production": True,
        "parameters": {},
    }
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return blob


def _drift(nb_path: Path, py: Path, blob: str) -> bool:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return provenance.alt_text_only_drift(blob, py, nb)


def test_an_alt_the_outputs_do_not_carry_is_not_alt_text_only_drift(repo):
    # 中文说明
    # 本文件正是为了检验这个缺陷：提交检查过去会放行这种情况。
    """The defect this file exists for: the gate used to allow this."""
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right."
    )
    blob = _stamp(nb_path, py)
    py.write_text(PLAIN.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    assert _drift(nb_path, py, blob) is False


def test_an_alt_the_outputs_do_carry_is_alt_text_only_drift(repo):
    # 中文说明
    # 这是不应触发拒绝的另一种情况。没有它，即使提交检查一律拒绝，上面的测试也能通过。
    """The no-hit half. Without it the test above passes against a gate that always says no."""
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right edge."
    )
    blob = _stamp(nb_path, py)
    py.write_text(PLAIN.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    assert _drift(nb_path, py, blob) is True


def test_sync_alt_writes_the_correction_into_the_outputs(repo):
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right."
    )
    blob = _stamp(nb_path, py)
    py.write_text(PLAIN.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    provenance.sync_alt(nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    alts = [
        (o["metadata"]["image/png"]["alt"])
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in (o.get("data") or {})
    ]
    assert alts == ["Bars sorted from tallest at the left to shortest at the right edge."]
    assert nb["metadata"][provenance.STAMP_KEY]["executed_at"] == "2026-08-01T00:00:00+00:00"
    assert nb["metadata"][provenance.STAMP_KEY]["source_py_blob"] != blob
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    assert _drift(nb_path, py, nb["metadata"][provenance.STAMP_KEY]["source_py_blob"]) is True


def test_sync_alt_keeps_the_interpolated_values_of_a_computed_alt(repo):
    # 中文说明
    # 计算这些值需要内核，修改它们周围的文字则不需要。
    """The values need a kernel; the prose around them does not."""
    py, nb_path = _write_pair(repo, COMPUTED, "IC of 0.031 over 5 folds.")
    _stamp(nb_path, py)
    py.write_text(
        COMPUTED.replace(
            'f"IC of {ic:.3f} over {n} folds."', 'f"Rank IC of {ic:.3f} across {n} folds."'
        ),
        "utf-8",
    )
    provenance.sync_alt(nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    alt = next(
        o["metadata"]["image/png"]["alt"]
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in (o.get("data") or {})
    )
    assert alt == "Rank IC of 0.031 across 5 folds."


def test_sync_alt_refuses_a_changed_constant(repo):
    # 中文说明
    # 这项例外仅适用于替代文本，不能用来绕过提交检查。
    """It is the alt exception, not a way past the gate."""
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right."
    )
    _stamp(nb_path, py)
    py.write_text(
        PLAIN.replace("show_plotly_with_alt(fig,", "show_plotly_with_alt(other_fig,"), "utf-8"
    )
    with pytest.raises(SystemExit, match="Re-run the notebook"):
        provenance.sync_alt(nb_path)


def test_sync_alt_refuses_a_computed_alt_that_interpolates_differently(repo):
    # 中文说明
    # 插入值的数量一变，改变的就是替代文本所陈述的内容，而不只是措辞。
    #
    # 这项修改在进入拼接步骤前就会被拒绝：新增的 ``FormattedValue`` 是一个节点，因此，
    # 比较已清空替代文本的 AST 时就能发现它，并报告代码单元格发生了变化。提示指出的是
    # 单元格而非插值本身，这很准确，因为发生变化的是函数调用。
    """A different number of values is a change to what the alt asserts, not to its wording.

    Refused before the splice is reached: an added ``FormattedValue`` is a node, so the
    blanked-AST comparison sees it and reports a changed code cell. The message names the
    cell rather than the interpolation, which is accurate - what changed is the call.
    """
    py, nb_path = _write_pair(repo, COMPUTED, "IC of 0.031 over 5 folds.")
    _stamp(nb_path, py)
    py.write_text(
        COMPUTED.replace(
            'f"IC of {ic:.3f} over {n} folds."', 'f"IC of {ic:.3f} over {n} folds, worst {lo:.3f}."'
        ),
        "utf-8",
    )
    with pytest.raises(SystemExit, match="Re-run the notebook"):
        provenance.sync_alt(nb_path)


@pytest.mark.parametrize(
    ("old_segments", "new_segments", "carried", "expected"),
    [
        (
            ("IC of ", " over ", " folds."),
            ("Rank IC of ", " across ", " folds."),
            "IC of 0.031 over 5 folds.",
            "Rank IC of 0.031 across 5 folds.",
        ),
        # 只有一个片段时没有插值，因此整段替代文本都是固定文字，必须完全匹配。
        (("Sharpe 1.24",), ("Annualised Sharpe 1.24",), "Sharpe 1.24", "Annualised Sharpe 1.24"),
        (("Sharpe ",), ("Annualised Sharpe ",), "Sharpe 1.24", None),
        # 从左往右扫描会取首次出现的分隔符，在这里碰到的却是数值中的小数点：
        # 数值被读成“0”，“031.”则被追加到新措辞之后，
        # 结果得到“IC 0 overall.031.”，还被标记为最新版本。
        # 将最后一个片段锚定在字符串末尾，就能排除这种解析。
        (("IC ", "."), ("IC ", " overall."), "IC 0.031.", "IC 0.031 overall."),
        # 有多种切分方式都与源码相符，因此无法判断笔记本原本采用哪一种。
        # 遇到这种情况就拒绝拼接，不做猜测。
        ((" ", " ", " "), ("x ", " y ", " z"), "a b c d", None),
        # 待填的空位比可填入的值多一个。
        (("A ", " chart."), ("A ", " plot.", " Extra."), "A bar chart.", None),
        # 输出现有的替代文本根本不是由这些片段生成的。
        (
            ("IC of ", " over ", " folds."),
            ("Rank IC of ", " across ", " folds."),
            "something else entirely",
            None,
        ),
    ],
)
def test_splice_keeps_the_values_and_refuses_what_it_cannot_place(
    old_segments, new_segments, carried, expected
):
    # 中文说明
    # 正是拼接操作让含计算值的替代文本可以在没有内核的情况下修正，因此这里直接检验其行为。
    # `sync_alt` 会提前拒绝这些输入形式，它们根本到不了拼接步骤。
    """The splice is what makes a computed alt correctable without a kernel, so it is
    pinned directly - `sync_alt` refuses these shapes earlier and cannot reach them."""
    assert provenance._splice_alt(old_segments, new_segments, carried) == expected


def test_code_bodies_drops_the_preamble_so_cells_line_up(repo):
    # 中文说明
    # `_percent_cells` 将首个单元格标记之前的文件头标为 `code`，而笔记本中没有对应的单元格。
    #
    # 这里差一位，后果并非单元格错位，而是所有笔记本都会被拒绝。替代文本的例外机制会悄然失效，
    # 每次修正替代文本又都得付出重新运行的代价。
    """`_percent_cells` labels the pre-marker header `code`; a notebook has no cell for it.

    Off by one here does not misalign - it rejects every notebook, so the alt exception
    silently stops working and every corrected alt is priced at a re-run again.
    """
    src = "# ---\n# jupyter: meta\n# ---\n\n# %% [markdown]\n# Prose.\n\n# %%\nx = 1\n"
    assert len(provenance._code_bodies(src)) == 1
    assert provenance._code_bodies(src)[0].strip() == "x = 1"


def test_blank_alts_sees_an_alt_passed_by_keyword(repo):
    # 中文说明
    # 缺陷在于，调用只有一个位置参数，于是被跳过，其中的替代文本也就从未被清空。
    #
    # 修复时对整个 main 分支做了统计：8 个文件中有 38 处调用通过关键字传入替代文本，
    # 另有 1,033 处通过位置参数传入。这 38 处全部位于第 7 章，而该章当时已合并，
    # 因此哪怕只修正一处措辞，也得重新执行相应的笔记本。
    """The defect: one positional argument, so the call was skipped and never blanked.

    Counted across main when this was fixed, 38 calls in 8 files pass the alt by
    keyword and 1,033 pass it positionally. All 38 are chapter 7, which had merged
    and so would have paid a re-execution for any wording fix.
    """
    positional = provenance._blank_alts('show_plotly_with_alt(fig, "A bar chart.")')
    keyword = provenance._blank_alts('show_plotly_with_alt(fig, alt="A bar chart.")')
    assert positional is not None and keyword is not None
    assert positional[1] == ["A bar chart."]
    assert keyword[1] == ["A bar chart."], "an alt= call reports no alt at all"


def test_blank_alts_reports_a_call_that_names_no_alt_as_unknowable(repo):
    # 中文说明
    # 这是不应匹配的情况：调用中没有替代文本时，读取关键字参数不能凭空得到一段替代文本。
    #
    # 即使关键字参数的处理在修复前后都能通过这个测试，也要保留它。假如检查器对每个调用
    # 都报告找到了替代文本，其他三个测试也会全部通过。有了这个用例，才能检验检查器是否
    # 真正识别了关键字参数，而不只是报告了更多结果。如果连一个必须继续判为失败的用例
    # 都写不出来，这条规则就称不上规则。
    """The no-hit half: reading keywords must not invent an alt where there is none.

    Keep this even though it passes with and without the keyword fix. The other three
    tests would all pass against a checker that reported an alt for every call, so this
    is the case that makes them about keywords rather than about reporting more. A rule
    you cannot write a must-still-fail case for is not a rule.
    """
    tree_and_alts = provenance._blank_alts("show_plotly_with_alt(fig)")
    assert tree_and_alts is not None
    assert tree_and_alts[1] == []


def test_a_corrected_keyword_alt_is_alt_text_only_drift(repo):
    # 中文说明
    # 这里的行为要求与使用位置参数时相同，这正是此次修复的全部目的。
    """Same contract as the positional case, which is the whole point of the fix."""
    py, nb_path = _write_pair(
        repo, KEYWORD, "Bars sorted from tallest at the left to shortest at the right edge."
    )
    blob = _stamp(nb_path, py)
    py.write_text(KEYWORD.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    assert _drift(nb_path, py, blob) is True


def test_sync_alt_writes_a_keyword_correction_into_the_outputs(repo):
    # 中文说明
    # 端到端检验低成本同步流程：修复前，走完这个流程，输出里仍是旧内容。
    """The cheap path end to end: before the fix this left the outputs saying the old thing."""
    py, nb_path = _write_pair(
        repo, KEYWORD, "Bars sorted from tallest at the left to shortest at the right."
    )
    _stamp(nb_path, py)
    py.write_text(KEYWORD.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    provenance.sync_alt(nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    alts = [
        o["metadata"]["image/png"]["alt"]
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in (o.get("data") or {})
    ]
    assert alts == ["Bars sorted from tallest at the left to shortest at the right edge."]
