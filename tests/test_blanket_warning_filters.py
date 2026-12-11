# 中文说明
# 任何笔记本都不得屏蔽所有警告，仍在这样做的笔记本清单只许缩短。
#
# `rules/notebook-standards.md` 的 M2 条款曾要求在每个笔记本的开头调用 `warnings.filterwarnings("ignore")`，
# 共有 243 个文件采用了这种做法。2026-09-08，条款缩小了屏蔽范围：
# 按名称屏蔽干扰性消息，并按警告类别和
# 模块过滤。凡是可能反映实际问题的警告都应保留，包括拟合未收敛、
# 溢出和除零。
#
# 不能一次性从所有文件中删掉这项全局调用。删除它会改动代码单元，
# 因此溯源检查会将笔记本标记为过期，必须重新执行后
# 才能提交。这样做是合理的，因为改动的目的就是让渲染结果开始
# 显示警告。因此，这项工作需要逐步重新执行各个笔记本。在此期间，
# `.github/ci/blanket-warning-filters.txt` 用来确保清单与实际情况相符：含有
# 该调用的文件必须列入清单，已列入的文件也必须仍然含有该调用。
#
# 后一项条件能让清单随修复而缩短，避免条目过时。否则，笔记本修好后，
# 对应条目仍会留下，清单便无法反映文件集的实际情况。
# `.github/ci/unit-test-quarantine.txt` 记录了反方向的同类问题：一些从未列入清单的文件
# 没有在任何 CI 作业中运行。
"""No notebook may silence every warning, and the list of the ones that still do may only shrink.

`rules/notebook-standards.md` clause M2 used to prescribe `warnings.filterwarnings("ignore")`
in every preamble, and 243 files took it up. It was narrowed on 2026-09-08:
suppress the noisy messages by name, filtered by category and
module, and leave visible anything that may report a real problem - a fit that did not
converge, an overflow, a divide-by-zero.

The blanket call cannot simply be deleted everywhere at once. Removing it is a code-cell
change, so the provenance gate marks the notebook stale and it has to be re-executed before
it can be committed - correctly, because the point of the change is that the render starts
showing warnings. That makes this a re-execution programme, and
`.github/ci/blanket-warning-filters.txt` is what keeps it honest in the meantime: a file
carrying the call must be listed, and a listed file must still carry it.

The second half is what makes the list shrink rather than rot. Without it a line stays behind
after its notebook is fixed, and the list stops describing the corpus - the failure that
`.github/ci/unit-test-quarantine.txt` documents from the other direction, where files nobody
had listed ran in no CI job at all.
"""

import ast
import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWLIST = REPO_ROOT / ".github/ci/blanket-warning-filters.txt"


def blanket_filter_lines(source: str) -> list[int]:
    # 中文说明
    # 模块级 `warnings.filterwarnings("ignore")` 调用所在的行号。
    #
    # 只检查模块级调用，且仅检查没有额外参数的形式。指定警告类别或
    # 模块的调用符合规范，而位于 `catch_warnings()` 或函数内部的调用，其作用域
    # 仅限于所包裹的代码。`tests/test_max_symbols_reduces_a_vectorized_backtest.py` 正是利用
    # 这一点，验证即使启用全局过滤，诊断消息仍能显示。如果改用源码文本匹配，
    # 这两种情况都会被误报，`case_studies/utils/backtest_runner.py` 也会被误报，而它
    # 只是在文档字符串里引用了该调用。
    """Line numbers of module-level `warnings.filterwarnings("ignore")` calls.

    Module level only, and only the argument-free form. A call that names a category or a
    module is what the standard asks for, and one inside `catch_warnings()` or a function is
    scoped to what it wraps - `tests/test_max_symbols_reduces_a_vectorized_backtest.py` uses
    exactly that to prove a diagnostic survives the blanket filter. Matching the source text
    instead would flag both, and would flag `case_studies/utils/backtest_runner.py`, which
    only quotes the call in a docstring.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found = []
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        func = call.func
        if not isinstance(func, ast.Attribute) or func.attr != "filterwarnings":
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != "warnings":
            continue
        if call.keywords:
            continue
        if len(call.args) == 1 and getattr(call.args[0], "value", None) == "ignore":
            found.append(node.lineno)
    return found


def tracked_python_files() -> list[pathlib.Path]:
    # 中文说明
    # 所有纳入版本控制的 .py 文件。使用 `git ls-files` 获取列表，不遍历目录，因此 `.venv` 不会出现在结果中。
    """Every tracked .py file. `git ls-files` rather than a walk, so `.venv` cannot appear."""
    out = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [REPO_ROOT / f for f in out]


def listed() -> set[str]:
    lines = ALLOWLIST.read_text().splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def carrying() -> set[str]:
    out = set()
    for path in tracked_python_files():
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if blanket_filter_lines(source):
            out.add(path.relative_to(REPO_ROOT).as_posix())
    return out


def test_no_unlisted_file_silences_every_warning() -> None:
    unlisted = sorted(carrying() - listed())
    assert not unlisted, (
        "These files install a blanket warnings.filterwarnings('ignore'), which clause M2 no "
        "longer permits. Filter the noisy messages by name instead, giving a category and a "
        "module, and leave convergence and numerical warnings visible:\n  " + "\n  ".join(unlisted)
    )


def test_no_listed_file_has_already_been_fixed() -> None:
    stale = sorted(listed() - carrying())
    assert not stale, (
        "These files no longer install a blanket filter, so their lines in\n"
        f"{ALLOWLIST.relative_to(REPO_ROOT)} are spent and must be deleted. The list only "
        "means something while it describes the corpus exactly:\n  " + "\n  ".join(stale)
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('import warnings\nwarnings.filterwarnings("ignore")\n', 1),
        ('import warnings\nwarnings.filterwarnings("ignore", category=FutureWarning)\n', 0),
        ('import warnings\nwarnings.filterwarnings("ignore", module="pandas")\n', 0),
        ('import warnings\ndef f():\n    warnings.filterwarnings("ignore")\n', 0),
        ('"""A docstring naming warnings.filterwarnings(\'ignore\')."""\n', 0),
        ('import warnings\nwarnings.filterwarnings("error")\n', 0),
    ],
)
def test_the_detector_reads_the_call_and_not_the_text(source: str, expected: int) -> None:
    assert len(blanket_filter_lines(source)) == expected
