# 中文说明
# 隔离清单列出的文件和测试必须确实存在。
#
# `test-unit` 运行 `pytest tests/`，并排除 `.github/ci/unit-test-quarantine.txt` 中列出的条目。这正是采用排除法的目的：即使没人把某个文件写进清单，它也会纳入门禁检查，因此门禁范围会随目录内容更新，不会逐渐脱节。
#
# 排除法有一种失效方式，两个方向都不会报错。如果条目指向已经不存在的路径，它就什么也排除不了，而 pytest 遇到没有匹配项的 `--ignore` 也不会报错。于是，文件在清单上看似已隔离，实际上仍在运行；如果文件改过名，清单仍显示它已隔离，而替代文件却在没有相应门禁约束的情况下运行。条目引用已改名的测试函数时也是如此。两种情况都不会引发失败，只是清单不再反映实际情况。此前被取代的那些逐项列举的清单正是这样过时的。
#
# 因此，每个条目都必须能找到对应的文件或测试，否则本测试就会失败。
"""The quarantine list must name things that exist.

`test-unit` runs `pytest tests/` minus `.github/ci/unit-test-quarantine.txt`. That is
the whole point of the subtraction: a file nobody writes down is gated, so the gate
follows the directory instead of drifting from it.

The subtraction has one failure mode and it is silent in both directions. An entry
naming a path that no longer exists excludes nothing, and pytest does not complain
about an `--ignore` that matches nothing, so the file reads as quarantined while it is
actually running - or, if it was renamed, reads as quarantined while its replacement
runs ungated. An entry naming a test function that has been renamed does the same. In
neither case does anything fail; the list just stops describing reality, which is
exactly how the enumerated lists this replaced went stale.

So: every entry resolves, or this fails.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# 以本文件的位置为基准，而非以当前工作目录为基准。工作流步骤从仓库根目录读取清单，本模块的早期版本也是如此，导致从其他目录运行 `pytest tests/test_quarantine_list.py` 时，在收集测试阶段就会报错，无法得到下方断言所描述的失败信息。
REPO_ROOT = Path(__file__).resolve().parent.parent
QUARANTINE = REPO_ROOT / ".github/ci/unit-test-quarantine.txt"


def _raw_lines() -> list[str]:
    return QUARANTINE.read_text().splitlines() if QUARANTINE.is_file() else []


def _entries() -> list[str]:
    # 中文说明
    # 按工作流步骤所用的方式解析清单，行尾注释也按相同规则处理。
    """Parse the list the way the workflow step parses it, trailing comments included."""
    out = []
    for line in _raw_lines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            out.append(entry)
    return out


RAW_LINES = _raw_lines()
ENTRIES = _entries()


def test_the_parser_sees_every_line_that_names_a_path() -> None:
    # 中文说明
    # 检查门禁本身是否有效，同时不限定清单的长度。
    #
    # 设置条目数阈值会把合理的清单缩减误判为解析器故障：当前有 25 个条目属于日后要移除的 torch 部分，若设有阈值，这次清理就会导致测试失败，错误信息还会把原因归咎于解析器。真正需要检查的是解析器有没有漏掉文件中列出条目的行，因此要独立统计指定了 `.py` 路径的行数，再与解析出的条目数比较。
    """Guard the guard, without pinning how long the list is.

    A count threshold would read a legitimate shortening as a parser failure: the
    torch block is 25 of the current entries and is meant to go away, which would
    have turned that cleanup red under a message blaming the parser. What actually
    needs guarding is that the parser does not drop a line the file writes down, so
    compare it against an independent count of the lines that name a `.py` path.
    """
    assert QUARANTINE.is_file(), f"{QUARANTINE} is missing; the workflow step reads it by path"
    assert ENTRIES, f"{QUARANTINE} parsed to nothing; every check below would pass vacuously"
    naming_a_path = [line for line in RAW_LINES if ".py" in line.split("#", 1)[0]]
    assert len(ENTRIES) == len(naming_a_path), (
        f"{len(naming_a_path)} lines in {QUARANTINE} name a .py path but the parser "
        f"produced {len(ENTRIES)} entries; the two have diverged and whatever it "
        "dropped is running ungated"
    )


@pytest.mark.parametrize("entry", ENTRIES, ids=ENTRIES)
def test_every_entry_names_a_file_that_exists(entry: str) -> None:
    path = REPO_ROOT / entry.split("::", 1)[0]
    assert path.is_file(), (
        f"{entry} names {path}, which does not exist. pytest accepts an --ignore or "
        "--deselect that matches nothing, so this entry excludes nothing and the file "
        "it was written for is either gone or running ungated under a new name. Delete "
        "the entry or point it at the current path."
    )


NODEIDS = [e for e in ENTRIES if "::" in e]


@pytest.mark.parametrize("entry", NODEIDS, ids=NODEIDS)
def test_every_deselected_test_is_defined_where_it_says(entry: str) -> None:
    path_part, _, test_name = entry.partition("::")
    path = REPO_ROOT / path_part
    if not path.is_file():
        pytest.skip("covered by test_every_entry_names_a_file_that_exists")
    # 取条目中写明的函数名，去掉参数化后缀：对不带后缀的函数名使用 --deselect 会排除该参数化测试的所有用例，test_model_notebook 就是这样排除的。
    wanted = test_name.split("[", 1)[0]
    defined = {
        node.name
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert wanted in defined, (
        f"{entry} deselects {wanted!r}, which {path} does not define. The test was "
        "renamed or removed, so this deselect matches nothing and whatever replaced it "
        "is running."
    )


def test_no_entry_is_both_ignored_and_deselected() -> None:
    # 中文说明
    # 忽略整个文件会覆盖其中所有针对单个 nodeid 的规则，因此同时列出两者是矛盾的。
    #
    # 同时看到这两条规则，会以为实际生效的是范围较小的 nodeid 规则。实际上，忽略整个文件的规则优先，文件中其余测试也被排除，超出了作者用 nodeid 写明的范围。
    """A file-level ignore swallows any nodeid under it, so both is a contradiction.

    Reading the pair, the nodeid looks like the narrower rule that is in force. It is
    not: the ignore wins and the rest of the file is excluded too, which is more than
    the author wrote down.
    """
    ignored = {e for e in ENTRIES if "::" not in e}
    overlapping = sorted(e for e in NODEIDS if e.split("::", 1)[0] in ignored)
    assert not overlapping, (
        "these entries deselect a single test in a file that is also ignored whole: "
        f"{overlapping}. The ignore wins. Drop one of the two so the list says what "
        "is actually excluded."
    )


def _section(marker: str) -> list[str]:
    # 中文说明
    # 返回标题中含有 *marker* 的小节下的条目。
    #
    # 隔离文件中的各节以横贯整行的 `# ---` 分隔线隔开，从一个标题到下一个标题之前的所有条目都归前一个标题。
    """The entries under the heading containing *marker*.

    Sections in the quarantine file are separated by full-width `# ---` rules, so a
    heading owns every entry until the next one.
    """
    # 只有以整行 `# ---` 分隔线开头的连续注释才是小节标题。较短的注释块是节内各条目的说明，不能用来结束该节。一个标题之后的所有内容都属于该标题，直到出现下一个标题。
    block: list[str] = []
    heading: list[str] | None = None
    mine = False
    for line in RAW_LINES:
        if line.startswith("# ---"):
            # 标题的上下各有一条分隔线。遇到第二条分隔线时，不能清除已从两线之间收集到的文字。
            if heading is None:
                heading = []
            continue
        if line.startswith("#"):
            if heading is not None:
                heading.append(line)
            continue
        entry = line.split("#", 1)[0].strip()
        if not entry:
            continue
        if heading is not None:
            mine = any(marker in h for h in heading)
            heading = None
        if mine:
            block.append(entry)
    return block


def test_the_image_job_runs_exactly_what_is_quarantined_for_it() -> None:
    # 中文说明
    # 两份清单是在两个文件中记录的同一个决定，因此必须一致。
    #
    # 在这里排除某个文件，就意味着改由 `test-unit-image` 运行它。只有该作业也列出同一文件，这一安排才能落实，而从一边删掉文件，另一边无法察觉：若从作业中删掉它，就不会有任何作业运行它，也不会有提示；若从这里删掉它，test-unit 就会因缺少 torch 而失败。这正是本文件要检测的那种排除范围超出预期的问题。
    """The two lists are one decision written in two files, so they have to agree.

    Excluding a file here moves it to `test-unit-image`. Nothing makes that true
    except the job naming the same file, and a file dropped from one side is
    invisible from the other: removed from the job it silently runs nowhere, and
    removed from here it goes red in test-unit for want of torch. That is the same
    exclude-more-than-you-meant failure this whole file exists to catch.
    """
    _assert_section_matches_job(
        "modelling environment", "  test-unit-image:", "\n  test-chapters:", exclusive=True
    )


def test_the_data_job_runs_exactly_what_is_quarantined_for_it() -> None:
    # 中文说明
    # 对需要检出 test-data 的小节，检查同一个决定是否在两处一致落实。
    #
    # 这个小节比镜像作业对应的小节更需要这项检查。从 2026-08-24 至 2026-09-03，本节从 `test-unit` 中排除了三个文件，却没有指明由哪个作业运行它们。拥有所需数据集的 `test-unit-data` 也没有列出它们，因此没有任何作业运行这三个文件。采用排除法原本就是为了消除这种逐项列举造成的遗漏，但负责接手被排除文件的作业仍靠手工列举，于是同一缺陷又在下一层出现了。
    """The same decision, for the section that needs the test-data checkout.

    It needed the check more than the image section did. From 2026-08-24 to
    2026-09-03 this section excluded three files from `test-unit` and named no job
    that ran them, and `test-unit-data` - which has the dataset they want - did not
    list them, so they ran nowhere. That is the enumeration defect this whole
    subtraction replaced, reappearing one level down because the job on the other
    side of the exclusion still enumerates by hand.
    """
    _assert_section_matches_job(
        "Needs a dataset", "  test-unit-data:", "\n  test-unit-image:", exclusive=False
    )


def _assert_section_matches_job(
    marker: str, job_header: str, next_header: str, *, exclusive: bool
) -> None:
    # 中文说明
    # 隔离清单中某一节排除的每项测试，都必须由接手运行它的作业明确列出。
    #
    # 只有两份清单一致，才能保证“在这里排除，在那里运行”。若从作业中删掉某个文件，从这里无法察觉：它不会在任何作业中运行，也不会有提示。这正是本文件要检测的那种排除范围超出预期的问题。
    #
    # ``exclusive`` 控制反向检查，两个小节对此要求不同。依赖建模环境的文件在导入时就会抛出异常，`test-unit` 根本无法收集其中的测试。因此，如果镜像作业运行某个文件，而本清单没有排除它，`test-unit` 就会失败，两边列出的文件必须完全相同。依赖数据的文件则可以正常收集测试，然后*跳过*，所以 `test-unit-data` 完全可以运行仍在常规扫描范围内的文件；该作业一直运行的两个文件正属于这种情况。如果这里也要求两份清单完全相同，就必须隔离这两个文件，从而失去常规扫描仍能对它们执行的测试收集检查。
    #
    # 检查时有意不计入作业中的 `--deselect`。隔离文件说明的是 `test-unit` 不运行哪些测试。如果另一个作业在它*确实运行*的文件中取消选择了某项测试，这是该作业自己的安排，工作流中相应配置旁已说明理由。
    """Every test a quarantine section excludes is named by the job that takes it.

    Nothing makes "excluded here, run there" true except the two lists agreeing, and a
    file dropped from the job is invisible from here: it silently runs nowhere. That is
    the same exclude-more-than-you-meant failure this file exists to catch.

    ``exclusive`` is the other direction, and the two sections differ on it. A
    modelling-environment file cannot be collected in `test-unit` at all - it raises on
    the import - so a file the image job runs and this list does not exclude is a red
    `test-unit`, and the equality holds both ways. A data-dependent file collects fine
    and *skips*, so `test-unit-data` legitimately runs files that stay in the sweep; the
    two the job has always run are exactly that. Requiring equality there would demand
    they be quarantined, which would give up the collection they still provide.

    A `--deselect` in the job is deliberately not counted. The quarantine file says what
    `test-unit` does not run; a test deselected inside a file the other job *does* run
    is that job's own business and is justified in the workflow beside it.
    """
    quarantined = set(_section(marker))
    assert quarantined, f"the {marker!r} section of the quarantine file is empty"

    workflow = (REPO_ROOT / ".github/workflows/test.yml").read_text()
    _, _, after = workflow.partition(job_header)
    job, _, _ = after.partition(next_header)
    assert job, f"no {job_header.strip()} job in .github/workflows/test.yml"
    in_job = {
        token
        for line in job.splitlines()
        for token in [line.strip().rstrip("\\").strip()]
        if token.startswith("tests/") and ".py" in token
    }

    assert not (quarantined - in_job), (
        f"the quarantine's {marker!r} section excludes these from test-unit and the "
        f"{job_header.strip()} job does not run them, so they run in no job at all: "
        f"{sorted(quarantined - in_job)}"
    )
    if exclusive:
        assert not (in_job - quarantined), (
            f"the {job_header.strip()} job runs these and the quarantine's {marker!r} "
            f"section does not exclude them, so test-unit collects them too and goes "
            f"red on the import: {sorted(in_job - quarantined)}"
        )
