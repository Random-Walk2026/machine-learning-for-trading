# 中文说明
# 每个检出测试夹具的作业都要记录实际读取的是该夹具的哪次提交。
#
# 三个工作流共有十处检出 `ml4t/third-edition-test-data`，
# 当时没有一处指定 `ref:`，因此每个作业都取运行当时该仓库默认分支上的版本。
# 九月的前十三天里，测试夹具变动了 26 次，其中六次发生在同一天。
# 因此，即使代码树没有变化，作业读取的夹具也可能与上一次作业不同，并因此失败，
# 而本仓库中的任何提交都无法解释这次失败。
#
# 当时没有任何记录表明读到的是哪个版本。于是，无法分辨一次检查标红究竟是代码所致，
# 还是因为它所依赖的测试夹具变了。为此，人们在不同的排查中反复付出同样的代价：
# 2026-09-04、2026-09-11 和 2026-09-13 的三次排查，都分别花了时间
# 确认失败并非当次工作所致。
#
# 每个作业只需一行记录就能回答这个问题。这一点值得用断言检查，因为如果新增一处
# 检出却漏了这一行，该作业就会回到原先十处检出都面临的处境。
#
# 当时暂缓的版本固定措施随后也已落实：现在每处检出都使用 `ref: ci`。ci 是夹具仓库中的标签，
# 只在有意更新时才移动，不会随默认分支上的每次推送而移动。
# 固定版本和记录版本分别回答了问题的两个方面：前者决定作业要读取哪个夹具版本，
# 后者说明它实际拿到了哪个版本。因此，这里对两者都做断言检查。新增的检出位置如果
# 两者都缺，就与原先的十处检出一样。
"""Every job that checks out the fixture records which commit of it it read.

`ml4t/third-edition-test-data` is checked out at ten sites across three workflows,
none of them with a `ref:`, so every job takes that repository's default branch at the
moment it runs. The fixture moved 26 times in the first thirteen days of September, six
of them on one day, so a job on an unchanged tree can read a different fixture from the
job before it and fail for a reason no commit in this repository explains.

Nothing recorded which one. A red check was then indistinguishable from a red check
caused by a fixture that moved underneath it, and the cost was paid repeatedly and
separately: on 2026-09-04, on 2026-09-11, and again on 2026-09-13, sessions each spent
time establishing that a failure was not theirs.

One line per job answers it, and it is worth asserting rather than trusting, because a
new checkout site added without one puts that job back where all ten were.

The pin that question deferred landed afterwards: every site now takes `ref: ci`, a tag
in the fixture repository advanced deliberately rather than by every push to its default
branch. Recording and pinning answer different halves - the pin decides which fixture a
job reads, the recording says which one it got - so both are asserted here, and a site
that arrives with neither is the state all ten were in.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
WORKFLOWS = REPO_ROOT / ".github/workflows"
FIXTURE_REPO = "ml4t/third-edition-test-data"
RECORDING_STEP = "Record the fixture this job read"
FIXTURE_REF = "ci"


def _workflow_files() -> list[Path]:
    return sorted(WORKFLOWS.glob("*.yml"))


def _steps(document: dict) -> list[tuple[str, list[dict]]]:
    return [
        (name, job.get("steps") or [])
        for name, job in (document.get("jobs") or {}).items()
        if isinstance(job, dict)
    ]


def _checks_out_the_fixture(step: dict) -> bool:
    return (step.get("with") or {}).get("repository") == FIXTURE_REPO


def _fixture_checkouts() -> list[tuple[Path, str, int]]:
    # 中文说明
    # 所有检出测试夹具的位置，以（工作流、作业、步骤索引）表示。
    """Every (workflow, job, step index) that checks the fixture out."""
    found = []
    for path in _workflow_files():
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, steps in _steps(document):
            found.extend(
                (path, job_name, index)
                for index, step in enumerate(steps)
                if _checks_out_the_fixture(step)
            )
    return found


def test_the_fixture_is_checked_out_somewhere() -> None:
    # 中文说明
    # 确认查找函数确实读到了预期的工作流。
    #
    # 如果没有这项检查，一旦夹具仓库改名或检出操作的配置结构发生变化，
    # 结果列表就会变空，下面的所有断言也会在没有检查任何内容的情况下通过。
    """The finder is reading the workflows it thinks it is.

    Without this, a rename of the fixture repository or a change to the checkout
    action's shape empties the list and every assertion below passes over nothing.
    """
    assert len(_fixture_checkouts()) >= 10


@pytest.mark.parametrize(
    ("path", "job_name", "index"),
    _fixture_checkouts(),
    ids=lambda value: value.name if isinstance(value, Path) else str(value),
)
def test_a_fixture_checkout_is_followed_by_the_recording_step(
    path: Path, job_name: str, index: int
) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = dict(_steps(document))[job_name]
    following = steps[index + 1] if index + 1 < len(steps) else {}

    assert following.get("name") == RECORDING_STEP, (
        f"{path.name} job {job_name!r}: the step after the {FIXTURE_REPO} checkout is "
        f"{following.get('name')!r}. Without the recording step this job cannot say which "
        "fixture it read, and a failure it did not cause reads as one it did."
    )


@pytest.mark.parametrize(
    ("path", "job_name", "index"),
    _fixture_checkouts(),
    ids=lambda value: value.name if isinstance(value, Path) else str(value),
)
def test_the_recording_step_runs_under_the_same_condition_as_its_checkout(
    path: Path, job_name: str, index: int
) -> None:
    # 中文说明
    # 如果检出步骤没有执行，记录步骤却执行了，它就会因目录不存在而失败。
    #
    # 十处检出中有六处受 `steps.reach.outputs.have_key` 控制。对于来自派生仓库的拉取请求，
    # 该条件为假，因为此时无法访问部署密钥，
    # `test-data/` 目录也就根本不会创建。
    """A recording step that runs when the checkout did not fails on an absent directory.

    Six of the ten checkouts are guarded by `steps.reach.outputs.have_key`, which is
    false on a fork pull request, where no deploy key is reachable and `test-data/` is
    never created.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = dict(_steps(document))[job_name]

    assert steps[index + 1].get("if") == steps[index].get("if")


@pytest.mark.parametrize(
    ("path", "job_name", "index"),
    _fixture_checkouts(),
    ids=lambda value: value.name if isinstance(value, Path) else str(value),
)
def test_a_fixture_checkout_is_pinned_to_the_ci_tag(path: Path, job_name: str, index: int) -> None:
    # 中文说明
    # 任何检出位置都不得使用夹具仓库的默认分支。
    #
    # 未指定 `ref:` 的检出操作读取运行当时的 `main`，因此向夹具仓库推送一次，
    # 就会同时改变所有未关闭拉取请求的输入。模块文档字符串中的三起事件
    # 都是这样发生的。无论其他位置有多少已经固定了版本，后来新增的位置只要没有固定版本，
    # 就会出现同样的缺陷。
    #
    # 断言检查的是标签是否与指定值完全一致，而不只是 `ref:` 是否存在。如果某一处
    # 固定到不同的引用，它读取的夹具就会与其余九处不同，而任何单个作业都无法
    # 报告这种差异。
    """No site may take the fixture's default branch.

    A checkout with no `ref:` reads `main` at the moment it runs, so one push to the
    fixture repository changes the inputs of every open pull request at once. The three
    incidents in the module docstring are that, and an unpinned site added later is the
    same defect however many pinned ones surround it.

    The assertion is on the exact tag rather than on `ref:` being present, because a site
    pinned to a different ref reads a different fixture from the other nine and produces
    a disagreement no single job can report.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = dict(_steps(document))[job_name]
    ref = (steps[index].get("with") or {}).get("ref")

    assert ref == FIXTURE_REF, (
        f"{path.name} job {job_name!r}: the {FIXTURE_REPO} checkout takes ref {ref!r}, not "
        f"{FIXTURE_REF!r}. An unpinned site reads whatever the fixture's default branch "
        "holds at that moment, which is what pinning removed."
    )
