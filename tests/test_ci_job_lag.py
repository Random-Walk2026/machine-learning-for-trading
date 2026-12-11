# 中文说明
# 滞后报告必须正确回答运行级视图曾经答错的问题。
#
# 2026-09-12，连续十一个小时，`main` 上的每次 `Tests` 运行都显示为 `cancelled`。
# 最近一次有结论的运行还要追溯到十次合并之前，结论是某个作业 `failure`，
# 而该作业后来已经通过。这里检验了问题的两个方面：新结果必须取代
# 旧结果，而如果某个作业一直没有报告此后任何合并的结果，即使没有任何红色标记，
# 也必须能看出它的滞后。
"""The lag report has to answer the question the run-level view got wrong.

On 2026-09-12 every `Tests` run on `main` read `cancelled` for eleven hours, and the
newest run carrying any conclusion was a `failure` ten merges back on one job that had
already passed since. Both halves of that are encoded here: a superseded verdict must
lose to a newer one, and a job that has not reported on anything merged since must be
visible even though nothing is red.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "ci_job_lag", REPO_ROOT / ".github" / "scripts" / "ci_job_lag.py"
)
assert _spec and _spec.loader
ci_job_lag = importlib.util.module_from_spec(_spec)
# 先注册模块再执行：该模块定义了一个数据类，`dataclasses` 需要从
# `sys.modules` 中找到定义该类的模块，才能读取其注解。
sys.modules["ci_job_lag"] = ci_job_lag
_spec.loader.exec_module(ci_job_lag)

JobRow = ci_job_lag.JobRow
newest_verdicts = ci_job_lag.newest_verdicts

TIP, ONE_BACK, FIVE_BACK = "aaa", "bbb", "fff"
HISTORY = [TIP, ONE_BACK, "ccc", "ddd", "eee", FIVE_BACK]


def _row(sha: str, name: str, conclusion: str | None, status: str = "completed") -> JobRow:
    return JobRow(sha=sha, name=name, status=status, conclusion=conclusion, completed_at=None)


def test_a_newer_pass_supersedes_an_older_failure() -> None:
    # 中文说明
    # 这正是运行列表会误导人的情形：红色标记确实表示一次失败，但反映的是过去的状态。
    """The exact shape that made the run list lie: the red is real and it is not current."""

    verdicts = newest_verdicts(
        [_row(FIVE_BACK, "ch22", "failure"), _row(ONE_BACK, "ch22", "success")], HISTORY
    )

    assert verdicts["ch22"] == (ONE_BACK, "success", 1)


def test_a_newer_failure_supersedes_an_older_pass() -> None:
    # 中文说明
    # 反过来也是如此：应该以较新的结果为准，不能偏向成功的结果。
    """And the other direction, so the rule is recency and not optimism."""

    verdicts = newest_verdicts(
        [_row(FIVE_BACK, "ch22", "success"), _row(ONE_BACK, "ch22", "failure")], HISTORY
    )

    assert verdicts["ch22"] == (ONE_BACK, "failure", 1)


def test_recency_is_position_on_main_not_the_order_rows_arrive() -> None:
    # 中文说明
    # 较早启动的运行可能较晚结束，要看它对应哪次提交。
    """A run started earlier can finish later; the question is which commit it is about."""

    rows = [_row(ONE_BACK, "lint", "success"), _row(FIVE_BACK, "lint", "success")]
    assert newest_verdicts(rows, HISTORY)["lint"][2] == 1
    assert newest_verdicts(list(reversed(rows)), HISTORY)["lint"][2] == 1


def test_a_cancelled_job_carries_no_verdict() -> None:
    # 中文说明
    # 这正是问题所在：一次被取消的运行无法说明它留下的代码树处于什么状态。
    """Which is the whole subject: a cancelled run says nothing about the tree it left."""

    verdicts = newest_verdicts(
        [_row(TIP, "cs-etfs", "cancelled"), _row(FIVE_BACK, "cs-etfs", "success")], HISTORY
    )

    assert verdicts["cs-etfs"] == (FIVE_BACK, "success", 5)


@pytest.mark.parametrize("conclusion", [None, "", "null"])
def test_an_unfinished_job_carries_no_verdict(conclusion: str | None) -> None:
    # 中文说明
    # 仍在分支最新提交上运行的作业，还没有报告该提交的结果。
    """A job still running on the tip has not reported on it yet."""

    verdicts = newest_verdicts(
        [
            _row(TIP, "cs-etfs", conclusion, status="in_progress"),
            _row(FIVE_BACK, "cs-etfs", "success"),
        ],
        HISTORY,
    )

    assert verdicts["cs-etfs"] == (FIVE_BACK, "success", 5)


def test_a_skip_is_a_verdict() -> None:
    # 中文说明
    # 路径过滤器按规则跳过某个作业，也确实意味着该作业已经对这棵代码树给出了结果。
    #
    # 如果把跳过视为没有结果，报告就会显示变更范围之外的每个作业都存在永久缺口，
    # 而对于大多数提交，这样的作业都占多数。
    """A job the path filter correctly did not run HAS reported on that tree.

    Treating a skip as no verdict would report a permanent gap for every job outside the
    diff, which is most of them on most commits.
    """

    verdicts = newest_verdicts([_row(TIP, "test-benchmark", "skipped")], HISTORY)

    assert verdicts["test-benchmark"] == (TIP, "skipped", 0)


def test_an_unexpanded_matrix_name_is_not_a_job() -> None:
    # 中文说明
    # 矩阵在展开前被跳过时，报告中的名称就是 `cs-${{ matrix.case-study }}`。
    #
    # 这个名称不对应任何作业，计入它就会显示一个永远无法弥合的缺口。
    # 该仓库的 API 返回结果中出现过这两种写法。
    """`cs-${{ matrix.case-study }}` is what a matrix skipped before expansion reports as.

    It names no job, so counting it would show a gap that can never close. Both spellings
    appear in the API for this repo.
    """

    rows = [
        _row(TIP, "cs-${{ matrix.case-study }}", "skipped"),
        _row(TIP, "matrix.name", "skipped"),
        _row(TIP, "lint", "success"),
    ]

    assert sorted(newest_verdicts(rows, HISTORY)) == ["lint"]


def test_a_commit_outside_the_history_window_is_dropped() -> None:
    # 中文说明
    # 早于历史窗口的运行无法在窗口中定位，猜测它的位置只会更糟。
    """A run older than the window cannot be placed, and a guessed position is worse."""

    assert newest_verdicts([_row("zzz", "lint", "success")], HISTORY) == {}


def test_a_pull_request_head_says_nothing_about_main() -> None:
    # 中文说明
    # “跳过也算结果”这条规则之所以成立，只因为这里读取的是 `main`。
    #
    # 拉取请求只运行其变更涉及的作业，因此跳过表示“这次变更不需要此作业”，
    # 并不表示“这棵代码树已经过测试”。造成缺口的五次合并中，有四次按规则跳过了
    # 这些作业。如果计入拉取请求的运行结果，这些作业就会被算作已覆盖，
    # 实际存在的缺口就会显示为零滞后。API 过滤器是第一道检查，这里是第二道，
    # 无论查询返回什么结果，这道检查都会生效。
    """The rule that a skip is a verdict holds only because this reads `main`.

    A pull request runs what its diff touches, so its skip means "this diff did not need
    this job" - not "this tree has been tested". Four of the five merges that opened the
    gap skipped these jobs correctly, so counting a PR run would score them as covered and
    the hole would read as zero lag. The API filter is the first guard; this is the second,
    and it holds whatever the query returns.
    """

    pr_head = "pr-head-not-on-main"
    rows = [_row(pr_head, "cs-etfs", "skipped"), _row(FIVE_BACK, "cs-etfs", "success")]

    assert newest_verdicts(rows, HISTORY)["cs-etfs"] == (FIVE_BACK, "success", 5)


def test_the_threshold_decides_the_exit_status(capsys: pytest.CaptureFixture[str]) -> None:
    verdicts = {"lint": (TIP, "success", 0), "cs-etfs": (FIVE_BACK, "success", 5)}

    assert ci_job_lag.report(dict(verdicts), max_lag=5) == 0
    assert ci_job_lag.report(dict(verdicts), max_lag=4) == 1
    assert "cs-etfs at 5" in capsys.readouterr().out


def test_a_window_with_no_verdict_at_all_is_loud() -> None:
    # 中文说明
    # 一句话就能说明这个缺陷：没有任何结果与检查正常是两种不同的状态。
    """Silence and health are not the same reading, which is the defect in one line."""

    assert ci_job_lag.report({}, max_lag=4) == 1


# --- 本脚本判断逻辑所依据的引文 ---------------------------
#
# 跳过规则之所以成立，只因为 `main` 会运行整个矩阵。脚本为说明这一点，
# 引用了 `test.yml` 中的原文。文件修改如此频繁，引文可能悄然失实，
# 这正是整份报告要揭示的那类缺陷，因此需要核验引用的定位依据，不能想当然地相信它们。
# 定位用的是名称和短语，而非行号，因为文件不断变动，
# 行号迟早会失效。

TEST_YML = (REPO_ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
SCRIPT = (REPO_ROOT / ".github" / "scripts" / "ci_job_lag.py").read_text(encoding="utf-8")


def test_the_step_the_skip_rule_cites_still_exists() -> None:
    assert "- name: Build dynamic matrices" in TEST_YML
    assert "Build dynamic matrices" in SCRIPT


@pytest.mark.parametrize("name", ["main_push", "after_docker", 'all="true"'])
def test_the_names_the_skip_rule_cites_still_set_the_matrix(name: str) -> None:
    # 中文说明
    # 按名称引用，这样即使编辑时移动了这些内容，引文也不会悄然失效。
    """Cited by name so an edit that moves them does not silently invalidate the quote."""

    step = TEST_YML.split("- name: Build dynamic matrices", 1)[1].split("\n      - name:", 1)[0]
    assert name in step
    assert name in SCRIPT


def _unwrapped(text: str) -> str:
    # 中文说明
    # 去除注释标记和换行后的注释文本。
    #
    # 两个文件按各自的行宽拆分同一句话，因此引文在两个文件中都不是连续的。
    # 直接比较原始文本会因为格式差异而失败，却会在说法已经改变时通过，
    # 这与检查的目的正好相反。
    """Comment text with its markers and line breaks removed.

    Both files wrap the same sentence at their own widths, so a quotation is contiguous in
    neither. Comparing the raw text would fail on formatting and pass on a changed claim,
    which is backwards.
    """
    return " ".join(text.replace("#", " ").split())


@pytest.mark.parametrize(
    "phrase",
    [
        "The path filter is a PR economy: it skips jobs a PR's diff cannot have broken.",
        "~26 of 28 jobs were skipped and the green badge reported on the one or two that ran",
    ],
)
def test_the_phrases_the_report_quotes_are_still_in_the_workflow(phrase: str) -> None:
    # 中文说明
    # 引文如果已无法在出处找到，比不注明出处更糟。
    """A quotation that no longer appears in its source is worse than no citation."""

    assert phrase in _unwrapped(TEST_YML)
    assert phrase in _unwrapped(SCRIPT)
