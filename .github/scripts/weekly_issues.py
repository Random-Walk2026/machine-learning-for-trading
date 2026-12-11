#!/usr/bin/env python3
# 中文说明
# 为每周检查中失败的每个笔记本或数据源分别创建、重新打开和关闭议题。
#
# 连续数周，仓库里始终只有一个打开的 ``weekly-flake`` 议题，
# 原因有两个，彼此无关。
#
# 议题标题用的是测试类名。两个每周作业解析各自的 JUnit 报告时，都将
# ``new RegExp(`${name}="([^"]*)"`)`` 应用于整个 ``<testcase ...>`` 标签，而
# ``classname="`` 包含子串 ``name="``。去重时，所有失败都被归入
# ``weekly-flake: tests.test_chapter_notebooks``，因此没有一个议题指明
# 究竟是哪个笔记本失败了。
#
# 议题一旦打开，就没有机制将其关闭。两个作业都只会创建议题和发表评论，因此即使偶发故障
# 已经修复，对应的议题也会一直开着，无法自动关闭。
#
# 现在，解析和议题状态转换都由这个配有测试的模块处理，无须在工作流 YAML 中维护两份
# 正则表达式和两份遍历议题的循环。先前的错误标题正是 YAML 中的正则表达式造成的，
# 而工作流文件里的逻辑无法针对单个用例运行。
#
# 以下规则必须始终成立，测试也会验证这些规则：
#
# - 遇到失败时，创建一个议题；如果议题已存在，则在其中发表评论；如果议题已关闭，
#   则重新打开。绝不会为同一个 ID 再创建一个议题。
# - 笔记本*已执行且通过测试*时，关闭对应的议题。
# - 跳过测试不算通过。缺少报告不算通过。无法列出现有议题也不算通过。
#   这三种情况都不会关闭任何议题，后两种情况还会以非零状态码退出，
#   让作业明确报告问题。
# - 同一故障持续存在时，每次运行只评论一次，不会重复创建议题。
#   重新执行同一次工作流运行也不会重复评论，因为如果已有评论包含该次运行的 URL，
#   就不会再发一条。
# - 由这段代码一次性停用旧版以测试类名为标题的议题，无须手动处理。
#   关闭原因使用 `not_planned`，绝不使用 `completed`。修正标题并不代表
#   笔记本已成功执行，混淆这两件事会导致笔记本根本没有运行，
#   却被记录为已通过测试。
"""File, reopen and close one issue per failing weekly notebook or data source.

The repository carried a single permanently open ``weekly-flake`` issue for weeks,
for two reasons that have nothing to do with each other.

The title was the test class. Both weekly jobs parsed their JUnit report with
``new RegExp(`${name}="([^"]*)"`)`` applied to the whole ``<testcase ...>`` tag, and
``classname="`` contains the substring ``name="``. Every failure deduped onto
``weekly-flake: tests.test_chapter_notebooks``, so no issue ever named the notebook
that failed.

Nothing ever closed an issue. Both jobs only created and commented, so a flake that
got fixed left a standing open issue with no path back to closed.

Parsing and the transitions live here, in one module with tests, rather than as two
copies of a regex and two copies of an issue loop inside workflow YAML. The YAML
regex is what produced the wrong titles, and nothing in a workflow file can be run
against a case.

What must stay true, and what the tests pin:

- A failure opens one issue, or comments on the one that exists, or reopens the one
  that was closed. It never opens a second issue for the same id.
- A notebook that *executed and passed* closes its issue.
- A skip is not a pass. A missing report is not a pass. A failure to list the
  existing issues is not a pass. None of them closes anything, and the last two
  exit non-zero so the job surfaces them.
- An unchanged failure comments once per run and does not duplicate the issue. A
  re-run of the same workflow run does not comment twice, because a comment already
  reporting that run's URL is not repeated.
- The issues filed under the old class-name titles are retired once, by this code
  rather than by hand. They are closed as `not_planned`, never as `completed`: a
  title repair is not an executed successful run, and conflating the two would
  record that a notebook passed when nothing ran.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree

ID_STYLES = ("notebook", "drift")
API = "https://api.github.com"

# 有缺陷的解析器把每次失败的测试类名都写进了标题。连续数周，每个前缀下的
# 所有每周检查失败都归入同一个议题（章节作业对应 #1046）。任何笔记本或数据源的 ID
# 都不会与这些类名匹配，因此关闭议题的逻辑无法处理这些旧议题，
# 它们会与标题准确的新议题并存，永远处于打开状态。
LEGACY_IDS = {
    "weekly-flake": "tests.test_chapter_notebooks",
    "external-drift": "tests.test_external_drift",
}


class ReportMissing(RuntimeError):
    # 中文说明
    # pytest 步骤没有生成 JUnit 报告，因此所有笔记本的测试结果都未知。
    """The pytest step wrote no JUnit report, so nothing is known about any notebook."""


def testcase_id(name: str, style: str) -> str:
    # 中文说明
    # 从 pytest 测试用例名称中提取用于识别议题标题的 ID。
    #
    # ``test_chapter_notebook[22_rag/02_x.py]`` -> ``22_rag/02_x.py``
    # ``test_etf_yahoo_reachable``              -> ``etf_yahoo``
    """Reduce a pytest testcase name to the id the issue title is keyed on.

    ``test_chapter_notebook[22_rag/02_x.py]`` -> ``22_rag/02_x.py``
    ``test_etf_yahoo_reachable``              -> ``etf_yahoo``
    """
    if style == "notebook":
        start = name.find("[")
        if start == -1 or not name.endswith("]"):
            return name
        return name[start + 1 : -1]
    if style == "drift":
        return name.removeprefix("test_").removesuffix("_reachable")
    msg = f"unknown id style {style!r}; expected one of {ID_STYLES}"
    raise ValueError(msg)


def classify(xml: str, style: str) -> dict[str, list[str]]:
    # 中文说明
    # 将 JUnit 报告中所有测试用例的 ID 按失败、通过和跳过分类。
    """Split every testcase in a JUnit report into failed, passed and skipped ids."""
    root = ElementTree.fromstring(xml)
    outcomes: dict[str, list[str]] = {"failed": [], "passed": [], "skipped": []}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            continue
        case_id = testcase_id(name, style)
        if case.find("failure") is not None or case.find("error") is not None:
            bucket = "failed"
        elif case.find("skipped") is not None:
            bucket = "skipped"
        else:
            bucket = "passed"
        if case_id not in outcomes[bucket]:
            outcomes[bucket].append(case_id)
    # 某个参数化测试用例失败过一次，即使重跑通过，仍须报告为失败。
    # pytest-rerunfailures 会将失败的尝试和通过的重试写成两个独立的测试用例，
    # 而同一个 ID 不能同时归入两类。
    outcomes["passed"] = [i for i in outcomes["passed"] if i not in outcomes["failed"]]
    outcomes["skipped"] = [
        i
        for i in outcomes["skipped"]
        if i not in outcomes["failed"] and i not in outcomes["passed"]
    ]
    return outcomes


def read_outcomes(junit: Path, style: str) -> dict[str, list[str]]:
    if not junit.exists():
        msg = (
            f"{junit} does not exist. The pytest step wrote no report, so no notebook "
            f"can be said to have passed and nothing is closed."
        )
        raise ReportMissing(msg)
    return classify(junit.read_text(), style)


def owned_issue(issues: list[dict], title: str) -> dict | None:
    # 中文说明
    # 选出给定标题对应的唯一议题。
    #
    # ``GET /issues`` 也会返回拉取请求，因此要将其排除。标题相同时，优先选择
    # 打开的议题；如果两个议题都打开，则选择较新的一个，以免历史遗留的重复议题
    # 导致评论被发到无人阅读的讨论串中。
    """The one issue a title owns.

    Pull requests are dropped: ``GET /issues`` returns them too. An open issue wins
    over a closed one with the same title and the newest of two open ones wins, so a
    historical duplicate cannot make this comment on a thread nobody reads.
    """
    candidates = [i for i in issues if i.get("title") == title and not i.get("pull_request")]
    if not candidates:
        return None
    return max(candidates, key=lambda i: (i.get("state") == "open", i.get("number", 0)))


def already_reported(comments: list[str], run_url: str) -> bool:
    # 中文说明
    # 这个议题中是否已有评论报告了本次运行？
    #
    # 重新执行失败的作业时，运行 ID 保持不变。如果不做这项检查，重跑作业就会在每个
    # 仍然打开的议题下再次发布同一条“再次失败”评论。
    #
    # 匹配时需要检查边界。运行 URL 以运行 ID 结尾，如果只检查子串，
    # `.../runs/1` 就会匹配到关于 `.../runs/10` 的评论，从而把本应发出的通知
    # 误当作重复通知而跳过。漏发通知比重复发送更糟，
    # 因此 URL 后面如果还有字符，该字符就不能是数字。
    """Has this run already been commented on this issue?

    A re-run of a failed job keeps the same run id, so without this a job re-run
    posts the same "failed again" line a second time on every standing issue.

    The match needs a boundary. A run URL ends in the run id, and a plain substring
    test makes `.../runs/1` match a comment about `.../runs/10`, which would suppress
    a real notification rather than a duplicate one. Suppressing wrongly is the worse
    error of the two, so the character after the URL has to be a non-digit.
    """
    if not run_url:
        return False
    for body in comments:
        start = 0
        while (at := body.find(run_url, start)) != -1:
            after = at + len(run_url)
            if after >= len(body) or not body[after].isdigit():
                return True
            start = after
    return False


def reconcile(
    outcomes: dict[str, list[str]],
    issues: list[dict],
    prefix: str,
    run_url: str,
    intro: str = "",
    comments: dict[int, list[str]] | None = None,
) -> list[dict]:
    # 中文说明
    # 以数据形式给出本次运行应执行的写入操作，供测试读取。
    #
    # 返回由 ``{"action", ...}`` 组成的列表，顺序就是必须执行的顺序：先重新打开议题，
    # 再评论说明原因；先发表评论说明即将关闭，再关闭议题。
    # ``comments`` 将议题编号映射到该议题已有的评论正文；条目为空或不存在，
    # 表示没有已知评论，因此不会跳过任何评论。
    """The writes this run should make, as data, so a test can read them.

    Returns a list of ``{"action", ...}`` in the order they must be applied: a reopen
    precedes the comment that explains it, and a closing comment precedes the close.
    ``comments`` maps an issue number to its existing comment bodies; an empty or
    absent entry means none are known and nothing is suppressed.
    """
    actions: list[dict] = []
    comments = comments or {}

    for case_id in outcomes["failed"]:
        title = f"{prefix}: {case_id}"
        existing = owned_issue(issues, title)
        if existing is None:
            actions.append(
                {
                    "action": "create",
                    "title": title,
                    "labels": [prefix],
                    "body": (
                        f"{intro}\n\n`{case_id}`\n\nRun: {run_url}\n\n"
                        f"This issue is opened, commented and closed by the weekly "
                        f"workflow. It closes on the first run in which this executes "
                        f"and passes, so an open one means a standing failure. A skipped "
                        f"run does not close it."
                    ).strip(),
                }
            )
            continue
        seen = already_reported(comments.get(existing["number"], []), run_url)
        if existing["state"] == "closed":
            actions.append({"action": "reopen", "number": existing["number"]})
            if not seen:
                actions.append(
                    {
                        "action": "comment",
                        "number": existing["number"],
                        "body": f"Failed again after closing: {run_url}",
                    }
                )
        elif not seen:
            actions.append(
                {
                    "action": "comment",
                    "number": existing["number"],
                    "body": f"Failed again in the weekly run: {run_url}",
                }
            )

    for case_id in outcomes["passed"]:
        existing = owned_issue(issues, f"{prefix}: {case_id}")
        if existing is None or existing["state"] != "open":
            continue
        actions.append(
            {
                "action": "comment",
                "number": existing["number"],
                "body": f"Passed in the weekly run: {run_url}. Closing; it reopens if it fails again.",
            }
        )
        actions.append({"action": "close", "number": existing["number"]})

    actions += retire_legacy(issues, prefix, run_url, outcomes["failed"])
    return actions


def retire_legacy(issues: list[dict], prefix: str, run_url: str, failed: list[str]) -> list[dict]:
    # 中文说明
    # 一次性关闭此解析器所取代的、以类名为标题的旧议题，保留其讨论串。
    #
    # 关闭原因使用 ``not_planned``。旧议题的标题有误，修正标题与笔记本执行并通过测试
    # 是两件事，只有后者才使用 ``completed``。关闭旧议题而不改标题，
    # 可以让关注该议题的人仍在原处找到历史评论，
    # 同时通过评论指明到哪里查找标题准确的议题。
    """Close the class-name issue this parser replaces, once, preserving its thread.

    Closed as ``not_planned``: the title was wrong, which is not the same event as a
    notebook executing and passing, and ``completed`` is reserved for that. The issue
    is closed rather than retitled so its comment history stays where anyone
    following it will find it, and the comment says where the accurate issues are.
    """
    legacy_id = LEGACY_IDS.get(prefix)
    if legacy_id is None:
        return []
    existing = owned_issue(issues, f"{prefix}: {legacy_id}")
    if existing is None or existing["state"] != "open":
        return []
    if failed:
        where = "The failures it collected are now tracked per id: " + ", ".join(
            f"`{prefix}: {case_id}`" for case_id in failed
        )
    else:
        where = (
            "Nothing failed in this run, so there is no accurate issue to point at yet. "
            "One opens per failing id from here on."
        )
    return [
        {
            "action": "comment",
            "number": existing["number"],
            "body": (
                f"Retiring this issue. Its title is the pytest class rather than the "
                f'notebook, because the workflow read the `name="` inside '
                f'`classname="`, so every weekly failure deduped onto this one thread '
                f"and none of them named what failed.\n\n{where}\n\nClosing as not "
                f"planned rather than completed: the title was wrong, which is not the "
                f"same thing as a notebook running and passing. Nothing here is "
                f"deleted, and the comments above stay as the record.\n\nRun: {run_url}"
            ),
        },
        {"action": "close_not_planned", "number": existing["number"]},
    ]


class Issues(Protocol):
    def list_by_label(self, label: str) -> list[dict]: ...
    def comments(self, number: int) -> list[str]: ...
    def create(self, title: str, body: str, labels: list[str]) -> int: ...
    def comment(self, number: int, body: str) -> None: ...
    def set_state(self, number: int, state: str, reason: str | None = None) -> None: ...


class RestIssues:
    # 中文说明
    # 通过 urllib 调用 GitHub 议题 API，因此作业无需额外依赖。
    """The GitHub issues API over urllib, so the job needs no extra dependency."""

    def __init__(self, repo: str, token: str) -> None:
        self.repo = repo
        self.token = token

    def _call(self, method: str, path: str, payload: dict | None = None) -> object:
        request = urllib.request.Request(  # noqa: S310 - a fixed https API host
            f"{API}{path}",
            method=method,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            return json.loads(response.read() or "null")

    def list_by_label(self, label: str) -> list[dict]:
        # state=all, and listed rather than searched: the search index lags by up to a
        # 分钟，因此作业刚创建的议题可能不会出现在搜索结果中，导致重复创建。
        # 列表也包含已关闭的议题，因为对于时而失败、时而通过的笔记本，应重新打开原来的议题，
        # 在同一个讨论串中跟踪，而无需每周一新建议题。
        out: list[dict] = []
        page = 1
        while True:
            batch = self._call(
                "GET",
                f"/repos/{self.repo}/issues?state=all&labels={label}&per_page=100&page={page}",
            )
            if not batch:
                return out
            out.extend(batch)
            page += 1

    # 评论接口按从旧到新的顺序返回结果，也不接受排序参数，因此
    # 第 1 页是最早的一百条评论。如果一个讨论串有一百多条评论，仅读取这一页就会漏掉最近的
    # 所有运行 URL，重跑作业时就会重复发表评论，而查询评论正是为了防止这种情况。
    # 因此要逐页读取，直到最后一页，同时设置页数上限，避免因讨论串异常庞大，
    # 导致一次去重检查发出数百个请求。
    COMMENT_PAGE_CAP = 20

    def comments(self, number: int) -> list[str]:
        out: list[str] = []
        for page in range(1, self.COMMENT_PAGE_CAP + 1):
            batch = self._call(
                "GET",
                f"/repos/{self.repo}/issues/{number}/comments?per_page=100&page={page}",
            )
            if not batch:
                return out
            out.extend(c.get("body") or "" for c in batch)
            if len(batch) < 100:
                return out
        # 显示文字：::warning::#`{number}` 的评论超过 `{self.COMMENT_PAGE_CAP * 100}` 条；只读取了最早的一部分，因此可能会重复发表评论
        print(
            f"::warning::#{number} has more than {self.COMMENT_PAGE_CAP * 100} comments; "
            f"only the first were read, so a duplicate comment is possible"
        )
        return out

    def create(self, title: str, body: str, labels: list[str]) -> int:
        created = self._call(
            "POST", f"/repos/{self.repo}/issues", {"title": title, "body": body, "labels": labels}
        )
        return created["number"]

    def comment(self, number: int, body: str) -> None:
        self._call("POST", f"/repos/{self.repo}/issues/{number}/comments", {"body": body})

    def set_state(self, number: int, state: str, reason: str | None = None) -> None:
        payload: dict = {"state": state}
        if reason:
            payload["state_reason"] = reason
        self._call("PATCH", f"/repos/{self.repo}/issues/{number}", payload)


def apply(actions: list[dict], client: Issues) -> list[str]:
    # 中文说明
    # 执行计划中的写入操作，并为每项操作返回一行日志。
    """Perform the planned writes and return one log line each."""
    log = []
    for action in actions:
        kind = action["action"]
        if kind == "create":
            number = client.create(action["title"], action["body"], action["labels"])
            log.append(f"opened #{number} {action['title']}")
        elif kind == "comment":
            client.comment(action["number"], action["body"])
            log.append(f"commented #{action['number']}")
        elif kind == "reopen":
            client.set_state(action["number"], "open")
            log.append(f"reopened #{action['number']}")
        elif kind == "close":
            client.set_state(action["number"], "closed", "completed")
            log.append(f"closed #{action['number']} as completed")
        elif kind == "close_not_planned":
            client.set_state(action["number"], "closed", "not_planned")
            log.append(f"closed #{action['number']} as not planned")
        else:
            msg = f"unknown action {kind!r}"
            raise ValueError(msg)
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--id-style", choices=ID_STYLES, required=True)
    parser.add_argument("--prefix", required=True, help="issue title prefix and label")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--run-url", default="")
    parser.add_argument("--intro", default="")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the planned writes and make none"
    )
    args = parser.parse_args(argv)

    try:
        outcomes = read_outcomes(args.junit, args.id_style)
    except ReportMissing as exc:
        # 这种情况不算通过。以非零状态码退出，让作业报告缺失报告的问题，
        # 以免在根本没有生成报告时误报本周检查全部通过。
        print(f"::error::{exc}")
        return 2
    print(json.dumps(outcomes, indent=2))

    if args.dry_run:
        for action in reconcile(outcomes, [], args.prefix, args.run_url, args.intro):
            print(f"would {action['action']}: {action.get('title') or action.get('number')}")
        return 0

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token or not args.repo:
        # 显示文字：::error::操作议题需要同时提供 GITHUB_TOKEN 和 --repo
        print("::error::GITHUB_TOKEN and --repo are required to touch issues")
        return 2

    client = RestIssues(args.repo, token)
    try:
        issues = client.list_by_label(args.prefix)
    except (OSError, ValueError) as exc:
        # 这里捕获 OSError，而不只捕获 URLError，因为遇到套接字超时或 DNS 故障时，
        # urlopen 会直接抛出 OSError；如果响应正文并非 API 承诺返回的 JSON，
        # 则由 ValueError 涵盖。无论哪种情况，议题状态都无法确定。
        # 如果按“不存在议题”处理，就会为每个尚未关闭的议题再创建一个重复议题，
        # 因此不执行任何写入。
        # 显示文字：::error::无法列出带有 ``{args.prefix}`` 标签的议题，因此未作任何更改：`{exc}`
        print(f"::error::could not list `{args.prefix}` issues, so nothing was changed: {exc}")
        return 2

    # 只获取本次运行可能写入的议题的评论，包括标题与失败用例 ID 匹配的议题，
    # 以及旧议题的讨论串。因此，在平安无事的一周，
    # 无需发出额外请求。
    wanted = {f"{args.prefix}: {case_id}" for case_id in outcomes["failed"]}
    legacy = LEGACY_IDS.get(args.prefix)
    if legacy:
        wanted.add(f"{args.prefix}: {legacy}")
    comments: dict[int, list[str]] = {}
    for issue in issues:
        if issue.get("title") in wanted and not issue.get("pull_request"):
            try:
                comments[issue["number"]] = client.comments(issue["number"])
            except (OSError, ValueError) as exc:
                # 无法确定是否已报告，并不等于确定尚未报告。不过，此处判断错误的代价只是一条重复评论，
                # 因此让本次运行继续，
                # 不因一条通知而判定运行失败。
                # 显示文字：::warning::无法读取 #`{issue['number']}` 的评论：`{exc}`
                print(f"::warning::could not read comments on #{issue['number']}: {exc}")

    plan = reconcile(outcomes, issues, args.prefix, args.run_url, args.intro, comments)
    for line in apply(plan, client):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
