# 中文说明
# 各作业在 `main` 上最近一次得出结论时，距分支顶端有多少次合并。
#
# 要判断“`main` 上的测试是否通过”，看工作流单次运行的结论并不可靠。2026-09-12，这种读法连续十一个小时给出了错误判断，因此才有了这个脚本。遇到一连串合并时，`Tests` 只保留针对最新代码树的运行（见 `.github/workflows/test.yml`），被取代的运行以 `cancelled` 结束，没有给出判定。当合并间隔短于最慢作业的耗时时，列表中的每次运行都显示为 `cancelled`，而最近一次*确实*给出结论的运行可能已是许多次合并之前的事。那天晚上，这个结论是十次合并前某个作业的 `failure`，而该作业后来已经通过。只看运行列表顶部的摘要，要么看不到任何结论，要么只看到过时的红色标记，两者都无法反映 `main` 的状态。
#
# 应当看各个作业的结果。只要作业在当前分支顶端的提交上完成，它就已经给出了对该提交的判定，无论所属的工作流运行后来如何结束。如果一个作业最近一次完成时给出的结论对应较早的提交，那么对于此后的提交，它都没有给出判定。这是测试覆盖缺口，并不表示作业失败，而且在所有用颜色显示状态的视图中都看不出来。
#
# 这里特意按合并次数而非小时数计算滞后：周末没有合并，并不会形成覆盖缺口，而一小时内密集合并就会。
#
#     gh auth status && python .github/scripts/ci_job_lag.py --max-lag 4
#
# 退出状态：所有作业的滞后均在阈值以内时为 0，只要有作业超出阈值就为 1，无法读取数据时为 2。
"""How many merges back each job's last completed conclusion on `main` sits.

The run-level conclusion is the wrong instrument for "is `main` green", and this
script exists because reading it that way was wrong for eleven hours on
2026-09-12. `Tests` collapses a burst of merges to the newest tree
(`.github/workflows/test.yml`), so a superseded run ends `cancelled` and carries no
verdict. When merges land faster than the slowest jobs finish, every run in the
list reads `cancelled` and the newest run that *does* carry a conclusion can be
many merges old - on that night it was a `failure` ten merges back, on one job,
already superseded by a pass. A summary that reads the top of the run list sees
either nothing or that stale red, and neither is the state of `main`.

The jobs are the instrument. A job that completed on the current tip has reported
on it whatever its run did afterwards, and a job whose newest completed conclusion
belongs to an older commit has reported on nothing since - which is a coverage
gap, not a failure, and it is invisible in every view that reports colours.

Lag is counted in merges rather than in hours on purpose: a quiet weekend is not a
gap, and an hour of heavy merging is.

    gh auth status && python .github/scripts/ci_job_lag.py --max-lag 4

Exit status: 0 when every job is within the threshold, 1 when one is not, 2 when
the data could not be read.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass

REPO = "stefan-jansen/machine-learning-for-trading"
WORKFLOW = "Tests"
BRANCH = "main"

# 如果矩阵作业在矩阵展开前就被跳过，报告会用尚未展开的表达式标识它，而不是用作业名。该表达式不指代任何具体作业，把它计入统计，就会为一个从来不会运行的作业报出永久性的覆盖缺口。
UNEXPANDED = ("${{", "matrix.")

# `cancelled` 表示没有判定，这正是这里要处理的问题。`skipped` 确实算作一种判定，但这仅仅是因为这里读取的是 `main` 上的结果。
#
# `test.yml` 的 `Build dynamic matrices` 步骤强制在 `main` 上运行整个矩阵：`main_push` 和 `after_docker` 都会设置 `all="true"`，从而绕过路径过滤器。该步骤的注释说明了原因：
# “路径过滤是为了给 PR 节省资源：如果 PR 的改动不可能导致某个作业失败，就跳过该作业。在 `main` 上，这样做毫无收益，还会丢失测试信号……十个笔记本作业在 `main` 上长期失败，却一直没有任何报告指出这一点。”因此，`main` 上很少有作业被跳过，一旦出现就有实际意义。而在拉取请求中，同一个作业被跳过，仅表示过滤器判定此次改动不可能影响该作业。这是为了节省资源，并不能说明代码树的状态。
#
# 两者相差多少？`case_studies/utils/` 下的改动会匹配 `shared` 过滤器，使矩阵展开为 37 个作业，而改动若仅限于某个章节目录，就只运行 1 个作业。如果报告把这两种情况都计为全覆盖，就会把 36 个覆盖缺口报成零。那条注释记录的正是这个问题。
NO_VERDICT = {"cancelled", None, "", "null"}


@dataclass(frozen=True)
class JobRow:
    sha: str
    name: str
    status: str
    conclusion: str | None
    completed_at: str | None


def newest_verdicts(rows: list[JobRow], main_shas: list[str]) -> dict[str, tuple[str, str, int]]:
    # 中文说明
    # 对每个作业，给出其最近一次已完成且未取消的执行结论，以及该结论滞后的合并次数。
    #
    # “最近”按提交在 `main_shas` 中的位置判断，而非按时间戳判断：先开始的运行可能后结束，这里关心的是判定针对哪个提交。
    """Per job, the newest completed non-cancelled conclusion and its lag in merges.

    "Newest" is by position in `main_shas`, not by timestamp: a run started earlier can
    finish later, and the question is which commit the verdict is about.
    """
    depth = {sha: i for i, sha in enumerate(main_shas)}
    best: dict[str, tuple[str, str, int]] = {}
    for row in rows:
        if any(token in row.name for token in UNEXPANDED):
            continue
        if row.status != "completed" or row.conclusion in NO_VERDICT:
            continue
        lag = depth.get(row.sha)
        if lag is None:
            # 该提交不在 `main` 上。这是防止误计拉取请求运行的两道检查中的第二道，也是关键的一道。PR 只运行其改动涉及的作业，因此跳过作业只能说明“这次改动不需要运行该作业”，绝不表示“这棵代码树已经过该作业测试”。就 PR 而言，这两种解读指向同一结果，到了合并时却有了区别，这正是本报告要揭示的覆盖缺口：造成这一缺口的五次合并中，有四次都正确地跳过了那六个作业。
            continue
        if row.name not in best or lag < best[row.name][2]:
            best[row.name] = (row.sha, row.conclusion, lag)
    return best


def _gh_lines(path: str, jq: str) -> list[str]:
    # 中文说明
    # 使用 `gh api --paginate` 配合 jq 投影，按行读取结果。
    #
    # 不按 JSON 读取：`--paginate` 会将每页各自的文档拼接起来，调用方若要还原这些文档，就得以花括号为界切分，而字符串值内部也可能出现相同的花括号边界。在 `gh` 中将所需字段投影为逐行输出，就省去了专门编写解析器的工夫。
    """`gh api --paginate` with a jq projection, read as lines.

    Not as JSON: `--paginate` concatenates one document per page, so a caller that
    reassembles them has to split on a brace boundary that also occurs inside string
    values. Projecting to lines in `gh` avoids inventing that parser.
    """
    out = subprocess.run(
        ["gh", "api", path, "--paginate", "-q", jq],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"gh api {path} failed: {out.stderr.strip()[:400]}")
    return [line for line in out.stdout.splitlines() if line.strip()]


def fetch_rows(runs_to_scan: int) -> tuple[list[JobRow], list[str]]:
    # 中文说明
    # `main` 上 `Tests` 工作流的各次运行及其作业。
    #
    # `branch=main` 是防止误计拉取请求运行的两道检查中的第一道：PR 运行关联的是它自己的源分支，因此 API 过滤器会将其排除。2026-09-12 已验证：过滤后的页面上，100 条记录中有 100 条来自 `main`，而未过滤的页面上大多是功能分支的记录。
    """`main`'s `Tests` runs and their jobs.

    `branch=main` is the first of the two guards against counting a pull request's run:
    a PR run carries its own head branch, and the API filter drops it. Verified
    2026-09-12 - the filtered page is 100 of 100 on `main`, the unfiltered one is mostly
    feature branches.
    """
    runs = [
        line.split("\t")
        for line in _gh_lines(
            f"repos/{REPO}/actions/runs?branch={BRANCH}&per_page=100",
            r'.workflow_runs[] | select(.name=="' + WORKFLOW + r'") | "\(.id)\t\(.head_sha)"',
        )
    ][:runs_to_scan]

    rows: list[JobRow] = []
    for run_id, sha in runs:
        for line in _gh_lines(
            f"repos/{REPO}/actions/runs/{run_id}/jobs?per_page=100",
            r'.jobs[] | "\(.name)\t\(.status)\t\(.conclusion)\t\(.completed_at)"',
        ):
            name, status, conclusion, completed_at = line.split("\t")
            rows.append(
                JobRow(
                    sha=sha,
                    name=name,
                    status=status,
                    conclusion=None if conclusion == "null" else conclusion,
                    completed_at=None if completed_at == "null" else completed_at,
                )
            )
    return rows, [sha for _id, sha in runs]


def main_history(depth: int) -> list[str]:
    # 中文说明
    # `main` 的提交，按从新到旧的顺序排列。
    #
    # 依次尝试这些引用，是因为脚本运行的三种环境对同一段历史使用不同的名称：平时开发用的工作副本有 `origin/main`，用 `actions/checkout` 检出 main 时有本地 `main` 分支，而在分离头指针状态下检出时只有 `HEAD`。不能拿错误的引用充当后备，因此这三个候选引用必须指向同一分支，否则运行就会失败。
    """`main`'s commits, newest first.

    Tried in order because the three contexts this runs in name the same history
    differently: a working checkout has `origin/main`, an `actions/checkout` of main has
    a local `main`, and a detached checkout has only `HEAD`. A wrong ref is not a
    fallback worth taking, so all three are the same branch or the run fails.
    """
    for ref in (f"origin/{BRANCH}", BRANCH, "HEAD"):
        out = subprocess.run(
            ["git", "log", ref, "--format=%H", f"-{depth}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0 and out.stdout.split():
            return out.stdout.split()
    raise RuntimeError(f"no git history for {BRANCH} (tried origin/{BRANCH}, {BRANCH}, HEAD)")


def report(verdicts: dict[str, tuple[str, str, int]], max_lag: int) -> int:
    if not verdicts:
        # 显示文字：在扫描范围内未找到 main 上已完成作业的结论
        print("no completed job conclusions found on main in the scanned window")
        return 1

    # 这个数量反映了报告涵盖多少个作业。`main` 强制运行整个矩阵，因此，如果数量远低于通常的 37 个，这本身就是信号。同一条注释记录的正是这种情形：“28 个作业中约有 26 个被跳过，而绿色徽章反映的只是实际运行的一两个作业的结果。”
    # 显示文字：main 上有 `{len(verdicts)}` 个作业，以下按合并次数列出各作业的结论落后于分支顶端多少
    print(f"{len(verdicts)} jobs on main, lag in merges behind the tip\n")
    width = max(len(name) for name in verdicts)
    over = []
    for name in sorted(verdicts):
        sha, conclusion, lag = verdicts[name]
        flag = "  <-- stale" if lag > max_lag else ""
        # 显示文字：`{name:<{width}}`  `{conclusion:<8}` `{lag:>3}` 次合并前  `{sha[:8]}``{flag}`
        print(f"{name:<{width}}  {conclusion:<8} {lag:>3} merges back  {sha[:8]}{flag}")
        if lag > max_lag:
            over.append((name, lag))

    failing = sorted(
        (name, v[0]) for name, v in verdicts.items() if v[1] not in {"success", "skipped"}
    )
    print()
    if failing:
        # 显示文字：有 `{len(failing)}` 个作业的最新判定未通过：
        print(f"{len(failing)} job(s) whose newest verdict is not a pass:")
        for name, sha in failing:
            print(f"  {name} on {sha[:8]}")
    if over:
        # 显示文字：有 `{len(over)}` 个作业的最新结论落后 main 分支顶端超过 `{max_lag}` 次合并：
        print(f"{len(over)} job(s) more than {max_lag} merges behind main's tip:")
        for name, lag in sorted(over, key=lambda pair: -pair[1]):
            print(f"  {name} at {lag}")
        # 显示文字：此后合并的代码树上都没有运行过这些作业。
        print("Nothing has run these on the trees merged since.")
        return 1
    # 显示文字：每个作业都已给出结论，距 main 分支顶端均不超过 `{max_lag}` 次合并
    print(f"every job has reported within {max_lag} merges of main's tip")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # 阈值 4 来自 2026-09-12 的测量结果：在那个合并密集的晚上，37 个作业中有 31 个的结论落后 1 次合并，耗时最长的六个作业则落后 5 次。因此，4 可以区分“矩阵运行期间有新合并进入”和“这些作业一直赶不上合并进度”这两种情况。
    parser.add_argument("--max-lag", type=int, default=4)
    parser.add_argument("--runs", type=int, default=25, help="how many main Tests runs to scan")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows, run_shas = fetch_rows(args.runs)
        history = main_history(max(len(run_shas) * 2, 40))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    return report(newest_verdicts(rows, history), args.max_lag)


if __name__ == "__main__":
    raise SystemExit(main())
