# 中文说明
# 每周作业的检查点缓存必须能经受一次运行失败，也必须能挺过一周没有运行的情况。
#
# 这里的测试针对两个缺陷。两者都会让工作流看起来一切正常，却要重新下载 1.659 GB 的检查点：
#
# `actions/cache` 声明了 ``post-if: success()``，因此只有作业成功才执行保存步骤。每周作业恰好会在那个需要下载检查点的笔记本上失败，而缓存的目的正是免去这次下载。结果，每周冷启动时，预取步骤先填充缓存，随后又将其丢弃。修复方法是配合使用 ``actions/cache/restore`` 和 ``actions/cache/save``，并将保存步骤放在 pytest 之前。本文件检查的是步骤的先后顺序，而不只是这些名称是否出现：如果保存排在 pytest 之后，笔记本一旦失败，就可能跳过保存。
#
# GitHub 会移除“超过 7 天未被访问的缓存条目”。如果工作流只在周一调度，两次访问缓存条目的间隔就是 168 小时加上调度器的延迟。因此，即使连续两次运行都成功，条目也可能在两次运行之间过期。漏跑一周则一定会过期。修复方法是在两个周一之间安排只恢复缓存的作业。本文件检查 cron 调度实际产生的间隔，也检查漏掉一次定时运行后的间隔。
#
# 检查作业路由时，会用 GitHub 实际发出的事件载荷对各作业真正的 `if` 表达式求值，而非匹配表达式文本。求值器会拒绝无法识别的语法，因为如果它悄无声息地把某个表达式当成假，下面的每个断言都会通过。
"""The weekly checkpoint cache has to survive a red run and a quiet week.

Two defects this pins, both of which left a green-looking workflow that re-downloaded
1.659 GB of checkpoints:

`actions/cache` declares ``post-if: success()``, so its save step runs only when the
job succeeded. The weekly job fails on exactly the notebook whose download the cache
exists to remove, so a cold run populated the cache in its prefetch step and then
discarded it, every week. The fix is ``actions/cache/restore`` plus
``actions/cache/save`` placed before pytest, and what this file checks is the ordering
rather than the words: a save after pytest is a save that a failing notebook can skip.

GitHub removes "cache entries that have not been accessed in over 7 days". A workflow
scheduled only on Monday touches its entry every 168 hours plus the scheduler's delay,
so the entry can expire between two consecutive green runs, and one missed week
guarantees it. The fix is a restore-only job on the days between, and what this file
checks is the actual gap the crons produce, including with one scheduled run dropped.

The routing is checked by evaluating each job's real `if` expression against the event
payloads GitHub delivers, not by matching its text. The evaluator refuses syntax it
does not understand, because an expression it silently read as false would make every
assertion below pass.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "weekly-external.yml"
WF = yaml.safe_load(WORKFLOW.read_text())
# `on:` 在 YAML 1.1 中会被解析为布尔值 true，因此这里读取 WF[True]。
TRIGGERS = WF[True]
JOBS = WF["jobs"]
NOTEBOOK_JOBS = ("weekly-chapters", "weekly-drift")
TOUCH_JOB = "hf-cache-touch"
MONDAY_CRON = "0 6 * * 1"


# --------------------------------------------------------------------------- 作业路由


class Unsupported(Exception):
    # 中文说明
    # 表达式使用了此求值器尚未实现的语法。
    """The expression used syntax this evaluator does not implement."""


def evaluate(expr: str, context: dict[str, object]) -> bool:
    # 中文说明
    # 对这些 `if` 条件用到的 GitHub 表达式语言子集求值。
    #
    # 支持 `||`、`&&`、`==`、`!=`、圆括号、单引号字面量，以及用点号查找上下文中的值。遇到其他语法就抛出异常，因此，如果条件被改写为此处不支持的语法，测试套件会失败，不会将条件当成假。
    """Evaluate the subset of GitHub's expression language these `if`s use.

    Supports `||`, `&&`, `==`, `!=`, parentheses, single-quoted literals and dotted
    context lookups. Anything else raises, so a condition rewritten into syntax this
    does not cover fails the suite instead of reading as false.
    """
    expr = " ".join(expr.split())
    value, rest = _or_expr(_tokenize(expr), context)
    if rest:
        raise Unsupported(f"trailing tokens {rest!r} in {expr!r}")
    return value


_TOKEN = re.compile(r"\s*(\|\||&&|==|!=|\(|\)|'[^']*'|[A-Za-z_][\w.]*)")


def _tokenize(expr: str) -> list[str]:
    tokens, pos = [], 0
    while pos < len(expr):
        match = _TOKEN.match(expr, pos)
        if not match:
            raise Unsupported(f"cannot tokenize {expr[pos:]!r}")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


def _or_expr(tokens: list[str], ctx: dict[str, object]) -> tuple[bool, list[str]]:
    value, tokens = _and_expr(tokens, ctx)
    while tokens and tokens[0] == "||":
        right, tokens = _and_expr(tokens[1:], ctx)
        value = value or right
    return value, tokens


def _and_expr(tokens: list[str], ctx: dict[str, object]) -> tuple[bool, list[str]]:
    value, tokens = _comparison(tokens, ctx)
    while tokens and tokens[0] == "&&":
        right, tokens = _comparison(tokens[1:], ctx)
        value = value and right
    return value, tokens


def _comparison(tokens: list[str], ctx: dict[str, object]) -> tuple[bool, list[str]]:
    if not tokens:
        raise Unsupported("expression ended early")
    if tokens[0] == "(":
        value, tokens = _or_expr(tokens[1:], ctx)
        if not tokens or tokens[0] != ")":
            raise Unsupported("unbalanced parenthesis")
        return value, tokens[1:]
    left, tokens = _operand(tokens, ctx)
    if not tokens or tokens[0] not in ("==", "!="):
        raise Unsupported(f"bare operand {left!r}: only == and != are implemented")
    op, (right, tokens) = tokens[0], _operand(tokens[1:], ctx)
    return (left == right) if op == "==" else (left != right), tokens


def _operand(tokens: list[str], ctx: dict[str, object]) -> tuple[object, list[str]]:
    if not tokens:
        raise Unsupported("operand expected")
    token = tokens[0]
    if token.startswith("'"):
        return token.strip("'"), tokens[1:]
    if token in ("(", ")", "||", "&&", "==", "!="):
        raise Unsupported(f"operand expected, got {token!r}")
    # 在 GitHub 的表达式语言中，未设置的上下文值为 null，`null != 'touch'` 在那里和在这里一样都为真。正是这一点使定时事件能通过 `inputs.mode` 跳过章节作业，因此缺省时必须返回 None，不能抛出 KeyError。
    value: object = ctx
    for part in token.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value, tokens[1:]


def _context(event: str, schedule: str | None = None, mode: str | None = None) -> dict:
    return {
        "github": {"event_name": event, "event": {"schedule": schedule}},
        "inputs": {"mode": mode},
    }


def runs(job: str, context: dict[str, object]) -> bool:
    condition = JOBS[job].get("if")
    return True if condition is None else evaluate(str(condition), context)


def test_the_evaluator_refuses_what_it_cannot_read() -> None:
    # 中文说明
    # 否则，即便求值器忽略了某个表达式，下面针对它的所有路由断言也都会通过。
    """Otherwise every routing assertion below would pass on an expression it ignored."""
    ctx = _context("schedule", MONDAY_CRON)
    assert evaluate("github.event.schedule == '0 6 * * 1'", ctx) is True
    assert evaluate("github.event.schedule != '0 6 * * 1'", ctx) is False
    assert evaluate("github.event_name == 'push' || github.event_name == 'schedule'", ctx) is True
    assert evaluate("(github.event_name == 'schedule') && inputs.mode != 'touch'", ctx) is True
    for bad in (
        "success()",
        "!cancelled()",
        "github.ref == 'x' && contains(github.ref, 'y')",
        "github.event_name",
        "startsWith(github.ref, 'refs/')",
    ):
        with pytest.raises(Unsupported):
            evaluate(bad, ctx)


@pytest.mark.parametrize(
    ("event", "schedule", "mode", "chapters", "touch"),
    [
        ("schedule", "0 6 * * 1", None, True, False),
        ("schedule", "0 6 * * 3", None, False, True),
        ("schedule", "0 6 * * 5", None, False, True),
        ("workflow_dispatch", None, "full", True, False),
        ("workflow_dispatch", None, "touch", False, True),
        # 通过 API 触发工作流时，可能会完全省略有默认值的输入参数。
        ("workflow_dispatch", None, None, True, False),
    ],
)
def test_each_event_routes_to_exactly_the_jobs_it_should(
    event: str, schedule: str | None, mode: str | None, chapters: bool, touch: bool
) -> None:
    # 中文说明
    # 周中的 cron 调度不得运行笔记本，周一的调度则不得跳过笔记本。
    #
    # 如果周中的 cron 调度也触发笔记本作业，每周一次、每次 60 分钟的运行就会变为每周三次。如果周一只触发刷新缓存访问时间的作业，就永远不会保存缓存。
    """The midweek crons must not run the notebooks, and Monday must not skip them.

    A midweek cron that reached the notebook jobs would turn a 60-minute weekly run
    into three, and a Monday that reached only the touch job would never save a cache.
    """
    ctx = _context(event, schedule, mode)
    assert runs("weekly-chapters", ctx) is chapters
    assert runs("weekly-drift", ctx) is chapters
    assert runs(TOUCH_JOB, ctx) is touch


def test_every_scheduled_cron_routes_somewhere() -> None:
    # 中文说明
    # 如果没有任何作业响应某条 cron 规则，这次定时运行就会什么都没做却报告成功。
    """A cron no job answers is a scheduled run that does nothing and reports green."""
    for cron in [entry["cron"] for entry in TRIGGERS["schedule"]]:
        ctx = _context("schedule", cron)
        assert any(runs(job, ctx) for job in (*NOTEBOOK_JOBS, TOUCH_JOB)), cron


# --------------------------------------------------------------------------- 缓存保留

WEEK = 7 * 24 * 60
EVICTION_DAYS = 7  # “超过 7 天未被访问”，这是 GitHub 文档规定的策略


def _minutes_into_week(cron: str) -> int:
    minute, hour, dom, month, dow = cron.split()
    if dom != "*" or month != "*" or not dow.isdigit():
        raise Unsupported(f"{cron!r} is not a plain weekly cron; the gap maths assumes one")
    # cron 的星期字段中 0=星期日，这里从星期一 00:00 起计算一周内的时间。
    return ((int(dow) - 1) % 7) * 24 * 60 + int(hour) * 60 + int(minute)


def _max_gap_days(occurrences: list[int]) -> float:
    assert occurrences
    points = sorted(occurrences)
    gaps = [b - a for a, b in zip(points, points[1:])]
    gaps.append(WEEK - points[-1] + points[0])  # 跨越两周交界处的间隔
    return max(gaps) / (24 * 60)


def test_the_schedule_touches_the_cache_inside_the_eviction_window() -> None:
    crons = [entry["cron"] for entry in TRIGGERS["schedule"]]
    occurrences = [_minutes_into_week(c) for c in crons]
    assert _max_gap_days(occurrences) < EVICTION_DAYS, (
        f"{crons} leaves the cache untouched for {_max_gap_days(occurrences)} days"
    )


def test_one_missed_scheduled_run_still_stays_inside_the_window() -> None:
    # 中文说明
    # GitHub 在负载较高时会丢弃定时运行，而漏跑一周正是原先触发故障的情形。
    #
    # 如果只安排在周一运行，漏跑一次就会产生 14 天的间隔。这个断言要求每周必须安排多个缓存访问日，同时为调度器的排队延迟留出余量。
    """GitHub drops scheduled runs under load, and a missed week was the old failure.

    With Monday alone the gap after one miss is 14 days; the assertion is what forces
    more than one touch day, and it leaves room for the scheduler's queueing delay.
    """
    crons = [entry["cron"] for entry in TRIGGERS["schedule"]]
    occurrences = [_minutes_into_week(c) for c in crons]
    worst = max(
        _max_gap_days(occurrences[:i] + occurrences[i + 1 :]) for i in range(len(occurrences))
    )
    assert worst < EVICTION_DAYS, f"dropping one run of {crons} leaves a {worst}-day gap"


# ------------------------------------------------------------------- 缓存保存与条目标识


def _steps(job: str) -> list[dict]:
    return JOBS[job]["steps"]


def _index(job: str, predicate) -> int:
    for i, step in enumerate(_steps(job)):
        if predicate(step):
            return i
    raise AssertionError(f"{job} has no step matching {predicate}")


def _uses(prefix: str):
    return lambda step: str(step.get("uses", "")).startswith(prefix)


def test_nothing_uses_the_bare_cache_action() -> None:
    # 中文说明
    # `actions/cache@` 在声明了 `post-if: success()` 的后置步骤中保存缓存。
    #
    # 采用这种方式时，如果每周运行的笔记本失败，预取阶段填充的缓存随后就会被丢弃。这正是本分支要修复的情形。
    """`actions/cache@` saves in a post step declared `post-if: success()`.

    Under it, a weekly run whose notebooks fail - the state this branch exists to fix -
    populates the cache in its prefetch and then drops it on the floor.
    """
    text = WORKFLOW.read_text()
    assert "actions/cache@" not in text
    assert "actions/cache/restore@" in text
    assert "actions/cache/save@" in text


def test_the_cache_is_saved_before_the_notebooks_can_fail() -> None:
    job = "weekly-chapters"
    prefetch = _index(job, lambda s: "hf_prefetch.py fetch" in str(s.get("run", "")))
    save = _index(job, _uses("actions/cache/save"))
    pytest_step = _index(job, lambda s: s.get("id") == "pytest_chapters")
    assert prefetch < save < pytest_step, (
        "the save has to sit between the prefetch that populates the cache and the "
        "pytest step that can fail, or a red run loses the download again"
    )


def test_the_save_does_not_depend_on_the_notebook_outcome() -> None:
    # 中文说明
    # 保存的唯一条件是缓存未命中。命中时没有新内容需要存储。
    """Its only condition is the cache miss; a hit has nothing new to store."""
    save = _steps("weekly-chapters")[_index("weekly-chapters", _uses("actions/cache/save"))]
    condition = str(save.get("if", ""))
    assert "cache-hit" in condition
    for forbidden in ("pytest", "success()", "failure()", "always()"):
        assert forbidden not in condition, f"the save reads {forbidden} and can be skipped"


CACHE_SITES = (
    ("weekly-chapters", "actions/cache/restore"),
    ("weekly-chapters", "actions/cache/save"),
    (TOUCH_JOB, "actions/cache/restore"),
)


def test_restore_and_save_and_the_touch_job_name_one_entry() -> None:
    # 中文说明
    # 三处都要使用同一个键和同一条路径。访问其他条目并不能刷新目标条目的访问时间。
    """Three sites, one key and one path: a touch of a different entry touches nothing."""
    sites = []
    for job, prefix in CACHE_SITES:
        step = _steps(job)[_index(job, _uses(prefix))]
        sites.append((step["with"]["key"], step["with"]["path"]))
    assert len(set(sites)) == 1, f"the three cache steps disagree: {sites}"
    key, path = sites[0]
    assert "hf_prefetch.py key" in str(_steps(TOUCH_JOB)), "the touch job invents its own key"
    assert "${{ steps.hfkey.outputs.key }}" in key
    assert ".hf-cache" in path


def test_the_cache_path_is_a_literal_the_two_jobs_resolve_the_same_way() -> None:
    # 中文说明
    # 定位缓存条目既要用到键，也要用到根据 `path` 输入计算哈希得到的版本标识。
    #
    # 因此，两个作业即使用了相同的键，只要路径不同，定位到的就是不同的条目。`${{ github.workspace }}` 恰好会造成这种差异：它在作业容器内是 /__w/<repo>/<repo>，在宿主机运行器上是 /home/runner/work/<repo>/<repo>。因此，如果在宿主机上运行刷新访问时间的作业，它每周都会错过周一保存的条目，运行结果却看似正常。仅仅检查 YAML 文本是否相同，发现不了这个问题，因此断言检查的是路径中不含任何表达式。
    """An entry is addressed by its key AND by a version hashed from the `path` input.

    So two jobs that agree on the key and differ on the path address different entries.
    `${{ github.workspace }}` is exactly that difference: it is /__w/<repo>/<repo>
    inside a job container and /home/runner/work/<repo>/<repo> on a host runner, so a
    host-based touch job would have missed Monday's entry every week while reporting a
    plausible run. Equal YAML text is not enough to catch it, which is why the
    assertion is on the absence of any expression in the path.
    """
    for job, prefix in CACHE_SITES:
        path = _steps(job)[_index(job, _uses(prefix))]["with"]["path"]
        assert "${{" not in path, (
            f"{job}'s {prefix} path is an expression ({path!r}); two jobs can resolve it "
            "differently and then they are not sharing a cache entry"
        )
        assert not path.startswith("/"), f"{job}'s {prefix} path is absolute: {path!r}"


def test_the_jobs_that_share_the_entry_share_a_container() -> None:
    # 中文说明
    # 决定缓存版本的另一个因素是压缩方式。
    #
    # actions/cache 会根据环境中可用的工具选择 zstd 或 gzip，因此，对同一路径，宿主机运行器和这个镜像可能算出不同的版本哈希。在保存条目时使用的镜像里运行刷新访问时间的作业，就能同时确保路径和压缩工具一致。
    """The other half of the cache version is the compression method.

    actions/cache picks zstd or gzip from what the environment has, so a host runner
    and this image can hash different versions from the same path. Running the touch
    job in the image that saved the entry settles the path and the compressor at once.
    """
    images = {JOBS[job].get("container", {}).get("image") for job, _ in CACHE_SITES}
    assert len(images) == 1 and None not in images, (
        f"the jobs sharing the cache entry run in different environments: {images}"
    )


def test_the_touch_job_reads_the_key_from_the_manifest_like_the_notebook_job() -> None:
    # 中文说明
    # 如果再维护一份缓存键，下次更改锁定版本时，两份键就会不一致。
    """A second copy of the key would drift from the first the next time a pin moves."""
    for job in ("weekly-chapters", TOUCH_JOB):
        step = _steps(job)[_index(job, lambda s: s.get("id") == "hfkey")]
        assert "hf_prefetch.py key" in str(step["run"])


def test_the_touch_job_only_restores() -> None:
    # 中文说明
    # 该作业只负责更新最后访问日期，不负责运行或保存任何内容。
    """It exists to update a last-accessed date, not to run or save anything."""
    steps = _steps(TOUCH_JOB)
    assert not any(_uses("actions/cache/save")(s) for s in steps)
    assert not any("pytest" in str(s.get("run", "")) for s in steps)
    assert not any("hf_prefetch.py fetch" in str(s.get("run", "")) for s in steps)
    restore = steps[_index(TOUCH_JOB, _uses("actions/cache/restore"))]
    # 文档没有说明 lookup-only 会更新最后访问日期。完整恢复会下载缓存归档，这无疑算作一次访问。
    assert restore["with"].get("lookup-only") in (None, False)
    assert restore["with"].get("fail-on-cache-miss") in (None, False)


def test_a_miss_in_the_touch_job_is_reported_and_not_fatal() -> None:
    # 中文说明
    # 更改锁定版本后，缓存未命中是正常情况，周一的作业会重新填充缓存。
    """A miss is the normal state after a pin moves; Monday repopulates it."""
    report = _steps(TOUCH_JOB)[-1]
    run = str(report["run"])
    assert "MISS" in run and "::warning::" in run
    assert "last_accessed_at" in run, (
        "the job has to print the date it claims to move, or its effect stays unverified"
    )
