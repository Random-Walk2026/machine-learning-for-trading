# 中文说明
# 凡是要检出私有测试数据的作业，都应能妥善处理来自 fork 的拉取请求。
#
# 来自 fork 的 `pull_request` 事件不能访问 `secrets.TEST_DATA_DEPLOY_KEY`。因此 `actions/checkout` 会改用默认令牌，而该令牌无权读取 `ml4t/third-edition-test-data`。结果检出步骤和整个作业都失败，尽管这个步骤与贡献者的改动毫无关系。问题 #595 就是实测案例：一位外部贡献者只改了两行打包配置，却有 26 项检查报错，无一与其修改有关。
#
# 修复方式是集中判断一次本次运行能否访问测试数据，再据此决定是否执行依赖数据的步骤。26 个作业共用同一工作流文件。能防止问题复发的是这项测试：除了已经修改的六处，以后只要新增的数据依赖作业漏掉了检查，就会在这里失败。
#
# 访问检查有意设在步骤层级。若使用作业级 `if:`，条件为假时就完全不会创建检查运行；一旦分支要求的检查项没有对应的检查运行，拉取请求就会一直无法合并。问题 #613 正是为了解决这种阻塞。
"""Every job that checks out the private test data survives a fork pull request.

`secrets.TEST_DATA_DEPLOY_KEY` is not exposed to a `pull_request` from a fork, so
`actions/checkout` falls back to the default token, which cannot see
`ml4t/third-edition-test-data`. The checkout fails and the job fails with it, at a
step that has nothing to do with the contribution. Measured on #595, a two-line
packaging fix from an outside contributor: 26 red checks, none of them theirs.

The fix is to decide once whether the run can reach the data and gate the
data-dependent steps on that. 26 jobs share one workflow file, so what keeps this
from coming back is not the six edits but this test: a data-dependent job added
without the gate fails here.

The gate is a step and not the job's `if:` deliberately. A job-level `if:` that
evaluates false creates no check run at all, and a required context with no check
run blocks the pull request forever - which is what #613 was fixed for.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"
TEST_DATA_REPO = "ml4t/third-edition-test-data"
REACH_OUTPUT = "steps.reach.outputs.have_key"


def _workflow_files() -> list[Path]:
    return sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml"))


def _triggers(workflow: dict) -> dict:
    # 中文说明
    # 返回工作流的 `on:` 区块。YAML 1.1 会把未加引号的 ``on`` 读作布尔值 True。
    """The workflow's `on:` block. YAML 1.1 reads a bare ``on`` as the boolean True."""
    triggers = workflow.get("on", workflow.get(True)) or {}
    return triggers if isinstance(triggers, dict) else dict.fromkeys(triggers)


def _jobs_that_check_out_test_data() -> list[tuple[str, str, dict]]:
    # 中文说明
    # 对于每个要检出测试数据的作业，返回（工作流名称、作业名称、作业本身），对应 (workflow name, job name, job)。
    #
    # 只检查拉取请求可以触发的工作流。仅通过手动调度或定时计划触发的工作流始终从本仓库运行，应当能够访问部署密钥。如果密钥缺失，就应报告这项真实故障。
    """(workflow name, job name, job) for every job checking out the test data.

    Only workflows a pull request can trigger. A workflow_dispatch- or
    schedule-only workflow always runs from this repository, so the deploy key is
    always there and a missing one is a real failure to report rather than a state
    to skip past.
    """
    found = []
    for path in _workflow_files():
        workflow = yaml.safe_load(path.read_text()) or {}
        if "pull_request" not in _triggers(workflow):
            continue
        for job_name, job in (workflow.get("jobs") or {}).items():
            steps = job.get("steps") or []
            if any(
                str((step.get("with") or {}).get("repository", "")) == TEST_DATA_REPO
                for step in steps
            ):
                found.append((path.name, job_name, job))
    return found


def test_at_least_one_job_checks_out_the_test_data() -> None:
    # 中文说明
    # 检验保护条件本身。如果改名导致匹配不到任何作业，下方的每项测试都会失去检查对象。
    """Guards the guard: a rename that stops matching would empty every test below."""
    assert _jobs_that_check_out_test_data()


@pytest.mark.parametrize(
    ("workflow", "job_name", "job"),
    _jobs_that_check_out_test_data(),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_the_reach_decision_is_the_first_step(workflow: str, job_name: str, job: dict) -> None:
    # 中文说明
    # 该检查还必须先于容器自身的设置步骤，仅放在数据检出之前并不够。
    """It has to precede the container's own setup, not just the checkout."""
    first = (job.get("steps") or [])[0]
    assert first.get("id") == "reach", (
        f"{workflow}::{job_name} checks out {TEST_DATA_REPO} but its first step is "
        f"{first.get('name') or first.get('uses')!r}, not the reach decision"
    )
    assert "TEST_DATA_DEPLOY_KEY" in str(first.get("run", "")), (
        f"{workflow}::{job_name}'s reach step does not read TEST_DATA_DEPLOY_KEY"
    )


@pytest.mark.parametrize(
    ("workflow", "job_name", "job"),
    _jobs_that_check_out_test_data(),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_every_step_after_the_reach_decision_is_gated_on_it(
    workflow: str, job_name: str, job: dict
) -> None:
    ungated = [
        step.get("name") or step.get("uses")
        for step in (job.get("steps") or [])[1:]
        if REACH_OUTPUT not in str(step.get("if", ""))
    ]
    assert not ungated, (
        f"{workflow}::{job_name} runs these steps without the test data being "
        f"reachable: {ungated}. Gate them on {REACH_OUTPUT}."
    )


@pytest.mark.parametrize(
    ("workflow", "job_name", "job"),
    _jobs_that_check_out_test_data(),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_the_job_says_out_loud_that_it_asserted_nothing(
    workflow: str, job_name: str, job: dict
) -> None:
    # 中文说明
    # 作业若显示通过但实际什么也没有运行，就必须说明这一点，以免合并决定基于错误信息。
    """A green job that ran nothing has to report that, or the merge is misinformed."""
    reach = (job.get("steps") or [])[0]
    assert "::notice::" in str(reach.get("run", "")), (
        f"{workflow}::{job_name} skips its work on a fork pull request without saying so"
    )


@pytest.mark.parametrize(
    ("workflow", "job_name", "job"),
    _jobs_that_check_out_test_data(),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_the_gate_is_not_the_jobs_own_if(workflow: str, job_name: str, job: dict) -> None:
    assert REACH_OUTPUT not in str(job.get("if", "")), (
        f"{workflow}::{job_name} gates the job rather than its steps; a job-level `if:` "
        "that evaluates false creates no check run, which a required context can never "
        "satisfy (#613)"
    )
