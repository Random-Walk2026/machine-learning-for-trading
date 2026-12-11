# 中文说明
# 初筛报告必须指出确实存在的问题，没有问题就不提示，也不发布任何内容。
#
# 如果报告要求拆分一个只针对单个缺陷的拉取请求，维护者就会逐渐忽略它。因此，下面每个用例都验证两个方向：遇到检查所针对的情况时要报告问题，遇到合规情况时则不报告。
#
# 最后一组测试检查的是权限，而非措辞。初筛只提供建议：它为维护者保存检查结果，不持有能发表评论、提交评审、添加标签或关闭拉取请求的令牌。早期版本曾通过 `workflow_run` 作业自行发布并编辑评论，因此这些断言要确保这项能力已被移除，而非仅仅闲置。
"""The triage report must name a real problem, stay silent otherwise, and publish nothing.

A report that asks for a split on a one-defect pull request teaches a maintainer to
ignore it, so each case below pins both directions: the finding fires on the shape it
exists for, and does not fire on the compliant shape.

The last group checks the authority rather than the text. Triage is advisory: it saves
findings for a maintainer and holds no token that could post a comment, a review, a
label or a close. An earlier version posted and edited a comment by itself from a
`workflow_run` job, so these assert the capability is gone and not merely unused.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "pr_triage.py"
_spec = importlib.util.spec_from_file_location("pr_triage", SCRIPT)
assert _spec and _spec.loader
pr_triage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr_triage)

COMPLIANT_BODY = "Fixes the 16min buffer. Closes #1145. Written with Claude's help."
COMPLIANT_FILES = [
    "09_model_based_features/13_regime_as_feature.py",
    "09_model_based_features/13_regime_as_feature.ipynb",
    "tests/test_label_horizon_guards.py",
]


def ids(files: list[str], body: str) -> set[str]:
    return {f["id"] for f in pr_triage.find(files, body)}


def test_a_compliant_pull_request_gets_no_findings() -> None:
    assert pr_triage.find(COMPLIANT_FILES, COMPLIANT_BODY) == []
    assert "checks pass" in pr_triage.render(1, [])


def test_two_chapters_in_one_pull_request_asks_for_a_split() -> None:
    bundled = COMPLIANT_FILES + ["08_financial_features/01_price_volume_features.py"]
    assert "one-change-per-pr" in ids(bundled, COMPLIANT_BODY)


def test_a_fix_plus_its_test_is_not_a_bundle() -> None:
    # 中文说明
    # `tests/` 和 `utils/` 是共享目录，因此一项修复及其测试属于同一个改动范围。
    """`tests/` and `utils/` are shared, so a fix and its test are one area."""
    with_shared = COMPLIANT_FILES + ["utils/modeling.py", ".github/workflows/test.yml"]
    assert "one-change-per-pr" not in ids(with_shared, COMPLIANT_BODY)


def test_a_body_that_only_mentions_an_issue_does_not_close_it() -> None:
    assert "no-owning-issue" in ids(COMPLIANT_FILES, "See #1145 for context.")
    assert "no-owning-issue" not in ids(COMPLIANT_FILES, "Closes #1145")
    assert "no-owning-issue" not in ids(COMPLIANT_FILES, "fixed #1145")
    assert "no-owning-issue" not in ids(
        COMPLIANT_FILES,
        "Resolves https://github.com/stefan-jansen/machine-learning-for-trading/issues/1145",
    )


def test_an_ipynb_without_its_py_is_flagged_as_a_hand_edit() -> None:
    hand_edited = ["09_model_based_features/13_regime_as_feature.ipynb", "tests/test_x.py"]
    found = [
        f for f in pr_triage.find(hand_edited, COMPLIANT_BODY) if f["id"] == "ipynb-without-py"
    ]
    assert found and found[0]["level"] == "block"
    assert "13_regime_as_feature.ipynb" in found[0]["text"]
    # 在这个配对用例中，这项检查不应报出问题，否则每次修复笔记本都会触发它。
    assert "ipynb-without-py" not in ids(COMPLIANT_FILES, COMPLIANT_BODY)


def test_a_code_change_with_no_test_is_asked_for_one() -> None:
    no_test = ["09_model_based_features/13_regime_as_feature.py"]
    assert "no-test" in ids(no_test, COMPLIANT_BODY)
    assert "no-test" not in ids(COMPLIANT_FILES, COMPLIANT_BODY)


def test_silence_about_ai_tools_is_a_note_not_a_blocker() -> None:
    quiet = [
        f for f in pr_triage.find(COMPLIANT_FILES, "Closes #1145") if f["id"] == "no-ai-disclosure"
    ]
    assert quiet and quiet[0]["level"] == "note"
    assert "no-ai-disclosure" not in ids(COMPLIANT_FILES, "Closes #1145. No AI was used.")


def test_the_report_states_every_finding_and_drafts_a_reply_for_a_person_to_send() -> None:
    findings = pr_triage.find(["a_chapter/x.py"], "")
    rendered = pr_triage.render(7, findings)
    assert "## Triage: PR #7" in rendered
    assert "Needs a change" in rendered or "Please fix" in rendered
    # 每项检查结果都必须保留在回复草稿中，否则分析结果就会在维护者阅读报告后、发送回复前丢失。
    draft = rendered.split("### Suggested reply", 1)[1]
    for f in findings:
        assert f["text"] in draft
    assert "Paste this if you want to send it" in rendered


def test_the_report_does_not_claim_to_post_itself() -> None:
    # 中文说明
    # 报告是构建产物中的一个文件。任何声称报告还会自行发布的措辞都是错误的。
    """It is a file in a build artifact. Wording that promises otherwise is wrong."""
    rendered = pr_triage.render(7, pr_triage.find(["a_chapter/x.py"], ""))
    assert "<!-- pr-triage -->" not in rendered, "the comment-dedup marker has no job now"
    for stale in ("this comment updates itself", "Push a change and this comment"):
        assert stale not in rendered


# ---------------------------------------------------- 检查权限，而非措辞

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
TRIAGE = WORKFLOWS / "pr-triage.yml"


def _workflow(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def test_triage_runs_with_no_write_permission_at_all() -> None:
    # 中文说明
    # 授予的权限就是上限。提示词和脚本都不能超出这一范围。
    """The grant is the limit. A prompt or a script cannot exceed it."""
    wf = _workflow(TRIAGE)
    assert wf["permissions"] == {"contents": "read"}
    assert "permissions" not in wf["jobs"]["report"], (
        "a job-level grant would override the read-only workflow grant"
    )


def test_no_workflow_publishes_the_triage_findings() -> None:
    # 中文说明
    # `workflow_run` 发布作业已被删除，而非仅仅停用。
    #
    # 停用的发布作业只需改一处就能恢复发布，而且只有删除它的那次提交说明了原因。需要拒绝的是这样一种工作流：它由当前工作流的完成事件触发，并拥有 pull-requests: write 权限。
    """The `workflow_run` publisher is deleted, not disabled.

    A disabled publisher is one edit from posting again, and the commit that removed
    it is the only thing saying why. A workflow triggered by this one's completion,
    with pull-requests: write, is the shape to refuse.
    """
    import yaml

    for path in sorted(WORKFLOWS.glob("*.yml")):
        wf = yaml.safe_load(path.read_text())
        triggers = wf.get(True) or wf.get("on") or {}
        if not isinstance(triggers, dict):
            continue
        downstream = triggers.get("workflow_run") or {}
        assert "PR triage" not in (downstream.get("workflows") or []), (
            f"{path.name} runs off PR triage and can publish its findings"
        )


def test_the_triage_job_calls_no_publishing_api() -> None:
    text = TRIAGE.read_text()
    for forbidden in (
        "createComment",
        "updateComment",
        "createReview",
        "addLabels",
        "github-script",
        "pull-requests: write",
        "issues: write",
        "pull_request_target",
    ):
        assert forbidden not in text.replace("`pull_request_target` is not used", ""), (
            f"pr-triage.yml reaches for {forbidden}"
        )


def test_triage_skips_maintainers_and_runs_on_outside_contributions() -> None:
    # 中文说明
    # 这里对实际使用的 `if` 条件求值。按设计，这份报告用于我们自己的拉取请求时就会得出错误结果。
    #
    # 这里只实现了这项检查所用的那一种表达式形式，遇到其他形式一律抛出异常：如果将无法识别的条件当作假值，下面整张表的检查就会形同虚设。
    """The real `if`, evaluated. The report is wrong by construction on our own PRs.

    Only the one expression shape this gate uses is implemented, and anything else
    raises: a condition read as false would make the whole table below vacuous.
    """
    import json
    import re

    condition = " ".join(str(_workflow(TRIAGE)["jobs"]["report"]["if"]).split())
    match = re.fullmatch(
        r"!contains\(fromJSON\('(\[.*\])'\), github\.event\.pull_request\.author_association\)",
        condition,
    )
    assert match, f"the gate is no longer the shape this test can evaluate: {condition}"
    excluded = json.loads(match.group(1))
    assert set(excluded) == {"OWNER", "MEMBER", "COLLABORATOR"}
    for association in ("CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "NONE"):
        assert association not in excluded, f"{association} would be skipped"
