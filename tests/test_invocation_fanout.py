# 中文说明
# tests/overrides.yaml 中的 `invocations` 必须满足的条件。
#
# 有三个案例研究通过 papermill 参数接收标签，而且都声明了多个标签。在有这套声明语法之前，运行器对每个笔记本只能执行一次。执行链只运行主标签，其余标签从未得到测试，而 `17_costs` 和 `20_strategy_analysis`（在 `us_firm_characteristics` 中为 `14_costs` 和 `17_strategy_analysis`）却断言每个声明的标签都有可参与排名的验证集回测结果。五个标签只测一个，无法检验这一断言。
#
# 这类执行链并非每个阶段都允许自由指定标签。筛选之后的阶段只运行筛选环节传下来的那一套配置，而这套配置只对应一个标签：`sp500_equity_option_analytics/17_costs` 会拒绝与该标签不一致的 `LABEL`，`us_firm_characteristics/14_costs` 则会用传入配置中的标签覆盖注入的标签。对这些阶段也按标签展开调用，就相当于要求一个只有一项任务的笔记本运行五次；在第一个案例中会有四次失败，在第二个案例中会有两次重复。因此，按标签展开调用只覆盖筛选之前的阶段，到筛选环节为止。
#
# 这些检查针对调用声明，而非某一次运行。它们要求展开的调用覆盖案例研究声明的全部标签，同一执行链的各阶段按相同的标签展开，自行确定标签的阶段只运行一次，并且通过 `requires_stage` 关联的两个阶段所展开的调用能够对应。只有第三项检查会打开笔记本。
"""What `invocations` in tests/overrides.yaml has to be true about.

Three case studies take their label as a papermill parameter and declare more than
one, and until this grammar existed the runner could execute a notebook once. The
chain ran the primary label and the rest were never exercised - while `17_costs` and
`20_strategy_analysis` (`14_costs` and `17_strategy_analysis` in
`us_firm_characteristics`) assert that every declared label carries rankable
validation backtests. A claim tested on one label of five is not tested.

Not every stage of such a chain takes the label as a free parameter. The stages after
the selection run the one configuration the selection carried forward, and that
configuration is on one label: `sp500_equity_option_analytics/17_costs` refuses a
`LABEL` that disagrees with it, and `us_firm_characteristics/14_costs` overwrites the
injected one with the carrier's. Fanning those out asks for five runs of a notebook
that has one thing to do - four failures in the first case and two duplicates in the
second. So the fan-out covers the stages before the selection and stops at it.

These checks are about the declaration, not about a run: they hold the fan-out to the
labels the case study declares, hold the stages of one chain to the same fan-out, hold
a stage that resolves its own label to a single run, and hold a `requires_stage` pair
to fan-outs that line up. Only the third opens a notebook.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from tests.pm_helpers import OVERRIDES_PATH, invocations_for

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERRIDES: dict = yaml.safe_load(OVERRIDES_PATH.read_text()) or {}

DECLARED = sorted(
    key for key, entry in OVERRIDES.items() if isinstance(entry, dict) and entry.get("invocations")
)


def _resolves_its_own_label(key: str) -> bool:
    # 中文说明
    # 这个笔记本是自行确定标签，还是直接使用传入的标签运行？
    #
    # 有两种代码写法表明笔记本会自行确定标签。两者都表示注入的值只是请求使用的标签，并非最终标签。一种写法是绑定 `REQUESTED_LABEL`，将参数与自行解析出的标签分开保存，并比较两者；另一种写法是给 `LABEL` 赋值，且该值既不是参数自身的空默认值，也不是每个阶段都有的 `bt_config.primary_label` 回退值。
    #
    # 直接读取笔记本，因为上述约定就体现在它的代码中。将某个阶段移到筛选环节之后，正是本文件应当随之作出反应的变化；如果在这里维护一份清单，就察觉不到这种变化。
    """Does this notebook decide its own label, rather than run the one it is given?

    Two shapes say so, and both are the notebook stating that the injected value is a
    request rather than the answer. It binds `REQUESTED_LABEL`, keeping the parameter
    apart from the label it resolves and comparing them; or it assigns `LABEL` from
    something that is neither the parameter's own empty default nor the
    `bt_config.primary_label` fallback every stage has.

    Read off the notebook because that is where the contract lives. A stage moving
    behind the selection is exactly the change that should force this file's hand, and
    a list here would not notice it.
    """
    source = (REPO_ROOT / f"{key}.py").read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if "REQUESTED_LABEL" in names:
            return True
        if "LABEL" not in names:
            continue
        value = node.value
        if isinstance(value, ast.Constant):
            continue
        if isinstance(value, ast.Attribute) and value.attr == "primary_label":
            continue
        return True
    return False


FANNED_OUT = [key for key in DECLARED if not _resolves_its_own_label(key)]
RESOLVE_THEIR_OWN_LABEL = sorted(
    key
    for key, entry in OVERRIDES.items()
    if isinstance(entry, dict)
    and (REPO_ROOT / f"{key}.py").exists()
    and _resolves_its_own_label(key)
)


def _declared_labels(case_study: str) -> set[str]:
    # 中文说明
    # 从该案例研究自身的 setup.yaml 中读取它要遍历的标签。
    """The labels this case study sweeps, read from its own setup.yaml."""
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    return set(((setup.get("backtest") or {}).get("sweep") or {}).get("top_k_grid") or {})


def _case_study(key: str) -> str:
    return key.split("/")[1]


def test_some_notebook_declares_several_invocations() -> None:
    # 中文说明
    # 没有这项检查，下面的检查即使没有任何检查对象也会通过，而且不会提示这一点。
    """Without this the checks below hold vacuously and would not say so."""
    assert FANNED_OUT, "no entry declares `invocations`; the checks below test nothing"


def test_some_notebook_resolves_its_own_label() -> None:
    # 中文说明
    # 检查自行确定标签的阶段是否只运行一次时，也要确认同样的前提：确实存在这样的阶段。
    """The same premise for the check that a self-resolving stage runs once."""
    assert RESOLVE_THEIR_OWN_LABEL, (
        "no notebook resolves its own label, so `_resolves_its_own_label` recognises "
        "nothing and the check below cannot fail"
    )


@pytest.mark.parametrize("key", RESOLVE_THEIR_OWN_LABEL)
def test_a_stage_that_resolves_its_own_label_runs_once(key: str) -> None:
    # 中文说明
    # 筛选环节传下来的一个结果，就是针对一个标签的一套配置。
    #
    # 如果 `LABEL` 与筛选结果的标签不同，`17_costs` 就会抛出异常，因此五次调用中会有四次失败。`14_costs` 会用传入配置中的标签替换注入的标签，因此三次调用中的后两次都会重复第一次。两者都不会运行第二个标签；如果展开调用仍然无法运行第二个标签，所声称的覆盖范围就超过了实际范围。
    """One selection carried forward is one configuration on one label.

    `17_costs` raises on a `LABEL` that is not the selection's, so five invocations are
    four failures; `14_costs` replaces the injected label with the carrier's, so three
    are two duplicates of the first. Neither reaches a second label, and a fan-out that
    cannot reach one is asserting coverage it does not have.
    """
    runs = invocations_for(OVERRIDES[key], key=key)
    assert len(runs) == 1, (
        f"{key} resolves its own label from the selection carried forward, so it has one "
        f"run to make, but {len(runs)} are declared: {[run.id for run in runs]}"
    )
    assert "LABEL" not in runs[0].parameters, (
        f"{key} is given LABEL={runs[0].parameters['LABEL']!r}, which it will refuse or "
        f"overwrite; the selection names the label here"
    )


@pytest.mark.parametrize("key", FANNED_OUT)
def test_a_fanned_out_notebook_covers_every_label_its_case_study_declares(key: str) -> None:
    # 中文说明
    # 用 setup.yaml 核对展开调用是否达到了覆盖全部标签的目的，而不是让调用声明与自身核对。
    #
    # 如果在 `backtest.sweep.top_k_grid` 中添加标签，却没有在本文件中添加，案例研究就又会只测试部分标签，而汇总程序仍声称覆盖了全部标签。由于其他地方都不比较这两处声明，这一遗漏不会被发现。
    """The point of the fan-out, checked against setup.yaml rather than against itself.

    Adding a label to `backtest.sweep.top_k_grid` and not to this file is how a case
    study goes back to exercising a subset while its aggregators still claim it covers
    everything - silently, because nothing else compares the two.
    """
    ids = {run.id for run in invocations_for(OVERRIDES[key], key=key)}
    assert ids == _declared_labels(_case_study(key))


def test_every_stage_of_one_chain_fans_out_the_same_way() -> None:
    # 中文说明
    # 阶段 15 读取阶段 14 为相应标签登记的结果；只要有一个阶段覆盖的标签较少，执行链就会断开。
    #
    # 此检查适用于将标签作为参数接收的各个阶段。从筛选结果中自行确定标签的阶段，则由上面的检查限定为只运行一次。
    """15 reads what 14 registered for its label; a stage covering fewer breaks the chain.

    Over the stages that take the label as a parameter. The ones that resolve it from the
    selection are held to a single run instead, above.
    """
    by_case_study: dict[str, dict[str, set[str]]] = {}
    for key in FANNED_OUT:
        ids = {run.id for run in invocations_for(OVERRIDES[key], key=key)}
        by_case_study.setdefault(_case_study(key), {})[key] = ids
    for case_study, stages in by_case_study.items():
        assert len(set(map(frozenset, stages.values()))) == 1, (
            f"{case_study}: stages fan out over different labels: "
            + ", ".join(f"{k} -> {sorted(v)}" for k, v in sorted(stages.items()))
        )


def test_a_required_stage_offers_every_invocation_its_dependant_declares() -> None:
    # 中文说明
    # `_STAGES_RUN_HERE` 以阶段为键，此检查确保仅用阶段作为键就已足够。
    #
    # `test_case_studies.py` 只记录某个阶段已运行，不记录运行的是哪一次调用，`requires_stage` 也按同样的方式读取记录。只有当前置阶段展开的调用至少覆盖依赖它的阶段所展开的全部调用时，这种判断才准确；否则，仅仅因为该前置阶段在另一个标签上的运行通过，当前运行就可能被告知所需输入已经存在。
    """`_STAGES_RUN_HERE` is keyed by stage, and this is what makes that sufficient.

    `test_case_studies.py` records that a stage ran without recording which invocation
    did, and `requires_stage` reads it the same way. That is exact only while a
    prerequisite fans out over at least what its dependant does: otherwise a run could
    be told its input is present because some other label's run of that stage passed.
    """
    for key, entry in OVERRIDES.items():
        if not isinstance(entry, dict) or not entry.get("requires_stage"):
            continue
        required = entry["requires_stage"]
        required = [required] if isinstance(required, str) else required
        mine = {run.id for run in invocations_for(entry, key=key)}
        if mine == {None}:
            continue
        for stage in required:
            producer_key = f"{key.rsplit('/', 1)[0]}/{stage}"
            producer = OVERRIDES.get(producer_key) or {}
            theirs = {run.id for run in invocations_for(producer, key=producer_key)}
            assert theirs == {None} or mine <= theirs, (
                f"{key} runs {sorted(mine)} but requires {producer_key}, which runs "
                f"{sorted(theirs)}; the missing runs would be reported present"
            )
