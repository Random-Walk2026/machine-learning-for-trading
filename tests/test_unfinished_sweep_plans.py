# 中文说明
# 只有扫描所记录的计划已经完成，扫描才算完成。单凭登记库中的结果行无法判定。
#
# 所有成本较低的检查都先在实际登记库上试过，每一种都曾把中断的扫描误判为已完成。检查阶段是否存在时，即使资金分配扫描中断，资金分配阶段仍有记录。检查行数时，只能看到行数较少，却没有可供比较的基准。把不同模型配置的数量与 ``top_n_predictions`` 比较时，由于扫描以配置为外层依次运行，中断后会留下若干已完整跑过的配置。即使网格的大部分结果缺失，每种配置只计一行也足以达到门槛。
#
# 要区分已完成和中断的扫描，依据是扫描在执行任何回测之前就算出的回测标识清单。这些测试要求 ``unfinished_sweep_plans`` 报告两种情况，即计划从未写入，或计划已写入但其成员尚未全部登记。未完成的扫描会留下这两种状态。
"""A sweep is finished when the plan it recorded is complete, and not by any reading of rows.

Every cheaper test was tried on the live registry first and each accepted an interruption as a
finished sweep. Stage presence: an interrupted allocation sweep is still present at the
allocation stage. Row counts: the count is simply lower, with nothing to compare it against.
Distinct model configurations against ``top_n_predictions``: the sweep runs configuration-major,
so an interruption leaves whole configurations, and one row per configuration reaches the cut
while most of the grid is absent.

What separates them is the list of backtest identities the sweep computed before executing any
of them. These tests hold ``unfinished_sweep_plans`` to reporting a plan that was never written
and a plan whose members are not all registered, because those are the two shapes an unfinished
sweep leaves behind.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import (
    OfficialPopulation,
    attest_sweep,
    open_sweep_attempt,
    predictions_identity,
    sweep_plan_name,
    unfinished_sweep_plans,
)
from case_studies.research.workspace import Study
from case_studies.utils.registry import register_backtest_run
from tests.test_research_workspace import _seed_release


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


UNRESTRICTED = predictions_identity(None)


def test_a_plan_that_was_never_written_is_reported(study: Study) -> None:
    # 中文说明
    # 扫描尚未运行，或者扫描在引入计划登记机制之前已经运行。
    #
    # 两者都不会留下总体记录，也都不能将其结果封入不可变集合。有意对它们作相同报告。
    """A sweep that has not run, and a sweep that ran before plans were recorded.

    Both leave no population, and neither is a sweep whose results may be sealed into an
    immutable set. Reporting them the same way is deliberate.
    """
    unfinished = unfinished_sweep_plans(
        study, case_study="etfs", labels=["fwd_ret_5d"], stages=["allocation"]
    )
    assert len(unfinished) == 1
    assert unfinished[0].startswith(
        f"fwd_ret_5d allocation (etfs-allocation-fwd_ret_5d-{UNRESTRICTED}):"
    )


def test_a_plan_whose_members_are_not_registered_is_reported(study: Study) -> None:
    # 中文说明
    # 中断的扫描：计划列出完整网格，登记库却只存有其中一部分。
    """The interrupted sweep: the plan names the whole grid, the registry holds part of it."""
    OfficialPopulation.create(
        study,
        name=f"etfs-allocation-fwd_ret_5d-{UNRESTRICTED}",
        member_kind="backtest",
        members=["aaaa11112222", "bbbb33334444"],
    )
    unfinished = unfinished_sweep_plans(
        study, case_study="etfs", labels=["fwd_ret_5d"], stages=["allocation"]
    )
    assert len(unfinished) == 1
    assert "aaaa11112222" in unfinished[0] and "bbbb33334444" in unfinished[0]


def test_every_named_plan_is_reported_not_only_the_first(study: Study) -> None:
    # 中文说明
    # 调用者正在决定能否冻结，因此需要看到完整的剩余计划列表。
    #
    # 如果遇到第一项就停下来，一次顺序运行就会被拆成多次，有几个未完计划就得跑几次，每次只能多知道一个。
    """The caller is deciding whether to freeze, so it needs the whole remaining list.

    Stopping at the first would turn one sequential run into as many runs as there are
    unfinished plans, each learning about exactly one more.
    """
    unfinished = unfinished_sweep_plans(
        study, case_study="etfs", labels=["fwd_ret_5d", "fwd_ret_21d"]
    )
    assert len(unfinished) == 6


def test_a_registry_without_the_table_reports_absence_not_a_crash(tmp_path: Path) -> None:
    # 中文说明
    # 早于正式总体机制的旧登记库没有可供查询的相应数据表。
    #
    # 这种情况表示缺少计划，并非登记库损坏，调用者在两种情况下都会拒绝冻结。如果让 ``OperationalError`` 冒出，笔记本本身却会执行失败。
    """A registry predating official populations has no table to query.

    That is an absent plan, not a broken registry, and the caller declines to freeze either
    way. Letting ``OperationalError`` escape would fail the notebook instead.
    """

    class _Study:
        root = tmp_path

    (tmp_path / "run_log").mkdir(parents=True)
    sqlite3.connect(tmp_path / "run_log" / "registry.db").close()

    unfinished = unfinished_sweep_plans(
        _Study(), case_study="etfs", labels=["fwd_ret_5d"], stages=["allocation"]
    )
    assert len(unfinished) == 1


def test_a_label_with_no_rows_at_all_is_still_waited_for(study: Study) -> None:
    # 中文说明
    # 过早冻结：哪个标签先跑完，哪个就抢先封存整个候选集合，排除其余标签。
    #
    # 早期版本只等待那些在基准之后已有结果行的标签，因此某个标签尚未开始扫描，会被解读为基准阶段之后主动淘汰了它。两种行为在登记库中留下的状态完全相同。由于同一名称下的集合不可变，首个完成的标签便会永久将其他标签拒之门外。
    #
    # 现在逐一询问每个已声明的标签。此处所有扫描都未运行，所以会报告两个标签各自的两份计划，调用者因此拒绝冻结。
    """The premature freeze: whichever label runs first sealing the field on the rest.

    An earlier version waited only on labels that already had rows past their baseline, so a
    label whose sweep had not started was read as a label deliberately dropped after its
    baseline - the two leave the registry in the same state. The set is immutable under its
    name, so the first label to finish would have locked every other one out permanently.

    Every declared label is asked instead. Nothing here has run, so both plans of both labels
    are reported and the caller declines to freeze.
    """
    unfinished = unfinished_sweep_plans(
        study, case_study="etfs", labels=["fwd_ret_5d", "fwd_ret_21d"]
    )
    assert {line.split(" (")[0] for line in unfinished} == {
        "fwd_ret_5d signal",
        "fwd_ret_5d allocation",
        "fwd_ret_5d risk_overlay",
        "fwd_ret_21d signal",
        "fwd_ret_21d allocation",
        "fwd_ret_21d risk_overlay",
    }


def test_the_plan_name_is_the_one_the_sweeps_publish_under() -> None:
    # 中文说明
    # 冻结操作与四份实时重建候选集合的笔记本必须就这一点达成一致。
    #
    # 在这里集中写出，不在五个调用位置分别重复同一约定，以免其中一处出现偏差。`risk_overlay` 是阶段名称，`risk` 是其总体名称中使用的键。把两者混用正是本检查要避免的错误。
    """The freeze and the four notebooks that rebuild the field live have to agree on it.

    Spelled out once here rather than at each call site, because a convention written in five
    places is a convention that can differ in one of them. `risk_overlay` is the stage and
    `risk` is the key its population name carries, and reading either for the other was the
    shape of the mistake this closes.
    """
    assert (
        sweep_plan_name("etfs", "fwd_ret_5d", "signal", "abc123")
        == "etfs-baseline-fwd_ret_5d-abc123"
    )
    assert (
        sweep_plan_name("etfs", "fwd_ret_5d", "allocation", "abc123")
        == "etfs-allocation-fwd_ret_5d-abc123"
    )
    assert (
        sweep_plan_name("etfs", "fwd_ret_5d", "risk_overlay", "abc123")
        == "etfs-risk-fwd_ret_5d-abc123"
    )


def _complete_plan(study: Study, *, name: str, alpha: float) -> str:
    # 中文说明
    # 构造一份已有记录的计划，其中唯一的回测已登记且完整，并取得该回测的预测哈希。
    #
    # 这里必须真的执行登记：只有先通过 `require_complete` 才会检查过期状态。因此，不能通过该步骤的计划根本触及不到待测试的行为。
    """A recorded plan whose one backtest is registered and complete, and its prediction hash.

    Registering it for real is the point: the staleness check runs only after
    `require_complete` passes, so a plan that cannot pass it never reaches the behaviour under
    test.
    """
    prediction_hash, backtest_hash = _registered_member(study, alpha=alpha)
    plan = OfficialPopulation.create(
        study, name=name, member_kind="backtest", members=[backtest_hash]
    )
    attest_sweep(study, plan, open_sweep_attempt(study, plan))
    return prediction_hash


def _registered_member(study: Study, *, alpha: float, label: str = "fwd_ret_5d") -> tuple[str, str]:
    # 中文说明
    # 一个完整预测，以及依赖它的回测；两者均未被任何计划纳入。
    """One complete prediction and the backtest that rides it, with no plan around them."""
    training = study.results.register_training(
        {
            "identity_version": 2,
            "family": "linear",
            "label": label,
            "label_artifact": "label-a",
            "feature_artifacts": {"financial": "features-a"},
            "feature_names": ["momentum"],
            "cv": {"folds": [{"fold": 0, "val_start": "2024-01-05"}]},
            "model": {"class": "Ridge", "params": {"alpha": alpha}},
            "numerics": {"seed": 42, "precision": "float64"},
            "execution_tier": "canonical",
            "seed": 42,
        }
    )
    frame = pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "timestamp": ["2024-01-05", "2024-01-05"],
            "fold_id": [0, 0],
            "y_true": [0.01, -0.02],
            "y_score": [0.02 * alpha, -0.01 * alpha],
        }
    ).with_columns(pl.col("timestamp").str.to_date())
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    backtest_hash = register_backtest_run(
        "etfs",
        prediction.hash,
        {"strategy": {"top_k": 1}, "stage": "allocation", "alpha": alpha},
        returns=pl.DataFrame({"timestamp": [date(2024, 1, 5)], "daily_return": [0.001 * alpha]}),
        metrics={"sharpe": alpha, "sharpe_se_lo": 0.0},
        case_dir=study.root,
    )
    return prediction.hash, backtest_hash


def _rename_population(study: Study, old: str, new: str) -> None:
    # 中文说明
    # 作为一个整体，重命名已登记计划，以及以它命名的尝试记录和成功证明。
    #
    # 在真实运行中，两种记录都会直接以最终名称写入；夹具却做不到，因为名称包含预测标识，而在成员登记之前，这个预测尚不存在。如果只给计划改名，每一个经过改名的夹具都会报告缺少成功证明，反映的是夹具变通写法而非待测行为。
    """Rename a recorded plan, and the attempt and attestation that name it, as one act.

    A real run writes both under its final name; the fixture cannot, because the name carries
    the identity of a prediction that does not exist until the member is registered. Renaming
    only the plan would leave every renamed fixture reporting an absent attestation, which is a
    property of the shim rather than of the behaviour under test.
    """
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        db.execute("UPDATE official_populations SET name = ? WHERE name = ?", (new, old))
        # 一个命名模式同时适用于两者：尝试记录与成功证明均按计划的网格命名，形式都是 `<plan>-g<generation>-...`，这里只需替换前缀。
        db.execute(
            "UPDATE official_populations SET name = ? || substr(name, ?) WHERE name LIKE ?",
            (new, len(old) + 1, f"{old}-g%"),
        )
        db.commit()


def test_a_downstream_stage_is_not_charged_against_the_whole_pool(study: Study) -> None:
    # 中文说明
    # 资金分配阶段和风险阶段只回测上游选出的配置，无须回测池中的所有预测。
    #
    # 基准阶段回测每个当前生效的预测。后续各阶段回测前一阶段选出的领先配置。以 ``sp500_equity_option_analytics`` 的方向标签为例，六十个配置中只有十个晋级。因此，如果按整个预测池检查后续阶段的覆盖情况，即使处理链完全按声明运行，也会报告有五十个成员未覆盖。这些阶段通过成功证明与当前预测池关联。证明的名称包含上游计划的标识，因此基准阶段重新扫描后，下游阶段就没有适用于新计划的证明了。
    """Allocation and risk price what their upstream advanced, not what the pool holds.

    The baseline prices every prediction in force. The stages after it price the leading
    configurations the stage before them advanced - ten of sixty on
    ``sp500_equity_option_analytics``'s direction labels - so charging them against the pool
    reports fifty uncovered members on a chain that is doing exactly what it declares. What
    ties those stages to the current pool is their attestation, whose name folds in the
    upstream plan identities, so a baseline that re-sweeps leaves them unattested.
    """
    advanced, advanced_backtest = _registered_member(study, alpha=1.0)
    not_advanced, not_advanced_backtest = _registered_member(study, alpha=2.0)
    assert not_advanced != advanced
    # 基准阶段对两个预测都做回测，这是其应覆盖的范围。
    baseline = OfficialPopulation.create(
        study,
        name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({advanced, not_advanced})}",
        member_kind="backtest",
        members=sorted({advanced_backtest, not_advanced_backtest}),
    )
    attest_sweep(study, baseline, open_sweep_attempt(study, baseline))
    allocation = OfficialPopulation.create(
        study,
        name=f"etfs-allocation-fwd_ret_5d-{predictions_identity({advanced, not_advanced})}",
        member_kind="backtest",
        members=[advanced_backtest],
    )
    upstream = (baseline.hash,)
    attest_sweep(study, allocation, open_sweep_attempt(study, allocation, upstream), upstream)

    assert (
        unfinished_sweep_plans(
            study,
            case_study="etfs",
            labels=["fwd_ret_5d"],
            stages=["allocation"],
            prediction_hashes={advanced, not_advanced},
        )
        == []
    )


def test_a_sweep_that_never_priced_a_prediction_in_force_is_reported(study: Study) -> None:
    # 中文说明
    # 重新拟合可能导致过早冻结，而完整性检查发现不了这种情况。
    #
    # 只有计划自身的扫描重新运行时，旧计划才会被取代。因此，重新拟合后，登记的仍是上一代计划。由于其成员仍在登记库中，这份计划也仍然完整。如果据此放行，冻结的候选集合就会包含当前的基准结果，却没有该标签在资金分配阶段的任何一条当前结果。
    #
    # 要识别这个问题，须查看计划的内容，单看名称无法判断。计划成员使用的是扫描当时实际回测的预测，而当前生效的是另一个预测，因此这个网格从未针对当前参与排名的对象运行过。报告会指出缺少的成员。
    """The premature freeze a refit makes possible, and the one completeness cannot see.

    A plan supersedes only when its own sweep re-runs, so the previous generation is still the
    plan on record after a refit - and still complete, because its members are still
    registered. Waving it through seals a field holding current baselines and none of this
    label's current allocation rows.

    What says so is the plan's contents, not its name. Its members ride the prediction the
    sweep actually priced, and the prediction now in force is not that one, so the grid has
    never been run against what is being ranked. The report names the member it misses.
    """
    priced, backtest = _registered_member(study, alpha=1.0)
    refitted, _ = _registered_member(study, alpha=2.0)
    assert refitted != priced
    plan = OfficialPopulation.create(
        study,
        name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({priced})}",
        member_kind="backtest",
        members=[backtest],
    )
    attest_sweep(study, plan, open_sweep_attempt(study, plan))

    unfinished = unfinished_sweep_plans(
        study,
        case_study="etfs",
        labels=["fwd_ret_5d"],
        stages=["signal"],
        prediction_hashes={refitted},
    )

    assert len(unfinished) == 1
    assert refitted in unfinished[0]


def test_a_plan_that_priced_a_member_the_pool_dropped_names_that_member(study: Study) -> None:
    # 中文说明
    # 相反方向也需要处理，其结论与缺少成员的扫描不同。
    #
    # 某预测退出预测池，可能是已退役，也可能是横截面筛选被纠正后将其剔除；这不会让原网格缺少任何成员，却改变了下游提升配置所依据的排名。若十个晋级配置中剔除一个，第十一名现在理应晋级。然而，由于上游计划的标识未变，下游计划仍完整且有成功证明。因此必须重新推导网格；若仅对剩余成员排名，发布的网格将不再符合规则。
    #
    # 按摘要查询原来也会拒绝这种情况，却一律报告“no plan is recorded”（没有登记计划），与扫描从未运行时完全相同。两种情况需要的修复工作不同，现在分别报告，并点出各自发现的成员。
    """The other direction, and it is a different finding from a sweep that is short.

    A prediction leaving the pool - retired, or dropped by a correction to the cross-sectional
    screen - does not leave this grid short of anything. It moves the ranking the stage after
    it advances from: drop one of ten advancing configurations and the eleventh should now
    advance, while the downstream plan is still complete and still attested, because the
    upstream plan's identity never changed. So the grid has to be re-derived, and ranking the
    members that are left would publish one the rule no longer specifies.

    The digest lookup refused this too, and refused it as "no plan is recorded" - the same
    sentence a sweep that never ran gets. The two need different work and are now reported
    apart, each naming the members it found.
    """
    kept, kept_backtest = _registered_member(study, alpha=1.0)
    dropped, dropped_backtest = _registered_member(study, alpha=2.0)
    plan = OfficialPopulation.create(
        study,
        name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({kept, dropped})}",
        member_kind="backtest",
        members=sorted({kept_backtest, dropped_backtest}),
    )
    attest_sweep(study, plan, open_sweep_attempt(study, plan))

    unfinished = unfinished_sweep_plans(
        study,
        case_study="etfs",
        labels=["fwd_ret_5d"],
        stages=["signal"],
        # 筛选剔除了该计划曾经回测的一个成员。
        prediction_hashes={kept},
    )

    assert len(unfinished) == 1
    assert dropped in unfinished[0]
    assert "no longer admits" in unfinished[0]
    assert kept not in unfinished[0]


def test_a_sweep_planned_against_the_predictions_in_force_is_not_reported(study: Study) -> None:
    # 中文说明
    # 相反的情况是，扫描确实基于这些预测运行过，所以能找到其计划。
    """The other side of it: the sweep did run against these predictions, so its plan is found."""
    # 先用临时名称登记计划，然后按计划成员实际采用的预测标识改名。该标识只有在成员登记之后才能确定。如果使用虚构哈希命名，即使计划描述的是另一代也可能通过，而本测试要验证的正是计划与世代的一致性。
    prediction_hash = _complete_plan(study, name="etfs-allocation-fwd_ret_5d-pending", alpha=1.0)
    _rename_population(
        study,
        "etfs-allocation-fwd_ret_5d-pending",
        f"etfs-allocation-fwd_ret_5d-{predictions_identity({prediction_hash})}",
    )

    assert (
        unfinished_sweep_plans(
            study,
            case_study="etfs",
            labels=["fwd_ret_5d"],
            stages=["allocation"],
            prediction_hashes={prediction_hash},
        )
        == []
    )


def test_a_plan_is_charged_for_its_own_label_and_not_for_the_others(study: Study) -> None:
    # 中文说明
    # 笔记本传给下游的预测池涵盖所有声明的标签，单份计划却仅对应一个标签。
    #
    # ``prediction_members_in_force`` 先查询登记库中已发布的内容，再对其筛选。两步都不知道即将运行的扫描对应哪个标签。要求计划覆盖整个池，就等于要求 ``fwd_ret_5d`` 的扫描也处理四个原本无须处理的标签：在 ``sp500_equity_option_analytics`` 上，实际只漏一个成员，却会读成有 579 个成员未覆盖。
    """The pool a notebook hands down spans every declared label; a plan is per label.

    ``prediction_members_in_force`` asks the registry what is published and screens it, and
    neither step knows which label the sweep about to run is for. Charging a plan against the
    whole pool charges the ``fwd_ret_5d`` sweep for four labels it was never asked to run: on
    ``sp500_equity_option_analytics`` that reads as 579 uncovered members where one is.
    """
    mine, my_backtest = _registered_member(study, alpha=1.0, label="fwd_ret_5d")
    other, _ = _registered_member(study, alpha=1.0, label="fwd_ret_21d")
    assert other != mine
    plan = OfficialPopulation.create(
        study,
        name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({mine})}",
        member_kind="backtest",
        members=[my_backtest],
    )
    attest_sweep(study, plan, open_sweep_attempt(study, plan))

    assert (
        unfinished_sweep_plans(
            study,
            case_study="etfs",
            labels=["fwd_ret_5d"],
            stages=["signal"],
            prediction_hashes={mine, other},
        )
        == []
    )


def test_a_refit_that_only_adds_a_prediction_is_still_reported(study: Study) -> None:
    # 中文说明
    # 以计划成员为出发点进行推断时，总会漏掉这个变化方向。
    #
    # 检查成员所用预测是否仍有效，只能发现删除。如果重新拟合*新增*一个预测，现有成员依然全部使用当前预测，而包含新预测的回测要等扫描再次运行才会出现。该检查的两个版本都曾放过这种状态。对整个集合取摘要，增加和删除都会使其变化。
    """The direction every inference over a plan's members missed.

    Asking whether the members ride predictions still in force answers for removals only: a
    prediction the refit *added* leaves every existing member riding a current prediction, and
    the backtests that would ride the new one do not exist until the sweep runs again. Both
    versions of that check passed this state. A digest of the whole set moves on an addition
    exactly as it does on a removal.
    """
    kept = "p-kept"
    _complete_plan(
        study, name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({kept})}", alpha=1.0
    )

    unfinished = unfinished_sweep_plans(
        study,
        case_study="etfs",
        labels=["fwd_ret_5d"],
        stages=["signal"],
        prediction_hashes={kept, "p-added-by-the-refit"},
    )

    assert len(unfinished) == 1


def test_without_populations_in_force_completeness_is_the_whole_check(study: Study) -> None:
    # 中文说明
    # 未声明任何预测总体的案例，就没有可能落后的预测世代。
    #
    # 这类计划按该状态命名，不依赖摘要，因此仍然能够查到。
    """A case study that declares no prediction populations has no generation to be behind.

    Its plans are named for that state rather than for a digest, so they keep being found.
    """
    _complete_plan(study, name=f"etfs-allocation-fwd_ret_5d-{UNRESTRICTED}", alpha=1.0)

    assert (
        unfinished_sweep_plans(
            study, case_study="etfs", labels=["fwd_ret_5d"], stages=["allocation"]
        )
        == []
    )


def test_a_complete_plan_says_nothing_about_the_window_its_members_ran_on(study: Study) -> None:
    # 中文说明
    # 为什么已报告失败的扫描不能把计划交给冻结步骤。
    #
    # `require_complete` 检查每个成员是否登记、种类是否符合声明、就其自有内容而言是否完整。它无法判断该成员是否基于当前生效的预测窗口生成，因为这需要比较两份产物；一个已登记的回测相对于自己的产物始终可能是完整的。
    #
    # 基准扫描就会遇到这种必须排除的状态。如果某成员的已登记产物涵盖另一个窗口，运行器用 `force_rebacktest` 重新执行，不可变性保护拒绝覆盖原产物，运行失败。此时计划*仍然*完整，因为旧行依然是已登记、内部完整的回测。若只记一次失败就继续，含有它的候选集合就会被错误冻结。因此只要有一项失败，笔记本就应抛出异常，不能指望计划自行察觉。本测试说明了这样做的原因。
    #
    # 以下两个成员都完整，但其收益序列覆盖互不相交的窗口。
    """Why a sweep that reported failures may not hand its plan to the freeze.

    `require_complete` asks whether each member is registered, of the declared kind, and whole
    on its own terms. It does not and cannot ask whether the member was produced over the
    prediction window in force - that is a comparison between two artifacts, and a registered
    backtest is complete against its own.

    The state this rules out is the one the baseline sweep hits. A member whose registered
    artifact covers a different window is re-run with `force_rebacktest`, the immutability guard
    refuses to overwrite the artifact, and the run fails. The plan is then *still* complete,
    because the stale row is still a registered, whole backtest. Counting that failure and
    carrying on would freeze a field holding it. So the notebook raises on any failure rather
    than relying on the plan to notice, and this is the test that says why it has to.

    Both members below are complete, and their return series cover disjoint windows.
    """
    name = f"etfs-baseline-fwd_ret_5d-{UNRESTRICTED}"
    _complete_plan(study, name=name, alpha=1.0)
    OfficialPopulation.one(study, name=name).require_complete()

    training = study.results.register_training(
        {
            "identity_version": 2,
            "family": "linear",
            "label": "fwd_ret_5d",
            "label_artifact": "label-b",
            "feature_artifacts": {"financial": "features-b"},
            "feature_names": ["momentum"],
            "cv": {"folds": [{"fold": 0, "val_start": "2020-06-01"}]},
            "model": {"class": "Ridge", "params": {"alpha": 2.0}},
            "numerics": {"seed": 42, "precision": "float64"},
            "execution_tier": "canonical",
            "seed": 42,
        }
    )
    frame = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": ["2020-06-01"],
            "fold_id": [0],
            "y_true": [0.01],
            "y_score": [0.02],
        }
    ).with_columns(pl.col("timestamp").str.to_date())
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    # 与首个成员唯一的交易日相隔一年，体现出产物过期的情况：标识相同，收益序列所覆盖的窗口却与任何当前生效的对象都不相符。
    other_window = register_backtest_run(
        "etfs",
        prediction.hash,
        {"strategy": {"top_k": 1}, "stage": "signal", "alpha": 2.0},
        returns=pl.DataFrame({"timestamp": [date(2020, 6, 1)], "daily_return": [0.002]}),
        metrics={"sharpe": 2.0, "sharpe_se_lo": 0.0},
        case_dir=study.root,
    )
    _rename_population(study, name, f"{name}-retired")
    _second = OfficialPopulation.create(
        study,
        name=name,
        member_kind="backtest",
        members=[other_window],
    )
    attest_sweep(study, _second, open_sweep_attempt(study, _second))

    # 两种情况下都显得完整，计划中没有信息能区分它们。
    assert OfficialPopulation.one(study, name=name).require_complete() == (other_window,)


def test_a_plan_superseded_by_a_wider_grid_does_not_inherit_the_old_grid_s_attestation(
    study: Study,
) -> None:
    # 中文说明
    # 旧扫描跑过，不能说明声明了更多配置的新扫描也已运行。
    #
    # 计划名称包含预测，却不含网格，因此当声明的配置改变，例如增加一个配置器或撤回一套计划表，新扫描仍在同一名称下取代旧扫描。如果只按该名称给尝试编号，退役网格的成功尝试仍会成为最近一次记录，使冻结流程把从未运行的网格误判为已完成。现在尝试依网格命名，新一代起初没有任何尝试。
    """A sweep that declares more configurations has not run because its predecessor did.

    The plan name carries the predictions and not the grid, so a sweep whose declared
    configurations change - an allocator added, a schedule withdrawn - supersedes under the
    same name. Numbering attempts by that name alone let the retired grid's successful attempt
    stand as the latest one on record, and the freeze read a grid that had never executed as
    finished. Attempts are named after the grid, so the second generation starts at none.
    """
    name = "etfs-allocation-fwd_ret_5d-pending"
    prediction_hash = _complete_plan(study, name=name, alpha=1.0)
    first = OfficialPopulation.one(study, name=name)
    widened = register_backtest_run(
        "etfs",
        prediction_hash,
        {"strategy": {"top_k": 1}, "stage": "allocation", "alpha": 3.0},
        returns=pl.DataFrame({"timestamp": [date(2024, 1, 5)], "daily_return": [0.003]}),
        metrics={"sharpe": 3.0, "sharpe_se_lo": 0.0},
        case_dir=study.root,
    )
    OfficialPopulation.create(
        study,
        name=name,
        member_kind="backtest",
        members=[*first.members, widened],
        supersedes=first.hash,
    )
    _rename_population(
        study, name, f"etfs-allocation-fwd_ret_5d-{predictions_identity({prediction_hash})}"
    )

    unfinished = unfinished_sweep_plans(
        study,
        case_study="etfs",
        labels=["fwd_ret_5d"],
        stages=["allocation"],
        prediction_hashes={prediction_hash},
    )

    assert len(unfinished) == 1
    assert "no attestation" in unfinished[0]


def test_a_pool_that_returns_to_an_earlier_generation_finds_its_own_plan(study: Study) -> None:
    # 中文说明
    # A -> B -> A。覆盖当前生效预测池的计划未必是最近发布的那一个。
    #
    # ``OfficialPopulation.create`` 对相同成员集合具有幂等性，因此再次发布 A 的网格时，会返回 A 原有的总体及最初的 ``created_at``。若只取该阶段最近发布的计划，就会得到 B 的计划；它回测了 A 当前预测池不再接纳的预测，真正覆盖预测池的扫描反而被报告为缺失。重跑也无法解决：重跑仍复用 A 的快照及时间戳，于是报告建议的每种重试都消除不了这个问题。
    #
    # 此例中两份计划均有记录，当前预测池属于 A。解决方法是逐一检查已登记计划，不能只检查最新那份。
    """A -> B -> A. The plan that covers the pool in force is not the most recent one.

    ``OfficialPopulation.create`` is idempotent on membership, so re-publishing A's grid
    answers with A's existing population and its original ``created_at``. Taking the most
    recently published plan for the stage therefore hands back B's, whose grid prices a
    prediction A's pool does not admit, and the sweep that does cover the pool is reported
    missing. Re-running it cannot clear that: the re-run reuses A's snapshot and its timestamp
    again, so the report survives every remedy it suggests.

    Both plans stay recorded here and the pool is A's. What closes it is asking each recorded
    plan in turn rather than only the newest.
    """
    first, first_backtest = _registered_member(study, alpha=1.0)
    second, second_backtest = _registered_member(study, alpha=2.0)

    pool_a = {first}
    pool_b = {first, second}
    for pool, members in (
        (pool_a, [first_backtest]),
        (pool_b, sorted({first_backtest, second_backtest})),
    ):
        plan = OfficialPopulation.create(
            study,
            name=f"etfs-baseline-fwd_ret_5d-{predictions_identity(pool)}",
            member_kind="backtest",
            members=members,
        )
        attest_sweep(study, plan, open_sweep_attempt(study, plan))

    # B 是最近发布的计划，它回测了一个已被 A 的预测池剔除的预测。
    assert (
        unfinished_sweep_plans(
            study,
            case_study="etfs",
            labels=["fwd_ret_5d"],
            stages=["signal"],
            prediction_hashes=pool_b,
        )
        == []
    )
    assert (
        unfinished_sweep_plans(
            study,
            case_study="etfs",
            labels=["fwd_ret_5d"],
            stages=["signal"],
            prediction_hashes=pool_a,
        )
        == []
    ), "the pool is back on A, whose plan is recorded, complete and attested"


def test_when_no_recorded_plan_covers_the_pool_the_most_recent_one_is_reported(
    study: Study,
) -> None:
    # 中文说明
    # 检查每份已登记计划，仍然必须报告真正的覆盖缺口。
    #
    # 两份计划都不覆盖生效的预测池。报告应指出最近发布的那份，让调用者知道实际需要重跑哪个网格。
    """Trying every recorded plan must not turn a real gap into silence.

    Two plans, neither covering the pool in force, and the report names the most recently
    published one - so the caller is told about the grid it would actually re-run.
    """
    first, first_backtest = _registered_member(study, alpha=1.0)
    second, second_backtest = _registered_member(study, alpha=2.0)
    third, _third_backtest = _registered_member(study, alpha=3.0)

    for pool, members in (
        ({first}, [first_backtest]),
        ({second}, [second_backtest]),
    ):
        plan = OfficialPopulation.create(
            study,
            name=f"etfs-baseline-fwd_ret_5d-{predictions_identity(pool)}",
            member_kind="backtest",
            members=members,
        )
        attest_sweep(study, plan, open_sweep_attempt(study, plan))

    unfinished = unfinished_sweep_plans(
        study,
        case_study="etfs",
        labels=["fwd_ret_5d"],
        stages=["signal"],
        prediction_hashes={first, second, third},
    )
    assert len(unfinished) == 1
    assert third in unfinished[0], unfinished[0]


def test_an_unfinished_latest_sweep_is_not_answered_by_its_predecessor(study: Study) -> None:
    # 中文说明
    # 这条路径确实可达，也解释了为什么后备查询只能针对一种失败。
    #
    # 计划名称基于整个预测池计算哈希，覆盖检查却按标签执行。因此，一个标签的预测变化，会让所有其他预测未变的标签也获得新的计划名称。这里 `fwd_ret_5d` 保持不变，`fwd_ret_21d` 新增一个预测，于是 `fwd_ret_5d` 的计划改了名。新名称下的扫描先发布网格，再开始执行，正如计划机制所设计的那样；假设随后执行中断，其前代仍恰好覆盖完全相同的预测。
    #
    # 如果遇到不完整计划就退回这个前代，中断的扫描就会被报告为已完成，这恰好是本模块必须防止的问题。
    """The reachable path, and the reason the fallback is narrowed to one failure.

    A plan name hashes the whole prediction pool while coverage is checked per label, so
    changing one label's predictions mints a new plan name for every *other* label whose
    predictions did not move. Here `fwd_ret_5d` is untouched and `fwd_ret_21d` gains a
    prediction, which renames `fwd_ret_5d`'s plan. The sweep under the new name is then
    interrupted - it publishes its grid before executing it, which is what the plan is for -
    and its predecessor covers exactly the same predictions.

    Falling past an incomplete plan to that predecessor reports an interrupted sweep as
    finished, which is the one thing this module exists to prevent.
    """
    kept, kept_backtest = _registered_member(study, alpha=1.0)
    other, other_backtest = _registered_member(study, alpha=2.0, label="fwd_ret_21d")
    later, _later_backtest = _registered_member(study, alpha=3.0, label="fwd_ret_21d")

    finished = OfficialPopulation.create(
        study,
        name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({kept, other})}",
        member_kind="backtest",
        members=[kept_backtest],
    )
    attest_sweep(study, finished, open_sweep_attempt(study, finished))

    # 同一标签、同样的预测，却因另一标签的预测池变化而获得新名称。此次扫描公布网格之后未能完成。
    OfficialPopulation.create(
        study,
        name=f"etfs-baseline-fwd_ret_5d-{predictions_identity({kept, other, later})}",
        member_kind="backtest",
        members=sorted({kept_backtest, "cccc55556666"}),
    )

    unfinished = unfinished_sweep_plans(
        study,
        case_study="etfs",
        labels=["fwd_ret_5d"],
        stages=["signal"],
        prediction_hashes={kept, other, later},
    )
    assert len(unfinished) == 1, unfinished
    assert "cccc55556666" in unfinished[0], unfinished[0]
