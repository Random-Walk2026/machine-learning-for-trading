# 中文说明
# 回测标识中记录的步长就是该次回测实际交易时使用的步长。
#
# `labels.rebalance_step` 与声明的调仓频率共同决定在哪些时点交易，因此步长应写入用于计算哈希值的规格。当步长只保存在 setup.yaml 中时，同一配置按不同步长运行两次会得到相同的哈希值，第二次运行会被视为已登记而跳过。登记表保留了第一次运行的数值，但对应规格根本没有列出产生这些数值的参数。
"""The step a run trades at is the step its identity records.

`labels.rebalance_step` composes with the declared cadence to decide which slots are traded,
so it belongs to the spec that is hashed. While it lived only in setup.yaml, two runs of one
configuration at different steps hashed identically and the second was skipped as already
registered - the registry kept the first run's numbers under a spec that never named the
parameter that produced them.

"""

from __future__ import annotations

import copy
from datetime import datetime

import polars as pl
import pytest

# ---------------------------------------------------------------------------
# 步长参与决定回测标识，也是该标识的一部分
# ---------------------------------------------------------------------------


def test_a_declared_step_reaches_the_registered_spec() -> None:
    # 中文说明
    # 使用不同步长的运行必须得到不同的哈希值，否则步长修正后的运行会被跳过。
    #
    # 步长决定在哪些时点交易，进而决定记录的每一项指标，因此同一配置按不同步长执行，属于两次不同的运行。在步长纳入 `strategy.rebalance` 之前，两次运行的哈希值相同，第二次会被视为已登记而丢弃。保留下来的是第一次运行的数值，而对应规格并未列出产生这些数值的参数。
    """A run at a different step must hash differently, or the corrected run is skipped.

    The step decides which slots are traded and therefore every metric recorded, so two runs
    of one configuration at different steps are two different runs. Before the step entered
    `strategy.rebalance` they hashed identically and the second was dropped as already
    registered, keeping the first run's numbers under a spec that did not name the parameter
    that produced them.
    """
    from case_studies.utils.backtest_loaders import (
        declared_rebalance_step,
        get_backtest_config,
    )
    from case_studies.utils.backtest_presets import build_backtest_spec

    case_study, label = "cme_futures", "fwd_ret_21d"
    step = declared_rebalance_step(case_study, label)
    assert step is not None, f"{case_study}/{label} declares no step; pick one that does"

    prices = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, d) for d in range(2, 12) for _ in range(2)],
            "symbol": ["AAA", "BBB"] * 10,
            "open": [100.0, 50.0] * 10,
            "high": [101.0, 51.0] * 10,
            "low": [99.0, 49.0] * 10,
            "close": [100.5, 50.5] * 10,
            "volume": [1000.0, 900.0] * 10,
        }
    )
    spec = build_backtest_spec(
        case_study,
        get_backtest_config(case_study),
        signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
        label=label,
    )
    assert spec["strategy"]["rebalance"]["step"] == step


def test_an_undeclared_step_leaves_the_spec_byte_identical() -> None:
    # 中文说明
    # 如果案例研究没有为某个标签声明步长，该标签对应的回测就沿用原有标识。
    #
    # `cadence_for` 也遵循同一规则：只有当参数实际影响结果时才加入这个键，因此这项改动不会让已有登记记录失去关联。
    """A case study that declares no step for a label keeps the identity it already has.

    The same rule `cadence_for` follows: the key appears only where the parameter is
    load-bearing, so nothing already registered is orphaned by this change.
    """
    from case_studies.utils.backtest_loaders import declared_rebalance_step

    assert declared_rebalance_step("etfs", "a_label_no_case_study_declares") is None


def test_execution_reads_the_recorded_step_not_the_editable_file() -> None:
    # 中文说明
    # 规格记录实际运行的内容，因此执行时从规格中读取步长。
    #
    # setup.yaml 可以修改，规格则不可修改。过去执行时读取 setup.yaml，同一次运行可能用一个步长计算哈希值，却按另一个步长交易：只要在构建规格后编辑文件，登记表保存的规格就可能记着一个实际从未使用的步长。
    """The spec is the record of what ran, so execution takes the step from it.

    setup.yaml is mutable and the spec is not. While execution read setup.yaml, a run could
    hash one step and trade another: edit the file after the spec is built and the registry
    keeps a spec that names a step nothing used.
    """
    from case_studies.utils.backtest_loaders import resolved_rebalance_step

    # 无论 setup.yaml 当前如何设置，都以规格为准。
    assert resolved_rebalance_step({"step": 7}, "nasdaq100_microstructure", "fwd_ret_15m") == 7
    # 对于在步长纳入标识之前写入的规格，回退到声明的步长。
    assert resolved_rebalance_step({}, "nasdaq100_microstructure", "fwd_ret_15m") == 1
    assert resolved_rebalance_step(None, "cme_futures", "fwd_ret_21d") == 3

    with pytest.raises(ValueError, match="must be >= 1"):
        resolved_rebalance_step({"step": 0}, "nasdaq100_microstructure", "fwd_ret_15m")


# ---------------------------------------------------------------------------
# 单位步长等同于未指定步长
# ---------------------------------------------------------------------------


def _spec(step: int | None) -> dict:
    # 中文说明
    # 最小策略规格，可以声明步长，也可以省略。
    """A minimal strategy spec, with or without a declared step."""
    rebalance = {
        "mode": "engine",
        "cadence": "weekly_friday_close",
        "min_weight_change": 0.005,
        "min_trade_value": 100.0,
    }
    if step is not None:
        rebalance["step"] = step
    return {
        "version": 2,
        "identity_version": 2,
        "chapter": "16",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5},
            "rebalance": rebalance,
        },
    }


class TestAUnitStepIsNotNormalizedAway:
    # 中文说明
    # `step: 1` 保留在标识中，这里记录了表明必须保留它的实测结果。
    #
    # 公开提交 `83141459` 将 `strategy.rebalance.step` 纳入哈希计算，此前已有 21,995 条回测在未包含该参数的情况下完成登记。因此，这些记录各自对应的哈希值都与下次运行算出的不同，在任何已完成的案例研究中重新执行参数扫描，都会因 `a changed
    # population named '<name>' must explicitly supersedes <hash>` 而停止。
    #
    # 直观的修复方法是在计算哈希值前移除 `step: 1`，就像上方移除 `signal.direction ==
    # "long_only"` 一样。`gather_every(1)` 会原样返回调仓时间表，因此 `step: 1` 与省略步长描述的是相同的交易决策。这样可以恢复 21,995 条记录中的 16,423 条，而且不会使任何记录失效。
    #
    # **这种做法并不可靠，原因也不直观，因此有必要写清楚。** 旧规格没有记录步长，但当时执行时用的并不是步长 1，而是运行时 `setup.yaml` 声明的步长。对 `cme_futures/fwd_ret_21d`，该值为 3；对 `sp500_options`，为 5；对 `fx_pairs/fwd_ret_21d`，为 21。如果移除显式写出的默认值，*将来*步长为 1 的规格就会与这些旧记录得到相同的哈希值。登记表会将其视为已登记，直接返回旧记录，于是请求步长 1 得到的却是步长 3 的结果。这恰好从另一个方向重现了调仓步长缺陷，而且不会报错。
    #
    # `cme_futures`、`crypto_perps_funding`、`fx_pairs` 和 `sp500_options` 中共有 5,572 条记录处于这种无法确定步长的状态。可靠的修复方法是把每条旧记录实际执行的步长写入对应规格，再重新计算哈希值，`preset_path` 采用的就是这种方法。但其中 5,570 条记录属于 848 个正式回测组，这些组本身以成员列表的哈希值为标识，因此修复时必须一并重写这层溯源关系。
    """`step: 1` stays in the identity, and this records the measurement that says it must.

    Public `83141459` made `strategy.rebalance.step` a hash input after 21,995 backtests had
    been registered without it, so every one of those rows resolves to a different hash than
    the next run computes and a sweep re-run in any completed case study stops on `a changed
    population named '<name>' must explicitly supersedes <hash>`.

    The obvious repair is to drop `step: 1` before hashing, the way `signal.direction ==
    "long_only"` is dropped just above: `gather_every(1)` returns the schedule unchanged, so
    `step: 1` and no step describe the same traded decisions, and it recovers 16,423 of the
    21,995 rows while invalidating none.

    **It is unsound, and the reason is not obvious enough to leave unwritten.** A legacy spec
    carries no step but did not execute at step 1 - it executed at whatever `setup.yaml`
    declared when it ran, which for `cme_futures/fwd_ret_21d` is 3, for `sp500_options` 5 and
    for `fx_pairs/fwd_ret_21d` 21. Drop the explicit default and a *future* spec at step 1
    hashes to those rows, is served from the registry as already registered, and reports
    step-3 numbers under a step-1 request. That is the rebalance-step defect exactly, arrived
    at from the other side, and it is silent.

    5,572 rows across `cme_futures`, `crypto_perps_funding`, `fx_pairs` and `sp500_options`
    are in that ambiguous state. The sound repair is to record each legacy row's executed step
    in its spec and rehash - which is what `preset_path` did - but 5,570 of those rows are
    members of 848 official populations whose own identity is the hash of their member list,
    so it cannot be done without rewriting that lineage.
    """

    def test_a_unit_step_is_part_of_the_identity(self) -> None:
        # 中文说明
        # 归一化时不能移除单位步长：未记录步长的旧规格可能曾按任意步长交易。
        """Not normalized away: a legacy spec with no step may have traded at any step."""
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(1)) != backtest_hash_from_parts(
            "pred123", _spec(None)
        )

    def test_a_non_unit_step_is_too(self) -> None:
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(None)
        )

    def test_two_non_unit_steps_stay_distinct(self) -> None:
        # 中文说明
        # 此处的任何修复都必须保留原有调仓步长修复的这一部分。
        #
        # 修正步长必须改变标识，否则修正后的运行会与原本要替换的记录得到相同的哈希值，并被视为已登记而跳过。
        """The half of the rebalance-step fix that any repair here has to preserve.

        A corrected step must move the identity, or the corrected run hashes to the rows it
        was written to replace and is skipped as already registered.
        """
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(5)
        )
        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(1)
        )


# ---------------------------------------------------------------------------
# 步长只有通过 `label=` 才会纳入标识
# ---------------------------------------------------------------------------


class TestAnUnlabelledSpecCannotBeBuiltWhereAStepIsDeclared:
    # 中文说明
    # 调用方能够构建的任何规格，其哈希值都必须与运行时登记的标识一致。
    #
    # 只有通过标签能确定步长时，`build_backtest_spec` 才会输出 `strategy.rebalance.step`，而 `run_backtest` 会将声明的步长补入传给它的任何规格。因此，同一回测有两个标识：调用方指定标签时得到一个，未指定时得到另一个，而实际登记的始终只有前者。
    #
    # 这种情况确实发生过。`us_firm_characteristics/11_backtest` 构建参数扫描规格时没有指定标签，而是先计算各规格的哈希值，以决定哪些可以跳过，然后逐一将规格交给 `run_backtest`，后者会在登记前补入步长。2026-09-07 对照该案例研究的登记表实测发现：**2,276 条已登记的基线记录中，全部 2,276 条**的哈希值都是笔记本自身的跳过逻辑永远算不出的，因此重新运行时，每一条都会重新计算。
    #
    # 所有登记表中原先不含这个键的 21,117 条记录都已不再存在。2026-09-06/07 已对每份登记表重新执行参数扫描，现有的 15,152 条记录全部包含这个键。因此，步长仍按提交 `83141459` 的做法保留在标识中。这里修复的是重新扫描后依然存在的那部分问题：是否输出这个键取决于一个条件，而这个条件取决于调用时的参数。
    """A spec a caller can build must hash to the identity the run registers.

    `build_backtest_spec` emits `strategy.rebalance.step` only when a label resolves one,
    while `run_backtest` stamps the declared step onto whatever spec it is handed. So the
    same backtest has two identities - one for a caller that named its label and one for a
    caller that did not - and only the first is ever registered.

    That is not theoretical. `us_firm_characteristics/11_backtest` built its sweep specs
    without a label, pre-hashed them to decide what to skip, and then handed each one to
    `run_backtest`, which stamped the step before registering. Measured against that case
    study's registry on 2026-09-07: **2,276 of 2,276 registered baseline rows** hash to
    something the notebook's own skip check never computes, so a re-run recomputes every one
    of them.

    The fleet's 21,117 pre-key rows are gone - every registry was
    re-swept 2026-09-06/07 and all 15,152 rows now carry the key - so the step stays in the
    identity exactly as `83141459` put it. What is fixed here is the half that survives the
    re-sweep: the key is emitted conditionally, and the condition is an argument.
    """

    def _prices(self):
        return pl.DataFrame(
            {
                "timestamp": [datetime(2024, 1, d) for d in range(2, 12) for _ in range(2)],
                "symbol": ["AAA", "BBB"] * 10,
                "open": [100.0, 50.0] * 10,
                "high": [101.0, 51.0] * 10,
                "low": [99.0, 49.0] * 10,
                "close": [100.5, 50.5] * 10,
                "volume": [1000.0, 900.0] * 10,
            }
        )

    def test_a_case_study_declaring_a_step_refuses_an_unlabelled_call(self) -> None:
        # 中文说明
        # 拒绝未指定标签的调用就是修复方式：调用方无法再构建标识不一致的规格。
        """The refusal is the fix: the divergent spec can no longer be built."""
        from case_studies.utils.backtest_loaders import get_backtest_config
        from case_studies.utils.backtest_presets import build_backtest_spec

        with pytest.raises(ValueError, match="labels.rebalance_step"):
            build_backtest_spec(
                "us_firm_characteristics",
                get_backtest_config("us_firm_characteristics"),
                signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
                prices=self._prices(),
                prediction_hash="pred123",
                initial_cash=1_000_000.0,
            )

    def test_the_stamping_run_backtest_applies_does_not_move_a_labelled_specs_hash(self) -> None:
        # 中文说明
        # 拒绝这种调用，是为了保证预先算出的标识与实际登记的标识一致。
        #
        # `run_backtest` 在计算哈希值并登记前，会把声明的步长作为默认值补入规格。如果构建规格时指定了标签，这一步不会改变规格；如果没有指定标签，这一步就会改变哈希值。这样一来，调用方预先计算出的标识最终不会被登记。
        """The contract behind the refusal, stated as the identity it protects.

        `run_backtest` setdefaults the declared step onto the spec before it hashes and
        registers. On a spec built with a label that is a no-op; on one built without a
        label it moves the hash, which is how a pre-hashing caller ends up planning an
        identity nothing registers.
        """
        from case_studies.utils.backtest_loaders import (
            declared_rebalance_step,
            get_backtest_config,
        )
        from case_studies.utils.backtest_presets import (
            build_backtest_spec,
            serializable_backtest_spec,
        )
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        case_study, label = "us_firm_characteristics", "fwd_ret_1m"
        declared = declared_rebalance_step(case_study, label)
        assert declared is not None, f"{case_study}/{label} declares no step; pick one that does"

        spec = build_backtest_spec(
            case_study,
            get_backtest_config(case_study),
            signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
            prices=self._prices(),
            prediction_hash="pred123",
            initial_cash=1_000_000.0,
            label=label,
        )
        planned = backtest_hash_from_parts("pred123", serializable_backtest_spec(spec))

        # 这正是 `run_backtest` 在登记前对规格执行的操作。
        spec["strategy"]["rebalance"].setdefault("step", declared)
        assert backtest_hash_from_parts("pred123", serializable_backtest_spec(spec)) == planned

        # 对照情形：规格缺少步长时，同样的补写操作会改变标识；上面拒绝未指定标签的调用，正是为了杜绝这种不一致。
        unlabelled = copy.deepcopy(spec)
        unlabelled["strategy"]["rebalance"].pop("step")
        assert (
            backtest_hash_from_parts("pred123", serializable_backtest_spec(unlabelled)) != planned
        )
