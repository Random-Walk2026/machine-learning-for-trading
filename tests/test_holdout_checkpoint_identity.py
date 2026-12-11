# 中文说明
# 留出集回放固定使用验证集选定的检查点。
#
# ``reference/CASE_STUDY_PIPELINE.md`` §5 将检查点列为模型配置的一部分，
# §6 规定留出集只能使用一次，用于评估选定的配置。
# 如果只按 ``training_hash`` 查找，每个声明的检查点都会留下一个留出集
# 候选项，且所有候选项的策略规格都相同。如果再按留出集夏普比率从中
# 选取一个，就等于利用留出集
# 来选择配置。
#
# 这一风险随 ``backtest.sweep.checkpoints_per_config`` 增大而上升。``etfs``
# 的每个配置都有两个检查点进入下一阶段，因此每个载体都会登记两个
# 无法区分的留出集候选项。
"""The holdout replay is pinned to the validation set's checkpoint.

``reference/CASE_STUDY_PIPELINE.md`` §5 makes the checkpoint part of the model
configuration and §6 allows the holdout exactly one use, on the selected
configuration. A lookup keyed on ``training_hash`` alone leaves one holdout
candidate per declared checkpoint, all carrying the same strategy spec, and
resolving them by holdout Sharpe reads the holdout to choose among
configurations.

Exposure scales with ``backtest.sweep.checkpoints_per_config``: ``etfs``
advances two checkpoints per configuration, so it registers two
indistinguishable holdout candidates for every carrier.
"""

import json
import sqlite3

import pytest

from case_studies.utils.paired_metrics import _holdout_lineage_for
from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL
from case_studies.utils.strategy_analysis import (
    resolve_holdout_self_backtest,
    select_holdout_self_backtest,
)

TRAINING_HASH = "t_gbm_leaves_7_mae"
# 留出集侧对应另一次训练运行：在留出折上按同一份已声明的配置
# 重新拟合。正确的留出集评估就是这样做的，因此两个解析器
# 都不能按验证集的训练哈希匹配。
HOLDOUT_TRAINING_HASH = "t_gbm_leaves_7_mae_holdout"
STRATEGY = {"signal": {"method": "score_weighted_top_k", "top_k": 10}}
OTHER_STRATEGY = {"signal": {"method": "score_weighted_top_k", "top_k": 20}}

VALIDATION_TRAINING_SPEC = json.dumps({"computation": {"cv": {"folds": [{"fold": "0"}]}}})
HOLDOUT_TRAINING_SPEC = json.dumps(
    {"computation": {"cv": {"split": "holdout", "folds": [{"fold": "1"}]}}}
)


def _spec(strategy: dict) -> str:
    return json.dumps({"strategy": strategy})


def _build_registry(case_dir, *, checkpoints=(200, 400), holdout_sharpes=(0.4, 1.9)):
    # 中文说明
    # 一次训练运行，每个数据划分的每个检查点各有一个预测集。
    #
    # 所有检查点的策略规格都相同，因此如果不固定检查点，
    # 就无法区分各个候选项。默认情况下，
    # 第二个检查点的留出集夏普比率较高，因此按夏普比率排序查找时
    # 会选中它。调用方可以颠倒 `holdout_sharpes` 的顺序，
    # 让按夏普比率排序的查找选中第一个检查点。测试用例借此可以让载体
    # 在按 `backtest_hash` 或 `sharpe` 打破平局时都不胜出。
    """One training run, one prediction set per checkpoint per split.

    The strategy spec is identical across checkpoints, which is what makes the
    candidates indistinguishable without the checkpoint pin. By default the
    second checkpoint is given the better holdout Sharpe, so a lookup ordering on
    Sharpe picks it; a caller can invert `holdout_sharpes` to point Sharpe order
    at the first checkpoint instead, which is how a case makes its carrier win
    neither the `backtest_hash` nor the `sharpe` tiebreak.
    """
    run_log = case_dir / "run_log"
    run_log.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(run_log / "registry.db"))
    db.executescript(REGISTRY_SCHEMA_SQL)
    for training_hash, training_spec in (
        (TRAINING_HASH, VALIDATION_TRAINING_SPEC),
        (HOLDOUT_TRAINING_HASH, HOLDOUT_TRAINING_SPEC),
    ):
        db.execute(
            "INSERT INTO training_runs (training_hash, family, label, config_name, spec_json,"
            " created_at)"
            " VALUES (?, 'gbm', 'fwd_ret_21d', 'leaves_7_mae', ?,"
            " '2026-08-16T00:00:00+00:00')",
            (training_hash, training_spec),
        )
    for checkpoint, holdout_sharpe in zip(checkpoints, holdout_sharpes, strict=True):
        # 没有检查点维度的配置在*两个*列中都存储 NULL，
        # 线性模型和 GBM 的留出集记录就是这种形式。让检查点类型随检查点值一起取空值，
        # 这样一来，如果把保护条件中的 `checkpoint_kind IS ?`
        # 写成 `=`，这一半条件就无法匹配。
        checkpoint_kind = "iteration" if checkpoint is not None else None
        for split in ("validation", "holdout"):
            pred = f"p_{split}_{checkpoint}"
            backtest = f"b_{split}_{checkpoint}"
            db.execute(
                "INSERT INTO prediction_sets (prediction_hash, training_hash,"
                " checkpoint_value, checkpoint_kind, split, created_at)"
                " VALUES (?, ?, ?, ?, ?, '2026-08-16T00:00:00+00:00')",
                (
                    pred,
                    TRAINING_HASH if split == "validation" else HOLDOUT_TRAINING_HASH,
                    checkpoint,
                    checkpoint_kind,
                    split,
                ),
            )
            db.execute(
                "INSERT INTO backtest_runs (backtest_hash, prediction_hash, spec_json,"
                " stage, created_at) VALUES (?, ?, ?, 'signal', '2026-08-16T00:00:00+00:00')",
                (backtest, pred, _spec(STRATEGY)),
            )
            sharpe = holdout_sharpe if split == "holdout" else 1.0
            db.execute(
                "INSERT INTO backtest_metrics (backtest_hash, computed_at, sharpe)"
                " VALUES (?, '2026-08-16T00:00:00+00:00', ?)",
                (backtest, sharpe),
            )
    db.commit()
    db.close()


@pytest.fixture
def case_study(tmp_path, monkeypatch):
    # 中文说明
    # 让两个解析器都指向测试目录。它们绑定目录查找函数的方式不同。
    #
    # ``strategy_analysis`` 在函数内部导入 ``get_case_study_dir``，因此
    # 给 ``utils.paths`` 打补丁即可生效。``paired_metrics`` 在模块导入时就绑定了该函数，
    # 因此需要单独打补丁，否则测试会悄然读取真实的注册表，
    # 而读不到测试夹具中的注册表。
    """Redirect both resolvers, which are bound differently.

    ``strategy_analysis`` imports ``get_case_study_dir`` inside the function, so
    patching ``utils.paths`` reaches it; ``paired_metrics`` binds it at module
    import, so it needs its own patch or the test silently reads the real
    registry instead of the fixture.
    """
    case_dir = tmp_path / "etfs"
    monkeypatch.setattr("utils.paths.get_case_study_dir", lambda _: case_dir)
    monkeypatch.setattr("case_studies.utils.paired_metrics.get_case_study_dir", lambda _: case_dir)
    return case_dir


def test_holdout_replay_uses_the_validation_checkpoint_not_the_better_one(case_study):
    # 中文说明
    # 载体对应检查点 200，检查点 400 的留出集夏普比率更高。
    """The carrier is checkpoint 200; checkpoint 400 has the higher holdout Sharpe."""
    _build_registry(case_study)

    assert select_holdout_self_backtest("etfs", "b_validation_200") == "b_holdout_200"


def test_each_checkpoint_replays_onto_its_own_holdout(case_study):
    # 中文说明
    # 两个方向都要测试，这样始终返回第一行就无法通过检查点匹配测试。
    """Both directions, so the pin is not satisfied by always returning the first row."""
    _build_registry(case_study)

    assert select_holdout_self_backtest("etfs", "b_validation_400") == "b_holdout_400"


def test_a_configuration_without_checkpoints_still_matches(case_study):
    # 中文说明
    # ``IS`` 可以匹配空值。如果使用 ``=``，就会漏掉匹配两侧都存储 NULL 的线性模型运行记录。
    """``IS`` is null-safe; ``=`` would drop a linear run storing NULL on both sides."""
    _build_registry(case_study, checkpoints=(None,), holdout_sharpes=(0.7,))

    assert select_holdout_self_backtest("etfs", "b_validation_None") == "b_holdout_None"


def test_a_diverging_strategy_spec_is_not_a_replay(case_study):
    # 中文说明
    # 固定检查点后，防止误匹配不同分配器变体的原有检查仍然有效。
    """The existing allocator-variant guard survives the checkpoint pin."""
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))
    db = sqlite3.connect(str(case_study / "run_log" / "registry.db"))
    db.execute(
        "UPDATE backtest_runs SET spec_json = ? WHERE backtest_hash = 'b_holdout_200'",
        (_spec(OTHER_STRATEGY),),
    )
    db.commit()
    db.close()

    assert select_holdout_self_backtest("etfs", "b_validation_200") is None


def test_both_resolvers_agree_on_one_hash_for_the_same_carrier(case_study):
    # 中文说明
    # 给定同一个载体预测集，写入端和读取端返回同一个哈希。
    #
    # `_holdout_lineage_for` 选出留出集回测，`val_rank1_self` 配对记录就关联到这次
    # 回测。策略分析笔记本将 `select_holdout_self_backtest`
    # 传给 `load_paired_metrics`，以便再次找到这条记录。如果只有一端固定检查点，
    # 那么当一次训练运行在多个检查点都有留出集回测时，两端的结果恰好会
    # 出现分歧，配对查询也随之返回空结果。此时 `etfs`
    # 报告的验证集到留出集的表现衰减为 NaN，`us_firm_characteristics` 则抛出异常。
    #
    # 载体对应的检查点在两种打破平局的规则下都不会胜出，因此这个用例可以
    # 识别两种丢失检查点约束的情况。`_holdout_lineage_for`
    # 只有进入 `prefer_prediction_hash` 分支才会执行固定了检查点的查询，
    # 否则就会执行不限定检查点的 `ORDER BY bm.sharpe DESC`。本例颠倒了两个检查点的夏普比率，
    # 因此载体 400 按哈希排序不在首位（200 排在
    # 400 之前），按夏普比率排序也不在首位（这里给 200 赋值 1.9）。去掉检查点
    # 条件会按哈希顺序得到 `b_holdout_200`，而去掉整个
    # 优先匹配分支会按夏普比率顺序得到 `b_holdout_200`。两种改动都会使测试失败。
    #
    # 默认夏普比率保持原样，因为
    # `test_holdout_replay_uses_the_validation_checkpoint_not_the_better_one` 需要
    # 检查点 400 的夏普比率更高，其断言才有意义。
    #
    # 这里说明测试范围，以免名称让人高估其覆盖面：本测试覆盖两个
    # 解析器，但不覆盖向 `_holdout_lineage_for` 传入载体的调用逻辑。
    # 改动该调用点不会使本测试失败。避免这类错误靠的是函数签名，而非
    # 这条断言。函数接收一个预测哈希，并据此推导出训练哈希和检查点，
    # 因此调用方无法只提供一半匹配条件。它只能完全省略优先匹配参数，
    # 从而回退到默认查询。
    """Given the same carrier prediction set, writer and reader return one hash.

    `_holdout_lineage_for` picks the holdout the `val_rank1_self` pair is stored
    against; `select_holdout_self_backtest` is what the strategy-analysis
    notebooks pass to `load_paired_metrics` to find it again. Pinning one side
    only makes them disagree exactly where a training run has holdout backtests
    at more than one checkpoint, and the pair lookup then returns empty: `etfs`
    reports NaN val-to-holdout decay and `us_firm_characteristics` raises.

    The carrier is the checkpoint that wins neither tiebreak, which is what makes
    the case discriminate against both ways of losing the pin. `_holdout_lineage_for`
    reaches its pinned query only inside the `prefer_prediction_hash` branch and
    otherwise falls through to an unpinned `ORDER BY bm.sharpe DESC`. So carrier
    400 with the Sharpes inverted for this case is neither hash-first (200 sorts
    before 400) nor Sharpe-best (200 is given 1.9 here): dropping the checkpoint
    clauses yields `b_holdout_200` by hash order, and dropping the whole
    preference branch yields `b_holdout_200` by Sharpe order. Both fail.

    The default Sharpes are left alone because
    `test_holdout_replay_uses_the_validation_checkpoint_not_the_better_one` needs
    checkpoint 400 to be the better one for its own assertion to mean anything.

    Scope, stated because the name would otherwise overclaim: this covers the two
    resolvers, not the wiring that hands `_holdout_lineage_for` its carrier.
    Mutating that call site does not fail this test. What removes that class of
    error is the signature rather than this assertion - the function takes one
    prediction hash and derives both the training hash and the checkpoint from
    it, so a caller cannot supply half a pin; it can only omit the preference
    entirely and fall back.
    """
    _build_registry(case_study, holdout_sharpes=(1.9, 0.4))

    writer = _holdout_lineage_for(
        "etfs",
        "fwd_ret_21d",
        strategy_spec=None,
        label_restriction=None,
        rung=None,
        prefer_prediction_hash="p_validation_400",
    )
    reader = select_holdout_self_backtest("etfs", "b_validation_400")

    assert writer is not None
    assert writer["backtest_hash"] == reader == "b_holdout_400"


def test_an_ambiguous_pinned_lineage_raises_rather_than_choosing(case_study):
    # 中文说明
    # 同一检查点和同一策略规格对应两次留出集回测时，无法唯一确定应选哪一次。
    """Two holdout backtests on one checkpoint and one spec is unresolvable."""
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))
    db = sqlite3.connect(str(case_study / "run_log" / "registry.db"))
    db.execute(
        "INSERT INTO backtest_runs (backtest_hash, prediction_hash, spec_json, stage, created_at)"
        " VALUES ('b_holdout_200_dup', 'p_holdout_200', ?, 'signal',"
        " '2026-08-16T00:00:00+00:00')",
        (_spec(STRATEGY),),
    )
    db.commit()
    db.close()

    with pytest.raises(ValueError, match="ambiguous"):
        select_holdout_self_backtest("etfs", "b_validation_200")


def test_an_unevaluated_holdout_is_reported_as_a_state_not_as_a_missing_hash(case_study):
    # 中文说明
    # 原因说明会将“尚未运行留出集评估”与其他所有查无结果的情形区分开来。
    #
    # 三个策略分析笔记本都会调用这个函数，并在它返回 None 时抛出异常。这正是
    # `cs-etfs` 在 `20_strategy_analysis` 处报错、us_firm_characteristics 的
    # `15_strategy_analysis` 也在同一行中止的原因。按顺序运行笔记本的读者
    # 会在留出集阶段运行之前就执行到这里，因此这种正常情况应当用一句话说明，
    # 而不应显示异常回溯。这句话还必须指出具体属于四种缺失情形中的哪一种，
    # 因为“尚未评估留出集”和“已有留出集回测，
    # 但没有一次回放了选定的策略”需要采取不同的措施。
    """The reason distinguishes "the holdout has not been run" from every other absence.

    Three strategy-analysis notebooks call this and raise when it answers None, which is
    what leaves `cs-etfs` red on `20_strategy_analysis` and stops us_firm_characteristics'
    `15_strategy_analysis` at the same line. A reader working the notebooks in order
    reaches them before the holdout stage has run, so the ordinary case has to be a
    sentence rather than a traceback - and the sentence has to say which of the four
    absences it is, because "the holdout has not been evaluated" and "holdout backtests
    exist but none replays what was selected" call for different actions.
    """
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))
    db = sqlite3.connect(str(case_study / "run_log" / "registry.db"))
    db.execute("DELETE FROM backtest_runs WHERE backtest_hash = 'b_holdout_200'")
    db.execute("DELETE FROM prediction_sets WHERE prediction_hash = 'p_holdout_200'")
    db.commit()
    db.close()

    resolution = resolve_holdout_self_backtest("etfs", "b_validation_200")

    assert not resolution.found
    assert resolution.backtest_hash is None
    assert "has not been evaluated" in resolution.reason
    # 指出查找的是哪次验证运行，让读者可以确认查询条件正确，
    # 而不只是得知有东西缺失。
    assert "b_validation_200" in resolution.reason
    # 指出查找的配置，留出集重新拟合的训练运行正是按该配置匹配的。
    # 这里不能出现验证集的训练哈希，因为正确的留出集运行带有新的训练哈希。
    assert "gbm/leaves_7_mae" in resolution.reason


def test_a_holdout_that_replays_a_different_strategy_is_a_different_reason(case_study):
    # 中文说明
    # 即使已登记的留出集回测都没有回放选定的策略，留出集阶段也并非没有回测。
    """Registered holdout backtests that do not replay the selection are not an empty stage."""
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))
    db = sqlite3.connect(str(case_study / "run_log" / "registry.db"))
    db.execute(
        "UPDATE backtest_runs SET spec_json = ? WHERE backtest_hash = 'b_holdout_200'",
        (_spec(OTHER_STRATEGY),),
    )
    db.commit()
    db.close()

    resolution = resolve_holdout_self_backtest("etfs", "b_validation_200")

    assert not resolution.found
    # 原因说明会区分“已登记回测，但未回放选定的策略”和“留出集阶段
    # 从未运行”。本测试检验的正是这一区别。
    assert "none of them replays that run's strategy" in resolution.reason
    assert "has not been evaluated" not in resolution.reason


def test_an_unregistered_validation_run_says_so_rather_than_reporting_an_empty_holdout(
    case_study,
):
    # 中文说明
    # 调用方传入过时的哈希时，不得提示留出集阶段尚未运行。
    """A caller passing a stale hash must not be told the holdout stage has not run."""
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))

    resolution = resolve_holdout_self_backtest("etfs", "b_validation_not_registered")

    assert not resolution.found
    assert "is not registered" in resolution.reason
    assert "has not been evaluated" not in resolution.reason


def test_a_found_replay_carries_no_reason(case_study):
    # 中文说明
    # 成功时的结果没有歧义：返回一个哈希，无需说明原因。
    """The success path is unambiguous: a hash and nothing to explain."""
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))

    resolution = resolve_holdout_self_backtest("etfs", "b_validation_200")

    assert resolution.found
    assert resolution.backtest_hash == "b_holdout_200"
    assert resolution.reason is None


# --- 标准留出集关联到不同的训练标识 ---------------------
#
# 留出集重新拟合时会登记自己的训练标识，覆盖留出集的交叉验证区间，因此
# 从设计上说，留出集预测集的 `training_hash` 必然不同于验证集预测集的
# 相应哈希。按验证集的 `training_hash` 匹配就找不到留出集预测集，
# 于是即使留出集评估已经完成，笔记本仍会报告尚未评估，读者
# 无法将这种情况与“尚未运行”区分开来。
#
# `research.holdout.evaluate_holdout` 过去通过锁定载体并记录重新训练的产出
# 弥补这一缺口，这里的三个测试会读回锁记录。#685 删除了
# 这一层，后续改动又删除了最后几处读取锁记录的代码，因此原先向
# `research_locks` 和 `holdout_evaluations` 插入记录的测试夹具也一并移除。这些表已不在数据库模式中，
# 如果由夹具创建它们，测试的就会是一种实际代码无法生成的注册表结构。
#
# 测试覆盖没有缺口。原有三个测试中有两个本就是断言沿袭关系查询返回 `b_holdout_200`，
# 上面的测试已经锁定了这一结果。第三个断言仅凭锁即可解析，而锁已不存在。
# 现在改由调用方指定载体来取代锁。指定载体的情形由
# `test_both_resolvers_agree_on_one_hash_for_the_same_carrier` 覆盖，无法指定载体的情形
# 由 `test_an_ambiguous_pinned_lineage_raises_rather_than_choosing` 覆盖。


def test_a_validation_fitted_holdout_is_matched_by_neither_resolver(case_study):
    # 中文说明
    # 这是该测试夹具原有的数据形式，其中的缺陷现在会被两个解析器拒绝。
    #
    # 预测落在留出集时间窗口内，但生成这些预测的训练运行声明使用的是
    # 验证折，因此选择参数时已经看过用来评估模型的那段时期。
    # 过去按载体的训练哈希匹配就会找到这样的预测集，
    # 而这条规则也只能找到这样的预测集。
    """The shape this fixture used to have, and the defect both resolvers now reject.

    Predictions land on the holdout window, but the training run that made them declares
    the validation folds - so its parameters were chosen while looking at the period it is
    being judged against. Matching on the carrier's training hash is what used to find it,
    and it is the only thing that rule could find.
    """
    _build_registry(case_study, checkpoints=(200,), holdout_sharpes=(0.4,))
    db = sqlite3.connect(str(case_study / "run_log" / "registry.db"))
    db.execute(
        "UPDATE prediction_sets SET training_hash = ? WHERE prediction_hash = 'p_holdout_200'",
        (TRAINING_HASH,),
    )
    db.commit()
    db.close()

    assert select_holdout_self_backtest("etfs", "b_validation_200") is None
    assert (
        _holdout_lineage_for(
            "etfs",
            "fwd_ret_21d",
            strategy_spec=STRATEGY,
            label_restriction=None,
            rung=None,
            prefer_prediction_hash="p_validation_200",
        )
        is None
    )
