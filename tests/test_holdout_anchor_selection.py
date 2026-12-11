# 中文说明
# 留出期的锚点决不能根据它自身的留出期成绩选择。
#
# 本文件原有的不变量保持如初，变的是执行机制。以往由研究锁指定封存的基准运行及由其生成的运行，留出期候选出现歧义时便读取该锁。PR #685 删除了这层机制，
# - 现在完全依靠选择规则，本测试固定维持不变量的两个条件：
#
# * 调用方指定验证期基准运行，其检查点也随之确定；
# * 若未指定基准运行，且仍有多个候选，解析器必须拒绝。
#
# 无论按夏普比率、行顺序，还是按 `backtest_hash` 升序在剩余候选中选一项，都在依据留出期产生的信息作选择，违反保留留出期的目的。
"""The holdout anchor is never chosen by its own holdout result.

The invariant is the file's original one and it is unchanged. What changed is the mechanism
that enforces it. A research lock used to name the sealed carrier and the run made from it, so
ambiguity among holdout candidates was resolved by reading the lock. PR #685 deleted that layer
- the selection rule is the whole mechanism now - and these tests pin the two things that hold
the invariant up in its absence:

* the caller names the validation carrier, and the checkpoint comes with it; and
* where no carrier is named and more than one candidate survives, the resolver REFUSES.

Refusing is the point. Every way of choosing between surviving candidates - Sharpe, row order,
`backtest_hash` ascending - decides on something the holdout produced, which is the selection
the holdout exists to rule out.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import paired_metrics

# : 自身交叉验证声明了留出折的训练规格，是针对留出期重新拟合的形态，也是 `training_run_fitted_for_the_holdout` 读取的内容。
HOLDOUT_REFIT_SPEC = json.dumps({"computation": {"cv": {"split": "holdout"}}})

# : 在验证折上拟合的模型可以发布覆盖留出窗口的预测。
# : 无论得分多高，这些预测都不算作留出结果。
VALIDATION_FITTED_SPEC = json.dumps({"computation": {"cv": {"split": "validation"}}})


def _registry(tmp_path: Path, rows) -> Path:
    # 中文说明
    # ``rows`` 各行的结构为 (prediction_hash, training_hash, config_name, backtest_hash, sharpe)。
    #
    # 第 6 个可选元素是训练规格，第 7 个是检查点值。默认值为在第 50 检查点的留出重拟合；在加入需要改变这两项的测试之前，文件中所有行都采用这一形式。
    #
    # 不存在 `research_locks` 和 `holdout_evaluations` 两张表。#685 已从模式中删除二者，若夹具仍创建它们，检验的就是当前代码不会产生的登记库结构。
    """``rows`` are (prediction_hash, training_hash, config_name, backtest_hash, sharpe).

    Optionally a 6th element, the training spec, and a 7th, the checkpoint value. They default
    to a holdout refit at checkpoint 50, which is what every row was before this file had a
    case that needed to vary them.

    There are no `research_locks` or `holdout_evaluations` tables. #685 dropped both from the
    schema, so a fixture that created them would be testing against a registry shape the code
    can no longer produce.
    """
    case_dir = tmp_path / "probe"
    (case_dir / "run_log").mkdir(parents=True)
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE prediction_sets (prediction_hash TEXT, training_hash TEXT, split TEXT, "
        "checkpoint_kind TEXT, checkpoint_value INTEGER)"
    )
    db.execute(
        "CREATE TABLE training_runs (training_hash TEXT, family TEXT, config_name TEXT, "
        "label TEXT, spec_json TEXT)"
    )
    db.execute(
        "CREATE TABLE backtest_runs (backtest_hash TEXT, prediction_hash TEXT, stage TEXT, "
        "spec_json TEXT)"
    )
    db.execute("CREATE TABLE backtest_metrics (backtest_hash TEXT, sharpe REAL)")
    seen_predictions: set[str] = set()
    seen_training: set[str] = set()
    for row in rows:
        prediction_hash, training_hash, config_name, backtest_hash, sharpe = row[:5]
        spec = row[5] if len(row) > 5 else HOLDOUT_REFIT_SPEC
        checkpoint = row[6] if len(row) > 6 else 50
        if prediction_hash not in seen_predictions:
            db.execute(
                "INSERT INTO prediction_sets VALUES (?,?,?,?,?)",
                (prediction_hash, training_hash, "holdout", "epoch", checkpoint),
            )
            seen_predictions.add(prediction_hash)
        if training_hash not in seen_training:
            db.execute(
                "INSERT INTO training_runs VALUES (?,?,?,?,?)",
                (training_hash, "gbm", config_name, "fwd_ret_21d", spec),
            )
            seen_training.add(training_hash)
        db.execute(
            "INSERT INTO backtest_runs VALUES (?,?,?,?)",
            (backtest_hash, prediction_hash, "holdout", "{}"),
        )
        db.execute("INSERT INTO backtest_metrics VALUES (?,?)", (backtest_hash, sharpe))
    db.commit()
    db.close()
    return case_dir


@pytest.fixture(autouse=True)
def _clear_cache():
    paired_metrics._retired_prediction_hashes.cache_clear()
    yield
    paired_metrics._retired_prediction_hashes.cache_clear()


def _install(monkeypatch, case_dir: Path) -> None:
    monkeypatch.setattr(paired_metrics, "get_case_study_dir", lambda cs: case_dir)
    monkeypatch.setattr(
        "case_studies.research.population.superseded_members_at",
        lambda _dir, member_kind="prediction": frozenset(),
    )


def _lineage(cs="probe", **kwargs):
    return paired_metrics._holdout_lineage_for(
        cs, "fwd_ret_21d", None, label_restriction=None, rung=None, **kwargs
    )


def test_one_lineage_resolves(monkeypatch, tmp_path) -> None:
    case_dir = _registry(tmp_path, [("p1", "t1", "cfg", "b1", 0.4)])
    _install(monkeypatch, case_dir)

    assert _lineage()["backtest_hash"] == "b1"


def test_no_candidates_is_not_an_error(monkeypatch, tmp_path) -> None:
    case_dir = _registry(tmp_path, [])
    _install(monkeypatch, case_dir)

    assert _lineage() is None


def test_several_trained_models_refuse_rather_than_rank(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 没有字段记录各次重训源于哪项验证期基准运行，因此较高的夏普比率不能作证据，否则已被取代的基准运行所产生的留出结果也可能获选。
    """Nothing records which validation carrier each retrain came from, so the higher
    Sharpe is not evidence - it is how a holdout from a retired carrier would win."""
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b1", 0.4),
            ("p2", "t2", "cfg_b", "b2", 9.9),
        ],
    )
    _install(monkeypatch, case_dir)

    with pytest.raises(ValueError, match="rank the holdout on its own result"):
        _lineage()


def test_several_checkpoints_of_one_model_refuse(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 一个已训练模型会按各声明检查点登记预测集，且各组共用策略规格。锁删除前，这种情况逃过了只数不同训练哈希的多模型检查，因为这里只有一个哈希；程序接着按 `ORDER BY b.backtest_hash` 取 `rows[0]`。其中 `b1` 为 9.9、`b2` 为 0.1，结果就返回了留出期自身得分更高的检查点。
    """One trained model registers one prediction set per declared checkpoint, and they share
    a strategy spec. Before the lock was deleted this case fell through the multi-model
    refusal - which counted DISTINCT training hashes, and here there is one - and landed on
    `rows[0]` under `ORDER BY b.backtest_hash`. `b1` carries 9.9 and `b2` carries 0.1, so what
    came back was the higher-scoring checkpoint, chosen on nothing but its holdout result.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b1", 9.9, HOLDOUT_REFIT_SPEC, 50),
            ("p2", "t1", "cfg_a", "b2", 0.1, HOLDOUT_REFIT_SPEC, 60),
        ],
    )
    _install(monkeypatch, case_dir)

    with pytest.raises(ValueError, match="rank the holdout on its own result"):
        _lineage()


def test_sibling_backtests_on_one_prediction_refuse(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 一个预测集可以对应多项回测，例如按另一套策略规格进行重放，或由实验性的资金分配器共用同一组留出期预测。只指定预测集，最终就会按 `backtest_hash` 升序选择回测。
    #
    # 这里特意将另一项回测命名为 `b0`，并给它较高的夏普比率。若缺少拒绝规则，排序就会返回 `b0`。即使解析器依据留出期自身的结果作了选择，测试也会通过。将两项回测的名称对调，就会掩盖这一问题。
    """One prediction set can carry several backtests - a replay under a different strategy
    spec, an experimental allocator sharing the holdout prediction. Pinning the prediction
    alone leaves the choice to `backtest_hash` ascending.

    The sibling is named `b0` and carries the higher Sharpe deliberately: with the refusal
    absent, ordering returns `b0` and the test would pass while the resolver was picking on
    the holdout's own result. Naming them the other way round would hide that.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b0", 9.9),
            ("p1", "t1", "cfg_a", "b9", 0.4),
        ],
    )
    _install(monkeypatch, case_dir)

    with pytest.raises(ValueError, match="rank the holdout on its own result"):
        _lineage()


def test_the_named_carrier_pins_the_checkpoint_over_a_higher_score(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 下面替代原先研究锁所做的工作，也说明拒绝歧义后仍有明确的处理方式。
    #
    # 调用方知道哪次验证运行被选中，指定其预测集便能同时固定配置与检查点。因此根据基准运行解析留出结果，本例取 0.1 的 `p2`/`b2`，不会选 9.9 的 `b1`。
    """The replacement for what the lock used to do, and the reason refusing is not a dead end.

    The caller knows which validation run was selected. Naming its prediction set pins the
    configuration AND the checkpoint, so the holdout is resolved from the carrier rather than
    from the scores - here `p2`/`b2` at 0.1, while `b1` sits at 9.9 and is not chosen.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b1", 9.9, HOLDOUT_REFIT_SPEC, 50),
            ("p2", "t1", "cfg_a", "b2", 0.1, HOLDOUT_REFIT_SPEC, 60),
        ],
    )
    _install(monkeypatch, case_dir)

    assert _lineage(prefer_prediction_hash="p2")["backtest_hash"] == "b2"


def test_a_validation_fitted_run_is_not_a_holdout_however_it_scores(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 先按资格筛选，再判断是否因歧义而拒绝。
    #
    # `t2` 在验证折上拟合，在留出窗口发布了 9.9 的结果。计数前已将它剔除，所以唯一真正的重拟合可正常解析，不会因为一条从未合资格的记录而报歧义。
    """The eligibility filter, which the refusal sits behind rather than replaces.

    `t2` is fitted on the validation folds and publishes over the holdout window at 9.9. It is
    dropped before the count, so the one genuine refit resolves instead of the pair refusing -
    which also shows the refusal is not firing on rows that were never candidates.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b1", 0.4),
            ("p2", "t2", "cfg_b", "b2", 9.9, VALIDATION_FITTED_SPEC),
        ],
    )
    _install(monkeypatch, case_dir)

    assert _lineage()["backtest_hash"] == "b1"


def test_a_retired_prediction_is_not_a_candidate(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 退役信息由调用方传入，过滤时依据每行实际携带的预测哈希。
    #
    # 函数通过 `retired_hashes` 参数接收退役信息，内部不会调用 `_retired_prediction_hashes`。如果测试用猴子补丁替换这个辅助函数，替换的就是这条代码路径根本不会调用的函数。无论过滤器行为是否正确，这样的测试都会通过。将唯一的候选项退役后，候选集为空，此时应返回 `None`。空集没有歧义，无须触发拒绝。
    """Retirement is passed in, not looked up, and it filters on the prediction hash the row
    actually carries.

    `retired_hashes` is a parameter rather than a call to `_retired_prediction_hashes` inside
    the function, so a test that monkeypatches the helper patches something this code path
    never reaches - it would pass whatever the filter did. Retiring the only candidate leaves
    none, which is `None` and not a refusal: there is nothing ambiguous about an empty set.
    """
    case_dir = _registry(tmp_path, [("p1", "t1", "cfg_a", "b1", 0.4)])
    _install(monkeypatch, case_dir)

    assert _lineage(retired_hashes=frozenset({"p1"})) is None
    assert _lineage(retired_hashes=frozenset({"other"}))["backtest_hash"] == "b1"


def test_the_pinned_carrier_branch_refuses_ambiguity_too(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 指定基准运行通常只剩一个候选，但并非必然。
    #
    # 一个预测集可有多项回测，即使配置、检查点和策略都相同，它们仍会一同通过基准筛选。过去指定基准时按 `backtest_hash` 顺序返回首行，而不指定时却拒绝完全相同的歧义，导致登记库是否有歧义取决于调用哪个解析器。此处按哈希排序会返回夏普比率较高的 `b0`。
    """Naming the carrier is normally one candidate, and it is not guaranteed to be.

    One prediction set can carry several backtests, and they survive the carrier filter
    together - same configuration, same checkpoint, same strategy. The pinned branch used to
    return the first eligible row in `backtest_hash` order while the unpinned branch below it
    refused the identical ambiguity, so which resolver you asked decided whether the registry
    was ambiguous. The higher Sharpe is on `b0`, which is what hash order returns.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b0", 9.9),
            ("p1", "t1", "cfg_a", "b9", 0.4),
        ],
    )
    _install(monkeypatch, case_dir)

    with pytest.raises(ValueError, match="rank the holdout on its own result"):
        _lineage(prefer_prediction_hash="p1")


def test_the_pinned_carrier_still_resolves_when_it_is_unambiguous(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 上面的拒绝不能影响普通情形：一个基准仅有一次留出重放时须可解析，不能取另一检查点得分较高的兄弟运行；在未指定基准时，这种候选并存则必须拒绝。
    """The refusal above must not fire on the ordinary case, which is the one that matters:
    a carrier with one holdout replay resolves, and it is not the higher-scoring sibling
    checkpoint that the unpinned branch would have to refuse over."""
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg_a", "b1", 9.9, HOLDOUT_REFIT_SPEC, 50),
            ("p2", "t1", "cfg_a", "b2", 0.1, HOLDOUT_REFIT_SPEC, 60),
        ],
    )
    _install(monkeypatch, case_dir)

    assert _lineage(prefer_prediction_hash="p1")["backtest_hash"] == "b1"
    assert _lineage(prefer_prediction_hash="p2")["backtest_hash"] == "b2"


def test_a_named_carrier_with_no_holdout_does_not_borrow_a_siblings(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 明确指定的基准是硬性约束。
    #
    # 这里只有 `p2`／检查点 60 有留出运行。查询 `p1` 的结果应为 None。以前基准没有合资格行时会退回不限定查询，登记库仅余一个候选，便会返回 `b2`。读者随后会在验证期实际入选检查点的名称下，看到检查点 60 的留出成绩。
    #
    # 同一登记库查询 `p2` 仍可解析，说明上述 None 来自拒绝拿其他运行替代。
    """The pin is a pin, not a preference.

    Only `p2`/checkpoint 60 has a holdout here. Asking for `p1`'s must answer None: the
    pinned branch used to fall through to the unpinned query when its carrier had no
    eligible row, and with one candidate left in the registry that query returns `b2`
    happily. The reader-facing table would then report checkpoint 60's holdout under the
    name of the checkpoint validation actually selected.

    Asking for `p2` in the same registry still resolves, so the None above is the pin
    refusing to borrow rather than the fixture being empty.
    """
    case_dir = _registry(
        tmp_path,
        [("p2", "t1", "cfg_a", "b2", 9.9, HOLDOUT_REFIT_SPEC, 60)],
    )
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute(
        "INSERT INTO prediction_sets VALUES ('p1','t1','holdout','epoch',50)",
    )
    db.commit()
    db.close()
    _install(monkeypatch, case_dir)

    assert _lineage(prefer_prediction_hash="p1") is None
    assert _lineage(prefer_prediction_hash="p2")["backtest_hash"] == "b2"


def test_a_carrier_the_registry_does_not_have_resolves_to_nothing(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 指定未登记的预测集，即查询一个不存在的基准。若回退到无约束查询，就可能拿别的案例的留出结果作答。
    """Naming an unregistered prediction set is a question about a carrier that is not
    there. Falling through would answer it with some other case's holdout."""
    case_dir = _registry(tmp_path, [("p1", "t1", "cfg_a", "b1", 0.4)])
    _install(monkeypatch, case_dir)

    assert _lineage(prefer_prediction_hash="not_registered") is None
    assert _lineage(prefer_prediction_hash="p1")["backtest_hash"] == "b1"


# ---------------------------------------------------------------------------
# 第 20 章的调用方。
#
# 解析规则只有一处来源，第 20 章的 `_holdout_lineage_for` 仅委托执行，前面十二项测试因而覆盖两边的规则。这里要测的是接线：过去复制出来的实现有两次错误，一次把一个候选的规格与另一个的预测哈希一起传入，一次在基准缺失时走未限定查询。以下调用第 20 章真实的函数。
# ---------------------------------------------------------------------------

CH20_SOURCE = (
    Path(__file__).resolve().parents[1] / "20_strategy_synthesis" / "01_aggregate_synthesis.py"
)


def _ch20(name: str, namespace: dict):
    # 中文说明
    # 不导入整本笔记本，将第 20 章的一个函数加载到 ``namespace``。
    #
    # 模块在导入时会汇总九个登记库，故不能在单元测试中直接导入。若在此重新实现函数，只会检验测试中的副本，这正是要避免的问题。
    """Lift one Chapter 20 function into ``namespace`` without importing the notebook.

    The module executes a synthesis over nine registries at import, so it cannot be imported
    in a unit test. Re-implementing the function here would test the copy in this file rather
    than the one that ships, which is the exact failure mode being pinned.
    """
    import ast

    tree = ast.parse(CH20_SOURCE.read_text())
    definition = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(  # noqa: S102 - running the shipped producer is the point
        compile(ast.Module(body=[definition], type_ignores=[]), str(CH20_SOURCE), "exec"),
        namespace,
    )
    return namespace[name]


def _ch20_namespace(tmp_path: Path, carrier, calls: list) -> dict:
    # 中文说明
    # 为一个登记库已填充的案例构造供 `query_holdout_rows` 使用的命名空间。
    """A namespace for `query_holdout_rows` over one case study with a populated registry."""
    case_dir = tmp_path / "probe"
    (case_dir / "run_log").mkdir(parents=True)
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.executescript(
        """
        CREATE TABLE training_runs (training_hash TEXT, family TEXT, config_name TEXT, label TEXT);
        CREATE TABLE prediction_sets (prediction_hash TEXT, training_hash TEXT);
        CREATE TABLE backtest_runs (backtest_hash TEXT, prediction_hash TEXT, stage TEXT);
        CREATE TABLE backtest_metrics (backtest_hash TEXT, sharpe REAL, max_drawdown REAL,
                                       cagr REAL, num_trades INTEGER);
        CREATE TABLE prediction_metrics (prediction_hash TEXT, ic_mean REAL);
        INSERT INTO training_runs VALUES ('train_ho', 'gbm', 'cfg_a', 'fwd_ret_1m');
        INSERT INTO prediction_sets VALUES ('pred_ho', 'train_ho');
        INSERT INTO backtest_runs VALUES ('bt_ho', 'pred_ho', 'holdout');
        INSERT INTO backtest_metrics VALUES ('bt_ho', 1.25, -0.1, 0.2, 40);
        INSERT INTO prediction_metrics VALUES ('pred_ho', 0.03);
        """
    )
    db.commit()
    db.close()

    def _lineage(cs, leader_label, strategy_spec=None, *, prefer_prediction_hash=None):
        calls.append(
            {
                "cs": cs,
                "spec": strategy_spec,
                "prefer_prediction_hash": prefer_prediction_hash,
            }
        )
        return {"backtest_hash": "bt_ho", "label": "fwd_ret_1m"}

    return {
        "ALL_CASE_STUDIES": ["probe"],
        "DISPLAY_NAMES": {"probe": "Probe"},
        "get_case_study_dir": lambda cs: case_dir,
        "_val_rank1_carrier": lambda cs: carrier,
        "_holdout_lineage_for": _lineage,
        "_optional_metric": lambda db_, table, column, alias: f"NULL AS {alias}",
        "sqlite3": sqlite3,
    }


def test_chapter_20_publishes_no_holdout_row_where_nothing_selected_one(tmp_path, capsys):
    # 中文说明
    # 缺乏验证期基准时，应返回零行。
    #
    # 基准本身就是选择。若此处回退到未限定查询，会发布登记库中碰巧存在的一个合资格留出结果，相当于用留出期自身作选择。夹具中确有可用的留出结果，故发生回退时会返回一行，使测试失败。
    """No validation carrier is an answer, and the answer is no row.

    The carrier IS the selection. Falling through to an unpinned query here would publish the
    one eligible holdout the registry happens to hold - a holdout chosen by its own holdout
    result, which is the thing the whole mechanism exists to prevent. The registry in this
    fixture HAS a usable holdout, so a caller that falls through returns a row and fails.
    """
    calls: list = []
    namespace = _ch20_namespace(tmp_path, carrier=None, calls=calls)
    query_holdout_rows = _ch20("query_holdout_rows", namespace)

    assert query_holdout_rows() == []
    assert calls == [], "the resolver must not be reached at all without a carrier"
    assert "no rank-1 validation carrier" in capsys.readouterr().out


def test_chapter_20_pins_the_carriers_own_prediction_hash(tmp_path):
    # 中文说明
    # 规格和预测哈希必须取自同一基准。
    #
    # 将一个候选的规格配上另一个的哈希，会搜寻一个两者都不匹配的留出结果。在开始严格执行基准约束前，回退逻辑一度掩盖了这个实际错误。
    """The spec and the prediction hash come from the SAME carrier.

    Passing one candidate's spec alongside another's hash asks for a holdout matching neither.
    That was live until the pin became strict, masked by the unpinned fall-through.
    """
    calls: list = []
    carrier = {"spec": {"signal": {"method": "equal_weight_top_k"}}, "prediction_hash": "pred_val"}
    namespace = _ch20_namespace(tmp_path, carrier=carrier, calls=calls)
    query_holdout_rows = _ch20("query_holdout_rows", namespace)

    rows = query_holdout_rows()

    assert len(calls) == 1
    assert calls[0]["prefer_prediction_hash"] == "pred_val"
    assert calls[0]["spec"] is carrier["spec"]
    assert [row["holdout_backtest_hash"] for row in rows] == ["bt_ho"]


def test_chapter_20_reports_a_refusal_rather_than_dropping_the_case_study(tmp_path, capsys):
    # 中文说明
    # 应逐案例拒绝，并打印原因。
    #
    # 若留出表悄悄缺少某案例，读者可能误以为尚未运行，而不知是存在歧义有待解决。
    """A refusal is per case study and it is printed.

    A case study silently missing from the holdout table looks like unrun work, which is how a
    resolver refusal would be read as a scheduling problem instead of an ambiguity to settle.
    """
    calls: list = []
    carrier = {"spec": {}, "prediction_hash": "pred_val"}
    namespace = _ch20_namespace(tmp_path, carrier=carrier, calls=calls)

    def _refuse(cs, leader_label, strategy_spec=None, *, prefer_prediction_hash=None):
        raise ValueError("two candidates survive")

    namespace["_holdout_lineage_for"] = _refuse
    query_holdout_rows = _ch20("query_holdout_rows", namespace)

    assert query_holdout_rows() == []
    assert "two candidates survive" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------
# 配置名称并非其唯一标识。
#
# SQL 能按模型族、config_name、标签和检查点筛选，但不同代会复用这四个值，特征更改后重拟合也一样。现有登记库实测，fx_pairs 有 144 个配置组横跨多个特征产物版本，etfs 有 10 个。因此只按四项粗筛，可能让使用已退役特征拟合的留出运行成为唯一“匹配”，却被当成本基准的结果报告。
#
# `is_refit_of` 通过核对重拟合时不允许变化的全部规格字段来消除这个漏洞。
# ---------------------------------------------------------------------------------------


def _spec(model_based: str, *, split: str = "holdout", max_depth: int = 6) -> str:
    # 中文说明
    # 含有用于判断两次运行是否属于相同拟合的各项字段的训练规格。
    """A training spec with the fields that decide whether two runs are the same fit."""
    return json.dumps(
        {
            "computation": {
                "cv": {"split": split, "folds": [{"fold": 1}]},
                "feature_artifacts": {"model_based": {"sha256": model_based}},
                "feature_names": ["ret_5d", "vol_21d"],
                "model": {
                    "class": "lightgbm.Booster",
                    "max_depth": max_depth,
                    # 以折号为键，而重拟合会重新编号，故不应比较这个键。
                    "effective_params_by_fold": {"1": {"seed": 42}},
                },
            }
        }
    )


CURRENT = "aaaa" * 16
SUPERSEDED = "bbbb" * 16


def _macro_spec(
    *,
    split: str = "holdout",
    series: tuple[str, ...] = ("DGS10", "VIXCLS"),
    fold_digest: str = "sha256:" + "cccc" * 16,
) -> str:
    # 中文说明
    # 带宏观背景的规格，仅 `latent_factors/sdf` 有此结构。
    #
    # 此处检验六个字段中的两个。`resolved_fold_digest` 由 `_resolved_macro_digest` 按折集合计算，因此正确的重拟合也会改变它。`series` 则是宏观配置，若重拟合改变这一项，就属于不同规格。
    """A spec carrying a macro context, which only `latent_factors/sdf` does.

    Two of its six fields are what this exercises. `resolved_fold_digest` is computed over the
    fold set by `_resolved_macro_digest`, so a correct refit always moves it. `series` is the
    macro configuration and a refit that moved it would be a different specification.
    """
    return json.dumps(
        {
            "computation": {
                "cv": {"split": split, "folds": [{"fold": 1}]},
                "feature_artifacts": {"model_based": {"sha256": CURRENT}},
                "feature_names": ["ret_5d", "vol_21d"],
                "macro_context": {
                    "version": 2,
                    "series": list(series),
                    "policy": "as_of",
                    "alignment": "daily",
                    "availability_lag_days": 1,
                    "resolved_fold_digest": fold_digest,
                },
            }
        }
    )


def test_a_refit_differs_from_its_validation_run_only_in_the_fold_geometry() -> None:
    # 中文说明
    # 确认正确的重拟合可以通过，防止一概拒绝的实现也满足测试。
    """The positive case, or the check would be satisfied by rejecting everything."""
    from case_studies.utils.strategy_analysis import is_refit_of

    assert is_refit_of(_spec(CURRENT), _spec(CURRENT, split="validation"))


def test_a_holdout_on_a_superseded_feature_generation_is_not_a_refit() -> None:
    # 中文说明
    # 本测试要捕获的缺陷：相同的四列，底层特征却不同。
    """The defect this exists for: same four columns, different features underneath."""
    from case_studies.utils.strategy_analysis import is_refit_of

    assert not is_refit_of(_spec(SUPERSEDED), _spec(CURRENT, split="validation"))


def test_differing_hyperparameters_are_not_a_refit_either() -> None:
    # 中文说明
    # 除产物外，也要检查模型。模型已改变，就不能称作原运行的重拟合。
    """Not only the artifacts. A holdout that changes the model is not a refit of what ran."""
    from case_studies.utils.strategy_analysis import is_refit_of

    assert not is_refit_of(_spec(CURRENT, max_depth=9), _spec(CURRENT, split="validation"))


def test_a_run_with_no_specification_is_not_a_refit() -> None:
    # 中文说明
    # 若无法证明属于同一谱系，留出评估不应自行假定。
    """It cannot be shown to be one, and the holdout lineage is not a place to assume."""
    from case_studies.utils.strategy_analysis import is_refit_of

    assert not is_refit_of(None, _spec(CURRENT, split="validation"))
    assert not is_refit_of(_spec(CURRENT), None)


def test_the_pinned_carrier_rejects_a_stale_generation_sharing_its_name(
    monkeypatch, tmp_path
) -> None:
    # 中文说明
    # 通过读者实际依赖的解析器进行端到端测试。
    #
    # 两个留出回测的模型族、config_name、标签和检查点相同，均通过 SQL 初筛。其中一个在当前发布的特征产物上拟合，另一个在退役版本上拟合。指定基准后必须只返回前者，后者连歧义计数都不能进入。
    """End to end through the resolver, which is where it would reach a reader.

    Two holdout backtests, same family, config_name, label and checkpoint - so both survive the
    SQL filter. One was fitted on the feature artifact the study publishes, the other on the
    generation it retired. Pinning the carrier must return the first and never the second, and
    the second must not even count towards ambiguity.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("p1", "t1", "cfg", "b1", 0.4, _spec(CURRENT)),
            ("p2", "t2", "cfg", "b2", 9.9, _spec(SUPERSEDED)),
        ],
    )
    _install(monkeypatch, case_dir)
    # 基准就是 p1 自身的配置，记录为它入选时的验证拟合。
    monkeypatch.setattr(
        paired_metrics,
        "is_refit_of",
        lambda holdout, _carrier: __import__(
            "case_studies.utils.strategy_analysis", fromlist=["is_refit_of"]
        ).is_refit_of(holdout, _spec(CURRENT, split="validation")),
    )

    resolved = _lineage(prefer_prediction_hash="p1")

    assert resolved is not None, "the carrier's own holdout must still resolve"
    assert resolved["backtest_hash"] == "b1"
    # 9.9 是较高的夏普比率，但该项根本不合资格，既不能返回，也不能让查询因歧义报错。
    assert resolved["backtest_hash"] != "b2"


# ---------------------------------------------------------------------------------------
# 宏观背景中三个由折推导的字段，原先只豁免了其中两个。
#
# `_resolved_macro_digest` 遍历 `case.splits`，对各折实际看到的宏观值计算哈希。留出重拟合本来就采用不同的折集合，因此正确拟合也会得到不同摘要。比较该摘要会让所有 `latent_factors/sdf` 留出结果均无法满足 `is_refit_of`。cme_futures 的 `723a305604bb` 首先触发此检查，尽管其特征产物、特征名称及标签产物与验证运行完全相同，也仅因这个字段被拒绝。
#
# 两个方向都要断言。如果豁免错误地扩大到整个 `macro_context`，而非特定子字段，单侧测试也会通过，却不再核查整个宏观配置。
# ---------------------------------------------------------------------------------------


def test_a_refit_may_move_the_resolved_fold_digest() -> None:
    # 中文说明
    # 留出期推导逻辑必须重新计算的字段。
    """The field the holdout deriver is required to recompute."""
    from case_studies.utils.strategy_analysis import is_refit_of

    assert is_refit_of(
        _macro_spec(fold_digest="sha256:" + "dddd" * 16),
        _macro_spec(split="validation"),
    )


def test_a_refit_may_not_move_the_macro_series() -> None:
    # 中文说明
    # 反面检验确保只豁免特定子字段。
    #
    # 与上面的测试相同，但检查范围向外多一层字段。若豁免扩大至整个 `macro_context`，此处就会报错，避免误将用另一宏观面板拟合的留出结果归于当前基准。
    """The negative half, and what keeps the exemption at the subfield.

    Same shape as the test above and one field further out. If the exemption is ever widened
    to `macro_context`, this is what goes red rather than a holdout fitted against a different
    macro panel being accepted as the carrier's.
    """
    from case_studies.utils.strategy_analysis import is_refit_of

    assert not is_refit_of(
        _macro_spec(series=("DGS10", "VIXCLS", "T10Y2Y")),
        _macro_spec(split="validation"),
    )


def test_every_declared_fold_derived_field_is_exempt() -> None:
    # 中文说明
    # 字段声明与豁免规则应共享同一来源，避免再度偏离。
    #
    # 原缺陷源于两份清单：`FOLD_DERIVED_FIELDS` 声明留出重拟合须重算三个字段，比较却只跳过两个。测试直接遍历声明本身，若日后加入第四项，当天便会自动覆盖；若比较又改回手工维护名单，本测试会先失败，不用等某次留出运行先触及问题。
    """The declaration and the exemption are one thing, so they cannot drift apart again.

    The defect was two lists: `FOLD_DERIVED_FIELDS` named three fields a holdout refit must
    recompute, and the comparison skipped two of them. This walks the declaration itself, so a
    fourth entry added to it is covered on the day it is added, and reverting the comparison to
    a hand-kept list fails here rather than at whichever holdout reaches the check first.
    """
    from case_studies.research.holdout import FOLD_DERIVED_FIELDS
    from case_studies.utils.strategy_analysis import is_refit_of

    for container, field in FOLD_DERIVED_FIELDS:
        base = {
            "cv": {"split": "validation", "folds": [{"fold": 1}]},
            "feature_names": ["ret_5d"],
            "model": {"class": "lightgbm.Booster"},
            "macro_context": {"series": ["DGS10"]},
        }
        moved = json.loads(json.dumps(base))
        if container == "computation":
            base[field] = "validation-value"
            moved[field] = "holdout-value"
        else:
            base[container][field] = "validation-value"
            moved[container][field] = "holdout-value"
        assert is_refit_of(json.dumps({"computation": moved}), json.dumps({"computation": base})), (
            f"{container}.{field} is declared fold-derived but is still compared"
        )
