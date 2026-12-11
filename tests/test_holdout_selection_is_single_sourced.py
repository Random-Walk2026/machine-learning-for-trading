# 中文说明
# 选择哪个配置使用留出集，只有一套实现，因此不会得出两个答案。
#
# 每个案例研究只有一次使用留出集的机会，决定把这次机会给哪个配置的函数曾有两套实现：`20_strategy_synthesis/holdout.py::select_best_models` 逐阶段从 `BacktestExplorer.best` 构建自己的候选池，`case_studies/utils/strategy_analysis.py::resolve_canonical_rank1_lineage` 则用 SQL 构建候选池。有条注释要求两者保持一致。实际却不一致：前者接纳案例研究已发布的预测，后者接纳所有未被停用的预测，而且当夏普比率完全相同时，两种排序方式会选出不同的结果。
#
# 2026-09-07 在 `fx_pairs` 生产注册表中的实测结果表明，`deep_learning/tcn` 在 `fwd_ret_21d` 上有两次回测的夏普比率同为 0.2639142245820113，分别是资产配置阶段的 `9402978117e9` 和风险叠加阶段的 `56070f34dff1`。`select_best_models` 选了前者，解析器选了后者。同一个模型对应两份策略规格，而 `select_holdout_self_backtest` 按规格精确匹配，因此这一分歧决定了哪个策略会用掉留出集的这次机会。
#
# 重复实现已移除。第 20 章停止生成留出集后，`20_strategy_synthesis/holdout.py` 随即删除，只剩 `resolve_canonical_rank1_lineage` 这一条路径。这里的测试因此不再检验两套实现是否一致，而是锁定决定哪个配置使用留出集的一组规则：如何打破平局、如何按声明限制标签、如何认定已发布集合的成员、如何按共同覆盖的时点重新排名、如何设定覆盖门槛，以及何时拒绝选择。这些都是现存路径应具备的行为。只要它不再执行其中一条规则，对应的测试就会失败。
"""Holdout selection has one implementation, so it cannot answer two ways.

The function that decides which configuration receives the case study's single holdout
use existed twice: `20_strategy_synthesis/holdout.py::select_best_models` built its own
pool out of `BacktestExplorer.best` per stage, and
`case_studies/utils/strategy_analysis.py::resolve_canonical_rank1_lineage` built one in
SQL. A comment said to keep them in sync. They were not in sync: the first admitted a
prediction its case study publishes, the second admitted any prediction nobody had
retired, and the two orderings broke an exact Sharpe tie differently.

Measured on the `fx_pairs` production registry 2026-09-07: `deep_learning/tcn` on
`fwd_ret_21d` carries two backtests tied at Sharpe 0.2639142245820113 - `9402978117e9` at
the allocation stage and `56070f34dff1` at the risk overlay - and `select_best_models`
answered the first while the resolver answered the second. Two strategy specifications for
one model, and `select_holdout_self_backtest` matches the specification exactly, so the
disagreement decided which strategy spent the holdout.

The duplicate is gone. `20_strategy_synthesis/holdout.py` was deleted once Chapter 20
stopped generating holdouts, and `resolve_canonical_rank1_lineage` is the only path left,
so what is pinned here is no longer an agreement between two implementations. It is the
set of rules that decides which configuration spends the holdout: the tie-break, the
declared label restriction, publication membership, the common-support re-ranking, the
coverage bar, and the refusal. Each is a property of the surviving path and each of these
tests fails if that path stops applying it.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

import case_studies.utils.uncertainty as uncertainty
from case_studies.utils import strategy_analysis

CASE_STUDY = "fixture_case_study"

_SIGNAL_ONLY = json.dumps({"strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 10}}})
_WITH_ALLOCATION = json.dumps(
    {
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 10},
            "allocation": {"method": "mvo_ledoit_wolf", "lookback": 63},
        }
    }
)


def _registry(
    path: Path,
    rows: list[tuple[str, str, str, float, str]],
    *,
    published: list[str] | None = None,
) -> None:
    # 中文说明
    # 构造一个注册表，供两条选择路径对其中的记录排序。
    #
    # 每行的格式为 ``(backtest_hash, prediction_hash, stage, sharpe, spec_json)``。列出的每个预测哈希值都有各自的训练运行记录、预测集和指标行，且 ``ic_n_days`` 相同，因此全部满足完整覆盖门槛。如果给出 ``published``，它就表示案例研究声明的预测集合，即案例研究认可的那些成员。这些成员以同一名称下的同一个版本写入。
    """A registry both selection paths can rank.

    Each row is ``(backtest_hash, prediction_hash, stage, sharpe, spec_json)``. Every
    prediction hash named gets its own training run, prediction set and metrics row, at
    identical ``ic_n_days`` so the full-coverage bar admits all of them. ``published``, when
    given, is the prediction population the case study declares - the members it stands
    behind - written as one generation under one name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_value REAL, checkpoint_kind TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_mean_daily REAL,
                ic_ci_lo REAL, ic_ci_hi REAL, ic_n_days REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, spec_json TEXT, stage TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, cagr REAL, max_drawdown REAL,
                total_return REAL, volatility REAL, num_trades REAL
            );
            CREATE TABLE official_populations (
                population_hash TEXT PRIMARY KEY, name TEXT, member_kind TEXT,
                supersedes_hash TEXT
            );
            CREATE TABLE official_population_members (
                population_hash TEXT, member_hash TEXT
            );
            """
        )
        for prediction_hash in sorted({prediction for _, prediction, _, _, _ in rows}):
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, 'gbm', ?, 'fwd_ret_5d', '{}')",
                (training_hash, f"config_{prediction_hash}"),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', NULL, NULL)",
                (prediction_hash, training_hash),
            )
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, 0.02, 0.02, 0.0, 0.04, 250)",
                (prediction_hash,),
            )
            db.execute(
                "INSERT INTO fold_metrics (prediction_hash, ic) VALUES (?, 0.02)",
                (prediction_hash,),
            )
        for backtest_hash, prediction_hash, stage, sharpe, spec_json in rows:
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, ?, ?)",
                (backtest_hash, prediction_hash, spec_json, stage),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.2, 0.3, 0.1, 100)",
                (backtest_hash, sharpe),
            )
        if published is not None:
            db.execute(
                "INSERT INTO official_populations VALUES "
                "('pop_generation_1', 'fixture-predictions', 'prediction', NULL)"
            )
            db.executemany(
                "INSERT INTO official_population_members VALUES ('pop_generation_1', ?)",
                [(member,) for member in sorted(published)],
            )


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    resolve = lambda case_study, **_: tmp_path / case_study  # noqa: E731
    # `strategy_analysis` 在各函数内部导入此函数，因此对源模块打补丁就能让替换在这些函数中生效。
    monkeypatch.setattr("utils.paths.get_case_study_dir", resolve)
    return tmp_path / CASE_STUDY


def _selected(case_study: str) -> str:
    # 中文说明
    # 以验证集回测的哈希值表示选中用于留出集的配置。
    """The configuration the holdout selection names, as a validation backtest hash."""
    return strategy_analysis.resolve_canonical_rank1_lineage(case_study)["val_backtest_hash"]


def _selected_sharpe(case_study: str) -> float:
    # 中文说明
    # 选择过程为所选配置报告的夏普比率。
    """The Sharpe the selection reports for the configuration it named."""
    return strategy_analysis.resolve_canonical_rank1_lineage(case_study)["val_sharpe"]


def test_an_exact_sharpe_tie_resolves_to_the_specification_the_holdout_replays(
    case_dir: Path,
) -> None:
    # 中文说明
    # fx_pairs 的情形：两份规格，夏普比率相同，用一条规则打破平局。
    #
    # 平局时，只有信号的规格胜出，因为 `select_holdout_self_backtest` 重跑的就是这份规格，这样所选谱系的结果仍可与自身的留出集结果合并。已删除的实现逐阶段构建候选池，没有考虑这条规则，碰巧先访问哪个阶段，就把哪个阶段排在前面。`fx_pairs` 正是这样对同一次平局得出了两个答案。
    """The fx_pairs shape: two specifications, identical Sharpe, one tie-break.

    Under a tie the signal-only specification wins, because that is the one
    `select_holdout_self_backtest` replays, so the selected lineage stays poolable with
    its own holdout. The deleted implementation built its pool stage by stage, knew
    nothing about that rule, and ordered on the stage it happened to visit first - which
    is how `fx_pairs` got two answers for one tie.
    """
    # 按最后一个排序键 `backtest_hash ASC` 排序时，`aa_allocation_row` 排在最前面，因此只有打破平局的规则才能把仅含信号的那一行排在它前面。把它命名为 `zz_` 时，无论是否应用这条规则，断言都会通过。
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("aa_allocation_row", "pred_b", "allocation", 2.0, _WITH_ALLOCATION),
            ("mm_signal_row", "pred_a", "signal", 2.0, _SIGNAL_ONLY),
        ],
    )

    selected = _selected(CASE_STUDY)
    assert selected == "mm_signal_row", (
        f"the holdout selection named {selected}; under an exact tie the specification "
        "the holdout replays is the one that wins"
    )


def test_a_declared_label_restriction_binds_the_holdout_selection(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 只在一处声明限制，选择时直接读取该声明。
    #
    # `LABEL_RESTRICTIONS` 列出哪些标签可以作为案例研究所注册策略的依据。sp500_options 的四个旧版诊断变体都经过一条将 5 日前瞻收益率当成单日收益率的路径，因此它们的夏普比率无法用于任何比较。这里直接在声明限制的 `strategy_analysis` 上打补丁。过去声明有两份，留出集选择器读到的是未经修改的那一份，导致案例研究声明的限制没有在决定哪个配置使用留出集时生效。
    """One declaration, and the selection reads it.

    `LABEL_RESTRICTIONS` names the labels eligible to anchor a case study's registered
    strategy - sp500_options' four legacy diagnostic variants went through a path that
    treats a 5d forward return as a daily one, so their Sharpes are not comparable with
    anything. The restriction is patched on `strategy_analysis` here, which is where it is
    declared; when the declaration existed twice, the holdout selector read the copy that
    was not edited, so a restriction the case study declared did not reach the selection
    that spends its holdout.
    """
    monkeypatch.setitem(strategy_analysis.LABEL_RESTRICTIONS, CASE_STUDY, frozenset({"fwd_ret_5d"}))
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("bt_restricted_out", "pred_other_label", "allocation", 9.0, _WITH_ALLOCATION),
            ("bt_eligible", "pred_eligible", "allocation", 1.0, _WITH_ALLOCATION),
        ],
    )
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        db.execute(
            "UPDATE training_runs SET label = 'fwd_ret_10d' WHERE training_hash = ?",
            ("train_pred_other_label",),
        )

    selected = _selected(CASE_STUDY)
    assert selected == "bt_eligible", (
        f"the holdout selection named {selected}, whose label the case study declared "
        "ineligible to anchor its strategy"
    )


def test_a_prediction_the_case_study_publishes_nothing_about_is_not_selectable(
    case_dir: Path,
) -> None:
    # 中文说明
    # 按成员资格纳入，而非按排除名单剔除。
    #
    # ``pred_experimental`` 排名高于所有其他预测，又不属于任何集合，因此也从未被停用：按排除名单筛选会让它入选，按成员名单筛选则不会。案例研究从未发布过的试验性拟合结果就是这样进入排名的，而让它进入留出集排名的代价更高。
    """Membership, not exclusion.

    ``pred_experimental`` outranks everything and no population lists it, so nobody
    retired it: an exclusion set admits it and a membership set does not. That is how an
    experimental fit a case study never published reaches a ranking, and reaching the
    holdout ranking is the expensive version.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("bt_experimental", "pred_experimental", "allocation", 9.0, _WITH_ALLOCATION),
            ("bt_published", "pred_published", "allocation", 1.0, _WITH_ALLOCATION),
        ],
        published=["pred_published"],
    )

    assert _selected(CASE_STUDY) == "bt_published", (
        "a prediction the case study publishes nothing about was selectable; the pool is "
        "the published population, not everything nobody retired"
    )


# 在整个区间内，普通配置策略表现较好，但在两个候选策略共同覆盖的区间内，它表现较差：它表现最好的十个交易日，恰好是共形配置策略没有持仓的日子。因此，两种算法得出的排名不同，从返回的候选策略就能看出实际采用了哪种排名。
_SESSIONS = [dt.datetime(2024, 1, 1) + dt.timedelta(days=i) for i in range(40)]
_PLAIN_RETURNS = [0.05] * 10 + [0.02, -0.01] * 15
_CONFORMAL_RETURNS = [0.03, 0.01] * 15
_CONFORMAL_SPEC = json.dumps(
    {
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 10},
            "allocation": {
                "method": "conformal_weighted",
                "calibration_version": "walk_forward_v3",
            },
        }
    }
)


def _daily_returns(case_dir: Path, backtest_hash: str, values: list[float]) -> None:
    out = case_dir / "run_log" / "backtest" / backtest_hash
    out.mkdir(parents=True)
    pl.DataFrame(
        {"timestamp": _SESSIONS[len(_SESSIONS) - len(values) :], "returns": values}
    ).write_parquet(out / "daily_returns.parquet")


def test_the_common_support_re_ranking_orders_the_field_the_selection_reads(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 候选策略中有共形配置策略时，所有候选策略都要重新排序，选择时必须读取新顺序。
    #
    # 共形配置策略在完成校准前不持有任何头寸，并将预热期的收益率记为严格的零。因此，使用全区间夏普比率与其他各候选策略比较时，实际比较的是不同的样本。为此，解析器只使用所有候选策略都有估值的时间戳，对全体候选策略重新排名。测试数据特意让两种排名产生不同结果：`bt_plain` 已存储的夏普比率较高，但在两个策略都有估值的三十个交易日内落败。因此，如果选择时读取已存储的夏普比率，就会返回另一个候选策略，测试也会失败。
    #
    # 重新排名改变了整个顺序，而不仅是第一名，因此必须对全体候选策略进行排名：在为留出集重新训练时，如果第 1 名重新拟合后出现退化，就会退回到第 2 名。如果第 2 名和第 1 名采用不同的排序标准，那么这个第 2 名就算不上任何排名的亚军。
    """A conformal candidate re-orders the field, and the selection must read that order.

    A conformal allocator holds nothing until it is calibrated and books the warm-up as
    returns of exactly zero, so a whole-span Sharpe compares it against a different sample
    from every other candidate. The resolver answers that by re-ranking the field on the
    timestamps every candidate prices. The fixture is built so the two rankings disagree:
    `bt_plain` stores the higher Sharpe and loses over the thirty sessions both price, so
    a selection reading stored Sharpe returns a different candidate and this test fails.

    It changes the order and not only the winner, which is why it belongs to the field: the
    holdout retrain falls back to rank-2 when rank-1's refit degenerates, and a rank-2
    ordered by a criterion the rank-1 was not is not the runner-up of anything.
    """
    monkeypatch.setattr(uncertainty, "periods_per_year_from_setup", lambda cs: 365)
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("bt_plain", "pred_plain", "allocation", 9.0, _WITH_ALLOCATION),
            ("bt_conformal", "pred_conformal", "allocation", 1.0, _CONFORMAL_SPEC),
        ],
    )
    _daily_returns(case_dir, "bt_plain", _PLAIN_RETURNS)
    _daily_returns(case_dir, "bt_conformal", _CONFORMAL_RETURNS)

    selected = _selected(CASE_STUDY)
    assert selected == "bt_conformal", (
        f"the holdout selection named {selected}, which is the stored-Sharpe answer; the "
        "field was re-ranked on common support and the selection read the order from "
        "before that"
    )

    # 为所选策略报告的数值也必须是选中它时所依据的数值。已存储的夏普比率描述的是不同的样本，重新排名的目的正是避免用这一指标比较各候选策略。
    assert _selected_sharpe(CASE_STUDY) != 1.0, (
        "the selection reported the stored Sharpe of the row it named, not the "
        "common-support Sharpe it was selected on"
    )


def test_a_retired_prediction_cannot_raise_the_coverage_bar_over_the_live_ones(
    case_dir: Path,
) -> None:
    # 中文说明
    # 门槛取最大值，因此不具备资格的一行也可能决定门槛，使候选集合变空。
    #
    # 只有 `ic_n_days` 等于所属 `(split, family, label)` 组内最大值的记录才有可比性，因而会被保留。如果一项已停用的预测在更长的窗口上评分，它就会决定这个最大值。同一模型族、同一标签下所有仍有效的记录都会低于门槛，查询结果就会为空，此后再用 Python 按发布状态筛选也无记录可筛。必须在已发布的预测集合内取最大值，这正是 `full_coverage_prediction_sql` 的 `population_subquery` 的用途。
    """The bar is a maximum, so an ineligible row can set it and empty the field.

    Only rows whose `ic_n_days` equals the maximum for their `(split, family, label)` are
    comparable, and are kept. A retired prediction scored over a longer window sets that
    maximum, every live row for the same family and label falls below it, and the query
    returns nothing - so filtering publication in Python afterwards has nothing left to
    filter. The maximum has to be taken inside the published population, which is what
    `full_coverage_prediction_sql`'s `population_subquery` is for.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("bt_retired", "pred_retired", "allocation", 2.0, _WITH_ALLOCATION),
            ("bt_live", "pred_live", "allocation", 1.0, _WITH_ALLOCATION),
        ],
        published=["pred_live"],
    )
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        # 该行与仍有效的那一行属于同一模型族且标签相同，因此属于同一覆盖组；它的评分涵盖更多决策日期，因此其覆盖天数是组内最大值。
        db.execute(
            "UPDATE prediction_metrics SET ic_n_days = 300 WHERE prediction_hash = ?",
            ("pred_retired",),
        )
        db.execute(
            "UPDATE training_runs SET config_name = 'config_pred_live' WHERE training_hash = ?",
            ("train_pred_retired",),
        )

    assert _selected(CASE_STUDY) == "bt_live", (
        "a retired prediction set the coverage maximum for its group and emptied the "
        "field of live rows; the maximum has to be taken inside the published population"
    )


def test_an_empty_field_is_refused_rather_than_answered(case_dir: Path) -> None:
    # 中文说明
    # 没有合格候选项时应拒绝选择，不能给出第 1 名。
    #
    # 案例研究尚未运行验证阶段时，没有候选项可供排名。选择过程会抛出 `NoSelectableCandidates`，而不返回任何一行，因此调用方无法将未经选定的配置带入留出集。`NoSelectableCandidates` 是 `RuntimeError` 的子类。如果调用方想把“尚未运行”视为正常状态，就会显式捕获该异常，`tests/skip_blockers.py` 中 `blocker_unmet_reason` 的 `no_canonical_selection` 分支就是这样做的。
    #
    # 这里的注册表已经初始化，但内容为空。这里拒绝选择的原因与 `tests/test_common_support_trigger.py` 所检验的因破产而拒绝选择不同。
    """Nothing eligible is a refusal, not a rank-1.

    A case study whose validation stages have not run yet has no field to rank. The
    selection raises `NoSelectableCandidates` rather than returning a row, so a caller
    cannot carry an unselected configuration into the holdout. `NoSelectableCandidates`
    subclasses `RuntimeError`; a caller that wants to treat "not run yet" as a normal
    state catches it deliberately, which is what `blocker_unmet_reason`'s
    `no_canonical_selection` branch in `tests/skip_blockers.py` does.

    The registry here is initialised and empty, which is a different cause from the ruin
    refusal `tests/test_common_support_trigger.py` pins.
    """
    _registry(case_dir / "run_log" / "registry.db", [])

    with pytest.raises(strategy_analysis.NoSelectableCandidates):
        strategy_analysis.resolve_canonical_rank1_lineage(CASE_STUDY)
