# 中文说明
# 策略载体从其生成方仍在发布的那一代中选取。
#
# 已被取代的回测依然完整，在其模式版本下也依然是 ``current``，
# 因此仍会参与排名。``identity_status`` 只表明注册库能识别这条记录，并不表示
# 案例研究发布的就是这条记录。哪些记录仍在发布由集合谱系记载，
# 这里的 ``resolve_canonical_rank1_lineage`` 查阅的正是该谱系。
#
# 这些测试规定了两种行为，其中第二种一旦出错，很难察觉。
# 一条已退役的记录即使排名更高，也必须让位于仍有效的记录；如果参与排名的记录
# *全部*已退役，就必须拒绝选择，不能回退。因为回退会返回一个案例研究并未发布的
# 策略载体，而下游无法识别这一点。
"""The carrier is chosen from the generation its producer still publishes.

A superseded backtest is still complete and still ``current`` under its schema version,
so it still ranks: ``identity_status`` says the registry understands the row, not that
the row is the one its case study publishes. That is recorded in the population lineage
instead, which is what ``resolve_canonical_rank1_lineage`` consults here.

Two behaviours are pinned, and the second is the one that would not announce itself.
A retired row must lose to a live row it outranks, and a field in which *every* ranked
row is retired must refuse rather than fall back - because falling back returns a
carrier the case study does not publish, and nothing downstream can tell.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import strategy_analysis

FIXTURE_CASE_STUDY = "fixture_case_study"


def _registry(path: Path, rows: list[tuple[str, str, str, float]]) -> None:
    # 中文说明
    # 一个可供规范解析器从中选择的注册库。
    #
    # 每行的格式为 ``(backtest_hash, prediction_hash, stage, sharpe)``。每个列出的预测
    # 哈希值都有各自的训练运行和预测集，因此让一代预测退役
    # 不会影响另一代的记录。
    """A registry the canonical resolver can select from.

    Each row is ``(backtest_hash, prediction_hash, stage, sharpe)``. Every prediction
    hash named gets its own training run and prediction set, so retiring one prediction
    generation does not disturb another's rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, config_name TEXT, family TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_value TEXT, checkpoint_kind TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT, spec_json TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, max_drawdown REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_n_days REAL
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
        for prediction_hash in sorted({prediction for _, prediction, _, _ in rows}):
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, 'owner_config', 'gbm', 'fwd_ret_1m', NULL)",
                (training_hash,),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', NULL, NULL)",
                (prediction_hash, training_hash),
            )
            db.execute(
                "INSERT INTO fold_metrics (prediction_hash, ic) VALUES (?, 0.02)",
                (prediction_hash,),
            )
            db.execute("INSERT INTO prediction_metrics VALUES (?, 0.02, 250)", (prediction_hash,))
        for backtest_hash, prediction_hash, stage, sharpe in rows:
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, ?, ?)",
                (backtest_hash, prediction_hash, stage, '{"strategy": {"signal": {}}}'),
            )
            db.execute("INSERT INTO backtest_metrics VALUES (?, ?, -0.20)", (backtest_hash, sharpe))


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        "utils.paths.get_case_study_dir", lambda case_study, **_: tmp_path / case_study
    )
    return tmp_path / FIXTURE_CASE_STUDY


def _supersede(case_dir: Path, *, backtests=None, predictions=None) -> None:
    # 中文说明
    # 写入谱系，将一部分成员退役，并发布其余成员。
    #
    # 每种成员类型都有两代：第一代列出已退役的成员，第二代
    # 取代第一代，列出案例研究当前发布的成员。这里将谱系写入注册库，
    # 而不直接修改读取程序，因为解析器要确定的是*成员资格*，
    # 即当前有效的集合仍列有哪些标识。只有真实的谱系才能回答这个问题。
    # 如果注册库中没有任何集合，就没有声明任何成员关系，
    # 此时直接采用原有排名。
    """Write the lineage that retires some members and publishes the rest.

    Two generations per member kind: the first lists what is retired, the second
    supersedes it and lists what the case study now publishes. Written into the registry
    rather than patched into the reader, because the resolver asks the *membership*
    question - which identities does a population in force still list - and only a real
    lineage answers it. A registry with no populations declares no membership at all, and
    there the ranking stands as it is.
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        for member_kind, generations in (
            ("backtest", backtests),
            ("prediction", predictions),
        ):
            if generations is None:
                continue
            retired, published = generations
            db.execute(
                "INSERT INTO official_populations VALUES (?, ?, ?, NULL)",
                (f"{member_kind}_gen1", f"fixture-{member_kind}s", member_kind),
            )
            db.execute(
                "INSERT INTO official_populations VALUES (?, ?, ?, ?)",
                (
                    f"{member_kind}_gen2",
                    f"fixture-{member_kind}s",
                    member_kind,
                    f"{member_kind}_gen1",
                ),
            )
            db.executemany(
                "INSERT INTO official_population_members VALUES (?, ?)",
                [(f"{member_kind}_gen1", member) for member in sorted(retired)]
                + [(f"{member_kind}_gen2", member) for member in sorted(published)],
            )


def test_a_retired_backtest_loses_to_the_live_row_it_outranks(
    case_dir: Path,
) -> None:
    # 中文说明
    # 单看排名会选中 ``retired_run``；正是谱系信息使它让位。
    """Rank alone would take ``retired_run``; the lineage is what demotes it."""
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("retired_run", "pred_old", "allocation", 2.40),
            ("live_run", "pred_new", "allocation", 1.10),
        ],
    )
    _supersede(case_dir, backtests=({"retired_run"}, {"live_run"}))

    assert (
        strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)["val_backtest_hash"]
        == "live_run"
    )


def test_a_retired_prediction_demotes_the_backtests_that_read_it(
    case_dir: Path,
) -> None:
    # 中文说明
    # 容易被忽略的预测端。
    #
    # 如果重新拟合后所有数值都不变，完全相同的预测就会以新标识重新发布，
    # 因此新旧回测的夏普比率连最后一位都相同，
    # ORDER BY 可能返回其中任意一个。这里有意设置并列：如果不过滤
    # 预测记录，这个测试选中哪个回测就取决于运气，而非谱系。
    """The side that hides.

    A refit that changes no numbers republishes identical predictions under a new
    identity, so the old and new backtests carry the same Sharpe to the last digit and
    the ORDER BY returns whichever it likes. The tie is deliberate here: with the
    prediction side unfiltered this test picks a winner by luck rather than by lineage.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("a_retired_run", "pred_old", "allocation", 1.75),
            ("b_live_run", "pred_new", "allocation", 1.75),
        ],
    )
    _supersede(case_dir, predictions=({"pred_old"}, {"pred_new"}))

    resolved = strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)
    assert resolved["val_backtest_hash"] == "b_live_run"
    assert resolved["val_prediction_hash"] == "pred_new"


def test_an_all_retired_field_refuses_rather_than_returning_a_retired_carrier(
    case_dir: Path,
) -> None:
    # 中文说明
    # 一种不会自行显露的故障模式。
    #
    # 所有候选项都属于已经重建的一代，没有任何候选项以仍有效的名称
    # 重新登记。这个案例研究当前没有发布任何配置，因此无论选出哪个配置，
    # 都不是它发布的，而返回的哈希值在下游看来与有效选择
    # 完全一样。拒绝选择时，错误消息会说明有多少条记录参与了排名。
    """The failure mode that would not announce itself.

    Every candidate belongs to a rebuilt generation and nothing was re-registered under
    a name still in force. There is no configuration this case study publishes, so any
    answer would be one it does not publish - and a returned hash reads downstream
    exactly like a valid selection. The refusal names how many rows were ranked.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("retired_alloc", "pred_old", "allocation", 2.40),
            ("retired_signal", "pred_old", "signal", 1.10),
        ],
    )
    _supersede(
        case_dir,
        backtests=({"retired_alloc", "retired_signal"}, {"a_backtest_from_another_label"}),
    )

    with pytest.raises(RuntimeError, match="superseded generation"):
        strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)


def test_an_empty_lineage_retires_nothing(case_dir: Path) -> None:
    # 中文说明
    # 从未用新集合取代过旧集合的案例研究，只按排名选择。
    """A case study that has never superseded a population selects on rank alone."""
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("top_run", "pred_only", "allocation", 2.40),
            ("second_run", "pred_only", "signal", 1.10),
        ],
    )

    assert (
        strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)["val_backtest_hash"]
        == "top_run"
    )
