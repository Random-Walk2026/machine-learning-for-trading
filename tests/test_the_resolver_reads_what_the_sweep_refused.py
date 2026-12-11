# 中文说明
# 批量扫描与负责选定案例研究所用预测集的解析器依据同一次测量判断预测集是否可用。
#
# `prediction_members_in_force` 逐一对照各成员可用的特征面板检查覆盖率，并剔除覆盖不足的成员。`selectable_validation_candidates` 原本无法作出同样的判断：`full_coverage_prediction_sql` 统计的是决策日数，即使某个模型族每天只对资产池中的一半资产评分，统计出的天数也完全相同，实际参与排名的横截面却更窄。因此，两套规则中解析器的规则较宽松，批量扫描拒绝回测的预测集仍可能被选为案例研究的预测集。在 nasdaq100_microstructure 上的实测就发现，固定标签后，选中的是一个覆盖率为 67.4%、IC 为 -0.00125 的预测集。
#
# 如果在解析器内重新计算覆盖率，每个策略分析笔记本都要再承担一次批量扫描的启动开销，而且两套实现是否一致仍只能靠人工检查。此前的分歧正是这样产生的。批量扫描记录测量结果，解析器直接读取该记录。
"""The sweep and the carrier resolver answer "admissible" from one measurement.

`prediction_members_in_force` charges every member against the feature panel it was
offered and drops the ones that fall short. `selectable_validation_candidates` could not
ask that question: `full_coverage_prediction_sql` counts decision days, and a family that
scores every day for half the universe ties the day count while ranking a narrower
cross-section. So the resolver was the looser of the two rules, and a prediction the sweep
refused to backtest could still carry the case study - measured on
nasdaq100_microstructure, where pinning the label made the carrier a 67.4%-coverage set
with an IC of -0.00125.

Recomputing the check inside the resolver would pay the sweep's startup cost once per
strategy-analysis notebook and leave two implementations agreeing by inspection, which is
the arrangement that produced the divergence. The sweep records what it measured; the
resolver reads it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import strategy_analysis
from case_studies.utils.notebook_contracts import (
    predictions_the_sweep_refused,
    record_prediction_admissibility,
)

CASE_STUDY = "fixture_case_study"
SHORTFALL = "covered 67.4% of the cross-section its feature panels offered"


def _registry(case_dir: Path, rows: list[tuple[str, str, float]]) -> None:
    # 中文说明
    # 每一行都是 ``(backtest_hash, prediction_hash, sharpe)``，所有行均可供选择。
    """Each row is ``(backtest_hash, prediction_hash, sharpe)``, all selectable."""
    db_path = case_dir / "run_log" / "registry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_kind TEXT, checkpoint_value INTEGER
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_n_days REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT, spec_json TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, max_drawdown REAL
            );
            """
        )
        for backtest_hash, prediction_hash, sharpe in rows:
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT OR IGNORE INTO training_runs VALUES (?,'gbm',?, 'fwd_ret_5d', NULL)",
                (training_hash, f"config_{prediction_hash}"),
            )
            db.execute(
                "INSERT OR IGNORE INTO prediction_sets VALUES (?,?, 'validation', NULL, NULL)",
                (prediction_hash, training_hash),
            )
            db.execute(
                "INSERT OR IGNORE INTO prediction_metrics VALUES (?, 0.02, 250)",
                (prediction_hash,),
            )
            db.execute(
                "INSERT OR IGNORE INTO fold_metrics VALUES (?, 0.02, 0.3)", (prediction_hash,)
            )
            db.execute(
                "INSERT INTO backtest_runs VALUES (?,?, 'signal', ?)",
                (backtest_hash, prediction_hash, '{"strategy": {"signal": {}}}'),
            )
            db.execute("INSERT INTO backtest_metrics VALUES (?,?, -0.2)", (backtest_hash, sharpe))


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    case_dir = tmp_path / CASE_STUDY
    _registry(case_dir, [("bt_short", "pred_short", 2.4), ("bt_whole", "pred_whole", 1.1)])
    monkeypatch.setattr("utils.paths.get_case_study_dir", lambda cs, **_: tmp_path / cs)
    return case_dir


class TestTheRecord:
    def test_a_dropped_member_is_written_with_its_reason(self, case_dir: Path) -> None:
        record_prediction_admissibility(
            case_dir, admitted=["pred_whole"], short={"pred_short": SHORTFALL}
        )

        assert predictions_the_sweep_refused(case_dir) == {"pred_short": SHORTFALL}

    def test_an_admitted_member_is_not_reported_as_refused(self, case_dir: Path) -> None:
        record_prediction_admissibility(case_dir, admitted=["pred_whole"], short={})

        assert predictions_the_sweep_refused(case_dir) == {}

    def test_a_later_sweep_replaces_the_earlier_answer(self, case_dir: Path) -> None:
        # 中文说明
        # 覆盖率是产物自身的属性，因此如果重新拟合修复了覆盖不足的问题，就必须清除先前的拒绝记录。
        """Coverage is a property of the artifact, so a refit that fixes it must clear it."""
        record_prediction_admissibility(case_dir, admitted=[], short={"pred_short": SHORTFALL})
        record_prediction_admissibility(case_dir, admitted=["pred_short"], short={})

        assert predictions_the_sweep_refused(case_dir) == {}

    def test_a_registry_with_no_table_reports_nothing_refused(self, case_dir: Path) -> None:
        # 中文说明
        # 绝不能解读为“全部被拒绝”：这份登记库是在该表创建之前扫描的。
        """Never "everything is refused": that is a registry swept before the table existed."""
        assert predictions_the_sweep_refused(case_dir) == {}

    def test_a_read_only_registry_reports_rather_than_raising(
        self, case_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # 读者的本地克隆只是在记录扫描结果，不能因为写不进记录就让扫描失败。
        """A reader's clone must not fail the sweep it is only recording the result of."""
        db_path = case_dir / "run_log" / "registry.db"
        db_path.chmod(0o444)
        try:
            notes = record_prediction_admissibility(
                case_dir, admitted=["pred_whole"], short={"pred_short": SHORTFALL}
            )
        finally:
            db_path.chmod(0o644)

        assert notes and "was not recorded" in notes[0]


class TestTheResolverReadsIt:
    def test_a_refused_prediction_does_not_carry_the_case_study(self, case_dir: Path) -> None:
        # 中文说明
        # 这就是纳斯达克案例中的情形：该预测集的夏普比率胜出，批量扫描却拒绝对它进行回测。
        """The nasdaq shape: it wins on Sharpe and the sweep will not backtest it."""
        record_prediction_admissibility(
            case_dir, admitted=["pred_whole"], short={"pred_short": SHORTFALL}
        )

        candidates = strategy_analysis.selectable_validation_candidates(CASE_STUDY)

        assert [row["prediction_hash"] for row in candidates] == ["pred_whole"]

    def test_without_a_record_the_same_registry_ranks_both(self, case_dir: Path) -> None:
        # 中文说明
        # 对照用例。没有进行测量，因此不会剔除任何候选项，候选池保持原样。
        """The control. Nothing measured, so nothing is dropped and the pool is unchanged."""
        candidates = strategy_analysis.selectable_validation_candidates(CASE_STUDY)

        assert [row["prediction_hash"] for row in candidates] == ["pred_short", "pred_whole"]

    def test_a_member_recorded_admitted_still_ranks(self, case_dir: Path) -> None:
        # 中文说明
        # 只有明确记录了拒绝才会剔除候选项，无须再以获准记录作为第二道筛选条件。
        """Only a positive refusal removes anything; admission is not a second gate."""
        record_prediction_admissibility(case_dir, admitted=["pred_short", "pred_whole"], short={})

        candidates = strategy_analysis.selectable_validation_candidates(CASE_STUDY)

        assert [row["prediction_hash"] for row in candidates] == ["pred_short", "pred_whole"]

    def test_refusing_every_candidate_says_so_rather_than_returning_nothing(
        self, case_dir: Path
    ) -> None:
        # 中文说明
        # 候选池为空却不说明原因，会让人以为“这一阶段还没有运行”。
        """An empty pool with no reason reads as "the stage has not run"."""
        record_prediction_admissibility(
            case_dir,
            admitted=[],
            short={"pred_short": SHORTFALL, "pred_whole": SHORTFALL},
        )

        with pytest.raises(
            strategy_analysis.NoSelectableCandidates, match="the sweep measured and dropped"
        ):
            strategy_analysis.selectable_validation_candidates(CASE_STUDY)
