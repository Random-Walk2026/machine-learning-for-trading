# 中文说明
# 筛选时被排除的预测集也不能进入最终发布的配对结果。
#
# ``degenerate_prediction_sql`` 规定了筛选规则：如果 LASSO 或 ElasticNet 在某一折上拟合时将所有
# 系数都收缩为零，那么它在该折上的预测就是常数，无法对样本排序。
# 将该折纳入计算得到的汇总 IC 存在偏差，不能视为模型的结果。这条规则涵盖两种情形：
# 当一折的所有预测值都相等时，存储的 IC 为 NULL；当预测值仅在显示精度下相等时，
# 存储的 IC 则有定义，但数值异常微小。
# ``selectable_validation_candidates`` 应用了这条规则，因此按此流程发布的配对主记录
# 不可能来自这类预测集。
#
# 第 20 章的配对结果是另一条发布路径，此前没有应用这一筛选条件。遍历回测覆盖
# 声明的全部候选项，而非仅覆盖入围项，因此注册表中确实有基于退化预测集的回测。
# 2026-09-14 在 us_equities_panel 上实测发现了四个这样的回测。
# ``paired_metrics`` 中的每项排名都会对注册表中现有的记录
# 按 ``sharpe`` 排序。
"""A prediction set that selection refuses cannot reach a published pair either.

``degenerate_prediction_sql`` states the rule: a LASSO or ElasticNet fit that shrinks every
coefficient to zero on a fold predicts a constant there, so that fold ranks nothing and the
pooled IC computed over it is biased rather than a model result. The rule has two limbs,
because an all-tied fold stores a NULL IC while one constant only to display precision stores
a defined, denormal one.
``selectable_validation_candidates`` applies it, so the published carrier structurally cannot
be one of these.

A chapter-20 pair is the other publication path and applied no such filter. The sweep
backtests the whole declared population rather than a shortlist, so the registry does hold
backtests standing on degenerate sets - measured on us_equities_panel on 2026-09-14, four of
them - and every ranking in ``paired_metrics`` sorts on ``sharpe`` over whatever the registry
holds.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils import paired_metrics

FIXTURE_CASE_STUDY = "fixture_case_study"
_SPEC = json.dumps({"strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 5}}})
_REFIT = json.dumps({"computation": {"cv": {"split": "holdout"}}})


def _registry(case_dir: Path) -> Path:
    db_path = case_dir / "run_log" / "registry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as db:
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
            """
        )
    return db_path


def _degenerate_fold(degenerate: bool | str) -> tuple[float | None, float]:
    # 中文说明
    # 第二折的 ``(ic, ic_std)``，按规则读取时所用的形式写入。
    #
    # ``degenerate_prediction_sql`` 涵盖两种情形，以前正是因为只测试第一种，
    # 才漏掉了这类缺陷：当一折的所有预测值都相等时，存储的 IC 为 NULL；
    # 当预测值在显示精度下相等，但并非逐位相同时，存储的 IC 有定义，却异常微小。
    # ``"denormal"`` 写入第二种情形，使筛选器的两种判定都得到检验。
    """The second fold's ``(ic, ic_std)``, written the way the rule reads it.

    ``degenerate_prediction_sql`` has two limbs and testing only the first is what let this
    class of defect stay invisible once before: a fold whose predictions all tie stores a NULL
    IC, while a fold constant to display precision but not bit-identical stores a defined,
    denormal one. ``"denormal"`` writes the second so the filter is pinned against both.
    """
    if degenerate == "denormal":
        return 1e-18, 1e-18
    return (None, 0.0) if degenerate else (0.02, 0.3)


def _candidate(case_dir: Path, name: str, *, sharpe: float, degenerate: bool | str = False) -> None:
    # 中文说明
    # 一个验证集候选项，在遍历查找配对主记录时可以找到其对应的留出集记录。
    #
    # 两边的模型族、配置和标签都相同，遍历时正是根据这三项查找匹配记录。
    # ``degenerate`` 用于写入导致验证集不符合条件的那一折：
    # True 表示 IC 为 NULL，``"denormal"`` 表示 IC 有定义但近乎为零；
    # 其他情况下各折均有正常评分。
    """One validation candidate with a holdout sibling the carrier walk can find.

    Both sides carry the same family, config and label, which is what the walk's probe
    matches on. ``degenerate`` writes the fold that makes the validation set inadmissible -
    True for the NULL-IC shape and ``"denormal"`` for the defined-but-vanishing one; the folds
    are otherwise scored.
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        for split, spec in (("validation", None), ("holdout", _REFIT)):
            training_hash = f"train_{name}_{split}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, 'linear', 'fwd_ret_1m', ?)",
                (training_hash, f"config_{name}", spec),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, ?, NULL, NULL)",
                (f"pred_{name}_{split}", training_hash, split),
            )
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, 'signal', ?)",
                (f"bt_{name}_{split}", f"pred_{name}_{split}", _SPEC),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, -0.2)", (f"bt_{name}_{split}", sharpe)
            )
        db.executemany(
            "INSERT INTO fold_metrics VALUES (?, ?, ?)",
            [
                (f"pred_{name}_validation", 0.03, 0.4),
                (f"pred_{name}_validation", *_degenerate_fold(degenerate)),
            ],
        )


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    case_dir = tmp_path / FIXTURE_CASE_STUDY
    _registry(case_dir)
    monkeypatch.setattr(paired_metrics, "get_case_study_dir", lambda cs, **_: case_dir)
    return case_dir


class _Explorer:
    # 中文说明
    # 与 ``BacktestExplorer.best`` 一样，返回该阶段在验证集上的记录。
    """Returns the validation rows for the stage, the way ``BacktestExplorer.best`` does."""

    def __init__(self, rows: list[tuple[str, str, float]]) -> None:
        self.rows = rows

    def best(self, *, stage: str, top_n: int, prediction_hashes=None) -> pl.DataFrame:
        if stage != "signal":
            return pl.DataFrame(schema={"backtest_hash": pl.Utf8})
        return pl.DataFrame(
            {
                "backtest_hash": [row[0] for row in self.rows],
                "prediction_hash": [row[1] for row in self.rows],
                "sharpe": [row[2] for row in self.rows],
                "family": ["linear"] * len(self.rows),
                "label": ["fwd_ret_1m"] * len(self.rows),
            }
        )


class TestTheFilterItself:
    def test_a_null_ic_fold_drops_its_prediction_set(self, case_dir: Path) -> None:
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        _candidate(case_dir, "clean", sharpe=0.5)
        cand = pl.DataFrame({"prediction_hash": ["pred_deg_validation", "pred_clean_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["prediction_hash"].to_list() == ["pred_clean_validation"]

    def test_a_fully_scored_field_is_returned_untouched(self, case_dir: Path) -> None:
        # 中文说明
        # 对照情形：所有 IC 均非 NULL，因此保留全部行及其原有顺序。
        """The control: no NULL IC anywhere, so nothing is dropped and no row is reordered."""
        _candidate(case_dir, "a", sharpe=0.9)
        _candidate(case_dir, "b", sharpe=0.5)
        cand = pl.DataFrame({"prediction_hash": ["pred_a_validation", "pred_b_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["prediction_hash"].to_list() == ["pred_a_validation", "pred_b_validation"]

    def test_a_frame_without_the_column_is_not_filtered(self, case_dir: Path) -> None:
        # 中文说明
        # 如果某阶段的数据帧不含 ``prediction_hash``，就无法依据该列进行判断。
        """A stage frame that does not carry ``prediction_hash`` cannot be judged on it."""
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        cand = pl.DataFrame({"backtest_hash": ["bt_deg_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["backtest_hash"].to_list() == ["bt_deg_validation"]

    def test_a_registry_with_no_fold_metrics_drops_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # 查询结果为空必须表示“没有退化的预测集”，绝不能表示“所有预测集都退化了”。
        """An empty answer must mean "nothing is degenerate", never "everything is"."""
        case_dir = tmp_path / "bare"
        (case_dir / "run_log").mkdir(parents=True)
        with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
            db.execute("CREATE TABLE prediction_sets (prediction_hash TEXT)")
        monkeypatch.setattr(paired_metrics, "get_case_study_dir", lambda cs, **_: case_dir)
        cand = pl.DataFrame({"prediction_hash": ["anything"]})

        assert paired_metrics._drop_degenerate_predictions("bare", cand)[
            "prediction_hash"
        ].to_list() == ["anything"]

    def test_a_denormal_ic_is_as_degenerate_as_a_null_one(self, case_dir: Path) -> None:
        # 中文说明
        # 这是规则涵盖的第二种情形，只检查 NULL 就会漏掉。
        """The second limb of the rule, which reading only for NULL would miss."""
        _candidate(case_dir, "deg", sharpe=0.9, degenerate="denormal")
        _candidate(case_dir, "clean", sharpe=0.5)
        cand = pl.DataFrame({"prediction_hash": ["pred_deg_validation", "pred_clean_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["prediction_hash"].to_list() == ["pred_clean_validation"]

    def test_an_empty_field_is_returned_as_it_came(self, case_dir: Path) -> None:
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        cand = pl.DataFrame(schema={"prediction_hash": pl.Utf8})

        assert paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand).is_empty()


class TestTheCarrierWalk:
    # 中文说明
    # 必须在排名处实际应用筛选器，仅提供筛选器还不够。
    """The filter has to be applied where the ranking is, not only be available."""

    def test_a_degenerate_row_does_not_become_the_carrier_by_outranking(
        self, case_dir: Path
    ) -> None:
        # 中文说明
        # 本测试要验证的是，即使退化候选项的夏普比率最高，也不能将其选为配对主记录。
        """The whole point: it wins on Sharpe and still must not be the pair's carrier."""
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        _candidate(case_dir, "clean", sharpe=0.5)
        explorer = _Explorer(
            [
                ("bt_deg_validation", "pred_deg_validation", 0.9),
                ("bt_clean_validation", "pred_clean_validation", 0.5),
            ]
        )

        carrier = paired_metrics._val_rank1_carrier(
            FIXTURE_CASE_STUDY, explorer, label_restriction=None, rung=None
        )

        assert carrier is not None, "the clean candidate has a holdout sibling and must be found"
        assert carrier["prediction_hash"] == "pred_clean_validation"

    def test_the_same_row_is_the_carrier_when_its_folds_are_scored(self, case_dir: Path) -> None:
        # 中文说明
        # 这项对照检验使上面的测试具有判别力。
        #
        # 注册表相同，排名也相同，唯一的变化是原先为 NULL 的那个 IC 现在有了正常评分。
        # 没有这项对照，即使遍历根本没有访问排名第一的行，上面的断言也会通过。
        """The control that makes the test above mean something.

        Same registry, same ranking, one NULL IC removed. Without this the assertion above
        would also pass if the walk simply never reached the top row.
        """
        _candidate(case_dir, "deg", sharpe=0.9)
        _candidate(case_dir, "clean", sharpe=0.5)
        explorer = _Explorer(
            [
                ("bt_deg_validation", "pred_deg_validation", 0.9),
                ("bt_clean_validation", "pred_clean_validation", 0.5),
            ]
        )

        carrier = paired_metrics._val_rank1_carrier(
            FIXTURE_CASE_STUDY, explorer, label_restriction=None, rung=None
        )

        assert carrier is not None
        assert carrier["prediction_hash"] == "pred_deg_validation"
