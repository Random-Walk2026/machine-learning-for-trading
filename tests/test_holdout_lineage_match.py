# 中文说明
# 哪一次留出集回测对应验证阶段排名第 1 的配置？
#
# 正确生成的留出集预测带有新的训练标识：它使用相同的已声明配置在留出集折上重新拟合，而训练标识涵盖交叉验证区间。因此，按验证阶段的训练哈希值匹配，只会选中由验证折上拟合的模型评分的留出集结果，而这恰恰是设置留出集要排除的情况。
"""Which holdout backtest belongs to the validation rank-1.

A holdout prediction produced correctly carries a NEW training identity: it is the same
declared configuration refitted on the holdout fold, and the identity covers the CV
interval. Matching on the validation training hash therefore selects only a holdout scored
from the validation-fitted model - the one thing a holdout exists to rule out.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.strategy_analysis import (
    _resolve_holdout_self_backtest,
    select_holdout_self_backtest,
)

STRATEGY = {"signal": {"method": "equal_weight_top_k", "top_k": 50}}
OTHER_STRATEGY = {"signal": {"method": "equal_weight_top_k", "top_k": 10}}

VALIDATION_CV = {"folds": [{"fold": "0"}, {"fold": "1"}], "identity": "val"}
HOLDOUT_CV = {"folds": [{"fold": "2"}], "identity": "ho", "split": "holdout"}


def _registry(path: Path, rows: list[dict]) -> None:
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
                checkpoint_value INTEGER, checkpoint_kind TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, spec_json TEXT
            );
            """
        )
        for row in rows:
            db.execute(
                "INSERT OR IGNORE INTO training_runs VALUES (?, 'gbm', 'leaves_63', 'y', ?)",
                (
                    row["training_hash"],
                    json.dumps({"computation": {"cv": row["cv"]}}),
                ),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, ?, 50, 'iteration')",
                (row["prediction_hash"], row["training_hash"], row["split"]),
            )
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, ?)",
                (
                    row["backtest_hash"],
                    row["prediction_hash"],
                    json.dumps({"strategy": row["strategy"]}),
                ),
            )


VALIDATION_ROW = {
    "training_hash": "train_val",
    "prediction_hash": "pred_val",
    "backtest_hash": "bt_val",
    "split": "validation",
    "strategy": STRATEGY,
    "cv": VALIDATION_CV,
}
REFITTED_ROW = {
    "training_hash": "train_holdout",
    "prediction_hash": "pred_holdout",
    "backtest_hash": "bt_holdout",
    "split": "holdout",
    "strategy": STRATEGY,
    "cv": HOLDOUT_CV,
}
# 缺陷在于，预测覆盖的是留出集窗口，生成预测的模型却是在验证折上拟合的，因此选择模型参数时就已经看过用于评判该模型的时段。
VALIDATION_FITTED_ROW = {
    "training_hash": "train_val",
    "prediction_hash": "pred_holdout_defective",
    "backtest_hash": "bt_holdout_defective",
    "split": "holdout",
    "strategy": STRATEGY,
    "cv": VALIDATION_CV,
}


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        "utils.paths.get_case_study_dir", lambda case_study, **_: tmp_path / case_study
    )
    return tmp_path / "fixture_case_study"


def test_the_refitted_holdout_is_matched(case_dir: Path) -> None:
    _registry(case_dir / "run_log" / "registry.db", [VALIDATION_ROW, REFITTED_ROW])
    assert select_holdout_self_backtest("fixture_case_study", "bt_val") == "bt_holdout"


def test_a_validation_fitted_holdout_is_not_the_lineage(case_dir: Path) -> None:
    # 中文说明
    # 旧的匹配逻辑只能找到这种结果，而这正是缺陷所在。
    """It is the only thing the old match could find, and it is the defect."""
    _registry(case_dir / "run_log" / "registry.db", [VALIDATION_ROW, VALIDATION_FITTED_ROW])
    assert select_holdout_self_backtest("fixture_case_study", "bt_val") is None


def test_the_refit_wins_where_both_generations_are_registered(case_dir: Path) -> None:
    # 中文说明
    # 注册表不可变，因此修正后重新运行，原有的缺陷记录仍会保留。
    """The registry is immutable, so a corrected re-run leaves the defective row in place."""
    _registry(
        case_dir / "run_log" / "registry.db",
        [VALIDATION_ROW, VALIDATION_FITTED_ROW, REFITTED_ROW],
    )
    assert select_holdout_self_backtest("fixture_case_study", "bt_val") == "bt_holdout"


def test_a_different_strategy_on_the_same_refit_is_not_matched(case_dir: Path) -> None:
    # 中文说明
    # 即使旁路上的资金分配器共用同一份留出集预测，其回测也不能取代作为匹配基准的回测。
    """A side-channel allocator sharing the holdout prediction must not displace the anchor."""
    side_channel = {
        **REFITTED_ROW,
        "prediction_hash": "pred_holdout_side",
        "backtest_hash": "bt_holdout_side",
        "strategy": OTHER_STRATEGY,
    }
    _registry(case_dir / "run_log" / "registry.db", [VALIDATION_ROW, REFITTED_ROW, side_channel])
    assert select_holdout_self_backtest("fixture_case_study", "bt_val") == "bt_holdout"


def test_two_indistinguishable_refits_raise_rather_than_one_being_picked(case_dir: Path) -> None:
    twin = {
        **REFITTED_ROW,
        "training_hash": "train_holdout_twin",
        "prediction_hash": "pred_holdout_twin",
        "backtest_hash": "bt_holdout_twin",
    }
    _registry(case_dir / "run_log" / "registry.db", [VALIDATION_ROW, REFITTED_ROW, twin])
    with pytest.raises(ValueError, match="ambiguous"):
        select_holdout_self_backtest("fixture_case_study", "bt_val")


def test_the_match_says_which_generation_it_returned(case_dir: Path) -> None:
    # 中文说明
    # 仅凭一个哈希值，无法判断留出集结果是否属于排名第 1 的配置。
    #
    # 查询条件都不检查时间。返回的哈希值只能说明“已登记的留出集结果来自对所查询配置的有效重新拟合”，不能说明“评估时该配置排名第 1”。只要留出集窗口用过之后候选配置还在增加，这两项判断就不能等同。有了返回的标识，调用方就能推导出自己按该配置重新拟合时应有的标识，并与之比较。`18_holdout_predictions` 已经这样做了，而原来的解析器无法表达这层信息。
    """A hash alone cannot answer whether the holdout belongs to the carrier that is rank-1.

    None of the lookup's conditions reads a clock: a returned hash says "a registered
    holdout is a valid refit of the configuration you asked about", never "it was taken
    while that configuration was rank-1". Those separate whenever the field kept growing
    after the window was spent. Reporting the identity lets a caller derive the refit it
    would perform and compare, which is what `18_holdout_predictions` already does and what
    the resolver could not express.
    """
    _registry(case_dir / "run_log" / "registry.db", [VALIDATION_ROW, REFITTED_ROW])

    found = _resolve_holdout_self_backtest("fixture_case_study", "bt_val")

    assert found.backtest_hash == "bt_holdout"
    assert found.training_hash == "train_holdout"
    assert found.training_hash != VALIDATION_ROW["training_hash"], (
        "the holdout identity must be the refit's own, not the validation run's - a match on "
        "the validation identity is the one thing the holdout exists to rule out"
    )


def test_a_miss_reports_no_generation(case_dir: Path) -> None:
    # 中文说明
    # 没有匹配项时，`training_hash` 为 None，因此不会被误读为已找到某个版本。
    """`training_hash` is None when nothing matched, so it cannot be read as a found one."""
    _registry(case_dir / "run_log" / "registry.db", [VALIDATION_ROW, VALIDATION_FITTED_ROW])

    found = _resolve_holdout_self_backtest("fixture_case_study", "bt_val")

    assert found.backtest_hash is None
    assert found.training_hash is None
    assert found.reason
