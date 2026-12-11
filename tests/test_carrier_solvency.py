# 中文说明
# 各下游笔记本运行的策略配置及其偿付能力检查。
#
# 有了 `resolve_solvent_carrier`，成本敏感性分析、留出集预测和留出集回测
# 就不必各自对注册表中的记录进行排名。以下测试锁定了这个函数的两项关键行为：
# 它返回与标准解析器相同的结果，并且在所选配置的账户净值曾降至零时，
# 拒绝将该配置传给下游。
"""The carrier every downstream notebook runs, and the solvency check on it.

`resolve_solvent_carrier` exists so cost sensitivity, holdout prediction and holdout
backtest do not each rank the registry for themselves. The tests below fix the two
things that makes it worth having: it returns what the canonical resolver returned,
and it refuses a carrier whose equity reached zero rather than passing it on.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import strategy_analysis

FIXTURE_CASE_STUDY = "fixture_case_study"


def _registry(
    path: Path,
    rows: list[tuple[str, str, float, float | None]],
) -> None:
    # 中文说明
    # 供标准解析器从中选择记录的注册表。
    #
    # 每行的格式为 ``(backtest_hash, stage, sharpe, max_drawdown)``。回撤为 ``None`` 表示
    # 该次运行有指标记录，但没有记录净值轨迹。解析器执行联接所需的表
    # 均已创建并填入数据，因此各行之间的差异完全由测试设定。
    """A registry the canonical resolver can select from.

    Each row is ``(backtest_hash, stage, sharpe, max_drawdown)``; a ``None`` drawdown
    is a run whose metrics row exists but records no equity path. Every table the
    resolver joins is present and populated, so the only thing distinguishing the
    rows is what the test sets.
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
            INSERT INTO training_runs VALUES ('train_us', 'owner_config', 'gbm', 'fwd_ret_1m', NULL);
            INSERT INTO prediction_sets VALUES ('pred_us', 'train_us', 'validation', NULL, NULL);
            INSERT INTO fold_metrics (prediction_hash, ic) VALUES ('pred_us', 0.02);
            INSERT INTO prediction_metrics VALUES ('pred_us', 0.02, 250);
            """
        )
        for backtest_hash, stage, sharpe, max_drawdown in rows:
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, 'pred_us', ?, ?)",
                (backtest_hash, stage, '{"strategy": {"signal": {}}}'),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, ?)",
                (backtest_hash, sharpe, max_drawdown),
            )


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        "utils.paths.get_case_study_dir", lambda case_study, **_: tmp_path / case_study
    )
    return tmp_path / FIXTURE_CASE_STUDY


def test_carrier_is_the_canonical_rank1_with_its_spec_and_drawdown(case_dir: Path) -> None:
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("signal_run", "signal", 1.10, -0.31),
            ("alloc_run", "allocation", 2.40, -0.22),
            ("overlay_run", "risk_overlay", 1.75, -0.18),
        ],
    )

    carrier = strategy_analysis.resolve_solvent_carrier(FIXTURE_CASE_STUDY)

    lineage = strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)
    assert carrier["val_backtest_hash"] == lineage["val_backtest_hash"] == "alloc_run"
    assert carrier["val_stage"] == "allocation"
    assert carrier["max_drawdown"] == pytest.approx(-0.22)
    assert carrier["spec_json"] == '{"strategy": {"signal": {}}}'


def test_a_bankrupt_rank1_raises_rather_than_being_swept(case_dir: Path) -> None:
    # 中文说明
    # 这里夏普比率最高的那次运行，账户净值曾降至零。
    #
    # 基于这次运行得到的下游结果都没有意义，而悄悄改选排在它后面、仍具偿付能力的那次运行，
    # 又会让成本参数扫描使用本章未报告的配置。消除这种分歧正是设置解析器的目的。
    # 因此，解析器会拒绝该记录，并指出具体是哪一行。
    """The highest Sharpe here belongs to a run whose equity reached zero.

    Nothing downstream of it means anything, and quietly selecting the solvent run
    behind it would hand the cost sweep a configuration the chapter does not report -
    the divergence this resolver exists to close. So it refuses, and names the row.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("ruined_run", "allocation", 9.90, -1.42),
            ("solvent_run", "signal", 1.10, -0.31),
        ],
    )

    with pytest.raises(RuntimeError, match="ruined_run.*reached zero equity"):
        strategy_analysis.resolve_solvent_carrier(FIXTURE_CASE_STUDY)

    # 拒绝该记录的是偿付能力检查这一步，而非解析这一步：不要求检查偿付能力时，
    # 返回的仍是同一条排名第一的记录，因此调用方关闭检查后，记录不会被悄悄替换。
    assert (
        strategy_analysis.resolve_solvent_carrier(FIXTURE_CASE_STUDY, require_solvent=False)[
            "val_backtest_hash"
        ]
        == "ruined_run"
    )


def test_exactly_minus_one_is_ruin_and_just_above_it_is_not(case_dir: Path) -> None:
    # 中文说明
    # 回撤为 -1.0 表示账户净值已经为零，并非仍有偿付能力的最后一点。边界判定使用 `<=`。
    """-1.0 is zero equity, not the last solvent point. The boundary is `<=`."""
    _registry(case_dir / "run_log" / "registry.db", [("edge_run", "allocation", 2.0, -1.0)])
    with pytest.raises(RuntimeError, match="reached zero equity"):
        strategy_analysis.resolve_solvent_carrier(FIXTURE_CASE_STUDY)

    other = case_dir.parent / "second_fixture"
    _registry(other / "run_log" / "registry.db", [("edge_run", "allocation", 2.0, -0.9999)])
    assert (
        strategy_analysis.resolve_solvent_carrier("second_fixture")["val_backtest_hash"]
        == "edge_run"
    )


def test_an_unmeasured_drawdown_is_refused_rather_than_read_as_solvent(case_dir: Path) -> None:
    # 中文说明
    # 回撤为 NULL 表示无法证实该次运行的账户净值始终高于零。
    #
    # 当 `max_drawdown IS NULL` 时，回撤与任何阈值比较都得到 False，因此仅用不等式
    # 检查偿付能力，就会把这次运行当作回撤已经测量过一样予以放行。
    """A NULL drawdown is a run that cannot be shown to have survived.

    `max_drawdown IS NULL` compares False against any threshold, so a solvency test
    written as an inequality alone lets it through as if it had been measured.
    """
    _registry(case_dir / "run_log" / "registry.db", [("unmeasured_run", "allocation", 2.0, None)])
    with pytest.raises(RuntimeError, match="no recorded max_drawdown"):
        strategy_analysis.resolve_solvent_carrier(FIXTURE_CASE_STUDY)
