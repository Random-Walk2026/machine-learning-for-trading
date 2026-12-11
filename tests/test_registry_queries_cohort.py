# 中文说明
# 测试 case_studies/utils/registry/queries.py 中 cohort_metrics 覆盖指标的行为。
#
# 为 ``load_backtest_metrics`` 明确验证三项行为：
#
# 1. 对于在模型家族中排名第一的记录，以 ``cohort_metrics`` 中的有效秩（ER）指标覆盖旧的 ``dsr``、``dsr_pvalue``、``expected_max_sharpe`` 和 ``min_trl_periods`` 列。其他记录照常返回，这些列为 NULL（旧的 backtest_metrics 列在 Phase H 后已删除）。
# 2. 当登记库中不存在 ``cohort_metrics`` 时，迁移前版本的回退路径返回 ``backtest_metrics`` 原始行，并为要覆盖的各列填入空值占位。它只根据对 ``sqlite_master`` 的探测（``_table_exists``）决定是否回退，避免把其他情形也纳入。
# 3. 处理领先成员哈希重复的情况。如果两个模型家族分组碰巧使用了同一个 leader_hash，连接时只保留首行并发出警告，避免连接使记录行数悄然增加。
"""Tests for case_studies/utils/registry/queries.py cohort_metrics overrides.

Pins three behaviors of ``load_backtest_metrics``:

1. ER values from ``cohort_metrics`` override the legacy ``dsr`` /
   ``dsr_pvalue`` / ``expected_max_sharpe`` / ``min_trl_periods`` columns
   for rows that are the family leader; non-leaders pass through with
   NULLs (legacy backtest_metrics columns were dropped post-Phase-H).
2. The pre-migration fallback — when ``cohort_metrics`` doesn't exist on
   the registry — returns raw ``backtest_metrics`` rows with null
   placeholder columns for the override columns. The fallback is keyed
   on a ``sqlite_master`` probe (``_table_exists``) so the narrow case
   stays narrow.
3. Duplicate-leader_hash defense — if two family cohorts somehow share
   a leader_hash, the join keeps the first row and emits a warning
   instead of fanning out and silently changing row cardinality.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest


def _bootstrap_registry(db_path: Path, *, with_cohort_metrics: bool = True) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        # 最小化的 backtest_metrics 表结构，仅保留覆盖操作读写的各列、backtest_hash 以及一个原样传递的列。
        conn.execute(
            """
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY,
                sharpe REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO backtest_metrics(backtest_hash, sharpe) VALUES (?, ?)",
            [("hash_leader", 1.2), ("hash_other", 0.6)],
        )
        if with_cohort_metrics:
            conn.execute(
                """
                CREATE TABLE cohort_metrics (
                    cohort_type TEXT NOT NULL,
                    stage TEXT,
                    label TEXT NOT NULL,
                    family TEXT,
                    leader_hash TEXT NOT NULL,
                    k_variants INTEGER,
                    dsr_er REAL,
                    dsr_er_pvalue REAL,
                    expected_max_sharpe_er REAL,
                    min_trl_periods_er REAL,
                    leader_min_trl REAL,
                    pbo REAL,
                    pbo_n_combinations REAL,
                    pbo_median_oos_rank REAL,
                    pbo_mean_degradation REAL,
                    pbo_n_folds REAL,
                    reality_check_pvalue REAL,
                    reality_check_statistic REAL,
                    reality_check_k REAL
                )
                """
            )
        conn.commit()
    finally:
        conn.close()


def _seed_cohort_row(
    db_path: Path,
    *,
    leader_hash: str,
    stage: str = "signal",
    label: str = "fwd_ret_21d",
    family: str = "linear",
    dsr_er: float = 0.85,
    dsr_er_pvalue: float = 0.02,
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO cohort_metrics(
                cohort_type, stage, label, family, leader_hash, k_variants,
                dsr_er, dsr_er_pvalue, expected_max_sharpe_er, min_trl_periods_er,
                leader_min_trl, pbo, pbo_n_combinations, pbo_median_oos_rank,
                pbo_mean_degradation, pbo_n_folds, reality_check_pvalue,
                reality_check_statistic, reality_check_k
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "family",
                stage,
                label,
                family,
                leader_hash,
                30,
                dsr_er,
                dsr_er_pvalue,
                1.5,
                40.0,
                40.0,
                0.18,
                20.0,
                3.5,
                0.1,
                6.0,
                0.04,
                0.7,
                30.0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def registry_with_cohort(tmp_path: Path) -> Path:
    case_dir = tmp_path / "case_x"
    db_path = case_dir / "run_log" / "registry.db"
    _bootstrap_registry(db_path, with_cohort_metrics=True)
    _seed_cohort_row(db_path, leader_hash="hash_leader")
    return case_dir


@pytest.fixture
def registry_without_cohort(tmp_path: Path) -> Path:
    case_dir = tmp_path / "case_y"
    db_path = case_dir / "run_log" / "registry.db"
    _bootstrap_registry(db_path, with_cohort_metrics=False)
    return case_dir


def test_cohort_override_applies_to_leader_and_skips_non_leader(
    registry_with_cohort: Path,
) -> None:
    from case_studies.utils.registry.queries import load_backtest_metrics

    df = load_backtest_metrics("case_x", case_dir=registry_with_cohort)
    assert df.height == 2  # 保持原有行数。

    leader = df.filter(pl.col("backtest_hash") == "hash_leader")
    other = df.filter(pl.col("backtest_hash") == "hash_other")

    assert leader["dsr"].item() == pytest.approx(0.85)
    assert leader["dsr_pvalue"].item() == pytest.approx(0.02)
    assert leader["k_variants"].item() == 30
    assert leader["pbo"].item() == pytest.approx(0.18)
    # 非领先成员记录的各覆盖列均为 NULL。
    assert other["dsr"].item() is None
    assert other["pbo"].item() is None


def test_missing_cohort_table_returns_raw_rows_with_null_overrides(
    registry_without_cohort: Path,
) -> None:
    from case_studies.utils.registry.queries import load_backtest_metrics

    df = load_backtest_metrics("case_y", case_dir=registry_without_cohort)
    assert df.height == 2
    assert {"dsr", "pbo", "reality_check_pvalue"}.issubset(df.columns)
    # 若不存在 cohort_metrics，全部覆盖列均为空值。
    assert df["dsr"].is_null().all()
    assert df["pbo"].is_null().all()


def test_duplicate_leader_hash_keeps_row_cardinality_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # 中文说明
    # 两个家族分组即使共用同一 leader_hash，连接也不得造成行数膨胀。
    """Two family cohorts with the same leader_hash must not fan out."""
    import logging

    from case_studies.utils.registry.queries import load_backtest_metrics

    case_dir = tmp_path / "case_z"
    db_path = case_dir / "run_log" / "registry.db"
    _bootstrap_registry(db_path, with_cohort_metrics=True)
    _seed_cohort_row(db_path, leader_hash="hash_leader", family="linear", dsr_er=0.85)
    _seed_cohort_row(db_path, leader_hash="hash_leader", family="gbm", dsr_er=0.99)

    with caplog.at_level(logging.WARNING, logger="case_studies.utils.registry.queries"):
        df = load_backtest_metrics("case_z", case_dir=case_dir)
    # 行数保持不变，说明连接没有产生一对多的额外记录。
    assert df.height == 2
    assert any("duplicate family-cohort leader_hash" in r.message for r in caplog.records)
