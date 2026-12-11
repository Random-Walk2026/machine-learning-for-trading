# 中文说明
# 按另一套筛选条件填充的派生表虽然有数据，内容却不对。
#
# `18_strategy_analysis` 会在 `cohort_metrics` 和 `backtest_paired_metrics` 为空时
# 填充相应的表。重新运行时，只检查表是否为空并不合适：如果先前的运行
# 在整个投资范围内进行筛选并写入了表，表就不为空，于是恰好在需要重建时
# 跳过了重建。两张表都不记录生成它们时采用的筛选条件，因此只能从各行
# 指向的记录中还原这些条件。
"""A derived table populated under a different selection is populated, and wrong.

`18_strategy_analysis` fills `cohort_metrics` and `backtest_paired_metrics` when they are
empty. Emptiness is the wrong question on a rerun: a table written by an earlier run that
selected across the full universe is not empty, and rebuilding is skipped precisely when it is
needed. Neither table records the selection that produced it, so it is recovered from what its
rows point at.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.notebook_contracts import derived_tables_off_canonical_universe


def _registry(case_dir: Path) -> sqlite3.Connection:
    (case_dir / "run_log").mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute("CREATE TABLE IF NOT EXISTS backtest_runs (backtest_hash TEXT, spec_json TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS cohort_metrics (leader_hash TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS backtest_paired_metrics "
        "(challenger_hash TEXT, benchmark_hash TEXT)"
    )
    return db


def _run(
    db: sqlite3.Connection, backtest_hash: str, universe: str | None, *, canonical: bool = True
) -> str:
    # 中文说明
    # 一行带有 `universe` 的回测记录，采用注册库中两种规格格式之一。
    #
    # 之所以需要 `strategy_view`，是因为注册库中两种格式都有：规范格式为
    # `version: 2`，同时包含 `strategy` 和 `backtest_config`，其他格式则直接作为
    # 策略视图读取。读错格式也不会报错：查找会回退到默认值，
    # 每一行都会被读作 `full`。因此两种格式都要测试。
    """A backtest row carrying `universe`, in either spec shape the registry holds.

    `strategy_view` exists because both shapes are in the registries: the canonical form is
    `version: 2` with `strategy` and `backtest_config` present, and anything else is read as
    already being the strategy view. Getting this wrong is silent - the lookup falls through to
    the default and every row reads as `full` - so both shapes are exercised.
    """
    if canonical:
        spec = {
            "version": 2,
            "strategy": {"signal": {"universe_filter": universe}},
            "backtest_config": {},
        }
    else:
        spec = {"signal": {"universe_filter": universe}}
    db.execute(
        "INSERT INTO backtest_runs (backtest_hash, spec_json) VALUES (?, ?)",
        (backtest_hash, json.dumps(spec)),
    )
    return backtest_hash


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    return tmp_path / "nasdaq100_microstructure"


def test_a_cohort_leader_outside_the_universe_marks_the_table(case_dir: Path) -> None:
    # 中文说明
    # 报告中的实际情况：计算这些分组时，笔记本还没有传入投资范围筛选条件。
    """The reported case: cohorts computed before the notebook passed a universe filter."""
    with _registry(case_dir) as db:
        _run(db, "aaaa", "cost_feasible")
        _run(db, "bbbb", "full")
        db.executemany("INSERT INTO cohort_metrics VALUES (?)", [("aaaa",), ("bbbb",)])

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == {"cohort_metrics"}


def test_a_table_entirely_inside_the_universe_is_left_alone(case_dir: Path) -> None:
    # 中文说明
    # 重建内容正确的表也有代价，`compute_and_register` 会替换所有行。
    """Rebuilding a correct table is not free - `compute_and_register` replaces all rows."""
    with _registry(case_dir) as db:
        _run(db, "aaaa", "cost_feasible")
        db.execute("INSERT INTO cohort_metrics VALUES (?)", ("aaaa",))

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == set()


def test_either_side_of_a_pair_is_enough(case_dir: Path) -> None:
    # 中文说明
    # 只要参与比较的任一方偏离指定的投资范围，整组比较就不符合要求，因此两列都要检查。
    """A comparison is off-canon if either leg is, so both columns are checked."""
    with _registry(case_dir) as db:
        _run(db, "aaaa", "cost_feasible")
        _run(db, "bbbb", "full")
        db.execute("INSERT INTO backtest_paired_metrics VALUES (?, ?)", ("aaaa", "bbbb"))

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == {
        "backtest_paired_metrics"
    }


def test_a_missing_universe_in_the_spec_reads_as_full(case_dir: Path) -> None:
    # 中文说明
    # 引入投资范围这一维度前写入的行没有筛选条件，当时用的就是 `full`。
    #
    # 如果把空值读作“与任何指定的投资范围都匹配”，检查就会恰好漏掉最早的那些行，
    # 而它们最有可能采用了不同的筛选条件。
    """Rows predating the universe axis carry no filter, and `full` is what they were.

    Reading a null as "matches whatever is canonical" would make exactly the oldest rows - the
    ones most likely to have been selected differently - invisible to this check.
    """
    with _registry(case_dir) as db:
        _run(db, "aaaa", None)
        db.execute("INSERT INTO cohort_metrics VALUES (?)", ("aaaa",))

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == {"cohort_metrics"}


def test_an_unpinned_case_study_has_nothing_to_be_outside_of(case_dir: Path) -> None:
    with _registry(case_dir) as db:
        _run(db, "bbbb", "full")
        db.execute("INSERT INTO cohort_metrics VALUES (?)", ("bbbb",))

    assert derived_tables_off_canonical_universe(case_dir, None) == set()


def test_a_directory_with_no_registry_reports_nothing(tmp_path: Path) -> None:
    assert derived_tables_off_canonical_universe(tmp_path / "absent", "cost_feasible") == set()


def test_the_legacy_spec_shape_is_read_too(case_dir: Path) -> None:
    # 中文说明
    # `version: 2` 之前的规格本身就是策略视图，不能一律读作 `full`。
    #
    # 否则，每一行旧版记录都会显得与指定的投资范围不符，凡是包含这类记录的表都会在
    # 每次运行时重建。这是另一个方向的错误，同样不易察觉。
    """A pre-`version: 2` spec is already the strategy view, and must not read as `full`.

    If it did, every legacy row would look off-canon and every table holding one would be
    rebuilt on every run - the opposite failure, and just as invisible.
    """
    with _registry(case_dir) as db:
        _run(db, "aaaa", "cost_feasible", canonical=False)
        db.execute("INSERT INTO cohort_metrics VALUES (?)", ("aaaa",))

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == set()


def test_a_synthetic_benchmark_names_no_run_and_is_not_evidence(case_dir: Path) -> None:
    # 中文说明
    # 等权基准的标识符是 `side_ew:<cs>:<label>`，设计上就不对应任何回测。
    #
    # `backtest_paired_metrics` 没有在 `benchmark_hash` 上设置外键，而配对 #1 总会写入这个
    # 标识符。如果把查不到的哈希默认解释为 `full`，刚刚重建配对表的那次运行就会报告
    # 该表已过时，此后每次运行也都会如此。
    """The equal-weight benchmark is `side_ew:<cs>:<label>`, deliberately not a backtest.

    `backtest_paired_metrics` carries no FK on `benchmark_hash`, and pair #1 always writes this
    identifier. Defaulting an absent hash to `full` would report the paired table stale on the
    run that just rebuilt it, and on every run after that, forever.
    """
    with _registry(case_dir) as db:
        _run(db, "aaaa", "cost_feasible")
        db.execute(
            "INSERT INTO backtest_paired_metrics VALUES (?, ?)",
            ("aaaa", "side_ew:nasdaq100_microstructure:fwd_ret_5m"),
        )

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == set()


def test_a_real_run_on_the_wrong_universe_still_counts_beside_a_synthetic_one(
    case_dir: Path,
) -> None:
    # 中文说明
    # 忽略查不到的哈希时，仍须检查那些确实存在的哈希。
    """Ignoring absent hashes must not stop the check from seeing the hashes that are there."""
    with _registry(case_dir) as db:
        _run(db, "bbbb", "full")
        db.execute(
            "INSERT INTO backtest_paired_metrics VALUES (?, ?)",
            ("bbbb", "side_ew:nasdaq100_microstructure:fwd_ret_5m"),
        )

    assert derived_tables_off_canonical_universe(case_dir, "cost_feasible") == {
        "backtest_paired_metrics"
    }
