# 中文说明
# 替换留出集预测时，级联删除要么移除整棵子树，要么什么也不移除。
#
# 留出集预测笔记本中的 `REPLACE_HOLDOUT` 会删除被替换的那一代预测。最初的
# 删除逻辑手工列举子表，漏掉了其中三张，导致实际使用的 sp500_options 注册库中留下四行记录，
# 这些记录的键都指向一个已无法查到的预测集。
#
# 因此必须同时满足两个要求，而两者的着眼点恰好相反：
#
# - 启用外键约束后，遗漏子表就会明确报错：
#   `cohort_metrics.leader_hash` 引用 `backtest_runs`，因此只要还有
#   `cohort_metrics` 行指向父记录，删除父记录就会引发 `IntegrityError`，使替换操作
#   中途终止。从 `PRAGMA foreign_key_list` 推导出子表就能解决这个问题。
# - 仅靠推导还不够。`backtest_paired_metrics.benchmark_hash` 指向合成基准和
#   指向已注册基准同样常见。等权投资范围在 `backtest_runs` 中没有对应的行，
#   因此该列有意不设外键，pragma 也就发现不了这项引用。
#
# 这里的每个注册库都用生产环境采用的 DDL `REGISTRY_SCHEMA_SQL` 创建。如果测试夹具
# 自行定义表结构，就可能给 `benchmark_hash` 加上生产环境中不存在的外键，
# 结果测试通过了，实际注册库却仍保留着那一行。
"""The holdout replacement cascade removes the whole subtree, or removes nothing.

`REPLACE_HOLDOUT` in a holdout-predictions notebook deletes a superseded generation. The first
version of that deletion listed the child tables by hand, missed three of them, and left four
rows in the live sp500_options registry keyed to a prediction set nothing resolves.

Two things then have to hold at once, and they pull in opposite directions:

- Enabling foreign keys makes a missed table fail loudly rather than quietly:
  `cohort_metrics.leader_hash` references `backtest_runs`, so deleting the parent while a
  `cohort_metrics` row still points at it raises `IntegrityError` and aborts the replacement
  half-done. Deriving the child tables from `PRAGMA foreign_key_list` is what closes that.
- Deriving them is not sufficient. `backtest_paired_metrics.benchmark_hash` carries a synthetic
  benchmark as often as a registered one - the equal-weight universe is not a `backtest_runs`
  row - so it deliberately has no foreign key, and the pragma cannot see it.

Every registry here is built from `REGISTRY_SCHEMA_SQL`, the DDL production uses. A fixture that
declares its own schema is free to give `benchmark_hash` a foreign key production does not have,
and would then pass while the real registry kept the row.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.registry.maintenance import (
    _UNENFORCED_BACKTEST_REFERENCES,
    _UNENFORCED_PREDICTION_REFERENCES,
    _referencing_tables,
    delete_backtest,
    delete_prediction_generation,
)
from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL

TS = "2026-01-01T00:00:00+00:00"


def _generation(db: sqlite3.Connection, pred: str, bt: str, label: str) -> None:
    # 中文说明
    # 一个预测集和一次回测，每张引用其中任意一方的表中都有一行对应记录。
    """One prediction set and one backtest, with a row in every table that references either."""
    db.execute(
        "INSERT INTO prediction_sets (prediction_hash, training_hash, split, created_at) "
        "VALUES (?, 't1', 'holdout', ?)",
        (pred, TS),
    )
    db.execute(
        "INSERT INTO prediction_coverage (prediction_hash, expected_key_digest, "
        "actual_key_digest, n_expected, n_actual, n_duplicates, n_missing, n_extra, n_null, "
        "n_non_finite, n_folds_expected, n_folds_actual, schema_json, artifact_digest, status) "
        "VALUES (?, 'd', 'd', 1, 1, 0, 0, 0, 0, 0, 1, 1, '{}', 'a', 'ok')",
        (pred,),
    )
    db.execute(
        "INSERT INTO prediction_metrics (prediction_hash, computed_at) VALUES (?, ?)", (pred, TS)
    )
    for fold_id in (0, 1):
        db.execute(
            "INSERT INTO fold_metrics (prediction_hash, fold_id, computed_at) VALUES (?, ?, ?)",
            (pred, fold_id, TS),
        )
    db.execute(
        "INSERT INTO backtest_runs (backtest_hash, prediction_hash, stage, created_at) "
        "VALUES (?, ?, 'holdout', ?)",
        (bt, pred, TS),
    )
    db.execute("INSERT INTO backtest_metrics (backtest_hash, computed_at) VALUES (?, ?)", (bt, TS))
    db.execute(
        "INSERT INTO backtest_fold_metrics (backtest_hash, fold_id, computed_at) VALUES (?, 0, ?)",
        (bt, TS),
    )
    db.execute(
        "INSERT INTO cohort_metrics (cohort_type, label, leader_hash, k_variants, "
        "periods_per_year, computed_at) VALUES ('stagelabel', ?, ?, 60, 252.0, ?)",
        # 每一代使用不同的标签：idx_cohort_unique 要求
        # (cohort_type, stage, label, family) 组合唯一，因此这两代不能共用一个标签。
        (label, bt, TS),
    )


def _registry(tmp_path: Path) -> Path:
    # 中文说明
    # 在生产环境的表结构上创建 `doomed` 和 `keeper` 两代预测。
    """Two generations, `doomed` and `keeper`, on the production schema."""
    run_log = tmp_path / "run_log"
    run_log.mkdir()
    db_path = run_log / "registry.db"
    with sqlite3.connect(db_path) as db:
        db.executescript(REGISTRY_SCHEMA_SQL)
        db.execute(
            "INSERT INTO training_runs (training_hash, family, label, created_at) "
            "VALUES ('t1', 'linear', 'lab', ?)",
            (TS,),
        )
        _generation(db, "doomed", "bt_doomed", "lab_doomed")
        _generation(db, "keeper", "bt_keeper", "lab_keeper")
        # 待删除的回测既作为挑战者与合成基准比较，也作为基准供保留下来的回测比较。
        # 后一种情况无法通过 pragma 查到。
        db.execute(
            "INSERT INTO backtest_paired_metrics (challenger_hash, benchmark_hash, "
            "benchmark_kind, computed_at) VALUES ('bt_doomed', 'ew_universe', 'synthetic', ?)",
            (TS,),
        )
        db.execute(
            "INSERT INTO backtest_paired_metrics (challenger_hash, benchmark_hash, "
            "benchmark_kind, computed_at) VALUES ('bt_keeper', 'bt_doomed', 'registered', ?)",
            (TS,),
        )
        db.commit()
    for name in ("doomed", "keeper"):
        (run_log / "predictions" / name).mkdir(parents=True)
        (run_log / "predictions" / name / "predictions.parquet").write_bytes(b"x")
    (run_log / "backtest" / "bt_doomed").mkdir(parents=True)
    (run_log / "backtest" / "bt_doomed" / "daily_returns.parquet").write_bytes(b"x")
    return db_path


def test_no_row_referencing_the_removed_generation_survives(tmp_path: Path) -> None:
    db_path = _registry(tmp_path)

    delete_prediction_generation(db_path, "doomed")

    with sqlite3.connect(db_path) as db:
        remaining = {
            table: db.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (value,)
            ).fetchone()[0]
            for table, column, value in (
                ("prediction_sets", "prediction_hash", "doomed"),
                ("prediction_coverage", "prediction_hash", "doomed"),
                ("prediction_metrics", "prediction_hash", "doomed"),
                ("fold_metrics", "prediction_hash", "doomed"),
                ("backtest_runs", "backtest_hash", "bt_doomed"),
                ("backtest_metrics", "backtest_hash", "bt_doomed"),
                ("backtest_fold_metrics", "backtest_hash", "bt_doomed"),
                ("cohort_metrics", "leader_hash", "bt_doomed"),
                ("backtest_paired_metrics", "challenger_hash", "bt_doomed"),
            )
        }
    assert remaining == dict.fromkeys(remaining, 0)


def test_the_paired_row_that_names_it_only_as_the_benchmark_goes_too(tmp_path: Path) -> None:
    # 中文说明
    # `benchmark_hash` 没有外键，因此表结构中没有任何信息能指明这一行的引用关系。
    #
    # 如果保留下来的回测曾以被删除的回测为基准，就会留下一行配对记录，
    # 其中的基准已无法查到。`PRAGMA foreign_key_check` 不会报告这个问题，
    # 这正是仅靠表结构推导级联删除关系还不够的原因。
    """`benchmark_hash` has no foreign key, so nothing about the schema announces this row.

    A surviving backtest compared AGAINST the deleted one leaves a paired row whose benchmark
    resolves to nothing. `PRAGMA foreign_key_check` stays silent about it - which is exactly why
    a purely schema-derived cascade is not enough.
    """
    db_path = _registry(tmp_path)

    delete_prediction_generation(db_path, "doomed")

    with sqlite3.connect(db_path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM backtest_paired_metrics WHERE benchmark_hash = 'bt_doomed'"
            ).fetchone()[0]
            == 0
        )


def test_benchmark_hash_really_has_no_foreign_key_in_the_production_schema() -> None:
    # 中文说明
    # 验证这一前提。如果以后添加了外键，显式声明的条目就会变得多余。
    """Pins the premise. If a key is added later, the declared entry becomes redundant."""
    with sqlite3.connect(":memory:") as db:
        db.executescript(REGISTRY_SCHEMA_SQL)
        keyed = {fk[3] for fk in db.execute("PRAGMA foreign_key_list(backtest_paired_metrics)")}
    assert "challenger_hash" in keyed
    assert "benchmark_hash" not in keyed


def test_every_declared_unenforced_reference_is_really_unenforced() -> None:
    # 中文说明
    # 如果表结构实际上已为某项引用设置了外键，再显式声明该条目只会造成重复，起不到额外的保护作用。
    """A declared entry that the schema does in fact key is a duplicate, not a safety net."""
    with sqlite3.connect(":memory:") as db:
        db.executescript(REGISTRY_SCHEMA_SQL)
        present = {
            row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for parent, key, declared in (
            ("backtest_runs", "backtest_hash", _UNENFORCED_BACKTEST_REFERENCES),
            ("prediction_sets", "prediction_hash", _UNENFORCED_PREDICTION_REFERENCES),
        ):
            derived = set(_referencing_tables(db, parent, key))
            for table, column in declared:
                if table in present:
                    assert (table, column) not in derived


def test_the_delete_survives_foreign_key_enforcement(tmp_path: Path) -> None:
    db_path = _registry(tmp_path)

    delete_prediction_generation(db_path, "doomed")

    with sqlite3.connect(db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_the_other_generation_is_untouched(tmp_path: Path) -> None:
    db_path = _registry(tmp_path)

    delete_prediction_generation(db_path, "doomed")

    with sqlite3.connect(db_path) as db:
        for table, column, value, expected in (
            ("prediction_sets", "prediction_hash", "keeper", 1),
            ("prediction_coverage", "prediction_hash", "keeper", 1),
            ("prediction_metrics", "prediction_hash", "keeper", 1),
            ("fold_metrics", "prediction_hash", "keeper", 2),
            ("backtest_runs", "backtest_hash", "bt_keeper", 1),
            ("backtest_metrics", "backtest_hash", "bt_keeper", 1),
            ("cohort_metrics", "leader_hash", "bt_keeper", 1),
        ):
            assert (
                db.execute(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (value,)).fetchone()[
                    0
                ]
                == expected
            ), f"{table}.{column}"
    assert (db_path.parent / "predictions" / "keeper").is_dir()


def test_the_artifact_directories_go_with_the_rows(tmp_path: Path) -> None:
    # 中文说明
    # 未在注册库中登记的产物目录会阻碍对应任务重新运行，因此不能保留。
    """An unregistered artifact directory blocks its own re-run, so it cannot be left."""
    db_path = _registry(tmp_path)

    delete_prediction_generation(db_path, "doomed")

    assert not (db_path.parent / "predictions" / "doomed").exists()
    assert not (db_path.parent / "backtest" / "bt_doomed").exists()


def test_the_counts_report_what_was_removed(tmp_path: Path) -> None:
    db_path = _registry(tmp_path)

    deleted = delete_prediction_generation(db_path, "doomed")

    assert deleted["prediction_sets"] == 1
    assert deleted["backtest_runs"] == 1
    assert deleted["fold_metrics"] == 2
    assert deleted["cohort_metrics"] == 1
    # 两行配对记录都要删除：该回测在一行中是挑战者，在另一行中是基准。
    assert deleted["backtest_paired_metrics"] == 2
    assert 0 not in deleted.values()


def test_an_unknown_generation_deletes_nothing(tmp_path: Path) -> None:
    db_path = _registry(tmp_path)

    assert delete_prediction_generation(db_path, "never_registered") == {}

    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM prediction_sets").fetchone()[0] == 2


@pytest.mark.parametrize(
    ("parent", "key", "expected"),
    [
        (
            "backtest_runs",
            "backtest_hash",
            {
                "backtest_metrics",
                "backtest_fold_metrics",
                "backtest_paired_metrics",
                "cohort_metrics",
            },
        ),
        (
            "prediction_sets",
            "prediction_hash",
            {"prediction_coverage", "prediction_metrics", "fold_metrics", "backtest_runs"},
        ),
    ],
)
def test_the_derived_tables_match_the_production_schema(
    parent: str, key: str, expected: set[str]
) -> None:
    # 中文说明
    # 子表通过推导获得，无需逐一写明，因此以后新增的表也会自动纳入，无需修改此处。
    """Derived, not written down, so a table added later is covered without an edit here."""
    with sqlite3.connect(":memory:") as db:
        db.executescript(REGISTRY_SCHEMA_SQL)
        found = {table for table, _ in _referencing_tables(db, parent, key)}
    assert found == expected


# 这三张表是已停用的留出集锁定机制留下的。生产代码不再向其中写入数据，
# `REGISTRY_SCHEMA_SQL` 也不再创建它们，但在变更前创建的注册库中，
# 这些表及其记录依然存在，sp500_options 的注册库就是一例，因此级联删除逻辑
# 显式声明了这些表。它们的 DDL 复制自实际使用的注册库，因而可以对照真实表结构
# 核验声明中的表名和列名，无需依赖另行编写的结构定义。
LEGACY_HOLDOUT_SCHEMA = """
CREATE TABLE research_locks (
    lock_hash  TEXT PRIMARY KEY,
    lock_json  TEXT NOT NULL,
    state      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE holdout_evaluations (
    lock_hash               TEXT PRIMARY KEY REFERENCES research_locks(lock_hash),
    holdout_training_hash   TEXT NOT NULL,
    holdout_prediction_hash TEXT NOT NULL,
    holdout_backtest_hash   TEXT NOT NULL,
    fitted_state_digest     TEXT,
    evaluated_at            TEXT NOT NULL
);
CREATE TABLE holdout_staging (
    lock_hash               TEXT PRIMARY KEY REFERENCES research_locks(lock_hash),
    holdout_training_hash   TEXT NOT NULL,
    holdout_prediction_hash TEXT NOT NULL,
    holdout_backtest_hash   TEXT NOT NULL,
    fitted_state_digest     TEXT,
    lineage_digest          TEXT NOT NULL,
    staged_at               TEXT NOT NULL
);
"""


def _legacy_registry(tmp_path: Path) -> Path:
    db_path = _registry(tmp_path)
    with sqlite3.connect(db_path) as db:
        db.executescript(LEGACY_HOLDOUT_SCHEMA)
        db.execute("INSERT INTO research_locks VALUES ('lock1', '{}', 'evaluated', ?)", (TS,))
        db.execute(
            "INSERT INTO holdout_evaluations VALUES ('lock1', 't1', 'doomed', 'bt_doomed', "
            "'digest', ?)",
            (TS,),
        )
        db.execute(
            "INSERT INTO holdout_staging VALUES ('lock1', 't1', 'doomed', 'bt_doomed', "
            "'digest', 'lineage', ?)",
            (TS,),
        )
        db.commit()
    return db_path


def test_a_legacy_registrys_holdout_tables_are_cleaned_too(tmp_path: Path) -> None:
    # 中文说明
    # 没有这项测试，就无法验证显式声明的两个旧版条目。
    #
    # `REGISTRY_SCHEMA_SQL` 已不再包含这两张表，因此这里的其他测试都会因表不存在而
    # 跳过它们。这样一来，即使表名或列名拼错，测试也会通过，
    # 而保留下来的旧注册库中仍会留有这些记录。
    """Without this the two declared legacy entries are unverifiable.

    Neither table is in `REGISTRY_SCHEMA_SQL` any more, so every other test here skips them by
    table presence, and a typo in either the table or the column name would pass while a
    retained registry kept the rows.
    """
    db_path = _legacy_registry(tmp_path)

    deleted = delete_prediction_generation(db_path, "doomed")

    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM holdout_evaluations").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM holdout_staging").fetchone()[0] == 0
    assert deleted["holdout_evaluations"] == 1
    assert deleted["holdout_staging"] == 1


def test_the_legacy_tables_are_reached_by_the_declared_list_not_the_pragma(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 这两张表都没有指向任一父表的外键，因此无法从外键关系推导出它们。
    """They carry no foreign key to either parent, so nothing derives them."""
    db_path = _legacy_registry(tmp_path)

    with sqlite3.connect(db_path) as db:
        derived = {table for table, _ in _referencing_tables(db, "backtest_runs", "backtest_hash")}
        derived |= {
            table for table, _ in _referencing_tables(db, "prediction_sets", "prediction_hash")
        }
    assert "holdout_evaluations" not in derived
    assert "holdout_staging" not in derived


def test_deleting_one_backtest_cleans_the_legacy_rows_naming_it(tmp_path: Path) -> None:
    # 中文说明
    # 单独删除一次回测时会保留预测集，因此删除操作不会通过预测哈希找到这些旧版记录，
    # 它们就会继续指向一个已不存在的回测。
    """A standalone backtest delete keeps the prediction set, so the legacy rows are not reached
    through the prediction hash and would keep naming a backtest that no longer exists."""
    db_path = _legacy_registry(tmp_path)

    deleted = delete_backtest(db_path, "bt_doomed")

    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM holdout_evaluations").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM holdout_staging").fetchone()[0] == 0
        assert (
            db.execute(
                "SELECT COUNT(*) FROM prediction_sets WHERE prediction_hash = 'doomed'"
            ).fetchone()[0]
            == 1
        )
    assert deleted["holdout_evaluations"] == 1
    assert deleted["holdout_staging"] == 1


def test_a_registry_without_the_legacy_tables_is_unaffected(tmp_path: Path) -> None:
    # 中文说明
    # 处理显式声明的条目前会先检查对应的表是否存在，不会假定表一定存在。
    """The declared entries are guarded by table presence, not assumed to exist."""
    db_path = _registry(tmp_path)

    deleted = delete_prediction_generation(db_path, "doomed")

    assert "holdout_evaluations" not in deleted
    assert "holdout_staging" not in deleted


# `delete_backtest`：在同一批留出集预测上运行另一种策略时，
# 留出集回测笔记本用它执行替换操作。旧版实现手工列举了三张表，
# 导致 `backtest_fold_metrics` 和 `cohort_metrics` 中留下了指向已删除回测的记录。


def test_deleting_one_backtest_leaves_no_row_referencing_it(tmp_path: Path) -> None:
    db_path = _registry(tmp_path)

    delete_backtest(db_path, "bt_doomed")

    with sqlite3.connect(db_path) as db:
        remaining = {
            table: db.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} = 'bt_doomed'"
            ).fetchone()[0]
            for table, column in (
                ("backtest_runs", "backtest_hash"),
                ("backtest_metrics", "backtest_hash"),
                ("backtest_fold_metrics", "backtest_hash"),
                ("cohort_metrics", "leader_hash"),
                ("backtest_paired_metrics", "challenger_hash"),
                ("backtest_paired_metrics", "benchmark_hash"),
            )
        }
        db.execute("PRAGMA foreign_keys = ON")
        orphans = db.execute("PRAGMA foreign_key_check").fetchall()
    assert remaining == dict.fromkeys(remaining, 0)
    assert orphans == []
    assert not (db_path.parent / "backtest" / "bt_doomed").exists()


def test_deleting_one_backtest_keeps_its_prediction_set_and_the_other_backtest(
    tmp_path: Path,
) -> None:
    db_path = _registry(tmp_path)

    deleted = delete_backtest(db_path, "bt_doomed")

    with sqlite3.connect(db_path) as db:
        for table, column, value, expected in (
            ("prediction_sets", "prediction_hash", "doomed", 1),
            ("fold_metrics", "prediction_hash", "doomed", 2),
            ("backtest_runs", "backtest_hash", "bt_keeper", 1),
            ("backtest_fold_metrics", "backtest_hash", "bt_keeper", 1),
        ):
            n = db.execute(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (value,))
            assert n.fetchone()[0] == expected, f"{table}.{column}"
    assert (db_path.parent / "predictions" / "doomed").is_dir()
    assert deleted["backtest_runs"] == 1
    assert deleted["backtest_paired_metrics"] == 2
    assert "prediction_sets" not in deleted
