# 中文说明
# 测试夹具的注册库只保留有夹具自身产物为据的训练运行。
#
# 九个 CI 测试夹具的注册库都是从生产环境整体复制的，随附产物却经过子采样，因此每条复制来的训练运行记录绑定的都是夹具中从未有过的文件。对于使用同一产物的不同版本拟合的运行，`register_training_run` 会拒绝添加。这一行为是正确的，也使两个案例在 2026-09-07 重新生成时停在了 `06_linear`。这些测试确保生成器在注册任何内容之前，先通过清理操作删除过时的行。
"""A fixture registry keeps only the training runs its own artifacts back.

The nine CI fixture registries were copied whole from production while the artifacts
beside them were subsampled, so every copied training run pins a file the fixture has
never held. `register_training_run` refuses to add a run fitted on a different vintage
of the same artifact, which is correct and which stopped the 2026-09-07 regeneration at
`06_linear` for two case studies. These tests pin the
pruning that clears the stale rows before the generator registers anything.
"""

import json
import sqlite3

import polars as pl
import pytest

from tests.fixture_registry import (
    capture_backed_prediction_rows,
    delete_training_runs,
    pinned_input_shas,
    prune_stale_training_runs,
    restore_backed_prediction_rows,
    sha256_file,
    shipped_artifact_shas,
    stale_training_runs,
)
from tests.generate_intermediates import registers_training_runs

SCHEMA = """
CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, label TEXT, spec_json TEXT);
CREATE TABLE prediction_sets (prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT);
CREATE TABLE prediction_metrics (prediction_hash TEXT PRIMARY KEY, ic_mean REAL);
CREATE TABLE prediction_coverage (prediction_hash TEXT PRIMARY KEY, n_expected INTEGER);
CREATE TABLE fold_metrics (prediction_hash TEXT, fold_id INTEGER, ic REAL);
CREATE TABLE backtest_runs (backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT);
CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, sharpe REAL);
CREATE TABLE backtest_fold_metrics (backtest_hash TEXT, fold_id INTEGER, sharpe REAL);
CREATE TABLE cohort_metrics (cohort_type TEXT, stage TEXT, leader_hash TEXT);
CREATE TABLE official_population_members (population_hash TEXT, member_hash TEXT, ordinal INTEGER);
"""


def _spec(**artifacts: str) -> str:
    return json.dumps(
        {
            "computation": {
                "input_data_spec": {
                    "artifacts": {
                        name: {"sha256": sha, "size": 1} for name, sha in artifacts.items()
                    }
                }
            }
        }
    )


@pytest.fixture
def case_dir(tmp_path):
    # 中文说明
    # 一个随附一个特征面板、一个标签及配套注册库的案例。
    """A case study shipping one feature panel and one label, with a registry beside it."""
    (tmp_path / "features").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "run_log").mkdir()
    pl.DataFrame({"symbol": ["A"], "x": [1.0]}).write_parquet(
        tmp_path / "features/financial.parquet"
    )
    pl.DataFrame({"symbol": ["A"], "y": [1.0]}).write_parquet(
        tmp_path / "labels/fwd_ret_1d.parquet"
    )
    db = sqlite3.connect(str(tmp_path / "run_log" / "registry.db"))
    db.executescript(SCHEMA)
    db.commit()
    db.close()
    return tmp_path


def _connect(case_dir):
    return sqlite3.connect(str(case_dir / "run_log" / "registry.db"))


def test_shipped_shas_are_keyed_by_digest_not_by_artifact_name(case_dir):
    shipped = shipped_artifact_shas(case_dir)
    assert shipped == {
        sha256_file(case_dir / "features/financial.parquet"): "features/financial.parquet",
        sha256_file(case_dir / "labels/fwd_ret_1d.parquet"): "labels/fwd_ret_1d.parquet",
    }


def test_a_sha256_prefixed_pin_compares_against_the_bare_digest():
    # 中文说明
    # `feature_artifacts` 在一种数据结构中写入 `sha256:<hex>`，在另一种结构中只写十六进制值。
    #
    # 读取带前缀的形式时，如果不去掉前缀，每个这样的运行都会被误判为过时，导致夹具中确实存在的总体被删除。
    """`feature_artifacts` writes `sha256:<hex>` in one shape and bare hex in the other.

    Reading the prefixed form without stripping it makes every such run look stale, which
    would delete a population the fixture does hold.
    """
    assert pinned_input_shas(_spec(financial="sha256:" + "a" * 64)) == {"financial": "a" * 64}


def test_a_run_fitted_on_a_shipped_artifact_is_not_stale(case_dir):
    on_disk = sha256_file(case_dir / "features/financial.parquet")
    db = _connect(case_dir)
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_local", "fwd_ret_1d", _spec(financial=on_disk)),
    )
    db.commit()
    assert stale_training_runs(db, case_dir) == {}
    db.close()


def test_a_run_pinning_an_artifact_the_fixture_lacks_is_stale_and_names_the_pin(case_dir):
    db = _connect(case_dir)
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_copied", "fwd_ret_1d", _spec(financial="b" * 64)),
    )
    db.commit()
    assert stale_training_runs(db, case_dir) == {"t_copied": {"financial": "b" * 64}}
    db.close()


def test_a_run_pinning_nothing_is_never_stale(case_dir):
    # 中文说明
    # 不含 `input_data_spec.artifacts` 块的规格没有声明任何需要核验的产物。
    """A spec with no `input_data_spec.artifacts` block makes no claim to check."""
    db = _connect(case_dir)
    db.execute("INSERT INTO training_runs VALUES (?,?,?)", ("t_bare", "fwd_ret_1d", "{}"))
    db.commit()
    assert stale_training_runs(db, case_dir) == {}
    db.close()


def test_deleting_a_training_run_takes_its_whole_downstream_surface(case_dir):
    # 中文说明
    # SQLite 没有强制执行外键约束，因此必须显式写出级联删除操作。
    #
    # 如果只删除 `training_runs` 中的记录，预测集、指标和回测记录就仍会指向已不存在的行。下游程序看到这样的注册库，会认为它已经损坏，而不是经过了清理。
    """SQLite leaves the foreign keys unenforced, so the cascade has to be spelled out.

    Deleting `training_runs` alone leaves prediction sets, metrics and backtests pointing
    at a row that is gone, which reads downstream as a corrupt registry rather than a
    pruned one.
    """
    db = _connect(case_dir)
    db.execute("INSERT INTO training_runs VALUES ('t','fwd_ret_1d','{}')")
    db.execute("INSERT INTO prediction_sets VALUES ('p','t','validation')")
    db.execute("INSERT INTO prediction_metrics VALUES ('p', 0.1)")
    db.execute("INSERT INTO prediction_coverage VALUES ('p', 10)")
    db.execute("INSERT INTO fold_metrics VALUES ('p', 0, 0.1)")
    db.execute("INSERT INTO backtest_runs VALUES ('b','p','signal')")
    db.execute("INSERT INTO backtest_metrics VALUES ('b', 1.0)")
    db.execute("INSERT INTO backtest_fold_metrics VALUES ('b', 0, 1.0)")
    db.execute("INSERT INTO cohort_metrics VALUES ('stagelabel','signal','b')")
    db.execute("INSERT INTO official_population_members VALUES ('pop','p',0)")
    db.commit()

    delete_training_runs(db, {"t"})

    for table in (
        "training_runs",
        "prediction_sets",
        "prediction_metrics",
        "prediction_coverage",
        "fold_metrics",
        "backtest_runs",
        "backtest_metrics",
        "backtest_fold_metrics",
        "cohort_metrics",
        "official_population_members",
    ):
        assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    db.close()


def test_pruning_keeps_the_runs_the_fixture_backs_and_drops_only_the_rest(case_dir):
    on_disk = sha256_file(case_dir / "features/financial.parquet")
    db = _connect(case_dir)
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_local", "fwd_ret_1d", _spec(financial=on_disk)),
    )
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_copied", "fwd_ret_1d", _spec(financial="b" * 64)),
    )
    db.execute("INSERT INTO prediction_sets VALUES ('p_local','t_local','validation')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_copied','t_copied','validation')")
    db.commit()
    db.close()

    summary = prune_stale_training_runs(case_dir)
    assert summary["training_runs_pruned"] == 1
    assert summary["example"]["training_hash"] == "t_copied"

    db = _connect(case_dir)
    assert [r[0] for r in db.execute("SELECT training_hash FROM training_runs")] == ["t_local"]
    assert [r[0] for r in db.execute("SELECT prediction_hash FROM prediction_sets")] == ["p_local"]
    db.close()


def test_pruning_a_case_study_with_no_registry_yet_is_a_no_op(tmp_path):
    assert prune_stale_training_runs(tmp_path) == {}


def test_pruning_is_idempotent(case_dir):
    db = _connect(case_dir)
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_copied", "fwd_ret_1d", _spec(financial="b" * 64)),
    )
    db.commit()
    db.close()
    assert prune_stale_training_runs(case_dir)["training_runs_pruned"] == 1
    assert prune_stale_training_runs(case_dir)["training_runs_pruned"] == 0


@pytest.mark.parametrize(
    ("stem", "registers"),
    [
        ("01_feasibility_analysis", False),
        ("02_labels", False),
        ("03_financial_features", False),
        ("04_model_based_features", False),
        ("05_evaluation", False),
        ("06_linear", True),
        ("07_gbm", True),
        # us_firm_characteristics 没有基于模型的特征阶段，因此首次注册训练运行的是阶段 05，而不是 06。如果根据阶段编号确定清理时点，那么等到清理时，该笔记本已经基于复制来的行完成了注册。
        ("05_linear", True),
        ("04_evaluation", False),
    ],
)
def test_the_prune_happens_before_the_first_stage_that_registers(tmp_path, stem, registers):
    assert registers_training_runs(tmp_path / f"{stem}.py") is registers


def test_a_resample_keeps_the_rows_that_name_a_shipped_artifact(case_dir):
    # 中文说明
    # 从生产环境重建注册库时，必须保留对先前生成过程中写入的产物的引用。
    #
    # `sample_registry_for_tests.py` 会删除注册库文件，再根据生产数据重建注册库，同时将 `run_log/predictions/` 保留在原处。因此，如果不保留这些行，生成器产出的每个产物都会失去唯一引用它的记录。`sp500_equity_option_analytics` 中有 39 个这样的目录。
    """A rebuild from production must not strand the artifacts a generation wrote.

    `sample_registry_for_tests.py` unlinks the registry and rebuilds it from production
    while leaving `run_log/predictions/` in place, so without this every artifact the
    generator produced loses the only row that names it - 39 such directories on
    `sp500_equity_option_analytics`.
    """
    (case_dir / "run_log" / "predictions" / "p_local").mkdir(parents=True)
    (case_dir / "run_log" / "predictions" / "p_local" / "predictions.parquet").write_bytes(b"")
    db_path = case_dir / "run_log" / "registry.db"
    db = _connect(case_dir)
    db.execute("INSERT INTO training_runs VALUES ('t_local','fwd_ret_1d','{}')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_local','t_local','validation')")
    db.execute("INSERT INTO prediction_metrics VALUES ('p_local', 0.5)")
    db.commit()
    db.close()

    captured = capture_backed_prediction_rows(db_path, case_dir)

    # 重建时，用一个只含生产环境记录的注册库替换原注册库。
    db_path.unlink()
    db = _connect(case_dir)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO training_runs VALUES ('t_prod','fwd_ret_1d','{}')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_prod','t_prod','validation')")
    db.commit()
    db.close()

    restore_backed_prediction_rows(db_path, captured)

    db = _connect(case_dir)
    assert sorted(r[0] for r in db.execute("SELECT prediction_hash FROM prediction_sets")) == [
        "p_local",
        "p_prod",
    ]
    assert db.execute(
        "SELECT ic_mean FROM prediction_metrics WHERE prediction_hash='p_local'"
    ).fetchone() == (0.5,)
    db.close()


def test_a_restored_row_replaces_the_production_row_for_the_same_hash(case_dir):
    # 中文说明
    # 两个注册库包含相同哈希值时，应以根据随附文件实测得到的行为准。
    #
    # 生产环境的指标描述的是生产产物，而夹具随附的只是一个子样本。如果保留生产环境的行，对于一个只含 66 天 IC 数据的 Parquet 文件，夹具就会声称其 IC 覆盖了 2104 天。
    """Where both registries carry the hash, the row measured on the shipped file wins.

    Production's metrics describe the production artifact; the fixture ships a subsample.
    Keeping production's row would leave the fixture claiming 2104 IC days for a parquet
    holding 66.
    """
    (case_dir / "run_log" / "predictions" / "p").mkdir(parents=True)
    db_path = case_dir / "run_log" / "registry.db"
    db = _connect(case_dir)
    db.execute("INSERT INTO training_runs VALUES ('t','fwd_ret_1d','{}')")
    db.execute("INSERT INTO prediction_sets VALUES ('p','t','validation')")
    db.execute("INSERT INTO prediction_metrics VALUES ('p', 0.5)")
    db.commit()
    db.close()
    captured = capture_backed_prediction_rows(db_path, case_dir)

    db_path.unlink()
    db = _connect(case_dir)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO training_runs VALUES ('t','fwd_ret_1d','{}')")
    db.execute("INSERT INTO prediction_sets VALUES ('p','t','validation')")
    db.execute("INSERT INTO prediction_metrics VALUES ('p', 9.9)")
    db.commit()
    db.close()

    restore_backed_prediction_rows(db_path, captured)
    db = _connect(case_dir)
    assert db.execute(
        "SELECT ic_mean FROM prediction_metrics WHERE prediction_hash='p'"
    ).fetchone() == (0.5,)
    assert db.execute("SELECT COUNT(*) FROM prediction_sets").fetchone()[0] == 1
    db.close()


def test_capturing_from_a_fixture_with_no_prediction_directories_returns_nothing(case_dir):
    assert capture_backed_prediction_rows(case_dir / "run_log" / "registry.db", case_dir) == {}


def _run_dir(case_dir, subdir: str, name: str):
    path = case_dir / "run_log" / subdir / name
    path.mkdir(parents=True)
    (path / "spec.json").write_text("{}")
    return path


def test_pruning_removes_the_directories_its_rows_named_and_any_no_row_names(case_dir):
    # 中文说明
    # 一条记录被清理后，其目录仍留在磁盘上，导致 `register_training_run` 在下一次生成时拒绝相同的规格哈希值，并报错“immutable training spec artifact conflict”（不可变训练规格产物冲突）。这使 cme_futures 夹具在 2026-12-02 生成时停在了 06_linear。
    """A pruned row's directory, left behind, made `register_training_run` refuse the next
    generation's identical spec hash ("immutable training spec artifact conflict"), which
    stopped the cme_futures fixture at 06_linear on 2026-12-02."""
    on_disk = sha256_file(case_dir / "features/financial.parquet")
    db = _connect(case_dir)
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_local", "fwd_ret_1d", _spec(financial=on_disk)),
    )
    db.execute(
        "INSERT INTO training_runs VALUES (?,?,?)",
        ("t_copied", "fwd_ret_1d", _spec(financial="b" * 64)),
    )
    db.execute("INSERT INTO prediction_sets VALUES ('p_local','t_local','validation')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_copied','t_copied','validation')")
    db.execute("INSERT INTO backtest_runs VALUES ('b_copied','p_copied','signal')")
    db.commit()
    db.close()
    kept = [_run_dir(case_dir, "training", "t_local"), _run_dir(case_dir, "predictions", "p_local")]
    gone = [
        _run_dir(case_dir, "training", "t_copied"),
        _run_dir(case_dir, "predictions", "p_copied"),
        _run_dir(case_dir, "backtest", "b_copied"),
        _run_dir(case_dir, "training", "t_never_registered"),
    ]

    prune_stale_training_runs(case_dir)

    assert all(path.is_dir() for path in kept)
    assert not any(path.exists() for path in gone)


def test_a_fixture_with_no_stale_rows_still_loses_its_unnamed_directories(case_dir):
    # 中文说明
    # 2026-12-02 发生故障时，根本没有过时的行：前一次生成时已经将其清理，只留下了目录。
    """The 2026-12-02 failure had no stale row at all: the previous generation had
    already pruned it, and only the directory remained."""
    orphan = _run_dir(case_dir, "training", "fbbd0cddd9b3")
    summary = prune_stale_training_runs(case_dir)
    assert summary["training_runs_pruned"] == 0
    assert not orphan.exists()
