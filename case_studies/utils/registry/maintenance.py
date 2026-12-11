# 中文说明
# 对语义重复的回测执行可审计的幂等维护操作。
"""Auditable, idempotent maintenance for semantically duplicate backtests."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .specs import (
    IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
    backtest_hash_from_parts,
    canonical_json,
    prediction_hash_from_parts,
    project_training_identity,
    training_hash_from_spec,
)
from .store import _git_hash, _open_registry, _prediction_dir, _save_json, _training_dir, _utc_now

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


@dataclass(frozen=True)
class DuplicateBacktest:
    keep_hash: str
    drop_hashes: tuple[str, ...]


@dataclass(frozen=True)
class TrainingIdentityMigration:
    source_training_hash: str
    target_training_hash: str
    prediction_map: dict[str, str]
    migrated_fields: tuple[str, ...]
    created: bool

    def with_created(self, created: bool) -> TrainingIdentityMigration:
        return replace(self, created=created)


_MIGRATABLE_FIELDS = frozenset({"computation.source_identity"})


def _normalized_training_identity(spec: dict[str, Any]) -> dict[str, Any]:
    projection = project_training_identity(spec)
    common = {
        "family": projection["family"],
        "label": projection["label"],
        "seed": projection["seed"],
        "execution_tier": projection["execution_tier"],
    }
    if spec["identity_version"] == IDENTITY_VERSION:
        computation = projection["computation"]
    else:
        computation = {
            key: value
            for key, value in projection.items()
            if key not in {*common, "identity_version", "resolved_spec_schema"}
        }
    return {**common, "computation": copy.deepcopy(computation)}


def _remove_path(record: dict[str, Any], path: str) -> None:
    parts = path.split(".")
    parent: Any = record
    for part in parts[:-1]:
        if not isinstance(parent, dict) or part not in parent:
            return
        parent = parent[part]
    if isinstance(parent, dict):
        parent.pop(parts[-1], None)


def _first_difference(left: Any, right: Any, prefix: str = "") -> str:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                return path
            difference = _first_difference(left[key], right[key], path)
            if difference:
                return difference
        return ""
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{prefix}.length"
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            difference = _first_difference(left_item, right_item, f"{prefix}[{index}]")
            if difference:
                return difference
        return ""
    return "" if left == right else prefix


def _artifact_manifest(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _row(db: sqlite3.Connection, table: str, key: str, value: str) -> dict[str, Any] | None:
    cursor = db.execute(f'SELECT * FROM "{table}" WHERE "{key}" = ?', (value,))
    values = cursor.fetchone()
    if values is None:
        return None
    return dict(zip((column[0] for column in cursor.description), values, strict=True))


def _insert_record(db: sqlite3.Connection, table: str, record: dict[str, Any]) -> None:
    columns = tuple(record)
    placeholders = ",".join("?" for _ in columns)
    column_sql = ",".join(f'"{column}"' for column in columns)
    db.execute(
        f'INSERT INTO "{table}" ({column_sql}) VALUES ({placeholders})',
        tuple(record[column] for column in columns),
    )


def _reconcile_table_schema(
    source_db: sqlite3.Connection,
    target_db: sqlite3.Connection,
    table: str,
) -> None:
    source_columns = source_db.execute(f'PRAGMA table_info("{table}")').fetchall()
    target_names = {row[1] for row in target_db.execute(f'PRAGMA table_info("{table}")').fetchall()}
    for column in source_columns:
        name = str(column[1])
        if name in target_names:
            continue
        declared_type = str(column[2] or "TEXT")
        target_db.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {declared_type}')


def _validate_manifest_files(model_root: Path, manifest: Path) -> None:
    try:
        files = json.loads(manifest.read_text()).get("files")
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        raise ValueError(f"invalid fitted-state manifest: {manifest}") from exc
    if not isinstance(files, dict) or not files:
        raise ValueError(f"empty fitted-state manifest: {manifest}")
    for relative, expected_digest in files.items():
        artifact = model_root / relative
        if (
            not artifact.is_file()
            or hashlib.sha256(artifact.read_bytes()).hexdigest() != expected_digest
        ):
            raise ValueError(f"fitted-state manifest mismatch: {artifact}")


def _validate_fitted_state(source: Any, spec: dict[str, Any]) -> None:
    computation = spec.get("computation", spec)
    model = computation.get("model")
    cv = computation.get("cv")
    schedule = computation.get("checkpoint_schedule")
    if not isinstance(model, dict) or not isinstance(cv, dict) or not isinstance(schedule, list):
        raise ValueError("source training spec does not declare its fitted-state population")
    folds = cv.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("source training spec does not declare any folds")
    fold_ids = tuple(int(fold["fold"]) for fold in folds)
    config_name = spec.get("config_name")
    if not isinstance(config_name, str) or not config_name:
        raise ValueError("source training spec has no fitted-state config name")
    model_root = source.root / "run_log" / "training" / source.hash / "models"
    family = str(spec["family"])
    if family == "deep_learning":
        try:
            checkpoints = tuple(int(item["value"]) for item in schedule)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("deep-learning fitted state requires numeric checkpoints") from exc
        architecture = str(model.get("class"))
        if model.get("implementation") == "darts":
            from case_studies.utils.darts_forecasting import validate_darts_checkpoint_population

            validate_darts_checkpoint_population(
                model_root,
                config_name=config_name,
                fold_ids=fold_ids,
                checkpoints=checkpoints,
                architecture=architecture,
            )
        else:
            from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

            validate_deep_checkpoint_population(
                model_root,
                config_name=config_name,
                fold_ids=fold_ids,
                checkpoints=checkpoints,
                architecture=architecture,
            )
        return
    if family == "tabular_dl":
        manifests = tuple(
            model_root / config_name / f"fold_{fold_id:02d}" / "manifest.json"
            for fold_id in fold_ids
        )
    else:
        manifests = (model_root / "manifest.json",)
    for manifest in manifests:
        _validate_manifest_files(model_root, manifest)


def _clone_prediction_records(
    source_db: sqlite3.Connection,
    target_db: sqlite3.Connection,
    source_hash: str,
    target_hash: str,
    target_training_hash: str,
) -> None:
    prediction = _row(source_db, "prediction_sets", "prediction_hash", source_hash)
    assert prediction is not None
    prediction.update(
        prediction_hash=target_hash,
        training_hash=target_training_hash,
        created_at=_utc_now(),
    )
    _insert_record(target_db, "prediction_sets", prediction)
    for table in ("prediction_coverage", "prediction_metrics"):
        record = _row(source_db, table, "prediction_hash", source_hash)
        if record is not None:
            record["prediction_hash"] = target_hash
            _insert_record(target_db, table, record)
    cursor = source_db.execute(
        "SELECT * FROM fold_metrics WHERE prediction_hash = ?", (source_hash,)
    )
    columns = tuple(column[0] for column in cursor.description)
    for values in cursor.fetchall():
        record = dict(zip(columns, values, strict=True))
        record["prediction_hash"] = target_hash
        _insert_record(target_db, "fold_metrics", record)


def _existing_migration(
    study: Study,
    source_training_hash: str,
    target_training_hash: str,
    target_spec: dict[str, Any],
    migrated_fields: tuple[str, ...],
) -> TrainingIdentityMigration | None:
    target_root = study.storage_root(target_spec["execution_tier"])
    with closing(_open_registry(target_root)) as db:
        record = _row(
            db,
            "training_identity_migrations",
            "target_training_hash",
            target_training_hash,
        )
        target_exists = _row(db, "training_runs", "training_hash", target_training_hash)
    if record is None:
        if target_exists is not None:
            raise ValueError(
                f"target training identity {target_training_hash} already exists without an "
                "equivalence record"
            )
        return None
    if (
        record["source_training_hash"] != source_training_hash
        or json.loads(record["target_spec_json"]) != target_spec
    ):
        raise ValueError(f"target training identity {target_training_hash} has another migration")
    proof = json.loads(record["proof_json"])
    if proof.get("migrated_fields") != list(migrated_fields):
        raise ValueError(f"target training identity {target_training_hash} has another proof scope")
    prediction_map = json.loads(record["prediction_map_json"])
    from case_studies.research.results import PredictionResult, Result, TrainingResult

    training = Result.open(study, target_training_hash, include_preview=True)
    if not isinstance(training, TrainingResult) or not training.complete:
        raise ValueError(f"recorded target training identity {target_training_hash} is incomplete")
    for prediction_hash in prediction_map.values():
        prediction = Result.open(study, prediction_hash, include_preview=True)
        if not isinstance(prediction, PredictionResult) or not prediction.complete:
            raise ValueError(f"recorded target prediction {prediction_hash} is incomplete")
    return TrainingIdentityMigration(
        source_training_hash,
        target_training_hash,
        prediction_map,
        migrated_fields,
        False,
    )


def migrate_equivalent_training_identity(
    study: Study,
    source_training_hash: str,
    target_spec: dict[str, Any],
    *,
    migrated_fields: tuple[str, ...] = ("computation.source_identity",),
) -> TrainingIdentityMigration:
    # 中文说明
    # 在无需重新拟合的情况下，为已证实等价的训练标识生成相应的记录和产物。
    #
    # **仅适用于训练记录。因果运行记录没有迁移途径，必须重新拟合。** 因果运行由
    # ``register_causal_run`` 注册到 ``causal_runs`` 中，其标识的计算用到了
    # ``CAUSAL_RUNNER_VERSION``，因此提升声明的版本号会改变每个案例研究中的所有因果运行标识，
    # 就像改变训练标识一样，而此函数不会处理这些因果运行。
    # 要支持因果运行，仅扩大类型范围还不够。本函数依赖 ``TrainingResult``、
    # 预测标识映射，以及 ``training_identity_migrations`` 中以源训练哈希和目标训练哈希
    # 为键的证明记录。因果运行要实现等价迁移，需要自己的迁移记录、自己的
    # 标识规范化方法，以及与 ``_validate_fitted_state`` 对应的因果运行验证函数。
    #
    # 这里特意说明这一点，是因为会话中会依据此函数估算重跑成本。如果看到“已有
    # 迁移脚本”就断定提升版本号的成本很低，就会漏算所有因果分析工作完整重新拟合一次的成本，
    # 而这项遗漏要等到给出估算后
    # 才会被发现。
    """Materialize a proven equivalent training identity without fitting again.

    **Training rows only. Causal rows have no migration path and refit.** Causal runs are
    registered by ``register_causal_run`` into ``causal_runs``, whose identity consumes
    ``CAUSAL_RUNNER_VERSION``, so a declared-version bump moves every causal identity in
    every case study exactly as it moves the training ones - and nothing here reaches them.
    Reaching them is not a type widening: this function is built around a ``TrainingResult``,
    a prediction map, and a proof record in ``training_identity_migrations`` keyed by source
    and target training hash, and a causal equivalent needs its own migration record, its own
    identity normalization and a causal counterpart to ``_validate_fitted_state``.

    Say so here because this is the function a session prices a re-run off. Reading "a
    migration script exists" and concluding a version bump is cheap is short by a full refit
    for whatever part of the work is causal, and that is discovered after the estimate has
    been given.
    """
    from case_studies.research.results import PredictionResult, Result, TrainingResult

    study.require_writable()
    if target_spec.get("identity_version") not in SUPPORTED_IDENTITY_VERSIONS:
        raise ValueError("target spec must use a supported identity version")
    if not migrated_fields or not set(migrated_fields) <= _MIGRATABLE_FIELDS:
        raise ValueError(f"unsupported migrated fields: {sorted(set(migrated_fields))}")
    target_training_hash = training_hash_from_spec(target_spec)
    if target_training_hash == source_training_hash:
        raise ValueError("source and target already have the same training identity")

    source = Result.open(study, source_training_hash, include_preview=True)
    if not isinstance(source, TrainingResult) or not source.complete:
        raise ValueError(f"source {source_training_hash} is not a complete training result")
    source_spec = source.spec()
    if source_spec.get("config_name") != target_spec.get("config_name"):
        raise ValueError("training artifact config_name differs between source and target")
    source_identity = _normalized_training_identity(source_spec)
    target_identity = _normalized_training_identity(target_spec)
    for path in migrated_fields:
        _remove_path(source_identity, path)
        _remove_path(target_identity, path)
    difference = _first_difference(source_identity, target_identity)
    if difference:
        raise ValueError(f"training computations differ at {difference}")

    existing = _existing_migration(
        study,
        source_training_hash,
        target_training_hash,
        target_spec,
        migrated_fields,
    )
    if existing is not None:
        return existing

    _validate_fitted_state(source, source_spec)
    source_training_dir = _training_dir(source.root, source_training_hash)
    source_manifest = _artifact_manifest(source_training_dir)
    with closing(sqlite3.connect(source.root / "run_log" / "registry.db")) as source_db:
        source_db.row_factory = sqlite3.Row
        training_record = _row(source_db, "training_runs", "training_hash", source_training_hash)
        assert training_record is not None
        prediction_rows = source_db.execute(
            "SELECT prediction_hash, checkpoint_value, checkpoint_kind, split "
            "FROM prediction_sets WHERE training_hash = ? ORDER BY prediction_hash",
            (source_training_hash,),
        ).fetchall()
        if not prediction_rows:
            raise ValueError(f"source {source_training_hash} has no prediction results")
        prediction_map: dict[str, str] = {}
        prediction_manifests: dict[str, dict[str, str]] = {}
        for prediction_row in prediction_rows:
            source_prediction_hash = str(prediction_row[0])
            prediction = Result.open(study, source_prediction_hash, include_preview=True)
            if not isinstance(prediction, PredictionResult) or not prediction.complete:
                raise ValueError(f"source prediction {source_prediction_hash} is incomplete")
            target_prediction_hash = prediction_hash_from_parts(
                target_training_hash,
                prediction_row[1],
                prediction_row[3],
                checkpoint_kind=prediction_row[2],
                identity_version=target_spec["identity_version"],
            )
            if target_prediction_hash in prediction_map.values():
                raise ValueError("source predictions collapse to one target identity")
            prediction_map[source_prediction_hash] = target_prediction_hash
            prediction_manifests[source_prediction_hash] = _artifact_manifest(
                _prediction_dir(prediction.root, source_prediction_hash)
            )

        target_root = study.storage_root(target_spec["execution_tier"])
        target_training_dir = _training_dir(target_root, target_training_hash)
        target_prediction_dirs = {
            source_hash: _prediction_dir(target_root, target_hash)
            for source_hash, target_hash in prediction_map.items()
        }
        collisions = [
            path
            for path in (target_training_dir, *target_prediction_dirs.values())
            if path.exists()
        ]
        if collisions:
            raise ValueError(f"target artifact paths already exist: {collisions}")
        with closing(_open_registry(target_root)) as target_db:
            if any(
                _row(target_db, "prediction_sets", "prediction_hash", target_hash) is not None
                for target_hash in prediction_map.values()
            ):
                raise ValueError("a target prediction identity already exists")

        token = uuid.uuid4().hex
        staged_training = target_training_dir.with_name(f".{target_training_hash}.{token}.tmp")
        staged_predictions = {
            source_hash: target_dir.with_name(f".{target_dir.name}.{token}.tmp")
            for source_hash, target_dir in target_prediction_dirs.items()
        }
        finalized: list[Path] = []
        try:
            shutil.copytree(source_training_dir, staged_training)
            _save_json(staged_training / "spec.json", target_spec)
            for source_hash, staged in staged_predictions.items():
                shutil.copytree(_prediction_dir(source.root, source_hash), staged)
            staged_source_manifest = dict(source_manifest)
            staged_source_manifest.pop("spec.json", None)
            staged_target_manifest = _artifact_manifest(staged_training)
            staged_target_manifest.pop("spec.json", None)
            if staged_target_manifest != staged_source_manifest:
                raise RuntimeError("staged training artifacts differ from the proven source")
            for source_hash, staged in staged_predictions.items():
                if _artifact_manifest(staged) != prediction_manifests[source_hash]:
                    raise RuntimeError(
                        f"staged prediction artifacts differ from source {source_hash}"
                    )
            target_training_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_training, target_training_dir)
            finalized.append(target_training_dir)
            for source_hash, target_dir in target_prediction_dirs.items():
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_predictions[source_hash], target_dir)
                finalized.append(target_dir)

            with closing(_open_registry(target_root)) as target_db:
                target_db.execute("BEGIN IMMEDIATE")
                for table in (
                    "training_runs",
                    "prediction_sets",
                    "prediction_coverage",
                    "prediction_metrics",
                    "fold_metrics",
                ):
                    _reconcile_table_schema(source_db, target_db, table)
                if (
                    _row(target_db, "training_runs", "training_hash", target_training_hash)
                    is not None
                ):
                    raise ValueError(f"target training identity {target_training_hash} appeared")
                migrated_training = dict(training_record)
                migrated_training.update(
                    training_hash=target_training_hash,
                    family=target_spec["family"],
                    label=target_spec["label"],
                    config_name=target_spec.get("config_name"),
                    spec_json=canonical_json(target_spec),
                    created_at=_utc_now(),
                    git_commit=_git_hash(),
                    entry_point=f"identity-migration:{source_training_hash}",
                    identity_version=target_spec["identity_version"],
                    execution_tier=target_spec["execution_tier"],
                )
                _insert_record(target_db, "training_runs", migrated_training)
                for source_hash, target_hash in prediction_map.items():
                    _clone_prediction_records(
                        source_db,
                        target_db,
                        source_hash,
                        target_hash,
                        target_training_hash,
                    )
                proof = {
                    "migrated_fields": list(migrated_fields),
                    "source_artifacts": source_manifest,
                    "source_identity": project_training_identity(source_spec),
                    "source_predictions": prediction_manifests,
                    "target_identity": project_training_identity(target_spec),
                }
                _insert_record(
                    target_db,
                    "training_identity_migrations",
                    {
                        "target_training_hash": target_training_hash,
                        "source_training_hash": source_training_hash,
                        "target_spec_json": canonical_json(target_spec),
                        "prediction_map_json": canonical_json(prediction_map),
                        "proof_json": canonical_json(proof),
                        "created_at": _utc_now(),
                    },
                )
                target_db.commit()
        except Exception:
            for path in reversed(finalized):
                shutil.rmtree(path, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(staged_training, ignore_errors=True)
            for staged in staged_predictions.values():
                shutil.rmtree(staged, ignore_errors=True)

    return TrainingIdentityMigration(
        source_training_hash,
        target_training_hash,
        prediction_map,
        migrated_fields,
        True,
    )


def _referencing_tables(
    db: sqlite3.Connection, parent: str, parent_key: str
) -> list[tuple[str, str]]:
    # 中文说明
    # 返回数据库模式中所有指向 ``parent(parent_key)`` 的（表，列）组合。
    #
    # 这些组合直接从 ``PRAGMA foreign_key_list`` 读取，无需逐项列出，因此以后向数据库模式中
    # 添加表时，也无需记得在此补录。手工维护清单造成的缺陷正是本函数要解决的问题：
    # `cohort_metrics.leader_hash` 引用了
    # `backtest_runs`，却未列入清单。遗漏这项引用原本会悄然留下孤立记录，
    # 启用外键后则会引发 IntegrityError，使删除操作中止。
    """Every (table, column) in the schema that points at ``parent(parent_key)``.

    Read from ``PRAGMA foreign_key_list`` rather than written down, so a table added to the
    schema later is covered without anyone remembering to add it here. A hand-maintained list
    is what produced the defect this exists to close: `cohort_metrics.leader_hash` references
    `backtest_runs`, was not on the list, and with foreign keys enabled its absence turns a
    silent orphan into an IntegrityError that aborts the delete.
    """
    found: list[tuple[str, str]] = []
    tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    for table in tables:
        if table == parent:
            continue
        for fk in db.execute(f"PRAGMA foreign_key_list({table})"):
            # (id, seq, table, from, to, on_update, on_delete, match)，依次为外键标识、列序号、被引用表、引用列、被引用列、更新时的动作、删除时的动作和匹配规则。
            if fk[2] == parent and (fk[4] or parent_key) == parent_key:
                found.append((table, fk[3]))
    return found


# 数据库模式仅以文字说明这些引用，并未将其声明为外键，因此
# `PRAGMA foreign_key_list` 无法找到它们。这里逐项列出这些引用，并说明各自未设外键的原因。
#
# `backtest_paired_metrics.benchmark_hash` 既存储合成基准，也存储已注册的基准，两种情况同样常见。
# 例如，用来与策略比较的等权投资标的池在 backtest_runs 中没有对应记录，
# 因此设置外键会使这种常见情况无法入库。相邻的 `challenger_hash` 列则设有外键。
#
# `holdout_evaluations` 和 `holdout_staging` 都以研究锁为键，两表各自的三个
# 哈希列记录的是该锁的解析结果，并不指向相应表中的记录。
#
# 这条 PRAGMA 指令与这份清单互为补充，缺一不可。该指令涵盖以后新增且声明了外键的表，
# 清单则涵盖有意不声明外键的表。
# `test_delete_prediction_generation` 以 `REGISTRY_SCHEMA_SQL` 为准核对两者，因此新增未受外键约束的引用时，
# 如果遗漏了它，测试就会失败。
_UNENFORCED_BACKTEST_REFERENCES = (("backtest_paired_metrics", "benchmark_hash"),)
# 每张旧表只列一项，使用预测哈希列。两张表中的这两行各自标识一整代结果，
# 同时记录训练、预测和回测哈希。因此，如果也列出回测哈希列，
# 就会对同一行执行两次删除，两项也会相互掩盖错误：即使其中一项拼错，
# 另一项仍会删除该行，测试照样通过。如果一项声明写错了也无法使测试失败，
# 它就起不到保护作用。
_UNENFORCED_PREDICTION_REFERENCES = (
    ("holdout_evaluations", "holdout_prediction_hash"),
    ("holdout_staging", "holdout_prediction_hash"),
)
# 仅供 `delete_backtest` 使用，从回测一侧找到同样的两行。每行标识一代结果，
# 因此，如果删除了这一代的回测却保留其预测集，留下的这一行
# 就会记录一项对应回测已不存在的评估。为避免上述错误被掩盖，`delete_prediction_generation`
# 只使用预测哈希列。
_UNENFORCED_GENERATION_BACKTEST_REFERENCES = (
    ("holdout_evaluations", "holdout_backtest_hash"),
    ("holdout_staging", "holdout_backtest_hash"),
)


def _existing(db: sqlite3.Connection, refs: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return [(table, column) for table, column in refs if table in tables]


def _delete_backtest_rows(
    db: sqlite3.Connection, backtest_hashes: list[str], counts: dict[str, int]
) -> None:
    # 中文说明
    # 对每次回测，先删除引用它的行，再删除它在 ``backtest_runs`` 中的行，并将各表删除的行数计入 ``counts``。
    """Delete each backtest's referencing rows, then its ``backtest_runs`` row, into ``counts``."""
    backtest_refs = _referencing_tables(db, "backtest_runs", "backtest_hash") + _existing(
        db, _UNENFORCED_BACKTEST_REFERENCES
    )
    for backtest_hash in backtest_hashes:
        for table, column in backtest_refs:
            cur = db.execute(f"DELETE FROM {table} WHERE {column} = ?", (backtest_hash,))
            counts[table] = counts.get(table, 0) + cur.rowcount
        cur = db.execute("DELETE FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,))
        counts["backtest_runs"] = counts.get("backtest_runs", 0) + cur.rowcount


def delete_backtest(db_path: Path, backtest_hash: str) -> dict[str, int]:
    # 中文说明
    # 删除一次回测、引用它的所有行及其产物目录。
    #
    # 采用与 `delete_prediction_generation` 相同的级联删除方式，根据数据库模式确定关联表，适用于需要
    # 保留预测集的情况：对同一组留出集预测换用另一种策略进行回测，
    # 以取代原来的留出集回测。返回每张表删除的行数。
    """Delete one backtest, every row that references it, and its artifact directory.

    The same schema-derived cascade as `delete_prediction_generation`, for a backtest whose
    prediction set stays: a holdout backtest replaced by a different strategy on the same
    holdout predictions. Returns the row count deleted per table.
    """
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(str(db_path))) as db:
        db.execute("PRAGMA foreign_keys = ON")
        _delete_backtest_rows(db, [backtest_hash], counts)
        for table, column in _existing(db, _UNENFORCED_GENERATION_BACKTEST_REFERENCES):
            cur = db.execute(f"DELETE FROM {table} WHERE {column} = ?", (backtest_hash,))
            counts[table] = counts.get(table, 0) + cur.rowcount
        db.commit()
    directory = db_path.parent / "backtest" / backtest_hash
    if directory.is_dir():
        shutil.rmtree(directory)
    return {table: n for table, n in counts.items() if n}


def delete_prediction_generation(db_path: Path, prediction_hash: str) -> dict[str, int]:
    # 中文说明
    # 删除一个预测集、基于该预测集的所有回测，以及引用该预测集或这些回测的所有行。
    #
    # 返回每张表删除的行数，以便调用方具体说明删除了哪些内容，
    # 而不仅仅是声称删除成功。
    #
    # 子表从数据库模式中推导，无需逐一列出。只删除两类父记录却留下子记录，
    # 比保留整代结果更糟：父记录已不存在，因此不会有任何报告指出这些孤立记录，
    # 但从子表一侧进行连接查询时仍能找到它们。
    #
    # 此连接启用了外键。SQLite 默认对每个连接关闭外键，因此数据库模式中的
    # REFERENCES 子句默认不起约束作用。即使遗漏了某个子表，删除操作也会悄然成功，
    # 不会抛出异常。最初发布的版本恰好就有这个问题。
    """Delete one prediction set, every backtest on it, and every row that references either.

    Returns the row count deleted per table, so a caller can say what it removed rather than
    asserting it worked.

    The child tables are derived from the schema, not listed. Deleting the two parent rows and
    leaving the children is worse than leaving the generation in place: the parent is gone, so
    nothing reports the orphan, while a query joining from the child side still finds it.

    Foreign keys are enabled on this connection. SQLite leaves them off per connection, so the
    schema's REFERENCES clauses enforce nothing by default and a missed child table succeeds
    silently instead of raising - which is exactly how the first version of this shipped.
    """
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(str(db_path))) as db:
        db.execute("PRAGMA foreign_keys = ON")
        backtests = [
            row[0]
            for row in db.execute(
                "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ?",
                (prediction_hash,),
            )
        ]
        _delete_backtest_rows(db, backtests, counts)
        prediction_refs = _referencing_tables(db, "prediction_sets", "prediction_hash") + _existing(
            db, _UNENFORCED_PREDICTION_REFERENCES
        )
        for table, column in prediction_refs:
            cur = db.execute(f"DELETE FROM {table} WHERE {column} = ?", (prediction_hash,))
            counts[table] = counts.get(table, 0) + cur.rowcount
        cur = db.execute(
            "DELETE FROM prediction_sets WHERE prediction_hash = ?", (prediction_hash,)
        )
        counts["prediction_sets"] = cur.rowcount
        db.commit()

    run_log = db_path.parent
    for directory in [run_log / "predictions" / prediction_hash] + [
        run_log / "backtest" / backtest_hash for backtest_hash in backtests
    ]:
        if directory.is_dir():
            shutil.rmtree(directory)

    return {table: n for table, n in counts.items() if n}


def find_semantic_backtest_duplicates(db_path: Path) -> list[DuplicateBacktest]:
    # 中文说明
    # 查找仅在规格默认值上有差异的行，这些默认值经规范化后不影响回测标识。
    """Find rows differing only by normalized, identity-neutral spec defaults."""
    with closing(sqlite3.connect(str(db_path))) as db:
        rows = db.execute(
            "SELECT backtest_hash, prediction_hash, stage, spec_json FROM backtest_runs"
        ).fetchall()

    groups: dict[tuple[str, str | None, str], list[str]] = {}
    for stored_hash, prediction_hash, stage, spec_json in rows:
        if not spec_json:
            continue
        spec = json.loads(spec_json)
        semantic_hash = backtest_hash_from_parts(prediction_hash, spec)
        groups.setdefault((prediction_hash, stage, semantic_hash), []).append(stored_hash)

    duplicates = []
    for (_prediction_hash, _stage, semantic_hash), hashes in groups.items():
        if len(hashes) < 2:
            continue
        ordered = sorted(hashes)
        # 保留当前代码仍能通过哈希找到的那一行。规格每有一种写法，组内就有一行对应的记录，
        # 其中只有一行的哈希与当前
        # ``backtest_hash_from_parts`` 返回的值一致。如果删除这一行，下一轮
        # 扫描就无法按计算出的哈希找到记录，于是会重新运行该配置，
        # 并再次注册结果。而保留下来的行对应的哈希
        # 却没有任何代码会查询。十六进制排序不决定当前应保留哪一行，
        # 只有当组内存储的哈希都与当前哈希不符时，才用它来打破平局。
        # 规格写法变过两次的组都属于这种情况。
        keep = semantic_hash if semantic_hash in hashes else ordered[0]
        duplicates.append(DuplicateBacktest(keep, tuple(h for h in ordered if h != keep)))
    return sorted(duplicates, key=lambda item: item.keep_hash)


def deduplicate_semantic_backtests(
    db_path: Path, *, apply: bool = False
) -> list[DuplicateBacktest]:
    # 中文说明
    # 删除未被引用的语义重复记录；除非 ``apply`` 为真，否则仅模拟执行。
    """Remove unreferenced semantic duplicates; dry-run unless ``apply`` is true."""
    duplicates = find_semantic_backtest_duplicates(db_path)
    if not apply or not duplicates:
        return duplicates

    drops = [item for group in duplicates for item in group.drop_hashes]
    with closing(sqlite3.connect(str(db_path))) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        placeholders = ",".join("?" for _ in drops)
        references = {
            "backtest_paired_metrics.challenger_hash": db.execute(
                f"SELECT challenger_hash FROM backtest_paired_metrics WHERE challenger_hash IN ({placeholders})",
                drops,
            ).fetchall(),
            "backtest_paired_metrics.benchmark_hash": db.execute(
                f"SELECT benchmark_hash FROM backtest_paired_metrics WHERE benchmark_hash IN ({placeholders})",
                drops,
            ).fetchall(),
            "cohort_metrics.leader_hash": db.execute(
                f"SELECT leader_hash FROM cohort_metrics WHERE leader_hash IN ({placeholders})",
                drops,
            ).fetchall(),
        }
        live_refs = {name: rows for name, rows in references.items() if rows}
        if live_refs:
            raise RuntimeError(f"Refusing to delete referenced backtests: {live_refs}")

        db.execute(
            f"DELETE FROM backtest_fold_metrics WHERE backtest_hash IN ({placeholders})", drops
        )
        db.execute(f"DELETE FROM backtest_metrics WHERE backtest_hash IN ({placeholders})", drops)
        db.execute(f"DELETE FROM backtest_runs WHERE backtest_hash IN ({placeholders})", drops)
    return duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    groups = deduplicate_semantic_backtests(args.registry, apply=args.apply)
    mode = "applied" if args.apply else "dry-run"
    # 显示文字：`{mode}`：`{sum((len(group.drop_hashes) for group in groups))}` 行重复记录
    print(f"{mode}: {sum(len(group.drop_hashes) for group in groups)} duplicate rows")
    for group in groups:
        # 显示文字：保留=`{group.keep_hash}` 删除=`{','.join(group.drop_hashes)}`
        print(f"keep={group.keep_hash} drop={','.join(group.drop_hashes)}")


if __name__ == "__main__":
    main()
