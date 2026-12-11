#!/usr/bin/env python3
# 中文说明
# 使已提交的测试夹具注册表与随附的产物重新保持一致。
#
# ``ml4t/third-edition-test-data`` 的 ``intermediates/*/run_log/`` 下共有九个注册表，
# 它们完整复制自生产环境，而随附的产物只保留了抽样所得的子集。由此产生的两个问题
# 可以就地修复，无需重新生成测试夹具：
#
# * **指标描述的是另一个文件。** 随附的 ``predictions.parquet`` 只含抽样数据，
#   对应的 ``prediction_metrics`` 行却来自生产环境。``crypto_perps_funding`` 中的
#   ``f6bd7cd2d208`` 登记了 2104 天的 IC，而 Parquet 文件中只有 66 天的数据，
#   因此 ``08_signal_method_comparison::validate_prediction_set`` 正确地判定两者不匹配。
#   根据随附的 Parquet 文件重新计算该行指标，即可使测试夹具保持内部一致，
#   无论随附的数据规模有多大。
#
# * **读取程序找不到的产物目录。** 如果 ``run_log/predictions/<hash>/`` 没有对应的
#   ``prediction_sets`` 行，就没有读取程序能定位它，因为每个读取程序都从注册表中
#   获取哈希值。生成过程写入产物后，如果后续重新抽样时改写了注册表，
#   就会留下这样的目录。
#
# 在已登记的预测中，有 97.7% 的预测产物从未包含在测试夹具中，脚本有意避免为这些预测
# 凭空补造记录。重放时，各章的笔记本和设置了 ``research_preview: false`` 的案例研究阶段
# 都对这些记录进行排名，而要在初始化时填入对应的产物，
# 每个面板需占用 88 MB。``--report`` 会打印这类记录的数量，
# 让这一缺口清晰可见。
#
# 用法::
#
#     uv run python tests/reconcile_fixture_registry.py --report
#     uv run python tests/reconcile_fixture_registry.py --apply
#     uv run python tests/reconcile_fixture_registry.py --apply --case-study etfs
"""Bring a committed fixture registry back into agreement with the artifacts beside it.

The nine registries under ``ml4t/third-edition-test-data`` ``intermediates/*/run_log/``
were copied whole from production while the artifacts beside them were subsampled. Two
consequences are repairable in place, without regenerating the fixture:

* **Metrics that describe a different file.** A shipped ``predictions.parquet`` is a
  subsample; its ``prediction_metrics`` row is production's. ``crypto_perps_funding``
  ``f6bd7cd2d208`` registers 2104 IC days against a parquet holding 66, and
  ``08_signal_method_comparison::validate_prediction_set`` rejects the pair - correctly.
  Recomputing the row from the shipped parquet makes the fixture internally consistent
  at whatever scale it ships.

* **Artifact directories nothing can reach.** A ``run_log/predictions/<hash>/`` with no
  ``prediction_sets`` row is addressable by nothing: every reader resolves a hash out of
  the registry. These are what a re-sample leaves behind when it rewrites the registry
  after a generation wrote artifacts.

What it deliberately does not do is invent rows for the 97.7% of registered predictions
whose artifact the fixture has never held. Those rows are the replay surface the
chapter notebooks and the ``research_preview: false`` case-study stages rank over, and
seeding their artifacts is 88 MB per panel. ``--report`` prints how many there are so
the gap is visible rather than silent.

Usage::

    uv run python tests/reconcile_fixture_registry.py --report
    uv run python tests/reconcile_fixture_registry.py --apply
    uv run python tests/reconcile_fixture_registry.py --apply --case-study etfs
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

try:
    from tests.fixture_registry import remove_unaddressed_run_dirs, unaddressed_run_dirs
except ModuleNotFoundError:
    from fixture_registry import remove_unaddressed_run_dirs, unaddressed_run_dirs

DEFAULT_INTERMEDIATES = Path.home() / "ml4t" / "test-data" / "intermediates"

# : 随附产物中各角色对应的列。目录树中存在两套列名约定：
# : ``tests/conftest.py::_migrate_predictions_schema`` 会在初始化数据时重命名旧版的三个列，
# : 因此测试夹具可能采用其中任一套列名。如果核对时只识别新版列名，
# : 就会跳过所有旧版产物，且不作提示。
_COLUMNS = {
    "score": ("prediction", "y_score"),
    "target": ("actual", "y_true"),
    "fold": ("fold", "fold_id"),
    "date": ("timestamp", "date"),
    "entity": ("symbol", "product"),
}


def _resolve(columns: list[str], role: str) -> str | None:
    return next((name for name in _COLUMNS[role] if name in columns), None)


def _spec_context(spec_json: str | None) -> dict:
    # 中文说明
    # 从本次训练运行自身的配置中读取任务类型、标签缓冲区和评估列。
    """Task type, label buffer and eval column, read off the training run's own spec."""
    try:
        spec = json.loads(spec_json or "{}")
    except (TypeError, ValueError):
        return {}
    computation = spec.get("computation") or {}
    input_spec = computation.get("input_data_spec") or {}
    task = computation.get("task") or {}
    return {
        "label": spec.get("label"),
        "task_type": input_spec.get("task_type") or "regression",
        "label_buffer": input_spec.get("label_buffer"),
        "eval_label_col": input_spec.get("eval_label_col"),
        "class_values": task.get("class_values"),
    }


def prediction_dirs(case_dir: Path) -> list[str]:
    # 中文说明
    # 测试夹具随附的所有 ``run_log/predictions/<hash>/`` 目录，无论其中是否有 Parquet 文件。
    #
    # 空目录也计入。``sp500_equity_option_analytics`` 随附 39 个目录，其中 30 个
    # 完全没有文件。这些目录是重新生成数据时留下的，对应的注册表行在后续
    # 重新抽样时被覆盖。如果只检查含有 Parquet 文件的目录，
    # 即使目录树中还留有 30 个无用目录，检查也会判定目录树没有问题。
    """Every ``run_log/predictions/<hash>/`` the fixture ships, parquet or not.

    Empty ones count. ``sp500_equity_option_analytics`` ships 39 directories of which 30
    hold no file at all - the residue of a regeneration whose registry rows a later
    re-sample overwrote - and a check that only looked at directories holding a parquet
    would call the tree clean while 30 dead directories sat in it.
    """
    root = case_dir / "run_log" / "predictions"
    if not root.is_dir():
        return []
    return sorted(entry.name for entry in root.iterdir() if entry.is_dir())


def shipped_predictions(case_dir: Path) -> dict[str, Path]:
    # 中文说明
    # 此测试夹具随附的所有预测产物的 ``{prediction_hash: parquet}`` 映射。
    """``{prediction_hash: parquet}`` for every prediction artifact this fixture ships."""
    root = case_dir / "run_log" / "predictions"
    return {
        name: root / name / "predictions.parquet"
        for name in prediction_dirs(case_dir)
        if (root / name / "predictions.parquet").is_file()
    }


def recompute_metrics(parquet: Path, context: dict) -> tuple[dict, dict[int, dict]]:
    # 中文说明
    # 根据*随附的* Parquet 文件计算的总体指标和各折指标。
    #
    # 这里调用与注册时相同的 ``compute_prediction_fold_metrics``，因此核对后的记录
    # 由实际注册时写入记录的代码生成，无需另行实现同一套统计计算，
    # 从而避免两套实现逐渐出现偏差。
    """Headline and per-fold metrics as the *shipped* parquet determines them.

    Calls the same ``compute_prediction_fold_metrics`` a registration calls, so the
    reconciled row is produced by the code that writes a real one rather than by a second
    implementation of the same statistics that could drift from it.
    """
    import polars as pl

    from case_studies.utils.registry.metrics import compute_prediction_fold_metrics

    frame = pl.read_parquet(parquet)
    columns = frame.columns
    score = _resolve(columns, "score")
    target = _resolve(columns, "target")
    fold = _resolve(columns, "fold")
    date = _resolve(columns, "date")
    entity = _resolve(columns, "entity")
    if not (score and target and fold and date and entity):
        raise ValueError(
            f"{parquet} carries {columns}, which does not resolve a score, target, fold, "
            f"date and entity column; its metrics cannot be recomputed from it."
        )
    eval_col = "eval_actual" if "eval_actual" in columns else None
    task_type = str(context.get("task_type") or "regression")
    if task_type == "classification" and eval_col is None:
        # 用二元标签计算的 IC 会简化为 2*(AUC-0.5)，并不表示预测分数
        # 与收益率的秩相关性，因此 compute_prediction_fold_metrics
        # 要求提供连续值列。如果产物中缺少这一列，就无法如实
        # 重新计算 IC，因此应明确报告这一情况，不能用同一列名
        # 登记另一种统计量。
        raise ValueError(
            f"{parquet} is a classification prediction set with no 'eval_actual' column, "
            f"so its IC cannot be recomputed from the shipped artifact."
        )
    return compute_prediction_fold_metrics(
        frame,
        y_true_col=target,
        y_score_col=score,
        fold_col=fold,
        date_col=date,
        entity_col=entity,
        task_type=task_type,
        class_values=context.get("class_values"),
        eval_col=eval_col,
        label=context.get("label"),
        label_buffer=context.get("label_buffer"),
    )


def _write_metrics(
    db: sqlite3.Connection, prediction_hash: str, headline: dict, folds: dict
) -> None:
    columns = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)")}
    payload = {
        name: value
        for name, value in headline.items()
        if name in columns and name != "prediction_hash"
    }
    payload["computed_at"] = datetime.now(UTC).isoformat()
    names = ["prediction_hash", *sorted(payload)]
    marks = ",".join("?" * len(names))
    quoted = ",".join(f'"{name}"' for name in names)
    db.execute("DELETE FROM prediction_metrics WHERE prediction_hash = ?", (prediction_hash,))
    db.execute(
        f"INSERT INTO prediction_metrics ({quoted}) VALUES ({marks})",
        [prediction_hash, *(payload[name] for name in sorted(payload))],
    )
    fold_columns = {row[1] for row in db.execute("PRAGMA table_info(fold_metrics)")}
    db.execute("DELETE FROM fold_metrics WHERE prediction_hash = ?", (prediction_hash,))
    for fold_id, metrics in sorted(folds.items()):
        row = {name: value for name, value in metrics.items() if name in fold_columns}
        row["prediction_hash"] = prediction_hash
        row["fold_id"] = int(fold_id)
        row["computed_at"] = payload["computed_at"]
        names = sorted(row)
        marks = ",".join("?" * len(names))
        quoted = ",".join(f'"{name}"' for name in names)
        db.execute(
            f"INSERT INTO fold_metrics ({quoted}) VALUES ({marks})", [row[name] for name in names]
        )


def reconcile(case_dir: Path, *, apply: bool) -> dict:
    # 中文说明
    # 对照单个案例研究自身的目录树核对其注册表，报告结果，并可选择修复。
    """Report, and optionally repair, one case study's registry against its own tree."""
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return {"status": "no registry"}
    shipped = shipped_predictions(case_dir)
    # 在执行任何删除操作之前计数。如果在删除后报告目录树的状态，
    # 描述的就是修复结果，而运行 --report 的唯一目的
    # 是报告检查时发现的实际情况。
    dirs = prediction_dirs(case_dir)
    orphans = unaddressed_run_dirs(case_dir)
    db = sqlite3.connect(str(db_path))
    try:
        registered = {row[0] for row in db.execute("SELECT prediction_hash FROM prediction_sets")}
        unbacked = len(registered - set(shipped))
        recomputed, failed = [], {}
        for prediction_hash in sorted(set(shipped) & registered):
            row = db.execute(
                "SELECT tr.spec_json FROM prediction_sets ps "
                "JOIN training_runs tr ON tr.training_hash = ps.training_hash "
                "WHERE ps.prediction_hash = ?",
                (prediction_hash,),
            ).fetchone()
            context = _spec_context(row[0] if row else None)
            try:
                headline, folds = recompute_metrics(shipped[prediction_hash], context)
            except (ValueError, KeyError) as exc:
                failed[prediction_hash] = str(exc)
                continue
            recomputed.append(prediction_hash)
            if apply:
                _write_metrics(db, prediction_hash, headline, folds)
        if apply:
            db.commit()
    finally:
        db.close()
    if apply:
        remove_unaddressed_run_dirs(case_dir)
    return {
        "status": "ok",
        "dirs": len(dirs),
        "shipped": len(shipped),
        "registered": len(registered),
        "recomputed": len(recomputed),
        "orphan_dirs": sum(len(names) for names in orphans.values()),
        "rows_without_a_shipped_artifact": unbacked,
        "failed": failed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intermediates", type=Path, default=DEFAULT_INTERMEDIATES)
    parser.add_argument("--case-study", action="append", dest="case_studies")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="measure and change nothing (default)")
    mode.add_argument("--apply", action="store_true", help="write the reconciled rows")
    args = parser.parse_args()

    root = args.intermediates.expanduser().resolve()
    if root.name != "intermediates":
        parser.error(f"{root} is not a fixture intermediates root")
    names = args.case_studies or sorted(
        entry.name for entry in root.iterdir() if (entry / "run_log" / "registry.db").is_file()
    )
    failures = 0
    for name in names:
        stats = reconcile(root / name, apply=args.apply)
        if stats["status"] != "ok":
            print(f"{name:34s} {stats['status']}")
            continue
        # 显示文字：`{name:34s}` 目录数 `{stats['dirs']:4d}`  含 Parquet 文件的目录数 `{stats['shipped']:4d}`  已登记的预测数 `{stats['registered']:5d}`  已重算指标的预测数 `{stats['recomputed']:4d}`  孤立目录数 `{stats['orphan_dirs']:3d}`  无随附产物的记录数 `{stats['rows_without_a_shipped_artifact']:5d}`
        print(
            f"{name:34s} dirs {stats['dirs']:4d}  with a parquet {stats['shipped']:4d}  "
            f"registered {stats['registered']:5d}  recomputed {stats['recomputed']:4d}  "
            f"orphan dirs {stats['orphan_dirs']:3d}  "
            f"rows with no shipped artifact {stats['rows_without_a_shipped_artifact']:5d}"
        )
        for prediction_hash, reason in stats["failed"].items():
            failures += 1
            print(f"    {prediction_hash}: {reason}")
    if not args.apply:
        # 显示文字：未写入任何内容。请使用 --apply 重新运行。
        print("\nNothing was written. Re-run with --apply.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
