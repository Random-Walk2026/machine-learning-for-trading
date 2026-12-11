# 中文说明
# 开始一次高成本模型运行前必须满足的所有条件。
#
# 一次正式模型运行需要数小时。如果事后才发现没有记录运行耗时，或者同一配置经由另一条代码路径会解析为不同的标识，就得再付出一次同样的代价。本脚本将这些条件写成可执行的检查，只要有一项失败，就以非零状态码退出。这样，“已验证前置条件”就有结果可查，无须依赖谁记得去做。
#
# 实质性检查会在临时工作区中实际跑完一个缩小规模的模型集合，再核查写入的记录。如果只读源码，看到代码看似正确就判定通过，那么真正会运行失败的情形恰恰也能通过检查。
#
#     uv run python scripts/pre_run_gate.py --case-study etfs --family linear --label fwd_ret_21d
#
# 加上 ``--json <path>``，即可将报告与获准运行的任务输出存放在一起。
"""Everything that must be true before an expensive model run starts.

A canonical model run costs hours. Discovering afterwards that it recorded no runtime, or that
the same configuration would have resolved to a different identity on another code path, means
paying for it twice. This script states those conditions as executable checks and exits non-zero
if any of them fails, so "we verified the preconditions" is something you can see rather than
something someone remembers to do.

The substantive checks run a real reduced population end to end in a throwaway workspace and then
interrogate what it wrote. A check that reads the source and concludes the code looks right would
pass on exactly the runs that fail.

    uv run python scripts/pre_run_gate.py --case-study etfs --family linear --label fwd_ret_21d

Add ``--json <path>`` to write the report next to the run it cleared.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    measurements: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        return f"  [{mark}] {self.name}: {self.detail}"


@dataclass
class Report:
    case_study: str
    family: str
    label: str
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def add(self, name: str, passed: bool, detail: str, **measurements: Any) -> Check:
        check = Check(name=name, passed=passed, detail=detail, measurements=measurements)
        self.checks.append(check)
        print(check.render(), flush=True)
        return check


# ---------------------------------------------------------------------------
# 检查项
# ---------------------------------------------------------------------------


def check_configurations(report: Report, study, requests) -> None:
    # 中文说明
    # 每个已声明的配置都必须能够解析，且两条解析路径的结果必须一致。
    #
    # 批量规划器和逐请求解析器都会生成训练标识。如果两者给出的标识不同，同一份配置声明就会因执行路径不同而登记为两个不同的结果，而注册表无法从任一结果本身发现问题。
    """Every declared configuration must resolve, and the two resolve paths must agree.

    The batch planner and the per-request resolver both produce a training identity. When they
    disagree, the same declared configuration registers as two different results depending on
    which one ran it, and neither is wrong in a way the registry can detect.
    """
    from case_studies.research import plan_models

    started = time.perf_counter()
    plan = plan_models(study, requests=list(requests))
    planned = {member.config_name: member.training_hash for member in plan.members}
    resolved = {}
    for request in requests:
        item = request.resolve()
        resolved[item.spec["config_name"]] = item.identity
    elapsed = time.perf_counter() - started

    missing = sorted(set(planned) - set(resolved)) + sorted(set(resolved) - set(planned))
    mismatched = sorted(name for name in planned if planned.get(name) != resolved.get(name))
    report.add(
        "identities agree across resolve paths",
        not missing and not mismatched,
        (
            f"{len(resolved)} configurations, all identities agree ({elapsed:.1f}s)"
            if not missing and not mismatched
            else f"mismatched={mismatched} missing={missing}"
        ),
        configurations=len(resolved),
        resolve_s=elapsed,
    )

    duplicates = len(resolved) - len(set(resolved.values()))
    report.add(
        "identities are distinct",
        duplicates == 0,
        (
            "every configuration has its own identity"
            if duplicates == 0
            else f"{duplicates} configurations share an identity with another"
        ),
    )


def check_fold_preparation(report: Report, study, requests) -> None:
    # 中文说明
    # 各配置拟合所用的交叉验证折必须能准备就绪，且只需准备一次。
    #
    # 整列特征值缺失、某一折为空，或某一折没有带标签的行，都会导致结果与记录的规格不符。这三种情况都会在此处抛出异常，无须等到正式运行的第四个小时。
    """The folds every configuration will be fitted on must be preparable, once.

    An all-missing feature column, an empty fold or a fold with no labelled rows each produce a
    result that is not what the recorded specification describes. All three raise here rather
    than at hour four of the canonical run.
    """
    from case_studies.utils import linear as linear_runner
    from case_studies.utils.folds import clear_memo, holds_in_memory, prepare_standardized_folds

    request = requests[0].as_dict() if hasattr(requests[0], "as_dict") else requests[0]
    base = linear_runner._load_batch_base(study, request)
    declared_width = len(base["mds"].feature_names)

    # 一次准备一折，准备下一折前先释放上一折。实际运行时就是这样准备的，而且内存也容不下全部折：`us_equities_panel` 有 16 折，每折有 9.97 百万行、71 个特征，全部常驻内存需 90 GB。仍会检查每一折，唯一的变化是内存中不会同时保留两折。
    clear_memo()
    widths, rows, first, total = set(), [], None, 0.0
    for split in base["splits"]:
        started = time.perf_counter()
        fold = prepare_standardized_folds(
            base["mds"], [split], train_sample_frac=base["train_sample_frac"]
        )[0]
        elapsed = time.perf_counter() - started
        total += elapsed
        if first is None:
            first = elapsed
            started = time.perf_counter()
            prepare_standardized_folds(
                base["mds"], [split], train_sample_frac=base["train_sample_frac"]
            )
            second = time.perf_counter() - started
        widths.add(fold["X_train"].shape[1])
        rows.append(int(fold["n_train"]))
        del fold
        clear_memo()

    report.add(
        "folds prepare with the declared feature set",
        widths == {declared_width},
        (
            f"{len(base['splits'])} folds, {declared_width} features each, {total:.1f}s to build "
            f"every one"
            if widths == {declared_width}
            else f"design matrix widths {sorted(widths)} against {declared_width} declared features"
        ),
        folds=len(base["splits"]),
        features=declared_width,
        rows=rows,
        prepare_all_folds_s=total,
    )
    # 缓存只保留内存占用不超出预算的折集合。如果缓存未收录该集合，第二次调用就应当重新准备。此时若断言第二次耗时必须低于首次的十分之一，就会把符合设计预期的行为误报为故障。两种情况下都报告耗时，但只在本应复用时才检验这一断言。
    memoized = holds_in_memory(base["mds"], base["splits"][:1])
    report.add(
        "prepared folds are reused, not rebuilt per configuration",
        second < max(first, 1e-6) / 10 if memoized else True,
        (
            f"first preparation {first:.1f}s, reuse {second:.3f}s"
            if memoized
            else f"fold set exceeds the memo budget, so each configuration re-prepares "
            f"(first {first:.1f}s, second {second:.1f}s)"
        ),
        first_s=first,
        reuse_s=second,
        memoized=memoized,
    )


def check_preview_run(report: Report, case_study: str, family: str, label: str) -> dict[str, Any]:
    # 中文说明
    # 端到端运行一个缩小规模的模型集合，并核查它写入的记录。
    #
    # 其他检查都是为这项检查服务的。它在临时工作区中选取一小组标的，完成拟合、登记和验证，再读回记录。如果一次运行未能记录自身耗时，或未能通过模型集合验证，在这里花几秒钟就能发现，无须等到正式运行结束。
    """Run a reduced population end to end and interrogate what it recorded.

    This is the check the others exist to support. It fits, registers and verifies on a small
    universe in a throwaway workspace, then reads the rows back: a run that would fail to record
    its own cost, or fail its population verification, fails here for a few seconds rather than
    at the end of the canonical run.
    """
    from case_studies.research import (
        load_model_configs,
        model_requests,
        open_study,
        run_model_population,
    )

    workspace = Path(tempfile.mkdtemp(prefix=f"pre-run-gate-{case_study}-"))
    measurements: dict[str, Any] = {}
    try:
        study = open_study(case_study, execution_tier="preview", workspace=workspace)
        configs = load_model_configs(study, family, labels=[label])
        requests = model_requests(
            study,
            configs,
            execution_tier="preview",
            preview_reductions={"max_symbols": 5, "folds": [0, 1]},
        )
        started = time.perf_counter()
        execution, population = run_model_population(
            study, requests, population_name=f"pre-run-gate-{family}"
        )
        elapsed = time.perf_counter() - started
        report.add(
            "a reduced population runs end to end",
            True,
            f"{len(execution.runs)} configurations, "
            f"{len(population.members)} prediction sets, {elapsed:.1f}s",
            configurations=len(execution.runs),
            elapsed_s=elapsed,
        )
        measurements = _inspect_registry(report, execution, expected=len(execution.runs))
    except Exception:
        report.add(
            "a reduced population runs end to end",
            False,
            traceback.format_exc(limit=6).strip().splitlines()[-1],
        )
    finally:
        # 启用预览模式时，ML4T_OUTPUT_DIR 已指向这个临时工作区。删除工作区前要重新启用正式模式：此后的每项检查都通过该变量解析路径，耗时外推还要读取建模数据集。如果让它继续指向已删除的目录，恰好会使专为没有耗时记录的模型族设置的分支无法通过检查。
        try:
            open_study(case_study).activate()
        except Exception:
            report.add(
                "the canonical study is restored after the preview",
                False,
                traceback.format_exc(limit=6).strip().splitlines()[-1],
            )
        shutil.rmtree(workspace, ignore_errors=True)
    return measurements


def _inspect_registry(report: Report, execution, *, expected: int) -> dict[str, Any]:
    # 中文说明
    # 读回本次运行对自身情况所做的记录。
    #
    # 按训练哈希值筛选，只检查本次运行生成的行。此前读取整个注册表时，迁移前就已存在的行也被纳入检查：`cme_futures` 的 202 条旧记录早于运行时信息列，不可能带有该信息，因而三项检查全部失败。外推耗时也达到了 723 分钟，因为求和时用的是这些旧记录的 `elapsed_s`，而非缩小规模运行的耗时。
    """Read back what this run recorded about itself.

    Scoped to the rows this run produced, by their training hashes. Reading every row in the
    registry instead graded the pre-migration rows already sitting there: `cme_futures` failed
    all three of these checks on 202 legacy rows that predate the runtime column and can never
    carry it, and the extrapolated cost came out at 723 minutes because it summed their
    `elapsed_s` in place of the reduced run's.
    """
    # 只检查本次运行实际执行拟合所对应的行。复用某行表示运行器跳过了已登记结果的重复计算，这正是预期行为。既然没有新的拟合可供测量，把这些行也纳入考核，就会因正确跳过了它们而误判检查失败。
    reused = {
        item.get("training_hash")
        for item in execution.diagnostics
        if item.get("cache_hit") or (item.get("fitted_folds") == [] and item.get("reused_folds"))
    }
    by_root: dict[Path, list[str]] = {}
    for run in execution.runs:
        if run.training.hash in reused:
            continue
        by_root.setdefault(Path(run.training.root), []).append(run.training.hash)

    rows: list[tuple] = []
    for root, hashes in by_root.items():
        db_path = root / "run_log" / "registry.db"
        if not db_path.exists():
            continue
        placeholders = ",".join("?" * len(hashes))
        with sqlite3.connect(db_path) as db:
            rows.extend(
                db.execute(
                    "SELECT training_hash, elapsed_s, runtime_json FROM training_runs "
                    f"WHERE training_hash IN ({placeholders})",
                    hashes,
                ).fetchall()
            )

    if not rows:
        every_row_reused = len(reused) == len(execution.runs) and bool(execution.runs)
        report.add(
            "training rows record their runtime",
            every_row_reused,
            "every configuration was already registered and was reused, so this run fitted "
            "nothing to measure"
            if every_row_reused
            else f"the run produced no readable training rows under {sorted(map(str, by_root))}",
        )
        return {}

    without_elapsed = [row[0] for row in rows if row[1] is None or row[1] <= 0]
    report.add(
        "training rows record their runtime",
        not without_elapsed,
        (
            f"{len(rows)} rows, every one with a positive elapsed_s"
            if not without_elapsed
            else f"{len(without_elapsed)} of {len(rows)} rows have no elapsed_s: "
            f"{without_elapsed[:5]}"
        ),
        rows=len(rows),
    )

    peaks, cores = [], []
    without_memory = []
    for training_hash, _, runtime_json in rows:
        resources = (json.loads(runtime_json) if runtime_json else {}).get("resources") or {}
        if resources.get("process_peak_rss_bytes"):
            peaks.append(int(resources["process_peak_rss_bytes"]))
        else:
            without_memory.append(training_hash)
        if resources.get("cores_used") is not None:
            cores.append(float(resources["cores_used"]))

    report.add(
        "training rows record peak memory",
        not without_memory,
        (
            f"peak resident {max(peaks) / 1e9:.2f} GB"
            if not without_memory
            else f"{len(without_memory)} of {len(rows)} rows have no peak memory"
        ),
        peak_rss_bytes=max(peaks) if peaks else None,
    )
    report.add(
        "the run reports how much of the machine it used",
        bool(cores),
        (
            f"{max(cores):.1f} cores at peak across {len(cores)} runs"
            if cores
            else "no run recorded CPU seconds, so concurrency cannot be planned"
        ),
        max_cores_used=max(cores) if cores else None,
    )
    report.add(
        "every configuration produced a row",
        len(rows) >= expected,
        f"{len(rows)} training rows for {expected} configurations",
    )
    return {
        "peak_rss_bytes": max(peaks) if peaks else None,
        "max_cores_used": max(cores) if cores else None,
        "preview_elapsed_s": sum(row[1] or 0.0 for row in rows),
    }


def check_the_run_is_costed(
    report: Report,
    study,
    requests,
    preview: dict[str, Any],
    *,
    family: str,
    label: str,
) -> None:
    # 中文说明
    # 如果没人估算一次运行需要多久，就无法为它安排机时。
    #
    # 耗时有两种依据，按可信度从高到低选用。该模型族先前正式运行记录的 ``elapsed_s`` 是实测值；根据上述缩小规模的运行推算出的耗时是外推值，并会明确标注。此前这两种依据都没有：当前代码路径写入的每一行中，该列都是 NULL。
    """A run nobody has costed cannot be scheduled against the machine.

    Two sources, in order of authority. Recorded ``elapsed_s`` from earlier canonical runs of
    this family is a measurement; the reduced run above is an extrapolation, and is labelled as
    one. Before this, neither existed: the column was NULL on every row the current path wrote.
    """
    from case_studies.utils import linear as linear_runner

    recorded = _recorded_family_cost(study, family, label)
    if recorded is not None:
        report.add(
            "the canonical run is costed",
            True,
            f"{recorded['rows']} earlier runs ({recorded['basis']}), median "
            f"{recorded['median_s']:.1f}s each, projected "
            f"{recorded['median_s'] * len(requests) / 60:.0f} min for "
            f"{len(requests)} configurations",
            **recorded,
        )
        return

    if not preview.get("preview_elapsed_s"):
        report.add(
            "the canonical run is costed",
            False,
            "no earlier run recorded its cost and the reduced run produced no measurement",
        )
        return

    request = requests[0].as_dict() if hasattr(requests[0], "as_dict") else requests[0]
    base = linear_runner._load_batch_base(study, request)
    canonical_rows = base["mds"].dataset.height
    canonical_folds = len(base["splits"])
    # 缩小规模的运行使用了五个实体和两折数据。耗时与参与拟合的行数成正比，而总行数等于每折行数乘以折数。
    entities = base["mds"].dataset.get_column(base["mds"].entity_cols[0]).n_unique()
    scale = (entities / 5) * (canonical_folds / 2)
    projected_s = preview["preview_elapsed_s"] * scale
    report.add(
        "the canonical run is costed",
        True,
        f"no recorded cost for this family yet; extrapolated from the reduced run "
        f"({preview['preview_elapsed_s']:.1f}s at 5 of {entities} entities and 2 of "
        f"{canonical_folds} folds) to about {projected_s / 60:.0f} min",
        projected_s=projected_s,
        basis="extrapolated from the reduced run",
        canonical_rows=canonical_rows,
        canonical_folds=canonical_folds,
        entities=entities,
    )


def _recorded_family_cost(study, family: str, label: str) -> dict[str, Any] | None:
    # 中文说明
    # 此模型族在此标签下历次正式运行所记录耗时的中位数。
    #
    # 优先采用当前标识版本的记录：这些运行使用定稿的标签和特征进行拟合，能为待安排的运行提供实测耗时。重建前的记录单独报告，仅作为下限，因为计时所用的特征已在 01-05 阶段被替换。`REBUILD-PLAN.md` 第 4 节的测量显示，这次变更前后，L1 配置的耗时相差一个数量级。
    #
    # 九个注册表中仍有五个沿用重建前的表结构，其 `training_runs` 表既没有 `execution_tier` 列，也没有 `identity_version` 列。此前查询引用了注册表中不存在的列，导致脚本在 `sp500_equity_option_analytics` 和 `us_firm_characteristics` 上崩溃，因此现在根据实际存在的列构建查询。
    """Median recorded runtime of earlier canonical runs of this family and label.

    Rows from the current identity version first: those were fitted on the finalized labels and
    features and are a measurement of the run being scheduled. Pre-rebuild rows are reported
    separately and only as a floor - they were timed against the features stage 01-05 replaced,
    and `REBUILD-PLAN.md` section 4 measured L1 configurations moving by an order of magnitude
    across that change.

    Five of the nine registries still carry the pre-rebuild schema, which has neither
    `execution_tier` nor `identity_version` on `training_runs`. Naming a column that a registry
    does not have is how this crashed on `sp500_equity_option_analytics` and
    `us_firm_characteristics`, so the query is built from the columns that are actually there.
    """
    db_path = study.root / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(training_runs)")}
        if "elapsed_s" not in columns:
            return None
        canonical_only = ["execution_tier = 'canonical'"] if "execution_tier" in columns else []
        attempts: list[tuple[str, list[Any], str]] = []
        if "identity_version" in columns:
            attempts.append(
                ("identity_version = 3 AND label = ?", [label], "measured on the finalized inputs")
            )
            attempts.append(("(identity_version IS NULL OR identity_version < 3)", [], "floor"))
        else:
            attempts.append(("1 = 1", [], "floor, pre-rebuild schema"))

        for clause, extra, basis in attempts:
            where = " AND ".join(["family = ?", "elapsed_s IS NOT NULL", clause, *canonical_only])
            rows = sorted(
                row[0]
                for row in db.execute(
                    f"SELECT elapsed_s FROM training_runs WHERE {where}", [family, *extra]
                )
            )
            if rows:
                return {"rows": len(rows), "median_s": rows[len(rows) // 2], "basis": basis}
    return None


def check_registry_ready(report: Report, case_study: str) -> None:
    # 中文说明
    # 正式注册表必须存在、可写，并包含运行期间要写入的表。
    #
    # 九个注册表中有五个建于模型集合表和覆盖情况表引入之前。如果断言这些表必须已经存在，这五个注册表都会被拒绝。暂时缺少这些表并不影响运行：`_open_registry` 会在打开注册表时执行迁移并创建这些表，因此实际运行时本来也会添加它们。这项检查通过同一条代码路径打开注册表，并报告打开时发生的变化，从而将“这些表大概会出现”变为“这些表确实存在”。打开操作是幂等的，只会增补表结构，不会读取、写入或修改任何数据行。
    """The canonical registry must be present, writable and hold the tables a run will write.

    Five of the nine registries predate the population and coverage tables, and asserting those
    tables exist would refuse every one of them. The tables are not missing in any sense that
    matters: `_open_registry` migrates and creates them on open, so the run would add them anyway.
    This check therefore opens the registry through that code path and reports what the open
    changed, which is the difference between "the tables will probably appear" and "they are
    there". Opening is idempotent and additive - no row is read, written or altered.
    """
    from case_studies.utils.registry.store import _open_registry
    from utils.paths import get_case_study_dir

    case_dir = get_case_study_dir(case_study)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        report.add("canonical registry is ready", False, f"no registry at {db_path}")
        return

    def tables_in(path: Path) -> set[str]:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            return {
                row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }

    before = tables_in(db_path)
    try:
        db = _open_registry(case_dir)
        try:
            existing = db.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
        finally:
            db.close()
    except Exception as exc:
        report.add("canonical registry is ready", False, f"cannot open for writing: {exc}")
        return

    after = tables_in(db_path)
    required = {"training_runs", "prediction_sets", "official_populations", "prediction_coverage"}
    missing = sorted(required - after)
    added = sorted(after - before)
    report.add(
        "canonical registry is ready",
        not missing,
        (
            f"{len(after)} tables, {existing} existing training rows"
            + (f"; migrated on open, added {len(added)}: {added[:4]}" if added else "")
            if not missing
            else f"missing tables after migration: {missing}"
        ),
        existing_training_rows=existing,
        tables_added=added,
    )


def check_notebook_is_current(report: Report, case_study: str, notebook: str | None) -> None:
    # 中文说明
    # 即将运行的笔记本必须与它导入的模块保持同步。
    """The notebook that will run must be in sync with the module it imports."""
    if notebook is None:
        return
    source = REPO_ROOT / "case_studies" / case_study / f"{notebook}.py"
    paired = source.with_suffix(".ipynb")
    report.add(
        "the notebook exists as a pair",
        source.exists() and paired.exists(),
        f"{source.name} and {paired.name}"
        if source.exists() and paired.exists()
        else f"missing {source if not source.exists() else paired}",
    )


def check_supersedes_declarations(report: Report, case_study: str, notebook: str | None) -> None:
    # 中文说明
    # 本次运行可能读取的每个 `SUPERSEDES_*` 字面量，都必须指向仍然存在的一个版本。
    #
    # 如果字面量指定的哈希值已不在注册表中，`population_supersedes` 就不会返回该值，随后 `create` 会拒绝写入。如果字面量指定的是已被最新版本取代的那个版本，写入也会被拒绝：解析器会返回该哈希值，但 `create` 只接受最新版本，因此会拒绝它。这两种拒绝都发生在冻结模型集合时，即付出拟合成本*之后*，这正是运行前检查要避免的。两种问题在此之前都不会显现：如果重新运行时集合成员未变，成员匹配后就不会读取声明。因此，无论此前成功运行了多少次，这个字面量都可能一直潜伏，到首次改变集合成员时才导致失败，而这次重新拟合恰恰是该笔记本的用途。
    #
    # 检查器给出的修复值是 `"live"`，而非当前最新版本的哈希值。两者的区别正是这项检查反复报错的原因。注册表每次发布都会更新最新版本的哈希值，因此即使粘贴了当前值，也只在下一次有任务冻结这条版本谱系之前有效。`case_studies.research.population.SUPERSEDES_LIVE` 指定的是谱系本身，在运行时才解析为具体版本。
    #
    # 自 #944 起，`scripts/check_supersedes_literals.py` 就能检查这一问题，但此前没有任何程序在运行前调用它。这项检查无法放在 CI 中执行：它需要 `run_log/`，而 Git 会忽略该目录，因此 CI 没有可查询的注册表。这里有。
    #
    # 如果无法导入检查器，就报告失败。原因如 `check_notebook_prose` 所述：没有执行却报告通过，比没有检查更糟。
    """Every `SUPERSEDES_*` literal this run may read must still name a generation that exists.

    A literal naming a hash the registry no longer holds is withheld by
    `population_supersedes`, and `create` then refuses the write. So is one naming the
    generation the tip replaced: the resolver offers that hash, and `create` rejects it
    because it accepts the tip and nothing else. Either refusal lands at the freeze, *after*
    the fits are paid for, which is exactly what this gate exists to prevent. Both are
    invisible until then: an unchanged re-run matches on members and never reads the
    declaration, so the literal sits through any number of green runs and fails the first one
    that moves the set's membership - the refit the notebook exists for.

    The repair the checker prints is `"live"` rather than the current head, and the difference
    is the reason this keeps firing. A head is a value the registry moves on every publish, so
    pasting it buys until the next run of whatever freezes that lineage;
    `case_studies.research.population.SUPERSEDES_LIVE` names the lineage instead and is
    resolved at run time.

    `scripts/check_supersedes_literals.py` has been able to answer this since #944, and
    nothing called it before a run. It cannot live in CI: the check needs `run_log/`, which
    is gitignored, so CI has no registry to ask. Here it has one.

    Reports a failure when the checker cannot be imported rather than passing, for the reason
    `check_notebook_prose` gives: a gate that passes when it did not run is worse than none.
    """
    try:
        # 使用本模块所在的目录，而非 `REPO_ROOT`：检查器文件与本模块同目录，无论检查哪棵源码树都是如此。
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_supersedes_literals import _registry_for, check_case_study

        from utils.paths import get_case_study_dir
    except Exception as error:  # noqa: BLE001 - the reason is reported, not raised
        report.add(
            "supersedes literals name live generations",
            False,
            f"could not load scripts/check_supersedes_literals.py: {error}",
        )
        return

    # 检查器自身的默认路径是 `~/ml4t/artifacts/case_studies`，只有标准检出目录中的 `run_log/` 符号链接才恰好指向那里。这里按 `check_registry_ready` 的方式定位注册表，这样，在 `ML4T_OUTPUT_DIR` 下运行或更改了 `CASE_STUDIES_DIR` 的位置时，检查的都是本次运行实际要写入的注册表，不会误查别处的注册表。
    artifacts_root = get_case_study_dir(case_study, create=False).parent
    registry = _registry_for(case_study, artifacts_root)
    if not registry.exists():
        # 找不到注册表并不意味着“没有失效声明”。`check_case_study` 会将这种情况记为 `no-registry`，其状态并非 `stale`。如果因此放行，就会错误地报告通过，而这正是本项检查要防止的。
        report.add(
            "supersedes literals name live generations",
            False,
            f"no registry at {registry}, so no declaration was checked",
        )
        return

    try:
        findings = check_case_study(case_study, repo_root=REPO_ROOT, artifacts_root=artifacts_root)
    except Exception as error:  # noqa: BLE001
        report.add(
            "supersedes literals name live generations",
            False,
            f"the checker raised against {case_study}: {error}",
        )
        return

    # 应检查 `refused_at_the_freeze`，而非 `is_stale`。有两种状态会导致写入被拒绝。此前只检查了版本已不存在的状态，导致全部声明中有 19 条被误判为通过：`behind` 指向被最新版本取代的那个版本，`population_supersedes` 会返回它的哈希值，但 `create` 只接受最新版本，因而会拒绝该值。2026-09-11，`us_equities_panel/06_linear` 就处于这种状态，白费了 78 分钟从头拟合的时间，而当时这项检查本会放行。
    stale = [f for f in findings if f.refused_at_the_freeze]
    # 指定笔记本时，只检查本次要运行的笔记本。同目录其他笔记本中失效的字面量应由相应运行的负责人修复，不能阻塞本次运行。
    if notebook is not None:
        stale = [f for f in stale if f.notebook == f"{notebook}.py"]

    scope = f"{case_study}/{notebook}.py" if notebook else case_study
    if not stale:
        report.add(
            "supersedes literals name live generations",
            True,
            f"no refused declaration in {scope}",
            checked=len(findings),
        )
        return

    lines = [
        f"{f.notebook}:{f.parameter} = {f.declared!r}"
        + (f" -> paste {f.remedy!r}" if f.remedy else " -> no head to paste; look")
        for f in stale
    ]
    report.add(
        "supersedes literals name live generations",
        False,
        f"{len(stale)} declaration(s) in {scope} that the registry refuses, each of which "
        f"refuses the write at the freeze once membership moves: " + "; ".join(lines),
        stale=[asdict(f) for f in stale],
    )


def check_notebook_prose(report: Report, case_study: str, notebook: str | None) -> None:
    # 中文说明
    # 笔记本在执行前，其正文和图标题必须符合规范。
    #
    # 执行笔记本时会写入溯源标记，因此事后修改正文就得重新运行。2026-08-17，`etfs/06_linear` 执行并提交后，Stefan 阅读时其中仍有四个图标题违规：两个标题插入了计算结果，另两个超过了 75 个字符的上限。原因是从编写到执行之间没有任何环节检查这些标题。检查器位于 agents 仓库，因此找不到检查器时，本项检查会报告失败：没有执行却报告通过，比没有检查更糟。
    """The notebook's prose and figure titles must pass the standard before it is executed.

    Executing a notebook stamps its provenance, so a prose fix afterwards costs another run. On
    2026-08-17 `etfs/06_linear` was run, committed and read by Stefan carrying four figure-title
    violations - two interpolated computed values into a title and two ran past the 75-character
    ceiling - because nothing between writing it and running it looked. The checkers live in the
    agents repository, so this check reports a failure when it cannot find them rather than
    passing: a gate that passes when it did not run is worse than no gate.
    """
    if notebook is None:
        return
    source = REPO_ROOT / "case_studies" / case_study / f"{notebook}.py"
    agents_root = Path(
        os.environ.get("ML4T_AGENTS_ROOT", Path.home() / "ml4t" / "agents")
    ).expanduser()
    checkers = {
        "prose": agents_root / "scripts" / "check_notebook_prose.py",
        "conformance": agents_root / "scripts" / "check_notebook_conformance.py",
    }
    missing = sorted(name for name, path in checkers.items() if not path.is_file())
    if missing:
        report.add(
            "the notebook passes the prose and figure standard",
            False,
            f"cannot find the {', '.join(missing)} checker under {agents_root}; "
            "set ML4T_AGENTS_ROOT",
        )
        return

    commands = [
        [sys.executable, str(checkers["prose"]), str(source)],
        [
            sys.executable,
            str(checkers["conformance"]),
            # 根据笔记本的用途选择规范，而非根据编号：执行模型的笔记本有 06_linear、07_gbm 和 08_tabular_dl，按编号查找时，只有第一个能找到对应的规范。
            "--stem",
            notebook.split("_", 1)[-1],
            # 只有运行结束后才能判断已执行的笔记本是否保存了图，scripts/validate_notebook_run.py 会在那时检查。如果在这里检查，每个改写过的笔记本都会因尚未执行而被判定为失败。
            "--pre-run",
            "--case-study",
            case_study,
            "--public-root",
            str(REPO_ROOT),
        ],
    ]
    failures = []
    for command in commands:
        finished = subprocess.run(command, capture_output=True, text=True, cwd=agents_root)
        if finished.returncode != 0:
            failures.append((finished.stdout + finished.stderr).strip().splitlines())
    report.add(
        "the notebook passes the prose and figure standard",
        not failures,
        "prose and conformance checkers report no violations"
        if not failures
        else "; ".join(line for block in failures for line in block[-3:]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-study", required=True)
    parser.add_argument("--family", default="linear")
    parser.add_argument("--label", required=True)
    parser.add_argument("--notebook", default=None, help="notebook stem, e.g. 06_linear")
    parser.add_argument("--json", type=Path, default=None, help="write the report here")
    parser.add_argument(
        "--skip-preview",
        action="store_true",
        help="skip the end-to-end reduced run (the substantive check; for debugging only)",
    )
    args = parser.parse_args()

    from case_studies.research import load_model_configs, model_requests, open_study

    report = Report(case_study=args.case_study, family=args.family, label=args.label)
    # 显示文字：运行前检查：`{args.case_study}` / `{args.family}` / `{args.label}`
    print(f"\npre-run gate: {args.case_study} / {args.family} / {args.label}\n", flush=True)

    check_registry_ready(report, args.case_study)
    check_notebook_is_current(report, args.case_study, args.notebook)
    check_notebook_prose(report, args.case_study, args.notebook)
    check_supersedes_declarations(report, args.case_study, args.notebook)

    study = open_study(args.case_study, execution_tier="canonical")
    configs = load_model_configs(study, args.family, labels=[args.label])
    requests = model_requests(study, configs)
    if not requests:
        report.add("configurations are declared", False, "the training menu declares none")
    else:
        report.add(
            "configurations are declared",
            True,
            f"{len(requests)} configurations for {args.label}",
        )
        check_configurations(report, study, requests)
        if args.family == "linear":
            check_fold_preparation(report, study, requests)

    if not args.skip_preview:
        preview = check_preview_run(report, args.case_study, args.family, args.label)
        if requests:
            check_the_run_is_costed(
                report, study, requests, preview, family=args.family, label=args.label
            )

    print()
    if report.passed:
        # 显示文字：运行前检查通过 - 共 `{len(report.checks)}` 项检查
        print(f"GATE PASSED - {len(report.checks)} checks\n")
    else:
        failed = [check.name for check in report.checks if not check.passed]
        # 显示文字：运行前检查失败 - `{len(failed)}` 项失败，共 `{len(report.checks)}` 项检查：`{failed}`
        print(f"GATE FAILED - {len(failed)} of {len(report.checks)} checks: {failed}\n")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(asdict(report), indent=2, default=str) + "\n")
        # 显示文字：报告已写入 `{args.json}`
        print(f"report written to {args.json}\n")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
