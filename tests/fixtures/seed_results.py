# 中文说明
# 为测试输出目录生成最小结果夹具。
#
# 下游笔记本需要以下文件：
# 1. results/*.json — 部分下游比较使用的旧格式文件
# 2. run_log/registry.db — SQLite 注册库，case_study_insights、
#    model_analysis 和回测笔记本通过 utils.case_study_analytics 查询该库
# 3. results/causal_dml.json — 第 15 章的因果分析结果
# 4. results/ch08_features.json, ch09_temporal.json — 第 08/09 章的摘要
#
# 所有夹具都使用符合模式要求的最小数据集。仅在相应文件尚不存在时写入
# （上游实际运行的结果优先）。
"""Generate minimal results fixtures for test output directories.

Downstream notebooks need:
1. results/*.json — legacy format for some downstream comparisons
2. run_log/registry.db — SQLite registry queried by case_study_insights,
   model_analysis, and backtest notebooks via utils.case_study_analytics
3. results/causal_dml.json — Ch15 causal insights
4. results/ch08_features.json, ch09_temporal.json — Ch08/09 summaries

All fixtures use minimal but schema-correct data. Only written if not
already present (real upstream runs take priority).
"""

import hashlib
import json
import sqlite3
import warnings
from pathlib import Path

import yaml

from case_studies.utils.registry.specs import IDENTITY_VERSION
from case_studies.utils.registry.store import _open_registry
from tests.fixture_registry import choose_reference_panel, panel_signature

REPO_ROOT = Path(__file__).parent.parent.parent
CS_ROOT = REPO_ROOT / "case_studies"

# 流水线中的所有模型族
FAMILIES = ["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors", "causal_dml"]

# 各模型族的代表性配置名。线性模型族有两个配置，以便第 26 章能找到 lasso。
FAMILY_CONFIGS = {
    "linear": ["ridge_a1.0", "lasso_a0.01"],
    "gbm": ["lgb_default_mse"],
    "tabular_dl": ["tabm_s"],
    "deep_learning": ["lstm_64"],
    "latent_factors": ["pca_5"],
    "causal_dml": ["dml_linear"],
}

# 回测阶段（第 16-19 章）
BACKTEST_STAGES = ["signal", "allocation", "cost_sensitivity", "risk_overlay"]

# 所有夹具条目共用的时间戳
FIXTURE_TS = "2026-01-01T00:00:00"


def _linear_fixture(label: str) -> dict:
    # 中文说明
    # 最小的线性模型结果 JSON，刚好能满足下游对 `best_model` 的查询需求。
    """Minimal linear results JSON — just enough for downstream `best_model` lookups."""
    return {
        "case_study_id": "fixture",
        "chapter": "ch11",
        "stage": f"linear_{label}",
        "timestamp": "2026-01-01T00:00:00",
        "git_commit": "fixture",
        "notebook": "fixture",
        "summary": {
            "n_folds": 2,
            "n_features": 10,
            "n_rows": 100,
            "primary_label": label,
            "label_column": "y",
            "best_model": "ridge",
            "hpo_method": "grid",
            "models": {
                "ridge": {"ic_mean": 0.01, "ic_std": 0.005, "best_alpha": 1.0},
                "ols": {"ic_mean": 0.008, "ic_std": 0.006},
                "lasso": {"ic_mean": 0.009, "ic_std": 0.005, "best_alpha": 0.01},
            },
        },
    }


def _gbm_fixture(label: str) -> dict:
    # 中文说明
    # 最小的 GBM 结果 JSON，刚好能满足下游对 `val_ic_mean` 的查询需求。
    """Minimal GBM results JSON — just enough for downstream `val_ic_mean` lookups."""
    return {
        "case_study_id": "fixture",
        "chapter": "ch12",
        "stage": f"gbm_{label}",
        "timestamp": "2026-01-01T00:00:00",
        "git_commit": "fixture",
        "notebook": "fixture",
        "summary": {
            "n_folds": 2,
            "n_features": 10,
            "n_rows": 100,
            "primary_label": label,
            "label_column": "y",
            "device": "cpu",
            "num_boost_round": 5,
            "n_configs": 1,
            "best_config": "default_mse",
            "best_iteration": 5,
            "val_ic_mean": 0.015,
            "grid": {"default_mse": {"best_ic": 0.015, "best_iteration": 5}},
        },
    }


def _tabular_dl_fixture(label: str) -> dict:
    # 中文说明
    # 最小的 TabDL 结果 JSON。
    """Minimal TabDL results JSON."""
    return {
        "case_study_id": "fixture",
        "chapter": "ch12",
        "stage": f"tabular_dl_{label}",
        "timestamp": "2026-01-01T00:00:00",
        "git_commit": "fixture",
        "notebook": "fixture",
        "summary": {
            "n_folds": 2,
            "n_features": 10,
            "n_rows": 100,
            "primary_label": label,
            "label_column": "y",
            "val_ic_mean": 0.012,
            "best_config": "tabm_s",
        },
    }


def _make_hash(content: str) -> str:
    # 中文说明
    # 用于夹具数据的 12 字符确定性哈希值。
    """Deterministic 12-char hash for fixture data."""
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def _migrate_long_to_wide(db_path: Path) -> None:
    # 中文说明
    # 将 registry.db 的指标表从长格式（指标/值对）
    # 迁移到宽格式（每个指标一列）。
    #
    # 旧版中间产物使用 EAV 形式的表：
    #   fold_metrics(prediction_hash, fold_id, metric, value, computed_at)
    #   backtest_metrics(backtest_hash, metric, value, detail_json, computed_at)
    #
    # 生产代码要求使用宽表：
    #   fold_metrics(prediction_hash, fold_id, computed_at, ic, ic_std, rmse, ...)
    #   backtest_metrics(backtest_hash, computed_at, sharpe, sortino, ...)
    """Migrate registry.db metric tables from long format (metric/value pairs)
    to wide format (one column per metric).

    Old intermediates used EAV-style tables:
      fold_metrics(prediction_hash, fold_id, metric, value, computed_at)
      backtest_metrics(backtest_hash, metric, value, detail_json, computed_at)

    Production code expects wide tables:
      fold_metrics(prediction_hash, fold_id, computed_at, ic, ic_std, rmse, ...)
      backtest_metrics(backtest_hash, computed_at, sharpe, sortino, ...)
    """
    db = sqlite3.connect(str(db_path))

    # --- 迁移 prediction_metrics ---
    pm_cols = {r[1] for r in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
    if "metric" in pm_cols and "ic_mean" not in pm_cols:
        rows = db.execute(
            "SELECT prediction_hash, metric, value, computed_at FROM prediction_metrics"
        ).fetchall()
        db.execute("DROP TABLE prediction_metrics")
        db.execute("""
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
                computed_at TEXT NOT NULL,
                ic_mean REAL, ic_std REAL, ic_t REAL, n_folds REAL, n_obs REAL,
                n_periods REAL, pct_positive REAL, task_type REAL,
                accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
                log_loss REAL, brier_score REAL
            )
        """)
        wide = {}
        for pred_hash, metric, value, computed_at in rows:
            if pred_hash not in wide:
                wide[pred_hash] = {"computed_at": computed_at}
            wide[pred_hash][metric] = value

        valid_cols = {
            "ic_mean",
            "ic_std",
            "ic_t",
            "n_folds",
            "n_obs",
            "n_periods",
            "pct_positive",
            "task_type",
            "accuracy",
            "balanced_accuracy",
            "auc_roc",
            "auc_pr",
            "log_loss",
            "brier_score",
        }
        for pred_hash, vals in wide.items():
            cols_present = [c for c in valid_cols if c in vals]
            placeholders = ", ".join(["?"] * (2 + len(cols_present)))
            col_names = ", ".join(["prediction_hash", "computed_at"] + cols_present)
            values = [pred_hash, vals["computed_at"]] + [vals[c] for c in cols_present]
            db.execute(
                f"INSERT OR IGNORE INTO prediction_metrics ({col_names}) VALUES ({placeholders})",
                values,
            )

    # --- 迁移 fold_metrics ---
    fm_cols = {r[1] for r in db.execute("PRAGMA table_info(fold_metrics)").fetchall()}
    if "metric" in fm_cols and "ic" not in fm_cols:
        rows = db.execute(
            "SELECT prediction_hash, fold_id, metric, value, computed_at FROM fold_metrics"
        ).fetchall()
        db.execute("DROP TABLE fold_metrics")
        db.execute("""
            CREATE TABLE fold_metrics (
                prediction_hash TEXT NOT NULL REFERENCES prediction_sets(prediction_hash),
                fold_id INTEGER NOT NULL, computed_at TEXT NOT NULL,
                ic REAL, ic_std REAL, n_periods REAL, n_obs REAL, n_entities REAL,
                rmse REAL, mae REAL,
                accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
                log_loss REAL, brier_score REAL,
                PRIMARY KEY (prediction_hash, fold_id)
            )
        """)
        # 透视转换：长表 → 宽表
        wide = {}
        for pred_hash, fold_id, metric, value, computed_at in rows:
            key = (pred_hash, fold_id)
            if key not in wide:
                wide[key] = {"computed_at": computed_at}
            wide[key][metric] = value

        valid_cols = {
            "ic",
            "ic_std",
            "n_periods",
            "n_obs",
            "n_entities",
            "rmse",
            "mae",
            "accuracy",
            "balanced_accuracy",
            "auc_roc",
            "auc_pr",
            "log_loss",
            "brier_score",
        }
        for (pred_hash, fold_id), vals in wide.items():
            cols_present = [c for c in valid_cols if c in vals]
            placeholders = ", ".join(["?"] * (3 + len(cols_present)))
            col_names = ", ".join(["prediction_hash", "fold_id", "computed_at"] + cols_present)
            values = [pred_hash, fold_id, vals["computed_at"]] + [vals[c] for c in cols_present]
            db.execute(
                f"INSERT OR IGNORE INTO fold_metrics ({col_names}) VALUES ({placeholders})", values
            )

    # --- 迁移 backtest_metrics ---
    bm_cols = {r[1] for r in db.execute("PRAGMA table_info(backtest_metrics)").fetchall()}
    if "metric" in bm_cols and "sharpe" not in bm_cols:
        rows = db.execute(
            "SELECT backtest_hash, metric, value, computed_at FROM backtest_metrics"
        ).fetchall()
        db.execute("DROP TABLE backtest_metrics")
        db.execute("""
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY REFERENCES backtest_runs(backtest_hash),
                computed_at TEXT NOT NULL,
                sharpe REAL, sortino REAL, total_return REAL, max_drawdown REAL,
                cagr REAL, volatility REAL, calmar REAL, omega REAL, stability REAL,
                tail_ratio REAL, win_rate REAL, kurtosis REAL, skewness REAL,
                var_95 REAL, cvar_95 REAL, n_periods REAL,
                num_trades REAL, total_commission REAL, total_slippage REAL, avg_turnover REAL
            )
        """)
        # 透视转换：长表 → 宽表
        wide = {}
        for b_hash, metric, value, computed_at in rows:
            if b_hash not in wide:
                wide[b_hash] = {"computed_at": computed_at}
            wide[b_hash][metric] = value

        valid_cols = {
            "sharpe",
            "sortino",
            "total_return",
            "max_drawdown",
            "cagr",
            "volatility",
            "calmar",
            "omega",
            "stability",
            "tail_ratio",
            "win_rate",
            "kurtosis",
            "skewness",
            "var_95",
            "cvar_95",
            "n_periods",
            "num_trades",
            "total_commission",
            "total_slippage",
            "avg_turnover",
        }
        for b_hash, vals in wide.items():
            cols_present = [c for c in valid_cols if c in vals]
            placeholders = ", ".join(["?"] * (2 + len(cols_present)))
            col_names = ", ".join(["backtest_hash", "computed_at"] + cols_present)
            values = [b_hash, vals["computed_at"]] + [vals[c] for c in cols_present]
            db.execute(
                f"INSERT OR IGNORE INTO backtest_metrics ({col_names}) VALUES ({placeholders})",
                values,
            )

    # --- 迁移 backtest_fold_metrics（如果采用长格式）---
    bfm_cols = {r[1] for r in db.execute("PRAGMA table_info(backtest_fold_metrics)").fetchall()}
    if "metric" in bfm_cols and "sharpe" not in bfm_cols:
        rows = db.execute(
            "SELECT backtest_hash, fold_id, metric, value, computed_at FROM backtest_fold_metrics"
        ).fetchall()
        db.execute("DROP TABLE backtest_fold_metrics")
        db.execute("""
            CREATE TABLE backtest_fold_metrics (
                backtest_hash TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
                fold_id INTEGER NOT NULL, metric TEXT NOT NULL,
                value REAL, computed_at TEXT NOT NULL,
                PRIMARY KEY (backtest_hash, fold_id, metric)
            )
        """)
        for row in rows:
            db.execute("INSERT OR IGNORE INTO backtest_fold_metrics VALUES (?,?,?,?,?)", row)

    db.commit()
    db.close()


def _add_cohort_metrics_table(db_path: Path) -> None:
    # 中文说明
    # 向现有的 test-data 注册库添加
    # cohort_metrics + backtest_paired_metrics。
    #
    # 表结构与 case_studies/utils/registry/store.py 中的定义一致。两张表
    # 最初都为空。读取方使用 LEFT JOIN / fetchall→pl.DataFrame，因此
    # 空表也能满足 CI 的需要。实际数据由 scripts/backfill_cohort_metrics.py
    # 和 01_aggregate_synthesis 中填充配对指标的程序回填。
    """Add cohort_metrics + backtest_paired_metrics to an existing test-data
    registry.

    Mirrors the schemas in case_studies/utils/registry/store.py. Both tables
    start empty; consumers use LEFT JOIN / fetchall→pl.DataFrame, so empty
    is fine for CI. Real backfill comes from scripts/backfill_cohort_metrics.py
    and the paired-metrics populator in 01_aggregate_synthesis.
    """
    db = sqlite3.connect(str(db_path))
    db.executescript("""
        CREATE TABLE IF NOT EXISTS backtest_paired_metrics (
            challenger_hash       TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
            benchmark_hash        TEXT NOT NULL,
            benchmark_kind        TEXT,
            periods_per_year      INTEGER,
            bootstrap_block_length INTEGER,
            bootstrap_n           INTEGER,
            sharpe_diff           REAL,
            sharpe_diff_ci95_lo   REAL,
            sharpe_diff_ci95_hi   REAL,
            ret_diff              REAL,
            ret_diff_ci95_lo      REAL,
            ret_diff_ci95_hi      REAL,
            max_dd_diff           REAL,
            max_dd_diff_ci95_lo   REAL,
            max_dd_diff_ci95_hi   REAL,
            info_ratio            REAL,
            info_ratio_ci95_lo    REAL,
            info_ratio_ci95_hi    REAL,
            prob_challenger_wins  REAL,
            p_value               REAL,
            computed_at           TEXT NOT NULL,
            PRIMARY KEY (challenger_hash, benchmark_hash)
        );
        CREATE TABLE IF NOT EXISTS cohort_metrics (
            cohort_type   TEXT NOT NULL,
            stage         TEXT,
            label         TEXT NOT NULL,
            family        TEXT,
            leader_hash   TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
            k_variants                  INTEGER NOT NULL,
            periods_per_year            REAL NOT NULL,
            computed_at                 TEXT NOT NULL,
            n_trials_effective_mp       REAL,
            n_trials_effective_er       REAL,
            dsr_raw                     REAL, dsr_raw_pvalue REAL,
            expected_max_sharpe_raw     REAL, min_trl_periods_raw REAL,
            dsr_mp                      REAL, dsr_mp_pvalue  REAL,
            expected_max_sharpe_mp      REAL, min_trl_periods_mp  REAL,
            dsr_er                      REAL, dsr_er_pvalue  REAL,
            expected_max_sharpe_er      REAL, min_trl_periods_er  REAL,
            ras_leader                  REAL,
            ras_complexity              REAL,
            ras_n_strategies            REAL,
            ras_pvalue                  REAL,
            reality_check_pvalue        REAL,
            reality_check_statistic     REAL,
            reality_check_k             REAL,
            pbo                         REAL,
            pbo_n_combinations          REAL,
            pbo_median_oos_rank         REAL,
            pbo_mean_degradation        REAL,
            pbo_n_folds                 REAL,
            leader_sharpe               REAL,
            leader_sortino              REAL,
            leader_min_trl              REAL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_cohort_unique
            ON cohort_metrics(cohort_type, COALESCE(stage, ''), label, COALESCE(family, ''));
        CREATE INDEX IF NOT EXISTS idx_cohort_leader ON cohort_metrics(leader_hash);
    """)
    db.commit()
    db.close()


def _upgrade_seeded_registry(cs_dir: Path) -> None:
    # 中文说明
    # 将从 test-data 复制的注册库升级到标准模式和当前标识版本。
    #
    # 生产代码使用 `_open_registry` 打开任何注册库：遇到旧库时，先迁移，
    # 再执行 REGISTRY_SCHEMA_SQL，最后声明不确定性指标列。因此，随附注册库
    # 缺少的表和列由实际运行时使用的同一套代码补齐，
    # 无需另写一份可能与之偏离的代码。
    #
    # 模式本身无法补齐的是数据值。在引入
    # `identity_version` 之前写入的注册库中，该列为 NULL，目录会将其识别为“旧版”，
    # 因此始终不会判为完整，而且库中连一条覆盖记录也没有。这里仅为缺少相应数据的行
    # 回填这两项内容，已经记录标识的行
    # 保持原样。
    """Bring a registry copied out of test-data up to the canonical schema and identity.

    `_open_registry` is the function production uses to open any registry: it migrates
    an old one, then runs REGISTRY_SCHEMA_SQL, then declares the uncertainty columns. So
    the tables and columns a shipped registry lacks are added by the same code that
    would add them in a real run, rather than by a copy of it that can drift.

    What the schema cannot supply is the values. A registry written before
    `identity_version` existed carries NULL there, which the catalog reads as "legacy"
    and therefore never complete, and it has no coverage row at all. Both are backfilled
    here for rows that lack them, and only for those - a row that already records its
    identity is left alone.
    """
    db = _open_registry(cs_dir)
    try:
        db.execute(
            "UPDATE training_runs SET identity_version = ? WHERE identity_version IS NULL",
            (IDENTITY_VERSION,),
        )
        db.execute(
            "UPDATE training_runs SET execution_tier = 'canonical' WHERE execution_tier IS NULL"
        )
        uncovered = db.execute(
            """SELECT p.prediction_hash, COUNT(f.fold_id)
               FROM prediction_sets p
               LEFT JOIN fold_metrics f ON f.prediction_hash = p.prediction_hash
               WHERE p.prediction_hash NOT IN (SELECT prediction_hash FROM prediction_coverage)
               GROUP BY p.prediction_hash"""
        ).fetchall()
        for p_hash, n_folds in uncovered:
            # n_folds_expected 必须等于 fold_metrics 的实际行数。
            # 目录会比较这两个数，因此在这里写死一个常量，反而会因两者不符
            # 而把记录标为不完整。
            db.execute(
                """INSERT OR IGNORE INTO prediction_coverage
                   (prediction_hash, expected_key_digest, actual_key_digest,
                    n_expected, n_actual, n_duplicates, n_missing, n_extra,
                    n_null, n_non_finite, n_folds_expected, n_folds_actual,
                    schema_json, artifact_digest, status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    p_hash,
                    _make_hash(f"keys/{p_hash}"),
                    _make_hash(f"keys/{p_hash}"),
                    100,
                    100,
                    0,
                    0,
                    0,
                    0,
                    0,
                    n_folds,
                    n_folds,
                    json.dumps({"symbol": "String", "timestamp": "Date"}),
                    # 这里使用空字符串，不使用 NULL：prediction_coverage.artifact_digest 受 NOT NULL 约束，
                    # 在 INSERT OR IGNORE 下，NULL 会导致整行被静默忽略，
                    # 不会抛出异常。因此，初版代码一条覆盖记录也没写入，
                    # 却仍通过了断言应有 23 条覆盖记录的测试。
                    # `results.py:419` 使用 `if recorded_digest:` 判断，因此 "" 表示
                    # “尚未记录，需要回填”，直到下方的处理步骤将其填入。
                    "",
                    "complete",
                ),
            )
        db.commit()
    finally:
        db.close()


def _seed_registry_db(cs_dir: Path, cs_id: str, primary_label: str) -> None:
    # 中文说明
    # 创建最小的 registry.db，其中包含所有模型族和阶段的条目。
    #
    # 模式来自生产代码使用的 `_open_registry` 函数，因此始终与
    # 标准模式一致。
    # 创建的条目可供 utils.case_study_analytics 和 utils.model_analysis
    # 查询，查询时不会崩溃。
    """Create a minimal registry.db with entries for all families and stages.

    The schema comes from `_open_registry`, the function production uses, so it cannot
    drift from the canonical one.
    Creates entries that utils.case_study_analytics and utils.model_analysis
    can query without crashing.
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if db_path.exists():
        try:
            _db = sqlite3.connect(str(db_path))
            cols = {r[1] for r in _db.execute("PRAGMA table_info(training_runs)").fetchall()}
            tables = {
                r[0]
                for r in _db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            bm_cols = {r[1] for r in _db.execute("PRAGMA table_info(backtest_metrics)").fetchall()}
            fm_cols = {r[1] for r in _db.execute("PRAGMA table_info(fold_metrics)").fetchall()}
            pm_cols = {
                r[1] for r in _db.execute("PRAGMA table_info(prediction_metrics)").fetchall()
            }
            _db.close()

            # 检查核心模式：training_runs 必须包含 training_hash
            has_core = "training_hash" in cols
            # 检查指标是否采用宽格式
            bm_wide = "sharpe" in bm_cols
            fm_wide = "ic" in fm_cols
            pm_wide = "ic_mean" in pm_cols
            has_all_tables = (
                "fold_metrics" in tables
                and "backtest_runs" in tables
                and "cohort_metrics" in tables
            )

            if has_core and has_all_tables and bm_wide and fm_wide and pm_wide:
                # 此处不能直接返回。这里所谓的“完全是最新版”只检查五个手工选定的列，
                # 而 test-data 随附的九个注册库全部满足这五项条件，
                # 却各缺十三张表和两列。检查一通过就返回，正是 #893 的首次修复
                # 没有产生任何效果的原因：只有未复制注册库时才会执行下方的标准 DDL，
                # 而 conftest 走的并非这条路径。
                # 应先将复制来的注册库升级到标准模式。
                _upgrade_seeded_registry(cs_dir)
                return

            # 已有模式，但缺少 cohort_metrics。直接添加该表，
            # 无需重建整个注册库（保留预置行）。
            if has_core and "cohort_metrics" not in tables:
                _add_cohort_metrics_table(db_path)
                tables.add("cohort_metrics")
                has_all_tables = (
                    "fold_metrics" in tables
                    and "backtest_runs" in tables
                    and "cohort_metrics" in tables
                )
                if has_core and has_all_tables and bm_wide and fm_wide and pm_wide:
                    return

            if not has_core:
                # 旧版模式（使用 run_id 而非 training_hash），必须重建
                db_path.unlink()
            else:
                # 核心模式正常，但指标需要迁移
                if not bm_wide or not fm_wide or not pm_wide:
                    _migrate_long_to_wide(db_path)
                # 继续向下执行，补齐缺失的条目
        except Exception:
            db_path.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    db = _open_registry(cs_dir)
    # 直接使用标准模式本身，无需重新定义。这段代码过去重复写了
    # 九条 CREATE TABLE 语句，文档字符串声称它们与
    # REGISTRY_SCHEMA_SQL“完全一致”，却没有任何检查来验证这一点。实际上，
    # 这里已经缺了十三张表，涵盖研究接口边界上的所有表，包括 prediction_coverage，
    # 还缺少 training_runs.identity_version。因此，笔记本通过研究 API
    # 从一个看似已填满数据的夹具中解析出的却是空目录（#893）。

    # 各模型族的 IC 值（符合实际的排序：gbm > linear > dl > 其他模型族）
    ic_values = {
        "linear": 0.018,
        "gbm": 0.025,
        "tabular_dl": 0.022,
        "deep_learning": 0.020,
        "latent_factors": 0.015,
        "causal_dml": 0.012,
    }

    # 为每个模型族与配置的组合插入训练运行记录、预测集和指标。
    # 为所有标签都插入记录，而不局限于主标签，以便第 26 章的笔记本
    # 能找到 lasso/fwd_ret_1d 这样的特定配置与标签组合。
    best_pred_hash = None
    best_ic = -1.0
    all_labels = [primary_label]

    # 从 setup.yaml 获取变体标签
    setup_path = CS_ROOT / cs_id / "config" / "setup.yaml"
    if setup_path.exists():
        setup = yaml.safe_load(setup_path.read_text())
        variants = setup.get("labels", {}).get("variants", [])
        if isinstance(variants, list):
            for v in variants:
                name = v if isinstance(v, str) else v.get("name", "")
                if name and name not in all_labels:
                    all_labels.append(name)

    for family in FAMILIES:
        config_names = FAMILY_CONFIGS[family]
        for config_name in config_names:
            for label in all_labels:
                t_hash = _make_hash(f"{cs_id}/{family}/{config_name}/{label}")
                p_hash = _make_hash(f"pred/{t_hash}/validation")
                ic = ic_values.get(family, 0.01)

                spec = {"family": family, "config_name": config_name, "label": label}
                db.execute(
                    """INSERT OR IGNORE INTO training_runs
                       (training_hash, family, label, config_name, spec_json, created_at,
                        git_commit, entry_point, identity_version, execution_tier)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        t_hash,
                        family,
                        label,
                        config_name,
                        json.dumps(spec),
                        FIXTURE_TS,
                        "fixture",
                        "fixture",
                        # 缺少这个值时，目录会将所有预置行识别为“旧版”，
                        # 进而判为不完整，因此按当前标识版本筛选的
                        # 笔记本将查不到任何记录。这里读取 IDENTITY_VERSION，
                        # 而不写死为 3，这样下次版本升级时夹具也会随之更新，
                        # 不会在新版本生效当天又悄然变成旧版。
                        IDENTITY_VERSION,
                        "canonical",
                    ),
                )
                db.execute(
                    """INSERT OR IGNORE INTO prediction_sets
                       (prediction_hash, training_hash, checkpoint_value, checkpoint_kind, split, created_at)
                       VALUES (?,?,?,?,?,?)""",
                    (p_hash, t_hash, 100, "final", "validation", FIXTURE_TS),
                )
                db.execute(
                    """INSERT OR IGNORE INTO prediction_metrics
                       (prediction_hash, computed_at, ic_mean, ic_std, ic_t, n_folds)
                       VALUES (?,?,?,?,?,?)""",
                    (p_hash, FIXTURE_TS, ic, ic * 0.3, ic / (ic * 0.3), 2),
                )
                # 各折指标（2 折），采用与生产模式一致的宽格式
                for fold_id in range(2):
                    fold_ic = ic + (0.002 if fold_id == 0 else -0.002)
                    db.execute(
                        """INSERT OR IGNORE INTO fold_metrics
                           (prediction_hash, fold_id, computed_at, ic, ic_std, n_entities, rmse, mae)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (
                            p_hash,
                            fold_id,
                            FIXTURE_TS,
                            fold_ic,
                            fold_ic * 0.3,
                            5,
                            0.05,
                            0.03,
                        ),
                    )

                # `complete` 要求同时满足以下条件（research/catalog.py:308-313）：标识版本为当前版本，
                # 有一条标为完整的覆盖记录，有一条 prediction_metrics 记录，
                # fold_metrics 的行数与 n_folds_expected 一致，且磁盘上存在产物。
                # 夹具之前只满足五项中的三项，因此每条记录都被判为部分完整。
                # n_folds_expected 必须等于上面 fold_metrics 的行数，即两行。
                # 摘要由写入产物的 _backfill_all_prediction_parquets
                # 填入。
                db.execute(
                    """INSERT OR IGNORE INTO prediction_coverage
                       (prediction_hash, expected_key_digest, actual_key_digest,
                        n_expected, n_actual, n_duplicates, n_missing, n_extra,
                        n_null, n_non_finite, n_folds_expected, n_folds_actual,
                        schema_json, artifact_digest, status)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        p_hash,
                        _make_hash(f"keys/{p_hash}"),
                        _make_hash(f"keys/{p_hash}"),
                        100,
                        100,
                        0,
                        0,
                        0,
                        0,
                        0,
                        2,
                        2,
                        json.dumps({"symbol": "String", "timestamp": "Date"}),
                        # 这里使用空字符串，不使用 NULL：prediction_coverage.artifact_digest 受 NOT NULL 约束，
                        # 在 INSERT OR IGNORE 下，NULL 会导致整行被静默忽略，
                        # 不会抛出异常。因此，初版代码一条覆盖记录也没写入，
                        # 却仍通过了断言应有 23 条覆盖记录的测试。
                        # `results.py:419` 使用 `if recorded_digest:` 判断，因此 "" 表示
                        # “尚未记录，需要回填”，直到下方的处理步骤将其填入。
                        "",
                        "complete",
                    ),
                )

                if label == primary_label and ic > best_ic:
                    best_ic = ic
                    best_pred_hash = p_hash

    # 为每个阶段插入回测运行记录（使用最佳模型的预测）
    if best_pred_hash:
        sharpe_by_stage = {
            "signal": 0.8,
            "allocation": 0.9,
            "cost_sensitivity": 0.7,
            "risk_overlay": 0.85,
        }
        for stage in BACKTEST_STAGES:
            b_hash = _make_hash(f"bt/{cs_id}/{stage}/{best_pred_hash}")
            spec = {
                "stage": stage,
                "prediction_hash": best_pred_hash,
                "chapter": f"ch{16 + BACKTEST_STAGES.index(stage)}",
                "signal": {"method": "equal_weight_top_k", "top_k": 5},
                "allocation": {"method": "equal_weight"},
                "costs": {"commission_bps": 5, "slippage_bps": 5},
                "execution": {"rebalance": "monthly"},
            }
            db.execute(
                """INSERT OR IGNORE INTO backtest_runs
                   (backtest_hash, prediction_hash, spec_json, stage, created_at, git_commit)
                   VALUES (?,?,?,?,?,?)""",
                (b_hash, best_pred_hash, json.dumps(spec), stage, FIXTURE_TS, "fixture"),
            )
            sharpe = sharpe_by_stage.get(stage, 0.5)
            db.execute(
                """INSERT OR IGNORE INTO backtest_metrics
                   (backtest_hash, computed_at, sharpe, sortino, total_return,
                    max_drawdown, cagr, volatility, calmar, n_periods)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    b_hash,
                    FIXTURE_TS,
                    sharpe,
                    sharpe * 1.2,
                    sharpe * 0.1,
                    -0.15,
                    sharpe * 0.05,
                    0.12,
                    sharpe * 0.33,
                    252,
                ),
            )

    db.commit()
    db.close()

    # 为注册库中的所有 prediction_hashes 创建合成预测 Parquet 文件
    # （包括夹具生成的和从生产环境抽样得到的）。使用 setup.yaml 中的真实
    # 资产代码和横跨留出集边界的日期，使回测笔记本能够运行
    # （结果没有实际意义，但流水线可以执行完毕）。
    _backfill_all_prediction_parquets(cs_dir, cs_id)


def _backfill_all_backtest_artifacts(cs_dir: Path) -> None:
    # 中文说明
    # 为每条 backtest_runs 记录生成合成的 daily_returns.parquet。
    #
    # 创建 `run_log/backtest/{hash}/daily_returns.parquet`，其中包含一小段
    # Float64 类型的日收益率序列。这样，解析回测哈希并读取对应日收益率产物的笔记本
    # （如 17_portfolio_construction/01_portfolio_metrics）
    # 就有文件可加载。序列值是有界随机噪声，CI 只要求
    # 流水线执行完毕，无需复现生产环境的策略表现。
    """Generate synthetic daily_returns.parquet for every backtest_runs entry.

    Creates `run_log/backtest/{hash}/daily_returns.parquet` with a small daily
    Float64 return series so notebooks that resolve a backtest hash and read
    its daily-returns artifact (e.g., 17_portfolio_construction/01_portfolio_metrics)
    have a file to load. Values are bounded random noise — CI only needs the
    pipeline to complete, not to reproduce production performance.
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return

    try:
        import numpy as np
        import polars as _pl
    except ImportError:
        return

    db = sqlite3.connect(str(db_path))
    try:
        rows = db.execute("SELECT backtest_hash FROM backtest_runs").fetchall()
    except sqlite3.OperationalError:
        rows = []
    db.close()
    if not rows:
        return

    bt_root = cs_dir / "run_log" / "backtest"
    bt_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n_days = 1000
    import datetime as _dt

    base = _dt.date(2020, 1, 1)
    day_list = [base + _dt.timedelta(days=i) for i in range(n_days)]

    for (b_hash,) in rows:
        artifact_dir = bt_root / b_hash
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / "daily_returns.parquet"
        if not path.exists():
            returns = rng.normal(loc=0.0005, scale=0.012, size=n_days).astype("float64")
            df = _pl.DataFrame({"timestamp": day_list, "daily_return": returns}).with_columns(
                _pl.col("timestamp").cast(_pl.Date)
            )
            df.write_parquet(path)

    _redescribe_backtest_digests(db_path, bt_root)


def _redescribe_backtest_digests(db_path: Path, bt_root: Path) -> None:
    # 中文说明
    # 让 backtest_runs 每一行的摘要映射都反映磁盘上的实际产物。
    #
    # 从生产环境抽样的行保留了生产代码写入的摘要映射，其中列有六个文件，
    # 包括 `equity.parquet` 和 `weights.parquet`。夹具只含其中一个文件，
    # 而且是合成的，因此连这个文件的内容哈希也与记录值不符。
    # `BacktestResult.completeness` 遍历该映射，报告遇到的第一个缺失文件，
    # 因而每个抽样得到的回测都会被判为不完整。
    #
    # 只有笔记本请求检查完整性时，这个问题才会暴露。此时 `_complete_only`
    # 会剔除整组候选，`resolve_field_members` 随即报告，已声明的标签
    # 没有可参与排名的验证集回测。运行看起来尚未完成，实际问题却是
    # 夹具记录描述了一些夹具从未包含的产物。
    # sp500_equity_option_analytics 的 17_costs 和 20_strategy_analysis
    # 就是这样失败的。
    #
    # 因此，这里根据磁盘上的实际文件重写映射，摘要计算方式与检查程序一致。
    # 这样，CI 仍会测试摘要验证分支，不会让所有夹具行都走旧版的 NULL 回退路径，
    # 也遵循了这个预置程序其余部分的规则：
    # 夹具记录应描述夹具实际包含的内容。
    """Make every backtest_runs row's digest map describe the artifacts on disk.

    The rows sampled from production carry the digest map production wrote - six
    files, `equity.parquet` and `weights.parquet` among them - and the fixture holds
    one of them, synthesized, so its content does not hash to the recorded value
    either. `BacktestResult.completeness` walks that map and reports the first file
    it cannot find, which makes every sampled backtest incomplete.

    Nothing surfaces that until a notebook asks for completeness. `_complete_only`
    then drops the whole field, and `resolve_field_members` reports it as declared
    labels having no rankable validation backtest - the run reads as unfinished when
    what is actually wrong is that the fixture row describes artifacts the fixture
    never had. sp500_equity_option_analytics' 17_costs and 20_strategy_analysis fail
    that way.

    So the map is rewritten from what is on disk, digested the same way the checker
    digests it. That keeps the digest-verification branch exercised in CI rather than
    routing every fixture row down the legacy NULL fallback, and it holds the rule
    the rest of this seeder holds: a fixture row describes what the fixture has.
    """
    try:
        import polars as _pl

        from case_studies.research.results import _verified_digest
    except ImportError:
        return

    from functools import partial

    db = sqlite3.connect(str(db_path))
    try:
        hashes = [row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")]
        for b_hash in hashes:
            present = sorted(
                path for path in (bt_root / b_hash).glob("*.parquet") if path.is_file()
            )
            if not present:
                continue
            digests = {
                path.name: _verified_digest(path, partial(_pl.read_parquet, path))
                for path in present
            }
            db.execute(
                "UPDATE backtest_runs SET artifact_digests_json = ? WHERE backtest_hash = ?",
                (json.dumps(digests, sort_keys=True), b_hash),
            )
        db.commit()
    except sqlite3.OperationalError:
        pass
    finally:
        db.close()


# 预测产物用来标识资产的列。除 cme_futures 使用 `product` 外，
# 其他案例都使用 `symbol`。较早版本的 test-data 中还可见
# `entity` 和 `ticker`。直接从数据框识别该列，无需按案例逐一声明，
# 这样无论写入时使用哪种命名约定，都能读取参考面板。
ENTITY_COLUMN_CANDIDATES = ("symbol", "product", "entity", "ticker")

# 预置产物中不同日期的数量。该数量与合成网格的日期预算一致：
# 采用参考面板是为了复用它的键，无需沿用它的长度。
SEEDED_DATE_BUDGET = 60


def _reference_panels(cs_dir: Path, hash_rows: list, survives, _pl) -> dict:
    # 中文说明
    # 每个 (split, label) 组合使用一个键与目标值面板，取自原样保留的产物。
    #
    # 选择产物时，优先选取组内最多未改动产物共用的面板，
    # 如有并列则选较大的面板，再并列则选哈希值最小的产物。每次重新生成时
    # 都必须得到相同选择。在组内已有产物共用的面板上预置数据，
    # 新生成的数据集才能与复制来的数据集连接，
    # 而不只是相互连接。
    #
    # 面板必须来自真实数据。过去，如果某组没有真实面板，对应标签的全部数据
    # 就会回退到 ``_weekday_grid``。它在整个窗口内生成大约六十个*日期*，
    # 相邻日期约隔八个工作日。这样的网格无法承载 8H 标签，
    # 13_backtest 因此在 CI 中拒绝了它，报错为“决策间隔 [9 天, 10 天, 12 天]
    # 与预测期 8H 不符”。同一案例明明有四个使用正确的 8 小时间隔网格的真实产物，
    # 却都没有用上。现在预置过程会保留磁盘上的每个产物，因此只要组内有自己的产物，
    # 就能在真实面板上预置数据。
    #
    # 按 ``SEEDED_DATE_BUDGET`` 规定的数量对日期进行子采样。所取日期属于参考面板
    # 自身的日期集合，而注册库已将这些日期限定在相应数据划分的窗口内，
    # 因此合成网格所强制执行的划分边界仍然有效。
    """One key/target panel per (split, label), taken from an artifact left in place.

    Which artifact: the panel that the most untouched artifacts in the group already
    share, then the larger panel, then the lowest hash. The choice has to come out
    the same on every regeneration, and seeding onto the panel the group already
    agrees on is what makes the seeded sets joinable with the copied ones rather
    than only with each other.

    A real panel matters, not just any panel. When a group had none, its whole label
    fell to ``_weekday_grid``, which emits about sixty *dates* across the window,
    roughly eight weekdays apart. An 8H label cannot live on that grid, and
    13_backtest rejected it in CI with "decision intervals [9 days, 10 days, 12 days]
    do not match horizon 8H" while four real artifacts on the correct 8-hour grid sat
    in the same case study unused. Every artifact on disk now survives seeding, so a
    group with any artifact of its own has a real panel to be seeded onto.

    The dates are subsampled to ``SEEDED_DATE_BUDGET``; they are a subset of the
    reference's own dates, which the registry places inside the split window, so the
    split boundary the fabricated grid enforces still holds.
    """
    groups: dict = {}
    for p_hash, split, label in hash_rows:
        if survives(p_hash):
            groups.setdefault((split, label), []).append(p_hash)

    panels = {}
    for key, hashes in groups.items():
        by_signature: dict = {}
        for p_hash in sorted(hashes):
            frame = _pl.read_parquet(
                cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
            )
            entity = next((c for c in ENTITY_COLUMN_CANDIDATES if c in frame.columns), None)
            if entity is None or not {"timestamp", "actual"} <= set(frame.columns):
                continue
            signature = panel_signature(frame, entity)
            by_signature.setdefault(signature, []).append((p_hash, frame, entity))
        if not by_signature:
            continue
        _, entries = choose_reference_panel(by_signature)
        _, frame, entity = entries[0]
        panels[key] = _subsampled_panel(frame, entity, _pl)
    return panels


def _intraday_split_skeleton(panels: dict, split, _pl):
    # 中文说明
    # 取自同一数据划分中另一标签的参考面板，仅含键和折号。
    #
    # 仅当该案例已有面板的时间点等间隔分布且间隔短于一天时，
    # 才返回此面板。对于日频案例，合成的工作日网格可以作为合理的替代，
    # 不同标签也完全可以使用不同的网格。对于日内案例，工作日网格
    # 根本无法替代真实网格，而且决策时间由案例本身决定，
    # 与具体标签无关。
    """A reference panel from another label of the same split, keys and folds only.

    Returned only when the panels this case study has are evenly spaced below a
    day. On a daily case study the fabricated weekday grid is a reasonable
    stand-in and labels can legitimately differ; on an intraday one it is not a
    stand-in at all, and the decision times are a property of the case study
    rather than of the label.
    """
    from datetime import timedelta

    candidates = []
    for (panel_split, panel_label), panel in sorted(
        panels.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
    ):
        if panel_split != split or panel_label is None:
            continue
        dates = panel["timestamp"].unique().sort()
        if dates.len() < 2:
            continue
        if dates.diff().drop_nulls().min() < timedelta(days=1):
            candidates.append(panel)
    return candidates[0] if candidates else None


def _subsampled_panel(frame, entity: str, _pl):
    # 中文说明
    # 将参考产物精简到标准预置列，并按日期预算取样。
    #
    # 保留参考产物自身的时间戳和标识符数据类型：预置产物必须与参考产物
    # 精确连接，转换任意一侧连接键的类型都可能导致所有行
    # 被静默丢弃。标识符也沿用参考产物的列名。
    # 过去这里误以为“cme_futures 注册的是 ``product``”，
    # 因此将标识符重命名为各案例自己的 ``entity_col``。实际情况是，
    # 九个标准注册库中的每个预测产物都以 ``symbol`` 为键，cme_futures 也不例外。
    # 在该案例中，这一列保存期货品种的根代码，标签则将这些代码存放在 ``product`` 列中。
    # 重命名使夹具与 `07_conformal_position_sizing` 彼此一致，
    # 却与所有注册库都不一致。
    """A reference artifact reduced to the canonical seeded columns and date budget.

    Keeps the reference's own timestamp and identifier dtypes: a seeded artifact has
    to meet the reference on an exact join, and a cast on either side of that key
    would silently drop every row. The identifier keeps the reference's name too.
    This used to rename it to a per-case-study ``entity_col`` on the belief that
    "cme_futures registers ``product``". It does not: every prediction artifact in
    all nine canonical registries is keyed ``symbol``, cme_futures included, where
    that column holds the product roots its labels store under ``product``. The
    rename made the fixture and `07_conformal_position_sizing` agree with each
    other and with no registry.
    """
    dates = frame["timestamp"].unique().sort()
    # 日频参考面板可以按固定步长取样，因为周末本来就会使时间间隔不等，
    # 而且这种取样方式能让预置面板覆盖整个窗口。
    # 但对等间隔的日内参考面板，这种做法是错误的：crypto_perps_funding
    # 每 8 小时决策一次，共 1956 次，按 1956 // 60 的步长取样，
    # 预置集中的决策间隔就变成 10 天 16 小时，13_backtest 会因其与
    # 8H 预测期不符而拒绝这些数据。到这一步，面板已无法补救，
    # 因为要检查的正是时间间隔。因此，对频率高于日频的参考面板，
    # 保留一段按原始间隔排列的连续数据。让这段数据结束于参考面板的最后一次决策，
    # 也是原先按步长取样想达到的目的。由于每个日期都来自参考面板本身，
    # 整段数据仍位于对应划分的窗口内。
    from datetime import timedelta

    # 取最小间隔，不要求所有间隔相同：已经按折切分的面板在折与折之间
    # 会有时间跳跃。若要求只出现一种间隔，恰好会排除这里
    # 要识别的日内面板。
    gaps = dates.diff().drop_nulls() if dates.len() > 1 else None
    evenly_spaced_intraday = gaps is not None and gaps.min() < timedelta(days=1)
    if evenly_spaced_intraday:
        # 按折分别取尾部数据。如果直接取整个面板的尾部，所有数据都会落在
        # 最后一折，预置集就成了 n_folds=1，
        # 扩展窗口共形校准会直接拒绝这样的数据集。
        fold_col = next((c for c in ("fold", "fold_id") if c in frame.columns), None)
        if fold_col is None:
            kept = dates.tail(SEEDED_DATE_BUDGET)
        else:
            folds = frame[fold_col].unique().sort()
            per_fold = max(2, SEEDED_DATE_BUDGET // max(1, folds.len()))
            kept = (
                frame.group_by(fold_col)
                .agg(_pl.col("timestamp").unique().sort().tail(per_fold))
                .explode("timestamp")["timestamp"]
                .unique()
                .sort()
            )
    else:
        step = max(1, dates.len() // SEEDED_DATE_BUDGET)
        kept = dates.gather(range(0, dates.len(), step))
        if kept[-1] != dates[-1]:
            kept = kept.append(dates[-1:])
    panel = frame.filter(_pl.col("timestamp").is_in(kept.implode()))
    if "fold" in panel.columns:
        fold = _pl.col("fold")
    else:
        # 与合成网格一致：按日期划分各折，不能按行划分，否则每个资产代码
        # 都只会出现在一折中，导致无法按资产分别进行共形校准。
        fold = (
            _pl.col("timestamp")
            .rank("dense")
            .sub(1)
            .floordiv(max(1, kept.len() // 2 + 1))
            .mod(2)
            .alias("fold")
        )
    columns = [
        _pl.col(entity).alias("symbol"),
        _pl.col("timestamp"),
        fold.alias("fold"),
        _pl.col("actual"),
    ]
    # 分类标签的参考产物除了类别目标，还包含连续型评估目标。
    # 如果在这里丢弃连续目标，组内的预置集就得为组内已有的一列
    # 另造替代值，结果同一组中的两个成员
    # 会对同一笔实际收益率给出不同的值。
    if "eval_actual" in panel.columns:
        columns.append(_pl.col("eval_actual"))
    return panel.select(columns)


def _label_artifact_panel(cs_dir: Path, label: str, window, n_folds: int, _pl):
    # 中文说明
    # 从夹具自身的标签产物中提取键与目标值面板。
    #
    # 这是使用合成网格前的最后一个选择，对组内领先者尤其重要。
    # `sample_registry_for_tests` 只对注册库的行抽样，不复制预测产物，因此，如果标签所在组
    # 在磁盘上没有产物，就曾经无从提取面板，只能对占位资产代码使用
    # `_weekday_grid`，并随机生成 `actual`。重放笔记本按哈希锁定该组领先者后，
    # 直到下游数个阶段以外，才因与真实价格的相关性未达到 >0.99 的门槛
    # 而失败，报错位置远离此处。
    #
    # 标签产物就是合适的数据源，而且夹具中已经有了。它的
    # (entity, timestamp) 键正是每个笔记本用来连接数据的键，标签列则保存
    # 这些笔记本要检查的实际值。该值由阶段 02 根据夹具自身的价格计算，
    # 因此这种构造方式本身就能满足相关性要求。这正是关于缺少组内领先者的
    # 警告注释所要求的做法。若复制生产产物，只要上游重新生成任何数据，
    # 副本就会过时。
    #
    # 如果产物不存在、没有可用的键，或在相应数据划分的窗口内没有数据，
    # 则返回 None。这些情况仍由合成网格处理。
    """A key/target panel taken from the fixture's own label artifact.

    The last resort before the fabricated grid, and the one that matters for a cohort
    leader. `sample_registry_for_tests` samples registry rows and copies no prediction
    artifacts, so a label whose group has no artifact on disk had nothing to take a panel
    from and fell to `_weekday_grid` over placeholder symbols with a random `actual`. A
    replay notebook that pins the leader by hash then failed a >0.99 correlation gate
    against real prices several stages downstream, nowhere near here.

    The label artifact is the right source and it is already in the fixture: its
    (entity, timestamp) keys are the ones every notebook joins on, and its label column is
    the realized value those notebooks check - computed by stage 02 from the fixture's own
    prices, so the gate is satisfied by construction. That is what the comment on the
    missing-leader warning asks for, and it is not a copy of the production artifact,
    which would be stale the moment anything upstream is regenerated.

    Returns None when the artifact is absent, carries no usable key, or holds nothing
    inside the split window - the fabricated grid still covers those.
    """
    from datetime import timedelta

    path = cs_dir / "labels" / f"{label}.parquet"
    if not path.is_file():
        return None
    try:
        frame = _pl.read_parquet(path)
    except Exception:  # noqa: BLE001 - an unreadable label is not ours to fix here
        return None
    entity = next((c for c in ENTITY_COLUMN_CANDIDATES if c in frame.columns), None)
    if entity is None or "timestamp" not in frame.columns or label not in frame.columns:
        return None

    start, end = window
    as_date = _pl.col("timestamp")
    if frame.schema["timestamp"] != _pl.Date:
        as_date = as_date.cast(_pl.Date)
    frame = frame.filter((as_date >= start) & (as_date <= end)).drop_nulls([label])
    if frame.is_empty():
        return None

    # 仅适用于日频或更低频率。对于频率高于日频的面板，`_subsampled_panel` 必须
    # 按原始间隔保留一段连续数据，因为按步长抽样会使 8H 标签的决策相隔十天，
    # `13_backtest` 会因其与预测期不符而拒绝这些决策。对于分钟 K 线标签，
    # 这段数据只有连续六十分钟。在 nasdaq100_microstructure 上实测，所有预置集
    # 都缩减到了 2021-06-15 14:44 至 15:43，仅占一年窗口中的一小时，
    # 于是参数扫描中的每种配置都得到相同的夏普比率，
    # `14_backtest` 在执行 `hist(..., bins=30)` 时失败，报错为“相对于数据范围，分箱数过多”。
    # 合成网格则覆盖整个窗口。在这里能够对日内标签进行子采样
    # 且不破坏其时间间隔之前，使用合成网格
    # 更适合日内案例。
    stamps = frame.get_column("timestamp").unique().sort()
    if stamps.len() > 1:
        gaps = stamps.diff().drop_nulls()
        if gaps.len() and gaps.min() < timedelta(days=1):
            return None
    # `actual` 就是标签本身的实际值，因此无需重新抽样：这正是按哈希锁定预测的
    # 笔记本期望找到的目标值，无需使用替代值。
    frame = frame.select(
        _pl.col(entity),
        _pl.col("timestamp"),
        _pl.col(label).alias("actual"),
    ).sort("timestamp", entity)
    panel = _subsampled_panel(frame, entity, _pl)
    # `_subsampled_panel` 默认将没有折号列的数据框划分为两折。注册库记录给出
    # 该次运行声明的折数。产物的折数偏少，同样无法通过折数一致性检查，
    # 因此这里对保留下来的日期重新分折：
    # 按连续日期分块，每折一块，块大小向下取整，余下的日期并入最后一块，
    # 与合成网格的做法完全一致。
    kept = panel["timestamp"].unique()
    block = max(1, kept.len() // max(1, n_folds))
    # 使用排名而不通过字典映射：Python datetime 往返转换后为微秒精度，
    # `replace_strict` 无法将它与毫秒精度的列匹配，
    # 而所有日内案例存储的都是毫秒精度的列。
    return panel.with_columns(
        _pl.col("timestamp")
        .rank("dense")
        .sub(1)
        .floordiv(block)
        .clip(upper_bound=n_folds - 1)
        .cast(_pl.Int64)
        .alias("fold")
    )


def _normalize_prediction_timestamp_zone(cs_dir: Path) -> None:
    # 中文说明
    # 将一个案例中各预测产物的时区统一为其标签使用的时区。
    #
    # `_subsampled_panel` 保留每个参考产物本身的数据类型，并说明了原因：
    # 预置集必须能与参考产物精确连接，转换任意一侧连接键的类型，
    # 都会悄无声息地丢掉所有行。这在同一个 (split, label) *组内*是正确的，
    # 却不能保证组间一致。因此，当夹具自身的产物类型不一致时，
    # 同时读取两个标签的笔记本就会报错：
    #
    #     SchemaError: 无法确定 datetime[us] 与
    #                  datetime[us, UTC] 的公共超类型
    #
    # crypto_perps_funding 随附的九个产物使用三种数据类型：四个是 `ms, UTC`，
    # 四个是无时区的 `ms`，一个是无时区的 `us`。去掉时区后，八个验证集产物
    # 全部落在同一张网格上，留出集产物则落在自己的网格上，
    # 可见这三种类型只是同一批时刻的三种写法。
    #
    # 时区取自案例自身的标签，不按多数决定，也不使用默认值，
    # 因为预测最终要与标签连接。加密资产案例的标签始终使用 `ms, UTC`，
    # 如果把预测统一成无时区类型，就只是把一种冲突
    # 换成了另一种：
    #
    #     连接键的数据类型不匹配：左侧 `timestamp` 的 datetime[ms]
    #     与右侧 `timestamp` 的 datetime[ms, UTC] 不匹配
    #
    # 这里只调整时区。时间单位保留原样：夹具的标签与特征已经混用 `ms` 和 `us`，
    # 并没有产生问题，为统一单位而重写产物并不能解决任何问题。
    # 无论哪种情况，数据值均不变，因此重放笔记本对组内领先者执行的
    # 历史目标值检查不受影响。正因如此，即使某个产物通常会在预置时原样保留，
    # 也可以安全地为了统一时区而重写它。
    #
    # 如果案例的产物与标签的时区已经一致，就不作改动。
    """Put one case study's prediction artifacts in the timezone its labels use.

    `_subsampled_panel` preserves each reference artifact's own dtype, and says
    why: a seeded set has to meet its reference on an exact join, and a cast on
    either side of that key silently drops every row. That is right *within* a
    (split, label) group and says nothing across groups, so when the fixture's own
    artifacts disagree a notebook that reads two labels together fails:

        SchemaError: failed to determine supertype of datetime[us] and
                     datetime[us, UTC]

    crypto_perps_funding ships nine artifacts in three dtypes: four `ms, UTC`,
    four `ms` naive, one `us` naive. Stripping the zone collapses all eight
    validation artifacts onto one identical grid and the holdout artifact onto its
    own, so the three are the same instants written three ways.

    The zone comes from the case study's OWN labels rather than from a majority
    vote or a default, because the labels are what a prediction is ultimately
    joined against - crypto's are `ms, UTC` throughout, and normalizing the
    predictions to naive instead traded one collision for another:

        datatypes of join keys don't match - `timestamp`: datetime[ms] on left
        does not match `timestamp`: datetime[ms, UTC] on right

    Only the zone is touched. The time unit is left alone: the fixture already
    mixes `ms` and `us` across labels and features without trouble, so unifying it
    would rewrite artifacts to fix nothing. Values are untouched either way, so
    the historical-target checks a replay notebook runs against a cohort leader
    are unaffected - which is what makes it safe to rewrite an artifact that
    otherwise survives seeding.

    A case study whose artifacts already agree with its labels is not touched.
    """
    predictions = cs_dir / "run_log" / "predictions"
    if not predictions.is_dir():
        return
    try:
        import polars as _pl
    except ImportError:
        return

    zone = None
    for label_file in sorted((cs_dir / "labels").glob("*.parquet")):
        try:
            dtype = _pl.read_parquet_schema(label_file).get("timestamp")
        except Exception:  # noqa: BLE001 - an unreadable label is not ours to fix here
            continue
        if isinstance(dtype, _pl.Datetime):
            zone = dtype.time_zone
            break
    if zone is None:
        return

    for path in sorted(predictions.glob("*/predictions.parquet")):
        try:
            dtype = _pl.read_parquet_schema(path).get("timestamp")
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(dtype, _pl.Datetime) or dtype.time_zone == zone:
            continue
        frame = _pl.read_parquet(path)
        column = _pl.col("timestamp")
        # 无时区列的本地钟表时间与带时区的列相同，因此只需标注时区，无需平移时间。
        # 如果列原本使用的是另一个时区，才进行时区转换。
        if dtype.time_zone is None:
            frame = frame.with_columns(column.dt.replace_time_zone(zone))
        else:
            frame = frame.with_columns(column.dt.convert_time_zone(zone))
        frame.write_parquet(path)


def _drop_stale_conformal_widths(cs_dir: Path) -> None:
    # 中文说明
    # 删除与同目录下的预测不再匹配的区间宽度产物。
    #
    # 如果缺少 ``conformal_widths.parquet``，``load_conformal_widths`` 会重新生成它。
    # 对于引入 ``calibration_version`` 列之前生成的文件，该函数会拒绝读取，
    # 以免在不报错的情况下误读数据。夹具为
    # crypto_perps_funding/4d279db5157d 随附的恰好就是这样的旧文件，
    # 导致 14_portfolio_management 在第十三个单元格执行失败。
    #
    # 如果同目录的预测刚被重写，宽度文件也会过时，因为用于校准的残差
    # 来自已不存在的评分。因此，这两类宽度文件都会被删除，等到需要时
    # 再重新生成。删除文件即可完成修复，
    # 这里无需知道如何计算区间宽度。
    """Remove a widths artifact that no longer matches the predictions beside it.

    ``load_conformal_widths`` regenerates a missing ``conformal_widths.parquet``,
    and refuses one that predates the ``calibration_version`` column rather than
    silently mis-reading it. The fixture ships exactly such a legacy file for
    crypto_perps_funding/4d279db5157d, which took 14_portfolio_management down at
    its thirteenth cell.

    A widths file is also stale whenever the predictions next to it were just
    rewritten - the calibration residuals came from scores that no longer exist -
    so both are dropped and left to regenerate on demand. Deleting is the whole
    fix: nothing here has to know how to compute widths.
    """
    predictions = cs_dir / "run_log" / "predictions"
    if not predictions.is_dir():
        return
    try:
        import polars as _pl
    except ImportError:
        return
    for widths in predictions.glob("*/conformal_widths.parquet"):
        try:
            columns = _pl.read_parquet_schema(widths).keys()
        except Exception:  # noqa: BLE001 - an unreadable artifact is a stale one
            widths.unlink(missing_ok=True)
            continue
        if "calibration_version" not in columns:
            widths.unlink(missing_ok=True)


def _record_prediction_artifact_digests(cs_dir: Path) -> None:
    # 中文说明
    # 在产物生成后，记录其实际摘要。
    #
    # `PredictionResult.complete` 将 Parquet 文件的 `value_digest(...)` 与
    # `prediction_coverage.artifact_digest` 对照验证（`research/results.py:419-423`）。这项检查
    # 比目录中的 `complete` 列更严格，后者只读取 `coverage.status` 就结束了。
    # 因此，从目录中可以顺利冻结一组候选，但仅隔一行代码，
    # `require_complete` 就可能拒绝这组候选。这里遇到的正是这种情况：夹具写入了
    # `_make_hash` 生成的 12 字符模拟值，而 `value_digest` 生成的是 16 个字符。
    # 因此，任何预置预测都不可能匹配，执行到更严格的完整性检查时，
    # 所有路径得到的都是 `complete=False`。
    #
    # 记录实际摘要比留空更好。`results.py:412-418` 将 NULL 视为
    # “旧版数据，需要回填”，不会判定为冲突，所以用 NULL 也能通过检查。
    # 但这样一来，夹具明明可以如实记录产物摘要，却没有留下记录，
    # 日后如果改为强制要求摘要，就会无据可查。
    #
    # 此步骤在 `_backfill_all_prediction_parquets` 之后运行，因为只有文件生成后，
    # 才能计算描述该文件的摘要。
    #
    # 凡是有产物的行，都要记录或更新摘要，而不只填补空值。预置程序
    # 会在抽样后重写产物：`_backfill_all_prediction_parquets` 用合成评分覆盖
    # 大多数产物的评分，`_normalize_prediction_timestamp_zone` 则重写其余产物的
    # 时间戳列。因此，从生产环境带过来的摘要所描述的文件已不存在。
    # 抽样程序还不复制 `prediction_coverage` 时，所有行到这一步时摘要都为空，
    # 两种处理方式没有差别。一旦开始复制该表，过时的生产摘要就会保留下来，
    # 任何读取该预测的程序都会将其判为不完整。
    """Record the digest the artifact actually has, once the artifact exists.

    `PredictionResult.complete` verifies `value_digest(...)` of the parquet against
    `prediction_coverage.artifact_digest` (`research/results.py:419-423`), and that check is
    stricter than the catalog's `complete` column - which reads `coverage.status` and stops
    there. So a population can freeze cleanly from the catalog and be rejected by
    `require_complete` one line later, which is what happened here: the fixture wrote a
    fabricated 12-character `_make_hash` value where `value_digest` produces 16, so no
    seeded prediction could ever match and every path reaching the stricter definition saw
    `complete=False`.

    Recording the real digest is better than recording none. `results.py:412-418` treats a
    NULL as "legacy, backfill it" rather than as a conflict, so NULL would also have worked -
    but it makes the fixture silent about its artifacts where it can be truthful about them,
    and a later change that starts requiring the digest would find nothing recorded.

    Runs after `_backfill_all_prediction_parquets`, because the digest cannot be computed
    before the file it describes exists.

    Every row with an artifact is (re)recorded, not only the ones left empty. The seeder
    rewrites artifacts after they are sampled - `_backfill_all_prediction_parquets` writes
    synthetic scores over most of them, `_normalize_prediction_timestamp_zone` rewrites the
    timestamp column of the rest - so a digest carried over from production describes a file
    that no longer exists. While the sampler copied no `prediction_coverage`, every row
    reached here empty and the distinction did not arise; once it copies the table, a stale
    production digest survives and every reader of that prediction reads it as incomplete.
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return
    import polars as pl

    from case_studies.utils.artifact_digest import value_digest

    with sqlite3.connect(str(db_path)) as db:
        rows = db.execute(
            "SELECT prediction_hash, artifact_digest FROM prediction_coverage"
        ).fetchall()
        for p_hash, recorded in rows:
            artifact = cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
            if not artifact.is_file():
                continue
            try:
                digest = value_digest(pl.read_parquet(artifact))
            except Exception:
                continue
            if digest == recorded:
                continue
            db.execute(
                "UPDATE prediction_coverage SET artifact_digest = ? WHERE prediction_hash = ?",
                (digest, p_hash),
            )
        db.commit()


def _declared_long_short(cs_id: str) -> bool:
    # 中文说明
    # 返回案例声明的持仓选择模式，如果无法读取，则使用仅做多模式。
    #
    # `get_declared_long_short` 会调用 `get_backtest_config`，后者解析的案例配置
    # 超出了夹具的需要。如果某个案例的回测配置块加载失败，回退到仅做多模式，
    # 即可保留预置程序原先对这类案例的处理方式，避免因一个案例出错
    # 而导致仓库中的所有夹具都失败。
    """The case study's declared selection mode, or long-only if it cannot be read.

    `get_declared_long_short` goes through `get_backtest_config`, which resolves more of the
    case study's configuration than a fixture needs. Falling back to long-only on failure keeps
    the seeder's old behaviour for a case study whose backtest block does not load, rather than
    failing every fixture in the repo over one of them.
    """
    try:
        from case_studies.utils.sweep_config import get_declared_long_short

        return get_declared_long_short(cs_id)
    except Exception:
        return False


def _seeded_panel_width(setup: dict, *, long_short: bool) -> int:
    # 中文说明
    # 合成预测面板需要包含多少个实体。
    #
    # 原先为了提高速度，将标的数量上限设为十个。这个上限也在无形中决定了 CI 能测试哪些持仓集中度。
    # `get_top_k_values_for` 会剔除所有大于或等于可交易标的总数的 k，因为
    # 持有全部标的得到的是等权基准，而非基于预测构建的投资组合。因此，
    # 只有十个标的的面板会从声明的网格中删除 `top_k` 为 10 和 20 的配置，而不会运行其退化情形。
    # 九个案例中有六个声明了大于或等于 20 的 k，这些配置却从未
    # 在 CI 中运行过。
    #
    # 因此，面板宽度要足以让声明中允许持有最多标的的配置仍能限制持仓范围。
    # 宽度下限沿用原来的十个标的，以免影响只声明了较窄配置的案例；
    # 调用处再以案例自身标签包含的标的数为上限。
    #
    # 要让这一限制起作用，所需的标的数因配置而异。只做多的配置在 ``k`` 下需要 ``k + 1``
    # 个标的，这样选出的才是真子集，而这正是过滤器检查的条件。
    # 多空配置在多头和空头两侧各选 ``k`` 个标的，因此 ``get_top_k_values_for`` 会剔除所有
    # 满足 ``2k > n_assets`` 的 ``k``，这种配置需要 ``2k + 1`` 个标的。如果一律按只做多来确定面板宽度，
    # 声明了横截面空头组合的七个案例中，持仓范围最宽的配置仍会像以前一样
    # 被过滤掉。本函数正是为修复这个问题而设。
    #
    # 选择模式取自 ``mapping.position_state_space``，读取时使用参数扫描本身调用的
    # ``get_declared_long_short``。``account.allow_short_selling`` 仅表示执行层面的卖空权限，
    # ``sp500_options`` 就拥有该权限，但只选择多头头寸。
    """How many entities a fabricated prediction panel has to carry.

    Ten was a speed cap, and it silently decided what CI measures about concentration.
    `get_top_k_values_for` drops every k at or above the traded universe, because holding
    everything is the equal-weight benchmark rather than a prediction-based portfolio - so
    a ten-name panel deletes `top_k` 10 and 20 from the declared grid instead of running
    them degenerately. Six of the nine case studies declare a k of 20 or more, and none of
    those arms has ever executed in CI.

    The width is therefore whatever the widest declared concentration needs in order to be
    a restriction, floored at the old ten so a case study that declares nothing wide is
    unaffected, and capped by what the case study's own label carries at the call site.

    What "a restriction" needs is not one number. A long-only arm at ``k`` needs ``k + 1``
    names: the arm then selects a strict subset, which is the property the filter checks for.
    A long-short arm takes ``k`` names on each side, so ``get_top_k_values_for`` drops every
    ``k`` with ``2k > n_assets`` and it needs ``2k + 1``. Sizing every case study as if it were
    long-only left the widest arms of the seven that declare a cross-sectional short sleeve
    filtered out exactly as before, which is the defect this function exists to fix.

    The selection mode comes from ``mapping.position_state_space``, read through the same
    ``get_declared_long_short`` the sweep itself calls - not from ``account.allow_short_selling``,
    which is an execution permission that ``sp500_options`` holds while selecting long-only.
    """
    sweep = ((setup.get("backtest") or {}).get("sweep")) or {}
    declared: set[int] = set()
    for values in (sweep.get("top_k_grid") or {}).values():
        declared.update(values if isinstance(values, list) else [values])
    cascade_k = (sweep.get("htm_cost_cascade") or {}).get("top_k")
    if cascade_k:
        declared.add(cascade_k)
    numeric = {int(k) for k in declared if isinstance(k, int | float)}
    if not numeric:
        return 10
    sides = 2 if long_short else 1
    return max(10, sides * max(numeric) + 1)


def _label_files_primary_first(cs_dir: Path, primary_label: str | None) -> list[Path]:
    # 中文说明
    # 案例的标签 Parquet 文件，主标签文件排在首位。
    #
    # 其余文件保持字母顺序。因此，如果主标签没有对应的
    # Parquet 文件，或者文件缺少键列，案例就会回退到
    # 原先使用的那个文件。
    """The case study's label parquets, its primary label first.

    The rest keep their alphabetical order, so a case study whose primary label has no
    parquet - or whose parquet lacks the key columns - falls back to exactly the file it
    used before.
    """
    files = sorted((cs_dir / "labels").glob("*.parquet"))
    if not primary_label:
        return files
    primary = cs_dir / "labels" / f"{primary_label}.parquet"
    if primary not in files:
        return files
    return [primary, *(path for path in files if path != primary)]


def _backfill_all_prediction_parquets(cs_dir: Path, cs_id: str) -> None:
    # 中文说明
    # 为注册库中的每个哈希值生成合成预测 Parquet 文件。
    #
    # 在同一个 (split, label) 组合下注册的所有哈希值都基于同一个键与目标值面板
    # 生成测试数据，因此任意两个预测集都可以连接。如果测试夹具中已有本函数
    # 会原样保留的产物，就由它提供面板，见
    # ``_reference_panels``。否则，使用 setup.yaml 中的标的代码，在注册记录声明的
    # 窗口内构建面板：``validation`` 记录使用交叉验证的验证窗口，
    # ``holdout`` 记录使用配置的留出集窗口。这样，生成的产物就不会包含
    # 其注册分区以外的决策。
    # 两种情况下生成的预测值都是随机噪声。
    #
    # 即使已有复制过来的中间产物，加密资产案例仍会对产物做规范化处理，因为其
    # 模型分析要求使用同一个面板。每个标签的组内领先者预测是例外：回放笔记本
    # 按哈希值锁定该预测，并与真实历史值核对。因此，如果磁盘上已有真实产物，
    # 就将其保留，并以它为面板生成该标签的
    # 其余预测集。
    """Generate synthetic prediction parquets for every hash in the registry.

    Every hash registered under one (split, label) is seeded on one key and target
    panel, so any two of them join. Where the fixture already carries an artifact
    this function leaves alone, that artifact supplies the panel - see
    ``_reference_panels``. Otherwise the panel is built from setup.yaml's symbols
    over the window the registry row declares - the CV validation window for
    ``validation`` rows, the configured holdout for ``holdout`` rows - so a seeded
    artifact can never claim decisions outside the split it is registered under.
    Predictions are random noise either way.

    Crypto artifacts are normalized even when copied intermediates exist because its
    model analysis requires that one common panel - except each label's cohort-leader
    prediction, which a replay notebook pins by hash and checks against real
    historical values; those keep whatever real artifact already exists on disk, and
    are the panel the rest of the label is seeded onto.
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return

    try:
        import numpy as np
        import polars as _pl
    except ImportError:
        return

    # 此处与上面的 numpy/polars 分开导入。如果此项导入失败，每个哈希值
    # 都会回退到以留出集为基准的网格，生成的测试夹具约束较弱。如果把它并入
    # 上面的 try，一旦导入失败，就会跳过整个回填过程，
    # 笔记本将没有任何预测产物可用。
    try:
        from case_studies.utils.cv_window import canonical_window
    except ImportError:
        canonical_window = None

    # 获取每个预测哈希值及其注册时所属的分区和标签，
    # 以便在各自的窗口内构建产物。某些案例的注册库早于
    # 这项连接查询，因此遇到缺表或缺列时，必须回退到原先只使用哈希值的行为，
    # 而不能中止测试数据的生成。
    db = sqlite3.connect(str(db_path))
    try:
        hash_rows = db.execute(
            """
            SELECT ps.prediction_hash, ps.split, t.label
            FROM prediction_sets ps
            LEFT JOIN training_runs t ON ps.training_hash = t.training_hash
            """
        ).fetchall()
    except sqlite3.OperationalError:
        hash_rows = [
            (r[0], None, None)
            for r in db.execute("SELECT prediction_hash FROM prediction_sets").fetchall()
        ]
    # 每项预测对应的训练运行声明了多少折。如果合成面板的折数与之不同，
    # 夹具就不只是约束较弱，而是会被直接拒绝：
    # `insight_chapter.load_selected_predictions` 从训练规格中读取声明的折数，
    # 如果产物的折编号列未恰好列出
    # `range(n_folds)` 的全部取值，就会拒绝该产物。这里曾将折数写死为二，因此对于采样器恰好纳入可选范围的任何哈希值，
    # 每个执行到这项检查的笔记本都会看到 `expected fold IDs [0..7], observed [0, 1]`。
    # 扩大采样范围后，ch13 就是这样在 etfs/77ca2284b27b 上失败的。
    declared_folds: dict[str, int] = {}
    try:
        from case_studies.utils.registry.specs import declared_fold_count

        for _p_hash, _spec_json in db.execute(
            """
            SELECT ps.prediction_hash, t.spec_json
            FROM prediction_sets ps
            JOIN training_runs t ON ps.training_hash = t.training_hash
            """
        ).fetchall():
            if not _spec_json:
                continue
            try:
                count = declared_fold_count(json.loads(_spec_json))
            except (ValueError, TypeError):
                continue
            if count > 0:
                declared_folds[_p_hash] = count
    except (sqlite3.OperationalError, ImportError):
        pass
    # 组内领先者的预测是已冻结的载体，策略分析、投资组合、
    # 成本或风险笔记本通过 cohort_metrics(cohort_type='stagelabel',
    # stage='signal')，并用哈希值锁定该预测集。这些笔记本会核验该预测集的真实
    # 历史目标值与真实原始价格进行核对（例如要求相关系数 >0.99），而
    # 合成噪声永远无法满足该要求。因此，这些哈希值会保留磁盘上已有的真实产物，
    # 不参与下方的通用重写流程。
    # 早于 cohort_metrics 表的注册库没有需要豁免的组内领先者，
    # 这是此处唯一值得容许的情况。如果一概捕获 OperationalError，
    # 还会掩盖表结构变化或查询中的拼写错误，使豁免集合变空，
    # 导致下方的重写流程用噪声覆盖所有真实的预测载体。
    has_cohort_metrics = (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cohort_metrics'"
        ).fetchone()
        is not None
    )
    cohort_leader_hashes: set = set()
    if has_cohort_metrics:
        cohort_leader_hashes = {
            r[0]
            for r in db.execute(
                """
                SELECT DISTINCT b.prediction_hash
                FROM cohort_metrics c
                JOIN backtest_runs b ON b.backtest_hash = c.leader_hash
                WHERE c.cohort_type = 'stagelabel' AND c.stage = 'signal'
                """
            ).fetchall()
        }
    db.close()
    if not hash_rows:
        return

    # 从 setup.yaml 读取标的代码（必要时回退到通用代码）
    setup_path = CS_ROOT / cs_id / "config" / "setup.yaml"
    symbols = ["SYM0", "SYM1", "SYM2", "SYM3", "SYM4"]
    holdout_start = "2024-01-01"
    # 案例标签使用的实体列名。预测产物不沿用这个名称：
    # 所有注册库中的预测产物都以 `symbol` 为键。因此，合成网格仅用该名称
    # 查找要借用的数据类型和值。
    label_entity_col = "symbol"
    # 这些标签的预测除了类别目标，还带有连续的评估目标。
    # 生产代码依据 setup.yaml 中的 `labels.classification_eval_label` 决定哪些标签需要它：
    # utils.modeling.load_modeling_dataset 会为分类标签读取这项设置，
    # 随后所有写入程序都将该列以
    # `eval_actual` 的名称保存（registry/store.py）。这一映射完全吻合：在全部九个
    # 标准注册库中，这里列出的标签所对应的每个产物都有此列，
    # 其他产物都没有。因此，本函数也据此判断哪些
    # 合成产物需要此列。
    # 生成的面板以哪个标签的标的池为键，以及该面板需要多宽，
    # 都取自案例自身的配置。
    primary_label: str | None = None
    panel_width = 10
    eval_target_labels: set = set()
    if setup_path.exists():
        setup = yaml.safe_load(setup_path.read_text())
        eval_target_labels = set((setup.get("labels") or {}).get("classification_eval_label") or {})
        primary_label = (setup.get("labels") or {}).get("primary")
        panel_width = _seeded_panel_width(setup, long_short=_declared_long_short(cs_id))
        universe = setup.get("universe", {})
        assets = universe.get("assets", [])
        if assets:
            symbols = assets[:panel_width]
        if cs_id == "cme_futures":
            label_entity_col = "product"
        eval_cfg = setup.get("evaluation", {})
        if eval_cfg.get("holdout_start"):
            holdout_start = eval_cfg["holdout_start"]

    from datetime import date, timedelta

    def _weekday_grid(start: date, end: date) -> list[date]:
        # 中文说明
        # 从 ``start`` 到 ``end``（含两端）之间选取约 60 个工作日，覆盖整个区间。
        """~60 weekdays spanning ``start`` through ``end``, inclusive."""
        days = []
        d = start
        while d <= end:
            if d.weekday() < 5:
                days.append(d)
            d += timedelta(days=1)
        if not days:
            return days
        step = max(1, len(days) // 60)
        grid = days[::step]
        # 保留实际的结束日期：下游代码会将产物的最后一个决策日期
        # 与窗口的最后一天比较，而子采样可能遗漏该日期。
        if grid[-1] != days[-1]:
            grid.append(days[-1])
        return grid

    # 无法推导某个哈希值的窗口时使用的后备网格。每个分区都有自己的网格：
    # 如果统一使用相对于留出集的日期范围，并将其延伸至边界之后六个月，
    # `validation` 哈希值就会包含留出集内的决策，这正是本函数
    # 要防止的问题。触发回退的情况很常见
    # （标签为 NULL、缺少标签 Parquet 文件、注册库结构较旧），因此在这些情况下
    # 也必须遵守分区边界。
    ho = date.fromisoformat(holdout_start)
    unknown_split_window = (ho - timedelta(days=730), ho + timedelta(days=180))
    fallback_windows = {
        "validation": (ho - timedelta(days=730), ho - timedelta(days=1)),
        "holdout": (ho, ho + timedelta(days=180)),
    }

    def _window_for(split: str | None, label: str | None) -> tuple[date, date]:
        # 中文说明
        # 注册在 ``split`` 下的哈希值允许覆盖的日期范围。
        #
        # 如果生成的产物超出所属分区的窗口，夹具就不只是
        # 约束较弱，而是数据有误：严格隔离验证集与留出集的笔记本
        # 会读取产物的最后一个决策日期，并
        # 拒绝该预测载体。如果无法为案例中的标签推导出窗口，
        # 则回退到该分区自身以留出集为基准的网格。
        """The date range a hash registered under ``split`` is allowed to cover.

        A seeded artifact that reaches past its own split's window is not a
        weaker fixture, it is a wrong one: notebooks that enforce the sealed
        validation/holdout boundary read the artifact's last decision date and
        reject the carrier. Falls back to the split's own holdout-relative grid
        when the case study has no derivable window for the label.
        """
        fallback = fallback_windows.get(split or "", unknown_split_window)
        if canonical_window is None or split not in fallback_windows or not label:
            return fallback
        try:
            window = canonical_window(cs_id, label, split=split)
        except Exception:  # noqa: BLE001 — a missing label parquet must not break seeding
            return fallback
        if not window:
            return fallback
        # 不含工作日的窗口会生成空网格，产物也就为空。
        # 回退到本分区自己的后备网格可以守住边界；以前这里
        # 会回退到全局网格，因而越界。
        return window if _weekday_grid(*window) else fallback

    # 合成面板必须匹配的键。生产代码写入预测时，(entity, timestamp) 的类型与标签中
    # 对应键的类型相同，笔记本据此连接两者。如果面板的键是字符串和日期，
    # 而标签的键是 UInt32 和 Datetime，此处不会报错，
    # 直到下游几个阶段之后执行 polars 连接时才会失败：
    #
    # 左侧的 symbol: str 与右侧的 symbol: u32 不匹配      (us_firm_characteristics)
    # 左侧的 timestamp: date 与右侧的 timestamp: datetime[us] 不匹配  (nasdaq100_microstructure)
    #
    # 因此，只要案例自身有相应标签，就从标签中取得实体值和两个键的数据类型；
    # 否则回退到 setup.yaml 的标的代码列表。只有合成网格需要这样处理：
    # 从已复制产物中借用的面板已经具备生产环境的数据类型。
    #
    # 这里必须选对标签文件。下游笔记本都通过预测产物的面板键与案例的标签和特征连接，因此应选择拟合预测模型时使用的标签。按字母顺序取第一个 Parquet 文件，在八个案例中恰好能选中该标签，在 sp500_options 中却会选错。该案例的 `fwd_ret_10d` 仅用于诊断，覆盖生产环境标的池中的全部 621 个标的，而用于建模的 `ret_to_expiry` 只覆盖 22 个。该案例中的每个预置预测集都以错误标的池中按字母顺序靠前的标的为键——A、AAP、ABBV、ABC、ABMD、ABT、ACN、ADBE——原文称其中有两个标的 AAL 和 AAPL 也出现在案例实际交易所用的标签中。〔译注：上述八个代码中并无 AAL 或 AAPL。仅凭原文无法确定实际重合的标的。〕
    entity_dtype = None
    timestamp_dtype = None
    for label_file in _label_files_primary_first(cs_dir, primary_label):
        try:
            schema = _pl.read_parquet_schema(label_file)
        except Exception:  # noqa: BLE001 - an unreadable label is not ours to fix here
            continue
        if label_entity_col not in schema or "timestamp" not in schema:
            continue
        entity_dtype = schema[label_entity_col]
        timestamp_dtype = schema["timestamp"]
        try:
            entities = (
                _pl.read_parquet(label_file, columns=[label_entity_col])[label_entity_col]
                .unique()
                .sort()
                .head(panel_width)
                .to_list()
            )
        except Exception:  # noqa: BLE001
            entities = []
        if entities:
            symbols = entities
        break

    n_symbols = len(symbols)
    target_rng = np.random.default_rng(42)
    templates: dict[tuple[tuple[date, date], int], tuple[object, int]] = {}

    def _template_for(window: tuple[date, date], n_folds: int = 2):
        # 中文说明
        # 每个（窗口，折数）组合共用一个数据框，预测得分按哈希值分别添加。
        """One reusable frame per (window, fold count); scores are added per hash."""
        cached = templates.get((window, n_folds))
        if cached is not None:
            return cached
        dates = _weekday_grid(*window)
        n_dates = len(dates)
        n = n_symbols * n_dates
        rows_symbol = [s for _ in dates for s in symbols]
        rows_date = [d for d in dates for _ in range(n_symbols)]
        # 生产环境的标准列名为 prediction / actual / fold（不是 y_score / y_true / fold_id）。
        # 笔记本按名称读取这些列。此处使用非标准名称，会在没有提示的情况下
        # 导致从注册库解析哈希值的下游笔记本失效。
        #
        # 折的划分必须与前向滚动交叉验证一致：在每一折窗口内的各日期，
        # 都应包含所有标的。按行索引分配折（例如使用
        # i % 2）会在没有提示的情况下把标的分散到不同折中，导致逐标的
        # 保形校准失效（每个标的最终只出现在一折中）。应改为按日期划分，
        # 让同一日期的所有标的都属于同一折。
        # 将日期划成连续的区块，每折一块，使网格与前向滚动交叉验证一致，
        # 且每个声明的折编号都会出现。每块的日期数向下取整，剩余日期归入最后一块。
        # 如果向上取整，只要网格中的日期数略多于折数，编号最大的几折就会为空；
        # 缺少折编号和折数错误一样，都会导致
        # 同一项检查失败。
        block = max(1, n_dates // max(1, n_folds))
        rows_fold = [
            min(_di // block, n_folds - 1) for _di in range(n_dates) for _ in range(n_symbols)
        ]
        frame = _pl.DataFrame(
            {
                "symbol": _pl.Series(rows_symbol, dtype=entity_dtype)
                if entity_dtype is not None
                else _pl.Series(rows_symbol),
                "timestamp": _pl.Series(rows_date).cast(timestamp_dtype or _pl.Date),
                "fold": rows_fold,
                "actual": target_rng.normal(0, 0.01, n).tolist(),
            }
        )
        # `actual` 由本函数自行抽样生成，已知它是连续的收益率，
        # 因此基于此面板的分类预测集可以直接用它评估。
        # 每个窗口都保留它，包括非分类窗口：这样只需增加
        # 一列，面板仍是单个对象，哪些标签需要这一列可以
        # 到写入时再决定。
        frame = frame.with_columns(_pl.col("actual").alias("eval_actual"))
        templates[(window, n_folds)] = (frame, n)
        return templates[(window, n_folds)]

    missing_leaders = sorted(
        p_hash
        for p_hash in cohort_leader_hashes
        if not (cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet").is_file()
    )

    def _survives(p_hash: str) -> bool:
        # 中文说明
        # 如果下方循环会原样保留此产物，则为 True。
        #
        # 夹具中已有的产物正是其注册记录描述的产物，
        # 替换它会使夹具自相矛盾：注册记录仍会报告一个磁盘上已不存在的
        # 预测集的覆盖情况和 IC。遵循 `rules/notebook-standards.md` C9 的笔记本
        # 必须验证读取的产物就是注册库所描述的产物，
        # 因此无法在 CI 中通过检查。
        # `16_strategy_simulation/08_signal_method_comparison`
        # 就遇到了这个问题，不得不放宽检查。
        #
        # crypto_perps_funding 过去是例外，原因是一次批量发布提交（70924077）引入了
        # `rewrite_existing = cs_id == "crypto_perps_funding"` 这一行。
        # 当时没有单独说明理由，此后也没有在任何地方
        # 留下说明。检查随附的整个夹具后发现，只有这行代码会
        # 重写夹具自带的产物，共五个，全部属于加密资产案例。它会重新抽取
        # 这些产物的预测得分，而相应的注册记录仍描述旧得分。
        # 其他八个案例本来就会保留已有产物，因此删除这个例外只是让
        # 加密资产案例与其他案例保持一致，并未引入新规则。
        """True when the loop below leaves this artifact exactly as it is.

        An artifact the fixture already carries is the one its registry row
        describes, so replacing it makes the fixture contradict itself: the row
        keeps reporting the coverage and the IC of a prediction set that is no
        longer on disk, and a notebook obeying `rules/notebook-standards.md` C9 -
        validate that the artifact you read is the one the registry describes -
        then cannot pass under CI. `16_strategy_simulation/08_signal_method_comparison`
        hit exactly that and had to weaken its check.

        crypto_perps_funding used to be exempt from this, via a
        `rewrite_existing = cs_id == "crypto_perps_funding"` line that arrived in a
        bulk release commit (70924077) with no isolated rationale and none recorded
        anywhere since. Measured across the shipped fixture: it was the only thing
        rewriting an artifact the fixture ships - five of them, all crypto - and it
        redrew their scores while their registry rows went on describing the old
        ones. The other eight case studies already behaved this way, so dropping it
        makes crypto agree with them rather than introducing a new rule.
        """
        pred_file = cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
        return pred_file.is_file()

    # 同一 (split, label) 组合的两个预测集必须能按
    # (timestamp, entity) 连接，否则将两者配对的笔记本就没有数据可供衡量。
    # 14_latent_factors/09_case_study_insights 根据共同的目标值给一个潜在因子配置和一个监督学习
    # 配置排名，却得到“对齐后的目标值不一致：
    # 最大差值为 None”。这是对空连接结果求 max() 的结果：潜在因子预测集使用
    # 基于 SYM0..SYM4 合成的工作日网格，而监督学习预测集是从生产环境
    # 复制的产物。占位标的代码无法与真实代码匹配任何键，
    # 因此，夹具中已有产物时，预填充的预测集会采用该产物的
    # 键、折和已实现的目标值，只合成预测得分。优先选用会原样
    # 保留的产物，否则选用会按自身键重写的产物。
    # 只有完全没有产物的组才继续使用合成网格。
    reference_panels = _reference_panels(cs_dir, hash_rows, _survives, _pl)
    label_panels: dict = {}
    fabricated_leaders: list = []

    def _label_panel(split, label, n_folds):
        # 中文说明
        # 以夹具自身的标签产物作为面板，每个键只计算一次。
        #
        # 与 `_template_for` 一样，键也包含折数：同一标签的两次运行
        # 可能声明不同的折数，每个产物都必须包含各自声明的折数。
        """The fixture's own label artifact as a panel, computed once per key.

        Keyed on the fold count as well, the way `_template_for` is: two runs of one
        label can declare different fold counts and each artifact has to carry its own.
        """
        key = (split, label, n_folds)
        if key not in label_panels:
            label_panels[key] = _label_artifact_panel(
                cs_dir, label, _window_for(split, label), n_folds, _pl
            )
        return label_panels[key]

    for p_hash, split, label in hash_rows:
        pred_dir = cs_dir / "run_log" / "predictions" / p_hash
        pred_file = pred_dir / "predictions.parquet"
        if _survives(p_hash):
            continue
        reference = reference_panels.get((split, label))
        borrowed = False
        if reference is None:
            # 没有自身产物的标签可以借用同一分区内另一个标签的决策网格，
            # 但仅限于该案例已有面板的决策时间
            # 等间隔且间隔短于一天的情况。恰恰在这种情况下，
            # 合成的工作日网格完全无法表示实际的
            # 决策时点。crypto_perps_funding 的所有标签都是每 8 小时决策一次，
            # 而 `fwd_dir_8h` 只是按方向对 `fwd_ret_8h` 所表示的同一收益率
            # 进行分类，因此两者的键相同。
            #
            # 仅借用键和折。下文会重新抽取 `actual`，
            # 因为借出网格的标签与当前标签的实际目标值不同：
            # 方向标签的目标是类别，而非收益率。
            reference = _intraday_split_skeleton(reference_panels, split, _pl)
            borrowed = reference is not None
        if reference is None:
            # 本组没有产物，也没有可借用的面板，此时使用
            # 夹具自身的标签产物构建面板，而不凭空合成。`borrowed` 保持为
            # False：这里的目标正是该标签的实际值，因此下文不能
            # 重新抽样。
            reference = _label_panel(split, label, declared_folds.get(p_hash, 2))
        if reference is not None:
            template, n = reference, reference.height
        else:
            template, n = _template_for(_window_for(split, label), declared_folds.get(p_hash, 2))
        pred_dir.mkdir(parents=True, exist_ok=True)
        score_seed = int(hashlib.sha256(p_hash.encode()).hexdigest()[:16], 16)
        scores = np.random.default_rng(score_seed).normal(0, 0.01, n).tolist()
        frame = template.with_columns(_pl.Series("prediction", scores))
        if borrowed:
            actual_seed = int(
                hashlib.sha256(f"actual/{split}/{label}".encode()).hexdigest()[:16], 16
            )
            frame = frame.with_columns(
                _pl.Series("actual", np.random.default_rng(actual_seed).normal(0, 0.01, n).tolist())
            )
        if label in eval_target_labels and "eval_actual" not in frame.columns:
            # 此面板是复制来的产物，不含该列。它的
            # `actual` 不能代替这一列：在分类预测集中，`actual` 是类别
            # 标签，与它的秩相关性衡量的是类别的区分程度，
            # 而非预测排序与收益率排序的一致性。
            # 07_case_study_insights 不接受这种替代。应为每个 (split, label) 组合
            # 抽取一个连续目标，
            # 使同组各预测集的已实现收益率一致。
            group_seed = int(hashlib.sha256(f"{split}/{label}".encode()).hexdigest()[:16], 16)
            frame = frame.with_columns(
                _pl.Series(
                    "eval_actual",
                    np.random.default_rng(group_seed).normal(0, 0.01, frame.height),
                )
            )
        if label not in eval_target_labels and "eval_actual" in frame.columns:
            # 生产环境中的回归预测集从不包含此列，但生成该预测集时使用的面板
            # 可能来自含有此列的分类产物。
            frame = frame.drop("eval_actual")
        frame.write_parquet(str(pred_file))
        if p_hash in missing_leaders and reference is None:
            fabricated_leaders.append(p_hash)

    if fabricated_leaders:
        # 上面的豁免只能保留已有的产物，因此缺少产物的组内领先者
        # 会进入这个循环。如果能使用真实面板——同组的另一个产物、
        # 借来的日内网格骨架，或夹具自身的标签产物——
        # 它就具备了回放笔记本锁定该预测所需的键和已实现目标值，
        # 无需报告。剩下需要报告的就是这种情况：
        # 领先者的预测基于合成的实体网格生成，目标值也来自随机抽样，
        # 因此到了下游几个阶段之后，它与真实价格的相关系数无法通过 >0.99 的检查，
        # 而报错的位置离本函数已经很远。
        #
        # 这里只报告问题，不抛出异常：如果夹具确实缺少该组的标签产物，
        # 就无法在此处修复。抛出异常会让每次重新生成数据的操作
        # 都因一个并非由本函数造成的缺失而中止。
        #
        # 切勿通过复制生产环境的产物来填补这个缺口。只要重新生成任何上游数据，
        # 复制来的夹具就会过时，而每个案例都在进行端到端的重新训练。
        # 要通过这项检查，面板的实体和时间戳必须来自夹具自身，
        # 目标值也必须来自夹具的标签。
        # `_label_artifact_panel` 构建的正是这样的面板。
        warnings.warn(
            f"{cs_id}: cohort-leader prediction(s) "
            f"{', '.join(sorted(fabricated_leaders))} have no artifact on disk and no "
            "panel to seed onto - not from their own group, not borrowed, and not from "
            "the fixture's own label artifact - so each gets synthetic scores on a "
            "fabricated entity grid that a replay notebook's historical-target check "
            "will reject. Add the label artifact this case study is missing; never copy "
            "the production prediction.",
            RuntimeWarning,
            stacklevel=2,
        )


def _seed_causal_json(results_dir: Path, cs_id: str, label: str) -> None:
    # 中文说明
    # 为第 15 章的因果分析预填充 results/causal_dml.json。
    """Seed results/causal_dml.json for Ch15 insights."""
    path = results_dir / "causal_dml.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "case_study_id": cs_id,
                "label": label,
                "treatment": "momentum_21d",
                "summary": {
                    "ate": 0.003,
                    "ate_se": 0.001,
                    "refutation_placebo": {"new_effect": 0.0001, "p_value": 0.85},
                    "refutation_subset": {"new_effect": 0.0028, "p_value": 0.02},
                },
            },
            indent=2,
        )
    )


def _seed_feature_json(results_dir: Path, cs_id: str) -> None:
    # 中文说明
    # 为第 08 章的特征汇总预填充 results/ch08_features.json。
    """Seed results/ch08_features.json for Ch08 feature summary."""
    path = results_dir / "ch08_features.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "case_study_id": cs_id,
                "evaluation": {
                    "n_features": 15,
                    "n_features_tested": 15,
                    "n_significant_fdr05": 8,
                    "inflation_factor": 1.5,
                    "max_pairwise_corr": 0.72,
                    "corr_pairs_above_07": 3,
                    "top_features": ["past_ret_21d", "vol_21d", "rsi_14"],
                    "metrics": {"ic_mean": 0.02, "ic_std": 0.01},
                },
            },
            indent=2,
        )
    )


def _seed_temporal_json(results_dir: Path, cs_id: str) -> None:
    # 中文说明
    # 为第 09 章的时间序列分析汇总预填充 results/ch09_temporal.json。
    """Seed results/ch09_temporal.json for Ch09 temporal summary."""
    path = results_dir / "ch09_temporal.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "case_study_id": cs_id,
                "incremental_evaluation": {
                    "temporal_models": ["arima", "garch", "kalman"],
                    "ic_contribution": {"arima": 0.005, "garch": 0.003, "kalman": 0.002},
                },
            },
            indent=2,
        )
    )


def _drop_legacy_conformal_widths(cs_dir: Path) -> None:
    # 中文说明
    # 删除在引入 `calibration_version` 列之前预填充的保形区间宽度文件。
    #
    # `case_studies/utils/conformal.py` 会拒绝缺少该列的宽度文件：无法确定文件记录的
    # 校准版本，也就无法将基于该文件做出的仓位大小决策
    # 追溯到具体版本。文件缺失时，该模块还会重新生成它，因此
    # 删除旧文件恰好符合拒绝提示中“保留并重新生成”的要求。
    #
    # 测试夹具中自带了一些这样的文件：ml4t/third-edition-test-data 包含 2026-08-25 写入、
    # 尚无该列的宽度文件。第一个使用 `conformal_weighted` 确定仓位大小的笔记本
    # 会因为这些文件而失败，原因并不在笔记本自身的操作。在此处删除它们，
    # 两个仓库就不必为了代码能够重建的一列而同步更新。
    """Remove seeded conformal widths that predate the `calibration_version` column.

    `case_studies/utils/conformal.py` refuses a widths artifact without that column - the
    calibration it records cannot be identified, so a sizing decision made from it cannot be
    attributed to a version. It also regenerates the artifact when the file is absent, so
    deleting a legacy one is exactly the "preserve and regenerate" the refusal asks for.

    The fixture data ships some of these: ml4t/third-edition-test-data holds pre-column
    widths written 2026-08-25, and the first notebook to size with `conformal_weighted`
    fails on them rather than on anything it did. Dropping them here keeps that repo and
    this one from having to move together for a column that the code can rebuild.
    """
    import polars as _pl

    widths = cs_dir / "run_log" / "predictions"
    if not widths.is_dir():
        return
    for path in widths.glob("*/conformal_widths.parquet"):
        try:
            columns = _pl.read_parquet(path).columns
        except Exception:  # 下游将无法读取的文件视为“没有既有的区间宽度数据”
            continue
        if "calibration_version" not in columns:
            path.unlink()


def _seed_demo_predictions(cs_dir: Path, cs_id: str, primary_label: str) -> None:
    # 中文说明
    # 为实时模拟笔记本（第 25 章）预填充演示用的预测 Parquet 文件。
    #
    # 第 25 章的笔记本首先检查 CASE_DIR / "models" / "predictions_reg_{horizon}d.parquet"
    # 这个路径。CASE_DIR = get_case_study_dir()，测试时该函数会将路径重定向到 ML4T_OUTPUT_DIR。
    # 我们在该位置预填充单个扁平的预测文件，使第一次检查即可通过。
    """Seed demo prediction parquets for live-simulation notebooks (Ch25).

    Ch25 notebooks check CASE_DIR / "models" / "predictions_reg_{horizon}d.parquet"
    first. CASE_DIR = get_case_study_dir() which redirects to ML4T_OUTPUT_DIR in tests.
    We seed a single flat predictions file there so the first check succeeds.
    """
    try:
        import numpy as np
        import polars as _pl
    except ImportError:
        return

    CS_CONFIGS = {
        "cme_futures": {
            "asset_col": "product",
            "assets": ["CL", "NG", "GC", "ES", "ZN", "6E"],
            "horizons": [5, 21],
        },
        "fx_pairs": {
            "asset_col": "symbol",
            "assets": ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"],
            "horizons": [1, 5],
        },
        "us_equities_panel": {
            "asset_col": "symbol",
            "assets": ["AAPL", "MSFT", "GOOGL", "AMZN"],
            "horizons": [5, 21],
        },
        "etfs": {
            "asset_col": "symbol",
            "assets": ["SPY", "QQQ", "IWM", "EFA", "TLT"],
            "horizons": [21],
        },
    }
    config = CS_CONFIGS.get(cs_id)
    if not config:
        return

    rng = np.random.default_rng(42)
    models_dir = cs_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for horizon in config["horizons"]:
        pred_file = models_dir / f"predictions_reg_{horizon}d.parquet"
        if pred_file.exists():
            continue
        n_days = 60
        rows = []
        for i in range(n_days):
            for asset in config["assets"]:
                rows.append(
                    {
                        "timestamp": f"2024-{(i // 22) + 1:02d}-{(i % 22) + 1:02d}",
                        config["asset_col"]: asset,
                        "prediction": float(rng.normal(0, 0.01)),
                    }
                )
        df = _pl.DataFrame(rows).with_columns(_pl.col("timestamp").str.to_date().alias("timestamp"))
        df.write_parquet(str(pred_file))


def _write_if_missing(path: Path, data: dict) -> None:
    # 中文说明
    # 仅在 JSON 文件尚不存在时写入。
    """Write JSON file only if it doesn't already exist."""
    if path.exists():
        return
    path.write_text(json.dumps(data, indent=2))


def seed_results(output_dir: Path, case_study_ids: list[str]) -> None:
    # 中文说明
    # 将最小化的测试夹具结果写入测试输出目录。
    #
    # 创建以下文件：
    # 1. results/*.json — 供下游比较使用的旧格式文件
    # 2. run_log/registry.db — 供 case_study_insights 和 model_analysis 使用的 SQLite 注册库
    # 3. results/causal_dml.json — 第 15 章的因果分析结果
    # 4. results/ch08_features.json, ch09_temporal.json — 第 08/09 章的汇总结果
    #
    # 仅写入尚不存在的文件（上游笔记本可能已在
    # 同一次测试会话中生成了真实结果）。
    """Write minimal fixture results into test output directories.

    Creates:
    1. results/*.json — legacy format for downstream comparisons
    2. run_log/registry.db — SQLite registry for case_study_insights + model_analysis
    3. results/causal_dml.json — Ch15 causal insights
    4. results/ch08_features.json, ch09_temporal.json — Ch08/09 summaries

    Only writes files that don't already exist (upstream notebooks may have
    produced real results during the same test session).
    """
    for cs_id in case_study_ids:
        setup_path = CS_ROOT / cs_id / "config" / "setup.yaml"
        if not setup_path.exists():
            continue

        setup = yaml.safe_load(setup_path.read_text())
        primary_label = setup.get("labels", {}).get("primary")
        if not primary_label:
            continue

        # 获取此案例的所有标签配置
        labels = [primary_label]
        variants = setup.get("labels", {}).get("variants", [])
        if isinstance(variants, list):
            labels.extend(v if isinstance(v, str) else v.get("name", "") for v in variants)

        cs_dir = output_dir / cs_id
        results_dir = cs_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        for label in labels:
            if not label:
                continue

            # 线性模型测试夹具
            linear_path = results_dir / f"linear_{label}.json"
            if not linear_path.exists():
                linear_path.write_text(json.dumps(_linear_fixture(label), indent=2))

            # GBM 测试夹具
            gbm_path = results_dir / f"gbm_{label}.json"
            if not gbm_path.exists():
                gbm_path.write_text(json.dumps(_gbm_fixture(label), indent=2))

            # TabDL 测试夹具
            tabdl_path = results_dir / f"tabular_dl_{label}.json"
            if not tabdl_path.exists():
                tabdl_path.write_text(json.dumps(_tabular_dl_fixture(label), indent=2))

        # 注册数据库——案例解读与模型分析笔记本的主要数据源
        _seed_registry_db(cs_dir, cs_id, primary_label)

        # 为注册库中的所有哈希值回填预测 Parquet 文件
        # （必须在 _seed_registry_db 之后执行，即使注册库已预填充也要执行）
        _backfill_all_prediction_parquets(cs_dir, cs_id)
        _drop_stale_conformal_widths(cs_dir)
        _normalize_prediction_timestamp_zone(cs_dir)
        _record_prediction_artifact_digests(cs_dir)
        _drop_legacy_conformal_widths(cs_dir)

        # 为注册库中的所有回测哈希值回填 daily_returns.parquet，
        # 以便下游笔记本（如 17/01_portfolio_metrics）解析出
        # 回测哈希值后，有相应的日收益率文件可供加载。
        # 必须在外层循环中执行，因为当数据库结构已是最新版本时，_seed_registry_db
        # 会提前返回，跳过数据库提交后的所有操作。
        _backfill_all_backtest_artifacts(cs_dir)

        # 第 15 章的因果分析
        _seed_causal_json(results_dir, cs_id, primary_label)

        # 第 08/09 章的特征与时间序列分析汇总
        _seed_feature_json(results_dir, cs_id)
        _seed_temporal_json(results_dir, cs_id)

        # 第 25 章实时模拟的演示预测
        _seed_demo_predictions(cs_dir, cs_id, primary_label)
