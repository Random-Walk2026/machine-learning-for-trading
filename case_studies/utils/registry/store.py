# 中文说明
# 实验登记库的存储、数据库模式及文件系统辅助函数。
"""Storage, schema, and filesystem helpers for the experiment registry."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ..runtime import worktree_marker
from .specs import (
    IDENTITY_VERSION,
    _validate_spec,
    training_hash_from_spec,
)

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)
UTC = UTC

# ---------------------------------------------------------------------------
# 数据库模式。
# ---------------------------------------------------------------------------
#
# 说明文字请写在下方 SQL 之外。SQLite 在 `sqlite_master` 中原样存储建表语句，并会在执行 `ALTER TABLE ... DROP COLUMN` 时重新解析。若语句尾部含有 `--` 注释，重解析会报 "incomplete input"（输入不完整）。一条原本写给下一位读者的注释，也可能导致多年后一次迁移失败。因此，请在这里或在添加相应列的迁移代码上方解释列含义。
#
# 当已声明配套方向标签却未能成功评分时，`prediction_metrics.direction_label_error` 会解释 `direction_label` 为何是 NULL；否则这个 NULL 看起来与“该标签未声明配套方向标签”完全相同。这里显式声明该列，而不让 `_upsert_wide_metrics` 自动添加，因为后者根据首次见到的值推断新列类型。在正常登记库中，成功运行首次写入的是 None，会被推断为 REAL，使此后每条错误消息都被写入数值列。

REGISTRY_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS training_runs (
    training_hash     TEXT PRIMARY KEY,
    family            TEXT NOT NULL,
    label             TEXT NOT NULL,
    config_name       TEXT,
    spec_json         TEXT,
    created_at        TEXT NOT NULL,
    git_commit        TEXT,
    entry_point       TEXT,
    started_at        TEXT,
    elapsed_s         REAL,
    runtime_json      TEXT,
    identity_version  INTEGER,
    execution_tier    TEXT
);

CREATE INDEX IF NOT EXISTS idx_training_family_label ON training_runs(family, label);
CREATE INDEX IF NOT EXISTS idx_training_config_name ON training_runs(config_name);

CREATE TABLE IF NOT EXISTS training_identity_migrations (
    target_training_hash TEXT PRIMARY KEY REFERENCES training_runs(training_hash),
    source_training_hash TEXT NOT NULL,
    target_spec_json     TEXT NOT NULL,
    prediction_map_json TEXT NOT NULL,
    proof_json          TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_migration_source
    ON training_identity_migrations(source_training_hash);

CREATE TABLE IF NOT EXISTS prediction_sets (
    prediction_hash     TEXT PRIMARY KEY,
    training_hash       TEXT NOT NULL REFERENCES training_runs(training_hash),
    checkpoint_value    INTEGER,
    checkpoint_kind     TEXT,
    split               TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pred_training ON prediction_sets(training_hash);
CREATE INDEX IF NOT EXISTS idx_pred_split ON prediction_sets(split);

CREATE TABLE IF NOT EXISTS prediction_coverage (
    prediction_hash     TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
    expected_key_digest TEXT NOT NULL,
    actual_key_digest   TEXT NOT NULL,
    n_expected          INTEGER NOT NULL,
    n_actual            INTEGER NOT NULL,
    n_duplicates        INTEGER NOT NULL,
    n_missing           INTEGER NOT NULL,
    n_extra             INTEGER NOT NULL,
    n_null              INTEGER NOT NULL,
    n_non_finite        INTEGER NOT NULL,
    n_folds_expected    INTEGER NOT NULL,
    n_folds_actual      INTEGER NOT NULL,
    schema_json          TEXT NOT NULL,
    artifact_digest      TEXT NOT NULL,
    status              TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_metrics (
    prediction_hash  TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
    computed_at      TEXT NOT NULL,
    ic_mean REAL, ic_std REAL, ic_t REAL, n_folds REAL,
    pct_positive REAL, task_type TEXT,
    accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
    log_loss REAL, brier_score REAL,
    direction_label_error TEXT
);

CREATE TABLE IF NOT EXISTS fold_metrics (
    prediction_hash  TEXT NOT NULL REFERENCES prediction_sets(prediction_hash),
    fold_id          INTEGER NOT NULL,
    computed_at      TEXT NOT NULL,
    ic REAL, ic_std REAL, n_entities REAL,
    rmse REAL, mae REAL,
    accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
    log_loss REAL, brier_score REAL,
    "auc_class_-1" REAL, auc_class_0 REAL, auc_class_1 REAL,
    PRIMARY KEY (prediction_hash, fold_id)
);

CREATE INDEX IF NOT EXISTS idx_fold_metrics_pred ON fold_metrics(prediction_hash);

CREATE TABLE IF NOT EXISTS backtest_runs (
    backtest_hash    TEXT PRIMARY KEY,
    prediction_hash  TEXT NOT NULL REFERENCES prediction_sets(prediction_hash),
    spec_json        TEXT,
    stage            TEXT,
    created_at       TEXT NOT NULL,
    git_commit       TEXT,
    started_at       TEXT,
    elapsed_s        REAL,
    artifact_digests_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_backtest_pred ON backtest_runs(prediction_hash);
CREATE INDEX IF NOT EXISTS idx_backtest_stage ON backtest_runs(stage);

CREATE TABLE IF NOT EXISTS backtest_metrics (
    backtest_hash    TEXT PRIMARY KEY REFERENCES backtest_runs(backtest_hash),
    computed_at      TEXT NOT NULL,
    sharpe REAL, sortino REAL, total_return REAL, max_drawdown REAL,
    cagr REAL, volatility REAL, calmar REAL, omega REAL, stability REAL,
    tail_ratio REAL, win_rate REAL, kurtosis REAL, skewness REAL,
    var_95 REAL, cvar_95 REAL, n_periods REAL,
    num_trades REAL, total_commission REAL, total_slippage REAL, avg_turnover REAL
);

CREATE TABLE IF NOT EXISTS backtest_fold_metrics (
    backtest_hash    TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
    fold_id          INTEGER NOT NULL,
    computed_at      TEXT NOT NULL,
    sharpe REAL, sortino REAL, total_return REAL, max_drawdown REAL,
    cagr REAL, volatility REAL, calmar REAL, omega REAL, stability REAL,
    tail_ratio REAL, win_rate REAL, kurtosis REAL, skewness REAL,
    var_95 REAL, cvar_95 REAL, n_days REAL,
    PRIMARY KEY (backtest_hash, fold_id)
);

CREATE INDEX IF NOT EXISTS idx_bt_fold_metrics ON backtest_fold_metrics(backtest_hash);

CREATE TABLE IF NOT EXISTS causal_runs (
    causal_hash      TEXT PRIMARY KEY,
    label            TEXT NOT NULL,
    treatment        TEXT,
    confounders_json TEXT,
    embargo          INTEGER,
    n_folds          INTEGER,
    n_obs            INTEGER,
    dml_effect       REAL,
    dml_se_hac       REAL,
    -- Which estimator produced dml_se_hac: "driscoll_kraay", "newey_west", or
    -- "failed". Without it the row cannot say what its own standard error is, and
    -- the two robust estimators differ by whether the caller supplied decision-time
    -- groups. manual_dml_timeseries used to seed se_hac with the HC0 value and report
    -- a successful Driscoll-Kraay whatever happened, so a fallback was indistinguishable
    -- from a robust result in the row, in the p-value, and in the prose.
    covariance_type  TEXT,
    p_value_hac      REAL,
    naive_effect     REAL,
    confounding_bias_pct REAL,
    refutation_p     REAL,
    refutation_n_successful INTEGER,
    refutation_placebo_json TEXT,
    -- The placebo t-statistics behind refutation_p, which is the statistic the
    -- test is computed on since the correction. The thetas
    -- above stay because they are still what a reader wants to see on the effect scale,
    -- but a figure drawn from them no longer shows the distribution the p-value came
    -- from: permuting the treatment inflates var(T_res) and shrinks every placebo theta
    -- toward zero, which is the defect. Two columns because these are two quantities.
    refutation_placebo_t_json TEXT,
    -- The share of treatment rows block permutation could not move, because they sit in
    -- segments too short to hold two blocks. The runner warns that it must be read
    -- alongside the p-value - the bias runs toward p = 1 - and the warning fires only on
    -- a fresh fit, so without the column a reader who regenerates the result from the
    -- registry gets the p-value and no way to see whether to trust it.
    refutation_frozen_fraction REAL,
    spec_json        TEXT,
    notebook         TEXT,
    started_at       TEXT,
    elapsed_s        REAL,
    git_commit       TEXT,
    -- The causal identity this run retires, mirroring official_populations. A causal
    -- refit produces a second canonical identity for the same label, and without a
    -- declared chain CausalResult.one sees two and refuses forever - there is no
    -- recency rule to fall back on, and there should not be one in a registry that is
    -- otherwise entirely spec-addressed. Declared by a person through the notebook's
    -- SUPERSEDES_CAUSAL parameter, never inferred from created_at.
    supersedes_hash  TEXT REFERENCES causal_runs(causal_hash),
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_causal_label ON causal_runs(label);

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

CREATE INDEX IF NOT EXISTS idx_paired_challenger ON backtest_paired_metrics(challenger_hash);
CREATE INDEX IF NOT EXISTS idx_paired_kind ON backtest_paired_metrics(benchmark_kind);

CREATE TABLE IF NOT EXISTS cohort_metrics (
    cohort_type   TEXT NOT NULL,
    stage         TEXT,
    label         TEXT NOT NULL,
    family        TEXT,
    leader_hash   TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
    -- The trials the correction was computed over, which is the K a notebook prints
    -- beside a deflated Sharpe and so has to be the K that deflated it.
    k_variants                  INTEGER NOT NULL,
    -- The configurations the cohort holds. Larger than k_variants exactly when a
    -- regularisation grid ran past the point where the penalty stops binding and
    -- several configurations produced one series; see uncertainty._distinct_trials.
    k_variants_submitted        INTEGER,
    -- sha256 over the cohort's sorted member backtest hashes. A count cannot say
    -- which variants a stored correction was computed over: swap one retired member
    -- for one live member and k_variants is unchanged, so a reader comparing counts
    -- accepts a correction from a different cohort than the one it asked for.
    member_digest               TEXT,
    -- The members that digest covers, as a sorted JSON array. The digest is one-way, so
    -- with it alone verifying a row means rebuilding the member list from the registry
    -- and re-hashing it - and that rebuild replays every selection rule in force when
    -- the row was written. When one has moved since, a real membership disagreement is
    -- indistinguishable from a rule change. Stored, the comparison is against a fact and
    -- names the members that differ; see uncertainty.cohort_membership_diff.
    members_json                TEXT,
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

-- What a sweep found when it measured a member's cross-sectional coverage. The sweep and the
-- carrier resolver used to answer "which predictions are admissible" separately: the sweep
-- through `prediction_members_in_force`, which charges every member against the feature panel
-- it was offered, and the resolver through `full_coverage_prediction_sql`, whose `ic_n_days`
-- bar counts decision days and cannot see a family that scored every day for half the
-- universe. The resolver was the looser of the two, so a prediction the sweep refused to
-- backtest could still carry the case study.
--
-- Recording the measurement makes them one object rather than two implementations that agree
-- by inspection. Only members a sweep actually measured appear here; a member nothing has
-- measured is absent, which is not the same as admitted and is what the readers treat it as.
--
-- The counts are stored beside the verdict because nothing else in the registry holds the
-- declared denominator. `prediction_coverage.n_expected` is built by the model family's own
-- adapter from its own prepared fold inputs, so it says the model produced what it set out to
-- produce and cannot say how much of the declared universe that was. Measured on
-- sp500_equity_option_analytics: all 140 predictions this table rules `admitted = 0` carry a
-- `prediction_coverage` row reading `status = 'complete'` and `n_missing = 0`, whose
-- `n_expected` values (125,119 / 126,458 / 126,478) are exactly the narrowed numerators here
-- against `n_declared` of 246,641 / 248,460 / 249,373. Both are true of the same predictions,
-- and only one of them answers "did this cover the cross-section its peers ranked".
-- The five counts, in the order they narrow: `n_declared` is the (entity, session) pairs the
-- label declares for the split; `n_delivered` is how many of those this prediction set
-- carries; `n_offered` is how many of `n_declared` the input feature panel reached, so a
-- family is charged for what it lost rather than for what it was never given, and is NULL
-- when no panel was supplied; `n_delivered_offered` is how many of `n_offered` the set
-- carries, and that over `n_offered` is the ratio the admissibility threshold applies to.
-- `n_entities_declared` is the width of the declared cross-section. All five are NULL on a
-- member no sweep has measured, because zero of zero is a measurement and absence is not.
CREATE TABLE IF NOT EXISTS prediction_admissibility (
    prediction_hash      TEXT PRIMARY KEY,
    admitted             INTEGER NOT NULL,
    reason               TEXT,
    recorded_at          TEXT NOT NULL,
    git_commit           TEXT,
    n_declared           INTEGER,
    n_delivered          INTEGER,
    n_offered            INTEGER,
    n_delivered_offered  INTEGER,
    n_entities_declared  INTEGER
);

CREATE INDEX IF NOT EXISTS idx_prediction_admissibility_admitted
    ON prediction_admissibility(admitted);

CREATE TABLE IF NOT EXISTS candidate_sets (
    set_hash                 TEXT PRIMARY KEY,
    name                     TEXT NOT NULL,
    member_kind              TEXT NOT NULL,
    comparison_contract_json TEXT NOT NULL,
    created_at               TEXT NOT NULL,
    git_commit               TEXT,
    supersedes_hash          TEXT
);

CREATE TABLE IF NOT EXISTS candidate_set_members (
    set_hash    TEXT NOT NULL REFERENCES candidate_sets(set_hash),
    member_hash TEXT NOT NULL,
    ordinal     INTEGER NOT NULL,
    PRIMARY KEY (set_hash, ordinal),
    UNIQUE (set_hash, member_hash)
);

-- A candidate set is identified by its members and its comparison contract, so two names for
-- the same comparison resolve to one `candidate_sets` row. The binding therefore cannot live
-- on that row: a union that adds nothing to one of its inputs has the input's identity and its
-- own name, and both names have to resolve. Lineage is per name, because superseding is a
-- statement about which generation of a named comparison is in force.
CREATE TABLE IF NOT EXISTS candidate_set_names (
    name            TEXT NOT NULL,
    set_hash        TEXT NOT NULL REFERENCES candidate_sets(set_hash),
    supersedes_hash TEXT,
    created_at      TEXT NOT NULL,
    git_commit      TEXT,
    PRIMARY KEY (name, set_hash)
);

CREATE INDEX IF NOT EXISTS idx_candidate_set_names_hash ON candidate_set_names(set_hash);


CREATE TABLE IF NOT EXISTS execution_attempts (
    attempt_id          TEXT PRIMARY KEY,
    scientific_identity TEXT NOT NULL,
    status              TEXT NOT NULL,
    diagnostics_json    TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    completed_at        TEXT
);

CREATE INDEX IF NOT EXISTS idx_execution_attempt_identity
    ON execution_attempts(scientific_identity, started_at);

CREATE TABLE IF NOT EXISTS candidate_fold_completions (
    training_hash           TEXT NOT NULL REFERENCES training_runs(training_hash),
    candidate_identity      TEXT NOT NULL,
    fold_id                 INTEGER NOT NULL,
    fitted_state_path       TEXT NOT NULL,
    fitted_state_digest     TEXT NOT NULL,
    prediction_shard_path   TEXT NOT NULL,
    prediction_shard_digest TEXT NOT NULL,
    resolved_settings_json  TEXT NOT NULL,
    completed_at            TEXT NOT NULL,
    PRIMARY KEY (training_hash, candidate_identity, fold_id)
);

CREATE TABLE IF NOT EXISTS official_populations (
    population_hash  TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    member_kind      TEXT NOT NULL,
    snapshot_json    TEXT NOT NULL,
    supersedes_hash  TEXT REFERENCES official_populations(population_hash),
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_population_name
    ON official_populations(name, created_at);

CREATE TABLE IF NOT EXISTS official_population_members (
    population_hash TEXT NOT NULL REFERENCES official_populations(population_hash),
    member_hash     TEXT NOT NULL,
    ordinal         INTEGER NOT NULL,
    PRIMARY KEY (population_hash, ordinal),
    UNIQUE (population_hash, member_hash)
);

CREATE TABLE IF NOT EXISTS overlay_references (
    result_hash TEXT NOT NULL,
    result_kind TEXT NOT NULL,
    source_root TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (result_hash, result_kind)
);

CREATE TABLE IF NOT EXISTS decision_artifacts (
    decision_hash       TEXT PRIMARY KEY,
    decision_kind       TEXT NOT NULL,
    spec_json           TEXT NOT NULL,
    artifact_digest     TEXT NOT NULL,
    canonical           INTEGER NOT NULL,
    created_at          TEXT NOT NULL
);

-- One declared edge per superseded input artifact: "the file registered runs pin as
-- `supersedes_sha256` was deliberately replaced by `sha256`". A training run fits on
-- whatever is on disk, so without a declaration a regenerated artifact silently mixes two
-- vintages into one population. `register_training_run` refuses
-- an undeclared change and `declare_artifact_supersession` is how an author declares one.
CREATE TABLE IF NOT EXISTS artifact_supersessions (
    artifact_name      TEXT NOT NULL,
    sha256             TEXT NOT NULL,
    supersedes_sha256  TEXT NOT NULL,
    declared_at        TEXT NOT NULL,
    PRIMARY KEY (artifact_name, supersedes_sha256)
);

"""


# ---------------------------------------------------------------------------
# 内部辅助函数。
# ---------------------------------------------------------------------------


def _git_hash() -> str | None:
    # 中文说明
    # 返回写入 ``git_commit`` 列的短提交哈希，并带上工作树标记。
    #
    # 相对于进程工作目录解析；此目录就是笔记本自己的目录，因此能标明运行实际所在的检出版本。工作树标记区分源码可按标识找回和不可找回的记录，见 :func:`case_studies.utils.runtime.worktree_marker`。
    """Return the short commit for the ``git_commit`` column, with a worktree marker.

    Resolved against the process working directory, which is the notebook's own
    directory, so it names the checkout the run executed in. The marker is what
    separates a row whose source is addressable from one whose is not; see
    :func:`case_studies.utils.runtime.worktree_marker`.
    """
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            .decode()
            .strip()
        )
    except Exception:
        return None
    return commit + worktree_marker()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


VALID_STAGES = {"signal", "allocation", "cost_sensitivity", "risk_overlay"}


def _stage_filter_clause(
    stage: str | None, chapter_filter: str | None = None
) -> tuple[str, list[str]]:
    # 中文说明
    # 构造按阶段筛选的 SQL WHERE 子句片段。
    #
    # 使用参数化查询，返回 (clause, params)。
    """Build a SQL WHERE clause fragment for stage filtering.

    Returns (clause, params) using parameterized queries.
    """
    if stage:
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage {stage!r}, expected one of {VALID_STAGES}")
        return "AND b.stage = ?", [stage]

    if chapter_filter:
        pattern = f'%"chapter":"{chapter_filter}"%'
        return "AND b.spec_json LIKE ?", [pattern]
    return "AND b.stage = 'signal'", []


def _infer_stage(
    spec: dict,
    *,
    case_dir: Path | None = None,
    prediction_hash: str | None = None,
) -> str:
    # 中文说明
    # 根据 strategy_spec 内容推断流程阶段。
    #
    # 如果同时提供 ``case_dir`` 和 ``prediction_hash``，还会检查 ``prediction_sets.split``。若预测为 ``split='holdout'``，无论规格内容如何，阶段都强制设为 ``'holdout'``。这样即使排名第一的策略沿传承链进入资产配置或 风险叠加阶段，仍可统一通过 ``stage='holdout'`` 识别留出回测。
    """Infer pipeline stage from strategy_spec content.

    When ``case_dir`` and ``prediction_hash`` are both provided, this also
    checks ``prediction_sets.split``: if the prediction is ``split='holdout'``,
    the stage is forced to ``'holdout'`` regardless of the spec content. This
    keeps holdout backtests universally identifiable via ``stage='holdout'``
    even when the rank-1 lineage cascades into an allocation- or
    risk_overlay-stage strategy.
    """
    if case_dir is not None and prediction_hash is not None:
        try:
            db = sqlite3.connect(_registry_db_path(case_dir))
            try:
                row = db.execute(
                    "SELECT split FROM prediction_sets WHERE prediction_hash = ?",
                    (prediction_hash,),
                ).fetchone()
            finally:
                db.close()
            if row is not None and row[0] == "holdout":
                return "holdout"
        except sqlite3.DatabaseError:
            # 登记库尚未初始化，继续根据规格推断。
            pass
    strategy = spec.get("strategy", spec)
    # 先读取显式标签，再检查风险配置块。前者表明调用方正在做什么，后者只表明策略包含什么。现行回测顺序先评风险、后评成本；当成本敏感性分析以风险阶段胜出策略为基础时，每条成本记录都会带有风险叠加。如果先根据叠加配置推断，这些真正做成本敏感性分析的运行恰好永远不会被识别为 `cost_sensitivity`。在 sp500_equity_option_analytics 上实测：以 `trailing_5pct` 策略为基础的 17 个成本取值，全部 17 行都被登记为 `risk_overlay`。
    #
    # 过往成本与风险是由资产配置阶段分出的平行分支，成本运行没有风险叠加，因此判断自然落到了显式标签，当时未暴露这个问题。
    chapter = spec.get("chapter", "")
    if chapter == "ch18":
        return "cost_sensitivity"
    risk = strategy.get("risk", {})
    if risk and risk.get("name") != "baseline":
        return "risk_overlay"
    if "allocation" in strategy:
        alloc = strategy["allocation"]
        if isinstance(alloc, dict) and alloc.get("method", "equal_weight") != "equal_weight":
            return "allocation"
    return "signal"


# ---------------------------------------------------------------------------
# 路径辅助函数。
# ---------------------------------------------------------------------------


def _case_dir(case_study: str) -> Path:
    # 中文说明
    # 解析案例目录，遵循 ML4T_OUTPUT_DIR 设置。
    """Resolve case study directory, respecting ML4T_OUTPUT_DIR."""
    from utils.paths import get_case_study_dir

    return get_case_study_dir(case_study)


def _run_log_dir(case_dir: Path) -> Path:
    return case_dir / "run_log"


def _registry_db_path(case_dir: Path) -> Path:
    return _run_log_dir(case_dir) / "registry.db"


def _training_dir(case_dir: Path, t_hash: str) -> Path:
    return _run_log_dir(case_dir) / "training" / t_hash


def get_training_dir(case_study: str, spec: dict) -> Path:
    # 中文说明
    # 预先计算给定规格的训练产物目录。
    #
    # 用本函数在训练前取得 save_dir，让训练产生的模型产物（提升模型、系数、学习曲线）直接写入登记库。
    #
    # 用法示例::
    #
    #     spec = build_training_spec("gbm", "default_mse", "fwd_ret_21d", ...)
    #     train_dir = get_training_dir("etfs", spec)
    #     result = train_gbm_config(config, folds, save_dir=train_dir, ...)
    #     register_training_run("etfs", spec=spec)  # 写入 spec.json，提升模型已就位
    #
    # 返回
    # -------
    # Path
    #     当前规格对应的 ``run_log/training/{hash}/``。
    """Pre-compute the training artifact directory for a spec.

    Use this to get the save_dir BEFORE training, so model artifacts
    (boosters, coefficients, learning curves) go directly to the registry.

    Usage::

        spec = build_training_spec("gbm", "default_mse", "fwd_ret_21d", ...)
        train_dir = get_training_dir("etfs", spec)
        result = train_gbm_config(config, folds, save_dir=train_dir, ...)
        register_training_run("etfs", spec=spec)  # spec.json written, boosters already in place

    Returns
    -------
    Path
        ``run_log/training/{hash}/`` for this spec.
    """
    spec = _validate_spec(spec)
    t_hash = training_hash_from_spec(spec)
    case_dir = _case_dir(case_study)
    d = _training_dir(case_dir, t_hash)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prediction_dir(case_dir: Path, p_hash: str) -> Path:
    return _run_log_dir(case_dir) / "predictions" / p_hash


def _backtest_dir(case_dir: Path, b_hash: str) -> Path:
    return _run_log_dir(case_dir) / "backtest" / b_hash


# ---------------------------------------------------------------------------
# 数据库连接与迁移。
# ---------------------------------------------------------------------------


def _open_registry(case_dir: Path) -> sqlite3.Connection:
    db_path = _registry_db_path(case_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # 容许并发写入，例如并行回填，或笔记本和脚本同时写同一登记库。SQLite 驱动超时设为 120s，服务端 busy_timeout 设为 60s。若无这两项设置，短暂的写入冲突也会立即引发 "database is locked"（数据库已锁定）。
    db = sqlite3.connect(str(db_path), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    # 先迁移现有数据库，再运行 CREATE TABLE IF NOT EXISTS。
    _migrate_registry(db)
    db.executescript(REGISTRY_SCHEMA_SQL)
    _backfill_candidate_set_names(db)
    _declare_uncertainty_columns(db)
    return db


def _backfill_candidate_set_names(db: sqlite3.Connection) -> None:
    # 中文说明
    # 为每个已存候选集补上其标识记录中记载的名称绑定。
    #
    # `candidate_sets` 按成员集合每组仅存一行，因此其 `name` 列只能记录首次写入该集合时的名称。同一批成员的第二个名称过去无处存放，会被丢弃。现在名称绑定存于 `candidate_set_names`，这里将已有绑定迁移过去。这步在数据库模式脚本之后运行，而 `_migrate_registry` 的执行时机太早，此时目标表尚不存在。
    #
    # 每个既有行迁移一条绑定，并带上该行的传承关系，因此迁移前能解析的所有名称，迁移后仍可解析。
    #
    # 先查询再写入很重要。每条访问登记库的路径都经过 `_open_registry`，若无条件执行 `INSERT ... SELECT`，每次打开都要拿写锁。`busy_timeout` 为 60s 时，碰上一次竞争就会阻塞一分钟。先做覆盖式读取，可立即判断是否需要写；回填完成后，此后每次打开均无需再触碰写锁。
    """Give every stored candidate set the name binding its identity row records.

    `candidate_sets` holds one row per set of members, so its `name` column can only record the
    first name a set was written under; a second name for the same members had nowhere to go and
    was dropped. `candidate_set_names` is where a binding lives now, and this carries the
    existing ones across. It runs after the schema script rather than in `_migrate_registry`,
    which runs before the table exists.

    One binding per existing row, carrying that row's lineage, so a migrated registry resolves
    every name it resolved before.

    Probed with a read before writing, and this matters more than it looks. `_open_registry` is
    on every path that touches a registry, so an unconditional `INSERT ... SELECT` took the
    write lock on every open - and with `busy_timeout` at 60s, one contended open blocks for a
    minute rather than proceeding. The probe is a covering read that answers instantly and
    leaves the lock alone once the backfill has run, which is every open after the first.
    """
    pending = db.execute(
        "SELECT EXISTS (SELECT 1 FROM candidate_sets s WHERE NOT EXISTS ("
        "  SELECT 1 FROM candidate_set_names n"
        "  WHERE n.name = s.name AND n.set_hash = s.set_hash))"
    ).fetchone()[0]
    if not pending:
        return
    db.execute(
        "INSERT OR IGNORE INTO candidate_set_names "
        "(name, set_hash, supersedes_hash, created_at, git_commit) "
        "SELECT name, set_hash, supersedes_hash, created_at, git_commit FROM candidate_sets"
    )
    db.commit()


# 这些指标列是每次运行的不确定性计算都会生成的，却未列在上面的 CREATE TABLE 语句中。``_upsert_wide_metrics`` 会在首写时添加未知指标列；若没有这里的处理，登记库模式就会取决于此前写过哪些内容：从未登记过回测时 ``backtest_metrics`` 只有 22 列，已写入回测时则有 37 列。于是每份读取置信带的笔记本都会在刚重置、新建的登记库上报 ``no such column: m.sharpe_ci95_lo``，而每次重建恰恰从这样的登记库起步。
#
# 每个集合对应一个生成函数的返回值，生成端新增键时此处也应添加：
# backtest_metrics、backtest_fold_metrics  ← compute_backtest_uncertainty (utils/uncertainty.py)
# prediction_metrics                     ← registry/metrics.py 中的 ic_/auc_ 指标组
_BACKTEST_UNCERTAINTY_COLUMNS = (
    "sharpe_se_lo",
    "sharpe_ci95_lo",
    "sharpe_ci95_hi",
    "sortino_ci95_lo",
    "sortino_ci95_hi",
    "ann_return_hac_se",
    "ann_return_ci95_lo",
    "ann_return_ci95_hi",
    "max_dd_ci95_lo",
    "max_dd_ci95_hi",
    "calmar_ci95_lo",
    "calmar_ci95_hi",
    "psr_pvalue",
    "bootstrap_block_length",
    "bootstrap_n",
)

# `compute_portfolio_metrics` 在每次运行写入两项信息：这条收益路径是否耗尽本金，以及耗尽时所在周期的索引。
_BACKTEST_RUIN_COLUMNS = ("ruin", "ruin_period")

# `RiskTriggerLog.as_metrics` 在每次运行记录每类已声明风险控制措施被触发的次数；若未声明该类控制，则为 NULL。
_BACKTEST_RISK_TRIGGER_COLUMNS = (
    "risk_triggers",
    "risk_triggers_stop_loss",
    "risk_triggers_trailing_stop",
    "risk_triggers_time_exit",
    "risk_triggers_max_drawdown",
    "risk_triggers_daily_loss",
)

_DECLARED_METRIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "backtest_metrics": _BACKTEST_UNCERTAINTY_COLUMNS
    + _BACKTEST_RUIN_COLUMNS
    + _BACKTEST_RISK_TRIGGER_COLUMNS,
    # n_periods 随之写入：折指标表声明了 n_days，而指标计算流程会同时写这两项。
    "backtest_fold_metrics": _BACKTEST_UNCERTAINTY_COLUMNS
    + _BACKTEST_RUIN_COLUMNS
    + ("n_periods",),
    "prediction_metrics": tuple(
        f"{metric}_{suffix}"
        for metric in ("ic", "auc")
        for suffix in (
            "mean_daily",
            "std_daily",
            "n_days",
            "se_naive",
            "naive_lo",
            "naive_hi",
            "se_hac",
            "ci_lo",
            "ci_hi",
            "t_hac",
            "p_hac",
            "hac_lag",
            "boot_lo",
            "boot_hi",
            "boot_block",
        )
    )
    # 两个生成端分别使用一个不同的名称。IC 有正负，因此统计高于零的日期占比；AUC 在原假设下的基准值则是 0.5。
    + ("ic_pct_positive", "auc_pct_above_null"),
}


def _declare_uncertainty_columns(db: sqlite3.Connection) -> None:
    # 中文说明
    # 无论是否已经写入过记录，都给每张指标表补全整套列。
    """Give every metric table its full column set, whether or not anything has been written."""
    for table, columns in _DECLARED_METRIC_COLUMNS.items():
        existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
        for column in columns:
            if column not in existing:
                db.execute(f'ALTER TABLE {table} ADD COLUMN "{column}" REAL')
    db.commit()


def _table_has_column(db: sqlite3.Connection, table: str, column: str) -> bool:
    # 中文说明
    # 检查某张表是否包含指定列。
    """Check if a table has a specific column."""
    return column in {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


def current_causal_identities(
    db, *, label: str, tier: str = "canonical", exclude: str | None = None
) -> list[str]:
    # 中文说明
    # 返回读者目前能为 *label* 解析到的因果标识。
    #
    # 若一行的规格带当前 ``identity_version``、其 ``execution_tier`` 与请求一致，且没有其他行声明取代它，则这是一条当前有效记录。
    #
    # 规则放在此处共享，因为只能有一套推导方式。``CausalResult.one`` 决定读者能解析什么，``register_causal_run`` 决定允许写入什么。若两个集合不一致，可能因读者根本不会遇到的歧义而拒绝写入，也可能允许写成读者解决不了的歧义。初稿把逻辑复制了两份，不到一小时就出现分歧：一份计入所有 SUPPORTED_IDENTITY_VERSION，另一份只计当前版本，结果一条旧记录就能让同标签的第一次 v3 登记无法满足条件。这里以读者的规则为准，因为这是人真正会遇到的规则。
    """The causal identities a reader would currently resolve for *label*.

    A row is current when its spec carries the current ``identity_version``, its
    ``execution_tier`` is the one asked for, and no other row declares that it
    supersedes it.

    This lives here, and not beside either caller, because it has to be one derivation.
    ``CausalResult.one`` decides what a reader resolves and ``register_causal_run``
    decides what may be written; if those two sets differ, a registration is refused
    for an ambiguity the reader never sees, or permitted into one it cannot resolve.
    The first draft duplicated the logic and the copies disagreed within the hour -
    one counted every SUPPORTED_IDENTITY_VERSION, the other only the current one, so a
    legacy row made the first v3 registration for its label impossible to satisfy.
    The reader's rule is the authority, because it is the one a person hits.
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()}
    supersedes_column = (
        "supersedes_hash" if "supersedes_hash" in columns else "NULL AS supersedes_hash"
    )
    rows = db.execute(
        f"SELECT causal_hash, spec_json, {supersedes_column} FROM causal_runs "
        "WHERE label = ? ORDER BY causal_hash",
        (label,),
    ).fetchall()
    retired = {row[2] for row in rows if row[2]}
    current = []
    for causal_hash, spec_json, _ in rows:
        spec = json.loads(spec_json or "{}")
        if spec.get("identity_version") != IDENTITY_VERSION:
            continue
        if str(spec.get("execution_tier", tier)) != tier:
            continue
        if causal_hash in retired or causal_hash == exclude:
            continue
        current.append(causal_hash)
    return current


def causal_identities_retired(db, *, label: str) -> set[str]:
    # 中文说明
    # 找出被其他某行明确声明为已取代的全部因果哈希。
    """Every causal hash some other row declares it supersedes."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()}
    if "supersedes_hash" not in columns:
        return set()
    return {
        row[0]
        for row in db.execute(
            "SELECT supersedes_hash FROM causal_runs WHERE label = ? AND supersedes_hash IS NOT NULL",
            (label,),
        ).fetchall()
    }


def _migrate_registry(db: sqlite3.Connection) -> None:
    # 中文说明
    # 对已有登记库逐步应用数据库模式迁移。
    """Apply incremental schema migrations to an existing registry."""
    # 先检查 backtest_runs 表是否存在。
    tables = {
        row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if not tables:
        return  # 新数据库由模式脚本创建全部对象。

    # 迁移 1：为 backtest_runs 添加 stage 列。
    cols: set[str] = set()
    if "backtest_runs" in tables:
        cols = {row[1] for row in db.execute("PRAGMA table_info(backtest_runs)").fetchall()}
        if "stage" not in cols:
            db.execute("ALTER TABLE backtest_runs ADD COLUMN stage TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS idx_backtest_stage ON backtest_runs(stage)")
            cols.add("stage")

    # 迁移 2：为 training_runs 添加运行时信息列。
    if "training_runs" in tables:
        tr_cols = {row[1] for row in db.execute("PRAGMA table_info(training_runs)").fetchall()}
        training_columns = {
            "config_name": "TEXT",
            "spec_json": "TEXT",
            "git_commit": "TEXT",
            "entry_point": "TEXT",
            "started_at": "TEXT",
            "elapsed_s": "REAL",
            "runtime_json": "TEXT",
            "identity_version": "INTEGER",
            "execution_tier": "TEXT",
        }
        for column, sql_type in training_columns.items():
            if column not in tr_cols:
                db.execute(f"ALTER TABLE training_runs ADD COLUMN {column} {sql_type}")

    if "prediction_sets" in tables:
        prediction_cols = {
            row[1] for row in db.execute("PRAGMA table_info(prediction_sets)").fetchall()
        }
        prediction_columns = {"checkpoint_value": "INTEGER", "checkpoint_kind": "TEXT"}
        for column, sql_type in prediction_columns.items():
            if column not in prediction_cols:
                db.execute(f"ALTER TABLE prediction_sets ADD COLUMN {column} {sql_type}")

    if "cohort_metrics" in tables:
        cohort_cols = {row[1] for row in db.execute("PRAGMA table_info(cohort_metrics)").fetchall()}
        if "member_digest" not in cohort_cols:
            db.execute("ALTER TABLE cohort_metrics ADD COLUMN member_digest TEXT")
        # 这里记录组中包含的配置数，它不同于实施校正时使用的试验数。正则化参数网格若已饱和，提交多个配置也只会产生一种收益序列。`k_variants` 是试验数，即折减夏普比率旁标出的 K。这里记下提交了多少配置，两者结合才能看出网格超过饱和点多少。参见 `uncertainty._distinct_trials`。
        if "k_variants_submitted" not in cohort_cols:
            db.execute("ALTER TABLE cohort_metrics ADD COLUMN k_variants_submitted INTEGER")
        if "members_json" not in cohort_cols:
            db.execute("ALTER TABLE cohort_metrics ADD COLUMN members_json TEXT")

    if "prediction_coverage" in tables:
        coverage_cols = {
            row[1] for row in db.execute("PRAGMA table_info(prediction_coverage)").fetchall()
        }
        if "schema_json" not in coverage_cols:
            db.execute("ALTER TABLE prediction_coverage ADD COLUMN schema_json TEXT")
        if "artifact_digest" not in coverage_cols:
            db.execute("ALTER TABLE prediction_coverage ADD COLUMN artifact_digest TEXT")

    if "prediction_admissibility" in tables:
        admissibility_columns = {
            "n_declared": "INTEGER",
            "n_delivered": "INTEGER",
            "n_offered": "INTEGER",
            "n_delivered_offered": "INTEGER",
            "n_entities_declared": "INTEGER",
        }
        existing_admissibility = {
            row[1] for row in db.execute("PRAGMA table_info(prediction_admissibility)").fetchall()
        }
        for column, sql_type in admissibility_columns.items():
            if column not in existing_admissibility:
                db.execute(f"ALTER TABLE prediction_admissibility ADD COLUMN {column} {sql_type}")

    # 迁移 2b：为 backtest_runs 添加运行时信息列。
    if "backtest_runs" in tables:
        backtest_columns = {
            "spec_json": "TEXT",
            "stage": "TEXT",
            "git_commit": "TEXT",
            "started_at": "TEXT",
            "elapsed_s": "REAL",
            "artifact_digests_json": "TEXT",
        }
        for column, sql_type in backtest_columns.items():
            if column not in cols:
                db.execute(f"ALTER TABLE backtest_runs ADD COLUMN {column} {sql_type}")

    # 成功的安慰剂抽样次数决定检验在数学上是否有可能拒绝原假设。加一校正将 p 值下限定为 1 / (n + 1)，所以若只有 19 次或更少，无论什么数据都无法通过。若缺失抽样数，只看到 refutation_p 的读者便无法区分检验能力不足和检验确实未通过。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_n_successful"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_n_successful INTEGER")

    # 增量加列，无须重算。此列不属于因果计算规格，因此不会改变因果哈希，也不会使任何已登记记录失效。
    if "causal_runs" in tables and not _table_has_column(db, "causal_runs", "supersedes_hash"):
        db.execute("ALTER TABLE causal_runs ADD COLUMN supersedes_hash TEXT")

    # 这里是上一行规则在候选集上的对应形式。候选集来自不断变化的登记库，因此重跑冻结候选集的阶段会在同名下产生第二个集合。若不声明前代，同一名称就会解析到两个有效标识，所有读取方都会报错。
    if "candidate_sets" in tables and not _table_has_column(
        db, "candidate_sets", "supersedes_hash"
    ):
        db.execute("ALTER TABLE candidate_sets ADD COLUMN supersedes_hash TEXT")

    # 增量加列，且不参与任何哈希。登记库列本身不进入规格，所以不会改变标识或使已登记记录失效。加入此列，是因为 `direction_label` 为 NULL 过去有两种相反的含义。一是“该标签没有对应的方向标签”，各模型族的 `fwd_ret_24h` 都会合理地产生这种结果；二是“声明了对应方向标签，但评分失败”，`crypto_perps_funding` 中每次 `deep_learning` 运行连续数月都属于此情形，唯一踪迹只是成功后框架就删除的 papermill 日志中的警告。为确保类型正确而显式声明：若依赖 `_upsert_wide_metrics` 自动加列，它会把正常运行先写入的 None 推断为 REAL。
    if "prediction_metrics" in tables and not _table_has_column(
        db, "prediction_metrics", "direction_label_error"
    ):
        db.execute("ALTER TABLE prediction_metrics ADD COLUMN direction_label_error TEXT")

    # 块置换无法移动的处理变量行所占比例。每次拟合都会计算并发出警告，但警告仅在实际拟合时触发。因此重跑若命中缓存，只会报告 p 值，无从判断它是否被推向 1。此处增量加列，独立于因果计算规格，故不改变因果哈希，也不会使已登记记录失效。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_frozen_fraction"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_frozen_fraction REAL")

    # 保存 refutation_p 依据的安慰剂抽样值。过去只存标量，每份因果笔记本绘制的置换分布图都无法从登记库取得数据，因条件检查只会留下空图，正文却还描述图中内容。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_placebo_json"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_placebo_json TEXT")

    # 保存安慰剂 t 统计量。校正之后，refutation_p 正是用它们计算的。这是独立于因果计算规格的增量字段，不改变任何因果哈希。该列出现前的记录为 NULL，如实反映了实际情况：以前的 p 值采用原始 theta 计算，无法事后在 t 尺度上恢复相应抽样值。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_placebo_t_json"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_placebo_t_json TEXT")

    # 记录哪个协方差估计器产生了 dml_se_hac。新增字段不属于因果计算规格，不改变任何因果哈希，也不使已登记记录失效。该列出现之前的记录为 NULL，这是确切答案：当时未记录估计器，且旧回退路径会借稳健估计之名返回 HC0 数值，所以无法事后给该数值确定来源。
    if "causal_runs" in tables and not _table_has_column(db, "causal_runs", "covariance_type"):
        db.execute("ALTER TABLE causal_runs ADD COLUMN covariance_type TEXT")

    # 迁移 3：把指标表从长格式转换为宽格式。
    if "prediction_metrics" in tables:
        pm_cols = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
        if "metric" in pm_cols:
            _migrate_tall_to_wide(db)

    # 迁移 4：将 task_type 从数值（1.0 / 0.0）转换成字符串（"classification" / "regression"）。当前数据库模式为 TEXT，但旧记录仍带有浮点编码；否则使用 ``task_type = 'classification'`` 筛选的查询会遗漏它们。
    #
    # 先查再写，因为任何访问登记库的路径都经过 `_open_registry`。不管有没有匹配行，`UPDATE` 都会拿写锁。`busy_timeout` 为 60s 时，一次争用就会使打开操作等待一分钟，而这次改写从最后一条旧记录转换完成以来就已经无事可做。探测只按同样条件读取，在即将保持原样的表上便可取得答案。
    for table in ("prediction_metrics", "fold_metrics"):
        if table not in tables:
            continue
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}  # noqa: S608
        if "task_type" not in columns:
            continue
        legacy = db.execute(
            f"SELECT EXISTS (SELECT 1 FROM {table} "  # noqa: S608
            "WHERE task_type IN (1, 1.0, '1', '1.0', 0, 0.0, '0', '0.0'))"
        ).fetchone()[0]
        if not legacy:
            continue
        db.execute(
            f"UPDATE {table} SET task_type = 'classification' "  # noqa: S608
            "WHERE task_type IN (1, 1.0, '1', '1.0')"
        )
        db.execute(
            f"UPDATE {table} SET task_type = 'regression' "  # noqa: S608
            "WHERE task_type IN (0, 0.0, '0', '0.0')"
        )

    db.commit()


# ---------------------------------------------------------------------------
# 迁移 3：从长格式（每个指标一行）透视为宽格式（每个指标一列）。
# ---------------------------------------------------------------------------

_TALL_TO_WIDE_TABLES = {
    "prediction_metrics": {
        "key_cols": ["prediction_hash"],
        "metrics": [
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
            "dml_effect",
            "dml_se_hac",
            "p_value_hac",
            "naive_effect",
            "confounding_bias_pct",
            "refutation_p",
            "ate",
            "ate_se",
        ],
    },
    "fold_metrics": {
        "key_cols": ["prediction_hash", "fold_id"],
        "metrics": [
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
            "auc_class_-1",
            "auc_class_0",
            "auc_class_1",
        ],
    },
    "backtest_metrics": {
        "key_cols": ["backtest_hash"],
        "metrics": [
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
        ],
    },
    "backtest_fold_metrics": {
        "key_cols": ["backtest_hash", "fold_id"],
        "metrics": [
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
            "n_days",
        ],
    },
}


def _migrate_tall_to_wide(db: sqlite3.Connection) -> None:
    # 中文说明
    # 将全部 4 张指标表从长格式（每指标一行）透视为宽格式（每指标一列）。
    #
    # 自动发现数据中未列入预定义清单的指标名，并为它们添加新列。
    """Pivot all 4 metric tables from tall (metric-per-row) to wide (metric-as-column).

    Detects any metric names in the data that aren't in the predefined list
    and adds them as columns automatically.
    """
    logger.info("Migrating metric tables from tall to wide format...")

    for table, spec in _TALL_TO_WIDE_TABLES.items():
        tall_table = f"_{table}_tall"
        key_cols = spec["key_cols"]
        known_metrics = spec["metrics"]

        # 检查该表是否仍为长格式。
        if not _table_has_column(db, table, "metric"):
            continue

        # 查找数据中所有未列入预定义清单的指标名。
        existing_metrics = {
            row[0] for row in db.execute(f"SELECT DISTINCT metric FROM {table}").fetchall()
        }
        extra_metrics = sorted(existing_metrics - set(known_metrics))
        all_metrics = known_metrics + extra_metrics

        # 给旧表重命名。
        db.execute(f"ALTER TABLE {table} RENAME TO {tall_table}")

        # 删除旧的用户自建索引，跳过无法删除的自动索引。
        for idx_row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name=?",
            (tall_table,),
        ).fetchall():
            if not idx_row[0].startswith("sqlite_autoindex_"):
                db.execute(f"DROP INDEX IF EXISTS {idx_row[0]}")

        # 构建用于透视的 SELECT。
        group_cols = ", ".join(key_cols)
        case_expressions = []
        for m in all_metrics:
            case_expressions.append(f"MAX(CASE WHEN metric = '{m}' THEN value END) AS \"{m}\"")

        insert_cols = key_cols + ["computed_at"] + [f'"{m}"' for m in all_metrics]
        insert_cols_str = ", ".join(insert_cols)

        pivot_sql = f"""
            INSERT INTO {table} ({insert_cols_str})
            SELECT {group_cols}, MAX(computed_at) AS computed_at,
                   {", ".join(case_expressions)}
            FROM {tall_table}
            GROUP BY {group_cols}
        """

        # 接下来使用模式脚本创建宽表，REGISTRY_SCHEMA_SQL 中已有相应定义，但需要先添加额外的指标列。_open_registry 会在迁移*之后*运行 REGISTRY_SCHEMA_SQL，因此这里先用已知列手工建表。
        _create_wide_table(db, table, key_cols, all_metrics)

        # 执行数据透视。
        row_count_before = db.execute(f"SELECT COUNT(*) FROM {tall_table}").fetchone()[0]
        db.execute(pivot_sql)
        row_count_after = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        logger.info(f"  {table}: {row_count_before:,} tall rows → {row_count_after:,} wide rows")

        # 删除旧的长表。
        db.execute(f"DROP TABLE {tall_table}")

    logger.info("Migration complete. Run VACUUM to reclaim space.")


def _create_wide_table(
    db: sqlite3.Connection,
    table: str,
    key_cols: list[str],
    metric_cols: list[str],
) -> None:
    # 中文说明
    # 按给定列创建宽格式指标表。
    """Create a wide-format metric table with the given columns."""
    # 构造列定义。
    col_defs = []
    for kc in key_cols:
        if kc.endswith("_id"):
            col_defs.append(f"{kc} INTEGER NOT NULL")
        else:
            col_defs.append(f"{kc} TEXT NOT NULL")
    col_defs.append("computed_at TEXT NOT NULL")
    for m in metric_cols:
        col_defs.append(f'"{m}" REAL')

    pk_cols = ", ".join(key_cols)
    all_col_defs = ",\n    ".join(col_defs)

    sql = f"""CREATE TABLE IF NOT EXISTS {table} (
    {all_col_defs},
    PRIMARY KEY ({pk_cols})
)"""
    db.execute(sql)

    # 为逐折表在第一个键列上添加索引。
    if len(key_cols) > 1:
        idx_name = f"idx_{table}_{key_cols[0].replace('_hash', '')}"
        db.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table}({key_cols[0]})")


# ---------------------------------------------------------------------------
# 文件读写辅助函数。
# ---------------------------------------------------------------------------


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


_PREDICTION_TIME_COLUMNS = ("timestamp", "date", "datetime", "ts")


def _timestamps_as_utc(predictions, *, widen_dates: bool = False):
    # 中文说明
    # 在写入前为无时区的决策时间列显式标记 UTC 时区。
    #
    # `gbm`、`linear` 和 `tabular_dl` 写入 `Datetime(_, 'UTC')`。`deep_learning` 则通过 `flush_fold_predictions` 进入此处，其日期来自 numpy `datetime64` 数组，因此不带时区。在 crypto_perps_funding 上实测：578 份产物带 UTC 时区，100 份不带时区。它们使用相同标签、相同折、同样 19 个品种和 2,189 个决策时点，表示完全相同的时刻。有时区的值却永远不等于无时区值，因此在两个模型族间按 (timestamp, symbol) 精确联接会得到空结果；而假定案例内所有产物类型一致的代码会悄然丢行。
    #
    # 这里把无时区值解释为 UTC，本来含义就是如此。每个生成端都从标签产物自身的时间轴推导时间戳，无时区值与有时区值表示同一时刻。处理只添加标签，不转换钟面时间。
    #
    # `value_digest` 对时间单位敏感，却忽略时区，因此经此处重写的产物仍保留相同摘要，不会影响不可变产物检查。出于同一原因，有意保持原时间单位。
    #
    # `widen_dates` 用于处理时区规则无法覆盖的第三种类型。`pl.Date` 完全没有时区，上述无时区时间戳分支会跳过它，因此单个案例可能同时保存两种类型：us_equities_panel 中有 688 个预测产物使用 `Date`（gbm、linear、tabular_dl），42 个使用 `Datetime(us, 'UTC')`（deep_learning、latent_factors）。它们的决策时点相同，所有带时区的时间均在午夜。`Date` 永远不等于 `Datetime`，因此这两类产物按 (timestamp, symbol) 联接也会得到空结果。
    #
    # 扩展精度只用于读取，开关默认关闭。与重标记时区不同，它确实会改变摘要：2026-09-14 实测 `value_digest` 会区分 `Date` 和 `Datetime`。若在写入路径扩展时间类型，就会使那三个模型族所有已登记产物重新生成键，所有不可变产物检查都将失败。读取产物的调用方传入 True，`register_prediction_set` 则不能如此。
    """Give a naive decision-time column an explicit UTC zone before it is written.

    `gbm`, `linear` and `tabular_dl` write `Datetime(_, 'UTC')`; `deep_learning` reaches
    this through `flush_fold_predictions`, whose dates come from a numpy `datetime64`
    array and are therefore naive. Measured on crypto_perps_funding: 578 artifacts UTC-
    aware and 100 naive, same label, same folds, same 19 symbols, same 2,189 decision
    times, identical instants. A tz-aware value never equals a naive one, so an exact join
    on (timestamp, symbol) between the two families returned nothing, and any code
    assuming one dtype across a case study's artifacts dropped rows instead of failing.

    Naive is read as UTC here, which is what it already meant: every producer derives
    these timestamps from the label artifact's own axis, and the naive values are the same
    instants the aware ones carry. This relabels; it never converts a wall time.

    `value_digest` ignores the zone (it is time-unit sensitive and zone-insensitive), so
    an artifact rewritten through here keeps its digest and no immutable-artifact check
    moves. The time unit is deliberately left alone for the same reason.

    `widen_dates` handles a third dtype the zone rule cannot see. A `pl.Date` column has
    no zone at all, so the naive branch above skips it and a case study ends up holding
    both dtypes: us_equities_panel has 688 prediction artifacts on `Date` (gbm, linear,
    tabular_dl) and 42 on `Datetime(us, 'UTC')` (deep_learning, latent_factors), same
    decision times, every aware value at midnight. `Date` never equals `Datetime`, so a
    join on (timestamp, symbol) across those two families returns nothing.

    Widening is read-only and the flag defaults off, because unlike the zone relabel it
    is NOT digest-neutral: `value_digest` distinguishes `Date` from `Datetime` (measured
    2026-09-14), so widening on the write path would re-key every artifact those three
    families have already registered and every immutable-artifact check over them would
    fail. Callers reading an artifact pass True; `register_prediction_set` must not.
    """
    if predictions is None:
        return predictions
    try:
        import polars as pl
    except ImportError:  # pragma: no cover
        return predictions

    if isinstance(predictions, pl.DataFrame):
        naive = [
            column
            for column in _PREDICTION_TIME_COLUMNS
            if column in predictions.columns
            and isinstance(predictions.schema[column], pl.Datetime)
            and predictions.schema[column].time_zone is None
        ]
        dates = (
            [
                column
                for column in _PREDICTION_TIME_COLUMNS
                if column in predictions.columns and predictions.schema[column] == pl.Date
            ]
            if widen_dates
            else []
        )
        if not naive and not dates:
            return predictions
        return predictions.with_columns(
            *(pl.col(column).dt.replace_time_zone("UTC") for column in naive),
            *(
                pl.col(column).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
                for column in dates
            ),
        )

    # pandas 数据框直接用 pandas 处理，无需转换为 Polars 数据框。旧版登记分支和版本化登记分支中的 pandas 路径都会将调用方自己的数据框交给写入器。对任意数据框调用 `pl.from_pandas` 超出了这里所需的改动范围。对于无时区的 pandas 列，同样将其时区设为 UTC，已有时区的列则保持原样。`widen_dates` 在 pandas 中没有对应操作，因为这里只有带时区或不带时区的 datetime64，没有可扩展为日期时间类型的 date 类型。下方的代码分支已处理无时区的情形。
    import pandas as pd

    if not isinstance(predictions, pd.DataFrame):
        return predictions
    naive = [
        column
        for column in _PREDICTION_TIME_COLUMNS
        if column in predictions.columns
        and pd.api.types.is_datetime64_any_dtype(predictions[column])
        and getattr(predictions[column].dtype, "tz", None) is None
    ]
    if not naive:
        return predictions
    localized = predictions.copy()
    for column in naive:
        localized[column] = localized[column].dt.tz_localize("UTC")
    return localized


def _save_parquet(path: Path, frame) -> None:
    # 中文说明
    # 将数据框写入 Parquet，并安全处理 pl.Object 列。
    #
    # Polars 无法将 ``pl.Object`` 类型的列直接写为 Parquet，因为 Object 是不透明的 Python 对象，Parquet 没有对应的数据模式。写入前对每个元素执行 ``str()``，把所有 Object 列转换为 ``pl.String``。因此对于有时含有 Object 型诊断列的深度学习曲线和训练日志，写入器可以幂等运行。
    """Write a DataFrame to parquet, handling pl.Object columns safely.

    Polars cannot write ``pl.Object``-typed columns to parquet directly
    (the Object dtype is an opaque Python object that parquet has no
    schema for). Any Object columns are converted to ``pl.String`` via
    per-element ``str()`` before writing. This makes the writer
    idempotent for DL learning curves and training logs that sometimes
    contain Object-typed diagnostic columns.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(frame, "write_parquet"):
        # Polars 处理路径。
        try:
            import polars as _pl

            obj_cols = [c for c in frame.columns if frame[c].dtype == _pl.Object]
            if obj_cols:
                frame = frame.with_columns(
                    _pl.col(c).map_elements(str, return_dtype=_pl.String) for c in obj_cols
                )
        except ImportError:  # pragma: no cover
            pass
        frame.write_parquet(path)
    else:
        frame.to_parquet(path, index=False)


# ---------------------------------------------------------------------------
# 按折增量持久化，便于崩溃恢复。
# ---------------------------------------------------------------------------


_INCREMENTAL_SHARD = re.compile(r"^(?P<stem>.+)_ep(?P<epoch>\d+)\.parquet$")


def incremental_shard_path(incr_dir: Path, config_name: str, fold: int, epoch: int) -> Path:
    # 中文说明
    # 一个 (config, fold, checkpoint) 组合只会写入的那个文件。
    """The one file a (config, fold, checkpoint) triple ever writes."""
    return incr_dir / f"{config_name}_fold{int(fold)}_ep{int(epoch)}.parquet"


def clear_fold_predictions(incr_dir: Path, config_name: str, fold: int) -> None:
    # 中文说明
    # 删除上一次尝试处理同一 (config, fold) 时遗留的所有分片。
    #
    # 每个分片写一次，此后不再重写。若重新拟合生成的检查点少于先前尝试，不清理的话就会把遗留结果读回并认作本次输出。以前每折重写一个文件，旧内容会被隐式截去。
    """Drop whatever an earlier attempt at this (config, fold) left behind.

    A shard is written once and never rewritten, so a re-fit that produces fewer
    checkpoints than the attempt before it would otherwise read the leftovers back as
    its own. Rewriting one file per fold used to truncate them implicitly.
    """
    if not incr_dir.exists():
        return
    for path in incr_dir.glob(f"{config_name}_fold{int(fold)}_ep*.parquet"):
        path.unlink()
    legacy = incr_dir / f"{config_name}_fold{int(fold)}.parquet"
    if legacy.exists():
        legacy.unlink()


def incremental_prediction_shards(
    incr_dir: Path,
    config_name: str | None = None,
) -> list[tuple[str, int, Path]]:
    # 中文说明
    # 按各行应连接的次序返回 ``(stem, checkpoint, path)``。
    #
    # 顺序与过去每折单文件的结果一致：先按 ``<config>_fold<fold>`` 的字典序排列各折，折内检查点升序，与其拟合次序相同。登记标识不依赖此顺序，因为 ``published_prediction_digest`` 会排序行哈希；但这些运行器写出的每份产物都依赖该顺序。维持它，才有可能将这次变更与被替代的实现作对照。
    """Return ``(stem, checkpoint, path)`` in the order their rows concatenate.

    The order is the one a single file per fold produced: folds by the lexicographic
    order of ``<config>_fold<fold>``, and inside a fold the checkpoints ascending, which
    is the order they were fitted in. Registry identity does not depend on it -
    ``published_prediction_digest`` sorts its row hashes - but every artifact these
    runners write does, and holding the order is what let the change be compared against
    the implementation it replaced.
    """
    pattern = "*.parquet" if config_name is None else f"{config_name}_fold*.parquet"
    shards: list[tuple[str, int, Path]] = []
    legacy: list[str] = []
    for path in incr_dir.glob(pattern):
        match = _INCREMENTAL_SHARD.match(path.name)
        if match is None:
            legacy.append(path.name)
            continue
        shards.append((match["stem"], int(match["epoch"]), path))
    if legacy:
        raise ValueError(
            f"{incr_dir} holds {len(legacy)} prediction file(s) written one-per-fold by an "
            f"earlier version ({', '.join(sorted(legacy)[:3])}). They carry every checkpoint "
            f"the fold reached and would be counted a second time alongside the per-checkpoint "
            f"shards beside them. Delete the directory and re-fit."
        )
    shards.sort(key=lambda item: (item[0], item[1]))
    return shards


def incremental_prediction_files(incr_dir: Path, config_name: str | None = None) -> list[Path]:
    # 中文说明
    # 返回 :func:`incremental_prediction_shards` 所列分片路径，顺序不变。
    """The shard paths from :func:`incremental_prediction_shards`, in the same order."""
    return [path for _stem, _epoch, path in incremental_prediction_shards(incr_dir, config_name)]


def flush_fold_predictions(
    incr_dir: Path,
    config_name: str,
    fold: int,
    checkpoint_preds: dict[int, np.ndarray],
    val_dates: np.ndarray,
    val_entities: np.ndarray | None,
    y_val: np.ndarray,
    date_col: str,
    entity_col: str,
    *,
    eval_actual: np.ndarray | None = None,
    eval_col: str = "eval_actual",
) -> None:
    # 中文说明
    # 将各个检查点在某折上的预测分别写入独立 Parquet 分片。
    #
    # 由 deep_learning、tabular_dl 和 darts_forecasting 运行器共用，也处理由 pandas datetime 数组生成的 Object 类型日期列。
    #
    # 每个 (config, fold, checkpoint) 对应一个分片，仅写入一次。序列运行器在每个检查点都会传入截至当前已拟合的所有检查点。以往每次都根据所有这些检查点重写每折单文件，构造数据框和实际写入的字节数都会随检查点数呈平方增长。nasdaq 的一个折有 3,993,874 行验证数据，每检查点实测 172 MB。共二十个检查点，处理到第二十个时，写入器需要构造 3.8 GB 的数据框，才能再写一次之前已经写过十九遍的文件。该折实际上只新增 20 个检查点，却写出了相当于 210 个检查点的 Parquet 数据。已存在的分片现在会原样保留。
    """Write each checkpoint's fold predictions to its own parquet shard.

    Shared by deep_learning, tabular_dl, and darts_forecasting runners.
    Handles Object-typed date columns from pandas datetime arrays.

    One shard per (config, fold, checkpoint), written once. The sequence runner calls
    this at every checkpoint with every checkpoint fitted so far, and this used to
    rewrite one file per fold from all of them, so both the frames it built and the bytes
    it wrote grew with the square of the schedule. A nasdaq fold is 3,993,874 validation
    rows, which is a measured 172 MB a checkpoint: at the twentieth checkpoint of twenty
    the writer built 3.8 GB of frames to write a file it had already written nineteen
    times, and wrote 210 checkpoints' worth of parquet over the fold where 20 were new. A
    shard that already exists is left alone.
    """
    import numpy as np
    import polars as pl

    dates_series = pl.Series(date_col, val_dates)
    if dates_series.dtype == pl.Object:
        dates_series = dates_series.map_elements(str, return_dtype=pl.String).str.to_datetime(
            strict=False
        )

    for ep, preds in checkpoint_preds.items():
        shard = incremental_shard_path(incr_dir, config_name, fold, ep)
        if shard.exists():
            continue
        n = len(preds)
        entities = val_entities if val_entities is not None else np.array(["unknown"] * n)
        df = pl.DataFrame(
            {
                date_col: dates_series,
                entity_col: entities,
                "y_true": y_val.astype(np.float64),
                "y_score": preds.astype(np.float64),
                "fold_id": np.full(n, fold, dtype=np.int32),
                "config": [config_name] * n,
                "epoch": np.full(n, ep, dtype=np.int32),
            }
        )
        if eval_actual is not None:
            df = df.with_columns(pl.Series(eval_col, eval_actual.astype(np.float64)))
        _save_parquet(shard, df)
        del df


def flush_fold_training_log(
    log_dir: Path,
    config_name: str,
    fold: int,
    epoch_rows: list[dict],
) -> None:
    # 中文说明
    # 将一折逐轮的训练日志写入 Parquet，以便崩溃后恢复。
    """Write one fold's per-epoch training log to parquet for crash safety."""
    if not epoch_rows:
        return
    import polars as pl

    df = pl.DataFrame(epoch_rows)
    _save_parquet(log_dir / f"{config_name}_fold{fold}.parquet", df)


# ---------------------------------------------------------------------------
# 写入指标。
# ---------------------------------------------------------------------------


def _upsert_wide_metrics(
    db: sqlite3.Connection,
    table: str,
    key_values: dict[str, object],
    metrics: Mapping[str, object],
    computed_at: str | None = None,
) -> None:
    # 中文说明
    # 向宽格式指标表插入或更新指标列。
    #
    # 使用 SQLite 原生 UPSERT（``ON CONFLICT(key) DO UPDATE``），部分写入会保留未传入的列。通过 ``ALTER TABLE`` 自动将未知指标名添加为新列。
    """Insert or update metric columns in a wide-format metrics table.

    Uses native SQLite UPSERT (``ON CONFLICT(key) DO UPDATE``) so partial
    writes preserve columns that were not provided. Auto-adds any unknown
    metric names as new columns via ``ALTER TABLE``.
    """
    if not metrics:
        return
    if computed_at is None:
        computed_at = _utc_now()

    # 确保所有指标列存在，并记录它们声明的 SQLite 类型，以免把字符串（如 ``task_type='regression'``）盲目转成浮点数。
    col_types = {
        row[1]: (row[2] or "").upper()
        for row in db.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for metric_name, metric_value in metrics.items():
        if metric_name not in col_types:
            col_type = "TEXT" if isinstance(metric_value, str) else "REAL"
            db.execute(f'ALTER TABLE {table} ADD COLUMN "{metric_name}" {col_type}')
            col_types[metric_name] = col_type

    def _coerce(name: str, v):
        if v is None:
            return None
        if col_types.get(name, "REAL").startswith("TEXT"):
            return str(v)
        # 对于存入非 TEXT 列的字符串，尝试转换为浮点数，无法转换则原样传递。
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                return v
        try:
            return float(v)
        except (TypeError, ValueError):
            return v

    insert_cols = list(key_values.keys()) + ["computed_at"] + list(metrics.keys())
    insert_vals = (
        list(key_values.values())
        + [computed_at]
        + [_coerce(name, v) for name, v in metrics.items()]
    )
    quoted_cols = ", ".join(f'"{c}"' for c in insert_cols)
    placeholders = ", ".join("?" for _ in insert_cols)

    # 冲突目标是调用方提供的主键列。
    conflict_cols = ", ".join(f'"{c}"' for c in key_values.keys())
    update_clause = ", ".join(f'"{c}" = excluded."{c}"' for c in ["computed_at", *metrics.keys()])

    db.execute(
        f"INSERT INTO {table} ({quoted_cols}) VALUES ({placeholders}) "
        f"ON CONFLICT({conflict_cols}) DO UPDATE SET {update_clause}",
        insert_vals,
    )
