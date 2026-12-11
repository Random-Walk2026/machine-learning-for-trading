# 中文说明
# 实验注册表数据的查询与读取接口。
"""Query and read APIs for experiment registry data."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import polars as pl

from ..notebook_contracts import (
    canonical_coverage_days,
    degenerate_prediction_sql,
    excluded_family_sql,
    filter_active_model_rows,
    full_coverage_prediction_sql,
)
from ..sweep_config import top_n_cap
from .specs import IDENTITY_VERSION
from .store import (
    _backtest_dir,
    _case_dir,
    _infer_stage,
    _open_registry,
    _prediction_dir,
    _registry_db_path,
    _run_log_dir,
    _stage_filter_clause,
    _timestamps_as_utc,
    _training_dir,
)

logger = logging.getLogger(__name__)

# SQLite 将负数 LIMIT 解释为不限制行数。因此，即使这个查询必须在该位置绑定参数，也能用负数实现 ``sweep_config.top_n_cap`` 所定义的语义：``top_n`` 为 0 表示返回全部候选。
_SQL_NO_LIMIT = -1

# SQLite 3.32 之前的构建版本默认将 SQLITE_MAX_VARIABLE_NUMBER 设为 999，系统自带的 Python 及某些 CI 镜像仍常见这些版本。将 IN 子句的参数分块，每批最多取此上限的一半，以便为同一语句中其他绑定参数留出余量。
_IN_CLAUSE_CHUNK = 500


def _table_exists(case_dir: Path, table: str) -> bool:
    # 中文说明
    # 检查 ``sqlite_master`` 中是否存在指定表。若磁盘上不存在注册表，则返回 False。
    """Probe ``sqlite_master`` for a table. Returns False when the registry
    is missing on disk."""
    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return False
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        return row is not None
    finally:
        db.close()


def _existing_prediction_hashes(case_dir: Path) -> set[str] | None:
    # 中文说明
    # 返回磁盘上实际存在 Parquet 文件的预测哈希；若应跳过筛选，返回 None。
    #
    # 只有预测目录本身不存在时，才返回 None（不筛选）。若目录存在但没有有效文件，则返回空集合（筛除全部条目）。
    """Return prediction hashes that have physical parquet files, or None to skip filtering.

    Returns None only when the predictions directory doesn't exist (no filtering).
    Returns empty set when the directory exists but has no valid files (filters everything out).
    """
    pred_base = _run_log_dir(case_dir) / "predictions"
    if not pred_base.exists():
        return None
    return {d.name for d in pred_base.iterdir() if (d / "predictions.parquet").exists()}


def _query_table(
    case_dir: Path,
    query: str,
    params: tuple = (),
):
    # 中文说明
    # 执行查询并返回 Polars DataFrame。
    """Execute a query and return a Polars DataFrame."""
    import polars as pl

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(query, params).fetchall()
        if not rows:
            return pl.DataFrame()
        return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
    finally:
        db.close()


def load_training_runs(
    case_study: str,
    *,
    family: str | None = None,
    label: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 加载训练运行，可按模型族、标签或两者同时筛选。
    """Load training runs, optionally filtered by family and/or label."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM training_runs"
    conditions = []
    params: list[str] = []
    if family:
        conditions.append("family = ?")
        params.append(family)
    if label:
        conditions.append("label = ?")
        params.append(label)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_prediction_sets(
    case_study: str,
    *,
    training_hash: str | None = None,
    split: str | None = None,
    current_execution_only: bool = False,
    case_dir: Path | None = None,
):
    # 中文说明
    # 加载预测集，可选择仅保留属于当前训练执行的记录。
    """Load prediction sets, optionally filtered to the current training execution."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    if current_execution_only:
        query = (
            "SELECT p.* FROM prediction_sets p "
            "JOIN training_runs t ON t.training_hash = p.training_hash"
        )
        prefix = "p."
    else:
        query = "SELECT * FROM prediction_sets"
        prefix = ""
    conditions = []
    params: list[str] = []
    if training_hash:
        conditions.append(f"{prefix}training_hash = ?")
        params.append(training_hash)
    if split:
        conditions.append(f"{prefix}split = ?")
        params.append(split)
    if current_execution_only:
        conditions.append("p.created_at >= COALESCE(t.started_at, t.created_at)")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += f" ORDER BY {prefix}created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_prediction_metrics(
    case_study: str,
    *,
    prediction_hash: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 加载宽格式的预测指标，可附加筛选条件。
    """Load prediction metrics (wide format), optionally filtered."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM prediction_metrics"
    conditions = []
    params: list[str] = []
    if prediction_hash:
        conditions.append("prediction_hash = ?")
        params.append(prediction_hash)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    return _query_table(case_dir, query, tuple(params))


def load_backtest_runs(
    case_study: str,
    *,
    prediction_hash: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 加载回测运行，可按 prediction_hash 筛选。
    """Load backtest runs, optionally filtered by prediction_hash."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM backtest_runs"
    params: list[str] = []
    if prediction_hash:
        query += " WHERE prediction_hash = ?"
        params.append(prediction_hash)
    query += " ORDER BY created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_backtest_metrics(
    case_study: str,
    *,
    backtest_hash: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 加载宽格式的回测指标，可附加筛选条件。
    #
    # 若持久化的 ``cohort_metrics`` 表中有匹配的候选组记录（cohort_type='family'，leader_hash=backtest_hash），就用其中基于有效秩（ER）的值覆盖选择偏差列（``dsr``、``dsr_pvalue``、``expected_max_sharpe``、``min_trl_periods``、``pbo``、``reality_check_*``、``k_variants``、``leader_min_trl``）。如果某一行不是任何（阶段，标签，模型族）组的领先者，则沿用底层 ``backtest_metrics`` 的值，通常为 NULL。
    """Load backtest metrics (wide format), optionally filtered.

    Selection-bias columns (``dsr``, ``dsr_pvalue``, ``expected_max_sharpe``,
    ``min_trl_periods``, ``pbo``, ``reality_check_*``, ``k_variants``,
    ``leader_min_trl``) are overridden with the effective-rank (ER) values
    from the persisted ``cohort_metrics`` table (cohort_type='family',
    leader_hash=backtest_hash) when a matching cohort row exists. Rows that
    are not the leader of any (stage, label, family) cohort retain the
    underlying ``backtest_metrics`` values (typically NULL).
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM backtest_metrics"
    conditions = []
    params: list[str] = []
    if backtest_hash:
        conditions.append("backtest_hash = ?")
        params.append(backtest_hash)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return df

    # 左连接 cohort_metrics（cohort_type='family'），若存在有效秩 ER 结果，就覆盖选择偏差列。
    hashes = df["backtest_hash"].to_list()
    overrides = {
        "dsr": "_cm_dsr",
        "dsr_pvalue": "_cm_dsr_pvalue",
        "expected_max_sharpe": "_cm_expected_max_sharpe",
        "min_trl_periods": "_cm_min_trl_periods",
        "k_variants": "_cm_k_variants",
        "leader_min_trl": "_cm_leader_min_trl",
        "pbo": "_cm_pbo",
        "pbo_n_combinations": "_cm_pbo_n_combinations",
        "pbo_median_oos_rank": "_cm_pbo_median_oos_rank",
        "pbo_mean_degradation": "_cm_pbo_mean_degradation",
        "pbo_n_folds": "_cm_pbo_n_folds",
        "reality_check_pvalue": "_cm_reality_check_pvalue",
        "reality_check_statistic": "_cm_reality_check_statistic",
        "reality_check_k": "_cm_reality_check_k",
    }

    def _ensure_legacy_columns(out: pl.DataFrame) -> pl.DataFrame:
        # 中文说明
        # H 阶段之后，backtest_metrics 删去了旧选择偏差列。若消费方按这些名称读取行（例如 ``full["dsr"]``），缺列会导致 KeyError。将这些列作为可为空的 Float64 补上，调用方即可读到 ``None``。
        """Post-Phase-H: backtest_metrics dropped the legacy selection-
        bias columns. If a consumer indexes the row by these names
        (e.g., ``full["dsr"]``), missing columns raise KeyError. Add
        them as null Float64 so consumers see ``None`` instead.
        """
        missing = [c for c in overrides if c not in out.columns]
        if missing:
            out = out.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing])
        return out

    # 迁移前的注册表完全没有这张表，一些案例从未回填 cohort_metrics。查询 sqlite_master 可将缺表与下游 SQL 语法错误或磁盘 I/O 错误区分开。原先直接捕获 ``OperationalError`` 的范围过宽，会吞掉所有 SQLite 异常，包括拼写错误、锁冲突，以及本函数现在已经用分块规避的 IN 参数数目超限。
    if not _table_exists(case_dir, "cohort_metrics"):
        return _ensure_legacy_columns(df)

    # 当两个模型族候选组共享一个 leader_hash 时（见下方警告分支），用 ORDER BY 保证去重结果可复现。否则 SQLite 不保证行序，`unique(keep=
    # 'first')` 保留下来的 ER 值可能每次不同。SELECT 时携带 stage/label/family，使用 _cm_ 别名并在联结前删除，可让警告指出最终保留的是哪个候选组的记录。
    cm_query_template = """
        SELECT leader_hash,
               stage                  AS _cm_stage,
               label                  AS _cm_label,
               family                 AS _cm_family,
               dsr_er                 AS _cm_dsr,
               dsr_er_pvalue          AS _cm_dsr_pvalue,
               expected_max_sharpe_er AS _cm_expected_max_sharpe,
               min_trl_periods_er     AS _cm_min_trl_periods,
               k_variants             AS _cm_k_variants,
               leader_min_trl         AS _cm_leader_min_trl,
               pbo                    AS _cm_pbo,
               pbo_n_combinations     AS _cm_pbo_n_combinations,
               pbo_median_oos_rank    AS _cm_pbo_median_oos_rank,
               pbo_mean_degradation   AS _cm_pbo_mean_degradation,
               pbo_n_folds            AS _cm_pbo_n_folds,
               reality_check_pvalue   AS _cm_reality_check_pvalue,
               reality_check_statistic AS _cm_reality_check_statistic,
               reality_check_k        AS _cm_reality_check_k
          FROM cohort_metrics
         WHERE cohort_type = 'family'
           AND leader_hash IN ({placeholders})
         ORDER BY stage, label, family
    """
    cm_frames: list[pl.DataFrame] = []
    for start in range(0, len(hashes), _IN_CLAUSE_CHUNK):
        chunk = hashes[start : start + _IN_CLAUSE_CHUNK]
        placeholders = ",".join("?" for _ in chunk)
        chunk_df = _query_table(
            case_dir, cm_query_template.format(placeholders=placeholders), tuple(chunk)
        )
        if not chunk_df.is_empty():
            cm_frames.append(chunk_df)
    if not cm_frames:
        return _ensure_legacy_columns(df)
    cm_df = pl.concat(cm_frames, how="vertical_relaxed")

    # 检查 cohort_metrics 中重复的 leader_hash 行。唯一索引覆盖 (cohort_type, stage, label, family)，因此同一个 backtest_hash 可能在两个不同的模型族候选组里都是领先者。直接 LEFT JOIN 会使 backtest_metrics 的一行展开成多行。这里会检测并警告，只保留第一次出现的记录，使联结后行数与原表严格相同。
    if cm_df["leader_hash"].n_unique() < cm_df.height:
        dupe_hashes = (
            cm_df.group_by("leader_hash")
            .agg(pl.len().alias("n"))
            .filter(pl.col("n") > 1)["leader_hash"]
            .to_list()
        )
        # 分块 SQL 中的 ORDER BY stage, label, family 与这里的最终排序共同保证 `unique(keep='first')` 在各次运行中一致。否则 SQLite 的行序不固定，同一领先者哈希出现多次时，最终留下的 ER 值就会悄然变化。
        cm_df = cm_df.sort(["leader_hash", "_cm_stage", "_cm_label", "_cm_family"])
        cm_df = cm_df.unique(subset=["leader_hash"], keep="first")
        kept = (
            cm_df.filter(pl.col("leader_hash").is_in(dupe_hashes))
            .select(
                pl.col("leader_hash"),
                pl.col("_cm_stage").alias("stage"),
                pl.col("_cm_label").alias("label"),
                pl.col("_cm_family").alias("family"),
            )
            .head(5)
            .to_dicts()
        )
        logger.warning(
            "cohort_metrics has duplicate family-cohort leader_hash rows for %s "
            "(n=%d); keeping first by ORDER BY stage, label, family. "
            "Kept (first 5): %s",
            case_study,
            len(dupe_hashes),
            kept,
        )

    # 删除用于辅助的 stage/label/family 列。它们只用于确保去重确定，以及在上述警告中说明保留了哪条记录。
    cm_df = cm_df.drop(["_cm_stage", "_cm_label", "_cm_family"])

    df = df.join(cm_df, left_on="backtest_hash", right_on="leader_hash", how="left")
    exprs = []
    for base, cm_col in overrides.items():
        if cm_col not in df.columns:
            continue
        if base in df.columns:
            # 当两侧的列都存在时（H 阶段之前的注册表），用 coalesce 逐行取值。若该行是模型族候选组的领先者，优先采用该组的指标值；其余行沿用 backtest_metrics 的值。
            exprs.append(pl.coalesce(pl.col(cm_col), pl.col(base)).alias(base))
        else:
            # H 阶段之后，backtest_metrics 已没有旧列；为 cohort_metrics 中的值赋予原基础列名，保持现有调用方能够工作。
            exprs.append(pl.col(cm_col).alias(base))
    if exprs:
        df = df.with_columns(exprs)
    drop_cols = [c for c in overrides.values() if c in df.columns]
    if drop_cols:
        df = df.drop(drop_cols)
    return _ensure_legacy_columns(df)


def load_backtest_fold_metrics(
    case_study: str,
    *,
    backtest_hash: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 从 `backtest_fold_metrics` 加载各折回测指标。
    #
    # 按折给出宽格式明细，包括夏普比率、索提诺比率、最大回撤、年化收益和卡尔玛比率，以及 95% 置信区间和自助抽样元数据。可按 backtest_hash 筛选，提取单个排名第 1 策略谱系。
    """Load per-fold backtest metrics from `backtest_fold_metrics`.

    Wide-format fold-level breakdown (Sharpe, Sortino, max DD, ann return,
    Calmar with 95% CIs and bootstrap metadata). Filter by backtest_hash to
    pull a single rank-1 lineage.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM backtest_fold_metrics"
    conditions = []
    params: list[str] = []
    if backtest_hash:
        conditions.append("backtest_hash = ?")
        params.append(backtest_hash)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY fold_id"

    return _query_table(case_dir, query, tuple(params))


# ---------------------------------------------------------------------------
# 跨案例查询
# ---------------------------------------------------------------------------


def load_all_training_runs():
    # 中文说明
    # 加载所有案例的训练运行。
    """Load training runs from all case studies."""
    import polars as pl

    from utils.paths import REPO_ROOT

    cs_dir = REPO_ROOT / "case_studies"
    frames = []
    for d in sorted(cs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        db_path = _registry_db_path(d)
        if not db_path.exists():
            continue
        df = _query_table(d, "SELECT * FROM training_runs")
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(d.name).alias("case_study")))
    return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()


def load_all_prediction_metrics():
    # 中文说明
    # 加载所有案例的预测指标。
    """Load prediction metrics from all case studies."""
    import polars as pl

    from utils.paths import REPO_ROOT

    cs_dir = REPO_ROOT / "case_studies"
    frames = []
    for d in sorted(cs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        db_path = _registry_db_path(d)
        if not db_path.exists():
            continue
        df = _query_table(d, "SELECT * FROM prediction_metrics")
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(d.name).alias("case_study")))
    return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()


# ---------------------------------------------------------------------------
# 回测相关查询
# ---------------------------------------------------------------------------


def _spans_identity_generations(case_dir: Path) -> bool:
    # 中文说明
    # ``training_runs`` 持有多个标识世代的记录时，返回 True。
    #
    # ``identity_version`` 为 NULL 也代表一个世代：在该字段引入前写入的行就是这种情况。若存储中完全没有这一列，同样视为单一世代。无论是哪一个世代，只要仅有一个，查询就不可能跨世代选择。
    """True when ``training_runs`` holds rows from more than one identity generation.

    A NULL ``identity_version`` is a generation, not an absence: it is what a row written
    before the field existed carries. So is a store with no such column at all. One
    generation, whichever it is, is not something a query can select across.
    """
    try:
        versions = _query_table(case_dir, "SELECT DISTINCT identity_version FROM training_runs", ())
    except sqlite3.OperationalError:
        return False
    return versions.height > 1


def load_prediction_index(
    case_study: str,
    *,
    label: str | None = None,
    split: str | None = None,
    family: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 联结 training_runs、prediction_sets 以及 IC 指标，加载预测索引。
    #
    # 返回数据框，列为：
    #     prediction_hash, training_hash, family, config_name, label,
    #     split, checkpoint_value, source, ic_mean, predictions_path
    #
    # ``source`` 列遵循 ``{family}/{split}/{config_name}`` 这一命名约定。
    """Load a prediction index joining training_runs, prediction_sets, and IC metrics.

    Returns a DataFrame with columns:
        prediction_hash, training_hash, family, config_name, label,
        split, checkpoint_value, source, ic_mean, predictions_path

    The ``source`` column follows the convention ``{family}/{split}/{config_name}``.
    """
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        # 显示文字：未找到“`{case_study}`”的模型注册表。
        print(f"\n  No model registry found for '{case_study}'.")
        # 显示文字：请先运行模型笔记本，生成预测：
        print("  Run a model notebook first to generate predictions:")
        # 显示文字：运行命令：uv run python case_studies/`{case_study}`/06_linear.py
        print(f"    uv run python case_studies/{case_study}/06_linear.py\n")
        return pl.DataFrame()

    query = """
        SELECT
            p.prediction_hash,
            p.training_hash,
            t.family,
            t.config_name,
            t.label,
            p.split,
            p.checkpoint_value,
            m.ic_mean
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        LEFT JOIN prediction_metrics m
            ON p.prediction_hash = m.prediction_hash
    """
    conditions = []
    params: list[str | int] = []
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family", for_backtest=True)
    # 注册表可能同时保存重建前后的旧、新记录。在两个世代间选择，就会比较按不同标识规则拟合的模型，因此回测只能读取当前世代。旧行写入时尚无此字段，值为 NULL。
    #
    # 仅当实际包含多个世代时才应用此限制。检查本就为防止*跨*世代选择，单世代存储无此问题。无条件筛选曾使所有早于该字段的注册表变为空表，包括 CI 预填充的测试夹具，其 training_runs 连 identity_version 列都没有。结果三个原本通过的案例任务在模型阶段之后回测时报告“未找到预测”。
    if _spans_identity_generations(case_dir):
        conditions.append("t.identity_version = ?")
        params.append(IDENTITY_VERSION)
    if label:
        conditions.append("t.label = ?")
        params.append(label)
    if split and split != "all":
        conditions.append("p.split = ?")
        params.append(split)
    if family:
        conditions.append("t.family = ?")
        params.append(family)
    if exclude_clause:
        conditions.append(exclude_clause.removeprefix(" AND "))
        params.extend(exclude_params)
    # 若任何一个折的预测为常数（IC 为 NULL），就排除整个预测集，使其不会进入回测扫描。见 degenerate_prediction_sql()。
    conditions.append(degenerate_prediction_sql("p.prediction_hash").removeprefix(" AND "))
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY m.ic_mean DESC NULLS LAST"

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    # 构造来源字符串：{family}/{split}/{config_name}。
    df = df.with_columns(
        (
            pl.col("family") + pl.lit("/") + pl.col("split") + pl.lit("/") + pl.col("config_name")
        ).alias("source"),
    )

    # 添加 predictions_path，仅保留在磁盘上实际有文件的记录。预填充注册表可能只有生产环境的哈希而没有相应的 Parquet 文件；CI 中实际运行的模型会创建同时具备真实文件的新记录。
    pred_base = _run_log_dir(case_dir) / "predictions"
    df = df.with_columns(
        (
            pl.lit(str(pred_base))
            + pl.lit("/")
            + pl.col("prediction_hash")
            + pl.lit("/predictions.parquet")
        ).alias("predictions_path"),
    )
    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    return df


# ---------------------------------------------------------------------------
# 规格文件读写
# ---------------------------------------------------------------------------


def read_training_spec(
    case_study: str,
    training_hash: str,
    *,
    case_dir: Path | None = None,
) -> dict:
    # 中文说明
    # 读取一次训练运行的 spec.json。
    """Read the spec.json for a training run."""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _training_dir(case_dir, training_hash) / "spec.json"
    if not path.exists():
        # 对已迁移的条目，必要时回退为读取 config.json。
        path = _training_dir(case_dir, training_hash) / "config.json"
        config = json.loads(path.read_text())
        return config.get("spec", config)
    return json.loads(path.read_text())


def read_backtest_spec(
    case_study: str,
    backtest_hash: str,
    *,
    case_dir: Path | None = None,
) -> dict:
    # 中文说明
    # 读取一次回测运行的 spec.json。
    """Read the spec.json for a backtest run."""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _backtest_dir(case_dir, backtest_hash) / "spec.json"
    if not path.exists():
        path = _backtest_dir(case_dir, backtest_hash) / "config.json"
        config = json.loads(path.read_text())
        return config.get("spec", config)
    return json.loads(path.read_text())


def read_predictions(
    case_study: str,
    prediction_hash: str,
    *,
    case_dir: Path | None = None,
):
    # 中文说明
    # 读取一个预测集的 predictions.parquet。
    """Read predictions.parquet for a prediction set."""
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _prediction_dir(case_dir, prediction_hash) / "predictions.parquet"
    df = pl.read_parquet(path)
    # 将旧版列名统一为标准数据模式的名称。
    renames = {}
    if "actual" in df.columns and "y_true" not in df.columns:
        renames["actual"] = "y_true"
    if "prediction" in df.columns and "y_score" not in df.columns:
        renames["prediction"] = "y_score"
    if "fold" in df.columns and "fold_id" not in df.columns:
        renames["fold"] = "fold_id"
    if renames:
        df = df.rename(renames)
    # 无时区决策时间列与具有 UTC 时区的列代表相同的实际时刻，因此给前者补上时区标记，不作时刻换算。这样，在写入器加入 `_timestamps_as_utc` 之前和之后生成的产物仍可互相联结。`widen_dates` 处理 `pl.Date` 列的同类问题：此列本身没有时区，前述无时区分支无法解决；扩宽类型会改变 `value_digest`，因此只在读取时处理。
    return _timestamps_as_utc(df, widen_dates=True)


# ---------------------------------------------------------------------------
# 文件系统辅助函数（公开接口）
# ---------------------------------------------------------------------------


def training_dir(case_study: str, training_hash: str, *, case_dir: Path | None = None) -> Path:
    # 中文说明
    # 获取指定训练运行的文件系统目录。
    """Get the filesystem directory for a training run."""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _training_dir(case_dir, training_hash)


def prediction_dir(case_study: str, prediction_hash: str, *, case_dir: Path | None = None) -> Path:
    # 中文说明
    # 获取指定预测集的文件系统目录。
    """Get the filesystem directory for a prediction set."""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _prediction_dir(case_dir, prediction_hash)


def backtest_dir(case_study: str, backtest_hash: str, *, case_dir: Path | None = None) -> Path:
    # 中文说明
    # 获取指定回测运行的文件系统目录。
    """Get the filesystem directory for a backtest run."""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _backtest_dir(case_dir, backtest_hash)


def load_existing_backtest_hashes(
    case_study: str,
    *,
    stage: str | None = None,
    case_dir: Path | None = None,
) -> set[str]:
    # 中文说明
    # 返回已登记的回测哈希，可按阶段筛选。
    """Return registered backtest hashes, optionally filtered by stage."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return set()

    query = "SELECT backtest_hash FROM backtest_runs"
    params: tuple[str, ...] = ()
    if stage is not None:
        query += " WHERE stage = ?"
        params = (stage,)

    db = sqlite3.connect(str(db_path))
    try:
        rows = db.execute(query, params).fetchall()
    finally:
        db.close()

    return {row[0] for row in rows}


# ---------------------------------------------------------------------------
# 来源字符串辅助函数
# ---------------------------------------------------------------------------


def model_source(family: str, config_name: str | None) -> str:
    # 中文说明
    # 标准来源标识符：``{family}/{config_name}``。
    #
    # 只有此函数负责生成来源字符串，注册流程、回测加载与结果 JSON 都使用它。
    """Canonical source identifier: ``{family}/{config_name}``.

    This is the ONE function that produces source strings.
    Used by registration, backtest loading, and results JSON.
    """
    if config_name:
        return f"{family}/{config_name}"
    return family


# ---------------------------------------------------------------------------
# 跨层级查询
# ---------------------------------------------------------------------------


# resolve_best_predictions() 输出使用的标准数据模式。未匹配到行时也返回列结构固定的空数据框，使下游 `.select("source", ...)` 能显示“（没有匹配行）”，而不会抛出带有“valid columns: []”的晦涩 ColumnNotFoundError。
_BEST_PREDICTIONS_SCHEMA: dict[str, pl.DataType] = {
    "prediction_hash": pl.Utf8,
    "training_hash": pl.Utf8,
    "family": pl.Utf8,
    "config_name": pl.Utf8,
    "label": pl.Utf8,
    "split": pl.Utf8,
    "checkpoint_value": pl.Float64,
    "sharpe": pl.Float64,
    "source": pl.Utf8,
    "predictions_path": pl.Utf8,
}


def _finalize_predictions_frame(df: pl.DataFrame, case_study: str, case_dir: Path):
    # 中文说明
    # ``resolve_best_predictions`` 的两条覆盖窗口路径共用的末尾处理步骤。
    #
    # 去掉指定排除的模型族，附上 ``source``/``predictions_path``，仅保留磁盘上实际有 Parquet 文件的预测集。直接返回处理后的表（仍可能为空）；固定模式的空表哨兵由调用方自行应用。
    """Shared tail for ``resolve_best_predictions``'s two coverage-window paths.

    Drops excluded families, attaches ``source``/``predictions_path``, and keeps only
    prediction sets with a physical parquet on disk. Returns the frame unchanged (still
    possibly empty) rather than the caller's schema-stable empty sentinel; callers apply
    that sentinel themselves.
    """
    import polars as pl

    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    df = df.with_columns(
        (pl.col("family") + pl.lit("/") + pl.col("config_name").fill_null(pl.lit("default"))).alias(
            "source"
        ),
    )

    pred_base = _run_log_dir(case_dir) / "predictions"
    df = df.with_columns(
        (
            pl.lit(str(pred_base))
            + pl.lit("/")
            + pl.col("prediction_hash")
            + pl.lit("/predictions.parquet")
        ).alias("predictions_path"),
    )
    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    return df


def _canonical_family_coverage_bar(
    case_study: str,
    label: str,
    split: str,
    case_dir: Path,
    prediction_hashes: set[str] | None = None,
) -> dict[str, int]:
    # 中文说明
    # 在合格预测候选集内，按模型族求窗口内的最大覆盖量。
    #
    # 资格门槛要按整个模型族的最佳覆盖确定。如果先按阶段筛选，只在恰好于该阶段有回测的行中求最大值，那么当族内覆盖完整的预测从未在该阶段回测时，门槛就会降低，使覆盖不全的预测也能合格。原始路径用 ``full_coverage_prediction_sql`` 防止此事：其 ``MAX(ic_n_days)`` 子查询会遍历 ``(split, family, label)`` 的全部合格成员，没有阶段限制。显式传入不可变候选集则是有意设定的资格边界，边界外已淘汰的标识不能决定比较门槛。
    #
    # 还要求存在 ``prediction_metrics`` 行，与原始路径的隐含条件一致（``full_coverage_prediction_sql`` 会联结 ``pm``）。从未算过指标的预测集无权决定其他候选必须达到的门槛。
    """Max in-window coverage per family over the eligible prediction population.

    The eligibility bar has to be the family's best coverage, not the best among the
    rows that happen to carry a backtest at the stage being resolved. Taking the max
    after a stage filter lowers the bar whenever the family's full-coverage prediction
    was never backtested at that stage, and a partial-coverage prediction then
    qualifies - which is exactly what ``full_coverage_prediction_sql`` prevents on the
    raw path, where the ``MAX(ic_n_days)`` subquery ranges over all eligible members
    of ``(split, family, label)`` with no stage restriction. An explicit immutable
    population is a deliberate eligibility boundary, so retired identities outside
    it do not set the comparison bar.

    Requires a ``prediction_metrics`` row, matching the raw path's implicit
    requirement (``full_coverage_prediction_sql`` joins ``pm``): a prediction set
    whose metrics were never computed can't set the bar other candidates must meet.
    """
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")
    query = f"""
        SELECT p.prediction_hash, t.family
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          AND p.split = ?
          {exclude_clause}
          {degenerate_clause}
    """
    universe = _query_table(case_dir, query, tuple([label, split] + exclude_params))
    bar: dict[str, int] = {}
    if universe.is_empty():
        return bar
    if prediction_hashes is not None:
        universe = universe.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if universe.is_empty():
            return bar
    for prediction_hash, family in universe.select("prediction_hash", "family").iter_rows():
        days = canonical_coverage_days(case_study, label, split, prediction_hash, case_dir)
        if days is None:
            continue
        if days > bar.get(family, -1):
            bar[family] = days
    return bar


_UNIVERSE_JSON_PATH = "$.strategy.signal.universe_filter"


def _universe_filter_clause(universe_filter: str | None) -> tuple[str, list[str]]:
    # 中文说明
    # 生成将参与排名的回测限制在一个标的池内的条件及相应绑定参数。
    #
    # ``None`` 表示排名不限制标的池。若注册表只有一个池，这样合理；若有两个池则会失真。``per_prediction`` 对每个预测的所有回测取 ``MAX(sharpe)``，混合注册表会按该预测在不同池中的最佳表现排名，只扫过一个池的预测也会与两个池都扫过的候选比较。
    #
    # ``"full"`` 表示不受限制的标的池，有两种规格表示方式。参数扫描笔记本仅在真正施加筛选时才设置 ``signal.universe_filter``，见 ``14_backtest`` 中的 ``if universe is not None`` 条件；在引入标的池这一维度之前登记的行也都没有该键，因此 ``json_extract`` 对这些行返回 SQL NULL。另一方面，sp500_options 的成本级联流程会在梯级 1 和梯级 2 的行中写入字符串 ``"full"``。``COALESCE`` 将两者解释为同一个标的池，``BacktestExplorer.best`` 也早已用这种形式表达这个条件。
    #
    # 接受 ``"none"`` 作为 ``"full"`` 的另一种写法，因为 ``get_universe_filters_for`` 会把两者规范为同一值。
    """Restrict the backtests a ranking reads to one universe, and the parameters to bind.

    ``None`` leaves the ranking unscoped. That is right for a registry holding one
    universe and wrong for one holding two: ``per_prediction`` takes ``MAX(sharpe)``
    over every backtest of a prediction, so a mixed registry ranks each prediction on
    whichever universe scored it higher, and a prediction swept on only one of them is
    ranked against peers swept on both.

    ``"full"`` is the unrestricted universe and two different specs mean it. The sweep
    notebooks set ``signal.universe_filter`` only when a filter applies - see the
    ``if universe is not None`` guard in ``14_backtest`` - and every row registered
    before the universe axis existed carries no key either, so ``json_extract`` returns
    SQL NULL for them; the sp500_options cost cascade writes the string ``"full"`` on
    its rung-1 and rung-2 rows. ``COALESCE`` reads both as the same universe, which is
    the form ``BacktestExplorer.best`` already uses for this predicate.

    ``"none"`` is accepted as a spelling of ``"full"`` because
    ``get_universe_filters_for`` normalizes the two together.
    """
    if not universe_filter:
        return "", []
    name = str(universe_filter).strip()
    if name.lower() in ("full", "none"):
        name = "full"
    return (
        f"AND COALESCE(json_extract(b.spec_json, '{_UNIVERSE_JSON_PATH}'), 'full') = ?",
        [name],
    )


def _resolve_best_predictions_canonical(
    case_study: str,
    label: str,
    *,
    split: str | None,
    top_n: int,
    stage: str,
    chapter_filter: str | None,
    universe_filter: str | None,
    case_dir: Path | None,
    checkpoints_per_config: int,
    prediction_hashes: set[str] | None,
    backtest_hashes: set[str] | None = None,
):
    # 中文说明
    # ``resolve_best_predictions(coverage_window="canonical")``.
    #
    # 改用 ``canonical_coverage_days`` 重新排名。它从各预测的 Parquet 文件重新计算标准窗口内的日期数，替代 SQL 中基于已存 ``ic_n_days`` 的 ``full_coverage_prediction_sql`` 比较。必须显式提供 ``split``，因为标准窗口按 ``(case_study, label, split)`` 确定。
    """``resolve_best_predictions(coverage_window="canonical")``.

    Re-ranks using ``canonical_coverage_days`` (in-canonical-window day counts recomputed
    from each prediction's parquet) in place of the SQL-embedded
    ``full_coverage_prediction_sql`` comparison on stored ``ic_n_days``. Requires
    an explicit ``split`` — the canonical window is per ``(case_study, label, split)``.
    """
    import polars as pl

    if not split:
        raise ValueError("coverage_window='canonical' requires an explicit split")

    if case_dir is None:
        case_dir = _case_dir(case_study)
    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    stage_clause, stage_params = _stage_filter_clause(stage, chapter_filter)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")

    backtest_cte = ""
    backtest_clause = ""
    params: list[str] = []
    if backtest_hashes is not None:
        backtest_cte = "WITH backtest_members(backtest_hash) AS (SELECT value FROM json_each(?))"
        backtest_clause = "AND b.backtest_hash IN (SELECT backtest_hash FROM backtest_members)"
        params.append(json.dumps(sorted(backtest_hashes)))
    params += [label] + stage_params + exclude_params + [split]
    universe_clause, universe_params = _universe_filter_clause(universe_filter)
    params.extend(universe_params)

    # per_prediction 与原始路径的结构相同，仅移除 full_coverage_prediction_sql。下方用 Python 计算的 canonical_coverage_days 代替这项比较。
    query = f"""
        {backtest_cte}
        SELECT
            p.prediction_hash,
            p.training_hash,
            p.split,
            p.checkpoint_value,
            t.family,
            t.config_name,
            t.label,
            MAX(bm.sharpe) AS sharpe
        FROM backtest_metrics bm
        JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          {stage_clause}
          {exclude_clause}
          {degenerate_clause}
          AND p.split = ?
          {universe_clause}
          {backtest_clause}
        GROUP BY p.prediction_hash
    """
    per_prediction = _query_table(case_dir, query, tuple(params))
    if per_prediction.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    if prediction_hashes is not None:
        per_prediction = per_prediction.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if per_prediction.is_empty():
            return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    in_window = {
        h: canonical_coverage_days(case_study, label, split, h, case_dir)
        for h in per_prediction["prediction_hash"].unique().to_list()
    }
    bar = _canonical_family_coverage_bar(
        case_study,
        label,
        split,
        case_dir,
        prediction_hashes=prediction_hashes,
    )
    per_prediction = per_prediction.with_columns(
        pl.col("prediction_hash").replace_strict(in_window, default=None).alias("_in_window_days"),
        pl.col("family").replace_strict(bar, default=None).alias("_family_bar"),
    ).filter(pl.col("_in_window_days").is_not_null())
    if per_prediction.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    per_prediction = per_prediction.filter(pl.col("_in_window_days") == pl.col("_family_bar")).drop(
        "_in_window_days", "_family_bar"
    )

    cap = top_n_cap(top_n)
    top_cfgs = (
        per_prediction.group_by(["family", "config_name"])
        .agg(pl.col("sharpe").max().alias("_best"))
        .sort("_best", descending=True)
    )
    if cap is not None:
        top_cfgs = top_cfgs.head(cap)
    top_cfgs = top_cfgs.select(["family", "config_name"])
    ranked = (
        # `nulls_equal` 对应原始路径的 `pp.config_name IS tc.config_name`（见 `_resolve_best_predictions`）。`config_name` 可为空，group_by 会生成一个空值组，而默认内连接会丢掉该组所有行，即便它拥有最高夏普比率，也会使这个模型族悄然从排名中消失。
        per_prediction.join(top_cfgs, on=["family", "config_name"], how="inner", nulls_equal=True)
        .sort(["sharpe", "checkpoint_value"], descending=[True, True])
        .with_columns(pl.int_range(pl.len()).over(["family", "config_name"]).alias("_rn"))
        .filter(pl.col("_rn") < max(1, int(checkpoints_per_config)))
        .drop("_rn")
        .sort("sharpe", descending=True)
    )
    df = ranked.select(
        "prediction_hash",
        "training_hash",
        "family",
        "config_name",
        "label",
        "split",
        "checkpoint_value",
        "sharpe",
    )
    df = _finalize_predictions_frame(df, case_study, case_dir)
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    return df


def resolve_best_predictions(
    case_study: str,
    label: str,
    *,
    split: str | None,
    top_n: int = 10,
    stage: str = "signal",
    chapter_filter: str | None = None,
    universe_filter: str | None = None,
    case_dir: Path | None = None,
    checkpoints_per_config: int = 1,
    coverage_window: str = "raw",
    prediction_hashes: set[str] | None = None,
    backtest_hashes: set[str] | None = None,
):
    # 中文说明
    # 返回指定阶段按回测夏普比率排名前 N 的预测哈希。
    #
    # 依次联结 backtest_metrics（夏普比率）→ backtest_runs → prediction_sets → training_runs，按 ``stage`` 列筛选。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识。
    # label : str
    #     筛选训练运行的标签。
    # split : str 或 None
    #     必填。跟踪章节流程（配置／成本／风险）中策略的谱系时用“validation”，进行真正的样本外评估时用“holdout”。只有有意混合分区的跨分区审计，才传入 ``None``。混合分区会在验证预测之前悄然选中留出预测，使章节正文中配置、成本或风险的行出现 NULL。
    # top_n : int
    #     返回前多少个不同的模型配置，单位为独立的 ``(family, config_name)``。若 ``checkpoints_per_config > 1``，结果表行数会多于 ``top_n``。
    # stage : str
    #     目标流水线阶段，例如“signal”、“allocation”。
    # chapter_filter : str，可选
    #     按章节筛选，例如“ch16”，内部会转换成阶段。
    # universe_filter : str，可选
    #     仅用声明属于该标的池的回测对预测进行排名。默认 ``None`` 对所有回测排名；若案例扫描了多个池，这会混合不同标的池。``"full"`` 选取未声明筛选器的行，见 ``_universe_filter_clause``。
    # case_dir : Path，可选
    #     覆盖案例目录。
    # checkpoints_per_config : int
    #     各入围配置可贡献多少个检查点，按最佳在前排序。
    # coverage_window : str
    #     “raw”（默认）通过 ``full_coverage_prediction_sql`` 比较已保存的 ``ic_n_days``，现有调用方行为照旧。“canonical”从各预测集自己的 Parquet 文件重新计算覆盖范围，并限制于 ``canonical_window(case_study, label, split)``。如果预测集写于标准窗口变更之前，同类候选的原始 ``ic_n_days`` 仅因窗口外日期而不同，可选此模式。必须提供 ``split``。
    # prediction_hashes : set[str]，可选
    #     对配置及检查点排名之前，先将资格范围限定为这些预测标识。
    # backtest_hashes : set[str]，可选
    #     只根据这些回测标识所对应的夏普比率对每项预测排名，通常是上一阶段发布的候选集成员。单用 ``prediction_hashes`` 无法做到这一点：注册表不可变，一个仍有效的预测即使改用入场网格或引擎配置重新扫描，也会保留已经淘汰的旧回测。若在全部历史回测中取 ``MAX(sharpe)``，配置可能根据当前结果中根本不存在的数值排名。仅限制预测无济于事，因为陈旧的回测行仍然属于有效预测。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     列为 prediction_hash、training_hash、family、config_name、source、label、split、sharpe、predictions_path。
    """Return top-N prediction hashes ranked by backtest Sharpe at a given stage.

    Joins backtest_metrics (Sharpe) -> backtest_runs -> prediction_sets ->
    training_runs. Filters by the ``stage`` column.

    Parameters
    ----------
    case_study : str
        Case study identifier.
    label : str
        Label to filter training runs by.
    split : str or None
        Required. Pass "validation" for chapter pipeline (allocation /
        cost / risk) lineage; pass "holdout" for honest out-of-sample
        evaluation; pass ``None`` only for cross-split audit queries
        where mixing is intentional. Mixing splits silently selects
        holdout predictions over validation, which produces NULL
        allocation/cost/risk rows in chapter prose.
    top_n : int
        Number of top model configs to return. The unit is a distinct
        ``(family, config_name)``, not a prediction: with
        ``checkpoints_per_config > 1`` the frame holds more than ``top_n`` rows.
    stage : str
        Pipeline stage to filter by: "signal", "allocation", etc.
    chapter_filter : str, optional
        Chapter-based filter (e.g. "ch16"). Converted to stage internally.
    universe_filter : str, optional
        Rank each prediction on the backtests declaring this universe only.
        ``None`` (the default) ranks on all of them, which mixes universes
        wherever a case study sweeps more than one. ``"full"`` selects the
        rows that declare no filter; see ``_universe_filter_clause``.
    case_dir : Path, optional
        Override case study directory.
    checkpoints_per_config : int
        How many checkpoints each advancing config contributes, best first.
    coverage_window : str
        "raw" (default): compares stored ``ic_n_days`` via
        ``full_coverage_prediction_sql`` — unchanged behavior for every existing
        caller. "canonical": recomputes coverage from each prediction set's parquet,
        bounded to ``canonical_window(case_study, label, split)``. Use when a case
        study's prediction sets predate a canonical-window change and raw
        ``ic_n_days`` differs across peers only by out-of-window dates.
        Requires ``split``.
    prediction_hashes : set[str], optional
        Restrict eligibility to these prediction identities before ranking
        configurations and checkpoints.
    backtest_hashes : set[str], optional
        Restrict the Sharpe each prediction is ranked on to these backtest
        identities - the members of the candidate set the previous stage
        published, normally. ``prediction_hashes`` cannot do this: the registry
        is immutable, so a live prediction re-swept under a changed entry grid or
        engine configuration keeps its retired backtests, and ``MAX(sharpe)``
        over all of them ranks the configuration on a number no current result
        carries. Restricting the predictions leaves that untouched, because the
        stale rows belong to predictions that are themselves still current.

    Returns
    -------
    pl.DataFrame
        Columns: prediction_hash, training_hash, family, config_name,
        source, label, split, sharpe, predictions_path
    """
    import polars as pl

    if coverage_window == "canonical":
        return _resolve_best_predictions_canonical(
            case_study,
            label,
            split=split,
            top_n=top_n,
            stage=stage,
            chapter_filter=chapter_filter,
            universe_filter=universe_filter,
            case_dir=case_dir,
            checkpoints_per_config=checkpoints_per_config,
            prediction_hashes=prediction_hashes,
            backtest_hashes=backtest_hashes,
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    # 找出前 N 个不同的模型配置，每项用其最佳的 ``checkpoints_per_config`` 个检查点代表。
    #
    # 一个模型配置（例如 latent_factors/sae）可以包含许多预测哈希，每个检查点轮次一个。如果不按配置去重，前 N 名可能被单模型的多个检查点占满，掩盖不同模型之间的差异。
    #
    # 分三个阶段处理：
    # 1. per_prediction：按 prediction_hash 取最佳夏普比率。
    # 2. top_configs：按最佳夏普比率为 (family, config_name) 排名，取前 top_n 个。
    # 3. ranked：对每个入围配置，保留其最佳的 N 个检查点。
    #
    # 优先按 stage 列筛选；对未迁移的数据库，回退到 spec_json LIKE。
    stage_clause, stage_params = _stage_filter_clause(stage, chapter_filter)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")
    population_cte = ""
    population_clause = ""
    coverage_clause = full_coverage_prediction_sql("p", "t", "pm")

    split_clause = ""
    params: list[str] = []
    if prediction_hashes is not None:
        population_cte = "population_members(prediction_hash) AS (SELECT value FROM json_each(?)),"
        population_clause = (
            "AND p.prediction_hash IN (SELECT prediction_hash FROM population_members)"
        )
        coverage_clause = full_coverage_prediction_sql(
            "p",
            "t",
            "pm",
            population_subquery="SELECT prediction_hash FROM population_members",
        )
        params.append(json.dumps(sorted(prediction_hashes)))
    backtest_cte = ""
    backtest_clause = ""
    if backtest_hashes is not None:
        # 这是第二个公用表表达式（CTE），参数也第二个绑定，因为 CTE 按这个顺序写入查询。它在回测端施加限制，与预测端筛选回答的是不同问题：只有前者能剔除仍有效预测所关联的旧扫描回测。
        backtest_cte = "backtest_members(backtest_hash) AS (SELECT value FROM json_each(?)),"
        backtest_clause = "AND b.backtest_hash IN (SELECT backtest_hash FROM backtest_members)"
        params.append(json.dumps(sorted(backtest_hashes)))
        if prediction_hashes is None:
            # 资格门槛必须随限制范围调整，否则该限制会适得其反。`full_coverage_prediction_sql` 仅保留其 `ic_n_days` 等于所在 (split, family, label) 组内最大值的行。若在所有历史标识上计算，某个已淘汰预测可能拥有更宽的已存覆盖范围，将门槛抬到指定候选集无人能达到，于是查询返回空表。限定在指定回测背后的预测上，门槛才是这些候选实际能提供的最佳水平。若调用方显式传入 `prediction_hashes`，就以它限定范围，因为这时调用方已经自行指定了候选集。
            coverage_clause = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery=(
                    "SELECT prediction_hash FROM backtest_runs "
                    "WHERE backtest_hash IN (SELECT backtest_hash FROM backtest_members)"
                ),
            )
    params.extend([label, *stage_params, *exclude_params])
    if split:
        split_clause = "AND p.split = ?"
        params.append(split)
    universe_clause, universe_params = _universe_filter_clause(universe_filter)
    params.extend(universe_params)
    cap = top_n_cap(top_n)
    params.append(str(_SQL_NO_LIMIT if cap is None else cap))
    params.append(str(max(1, int(checkpoints_per_config))))

    query = f"""
        WITH {population_cte}{backtest_cte}
        per_prediction AS (
            -- Best backtest Sharpe per prediction_hash (a prediction may have
            -- been backtested with multiple signal methods)
            SELECT
                p.prediction_hash,
                p.training_hash,
                p.split,
                p.checkpoint_value,
                t.family,
                t.config_name,
                t.label,
                MAX(bm.sharpe) AS sharpe
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE t.label = ?
              {stage_clause}
              {exclude_clause}
              {degenerate_clause}
              {coverage_clause}
              {split_clause}
              {universe_clause}
              {population_clause}
              {backtest_clause}
            GROUP BY p.prediction_hash
        ),
        top_configs AS (
            -- The advancing model configs, ranked by their best checkpoint's Sharpe
            SELECT family, config_name
            FROM per_prediction
            GROUP BY family, config_name
            ORDER BY MAX(sharpe) DESC
            LIMIT ?
        ),
        ranked AS (
            -- Rank checkpoints within each advancing config, best first
            SELECT pp.*,
                ROW_NUMBER() OVER (
                    PARTITION BY pp.family, pp.config_name
                    ORDER BY pp.sharpe DESC, pp.checkpoint_value DESC
                ) AS rn
            FROM per_prediction pp
            JOIN top_configs tc
              ON pp.family = tc.family
             AND pp.config_name IS tc.config_name
        )
        SELECT
            prediction_hash,
            training_hash,
            family,
            config_name,
            label,
            split,
            checkpoint_value,
            sharpe
        FROM ranked
        WHERE rn <= CAST(? AS INTEGER)
        ORDER BY sharpe DESC
    """

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    df = _finalize_predictions_frame(df, case_study, case_dir)
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    return df


def _resolve_best_backtest_runs_canonical(
    case_study: str,
    label: str,
    *,
    split: str | None,
    stage: str | None,
    chapter: str | None,
    top_n: int,
    case_dir: Path | None,
    prediction_hashes: set[str] | None,
):
    # 中文说明
    # ``resolve_best_backtest_runs(coverage_window="canonical")``.
    #
    # 与 ``_resolve_best_predictions_canonical`` 使用相同的替换：去除 ``full_coverage_prediction_sql``，在 Python 中改用 ``canonical_coverage_days`` 再筛选。
    """``resolve_best_backtest_runs(coverage_window="canonical")``.

    Same replacement as ``_resolve_best_predictions_canonical``: drops
    ``full_coverage_prediction_sql`` and re-filters in Python using
    ``canonical_coverage_days``.
    """
    import polars as pl

    if not split:
        raise ValueError("coverage_window='canonical' requires an explicit split")

    if case_dir is None:
        case_dir = _case_dir(case_study)
    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame()

    if stage is None and chapter:
        _chapter_to_stage = {
            "ch16": "signal",
            "ch17": "allocation",
            "ch18": "cost_sensitivity",
            "ch19": "risk_overlay",
        }
        stage = _chapter_to_stage.get(chapter, chapter)

    stage_clause, stage_params = _stage_filter_clause(stage)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")

    query = f"""
        SELECT
            b.backtest_hash,
            b.prediction_hash,
            b.spec_json,
            bm.sharpe,
            t.family,
            t.config_name
        FROM backtest_metrics bm
        JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          {exclude_clause}
          {stage_clause}
          {degenerate_clause}
          AND p.split = ?
    """
    df = _query_table(case_dir, query, tuple([label] + exclude_params + stage_params + [split]))
    if df.is_empty():
        return df
    if prediction_hashes is not None:
        df = df.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if df.is_empty():
            return df

    in_window = {
        h: canonical_coverage_days(case_study, label, split, h, case_dir)
        for h in df["prediction_hash"].unique().to_list()
    }
    bar = _canonical_family_coverage_bar(
        case_study,
        label,
        split,
        case_dir,
        prediction_hashes=prediction_hashes,
    )
    df = df.with_columns(
        pl.col("prediction_hash").replace_strict(in_window, default=None).alias("_in_window_days"),
        pl.col("family").replace_strict(bar, default=None).alias("_family_bar"),
    ).filter(pl.col("_in_window_days").is_not_null())
    if df.is_empty():
        return df
    df = df.filter(pl.col("_in_window_days") == pl.col("_family_bar")).drop(
        "_in_window_days", "_family_bar"
    )

    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    df = df.sort("sharpe", descending=True)
    cap = top_n_cap(top_n)
    if cap is not None:
        df = df.head(cap)
    return df.select("backtest_hash", "prediction_hash", "spec_json", "sharpe")


def resolve_best_backtest_runs(
    case_study: str,
    label: str,
    *,
    split: str | None,
    stage: str | None = None,
    chapter: str | None = None,
    top_n: int = 3,
    case_dir: Path | None = None,
    coverage_window: str = "raw",
    prediction_hashes: set[str] | None = None,
):
    # 中文说明
    # 返回指定阶段按夏普比率排名前 N 的回测运行。
    #
    # 第 18 章与第 19 章使用它从配置阶段找出最佳的预测与配置器组合。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识。
    # label : str
    #     用于筛选的标签。
    # split : str 或 None
    #     必填。在章节流程（成本／风险）中跟踪策略谱系时传“validation”，进行真正的样本外评估时传“holdout”；仅在有意混合分区的跨分区审计中传 ``None``。要求必填的由来见 ``resolve_best_predictions`` 中的缺陷记录。
    # stage : str，可选
    #     流水线阶段：“signal”、“allocation”、“cost_sensitivity”或“risk_overlay”。
    # chapter : str，可选
    #     **已弃用。** 旧章节标签，例如“ch17”。提供 ``stage`` 时会忽略此参数。
    # top_n : int
    #     返回排名靠前的运行数。
    # case_dir : Path，可选
    #     覆盖案例目录。
    # coverage_window : str
    #     见 ``resolve_best_predictions``。“raw”为默认，维持以往行为；“canonical”需显式提供 ``split``。
    # prediction_hashes : set[str]，可选
    #     在覆盖筛选及排名之前，将资格限定在这些预测标识内。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     列为 backtest_hash、prediction_hash、spec_json、sharpe。
    """Return top-N backtest runs at a given stage, ranked by Sharpe.

    Used by Ch18 and Ch19 to find the best prediction+allocator combos
    from the allocation stage.

    Parameters
    ----------
    case_study : str
        Case study identifier.
    label : str
        Label to filter by.
    split : str or None
        Required. Pass "validation" for chapter pipeline (cost / risk)
        lineage; pass "holdout" for honest out-of-sample evaluation;
        pass ``None`` only for cross-split audit queries where mixing
        is intentional. See ``resolve_best_predictions`` for the bug
        history that motivated making this required.
    stage : str, optional
        Pipeline stage: "signal", "allocation", "cost_sensitivity",
        "risk_overlay".
    chapter : str, optional
        **Deprecated.** Legacy chapter tag (e.g., "ch17").
        Ignored when ``stage`` is provided.
    top_n : int
        Number of top runs to return.
    case_dir : Path, optional
        Override case study directory.
    coverage_window : str
        See ``resolve_best_predictions``. "raw" (default) is unchanged behavior;
        "canonical" requires an explicit ``split``.
    prediction_hashes : set[str], optional
        Restrict eligibility to these prediction identities before coverage filtering and
        ranking.

    Returns
    -------
    pl.DataFrame
        Columns: backtest_hash, prediction_hash, spec_json, sharpe
    """
    import polars as pl

    if coverage_window == "canonical":
        return _resolve_best_backtest_runs_canonical(
            case_study,
            label,
            split=split,
            stage=stage,
            chapter=chapter,
            top_n=top_n,
            case_dir=case_dir,
            prediction_hashes=prediction_hashes,
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame()

    # 将章节映射到阶段。
    if stage is None and chapter:
        _chapter_to_stage = {
            "ch16": "signal",
            "ch17": "allocation",
            "ch18": "cost_sensitivity",
            "ch19": "risk_overlay",
        }
        stage = _chapter_to_stage.get(chapter, chapter)

    stage_clause, stage_params = _stage_filter_clause(stage)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")
    population_cte = ""
    population_clause = ""
    coverage_clause = full_coverage_prediction_sql("p", "t", "pm")

    split_clause = ""
    split_params: list[str] = []
    if split:
        split_clause = "AND p.split = ?"
        split_params = [split]

    params: list[str] = []
    if prediction_hashes is not None:
        population_cte = (
            "WITH population_members(prediction_hash) AS (SELECT value FROM json_each(?))"
        )
        population_clause = (
            "AND p.prediction_hash IN (SELECT prediction_hash FROM population_members)"
        )
        coverage_clause = full_coverage_prediction_sql(
            "p",
            "t",
            "pm",
            population_subquery="SELECT prediction_hash FROM population_members",
        )
        params.append(json.dumps(sorted(prediction_hashes)))
    cap = top_n_cap(top_n)
    params.extend(
        [
            label,
            *exclude_params,
            *stage_params,
            *split_params,
            str(_SQL_NO_LIMIT if cap is None else cap),
        ]
    )

    query = f"""
        {population_cte}
        SELECT
            b.backtest_hash,
            b.prediction_hash,
            b.spec_json,
            bm.sharpe,
            t.family,
            t.config_name
        FROM backtest_metrics bm
        JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          {exclude_clause}
          {stage_clause}
          {degenerate_clause}
          {coverage_clause}
          {split_clause}
          {population_clause}
        ORDER BY bm.sharpe DESC
        LIMIT ?
    """
    df = _query_table(
        case_dir,
        query,
        tuple(params),
    )
    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    # 仅保留有实际预测文件的条目。
    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    return df.select("backtest_hash", "prediction_hash", "spec_json", "sharpe")


def load_paired_metrics(
    case_study: str,
    *,
    challenger_hash: str | None = None,
    benchmark_kind: str | None = None,
    case_dir: Path | None = None,
):
    # 中文说明
    # 为指定案例加载 ``backtest_paired_metrics`` 行。
    #
    # 可按 ``challenger_hash`` 或 ``benchmark_kind`` 单独筛选，也可同时指定两者。没有匹配行时返回空的 Polars DataFrame。
    """Load ``backtest_paired_metrics`` rows for the given case study.

    Filter by ``challenger_hash`` and/or ``benchmark_kind``; both optional.
    Returns an empty Polars DataFrame if no rows match.
    """
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)

    where: list[str] = []
    params: list[str] = []
    if challenger_hash is not None:
        where.append("challenger_hash = ?")
        params.append(challenger_hash)
    if benchmark_kind is not None:
        where.append("benchmark_kind = ?")
        params.append(benchmark_kind)

    sql = "SELECT * FROM backtest_paired_metrics"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY computed_at DESC"

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return pl.DataFrame()
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(sql, tuple(params)).fetchall()
        if not rows:
            return pl.DataFrame()
        return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 迁移：回填阶段列
# ---------------------------------------------------------------------------


def backfill_stages(case_study: str | None = None) -> dict[str, int]:
    # 中文说明
    # 为 backtest_runs 的既有行回填 ``stage`` 列。
    #
    # 对所有满足 ``stage IS NULL`` 的行，从 spec_json 推断阶段：
    #   - 含 "chapter":"ch19" 或风险规则 → risk_overlay
    #   - 含 "chapter":"ch18" → cost_sensitivity
    #   - 含 "chapter":"ch17" 或 allocation 键 → allocation
    #   - 其余 → signal
    #
    # 参数
    # ----------
    # case_study : str，可选
    #     要回填的单个案例。如果为 None，则回填所有案例。
    #
    # 返回值
    # -------
    # dict[str, int]
    #     从 case_study_id 到更新行数的映射。
    """Backfill the ``stage`` column for existing backtest_runs rows.

    For each row where ``stage IS NULL``, infer the stage from spec_json:
      - Has "chapter":"ch19" or risk rules -> risk_overlay
      - Has "chapter":"ch18" -> cost_sensitivity
      - Has "chapter":"ch17" or allocation key -> allocation
      - Everything else -> signal

    Parameters
    ----------
    case_study : str, optional
        Single case study to backfill. If None, backfill ALL case studies.

    Returns
    -------
    dict[str, int]
        Mapping of case_study_id -> number of rows updated.
    """
    from utils.paths import get_case_study_dir

    if case_study:
        case_studies = [case_study]
    else:
        case_studies = [
            "etfs",
            "crypto_perps_funding",
            "nasdaq100_microstructure",
            "sp500_equity_option_analytics",
            "us_firm_characteristics",
            "fx_pairs",
            "cme_futures",
            "sp500_options",
            "us_equities_panel",
        ]

    result = {}
    for cs_id in case_studies:
        try:
            case_dir = get_case_study_dir(cs_id)
        except Exception as exc:
            logger.warning("Could not resolve case study dir for %s: %s", cs_id, exc)
            continue
        db_path = _registry_db_path(case_dir)
        if not db_path.exists():
            continue

        db = _open_registry(case_dir)
        try:
            # 检查 stage 列是否存在（_open_registry 中的 CREATE TABLE IF NOT EXISTS 应已添加它）。
            cursor = db.execute(
                "SELECT backtest_hash, spec_json, prediction_hash "
                "FROM backtest_runs WHERE stage IS NULL"
            )
            rows = cursor.fetchall()
            updated = 0
            for b_hash, spec_json_str, pred_hash in rows:
                if not spec_json_str:
                    continue
                try:
                    spec = json.loads(spec_json_str)
                except (json.JSONDecodeError, TypeError):
                    continue
                stage = _infer_stage(spec, case_dir=case_dir, prediction_hash=pred_hash)
                db.execute(
                    "UPDATE backtest_runs SET stage = ? WHERE backtest_hash = ?",
                    (stage, b_hash),
                )
                updated += 1
            db.commit()
            result[cs_id] = updated
            if updated:
                logger.info("Backfilled %d stage values for '%s'", updated, cs_id)
        finally:
            db.close()

    return result
