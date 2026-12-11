# 中文说明
# 供各案例研究的模型分析笔记本共用的工具。
#
# 从注册库加载所有预测，计算横截面信息系数（IC）和学习曲线，
# 进行逐折诊断，评估预测一致性和分桶单调性，
# 并按市场状态进行条件分析。
#
# 用法：
#     from case_studies.utils.model_analysis import (
#         load_predictions,
#         model_summary_table,
#         fold_performance_matrix,
#         prediction_bucket_monotonicity,
#         prediction_correlation_matrix,
#         regime_conditional_ic,
#     )
"""Shared utilities for per-case-study model analysis notebooks.

Loads all predictions from the registry, computes cross-sectional IC,
learning curves, fold-level diagnostics, prediction agreement, bucket
monotonicity, and regime-conditional analysis.

Usage:
    from case_studies.utils.model_analysis import (
        load_predictions,
        model_summary_table,
        fold_performance_matrix,
        prediction_bucket_monotonicity,
        prediction_correlation_matrix,
        regime_conditional_ic,
    )
"""

from __future__ import annotations

import sqlite3
import warnings
from typing import Any

# 在 ml4t.diagnostic 之前导入 lightgbm，因为 ml4t.diagnostic 会间接加载
# scikit-learn。lightgbm 和 scikit-learn 各自附带 OpenMP 运行时，整个进程
# 使用最先加载的那个。在 macOS ARM64 上，另一方首次进行多线程拟合时
# 会在 `__kmp_suspend_initialize_thread` 内崩溃，连同笔记本内核一起退出，
# 且不输出回溯信息。`learning_curve_data` 会在函数内部再次导入 lightgbm 以读取数据；
# 此处导入仅为确保它先加载。`import x` 排在
# `from x import y` 之前，所以 isort 会保留这里的导入顺序。
import lightgbm  # noqa: F401
import numpy as np
import polars as pl

# 在 ml4t.diagnostic 之前导入 torch。ml4t.diagnostic 会间接加载
# Python 包 `cuda`，该包通过 dlopen 加载系统中较旧的 `libcudart.so.12`
# (12.0.146)，使符号优先解析到该库。随后导入 torch 时就会失败，
# 并报错 `undefined symbol: cudaGetDriverEntryPointByVersion`。先加载
# torch 可确保优先使用它附带的 CUDA 运行时。这里的做法与
# `case_studies/utils/latent_factors/__init__.py` 相同。
import torch  # noqa: F401
from ml4t.diagnostic.metrics import cross_sectional_ic

from case_studies.research.population import retired_prediction_hashes
from utils.paths import get_case_study_dir

from .booster_paths import booster_dir
from .gbm_importance import top_features_by_gain
from .notebook_contracts import defined_ic, degenerate_prediction_sql

# ---------------------------------------------------------------------------
# 从注册库快速获取指标（无需加载原始预测）
# ---------------------------------------------------------------------------


def load_metrics_from_registry(
    case_study_id: str,
    label: str | None = None,
    families: list[str] | None = None,
    *,
    include_retired: bool = False,
) -> pl.DataFrame:
    # 中文说明
    # 直接从注册库加载预先计算的 IC 指标。
    #
    # 这种方式比加载原始预测快得多，因为它直接查询 prediction_metrics
    # 表，其中存有训练运行期间计算的 ic_mean/ic_std。
    #
    # 当前生效版本的每个预测集返回一行，包含该预测集确切的训练哈希值和预测哈希值，
    # 以及模型标识和指标。
    #
    # 注册库保留历代版本，而版本替代关系记录在上一层的
    # ``official_populations`` 中，因此连接 ``training_runs`` 和
    # ``prediction_metrics`` 的查询也会查出已退役的版本。对于按查询结果
    # 排名的调用方，这会造成有方向性的偏差：重新拟合通常是因为旧版本
    # 覆盖的时段太短或范围太窄，而较窄的样本更容易取得高分，因此旧记录
    # 往往排名靠前。2026-09-18 的测量显示，``cme_futures`` 中一个
    # 已退役的深度学习版本只覆盖了其声明的（实体，交易时段）组合的 71.4%，
    # 排名却高于取代它的完整重拟合版本。本书表 14.3 中也有两个单元格的
    # 数据取自已退役的记录。这里默认排除已退役的版本；如需专门查看历史记录，
    # 请传入 ``include_retired=True``。
    """Load pre-computed IC metrics directly from the registry.

    Much faster than loading raw predictions - queries prediction_metrics
    table which stores ic_mean/ic_std computed during training runs.

    Returns one row per prediction set of the live generation, including its exact
    training and prediction hashes alongside the model identity and metrics.

    A registry keeps every generation, and supersession is recorded one layer up in
    ``official_populations``, so a query that joins ``training_runs`` to
    ``prediction_metrics`` sees the retired generations too. That is not a neutral
    error for a caller that ranks what comes back: a generation is usually refitted
    because it was short or narrow, a narrower sample is an easier one, and the stale
    rows therefore run toward the top. Measured 2026-09-18, ``cme_futures`` holds a
    retired deep-learning generation covering 71.4% of its declared (entity, session)
    pairs that outranked the complete refit which replaced it, and two cells of the
    book's Table 14.3 were drawn from retired rows. Retired generations are dropped
    here by default; pass ``include_retired=True`` to look at history deliberately.
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))

    # 检查现有哪些不确定性指标列（较旧的注册库可能建于
    # 回填逐日不确定性指标之前）。
    pm_cols = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
    unc_cols = [
        c
        for c in (
            "ic_mean_daily",
            "ic_se_hac",
            "ic_ci_lo",
            "ic_ci_hi",
            "ic_boot_lo",
            "ic_boot_hi",
            "ic_t_hac",
            "ic_p_hac",
            "ic_n_days",
            "ic_hac_lag",
            "auc_mean_daily",
            "auc_se_hac",
            "auc_ci_lo",
            "auc_ci_hi",
            "auc_n_days",
        )
        if c in pm_cols
    ]
    extra_cols = "".join(f", pm.{c}" for c in unc_cols)

    # 保留具有逐日汇总 IC（回填后）或旧版按折汇总的
    # `ic_mean`（回填前或仅部分迁移）的行。
    # ``ic_mean_daily`` 列可能已存在，但尚未回填的行中其值仍为 null；
    # 使用逻辑或可同时选出这两类记录，避免部分回填时
    # 排行榜悄然漏掉某些行。
    has_daily = "ic_mean_daily" in pm_cols
    primary_filter = (
        "(pm.ic_mean_daily IS NOT NULL OR pm.ic_mean IS NOT NULL)"
        if has_daily
        else "pm.ic_mean IS NOT NULL"
    )
    primary_select = (
        "COALESCE(pm.ic_mean_daily, pm.ic_mean) AS ic_mean"
        if has_daily
        else "pm.ic_mean AS ic_mean"
    )
    query = f"""
        SELECT
            t.training_hash,
            p.prediction_hash,
            t.family,
            t.config_name,
            t.label,
            p.checkpoint_value,
            p.checkpoint_kind,
            {primary_select},
            pm.ic_std{extra_cols}
        FROM prediction_metrics pm
        JOIN prediction_sets p ON pm.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.split = 'validation'
          AND {primary_filter}
          {degenerate_prediction_sql("p.prediction_hash")}
    """
    params: list[Any] = []

    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    if families is not None:
        placeholders = ",".join("?" * len(families))
        query += f" AND t.family IN ({placeholders})"
        params.extend(families)

    rows = db.execute(query, params).fetchall()
    retired = set() if include_retired else retired_prediction_hashes(db)
    db.close()

    if retired:
        rows = [row for row in rows if row[1] not in retired]
    if not rows:
        return pl.DataFrame()

    schema: dict[str, Any] = {
        "training_hash": pl.Utf8,
        "prediction_hash": pl.Utf8,
        "family": pl.Utf8,
        "config_name": pl.Utf8,
        "label": pl.Utf8,
        "checkpoint_value": pl.Int64,
        "checkpoint_kind": pl.Utf8,
        "ic_mean": pl.Float64,
        "ic_std": pl.Float64,
    }
    for c in unc_cols:
        schema[c] = pl.Float64

    df = pl.DataFrame(rows, schema=schema, orient="row")

    return df.sort("ic_mean", descending=True)


def load_fold_metrics_from_registry(
    case_study_id: str,
    label: str | None = None,
    families: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从注册库的 fold_metrics 表加载每折的 IC 指标。
    #
    # 返回的 DataFrame 包含确切的训练哈希值和预测哈希值，以及
    # 模型族、配置、标签、检查点、折编号和该折的指标。
    """Load per-fold IC metrics from the fold_metrics registry table.

    Returns DataFrame with the exact training and prediction hashes plus
    family, config, label, checkpoint, fold, and fold metrics.
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))

    # 检查 fold_metrics 表是否存在
    tables = db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='fold_metrics'"
    ).fetchall()
    if not tables:
        db.close()
        return pl.DataFrame()

    # 按照当前表结构，仅选择 `fold_metrics` 中实际存在的列
    # （预测侧的 fold_metrics 没有 n_periods / n_obs，这两列位于
    # backtest_fold_metrics 中）。旧版调用方曾因选择这两列而崩溃。
    query = """
        SELECT
            t.training_hash,
            p.prediction_hash,
            t.family,
            t.config_name,
            t.label,
            p.checkpoint_value,
            fm.fold_id,
            fm.ic,
            fm.ic_std,
            fm.n_entities,
            fm.rmse,
            fm.mae
        FROM fold_metrics fm
        JOIN prediction_sets p ON fm.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.split = 'validation'
    """
    params: list[Any] = []

    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    if families is not None:
        placeholders = ",".join("?" * len(families))
        query += f" AND t.family IN ({placeholders})"
        params.extend(families)

    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return pl.DataFrame()

    df = pl.DataFrame(
        rows,
        schema={
            "training_hash": pl.Utf8,
            "prediction_hash": pl.Utf8,
            "family": pl.Utf8,
            "config_name": pl.Utf8,
            "label": pl.Utf8,
            "checkpoint_value": pl.Int64,
            "fold_id": pl.Int64,
            "ic": pl.Float64,
            "ic_std": pl.Float64,
            "n_entities": pl.Float64,
            "rmse": pl.Float64,
            "mae": pl.Float64,
        },
        orient="row",
    )

    # 注册库的键为 (prediction_hash, fold_id)。保留预测标识，
    # 避免下游连接将不同运行的记录合并。
    df = df.unique(
        subset=["prediction_hash", "fold_id"],
        keep="last",
    )

    return df.sort("family", "config_name", "label", "checkpoint_value", "fold_id")


def load_all_metrics(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从注册库加载预先计算的 IC 指标。
    #
    # 为排行榜和学习曲线提供快速读取路径，无需加载原始预测。
    """Load pre-computed IC metrics from the registry.

    Fast path for leaderboard and learning curves - no raw prediction loading.
    """
    result = load_metrics_from_registry(case_study_id, label=label)
    if result.height == 0:
        return pl.DataFrame()

    return result.sort("ic_mean", descending=True)


def best_model_per_family_fast(
    metrics: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    coverage_col: str = "ic_n_days",
    require_full_coverage: bool = True,
) -> pl.DataFrame:
    # 中文说明
    # 根据已存储的指标，为每个模型族选出代表性的（配置，检查点）组合。
    #
    # 在后续的每项比较中，该组合都代表整个模型族，因此
    # 它的评分必须与比较对象的评分覆盖同一时段。
    # 即使某个预测集只完成了一部分就失败，注册库中仍会留下记录，
    # 而其得分只取已完成决策日的平均值，没有覆盖原本要求的
    # 全部决策日。这类得分往往最高，因为在较短的窗口内
    # 更容易取得高分。
    #
    # 因此，先在每个 ``(family, label)`` 组内仅保留 ``coverage_col``
    # 达到该组观测最大值的行，再选取得分最高的行。对每个标签单独设定
    # 覆盖要求，而不使用全局要求，可让历史覆盖期确实不同的标签
    # 各自在内部保持可比性。
    #
    # 当 ``ic_col`` 完全相同时，按 ``prediction_hash`` 决定取舍，确保对同一注册库
    # 在任何机器上重复运行时，选出的代表组合都相同。
    #
    # 设置 ``require_full_coverage=False`` 可查看所有已评分行以供诊断，
    # 但该结果不能用作模型族之间的比较依据。
    """Find the representative (config, checkpoint) per family from stored metrics.

    The representative stands in for its family in every comparison downstream, so
    it has to have been scored over the same period as the rows it will be compared
    against. A prediction set that failed partway still leaves rows in the registry,
    and its score is an average over the decision days it managed rather than the
    days it was asked for. Those scores are frequently the highest ones, because a
    shorter window is an easier window.

    Rows are therefore restricted to the maximum ``coverage_col`` observed within
    each ``(family, label)`` before the highest score is taken. Restricting per
    label rather than globally keeps labels with genuinely different histories
    comparable within themselves.

    Exact ties on ``ic_col`` resolve on ``prediction_hash`` so the same registry
    returns the same representative on every machine and every re-run.

    Set ``require_full_coverage=False`` for a diagnostic view of every scored row,
    which is not a basis for comparing one family against another.
    """
    if metrics.height == 0:
        return metrics
    if ic_col not in metrics.columns:
        raise ValueError(f"Selection metric {ic_col!r} is not present")

    eligible = metrics.filter(pl.col(ic_col).is_not_null())

    if require_full_coverage:
        if coverage_col not in eligible.columns:
            raise ValueError(
                f"Coverage column {coverage_col!r} is not present, so no representative "
                f"can be shown to cover the same period as the rows it is compared "
                f"against. Backfill it, or pass require_full_coverage=False and treat "
                f"the result as a diagnostic rather than a comparison."
            )
        group_keys = ["family", "label"] if "label" in eligible.columns else ["family"]
        covered = eligible.filter(
            pl.col(coverage_col).is_not_null()
            & (pl.col(coverage_col) == pl.col(coverage_col).max().over(group_keys))
        )

        # 如果一组中所有行的覆盖天数均为 null，就无法确认该组与其他组
        # 覆盖相同的日期，上面的筛选会将整组移除。
        # 检查时必须采用与筛选相同的分组粒度：如果某个模型族中
        # 一个标签已回填，另一个尚未回填，按模型族检查仍会通过，
        # 而未回填的标签已经消失。由于代表配置是跨标签选出的，
        # 这种没有提示的遗漏可能改变最终由哪个配置
        # 代表该模型族。
        def _groups(frame: pl.DataFrame) -> set[tuple]:
            return set(map(tuple, frame.select(group_keys).unique().rows()))

        lost = sorted(_groups(eligible) - _groups(covered))
        if lost:
            named = ", ".join("/".join(str(part) for part in group) for group in lost)
            raise ValueError(
                f"No prediction set carries {coverage_col!r} for {named}, so those rows "
                f"cannot be compared against the ones that do. Backfill the column for "
                f"those runs, or pass require_full_coverage=False and treat the whole "
                f"result as a diagnostic rather than a comparison."
            )
        eligible = covered

    tie_break = ["prediction_hash"] if "prediction_hash" in eligible.columns else []
    return (
        eligible.sort([ic_col, *tie_break], descending=[True, *[False] * len(tie_break)])
        .group_by("family")
        .first()
        .sort([ic_col, "family"], descending=[True, False])
    )


# ---------------------------------------------------------------------------
# 从注册库加载预测
# ---------------------------------------------------------------------------


def load_predictions(
    case_study_id: str,
    *,
    prediction_hash: str | None = None,
    family: str | None = None,
    label: str | None = None,
    config_name: str | None = None,
    checkpoint_value: int | None = None,
    split: str = "validation",
) -> pl.DataFrame:
    # 中文说明
    # 从注册库加载预测。
    #
    # 连接 prediction_sets 和 training_runs 进行查询，再读取
    # 匹配的预测 Parquet 文件。尽量缩小筛选范围，
    # 避免加载不必要的数据。
    #
    # 参数
    # ----------
    # family : str, 可选
    #     模型族（例如 'linear'、'gbm'）。强烈建议指定。
    # prediction_hash : str, 可选
    #     精确标识注册库中的一条预测记录。提供该参数时，其他筛选条件仍用于
    #     检查一致性，不能代替记录标识。
    # label : str, 可选
    #     目标标签（例如 'fwd_ret_21d'）。
    # config_name : str, 可选
    #     指定配置（例如 'ridge_a10000000.0'）。
    # checkpoint_value : int, 可选
    #     指定检查点对应的训练轮次或树的数量。
    # split : str
    #     'validation' 或 'holdout'。
    #
    # 返回值
    # -------
    # pl.DataFrame，包含以下列：
    #     timestamp, symbol, y_true, y_score, fold_id,
    #     family, config_name, label, checkpoint_value, checkpoint_kind,
    #     training_hash, prediction_hash
    """Load predictions from the registry.

    Queries prediction_sets joined with training_runs, then reads the
    matching prediction parquets. Filter as narrowly as possible to
    avoid loading unnecessary data.

    Parameters
    ----------
    family : str, optional
        Model family (e.g., 'linear', 'gbm'). Strongly recommended.
    prediction_hash : str, optional
        Exact registered prediction row. When supplied, other filters remain
        consistency checks rather than a substitute for row identity.
    label : str, optional
        Target label (e.g., 'fwd_ret_21d').
    config_name : str, optional
        Specific config (e.g., 'ridge_a10000000.0').
    checkpoint_value : int, optional
        Specific checkpoint epoch/trees.
    split : str
        'validation' or 'holdout'.

    Returns
    -------
    pl.DataFrame with columns:
        timestamp, symbol, y_true, y_score, fold_id,
        family, config_name, label, checkpoint_value, checkpoint_kind,
        training_hash, prediction_hash
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"

    if not db_path.exists():
        raise FileNotFoundError(f"Registry not found: {db_path}")

    db = sqlite3.connect(str(db_path))

    query = """
        SELECT
            t.training_hash,
            t.family,
            t.config_name,
            t.label,
            p.prediction_hash,
            p.checkpoint_value,
            p.checkpoint_kind,
            p.split
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        WHERE p.split = ?
    """
    params: list[Any] = [split]

    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    if family is not None:
        query += " AND t.family = ?"
        params.append(family)
    if config_name is not None:
        query += " AND t.config_name = ?"
        params.append(config_name)
    if prediction_hash is not None:
        query += " AND p.prediction_hash = ?"
        params.append(prediction_hash)
    if checkpoint_value is not None:
        query += " AND p.checkpoint_value = ?"
        params.append(checkpoint_value)

    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return pl.DataFrame()

    pred_dir = case_dir / "run_log" / "predictions"
    frames = []

    for t_hash, fam, config, lbl, p_hash, cp_val, cp_kind, sp in rows:
        parquet_path = pred_dir / p_hash / "predictions.parquet"
        if not parquet_path.exists():
            continue

        df = pl.read_parquet(parquet_path)

        # 将旧版列名统一为标准表结构中的列名
        renames = {}
        if "actual" in df.columns and "y_true" not in df.columns:
            renames["actual"] = "y_true"
        if "prediction" in df.columns and "y_score" not in df.columns:
            renames["prediction"] = "y_score"
        if "fold" in df.columns and "fold_id" not in df.columns:
            renames["fold"] = "fold_id"
        if renames:
            df = df.rename(renames)

        # 统一时间戳的数据类型：注册库中的 Datetime[ms] 既有不带时区的，
        # 也有带时区（UTC）的。统一转换为不带时区的毫秒类型，以便 diagonal_relaxed
        # 拼接操作确定唯一的公共超类型。
        if "timestamp" in df.columns:
            ts_dtype = df.schema["timestamp"]
            if isinstance(ts_dtype, pl.Datetime) and ts_dtype.time_zone is not None:
                df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

        # 添加元数据列
        df = df.with_columns(
            pl.lit(fam).alias("family"),
            pl.lit(config).alias("config_name"),
            pl.lit(lbl).alias("label"),
            pl.lit(cp_val).alias("checkpoint_value"),
            pl.lit(cp_kind).alias("checkpoint_kind"),
            pl.lit(t_hash).alias("training_hash"),
            pl.lit(p_hash).alias("prediction_hash"),
        )
        frames.append(df)

    if not frames:
        return pl.DataFrame()

    return pl.concat(frames, how="diagonal_relaxed")


# ---------------------------------------------------------------------------
# 模型汇总表
# ---------------------------------------------------------------------------


def model_summary_table(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
    *,
    horizon: int = 1,
    n_boot: int = 1000,
) -> pl.DataFrame:
    # 中文说明
    # 构建比较所有模型的汇总表，使用汇集的逐日数据估计不确定性。
    #
    # 按 (family, config_name, checkpoint_value) 分组，报告跨折汇总的逐日
    # 横截面 IC，以及 :func:`compute_ic_uncertainty` 给出的朴素法、HAC 和
    # 分块自助法置信区间。为保持向后兼容，仍输出折级指标
    # `ic_mean` / `ic_std`，但不应将其用作
    # 不确定性的主要估计，因为 N≈8-16 折的样本量
    # 太小。
    #
    # 参数
    # ----------
    # horizon : int
    #     远期收益率的期限（以标签步长为单位）。用于设定 HAC 的滞后阶数和
    #     自助法的块长度。默认为 1；传入实际期限（例如 fwd_ret_21d 对应 21），
    #     即可得到考虑自相关的标准误。
    """Build summary table comparing all models with daily-pooled uncertainty.

    Groups by (family, config_name, checkpoint_value) and reports the daily
    cross-sectional IC pooled across folds together with naive, HAC and block
    bootstrap intervals from :func:`compute_ic_uncertainty`. The fold-level
    `ic_mean` / `ic_std` are still emitted for backward compatibility but
    SHOULD NOT be used as the primary uncertainty estimate - N≈8-16 folds is
    too small a sample.

    Parameters
    ----------
    horizon : int
        Forward-return horizon (in label-step units). Sets the HAC lag and the
        bootstrap block length. Defaults to 1; pass the actual horizon (e.g. 21
        for fwd_ret_21d) for autocorrelation-aware SE.
    """
    if all_preds.height == 0:
        return pl.DataFrame()

    from ml4t.diagnostic.metrics import (
        compute_ic_uncertainty,
        cross_sectional_ic_series,
    )

    groups = all_preds.group_by(["family", "config_name", "label", "checkpoint_value"]).agg(
        pl.len().alias("n_predictions")
    )

    results = []
    for row in groups.iter_rows(named=True):
        mask = (
            (pl.col("family") == row["family"])
            & (pl.col("config_name") == row["config_name"])
            & (pl.col("label") == row["label"])
        )
        if row["checkpoint_value"] is not None:
            mask = mask & (pl.col("checkpoint_value") == row["checkpoint_value"])

        subset = all_preds.filter(mask)
        _entity = "symbol" if "symbol" in subset.columns else None
        stats = cross_sectional_ic(
            subset,
            subset,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )

        # 逐日汇总的 IC + 不确定性（HAC + 分块自助法）。
        daily_ic = cross_sectional_ic_series(
            subset,
            subset,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )
        unc: dict[str, float] = {}
        defined = defined_ic(daily_ic) if isinstance(daily_ic, pl.DataFrame) else None
        if defined is not None and defined.height >= 3:
            u = compute_ic_uncertainty(
                defined.select("ic"),
                horizon=int(max(1, horizon)),
                n_boot=n_boot,
            )
            unc = {
                "ic_mean_daily": u["mean_ic"],
                "ic_se_naive": u["se_naive"],
                "ic_naive_lo": u["ci_naive_lower"],
                "ic_naive_hi": u["ci_naive_upper"],
                "ic_se_hac": u["se_hac"],
                "ic_ci_lo": u["ci_hac_lower"],
                "ic_ci_hi": u["ci_hac_upper"],
                "ic_t_hac": u["t_hac"],
                "ic_p_hac": u["p_hac"],
                "ic_hac_lag": float(u["hac_lag"]),
                "ic_n_days": float(u["n_days"]),
                "ic_boot_lo": u["ci_boot_lower"],
                "ic_boot_hi": u["ci_boot_upper"],
            }

        n_folds = subset["fold_id"].n_unique() if "fold_id" in subset.columns else 0

        results.append(
            {
                "family": row["family"],
                "config_name": row["config_name"],
                "label": row["label"],
                "checkpoint": row["checkpoint_value"],
                "n_folds": n_folds,
                **stats,
                **unc,
            }
        )

    result_df = pl.DataFrame(results)
    return result_df.sort("ic_mean", descending=True)


# ---------------------------------------------------------------------------
# 学习曲线数据
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 最佳模型选择
# ---------------------------------------------------------------------------


def select_best_checkpoint(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 为每个 (family, config) 组合选出平均 IC 最高的检查点。
    #
    # 返回的 DataFrame 包含每个配置的最佳检查点及其 IC 统计量。
    """For each (family, config), find the best checkpoint by mean IC.

    Returns DataFrame with best checkpoint per config, with IC stats.
    """
    summary = model_summary_table(all_preds, date_col)
    if summary.height == 0:
        return summary

    # 为每个 (family, config_name, label) 组合保留 IC 最高的检查点
    best = (
        summary.sort("ic_mean", descending=True)
        .group_by(["family", "config_name", "label"])
        .first()
    )

    return best.sort("ic_mean", descending=True)


def select_best_per_family(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 为每个模型族选出唯一最佳的（配置，检查点）组合。
    #
    # 每个模型族返回一行，按 IC 排序。
    """For each family, find the single best (config, checkpoint).

    Returns one row per family, sorted by IC.
    """
    best_configs = select_best_checkpoint(all_preds, date_col)
    if best_configs.height == 0:
        return best_configs

    best_family = (
        best_configs.sort("ic_mean", descending=True).group_by(["family", "label"]).first()
    )

    return best_family.sort("ic_mean", descending=True)


# ---------------------------------------------------------------------------
# 逐折表现矩阵（规范中的图 #2）
# ---------------------------------------------------------------------------


def fold_performance_matrix(
    all_preds: pl.DataFrame,
    models: list[dict] | None = None,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 构建折 × 模型的表现矩阵。
    #
    # 参数
    # ----------
    # models : list[dict], 可选
    #     字典列表，每个字典包含 'family'、'config_name' 和 'checkpoint' 键。
    #     若为 None，则使用每个 (family, config) 组合的最佳检查点。
    #
    # 返回值
    # -------
    # pl.DataFrame，包含以下列：model_label, fold_id, ic_mean
    """Build fold × model performance matrix.

    Parameters
    ----------
    models : list[dict], optional
        List of dicts with 'family', 'config_name', 'checkpoint' keys.
        If None, uses best checkpoint per (family, config).

    Returns
    -------
    pl.DataFrame with columns: model_label, fold_id, ic_mean
    """
    if models is None:
        best = select_best_checkpoint(all_preds, date_col)
        models = [
            {"family": r["family"], "config_name": r["config_name"], "checkpoint": r["checkpoint"]}
            for r in best.iter_rows(named=True)
        ]

    results = []
    for m in models:
        mask = (pl.col("family") == m["family"]) & (pl.col("config_name") == m["config_name"])
        if m.get("checkpoint") is not None:
            mask = mask & (pl.col("checkpoint_value") == m["checkpoint"])

        subset = all_preds.filter(mask)
        if subset.height == 0:
            continue

        label = f"{m['family']}/{m['config_name']}"
        for fold in sorted(subset["fold_id"].unique().to_list()):
            fold_preds = subset.filter(pl.col("fold_id") == fold)
            _entity = "symbol" if "symbol" in fold_preds.columns else None
            stats = cross_sectional_ic(
                fold_preds,
                fold_preds,
                pred_col="y_score",
                ret_col="y_true",
                date_col=date_col,
                entity_col=_entity,
                method="spearman",
                min_obs=5,
            )
            results.append(
                {
                    "model_label": label,
                    "fold_id": fold,
                    "ic_mean": stats["ic_mean"],
                    "ic_t": stats["ic_t"],
                    "n_periods": stats["n_periods"],
                }
            )

    return pl.DataFrame(results) if results else pl.DataFrame()


# ---------------------------------------------------------------------------
# 预测分桶的单调性（规范中的图 #4）
# ---------------------------------------------------------------------------


def prediction_bucket_monotonicity(
    preds: pl.DataFrame,
    n_buckets: int = 10,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 按预测得分分桶，计算各桶的平均已实现收益率。
    #
    # 在每个日期按预测得分排序并划分分位数桶，再将各桶的日均
    # 已实现收益率在所有日期上取平均。如果从低分桶到高分桶的
    # 平均收益率单调递增，说明模型具备排序能力。
    #
    # 返回的 DataFrame 包含以下列：bucket, mean_return, mean_score, n_obs。
    """Compute mean realized return by prediction score bucket.

    For each date, ranks predictions into quantile buckets, then averages
    realized returns per bucket across all dates. Monotonic increase from
    low to high buckets indicates ranking ability.

    Returns DataFrame with columns: bucket, mean_return, mean_score, n_obs.
    """
    dates = preds[date_col].unique().sort().to_list()
    bucket_returns: dict[int, list[float]] = {i: [] for i in range(n_buckets)}
    bucket_scores: dict[int, list[float]] = {i: [] for i in range(n_buckets)}

    for d in dates:
        day = preds.filter(pl.col(date_col) == d)
        scores = day["y_score"].to_numpy()
        returns = day["y_true"].to_numpy()
        valid = ~(np.isnan(scores) | np.isnan(returns))
        if valid.sum() < n_buckets:
            continue

        s, r = scores[valid], returns[valid]
        # 按排名分桶
        ranks = np.argsort(np.argsort(s))  # 秩次为 0..n-1，包含两端。
        buckets = np.minimum(ranks * n_buckets // len(s), n_buckets - 1)

        for b in range(n_buckets):
            mask_b = buckets == b
            if mask_b.any():
                bucket_returns[b].append(float(r[mask_b].mean()))
                bucket_scores[b].append(float(s[mask_b].mean()))

    results = []
    for b in range(n_buckets):
        if bucket_returns[b]:
            results.append(
                {
                    "bucket": b + 1,
                    "mean_return": float(np.mean(bucket_returns[b])),
                    "mean_score": float(np.mean(bucket_scores[b])),
                    "n_obs": len(bucket_returns[b]),
                }
            )

    return pl.DataFrame(results) if results else pl.DataFrame()


# ---------------------------------------------------------------------------
# 预测相关矩阵（规范中的图 #6）
# ---------------------------------------------------------------------------


def prediction_correlation_matrix(
    all_preds: pl.DataFrame,
    models: list[dict] | None = None,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
) -> tuple[np.ndarray, list[str]]:
    # 中文说明
    # 计算各模型预测值两两之间的 Spearman 相关系数。
    #
    # 按（日期，实体）对齐预测值并计算秩相关系数。
    # 仅使用所有模型均有预测值的日期。
    #
    # 返回 (correlation_matrix, model_labels)。
    """Compute pairwise Spearman correlation between model predictions.

    Aligns predictions by (date, entity) and computes rank correlation.
    Only uses dates where ALL models have predictions.

    Returns (correlation_matrix, model_labels).
    """
    if models is None:
        best = select_best_per_family(all_preds, date_col)
        models = [
            {"family": r["family"], "config_name": r["config_name"], "checkpoint": r["checkpoint"]}
            for r in best.iter_rows(named=True)
        ]

    # 提取各模型的预测值，以（日期，实体）为键
    model_preds = {}
    labels = []

    for m in models:
        mask = (pl.col("family") == m["family"]) & (pl.col("config_name") == m["config_name"])
        if m.get("checkpoint") is not None:
            mask = mask & (pl.col("checkpoint_value") == m["checkpoint"])

        subset = all_preds.filter(mask)
        if subset.height == 0:
            continue

        label = f"{m['family']}/{m['config_name']}"
        # 创建用于合并的键
        keyed = subset.select([date_col, entity_col, "y_score"]).rename({"y_score": label})
        model_preds[label] = keyed
        labels.append(label)

    if len(labels) < 2:
        return np.array([]), labels

    # 按（日期，实体）合并所有预测
    merged = model_preds[labels[0]]
    for lbl in labels[1:]:
        merged = merged.join(model_preds[lbl], on=[date_col, entity_col], how="inner")

    # 在每个决策时点内排序并计算横截面相关系数，再对各决策时点
    # 等权平均，得到最终报告的平均相关系数。
    n = len(labels)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            daily = merged.group_by(date_col).agg(
                pl.corr(pl.col(labels[i]).rank(), pl.col(labels[j]).rank()).alias("rho")
            )
            r = daily["rho"].drop_nulls().mean()
            if r is not None:
                corr[i, j] = r
                corr[j, i] = r

    return corr, labels


# ---------------------------------------------------------------------------
# 按市场状态计算的条件 IC（规范中的图 #8）
# ---------------------------------------------------------------------------


def regime_conditional_ic(
    preds: pl.DataFrame,
    regime_col: str = "volatility_regime",
    regime_values: list | None = None,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 以市场状态变量为条件计算 IC。
    #
    # 如果预测数据中没有 regime_col，则尝试从 y_true 计算该变量
    # （例如，根据横截面收益率的滚动标准差确定波动状态）。
    #
    # 返回的 DataFrame 包含以下列：regime, ic_mean, ic_std, ic_t, n_periods。
    """Compute IC conditioned on a regime variable.

    If regime_col is not in the predictions, tries to compute it from y_true
    (e.g., volatility regime from rolling std of cross-sectional returns).

    Returns DataFrame with columns: regime, ic_mean, ic_std, ic_t, n_periods.
    """
    if regime_col not in preds.columns:
        # 根据横截面收益率的离散程度自动判定波动状态
        daily_std = (
            preds.group_by(date_col).agg(pl.col("y_true").std().alias("cs_std")).sort(date_col)
        )
        median_std = daily_std["cs_std"].median()
        daily_std = daily_std.with_columns(
            pl.when(pl.col("cs_std") > median_std)
            .then(pl.lit("high_vol"))
            .otherwise(pl.lit("low_vol"))
            .alias(regime_col)
        )
        preds = preds.join(daily_std.select([date_col, regime_col]), on=date_col, how="left")

    if regime_values is None:
        regime_values = sorted(preds[regime_col].unique().drop_nulls().to_list())

    results = []
    for regime in regime_values:
        subset = preds.filter(pl.col(regime_col) == regime)
        _entity = "symbol" if "symbol" in subset.columns else None
        stats = cross_sectional_ic(
            subset,
            subset,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )
        results.append({"regime": regime, **stats})

    return pl.DataFrame(results) if results else pl.DataFrame()


# ---------------------------------------------------------------------------
# 加载特征重要性（规范中的图 #7）
# ---------------------------------------------------------------------------


def load_gbm_feature_importance(
    case_study_id: str,
    label: str | None = None,
    top_n: int = 15,
) -> pl.DataFrame | None:
    # 中文说明
    # 从已保存的提升模型文件中加载 GBM 特征重要性。
    #
    # 训练阶段将提升模型写入该次运行自己的模型目录
    # run_log/training/{hash}/models/boosters/。从中提取每折基于增益的特征重要性。
    #
    # 返回的 DataFrame 包含以下列：config_name, fold_id, feature, importance。
    # 若未找到提升模型文件，则返回 None。
    """Load GBM feature importance from saved booster files.

    The training stage writes boosters under the run's own models directory,
    run_log/training/{hash}/models/boosters/. Extracts gain-based importance per fold.

    Returns DataFrame with columns: config_name, fold_id, feature, importance.
    Returns None if no booster files found.
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"

    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))
    query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'gbm'"
    params: list = []
    if label is not None:
        query += " AND label = ?"
        params.append(label)
    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return None

    try:
        import lightgbm as lgb
    except ImportError:
        return None

    results = []
    for t_hash, config_name in rows:
        run_booster_dir = booster_dir(case_dir, t_hash)
        if run_booster_dir is None:
            continue

        for booster_file in sorted(run_booster_dir.glob("*.txt")):
            # 从文件名提取折编号：fold_0.txt 或 {config}_fold0.txt
            name = booster_file.stem
            fold_str = name.split("fold")[-1].lstrip("_") if "fold" in name else "0"
            try:
                fold_id = int(fold_str)
            except ValueError:
                continue

            model = lgb.Booster(model_file=str(booster_file))
            importance = model.feature_importance(importance_type="gain")
            feature_names = model.feature_name()

            for feat, imp in zip(feature_names, importance, strict=False):
                results.append(
                    {
                        "config_name": config_name,
                        "fold_id": fold_id,
                        "feature": feat,
                        "importance": float(imp),
                    }
                )

    if not results:
        return None

    df = pl.DataFrame(results)

    # 如果某个（配置，折）组合的提升模型从未进行分裂，其最大增益就是零，
    # 用它归一化会导致零除以零，使该折所有特征的归一化增益都变为 NaN。
    # NaN 随后会传播到排名规则所计算的均值中。由于 polars 对
    # `NaN > 0` 返回 True，且将 NaN 排在所有浮点数之上，只需一个这样的折，
    # 整张图就会看似按增益排名，实际却只是按字母顺序排列的列表。
    # 这里会剔除这样的折并继续处理：此加载器汇集案例研究中的所有 gbm 配置，
    # 即便其中一折没有分裂，其余各折仍值得用于排名；
    # `insight_chapter` 的加载器只读取一个配置，遇到这种情况会抛出异常。
    # 2026-09-19 的测量显示：此加载器服务的四个案例研究共有 331 个（配置，折）组合，
    # 没有一组的最大增益为零，因此当日已发布的结果均未触及这种情形。
    df = df.with_columns(fold_max=pl.col("importance").max().over(["config_name", "fold_id"]))
    df = df.filter(pl.col("fold_max") > 0)
    if df.is_empty():
        return None

    # 在每个（配置，折）组合内归一化至 [0, 1]
    df = df.with_columns(importance_norm=pl.col("importance") / pl.col("fold_max")).drop("fold_max")

    # 按共用规则排序并截取排名靠前的特征：剔除从未用于分裂的特征，
    # 得分相同则按名称排序。此加载器汇集案例研究中的所有 gbm 配置，
    # 因此均值取自各个（配置，折）组合，而非仅对各折取平均。
    # 两种情况下排名规则相同，其文档字符串说明了汇集方式对结果的影响。
    return df.filter(pl.col("feature").is_in(top_features_by_gain(df, top_n)))


def load_linear_coefficients(
    case_study_id: str,
    label: str | None = None,
    top_n: int = 15,
) -> pl.DataFrame | None:
    # 中文说明
    # 从注册库的训练目录加载线性模型系数。
    #
    # 返回的 DataFrame 包含以下列：config_name, fold, feature, coefficient。
    # 若未找到系数文件，则返回 None。
    """Load linear model coefficients from registry training dirs.

    Returns DataFrame with columns: config_name, fold, feature, coefficient.
    Returns None if no coefficient files found.
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))
    query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'linear'"
    params: list = []
    if label is not None:
        query += " AND label = ?"
        params.append(label)
    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return None

    frames = []
    for t_hash, config_name in rows:
        coef_path = case_dir / "run_log" / "training" / t_hash / "coefficients.parquet"
        if not coef_path.exists():
            continue
        try:
            df = pl.read_parquet(coef_path)
            if "config_name" not in df.columns:
                df = df.with_columns(pl.lit(config_name).alias("config_name"))
            frames.append(df)
        except Exception as exc:
            warnings.warn(f"Failed to read coefficients {coef_path}: {exc}", stacklevel=2)
            continue

    if not frames:
        return None

    result = pl.concat(frames)

    # 按各折的平均 |coefficient| 选取前 top_n 个特征（不计截距）
    top_features = (
        result.filter(pl.col("feature") != "_intercept_")
        .group_by("feature")
        .agg(pl.col("coefficient").abs().mean().alias("mean_abs"))
        .sort("mean_abs", descending=True)
        .head(top_n)["feature"]
        .to_list()
    )

    return result.filter(
        pl.col("feature").is_in(top_features) | (pl.col("feature") == "_intercept_")
    )


def load_gbm_learning_curves(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame | None:
    # 中文说明
    # 从注册库的训练目录加载 GBM 学习曲线。
    #
    # 返回的 DataFrame 包含以下列：config, iteration, ic_mean, ic_std。
    # 若未找到学习曲线文件，则返回 None。
    """Load GBM learning curves from registry training dirs.

    Returns DataFrame with columns: config, iteration, ic_mean, ic_std.
    Returns None if no learning curve files found.
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))
    query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'gbm'"
    params: list = []
    if label is not None:
        query += " AND label = ?"
        params.append(label)
    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return None

    frames = []
    for t_hash, config_name in rows:
        lc_path = case_dir / "run_log" / "training" / t_hash / "learning_curves.parquet"
        if not lc_path.exists():
            continue
        try:
            df = pl.read_parquet(lc_path)
            if "dataset" not in df.columns:
                df = df.with_columns(pl.lit(case_study_id).alias("dataset"))
            frames.append(df)
        except Exception as exc:
            warnings.warn(f"Failed to read learning curves {lc_path}: {exc}", stacklevel=2)
            continue

    if not frames:
        return None

    return pl.concat(frames)


def load_gbm_fold_metrics(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame | None:
    # 中文说明
    # 从注册库的 fold_metrics 表加载 GBM 每折的 IC 指标。
    #
    # 首先检查数据库中的 fold_metrics 表（所有案例研究均在训练期间填充此表）。
    # 若表为空，则改从训练目录中的 Parquet 文件读取。
    #
    # 返回的 DataFrame 包含以下列：config_name, fold_id, ic_mean。
    # 若未找到逐折指标，则返回 None。
    """Load GBM per-fold IC metrics from the registry fold_metrics table.

    First checks the fold_metrics DB table (populated during training for all CS).
    Falls back to parquet files in training dirs if the table is empty.

    Returns DataFrame with columns: config_name, fold_id, ic_mean.
    Returns None if no fold metrics found.
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))

    # 首选数据源：注册库数据库中的 fold_metrics 表
    try:
        query = """
            SELECT t.config_name, fm.fold_id, fm.ic AS ic_mean
            FROM fold_metrics fm
            JOIN prediction_sets p ON fm.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE t.family = 'gbm'
              AND p.split != 'holdout'
        """
        params: list = []
        if label is not None:
            query += " AND t.label = ?"
            params.append(label)
        rows = db.execute(query, params).fetchall()
    except sqlite3.Error as exc:
        warnings.warn(
            f"fold_metrics query failed for {case_study_id} (falling back to parquet): {exc}",
            stacklevel=2,
        )
        rows = []
    db.close()

    if rows:
        df = pl.DataFrame(
            {
                "config_name": [r[0] for r in rows],
                "fold_id": [r[1] for r in rows],
                "ic_mean": [r[2] for r in rows],
            },
        )
        df = df.with_columns(pl.lit(case_study_id).alias("dataset"))
        return df

    # 备用数据源：训练目录中的 Parquet 文件
    db = sqlite3.connect(str(db_path))
    t_query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'gbm'"
    t_params: list = []
    if label is not None:
        t_query += " AND label = ?"
        t_params.append(label)
    t_rows = db.execute(t_query, t_params).fetchall()
    db.close()

    frames = []
    for t_hash, config_name in t_rows:
        fm_path = case_dir / "run_log" / "training" / t_hash / "fold_metrics.parquet"
        if not fm_path.exists():
            continue
        try:
            df = pl.read_parquet(fm_path)
            if "config_name" not in df.columns:
                df = df.with_columns(pl.lit(config_name).alias("config_name"))
            if "dataset" not in df.columns:
                df = df.with_columns(pl.lit(case_study_id).alias("dataset"))
            frames.append(df)
        except Exception as exc:
            warnings.warn(f"Failed to read fold metrics {fm_path}: {exc}", stacklevel=2)
            continue

    if not frames:
        return None

    return pl.concat(frames)


# ---------------------------------------------------------------------------
# 逐日 IC 时间序列 + 识别统计上无法区分的配置
# ---------------------------------------------------------------------------


def load_daily_metrics_series(
    case_study_id: str,
    prediction_hash: str,
) -> pl.DataFrame:
    # 中文说明
    # 加载或计算单个预测集每一折的逐日 IC 序列。
    #
    # 优先使用已有的 `daily_metrics.parquet`。较早注册的预测
    # 可能缺少这一派生文件，此时根据原始验证集预测计算相同的
    # 序列，不写入注册库。只有在两种数据文件均不可用时
    # 才返回空数据框。
    """Load or compute the per-fold daily IC series for one prediction set.

    Prefer `daily_metrics.parquet` when present. Older registered predictions
    may lack that derived artifact, so compute the same series from their raw
    validation predictions without writing into the registry. Returns an empty
    frame only when neither artifact is available.
    """
    case_dir = get_case_study_dir(case_study_id)
    path = case_dir / "run_log" / "predictions" / prediction_hash / "daily_metrics.parquet"
    if path.exists():
        # ml4t-diagnostic 0.1.2 之前写入的文件将某日未定义的 IC 记为
        # NaN，而非 null。在此统一表示方式，使所有调用方遵循同一约定。
        return pl.read_parquet(path).with_columns(
            pl.when(pl.col("ic").is_finite()).then(pl.col("ic")).otherwise(None).alias("ic")
        )

    predictions = load_predictions(
        case_study_id,
        prediction_hash=prediction_hash,
        split="validation",
    )
    if predictions.is_empty():
        return pl.DataFrame()

    from ml4t.diagnostic.metrics import cross_sectional_ic_series

    entity_col = next(
        (column for column in ("symbol", "product") if column in predictions.columns),
        None,
    )
    join_columns = ["timestamp", *([entity_col] if entity_col else [])]
    fold_series = []
    for fold_id in predictions["fold_id"].unique().drop_nulls().sort().to_list():
        fold = predictions.filter(pl.col("fold_id") == fold_id)
        series = cross_sectional_ic_series(
            fold.select(*join_columns, "y_score"),
            fold.select(*join_columns, "y_true"),
            pred_col="y_score",
            ret_col="y_true",
            date_col="timestamp",
            entity_col=entity_col,
            method="spearman",
            min_obs=5,
        )
        fold_series.append(
            series.rename({"timestamp": "date"}).with_columns(fold_id=pl.lit(fold_id))
        )
    return pl.concat(fold_series) if fold_series else pl.DataFrame()


def indistinguishable_groups(
    metrics: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
) -> pl.DataFrame:
    # 中文说明
    # 将 HAC 置信区间重叠的行归入统计上无法区分的组。
    #
    # 按 IC 点估计值顺序扫描，为每行分配一个整数 ``group``：
    # 当且仅当某行的置信区间与扫描过程中维护的上界相交时，
    # 才将其归入当前组。可用于在排行榜上注明“在此置信水平下，
    # 第 N 组内的配置在统计上无法区分”。
    #
    # 返回在输入数据框中增加了 ``group`` 列的数据框。
    """Cluster rows whose HAC CIs overlap into indistinguishable groups.

    A simple sweep on the IC point estimate that emits a ``group`` integer per
    row: rows are in the same group iff their CIs intersect with the running
    upper bound. Useful for annotating leaderboards with "configs in group N
    are statistically indistinguishable at this CI level".

    Returns the input frame augmented with a ``group`` column.
    """
    if metrics.height == 0 or any(c not in metrics.columns for c in (ic_col, lo_col, hi_col)):
        return metrics

    ordered = metrics.sort(ic_col, descending=True, nulls_last=True)
    rows = list(ordered.iter_rows(named=True))
    groups: list[int] = []
    g = 0
    running_lo = float("inf")
    for r in rows:
        ic = r.get(ic_col)
        lo = r.get(lo_col)
        hi = r.get(hi_col)
        if ic is None or lo is None or hi is None:
            groups.append(-1)
            continue
        if not groups:
            groups.append(g)
            running_lo = float(lo)
            continue
        if float(hi) >= running_lo:
            groups.append(g)
            running_lo = max(running_lo, float(lo))
        else:
            g += 1
            groups.append(g)
            running_lo = float(lo)

    return ordered.with_columns(pl.Series("group", groups))


def _align_date_dtype(keyed: dict[str, pl.DataFrame], date_col: str) -> dict[str, pl.DataFrame]:
    # 中文说明
    # 统一 *keyed* 中 ``date_col`` 的数据类型，以便通过连接求交集。
    #
    # 同一个注册库可能用两种方式表示同一个交易日：etfs 的预测文件中，
    # 有 277 个将 ``timestamp`` 存为 ``Date``，另有 123 个存为零点的 ``Datetime``，
    # 因为注册这些模型族所用的笔记本编写时间相隔数月。
    # 连接键的数据类型不匹配时，连接操作会抛出 ``SchemaError``，而非返回空结果，
    # 因此跨模型族的比较会直接失败。
    #
    # 将 ``Date`` 扩展为 ``Datetime`` 不会损失信息：日期转换为当天零点，
    # 与已有日期时间类型的记录一致。因此，两种类型同时出现时，
    # 一律按此方向转换。反向转换会截掉实际的日内时间，因此从不采用：
    # 如果案例研究包含真正的日内时间戳，就予以保留。若它还包含日期类型的行，
    # 交集就会为空，这如实反映了
    # 两个集合没有共同键。遇到这两种类型以外的数据类型则保留原样，
    # 交由连接操作拒绝，因为擅自猜测转换方式会造出没有依据的数据。
    """*keyed* with ``date_col`` brought to one dtype, so the intersection join can run.

    One registry can hold both conventions for the same trading day: etfs stores
    ``timestamp`` as ``Date`` in 277 of its prediction files and as midnight ``Datetime``
    in 123, because the families were registered by notebooks written months apart. A
    join on mismatched key dtypes raises ``SchemaError`` rather than returning nothing,
    so comparing across those families failed outright.

    Widening ``Date`` to ``Datetime`` is lossless - a date becomes midnight, which is
    what the datetime-typed rows already carry - so it is the direction taken whenever
    both appear. Narrowing would truncate a genuine time of day, so it is never taken:
    a case study whose timestamps really are intraday keeps them, and if it also holds
    date-typed rows the intersection comes back empty, which is the true answer about
    two sets that do not share keys. Anything other than these two dtypes is left alone
    for the join to reject, because guessing a cast for it would be a fabrication.
    """
    dtypes = {frame.schema[date_col] for frame in keyed.values()}
    if len(dtypes) < 2 or not dtypes <= {pl.Date, *(pl.Datetime(u) for u in ("ms", "us", "ns"))}:
        return keyed
    target = next(dt for dt in dtypes if dt != pl.Date)
    return {
        name: (
            frame.with_columns(pl.col(date_col).cast(target))
            if frame.schema[date_col] == pl.Date
            else frame
        )
        for name, frame in keyed.items()
    }


def common_sample_daily_ic(
    predictions: dict[str, pl.DataFrame],
    *,
    entity_col: str = "symbol",
    date_col: str = "timestamp",
    score_col: str = "y_score",
    target_col: str = "y_true",
) -> tuple[dict[str, float], int, int]:
    # 中文说明
    # 在多个预测集共有的行上计算各预测集的逐日秩 IC。
    #
    # 即使两个模型族评分所覆盖的验证日期*数量*相同，它们仍可能
    # 不可比：序列模型会丢弃预热期的行，而非序列模型会保留这些行，因此同一天
    # 两个模型族的横截面样本也可能不同。此时比较已存储的 IC，反映的既是模型差异，
    # 也是样本差异。
    #
    # 这里按完全匹配的 ``(entity, date)`` 键取交集，再用保留下来的行
    # 重新计算逐日横截面 Spearman 相关系数。
    #
    # **仅对键取交集还不够，还需对日期再取一次交集。** 如果某个模型在某一天
    # 给出的得分完全相同，则该模型当天的横截面秩相关系数
    # 未定义，并非为零，而其他模型当天仍可能有确定的相关系数。如果各模型
    # 分别剔除这些日期，各自的均值就会基于不同的日期集合，
    # 本函数要消除的样本差异便会在下一步重新出现。因此，先计算每个模型的
    # 逐日 IC，再对各模型 IC 有定义的日期取交集，仅保留**所有**模型的 IC 均有定义的日期，
    # 并在这一集合上计算每个均值。若某天的实体少于两个，则所有模型当天的 IC
    # 都未定义，该日期也会从同一交集中剔除。
    #
    # 返回的计数也对应这一集合。如果改为报告键交集的计数，就会夸大比较覆盖的日期数，
    # 多报的天数恰好等于第二次取交集时剔除的天数，而读者要判断这项比较，
    # 恰恰需要知道这个数。
    #
    # 列名默认采用 :func:`load_predictions` 返回的列名（``y_score``、``y_true``），
    # 该函数是这些数据框唯一受支持的来源。
    #
    # 返回 ``({name: mean_daily_ic}, n_dates, n_rows_per_set)``。
    """Daily rank IC for several prediction sets over the rows all of them share.

    Two families can be scored over the same *number* of validation dates and still not be
    comparable: sequence models drop the warm-up rows a flat model keeps, so the same date can
    carry a different cross-section in each. Comparing the stored ICs then measures the samples
    as much as the models.

    This intersects on exact ``(entity, date)`` keys and recomputes the daily cross-sectional
    Spearman correlation on what survives.

    **Intersecting the keys is not sufficient, and the second intersection is why.** A date
    whose scores are constant within one model has no cross-sectional correlation there - the
    rank correlation is undefined, not zero - while the other models still have one. Dropping
    those per model leaves each mean taken over a different set of dates, which is the sample
    difference this function exists to remove, reintroduced one step later. So every model's
    daily IC is computed first, the dates where **all** of them are defined are intersected, and
    every mean is taken over that set. Dates with fewer than two entities are undefined for every
    model at once and fall out of the same intersection.

    The returned counts describe the same set. Reporting the key intersection instead would
    overstate the comparison by however many dates the second intersection removed, which is
    exactly the number a reader would need to judge it.

    Column names default to what :func:`load_predictions` returns (``y_score``, ``y_true``),
    which is the only supported source for these frames.

    Returns ``({name: mean_daily_ic}, n_dates, n_rows_per_set)``.
    """
    if not predictions:
        return {}, 0, 0

    keyed = {
        name: df.select(entity_col, date_col, score_col, target_col).unique(
            subset=[entity_col, date_col]
        )
        for name, df in predictions.items()
    }
    keyed = _align_date_dtype(keyed, date_col)
    common: pl.DataFrame | None = None
    for frame in keyed.values():
        keys = frame.select(entity_col, date_col)
        common = keys if common is None else common.join(keys, on=[entity_col, date_col])
    if common is None or common.is_empty():
        return {}, 0, 0

    per_day: dict[str, pl.DataFrame] = {}
    scored_dates: pl.DataFrame | None = None
    for name, frame in keyed.items():
        sample = frame.join(common, on=[entity_col, date_col])
        daily = (
            sample.group_by(date_col)
            .agg(
                pl.corr(
                    pl.col(score_col).rank(), pl.col(target_col).rank(), method="pearson"
                ).alias("ic"),
                pl.len().alias("n"),
            )
            # 同时处理未定义值的两种表示。当一侧的方差为零时，例如某天的得分全部相等，
            # `pl.corr` 返回 NaN 而非 null。`is_not_null()` 对
            # NaN 返回真，因此仅按是否为 null 进行筛选曾让这些日期通过，
            # 导致 NaN 进入均值。
            .filter((pl.col("n") >= 2) & pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
            .select(date_col, "ic")
        )
        per_day[name] = daily
        dates = daily.select(date_col)
        scored_dates = dates if scored_dates is None else scored_dates.join(dates, on=date_col)

    if scored_dates is None or scored_dates.is_empty():
        return {name: float("nan") for name in keyed}, 0, 0

    ics = {
        name: float(daily.join(scored_dates, on=date_col)["ic"].mean())
        for name, daily in per_day.items()
    }
    shared_rows = common.join(scored_dates, on=date_col)
    return ics, scored_dates.height, shared_rows.height


def align_join_clock(
    frame: pl.DataFrame, dtype: pl.Datetime, column: str = "timestamp"
) -> pl.DataFrame:
    # 中文说明
    # 将时间戳列转换为 `dtype`，避免按该列连接时因类型差异而悄然匹配不到任何行。
    #
    # 预测文件与面板数据文件的时间单位不同，有时时区也不同。
    # 序列模型的处理流程会将数据框转入 pandas 再转回，pandas 的 ``datetime64[ns]`` 转回后
    # 单位为 ``us``，与面板写入时的单位不同；时区信息也可能在这一过程中丢失。
    # 这些时间戳表示的时刻完全相同。
    #
    # **这种差异是有意保留的，不得在源头统一。**
    # ``artifact_digest.value_digest`` 对时间单位敏感，且
    # ``computation.expected_prediction_keys.digest`` 根据该列计算，因此改写存储的
    # 时间单位会改变每次已注册序列模型运行的 ``training_hash``。为了消除表示形式的
    # 差异而更改整个注册库的键，是这里代价最高的错误。
    #
    # 因此，应在每个执行连接的位置统一类型，这正是本函数的用途。原本表示 UTC 却不带
    # 时区的值会被标记为 UTC，而非一律移除时区。先设置时区再转换类型，
    # 因为直接将不带时区的列转换为带时区的类型，会对时间值执行转换，
    # 而非仅为其标记时区。
    #
    # `crypto_perps_funding/13_backtest.py::on_clock_dtype` 针对该笔记本自身的时间基准实现了相同功能。
    # 它编写在先，暂时保留原处，因为修改代码单元需要重新执行笔记本。
    # 下次运行该笔记本时，再将该函数并入本函数。
    """Put one timestamp column on `dtype`, so a join on it cannot silently match nothing.

    Prediction artifacts and panel artifacts disagree on the time unit, and sometimes on the
    zone. The sequence path round-trips the frame through pandas, whose ``datetime64[ns]`` comes
    back as ``us`` rather than the unit the panel is written at, and the zone can be lost the
    same way. The instants are identical.

    **The divergence is deliberate and must not be unified at the source.**
    ``artifact_digest.value_digest`` is sensitive to the time unit, and
    ``computation.expected_prediction_keys.digest`` is taken over this column, so rewriting the
    stored unit would move ``training_hash`` for every registered sequence run. Reconciling a
    cosmetic difference by re-keying a registry is the most expensive mistake available here.

    So the normalization belongs at each join site, which is what this is. A naive value is
    stamped as the UTC it is rather than the zone being dropped from everything, and the replace
    comes before the cast because casting a naive column to a zoned dtype converts it instead of
    stamping it.

    `crypto_perps_funding/13_backtest.py::on_clock_dtype` is the same function against that
    notebook's own clock, written first and left in place because changing it is a code-cell edit
    that costs an execution. Fold it into this one when that notebook next runs.
    """
    have = frame.schema[column]
    if have == dtype:
        return frame
    stamp = pl.col(column)
    if getattr(have, "time_zone", None) is None and dtype.time_zone is not None:
        stamp = stamp.dt.replace_time_zone("UTC")
    elif getattr(have, "time_zone", None) is not None and dtype.time_zone is None:
        stamp = stamp.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    return frame.with_columns(stamp.cast(dtype))
