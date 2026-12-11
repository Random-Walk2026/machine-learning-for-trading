# 中文说明
# 为案例研究分析笔记本提供跨数据集分析功能。
#
# 通过直接查询注册库，取代各笔记本各自加载 JSON 的做法。
# 每个函数都返回可直接用于分析和可视化的 Polars DataFrame。
#
# 用法::
#
#     from case_studies.utils.analytics import (
#         CASE_STUDY_IDS, PRIMARY_LABELS, SHORT_NAMES, DATASET_META,
#         load_model_ic, load_best_ic_per_family, load_chapter_backtests,
#     )
"""Cross-dataset analytics for case study insights notebooks.

Replaces per-notebook JSON-loading patterns with direct registry queries.
Each function returns a Polars DataFrame ready for analysis and visualization.

Usage::

    from case_studies.utils.analytics import (
        CASE_STUDY_IDS, PRIMARY_LABELS, SHORT_NAMES, DATASET_META,
        load_model_ic, load_best_ic_per_family, load_chapter_backtests,
    )
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from case_studies.utils.backtest_presets import cost_view, strategy_view
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from utils.paths import REPO_ROOT, get_case_study_dir

CASE_STUDY_META = {
    "etfs": {"display_name": "ETFs", "chapter_track": "Ch6 to Ch21"},
    "crypto_perps_funding": {
        "display_name": "Crypto Perps Funding",
        "chapter_track": "Ch6 to Ch12",
    },
    "nasdaq100_microstructure": {
        "display_name": "NASDAQ-100 Microstructure",
        "chapter_track": "Ch6 to Ch12",
    },
    "sp500_equity_option_analytics": {
        "display_name": "S&P 500 Equity+Options",
        "chapter_track": "Ch6 to Ch21",
    },
    "us_firm_characteristics": {
        "display_name": "US Firm Characteristics",
        "chapter_track": "Ch6 to Ch14",
    },
    "fx_pairs": {"display_name": "FX Pairs", "chapter_track": "Ch6 to Ch17"},
    "cme_futures": {"display_name": "CME Futures", "chapter_track": "Ch6 to Ch17"},
    "sp500_options": {
        "display_name": "S&P 500 Options",
        "chapter_track": "Ch6 to Ch21",
    },
    "us_equities_panel": {
        "display_name": "US Equities Panel",
        "chapter_track": "Ch6 to Ch14",
    },
}

DISPLAY_NAMES = {k: v["display_name"] for k, v in CASE_STUDY_META.items()}
CHAPTER_TRACKS = {k: v["chapter_track"] for k, v in CASE_STUDY_META.items()}

# ---------------------------------------------------------------------------
# 统一的元数据定义（以此为唯一来源，取代笔记本中重复定义的字典）
# ---------------------------------------------------------------------------

CASE_STUDY_IDS = list(CASE_STUDY_META.keys())

PRIMARY_LABELS = {
    "etfs": "fwd_ret_21d",
    "crypto_perps_funding": "fwd_ret_8h",
    "nasdaq100_microstructure": "fwd_ret_15m",
    "sp500_equity_option_analytics": "fwd_ret_5d",
    "us_firm_characteristics": "fwd_ret_1m",
    "fx_pairs": "fwd_ret_1d",
    "cme_futures": "fwd_ret_5d",
    "sp500_options": "ret_to_expiry",
    "us_equities_panel": "fwd_ret_1d",
}

SHORT_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NQ100",
    "sp500_equity_option_analytics": "SP500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX",
    "cme_futures": "CME Futures",
    "sp500_options": "SP500 Options",
    "us_equities_panel": "US Equities",
}

DATASET_META = {
    "etfs": {"frequency": "Daily", "entities": 99, "horizon": "21d"},
    "crypto_perps_funding": {"frequency": "8-hourly", "entities": 21, "horizon": "8h"},
    "nasdaq100_microstructure": {"frequency": "15-min", "entities": 114, "horizon": "15m"},
    "sp500_equity_option_analytics": {"frequency": "Daily", "entities": 638, "horizon": "5d"},
    "us_firm_characteristics": {"frequency": "Monthly", "entities": 2483, "horizon": "1m"},
    "fx_pairs": {"frequency": "Daily", "entities": 20, "horizon": "1d"},
    "cme_futures": {"frequency": "Daily", "entities": 30, "horizon": "5d"},
    "sp500_options": {"frequency": "Daily", "entities": 612, "horizon": "dh-10d"},
    "us_equities_panel": {"frequency": "Daily", "entities": 3199, "horizon": "1d"},
}

CADENCE_MAP = {
    "etfs": "monthly",
    "crypto_perps_funding": "8-hourly",
    "nasdaq100_microstructure": "15-min",
    "cme_futures": "monthly",
    "fx_pairs": "daily",
    "sp500_equity_option_analytics": "monthly",
    "sp500_options": "monthly",
    "us_equities_panel": "daily",
    "us_firm_characteristics": "monthly",
}


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _cs_dir(case_study: str | None = None) -> Path:
    # 中文说明
    # 解析案例研究根目录，遵循 ML4T_OUTPUT_DIR 的设置以实现测试隔离。
    """Resolve case study root, respecting ML4T_OUTPUT_DIR for test isolation."""
    import os

    output_dir = os.environ.get("ML4T_OUTPUT_DIR")
    if output_dir:
        base = Path(output_dir)
        if case_study and (base / case_study / "run_log" / "registry.db").exists():
            return base
    return REPO_ROOT / "case_studies"


def registry_path(case_study: str) -> Path:
    return _cs_dir(case_study) / case_study / "run_log" / "registry.db"


# :func:`load_model_ic` 文档列出的列，即使结果为空也会保留。查询没有匹配行很常见，
# 例如预览工作区刚刚建立，或某个案例研究尚未运行模型阶段。
# 调用方仅凭返回结果的形状，无法区分这种正常情况与查询故障。
# 不过，调用方可以继续运行：`frame["prediction_hash"]` 和 `frame.filter(...)` 在保留列结构的
# 空数据框上都能正常工作，在完全没有列的 `pl.DataFrame()` 上则会抛出异常。
# 调用方收到的仍是空结果，固定的只是结果的形状。
MODEL_IC_SCHEMA: dict[str, pl.DataType] = {
    "family": pl.String,
    "config_name": pl.String,
    "label": pl.String,
    "split": pl.String,
    "checkpoint_value": pl.Int64,
    "prediction_hash": pl.String,
    "ic_mean": pl.Float64,
    "ic_std": pl.Float64,
    "ic_n_days": pl.Float64,
    "case_study": pl.String,
    "coverage_enforced": pl.Boolean,
}


def _has_column(db_path: Path, table: str, column: str) -> bool:
    # 中文说明
    # 此注册库中的 ``table`` 是否含有 ``column`` 列。
    #
    # 每当出现新指标，指标表就会扩充列，因此注册库中有哪些列，
    # 取决于上次写入的时间以及其中记录的任务类型。在 SELECT 中引用不存在的列
    # 会直接报错，而不会返回空值。
    """Whether ``table`` in this registry carries ``column``.

    The metrics tables are widened as new metrics appear, so which columns a registry has
    depends on when it was last written and which task types it holds. Naming an absent column
    in a SELECT is a hard error, not a null.
    """
    # 使用 `closing`，而非单独使用 `with`：sqlite3.Connection 的上下文管理器会提交或回滚
    # 事务，但会让连接保持打开。因此，以前这里每调用一次就会泄漏一个连接，
    # 解释器发出的 "ResourceWarning: unclosed database" 也会出现在渲染结果中。
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
            return any(row[1] == column for row in db.execute(f"PRAGMA table_info({table})"))
    except sqlite3.Error:
        return False


def _query(db_path: Path, sql: str, params: tuple = ()) -> pl.DataFrame:
    # 中文说明
    # 在注册库上执行 SQL 并返回 Polars DataFrame。
    """Execute SQL on a registry and return a Polars DataFrame."""
    if not db_path.exists():
        return pl.DataFrame()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            return pl.DataFrame()
        return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 模型 IC 查询
# ---------------------------------------------------------------------------


def load_model_ic(
    families: list[str] | str | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
    require_full_coverage: bool = True,
    exclude_prediction_hashes: Iterable[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从各案例研究中加载指定模型族的 IC 指标。
    #
    # 返回的 DataFrame 包含以下列：
    #     case_study, family, config_name, label, split,
    #     checkpoint_value, ic_mean, ic_std, ic_n_days
    #
    # 返回 ``ic_n_days``，是为了让调用方在并列比较两个模型族时，
    # 可以核查评分时段是否确实一致，而不必凭假设。下述覆盖门槛
    # 在每个 ``(split, family, label)`` 组内单独计算，因此即使不同模型族
    # 的最大覆盖天数不同，按各自标准也都算完全覆盖。此时比较的其实是
    # 不同的时间窗口，却不会有任何提示。
    #
    # 同一模型族中的预测集可能按不同数量的决策日评分，
    # 因为即使某次运行中途失败，已完成的交叉验证折仍会留下记录。
    # 各预测集的得分是各自在不同时段内的平均值，因此比较得分时，
    # 时段的影响和模型的影响同样重要，而且较短的窗口通常得分更高。
    # 因此，在返回结果前，每个 ``(split, family, label)`` 组内只保留
    # ``ic_n_days`` 达到最大值的行。
    #
    # 排序规则完全确定：先按 ``ic_mean`` 降序排列，再按
    # ``prediction_hash`` 排列。因此，调用方在并列时取第一行，
    # 在任何机器上都会得到同一行。
    #
    # **此查询用于诊断，不用于选择配置。** 流程中的任何环节都不会根据 IC
    # 排名选择配置。选择配置的依据是验证集回测的夏普比率。
    # 见 ``reference/CASE_STUDY_PIPELINE.md``。
    #
    # 参数
    # ----------
    # families : str 或 str 列表，可选
    #     仅保留指定的模型族（例如 "linear"、["gbm", "deep_learning"]）。
    #     传入 None 时返回所有模型族。
    # split : str
    #     用于筛选预测结果的数据划分（验证集 "validation" 或留出集 "holdout"）。
    # case_studies : str 列表，可选
    #     要查询的案例研究。None = 全部。
    # require_full_coverage : bool
    #     每个 (split, family, label) 组仅保留覆盖天数最多的行。设为 False
    #     可列出所有已评分的结果，但这些行的得分不能直接
    #     相互比较。
    # exclude_prediction_hashes : str 可迭代对象，可选
    #     要排除的预测集。此筛选既用于覆盖门槛计算**内部**，也用于外层查询，
    #     因而被排除的行无法决定其余行必须达到的最大覆盖天数。
    #     等到查询返回后再排除，效果不同：
    #     门槛取自整个候选集的最大值。如果被排除的行覆盖天数最多，
    #     同族其余各行就都会被筛掉，整个模型族随之消失，
    #     而不会退回到该族剩余的最佳运行。
    #     通常需要排除的是已退役的版本，而这类旧版本的记录
    #     恰恰可能具有最高覆盖天数。
    """Load IC metrics across case studies for specified model families.

    Returns a DataFrame with columns:
        case_study, family, config_name, label, split,
        checkpoint_value, ic_mean, ic_std, ic_n_days

    ``ic_n_days`` is returned so a caller placing two families side by side can
    check the periods actually match rather than assume it. The coverage bar
    below is taken within each ``(split, family, label)``, so families reaching
    different maxima are each full-coverage by their own measure and compare
    across different windows without anything saying so.

    A model family can hold prediction sets scored over different numbers of
    decision days, because a run that failed partway still registers rows for the
    folds it completed. Their scores are averages over different periods, so
    comparing them measures the periods as much as the models, and the shorter
    window usually scores higher. Rows are therefore restricted to the maximum
    ``ic_n_days`` within each ``(split, family, label)`` before anything is
    returned.

    Ordering is fully determined: ``ic_mean`` descending, then
    ``prediction_hash``, so a caller taking the first row of a tie gets the same
    row on every machine.

    **This is a diagnostic query, not a selection.** Ranking configurations by IC
    selects nothing anywhere in the pipeline; a configuration is chosen on
    validation backtest Sharpe. See ``reference/CASE_STUDY_PIPELINE.md``.

    Parameters
    ----------
    families : str or list of str, optional
        Filter to specific families (e.g. "linear", ["gbm", "deep_learning"]).
        None returns all families.
    split : str
        Prediction split to filter by ("validation" or "holdout").
    case_studies : list of str, optional
        Case studies to query. None = all.
    require_full_coverage : bool
        Keep only the maximum-coverage rows per (split, family, label). Set False
        for an inventory of everything scored, which cannot be compared across
        rows.
    exclude_prediction_hashes : iterable of str, optional
        Prediction sets to drop. Applied **inside** the coverage bar as well as
        outside it, so an excluded row cannot set the maximum the surviving rows
        are then measured against. Excluding after the query returns is not the
        same operation: the bar is the population's maximum, so an excluded row
        holding the highest coverage removes every remaining member of its family
        and the family disappears rather than falling back to its best remaining
        run. Retirement is the usual reason to exclude, and a retired generation
        is exactly the kind of row that can hold the highest coverage.
    """
    if isinstance(families, str):
        families = [families]
    cs_list = case_studies or CASE_STUDY_IDS
    excluded = list(exclude_prediction_hashes) if exclude_prediction_hashes is not None else None
    excluded_json = json.dumps(excluded) if excluded else None

    frames = []
    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            continue

        family_clause = ""
        params: list = []
        if families:
            placeholders = ",".join("?" * len(families))
            family_clause = f"AND t.family IN ({placeholders})"
            params.extend(families)

        params.append(split)

        # 早于逐日不确定性指标回填的注册库根本没有
        # ``ic_mean_daily`` 列，因此要先检查该列是否存在，再引用它。
        with closing(sqlite3.connect(str(db_path))) as probe_con:
            pm_cols = {row[1] for row in probe_con.execute("PRAGMA table_info(prediction_metrics)")}
        ic_expr = (
            "COALESCE(pm.ic_mean_daily, pm.ic_mean)" if "ic_mean_daily" in pm_cols else "pm.ic_mean"
        )
        # 回填之前的注册库没有覆盖天数列，正在回填的注册库则可能
        # 已有该列，但列中还没有值。这两种情况下，
        # 都无法证明各行覆盖相同的决策日。如果使用下方的子句，
        # 结果会是空集，而不会在未经筛选的情况下
        # 返回所有行。除了检查列是否存在，还要检查其中是否有可用值，
        # 并逐行报告是否实际执行了覆盖检查。这样既能避免在旧注册库上
        # 直接报错，也能避免调用方误以为一项从未执行的检查
        # 已经生效。
        coverage_usable = False
        if "ic_n_days" in pm_cols:
            with closing(sqlite3.connect(str(db_path))) as probe_con:
                coverage_usable = (
                    probe_con.execute(
                        "SELECT 1 FROM prediction_metrics WHERE ic_n_days IS NOT NULL LIMIT 1"
                    ).fetchone()
                    is not None
                )
        coverage_enforced = require_full_coverage and coverage_usable
        # 在覆盖天数子查询的候选集中就排除指定行，而不是等子查询返回结果后再排除。
        # 门槛是对该候选集取 MAX 得到的，因此如果把应排除的行留在其中，
        # 它就可能把门槛抬高到调用方请求的所有行都无法达到的水平。
        coverage_population = (
            "SELECT prediction_hash FROM prediction_sets "
            "WHERE prediction_hash NOT IN (SELECT value FROM json_each(?))"
            if excluded_json
            else None
        )
        coverage_clause = (
            full_coverage_prediction_sql("p", "t", "pm", population_subquery=coverage_population)
            if coverage_enforced
            else ""
        )
        # 按各片段在下方 SQL 中出现的顺序绑定参数：先绑定覆盖天数子查询的参数，
        # 再绑定外层排除条件的参数。
        if coverage_clause and excluded_json:
            params.append(excluded_json)
        exclusion_clause = ""
        if excluded_json:
            exclusion_clause = "AND p.prediction_hash NOT IN (SELECT value FROM json_each(?))"
            params.append(excluded_json)
        # 上面的检查允许旧注册库缺少该列。如果仍在查询中选取它，
        # 这些注册库就会报 `no such column` 错误。
        n_days_expr = "pm.ic_n_days" if "ic_n_days" in pm_cols else "NULL"

        sql = f"""
            SELECT
                t.family,
                t.config_name,
                t.label,
                p.split,
                p.checkpoint_value,
                p.prediction_hash,
                -- Daily-pooled IC is the statistic the HAC interval, `13_model_analysis`,
                -- and the book's Table 14.3 all report; `ic_mean` is the legacy fold-mean
                -- kept only as a fallback for rows predating the daily backfill. Ranking on
                -- the legacy column while quoting the daily interval mixes two statistics.
                {ic_expr} AS ic_mean,
                pm.ic_std,
                {n_days_expr} AS ic_n_days
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE 1=1 {family_clause}
              AND p.split = ?
              {degenerate_prediction_sql("p.prediction_hash")}
              {coverage_clause}
              {exclusion_clause}
            ORDER BY ic_mean DESC NULLS LAST, p.prediction_hash ASC
        """
        df = _query(db_path, sql, tuple(params))
        if len(df) > 0:
            # 将列转换为预期类型（处理空聚合结果产生的 Null 类型列）
            col_types = {"checkpoint_value": pl.Int64, "ic_mean": pl.Float64, "ic_std": pl.Float64}
            casts = [
                pl.col(c).cast(t, strict=False) for c, t in col_types.items() if c in df.columns
            ]
            if casts:
                df = df.with_columns(casts)
            frames.append(
                df.with_columns(
                    pl.lit(cs_id).alias("case_study"),
                    pl.lit(coverage_enforced).alias("coverage_enforced"),
                )
            )

    if not frames:
        return pl.DataFrame(schema=MODEL_IC_SCHEMA)
    return pl.concat(frames, how="diagonal")


def load_classification_metrics(
    families: list[str] | str | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从注册库加载分类指标（AUC-ROC、准确率等）。
    #
    # ``auc`` 是横截面 AUC：先在每个日期的横截面内计算，再取平均值，计算方式与 IC 相同。
    # 结果行按这一指标排序。同时原样保留 ``auc_roc``：
    # 它将一个交叉验证折内所有 ``(entity, date)`` 行合并起来计算一条 ROC 曲线，
    # 因此正例率随时间的变化也可能提高模型的得分。在 ``us_firm_characteristics`` 中，
    # 每月横截面的类别分布接近平衡，两种 AUC 的差异在 0.0002 以内。
    # 而在 ``sp500_equity_option_analytics`` 中，两者明显不同：合并计算的 AUC 为 0.5308，
    # 横截面 AUC 为 0.5063。以往按合并值排名，部分反映的其实是日期的影响。
    #
    # 未计算横截面 AUC 时，``auc`` 为空值：可能是注册库写入时尚无该指标，
    # 也可能是某行对应的横截面样本太少，无法得到平均值。绝不用
    # ``auc_roc`` 填补空值，否则读者无法判断一行记录的是哪种指标，
    # 排序时也会把两种指标混在一起比较。``auc`` 为空的行排在最后，
    # 这些行之间按 ``auc_roc`` 排序。
    #
    # 返回的 DataFrame 包含以下列：
    #     case_study, family, config_name, label, split,
    #     ic_mean, auc, auc_roc, accuracy, balanced_accuracy, log_loss, brier_score, auc_pr
    """Load classification metrics (AUC-ROC, accuracy, etc.) from registries.

    ``auc`` is the cross-sectional AUC - computed within each date and then averaged, the same
    shape as IC - and it is what the rows are ordered by. ``auc_roc`` is carried alongside it
    unchanged: that one pools every ``(entity, date)`` row in a fold into a single ROC, so it
    also rewards a model for the base rate moving through time. The two agree to 0.0002 in
    ``us_firm_characteristics``, whose monthly cross-section is close to balanced, and part
    company in ``sp500_equity_option_analytics`` at 0.5308 pooled against 0.5063
    cross-sectional. Ranking on the pooled figure was ranking partly on the calendar.

    ``auc`` is null where no cross-sectional AUC was computed - a registry written before the
    metric existed, or a row whose cross-section is too thin to average one. It is never filled
    in from ``auc_roc``, because a reader cannot then tell which figure a row is carrying, and
    ordering would rank the two against each other. Rows with a null ``auc`` sort last, by
    ``auc_roc`` among themselves.

    Returns a DataFrame with columns:
        case_study, family, config_name, label, split,
        ic_mean, auc, auc_roc, accuracy, balanced_accuracy, log_loss, brier_score, auc_pr
    """
    if isinstance(families, str):
        families = [families]
    cs_list = case_studies or CASE_STUDY_IDS

    frames = []
    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            continue

        family_clause = ""
        params: list = []
        if families:
            placeholders = ",".join("?" * len(families))
            family_clause = f"AND t.family IN ({placeholders})"
            params.extend(families)

        params.append(split)

        # `auc` 只取横截面 AUC，缺失时留空。如果某行没有横截面 AUC，
        # 用合并计算的 AUC 代替并不正确，因为仅凭该列无法区分
        # 产生 NULL 的两种情况：一种是注册库写入时尚无此指标
        # （`_declare_uncertainty_columns` 会在打开每个注册库时通过 ALTER 添加该列，
        # 所以列存在，但值为空），另一种是当前行对应的横截面样本太少，
        # 无法计算平均值。合并计算的 AUC 会以 `auc_roc` 原样返回，
        # 需要它的调用方可以通过明确标示其含义的列名取得该值。
        has_daily = _has_column(db_path, "prediction_metrics", "auc_mean_daily")
        auc_select = ("pm.auc_mean_daily" if has_daily else "NULL") + " AS auc"
        # 使用两个排序键，这样即使某个注册库完全没有横截面 AUC，返回行的顺序也有明确定义，
        # 不会因为唯一的排序键全为 NULL 而以任意顺序返回。
        auc_order = "pm.auc_mean_daily DESC NULLS LAST, pm.auc_roc" if has_daily else "pm.auc_roc"

        sql = f"""
            SELECT
                t.family,
                t.config_name,
                t.label,
                p.split,
                pm.ic_mean,
                {auc_select},
                pm.auc_roc,
                pm.accuracy,
                pm.balanced_accuracy,
                pm.log_loss,
                pm.brier_score,
                pm.auc_pr,
                pm.task_type
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE 1=1 {family_clause}
              AND p.split = ?
              AND pm.task_type = 'classification'
            ORDER BY {auc_order} DESC NULLS LAST
        """
        df = _query(db_path, sql, tuple(params))
        if len(df) > 0:
            # 如果某个注册库没有计算某项指标，对应列就全为空值，Polars 会将其读作 Null 类型：
            # 所有交叉验证折的横截面 IC 都无定义时，`ic_mean` 全为空值；
            # 所有横截面都无法算出 AUC 时，`auc` 全为空值；多分类记录从不产生
            # `auc_pr` / `log_loss` / `brier_score`，对应值也都为空。
            # 下方的拼接跨越多个注册库，同一列在一个库中为 Null、在另一个库中为 Float64 时，
            # 拼接会抛出异常，不会自动提升类型。显式转换类型，而非放宽拼接时的类型要求，
            # 还能在所有注册库的该列均为空值时保持返回结果的列类型一致。
            frames.append(
                df.with_columns(
                    *(
                        pl.col(column).cast(pl.Float64, strict=False)
                        for column in (
                            "ic_mean",
                            "auc",
                            "auc_roc",
                            "accuracy",
                            "balanced_accuracy",
                            "log_loss",
                            "brier_score",
                            "auc_pr",
                        )
                    ),
                    pl.lit(cs_id).alias("case_study"),
                )
            )

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal")


def load_best_ic_per_family(
    families: list[str] | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
    use_primary_label: bool = True,
    exclude_prediction_hashes: Iterable[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 返回每个案例研究中每个模型族 IC 最高的行（每个 family-case_study 组合一行）。
    #
    # ``load_model_ic`` 将候选范围限定为覆盖天数最多的预测集，
    # 因此相互比较的行均在相同的决策日上评分。
    # 得分完全相同时按 ``prediction_hash`` 决定先后，因此同一个注册库
    # 在任何环境中都会返回同一行。
    #
    # **此视图用于诊断，不用于选择配置。** 流程中没有任何环节依据 IC 排名，
    # 配置依据验证集回测的夏普比率选定。调用方可以用此视图展示
    # 某个模型族的最高得分，但不能根据这一结果决定用哪个配置
    # 进行交易或拟合。
    #
    # 返回字段包括 case_study、display_name、family、config_name、label、ic_mean、
    # ic_n_days，以及数据源中存在时的 ``prediction_hash``。覆盖门槛按模型族设定，
    # 因此调用方比较不同模型族时，可通过 ``ic_n_days`` 确认评分所用的
    # *天数*相同；要确认是否确实为同一批日期，则需通过 ``prediction_hash``
    # 加载相应记录加以核对。
    #
    # ``exclude_prediction_hashes`` 会传给 :func:`load_model_ic`，后者在计算覆盖门槛时
    # 应用排除条件，并在筛选结果行时再次应用。两处都很重要，
    # 调用方事后都无法补做：覆盖门槛是整个候选集的最大值，如果本应排除的行
    # 具有最高的 ``ic_n_days``，该族其余各行就会全部被筛掉。
    # 而本函数每个模型族只保留一行，如果在结果中筛掉某个族的第一名，
    # 整个族都会消失，不会自动递补第二名。
    # 无论哪种情况，调用方按名称查找该族时都会抛出异常。
    # 目录不记录谱系信息，所以通常需要排除的是已退役的版本，
    # 而这类旧版本的记录恰恰具有较高的覆盖天数。
    """Highest-IC row per family per case study (one row per family-case_study pair).

    Restricted to maximum-coverage prediction sets by ``load_model_ic``, so the
    rows compared against each other were scored over the same decision days.
    Exact ties resolve on ``prediction_hash``, so the same registry returns the
    same row everywhere.

    **A diagnostic view, not a selection.** IC ranks nothing in the pipeline; a
    configuration is chosen on validation backtest Sharpe. Callers that display
    a family's strongest score are using it correctly; a caller choosing what to
    trade or fit from this result is not.

    Returns: case_study, display_name, family, config_name, label, ic_mean,
    ic_n_days, and ``prediction_hash`` where the source carries it. The coverage
    bar is per family, so ``ic_n_days`` lets a caller comparing families confirm
    they were scored over the same *number* of days; ``prediction_hash`` is what
    lets it load the rows and confirm they were the same days.

    ``exclude_prediction_hashes`` is forwarded to :func:`load_model_ic`, which
    applies it inside the coverage bar and again in the row filter. Both
    placements matter and neither can be done by the caller afterwards: the
    coverage bar is a maximum over the population, so an excluded row holding the
    highest ``ic_n_days`` removes every surviving member of its family; and this
    function keeps one row per family, so filtering its result deletes a family
    whose leader was excluded instead of falling back to the runner-up. A caller
    that looks its families up by name raises either way. The catalog carries no
    lineage, so retirement is the usual reason to exclude, and a retired
    generation is exactly the kind of row that holds high coverage.
    """
    all_ic = load_model_ic(
        families,
        split=split,
        case_studies=case_studies,
        exclude_prediction_hashes=exclude_prediction_hashes,
    )
    if all_ic.is_empty():
        return pl.DataFrame()

    if use_primary_label:
        label_rows = [
            {"case_study": cs, "primary_label": lbl} for cs, lbl in PRIMARY_LABELS.items()
        ]
        label_df = pl.DataFrame(label_rows)
        all_ic = all_ic.join(label_df, on="case_study").filter(
            pl.col("label") == pl.col("primary_label")
        )

    tie_break = ["prediction_hash"] if "prediction_hash" in all_ic.columns else []
    best = (
        all_ic.sort(
            ["ic_mean", *tie_break],
            descending=[True, *[False] * len(tie_break)],
            nulls_last=True,
        )
        .group_by(["case_study", "family"])
        .first()
        .select(
            "case_study",
            "family",
            "config_name",
            "label",
            "ic_mean",
            "ic_n_days",
            *(["prediction_hash"] if "prediction_hash" in all_ic.columns else []),
        )
    )

    # 添加显示名称
    name_rows = [{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()]
    name_df = pl.DataFrame(name_rows)
    best = best.join(name_df, on="case_study", how="left")

    return best.sort(["case_study", "family"])


# ---------------------------------------------------------------------------
# 回测查询
# ---------------------------------------------------------------------------


_CHAPTER_TO_STAGE = {
    "ch16": "signal",
    "ch17": "allocation",
    "ch18": "cost_sensitivity",
    "ch19": "risk_overlay",
}


def load_chapter_backtests(
    chapter: str,
    *,
    stage: str | None = None,
    case_studies: list[str] | None = None,
    metrics: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从各案例研究中加载指定流程阶段的回测结果。
    #
    # 返回的 DataFrame 包含以下列：
    #     case_study, display_name, backtest_hash, prediction_hash,
    #     family, config_name, label, spec_json,
    #     另有每项指标各一列（sharpe、sortino 等）
    #
    # 参数
    # ----------
    # chapter : str
    #     旧版章节标签（例如 "ch16"），会自动映射到相应阶段。
    # stage : str，可选
    #     用于筛选的流程阶段。优先于章节映射结果。
    # case_studies : str 列表，可选
    #     要查询的案例研究。None = 全部。
    # metrics : str 列表，可选
    #     要透视为列的指标。None = 所有可用指标。
    """Load backtest results for a pipeline stage across case studies.

    Returns a DataFrame with columns:
        case_study, display_name, backtest_hash, prediction_hash,
        family, config_name, label, spec_json,
        plus one column per metric (sharpe, sortino, etc.)

    Parameters
    ----------
    chapter : str
        Legacy chapter tag (e.g. "ch16"). Mapped to stage automatically.
    stage : str, optional
        Pipeline stage to filter by. Overrides chapter mapping.
    case_studies : list of str, optional
        Case studies to query. None = all.
    metrics : list of str, optional
        Metrics to pivot. None = all available.
    """
    cs_list = case_studies or CASE_STUDY_IDS
    resolved_stage = stage or _CHAPTER_TO_STAGE.get(chapter, chapter)

    frames = []
    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            continue

        # 优先使用 stage 列；对于尚未迁移的数据库，回退到 spec_json LIKE 匹配
        sql = """
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.spec_json,
                t.family,
                t.config_name,
                t.label,
                bm.*
            FROM backtest_runs b
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = ?
        """
        df = _query(db_path, sql, (resolved_stage,))
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(cs_id).alias("case_study")))

    if not frames:
        return pl.DataFrame()

    result = pl.concat(frames, how="diagonal_relaxed")

    # 按请求的指标筛选（只选择对应的指标列）
    if metrics:
        # 保留元数据列和请求的指标列
        meta_cols = [
            "case_study",
            "backtest_hash",
            "prediction_hash",
            "spec_json",
            "family",
            "config_name",
            "label",
        ]
        keep = [c for c in meta_cols if c in result.columns]
        keep += [c for c in metrics if c in result.columns]
        result = result.select(keep)

    # 移除联接时由 bm.* 引入的内部列
    drop_cols = [c for c in ["computed_at"] if c in result.columns]
    if drop_cols:
        result = result.drop(drop_cols)

    # 添加显示名称
    name_rows = [{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()]
    name_df = pl.DataFrame(name_rows)
    result = result.join(name_df, on="case_study", how="left")

    return result


# ---------------------------------------------------------------------------
# 配置解析辅助函数
# ---------------------------------------------------------------------------


def parse_backtest_spec(spec_json: str) -> dict:
    # 中文说明
    # 将回测的 spec_json 字符串解析为字典。
    """Parse a backtest spec_json string into a dict."""
    return json.loads(spec_json)


def extract_cost_bps(spec_json: str) -> float:
    # 中文说明
    # 从回测配置中提取以基点为单位的总成本（佣金 + 滑点）。
    """Extract total cost (commission + slippage) in bps from a backtest spec."""
    spec = parse_backtest_spec(spec_json)
    costs = cost_view(spec)
    return float(costs.get("commission_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))


def extract_allocator(spec_json: str) -> str:
    # 中文说明
    # 从回测配置中提取权重分配方法。
    """Extract allocation method from a backtest spec."""
    spec = parse_backtest_spec(spec_json)
    allocation = strategy_view(spec).get("allocation") or {}
    return allocation.get("method", "unknown")


def is_unallocated(spec_json: str) -> bool:
    # 中文说明
    # 判断回测是否未另行分配权重，因而直接使用信号自身的权重。
    #
    # 这就是等权基准，记录在信号阶段，不作为权重分配器记录。
    # 所有案例研究都已将 ``equal_weight`` 移出分配器选项，因为等权本身就是基准，
    # 将其列为备选方案等于重新运行基准，再让它与自己竞争
    # （见 ``reference/CASE_STUDY_PIPELINE.md`` 第 4 节）。因此，按
    # ``equal_weight`` 分配器筛选不会匹配任何记录：2026-09-18 核查时，九个注册库
    # 在 ``stage='allocation'`` 下均无此类记录。
    #
    # 有两种写法，含义相同，都应计入。现在写入的信号阶段记录使用
    # ``signal.method = 'equal_weight_top_k'``，完全没有权重分配配置块。
    # ``extract_allocator`` 会将这些记录的分配器报告为 ``"unknown"``，因为它无法区分
    # 配置块缺失和配置块无法识别。旧记录则将同一策略显式写为另一种形式，
    # ``nasdaq100_microstructure`` 中就有 30 条这样的记录，其写法是
    # ``allocation.method = 'equal_weight'``。
    """Whether a backtest did no allocation work, so its weights are the signal's own.

    This is the equal-weight baseline, and it is recorded at the signal stage rather than as
    an allocator. ``equal_weight`` left every case study's allocator menu on the ruling that
    equal weight IS the baseline and listing it as an alternative re-runs the baseline as its
    own competitor (``reference/CASE_STUDY_PIPELINE.md`` section 4), so a filter for an
    ``equal_weight`` allocator matches nothing: measured 2026-09-18, all nine registries hold
    zero such rows at ``stage='allocation'``.

    Two spellings mean the same thing and both count. Signal-stage rows written today carry
    ``signal.method = 'equal_weight_top_k'`` and no allocation block at all, and
    ``extract_allocator`` reports those as ``"unknown"`` because it cannot tell an absent
    block from an unrecognized one. Older rows - 30 of them in
    ``nasdaq100_microstructure`` - spell the same strategy out as
    ``allocation.method = 'equal_weight'``.
    """
    allocation = strategy_view(parse_backtest_spec(spec_json)).get("allocation") or {}
    return allocation.get("method") in (None, "equal_weight")


def _strategy_signature(spec_json: str) -> str:
    # 中文说明
    # 标识回测的信号与权重分配配置，不计成本。
    #
    # 成本扫描固定策略，只改变佣金与滑点，因此对于同一策略配置，
    # 成本网格上每次运行的签名都相同。
    # 同一个训练哈希可以对应多个策略配置（例如仅使用信号的等权序列
    # 和使用分配器的序列并存）。匹配签名即可选中实际部署的配置，
    # 排除同源的其他配置。
    """Identity of a backtest's signal + allocation config, ignoring cost.

    The cost sweep holds the strategy fixed and varies only commission +
    slippage, so every cost-grid run for one carrier shares this signature.
    A single training hash can host more than one carrier (e.g. a signal-only
    eq-weight series alongside an allocator series); matching the signature
    selects the deployed one rather than a sibling.
    """
    sv = strategy_view(parse_backtest_spec(spec_json))
    return json.dumps([sv.get("signal"), sv.get("allocation")], sort_keys=True)


@dataclass(frozen=True)
class CarrierCostCurves:
    # 中文说明
    # 跨案例图表可绘制的成本曲线，以及其余曲线缺失的原因。
    #
    # ``curves`` 按整洁数据格式存储，每个（案例研究，成本水平）组合占一行。``exclusions``
    # 为每个未生成曲线的案例研究保留一行，``reason`` 记录使其被排除的检查项，
    # ``detail`` 记录该项检查所依据的计数。
    #
    # 两者一起返回，因为跨案例图表如果悄然遗漏某个案例研究，读者就无法正确解读。
    # ``20_strategy_synthesis/06_cost_survival`` 曾缺少三个案例研究，
    # 原因各不相同。为查明每个案例缺失的具体原因，当时不得不为每个案例
    # 手写一条注册库查询。加载函数本来就知道这些原因，只是以前丢弃了这些信息。
    """The cost curves a cross-study chart can draw, and why the rest are absent.

    ``curves`` holds one tidy row per (case study, cost level). ``exclusions``
    holds one row per case study that produced no curve, with the check that
    dropped it in ``reason`` and the counts behind that check in ``detail``.

    They are returned together because a cross-study chart that silently omits a
    case study cannot be read: three case studies were absent from
    ``20_strategy_synthesis/06_cost_survival`` for three different reasons, and
    establishing which reason applied to which took a hand-written registry query
    per case study. The loader already knows; it used to discard the answer.
    """

    curves: pl.DataFrame
    exclusions: pl.DataFrame

    def exclusion_lines(self) -> list[str]:
        # 中文说明
        # 每个未绘制曲线的案例研究占一行，可直接打印或用作异常消息。
        #
        # 即使一条曲线也没有，调用方仍能得到这些诊断信息。例如，刚克隆的仓库没有注册库，
        # 所有案例研究都会被排除。如果只报告未找到任何结果，
        # 读者就得重新追查加载函数已经查明的原因。
        """One line per case study that drew no curve, ready to print or to raise with.

        A caller that has no curves at all still has these, and they are the diagnosis: a
        clean clone with no registries excludes every case study, and reporting only that
        nothing was found hands the reader back the question the loader already answered.
        """
        return [
            f"  no curve for {row['display_name']}: {row['reason']} - {row['detail']}"
            for row in self.exclusions.iter_rows(named=True)
        ]


_EXCLUSION_SCHEMA = {
    "case_study": pl.Utf8,
    "display_name": pl.Utf8,
    "reason": pl.Utf8,
    "detail": pl.Utf8,
}


def load_carrier_cost_curves(case_studies: list[str] | None = None) -> CarrierCostCurves:
    # 中文说明
    # 每个案例研究*实际部署的策略配置*的成本敏感性曲线。
    #
    # 在信号、权重分配和风险叠加各阶段的所有配置中，选取验证集回测夏普比率
    # 最高的配置作为部署策略，由
    # ``resolve_canonical_rank1_lineage`` 确定。所有案例研究均采用这一规则，
    # 没有例外。成本扫描（第 18 章）固定该策略的信号和权重分配，
    # 只改变佣金与滑点，因此这里的盈亏平衡点反映的是部署策略本身
    # 能承受的成本，而非恰好在零成本时表现最好的分配器
    # 所能承受的成本（后者未必是部署策略）。
    # 各行必须与部署策略的签名完全匹配，因此即便同源序列具有相同的训练哈希
    # （例如仅使用信号的等权回测序列），
    # 也会被排除。
    #
    # 过去，``nasdaq100_microstructure`` 采用特殊处理，直接使用两个手工粘贴的哈希值，
    # 因为当时认为其部署策略将筛选出的 12 个 GBM 的预测取平均，
    # 而解析函数无法识别这个集成模型。这两项依据后来都失效了。
    # 2026-09-05 注册库重置后，原有谱系被替换，旧训练哈希不再匹配任何记录。
    # 此外，2026-09-14，该案例研究用于锁定层级的规则（``paired_metrics.RUNG_PINS``）
    # 移除了 ``family == "ensemble"`` 条件，因此实际发布的策略就是解析函数返回的配置，
    # 即在 ``fwd_dir_15m`` 上使用 ``gbm/default_multiclass``。
    # ``nasdaq100_microstructure/20_strategy_analysis`` 发布的正是这一配置，
    # 唯一一次留出集评估也用在了它上面。手工粘贴的哈希值标识的是特定谱系，而非选择规则，
    # 所以下次重建时就会失效；解析函数则每次都会重新求值。
    #
    # 返回一个 :class:`CarrierCostCurves` 对象。其 ``curves`` 数据框包含验证集上的以下列：
    # ``[case_study, display_name, cadence, label, allocator, cost_bps, sharpe,
    # total_return, max_drawdown]``。在每个案例研究内，按
    # ``cost_bps`` 排序。对于未出现在该数据框中的每个案例研究，
    # ``exclusions`` 数据框会指出哪项检查将其排除。
    """Cost-sensitivity curves for each case study's *deployed carrier*.

    The carrier is the highest-validation-Sharpe configuration across the
    signal, allocation, and risk-overlay stages, resolved via
    ``resolve_canonical_rank1_lineage`` - for every case study, with no
    exceptions. The cost sweep (Ch18) holds that carrier's signal and
    allocation fixed while varying commission + slippage, so the breakeven
    implied here is the carrier's own cost survival - not that of whichever
    allocator happened to be best at zero cost (which need not be the deployed
    strategy). Rows are matched to the carrier's exact strategy signature, so a
    sibling series sharing the training hash (e.g. a signal-only eq-weight run)
    is excluded.

    ``nasdaq100_microstructure`` used to be special-cased onto two pasted
    hashes, on the reading that its deployed carrier was a screened 12-gbm
    mean-forecast ensemble the resolver could not name. Both halves lapsed. The
    2026-09-05 registry reset replaced the lineage, leaving the training hash
    matching zero rows; and the ``family == "ensemble"`` clause left this case
    study's rung pin on 2026-09-14 (``paired_metrics.RUNG_PINS``), so the
    carrier it ships is the one the resolver returns - ``gbm/default_multiclass``
    on ``fwd_dir_15m``, which is what
    ``nasdaq100_microstructure/20_strategy_analysis`` publishes and what the
    single holdout was spent on. A pasted hash names a lineage rather than a
    rule, so it dies at the next rebuild; the resolver is re-read every time.

    Returns a :class:`CarrierCostCurves`. Its ``curves`` frame carries
    ``[case_study, display_name, cadence, label, allocator, cost_bps, sharpe,
    total_return, max_drawdown]`` on the validation split, sorted by
    ``cost_bps`` within each case study; its ``exclusions`` frame says which
    check dropped each case study that is not in it.
    """
    # 延迟导入可避免模块加载时出现循环依赖（strategy_analysis 加载开销较大）。
    from case_studies.utils.strategy_analysis import resolve_canonical_rank1_lineage

    cs_list = case_studies or CASE_STUDY_IDS
    cost_sql = """
        SELECT b.spec_json, t.label, bm.sharpe, bm.total_return, bm.max_drawdown
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE b.stage = 'cost_sensitivity' AND p.split = 'validation'
          AND p.training_hash = ?
    """

    frames = []
    excluded: list[dict[str, str]] = []

    def drop(cs_id: str, reason: str, detail: str) -> None:
        excluded.append(
            {
                "case_study": cs_id,
                "display_name": SHORT_NAMES.get(cs_id, cs_id),
                "reason": reason,
                "detail": detail,
            }
        )

    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            drop(cs_id, "no registry", f"{db_path} does not exist")
            continue

        # 确定实际部署策略的训练哈希和策略配置。
        try:
            lin = resolve_canonical_rank1_lineage(cs_id)
        except Exception as exc:
            drop(cs_id, "carrier does not resolve", f"{type(exc).__name__}: {exc}")
            continue
        training_hash = lin.get("training_hash")
        spec_df = _query(
            db_path,
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
            (lin.get("val_backtest_hash"),),
        )
        if not training_hash or spec_df.is_empty():
            drop(
                cs_id,
                "carrier has no validation backtest row",
                f"resolved val_backtest_hash={lin.get('val_backtest_hash')!r}, "
                f"training_hash={training_hash!r}",
            )
            continue
        carrier_sig = _strategy_signature(spec_df["spec_json"][0])

        df = _query(db_path, cost_sql, (training_hash,))
        if df.is_empty():
            drop(
                cs_id,
                "no cost sweep on the carrier's lineage",
                f"0 validation cost_sensitivity backtests on training_hash={training_hash}, "
                f"carrier {lin.get('family')}/{lin.get('config_name')} on {lin.get('label')}",
            )
            continue
        swept = df.height
        df = df.with_columns(
            cost_bps=pl.col("spec_json").map_elements(extract_cost_bps, return_dtype=pl.Float64),
            allocator=pl.col("spec_json").map_elements(extract_allocator, return_dtype=pl.Utf8),
            signature=pl.col("spec_json").map_elements(_strategy_signature, return_dtype=pl.Utf8),
            case_study=pl.lit(cs_id),
        ).filter(pl.col("signature") == carrier_sig)
        if df.is_empty():
            drop(
                cs_id,
                "cost sweep is on a different strategy",
                f"{swept} cost_sensitivity backtests on training_hash={training_hash}, "
                f"none matching the carrier's strategy signature "
                f"({_signature_method(carrier_sig)})",
            )
            continue
        frames.append(
            df.select(
                "case_study",
                "label",
                "allocator",
                "cost_bps",
                "sharpe",
                "total_return",
                "max_drawdown",
            )
        )

    exclusions = pl.DataFrame(excluded, schema=_EXCLUSION_SCHEMA)
    if not frames:
        return CarrierCostCurves(pl.DataFrame(), exclusions)

    result = pl.concat(frames, how="diagonal_relaxed")
    # 匹配策略签名后，每个成本水平应只有一行，但仍按确定的规则
    # 处理可能残留的重复行（保留夏普比率最高的行）。
    result = result.sort(["case_study", "cost_bps", "sharpe"]).unique(
        subset=["case_study", "cost_bps"], keep="last", maintain_order=True
    )
    name_df = pl.DataFrame([{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()])
    curves = (
        result.join(name_df, on="case_study", how="left")
        .with_columns(cadence=pl.col("case_study").replace(CADENCE_MAP))
        .sort("case_study", "cost_bps")
    )
    return CarrierCostCurves(curves, exclusions)


def _signature_method(signature: str) -> str:
    # 中文说明
    # 返回策略签名所标识的交易方案，用于在一行内说明排除原因。
    """The trading scheme a strategy signature names, for a one-line drop reason."""
    signal, allocation = json.loads(signature)
    method = (signal or {}).get("method") or "unknown"
    allocator = (allocation or {}).get("method")
    return f"{method} + {allocator}" if allocator else method


# 已弃用的私有别名。三十个笔记本单元格按带前导下划线的名称导入这些接口，
# 也正是这个下划线让它们起初看起来像私有接口。每个接口都跨模块使用，现已公开。
# 在各笔记本改用公开名称重新执行之前，这些别名让原有调用继续正常工作。
# 最后一个笔记本完成迁移后，即可移除别名。
_registry_path = registry_path


def triage_ledger_path(case_study: str) -> Path:
    # 中文说明
    # 案例研究在第 05 阶段生成的筛选台账的实际位置。
    #
    # ``05_evaluation`` 通过 ``get_case_study_dir`` 写入台账，该函数遵循
    # ``ML4T_OUTPUT_DIR`` 的设置。如果读取端改从 ``REPO_ROOT`` 构造同一路径，
    # 只要设置了该变量，路径就会指向别处。每个 CI 作业都设置了它：测试夹具预先写入
    # ``/tmp/ml4t-test-output/<cs>/evaluation/triage_ledger.parquet``，读取端却在检出的代码目录中查找，
    # 找不到就报告台账缺失。``ch18-20`` 就曾因此失败，当时九份台账其实都在
    # ``ml4t/third-edition-test-data`` 中。
    #
    # 读写两端共用一个函数，以免路径再次出现偏差。
    """Where a case study's stage-05 triage ledger actually is.

    ``05_evaluation`` writes it through ``get_case_study_dir``, which honours
    ``ML4T_OUTPUT_DIR``. A reader that builds the same path from ``REPO_ROOT`` instead resolves
    somewhere else whenever that variable is set, which is every CI job: the fixture seeds
    ``/tmp/ml4t-test-output/<cs>/evaluation/triage_ledger.parquet`` and the reader looks under the
    checkout, finds nothing, and reports the ledger missing. ``ch18-20`` failed that way while all
    nine ledgers were present in ``ml4t/third-edition-test-data``.

    One function so the writer's path and the reader's path cannot drift again.
    """
    return get_case_study_dir(case_study, create=False) / "evaluation" / "triage_ledger.parquet"


def load_triage_ledger(case_study: str) -> pl.DataFrame | None:
    # 中文说明
    # 读取一个案例研究的筛选台账；如果该阶段尚未运行，则返回 None。
    """Read one case study's triage ledger, or None when that stage has not run."""
    path = triage_ledger_path(case_study)
    if not path.exists():
        return None
    return pl.read_parquet(path).with_columns(case_study=pl.lit(case_study))
