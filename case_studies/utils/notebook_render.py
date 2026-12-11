# 中文说明
# 供各案例研究的 ``*_model_analysis.py`` 和各章洞见笔记本使用的渲染辅助函数。
#
# 与 :mod:`case_studies.utils.analytics`（用于查询注册库）配合使用，生成
# 能体现估计不确定性的表格和图形。所有辅助函数均返回 polars DataFrame
# 或 matplotlib Figure。
#
# 表格（返回 polars DataFrame）：
#     - :func:`holdout_decay_table` — 对比各模型族的验证集 IC ± CI 与留出集 IC ± CI
#     - :func:`selection_adjusted_leader_table` — 各领先模型的 DSR / PBO / RC / 变体数 k
#
# 图形（返回 matplotlib Figure）：
#     - :func:`headline_forest_plot` — 按点估计值排序的 IC ± CI 森林图
#     - :func:`fold_heatmap_with_ci` — 验证折 × 模型族的 IC 热力图，以底色标示显著性
#
# 坐标轴叠加层（修改调用方传入的 ax）：
#     - :func:`regime_coverage_strip` — 各折 IC 分布图下方用于区分市场状态的色带
#
# 分类任务辅助函数（在阶段 C 开始时补全）：
#     - :func:`classification_triple` — AUC ± CI、准确率 ± CI、相对于连续收益率的 IC ± CI
#     - :func:`cross_task_matrix` — {regression model, classification model} × {IC, AUC} 2×2
"""Rendering helpers for per-CS ``*_model_analysis.py`` and chapter insight notebooks.

Composes with :mod:`case_studies.utils.analytics` (registry queries) to produce
uncertainty-aware tables and figures. All helpers return either polars
DataFrames or matplotlib Figures.

Tables (return polars):
    - :func:`holdout_decay_table` — val IC ± CI vs holdout IC ± CI per family
    - :func:`selection_adjusted_leader_table` — DSR / PBO / RC / k-variant per leader

Figures (return matplotlib Figure):
    - :func:`headline_forest_plot` — forest plot of IC ± CI sorted by point estimate
    - :func:`fold_heatmap_with_ci` — fold × family IC heatmap with significance shading

Axes overlays (mutate caller-supplied ax):
    - :func:`regime_coverage_strip` — color-coded strip below fold-IC distribution

Classification-aware helpers (filled at Phase C start):
    - :func:`classification_triple` — AUC ± CI, accuracy ± CI, IC-on-continuous ± CI
    - :func:`cross_task_matrix` — {regression model, classification model} × {IC, AUC} 2×2
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from case_studies.utils.analytics import (
    PRIMARY_LABELS,
    _query,
    registry_path,
)
from case_studies.utils.conformal import (
    DEFAULT_MIN_CALIBRATION_N,
    sizing_conformal_lag,
    walk_forward_conformal_coverage,
)
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from utils.style import COLORS

# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------


def holdout_decay_table(
    case_study: str,
    *,
    label: str | None = None,
    families: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 对比排名第 1 的模型在验证集和留出集上的 IC，给出各自的 95% 置信区间及 IC 衰减幅度。
    #
    # 按照设计（第 16 章的筛选流程），每个案例研究最多只有一个模型会为留出集评估
    # 重新训练，即信号阶段排名第 1 的模型。本表按模型族逐行报告该模型
    # 从验证集→留出集的 IC 衰减。未取得第 1 名的模型族，
    # 其留出集各列均为空值。
    #
    # 每次都直接从 ``prediction_sets`` 加载数据，不使用预计算结果。
    # 优先使用 ``ic_mean_daily`` + HAC 置信区间。尚未回填按日汇总指标时，
    # 回退到旧版 ``ic_mean``（目前所有留出集划分均属此类）。
    #
    # 返回列：
    #     family, config_name, label,
    #     val_ic, val_ci_lo, val_ci_hi, val_ic_source,
    #     ho_ic,  ho_ci_lo,  ho_ci_hi,  ho_ic_source,
    #     decay_pp, decay_pct
    """Validation vs holdout IC with 95% CIs and decay for the rank-1 leader.

    By design (Ch16 selection workflow) each case study has at most one
    holdout-retrained model — the signal-stage rank-1 leader. This table
    reports its val→holdout decay with a row per family: families that were
    not selected at rank-1 show null holdout columns.

    Always loads fresh from ``prediction_sets`` — no pre-computed artifact.
    Prefers ``ic_mean_daily`` + HAC CI; falls back to legacy ``ic_mean`` where
    the daily-pooled backfill hasn't run (currently: all holdout splits).

    Returns columns:
        family, config_name, label,
        val_ic, val_ci_lo, val_ci_hi, val_ic_source,
        ho_ic,  ho_ci_lo,  ho_ci_hi,  ho_ic_source,
        decay_pp, decay_pct
    """
    label = label or PRIMARY_LABELS[case_study]
    db = registry_path(case_study)
    if not db.exists():
        return _empty_frame(_HOLDOUT_DECAY_SCHEMA)

    family_clause = ""
    params: list = [label]
    if families:
        placeholders = ",".join("?" * len(families))
        family_clause = f"AND t.family IN ({placeholders})"
        params.extend(families)

    # 优先使用按日汇总的 IC + HAC 置信区间。尚未回填按日汇总指标时，回退到旧版
    # ic_mean（截至 2026-04-30，留出集划分尤其如此）。
    sql = f"""
        SELECT
            t.family,
            t.config_name,
            t.label,
            p.split,
            COALESCE(pm.ic_mean_daily, pm.ic_mean) AS ic,
            pm.ic_ci_lo,
            pm.ic_ci_hi,
            pm.ic_n_days,
            CASE WHEN pm.ic_mean_daily IS NOT NULL THEN 'daily_hac' ELSE 'fold_mean' END AS ic_source
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          AND p.split IN ('validation', 'holdout')
          {family_clause}
          AND COALESCE(pm.ic_mean_daily, pm.ic_mean) IS NOT NULL
    """
    rows = _query(db, sql, tuple(params))
    if rows.is_empty():
        return _empty_frame(_HOLDOUT_DECAY_SCHEMA)

    # 每个模型族最多只有一个模型会为留出集评估重新训练（即信号阶段排名第 1 的
    # 模型）。对于这些模型族，行中的 config_name 和 val_ic 必须取自
    # 实际重训的同一配置，不能直接取验证集 IC 排名第 1 的配置，
    # 因为两者未必是同一个模型。仅按 `family` 连接
    # 会将两个不同的配置混入同一行（例如，某个 ETF 案例中，
    # 验证集 IC 第 1 名 = nlinear，而留出集评估的重训目标 =
    # lstm_h64），从而将 lstm_h64 的留出集 IC 错归给 nlinear。
    ho_leaders = (
        rows.filter(pl.col("split") == "holdout")
        .sort("ic", descending=True, nulls_last=True)
        .group_by("family")
        .first()
        .select(
            "family",
            "config_name",
            pl.col("ic").alias("ho_ic"),
            pl.col("ic_ci_lo").alias("ho_ci_lo"),
            pl.col("ic_ci_hi").alias("ho_ci_hi"),
            pl.col("ic_source").alias("ho_ic_source"),
        )
    )

    # 对于有模型为留出集评估而重训的模型族，取同一 (family, config) 组合的验证集 IC。
    # 同一配置可能有多组验证集预测（例如来自不同的深度学习检查点）。
    # 取 IC 最高的一组，与验证集第 1 名的筛选逻辑保持一致。
    val_rows = rows.filter(pl.col("split") == "validation")
    val_for_ho = (
        val_rows.join(
            ho_leaders.select("family", "config_name"),
            on=["family", "config_name"],
            how="inner",
        )
        .sort("ic", descending=True, nulls_last=True)
        .group_by(["family", "config_name"])
        .first()
        .select(
            "family",
            "config_name",
            "label",
            pl.col("ic").alias("val_ic"),
            pl.col("ic_ci_lo").alias("val_ci_lo"),
            pl.col("ic_ci_hi").alias("val_ci_hi"),
            pl.col("ic_source").alias("val_ic_source"),
        )
    )

    # 对于没有模型为留出集评估而重训的模型族，仍显示验证集 IC 排名第 1 的模型。
    # 执行下方的左连接后，ho_* 各列将为空值。
    ho_families = ho_leaders.select("family")
    val_no_ho = (
        val_rows.join(ho_families, on="family", how="anti")
        .sort("ic", descending=True, nulls_last=True)
        .group_by("family")
        .first()
        .select(
            "family",
            "config_name",
            "label",
            pl.col("ic").alias("val_ic"),
            pl.col("ic_ci_lo").alias("val_ci_lo"),
            pl.col("ic_ci_hi").alias("val_ci_hi"),
            pl.col("ic_source").alias("val_ic_source"),
        )
    )

    val = pl.concat([val_for_ho, val_no_ho])
    out = val.join(ho_leaders.drop("config_name"), on="family", how="left")
    out = out.with_columns(
        decay_pp=(pl.col("ho_ic") - pl.col("val_ic")),
        decay_pct=pl.when(pl.col("val_ic").abs() > 0)
        .then((pl.col("ho_ic") - pl.col("val_ic")) / pl.col("val_ic").abs() * 100.0)
        .otherwise(None),
    )
    return out.sort("val_ic", descending=True, nulls_last=True)


# 以下定义了三个注册库读取函数各自保证返回的列，以及结果有数据时各列的数据类型。
# 即使结果为空，也按对应的模式返回，而不直接返回 `pl.DataFrame()`，
# 因为调用方无法对没有任何列的数据框执行 `.select("family", ...)`。
# 这样做会引发 ColumnNotFoundError，与“负责填充数据的阶段尚未运行”是两回事，
# 读者会以为笔记本有缺陷，而看不出只是该阶段暂无数据。
# 每个案例研究的模型分析笔记本都会在回测阶段运行之前调用这三个函数，
# 因此读者首先遇到的就是空结果。对每个函数而言，
# 所有返回空结果的路径都使用同一模式，因此调用方在不同路径上
# 都能看到相同的列。
_SELECTION_ADJUSTED_SCHEMA: dict[str, pl.DataType] = {
    "family": pl.String,
    "config_name": pl.String,
    "label": pl.String,
    "sharpe": pl.Float64,
    "sharpe_ci95_lo": pl.Float64,
    "sharpe_ci95_hi": pl.Float64,
    "psr_pvalue": pl.Float64,
    "dsr": pl.Float64,
    "dsr_pvalue": pl.Float64,
    "expected_max_sharpe": pl.Float64,
    "dsr_mp": pl.Float64,
    "dsr_mp_pvalue": pl.Float64,
    "dsr_raw": pl.Float64,
    "dsr_raw_pvalue": pl.Float64,
    "n_trials_effective_er": pl.Float64,
    "n_trials_effective_mp": pl.Float64,
    "ras_leader": pl.Float64,
    "ras_pvalue": pl.Float64,
    "reality_check_pvalue": pl.Float64,
    "pbo": pl.Float64,
    "k_variants": pl.Int64,
}


_HOLDOUT_DECAY_SCHEMA: dict[str, pl.DataType] = {
    "family": pl.String,
    "config_name": pl.String,
    "label": pl.String,
    "val_ic": pl.Float64,
    "val_ci_lo": pl.Float64,
    "val_ci_hi": pl.Float64,
    "val_ic_source": pl.String,
    "ho_ic": pl.Float64,
    "ho_ci_lo": pl.Float64,
    "ho_ci_hi": pl.Float64,
    "ho_ic_source": pl.String,
    "decay_pp": pl.Float64,
    "decay_pct": pl.Float64,
}

_CONFORMAL_COVERAGE_SCHEMA: dict[str, pl.DataType] = {
    "family": pl.String,
    "config_name": pl.String,
    "nominal_level": pl.Float64,
    "empirical_coverage": pl.Float64,
    "mean_interval_width_frac_std": pl.Float64,
    "n_test": pl.Int64,
    "n_uncalibrated": pl.Int64,
}


def _empty_frame(schema: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def selection_adjusted_leader_table(
    case_study: str,
    *,
    stage: str = "signal",
    label: str | None = None,
    prediction_hashes: set[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 列出各模型族排名第 1 的回测结果及经选择偏差调整的统计量。
    #
    # 将 ``backtest_metrics`` 与 ``training_runs`` 连接，再按领先回测的哈希值
    # 左连接已存储的 ``cohort_metrics`` 中满足
    # cohort_type='family' 的记录。旧列名（``dsr``、``dsr_pvalue``、
    # ``expected_max_sharpe``）对应**基于有效秩（ER）的 DSR**，
    # 这是库维护者推荐的默认方法。同时列出 ``dsr_mp`` 和 ``dsr_raw``，
    # 以供敏感性分析。注册库按单期存储经折减的夏普比率和最大夏普比率的期望值。
    # 返回时将二者年化，使其与 ``sharpe`` 列的尺度一致。
    # 模型族中不对应领先模型的行，
    # 其选择偏差各列为 NULL。如果提供 ``prediction_hashes``，
    # 则仅从其指定的范围内选取领先模型。
    #
    # 返回列：
    #     family, config_name, label,
    #     sharpe, sharpe_ci95_lo, sharpe_ci95_hi,
    #     psr_pvalue, dsr, dsr_pvalue, expected_max_sharpe,
    #     dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue,
    #     n_trials_effective_er, n_trials_effective_mp,
    #     ras_leader, ras_pvalue,
    #     reality_check_pvalue, pbo, k_variants
    """Per-family rank-1 backtest with selection-adjusted statistics.

    Joins ``backtest_metrics`` with ``training_runs`` and LEFT JOINs the
    persisted ``cohort_metrics`` (cohort_type='family') for the
    leader-hash. The legacy column names (``dsr``, ``dsr_pvalue``,
    ``expected_max_sharpe``) carry the **effective-rank (ER) DSR** — the
    library maintainer's recommended default. ``dsr_mp`` and ``dsr_raw``
    are surfaced alongside for sensitivity. The registry stores the deflated
    and expected-maximum Sharpe per period; they are returned annualized, on
    the ``sharpe`` column's scale. Non-leader family rows have
    NULL selection-bias columns. When ``prediction_hashes`` is supplied,
    leaders are selected only from that population.

    Returns columns:
        family, config_name, label,
        sharpe, sharpe_ci95_lo, sharpe_ci95_hi,
        psr_pvalue, dsr, dsr_pvalue, expected_max_sharpe,
        dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue,
        n_trials_effective_er, n_trials_effective_mp,
        ras_leader, ras_pvalue,
        reality_check_pvalue, pbo, k_variants
    """
    db = registry_path(case_study)
    if not db.exists():
        return _empty_frame(_SELECTION_ADJUSTED_SCHEMA)

    label_clause = ""
    params: list = [stage]
    if label:
        label_clause = "AND t.label = ?"
        params.append(label)

    sql = f"""
        SELECT
            b.prediction_hash,
            t.family,
            t.config_name,
            t.label,
            bm.sharpe,
            bm.sharpe_ci95_lo,
            bm.sharpe_ci95_hi,
            bm.psr_pvalue,
            cm.dsr_er                 AS dsr,
            cm.dsr_er_pvalue          AS dsr_pvalue,
            cm.expected_max_sharpe_er AS expected_max_sharpe,
            cm.dsr_mp,
            cm.dsr_mp_pvalue,
            cm.dsr_raw,
            cm.dsr_raw_pvalue,
            cm.n_trials_effective_er,
            cm.n_trials_effective_mp,
            cm.ras_leader,
            cm.ras_pvalue,
            cm.reality_check_pvalue,
            cm.pbo,
            cm.k_variants,
            cm.periods_per_year AS cohort_periods_per_year
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        LEFT JOIN cohort_metrics cm
               ON cm.cohort_type = 'family'
              AND cm.stage = b.stage
              AND cm.label = t.label
              AND cm.family = t.family
              AND cm.leader_hash = b.backtest_hash
        WHERE b.stage = ?
          {label_clause}
          AND bm.sharpe IS NOT NULL
          {degenerate_prediction_sql("p.prediction_hash")}
          {full_coverage_prediction_sql("p", "t", "pm")}
    """
    rows = _query(db, sql, tuple(params))
    if rows.is_empty():
        return _empty_frame(_SELECTION_ADJUSTED_SCHEMA)
    if prediction_hashes is not None:
        rows = rows.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if rows.is_empty():
            return _empty_frame(_SELECTION_ADJUSTED_SCHEMA)

    # 对 LEFT JOIN 后可能全为 NULL 的数值列，强制使用 Float64 类型
    # （否则 polars 会将其类型推断为 Null，导致后续的
    # ``.round()`` 调用失败）。
    float_cols = [
        "dsr",
        "dsr_pvalue",
        "expected_max_sharpe",
        "dsr_mp",
        "dsr_mp_pvalue",
        "dsr_raw",
        "dsr_raw_pvalue",
        "n_trials_effective_er",
        "n_trials_effective_mp",
        "ras_leader",
        "ras_pvalue",
        "reality_check_pvalue",
        "pbo",
    ]
    casts = [pl.col(c).cast(pl.Float64) for c in float_cols if c in rows.columns]
    if casts:
        rows = rows.with_columns(casts)
    annualizer = pl.col("cohort_periods_per_year").cast(pl.Float64).sqrt()
    rows = rows.with_columns(
        pl.col(c) * annualizer for c in ("dsr", "expected_max_sharpe", "dsr_mp", "dsr_raw")
    ).drop("cohort_periods_per_year")

    leaders = rows.sort("sharpe", descending=True, nulls_last=True).group_by("family").first()
    return leaders.drop("prediction_hash").sort("sharpe", descending=True, nulls_last=True)


# ---------------------------------------------------------------------------
# 图形
# ---------------------------------------------------------------------------


def headline_forest_plot(
    df: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    ci_lo_col: str = "ic_ci_lo",
    ci_hi_col: str = "ic_ci_hi",
    label_col: str = "config_name",
    family_col: str = "family",
    task_type_col: str | None = None,
    title: str = "",
    figsize: tuple[float, float] = (8.0, None),  # type: ignore[assignment]
) -> Figure:
    # 中文说明
    # 用森林图展示点估计值及其 95% 置信区间，按点估计值排序。
    #
    # 包含零的置信区间用淡灰色线段表示，其余置信区间
    # 使用 :data:`utils.style.COLORS` 中对应模型族的颜色。
    # 零值参考线用虚线表示。
    #
    # 参数
    # ----------
    # df : pl.DataFrame
    #     必须包含 ``ic_col``、``ci_lo_col``、``ci_hi_col``、``label_col``、
    #     ``family_col``。可选参数 ``task_type_col`` 用于添加任务类型标签。
    """Forest plot of point estimates with 95% CIs, sorted by point estimate.

    CI bars that include zero are drawn in muted gray; non-zero-crossing CIs
    use the family color from :data:`utils.style.COLORS`. The zero line is
    drawn as a dashed reference.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``ic_col``, ``ci_lo_col``, ``ci_hi_col``, ``label_col``,
        ``family_col``. Optional ``task_type_col`` adds a task-type tag.
    """
    required = {ic_col, ci_lo_col, ci_hi_col, label_col, family_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"forest plot missing columns: {missing}")

    sorted_df = df.sort(ic_col, descending=False, nulls_last=True).drop_nulls(ic_col)
    n = sorted_df.height
    if n == 0:
        raise ValueError("forest plot received empty (or fully-null) data")

    height = figsize[1] if figsize[1] is not None else max(2.5, 0.32 * n + 1.0)
    fig, ax = plt.subplots(figsize=(figsize[0], height), constrained_layout=True)

    ic = sorted_df[ic_col].to_numpy()
    lo = sorted_df[ci_lo_col].to_numpy()
    hi = sorted_df[ci_hi_col].to_numpy()
    families = sorted_df[family_col].to_list()
    labels = sorted_df[label_col].to_list()
    if task_type_col and task_type_col in sorted_df.columns:
        task_types = sorted_df[task_type_col].to_list()
        labels = [f"{lbl}  [{tt}]" if tt else lbl for lbl, tt in zip(labels, task_types)]

    family_palette = {
        "linear": COLORS.get("blue", "C0"),
        "gbm": COLORS.get("orange", "C1"),
        "deep_learning": COLORS.get("green", "C2"),
        "tabular_dl": COLORS.get("purple", "C3"),
        "latent_factors": COLORS.get("red", "C4"),
        "causal": COLORS.get("brown", "C5"),
        "benchmark": COLORS.get("gray", "C7"),
    }

    y_positions = np.arange(n)
    for i, (point, lo_i, hi_i, fam) in enumerate(zip(ic, lo, hi, families)):
        # numpy 浮点数组用 NaN 表示空值。np.isfinite 能同时识别由 None 转换而来的 NaN
        # 和显式指定的 NaN。若仅用 ``is not None`` 判断，
        # 则在 ``to_numpy()`` 之后结果总是 True，导致 NaN 值传入绘图函数。
        ci_valid = bool(np.isfinite(lo_i) and np.isfinite(hi_i))
        crosses_zero = ci_valid and lo_i <= 0 <= hi_i
        color = "#999999" if (not ci_valid or crosses_zero) else family_palette.get(fam, "#444444")
        if ci_valid:
            ax.plot([lo_i, hi_i], [i, i], color=color, linewidth=2.0, alpha=0.85)
        if np.isfinite(point):
            ax.plot(point, i, marker="o", color=color, markersize=6, zorder=3)

    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8)
    # 显示文字：信息系数（按日汇总，95% HAC 置信区间）
    ax.set_xlabel("Information Coefficient (daily-pooled, 95% HAC CI)")
    if title:
        ax.set_title(title)
    ax.grid(True, axis="x", linestyle=":", alpha=0.3)
    return fig


def fold_heatmap_with_ci(
    case_study: str,
    label: str | None = None,
    *,
    families: list[str] | None = None,
    significance_threshold: float = 0.05,
    title: str = "",
) -> Figure:
    # 中文说明
    # 各折 IC × 模型族热力图，p 值 > 阈值的单元格淡化显示。
    #
    # 从 ``fold_metrics`` 与 ``training_runs`` 的连接结果中取数。每个（模型族，验证折）
    # 单元格显示该组合中排名第 1 的配置的 IC。若根据 HAC t 统计量算出的
    # p > ``significance_threshold``，则对应单元格以灰色显示。
    #
    # 返回值
    # -------
    # matplotlib.figure.Figure
    """Heatmap of fold IC × family with cells where p-value > threshold dimmed.

    Pulls from ``fold_metrics`` joined to ``training_runs``. Each (family, fold)
    cell shows the rank-1 config IC for that (family, fold). Cells whose HAC
    t-statistic gives p > ``significance_threshold`` are rendered in gray.

    Returns
    -------
    matplotlib.figure.Figure
    """
    label = label or PRIMARY_LABELS[case_study]
    db = registry_path(case_study)
    if not db.exists():
        raise FileNotFoundError(f"no registry for {case_study}")

    family_clause = ""
    params: list = [label]
    if families:
        placeholders = ",".join("?" * len(families))
        family_clause = f"AND t.family IN ({placeholders})"
        params.extend(families)

    sql = f"""
        SELECT
            t.family,
            t.config_name,
            fm.fold_id,
            fm.ic,
            fm.ic_std,
            fm.n_entities
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN fold_metrics fm ON p.prediction_hash = fm.prediction_hash
        WHERE t.label = ?
          AND p.split = 'validation'
          {family_clause}
          AND fm.ic IS NOT NULL
          {degenerate_prediction_sql("p.prediction_hash")}
    """
    df = _query(db, sql, tuple(params))
    if df.is_empty():
        raise ValueError(f"no fold metrics for {case_study} / {label}")

    leaders = (
        df.group_by(["family", "config_name"])
        .agg(pl.col("ic").mean().alias("avg_ic"))
        .sort("avg_ic", descending=True, nulls_last=True)
        .group_by("family")
        .first()
        .select("family", "config_name")
    )
    df = df.join(leaders, on=["family", "config_name"], how="inner")

    # 采用近似公式 |t| = |ic| / SE(ic)，其中 SE = ic_std / sqrt(n_entities)。
    # 若某折缺少 ic_std 或 n_entities，则将对应单元格按不显著处理。
    df = df.with_columns(
        t_approx=pl.when((pl.col("ic_std") > 0) & (pl.col("n_entities") > 0))
        .then(pl.col("ic").abs() / (pl.col("ic_std") / pl.col("n_entities").sqrt()))
        .otherwise(0.0)
    )

    pivot = df.pivot(values="ic", index="family", on="fold_id", aggregate_function="first")
    family_order = pivot["family"].to_list()
    fold_cols = [c for c in pivot.columns if c != "family"]
    fold_cols.sort(key=lambda c: int(c) if str(c).isdigit() else c)
    matrix = pivot.select(fold_cols).to_numpy()

    sig_pivot = df.pivot(
        values="t_approx", index="family", on="fold_id", aggregate_function="first"
    ).select(fold_cols)
    t_matrix = sig_pivot.to_numpy()
    with np.errstate(invalid="ignore"):
        p_matrix = 2.0 * (1.0 - _phi(np.abs(t_matrix)))
    significant = p_matrix <= significance_threshold

    fig, ax = plt.subplots(
        figsize=(max(6.0, 0.5 * len(fold_cols) + 2.0), 0.5 * len(family_order) + 1.5),
        constrained_layout=True,
    )
    vmax = float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 0.05
    cmap = plt.get_cmap("RdBu_r")
    for i, fam in enumerate(family_order):
        for j, fold in enumerate(fold_cols):
            value = matrix[i, j]
            sig = significant[i, j] if significant.shape == matrix.shape else False
            if value is None or np.isnan(value):
                continue
            color = cmap(0.5 + 0.5 * (value / vmax) if vmax > 0 else 0.5)
            if not sig:
                color = (0.85, 0.85, 0.85, 1.0)
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white"))
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )

    ax.set_xlim(0, len(fold_cols))
    ax.set_ylim(0, len(family_order))
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(fold_cols)) + 0.5)
    ax.set_xticklabels([str(c) for c in fold_cols])
    ax.set_yticks(np.arange(len(family_order)) + 0.5)
    ax.set_yticklabels(family_order)
    ax.set_xlabel("Fold")
    if title:
        ax.set_title(title)
    return fig


def _phi(x: np.ndarray) -> np.ndarray:
    # 中文说明
    # 标准正态分布的累积分布函数（仅供内部使用，以免引入 scipy 依赖）。
    """Standard normal CDF (kept private; avoid scipy dependency)."""
    # 采用 Abramowitz & Stegun 公式 26.2.17 近似计算 erf，最大绝对误差为 1.5e-7
    a1, a2, a3, a4, a5, p = (
        0.254829592,
        -0.284496736,
        1.421413741,
        -1.453152027,
        1.061405429,
        0.3275911,
    )
    sign = np.where(x < 0, -1.0, 1.0)
    ax = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + p * ax)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-ax * ax)
    return 0.5 * (1.0 + sign * y)


# ---------------------------------------------------------------------------
# 坐标轴叠加层
# ---------------------------------------------------------------------------


def regime_coverage_strip(
    ax: Axes,
    fold_dates: list[tuple[str, str]],
    regime_lookup: dict[str, str],
    *,
    palette: dict[str, str] | None = None,
    strip_height_frac: float = 0.06,
) -> None:
    # 中文说明
    # 在已有的各折 IC 分布图下方绘制市场状态色带。
    #
    # 就地修改 ``ax``。在已有绘图区下方添加一条水平窄带，
    # 用颜色标示各折所属的市场状态。
    #
    # 参数
    # ----------
    # ax : matplotlib Axes
    #     已有的各折 IC 分布图的坐标轴（例如各折 IC 的箱线图或条带图）。
    # fold_dates : (start_iso, end_iso) 元组的列表
    #     每折一项，顺序与 x 轴一致。
    # regime_lookup : dict[str, str]
    #     将标识某一折的键（例如 ``"2020-Q1"`` 或该折的开始日期）映射到市场状态标签。
    # palette : dict[str, str]，可选
    #     将市场状态标签映射到颜色。默认使用分类调色板。
    """Draw a color-coded regime strip below an existing fold-IC distribution.

    Mutates ``ax`` in place. Adds a thin horizontal strip below the existing
    plot area, color-coded by which regime each fold falls into.

    Parameters
    ----------
    ax : matplotlib Axes
        The existing fold-IC axes (e.g. boxplot or strip plot of fold ICs).
    fold_dates : list of (start_iso, end_iso)
        One entry per fold, in the same order as the x-axis.
    regime_lookup : dict[str, str]
        Maps a fold key (e.g. ``"2020-Q1"`` or fold start date) to a regime label.
    palette : dict[str, str], optional
        Maps regime labels to colors. Defaults to a categorical palette.
    """
    n_folds = len(fold_dates)
    if n_folds == 0:
        return

    palette = palette or {
        "calm": COLORS.get("blue", "#1f77b4"),
        "stress": COLORS.get("red", "#d62728"),
        "drift": COLORS.get("orange", "#ff7f0e"),
        "structural_break": COLORS.get("purple", "#9467bd"),
    }

    y0, y1 = ax.get_ylim()
    span = y1 - y0
    strip_top = y0
    strip_bot = y0 - strip_height_frac * span

    for i, (start, end) in enumerate(fold_dates):
        regime = regime_lookup.get(start, regime_lookup.get(end, "calm"))
        color = palette.get(regime, "#cccccc")
        ax.add_patch(
            plt.Rectangle(
                (i + 0.5, strip_bot),
                1.0,
                strip_top - strip_bot,
                facecolor=color,
                edgecolor="white",
                linewidth=0.5,
                clip_on=False,
            )
        )

    ax.set_ylim(strip_bot - 0.02 * span, y1)


# ---------------------------------------------------------------------------
# 分类任务辅助函数（阶段 C）
# ---------------------------------------------------------------------------


def classification_triple(
    case_study: str,
    classification_label: str,
    regression_label: str,
    *,
    families: list[str] | None = None,
    n_boot: int = 2000,
    block_length: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 各模型族排名第 1 的配置的 AUC ± CI、准确率 ± CI，以及相对于连续收益率的 IC ± CI。
    #
    # 针对 ``classification_label``，加载各模型族排名第 1 的预测集，
    # 从 ``prediction_metrics`` 读取 AUC 和准确率，并使用匹配的连续标签
    # 计算预测得分与连续收益率之间的 IC。
    #
    # 返回列：
    #     family, config_name, classification_label, regression_label,
    #     auc, auc_ci_lo, auc_ci_hi,
    #     accuracy, accuracy_ci_lo, accuracy_ci_hi,
    #     ic_continuous, ic_ci_lo, ic_ci_hi
    #
    # 状态：占位实现。尚未接入用于估计 AUC 和准确率置信区间的分块自助法。
    # 在阶段 C 开始时实现（us_firm / sp500_eo / crypto）。
    """AUC ± CI, accuracy ± CI, and IC-on-continuous ± CI per family rank-1 config.

    Loads the rank-1 prediction set per family for ``classification_label``,
    pulls AUC and accuracy from ``prediction_metrics``, and computes the IC-vs-
    continuous-return on the matched continuous label.

    Returns columns:
        family, config_name, classification_label, regression_label,
        auc, auc_ci_lo, auc_ci_hi,
        accuracy, accuracy_ci_lo, accuracy_ci_hi,
        ic_continuous, ic_ci_lo, ic_ci_hi

    Status: stub — block-bootstrap CI for AUC/accuracy not yet wired.
    Implemented at the start of Phase C (us_firm / sp500_eo / crypto).
    """
    raise NotImplementedError(
        "classification_triple is a Phase-C helper; implementation is queued for the "
        "us_firm / sp500_eo / crypto_perps walkthrough."
    )


def cross_task_matrix(
    case_study: str,
    regression_label: str,
    classification_label: str,
    *,
    families: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # {regression model, classification model} × {IC vs continuous, AUC vs binary}。
    #
    # 这张表用实证结果探讨两个问题：回归模型是否碰巧也有良好的分类表现？
    # 分类模型的连续得分是否与
    # 连续收益率相关？
    #
    # 适用范围：仅适用于在两种标签上都训练过的模型族。
    # 已确认适用的有 ``linear`` 和 ``gbm``。``latent_factors`` 仅在
    # ``us_firm_characteristics`` 上有 1 次分类训练记录。``deep_learning``
    # 在所有案例研究中均无分类训练记录。
    #
    # 返回列：
    #     family, config_name,
    #     ic_from_regression_model,   ic_reg_ci_lo,   ic_reg_ci_hi,
    #     ic_from_classification_model, ic_cls_ci_lo, ic_cls_ci_hi,
    #     auc_from_regression_model,  auc_reg_ci_lo, auc_reg_ci_hi,
    #     auc_from_classification_model, auc_cls_ci_lo, auc_cls_ci_hi
    #
    # 状态：占位实现，已安排在阶段 C 实现。
    """{regression model, classification model} × {IC vs continuous, AUC vs binary}.

    Empirical curiosity table — does the regression model accidentally classify
    well? Does the classification model's continuous score correlate with the
    continuous return?

    Coverage caveat: only feasible for families that trained on both label
    types. Confirmed coverage: ``linear`` and ``gbm``. ``latent_factors`` has 1
    classification run for ``us_firm_characteristics`` only. ``deep_learning``
    has zero classification runs across all CSs.

    Returns columns:
        family, config_name,
        ic_from_regression_model,   ic_reg_ci_lo,   ic_reg_ci_hi,
        ic_from_classification_model, ic_cls_ci_lo, ic_cls_ci_hi,
        auc_from_regression_model,  auc_reg_ci_lo, auc_reg_ci_hi,
        auc_from_classification_model, auc_cls_ci_lo, auc_cls_ci_hi

    Status: stub — implementation queued for Phase C.
    """
    raise NotImplementedError(
        "cross_task_matrix is a Phase-C helper; implementation is queued for the "
        "us_firm / sp500_eo / crypto_perps walkthrough."
    )


# ---------------------------------------------------------------------------
# 共形预测覆盖率诊断（主线文档 v2 §7）
# ---------------------------------------------------------------------------


def conformal_coverage_diagnostic(
    case_study: str,
    label: str | None = None,
    *,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    families: list[str] | None = None,
    embargo_steps: int | None = None,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
) -> pl.DataFrame:
    # 中文说明
    # 按模型族衡量用于确定头寸大小的区间宽度所对应的实际覆盖率。
    #
    # 每个模型族与标称覆盖水平的组合占一行，由
    # :func:`~case_studies.utils.conformal.walk_forward_conformal_coverage` 对
    # `conformal_weighted` 分配头寸时使用的估计器进行测量。这项指标用于诊断残差的离散程度，
    # 不构成覆盖率保证：头寸分配流程中没有任何步骤读取区间或覆盖水平。
    #
    # **每行描述的配置。** 在该模型族中，先取 IC 历史记录最长的配置，
    # 再从中选取验证集 ``ic_mean_daily`` 排名第 1 的配置。这是模型层面的排名。
    # 筛选流程的排名依据不同，各筛选阶段均按验证集回测的夏普比率排名。
    # 这里采用模型层面的排名，是因为诊断在模型分析笔记本中运行，
    # 此时尚无回测结果可供排名。因此，每行通过 ``family`` 和
    # ``config_name`` 两列指明该模型族中 IC 领先的配置，
    # 并不说明后续筛选流程最终选中了哪个配置。
    #
    # ``embargo_steps`` 默认取 :func:`~case_studies.utils.conformal.sizing_conformal_lag`
    # 针对该案例研究和标签给出的值，即经审核的预测期，最短为一个时间步。
    #
    # 返回列：
    #     family, config_name, nominal_level,
    #     empirical_coverage, mean_interval_width_frac_std, n_test, n_uncalibrated
    """Per-family realised coverage of the widths that size positions.

    One row per family and nominal level, measured by
    :func:`~case_studies.utils.conformal.walk_forward_conformal_coverage` on the estimator
    `conformal_weighted` allocates with. It is a diagnostic of residual dispersion, not a
    guarantee: nothing in the allocation path reads an interval or a coverage level.

    **Which configuration each row describes.** The family's rank-1 validation config by
    ``ic_mean_daily``, over the configs with the longest IC history. That is a model-level
    ranking and not the pipeline's - every selection stage ranks on validation backtest Sharpe -
    and it is used here because this diagnostic runs in the model-analysis notebook, before any
    backtest exists to rank. So a row names the family's IC leader, in the ``family`` and
    ``config_name`` columns, and says nothing about which configuration the funnel went on to
    select.

    ``embargo_steps`` defaults to :func:`~case_studies.utils.conformal.sizing_conformal_lag`
    for this case study and label, which is the reviewed horizon floored at one step.

    Returns columns:
        family, config_name, nominal_level,
        empirical_coverage, mean_interval_width_frac_std, n_test, n_uncalibrated
    """
    label = label or PRIMARY_LABELS[case_study]
    db = registry_path(case_study)
    if not db.exists():
        return _empty_frame(_CONFORMAL_COVERAGE_SCHEMA)

    family_clause = ""
    params: list = [label]
    if families:
        placeholders = ",".join("?" * len(families))
        family_clause = f"AND t.family IN ({placeholders})"
        params.extend(families)

    sql = f"""
        SELECT
            t.family,
            t.config_name,
            p.prediction_hash,
            pm.ic_mean_daily,
            pm.ic_n_days
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          AND p.split = 'validation'
          AND pm.ic_mean_daily IS NOT NULL
          {family_clause}
    """
    rows = _query(db, sql, tuple(params))
    if rows.is_empty():
        return _empty_frame(_CONFORMAL_COVERAGE_SCHEMA)

    leaders = (
        rows.with_columns(pl.col("ic_n_days").max().over("family").alias("_family_days"))
        .filter(
            pl.col("ic_n_days").is_not_null(),
            pl.col("ic_n_days") == pl.col("_family_days"),
        )
        .sort("ic_mean_daily", descending=True, nulls_last=True)
        .group_by("family")
        .first()
    )

    # 到这里才确定该值，是因为注册库中尚无验证记录时，函数就会返回上面的空数据框，
    # 而案例研究在预测期经过审核之前就会处于这种状态。
    if embargo_steps is None:
        embargo_steps = sizing_conformal_lag(case_study, label)

    pred_dir = db.parent / "predictions"
    out_rows: list[dict] = []
    for fam, cfg, p_hash in zip(
        leaders["family"].to_list(),
        leaders["config_name"].to_list(),
        leaders["prediction_hash"].to_list(),
    ):
        pq = pred_dir / p_hash / "predictions.parquet"
        if not pq.exists():
            continue
        try:
            coverage_rows = walk_forward_conformal_coverage(
                pl.read_parquet(pq),
                levels=levels,
                embargo_steps=embargo_steps,
                min_calibration_n=min_calibration_n,
            )
        except ValueError:
            continue
        out_rows.extend({"family": fam, "config_name": cfg, **row} for row in coverage_rows)

    if not out_rows:
        return _empty_frame(_CONFORMAL_COVERAGE_SCHEMA)
    return pl.DataFrame(out_rows).sort(["family", "nominal_level"])


__all__ = [
    "holdout_decay_table",
    "selection_adjusted_leader_table",
    "headline_forest_plot",
    "fold_heatmap_with_ci",
    "regime_coverage_strip",
    "classification_triple",
    "cross_task_matrix",
    "conformal_coverage_diagnostic",
]
