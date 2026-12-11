# 中文说明
# 为每个案例研究计算选择偏差指标，并将其登记到 ``cohort_metrics`` 表中。
#
# 本模块是仓库中计算各组选择偏差指标的实现。策略分析笔记本
# （``NN_strategy_analysis.py``）会运行该模块，因此读者即使从未读过第 20 章，
# 也能得到已填入数据的 ``cohort_metrics`` 表。实现原样迁自
# ``agents/scripts/backfill_cohort_metrics.py``（引擎重新运行后用于回填数据的脚本），
# 唯一的改动是现在通过 :func:`case_studies.utils.registry.register_cohort_metrics`
# 写入各组数据，取代了原先内联的插入或更新操作。
#
# 对于每个案例研究，表中按组记录以下指标：
#
# * 分别采用原始 K、MP-K 和 ER-K 计算的折减夏普比率（DSR），以及相应的 p 值、expected_max_sharpe 和 min_trl_periods
# * 有效试验次数（n_trials_effective_mp / _er）
# * 领先变体的 Rademacher 调整夏普比率界限 + 复杂度
# * 以 ``STAGE_BASELINE`` 为基准的 White 现实检验
# * 对逐折夏普比率矩阵应用 CSCV 得到的回测过拟合概率（PBO）
# * 领先变体的夏普比率 / 索提诺比率 / MinTRL
#
# 计算采用三种分组粒度：按模型族、按（阶段，标签）组合，以及按标签。
# 设计依据见 ``~/ml4t/agents/memory/UNCERTAINTY_ARCHITECTURE.md``。
#
# ``universe_filter`` 参数将各组限定为 ``signal.universe_filter`` 等于指定值的回测。
# 这一限制对 ``nasdaq100_microstructure`` 至关重要：计算选择偏差所用的 K 时，
# 必须避免将数千条已停用的全标的池记录混入，
# 以免冲淡精心筛选的 ``causal_top50`` 回测集合的代表性。
"""Compute-and-register the per-case-study ``cohort_metrics`` selection-bias table.

This is the in-repo home of the cohort selection-bias producer that the
strategy-analysis notebook (``NN_strategy_analysis.py``) runs so a reader who
never touches Chapter 20 still lands a populated ``cohort_metrics`` table. It
was migrated verbatim from ``agents/scripts/backfill_cohort_metrics.py`` (the
post-engine-rerun backfill); the only change is that the per-cohort write goes
through :func:`case_studies.utils.registry.register_cohort_metrics` instead of
an inline upsert.

For each case study the table carries, per cohort:

* Raw-K, MP-K, ER-K DSR (with p-values, expected_max_sharpe, min_trl_periods)
* Effective trial counts (n_trials_effective_mp / _er)
* Rademacher-Adjusted Sharpe leader bound + complexity
* White's Reality Check vs ``STAGE_BASELINE``
* PBO via CSCV on per-fold Sharpe matrix
* Leader Sharpe / Sortino / MinTRL

Three cohort granularities are computed: per-family, per-(stage, label), and
per-label. See ``~/ml4t/agents/memory/UNCERTAINTY_ARCHITECTURE.md`` for the
design rationale.

The ``universe_filter`` argument scopes cohorts to backtests whose
``signal.universe_filter`` equals the given value — load-bearing for
``nasdaq100_microstructure``, whose curated ``causal_top50`` carrier must not be
diluted by thousands of dead full-universe rows in the selection-bias K.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

import numpy as np
import polars as pl

from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from case_studies.utils.registry import register_cohort_metrics
from case_studies.utils.registry.store import _case_dir, _utc_now
from case_studies.utils.uncertainty import (
    STAGE_BASELINE,
    STAGE_SEQUENCE,
    EntireRegistry,
    PredictionScope,
    compute_cohort_metrics,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)

logger = logging.getLogger("cohort_metrics")

# 只要预测集中有一折的预测值为常数（IC 为 NULL），统计组内试验次数时就必须排除该预测集，
# 因为退化的 L1/EN 配置不算有效试验。
# 该筛选子句统一在 notebook_contracts 中定义。
_DEGENERATE_CLAUSE = degenerate_prediction_sql("ps.prediction_hash")

# 可选的范围限制：设置后，列出三类分组的函数还要求
# 回测在信号阶段的 universe_filter 等于指定值。
_UNIVERSE_FILTER_CLAUSE = "json_extract(br.spec_json, '$.strategy.signal.universe_filter') = ?"

# 可将范围限定为调用方报告的总体。分组反映的是“尝试过多少种变体”，
# 因此，保留已淘汰的一代变体会使 K 虚增，其中的变体甚至可能位居全组第一。
# 这样一来，校正计算就会纳入调用方已排除的变体。如果没有这项限制，笔记本即使
# 检测到过时的分组记录并请求重建，写回的仍会是同一批记录。
_LIVE_POPULATION_CLAUSE = " AND ps.prediction_hash IN (SELECT value FROM json_each(?))"


def _registry_db(cs: str) -> Path:
    return _case_dir(cs) / "run_log" / "registry.db"


def _equal_weight_benchmark_hash(db: sqlite3.Connection, label: str) -> str | None:
    # 中文说明
    # 查找此标签对应的等权基准的 backtest_hash。
    #
    # 启发式查找条件：stage='signal'、family='benchmark'、配置方法=equal_weight，
    # 且标签匹配。若未找到，则回退到信号阶段的第一条等权记录。
    """Find the equal-weight benchmark backtest_hash for this label.

    Heuristic: stage='signal', family='benchmark', allocation method=equal_weight,
    matching label. Falls back to first signal-stage equal-weight row.
    """
    rows = db.execute(
        """
        SELECT br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        WHERE br.stage = 'signal' AND tr.label = ?
          AND (tr.family = 'benchmark' OR tr.family = 'equal_weight')
        LIMIT 1
        """,
        (label,),
    ).fetchall()
    if rows:
        return rows[0][0]
    return None


def _stage_leader_hash(db: sqlite3.Connection, stage: str, label: str) -> str | None:
    # 中文说明
    # 在给定的阶段和标签组合下，查找夏普比率最高的回测。
    """Find the highest-Sharpe backtest at a given stage+label."""
    row = db.execute(
        f"""
        SELECT br.backtest_hash
        FROM backtest_runs br
        JOIN backtest_metrics bm ON br.backtest_hash=bm.backtest_hash
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE br.stage = ? AND tr.label = ? AND bm.sharpe IS NOT NULL
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        ORDER BY bm.sharpe DESC LIMIT 1
        """,
        (stage, label),
    ).fetchone()
    return row[0] if row else None


def _resolve_baseline_hash(db: sqlite3.Connection, stage: str, label: str) -> str | None:
    # 中文说明
    # 返回最近一个有记录的先前阶段中排名第一的回测，或返回等权基准。
    #
    # 所有 ``<stage>_leader`` 类型均按名称解析，无需硬编码列表。因此，在
    # :data:`STAGE_SEQUENCE` 中新增阶段或调整阶段顺序，不会导致函数悄然返回 ``None``。
    # 如果指定阶段没有该标签的回测，例如某个案例研究尚未运行风险阶段，
    # 则沿 :data:`STAGE_SEQUENCE` 逐阶段向前查找，
    # 最终回退到等权基准。
    """Leader of the nearest earlier stage that has rows, or the equal-weight benchmark.

    Any ``<stage>_leader`` kind resolves by name rather than by a hardcoded list, so adding
    or reordering a stage in :data:`STAGE_SEQUENCE` cannot leave this returning ``None``
    silently. When the named stage has no backtests for this label - a case study that has
    not run the risk stage yet - the search walks back through :data:`STAGE_SEQUENCE` and
    ends at the equal-weight benchmark.
    """
    kind = STAGE_BASELINE.get(stage, "equal_weight")
    if kind == "equal_weight":
        return _equal_weight_benchmark_hash(db, label)
    if not kind.endswith("_leader"):
        return None
    candidate = kind[: -len("_leader")]
    while candidate in STAGE_SEQUENCE:
        leader = _stage_leader_hash(db, candidate, label)
        if leader is not None:
            return leader
        idx = STAGE_SEQUENCE.index(candidate)
        if idx == 0:
            break
        candidate = STAGE_SEQUENCE[idx - 1]
    return _equal_weight_benchmark_hash(db, label)


def _per_fold_sharpe_by_variant(db: sqlite3.Connection, hashes: list[str]) -> dict[str, np.ndarray]:
    # 中文说明
    # 对每个变体，返回其逐折夏普比率数组（缺失折记为 NaN）。
    #
    # 如果某个变体没有任何折记录，就将其剔除。只要有*任一*变体包含某一折，
    # 该折就纳入统一的折索引；缺失项记为 NaN。
    """For each variant, return the per-fold Sharpe array (NaN for missing folds).

    Variants are dropped if no fold rows are recorded. Folds present for *any*
    variant become the canonical fold index; missing entries are NaN.
    """
    if not hashes:
        return {}
    rows = db.execute(
        f"""
        SELECT backtest_hash, fold_id, sharpe
        FROM backtest_fold_metrics
        WHERE backtest_hash IN ({",".join("?" * len(hashes))})
              AND sharpe IS NOT NULL
        """,
        hashes,
    ).fetchall()
    by_variant: dict[str, dict[int, float]] = {}
    for h, fid, sh in rows:
        by_variant.setdefault(h, {})[int(fid)] = float(sh)
    if not by_variant:
        return {}
    all_folds = sorted({fid for fmap in by_variant.values() for fid in fmap})
    out = {}
    for h, fmap in by_variant.items():
        out[h] = np.array([fmap.get(f, np.nan) for f in all_folds], dtype=np.float64)
    return out


def _list_family_cohorts(
    db: sqlite3.Connection,
    universe_filter: str | None = None,
    prediction_hashes: list[str] | None = None,
) -> list[tuple[str, str, str, list[str]]]:
    # 中文说明
    # 对每个按模型族划分的组，返回 [(stage, label, family, [hash, ...])]。
    #
    # 仅使用 ``split='validation'`` 的记录：各组的选择偏差在验证集上衡量，
    # 而非在留出集上衡量。对于留出窗口与验证窗口互不重叠的案例研究，
    # 纳入留出集回测会干扰通过内连接
    # 对齐数据的结果。
    """Return [(stage, label, family, [hash, ...])] for each per-family cohort.

    Restricted to ``split='validation'`` rows: cohort selection-bias is a
    measurement on the validation surface, not on the holdout. Including
    holdout backtests pollutes the inner-join alignment for case studies
    whose holdout window is disjoint from the validation window.
    """
    extra = f" AND {_UNIVERSE_FILTER_CLAUSE}" if universe_filter else ""
    params = (universe_filter,) if universe_filter else ()
    extra += _LIVE_POPULATION_CLAUSE if prediction_hashes is not None else ""
    params += (json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()
    rows = db.execute(
        f"""
        SELECT br.stage, tr.label, tr.family, br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE ps.split = 'validation'{extra}{_DEGENERATE_CLAUSE}
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        """,
        params,
    ).fetchall()
    cohorts: dict[tuple[str, str, str], list[str]] = {}
    for stage, label, family, h in rows:
        cohorts.setdefault((stage or "signal", label, family), []).append(h)
    return [(s, l, f, hs) for (s, l, f), hs in cohorts.items() if len(hs) >= 2]


def _list_stagelabel_cohorts(
    db: sqlite3.Connection,
    universe_filter: str | None = None,
    prediction_hashes: list[str] | None = None,
) -> list[tuple[str, str, list[str]]]:
    # 中文说明
    # 与 ``_list_family_cohorts`` 一致，仅使用验证集。
    """Per ``_list_family_cohorts``: validation-split only."""
    extra = f" AND {_UNIVERSE_FILTER_CLAUSE}" if universe_filter else ""
    params = (universe_filter,) if universe_filter else ()
    extra += _LIVE_POPULATION_CLAUSE if prediction_hashes is not None else ""
    params += (json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()
    rows = db.execute(
        f"""
        SELECT br.stage, tr.label, br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE ps.split = 'validation'{extra}{_DEGENERATE_CLAUSE}
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        """,
        params,
    ).fetchall()
    cohorts: dict[tuple[str, str], list[str]] = {}
    for stage, label, h in rows:
        cohorts.setdefault((stage or "signal", label), []).append(h)
    return [(s, l, hs) for (s, l), hs in cohorts.items() if len(hs) >= 2]


def _list_label_cohorts(
    db: sqlite3.Connection,
    universe_filter: str | None = None,
    prediction_hashes: list[str] | None = None,
) -> list[tuple[str, list[str]]]:
    # 排除 cost_sensitivity：这些记录是对固定策略配置所做的扰动分析，
    # 并不代表其他候选策略。不得将它们计入试验次数，导致选择偏差计算所用的 K 虚增。
    # 相应的第 1 名选取规则见
    # ``strategy_analysis.SELECTION_STAGES``。
    # 与 ``_list_family_cohorts`` 一致，仅使用验证集。
    extra = f" AND {_UNIVERSE_FILTER_CLAUSE}" if universe_filter else ""
    params = (universe_filter,) if universe_filter else ()
    extra += _LIVE_POPULATION_CLAUSE if prediction_hashes is not None else ""
    params += (json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()
    rows = db.execute(
        f"""
        SELECT tr.label, br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE COALESCE(br.stage, 'signal') != 'cost_sensitivity'
          AND ps.split = 'validation'{extra}{_DEGENERATE_CLAUSE}
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        """,
        params,
    ).fetchall()
    cohorts: dict[str, list[str]] = {}
    for label, h in rows:
        cohorts.setdefault(label, []).append(h)
    return [(l, hs) for l, hs in cohorts.items() if len(hs) >= 2]


def process_cohort(
    cs: str,
    db: sqlite3.Connection,
    *,
    cohort_type: str,
    stage: str | None,
    label: str,
    family: str | None,
    member_hashes: list[str],
    ppy: float,
) -> tuple[dict | None, str]:
    # 中文说明
    # 计算一组的指标。返回 ``(cohort_row_or_None, message)``。
    #
    # 成功时，第一个元素是可直接传给 :func:`register_cohort_metrics` 的字典 ``{cohort_type, stage, label,
    # family, metrics}``；跳过该组时，第一个元素为 ``None``
    # （例如，有收益率数据的变体不足两个，或计算结果为空）。
    """Compute one cohort. Returns ``(cohort_row_or_None, message)``.

    On success the first element is a dict ``{cohort_type, stage, label,
    family, metrics}`` ready for :func:`register_cohort_metrics`; ``None`` on a
    skip (fewer than two variants with returns, empty compute result, etc.).
    """
    returns_by_hash: dict[str, pl.DataFrame] = {}
    for h in member_hashes:
        frame = load_daily_returns_with_timestamp(cs, h)
        if frame is not None and frame.height >= 4:
            returns_by_hash[h] = frame
    if len(returns_by_hash) < 2:
        return None, f"only {len(returns_by_hash)} variant(s) with returns"

    # 查找现实检验所用的基准
    baseline_stage = stage or ("signal" if cohort_type == "label" else None)
    baseline_hash = None
    if baseline_stage:
        baseline_hash = _resolve_baseline_hash(db, baseline_stage, label)
    baseline_frame = (
        load_daily_returns_with_timestamp(cs, baseline_hash)
        if baseline_hash and baseline_hash in returns_by_hash
        else load_daily_returns_with_timestamp(cs, baseline_hash)
        if baseline_hash
        else None
    )
    # 如果基准属于该组，就将其从挑战者中移除，以免与自身比较
    challengers = (
        {h: f for h, f in returns_by_hash.items() if h != baseline_hash}
        if baseline_hash
        else returns_by_hash
    )
    if len(challengers) < 2:
        challengers = returns_by_hash  # 移除基准会使组内变体不足两个

    # 用于计算 PBO 的逐折夏普比率（仅对按模型族划分的组有意义）。
    # 字典的键必须是 backtest_hash，compute_cohort_metrics 要求使用该键
    # 以满足 leader_hash 的外键约束。
    fold_returns_by_hash: dict[str, np.ndarray] | None = None
    if cohort_type == "family":
        fold_returns_by_hash = _per_fold_sharpe_by_variant(db, list(challengers.keys()))
        if len(fold_returns_by_hash) < 2:
            fold_returns_by_hash = None

    baseline_arr_for_rc = None
    if baseline_frame is not None:
        baseline_arr_for_rc = baseline_frame.select(pl.col("ret")).to_numpy().ravel()

    metrics = compute_cohort_metrics(
        challengers,
        periods_per_year=ppy,
        baseline_returns=baseline_arr_for_rc,
        fold_returns_by_hash=fold_returns_by_hash,
    )
    if not metrics:
        return None, "compute_cohort_metrics returned empty"

    metrics["computed_at"] = _utc_now()
    leader_hash_short = str(metrics.get("leader_hash", ""))[:8]
    k_total = metrics.get("k_variants", "")
    k_mp = metrics.get("n_trials_effective_mp", "-")
    k_er = metrics.get("n_trials_effective_er", "-")
    dsr_er = metrics.get("dsr_er", "-")
    cohort_row = {
        "cohort_type": cohort_type,
        "stage": stage,
        "label": label,
        "family": family,
        "metrics": metrics,
    }
    return cohort_row, (
        f"leader={leader_hash_short} K={k_total} K_eff_mp={k_mp} K_eff_er={k_er} dsr_er={dsr_er}"
    )


def compute_and_register(
    cs: str,
    *,
    universe_filter: str | None = None,
    verbose: bool = True,
    case_dir: Path | None = None,
    prediction_hashes: PredictionScope,
) -> dict[str, int]:
    # 中文说明
    # 计算 ``cs`` 的所有分组指标，并将结果写入 ``cohort_metrics``。
    #
    # 对案例研究注册表按三种粒度（family、stagelabel、label）进行计算，
    # 然后一次调用 :func:`register_cohort_metrics`，写入所有已计算的分组记录
    # （该函数还会删除领先变体已找不到对应 ``backtest_runs``
    # 记录的分组）。
    #
    # 返回按分组粒度统计数量的字典，例如
    # ``{"family": 6, "stagelabel": 4, "label": 2, "errors": 0,
    # "dangling_pruned": 0}``。
    #
    # ``prediction_hashes`` 将每个组限定在指定总体内，因此，调用方报告当前仍在使用的变体时，
    # 得到的校正值仅根据这些变体计算，而非根据整个注册表计算。
    # ``ENTIRE_REGISTRY`` 表示请求读取整个注册表。
    #
    # 此参数没有默认值。K 是计算下方折减夏普比率时所校正的试验次数，
    # 因此该参数决定了公布的数值涵盖哪些试验。以前默认采用最宽范围时，
    # 即使省略该参数，代码也能通过类型检查并正常运行，得到一个看似合理的 K，
    # 其中却计入了调用方未报告的其他代变体。参见 ``uncertainty.ENTIRE_REGISTRY``。
    """Compute all cohorts for ``cs`` and persist them to ``cohort_metrics``.

    Runs the three cohort granularities (family, stagelabel, label) over the
    case-study registry, then writes every computed cohort in a single call to
    :func:`register_cohort_metrics` (which also prunes cohort rows whose leader
    no longer maps to a ``backtest_runs`` row).

    Returns a per-granularity count dict, e.g.
    ``{"family": 6, "stagelabel": 4, "label": 2, "errors": 0,
    "dangling_pruned": 0}``.

    ``prediction_hashes`` restricts every cohort to that population, so a caller reporting
    a live population gets corrections computed over it rather than over the whole registry;
    ``ENTIRE_REGISTRY`` asks for the whole-registry read.

    It carries no default. K is the trial count the deflated Sharpe below it is adjusted
    for, so this argument decides what a published number covers, and a default of the
    widest reading meant omitting it type-checked, ran and produced a plausible K over
    generations the caller does not report. See ``uncertainty.ENTIRE_REGISTRY``.
    """
    db_path = (case_dir / "run_log" / "registry.db") if case_dir else _registry_db(cs)
    if not db_path.exists():
        logger.warning("no registry for %s", cs)
        return {"family": 0, "stagelabel": 0, "label": 0, "errors": 0, "dangling_pruned": 0}

    live = None if isinstance(prediction_hashes, EntireRegistry) else list(prediction_hashes)
    counts = {"family": 0, "stagelabel": 0, "label": 0, "errors": 0}
    ppy = periods_per_year_from_setup(cs)
    cohort_rows: list[dict] = []

    db = sqlite3.connect(str(db_path), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000;")
    try:
        if verbose:
            print(f"[cohort_metrics] {cs} (ppy={ppy})", flush=True)
        for cohort_type, lister, builder in (
            (
                "family",
                _list_family_cohorts,
                lambda r: dict(stage=r[0], label=r[1], family=r[2], hashes=r[3]),
            ),
            (
                "stagelabel",
                _list_stagelabel_cohorts,
                lambda r: dict(stage=r[0], label=r[1], family=None, hashes=r[2]),
            ),
            (
                "label",
                _list_label_cohorts,
                lambda r: dict(stage=None, label=r[0], family=None, hashes=r[1]),
            ),
        ):
            cohorts = lister(db, universe_filter, live)
            if verbose:
                print(f"  {cohort_type}: {len(cohorts)} cohorts", flush=True)
            if universe_filter is not None and not cohorts:
                logger.warning(
                    "%s: universe_filter=%r yielded 0 %s cohorts "
                    "(filter likely does not apply to this case study)",
                    cs,
                    universe_filter,
                    cohort_type,
                )
            for i, raw in enumerate(cohorts, 1):
                c = builder(raw)
                t0 = time.time()
                try:
                    row, msg = process_cohort(
                        cs,
                        db,
                        cohort_type=cohort_type,
                        stage=c["stage"],
                        label=c["label"],
                        family=c["family"],
                        member_hashes=c["hashes"],
                        ppy=ppy,
                    )
                except Exception as exc:  # noqa: BLE001 — one cohort must not abort the rest
                    if verbose:
                        # 显示文字：[`{i}`/`{len(cohorts)}`] `{cohort_type}` 错误：`{exc}`
                        print(f"    [{i}/{len(cohorts)}] {cohort_type} ERROR: {exc}", flush=True)
                    counts["errors"] += 1
                    continue
                if row is not None:
                    cohort_rows.append(row)
                    counts[cohort_type] += 1
                    if verbose:
                        # 显示文字：[`{i}`/`{len(cohorts)}`] `{cohort_type}` 阶段=`{c['stage']}` 标签=`{c['label']}` 模型族=`{c['family']}` `{msg}` (`{time.time() - t0:.1f}`s)
                        print(
                            f"    [{i}/{len(cohorts)}] {cohort_type} "
                            f"stage={c['stage']} label={c['label']} family={c['family']} "
                            f"{msg} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                elif verbose:
                    # 显示文字：[`{i}`/`{len(cohorts)}`] `{cohort_type}` 阶段=`{c['stage']}` 标签=`{c['label']}` 模型族=`{c['family']}` 跳过：`{msg}`
                    print(
                        f"    [{i}/{len(cohorts)}] {cohort_type} "
                        f"stage={c['stage']} label={c['label']} family={c['family']} "
                        f"SKIP: {msg}",
                        flush=True,
                    )
    finally:
        db.close()

    n_pruned = register_cohort_metrics(cs, cohort_rows, replace_all=True, case_dir=case_dir)
    counts["dangling_pruned"] = n_pruned
    if verbose:
        # 显示文字：[cohort_metrics] `{cs}`：按模型族=`{counts['family']}` 按阶段和标签=`{counts['stagelabel']}` 按标签=`{counts['label']}` 错误数=`{counts['errors']}` dangling_pruned=`{n_pruned}`
        print(
            f"[cohort_metrics] {cs}: family={counts['family']} "
            f"stagelabel={counts['stagelabel']} label={counts['label']} "
            f"errors={counts['errors']} dangling_pruned={n_pruned}",
            flush=True,
        )
    return counts
