# 中文说明
# 为每个案例计算配对指标并登记到 ``backtest_paired_metrics`` 表中。
#
# 本模块是仓库中负责配对自助抽样并写入结果的实现。策略分析笔记本（``NN_strategy_analysis.py``）会调用它，因此读者即使从未运行第 20 章的代码，也能得到填有数据的 ``backtest_paired_metrics`` 表。笔记本据此绘制 §2 的阶段转换瀑布图，展示 §6 的留出期表现衰减及留出期表现与基准的比较，并给出 §7 中以基准为参照的诊断结果，无须在展示时重新进行自助抽样。
#
# 计算逻辑原样取自 ``20_strategy_synthesis/01_aggregate_synthesis.py`` 中负责写表的两段循环。唯一改动是将各案例的选择配置（标签限制、固定的梯级、固定的回测策略配置及频率）作为参数传入，原先这些配置取自第 20 章模块的全局变量。这样，单个案例就能独立运行。第 20 章的汇总流程随后可以逐个案例调用此函数，自身只负责读取结果。
#
# 每个案例生成六类配对：
#
# 1. 信号阶段第 1 名（总体）↔ 等权基准（总体）
# 2. 跨阶段选出的第 1 名在留出期的表现 ↔ 等权基准（留出窗口）
# 3. 留出期第 1 名 ↔ 同一谱系的验证期第 1 名（窗口不相交）
# 4. 资产配置阶段第 1 名 ↔ 信号阶段第 1 名（同一窗口，比较阶段转换）
# 5. 成本敏感性阶段第 1 名 ↔ 资产配置阶段第 1 名（同一窗口）
# 6. 风险叠加阶段第 1 名 ↔ 成本敏感性阶段第 1 名（同一窗口）
#
# 除第 3 类外，各类配对均采用配对平稳分块自助法（``compute_paired_uncertainty``）。第 3 类的两个窗口没有共同观测，无法逐期配对构造差值序列，因此分别在各自窗口内独立抽样（``compute_independent_diff_uncertainty``）。窗口不相交意味着无法配对，但不能据此推断两个夏普比率相互独立。所得区间针对这两个特定窗口之间的夏普比率差进行了校准，不能据此判断策略在两个窗口中是否具有相同的优势。具体测量方法见该函数。
"""Compute-and-register the per-case-study ``backtest_paired_metrics`` table.

In-repo home of the paired-bootstrap producer that the strategy-analysis
notebook (``NN_strategy_analysis.py``) runs so a reader who never touches
Chapter 20 still lands a populated ``backtest_paired_metrics`` table. It renders
§2 (stage-transition waterfall), §6 (holdout decay + holdout-vs-benchmark) and
§7 (benchmark-aware diagnostics) without inline bootstrap recomputation.

The logic is extracted verbatim from the two producer loops in
``20_strategy_synthesis/01_aggregate_synthesis.py``; the only change is that the
per-case-study selection config (label restriction, rung pin, carrier pin,
frequency) is passed in as arguments rather than read from Ch20 module globals,
so a single case study can run standalone. The Chapter-20 aggregate can later
call this function per case study and become a pure reader.

Six pair types are produced per case study:

1. signal rank-1 (overall) ↔ equal-weight (overall)
2. cross-stage rank-1 holdout ↔ equal-weight (holdout window)
3. holdout rank-1 ↔ validation rank-1 of the same lineage (disjoint windows)
4. allocation rank-1 ↔ signal rank-1 (same window, stage transition)
5. cost-sensitivity rank-1 ↔ allocation rank-1 (same window)
6. risk-overlay rank-1 ↔ cost-sensitivity rank-1 (same window)

All pairs use the paired stationary block bootstrap
(``compute_paired_uncertainty``); pair #3 uses independent per-window draws
(``compute_independent_diff_uncertainty``) because its two windows share no
observations, so there is no difference series to pair on. Disjointness removes the
pairing; it does not make the two Sharpes independent, and the interval that comes
back is calibrated for the gap between those two windows rather than for the
strategy having one edge across both. See that function for the measurement.
"""

from __future__ import annotations

import json
import sqlite3
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from case_studies.utils.analytics import DISPLAY_NAMES
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_returns
from case_studies.utils.notebook_contracts import degenerate_prediction_hashes
from case_studies.utils.registry.registration import register_paired_metrics
from case_studies.utils.strategy_analysis import (
    is_refit_of,
    training_run_fitted_for_the_holdout,
)
from case_studies.utils.uncertainty import (
    SIGNAL_BASELINE_BY_CASE_STUDY,
    STAGE_SEQUENCE,
    CarrierScope,
    EntireRegistry,
    NoCarrier,
    PredictionScope,
    compute_independent_diff_uncertainty,
    compute_paired_uncertainty,
    descends_from,
    joint_returns,
)
from utils.paths import get_case_study_dir

# 合并哪些阶段来选跨阶段第 1 名，与 strategy_analysis.SELECTION_STAGES 一致。
_PAIRED_STAGES = ("signal", "allocation", "risk_overlay")


def _min_paired_n(ppy: int) -> int:
    # 中文说明
    # 按观测频率设置序列长度下限，使配对自助抽样保持稳定。
    #
    # 原来约 21 个观测的下限针对日频数据设计，约为一个月的观测。月频案例（例如 ``us_firm_characteristics``）的留出期本来就只有约 12 个观测，``compute_paired_uncertainty`` 在 n=12 时也能正常运行。用 ``ppy`` 调整下限，以免按日频设定的检查挡住月频或周频案例。
    """Minimum series length for paired-bootstrap stability, frequency-aware.

    The ~21 floor was written for daily cadences (about a month of obs).
    Monthly case studies (e.g. ``us_firm_characteristics``) have ~12 holdout
    observations by design, and ``compute_paired_uncertainty`` runs cleanly
    on n=12. Scale the floor with ``ppy`` so monthly/weekly CSs aren't
    blocked by a daily-tuned guard.
    """
    if ppy <= 12:  # 月频
        return 6
    if ppy <= 52:  # 周频
        return 12
    return 21  # 日频、8h 或日内频率


# 有两个案例把标准策略固定在级联流程的某一梯级，与 `20_strategy_synthesis/01_aggregate_synthesis.py::_CLUSTER_RUNG_RESTRICTIONS` 的规定一致。本模块也保留这项定义，因为各案例自己的策略分析笔记本需要在不导入章节模块的情况下作出同样的选择。若两处定义出现分歧，`tests/test_rung_pins_match_chapter_20.py` 会失败。
#
# sp500_options：梯级 1（中间价到中间价，以基点计）和梯级 2（全标的池持有至到期，HTM）都带有 `universe_filter="full"`，因此若只按标的池筛选，`ORDER BY sharpe DESC
# LIMIT 1` 会随当前数据选择两者中表现较高的梯级。将标的池与 `exit_at_max_days` 合并为固定条件，就能确定唯一的第 1 名，并与持有至到期的设定一致。
#
# nasdaq100_microstructure：在主标签上选择成本可行的参数扫描。匹配依据是任一注册表都可满足的设计属性，选择在启封留出集之前就已确定。
#
# 固定条件以前还指定了 `family == "ensemble"`。最初采用平均预测集成，是因为单模型基线在这个案例上的表现不值得报告，后来情况有变：2026-09-14 在成本可行的候选池实测，`deep_learning/nlinear` 在 `fwd_ret_15m` 上达到 +2.300，而集成模型只有 +0.566。固定选集成模型会让每一次配对都以池中最弱的一项为参照。现在已去掉模型族限制；集成模型的记录仍在注册表里，仍可被选中，只是其他候选也有资格。
#
# 标签现在也是固定条件，以前并非一直如此。去掉模型族限制之后，标签的作用更大。候选池横跨四个已声明标签，仅固定标的池会让 `ORDER BY sharpe DESC
# LIMIT 1` 自由地在四者间选择。例如 `fwd_dir_15m` 可达 +2.416，高于主标签的最佳表现，这会让第一名悄悄切换到本书介绍这个案例时未采用的标签。固定条件漏掉某个维度，选择就会在那个维度上暗中发生。
#
# 本书为这个案例列出的正是 `fwd_ret_15m`：见表 11.6（`NASDAQ-100 15m | fwd_ret_15m`）、第 12 章案例表（`15 minutes | forward
# return`）和第 13 章案例表（`15 minutes | NLinear`）。`config/setup.yaml::labels.primary` 也这样规定，`tests/test_rung_pin_label.py` 会断言这两处保持一致。
RUNG_PINS: dict[str, dict] = {
    "sp500_options": {
        "predicate": (pl.col("universe_filter") == "liquid") & pl.col("exit_at_max_days").is_null(),
        "universe_filter": "liquid",
        "exit_at_max_days": None,
    },
    "nasdaq100_microstructure": {
        "predicate": (pl.col("universe_filter") == "cost_feasible")
        & (pl.col("label") == "fwd_ret_15m"),
        "universe_filter": "cost_feasible",
        "exit_at_max_days": None,
        # 为不能接收 polars 表达式的 SQL 调用保留相同的筛选条件。
        "label": "fwd_ret_15m",
    },
}


def rung_for(cs: str) -> dict | None:
    # 中文说明
    # 返回本案例固定使用的梯级；未固定时返回 None。
    """The rung this case study is pinned to, or None where it is not pinned."""
    return RUNG_PINS.get(cs)


def _best_for_rung(
    explorer: BacktestExplorer,
    stage: str,
    rung: dict | None,
    top_n: int = 2000,
    prediction_hashes: list[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 按阶段调用 ``explorer.best``，并确保取回足够多的记录，使固定的候选行能够保留下来。
    #
    # ``best()`` 在 Python 中从 ``spec_json`` 读取 ``universe_filter``，之后截取至 ``top_n`` 行，``_apply_rung_restriction`` 的执行还要更晚。在纳斯达克案例中，固定的成本可行策略排在全标的池样本内最高值之后。因此较小的 ``top_n`` 在应用筛选条件之前就会将其截掉，导致悄然选不到任何行；更糟的是，可能选中尚存行中最佳、却从来不是指定策略的那一行。
    #
    # 因而只要案例固定了梯级，就要求取回全部行；``best`` 现在用 ``top_n=0`` 表示这一点。在 ``sweep_config.top_n_cap`` 赋予 0 这个含义之前，这里使用了一百万这个字面上限，一旦分组超过一百万行便会直接被截断，也不会报错。
    #
    # 第 20 章用同样的扩大检索范围方法（`_best_pinned`）解决此事，但抽取逻辑至本模块时一度遗漏。因此这里凡涉及固定条件的选择，都必须经过本辅助函数，不能直接调用 ``explorer.best``。
    """``explorer.best`` for a stage, fetching enough rows that the pin survives.

    ``best()`` reads ``universe_filter`` out of ``spec_json`` in Python, and truncates to
    ``top_n`` after that; ``_apply_rung_restriction`` runs later still. For nasdaq the pinned
    cost-feasible carrier sits below the full-universe in-sample maxima, so a small ``top_n``
    truncates it before the predicate is ever applied and the pin silently selects nothing -
    or, worse, the best surviving row that was never the carrier.

    A pinned case study therefore asks for every row, which ``best`` now spells ``top_n=0``.
    It was a literal million until ``sweep_config.top_n_cap`` gave 0 that meaning, and a cohort
    past a million would have been truncated rather than refused.

    Ch20 solves this with the same widening (`_best_pinned`); the extraction into this module
    dropped it, which is why every pinned selection here has to go through this helper rather
    than call ``explorer.best`` directly.
    """
    return explorer.best(
        stage=stage,
        top_n=0 if rung is not None else top_n,
        prediction_hashes=prediction_hashes,
    )


def _apply_rung_restriction(df: pl.DataFrame, rung: dict | None) -> pl.DataFrame:
    # 中文说明
    # 若案例配置了固定梯级，将 ``df`` 筛选到该梯级。
    #
    # 如果 ``rung`` 为 None，就原样返回输入。函数依赖 ``BacktestExplorer.best()`` 始终输出 ``universe_filter`` 和 ``exit_at_max_days`` 两列。如果未来的数据模式退化导致缺列，polars 的 ``filter`` 会报告找不到列，而不会让第 1 名悄悄改回跨梯级的最高值。
    """Filter ``df`` to the case study's pinned rung, if one is configured.

    Returns the input untouched if ``rung`` is None. The helper relies on
    ``BacktestExplorer.best()`` always emitting both ``universe_filter`` and
    ``exit_at_max_days`` columns; if a future schema regression drops them, the
    polars ``filter`` raises column-not-found rather than silently letting the
    rank-1 selection drift back to the cross-rung max.
    """
    if rung is None or df.is_empty():
        return df
    return df.filter(rung["predicate"])


def _benchmark_returns_from_artifact(
    cs: str, label: str, period: str = "overall"
) -> tuple[str, pl.DataFrame, str] | None:
    # 中文说明
    # 为 ``(cs, label)`` 解析单独保存的等权基准产物。
    #
    # 该基准是每日盯市的等权参考收益率序列，由 ``scripts/compute_vectorized_ew_benchmark.py`` 持久化到 ``case_studies/{cs}/benchmark/{label}.parquet``。每个（案例，标签）只对应一种明确定义的计算方式。``period`` 选择时间窗口切片（``"overall"`` 或 ``"holdout"``）。如果是分类标签，两个时期都可回退到相匹配的 ``fwd_ret_*`` 产物。
    #
    # 返回 ``(synthetic_hash, returns_df, resolved_label)``；产物缺失时返回 ``None``。``synthetic_hash`` 是确定性的标识符，可以安全地用作 ``backtest_paired_metrics`` 的主键列（``benchmark_hash`` 上没有外键约束）。
    """Resolve the side-artifact equal-weight benchmark for ``(cs, label)``.

    The benchmark is the daily-MTM EW reference series persisted by
    ``scripts/compute_vectorized_ew_benchmark.py`` at
    ``case_studies/{cs}/benchmark/{label}.parquet``. Single, well-defined
    methodology per (cs, label). ``period`` selects the window slice
    (``"overall"`` or ``"holdout"``). Classification-label fallback to the
    matching ``fwd_ret_*`` artifact applies in both periods.

    Returns ``(synthetic_hash, returns_df, resolved_label)`` or ``None`` when
    the artifact is missing. ``synthetic_hash`` is a deterministic identifier
    safe as the PK column in ``backtest_paired_metrics`` (no FK on
    ``benchmark_hash``).
    """
    df = load_benchmark_returns(cs, label, period=period)
    bench_label = label
    if df.is_empty() or "ew_return" not in df.columns:
        fallback = None
        for prefix in ("fwd_class_", "fwd_dir_", "fwd_tb_", "fwd_carry_"):
            if label.startswith(prefix):
                fallback = "fwd_ret_" + label[len(prefix) :]
                break
        if fallback is None:
            return None
        df = load_benchmark_returns(cs, fallback, period=period)
        if df.is_empty() or "ew_return" not in df.columns:
            return None
        bench_label = fallback
    suffix = "" if period == "overall" else f":{period}"
    bench_hash = f"side_ew:{cs}:{bench_label}{suffix}"
    return (
        bench_hash,
        df.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col("ew_return").cast(pl.Float64).alias("ret"),
        ),
        bench_label,
    )


def _aligned_returns(cs: str, h: str) -> pl.DataFrame | None:
    # 中文说明
    # 加载并规范化某次回测的每日收益率，列为 ``[timestamp, ret]``。
    """Load and normalize a backtest's daily returns; columns ``[timestamp, ret]``."""
    parquet = get_case_study_dir(cs) / "run_log" / "backtest" / h / "daily_returns.parquet"
    if not parquet.exists():
        return None
    df = pl.read_parquet(parquet)
    ret_col = next(
        (c for c in ("daily_return", "ret", "return", "value") if c in df.columns),
        df.columns[-1],
    )
    ts_col = next(
        (c for c in ("timestamp", "date", "datetime") if c in df.columns),
        df.columns[0],
    )
    return df.select(
        pl.col(ts_col).cast(pl.Date).alias("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    )


def _full_strategy_spec_from_backtest(db: sqlite3.Connection, bt_hash: str) -> dict | None:
    # 中文说明
    # 从 ``bt_hash`` 的 spec_json 提取完整策略规格字典（信号、配置与风险）。未找到对应记录，或信号没有 ``method`` 字段时返回 None。
    #
    # 一次回测所对应的策略由（信号，配置，风险）三元组确定。用完整规格固定验证期到留出期的配对，才能比较同一策略；若只固定信号，MAX(sharpe) 可能会挑出与验证期第 1 名在配置或风险叠加上不同的留出期记录。
    """Pull the full strategy spec dict (signal + allocation + risk) from
    ``bt_hash``'s spec_json. Returns None if the row is missing or signal has
    no ``method`` field.

    The carrier of a backtest is the tuple (signal, allocation, risk). Pinning
    the val→holdout pair on this full spec keeps the comparison apples-to-
    apples; pinning on signal alone allows MAX(sharpe) to surface a holdout
    row with a different allocation or risk overlay than the validation rank-1.
    """
    row = db.execute(
        "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
        (bt_hash,),
    ).fetchone()
    if not row:
        return None
    strat = json.loads(row[0]).get("strategy", {})
    sig = strat.get("signal", {})
    if not sig.get("method"):
        return None
    alloc = strat.get("allocation") or {}
    risk = strat.get("risk") or {}
    return {
        "signal": {
            "method": sig.get("method"),
            "top_k": sig.get("top_k"),
            "percentile": sig.get("percentile"),
        },
        "allocation": {
            "method": alloc.get("method"),
            "top_k": alloc.get("top_k"),
            "long_short": alloc.get("long_short"),
        },
        "risk": {
            "name": risk.get("name"),
        },
    }


def _full_strategy_clauses(spec: dict | None) -> tuple[list[str], list[object]]:
    # 中文说明
    # 构造 SQL WHERE 条件和参数，将回测行限定为完整策略规格（信号、配置、风险）。若规格为 None，则返回空列表。
    #
    # 固定完整规格，可以防止候选留出期回测上的 ``MAX(sharpe)`` 选中与验证期所选策略不同的配置器或风险叠加方案，从而使验证期与留出期的比较在整条流水线的配置上保持一致，而不仅是信号一致。
    """Build SQL WHERE clauses + params pinning a backtest row to the full
    strategy spec (signal + allocation + risk). Empty list when spec is None.

    Pinning on the full spec ensures ``MAX(sharpe)`` over candidate holdout
    backtests cannot surface a different allocator or risk overlay than the
    validation carrier — the val→holdout pair stays apples-to-apples on the
    full pipeline configuration, not just the signal.
    """
    if not spec:
        return [], []
    clauses: list[str] = []
    params: list[object] = []

    sig = spec.get("signal") or {}
    method = sig.get("method")
    if method is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') = ?")
        params.append(method)
    top_k = sig.get("top_k")
    if top_k is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.top_k') IS NULL")
    else:
        clauses.append("CAST(json_extract(b.spec_json, '$.strategy.signal.top_k') AS INTEGER) = ?")
        params.append(int(top_k))
    pct = sig.get("percentile")
    if pct is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.percentile') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.signal.percentile') AS REAL) = ?"
        )
        params.append(float(pct))

    alloc = spec.get("allocation") or {}
    am = alloc.get("method")
    if am is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') = ?")
        params.append(am)
    ak = alloc.get("top_k")
    if ak is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.top_k') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.top_k') AS INTEGER) = ?"
        )
        params.append(int(ak))
    als = alloc.get("long_short")
    if als is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.long_short') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.long_short') AS INTEGER) = ?"
        )
        params.append(int(bool(als)))

    risk = spec.get("risk") or {}
    risk_name = risk.get("name")
    if risk_name is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') = ?")
        params.append(risk_name)

    return clauses, params


@cache
def _retired_prediction_hashes(cs: str) -> frozenset[str]:
    # 中文说明
    # 列出被后续一代淘汰的所有预测标识，覆盖两个数据分区。
    #
    # 淘汰记录在*验证*候选集上逐成员登记，而预测标识本身包括分区，因此已淘汰验证预测的哈希值绝不会等于对应留出预测的哈希值，也就无法直接用它排除后者。跨两个分区识别同一模型状态，需要同时使用训练运行和评分时的检查点；这里按这个复合键扩展已登记的集合。
    #
    # 淘汰按成员处理：若某候选集更换了一次训练的一个检查点、保留了另一个，则只有前一个检查点被淘汰，未移动的同级检查点仍然有效。
    #
    # 这里用 ``superseded_members_at``，是因为 ``superseded_members`` 接收 ``Study``，且每个 ``Study.open`` 分支都以 ``activate()`` 结束。后者会清除 ``ML4T_OUTPUT_DIR``，使预览或隔离工作区重新指向已发布的注册表，给出另一个注册表的答案，而不是当前查询实际读取的答案。
    """Every prediction identity a later generation retired, on either split.

    Retirement is recorded member-wise on the *validation* population, and a prediction
    identity includes its split, so a retired validation hash never equals its holdout
    sibling and cannot filter it directly. What identifies the same model state across the
    two is the training run together with the checkpoint it was scored at, so this expands
    the recorded set along that key.

    Member-wise, not run-wise: a population that moved one checkpoint of a run and kept
    another has retired one checkpoint, and the sibling that did not move is still current.

    ``superseded_members_at`` rather than ``superseded_members``, because the latter takes a
    ``Study`` and every ``Study.open`` branch ends in ``activate()``, which clears
    ``ML4T_OUTPUT_DIR`` and would re-point a preview or isolated workspace at the released
    registry - answering for a different registry than these queries read.
    """
    from case_studies.research.population import superseded_members_at

    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return frozenset()
    recorded = superseded_members_at(case_dir, member_kind="prediction")
    if not recorded:
        return frozenset()

    db = sqlite3.connect(str(db_path))
    try:
        rows = db.execute(
            "SELECT prediction_hash, training_hash, checkpoint_kind, checkpoint_value "
            "FROM prediction_sets"
        ).fetchall()
    finally:
        db.close()
    retired_states = {
        (training_hash, checkpoint_kind, checkpoint_value)
        for prediction_hash, training_hash, checkpoint_kind, checkpoint_value in rows
        if prediction_hash in recorded
    }
    return frozenset(
        prediction_hash
        for prediction_hash, training_hash, checkpoint_kind, checkpoint_value in rows
        if (training_hash, checkpoint_kind, checkpoint_value) in retired_states
    )


def _val_rank1_carrier(
    cs: str,
    explorer: BacktestExplorer,
    *,
    label_restriction: frozenset[str] | None,
    rung: dict | None,
    prediction_hashes: list[str] | None = None,
    retired_hashes: frozenset[str] | None = None,
) -> dict | None:
    # 中文说明
    # 返回 ``cs`` 在验证期排名第 1 的*完整策略*规格。候选取自信号（signal）、配置（allocation）和风险叠加（risk_overlay）阶段的验证回测，按验证期夏普比率降序遍历，直到找到一个在留出期也有完全相同完整规格回测的候选。
    #
    # 若在本案例的标签和梯级限制下，验证期前约 200 名中都没有匹配的留出期回测，则返回 None。
    """Return the val rank-1 *full strategy* spec for ``cs`` — the
    highest-Sharpe validation backtest across (signal, allocation,
    risk_overlay) stages — walking candidates by val Sharpe descending until
    one with a matching holdout backtest at the SAME full spec is found.

    Returns None when no val candidate up to rank ~200 has a matching holdout
    under the case study's label / rung restrictions.
    """
    cand = pl.concat(
        [
            _best_for_rung(explorer, s, rung, prediction_hashes=prediction_hashes)
            for s in ("signal", "allocation", "risk_overlay")
        ],
        how="diagonal_relaxed",
    )
    if cand.is_empty() or "backtest_hash" not in cand.columns:
        return None
    cand = _eligible_candidates(cs, cand, label_restriction=label_restriction, rung=rung)
    if cand.is_empty():
        return None
    # 这里不能按 prediction_hash 去重：必须遍历每一个已登记的（signal，allocation，risk_overlay）组合，以便预测相同、夏普比率较低的变体也能作为同口径比较的策略。
    cand = cand.sort("sharpe", descending=True)

    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    db = sqlite3.connect(str(db_path))
    try:
        for i in range(min(cand.height, 200)):
            bt_hash = cand["backtest_hash"][i]
            spec = _full_strategy_spec_from_backtest(db, bt_hash)
            if spec is None:
                continue
            spec_clauses, spec_params = _full_strategy_clauses(spec)
            ho_clauses = ["p.split = 'holdout'"] + spec_clauses
            ho_params: list[object] = list(spec_params)
            # 这里同样应用 `_holdout_lineage_for` 的排除规则。否则已淘汰的留出期回测会让某个候选看似合格，遍历就会过早停止；下一次调用又会将那一行过滤掉而得不到任何结果，无法继续找出后面确有留出回测的有效候选。
            if retired_hashes:
                ho_clauses.append("p.prediction_hash NOT IN (SELECT value FROM json_each(?))")
                ho_params.append(json.dumps(sorted(retired_hashes)))
            if label_restriction:
                placeholders = ",".join("?" for _ in label_restriction)
                ho_clauses.append(f"t.label IN ({placeholders})")
                ho_params.extend(sorted(label_restriction))
            if rung is not None:
                ho_clauses.append(
                    "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
                )
                ho_params.append(rung["universe_filter"])
                if rung["exit_at_max_days"] is None:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
                    )
                else:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?"
                    )
                    ho_params.append(rung["exit_at_max_days"])
            # 探测要回答的是*当前*候选有无留出回测，因此不仅要匹配策略规格，也要匹配其自身的配置与检查点，并应用与 `_holdout_lineage_for` 相同的资格检查。
            #
            # 只检查规格时，只要同级检查点存在同规格的留出回测，遍历就会停止。调用方随后固定当前候选，解析器却找不到它自己的留出结果，案例便会报告没有留出结果，即使后面的候选其实有。`training_run_fitted_for_the_holdout` 是另一半条件：在验证折上拟合的模型也可以发布覆盖留出窗口的预测，所以只有分区标记和非空夏普比率仍不足以说明该行是合格的留出结果。这项判断无法用 SQL 表达。
            carrier_row = db.execute(
                """
                SELECT t.family, t.config_name, t.label,
                       p.checkpoint_value, p.checkpoint_kind
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (cand["prediction_hash"][i],),
            ).fetchone()
            if carrier_row is None:
                continue
            probe_rows = db.execute(
                f"""
                SELECT t.spec_json FROM prediction_sets p
                JOIN training_runs t ON p.training_hash = t.training_hash
                JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                     AND b.stage IN ('signal','allocation','risk_overlay','holdout')
                JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                WHERE {" AND ".join(ho_clauses)}
                  AND t.family = ?
                  AND t.config_name = ?
                  AND t.label = ?
                  AND p.checkpoint_value IS ?
                  AND p.checkpoint_kind IS ?
                  AND bm.sharpe IS NOT NULL
                """,
                ho_params + list(carrier_row),
            ).fetchall()
            if any(training_run_fitted_for_the_holdout(probe[0]) for probe in probe_rows):
                return {"spec": spec, "prediction_hash": cand["prediction_hash"][i]}
    finally:
        db.close()
    return None


def _holdout_lineage_for(
    cs: str,
    leader_label: str,
    strategy_spec: dict | None = None,
    *,
    label_restriction: frozenset[str] | None,
    rung: dict | None,
    prefer_prediction_hash: str | None = None,
    retired_hashes: frozenset[str] | None = None,
) -> dict | None:
    # 中文说明
    # 为本案例注册表中夏普比率最高的留出回测返回 ``{backtest_hash, prediction_hash, family, config_name, label}``，遵守本案例的聚类限制，但**不以领先候选的标签作为限制**。
    #
    # SQL 有意没有使用 ``leader_label``，保留它是为了让调用方式与 ``_val_backtest_for_lineage`` 对称。这里返回留出回测*自身*的标签，以便调用方与相应基准配对。如果 ``generate_holdout`` 在检测到退化时回退到另一标签的候选，所返回的标签就可能与验证期第 1 名不同。
    #
    # 提供 ``strategy_spec`` 时，留出期只能选择与验证期第 1 名在（信号，配置，风险）完整三元组上完全一致的回测，保证两个时期比较的是同一策略。
    """Return ``{backtest_hash, prediction_hash, family, config_name, label}``
    for the highest-Sharpe holdout backtest registered in this case study,
    honoring per-CS cluster restrictions but **not** the leader's label.

    ``leader_label`` is intentionally unused in the SQL — kept for call-site
    symmetry with ``_val_backtest_for_lineage``. The holdout's *own* label is
    returned so callers can pair it against matching benchmarks (the label may
    differ from the validation rank-1 when ``generate_holdout``'s degeneracy
    fallback accepts a candidate on a different label).

    When ``strategy_spec`` is provided, the holdout pick is restricted to
    backtests with the same full (signal, allocation, risk) tuple as val's
    rank-1 carrier, so the val→holdout comparison stays apples-to-apples.
    """
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    clauses = ["p.split = 'holdout'"]
    params: list[object] = []
    if label_restriction:
        placeholders = ",".join("?" for _ in label_restriction)
        clauses.append(f"t.label IN ({placeholders})")
        params.extend(label_restriction)
    if rung is not None:
        clauses.append(
            "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
        )
        params.append(rung["universe_filter"])
        if rung["exit_at_max_days"] is None:
            clauses.append(
                "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
            )
        else:
            clauses.append("json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?")
            params.append(rung["exit_at_max_days"])
    if retired_hashes:
        # ``_retired_prediction_hashes`` 将已登记的验证期淘汰信息延伸到共享同一训练运行和检查点的留出行，因而能按各行实际携带的标识进行筛选。
        #
        # 这种关联只能覆盖使用同一已训练模型评分的留出结果。通过标准*重新训练*流程生成的留出结果会登记自己的训练哈希，与已淘汰的验证标识没有共同键。实测这里的所有注册表，都没有任何留出训练规格引用验证标识，因而无键可联结。
        #
        # 上游的选择规则会阻止已淘汰的候选策略进入留出流程。`strategy_analysis.resolve_canonical_rank1_lineage` 只对当前仍在发布的成员排名，因此此后重新训练的模型必然源自仍然有效的候选策略。在这项规则生效之前写入的留出记录是早先选择留下的旧结果，流程会重新生成这些记录。
        clauses.append("p.prediction_hash NOT IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(sorted(retired_hashes)))
    spec_clauses, spec_params = _full_strategy_clauses(strategy_spec)
    clauses.extend(spec_clauses)
    params.extend(spec_params)
    where_sql = " AND ".join(clauses)

    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        # 优先选择同一谱系：给定验证期第 1 名自身的预测集，同时匹配其已训练模型和检查点的留出结果优先。两者都从当前同一行读取，不让调用方分别传入。否则只传训练哈希、忘传检查点的调用在形式上看似正确，却会重新引入原有缺陷。
        #
        # 必须固定检查点，因为已训练模型会为每个声明的检查点登记一个预测集，且共享策略规格；仅用训练哈希时，每个检查点都会留下一个无法区分的候选。本分支写入用于保存 ``val_rank1_self`` 配对的哈希，``select_holdout_self_backtest`` 再按该哈希读回，因此两处规则必须一致。按 ``backtest_hash`` 排序可避免依据留出期的夏普表现作选择。
        if prefer_prediction_hash is not None:
            carrier = db.execute(
                """
                SELECT t.family, t.config_name, t.label,
                       p.checkpoint_value, p.checkpoint_kind, t.spec_json
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (prefer_prediction_hash,),
            ).fetchone()
            if carrier is not None:
                carrier_spec_json = carrier["spec_json"]
                carrier_key = list(carrier)[:5]
                # 匹配使用声明的配置。正确生成的留出预测会获得新的训练标识，因为相同配置已在留出折流程中重新拟合。仅匹配验证期训练哈希时，找到的只能是验证期拟合模型直接评分的留出记录。``select_holdout_self_backtest`` 会读回本分支保存 ``val_rank1_self`` 配对所用的哈希，因此二者采用相同的规则。
                rows_ = db.execute(
                    f"""
                    SELECT t.family, t.config_name, t.label,
                           p.prediction_hash, b.backtest_hash, t.spec_json
                    FROM prediction_sets p
                    JOIN training_runs t ON p.training_hash = t.training_hash
                    JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                         AND b.stage IN
                                             ('signal','allocation','risk_overlay','holdout')
                    JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                    WHERE {where_sql}
                      AND t.family = ?
                      AND t.config_name = ?
                      AND t.label = ?
                      AND p.checkpoint_value IS ?
                      AND p.checkpoint_kind IS ?
                    ORDER BY b.backtest_hash
                    """,
                    params + carrier_key,
                ).fetchall()
                # 指定承载验证结果的预测集，就固定了配置和检查点，通常只剩一个候选，但候选未必唯一。一个预测集可以对应多项回测，例如按另一套策略规格回放，或用同一组留出预测测试实验性的资金分配器。这些回测都能通过筛选。如果按 `backtest_hash` 排序取第一条，选择依据便与该预测集所确定的条件无关。下方未指定预测集的分支遇到这种歧义会拒绝选择，此处即使指定了预测集，也同样拒绝选择。
                # 候选必须同时满足两个条件：专门为留出期拟合，且是按当前规格重新拟合的结果。查询用于筛选的四列只是配置的名称，而名称会跨代复用。案例的特征发生变化后再重新拟合，新旧运行仍带有相同的 family、config_name、label 和 checkpoint。当前注册表中，fx_pairs 有 144 个配置组横跨多代特征产物，etfs 有 10 个。因此，若省略第二个条件，基于案例已不再发布的特征拟合的留出结果可能成为唯一的粗匹配，进而被误报为指定预测集对应的留出结果。
                eligible = [
                    candidate
                    for candidate in rows_
                    if training_run_fitted_for_the_holdout(candidate["spec_json"])
                    and is_refit_of(candidate["spec_json"], carrier_spec_json)
                ]
                if len({candidate["backtest_hash"] for candidate in eligible}) > 1:
                    raise ValueError(
                        f"{len(eligible)} holdout backtests match the pinned carrier "
                        f"{prefer_prediction_hash} for {cs} - same configuration, same "
                        "checkpoint, same strategy. Choosing between them would rank the "
                        "holdout on its own result. Retire the replays that are not this "
                        "study's holdout, so one candidate remains."
                    )
                if eligible:
                    resolved = dict(eligible[0])
                    resolved.pop("spec_json")
                    return resolved
            # 如果指定的预测集没有合格的留出回测，这本身就是答案。过去，程序还会继续执行下方未固定预测集的查询，使这一固定条件成了单纯的偏好。如果选中的检查点没有留出回测，而同级检查点有，回退查询就会返回后者的回测，最终呈现给读者的表格便会报告一个验证阶段从未选中的检查点。即使放宽解释，这也不能算作指定预测集对应的留出结果。
            #
            # `carrier is None` 也走到这里，理由相同：调用方指定了注册表中并不存在的预测集，返回另一个留出结果只会误导。
            return None

        # 调用方未指定承载验证结果的预测集，因此进入未固定预测集的回退分支。这里有两项筛选，缺一不可。
        #
        # 只有确实为留出期重新拟合的运行才有资格。用验证折拟合的模型也能发布覆盖留出窗口的预测，但无论夏普比率多高，这都不能算作这里的留出期结果。
        #
        # 筛选后必须只剩一个候选。若有多个候选走到这里，注册表中的记录已不足以区分它们。再从中挑选就等于按留出期夏普比率作选择，用评估结果决定评估对象，而这正是本模块绝不能做的事。遇到歧义就拒绝选择，这本身就是答案。调用方须指明承载验证阶段所选结果的预测集，函数不能自行猜测。
        rows = db.execute(
            f"""
            SELECT DISTINCT t.family, t.config_name, t.label,
                   p.prediction_hash, b.backtest_hash, p.training_hash, t.spec_json
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                 AND b.stage IN ('signal','allocation','risk_overlay','holdout')
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            WHERE {where_sql}
            ORDER BY b.backtest_hash
            """,
            params,
        ).fetchall()
    finally:
        db.close()
    rows = [row for row in rows if training_run_fitted_for_the_holdout(row["spec_json"])]
    if not rows:
        return None
    # 歧义有三个来源：存在多个已训练模型；同一模型有多个检查点，每个检查点有自己的预测集，却共享策略规格；同一预测集下有多个回测。过去只有第一种会被拒绝，后两种则在 `ORDER BY b.backtest_hash` 下退回 `rows[0]`。对于配置而言，这种选择毫无依据，实质上与按留出期夏普比率排序一样，还是根据留出期自身的结果作了选择。
    if len({row["backtest_hash"] for row in rows}) > 1:
        lineages = {row["training_hash"] for row in rows}
        raise ValueError(
            f"{len(rows)} holdout backtests across {len(lineages)} trained model(s) were "
            f"refitted for the holdout and match the carrier spec for {cs}. Choosing between "
            "them would rank the holdout on its own result. Pass the validation rank-1's "
            "prediction hash as `prefer_prediction_hash`, which pins the configuration and the "
            "checkpoint, so the holdout is resolved from the carrier that was selected rather "
            "than from the holdout scores."
        )
    row = rows[0]
    return {
        k: row[k] for k in ("family", "config_name", "label", "prediction_hash", "backtest_hash")
    }


def _val_backtest_for_lineage(
    cs: str,
    family: str,
    config_name: str,
    label: str,
    *,
    prediction_hashes: list[str] | None = None,
) -> str | None:
    # 中文说明
    # 对给定的（family，config_name，label）谱系，返回验证期信号阶段夏普比率最高的 backtest_hash。若不存在，返回 None。
    #
    # 构造 ``val_rank1_self`` 配对时使用，使留出期重训即使取自回退候选，比较也始终在*同一谱系内*进行。
    """Return the highest-Sharpe validation signal-stage backtest_hash for the
    given (family, config_name, label) lineage, or None if absent.

    Used by ``val_rank1_self`` pair construction so the comparison stays
    *within* a lineage when the holdout retrain came from a fallback candidate.
    """
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT b.backtest_hash
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                 AND b.stage = 'signal'
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            WHERE p.split = 'validation'
              AND t.family = ?
              AND t.config_name = ?
              AND t.label = ?
              {scope}
            ORDER BY bm.sharpe DESC NULLS LAST
            LIMIT 1
            """.format(
                scope=(
                    " AND p.prediction_hash IN (SELECT value FROM json_each(?))"
                    if prediction_hashes is not None
                    else ""
                )
            ),
            (family, config_name, label)
            + ((json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()),
        ).fetchone()
    finally:
        db.close()
    return row[0] if row else None


def _populate_pair(
    cs,
    challenger_hash,
    benchmark_hash,
    benchmark_kind,
    challenger_returns,
    benchmark_returns,
    ppy,
    label,
    *,
    disjoint_windows: bool = False,
    challenger_overlays_baseline: bool = False,
    benchmark_label: str | None = None,
    write_case_dir: Path | None = None,
):
    # 中文说明
    # 计算并登记一条配对指标记录，采用幂等的 UPSERT。
    #
    # 在 ``disjoint_windows=True`` 模式下（验证期到留出期的衰减），对两边各自的完整窗口分别进行自助抽样，再用这些抽样结果构造差值分布。两个窗口没有共同时间戳，就没有可供重采样的逐期差值序列。这意味着缺少配对关系，并不证明两个估计量独立；有关所得区间的覆盖对象和局限，见 :func:`case_studies.utils.uncertainty.compute_independent_diff_uncertainty`。其他情况下先按时间戳内连接两条收益序列，然后对对齐后的差值序列使用配对平稳自助法。
    #
    # ``challenger_overlays_baseline`` 定义挑战策略起始一段持平收益的含义。这里两种配对情形的答案不同。和等权基准相比时，挑战策略独立运行，其收益序列从第一根行情柱开始记录，早于首个信号；在默认规则中，开头几行作为预热期剔除。比较阶段变化时，挑战策略建立在基线之上，两者自同一交易时段起即可交易。这时挑战策略的持平期反映了它主动选择的头寸，应纳入比较。详见 :func:`case_studies.utils.uncertainty.joint_returns`。
    """Compute and register one paired-metric row. Idempotent UPSERT.

    With ``disjoint_windows=True`` (val→holdout decay), each side is bootstrapped
    over its full window and the difference distribution is built from those draws,
    because two windows that share no timestamps leave no difference series to
    resample. That is the absence of a pairing, not independence: see
    :func:`case_studies.utils.uncertainty.compute_independent_diff_uncertainty` for
    what the resulting interval does and does not cover. Otherwise, the streams are
    inner-joined on timestamp and a paired stationary bootstrap runs on the aligned
    diff series.

    ``challenger_overlays_baseline`` says what a leading flat run on the challenger
    means, and the two pair shapes here answer differently. Against the equal-weight
    benchmark the challenger is an independent strategy whose returns begin at the
    first bar rather than at its first signal, so those rows are warmup and the
    default drops them. Across a stage transition the challenger is built on top of
    the baseline and both are live from the same session, so a flat challenger there
    is a position it chose to hold and the comparison keeps it. See
    :func:`case_studies.utils.uncertainty.joint_returns`.
    """
    min_n = _min_paired_n(ppy)
    if disjoint_windows:
        c_arr = challenger_returns.sort("timestamp")["ret"].to_numpy()
        b_arr = benchmark_returns.sort("timestamp")["ret"].to_numpy()
        finite_c = np.isfinite(c_arr)
        finite_b = np.isfinite(b_arr)
        c_arr, b_arr = c_arr[finite_c], b_arr[finite_b]
        if c_arr.size < min_n or b_arr.size < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_disjoint:n_c={c_arr.size},n_b={b_arr.size}",
            }
        n_overlap = min(c_arr.size, b_arr.size)
        paired = compute_independent_diff_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
        )
    else:
        aligned = challenger_returns.join(
            benchmark_returns, on="timestamp", how="inner", suffix="_b"
        )
        if aligned.height < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_overlap:n={aligned.height}",
            }
        c_arr = aligned["ret"].to_numpy()
        b_arr = aligned["ret_b"].to_numpy()
        # 这里仅测量样本规模，真正的裁剪只在 `compute_paired_uncertainty` 中执行一次，该函数会裁剪收到的数据。现有两种规则恰好都能重复应用，即使传入已裁剪的配对现在也能正常工作。但一旦某项规则不再幂等，这样做就会悄然出错，登记为 `n_overlap` 的数值就不再对应自助抽样真正使用的样本。
        n_overlap = joint_returns(
            c_arr, b_arr, challenger_overlays_baseline=challenger_overlays_baseline
        )[0].size
        if n_overlap < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_after_coerce:n={n_overlap}",
            }
        paired = compute_paired_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
            challenger_overlays_baseline=challenger_overlays_baseline,
        )

    if not paired:
        return {
            "cs": cs,
            "kind": benchmark_kind,
            "label": label,
            "benchmark_label": benchmark_label if benchmark_label is not None else label,
            "skip": "uncertainty_empty",
        }
    register_paired_metrics(
        cs,
        challenger_hash,
        benchmark_hash,
        paired,
        benchmark_kind=benchmark_kind,
        periods_per_year=ppy,
        case_dir=write_case_dir,
    )
    # 对不相交窗口，paired 包含 n_c/n_b，即两边分别规范化后的样本量；取二者较小值，使 n_overlap 反映自助抽样实际使用的规模。对可配对窗口，没有 n_c/n_b，n_overlap 已是 `joint_returns` 之后的长度。
    n_actual = n_overlap
    n_c = paired.get("n_c")
    n_b = paired.get("n_b")
    if n_c is not None and n_b is not None:
        n_actual = int(min(float(n_c), float(n_b)))
    return {
        "cs": cs,
        "kind": benchmark_kind,
        "label": label,
        "benchmark_label": benchmark_label if benchmark_label is not None else label,
        "n_overlap": n_actual,
        "sharpe_diff": paired.get("sharpe_diff"),
        "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
        "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
        "info_ratio": paired.get("info_ratio"),
        "p_value": paired.get("p_value"),
    }


def _drop_retired_generations(cs: str, cand):
    # 中文说明
    # 仅保留其发布方目前仍在发布的候选。
    #
    # 本模块的每处排名都对注册表中的候选按 `sharpe` 排序。被替代的一代仍有完整记录，在其数据模式版本下仍为 `current`，因此照样参与排名。传入已解析的 `carrier` 只能修正会查询它的配对。第 1 类配对自行排名，已淘汰的记录便曾在这里胜出，使验证期配对登记在案例已不再发布的回测名下。在 fx_pairs 上实测，当前选中的候选因此连一条作为挑战方的记录也没有。策略分析笔记本因缺少证据而拒绝继续，那些证据其实已写在被淘汰的哈希名下。
    #
    # 候选的回测端和预测端都要筛选，因为已淘汰的代次可以从任一端进入排名。预测端的问题尤其难以察觉。如果重新拟合没有改变任何数值，新标识下发布的预测就与旧预测完全相同，二者的夏普比率直到最后一位都相同，排序可能返回其中任意一个。预测端通过 ``_retired_prediction_hashes`` 筛选，范围超出直接登记的淘汰集合，因此验证版本被淘汰时，从该版本重训得到的留出预测也会一并排除。
    """Candidates whose own publisher still publishes them.

    Every ranking in this module sorts on `sharpe` over whatever the registry holds, and a
    superseded generation is still complete, still `current` under its schema version, and
    still ranks. Passing a resolved `carrier` fixes only the pairs that consult it; Pair #1
    ranks for itself, so the retired row won there and the validation-side pair was written
    against a backtest the case study no longer publishes - measured on fx_pairs, where the
    live carrier then had no challenger row at all and the strategy-analysis notebook refused
    for want of evidence that had been written under the retired hash.

    Both sides are filtered, because a retired generation reaches a ranking through either.
    The prediction side is the one that hides: a refit that changes no numbers publishes
    identical predictions under a new identity, so old and new carry the same Sharpe to the
    last digit and the sort returns whichever it likes. It goes through
    ``_retired_prediction_hashes`` rather than the recorded set, so a holdout prediction is
    dropped along with the validation generation it was retrained from.
    """
    from case_studies.research.population import superseded_members_at

    if cand is None or cand.is_empty():
        return cand
    if "backtest_hash" in cand.columns:
        retired = superseded_members_at(get_case_study_dir(cs), member_kind="backtest")
        if retired:
            cand = cand.filter(~pl.col("backtest_hash").is_in(list(retired)))
    if "prediction_hash" in cand.columns:
        retired_predictions = _retired_prediction_hashes(cs)
        if retired_predictions:
            cand = cand.filter(~pl.col("prediction_hash").is_in(list(retired_predictions)))
    return cand


def _drop_degenerate_predictions(cs: str, cand):
    # 中文说明
    # 预测集选择流程会拒绝考虑的候选。
    #
    # 如果 LASSO 或 ElasticNet 在某个折将所有系数都收缩为零，那么它在该折的预测就是常数，无法为任何标的排序。将该折纳入合并 IC，得到的是有偏值，不能算作模型表现。``degenerate_prediction_sql`` 定义了这条规则的两种情形：所有预测并列时 IC 为 NULL；若只在显示精度上为常数，IC 可能是极小的非正规数。``selectable_validation_candidates`` 执行这条规则，因此正式发布的策略不会来自这些候选。
    #
    # 配对指标是另一条发布路径，以前没有相同的筛选。参数扫描会回测完整的已声明候选集，而不是只回测入围者，因此注册表确实含有退化预测集的回测。2026-09-14 对 us_equities_panel 实测，15 个预测集退化，其中两个支撑了四个信号阶段回测；这两个的夏普比率均为 0.6062，领先者为 0.8977，它们仍排阶段第三、第四。光靠排名没有发现问题，也没有理由预期继续扫描就一定能发现。
    #
    # 凡应用 ``_drop_retired_generations`` 的地方都应用这一条件。理由相同：本模块的每次排名都会基于注册表所含记录按 ``sharpe`` 排序。
    """Candidates whose prediction set selection refuses to consider.

    A LASSO or ElasticNet fit that shrinks every coefficient to zero on a fold predicts a
    constant there, so that fold ranks nothing and the pooled IC computed over it is biased
    rather than a model result. ``degenerate_prediction_sql`` states the rule - both limbs of
    it, the NULL IC of an all-tied fold and the denormal one of a fold constant only to display
    precision - and
    ``selectable_validation_candidates`` applies it, which is why the published carrier cannot
    be one of these.

    A pair is the other publication path and had no such filter. The sweep backtests the whole
    declared population rather than a shortlist, so the registry does hold backtests on
    degenerate sets: measured on us_equities_panel 2026-09-14, 15 of its prediction sets are
    degenerate, four signal-stage backtests stand on two of them, and both sat at Sharpe 0.6062
    against a 0.8977 leader - third and fourth in the stage, so ranking alone did not catch it
    and gives no reason to expect it to as the sweep continues.

    Applied wherever ``_drop_retired_generations`` is, for the same reason: every ranking in
    this module sorts on ``sharpe`` over whatever the registry holds.
    """
    if cand is None or cand.is_empty() or "prediction_hash" not in cand.columns:
        return cand
    degenerate = degenerate_prediction_hashes(get_case_study_dir(cs))
    if not degenerate:
        return cand
    return cand.filter(~pl.col("prediction_hash").is_in(list(degenerate)))


def _eligible_candidates(
    cs: str, cand, *, label_restriction: frozenset[str] | None, rung: dict | None
):
    # 中文说明
    # 集中执行本模块各项排名对候选池必须实施的全部筛选。
    #
    # 这里有三处排名：遍历寻找可配对的策略、第 1 类配对、以及未指定策略时选取领先者。过去同一段筛选逻辑写了三份，结果正式选择流程已有退化筛选，这三处却全都遗漏。向其中一个副本添加条件不会自动更新其余副本，单看任何一处也没有明显错误。
    #
    # 是否已淘汰、是否退化，决定一行记录本身可否发布；排除基准是为了界定谁可以当作挑战策略；标签和梯级限制则界定案例的研究范围。这里没有加入固定策略配置的条件，因为第 1 类配对有意不使用它。
    """Every filter a ranking in this module owes its candidate pool, in one place.

    The three rankings here - the carrier walk, pair #1, and the no-carrier leader - had this
    chain written out three times, which is how the degeneracy filter came to be missing from
    all of them while selection had it: a filter added to one copy is not added to the others,
    and nothing reads as wrong at any single site.

    Retirement and degeneracy are both facts about whether the row may be published at all.
    The benchmark exclusion is about what a challenger is. The label and rung restrictions are
    the case study's own scope. What is NOT here is the carrier pin, which pair #1 deliberately
    does not apply.
    """
    cand = _drop_retired_generations(cs, cand)
    cand = _drop_degenerate_predictions(cs, cand)
    if cand is None or cand.is_empty():
        return cand
    if "family" in cand.columns:
        cand = cand.filter(pl.col("family") != "benchmark")
    if label_restriction and "label" in cand.columns:
        cand = cand.filter(pl.col("label").is_in(list(label_restriction)))
    return _apply_rung_restriction(cand, rung)


def populate_paired_metrics(
    cs: str,
    explorer: BacktestExplorer | None = None,
    *,
    label_restriction: frozenset[str] | None = None,
    rung: dict | None = None,
    carrier: CarrierScope,
    periods_per_year: int | None = None,
    verbose: bool = True,
    replace_all: bool,
    write_case_dir: Path | None = None,
    prediction_hashes: PredictionScope,
) -> list[dict]:
    # 中文说明
    # 为 ``cs`` 计算并登记全部六类配对自助抽样结果。
    #
    # 本函数从 ``20_strategy_synthesis/01_aggregate_synthesis.py`` 中生成结果的两段循环抽出，并限定为每次处理一个案例。第 20 章原本从模块全局变量读取的逐案例选择配置，在这里通过参数传入：
    #
    # * ``label_restriction`` 对应 ``strategy_analysis.LABEL_RESTRICTIONS.get(cs)``，例如 sp500_options → ``frozenset({'ret_to_expiry'})``。大多数案例为 None。
    # * ``rung`` 对应 ``{"predicate", "universe_filter", "exit_at_max_days"}``；若固定条件还指定了 ``label``，也一并使用。它只适用于固定梯级的案例（sp500_options、nasdaq100_microstructure），其余为 None。直到 2026-09-14，本条目下还留有一行关于 ``us_firm_characteristics -> config_name == 'default_huber'`` 的无效说明。该固定条件会选中案例中最弱的高级配置（`20_strategy_synthesis/01_aggregate_synthesis.py:365`），已于 2026-08-25 删除。
    # * ``periods_per_year`` 是年化因子。默认读取本案例自己的 ``evaluation.periods_per_year`` 声明，因此即便省略该参数，也使用本案例的年化尺度。
    # * ``carrier`` 可以是 ``resolve_canonical_rank1_lineage`` 的结果，也可以是 ``NO_CARRIER``。指定谱系后，第 2–6 类配对直接使用该谱系的验证和留出回测，不在此处重新对注册表排名，第 1 类也固定在该谱系的验证回测。若已提供策略，下面的代码在无法使用它时会拒绝继续，不另行排名：否则将第 1 类配对登记在案例没有报告的回测下，会使该策略缺少验证期相对基准的证据。直到 2026-09-14，本条目仍写着第 1 类不受影响，但自从引入这项拒绝规则，那一说法便已过时。``NO_CARRIER`` 保留旧排名法，按原始夏普比率排序，不在共同时间样本上重排，也不采用解析器的限制条件，因此不等同于标准选择；调用方若能解析谱系，就应传入它。固定梯级的案例（sp500_options、nasdaq100_microstructure）按解析器不认识的维度加以限制，这正是仍保留旧排名法的原因。
    #
    # ``replace_all`` 将本次调用视为完整快照：删除本次没有写入的配对，在更换候选后重建便不会留下先前选择的行。单独登记时的 UPSERT 以 ``(challenger_hash, benchmark_hash)`` 为键，无法移除已不再生成的行，因此 False 是追加模式，旧结果会与修正后的结果并存。如果本次一条也没写，就不删除任何行；这是重建失败，不能把它当作空快照。
    #
    # ``periods_per_year`` 以前是 ``freq: str = "daily"``，通过名称到频数的映射求值。默认值对按 252 年化的六个案例碰巧正确，却会使其他案例无声出错。``us_firm_characteristics`` 是月频案例，其所有夏普差和区间都被乘上 sqrt(252) 而非 sqrt(12)，使笔记本在留出期总结中打印的数字放大了 4.58 倍。更严重的是，``_min_paired_n(252)`` 返回 21，使仅有十二个观测的留出配对被跳过，表中因此少了几行，却没有任何遗漏记录。
    #
    # 这里使用整数，因为原先的频率名称也只用于转换成数字，而调用方本来就有这个数。默认读取案例声明，可以避免下一个并非按 252 年化的案例仅因没有显式传参就沿用错误尺度。
    #
    # 返回逐配对的摘要字典列表，与第 20 章写表逻辑构建的 ``paired_rows`` 和 ``extra_paired_rows`` 对应。每个配对也会经 ``register_paired_metrics`` 写入 ``backtest_paired_metrics``。
    #
    # ``prediction_hashes`` 会将每个候选查询限定在指定候选集内，传入 ``ENTIRE_REGISTRY`` 才读取整个注册表。一个配对比较的是调用方报告的两个策略。如果任意一边都可从完整注册表选择，已淘汰的一代便可能成为挑战策略或基准，使差值相对于其发布方已经替换的策略来衡量。只发现这些行却不对候选范围加以限制，重建仍会原样写回它们。
    #
    # ``carrier``、``replace_all`` 和 ``prediction_hashes`` 都没有默认值。每个参数都决定所写指标的计算范围，以前却都默认读取最广范围，因此漏传一个参数也能通过类型检查、正常运行并生成看似合理的行。恰好在注册表包含调用方并未报告的内容时，这些行才会有错，而代码审查、CI 和输出外观都无法揭示问题。要求显式传参只需在每处调用多写一行，也使所有广范围读取都能用文本搜索定位。见 ``uncertainty.ENTIRE_REGISTRY``。
    #
    # ``write_case_dir`` 将注册表的*写入*重定向到另一个案例目录，读取仍使用当前目录树。验证工具靠它向临时注册表副本写入，以免改动原件。
    """Compute all six paired-bootstrap pair types for ``cs`` and register them.

    Extracted from the two producer loops in
    ``20_strategy_synthesis/01_aggregate_synthesis.py``, specialized to a single
    case study. The per-CS selection config that Ch20 reads from module globals
    is passed in:

    * ``label_restriction`` - ``strategy_analysis.LABEL_RESTRICTIONS.get(cs)`` (e.g.
      sp500_options → ``frozenset({'ret_to_expiry'})``); None for most CSs.
    * ``rung`` - ``{"predicate", "universe_filter", "exit_at_max_days"}``, plus
      ``label`` where the pin names one, for the rung-pinned CSs (sp500_options,
      nasdaq100_microstructure); None else. A line naming
      ``us_firm_characteristics -> config_name == 'default_huber'`` stood here
      until 2026-09-14, dangling under this bullet and describing a pin deleted on
      2026-08-25 for selecting that case study's weakest advanced configuration
      (`20_strategy_synthesis/01_aggregate_synthesis.py:365`).
    * ``periods_per_year`` — the annualization factor. Defaults to the case
      study's own ``evaluation.periods_per_year`` declaration rather than to a
      cadence, so a caller that omits it gets its own scale instead of someone
      else's.
    * ``carrier`` — a ``resolve_canonical_rank1_lineage`` result, or ``NO_CARRIER``.
      With a lineage, pairs #2-6 use its validation and holdout backtests instead of
      re-ranking the registry here, and pair #1 is pinned to its validation backtest
      too - the code below refuses rather than ranking when a carrier is supplied,
      because a pair #1 registered under a backtest the case study does not report
      leaves its carrier with no validation-to-benchmark evidence. This bullet said
      pair #1 was unaffected until 2026-09-14, which had not been true since that
      refusal landed. ``NO_CARRIER`` keeps the legacy ranking, which is not
      the canonical selection - it orders on raw Sharpe and applies neither the
      common-support re-ranking nor the restrictions the resolver holds - so a caller
      that can resolve the lineage should pass it. The rung-pinned case studies
      (sp500_options, nasdaq100_microstructure) restrict on a dimension the resolver
      does not know, which is why the legacy ranking still exists at all.

    ``replace_all`` makes the call a complete snapshot: pairs it did not write are
    deleted, so a rebuild under a different selection does not leave the previous
    selection's rows behind. Registration alone is an UPSERT keyed on
    ``(challenger_hash, benchmark_hash)``, which cannot remove a row it no longer
    produces, so False is additive: the previous selection's rows survive alongside
    the corrected ones. A call that writes nothing prunes nothing - that is a failed
    rebuild, not an empty snapshot.

    ``periods_per_year`` used to be ``freq: str = "daily"``, resolved through a
    name-to-count map. That default is silently right for the six case studies that
    annualize at 252 and silently wrong for the rest: ``us_firm_characteristics`` is
    monthly, so every Sharpe difference and interval it wrote was scaled by sqrt(252)
    rather than sqrt(12), a factor of 4.58 on numbers a notebook prints as its holdout
    closure. Worse, ``_min_paired_n(252)`` returns 21, so the twelve observation
    holdout pairs were skipped and the table was missing rows with nothing recording
    the omission.

    An integer rather than a cadence name because the name was only ever converted
    back to a number, and the caller holds the number. Reading the declaration by
    default is what stops the next non-252 case study inheriting the wrong scale by
    saying nothing.

    Returns the list of per-pair summary dicts (mirrors the ``paired_rows`` +
    ``extra_paired_rows`` the Ch20 producer builds); each pair is also written to
    ``backtest_paired_metrics`` via ``register_paired_metrics``.

    ``prediction_hashes`` restricts every candidate read to that population, or
    ``ENTIRE_REGISTRY`` for the whole-registry read. A pair is a comparison between two
    strategies the caller reports; selecting either side from the whole registry lets a
    retired generation be the challenger or the benchmark, and the difference is then
    measured against a strategy its own publisher replaced. Detecting those rows and
    rebuilding without this would write them back unchanged.

    ``carrier``, ``replace_all`` and ``prediction_hashes`` carry no default. Each decides
    what the numbers this writes are computed over, and each used to default to the widest
    reading, so omitting one type-checked, ran, and produced plausible rows that were wrong
    exactly when the registry held something the caller does not report - invisible in
    review, in CI and in the output. Requiring them costs one line per call site and makes
    the wide readers greppable. See ``uncertainty.ENTIRE_REGISTRY``.

    ``write_case_dir`` redirects the registry *write* to an alternate case dir
    (reads still come from the live tree) — used by the verification harness to
    write into a temp registry copy non-destructively.
    """
    if explorer is None:
        explorer = BacktestExplorer(cs)
    # 两项范围都由调用方指定，没有默认值。这里将哨兵值统一转换，以便函数其余部分仍可按它们以前均为 `None` 时的方式处理。`ENTIRE_REGISTRY` 表示读取整个注册表，`NO_CARRIER` 表示按原始夏普比率重新排名。两者都没有设为默认值的原因见 `uncertainty.ENTIRE_REGISTRY`。
    live = None if isinstance(prediction_hashes, EntireRegistry) else list(prediction_hashes)
    lineage = None if isinstance(carrier, NoCarrier) else carrier
    if periods_per_year is None:
        from case_studies.utils.uncertainty import periods_per_year_from_setup

        periods_per_year = int(periods_per_year_from_setup(cs))
    ppy = int(periods_per_year)
    rows: list[dict] = []
    written_keys: set[tuple[str, str]] = set()

    def _pair(cs_, challenger_hash, benchmark_hash, *args, **kwargs):
        result = _populate_pair(cs_, challenger_hash, benchmark_hash, *args, **kwargs)
        if "skip" not in result:
            written_keys.add((challenger_hash, benchmark_hash))
        return result

    # -- 第 1 类配对：信号阶段第 1 名（总体）↔ 等权基准（总体）-----------
    cand = pl.concat(
        [_best_for_rung(explorer, s, rung, prediction_hashes=live) for s in _PAIRED_STAGES],
        how="diagonal_relaxed",
    )
    skip_pair1 = False
    if cand.is_empty() or "backtest_hash" not in cand.columns:
        skip_pair1 = True
    if not skip_pair1:
        # 注意：第 1 类配对（第 20 章循环 A）只应用梯级限制，不固定策略配置；第 2–6 类（循环 B）则两种限制都用。保留这种差异，才能与原来固定策略配置的案例（us_firm_characteristics）取得一致结果。
        cand = _eligible_candidates(cs, cand, label_restriction=label_restriction, rung=rung)
        if cand.is_empty():
            skip_pair1 = True
    if not skip_pair1:
        # 这里按原始夏普比率排名。标准解析器遇到保形预测候选时，会在完全一致的时间戳集合上对所有候选重新排名，因此可能选出一个原始夏普较低的行。二者也可能完全并列：如果从未触发风险叠加限制，其收益与底层配置阶段逐位相同，去重操作便保留排序先给出的那一行。
        #
        # 两种情况都可能使配对登记在案例没有报告的回测下，笔记本查找指定策略验证期相对基准的证据时就会落空。因此应直接使用调用方提供的策略：它已经由标准流程选出，这里的排名只是计算成本较低的近似方法。没有提供策略时才维持原排序，并以 `backtest_hash` 作为最后的排序键，至少保证结果可复现。
        carrier_backtest = str(lineage["val_backtest_hash"]) if lineage else None
        cand1 = cand.sort(["sharpe", "backtest_hash"], descending=[True, False]).unique(
            subset=["prediction_hash"], keep="first", maintain_order=True
        )
        if carrier_backtest is not None:
            pinned = cand.filter(pl.col("backtest_hash") == carrier_backtest)
            if pinned.is_empty():
                raise RuntimeError(
                    f"the carrier {carrier_backtest} passed for {cs} is not among the "
                    f"{cand.height} candidates this ranking sees. Pair #1 would be registered "
                    "under a different backtest than the one the case study reports."
                )
            cand1 = pinned
        leader_hash = cand1["backtest_hash"][0]
        leader_label = cand1["label"][0] if "label" in cand1.columns else None
        if leader_label:
            bench_resolution = _benchmark_returns_from_artifact(cs, leader_label)
            chal = _aligned_returns(cs, leader_hash)
            if bench_resolution and chal is not None:
                benchmark_hash, base, resolved_bench_label = bench_resolution
                min_n = _min_paired_n(ppy)
                aligned = chal.join(base, on="timestamp", how="inner", suffix="_b")
                if aligned.height >= min_n:
                    c_arr = aligned["ret"].to_numpy()
                    b_arr = aligned["ret_b"].to_numpy()
                    # 在这里确定规模，只在 `compute_paired_uncertainty` 内裁剪一次。为什么不在传入时先裁剪配对，见 `_populate_pair`。
                    if joint_returns(c_arr, b_arr)[0].size >= min_n:
                        paired = compute_paired_uncertainty(
                            c_arr,
                            b_arr,
                            periods_per_year=ppy,
                            case_study=cs,
                            label=leader_label,
                            n_boot=2000,
                            seed=42,
                        )
                        if paired:
                            benchmark_kind = (
                                f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}"
                                "_side_artifact"
                            )
                            register_paired_metrics(
                                cs,
                                leader_hash,
                                benchmark_hash,
                                paired,
                                benchmark_kind=benchmark_kind,
                                periods_per_year=ppy,
                                case_dir=write_case_dir,
                            )
                            written_keys.add((leader_hash, benchmark_hash))
                            rows.append(
                                {
                                    "case_study": DISPLAY_NAMES.get(cs, cs),
                                    "kind": benchmark_kind,
                                    "label": leader_label,
                                    "benchmark_label": resolved_bench_label,
                                    "sharpe_diff": paired.get("sharpe_diff"),
                                    "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
                                    "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
                                    "info_ratio": paired.get("info_ratio"),
                                    "p_value": paired.get("p_value"),
                                    "prob_wins": paired.get("prob_challenger_wins"),
                                }
                            )

    # -- 第 2–6 类配对：留出期与阶段变化 -----------------------------
    cand = pl.concat(
        [_best_for_rung(explorer, s, rung, prediction_hashes=live) for s in _PAIRED_STAGES],
        how="diagonal_relaxed",
    )
    if cand.is_empty() or "backtest_hash" not in cand.columns:
        _report(cs, rows, verbose)
        return rows
    # 第 1 类配对过滤了这些记录，本候选池也必须过滤：未传入策略时会从下方排名选领先者，而被替代的旧记录仍会参与排名。
    cand = _eligible_candidates(cs, cand, label_restriction=label_restriction, rung=rung)
    if cand.is_empty():
        _report(cs, rows, verbose)
        return rows
    cand = cand.sort("sharpe", descending=True).unique(
        subset=["prediction_hash"], keep="first", maintain_order=True
    )

    if lineage is None:
        leader = cand.row(0, named=True)
    else:
        # 调用方已通过 ``resolve_canonical_rank1_lineage`` 解析了所选策略，在此直接使用。重新排名与直接使用在实测中确有不同：上面使用原始夏普，标准解析器则在完全一致的时间戳集合上为保形预测候选重排。对于 us_firm_characteristics，两种方式分别指向已经淘汰的 ``walk_forward_v2`` 运行和取代它的 ``walk_forward_v3`` 运行，配对曾因此写在案例未报告的策略名下。
        leader = {
            "backtest_hash": lineage["val_backtest_hash"],
            "prediction_hash": lineage["val_prediction_hash"],
            "label": lineage["label"],
            "family": lineage["family"],
            "config_name": lineage["config_name"],
        }
    leader_hash = leader["backtest_hash"]
    leader_phash = leader["prediction_hash"]
    leader_label = leader.get("label")
    if not leader_label:
        _report(cs, rows, verbose)
        return rows

    chal_full = _aligned_returns(cs, leader_hash)
    if chal_full is None:
        _report(cs, rows, verbose)
        return rows

    # 第 2 类配对：跨阶段第 1 名的留出回测 ↔ 等权基准（留出窗口）。
    val_rank1 = _val_rank1_carrier(
        cs,
        explorer,
        label_restriction=label_restriction,
        rung=rung,
        prediction_hashes=live,
        retired_hashes=_retired_prediction_hashes(cs),
    )
    val_spec = val_rank1["spec"] if val_rank1 else None
    # 在 ``_holdout_lineage_for`` 内从这一个预测哈希同时解析策略的训练哈希和检查点，调用方就不可能只应用同一谱系匹配条件的一半。
    #
    # 这里使用遍历后选中的策略，不是 `leader_phash` 所指的领先者。如果领先者没有自己的留出回测，遍历会继续向后搜索，这时两者就是不同候选。将领先者的哈希与后续候选的规格同时传入，等于要求一个两边都对不上的留出结果。过去退回无固定条件的查询会掩盖这一错误，现在严格执行固定条件时就会返回 None。
    if lineage is None:
        ho_lineage = _holdout_lineage_for(
            cs,
            leader_label,
            strategy_spec=val_spec,
            label_restriction=label_restriction,
            rung=rung,
            prefer_prediction_hash=val_rank1["prediction_hash"] if val_rank1 else leader_phash,
            retired_hashes=_retired_prediction_hashes(cs),
        )
    elif lineage.get("holdout_backtest_hash") is None:
        ho_lineage = None
    else:
        # 与选领先者时的规则相同，以调用方指定的谱系为准。其留出结果来自这一完全相同配置的重新拟合，这是第 3 类配对能够比较同一策略在两个时期的表现、而不会混为两个模型比较的前提。
        ho_lineage = {
            "backtest_hash": lineage["holdout_backtest_hash"],
            "label": lineage["label"],
            "family": lineage["family"],
            "config_name": lineage["config_name"],
        }
    ho_hash = ho_lineage["backtest_hash"] if ho_lineage else None
    ho_label = ho_lineage["label"] if ho_lineage else leader_label
    chal_ho = _aligned_returns(cs, ho_hash) if ho_hash else None
    bench_ho_resolved = _benchmark_returns_from_artifact(cs, ho_label, period="holdout")

    baseline_kind = SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, "equal_weight")
    if bench_ho_resolved is not None and chal_ho is not None:
        bench_ho_hash, bench_ho_norm, bench_ho_label = bench_ho_resolved
        rows.append(
            _pair(
                cs,
                ho_hash,
                bench_ho_hash,
                f"{baseline_kind}_holdout_side_artifact",
                chal_ho,
                bench_ho_norm,
                ppy,
                ho_label,
                benchmark_label=bench_ho_label,
                write_case_dir=write_case_dir,
            )
        )
    else:
        skip_parts: list[str] = []
        if chal_ho is None:
            skip_parts.append("no_holdout_challenger_returns")
        if bench_ho_resolved is None:
            skip_parts.append("no_holdout_benchmark_artifact")
        rows.append(
            {
                "cs": cs,
                "kind": f"{baseline_kind}_holdout_side_artifact",
                "label": ho_label,
                "benchmark_label": None,
                "skip": "+".join(skip_parts),
            }
        )

    # 第 3 类配对：留出期第 1 名 ↔ 完全相同谱系的验证期回测。
    if chal_ho is not None and ho_lineage is not None:
        ho_family = ho_lineage["family"]
        ho_config = ho_lineage["config_name"]
        same_lineage = (
            ho_family == leader["family"]
            and ho_config == leader["config_name"]
            and ho_label == leader_label
        )
        if same_lineage:
            val_self_hash = leader_hash
            val_self_returns = chal_full
        else:
            val_self_hash = _val_backtest_for_lineage(
                cs, ho_family, ho_config, ho_label, prediction_hashes=live
            )
            val_self_returns = _aligned_returns(cs, val_self_hash) if val_self_hash else None
        if val_self_hash is not None and val_self_returns is not None:
            rows.append(
                _pair(
                    cs,
                    ho_hash,
                    val_self_hash,
                    "val_rank1_self",
                    chal_ho,
                    val_self_returns,
                    ppy,
                    ho_label,
                    disjoint_windows=True,
                    write_case_dir=write_case_dir,
                )
            )

    # 第 4–6 类配对：比较验证期第 1 名所在谱系的各阶段变化。
    #
    # 这里沿用默认裁剪规则，因为采用叠加策略裁剪规则所需的两个前提在此均未得到证实。
    #
    # `champion_lineage` 独立选取各阶段夏普比率最高的回测，各阶段之间只共享预测哈希。因此配置阶段的结果未必是成本阶段的直接基础，风险阶段也未必建立在成本阶段的这个结果之上。这组配对只比较阶段表现，不能证明两个策略配置有直接的承继关系。
    #
    # 这些阶段的挑战策略也可能确实需要预热。`conformal_weighted` 只保留已有校准结果、且校准仅使用该时点之前数据的时间戳（backtest_runner.py:2240）。最初几个交易时段之所以缺失，是因为策略当时还无法交易，并非主动选择不交易。剔除这些时段是合理的，而叠加策略的裁剪规则会保留它们。
    #
    # `17_risk_management` 和 `18_strategy_analysis` 确实使用风险叠加规则，因为它们在构造配对时就将叠加策略与其自身未叠加的策略配在一起，无须查询夏普最高的候选。此处保持默认规则还能使本模块与 `20_strategy_synthesis/01_aggregate_synthesis.py` 一致：后者使用自己那份规范化逻辑，计算相同的阶段变化，写入同一张表。`tests/test_uncertainty_cscv.py` 会运行两者并比对结果。
    lineage = explorer.champion_lineage(leader_phash)
    # 在 `STAGE_SEQUENCE` 中按实际*存在*的阶段依次相邻配对，不套用固定清单。某个案例若尚未运行风险阶段，仍可获得从配置到成本的比较，不至于因中间阶段缺失而丢掉两项变化。
    present = [s for s in STAGE_SEQUENCE if lineage.get(s)]
    for prev_stage, this_stage in zip(present, present[1:]):
        kind = f"{prev_stage}_leader"
        prev_entry = lineage[prev_stage]
        this_entry = lineage[this_stage]
        # 只将阶段与实际建立在它之上的下一阶段配对。`champion_lineage` 为各阶段独立挑选最优回测。如果某案例的成本扫描复制的是配置阶段的策略，而非当前选中的风险叠加策略，则风险与成本记录属于并列分支。把二者配成一对，会将两个不同策略之间的全部差异误记为交易成本。
        if not descends_from(
            this_entry.get("_strategy", {}), prev_entry.get("_strategy", {}), prev_stage
        ):
            if verbose:
                # 显示文字：跳过 `{prev_stage}` → `{this_stage}`：`{this_stage}` 阶段的领先者并非建立在 `{prev_stage}` 阶段领先者之上。
                print(
                    f"  skip {prev_stage} -> {this_stage}: the {this_stage} leader is not "
                    f"built on the {prev_stage} leader"
                )
            continue
        prev_hash = prev_entry["backtest_hash"]
        this_hash = this_entry["backtest_hash"]
        prev_returns = _aligned_returns(cs, prev_hash)
        this_returns = _aligned_returns(cs, this_hash)
        if prev_returns is None or this_returns is None:
            continue
        rows.append(
            _pair(
                cs,
                this_hash,
                prev_hash,
                kind,
                this_returns,
                prev_returns,
                ppy,
                leader_label,
                write_case_dir=write_case_dir,
            )
        )

    # 只有所有配对都已尝试的执行路径才运行清理。上面的提前返回只留下部分结果，若按部分集合删行，就会删掉先前完整运行生成的配对。旧表保留下来，还可以重新构建；误删的行则无法直接恢复。
    if replace_all:
        _prune_paired_metrics(cs, written_keys, write_case_dir, verbose)
    _report(cs, rows, verbose)
    return rows


def _prune_paired_metrics(
    cs: str,
    written_keys: set[tuple[str, str]],
    write_case_dir: Path | None,
    verbose: bool,
) -> int:
    # 中文说明
    # 删除本次没有写入的 ``backtest_paired_metrics`` 行，返回删除条数。
    #
    # 删除的是本次所写集合的补集：重建会写入当前选择产生的配对，没有写入的行属于更早的选择。当 ``written_keys`` 为空时刻意保留所有行；一次运行若没有产生任何配对，应视为失败，不能以空快照毁掉上一次有效的结果。
    """Delete ``backtest_paired_metrics`` rows this run did not write. Returns the count.

    The complement, not the whole table: a rebuild writes the pairs its current
    selection produces, and every row it did not write belongs to an earlier
    selection. Deleting nothing when ``written_keys`` is empty is deliberate - a
    run that produced no pair failed, and an empty snapshot would destroy the last
    good one.
    """
    if not written_keys:
        if verbose:
            # 显示文字：[paired_metrics] `{cs}`：未写入配对，保留现有记录。
            print(
                f"[paired_metrics] {cs}: no pairs written, keeping existing rows",
                flush=True,
            )
        return 0
    case_dir = write_case_dir if write_case_dir is not None else get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return 0
    db = sqlite3.connect(str(db_path), timeout=120.0)
    try:
        db.execute("PRAGMA busy_timeout = 60000;")
        existing = {
            (row[0], row[1])
            for row in db.execute(
                "SELECT challenger_hash, benchmark_hash FROM backtest_paired_metrics"
            )
        }
        obsolete = existing - written_keys
        if obsolete:
            db.executemany(
                "DELETE FROM backtest_paired_metrics "
                "WHERE challenger_hash = ? AND benchmark_hash = ?",
                sorted(obsolete),
            )
        db.commit()
    finally:
        db.close()
    if obsolete and verbose:
        # 显示文字：[paired_metrics] `{cs}`：已删除 `{len(obsolete)}` 个过期配对。
        print(f"[paired_metrics] {cs}: pruned {len(obsolete)} obsolete pair(s)", flush=True)
    return len(obsolete)


def _report(cs: str, rows: list[dict], verbose: bool) -> None:
    if not verbose:
        return
    written = [r for r in rows if "skip" not in r]
    skipped = [r for r in rows if "skip" in r]
    # 显示文字：[paired_metrics] `{cs}`：已写入 `{len(written)}` 个配对，跳过 `{len(skipped)}` 个。
    print(
        f"[paired_metrics] {cs}: {len(written)} pairs written, {len(skipped)} skipped", flush=True
    )
    for r in written:
        print(f"    + {r.get('kind')}: sharpe_diff={r.get('sharpe_diff')}", flush=True)
    for r in skipped:
        print(f"    - {r.get('kind')}: {r.get('skip')}", flush=True)
