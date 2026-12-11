# 中文说明
# 衡量回测表现的不确定性，包括分块自助法、HAC 标准误、PSR/DSR 与配对比较。
#
# 使用保存在 ``run_log/backtest/{hash}/daily_returns.parquet`` 的策略样本外日收益序列。序列层面的置信区间用平稳分块自助法计算。夏普标准误采用 López de Prado（2025）的闭式表达式，修正自相关、偏度和峰度；平均收益的标准误采用 Newey-West HAC。对 K 个变体的选择偏差，使用库函数 :func:`deflated_sharpe_ratio`；挑战者相对基准的不确定性则对日收益差做配对平稳分块自助抽样。
#
# 所有自助抽样共用一个随机种子，使相同调用可复现。默认 ``n_boot=2000``，扫描时可按需调低。
#
# 块长选择规则
# -------------------
# ``resolve_block_length(case_study, label, returns)`` 按下列规则选取块长：
#
# 1. 若有 ``setup.yaml.labels.{label}.rebalance_step``，采用该正式配置值。
# 2. 否则使用 :func:`ml4t.diagnostic.evaluation.stats._optimal_block_size`。
# 3. 最低取值受标签的远期收益期限约束（``ret_5d`` → ≥5；``ret_to_expiry`` → 因期限不固定，将下限保留为 1）。
#
# 基准登记表
# -----------------
# :data:`STAGE_BASELINE` 为每个回测阶段声明自然的比较基准，供第 20 章的配对自助法综合分析使用：
#
# - ``signal`` → 等权基准（每个案例分别登记）。
# - ``allocation`` → 相同（标签，模型族）的 ``signal`` 阶段领先者。
# - ``risk_overlay`` → ``allocation`` 领先者（已配置仓位，尚未叠加风控）。
# - ``cost_sensitivity`` → ``risk_overlay`` 领先者（已配置且已叠加风控，尚未施加交易摩擦）。
#
# 每个阶段都与上一阶段的领先者比较，所以链条遵循实际回测顺序：先配置仓位，再施加风险控制，最后衡量现实成本会从胜者的表现中扣掉多少。若某案例未运行某阶段，就跳过它，向前寻找最近的有结果阶段作基准。
#
# 各案例信号阶段的基准保存在 :data:`SIGNAL_BASELINE_BY_CASE_STUDY`。若登记表中使用的等权基准不是默认名称，应填充该映射。
"""Backtest performance uncertainty: block bootstrap, HAC SE, PSR/DSR, paired comparisons.

Operates on the daily out-of-sample strategy return series persisted at
``run_log/backtest/{hash}/daily_returns.parquet``. Series-level CIs are computed
via stationary block bootstrap; Sharpe SE uses the López de Prado (2025) closed
form with autocorrelation, skew, and kurtosis corrections; mean-return SE uses
Newey-West HAC. Selection bias across K variants uses the library's
:func:`deflated_sharpe_ratio`. Challenger-vs-baseline uncertainty uses paired
stationary block bootstrap on daily-return differences.

All bootstraps share a single seed so the same call is reproducible. Default
``n_boot=2000``; tune down for sweeps if needed.

Block-length policy
-------------------
``resolve_block_length(case_study, label, returns)`` picks the block length:

1. ``setup.yaml.labels.{label}.rebalance_step`` if present (canonical).
2. Falls back to :func:`ml4t.diagnostic.evaluation.stats._optimal_block_size`.
3. Floored at the label's forward-return horizon (``ret_5d`` → ≥5,
   ``ret_to_expiry`` → keeps the floor at 1, since horizon is variable).

Baseline registry
-----------------
:data:`STAGE_BASELINE` declares the natural baseline for each backtest stage,
used by the Ch20 paired-bootstrap synthesis:

- ``signal``  → equal-weight benchmark (per case study, registered separately)
- ``allocation``    → ``signal`` leader of the same (label, family)
- ``risk_overlay``  → ``allocation`` leader (sized, no overlay)
- ``cost_sensitivity`` → ``risk_overlay`` leader (sized and overlaid, frictionless)

Each stage is benchmarked against the leader of the stage before it, so the
chain follows the order the backtest sequence runs: size positions, apply risk
controls, then measure what realistic costs take off the winner. A stage that a
case study has not run is skipped, and the benchmark falls back to the nearest
earlier stage that has rows.

Per-case-study baselines for the signal stage live in
:data:`SIGNAL_BASELINE_BY_CASE_STUDY`; populate this when the equal-weight
benchmark name in the registry is non-default.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Final, Literal, cast

import numpy as np
import polars as pl


class EntireRegistry:
    # 中文说明
    # 读取所有已登记行的总体范围，包含已退役的批次。
    """The population scope that reads every registered row, retired generations included."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ENTIRE_REGISTRY"


class NoCarrier:
    # 中文说明
    # 进入后续分析的策略范围：对候选按原始夏普重排，不直接点名某个候选。
    """The carrier scope that re-ranks the candidates on raw Sharpe instead of naming one."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_CARRIER"


ENTIRE_REGISTRY: Final = EntireRegistry()
"""Ask the paired and cohort producers to compute over the whole registry.

The scope arguments that decide what a published number covers carry no default, so a
caller that wants the widest reading has to write it down. That is the whole point: the
wide reading is almost never what a strategy-analysis notebook means, and when it was a
default, omitting the argument type-checked, ran, and produced plausible numbers that
were wrong exactly when the registry held a generation the notebook does not report.
Naming it here also makes the wide callers greppable, which they were not.
"""

NO_CARRIER: Final = NoCarrier()
"""Ask ``populate_paired_metrics`` to rank its own candidates on raw Sharpe.

The legacy ranking, kept because the rung-pinned case studies restrict on a dimension
``resolve_canonical_rank1_lineage`` does not know. It is not the canonical selection: it
orders on raw Sharpe and applies neither the common-support re-ranking nor the
restrictions the resolver holds, so a caller that can resolve the lineage should pass it
rather than this.
"""

PredictionScope = Iterable[str] | EntireRegistry
"""The population a published number is computed over: a list of prediction hashes,
or :data:`ENTIRE_REGISTRY`."""

CarrierScope = Mapping[str, Any] | NoCarrier
"""The lineage pairs #2-6 are pinned to: a ``resolve_canonical_rank1_lineage`` result,
or :data:`NO_CARRIER`."""


def periods_per_year_from_setup(case_study: str) -> int:
    # 中文说明
    # 从案例的 setup.yaml 解析每年期数。
    #
    # 从 ``case_studies/{case_study}/config/setup.yaml`` 读取 ``evaluation.periods_per_year``。这是回测器实际写出的 **daily_returns** 网格的年化约定（类似纽交所每周 5 天 → 252；加密资产每周 7 天 → 365；确为月频的 us_firm → 12）。不能用交易频率或再平衡频率代替。
    #
    # 案例没有 setup.yaml 时抛出 FileNotFoundError，没有声明 `evaluation.periods_per_year` 时抛出 KeyError。两者都是应由调用方在上游修复的编程错误，不应静默吞掉。
    """Resolve periods-per-year from the case study's setup.yaml.

    Reads ``evaluation.periods_per_year`` from
    ``case_studies/{case_study}/config/setup.yaml``. This is the
    annualization convention of the **daily_returns** grid that the
    backtester actually writes (NYSE-like 5d/wk → 252, 7d/wk crypto →
    365, genuinely monthly us_firm → 12). It is NOT the trade cadence
    or rebalance frequency.

    Raises FileNotFoundError if the case study has no setup.yaml, or
    KeyError if `evaluation.periods_per_year` is not declared — both
    are programming errors that callers should fix upstream rather
    than silently absorb.
    """
    import yaml

    from utils.paths import get_case_study_dir

    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    with setup_path.open() as f:
        setup = yaml.safe_load(f)
    evaluation = setup.get("evaluation", {}) if isinstance(setup, dict) else {}
    if "periods_per_year" not in evaluation:
        raise KeyError(
            f"{setup_path} is missing evaluation.periods_per_year; add it "
            "(252 for daily 5d/wk markets, 365 for 7d/wk crypto, 12 for "
            "genuinely monthly us_firm)."
        )
    return int(evaluation["periods_per_year"])


PER_PERIOD_SHARPE_FIELDS: Final[tuple[str, ...]] = (
    "dsr_raw",
    "dsr_mp",
    "dsr_er",
    "expected_max_sharpe_raw",
    "expected_max_sharpe_mp",
    "expected_max_sharpe_er",
)
"""``cohort_metrics`` columns stored per period, as ``ml4t-diagnostic``'s
``deflated_sharpe_ratio`` returns them: the expected maximum Sharpe under the null and the
deflated Sharpe (observed minus that maximum). ``leader_sharpe``, ``ras_leader`` and every
``backtest_metrics`` Sharpe are stored annualized."""


def annualize_per_period_sharpe_fields(
    row: Mapping[str, Any],
    periods_per_year: float,
    fields: Iterable[str] = PER_PERIOD_SHARPE_FIELDS,
) -> dict[str, Any]:
    # 中文说明
    # 复制 ``row``，其中每期夏普字段乘以 ``sqrt(periods_per_year)``。
    #
    # 用于和年化夏普放在一起展示。未提供的字段及 ``None`` 值原样通过；p 值与其余字段也不变。
    """Copy of ``row`` with its per-period Sharpe fields multiplied by ``sqrt(periods_per_year)``.

    For display beside an annualized Sharpe. Missing fields and ``None`` values pass through;
    p-values and every other field are unchanged.
    """
    annualizer = float(periods_per_year) ** 0.5
    scaled = set(fields)
    return {
        key: value * annualizer if key in scaled and value is not None else value
        for key, value in row.items()
    }


# ---------------------------------------------------------------------------
# 确定块长
# ---------------------------------------------------------------------------


_LABEL_HORIZON_RE = re.compile(r"(\d+)\s*d\b")


def _label_horizon_floor(label: str | None) -> int:
    # 中文说明
    # 尽可能从标签名推断其预测期限（天）；未知时用 1。
    """Best-effort horizon (days) implied by a label name; 1 if unknown."""
    if not label:
        return 1
    match = _LABEL_HORIZON_RE.search(label)
    if match:
        return max(int(match.group(1)), 1)
    return 1


def resolve_block_length(
    case_study: str | None,
    label: str | None,
    returns: np.ndarray,
    *,
    explicit: int | None = None,
) -> int:
    # 中文说明
    # 决定块长：先取 rebalance_step，再回退到最优估计，最后以标签期限为下限。
    """Resolve block length: rebalance_step → optimal → floor at label horizon."""
    if explicit is not None and explicit > 0:
        return int(explicit)

    rebalance_step: int | None = None
    if case_study and label:
        try:
            from case_studies.utils.backtest_loaders import get_rebalance_step

            rebalance_step = int(get_rebalance_step(case_study, label))
        except Exception:
            rebalance_step = None

    floor = _label_horizon_floor(label)

    if rebalance_step and rebalance_step > 0:
        return max(rebalance_step, floor)

    scale = float(np.std(returns))
    scale_floor = np.finfo(float).eps * max(1.0, abs(float(np.mean(returns))))
    if returns.size >= 10 and scale <= scale_floor:
        return max(int(returns.size ** (1 / 3)), floor, 1)

    from ml4t.diagnostic.evaluation.stats import _optimal_block_size

    optimal = int(round(float(_optimal_block_size(returns))))
    return max(optimal, floor, 1)


# ---------------------------------------------------------------------------
# 基准登记表（第 20 章配对自助法综合分析）
# ---------------------------------------------------------------------------


# : 回测流程各阶段的顺序。每个阶段的基准是此前最近一个有结果阶段的领先者。
STAGE_SEQUENCE: tuple[str, ...] = (
    "signal",
    "allocation",
    "risk_overlay",
    "cost_sensitivity",
)


# : 每个阶段在策略规格中引入的区块。``cost_sensitivity`` 是终点，其上不再构建其他结果，因此没有对应条目。
STAGE_CARRIER_BLOCK: dict[str, str] = {
    "signal": "signal",
    "allocation": "allocation",
    "risk_overlay": "risk",
}


def carried_blocks(stage: str) -> tuple[str, ...]:
    # 中文说明
    # 位于 ``stage`` 阶段的回测已经继承或引入的全部策略区块。
    """Every strategy block a backtest at ``stage`` has inherited or introduced."""
    if stage not in STAGE_SEQUENCE:
        return ()
    upto = STAGE_SEQUENCE[: STAGE_SEQUENCE.index(stage) + 1]
    return tuple(STAGE_CARRIER_BLOCK[s] for s in upto if s in STAGE_CARRIER_BLOCK)


def descends_from(challenger: dict, baseline: dict, baseline_stage: str) -> bool:
    # 中文说明
    # ``challenger`` 是在 ``baseline`` 之上构建的策略吗？
    #
    # `champion_lineage` 在每个阶段独立选取最优回测，因此返回的记录可能是同源分支，不一定是父子关系。例如两项策略都从同一资产配置结果衍生，一个叠加风险控制，另一个扫描成本。直接比较它们，会将两项不同策略之间的全部差异归给碰巧排列在链条后面的那个阶段。
    #
    # 确认继承关系时，挑战者必须与基准已有的*整个前缀*一致，不只看基准所在阶段新加的那个区块。共用预测哈希只能保证预测相同，不能保证其他内容相同。信号阶段可改变信号方法和 ``top_k``，因此资产配置阶段的领先者可能恰在本应控制不变之处与信号阶段领先者不同。如果只检查一个区块，仍会错误通过。
    """Is ``challenger`` a strategy built on top of ``baseline``?

    `champion_lineage` takes the best backtest at each stage independently, so its
    entries can be siblings rather than parent and child - two strategies that branch
    off the same allocation carrier, say, one adding a risk overlay and one sweeping
    costs. Comparing those two attributes the whole difference between two unrelated
    strategies to whichever stage happens to come second in the chain.

    Descent requires the challenger to match the baseline on the *whole prefix* the
    baseline carries, not only on the block its own stage introduced. A shared
    prediction hash fixes the predictions and nothing else: signal-stage runs vary
    the signal method and ``top_k``, so an allocation leader can differ from the
    signal leader in the one place the comparison is meant to hold fixed. Checking a
    single block would pass it.
    """
    return all(challenger.get(b) == baseline.get(b) for b in carried_blocks(baseline_stage))


STAGE_BASELINE: dict[str, str] = {
    "signal": "equal_weight",
    "allocation": "signal_leader",
    "risk_overlay": "allocation_leader",
    "cost_sensitivity": "risk_overlay_leader",
}


SIGNAL_BASELINE_BY_CASE_STUDY: dict[str, str] = {
    "etfs": "equal_weight",
    "nasdaq100_microstructure": "equal_weight",
    "sp500_equity_option_analytics": "equal_weight",
    "sp500_options": "equal_weight",
    "us_firm_characteristics": "equal_weight",
    "us_equities_panel": "equal_weight",
    "fx_pairs": "equal_weight",
    "crypto_perps_funding": "equal_weight",
    "cme_futures": "equal_weight",
}


# ---------------------------------------------------------------------------
# 单一收益序列的不确定性
# ---------------------------------------------------------------------------


@dataclass
class _Stats:
    sharpe: float
    sortino: float
    ann_return: float
    volatility: float
    max_drawdown: float
    calmar: float


def _sample_stats(returns: np.ndarray, periods_per_year: int) -> _Stats:
    # 中文说明
    # 为一条收益序列计算点估计统计量。
    """Point-estimate statistics on a return series."""
    if len(returns) < 2:
        return _Stats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    sharpe = (mu / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0
    # 下行偏差应将短缺平方在**所有**时期上取平均，而不只在下跌期平均。若分母改为负收益次数，相应比率会多出 sqrt(n / n_negative) 的因子。由于引擎按标准定义写入 `backtest_metrics.sortino`，这一错误使点估计与其置信区间实际上成了两个不同的估计量。以 us_firm_characteristics 验证第一名为例，99 期中有 20 期为负，已存点估计为 13.876，自助区间却为 [4.22, 9.65]。点竟落在自己的区间外，森林图也无法绘制。
    shortfall = np.minimum(returns, 0.0)
    dsd = float(np.sqrt(np.mean(shortfall**2)))
    sortino = (mu / dsd * np.sqrt(periods_per_year)) if dsd > 0 else 0.0
    cum = np.cumprod(1.0 + returns)
    total_return = float(cum[-1] - 1.0)
    n_years = len(returns) / periods_per_year
    # 防范累计收益跌至总亏损的情形。如果策略损失超过 100%（累计增长因子 ≤ 0），几何平均可能产生复数；改报 `ann_return = -1`（资金全部损失）。
    base = 1.0 + total_return
    if n_years <= 0:
        ann_return = 0.0
    elif base <= 0.0:
        ann_return = -1.0
    else:
        ann_return = float(base ** (1.0 / n_years) - 1.0)
    vol = sd * np.sqrt(periods_per_year)
    running_max = np.maximum.accumulate(cum)
    # 避免除以零或除以负的 running_max（破产后路径）。
    safe_max = np.where(running_max > 0, running_max, np.nan)
    dd = (cum - running_max) / safe_max
    max_dd_raw = float(np.nanmin(dd)) if np.any(np.isfinite(dd)) else 0.0
    max_dd = max_dd_raw if np.isfinite(max_dd_raw) else 0.0
    calmar = (ann_return / abs(max_dd)) if max_dd < 0 else 0.0
    return _Stats(sharpe, sortino, ann_return, vol, max_dd, calmar)


def _newey_west_mean_se(returns: np.ndarray, lag: int) -> float:
    # 中文说明
    # 样本均值的 Newey-West HAC 标准误。
    """Newey-West HAC standard error of the sample mean."""
    n = len(returns)
    if n < 3:
        return float("nan")
    r = returns - np.mean(returns)
    gamma0 = float(np.dot(r, r) / n)
    s = gamma0
    for h in range(1, min(lag, n - 1) + 1):
        gamma_h = float(np.dot(r[:-h], r[h:]) / n)
        w = 1.0 - h / (lag + 1.0)
        s += 2.0 * w * gamma_h
    s = max(s, 0.0)
    return float(np.sqrt(s / n))


def _sharpe_se_lo(returns: np.ndarray, periods_per_year: int) -> float:
    # 中文说明
    # LdP-2025 夏普标准误，含自相关、偏度及峰度修正。
    """LdP-2025 Sharpe SE with autocorrelation, skewness, kurtosis."""
    from ml4t.diagnostic.evaluation.stats import compute_sharpe_variance

    n = len(returns)
    if n < 4:
        return float("nan")
    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    scale_floor = np.finfo(float).eps * max(1.0, abs(mu))
    if sd <= scale_floor:
        return float("nan")
    sr = mu / sd  # 使用序列原始频率
    centered = returns - mu
    m2 = float(np.mean(centered**2))
    if m2 <= scale_floor**2:
        return float("nan")
    skew = float(np.mean(centered**3) / m2**1.5)
    kurt = float(np.mean(centered**4) / m2**2)  # 采用 Pearson 峰度约定（正态分布为 3）
    previous = returns[:-1]
    following = returns[1:]
    if float(np.std(previous)) == 0.0 or float(np.std(following)) == 0.0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(previous, following)[0, 1])
    if not np.isfinite(rho) or abs(rho) >= 0.999:
        rho = 0.0
    var = compute_sharpe_variance(
        sharpe=sr,
        n_samples=n,
        skewness=skew,
        kurtosis=kurt,
        autocorrelation=rho,
        n_trials=1,
    )
    if var <= 0 or not np.isfinite(var):
        return float("nan")
    se_native = float(np.sqrt(var))
    return se_native * np.sqrt(periods_per_year)


def _stationary_bootstrap_metrics(
    returns: np.ndarray,
    *,
    periods_per_year: int,
    block_length: int,
    n_boot: int,
    seed: int,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 执行平稳自助抽样，返回重采样指标数组。
    """Run a stationary bootstrap and return arrays of resampled metrics."""
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    rng = np.random.default_rng(seed)
    sharpes = np.empty(n_boot)
    sortinos = np.empty(n_boot)
    ann_rets = np.empty(n_boot)
    vols = np.empty(n_boot)
    max_dds = np.empty(n_boot)
    calmars = np.empty(n_boot)

    for i in range(n_boot):
        idx = _stationary_bootstrap_indices(len(returns), float(block_length), rng)
        sample = returns[idx]
        stats = _sample_stats(sample, periods_per_year)
        sharpes[i] = stats.sharpe
        sortinos[i] = stats.sortino
        ann_rets[i] = stats.ann_return
        vols[i] = stats.volatility
        max_dds[i] = stats.max_drawdown
        calmars[i] = stats.calmar

    return {
        "sharpe": sharpes,
        "sortino": sortinos,
        "ann_return": ann_rets,
        "volatility": vols,
        "max_drawdown": max_dds,
        "calmar": calmars,
    }


def _percentile_ci(arr: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return (
        float(np.percentile(arr, 100 * alpha / 2)),
        float(np.percentile(arr, 100 * (1 - alpha / 2))),
    )


def compute_backtest_uncertainty(
    daily_returns: np.ndarray | pl.Series | pl.DataFrame,
    *,
    periods_per_year: int = 252,
    block_length: int | None = None,
    case_study: str | None = None,
    label: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    # 中文说明
    # 计算一个回测的序列层面不确定性。
    #
    # 返回可直接插入或更新到 ``backtest_metrics`` 的扁平字典：
    #
    # - ``sharpe_se_lo``：Lo / LdP-2025 闭式标准误。
    # - ``sharpe_ci95_lo`` / ``_hi``：分块自助法的百分位数置信区间。
    # - ``sortino_ci95_lo`` / ``_hi``。
    # - ``ann_return_hac_se``：平均收益的 Newey-West HAC 标准误（已年化）。
    # - ``ann_return_ci95_lo`` / ``_hi``。
    # - ``max_dd_ci95_lo`` / ``_hi``。
    # - ``calmar_ci95_lo`` / ``_hi``。
    # - ``psr_pvalue``：在 PSR 下取 1 − P(真实 SR > 0)。
    # - ``bootstrap_block_length``。
    # - ``bootstrap_n``。
    """Compute series-level uncertainty for one backtest.

    Returns a flat dict suitable for upsert into ``backtest_metrics``:

    - ``sharpe_se_lo``                — Lo / LdP-2025 closed-form SE
    - ``sharpe_ci95_lo`` / ``_hi``    — block-bootstrap percentile CI
    - ``sortino_ci95_lo`` / ``_hi``
    - ``ann_return_hac_se``           — Newey-West HAC SE of mean return (annualized)
    - ``ann_return_ci95_lo`` / ``_hi``
    - ``max_dd_ci95_lo`` / ``_hi``
    - ``calmar_ci95_lo`` / ``_hi``
    - ``psr_pvalue``                  — 1 − P(true SR > 0) under PSR
    - ``bootstrap_block_length``
    - ``bootstrap_n``
    """
    arr = _coerce_returns(daily_returns)
    if arr.size < 4:
        return {}

    block = resolve_block_length(case_study, label, arr, explicit=block_length)
    boot = _stationary_bootstrap_metrics(
        arr,
        periods_per_year=periods_per_year,
        block_length=block,
        n_boot=n_boot,
        seed=seed,
    )

    point = _sample_stats(arr, periods_per_year)
    sharpe_se = _sharpe_se_lo(arr, periods_per_year)

    # Newey-West 滞后阶数至少与自助法块长相同（约等于再平衡步长）
    nw_lag = max(block - 1, int(np.floor(4 * (len(arr) / 100) ** (2 / 9))))
    mean_se_native = _newey_west_mean_se(arr, lag=nw_lag)
    ann_return_hac_se = (
        mean_se_native * periods_per_year if np.isfinite(mean_se_native) else float("nan")
    )

    # 概率夏普比率（PSR）
    psr_pvalue = float("nan")
    try:
        from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

        psr = deflated_sharpe_ratio(arr, periods_per_year=periods_per_year)
        psr_pvalue = float(psr.p_value)
    except Exception:
        psr_pvalue = float("nan")

    sh_lo, sh_hi = _percentile_ci(boot["sharpe"])
    so_lo, so_hi = _percentile_ci(boot["sortino"])
    ar_lo, ar_hi = _percentile_ci(boot["ann_return"])
    md_lo, md_hi = _percentile_ci(boot["max_drawdown"])
    cl_lo, cl_hi = _percentile_ci(boot["calmar"])

    return {
        "sharpe_se_lo": _to_float(sharpe_se),
        "sharpe_ci95_lo": _to_float(sh_lo),
        "sharpe_ci95_hi": _to_float(sh_hi),
        "sortino_ci95_lo": _to_float(so_lo),
        "sortino_ci95_hi": _to_float(so_hi),
        "ann_return_hac_se": _to_float(ann_return_hac_se),
        "ann_return_ci95_lo": _to_float(ar_lo),
        "ann_return_ci95_hi": _to_float(ar_hi),
        "max_dd_ci95_lo": _to_float(md_lo),
        "max_dd_ci95_hi": _to_float(md_hi),
        "calmar_ci95_lo": _to_float(cl_lo),
        "calmar_ci95_hi": _to_float(cl_hi),
        "psr_pvalue": _to_float(psr_pvalue),
        "bootstrap_block_length": float(block),
        "bootstrap_n": float(n_boot),
    }


# ---------------------------------------------------------------------------
# 配对比较的不确定性：挑战者与基准
# ---------------------------------------------------------------------------


def joint_returns(
    challenger: np.ndarray | pl.Series,
    baseline: np.ndarray | pl.Series,
    *,
    challenger_overlays_baseline: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 预处理一对收益序列，使其满足配对自助法的前提。
    #
    # :func:`compute_paired_uncertainty` 要求两个数组长度相同，并且两侧位置 ``i`` 对应同一个交易日。若不满足，它会拒绝比较，不会对错位数据重采样。分别预处理两侧不能保证对齐，因为 ``_coerce_returns`` 会逐条序列剔除非有限值与开头连续的零收益，两条序列若初始不活跃的天数不同，便会错位。即便之前已按时间戳连接也救不了，因为单侧裁剪发生在连接之后。
    #
    # 因此在两条序列上共同作两个决定：只保留两侧都有限的日期，再从配对比较有明确含义的地方起算。
    #
    # 起点取决于配对对象，因此调用方必须说明情形。挑战者开头一段收益平坦，可能有两种含义，单看数字无法分辨：
    #
    # ``challenger_overlays_baseline=False``（默认，也是策略对基准的情形）：两条序列各自独立，从自身首次交易日开始生效。策略在首个信号前有预热期，等权基准却从第一个连接日期就已投资；这些行对策略仍是样本前数据，不能算作策略表现。样本从**双方**都已开始交易时起算。下面实现将其解读为两侧收益同时非零的第一天，具体差别及保留此做法的理由见旁注。
    #
    # ``challenger_overlays_baseline=True``（风险叠加情形）：挑战者在基准之上运行，因此两者从同一交易日生效。挑战者选择空仓或维持零收益，恰是比较要捕捉的最大效果。如果从双方都发生交易时才起算，就会删去这些行，恰好沿着待检验的风控方向将差值拉向零。此处从**任一方**发生交易时起算。
    #
    # 没有任何日期满足条件时，返回两个空数组。
    """Coerce a paired return series to the precondition of a paired bootstrap.

    :func:`compute_paired_uncertainty` requires two arrays of the same length whose position
    ``i`` is the same session on both sides, and it refuses the pair rather than bootstrap a
    misaligned one. Coercing each side on its own does not deliver that: ``_coerce_returns``
    drops non-finite values and the leading run of zeros per series, so two series with
    different amounts of leading inactivity part company. Joining on the timestamp beforehand
    does not save it either, because the per-side trim happens after.

    So both decisions are taken once, over both series: keep a session only where both sides
    are finite, then start where the comparison becomes defined.

    Where it becomes defined depends on what the pair is, which is why the caller has to say.
    A leading flat run on the challenger has two possible meanings and they are
    indistinguishable in the numbers:

    ``challenger_overlays_baseline=False`` (the default, and the strategy-versus-benchmark
        case): the two series are independent, each live from its own first traded session.
        A strategy has a warmup prefix before its first signal while an equal-weight
        benchmark is invested from the first joined session, and those rows are pre-sample
        for the strategy rather than a result. The sample starts where **both** are trading,
        which the code below reads as the first session on which both returns are non-zero;
        see the comment there for the difference and why it is preserved.

    ``challenger_overlays_baseline=True`` (the risk-overlay case): the challenger runs on top
        of the baseline, so both are live from the same session and a flat challenger there
        is a position it chose to hold - the largest instance of the effect the comparison
        exists to measure. Starting where both traded would delete exactly those rows and pull
        the measured difference toward zero in the direction the overlay is under test. The
        sample starts where **either** has traded.

    Returns two empty arrays when no session qualifies.
    """
    c = _as_return_array(challenger)
    b = _as_return_array(baseline)
    if c.size != b.size:
        raise ValueError(
            f"a paired series must arrive aligned; got {c.size} and {b.size} observations"
        )
    finite = np.isfinite(c) & np.isfinite(b)
    c, b = c[finite], b[finite]
    if c.size == 0:
        return c, b
    if challenger_overlays_baseline:
        # 任一方开始交易则样本开始：取任一侧首次出现非零收益的位置，即两个起点较早者；两侧始终没有交易时则不取任何观测。
        first_c = np.flatnonzero(c != 0.0)
        first_b = np.flatnonzero(b != 0.0)
        starts = [int(x[0]) for x in (first_c, first_b) if x.size]
        if not starts:
            return c[:0], b[:0]
        start = min(starts)
    else:
        # 取两侧同时非零的首日。按案例生成结果的程序与 `20_strategy_synthesis/01_aggregate_synthesis.py` 从拆分为两个实现以来一直都这样处理。这与上文的规则不完全相同：较晚入场一方的首日若另一侧碰巧收益恰为零，就会被跳过，尽管两条序列当天都已生效。若纠正这一细节，就会改变登记表的所有默认配对结果，并要求重跑第 20 章综合分析。本次只要求确保成对处理，因此暂沿用原做法，不在已有比较中悄然改变取样规则。
        both = np.flatnonzero((c != 0.0) & (b != 0.0))
        if not both.size:
            return c[:0], b[:0]
        start = int(both[0])
    return c[start:], b[start:]


def compute_paired_uncertainty(
    challenger: np.ndarray | pl.Series,
    baseline: np.ndarray | pl.Series,
    *,
    periods_per_year: int = 252,
    block_length: int | None = None,
    case_study: str | None = None,
    label: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    challenger_overlays_baseline: bool = False,
) -> dict[str, float]:
    # 中文说明
    # 对日度收益差进行配对平稳自助抽样。
    #
    # 两条输入序列必须等长并按日期对齐，两侧位置 ``i`` 必须是同一交易日。若不满足，返回空映射并拒绝比较，不截短到相同长度。然后由 :func:`joint_returns` 同时决定两条序列要剔除哪些行，调用方无需预先做这项处理。``challenger_overlays_baseline`` 原样传入，用于说明是哪一种配对；选值前应先读该函数。默认值适合策略对基准，但不适合风险叠加规则对其基础策略。
    #
    # 返回可插入或更新至 ``backtest_paired_metrics`` 的扁平字典；若有效日期不足四个，返回空映射。
    """Paired stationary bootstrap on daily-return differences.

    The two series must arrive the same length and aligned by date, so that position ``i``
    is the same session on both sides; a pair that does not is refused with an empty mapping
    rather than truncated. Which rows to drop is then decided over both series at once by
    :func:`joint_returns`, so a caller does not have to coerce them beforehand.
    ``challenger_overlays_baseline`` is passed straight through and says which pair this is;
    read that function before choosing it, because the default is right for a strategy
    against a benchmark and wrong for a risk overlay against its carrier.

    Returns a flat dict for upsert into ``backtest_paired_metrics``, and an empty mapping
    when fewer than four sessions survive.
    """
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    c_raw = _as_return_array(challenger)
    b_raw = _as_return_array(baseline)
    # 调用约定：传入前两条序列已按时间戳对齐，位置 i 必须代表同一交易日。若未对齐，此处无法恢复；将两侧截到较短长度会导致跨日期误比，因此拒绝。
    if c_raw.size != b_raw.size:
        return {}
    # 两条序列一起预处理。`_coerce_returns` 会分别裁去每条序列开头连续的零收益，而风险叠加策略恰好会产生这样的记录：基础策略交易时，叠加策略选择空仓。分别裁剪后，两个数组便失去了对齐关系，因此上面的长度检查当时拒绝了 `17_risk_management` 中的每一项风险叠加比较。
    c, b = joint_returns(c_raw, b_raw, challenger_overlays_baseline=challenger_overlays_baseline)
    if c.size < 4:
        return {}

    diff = c - b
    block = resolve_block_length(case_study, label, diff, explicit=block_length)

    point_c = _sample_stats(c, periods_per_year)
    point_b = _sample_stats(b, periods_per_year)
    sharpe_diff = point_c.sharpe - point_b.sharpe
    ret_diff = point_c.ann_return - point_b.ann_return
    max_dd_diff = point_c.max_drawdown - point_b.max_drawdown

    # 在差值序列上计算信息比率，要求标准差超过有现实意义的下限（每天 1 个基点）。趋近常数的退化差值无法提供有意义的信息。
    sd_diff = float(np.std(diff, ddof=1))
    info_ratio = (
        float(np.mean(diff) / sd_diff * np.sqrt(periods_per_year))
        if sd_diff > 1e-6
        else float("nan")
    )

    # 配对自助抽样：对两条序列使用相同的抽样索引
    rng = np.random.default_rng(seed)
    sharpe_diffs = np.empty(n_boot)
    ret_diffs = np.empty(n_boot)
    max_dd_diffs = np.empty(n_boot)
    irs = np.empty(n_boot)
    wins = 0

    for i in range(n_boot):
        idx = _stationary_bootstrap_indices(c.size, float(block), rng)
        cs = _sample_stats(c[idx], periods_per_year)
        bs = _sample_stats(b[idx], periods_per_year)
        sharpe_diffs[i] = cs.sharpe - bs.sharpe
        ret_diffs[i] = cs.ann_return - bs.ann_return
        max_dd_diffs[i] = cs.max_drawdown - bs.max_drawdown
        d = c[idx] - b[idx]
        sd = float(np.std(d, ddof=1))
        irs[i] = float(np.mean(d) / sd * np.sqrt(periods_per_year)) if sd > 1e-6 else float("nan")
        if cs.sharpe > bs.sharpe:
            wins += 1

    sd_lo, sd_hi = _percentile_ci(sharpe_diffs)
    rd_lo, rd_hi = _percentile_ci(ret_diffs)
    mdd_lo, mdd_hi = _percentile_ci(max_dd_diffs)
    ir_lo, ir_hi = _percentile_ci(irs)

    # 用自助法检验 sharpe_diff != 0 的双侧 p 值（以自助样本均值为中心）
    centered = sharpe_diffs - np.mean(sharpe_diffs)
    p_value = float(np.mean(np.abs(centered) >= abs(sharpe_diff)))

    return {
        "sharpe_diff": _to_float(sharpe_diff),
        "sharpe_diff_ci95_lo": _to_float(sd_lo),
        "sharpe_diff_ci95_hi": _to_float(sd_hi),
        "ret_diff": _to_float(ret_diff),
        "ret_diff_ci95_lo": _to_float(rd_lo),
        "ret_diff_ci95_hi": _to_float(rd_hi),
        "max_dd_diff": _to_float(max_dd_diff),
        "max_dd_diff_ci95_lo": _to_float(mdd_lo),
        "max_dd_diff_ci95_hi": _to_float(mdd_hi),
        "info_ratio": _to_float(info_ratio),
        "info_ratio_ci95_lo": _to_float(ir_lo),
        "info_ratio_ci95_hi": _to_float(ir_hi),
        "prob_challenger_wins": float(wins) / float(n_boot),
        "p_value": p_value,
        "bootstrap_block_length": float(block),
        "bootstrap_n": float(n_boot),
    }


def compute_independent_diff_uncertainty(
    challenger: np.ndarray | pl.Series,
    baseline: np.ndarray | pl.Series,
    *,
    periods_per_year: int = 252,
    block_length: int | None = None,
    case_study: str | None = None,
    label: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    # 中文说明
    # 为时间戳完全不重叠的两条收益序列计算差值置信区间。
    #
    # 当挑战者与基准来自不重叠窗口时使用，例如同一运行链的留出期与验证期。每侧分别在自己的窗口内做自助抽样，再用两侧抽样结果构造差值分布。
    #
    # 这里独立的是两次*重采样*动作，因为两个窗口没有共同观测，就没有可重采样的差值序列，也就无从配对。这不等于两侧夏普本身独立。同一策略、共同市场因子，以及跨越边界的波动状态，都可使两侧夏普相关，不论窗口是否相接；下面的计算也不需要假定夏普相互独立。
    #
    # 区间覆盖什么，漏掉什么
    # ----------------------------------------------
    # 在单一窗口内重采样，意味着以该窗口已实现收益为条件，因此每一侧的分散程度反映的是*给定*这些收益的抽样噪声。这里区间的校准目标是两个窗口各自总体夏普之间的差异。窗口相关性不会打乱这一目标：在高斯模拟中，每侧 n=126 个观测，进行 400 次重复，每次 400 次抽样，给两个窗口加入共同来源的均值移动；无论两侧位移的相关性从 +1 经 0 到 -1 如何变化，名义 95% 区间的实际覆盖率均为 0.945 至 0.948。
    #
    # 它没有针对验证到留出衰减常被用来回答的另一问题校准：假如策略只有一个共同优势，观察到的差距是噪声吗？若市场状态对两个窗口影响不同，会拉开各自的夏普；只在各自窗口内部重采样，看不到这种差别。同一模拟中，针对这个目标，若两窗口位移完全一致（没有遗漏项），覆盖率是 0.945；若两侧位移独立则为 0.873；若位移相反则降至 0.850。三种情况下平均区间宽度都是 7.82，因为重采样无法针对看不见的变化主动扩大区间。
    #
    # 所以偏差方向是覆盖不足，不会是覆盖过度。声称“忽略正协方差使区间偏保守”也不对，因为同一条件化过程同时从两侧各自的边际变化中排除了这一项。没有覆盖的是市场状态中两个窗口不共享的部分。仅换一种重采样方案无法修补；要估计这一项，必须建立市场状态如何跨越窗口边界的模型。这限制的是区间的解释，不是算术有缺陷。若该区间无法确定表现是否衰减，它为稳定性提供的证据弱于在同一窗口内所得的同类区间。
    #
    # 返回的字典结构与 :func:`compute_paired_uncertainty` 相同，可供登记表调用者互换使用。因为窗口不重叠，没有可计算比率的逐期*差值序列*，``info_ratio`` 各列取 NaN。各侧块长分别根据 ``(case_study, label)`` 解析。
    """Difference CI for two return series that share no timestamps.

    Use when challenger and baseline come from non-overlapping windows (e.g.
    holdout vs validation of the same lineage). Each side is bootstrapped over its
    own window and the difference distribution is formed from those draws.

    What is independent here is the two *resampling* draws, and that is forced by
    the windows sharing no observations: there is no difference series to resample,
    so there is nothing to pair on. It is not a claim that the two Sharpes are
    independent. They are not — the same strategy, the same market factor and a
    volatility regime spanning the boundary make them dependent whether or not
    their windows touch — and nothing below needs them to be.

    What the interval covers, and what it does not
    ----------------------------------------------
    Resampling inside a window conditions on that window's realized returns, so
    each side's spread is the sampling noise *given* those returns. The interval is
    calibrated for the difference between the two windows' own population Sharpes,
    and the dependence between the windows does not disturb that: in a Gaussian
    simulation (n=126 a side, 400 replications, 400 draws, a mean shift common to
    both windows) coverage of the nominal 95% interval was 0.945 to 0.948 at every
    correlation between the two windows' shifts from +1 through 0 to -1.

    It is not calibrated for the question the validation-to-holdout decay is
    usually read as asking — the strategy has one edge, is this gap noise? A regime
    that lands differently on the two windows moves their Sharpes apart, and a
    resampler that never looks outside either window cannot see it. Coverage of
    that target in the same simulation: 0.945 when the two windows carry an
    identical shift (nothing to miss), 0.873 when the shifts are independent, 0.850
    when they are opposed. Mean interval width was 7.82 in all three, because the
    interval cannot widen for something it cannot see.

    So the error runs toward under-coverage and never toward over-coverage, and the
    reading that this interval is conservative because it ignores a positive
    covariance is wrong: the same conditioning that drops the covariance term drops
    it from both marginals too, and what is left uncovered is the part of the
    regime the two windows do not share. There is no fix inside a resampling
    scheme — estimating that term needs a model of how a regime carries across the
    boundary, not a different resample — so this is a limit on the reading rather
    than a defect in the arithmetic. A decay this interval leaves unresolved is
    weaker evidence of stability than the same interval over one window would be.

    Returns the same dict shape as :func:`compute_paired_uncertainty` so registry
    callers are interchangeable. ``info_ratio`` columns are NaN — there is no diff
    *series* to ratio when the windows are disjoint. Block length is resolved per
    side from ``(case_study, label)``.
    """
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    c = _coerce_returns(challenger)
    b = _coerce_returns(baseline)
    if c.size < 4 or b.size < 4:
        return {}

    # 两侧分别确定块长：不重叠窗口可有不同的自相关结构（波动状态或样本量不同），为一侧调出的块长用于另一侧时，可能低估或高估自助估计的方差。
    block_c = resolve_block_length(case_study, label, c, explicit=block_length)
    block_b = resolve_block_length(case_study, label, b, explicit=block_length)

    point_c = _sample_stats(c, periods_per_year)
    point_b = _sample_stats(b, periods_per_year)
    sharpe_diff = point_c.sharpe - point_b.sharpe
    ret_diff = point_c.ann_return - point_b.ann_return
    max_dd_diff = point_c.max_drawdown - point_b.max_drawdown

    rng = np.random.default_rng(seed)
    sharpes_c = np.empty(n_boot)
    sharpes_b = np.empty(n_boot)
    rets_c = np.empty(n_boot)
    rets_b = np.empty(n_boot)
    mdds_c = np.empty(n_boot)
    mdds_b = np.empty(n_boot)

    for i in range(n_boot):
        idx_c = _stationary_bootstrap_indices(c.size, float(block_c), rng)
        idx_b = _stationary_bootstrap_indices(b.size, float(block_b), rng)
        cs = _sample_stats(c[idx_c], periods_per_year)
        bs = _sample_stats(b[idx_b], periods_per_year)
        sharpes_c[i] = cs.sharpe
        sharpes_b[i] = bs.sharpe
        rets_c[i] = cs.ann_return
        rets_b[i] = bs.ann_return
        mdds_c[i] = cs.max_drawdown
        mdds_b[i] = bs.max_drawdown

    sharpe_diffs = sharpes_c - sharpes_b
    ret_diffs = rets_c - rets_b
    max_dd_diffs = mdds_c - mdds_b
    wins = float(np.sum(sharpes_c > sharpes_b))

    sd_lo, sd_hi = _percentile_ci(sharpe_diffs)
    rd_lo, rd_hi = _percentile_ci(ret_diffs)
    mdd_lo, mdd_hi = _percentile_ci(max_dd_diffs)

    centered = sharpe_diffs - np.mean(sharpe_diffs)
    p_value = float(np.mean(np.abs(centered) >= abs(sharpe_diff)))

    return {
        "sharpe_diff": _to_float(sharpe_diff),
        "sharpe_diff_ci95_lo": _to_float(sd_lo),
        "sharpe_diff_ci95_hi": _to_float(sd_hi),
        "ret_diff": _to_float(ret_diff),
        "ret_diff_ci95_lo": _to_float(rd_lo),
        "ret_diff_ci95_hi": _to_float(rd_hi),
        "max_dd_diff": _to_float(max_dd_diff),
        "max_dd_diff_ci95_lo": _to_float(mdd_lo),
        "max_dd_diff_ci95_hi": _to_float(mdd_hi),
        "info_ratio": float("nan"),
        "info_ratio_ci95_lo": float("nan"),
        "info_ratio_ci95_hi": float("nan"),
        "prob_challenger_wins": wins / float(n_boot),
        "p_value": p_value,
        # 模式中的块长字段只能保存单值，因此报告较大块长，以便对自相关采取偏保守的处理。n_c / n_b 给出两侧经过预处理后的实际样本量，供需要类似“n_overlap”精确计数的调用方在非重叠路径上使用。
        "bootstrap_block_length": float(max(block_c, block_b)),
        "bootstrap_block_length_c": float(block_c),
        "bootstrap_block_length_b": float(block_b),
        "bootstrap_n": float(n_boot),
        "n_c": float(c.size),
        "n_b": float(b.size),
    }


# ---------------------------------------------------------------------------
# 对 K 种变体进行选择修正（DSR、现实检验、PBO 与 MinTRL）
# ---------------------------------------------------------------------------


def compute_selection_adjustment(
    returns_by_variant: dict[str, np.ndarray | pl.Series],
    *,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    # 中文说明
    # 对 K 项候选策略进行选择偏差修正，**仅用原始 K**。
    #
    # .. deprecated::
    #     使用原始试验次数返回 ``dsr / dsr_pvalue / expected_max_sharpe / min_trl_periods``，不按 Marchenko-Pastur 或有效秩修正相关性。因此变体相关时会高估试验次数。建议改用 :func:`compute_cohort_metrics`，它与 RAS 一起报告原始、MP 和 ER 三种 DSR，并将结果写入 ``cohort_metrics`` 表。使用方应读取 ``cohort_metrics``（例如通过 :func:`case_studies.utils.notebook_render.selection_adjusted_leader_table` 或 :meth:`BacktestExplorer.deflated_sharpe`），无需通过此辅助函数重新计算。
    #
    # 综合以下指标：
    #
    # - 从 K 项中选出的领先者的 **DSR**（对夏普的选择偏差折减）。
    # - 原假设下的**预期最大夏普**。
    # - **MinTRL**：领先者达到 α=0.05 显著水平所需的期数。
    # - **White 现实检验**：相对最佳基准的自助法 p 值。
    # - **PBO**：跨折的回测过拟合概率。调用者须通过 ``returns_by_variant`` 传入各变体逐折收益，以 ``"{variant}__fold{i}"`` 为键；如无折级键则跳过。
    """Selection-bias adjustment across K candidate strategies — **raw-K only**.

    .. deprecated::
        Returns ``dsr / dsr_pvalue / expected_max_sharpe / min_trl_periods``
        using raw trial counts (no Marchenko-Pastur or effective-rank
        correlation correction), which overcounts trials when variants are
        correlated. The recommended replacement is
        :func:`compute_cohort_metrics`, which surfaces raw / MP / ER DSR
        alongside RAS and is persisted to the ``cohort_metrics`` table.
        Consumers should read ``cohort_metrics`` (e.g. via
        :func:`case_studies.utils.notebook_render.selection_adjusted_leader_table`
        or :meth:`BacktestExplorer.deflated_sharpe`) rather than
        recomputing from this helper.

    Combines:

    - **DSR** for the best-of-K leader (Sharpe haircut for selection bias)
    - **Expected max Sharpe** under the null
    - **MinTRL** — periods needed for leader to reach significance at α=0.05
    - **White's reality check** — bootstrap p-value against the best benchmark
    - **PBO** — Probability of Backtest Overfitting across folds (caller must
      pass per-fold returns by variant via ``returns_by_variant`` keyed
      ``"{variant}__fold{i}"``); skipped if no fold-level keys are present.
    """
    from ml4t.diagnostic.evaluation.stats import (
        compute_min_trl,
        deflated_sharpe_ratio,
    )

    # 准备收益序列
    arrays = {}
    for name, ret in returns_by_variant.items():
        a = _coerce_returns(ret)
        if a.size >= 4 and float(np.std(a, ddof=1)) > 1e-10:
            arrays[name] = a
    if not arrays:
        return {}

    names = list(arrays.keys())
    arr_list = [arrays[n] for n in names]
    sharpes = {n: _sample_stats(arrays[n], periods_per_year).sharpe for n in names}
    leader = max(sharpes, key=lambda name: sharpes[name])

    out: dict[str, Any] = {
        "leader": leader,
        "leader_sharpe": float(sharpes[leader]),
        "k_variants": float(len(arr_list)),
    }

    # 折减夏普比率（DSR）
    try:
        dsr = deflated_sharpe_ratio(arr_list, periods_per_year=periods_per_year)
        out["dsr"] = float(dsr.deflated_sharpe)
        out["dsr_pvalue"] = float(dsr.p_value)
        out["expected_max_sharpe"] = float(dsr.expected_max_sharpe)
        out["min_trl_periods"] = float(dsr.min_trl)
        out["dsr_significant"] = bool(dsr.is_significant)
    except Exception:
        pass

    # 单独计算 MinTRL（对领先者，基准 SR=0）
    try:
        leader_arr = arrays[leader]
        mtrl = compute_min_trl(
            leader_arr,
            periods_per_year=periods_per_year,
        )
        out["leader_min_trl"] = float(mtrl.min_trl)
    except Exception:
        pass

    return out


def compute_reality_check(
    challenger_returns: dict[str, np.ndarray | pl.Series],
    benchmark_returns: np.ndarray | pl.Series | pl.DataFrame,
    *,
    block_size: int | None = None,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    # 中文说明
    # White 现实检验：K 个挑战者中是否有任何一个跑赢基准？
    #
    # 返回 ``{p_value, test_statistic, best_strategy, k_strategies}``。
    """White's reality check: do any of K challengers beat the benchmark?

    Returns ``{p_value, test_statistic, best_strategy, k_strategies}``.
    """
    from ml4t.diagnostic.evaluation.stats import whites_reality_check

    bench = _coerce_returns(benchmark_returns)
    names = list(challenger_returns.keys())
    arrs: list[np.ndarray] = []
    keep_names: list[str] = []
    for n in names:
        a = _coerce_returns(challenger_returns[n])
        if a.size == bench.size and float(np.std(a, ddof=1)) > 1e-10:
            arrs.append(a)
            keep_names.append(n)
    if not arrs:
        return {}
    strategies = np.column_stack(arrs)
    rc = whites_reality_check(
        returns_benchmark=bench,
        returns_strategies=strategies,
        bootstrap_samples=n_bootstrap,
        block_size=block_size,
        random_state=seed,
    )
    best_idx = _leader_index(np.mean(strategies - bench.reshape(-1, 1), axis=0), keep_names)
    return {
        "reality_check_pvalue": float(rc.get("p_value", float("nan"))),
        "reality_check_statistic": float(rc.get("test_statistic", float("nan"))),
        "reality_check_best": keep_names[best_idx],
        "k_strategies": float(len(keep_names)),
    }


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _leader_index(scores: np.ndarray, names: Sequence[str]) -> int:
    # 中文说明
    # 返回最高得分的位置；若并列，在并列者中选哈希最小者的位置。
    #
    # ``argmax`` 返回**第一个**最大值，而“第一个”取决于调用方映射的构建顺序。对登记表中的组别名单，这就是 SQLite 行顺序，属于特定数据库文件的存储性质，而非策略结果本身的性质。登记内容相同但插入先后不同的两个读者，会得到不同的领先者；重建数据库之前和之后也可能出现同样差异。
    #
    # 这里的精确并列不是罕见巧合，而是数据构造本身可以造成的。如果同一模型的两项回测只在不影响收益的规格项上有别，例如一个从未触发的风险规则，或完整重现输入的一次重跑，就会记下逐位相同的收益与夏普。2026-09-07 对九个生产登记表实测：253 个组别中有 17 个第一名并列，其中 12 个需要靠并列决胜规则决定报告哪个哈希。
    #
    # 用哈希打破并列，因为它是唯一取决于结果而非存储方式的键，可保证相同登记内容在任意环境均给出同一答案。NaN 不会与任何值比较为相等，因此 NaN 得分不能进入并列集合。
    """The index of the highest score, and of the lowest hash among those that tie it.

    ``argmax`` returns the FIRST maximum, and "first" here is the order the caller's
    mapping happened to be built in - which is SQLite's row order for a cohort listing,
    a property of one database file rather than of the results. Two readers with the
    same registry content and different insert histories get different leaders, and so
    do the same rows before and after a rebuild.

    Exact ties are not exotic in this data; they are produced by construction. Two
    backtests of one model that differ only in a specification field the returns do not
    depend on - an overlay that never triggers, a re-run that reproduces its inputs -
    book identical return series and therefore identical Sharpes to the last bit.
    Measured 2026-09-07 across the nine production registries: 17 of 253 cohorts have a
    tied leader, and in 12 of them the tie decides which hash is reported.

    The hash is the tie-break because it is the only key that is a property of the result
    rather than of how it was stored, so the same registry content answers the same way
    everywhere. NaN never compares equal, so a NaN score cannot enter the tied set.
    """
    best = np.nanmax(scores)
    tied = [i for i in range(len(names)) if scores[i] == best]
    return min(tied, key=lambda i: names[i])


def _as_return_array(x: np.ndarray | pl.Series | pl.DataFrame) -> np.ndarray:
    # 中文说明
    # 将收益序列转为浮点数组，不丢弃行。
    #
    # 单独于 :func:`_coerce_returns` 提供此方法，因为配对比较必须在两侧序列上同时决定删除哪些行，见 :func:`joint_returns`。
    """The return series as a float array, with no row dropped.

    Separate from :func:`_coerce_returns` because a paired comparison has to decide which
    rows to drop over both series at once; see :func:`joint_returns`.
    """
    if isinstance(x, pl.DataFrame):
        for col in ("daily_return", "ret", "return", "value"):
            if col in x.columns:
                arr = x[col].to_numpy()
                break
        else:
            arr = x[x.columns[-1]].to_numpy()
    elif isinstance(x, pl.Series):
        arr = x.to_numpy()
    else:
        arr = np.asarray(x).flatten()
    return arr.astype(np.float64, copy=False)


def _coerce_returns(x: np.ndarray | pl.Series | pl.DataFrame) -> np.ndarray:
    arr = _as_return_array(x)
    arr = arr[np.isfinite(arr)]
    # 引擎模式生成的 parquet 文件通常含有前导零收益行，对应首个信号出现前的行情柱。将这些行计入样本会低估方差、高估有效样本量，从而放大不确定性。〔译注：原文此处用 dilates（放大），但按其列出的机制，较低的估计方差和较大的估计有效样本量通常会使估计标准误偏小。〕
    if arr.size > 0:
        nonzero = np.flatnonzero(arr != 0.0)
        if nonzero.size > 0:
            arr = arr[nonzero[0] :]
    return arr


def _to_float(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(f):
        return float("nan")
    return f


def load_daily_returns(case_study: str, backtest_hash: str) -> np.ndarray | None:
    # 中文说明
    # 按回测哈希读取已保存的日收益，若缺失则返回 None。
    """Load persisted daily returns for a backtest hash; None if missing."""
    from utils.paths import get_case_study_dir

    path = (
        get_case_study_dir(case_study)
        / "run_log"
        / "backtest"
        / backtest_hash
        / "daily_returns.parquet"
    )
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    return _coerce_returns(df)


def _normalized_timestamp(dtype) -> pl.Expr:
    # 中文说明
    # 返回将日收益表的 ``timestamp`` 转为不带时区的 ``Datetime("us")`` 的表达式。
    #
    # 不同阶段、不同案例的日收益 parquet 对该列采用的类型不一致：月度再平衡汇总使用 ``Date``，某些引擎使用 ``Datetime[ms]``，另一些使用 ``Datetime[us]``。Polars 拒绝跨这些类型连接或比较，因此并排处理两个数据框之前必须统一类型。
    #
    # 该转换此前只写在 :func:`_align_variants_on_timestamp` 内，调用者自行连接两个数据框时会得到原始类型并触发比较错误。统一定义转换，并在加载每张表时执行，才能让所有调用者得到相同的保障。
    """Return an expression casting a daily-returns ``timestamp`` to ``Datetime("us")``, tz-naive.

    Daily-returns parquets across stages and case studies write this column with inconsistent
    dtypes - ``Date`` for monthly-rebalance aggregations, ``Datetime[ms]`` for some engine paths,
    ``Datetime[us]`` for others. Polars refuses to join or compare across them, so anything that
    puts two of these frames side by side has to normalize first.

    This lived only inside :func:`_align_variants_on_timestamp`, which meant a caller that joined
    two frames itself got the raw dtypes and a comparison error. Defining it once and applying it
    where the frame is loaded is what makes every caller safe rather than only that one.
    """
    expr = pl.col("timestamp")
    if dtype == pl.Date:
        return expr.cast(pl.Datetime("us"))
    if isinstance(dtype, pl.Datetime):
        if getattr(dtype, "time_zone", None) is not None:
            expr = expr.dt.replace_time_zone(None)
        if getattr(dtype, "time_unit", "us") != "us":
            expr = expr.cast(pl.Datetime("us"))
    return expr


def load_daily_returns_with_timestamp(case_study: str, backtest_hash: str) -> pl.DataFrame | None:
    # 中文说明
    # 将已保存的日收益加载为含 (timestamp, ret) 的数据框。
    #
    # 计算组别选择统计、将 ``correlation_method`` 传给 :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio` 时，需要各变体在相同 N 个日期上的 N×K 矩阵。此函数保留时间戳，便于调用者先进行内连接再堆叠。
    #
    # 若 parquet 缺失，返回 ``None``。与 :func:`load_daily_returns` 不同，这里不删除前导零行，只有完成跨变体对齐后才删除，否则各变体会落在不同的日期窗口上。
    """Load persisted daily returns as a (timestamp, ret) frame.

    Cohort selection statistics that pass ``correlation_method`` to
    :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio` need
    an equal-length N×K matrix across variants; this helper preserves the
    timestamp so the caller can inner-join on it before stacking.

    Returns ``None`` if the parquet is missing. Unlike :func:`load_daily_returns`,
    leading zero rows are NOT stripped here — that strip happens after
    cross-variant alignment (otherwise variants land on different windows).
    """
    from utils.paths import get_case_study_dir

    path = (
        get_case_study_dir(case_study)
        / "run_log"
        / "backtest"
        / backtest_hash
        / "daily_returns.parquet"
    )
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    ret_col = next(
        (c for c in ("daily_return", "ret", "return", "value") if c in df.columns),
        df.columns[-1],
    )
    if "timestamp" not in df.columns:
        return None
    return df.select(
        _normalized_timestamp(df.schema["timestamp"]).alias("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    ).drop_nulls()


def stored_cohort_members(members_json: str | None) -> list[str] | None:
    # 中文说明
    # 已保存的 ``cohort_metrics`` 行所声称的修正计算涵盖的成员。
    #
    # 如果该行写于保存成员名单之前，返回 ``None``。这与组别本身为空不同：前者根本无法验证，后者则可直接验证。2026-09-07 的各登记表中，每条 ``cohort_metrics`` 行都处于前一种状态，五份登记表共 109 行。
    """The members a stored ``cohort_metrics`` row says its correction covers.

    ``None`` for a row written before the members were persisted, which is a different
    state from a cohort that is empty: the first cannot be verified at all, the second
    verifies trivially. Every ``cohort_metrics`` row in the fleet on 2026-09-07 - 109 of
    them across five registries - was in the first state.
    """
    if members_json is None:
        return None
    members = json.loads(members_json)
    return sorted(str(member) for member in members)


def cohort_membership_diff(
    stored: Iterable[str], in_hand: Iterable[str]
) -> tuple[list[str], list[str]]:
    # 中文说明
    # 比较已存行覆盖的成员与手头组别，返回 ``(missing, extra)``。
    #
    # ``missing`` 是存储行已覆盖、但读者组装的组别中缺少的成员；``extra`` 是读者组装时有、已存修正却未涵盖的成员。两张清单都为空，表示已存修正确实针对这一整个组别。
    #
    # 摘要值比较做不到这一步。两个同样大小的组别只要互换一名成员，摘要就不同而 ``k_variants`` 仍相同。比较摘要只能证实存在差异，不能揭示差异在哪里；调换成员与变更选择规则，看起来都是摘要值变了。
    """``(missing, extra)`` between the members a stored row covers and a cohort in hand.

    ``missing`` is stored and absent from the cohort the reader assembled; ``extra`` is
    assembled and not covered by the correction. Empty lists mean the stored correction is
    about exactly this cohort.

    This is what a digest comparison cannot do. Two cohorts of the same size with one
    member swapped have different digests and the same ``k_variants``, so the digest
    establishes that they differ and says nothing about how - a swapped member and a
    changed selection rule look identical through it.
    """
    stored_set = {str(member) for member in stored}
    in_hand_set = {str(member) for member in in_hand}
    return sorted(stored_set - in_hand_set), sorted(in_hand_set - stored_set)


def _align_variants_on_timestamp(
    returns_by_hash: dict[str, pl.DataFrame],
) -> tuple[np.ndarray, list[str]] | None:
    # 中文说明
    # 按时间戳对各哈希的收益表做内连接，返回（T×K 矩阵，哈希列表）。
    #
    # 删除对齐后有效观测过少的变体。若剩余变体不足 2 个或时间戳不足 4 个，返回 ``None``。
    #
    # 先对每张表使用 :func:`_normalized_timestamp` 统一类型，再连接；否则 Polars 无法对这些 parquet 中不同类型的时间戳做内连接。
    """Inner-join per-hash return frames on timestamp; return (T×K matrix, hashes).

    Variants with too-few observations after alignment are dropped. Returns
    ``None`` if fewer than 2 variants survive or fewer than 4 timestamps remain.

    Every frame is normalized through :func:`_normalized_timestamp` before joining, because
    the polars inner-join refuses to match across the dtypes these parquets carry.
    """
    frames: dict[str, pl.DataFrame] = {}
    for name, frame in returns_by_hash.items():
        if frame is None or frame.is_empty():
            continue
        if "timestamp" not in frame.columns or "ret" not in frame.columns:
            continue
        # 加载器已统一类型，这里仍重复调用同一个辅助函数，因为 `returns_by_hash` 中可能包含调用者自己构造的数据框。共用一个实现可避免两处规则产生偏差。
        ts_expr = _normalized_timestamp(frame.schema["timestamp"])
        frames[name] = frame.select(
            ts_expr.alias("timestamp"),
            pl.col("ret").cast(pl.Float64).alias(name),
        )
    if len(frames) < 2:
        return None
    names = list(frames.keys())
    joined = frames[names[0]]
    for name in names[1:]:
        joined = joined.join(frames[name], on="timestamp", how="inner")
    if joined.height < 4:
        return None
    matrix = joined.select(names).to_numpy().astype(np.float64, copy=False)
    finite_rows = np.isfinite(matrix).all(axis=1)
    matrix = matrix[finite_rows]
    if matrix.shape[0] < 4:
        return None
    return matrix, names


def _distinct_trials(
    matrix: np.ndarray, names: list[str], *, keep: int
) -> tuple[np.ndarray, list[str]]:
    # 中文说明
    # 将结果序列相同的列归并，每组只算一次试验。
    #
    # 若正则化网格延伸到惩罚几乎不起约束作用的范围，就会提交多个配置却得到同一个结果。在 ``nasdaq100_microstructure``/``fwd_dir_15m`` 上，C=10 与 C=100 的 L1 逻辑回归，其对数损失精确到小数点后六位都相同，稀疏度也逐个系数吻合（198 个中 195 个非零）。liblinear 和 saga 两个求解器各自都得到同样结论：当 C >= 10，惩罚已几乎不起约束，再弱化十倍也没有改变拟合模型。但每个配置仍占据一行训练记录、一个预测集和一项回测。
    #
    # 多重检验修正关心的是，选择流程有多少次机会凭运气碰到高夏普。某配置若只复现另一个配置的收益序列，便没有增加机会。若仍计入，会夸大 K，从而高估一组无技能策略碰巧达到的预期最大夏普，低估折减后的夏普。
    #
    # 相等要求逐位完全相同，无需容差。收敛到同一模型的两个配置会给出完全相同的预测及收益。2026-09-07 对所有登记表作只读检查，15152 项登记回测中有 375 项完全复现了同一 ``(stage, label)`` 内的另一项结果；最大重复组有六项，在 sp500_equity_option_analytics 和 us_firm_characteristics 上从 ``ols`` 到 ``ridge_a10.0``。先舍入到十二位小数再比较，仍恰好找到 375 项，所以增加容差只会放宽规则，不会发现其他重复。若两条序列仅在零值的符号位不同，仍保留为两条；这样可能多算了一次并不独立的试验。
    #
    # ``keep`` 指定组内必须留下的代表列，即组别领先者，以确保所有修正统计量都对应调用者实际报告的行。返回归并后的矩阵及列名，组别按首次出现的顺序排列。
    """Collapse columns carrying the same result series into one trial each.

    A regularisation grid that runs past the point where the penalty stops binding
    submits several configurations and produces one result. On
    ``nasdaq100_microstructure``/``fwd_dir_15m``, L1 logistic at C=10 and C=100 agree to
    six decimals in log loss and to the coefficient in sparsity (195 of 198 non-zero),
    under liblinear and saga independently: at C >= 10 the penalty is barely binding and
    a further tenfold weakening changes the fitted model not at all. Each configuration
    still occupies a training row, a prediction set and a backtest.

    The multiple-testing adjustment asks how many chances the selection had to find a
    high Sharpe by luck. A configuration that reproduces another one's series supplies no
    chance, so counting it inflates K, inflates the expected maximum a zero-skill cohort
    would reach, and understates the deflated Sharpe underneath.

    Equality is exact and needs no tolerance: two configurations that converged to the
    same fitted model emit the same predictions and so the same returns, bit for bit. A
    read-only scan of the fleet on 2026-09-07 found 375 of 15152 registered backtests
    reproducing another one in the same ``(stage, label)``, in runs of up to six (``ols``
    through ``ridge_a10.0`` on sp500_equity_option_analytics and us_firm_characteristics);
    rounding to twelve decimals first found exactly the same 375, so a tolerance would
    widen the rule without finding anything. Two series that differ only in the sign of a
    zero are left as two, which errs toward counting a trial that is not one.

    ``keep`` is the column that must survive as its group's representative — the cohort
    leader, so every adjusted statistic still refers to the row the caller reports.
    Returns the collapsed matrix and its names, in first-seen group order.
    """
    groups: dict[bytes, list[int]] = {}
    for column in range(matrix.shape[1]):
        key = np.ascontiguousarray(matrix[:, column]).tobytes()
        groups.setdefault(key, []).append(column)
    representatives = [keep if keep in members else members[0] for members in groups.values()]
    return matrix[:, representatives], [names[column] for column in representatives]


def cohort_member_digest(hashes: Iterable[str]) -> str:
    # 中文说明
    # 按成员而非成员数量识别一个组别。
    #
    # 与顺序无关，因此摘要不依赖调用者碰巧采用的组装顺序；重复项合并，一个哈希只区分是否属于该组别。
    """Identify a cohort by its members rather than by how many it has.

    Order-independent, so the digest does not depend on how the caller happened to
    assemble the cohort, and duplicates collapse - a hash is in the cohort or it is not.
    """
    unique = sorted(set(str(h) for h in hashes))
    return hashlib.sha256("\n".join(unique).encode()).hexdigest()


def compute_cohort_metrics(
    returns_by_hash: dict[str, pl.DataFrame],
    *,
    periods_per_year: int,
    baseline_returns: pl.DataFrame | np.ndarray | None = None,
    fold_returns_by_hash: dict[str, np.ndarray] | None = None,
    rademacher_n_simulations: int = 2000,
    rademacher_seed: int = 0,
) -> dict[str, Any]:
    # 中文说明
    # 为一组变体计算全套组别选择偏差指标。
    #
    # 返回与 ``cohort_metrics`` 表模式一致的扁平字典，省去由调用者添加的标识列 ``cohort_type / stage / label / family``。若对齐失败或保留下来的变体过少，返回空字典。
    #
    # 输出的 ``leader_hash`` 是 ``returns_by_hash`` 字典的一个键，约定要求这些键**就是**下游各处用作自然标识的 ``backtest_runs.backtest_hash`` 字符串。``cohort_metrics`` 表有 ``leader_hash REFERENCES backtest_runs(backtest_hash) NOT NULL`` 外键，所以若传入的键不是哈希，例如自拟变体名或模型族标签，插入时会违反外键约束。调用者用 ``load_daily_returns_with_timestamp(case_study, hash)`` 构造字典，并以回测哈希为键，不要改用模型族或方法名。
    #
    # 以下各估计器依据组别产生的*不同结果*，而非提交的配置数。正则化惩罚失去约束后，网格可以提交多个配置却只生成一条序列，每项配置照样占用训练行、预测集与回测记录。但修正所关心的是有多少次凭运气取得高夏普的机会，重复结果不会带来新的机会。``k_variants`` 记录这个数量，因为笔记本在折减夏普旁打印的 K 应当就是实际用于折减的 K。``k_variants_submitted`` 记录配置数，``member_digest`` 仍覆盖所有已对齐成员。见 :func:`_distinct_trials`。
    #
    # 估计方法
    # ----------
    # - 通过 :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio` 计算基于原始 K 的 DSR，不做相关性修正。
    # - 基于 MP-K 的 DSR（``correlation_method="marchenko_pastur"``）。
    # - 基于 ER-K 的 DSR（``correlation_method="effective_rank"``）。
    # - Rademacher 调整夏普（RAS），给出领先者夏普的下界。
    # - 相对 ``baseline_returns`` 的 White 现实检验（可选）。
    # - 以 ``fold_returns_by_hash`` 计算回测过拟合概率（CSCV，可选）：各折夏普矩阵遍历全部 C(S, S/2) 种样本内/样本外半折划分，再由库函数 :func:`compute_pbo` 对样本内和样本外平均夏普矩阵进行计算。
    #
    # 参数
    # ----------
    # returns_by_hash
    #     映射 ``backtest_hash → pl.DataFrame[timestamp, ret]``，使用 :func:`load_daily_returns_with_timestamp`。字典键必须是已登记的 ``backtest_runs.backtest_hash`` 值，见上方接口约定。
    # periods_per_year
    #     年化因子，使用 :func:`periods_per_year_from_setup`。
    # baseline_returns
    #     若提供，将用作现实检验基准。可用与各变体相同布局的数据框，也可用已对齐到各变体共同日期交集的 NumPy 收益数组。
    # fold_returns_by_hash
    #     映射 ``backtest_hash → per-fold Sharpe ratios (1D)``。所有变体的折数必须相同；未提供则跳过。
    """Compute the full cohort selection-bias bundle for a set of variants.

    Returns a flat dict matching the ``cohort_metrics`` table schema (minus
    identity columns ``cohort_type / stage / label / family``, which the
    caller adds). Empty dict if alignment fails or too few variants survive.

    The ``leader_hash`` value emitted in the result is one of the dict keys
    of ``returns_by_hash`` — the contract is that those keys ARE the
    ``backtest_runs.backtest_hash`` strings used as the natural identifier
    everywhere downstream. The ``cohort_metrics`` table has a
    ``leader_hash REFERENCES backtest_runs(backtest_hash) NOT NULL`` FK,
    so passing non-hash dict keys (synthetic variant names, family labels,
    …) will fail at insert with a foreign-key violation. Callers compose
    the dict from ``load_daily_returns_with_timestamp(case_study, hash)``
    keyed on the backtest hash — do not key on family/method names.

    Every estimator below runs on the cohort's *distinct results*, not on the
    configurations submitted: a regularisation grid that runs past the point where the
    penalty stops binding hands in several configurations and produces one series, and
    each of those occupies a training row, a prediction set and a backtest. The
    correction is for how many chances the selection had to find a high Sharpe by luck,
    and a repeat supplies none. ``k_variants`` is that count, because it is the K a
    notebook prints beside a deflated Sharpe and it has to be the K that deflated it;
    ``k_variants_submitted`` records the configurations, and ``member_digest`` still
    covers every aligned member. See :func:`_distinct_trials`.

    Estimators
    ----------
    - Raw-K DSR (no correlation adjustment) via
      :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio`.
    - MP-K DSR (``correlation_method="marchenko_pastur"``).
    - ER-K DSR (``correlation_method="effective_rank"``).
    - Rademacher Adjusted Sharpe (RAS) — lower bound on leader Sharpe.
    - White's Reality Check vs ``baseline_returns`` (optional).
    - Probability of Backtest Overfitting (CSCV) on
      ``fold_returns_by_hash`` (optional). The per-fold Sharpe matrix is
      partitioned into all C(S, S/2) IS/OOS half-fold combinations; the
      library's :func:`compute_pbo` then operates on the IS / OOS mean
      Sharpe matrices.

    Parameters
    ----------
    returns_by_hash
        Mapping ``backtest_hash → pl.DataFrame[timestamp, ret]`` (use
        :func:`load_daily_returns_with_timestamp`). Dict keys MUST be
        registered ``backtest_runs.backtest_hash`` values — see contract
        note above.
    periods_per_year
        Annualization factor (use :func:`periods_per_year_from_setup`).
    baseline_returns
        If provided, used as Reality Check benchmark. Same frame layout
        as a variant, or a numpy array of returns aligned to the variant
        intersection.
    fold_returns_by_hash
        Mapping ``backtest_hash → per-fold Sharpe ratios (1D)``. All
        variants must share fold cardinality. Skipped if not provided.
    """
    from ml4t.diagnostic.evaluation.stats import (
        RASResult,
        compute_min_trl,
        deflated_sharpe_ratio,
        effective_number_of_trials,
        rademacher_complexity,
        ras_sharpe_adjustment,
    )

    aligned = _align_variants_on_timestamp(returns_by_hash)
    if aligned is None:
        return {}
    matrix, names = aligned
    n_periods, k_variants = matrix.shape
    if k_variants < 2:
        return {}

    sharpes = _sharpe_per_column(matrix, periods_per_year)
    if np.all(np.isnan(sharpes)):
        return {}
    leader_idx = _leader_index(sharpes, names)
    leader_hash = names[leader_idx]
    leader_arr = matrix[:, leader_idx]

    # 下文的每项选择偏差修正都使用去重后的结果序列。参数网格达到饱和时，提交的多个配置会产生同一条序列，而修正要考虑的是选择过程中有多少次机会碰巧得到高夏普比率。`k_variants` 和 `member_digest` 仍用于描述组别的成员构成，读者据此核对已保存的修正是否适用于手头的组别。
    trial_matrix, trial_names = _distinct_trials(matrix, names, keep=leader_idx)
    k_trials = trial_matrix.shape[1]
    if k_trials < 2:
        # 将上方 `k_variants < 2` 的检查应用于组别真正尝试过的结果数。如果所有配置只产生同一条序列，就没有发生选择，也没有需要计算或报告的修正。缺少检查会留下半行结果：在 K=1 时得到的 `dsr_raw` 其实是未经折减的夏普，旁边的 MP 和 ER 两列却为空，因为它们的估计器拒绝单独一项策略。读者容易把第一项误当作已修正的数值。
        return {}
    trial_leader_idx = trial_names.index(leader_hash)
    trial_sharpes = _sharpe_per_column(trial_matrix, periods_per_year)

    out: dict[str, Any] = {
        "leader_hash": leader_hash,
        # 以下各项修正实际面对的试验数，这也是折减夏普旁应显示的 K。只有当多个配置产生相同序列时，它才会小于成员数；见 `_distinct_trials`。
        "k_variants": int(k_trials),
        # 组别包含的配置数。只有网格发生饱和时才会大于 `k_variants`，两者一起报告就能说明重复程度有多大。
        "k_variants_submitted": int(k_variants),
        # `names` 指下文实际用于计算修正的组别，已排除对齐失败的成员。摘要可以低成本地识别它，但读者实际核查的是成员名单。摘要是单向的，若只有摘要，验证就得重跑最初写入时采用的每条选择规则。这里两项都来自 `names`，避免描述不同的组别。
        "member_digest": cohort_member_digest(names),
        "members_json": json.dumps(sorted(names)),
        "periods_per_year": float(periods_per_year),
        "leader_sharpe": float(sharpes[leader_idx]),
    }

    # 分别精确捕获各估计器的失败，并通过警告报告。这样库接口变化或输入退化会显式产生一行诊断，不会只在登记表留下无说明的 NULL。
    _ESTIMATOR_ERRORS = (ValueError, TypeError, np.linalg.LinAlgError, ZeroDivisionError)

    # 领先者的索提诺比率与 MinTRL
    try:
        out["leader_sortino"] = float(_sortino(leader_arr, periods_per_year))
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"leader_sortino failed for {leader_hash}: {exc}", stacklevel=2)
        out["leader_sortino"] = None
    try:
        mtrl = compute_min_trl(leader_arr, periods_per_year=periods_per_year)
        out["leader_min_trl"] = float(mtrl.min_trl)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"leader_min_trl failed for {leader_hash}: {exc}", stacklevel=2)
        out["leader_min_trl"] = None

    # MP 和 ER 法估计的有效试验次数
    try:
        et_mp = effective_number_of_trials(trial_matrix, method="marchenko_pastur")
        out["n_trials_effective_mp"] = float(et_mp.k_eff)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"n_trials_effective_mp failed for {leader_hash}: {exc}", stacklevel=2)
        out["n_trials_effective_mp"] = None
    try:
        et_er = effective_number_of_trials(trial_matrix, method="effective_rank")
        out["n_trials_effective_er"] = float(et_er.k_eff)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"n_trials_effective_er failed for {leader_hash}: {exc}", stacklevel=2)
        out["n_trials_effective_er"] = None

    # 分别调用三次计算原始、MP 和 ER 的 DSR；库会按各方法正确处理 K
    arr_list = [trial_matrix[:, i] for i in range(k_trials)]
    methods: tuple[
        tuple[str, Literal["marchenko_pastur", "effective_rank"] | None],
        ...,
    ] = (
        ("raw", None),
        ("mp", "marchenko_pastur"),
        ("er", "effective_rank"),
    )
    for suffix, method in methods:
        try:
            if method is not None:
                dsr = deflated_sharpe_ratio(
                    trial_matrix,
                    periods_per_year=periods_per_year,
                    correlation_method=method,
                )
            else:
                dsr = deflated_sharpe_ratio(arr_list, periods_per_year=periods_per_year)
            out[f"dsr_{suffix}"] = float(dsr.deflated_sharpe)
            out[f"dsr_{suffix}_pvalue"] = float(dsr.p_value)
            out[f"expected_max_sharpe_{suffix}"] = float(dsr.expected_max_sharpe)
            out[f"min_trl_periods_{suffix}"] = float(dsr.min_trl)
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"dsr_{suffix} failed for {leader_hash}: {exc}", stacklevel=2)
            out[f"dsr_{suffix}"] = None
            out[f"dsr_{suffix}_pvalue"] = None
            out[f"expected_max_sharpe_{suffix}"] = None
            out[f"min_trl_periods_{suffix}"] = None

    # RAS，即 Rademacher 调整后领先者夏普的下界。该界（Paleologo 2024，步骤 8.2）适用于将收益缩放至单位方差后得到的每期夏普；复杂度也必须在同一缩放后的收益上测量，惩罚项以每期为单位。先减去这些每期惩罚，再年化领先者的下界，做法与 16_strategy_simulation/13_ras_protocol 相同。
    try:
        sigma = trial_matrix.std(axis=0, ddof=1)
        # 平坦试验贡献全零序列：夏普为 0，对上确界无贡献。
        standardized = np.divide(
            trial_matrix,
            sigma,
            out=np.zeros_like(trial_matrix, dtype=float),
            where=sigma > 1e-12,
        )
        complexity = rademacher_complexity(
            standardized,
            n_simulations=rademacher_n_simulations,
            random_state=rademacher_seed,
        )
        ras_result = cast(
            RASResult,
            ras_sharpe_adjustment(
                standardized.mean(axis=0),
                complexity=complexity,
                n_samples=n_periods,
                n_strategies=k_trials,
                return_result=True,
            ),
        )
        out["ras_complexity"] = float(complexity)
        out["ras_n_strategies"] = float(k_trials)
        out["ras_leader"] = float(
            ras_result.adjusted_values[trial_leader_idx] * np.sqrt(periods_per_year)
        )
        # RASResult 报告的是修正值，没有 p 值可供展示。
        out["ras_pvalue"] = None
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"ras_sharpe_adjustment failed for {leader_hash}: {exc}", stacklevel=2)
        out["ras_complexity"] = None
        out["ras_n_strategies"] = float(k_trials)
        out["ras_leader"] = None
        out["ras_pvalue"] = None

    # 相对基准执行现实检验（可选）。compute_reality_check 已在同一模块上方定义，无需从本模块再次导入。
    out["reality_check_pvalue"] = None
    out["reality_check_statistic"] = None
    out["reality_check_k"] = None
    if baseline_returns is not None:
        try:
            challenger_returns = {name: trial_matrix[:, i] for i, name in enumerate(trial_names)}
            rc = compute_reality_check(challenger_returns, baseline_returns)
            if rc:
                out["reality_check_pvalue"] = float(rc.get("reality_check_pvalue", float("nan")))
                out["reality_check_statistic"] = float(
                    rc.get("reality_check_statistic", float("nan"))
                )
                out["reality_check_k"] = float(rc.get("k_strategies", k_trials))
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"reality_check failed for {leader_hash}: {exc}", stacklevel=2)

    # PBO：对各折夏普矩阵执行 CSCV（可选）。库的 compute_pbo 需要一对形状为 (n_combinations, K) 的样本内/样本外夏普矩阵。当手上只有样本外各折矩阵时，在这里构造 CSCV 划分：每次把全部折均分为样本内和样本外两半，样本内行取所分配各折的平均夏普，样本外行则对补集各折取平均。
    out["pbo"] = None
    out["pbo_n_combinations"] = None
    out["pbo_median_oos_rank"] = None
    out["pbo_mean_degradation"] = None
    out["pbo_n_folds"] = None
    if fold_returns_by_hash is not None:
        try:
            from ml4t.diagnostic.evaluation.stats import compute_pbo

            fold_names = [n for n in trial_names if n in fold_returns_by_hash]
            if len(fold_names) >= 2:
                fold_sharpes = np.array(
                    [fold_returns_by_hash[n] for n in fold_names], dtype=np.float64
                ).T  # 形状为 (n_folds, K)
                n_folds = fold_sharpes.shape[0]
                if fold_sharpes.ndim == 2 and n_folds >= 2:
                    is_perf, oos_perf = _cscv_split_pairs(fold_sharpes)
                    if is_perf.shape[0] >= 1:
                        pbo_result = compute_pbo(is_perf, oos_perf)
                        out["pbo"] = float(pbo_result.pbo)
                        out["pbo_n_combinations"] = float(pbo_result.n_combinations)
                        out["pbo_median_oos_rank"] = float(pbo_result.is_best_rank_oos_median)
                        out["pbo_mean_degradation"] = float(pbo_result.degradation_mean)
                        out["pbo_n_folds"] = float(n_folds)
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"pbo failed for {leader_hash}: {exc}", stacklevel=2)

    return out


def _cscv_split_pairs(
    fold_sharpes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 从形状为 (n_folds, K) 的输入构建 CSCV 的样本内（IS）与样本外（OOS）夏普矩阵。
    #
    # 枚举全部 ``C(n_folds, n_folds // 2)`` 种样本内折选法，以各自补集作配对。每次划分，样本内行取样本内各折的平均夏普，样本外行取补集均值。返回两个形状均为 ``(n_combinations, K)`` 的数组，可传给 :func:`ml4t.diagnostic.evaluation.stats.compute_pbo`。
    #
    # 划分大小：
    #
    # - 当 ``n_folds`` 为偶数，IS 与 OOS 各含 ``n_folds // 2`` 折，构成标准的 CSCV 对半划分。
    # - 当 ``n_folds`` 为奇数，IS 含 ``n_folds // 2`` 折，OOS 含 ``n_folds - n_folds // 2`` 折（多一折），并非严格对称。PBO 仍表示样本内最优变体在样本外不及中位数的过拟合概率；不过 OOS 对更多折取了平均，抽样方差低于 IS。要求严格均衡的调用方可先删去一折再调用。
    #
    # 若为 ``n_folds=1``，返回空数组，因为 PBO 无定义。
    """Build (IS, OOS) Sharpe matrices for CSCV from an (n_folds, K) input.

    Enumerates every ``C(n_folds, n_folds // 2)`` IS-side choice and pairs
    it with its complement. For each split, the IS row is the mean Sharpe
    across the IS folds and the OOS row is the mean across the complement.
    Returns two arrays each of shape ``(n_combinations, K)`` suitable for
    :func:`ml4t.diagnostic.evaluation.stats.compute_pbo`.

    Partition sizes:

    - Even ``n_folds``: IS and OOS both have ``n_folds // 2`` folds — the
      canonical CSCV setup with balanced halves.
    - Odd ``n_folds``: IS has ``n_folds // 2`` folds and OOS has
      ``n_folds - n_folds // 2`` (one more) — the partition is *not*
      balanced. PBO interpretation still holds (overfitting probability
      that the IS-best variant underperforms OOS-median) but the OOS
      half averages more folds, so it has lower sampling variance than
      the IS half. Callers preferring strictly balanced halves should
      drop one fold before calling.

    For ``n_folds=1`` returns empty arrays — PBO is not defined.
    """
    n_folds, _ = fold_sharpes.shape
    if n_folds < 2:
        return np.empty((0, fold_sharpes.shape[1])), np.empty((0, fold_sharpes.shape[1]))
    half = n_folds // 2
    fold_ids = np.arange(n_folds)
    is_rows = []
    oos_rows = []
    for is_idx in combinations(fold_ids, half):
        is_mask = np.zeros(n_folds, dtype=bool)
        is_mask[list(is_idx)] = True
        is_rows.append(fold_sharpes[is_mask].mean(axis=0))
        oos_rows.append(fold_sharpes[~is_mask].mean(axis=0))
    return np.asarray(is_rows), np.asarray(oos_rows)


def _sharpe_per_column(matrix: np.ndarray, periods_per_year: float) -> np.ndarray:
    # 中文说明
    # 对形状为 (n_periods, k_variants) 的矩阵逐列计算年化夏普。
    """Annualized Sharpe per column of an (n_periods, k_variants) matrix."""
    mu = matrix.mean(axis=0)
    sigma = matrix.std(axis=0, ddof=1)
    sigma = np.where(sigma > 1e-12, sigma, np.nan)
    return mu / sigma * np.sqrt(periods_per_year)


def _sortino(arr: np.ndarray, periods_per_year: float) -> float:
    # 中文说明
    # 为组别领先者计算与 `_sample_stats` 报告口径相同的索提诺比率。
    #
    # 本文件以前有三种下行偏差：对所有时期计算短缺幅度；只用负收益计算均方根；只用负收益计算围绕其自身均值的标准差。只有第一种与引擎写入 `backtest_metrics.sortino` 的索提诺定义相同，因此若用另外两种方式计算 `leader_sortino`，就无法与旁边一起展示的指标比较。
    """The same Sortino ratio `_sample_stats` reports, for a cohort leader.

    This file held three downside deviations: the shortfall over all periods, the root
    mean square of the negative returns alone, and their standard deviation about their
    own mean. Only the first is the Sortino ratio the engine writes to
    `backtest_metrics.sortino`, so a `leader_sortino` computed either other way was not
    comparable to the numbers it was being read beside.
    """
    if arr.size < 2:
        return float("nan")
    mu = float(np.mean(arr))
    dsd = float(np.sqrt(np.mean(np.minimum(arr, 0.0) ** 2)))
    if dsd <= 1e-12:
        return float("nan")
    return mu / dsd * float(np.sqrt(periods_per_year))


__all__ = [
    "STAGE_BASELINE",
    "STAGE_CARRIER_BLOCK",
    "carried_blocks",
    "STAGE_SEQUENCE",
    "descends_from",
    "SIGNAL_BASELINE_BY_CASE_STUDY",
    "resolve_block_length",
    "compute_backtest_uncertainty",
    "compute_paired_uncertainty",
    "compute_independent_diff_uncertainty",
    "compute_selection_adjustment",
    "compute_cohort_metrics",
    "PER_PERIOD_SHARPE_FIELDS",
    "annualize_per_period_sharpe_fields",
    "load_daily_returns_with_timestamp",
    "compute_reality_check",
    "load_daily_returns",
]
