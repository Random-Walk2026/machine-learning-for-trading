# 中文说明
# 回测执行核心：优先使用引擎，演示与参数扫描笔记本共用。
#
# 本模块提供统一的 ``run_backtest()`` 函数，负责：
#
# 1. 按 strategy_spec["signal"] 将预测转换为目标权重。
# 2. 分派到事件驱动引擎或向量化路径。
# 3. 根据需要将结果登记到 registry.db。
# 4. 返回统一的结果对象。
#
# 必须保持的约定是，**扫描与演示笔记本调用同一函数**。不能专门为扫描另写一套向量化实现。
#
# 用法示例::
#
#     from case_studies.utils.backtest_runner import run_backtest
#
#     result = run_backtest(
#         case_study="etfs",
#         prediction_hash="abc123",
#         strategy_spec=spec,
#         prices=prices,
#         predictions=predictions,
#     )
"""Core backtest execution — engine-first, used by BOTH demo and sweep notebooks.

This module provides a single ``run_backtest()`` function that:
1. Converts predictions to target weights via strategy_spec["signal"]
2. Dispatches to engine or vectorized path
3. Optionally registers the result in registry.db
4. Returns a unified result object

The key invariant is that **sweep notebooks call the same function as demo
notebooks**. There is no separate vectorized reimplementation for sweeps.

Usage::

    from case_studies.utils.backtest_runner import run_backtest

    result = run_backtest(
        case_study="etfs",
        prediction_hash="abc123",
        strategy_spec=spec,
        prices=prices,
        predictions=predictions,
    )
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from case_studies.utils.backtest_loaders import (
    declared_rebalance_step,
    get_backtest_config,
)
from case_studies.utils.backtest_presets import (
    apply_calendar_session_enforcement,
    ensure_backtest_spec,
    is_backtest_spec,
    runtime_backtest_config,
    strategy_view,
)
from case_studies.utils.signals import build_target_weights_from_config
from case_studies.utils.warning_policy import warn_the_reader

# ---------------------------------------------------------------------------
# 夏普比率年化所用的每年期数
# ---------------------------------------------------------------------------

# 注意：这里曾有一张 `cadence -> periods_per_year` 对照表。它错误假定每个收益观测就是一个调仓周期；只要策略调仓慢于按日盯市，这个假设就不成立。sp500_options 虽每周分批开仓，nasdaq100_microstructure 虽用日内信号，两者实际收益网格均为每年 252 期；etfs 虽按月调仓，也为每年 252 期。应使用下方 `resolve_periods_per_year`，读取声明的 `evaluation.periods_per_year`，再与实际网格核对。


def observed_periods_per_year(daily_returns) -> float:
    # 中文说明
    # 测量收益数据框的抽样频率；无法测量时返回 0.0。
    #
    # 行数除以总历时衡量的是整个窗口被数据覆盖得有多密。日度序列若中间缺了半年，可能因此被误读为每周两次。年化真正需要的是相邻观测之间的典型间隔，因此按典型间隔测量频率，同时从计数和跨度中剔除远长于典型值的空档。
    #
    # 工作日网格内，通常的间隔为一天，跨周末为三天，二者都保留，得到每年接近 252 期。每五个交易日抽取一次的网格，间隔通常约七天，得到每年接近 52 期。退市或停市形成的长缺口直接从跨度中剔除，避免把频率拉低。
    """Sampling rate of a return frame, or 0.0 if it cannot be measured.

    Rows divided by elapsed span would answer a different question - how densely
    the frame covers its own window - and would read a daily series with a
    six-month hole in it as a twice-weekly one. What the annualization needs is
    the spacing between consecutive observations, so the rate is measured over
    the intervals that are typical of the series and gaps far longer than the
    typical spacing are dropped from both the count and the span.

    A weekday grid has intervals of one day and three across a weekend, both
    within the cut, and comes out near 252. A grid thinned to every fifth
    session has intervals near seven days throughout and comes out near 52. A
    delisting hole or a suspended market drops out of the span instead of
    dragging the rate down with it.
    """
    n = len(daily_returns)
    if n <= 2:
        return 0.0
    all_ts = daily_returns["timestamp"].unique().sort()
    # `total_seconds()` 返回整秒，不足一秒的间隔会截断为 0，继而被下面的过滤删除。当前安全是因为实际网格最细也只有分钟级，最短有效间隔为 60 秒，而不是因为秒这个单位天然合适。若将来出现更高频的秒级评估，问题会悄悄出现：所有间隔被归零、数组变空、返回 0.0，`reconcile_periods_per_year` 只会沿用声明常数却不说明理由。届时应改用 `dt.total_nanoseconds()`，不要放宽过滤。2026-09-10 在 03_market_microstructure/04_itch_order_lifecycle_analysis 的扫描中发现了同类问题：同一对调用把所有亚秒订单寿命归零，随后丢掉了整个样本。
    gaps = all_ts.diff().drop_nulls().dt.total_seconds().to_numpy().astype(float)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return 0.0

    typical = float(np.median(gaps))
    if typical <= 0:
        return 0.0
    kept = gaps[gaps <= 5.0 * typical]
    if kept.size == 0:
        return 0.0

    span_years = float(kept.sum()) / (365.25 * 86400)
    return kept.size / span_years if span_years > 0.01 else 0.0


def reconcile_periods_per_year(declared: int, daily_returns, *, case_study: str = "") -> int:
    # 中文说明
    # 除非手头的数据明显与声明冲突，否则保留声明的年化系数。
    #
    # `evaluation.periods_per_year` 是权威约定，描述已登记收益网格的计量频率，沿用它也使整个流程共用同一常规系数。但它是案例级常数，有一条执行路径生成的网格确实可能不同：向量化路径先按调仓日期抽稀预测，再进行汇总。因此 `sp500_options` 的 rebalance_step 为 5 时，每日预测最后约每年只剩 74 行，而声明为 252。
    #
    # 只允许单向覆盖，因为已写出的网格偏离声明的机制只有抽稀，方向只会变粗。若实际数据看起来*更细*，不据此认定声明错误：某个日内案例若仍声明 252，是 setup.yaml 尚未跟上的问题；不能为了解决它就把夏普乘上 139 的平方根。此时保留声明值，在日志里说明。
    #
    # 较粗的一侧留出两倍余量，使假日和不完整年度仍沿用声明值，又能捕捉真正的抽稀。后者通常按调仓步长使网格明显变粗，会超出这道余量。
    """Keep the declared factor unless the frame on hand contradicts it outright.

    The declared `evaluation.periods_per_year` is the authority: it describes
    the convention of the registered return grid, and using it keeps metrics on
    the round factor the rest of the pipeline shares. But it is a case-study
    constant, and one path writes a grid that does not match it. The vectorized
    path thins predictions to rebalance dates before aggregating, so with
    `sp500_options`'s rebalance_step of 5 a daily prediction grid leaves about
    74 rows a year against a declared 252.

    The override is one-directional, because thinning is the only mechanism by
    which the written grid departs from the declared convention, and it only
    coarsens. A frame that reads *finer* than declared is therefore not evidence
    that the declared value is wrong - an intraday grid whose case study still
    declares 252 is a setup.yaml that has not caught up, and inflating Sharpe by
    the square root of a factor of 139 is not the way to report that. It stays on
    the declared value and says so in the log.

    A factor of two of headroom on the coarse side keeps holidays and partial
    years on the declared value, and still catches thinning, which coarsens by
    the rebalance step and so lands well outside it.
    """
    import logging

    observed = observed_periods_per_year(daily_returns)
    if not observed or not declared:
        return declared or int(observed) or 252

    ratio = observed / declared
    if ratio > 2.0:
        logging.getLogger(__name__).warning(
            "%s: return grid is %.1f obs/yr, finer than the %d declared in setup.yaml. "
            "Annualizing at the declared value; declare the grid's own frequency if "
            "this case study writes intraday returns.",
            case_study or "backtest",
            observed,
            declared,
        )
        return declared
    if ratio >= 0.5:
        return declared

    logging.getLogger(__name__).warning(
        "%s: return grid is %.1f obs/yr but setup.yaml declares %d; annualizing at "
        "the observed rate. Thinning to rebalance dates is the usual cause.",
        case_study or "backtest",
        observed,
        declared,
    )
    return int(observed)


def resolve_periods_per_year(case_study: str, daily_returns) -> int:
    # 中文说明
    # 每次回测仅解析一次收益序列的年化系数。
    #
    # 所有对登记收益做年化的路径都经过这里，整体指标、逐折指标和回填计算不会对同一个数据框采用不同频率。
    """Annualization factor for a return series, resolved once per backtest.

    Every path that annualizes a registered return grid goes through here, so
    the overall metrics, the per-fold metrics and the backfill cannot disagree
    about what the same frame is.
    """
    from case_studies.utils.uncertainty import periods_per_year_from_setup

    try:
        declared = int(periods_per_year_from_setup(case_study))
    except (FileNotFoundError, KeyError):
        declared = 0

    return reconcile_periods_per_year(declared, daily_returns, case_study=case_study)


def overall_periods_per_year(case_study: str | None, calendar: str, daily_returns) -> int:
    # 中文说明
    # 整段窗口回测的年化方法适用于任何生成该回测的引擎。
    #
    # 过去，引擎执行路径读取交易所日历，对每个股票交易场所都得到每年约 252 期。因此，对按月计算的案例，所得年化期数是案例所用期数的 21 倍，也与引擎自身计算逐折指标时所用的期数不一致。现在，只要调用指定了案例研究，各处就以相同方式确定年化期数。只有调用未指定案例研究、因而没有声明值可读时，才使用交易所日历。
    """Annualization for a whole-window backtest, whichever engine produced it.

    The engine path used to read the exchange calendar, which returns ~252 for
    every equity venue and so disagreed with a monthly case study by a factor of
    21, and with its own per-fold metrics. A named case study now resolves the
    same way everywhere; the calendar remains for a call that has no case study
    and therefore no declared value to read.
    """
    if case_study:
        return resolve_periods_per_year(case_study, daily_returns)
    return calendar_periods_per_year(calendar)


# 从日历名称映射至 exchange_calendars 的市场识别码（MIC）
_CALENDAR_TO_XCAL: dict[str, str] = {
    "NYSE": "XNYS",
    "CME": "us_futures",
    "FX": "24/5",
    "crypto": "24/7",
}

# 缓存日历的交易日计数
_calendar_ppy_cache: dict[str, int] = {}


def calendar_periods_per_year(calendar: str) -> int:
    # 中文说明
    # 通过 exchange_calendars 获取某一日历的年均交易日数。
    #
    # 在 10 年窗口（2015–2024）内计算年均交易日数并缓存。
    """Get trading days per year for a calendar using exchange_calendars.

    Computes the average number of sessions over a 10-year window
    (2015-2024) and caches the result.
    """
    if calendar in _calendar_ppy_cache:
        return _calendar_ppy_cache[calendar]

    xcal_name = _CALENDAR_TO_XCAL.get(calendar, calendar)

    try:
        import exchange_calendars as xcals

        cal = xcals.get_calendar(xcal_name)
        total = sum(
            len(cal.sessions_in_range(f"{y}-01-01", f"{y}-12-31")) for y in range(2015, 2025)
        )
        ppy = round(total / 10)
    except Exception:
        # exchange_calendars 不可用或日历未知时的回退值
        ppy = 252

    _calendar_ppy_cache[calendar] = ppy
    return ppy


# ---------------------------------------------------------------------------
# 通过 ml4t-diagnostic 计算组合指标
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 破产：账户耗尽资本时停止
# ---------------------------------------------------------------------------

# 已破产收益路径应报告什么，以及为何如此。
#
# 多空组合可能在一个时期内亏掉超过全部本金：多头最多亏 -100%，而空头下方无界，集中做空遇到轧空时损失可能超过账户余额。穿过零后继续复利，得到的已经不是同一种收益。一旦净值为负，`(1 + r)` 会令以后各期的作用反转，标的上涨反会降低余额，之后不能再把这条轨迹解释为收益序列。2026-09-07 在 `us_firm_characteristics` 登记库实测，有 46 项运行出现单期收益低于 -100%；其中最差的一项竟报告夏普 1.547、CAGR 为正，而其总收益为
# -202.3.
#
# 引擎没有为债权人建模，因此能表达的最大损失是投入资本。恰好使净值穿零的那期截断为 -100%，之后各期收益为 0.0，因为已无资本可交易。这相当于问题提出的三种方案中“把净值下限固定为零”。其余两种都需要案例未声明的前提：采用保证金规则需要维持保证金要求和借款费率；若只中止路径而不设零下限，会留下更短的序列，随后仍与全长度路径比较，使长度差异被误当成业绩。
#
# 停止后的描述性指标可以如实计算：`total_return`、`max_drawdown` 和 `cagr` 均为 -1.0。扫描的平均回撤也回到 [-1, 0] 内，而不会像某次 24 个候选中有五个破产的扫描那样报出 -8.15。风险调整比率却不能描述这条已结束的路径；均值与离散程度之比描述的是会继续的过程。因此将这些比率登记为 NULL。`BacktestExplorer.best()` 在原文中被描述为把 `sharpe IS NOT NULL` 视作“不可排名”。译注：此处原文的措辞与实际筛选方向相反。该条件保留夏普比率非空的记录，因夏普为空而被剔除的才是不可排名的记录。SQL 的 `AVG` 与 `ORDER BY ... DESC` 也能正确处理 NULL。下游不必知道破产机制的细节，就不会再把它纳入排名。
#
# `ruin` 和 `ruin_period` 仅作指标登记，不能加入身份字段，因为它们描述实际发生了什么，而非运行请求原本要求什么。
#
# 不可排名的值用 NaN，选择它是考虑到读取方。SQLite 会将 NaN 存为 NULL，因此库与所有 SQL 读者看到的都是预期的空值；`ORDER BY sharpe DESC` 将其置后，`AVG` 跳过它，十五处 `sharpe IS NOT NULL` 过滤会排除它。若在内存使用 None，笔记本按 `f"{sharpe:.3f}"` 设置输出格式时会在距离真正起因数层调用的位置抛出 TypeError；NaN 则会显示为 `nan`，符合这些行的用途。
#
# 代价是 Polars 降序时会把 NaN 排在*最前*，所以若字典尚未到达 SQLite 就在内存排名，需要显式指定行为。唯一这样做的是 `rank_returns_on_common_support`，它会先转为空值，再传 `nulls_last=True`。
RUIN_UNRANKABLE_METRICS: tuple[str, ...] = (
    "sharpe",
    "sortino",
    "calmar",
    "omega",
    "stability",
    "tail_ratio",
)


def first_ruin_index(returns) -> int | None:
    # 中文说明
    # 返回首次使累计账户净值降至零的时期索引。
    #
    # 若路径始终有偿付能力则返回 ``None``。应检查整条净值曲线，不只查某个单期收益，因为连续的普通损失也可能耗尽账户，未必有一笔特别显眼。此前的收益却不能吸收单期 -100% 或更低的损失：``1 + r <= 0`` 会把任何正净值乘到零或负，因此出现这种单期时，所在路径一定破产。``_run_vectorized`` 会拒绝这种没有实际持仓能产生的单期收益，使它不进入此处。
    """Index of the first period whose loss takes cumulative equity to zero.

    ``None`` when the path stays solvent. The test is on the equity curve rather
    than on any single return, because a path can be taken out by an ordinary run
    of losses and no one of them is the one that did it. Prior gains do not absorb
    a period at or below -100%: ``1 + r <= 0`` multiplies a solvent equity to zero
    or below whatever it had accumulated, so such a period always ruins the path
    it appears in. ``_run_vectorized`` refuses that period rather than letting it
    reach here, since no position produces it.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return None
    equity = np.cumprod(1.0 + arr)
    # 非有限净值表示序列损坏，不能悄悄将之报作破产以掩盖异常。此处将其排除，交由下游 `_safe` 处理。
    hit = np.flatnonzero(np.isfinite(equity) & (equity <= 0.0))
    return int(hit[0]) if hit.size else None


def apply_ruin_stop(returns) -> tuple[np.ndarray, int | None]:
    # 中文说明
    # 在账户被耗尽的时期停止收益序列。
    #
    # 返回 ``(series, ruin_index)``。破产当期精确截为 -1.0，其后各期设为 0.0。未破产的序列原样返回，索引为 ``None``。操作具幂等性：对已停止的序列再处理，仍返回同一索引、不再更改。因此调用者分别处理收益数据框及用来计算指标的数组时，不会使二者失去一致性。
    """Stop a return series at the period that wipes the account out.

    Returns ``(series, ruin_index)``. The ruin period is truncated to exactly
    -1.0 and every later period is set to 0.0. A solvent series is returned
    unchanged with ``None``. Idempotent: a stopped series reports the same index
    and is not changed again, so a caller that applies this to both the return
    frame and the array it computes metrics from cannot make the two disagree.
    """
    arr = np.asarray(returns, dtype=float)
    index = first_ruin_index(arr)
    if index is None:
        return arr, None
    stopped = arr.copy()
    stopped[index] = -1.0
    stopped[index + 1 :] = 0.0
    return stopped, index


def stop_returns_at_ruin(
    daily_returns: pl.DataFrame, column: str = "daily_return"
) -> tuple[pl.DataFrame, int | None]:
    # 中文说明
    # 对 ``[timestamp, daily_return]`` 数据框应用 `apply_ruin_stop`。
    #
    # 引擎路径还会生成净值曲线、交易日志和成交日志。它们是经纪商模拟器实际行为的原始记录，包括导致资本耗尽的那笔交易，因此有意原样保留。停止只表示账户还有多少资本可继续复利，并非否认成交曾发生。
    """`apply_ruin_stop` over a ``[timestamp, daily_return]`` frame.

    The engine paths also emit an equity curve, a trade log and a fill log. Those
    are the broker's raw record of what it did, including the trade that took the
    account out, and they are deliberately left alone: the stop is a statement
    about what the account had left to compound, not a claim that the fills did
    not happen.
    """
    stopped, index = apply_ruin_stop(daily_returns[column].to_numpy())
    if index is None:
        return daily_returns, None
    return daily_returns.with_columns(pl.Series(column, stopped)), index


def _apply_ruin_semantics(
    out: dict[str, float | None], ruin_period: int | None, *, uncertainty_columns: bool = True
) -> dict[str, float | None]:
    # 中文说明
    # 登记 `ruin` 和 `ruin_period`，并为已停止的路径填入其实际报告的指标。
    #
    # 这三个描述性指标直接在此设定。按停止规则，路径的最终净值恰好为零，所以总收益、CAGR 和最大回撤均为 -1.0。从诊断库读回的值却不一定如此。若路径在第一期就破产，回撤计算所用的分母是截至当期的最高净值，其值始终为零，因此整个回撤序列都是 NaN，随后 `_safe` 将结果转为 0.0。若路径只有一期，调用方会走短序列分支，所有值均为 0.0。这两种情况过去都会同时报告账户破产和回撤为零。
    """Stamp `ruin`/`ruin_period` and, for a stopped path, what it actually reports.

    The three descriptive metrics are stated here rather than read back from the
    diagnostic library. A stopped path ends at exactly zero equity by
    construction, so total return, CAGR and maximum drawdown are known to be
    -1.0 - and the library does not always produce them. On a path that ruins in
    its first period the drawdown series divides by a running maximum of zero and
    comes back all-NaN, which `_safe` turns into 0.0; a single-period path takes
    the short branch in the caller, where every value is 0.0. Both reported ruin
    beside a drawdown of nothing.
    """
    out["ruin"] = 0.0 if ruin_period is None else 1.0
    out["ruin_period"] = None if ruin_period is None else float(ruin_period)
    if ruin_period is None:
        return out
    out["total_return"] = -1.0
    out["max_drawdown"] = -1.0
    out["cagr"] = -1.0
    # 对于已经结束的路径，用来将其与其他路径排名的比率，以及围绕这些比率构建的置信带，均无定义。
    out.update(dict.fromkeys(RUIN_UNRANKABLE_METRICS, float("nan")))
    if uncertainty_columns:
        from case_studies.utils.registry.store import _BACKTEST_UNCERTAINTY_COLUMNS

        out.update(dict.fromkeys(_BACKTEST_UNCERTAINTY_COLUMNS, float("nan")))
    return out


def compute_portfolio_metrics(
    returns: np.ndarray,
    *,
    periods_per_year: int = 252,
    case_study: str | None = None,
    label: str | None = None,
    uncertainty: bool = True,
    uncertainty_n_boot: int = 1000,
    uncertainty_seed: int = 0,
    trim_leading_zeros: bool = False,
) -> dict[str, float | None]:
    # 中文说明
    # 通过 ml4t-diagnostic 计算组合指标。
    #
    # 用库中经过验证的实现取代手写夏普、回撤等指标。默认 ``uncertainty=True`` 时，根据 :func:`case_studies.utils.uncertainty.compute_backtest_uncertainty` 追加分块自助法置信区间、Lo/LdP-2025 夏普标准误、年化收益的 Newey–West HAC 标准误及 PSR p 值。
    #
    # 参数
    # ----------
    # returns : np.ndarray
    #     各期收益数组，频率可按日或按调仓期。
    # periods_per_year : int
    #     年化系数，例如日频 252、周频 52。
    # case_study, label : 可选
    #     分块长度解析器据此从 setup.yaml 选择 rebalance_step。
    # uncertainty : bool，默认为 True
    #     若为 False，跳过自助法，供扫描内循环使用快速路径。
    # uncertainty_n_boot, uncertainty_seed : int
    #     自助法配置。
    # trim_leading_zeros : bool，默认为 False
    #     旧逻辑会剔除首个非零值之前的部分，为传入标准化之前收益序列的调用保留，例如未按标准窗口切片的原始引擎输出。正式调用者（``_run_engine`` 与回填流程）传 ``False``，因为已先截取到标准的（案例、标签、分区）窗口。这样开头真正没有交易的日期保留为合法的零收益期。
    #
    # 返回值
    # -------
    # dict[str, float | None]
    #     指标名与值的映射。除现有 backtest_metrics 模式中的各项指标外，还返回 ``ruin`` 和 ``ruin_period``。若 ``uncertainty=True``，还会增加不确定性列。若路径因破产而停止，各排名指标和各不确定性列均为 ``None``，见 ``RUIN_UNRANKABLE_METRICS``。
    """Compute portfolio metrics using ml4t-diagnostic.

    Replaces hand-rolled Sharpe/drawdown/etc. with the library's
    validated implementation. When ``uncertainty=True`` (default) the returned
    dict is extended with block-bootstrap CIs, Lo/LdP-2025 Sharpe SE,
    Newey-West HAC SE for annualized return, and PSR p-value — driven by
    :func:`case_studies.utils.uncertainty.compute_backtest_uncertainty`.

    Parameters
    ----------
    returns : np.ndarray
        Array of period returns (daily or per-rebalance).
    periods_per_year : int
        Annualization factor (252 for daily, 52 for weekly, etc.).
    case_study, label : optional
        Used by the block-length resolver to pick rebalance_step from setup.yaml.
    uncertainty : bool, default True
        If False, skip the bootstrap (fast path for sweep inner loops).
    uncertainty_n_boot, uncertainty_seed : int
        Bootstrap configuration.
    trim_leading_zeros : bool, default False
        Legacy first-non-zero strip. Kept for callers that pass pre-canonical
        return series (e.g., raw engine output without canonical-window slice).
        Production callers (``_run_engine`` and the retrofit pipeline) pass
        ``False`` because they slice to the canonical (cs, label, split) window
        first, which preserves real "no-trade" days at the start of the window
        as legitimate zero-return periods rather than stripping them.

    Returns
    -------
    dict[str, float | None]
        Metric name → value. Keys match the existing backtest_metrics schema,
        plus uncertainty columns when ``uncertainty=True``, plus ``ruin`` and
        ``ruin_period``. A path stopped at ruin carries ``None`` for every
        ranking metric and every uncertainty column - see
        ``RUIN_UNRANKABLE_METRICS``.
    """
    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    if trim_leading_zeros and len(returns) > 0:
        nonzero = np.flatnonzero(np.asarray(returns) != 0.0)
        if len(nonzero) > 0:
            returns = returns[nonzero[0] :]

    # 先在净值首次穿零的那期停止路径，再计算任何指标。停止后报告哪些结果及其原因，见上方 RUIN_UNRANKABLE_METRICS。
    returns, ruin_period = apply_ruin_stop(returns)

    if len(returns) < 2:
        return _apply_ruin_semantics(
            {
                "sharpe": 0.0,
                "sortino": 0.0,
                "total_return": 0.0,
                "max_drawdown": 0.0,
                "cagr": 0.0,
                "calmar": 0.0,
                "volatility": 0.0,
                "win_rate": 0.0,
                "omega": 0.0,
                "var_95": 0.0,
                "cvar_95": 0.0,
                "stability": 0.0,
                "skewness": 0.0,
                "kurtosis": 0.0,
                "tail_ratio": 0.0,
                "n_periods": int(len(returns)),
            },
            ruin_period,
            uncertainty_columns=False,
        )

    analysis = PortfolioAnalysis(returns=returns, periods_per_year=periods_per_year)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Precision loss occurred in moment calculation",
            category=RuntimeWarning,
        )
        pm = analysis.compute_summary_stats()

    def _safe(v: float) -> float:
        # 中文说明
        # 清理指标值，处理复数、无穷大和 NaN。
        """Sanitize metric value: handle complex, inf, nan."""
        if isinstance(v, complex):
            v = v.real
        if not np.isfinite(v):
            return 0.0
        return float(v)

    out = {
        "sharpe": _safe(pm.sharpe_ratio),
        "sortino": _safe(pm.sortino_ratio),
        "total_return": _safe(pm.total_return),
        "max_drawdown": _safe(pm.max_drawdown),
        "cagr": _safe(pm.annual_return),
        "calmar": _safe(pm.calmar_ratio),
        "volatility": _safe(pm.annual_volatility),
        "win_rate": _safe(pm.win_rate),
        "omega": _safe(pm.omega_ratio),
        "var_95": _safe(pm.var_95),
        "cvar_95": _safe(pm.cvar_95),
        "stability": _safe(pm.stability),
        "skewness": _safe(pm.skewness),
        "kurtosis": _safe(pm.kurtosis),
        "tail_ratio": _safe(pm.tail_ratio),
        "n_periods": int(len(returns)),
    }

    out = _apply_ruin_semantics(out, ruin_period)
    if ruin_period is not None:
        return out

    if uncertainty and len(returns) >= 4:
        try:
            from case_studies.utils.uncertainty import compute_backtest_uncertainty

            unc = compute_backtest_uncertainty(
                returns,
                periods_per_year=periods_per_year,
                case_study=case_study,
                label=label,
                n_boot=uncertainty_n_boot,
                seed=uncertainty_seed,
            )
            out.update(unc)
        except Exception as exc:  # pragma: no cover - never block point estimates
            warnings.warn(
                f"compute_backtest_uncertainty failed: {exc}; point metrics returned without CIs",
                stacklevel=2,
            )

    return out


# ---------------------------------------------------------------------------
# 结果容器
# ---------------------------------------------------------------------------


@dataclass
class BacktestRunResult:
    # 中文说明
    # 引擎路径和向量化路径共用的回测结果。
    """Unified result from both engine and vectorized paths."""

    daily_returns: pl.DataFrame  # [timestamp, daily_return]
    metrics: dict[str, float]
    strategy_spec: dict
    prediction_hash: str
    backtest_hash: str | None = None
    # 仅事件引擎使用的字段
    engine_result: Any = None  # ml4t-backtest 返回的 BacktestResult
    weights: pl.DataFrame | None = None
    execution_mode: str = "engine"


# ---------------------------------------------------------------------------
# 风险规则触发次数
# ---------------------------------------------------------------------------

# 引擎能够构建、因而也能够计数的规则。名称对应策略规格在 `strategy.risk` 下声明的 `type` 值。
RISK_POSITION_RULE_TYPES = ("stop_loss", "trailing_stop", "time_exit")
RISK_PORTFOLIO_LIMIT_TYPES = ("max_drawdown", "daily_loss")
RISK_CONTROL_TYPES = RISK_POSITION_RULE_TYPES + RISK_PORTFOLIO_LIMIT_TYPES


class RiskTriggerLog:
    # 中文说明
    # 记录每项已声明的风险控制在一次回测中实际触发了多少次。
    #
    # 过去，已经安装却从未触发的风险控制层，与根本没有安装的控制层无法区分，两者的含义却截然不同。登记库只记录 `num_trades` 和业绩指标。读者将加上风险控制层的策略与原策略比较，看到结果有差异，可以推断“控制起了作用”；看到结果相同，却得不出结论。止损可能平掉一个原本就会在下次调仓时平掉的仓位，交易总数因而不变。`rules/notebook-standards.md` 的 C17 记录了这样被掩盖的一次故障：`crypto_perps_funding/16_risk_management` 的 56 项登记结果中，夏普比率、回撤和交易次数均与未加保护的组合逐位相同。原因是配置声明风险控制所用的格式不被引擎读取，实际没有安装任何控制。
    #
    # 因此，计数要区分以下三种状态。过去缺少的是第三种：
    #
    # * 未声明任何控制：各项计数均为 ``None``，表示没有风险控制层。
    # * 已声明但从未触发：``0``。
    # * 已声明且已触发：记录实际触发次数。
    #
    # 还有第四种状态，即已声明控制，但当前执行路径无法安装。遇到这种情况会直接拒绝运行，因此不会登记这种状态。若以该路径无法应用的控制名称登记一条结果，就会重现 C17 所记的故障。
    #
    # 计数按控制*类型*汇总。同一规格中的两条止损规则共用一个键，触发次数相加。当前代码库的所有参数扫描都只为每次回测声明一项控制，因此目前的读取方无需区分按类型计数和按单项控制计数。
    """How many times each declared risk control acted during one backtest.

    A risk overlay that never fired was indistinguishable from one that was never
    installed, and the two have opposite meanings. The
    registry carried `num_trades` and the performance metrics and nothing else, so
    a reader comparing an overlay against the strategy it was laid on could
    conclude "the control acted" from a difference and nothing at all from a
    match: a stop can close a position the next rebalance would have closed
    anyway, leaving the trade count where it was. `rules/notebook-standards.md`
    C17 records the failure that hides behind that - 56 registered
    `crypto_perps_funding/16_risk_management` results whose Sharpe, drawdown and
    trade count matched the unprotected book in every digit, because the
    configuration declared its controls in a shape the engine does not read and
    nothing was installed.

    So the counts distinguish three states, and the third is the one that was
    missing:

    * nothing declared - every count is ``None``, which is what "no overlay" means;
    * declared and never fired - ``0``;
    * declared and fired - the number of times.

    A fourth state, declared but not installable on this execution path, is not
    represented because it is refused instead: registering a row named for a
    control the path cannot apply is the C17 failure itself.

    Counts are per control *type*, not per declared control: two stops in one spec
    share a key and their firings sum. Every sweep in the tree declares one
    control per backtest, so the distinction has no reader today.
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def declare(self, control: str) -> None:
        # 中文说明
        # 在首次触发前就登记此控制已安装。
        """Record that this control was installed, before it has fired."""
        self._counts.setdefault(control, 0)

    def record(self, control: str, n: int = 1) -> None:
        self._counts[control] = self._counts.get(control, 0) + n

    def as_metrics(self) -> dict[str, float | None]:
        # 中文说明
        # 每种控制类型在登记库占一列，另加总数。
        #
        # 若未声明任何控制，所有列均为 ``None``，使 NULL 明确表示“这里没有风险控制层”，而非“未测量”。
        """One registered column per control type, plus the total.

        Every column is ``None`` when no control was declared, so a NULL reads as
        "no overlay here" rather than as "not measured".
        """
        if not self._counts:
            return {"risk_triggers": None} | {
                f"risk_triggers_{name}": None for name in RISK_CONTROL_TYPES
            }
        return {"risk_triggers": float(sum(self._counts.values()))} | {
            f"risk_triggers_{name}": (float(self._counts[name]) if name in self._counts else None)
            for name in RISK_CONTROL_TYPES
        }


class _CountedPositionRule:
    # 中文说明
    # 把判断交给持仓规则，并统计它产生的退出动作。
    #
    # 包装依据结构兼容，无需继承。``ml4t.backtest.risk.PositionRule`` 是 Protocol，``RuleChain`` 是容纳 ``rules`` 的普通数据类，因此带有 ``evaluate`` 的包装器可在真实规则所能组合的地方使用。
    #
    # 只统计退出：``EXIT_FULL`` 与 ``EXIT_PARTIAL``。``HOLD`` 和 ``ADJUST_STOP`` 不算触发；移动止损价虽表示规则正在起作用，却尚未改变仓位，若也计数，会把一个从未平仓的规则报告成扫描中最活跃的一项。ml4t-backtest 0.1.3 当前无规则返回 ``ADJUST_STOP``，排除它是为将来新增规则预留。
    """Delegate to a position rule and count the exits it produces.

    Structural, not inherited: ``ml4t.backtest.risk.PositionRule`` is a Protocol
    and ``RuleChain`` is a plain dataclass over ``rules``, so a wrapper with
    ``evaluate`` composes wherever the real rule does.

    Only exits are counted - ``EXIT_FULL`` and ``EXIT_PARTIAL``. ``HOLD`` and
    ``ADJUST_STOP`` are not firings: moving a stop level is the control working
    without acting on the book, and counting it would report a rule that closed
    nothing as the most active one in the sweep. No rule in ml4t-backtest 0.1.3
    returns ``ADJUST_STOP``, so the exclusion is for rules added later.
    """

    def __init__(self, rule, control: str, log: RiskTriggerLog) -> None:
        self._rule = rule
        self._control = control
        self._log = log
        log.declare(control)

    def evaluate(self, state):
        from ml4t.backtest.risk import ActionType

        action = self._rule.evaluate(state)
        if action.action in (ActionType.EXIT_FULL, ActionType.EXIT_PARTIAL):
            self._log.record(self._control)
        return action


def _counted_portfolio_limit(limit, control: str, log: RiskTriggerLog):
    # 中文说明
    # 包装组合限制，使每次*连续超限事件*仅计一次。
    #
    # ``RiskManager.update`` 会在每根价格柱重查全部限制，并返回所有被突破的限制，因此一次停机后的每根价格柱都会再报超限。若逐次累计，一个因回撤触发的停机可能被记为数百次。计数只在状态由“未超限”变成“超限”时增加。
    """Wrap a portfolio limit so each breach *episode* is counted once.

    ``RiskManager.update`` re-checks every limit on every bar and returns whatever
    is breached, so a halted book breaches again on each of the bars that follow.
    Counting those would report one drawdown halt as several hundred firings. The
    count moves on the rising edge only: not breached, then breached.
    """
    from ml4t.backtest.risk import PortfolioLimit

    class _CountedPortfolioLimit(PortfolioLimit):
        def __init__(self) -> None:
            self._limit = limit
            self._breached = False
            log.declare(control)

        def check(self, state):
            result = self._limit.check(state)
            breached = bool(result.breached)
            if breached and not self._breached:
                log.record(control)
            self._breached = breached
            return result

    return _CountedPortfolioLimit()


def _target_weights_by_timestamp(
    weights: pl.DataFrame,
) -> dict[date | datetime, dict[str, float]]:
    # 中文说明
    # 按时间戳与证券代码确定性排序，构造引擎目标。
    """Build deterministic timestamp and symbol ordered engine targets."""
    duplicate_count = weights.select(pl.struct("timestamp", "symbol").is_duplicated().sum()).item()
    if duplicate_count:
        raise ValueError(
            f"Target weights contain {duplicate_count} duplicate timestamp-symbol rows"
        )
    targets: dict[date | datetime, dict[str, float]] = {}
    for row in weights.sort("timestamp", "symbol").iter_rows(named=True):
        timestamp = row["timestamp"]
        if timestamp not in targets:
            targets[timestamp] = {}
        targets[timestamp][row["symbol"]] = row["weight"]
    return targets


def _engine_timestamp(
    value: object,
    *,
    feed_is_date: bool,
    feed_timezone: str | None,
    configured_timezone: str,
) -> date | datetime:
    if feed_is_date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        raise TypeError(f"engine target timestamp must be date-like, got {type(value).__name__}")
    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, date):
        timestamp = datetime.combine(value, time.min)
    else:
        raise TypeError(f"engine target timestamp must be date-like, got {type(value).__name__}")
    if feed_timezone is not None:
        zone = ZoneInfo(feed_timezone)
        return (
            timestamp.replace(tzinfo=zone)
            if timestamp.tzinfo is None
            else timestamp.astimezone(zone)
        )
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(ZoneInfo(configured_timezone)).replace(tzinfo=None)
    return timestamp


# ---------------------------------------------------------------------------
# 预计算权重（供风险扫描复用）
# ---------------------------------------------------------------------------


def precompute_weights(
    predictions: pl.DataFrame,
    strategy_spec: dict,
    prices: pl.DataFrame,
    *,
    label: str = "",
    case_study: str = "",
    prediction_hash: str | None = None,
    conformal_widths: pl.DataFrame | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 按策略规格计算仓位权重，无须运行引擎。
    #
    # 第 19 章风险扫描会在相同分配权重上尝试不同风险控制，用它可避免重复计算 MVO 或 HRP。
    #
    # ``conformal_weighted`` 分配方法需要 ``prediction_hash``，用于读取该组预测的保形宽度；其他方法忽略它。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     含 [timestamp, symbol, weight] 的权重表，可传入 ``run_backtest(precomputed_weights=...)``。
    """Compute allocation weights from a strategy spec, without running the engine.

    Use this to avoid redundant MVO/HRP computation in Ch19 risk sweeps
    where the same allocation weights are tested with different risk overlays.

    ``prediction_hash`` is required for the ``conformal_weighted`` allocation
    method (it loads that prediction's conformal widths); other methods ignore it.

    Returns
    -------
    pl.DataFrame
        Weights [timestamp, symbol, weight] ready for ``run_backtest(precomputed_weights=...)``.
    """
    predictions = normalize_prediction_columns(predictions)
    strategy = strategy_view(strategy_spec)
    signal_config = strategy["signal"]
    rebal_spec = strategy.get("rebalance", {})
    # 应在排名前缩小候选范围。`run_backtest` 先筛选收到的预测，再对其排名，因此自带权重的调用方也必须在同一步筛选，否则两条路径会在同一回测标识下构造出不同的组合。等权重分配完毕再筛选，效果不同，甚至比完全不筛选还糟。例如，若 `top_k=2` 选中了 A 和 B，此时剔除 B 会使组合的一半资金留作现金；若在排名前就剔除 B，则会选中 A 和 C，两者各自获得预定权重。
    predictions = apply_traded_universe(predictions, prices, signal_config, case_study=case_study)
    weights = build_target_weights_from_config(predictions, signal_config)
    alloc_spec = strategy.get("allocation")
    if alloc_spec:
        cadence = strategy.get("rebalance", {}).get("cadence", "")
        weights = _apply_allocation(
            weights,
            predictions,
            prices,
            alloc_spec,
            cadence=cadence,
            label=label,
            case_study=case_study,
            prediction_hash=prediction_hash,
            conformal_widths=conformal_widths,
            rebalance_step=rebal_spec.get("step"),
        )
    return weights


# ---------------------------------------------------------------------------
# 构造策略规格
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 预测数据标准化
# ---------------------------------------------------------------------------


def normalize_prediction_columns(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将预测列规范为 [timestamp, symbol, y_score, ...]。
    """Normalize prediction columns to canonical [timestamp, symbol, y_score, ...]."""
    renames = {}

    # 时间列：date → timestamp
    if "timestamp" not in df.columns and "date" in df.columns:
        renames["date"] = "timestamp"

    # 实体列：asset/product/stock_id/entity → symbol
    if "symbol" not in df.columns:
        for col in ("asset", "product", "stock_id", "entity"):
            if col in df.columns:
                renames[col] = "symbol"
                break

    # 得分列
    if "y_score" not in df.columns:
        if "prediction" in df.columns:
            renames["prediction"] = "y_score"

    if "y_true" not in df.columns and "actual" in df.columns:
        renames["actual"] = "y_true"
    if "fold_id" not in df.columns and "fold" in df.columns:
        renames["fold"] = "fold_id"

    if renames:
        df = df.rename(renames)

    # 转换类型
    if "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if ts_dtype == pl.Date:
            df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        elif ts_dtype in (pl.String, pl.Utf8):
            df = df.with_columns(pl.col("timestamp").str.to_datetime().cast(pl.Datetime("us")))
        elif hasattr(ts_dtype, "time_zone") and ts_dtype.time_zone:
            df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

    if "symbol" in df.columns and df.schema["symbol"] != pl.String:
        df = df.with_columns(pl.col("symbol").cast(pl.String))

    return df


# 设置容许范围，限制分类标签与对应连续收益按 (timestamp, symbol) 连接时可接受的不匹配数。空值率 >10% 通常表示两份标签 Parquet 在重新生成时不一致，并非原始数据稀疏，因此直接报错，避免回测悄悄丢行。若某场景确实允许较高空值率，可通过 ``substitute_continuous_return_for_classification`` 的 ``max_null_rate`` 参数覆盖。
_MAX_NULL_RATE = 0.10

# 证券 ID 列可能使用的 Polars 整数类型（如 us_firm 的 ``stock_id``）。``_align_symbol_dtype`` 据此识别数值与字符串类型的不一致。
_INT_SYMBOL_DTYPES = (
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
)


def _align_symbol_dtype(
    target: pl.DataFrame,
    other: pl.DataFrame,
    *,
    case_study: str,
    target_side: str,
    other_side: str,
) -> pl.DataFrame:
    # 中文说明
    # 将 ``other['symbol']`` 转换为 ``target['symbol'].dtype``，遇错时给出明确说明。
    #
    # 当字符串列保存真实股票代码，如 ``"AAPL"``，而调用方试图转为整数，Polars 会抛出 ``InvalidOperationError``，原错误既未指明案例，也未指出列来源，难以诊断。此函数在转换前探测 pl.Utf8 与整型不匹配，并抛出含上下文的异常；类型一致或同类转换时保留原行为。
    """Cast ``other['symbol']`` to ``target['symbol'].dtype``, failing loudly.

    Polars will silently raise ``InvalidOperationError`` when a string
    column with real tickers (e.g. ``"AAPL"``) is cast to integer — the
    error message names neither the case study nor the column origin,
    making diagnostics painful. This helper detects the pl.Utf8 ↔
    integer mismatch and surfaces a context-rich error before the cast,
    keeping the same behavior for compatible cases (same dtype, or
    same-kind cast).
    """
    target_dtype = target["symbol"].dtype
    other_dtype = other["symbol"].dtype
    if other_dtype == target_dtype:
        return other
    target_is_int = target_dtype in _INT_SYMBOL_DTYPES
    other_is_str = other_dtype in (pl.Utf8, pl.String)
    other_is_int = other_dtype in _INT_SYMBOL_DTYPES
    target_is_str = target_dtype in (pl.Utf8, pl.String)
    if target_is_int and other_is_str:
        # 探测每个值是否均可解析为目标整数类型。
        try:
            return other.with_columns(pl.col("symbol").cast(target_dtype))
        except Exception as exc:  # noqa: BLE001 — surface Polars's opaque error
            raise TypeError(
                f"_align_symbol_dtype: incompatible symbol representations for "
                f"case_study={case_study!r}: {target_side}.symbol is "
                f"{target_dtype} (numeric ids) but {other_side}.symbol is "
                f"{other_dtype} (likely tickers, not parseable as integer). "
                f"Underlying Polars error: {exc}"
            ) from exc
    if other_is_int and target_is_str:
        return other.with_columns(pl.col("symbol").cast(target_dtype))
    # 同类转换，例如 Int32 → Int64 或 Utf8 → String 别名。
    return other.with_columns(pl.col("symbol").cast(target_dtype))


def substitute_continuous_return_for_classification(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    max_null_rate: float = _MAX_NULL_RATE,
) -> pl.DataFrame:
    # 中文说明
    # 对分类标签，用对应的连续收益替换二元 y_true。
    #
    # 向量化回测计算 ``gross_ret = weight * y_true``。回归的 y_true 是前瞻收益，分类标签（fwd_class_*、fwd_dir_*）的 y_true 却是二元类别指示值，因此乘积实际近似持仓加权的正确率，不能代表经济盈亏。将它替换为 setup.yaml::labels.classification_eval_label 指定的连续收益。
    #
    # 若 ``label`` 未被登记为分类目标，原样返回预测，即回归标签直接通过。
    """Replace binary y_true with the underlying continuous return for classification labels.

    The vectorized backtest computes ``gross_ret = weight * y_true``. For
    regression labels y_true is the forward return; for classification
    labels (fwd_class_*, fwd_dir_*) it is the binary class indicator, so
    the product collapses into a position-weighted accuracy proxy rather
    than economic P&L. We substitute y_true with the continuous return
    declared in setup.yaml::labels.classification_eval_label.

    Returns predictions unchanged when ``label`` is not registered as a
    classification target (i.e., regression labels pass through).
    """
    if not label:
        return predictions
    from pathlib import Path as _Path

    import yaml as _yaml

    from utils import CASE_STUDIES_DIR

    setup_path = _Path(CASE_STUDIES_DIR) / case_study / "config" / "setup.yaml"
    if not setup_path.exists():
        return predictions
    setup = _yaml.safe_load(setup_path.read_text())
    mapping = (setup.get("labels") or {}).get("classification_eval_label") or {}
    if label not in mapping:
        return predictions

    eval_label = str(mapping[label])
    # 这里用 `get_case_study_dir`，而非 `CASE_STUDIES_DIR`。上面的设置文件属于配置，保存在仓库内；标签 Parquet 文件是生成的输出，存放在 `ML4T_OUTPUT_DIR` 指定的位置，其他读取标签的代码也都按这个位置解析路径。此前从检出目录读取，只有生成的文件恰好位于源码旁时才能成功。开启输出隔离后，即使标签刚刚写入，读取时仍会引发 FileNotFoundError。CI 在 `crypto_perps_funding` 的 13_backtest 中实际遇到这个问题：处理第一个分类标签 `fwd_dir_8h` 时，程序在 /app/case_studies/... 下寻找 `fwd_ret_8h.parquet`，而实际标签位于隔离的输出根目录。
    from utils.paths import get_case_study_dir as _case_dir

    eval_path = _case_dir(case_study) / "labels" / f"{eval_label}.parquet"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Continuous-return label {eval_label!r} expected at {eval_path} "
            f"for classification label {label!r} but not found. Required so the "
            f"vectorized backtest can compute economic P&L instead of weight × binary."
        )
    eval_df = pl.read_parquet(eval_path).select(["timestamp", "symbol", eval_label])

    # 左连接前断言 eval_df 的连接键唯一。如果连续收益 Parquet 中 (timestamp, symbol) 有重复，连接会悄悄复制 ``predictions``，使下游 weight × y_true 膨胀为看似合理但错误的盈亏，这正是本函数要防止的分类路径错误。
    eval_h0 = eval_df.height
    eval_h_uniq = eval_df.unique(subset=["timestamp", "symbol"]).height
    if eval_h_uniq != eval_h0:
        raise ValueError(
            f"substitute_continuous_return_for_classification: continuous-return "
            f"label parquet at {eval_path} has {eval_h0 - eval_h_uniq} duplicate "
            f"(timestamp, symbol) rows ({eval_h_uniq} unique). Re-run the upstream "
            f"label step for case_study={case_study!r} to produce a unique-keyed "
            f"parquet."
        )
    eval_df = eval_df.unique(subset=["timestamp", "symbol"], keep="first")

    # 统一连接键的数据类型，使其与已经标准化的预测数据框匹配。
    if eval_df["timestamp"].dtype != predictions["timestamp"].dtype:
        if eval_df["timestamp"].dtype == pl.Date:
            eval_df = eval_df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        eval_df = eval_df.cast({"timestamp": predictions["timestamp"].dtype})
    eval_df = _align_symbol_dtype(
        predictions,
        eval_df,
        case_study=case_study,
        target_side="predictions",
        other_side=f"labels/{eval_label}.parquet",
    )

    pred_h0 = predictions.height
    joined = (
        predictions.drop("y_true")
        .join(eval_df, on=["timestamp", "symbol"], how="left")
        .rename({eval_label: "y_true"})
    )
    # 断言行数：``left`` 连接的输出不应多于左表原行数，给上方去重检查再加一道验证。
    if joined.height != pred_h0:
        raise RuntimeError(
            f"substitute_continuous_return_for_classification: left join "
            f"changed row count {pred_h0} -> {joined.height} for case_study="
            f"{case_study!r} label={label!r}. eval_df keys are not unique "
            f"on (timestamp, symbol) after dedupe — internal invariant broken."
        )

    n_null = int(joined["y_true"].null_count())
    if n_null > 0:
        n_total = joined.height
        null_rate = n_null / n_total
        # 按设计允许一定空值率，上限 ``max_null_rate`` 默认采用 ``_MAX_NULL_RATE`` = 10%，超过就抛错。空值率 >10% 表示分类与连续收益 Parquet 重新生成时不匹配，并非源数据稀疏。
        if null_rate > max_null_rate:
            raise ValueError(
                f"substitute_continuous_return_for_classification: "
                f"{n_null}/{n_total} ({null_rate:.2%}) predictions for "
                f"classification label {label!r} have no matching {eval_label!r} "
                f"value after join on (timestamp, symbol); exceeds "
                f"max_null_rate={max_null_rate:.2%}. Null rate above "
                f"{max_null_rate:.0%} indicates a regeneration mismatch "
                f"between the classification and continuous-return label "
                f"parquets; re-run the upstream label step for {case_study!r}."
            )
        warn_the_reader(
            f"{n_null}/{n_total} ({null_rate:.4%}) predictions for classification label "
            f"{label!r} have no matching {eval_label!r} value after join on "
            f"(timestamp, symbol); dropping those rows.",
            source="substitute_continuous_return_for_classification",
            key=(case_study, label, eval_label, n_null, n_total),
        )
        joined = joined.filter(pl.col("y_true").is_not_null())
    return joined


def _apply_cost_feasible_filter(
    predictions: pl.DataFrame,
    case_study: str,
    prediction_hash: str | None,
) -> pl.DataFrame:
    # 中文说明
    # 将预测限制在已冻结的、按数据划分分别确定的成本可行股票池。
    #
    # 从预测集的登记记录解析所属划分，从 ``setup.yaml::universe.cost_feasible.{split}`` 读取股票清单。无法解析划分或缺少清单就抛错，因为静默回退到全股票池会改变登记结果。
    """Restrict predictions to the frozen, per-split cost-feasible universe.

    The split is resolved from the prediction set's registry entry; the
    symbol list is read from ``setup.yaml::universe.cost_feasible.{split}``.
    Raises if the split cannot be resolved or the list is absent — a silent
    full-universe fallback would change the registered result.
    """
    from pathlib import Path as _Path

    import yaml as _yaml

    from case_studies.utils.cv_window import lookup_split
    from utils import CASE_STUDIES_DIR

    if not prediction_hash:
        raise ValueError(
            "universe_filter='cost_feasible' requires a prediction_hash to "
            f"resolve the split for case_study={case_study!r}; got none."
        )
    split = lookup_split(case_study, prediction_hash)
    if split not in ("validation", "holdout"):
        raise ValueError(
            f"universe_filter='cost_feasible' could not resolve split for "
            f"prediction_hash={prediction_hash!r} (case_study={case_study!r}); "
            f"lookup_split returned {split!r}. The prediction set must be "
            f"registered with a 'validation' or 'holdout' split first."
        )
    setup = _yaml.safe_load(
        (_Path(CASE_STUDIES_DIR) / case_study / "config" / "setup.yaml").read_text()
    )
    symbols = (((setup.get("universe") or {}).get("cost_feasible")) or {}).get(split)
    if not symbols:
        raise KeyError(
            f"setup.yaml::universe.cost_feasible.{split} missing/empty for "
            f"case_study={case_study!r}; required when "
            f"signal.universe_filter='cost_feasible'."
        )
    filtered = predictions.filter(pl.col("symbol").is_in(list(symbols)))
    if filtered.is_empty() and not predictions.is_empty():
        raise ValueError(
            f"universe_filter='cost_feasible' produced an empty frame for "
            f"case_study={case_study!r} split={split!r}: the prediction set's "
            f"symbols do not intersect the frozen cost-feasible list (e.g. a "
            f"point-in-time ticker mismatch like FB/META). Refusing to run a "
            f"zero-row backtest — same 'no silent fallback' intent as above."
        )
    return filtered


def apply_universe_filter(
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    case_study: str,
    signal_config: dict | None,
    prediction_hash: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 回测前按规格声明的股票池限制筛选预测。
    #
    # 当 ``signal_config["universe_filter"] == "liquid"`` 时（sp500_options 在 O'Donovan–Yu／Muravyev–Pearson 持有至到期成本阶梯中的第 3 档），每次调仓只允许选择股票池中报价价差最窄的子集。分位阈值来自 ``setup.yaml::backtest.sweep.htm_cost_cascade.liquid_quantile``，价格面板的价差列为 ``instr_rel_spread``。
    #
    # 当 ``signal_config["universe_filter"] == "cost_feasible"`` 时（nasdaq100_microstructure），预测仅限 ``setup.yaml::universe.cost_feasible.{validation,holdout}`` 中已提交、按划分分别冻结的证券清单。清单由各窗口严格开始前的往返交易成本确定，取成本最低者，不含前视信息（见 ``build_cost_feasible_universe.py``）；预测集属于哪个划分，通过登记行的 ``lookup_split`` 解析。与 ``liquid`` 一样，进入回测哈希的仅是过滤器*名称*，而非解析得到的证券清单。
    #
    # 不适用过滤时原样返回预测。逻辑内置于 ``run_backtest``，扫描笔记本、案例留出笔记本和临时脚本均可仅靠策略规格获得与 sp500_options 专用流程一致的过滤。
    """Apply spec-declared universe restriction to predictions before backtest.

    When ``signal_config["universe_filter"] == "liquid"`` (sp500_options
    rung-3 in the O'Donovan-Yu / Muravyev-Pearson HTM cost cascade), the
    backtest must restrict each rebalance date to the tightest-quoted
    subset of the universe. The quantile lives in
    ``setup.yaml::backtest.sweep.htm_cost_cascade.liquid_quantile``; the
    spread column is ``instr_rel_spread`` on the prices frame.

    When ``signal_config["universe_filter"] == "cost_feasible"``
    (nasdaq100_microstructure), the backtest restricts predictions to a
    FROZEN, per-split symbol list committed under
    ``setup.yaml::universe.cost_feasible.{validation,holdout}``. The list is
    the cost-feasible universe — the cheapest-to-trade names by round-trip
    cost, profiled strictly before each window (no look-ahead — see
    ``build_cost_feasible_universe.py``); the split is resolved from the
    prediction set's registry entry via ``lookup_split``. Like ``liquid``,
    only the filter *name* enters the backtest hash, not the resolved symbols.

    Returns predictions unchanged when no filter applies. Built into
    ``run_backtest`` so any caller — sweep notebooks, the case studies' holdout
    notebooks, ad-hoc scripts — gets the same filter as the bespoke sp500_options
    pipeline, driven purely by the strategy spec.
    """
    if not signal_config:
        return predictions
    uf = str(signal_config.get("universe_filter", "")).strip().lower()
    if uf in ("", "full", "none"):
        return predictions
    if uf == "cost_feasible":
        return _apply_cost_feasible_filter(predictions, case_study, prediction_hash)
    if uf != "liquid":
        raise ValueError(
            f"universe_filter={uf!r} not supported. Allowed: 'liquid', 'cost_feasible', or 'full'."
        )
    if "instr_rel_spread" not in prices.columns:
        raise ValueError(
            f"universe_filter='liquid' requires 'instr_rel_spread' on the prices "
            f"frame for case_study={case_study!r}; got columns={list(prices.columns)}."
        )
    # 有意固定读取仓库中的副本，不通过 get_case_study_dir/get_htm_cost_cascade 解析。liquid_quantile 不是回测规格的一部分，不进入 backtest_hash；若允许实验副本随意更改，就会在实验继承的登记库中，使不同分位数对应相同哈希。要让实验可编辑，须先把值纳入 strategy.signal 与哈希，并移除 sp500_options 的 12_backtest.py 和 13_portfolio_management.py 中写死的 LIQUID_QUANTILE 前置过滤。这是身份机制的改变，不能只改配置。
    from pathlib import Path as _Path

    import yaml as _yaml

    from utils import CASE_STUDIES_DIR

    setup = _yaml.safe_load(
        (_Path(CASE_STUDIES_DIR) / case_study / "config" / "setup.yaml").read_text()
    )
    cascade = (((setup.get("backtest") or {}).get("sweep") or {}).get("htm_cost_cascade")) or {}
    if "liquid_quantile" not in cascade:
        raise KeyError(
            f"setup.yaml::backtest.sweep.htm_cost_cascade.liquid_quantile missing for "
            f"case_study={case_study!r}; required when signal.universe_filter='liquid'."
        )
    liquid_quantile = float(cascade["liquid_quantile"])

    # 逐日计算相对半价差分位数，用 rank('min') 处理并列。先将时间戳归一到日期再分组，使传入日内或未归一化价格柱的调用者也得到当日横截面排名，与 sp500_options 专用扫描一致。把 ``(date, symbol)`` 合并至每个 (date, symbol) 一行；同一证券同日有多根价格柱时取最小半价差，使排名分母按证券数而非价格柱数计量。
    half = (
        prices.select(
            pl.col("timestamp").cast(pl.Date).alias("_date"),
            pl.col("symbol"),
            (pl.col("instr_rel_spread") / 2).alias("_hs"),
        )
        .group_by(["_date", "symbol"])
        .agg(pl.col("_hs").min())
    )
    liquid_keys = (
        half.with_columns(
            (pl.col("_hs").rank("min").over("_date") / pl.col("_hs").count().over("_date")).alias(
                "_q"
            )
        )
        .filter(pl.col("_q") <= liquid_quantile)
        .select([pl.col("_date").alias("timestamp"), pl.col("symbol")])
    )
    if liquid_keys["timestamp"].dtype != predictions["timestamp"].dtype:
        # 预测时间戳一般为午夜的 Datetime("us")，因此从 Date 转回相应类型，使半连接的键类型精确一致。
        if predictions["timestamp"].dtype == pl.Datetime("us"):
            liquid_keys = liquid_keys.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        else:
            liquid_keys = liquid_keys.cast({"timestamp": predictions["timestamp"].dtype})
    liquid_keys = _align_symbol_dtype(
        predictions,
        liquid_keys,
        case_study=case_study,
        target_side="predictions",
        other_side="prices",
    )
    return predictions.join(liquid_keys, on=["timestamp", "symbol"], how="semi")


# ---------------------------------------------------------------------------
# 回测核心函数
# ---------------------------------------------------------------------------


def resolved_allow_short_selling(
    strategy_spec: dict,
    precomputed_weights: pl.DataFrame | None = None,
) -> bool:
    # 中文说明
    # 返回解析后的策略规格所隐含的账户卖空许可标志。
    #
    # 此标志参与确定身份，因此必须只有一种实现。调用者若在交给 :func:`run_backtest` 前先计算规格哈希，也必须通过本函数推导此标志，否则参与哈希的规格可能不同于实际执行的规格。
    """Return the account short-selling flag implied by a resolved strategy spec.

    Identity-defining, so it has exactly one implementation: callers that hash a
    spec before handing it to :func:`run_backtest` must derive the flag through
    this function, or the spec they hashed and the spec that runs will differ.
    """
    signal_config = strategy_view(strategy_spec)["signal"]
    allow_short = bool(
        strategy_spec["backtest_config"]["account"].get("allow_short_selling", False)
    ) or bool(signal_config.get("long_short", False))
    allow_short = allow_short or (
        str(signal_config.get("direction", "long_only")).strip().lower() == "short_only"
    )
    if precomputed_weights is not None:
        allow_short = allow_short or bool(precomputed_weights.filter(pl.col("weight") < 0).height)
    return allow_short


def _restore_ruin_nans(metrics: dict) -> dict:
    # 中文说明
    # 把 SQLite 写入时转作 NULL 的 NaN 恢复回来。
    #
    # `compute_portfolio_metrics` 将已停止路径的排名指标设为 NaN，正是为了让笔记本用 `f"{sharpe:.3f}"` 格式化时能打印 `nan`，而不因 None 报错。SQLite 入库则将该 NaN 保存成 NULL；已有完整结果就跳过的分支从登记库读回指标，不再重算，于是曾把 None 原样交给同一段输出代码。结果是同一破产运行从头执行时能够打印，从缓存重放却会失败，这是上文缺陷的相邻情形。
    #
    # 仅当 `ruin` 明确表明该 NULL 是有意写入的才恢复。其他地方的 NULL 表示指标从未计算，擅自补成 NaN 会给人已经测量过的错觉。
    """Put the NaNs back that SQLite turned into NULLs on the way in.

    `compute_portfolio_metrics` reports a stopped path's ranking metrics as NaN
    precisely so a notebook formatting `f"{sharpe:.3f}"` prints `nan` rather than
    raising on a None. SQLite stores that NaN as NULL, so the skip-if-complete
    branch - which reads the metrics back out of the registry rather than
    recomputing them - handed the None straight to those same lines. A cached
    bankrupt run therefore failed where a fresh one printed
    the neighbour of the defect above.

    Only where `ruin` says the NULL was written on purpose. Everywhere else a
    NULL means the metric was never computed, and inventing a NaN for it would
    claim a measurement that was not made.
    """
    if metrics.get("ruin") != 1.0:
        return metrics
    from case_studies.utils.registry.store import _BACKTEST_UNCERTAINTY_COLUMNS

    for name in (*RUIN_UNRANKABLE_METRICS, *_BACKTEST_UNCERTAINTY_COLUMNS):
        if name in metrics and metrics[name] is None:
            metrics[name] = float("nan")
    return metrics


def apply_traded_universe(
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    signal_config: dict | None,
    *,
    case_study: str,
) -> pl.DataFrame:
    # 中文说明
    # 将*预测*缩窄至运行规格声明的交易范围。
    #
    # 如果 ``signal_config`` 没有声明 ``traded_universe``，原样返回预测。所有全量运行及引入该键之前的规格都属此列。
    #
    # 声明是关于面板的主张，须实际核对。这里的摘要与调用者用于哈希的摘要均按已排序证券清单计算。若面板不是调用者声明的那份，就停止运行，防止把结果登记在实际描述另一组合的身份下。该键的目的就是使同一预测上的缩减运行与完整运行具有不同哈希。
    #
    # 向量化路径只用预测计算 ``gross_ret = weight * y_true``，从不查询 ``prices``，所以只有在这里缩窄，``MAX_SYMBOLS`` 才真正缩减运行。事件引擎路径中没有价格的证券本来就无法成交，因此影响很小。两条路径都做这一步，可使笔记本从面板读取的 ``n_assets`` 描述扫描实际排序的横截面，判断哪些 ``top_k`` 可行时才有意义。
    """Narrow *predictions* to the universe the spec says this run trades.

     Returns them unchanged when ``signal_config`` declares no ``traded_universe``,
     which is every full run and every spec written before the key existed.

     A declaration is a claim about the panel, so it is checked against the panel
     rather than trusted: the digest here and the one the caller hashed both cover
     the sorted symbol list, so a panel that is not the one the caller declared stops
     the run instead of registering a result under an identity that describes a
     different portfolio. That is the whole point of the key - a reduced run must not
     be able to hash like the full run over the same predictions
    .

     The narrowing itself is what makes ``MAX_SYMBOLS`` reduce on the vectorized path,
     where ``gross_ret = weight * y_true`` is computed from the predictions and never
     consults ``prices``. On the engine path it is close to a no-op, because an
     unpriced name could not fill there anyway; doing it in both places keeps
     ``n_assets`` - which the notebooks read off the panel to decide which ``top_k``
     schemes are feasible - describing the cross-section the sweep actually ranks.
    """
    from case_studies.utils.backtest_presets import traded_universe_declaration

    declared = (signal_config or {}).get("traded_universe")
    if not declared:
        return predictions
    if "symbol" not in prices.columns:
        raise ValueError(
            f"{case_study}: the spec declares a traded universe but the price panel has no "
            f"'symbol' column; got columns={list(prices.columns)}"
        )
    panel = traded_universe_declaration(prices)
    if panel["digest"] != declared.get("digest"):
        raise ValueError(
            f"{case_study}: the price panel is not the universe this spec declares. "
            f"Declared {declared.get('n_symbols')} symbols "
            f"(digest {declared.get('digest')}), panel holds {panel['n_symbols']} "
            f"(digest {panel['digest']}). The declaration is part of backtest_hash, so "
            "running against a different panel would register this portfolio under "
            "another one's identity."
        )
    universe = prices.select("symbol").unique()
    if universe["symbol"].dtype != predictions["symbol"].dtype:
        universe = _align_symbol_dtype(
            predictions,
            universe,
            case_study=case_study,
            target_side="predictions",
            other_side="price panel",
        )
    return predictions.join(universe, on="symbol", how="semi")


def warn_if_the_panel_does_not_bound_the_universe(
    predictions: pl.DataFrame, prices: pl.DataFrame, *, case_study: str, label: str
) -> None:
    # 中文说明
    # 当价格面板未界定向量化回测实际要交易的股票池时，明确提示。
    #
    # 向量化路径从预测数据框计算 ``gross_ret = weight * y_true``，只为获取调仓日历才读取 ``prices``，而面板里有多少证券并不改变决策日期集合。因此 ``load_backtest_prices_for(..., max_symbols=N)`` 只缩减价格表，除此之外并无变化；降低 ``MAX_SYMBOLS`` 的预览仍会执行完整正式扫描，每次回测的成本也相同。2026-08-24 在 us_firm_characteristics/11_backtest 实测 8 套预测 × 4 种方案，把证券数设为 300 或 3,708，全部 32 项回测的夏普、CAGR 和回撤逐位相同，分别用时 21 秒与 19 秒。
    #
    # 此处仅提示，因为引擎不能独自决定该怎么处理。曾尝试两种干预，但都不合适：
    #
    # * **把预测直接缩窄到面板**，会使实际交易范围改变组合，却没有进入回测身份。调用者在本模块看到运行前已算好哈希，例如 ``us_firm_characteristics/11_backtest.py:273`` 计算 ``backtest_hash_from_parts`` 并跳过匹配项，缩减预览就会得到全股票池结果。到 ``run_backtest`` 才写入股票池对这个检查为时已晚；况且证券数也不能确定集合：``{A, B}`` 和 ``{A, C}`` 是不同组合。
    # * **拒绝运行**会阻止这样配置的合法预览。2026-09-07 在 CI 实测，`us_firm_characteristics` 的测试夹具价格面板有 5 只证券，预测有 20 只，直接拒绝令四本笔记本失败。
    #
    # 正确处理需要调用者在规格计算哈希前声明实际交易股票池，因此要修改笔记本。在那之前，参数于此路径不起作用，本函数会及时说明。
    #
    # 刻意用两种方式发出提示。2026-09-07 检查 ``case_studies/*/[0-9]*.py``，调用 ``run_backtest`` 或 ``run_plumbing_test`` 的 35 本笔记本中，22 本在导入时设置了全局 ``warnings.filterwarnings("ignore")``：
    #
    #     cme_futures                    1 / 1    fx_pairs                0 / 5
    #     etfs                           5 / 5    us_equities_panel       0 / 4
    #     nasdaq100_microstructure       5 / 5    crypto_perps_funding    1 / 5
    #     sp500_equity_option_analytics  5 / 5
    #     us_firm_characteristics        5 / 5
    #
    # 五个案例中所有调用回测的笔记本都过滤警示，两个案例完全不滤，而 ``crypto_perps_funding`` 仅在 ``18_holdout_backtest.py`` 过滤。照原文的统计说法，若只发警示，七个中有五个的读者将看不到，函数又不知道当前是哪一种。总计 195 本编号的案例笔记本中有 76 本安装过滤；递归 grep 还会找到一个已归档的笔记本及读者正看到的这行，从而得到 78。库调用者与测试读取 ``warnings`` 通知；直接打印能穿过过滤保留在渲染单元。每个（案例、标签、面板宽度、预测宽度）只发一次，避免扫描每种方案调用一次 ``run_backtest`` 而重复几十遍。
    """Say when a price panel is not the universe a vectorized run will trade.

    The vectorized path computes ``gross_ret = weight * y_true`` from the
    predictions frame and reads ``prices`` only for the rebalance calendar, which
    is the same set of decision dates whichever symbols are in the panel. So
    ``load_backtest_prices_for(..., max_symbols=N)`` reduces the price frame and
    nothing else, and a preview taken at a reduced ``MAX_SYMBOLS`` is the
    production sweep with the production cost per backtest. Measured on
    us_firm_characteristics/11_backtest, 2026-08-24: 8 predictions x 4 schemes at
    300 symbols and at 3,708 gave bit-identical Sharpe, CAGR and drawdown across
    all 32 backtests, in 21 s against 19 s.

    This warns and does not act, which is a decision the engine cannot make on
    its own. Both ways of acting were tried and both are wrong here:

    * **Narrowing the predictions to the panel** makes the traded universe decide
      the portfolio without entering the backtest identity. The caller hashes its
      specification before this module sees the run -
      ``us_firm_characteristics/11_backtest.py:273`` computes
      ``backtest_hash_from_parts`` and skips a matching run - so a reduced preview
      would be served the full-universe result. Stamping the universe inside
      ``run_backtest`` is too late for that check, and a symbol count is not a
      universe in any case: ``{A, B}`` and ``{A, C}`` are different portfolios.
    * **Refusing the run** stops a preview that is legitimately configured this
      way. Measured on CI 2026-09-07: the `us_firm_characteristics` fixture holds
      a 5-symbol price panel against 20-symbol predictions, and refusing took
      four notebooks down.

    What closes this is the caller declaring the universe it trades, in the spec,
    before it hashes - which is a notebook change. Until then the parameter is
    inert here and this says so at the moment it happens.

    Said twice, on purpose. 22 of the 35 notebooks that call ``run_backtest`` or
    ``run_plumbing_test`` install a blanket ``warnings.filterwarnings("ignore")``
    at import, measured 2026-09-07 over ``case_studies/*/[0-9]*.py``::

        cme_futures                    1 of 1    fx_pairs                0 of 5
        etfs                           5 of 5    us_equities_panel       0 of 4
        nasdaq100_microstructure       5 of 5    crypto_perps_funding    1 of 5
        sp500_equity_option_analytics  5 of 5
        us_firm_characteristics        5 of 5

    Five case studies filter every backtest-calling notebook they have, two filter
    none, and ``crypto_perps_funding`` filters only ``18_holdout_backtest.py``. So
    a diagnostic that only warns is silent for the readers of five of the seven,
    and which of the seven this is being read in is not something this function
    can know. (76 of the 195 numbered case-study notebooks install it in total; a
    recursive grep also finds an archived notebook and the line you are reading,
    which is why that count comes back as 78.)
    The ``warnings`` call is what a library caller and the tests read; the print is
    what survives the filter and lands in the rendered cell. It is emitted once per
    (case study, label, panel width, prediction width) because a sweep calls
    ``run_backtest`` once per scheme and would otherwise repeat it dozens of times.
    """
    if "symbol" not in prices.columns or prices.is_empty() or predictions.is_empty():
        return
    priced = prices.select("symbol").unique()
    if priced["symbol"].dtype != predictions["symbol"].dtype:
        priced = _align_symbol_dtype(
            predictions,
            priced,
            case_study=case_study,
            target_side="predictions",
            other_side="price panel",
        )
    unpriced = predictions.join(priced, on="symbol", how="anti")
    if unpriced.is_empty():
        return
    message = (
        f"{case_study}/{label}: the price panel carries {priced.height} symbols and the "
        f"predictions carry {predictions['symbol'].n_unique()}, {unpriced['symbol'].n_unique()} "
        "of which it cannot price. The vectorized path takes its universe and its P&L from "
        "the predictions, so this run trades every predicted name at the full cost per "
        "backtest and the narrower panel reduces nothing. "
        "TOP_N_PREDICTIONS is the knob that reduces this stage."
    )
    warn_the_reader(
        message,
        source="warn_if_the_panel_does_not_bound_the_universe",
        # 去重使用较粗的键，因为提示中的计数可能每次调用都变：每个（案例、标签、面板宽度、预测宽度）一行，避免每个扫描方案打印一次。
        key=(case_study, label, priced.height, int(predictions["symbol"].n_unique())),
    )


def run_backtest(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    prices: pl.DataFrame,
    predictions: pl.DataFrame,
    label: str = "",
    register: bool = True,
    initial_cash: float = 1_000_000.0,
    calendar: str = "NYSE",
    precomputed_weights: pl.DataFrame | None = None,
    funding_rates: pl.DataFrame | None = None,
    force_rebacktest: bool = False,
    resolved_spec_only: bool = False,
    contract_specs: dict | None = None,
    option_lifecycle: pl.DataFrame | None = None,
) -> BacktestRunResult:
    # 中文说明
    # 回测核心：预测 → 权重 → 引擎或向量化执行 → 结果。
    #
    # 所有回测用途（演示、扫描及下游章节）均通过这唯一入口。参数扫描仅在循环中用不同 strategy_specs 调用，不自行实现回测公式。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识，如 "etfs"。
    # prediction_hash : str
    #     被回测的预测集哈希。
    # strategy_spec : dict
    #     确定身份的配置，含信号、执行及成本部分。
    # prices : pl.DataFrame
    #     价格数据 [timestamp, symbol, open, high, low, close, volume]。
    # predictions : pl.DataFrame
    #     预测数据 [timestamp, symbol, y_score, y_true, ...]。
    # label : str
    #     标签名，向量化模式按它抽稀。
    # register : bool
    #     是否将结果写入 registry.db。
    # initial_cash : float
    #     组合初始价值。
    # calendar : str
    #     汇总日收益所用的交易日历。
    # precomputed_weights : pl.DataFrame，可选
    #     预先计算的仓位权重 [timestamp, symbol, weight]。提供时跳过信号与分配计算，直接用其运行事件引擎或向量化路径。第 19 章风险扫描在相同权重上运行不同风险变体，可避免为每个变体重算昂贵的 MVO／HRP。
    # contract_specs : dict，可选
    #     各资产的合约规格，包括期货乘数、最小跳动单位。期货案例须传入才能正确换算盈亏。
    # funding_rates : pl.DataFrame，可选
    #     正式的永续期货资金费结算，按持仓方向带符号。
    #
    # 返回值
    # -------
    # BacktestRunResult
    #     统一结果，包括 daily_returns、metrics，以及可选的 engine_result。
    """Core backtest: predictions -> weights -> engine/vectorized -> result.

    This is the SINGLE entry point for ALL backtests — demo, sweep, and
    downstream chapters. Sweep notebooks call this in a loop with different
    strategy_specs; they never contain backtest math themselves.

    Parameters
    ----------
    case_study : str
        Case study identifier (e.g., "etfs").
    prediction_hash : str
        Hash of the prediction set being backtested.
    strategy_spec : dict
        Identity-defining configuration with signal, execution, costs sections.
    prices : pl.DataFrame
        Price data [timestamp, symbol, open, high, low, close, volume].
    predictions : pl.DataFrame
        Predictions [timestamp, symbol, y_score, y_true, ...].
    label : str
        Label name (used for thinning in vectorized mode).
    register : bool
        Whether to register the result in registry.db.
    initial_cash : float
        Starting portfolio value.
    calendar : str
        Trading calendar for daily return aggregation.
    precomputed_weights : pl.DataFrame, optional
        Pre-computed allocation weights [timestamp, symbol, weight].
        When provided, skips signal computation and allocation — goes
        straight to engine/vectorized with these weights. Use this in
        Ch19 risk sweeps where allocation is identical across risk
        variants (avoids re-running expensive MVO/HRP per variant).
    contract_specs : dict, optional
        Per-asset contract specifications (futures multipliers, tick sizes).
        Pass for futures case studies to get correct P&L scaling.
    funding_rates : pl.DataFrame, optional
        Official position-signed perpetual-futures funding settlements.

    Returns
    -------
    BacktestRunResult
        Unified result with daily_returns, metrics, and optional engine_result.
    """
    import time
    from datetime import UTC

    _bt_started_at = datetime.now(UTC).isoformat()
    _bt_t0 = time.perf_counter()

    # 0. 将预测列转换为标准模式；对于分类标签，用标的连续收益替换二元 y_true，使 weight × y_true 表示经济盈亏，而非按仓位加权的准确率代理。参见 ``substitute_continuous_return_for_classification`` 的文档字符串。
    predictions = normalize_prediction_columns(predictions)
    predictions = substitute_continuous_return_for_classification(predictions, case_study, label)
    if resolved_spec_only:
        # 调用者（锁定留出结果的生成器）对这份确切规格计算了哈希，必须取回同一身份。若此处重新推导，就要重读 ensure_backtest_spec 查询的可变预设，因此一次与本回测无关的 setup.yaml 修改也可能悄悄改变锁定回测的身份。
        if not is_backtest_spec(strategy_spec):
            raise ValueError("resolved_spec_only requires an already-canonical backtest spec")
        declared = strategy_spec.get("backtest_config", {}).get("metadata", {})
        if declared.get("prediction_hash") != prediction_hash:
            raise ValueError(
                "resolved backtest specification does not declare the prediction being run"
            )
        # ensure_backtest_spec 原本会从预设填充这些值。跳过它之后，如果规格缺项却传进调仓逻辑，最终会在离起因很远的地方以普通 KeyError 崩溃。因此这里明确要求这些字段，不再偷偷补回默认值。
        rebalance = strategy_spec.get("strategy", {}).get("rebalance") or {}
        missing = {"min_weight_change", "min_trade_value"} - set(rebalance)
        if missing:
            raise ValueError(f"resolved backtest specification omits rebalance {sorted(missing)}")
        strategy_spec = deepcopy(strategy_spec)
    else:
        strategy_spec = ensure_backtest_spec(
            case_study,
            get_backtest_config(case_study),
            strategy_spec,
            prices=prices,
            prediction_hash=prediction_hash,
            initial_cash=initial_cash,
        )
    from case_studies.utils.conformal import ensure_conformal_calibration_identity

    strategy_spec = ensure_conformal_calibration_identity(strategy_spec)
    # 从标准规格重新取得 initial_cash。ensure_backtest_spec 对已标准化规格的幂等分支保留已有的 backtest_config.cash.initial（setup.yaml 通常设为 100K 美元），不会用函数参数覆盖。经纪商从规格中的本金起步，RiskManager 的历史净值高点也必须以同一数值初始化。否则当函数默认值 1M 美元与规格的 100K 美元不同时，在第 1 根价格柱就会看见虚构的 90% 回撤，在实际下单前停止策略。
    initial_cash = float(strategy_spec["backtest_config"]["cash"]["initial"])
    # 步长决定交易哪些时点，因此规格必须记录本次使用的步长，否则步长不同的运行会具有相同哈希，第二次会被跳过。此处写入，不只依赖 build_backtest_spec，因为若干笔记本构造规格时没有传 `label`，只有这里始终同时知道案例和标签。
    if label:
        _declared = declared_rebalance_step(case_study, label)
        if _declared is not None:
            _rb = strategy_spec.setdefault("strategy", {}).setdefault("rebalance", {})
            _rb.setdefault("step", _declared)
    strategy = strategy_view(strategy_spec)
    signal_config = strategy["signal"]
    allow_short = resolved_allow_short_selling(strategy_spec, precomputed_weights)
    strategy_spec["backtest_config"]["account"]["allow_short_selling"] = allow_short

    # 应用规格声明的股票池限制，如 sp500_options 第 3 档的 'liquid' 子集。完全由 strategy.signal.universe_filter 驱动，使专用扫描笔记本和通用 generate_holdout 使用相同代码路径。
    predictions = apply_universe_filter(
        predictions,
        prices,
        case_study,
        strategy.get("signal") or {},
        prediction_hash=prediction_hash,
    )

    # 若规格声明了本次交易的股票池，就按其处理。这能使相同预测上的缩减运行与全量运行产生不同身份，也使向量化路径真正缩减股票池。sp500_options 的 HTM 路径除外，原因同下方提示：其 `prices` 数据框与预测不使用同一类证券代码作索引。
    _symbol_indexed_alike = not (case_study == "sp500_options" and label == "ret_to_expiry")
    if _symbol_indexed_alike:
        predictions = apply_traded_universe(
            predictions, prices, strategy.get("signal") or {}, case_study=case_study
        )

    # 价格面板没有覆盖所有预测，不会自动缩小向量化运行的交易范围，却很容易让参数看起来已经生效，见 `warn_if_the_panel_does_not_bound_the_universe`。一旦规格已声明股票池就不再提示，因为上方已实际缩窄预测，使面板约束运行。此处只需要提醒缩小面板却未声明交易范围的调用者。
    if (
        strategy.get("rebalance", {}).get("mode") == "vectorized"
        and _symbol_indexed_alike
        and not (strategy.get("signal") or {}).get("traded_universe")
    ):
        warn_if_the_panel_does_not_bound_the_universe(
            predictions, prices, case_study=case_study, label=label
        )

    # 若已有完整结果则跳过：只要 backtest_hash 已有完整产物，直接返回缓存结果，除非指定 force_rebacktest。
    if register and not force_rebacktest:
        from case_studies.utils.registry import backtest_dir as _bt_dir_fn
        from case_studies.utils.registry import backtest_run_status
        from case_studies.utils.registry.store import _case_dir, _open_registry

        _bt_status = backtest_run_status(case_study, prediction_hash, strategy_spec)
        if _bt_status.complete:
            _cached_dir = _bt_dir_fn(case_study, _bt_status.backtest_hash)
            _cached_returns = _cached_dir / "daily_returns.parquet"
            if _cached_returns.exists():
                # 显示文字：跳过回测（`{_bt_status.summary()}`），复用已缓存结果
                print(f"  SKIP backtest ({_bt_status.summary()}) — reusing cached result")
                cached_df = pl.read_parquet(_cached_returns)
                # 从登记库加载已缓存指标
                _db = _open_registry(_case_dir(case_study))
                try:
                    _metric_cols = [
                        r[1] for r in _db.execute("PRAGMA table_info(backtest_metrics)").fetchall()
                    ]
                    _metric_cols = [
                        c for c in _metric_cols if c not in ("backtest_hash", "computed_at")
                    ]
                    if _metric_cols:
                        _q = f"SELECT {', '.join(_metric_cols)} FROM backtest_metrics WHERE backtest_hash = ?"
                        _row = _db.execute(_q, (_bt_status.backtest_hash,)).fetchone()
                        cached_metrics = (
                            _restore_ruin_nans(dict(zip(_metric_cols, _row, strict=True)))
                            if _row
                            else {}
                        )
                    else:
                        cached_metrics = {}
                finally:
                    _db.close()
                return BacktestRunResult(
                    daily_returns=cached_df,
                    metrics=cached_metrics,
                    strategy_spec=strategy_spec,
                    prediction_hash=prediction_hash,
                    backtest_hash=_bt_status.backtest_hash,
                    engine_result=None,
                    weights=precomputed_weights,
                    execution_mode=strategy.get("rebalance", {}).get("mode", "unknown"),
                )

    rebal_spec = strategy.get("rebalance", {})

    if precomputed_weights is not None:
        # 跳过信号与配置计算，直接使用传入权重
        weights = precomputed_weights
    elif signal_config.get("method") == "slot_persistent_signal_exit":
        # 选取交易槽位本身就是仓位配置，因此跳过第 17 章分配器。槽位机制的 `weight_per_slot` 已承担简单分配器的作用。机制见 case_studies/utils/slot_strategy.py，设计选择见规则与标准文档。
        from case_studies.utils.slot_strategy import build_persistent_slot_weights_hybrid

        slot_kwargs: dict = {}
        for required in ("long_q", "lookback_days", "bars_per_day", "max_slots", "hold_bars"):
            # 同时拒绝未传值及显式传入 None，使手工组装的 signal_config 能在此暴露问题，避免到 build_persistent_slot_weights_hybrid 深处才抛出 TypeError。
            if signal_config.get(required) is None:
                msg = (
                    f"signal method 'slot_persistent_signal_exit' requires a "
                    f"non-null {required!r} in signal_config; got {sorted(signal_config)}"
                )
                raise KeyError(msg)
            slot_kwargs[required] = signal_config[required]
        for opt in (
            "weight_per_slot",
            "exit_signal_q",
            "take_profit",
            "stop_loss",
            "pred_freshness_max_min",
            "direction",
        ):
            if signal_config.get(opt) is not None:
                slot_kwargs[opt] = signal_config[opt]
        weights, _slot_stats = build_persistent_slot_weights_hybrid(
            predictions,
            prices,
            **slot_kwargs,
        )
    else:
        # 1. 将预测转换为目标权重
        weights = build_target_weights_from_config(predictions, signal_config)

        # 1b. 如已指定，应用仓位分配方法（第 17 章起）
        alloc_spec = strategy.get("allocation")
        if alloc_spec:
            weights = _apply_allocation(
                weights,
                predictions,
                prices,
                alloc_spec,
                cadence=rebal_spec.get("cadence", ""),
                label=label,
                case_study=case_study,
                prediction_hash=prediction_hash,
                rebalance_step=rebal_spec.get("step"),
            )

    # 2. 分派到事件引擎或向量化路径
    bt_cfg = strategy_spec["backtest_config"]
    commission_block = bt_cfg["commission"]
    slippage_block = bt_cfg["slippage"]
    if commission_block.get("model") == "per_share":
        cost_spec = {
            "model": "per_share_plus_spread",
            "per_share": float(commission_block["per_share"]),
            "default_half_spread_usd": float(slippage_block.get("spread", 0.0)),
            "asset_spreads": dict(slippage_block.get("spread_by_asset", {}) or {}),
            "spread_convention": slippage_block.get("spread_convention", "half_spread"),
        }
    else:
        cost_spec = {
            "model": "percentage",
            "commission_bps": float(commission_block["rate"]) * 10_000.0,
            "slippage_bps": float(slippage_block["rate"]) * 10_000.0,
        }

    if rebal_spec["mode"] == "vectorized":
        if funding_rates is not None:
            raise ValueError("vectorized backtests cannot execute funding cashflows")
        if (
            "_state_transition" in weights.columns
            and weights.filter(pl.col("_state_transition")).height
        ):
            raise ValueError("vectorized backtests cannot sequence state transitions")
        # sp500_options 持有至到期的卖出跨式策略使用专门的多批次每日盯市回测路径：5 个批次重叠持仓，逐批每日核算权利金和对冲盈亏，并计入开仓价差及对冲调仓成本。简单的 weights × y_true 向量化路径无法表示该策略，因为 y_true 只是一个 30 天期收益，不是每日盈亏序列。
        if case_study == "sp500_options" and label == "ret_to_expiry":
            from case_studies.sp500_options._htm_backtest import OPTION_DECISION_COLUMNS

            # 卖出跨式的规格只表示策略决策对应有类型的期权合约，并不保证当前数据框就是这种合约决策。若 `run_backtest` 收到作为 `precomputed_weights` 的决策产物，它确实包含行权价、到期日及两条腿的报价。但若 `run_backtest` 自行从预测计算权重（如第 20 章的留出重训），数据框仅有 `[timestamp, symbol, weight]`，完全没有这些字段。曾只看声明类型就将其传给 `run_htm_daily_mtm`，导致留出运行因缺少十列而遭拒。现在直接检查数据框，这与该函数所查的条件相同，二者不会矛盾。若传 `None`，则走原有回退路径，从 `contract_returns.parquet` 按规格中的方法和 top_k 挑选各批次，与决策产物记录的选择一致。
            decision_kind = (strategy_spec.get("decision_artifact") or {}).get("kind")
            typed_decisions = decision_kind == "short_straddles" and not (
                OPTION_DECISION_COLUMNS - set(weights.columns)
            )
            result = _run_htm_daily_mtm(
                case_study=case_study,
                predictions=predictions,
                signal_config=signal_config,
                initial_cash=initial_cash,
                risk_spec=strategy.get("risk", {}),
                allocation_spec=strategy.get("allocation", {}),
                label=label,
                prediction_hash=prediction_hash,
                option_decisions=weights if typed_decisions else None,
                option_lifecycle=option_lifecycle,
                option_accounting=strategy_spec.get("options_accounting"),
            )
        else:
            result = _run_vectorized(
                weights=weights,
                predictions=predictions,
                prices=prices,
                cost_spec=cost_spec,
                cadence=rebal_spec.get("cadence", ""),
                label=label,
                case_study=case_study,
                initial_cash=initial_cash,
                risk_spec=strategy.get("risk", {}),
                prediction_hash=prediction_hash,
                rebalance_step=rebal_spec.get("step"),
            )
    else:
        result = _run_engine(
            weights=weights,
            prices=prices,
            predictions=predictions,
            strategy_spec=strategy_spec,
            rebalance_spec=rebal_spec,
            risk_spec=strategy.get("risk", {}),
            allow_short=allow_short,
            initial_cash=initial_cash,
            calendar=calendar,
            contract_specs=contract_specs,
            case_study=case_study,
            label=label,
            funding_rates=funding_rates,
        )

    # 构建指标字典
    metrics = result["metrics"]

    # 构建每日收益数据框
    daily_returns = result["daily_returns"]

    # 从引擎结果提取交易日志、成交记录、净值和组合状态（向量化路径均为 None）
    trades_df = result.get("trades_df")
    fills_df = result.get("fills_df")
    equity_df = result.get("equity_df")
    portfolio_state_df = result.get("portfolio_state_df")

    # 3. 登记
    backtest_hash = None
    if register:
        _refuse_an_allocation_that_produced_no_target(weights, daily_returns, strategy_spec)
        from case_studies.utils.registry import (
            compute_backtest_fold_metrics,
            register_backtest_fold_metrics,
            register_backtest_run,
        )

        _bt_elapsed_s = time.perf_counter() - _bt_t0
        backtest_hash = register_backtest_run(
            case_study,
            prediction_hash,
            strategy_spec,
            returns=daily_returns,
            trades=trades_df,
            fills=fills_df,
            equity=equity_df,
            portfolio_state=portfolio_state_df,
            weights=weights,
            metrics=metrics,
            started_at=_bt_started_at,
            elapsed_s=_bt_elapsed_s,
        )

        # 计算并登记各折回测指标。年化取决于*收益序列*频率。`daily_returns` 每个交易日一行，与调仓频率无关；以前按月调仓、每日计算收益的策略误用 12 而非 252 做年化。夏普、Sortino 及波动率都随年化系数平方根缩放，因此恰好低估 sqrt(252/12) = 4.583 倍。CAGR 的年化系数进入复利指数，误差不是固定倍数；Calmar 用 CAGR 除以最大回撤，也继承相应误差。total_return 与 max_drawdown 不受影响。现在采用与整段指标相同的解析器及数据框，两者保持一致。
        fold_metrics = compute_backtest_fold_metrics(
            daily_returns,
            case_study,
            label=label,
            periods_per_year=resolve_periods_per_year(case_study, daily_returns),
        )
        if fold_metrics:
            register_backtest_fold_metrics(case_study, backtest_hash, fold_metrics)

    return BacktestRunResult(
        daily_returns=daily_returns,
        metrics=metrics,
        strategy_spec=strategy_spec,
        prediction_hash=prediction_hash,
        backtest_hash=backtest_hash,
        engine_result=result.get("engine_result"),
        weights=weights,
        execution_mode=rebal_spec["mode"],
    )


# ---------------------------------------------------------------------------
# 事件引擎执行路径
# ---------------------------------------------------------------------------


def _run_engine(
    weights: pl.DataFrame,
    prices: pl.DataFrame,
    predictions: pl.DataFrame,
    strategy_spec: dict,
    rebalance_spec: dict,
    risk_spec: dict,
    allow_short: bool,
    initial_cash: float,
    calendar: str,
    contract_specs: dict | None = None,
    *,
    case_study: str | None = None,
    label: str | None = None,
    funding_rates: pl.DataFrame | None = None,
) -> dict:
    # 中文说明
    # 通过 ml4t-backtest Engine 运行回测。
    """Run backtest via ml4t-backtest Engine."""
    from ml4t.backtest import DataFeed, Engine, RebalanceConfig, Strategy, TargetWeightExecutor

    from case_studies.utils.backtest_loaders import (
        extract_daily_returns_frame,
        infer_session_alignment,
    )

    config = runtime_backtest_config(strategy_spec)
    profile_rebalance_mode = config.rebalance_mode

    # 强制使用交易时段，删除时段外价格柱，例如 CME 的周六。此操作与 ``ensure_backtest_spec`` 中相同调整具有幂等性；这里另作一道保护，保证即使传入未经标准化的规格，引擎也能收到正确设置。
    apply_calendar_session_enforcement(config, calendar)

    # 从数据框预先计算权重字典
    price_timestamp_dtype = prices.schema["timestamp"]
    feed_is_date = price_timestamp_dtype == pl.Date
    feed_timezone = (
        price_timestamp_dtype.time_zone if isinstance(price_timestamp_dtype, pl.Datetime) else None
    )
    raw_weight_dict = _target_weights_by_timestamp(weights)
    weight_dict = {
        _engine_timestamp(
            timestamp,
            feed_is_date=feed_is_date,
            feed_timezone=feed_timezone,
            configured_timezone=config.resolved_timezone,
        ): targets
        for timestamp, targets in raw_weight_dict.items()
    }

    # 先按交易日历解析调仓计划，再按 setup.yaml::labels.rebalance_step 中标签的非重叠步长抽稀。与向量化路径的 thin_to_rebalance_dates() 两步抽稀保持一致，见 backtest_loaders.thin_to_rebalance_dates。否则多步标签会把调仓频率放大 step 倍，例如 fwd_ret_60m 采用 15 分钟决策间隔、step=4 时。
    #
    # 调仓日程根据标准的*预测*时间轴推导，并不取自 weight_dict.keys()。资产配置类方法（score_weighted、HRP、MVO、inverse_vol、risk_parity）在 _apply_allocation 内已通过 thin_to_rebalance_dates 筛出互不重叠的调仓日期。若根据这些已十分稀疏的权重日期确定日程，再调用一次 gather_every(step)，相当于按 step² 抽稀，交易频率将降至原计划的约 1/step（相差 ~step×）。on_data 回调已检查 ``timestamp in weight_dict``，没有权重的日期会自动跳过。
    from case_studies.utils.backtest_loaders import (
        resolve_decision_schedule,
        resolved_rebalance_step,
    )

    cadence = rebalance_spec.get("cadence", "monthly_month_end")
    all_pred_ts = pl.Series("ts", predictions["timestamp"].unique().sort().to_list())
    step = resolved_rebalance_step(rebalance_spec, case_study, label) if case_study and label else 1
    schedule_dates = resolve_decision_schedule(all_pred_ts, cadence, step, calendar)
    rebalance_schedule = {
        _engine_timestamp(
            timestamp,
            feed_is_date=feed_is_date,
            feed_timezone=feed_timezone,
            configured_timezone=config.resolved_timezone,
        )
        for timestamp in schedule_dates.to_list()
    }
    transition_timestamps = {
        _engine_timestamp(
            timestamp,
            feed_is_date=feed_is_date,
            feed_timezone=feed_timezone,
            configured_timezone=config.resolved_timezone,
        )
        for timestamp in (
            weights.filter(pl.col("_state_transition")).get_column("timestamp").unique().to_list()
            if "_state_transition" in weights.columns
            else []
        )
    }
    rebalance_schedule.update(transition_timestamps)
    if transition_timestamps and config.execution_mode.value != "same_bar":
        raise ValueError("state-transition sequencing requires same-bar engine execution")

    # 按规格构建风险组件（第 19 章）。日志记录每项已安装控制实际触发多少次，以区分从未触发和从未安装，见 `RiskTriggerLog`。
    trigger_log = RiskTriggerLog()
    position_rules = _build_position_rules(risk_spec, trigger_log)
    risk_manager = _build_risk_manager(risk_spec, initial_cash, trigger_log)

    # 调仓阈值来自 setup.yaml::backtest.rebalance，在标准策略的 strategy.rebalance 块中总会存在（由 ensure_backtest_spec() 填入）。
    min_weight_change = float(rebalance_spec["min_weight_change"])
    min_trade_value = float(rebalance_spec["min_trade_value"])

    funding_ledger = None
    if funding_rates is not None:
        from case_studies.crypto_perps_funding.funding_backtest import FundingSettlementLedger

        funding_ledger = FundingSettlementLedger(funding_rates)

    # 构建策略
    class _PrecomputedStrategy(Strategy):
        def __init__(self):
            self._rules_set = False
            self.executor = TargetWeightExecutor(
                config=RebalanceConfig(
                    min_trade_value=min_trade_value,
                    min_weight_change=min_weight_change,
                    allow_fractional=None,  # 沿用 broker.share_type（账户配置）
                    allow_short=allow_short,
                    rebalance_mode=profile_rebalance_mode,
                )
            )

        def on_start(self, broker):
            if funding_ledger is not None:
                funding_ledger.install(broker)

        def on_data(self, timestamp, data, context, broker):
            # 在经纪商模拟器安装持仓规则（仅第一根价格柱操作一次）
            if not self._rules_set:
                if position_rules:
                    broker.set_position_rules(position_rules)
                self._rules_set = True

            if timestamp in transition_timestamps:
                broker.flatten_all_positions(reason="declared state transition")
                broker._process_orders()

            # 每根价格柱检查组合级限制
            if risk_manager:
                positions = {a: p.market_value for a, p in broker.positions.items()}
                risk_results = risk_manager.update(
                    equity=broker.get_account_value(),
                    positions=positions,
                    timestamp=timestamp,
                    broker=broker,
                )
                # 这里有意设置了两项保护。liquidate 检查处理管理器已清仓却仍保持 is_halted=False 的当前价格柱，is_halted 则检查此前某根价格柱触发的暂停是否仍然有效。两项检查各自覆盖不同的情况。
                if any(result.action == "liquidate" for result in risk_results):
                    return
                if risk_manager.is_halted:
                    return

            # 使用交易日历确定日程，只在解析出的日期调仓
            if timestamp not in rebalance_schedule:
                return

            if timestamp in weight_dict:
                targets = {a: w for a, w in weight_dict[timestamp].items() if a in data}
                if targets:
                    self.executor.execute(targets, data, broker)

    # 解析标准的（案例、标签、数据划分）窗口，同一组合上的所有策略共享相同窗口。调用者用 load_backtest_prices_for(cs, label, split=...) 预先对 `prices` 限窗，使读取 Parquet 时能裁掉不需要的行组。引擎检查价格范围不越出标准窗口。仅在无法推导标准窗口时（如标签无交叉验证折，或 prediction_hash 是哨兵值）回退到预测日期的最小／最大值。
    from case_studies.utils.cv_window import canonical_window, lookup_split

    prices_ts_dtype = prices.schema["timestamp"]
    window = None
    if case_study and label:
        prediction_hash = (
            strategy_spec.get("backtest_config", {}).get("metadata", {}).get("prediction_hash")
        )
        split = lookup_split(case_study, prediction_hash) if prediction_hash else None
        if split is not None:
            window = canonical_window(case_study, label, split=split)
        # 若分区未知，例如元数据无 prediction_hash 或 split 标签无法识别，则转入下方按预测日期最小／最大值取范围的分支，避免误用验证窗口为留出回测切片。

    if window is not None:
        win_start, win_end = window
        # 按日期部分比较，以容许日历边缘偏移，例如 win_start=2024-01-01 但因 1 月 1 日休市，Parquet 从 2024-01-02 开始。只有价格超出标准窗口右端才触发上界断言，表示调用者忘了预裁剪右端。刻意不检查下界：滚动波动率分配器（inverse_vol／risk_parity／hrp／mvo_ledoit_wolf）可能需在标准起点前预读历史，确保首次调仓依据数据估计权重，而非以中位数填充。无论多读多少，下面都会把 daily_returns 截取至 [win_start, win_end]。
        prices_dates = prices["timestamp"].dt.date()
        prices_min_date = cast(date | None, prices_dates.min())
        prices_max_date = cast(date | None, prices_dates.max())
        if prices_min_date is None or prices_max_date is None:
            raise RuntimeError(
                f"Empty prices frame for cs={case_study} label={label} "
                f"split={split} — canonical window [{win_start}, {win_end}]."
            )
        if prices_max_date > win_end:
            raise AssertionError(
                f"Prices not pre-windowed for cs={case_study} label={label} "
                f"split={split}: canonical window [{win_start}, {win_end}], "
                f"prices range [{prices_min_date}, {prices_max_date}] — "
                f"upper bound exceeded. Pass end_date to load_backtest_prices() "
                f"or call load_backtest_prices_for(cs, label, split=split)."
            )
    elif predictions.height > 0:
        # 标准窗口不可用时仍截取预测所覆盖的范围，防止使用哨兵值 prediction_hash 的演示笔记本误处理预测前的历史。
        pred_ts = predictions["timestamp"]
        if pred_ts.dtype != prices_ts_dtype:
            pred_ts = pred_ts.cast(prices_ts_dtype)
        prices = prices.filter(
            (pl.col("timestamp") >= pred_ts.min()) & (pl.col("timestamp") <= pred_ts.max())
        )

    # 刻意不提供 signals_df，因为 _PrecomputedStrategy 直接读取 weight_dict；让预测再次经过价格柱迭代器只会浪费关键循环的内存。
    feed = DataFeed(prices_df=prices, feed_spec=config.feed_spec)
    strategy = _PrecomputedStrategy()
    engine = Engine.from_config(feed, strategy, config, contract_specs=contract_specs)
    engine_result = engine.run()

    funding_metrics = funding_ledger.metrics() if funding_ledger is not None else {}

    # 提取日收益
    session_aligned = infer_session_alignment(calendar)
    daily_df = extract_daily_returns_frame(
        engine_result,
        calendar=calendar,
        session_aligned=session_aligned,
    )

    # 将持久化的日收益数据框截取到标准的 (cs, label, split) 窗口，与上方裁剪价格时使用的窗口一致。这样，对同一 (cs, label, split)，无论运行哪种策略，生成的 daily_returns Parquet 文件都覆盖相同日期。比较时只取日期部分，以免 win_end 被隐式转换为当天零点，导致当天稍晚的日内价格柱被丢弃。
    if window is not None:
        daily_df = daily_df.filter(
            (pl.col("timestamp").dt.date() >= window[0])
            & (pl.col("timestamp").dt.date() <= window[1])
        )
    # 写入文件的收益序列与账户记录在同一时点结束，因此 Parquet 文件、全期指标和逐折指标描述的都是同一条收益序列。
    daily_df, _ = stop_returns_at_ruin(daily_df)
    returns_arr = daily_df["daily_return"].to_numpy()

    ppy = overall_periods_per_year(case_study, calendar, daily_df)
    metrics = compute_portfolio_metrics(returns_arr, periods_per_year=ppy, trim_leading_zeros=False)
    metrics.update(funding_metrics)
    metrics.update(trigger_log.as_metrics())

    # 引擎专属指标（无法仅从收益还原的成交细节）
    m = engine_result.metrics
    metrics["num_trades"] = m.get("num_trades", 0)
    metrics["total_commission"] = m.get("total_commission", 0.0)
    metrics["total_slippage"] = m.get("total_slippage", 0.0)

    # avg_turnover 采用目标权重口径：将 sum_i |Δw_i| 按日时间轴取均值，非调仓日为 0。与向量化路径公式相同，使同一登记列在两个引擎中具有一致含义。跳过引擎自己的 `m["avg_turnover"]`（名义金额／净值），因为对杠杆产品它没有相应上界，例如 cme_futures 合约乘数会将其放大 10⁴–10⁵ 倍，无法把该值与向量化行混在同一列比较。
    if weights.height > 0:
        turnover_weights = weights.with_columns(pl.lit(1).alias("_event_order"))
        if "_state_transition" in weights.columns:
            flat_states = []
            transition_timestamps = (
                weights.filter(pl.col("_state_transition"))
                .get_column("timestamp")
                .unique()
                .sort()
                .to_list()
            )
            for transition_timestamp in transition_timestamps:
                previous_state = (
                    weights.filter(pl.col("timestamp") < transition_timestamp)
                    .sort("symbol", "timestamp")
                    .group_by("symbol", maintain_order=True)
                    .last()
                )
                if previous_state.height > 0:
                    flat_states.append(
                        previous_state.with_columns(
                            pl.lit(transition_timestamp)
                            .cast(weights.schema["timestamp"])
                            .alias("timestamp"),
                            pl.lit(0.0).cast(weights.schema["weight"]).alias("weight"),
                            pl.lit(0).alias("_event_order"),
                        ).select(turnover_weights.columns)
                    )
            if flat_states:
                turnover_weights = pl.concat([turnover_weights, *flat_states])
        weights_sorted = turnover_weights.sort("symbol", "timestamp", "_event_order").with_columns(
            abs_change=(
                pl.col("weight") - pl.col("weight").shift(1).over("symbol").fill_null(0.0)
            ).abs(),
        )
        turnover_by_ts = (
            weights_sorted.with_columns(pl.col("timestamp").cast(daily_df.schema["timestamp"]))
            .group_by("timestamp")
            .agg(turnover=pl.col("abs_change").sum())
        )
        # 对齐每日时间轴，将非调仓日按 0 计入均值，与向量化路径中的 port_ret.join(turnover) 一致。
        turnover_aligned = daily_df.join(
            turnover_by_ts,
            on="timestamp",
            how="left",
        ).with_columns(pl.col("turnover").fill_null(0.0))
        mean_turnover = cast(float | None, turnover_aligned["turnover"].mean())
        metrics["avg_turnover"] = float(mean_turnover) if mean_turnover is not None else 0.0
    else:
        metrics["avg_turnover"] = 0.0

    # 提取交易日志
    trades_df = None
    if engine_result.trades:
        try:
            trades_df = engine_result.to_trades_dataframe()
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Trade extraction failed: %s", e)

    # 提取逐笔成交执行记录（自 backtest b11 起可引用报价）
    fills_df = None
    if engine_result.fills:
        try:
            fills_df = engine_result.to_fills_dataframe()
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Fills extraction failed: %s", e)

    # 提取净值曲线与组合状态（按每根价格柱）
    equity_df = None
    portfolio_state_df = None
    try:
        equity_df = engine_result.to_equity_dataframe()
        portfolio_state_df = engine_result.to_portfolio_state_dataframe()
    except Exception as e:
        import logging

        logging.getLogger(__name__).warning("Equity/portfolio state extraction failed: %s", e)

    return {
        "daily_returns": daily_df,
        "metrics": metrics,
        "engine_result": engine_result,
        "trades_df": trades_df,
        "fills_df": fills_df,
        "equity_df": equity_df,
        "portfolio_state_df": portfolio_state_df,
    }


# ---------------------------------------------------------------------------
# 持有至到期、每日盯市的路径（sp500_options / ret_to_expiry）
# ---------------------------------------------------------------------------


def _run_htm_daily_mtm(
    case_study: str,
    predictions: pl.DataFrame,
    signal_config: dict,
    initial_cash: float,
    risk_spec: dict | None = None,
    allocation_spec: dict | None = None,
    label: str | None = None,
    prediction_hash: str | None = None,
    option_decisions: pl.DataFrame | None = None,
    option_lifecycle: pl.DataFrame | None = None,
    option_accounting: dict | None = None,
) -> dict:
    # 中文说明
    # 持有至到期、每日盯市的卖出跨式回测的分派包装器。
    #
    # 实际委托给 ``case_studies.sp500_options._htm_backtest.run_htm_daily_mtm``，由其执行多批次的每日盯市核算：
    #
    # - 周五建立排名前 K 的跨式空头，离到期约 30 天。
    # - 使用标的股票逐日 Delta 对冲（达到阈值时调整）。
    # - 到期现金结算，无须在市场平仓，也不承担退出买卖价差。
    # - 计入完整交易成本：每批次开仓日支付两条期权腿的买卖价差，每次对冲调仓日支付对冲交易价差与股票佣金。
    # - 组合同时持有 5 个批次，每个使用资本的 1/5，合计满仓。
    #
    # 入场与加权方案来自 ``signal_config``，格式与向量化信号分派器一致，即 ``method`` 加 ``top_k`` 或 ``percentile``。
    #
    # 返回与 ``_run_vectorized`` 相同的结构 ``{daily_returns, metrics}``；其中 ``daily_returns`` 含 ``[timestamp, daily_return]`` 两列，所以登记写入路径可与其他回测完全相同地处理它。
    """Dispatch wrapper for the hold-to-expiry daily-MTM short-straddle backtest.

    Delegates to ``case_studies.sp500_options._htm_backtest.run_htm_daily_mtm``,
    which implements the multi-cohort daily-MTM accounting:

    - Friday entry of top-K short straddles, ~30-day DTE.
    - Daily delta hedge via the underlying stock (threshold rehedging).
    - Cash-settle at expiry (no market exit, no exit bid-ask).
    - Full transaction costs: entry option spread (bid-ask on both legs) on
      cohort entry day; hedge-trade spread + equity commission on every
      hedge rebalance day.
    - Book size = 5 concurrent cohorts × 1/5 capital each (fully invested).

    The entry-and-weighting scheme is read from ``signal_config`` (same shape
    as the vectorized signal dispatcher): ``method`` + ``top_k`` / ``percentile``.

    Returns the same shape as ``_run_vectorized``: ``{daily_returns, metrics}``
    where ``daily_returns`` has columns ``[timestamp, daily_return]`` so the
    registry write path treats it identically to any other backtest.
    """
    from case_studies.sp500_options._htm_backtest import run_htm_daily_mtm
    from utils import ML4T_DATA_PATH
    from utils.paths import get_case_study_dir

    # 与上方分类评估标签采用此方法解析的理由相同：标签 Parquet 是生成产物，因此要从 ML4T_OUTPUT_DIR 指定的位置读取。若产物就在源文件旁，两条路径本来就是同一目录，这说明为何从检出目录读取在正式环境中一直碰巧正确，在隔离输出中却一直错误。
    cs_dir = get_case_study_dir(case_study)
    labels_dir = cs_dir / "labels"
    raw_options_dir = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"

    method = str(signal_config.get("method", "equal_weight_top_k"))
    top_k = int(signal_config.get("top_k", 20))
    percentile = float(signal_config.get("percentile", 90.0))
    if risk_spec:
        raise ValueError("the specialized option path does not support risk overlays")
    # 上方已拒绝不能安装的规则，因此这里各计数均为 None。NULL 明确表示没有安装任何控制，而不是让各列处于未写状态（#1051）。
    trigger_log = RiskTriggerLog()
    required_accounting = {
        "n_roll",
        "delta_hedge",
        "delta_threshold",
        "hedge_spread_bps",
        "equity_commission_per_share",
        "option_commission_per_contract",
        "option_contract_multiplier",
        "option_spread_fraction",
        "exit_at_max_days",
    }
    missing_accounting = required_accounting - set(option_accounting or {})
    if missing_accounting:
        raise ValueError(
            f"specialized option accounting is missing fields: {sorted(missing_accounting)}"
        )
    assert option_accounting is not None

    result = run_htm_daily_mtm(
        case_study=case_study,
        predictions=predictions,
        labels_dir=labels_dir,
        raw_options_dir=raw_options_dir,
        method=method,
        top_k=top_k,
        percentile=percentile,
        exit_at_max_days=option_accounting["exit_at_max_days"],
        n_roll=int(option_accounting["n_roll"]),
        delta_hedge=bool(option_accounting["delta_hedge"]),
        delta_threshold=float(option_accounting["delta_threshold"]),
        hedge_spread_bps=float(option_accounting["hedge_spread_bps"]),
        equity_commission_per_share=float(option_accounting["equity_commission_per_share"]),
        option_commission_per_contract=float(option_accounting["option_commission_per_contract"]),
        option_contract_multiplier=int(option_accounting["option_contract_multiplier"]),
        allocation_spec=allocation_spec,
        decisions=option_decisions,
        option_lifecycle=option_lifecycle,
        option_spread_fraction=float(option_accounting["option_spread_fraction"]),
        prediction_hash=prediction_hash,
        label=label,
    )
    port = result["daily_returns"]
    metrics = result["metrics"]

    # 将 port 截取到标准（案例、标签、分区）窗口，使 daily_returns 与辅助成本统计（cumulative_entry_cost、n_rebalance_dates 等）反映同一时间范围。与 _run_engine 和 _run_vectorized 一致，以免再次出现 Parquet 的实际日期范围漂移。多批次每日盯市组合按每个持有日生成一行，所以 entry_cost_day、n_open 等批次字段也使用相同的 `date` 切片。
    sliced = False
    if prediction_hash and case_study and label:
        from case_studies.utils.cv_window import canonical_window, lookup_split

        split = lookup_split(case_study, prediction_hash)
        if split is not None:
            window = canonical_window(case_study, label, split=split)
            if window is not None:
                win_start, win_end = window
                port_filtered = port.filter(
                    (pl.col("date").cast(pl.Date) >= win_start)
                    & (pl.col("date").cast(pl.Date) <= win_end)
                )
                if port_filtered.is_empty():
                    raise RuntimeError(
                        f"Canonical window [{win_start}, {win_end}] for "
                        f"cs={case_study} label={label} split={split} produced "
                        f"empty port (HTM daily-MTM; port span "
                        f"{port['date'].min()} → {port['date'].max()})."
                    )
                if port_filtered.height != port.height:
                    sliced = True
                port = port_filtered

    # 返回结构与 _run_vectorized 一致，让登记写入器无需辨别来源。
    daily_returns = port.select(
        pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
        pl.col("portfolio_ret").alias("daily_return"),
    )

    # 若标准窗口切片确实裁掉了行，重新计算全部基于收益的指标，使登记的夏普、CAGR、波动率等反映切片后的 daily_returns。无论是否裁剪，cumulative_entry_cost 等辅助批次指标都在下方从截取后的 port 重算。
    if sliced:
        from case_studies.sp500_options._htm_backtest import _compute_metrics

        metrics.update(_compute_metrics(port))

    # 最后统一计算指标：以标准 ml4t.diagnostic.PortfolioAnalysis 结果替换 HTM 内部的夏普、Sortino 等数值，使之可与事件引擎／向量化路径比较，并纳入不确定性指标（sharpe_se_lo、sharpe_ci95_lo/hi、sortino_ci95_*、ann_return_hac_se 加 ci95、max_dd_ci95_*、calmar_ci95_*、psr_pvalue、bootstrap_block_length/n）。HTM 在纽约证券交易所交易日每日盯市，因此 periods_per_year = 252。计算基于最终 daily_returns，即完成标准窗口切片且施加风险控制后的序列，从而保证写出的 Parquet 与登记指标来自同一收益。持久化收益路径与账户记录在同一时间结束，所以持久化文件、整段指标及逐折指标描述同一条路径。
    daily_returns, _ = stop_returns_at_ruin(daily_returns)
    returns_arr = daily_returns["daily_return"].to_numpy()
    metrics.update(
        compute_portfolio_metrics(
            returns_arr,
            periods_per_year=252,
            case_study=case_study,
            label=label,
            uncertainty=True,
        )
    )
    metrics.update(trigger_log.as_metrics())

    # 不同调仓事件的个数，即有任何新批次入场的天数。`n_open.sum()` 是批次与交易日组合的总数，应另存为其他键。
    metrics["n_rebalance_dates"] = int((port["entry_cost_day"] > 0).sum())
    metrics["cohort_days_open"] = int(port["n_open"].sum())
    metrics["avg_cohorts_open"] = float(port["n_open"].mean())
    metrics["cumulative_entry_cost"] = float(port["entry_cost_day"].sum())
    metrics["cumulative_hedge_cost"] = float(port["hedge_cost_day"].sum())
    if "exit_cost_day" in port.columns:
        metrics["cumulative_exit_cost"] = float(port["exit_cost_day"].sum())

    return {
        "daily_returns": daily_returns,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 向量化路径（用于 3 个特殊案例）
# ---------------------------------------------------------------------------


def _run_vectorized(
    weights: pl.DataFrame,
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    cost_spec: dict,
    cadence: str,
    label: str,
    case_study: str,
    initial_cash: float,
    risk_spec: dict | None = None,
    prediction_hash: str | None = None,
    rebalance_step: int | None = None,
) -> dict:
    # 中文说明
    # 执行向量化回测（权重 × 前瞻收益 − 成本）。
    #
    # 用于 `VECTORIZED_CASE_STUDIES` 中的案例，即 us_firm_characteristics 和 sp500_options。直至 2026-09-06，旧说明还列了 nasdaq100_microstructure，但该案例从未分派来此：配置均未声明 `execution.mode`，由预设默认值决定，而 nasdaq 不在集合中。
    #
    # 成本分派支持两种模型：
    #   * percentage：收益率拖累 = turnover × (commission_bps + slippage_bps) / 1e4。
    #   * per_share_plus_spread：收益率拖累 = sum_i(|Δw_i| × (per_share + half_spread_i) / price_i)，即每股佣金加各资产的半价差滑点。根据 |Δshares_i| = |Δw_i| × NAV / price_i，在 |Δshares_i| × cost_per_share_i / NAV 中约去 NAV，就得到上式。
    #
    # 组合级风险控制经 ``_apply_vectorized_risk`` 事后施加。仅支持 ``max_drawdown``，在给定阈值处模拟带明确滑点的日内退出。该路径拒绝 ``daily_loss``：要可信地逐价格柱执行停机，须跟踪日内仓位，收盘至收盘的收益无法表达。固定止损和追踪止损等持仓级规则同样不能用于向量化模式。
    """Run vectorized backtest (weight × forward return - costs).

    Used for the case studies in `VECTORIZED_CASE_STUDIES`: us_firm_characteristics and
    sp500_options. This line named nasdaq100_microstructure until 2026-09-06 and nothing
    dispatched it here - no config declares `execution.mode`, so the preset's default decides,
    and nasdaq is not in the set.

    Cost dispatch supports two models:
      * percentage — fractional drag = turnover × (commission_bps + slippage_bps) / 1e4
      * per_share_plus_spread — fractional drag = sum_i(|Δw_i| × (per_share + half_spread_i) / price_i),
        which models per-share commission and per-asset half-spread slippage. The
        |Δshares_i| × cost_per_share_i / NAV identity reduces to the form above
        because |Δshares_i| = |Δw_i| × NAV / price_i and NAV cancels.

    Portfolio-level risk overlays are applied post-hoc via
    ``_apply_vectorized_risk``. Only ``max_drawdown`` is supported — it models
    an intraday exit at the threshold with explicit slippage. ``daily_loss``
    is refused on this path: an honest per-bar halt requires intraday
    position tracking that the close-to-close return series cannot express.
    Position-level rules (stop-loss, trailing stop) likewise cannot be
    applied in vectorized mode.
    """
    from case_studies.utils.backtest_loaders import get_rebalance_step, thin_to_rebalance_dates

    # 使用规格已记录的步长，使交易与身份一致；若规格早于该键的引入才回退读取 setup.yaml。
    step = rebalance_step if rebalance_step is not None else get_rebalance_step(case_study, label)
    thinned = thin_to_rebalance_dates(predictions, cadence=cadence, step=step)

    # 在抽稀的预测上重算权重。原权重依据全量预测生成，因此需重新计算，或仅保留抽稀后的时间戳。
    rebalance_dates = thinned["timestamp"].unique()
    # 用半连接进行筛选，避免 Polars is_in 的精度不一致
    rebal_df = pl.DataFrame({"timestamp": rebalance_dates})
    if rebal_df["timestamp"].dtype != weights["timestamp"].dtype:
        rebal_df = rebal_df.cast({"timestamp": weights["timestamp"].dtype})
    weights_thinned = weights.join(rebal_df, on="timestamp", how="semi")

    # 连接前统一时间戳类型
    thinned_sel = thinned.select(["timestamp", "symbol", "y_true"])
    if weights_thinned["timestamp"].dtype != thinned_sel["timestamp"].dtype:
        thinned_sel = thinned_sel.cast({"timestamp": weights_thinned["timestamp"].dtype})

    # 将仓位权重与前瞻收益相连。
    #
    # 采用左连接，再在不能匹配时拒绝执行。以前内连接会丢弃缺少结果行的持仓，产生三项问题。连接后不再归一化权重，因此 `gross_ret` 使用原始权重对幸存行计算贡献，使消失的标的实际被按零收益估值；本来是某仓位无法定价，却被强加了一个收益结论。`n_positions` 只统计幸存仓位，本应显示缺失的诊断反而把较少的仓数当成预期结果。最后，换手使用下方 `weights_thinned` 计算，其中仍有被删的标的，导致这个仓位承担了成本，却带不来任何收益。
    #
    # 若改在连接后归一化，也等于用事后数据筛选已经选好的持仓。“选择步骤无偏”和“实现结果无偏”是两个不同主张，此法可满足前者却违反后者。所以直接中止。零权重除外，因为它并非实际持仓，其结果不可能影响这里的任何数字。
    bt = weights_thinned.join(
        thinned_sel,
        on=["timestamp", "symbol"],
        how="left",
    )
    unpriceable = bt.filter(
        (pl.col("weight") != 0.0) & (pl.col("y_true").is_null() | ~pl.col("y_true").is_finite())
    )
    if not unpriceable.is_empty():
        sample = unpriceable.sort("timestamp", "symbol").head(5)
        named = ", ".join(
            f"{row['symbol']}@{row['timestamp']}" for row in sample.iter_rows(named=True)
        )
        raise ValueError(
            f"{case_study}/{label}: {unpriceable.height} of {bt.height} selected positions have "
            f"no usable outcome, across {unpriceable['timestamp'].n_unique()} rebalance dates "
            f"(first: {named}). Marking them at zero return asserts a result for a position "
            "nobody could price, and they would still pay turnover. Supply the missing outcome "
            "rows, or exclude these names before the weights are computed so the selection and "
            "the realized result are drawn from the same set."
        )
    bt = bt.filter(pl.col("y_true").is_not_null())

    # 计算各期组合收益
    port_ret = (
        bt.group_by("timestamp")
        .agg(
            gross_ret=(pl.col("weight") * pl.col("y_true")).sum(),
            n_positions=pl.len(),
        )
        .sort("timestamp")
    )

    # 逐证券计算权重变化，并汇总换手率供诊断
    weights_sorted = weights_thinned.sort("timestamp", "symbol").with_columns(
        abs_change=(
            pl.col("weight") - pl.col("weight").shift(1).over("symbol").fill_null(0.0)
        ).abs(),
    )
    turnover = weights_sorted.group_by("timestamp").agg(turnover=pl.col("abs_change").sum())

    port_ret = port_ret.join(turnover, on="timestamp", how="left").with_columns(
        pl.col("turnover").fill_null(0.0)
    )

    # 按 cost_spec.model 选择并应用成本模型
    cost_model = cost_spec.get("model", "percentage")
    if cost_model == "per_share_plus_spread":
        per_share = float(cost_spec["per_share"])
        default_hs = float(cost_spec.get("default_half_spread_usd", 0.0))
        asset_spreads = cost_spec.get("asset_spreads", {}) or {}

        if "close" in prices.columns:
            price_col = "close"
        elif "mid" in prices.columns:
            price_col = "mid"
        else:
            raise ValueError(
                "per_share_plus_spread cost model requires a 'close' or 'mid' "
                f"column on the prices frame; got columns={list(prices.columns)}"
            )
        prices_sel = prices.select(["timestamp", "symbol", pl.col(price_col).alias("_px")])
        if prices_sel["timestamp"].dtype != weights_sorted["timestamp"].dtype:
            prices_sel = prices_sel.cast({"timestamp": weights_sorted["timestamp"].dtype})

        wc_priced = weights_sorted.join(prices_sel, on=["timestamp", "symbol"], how="left")
        # 每个资产的半价差映射；映射中没有的证券使用默认值
        if asset_spreads:
            wc_priced = wc_priced.with_columns(
                _hs=pl.col("symbol").replace_strict(
                    asset_spreads, default=default_hs, return_dtype=pl.Float64
                )
            )
        else:
            wc_priced = wc_priced.with_columns(_hs=pl.lit(default_hs, dtype=pl.Float64))

        # 各期收益率的成本拖累：sum_i(|Δw_i| × (per_share + hs_i) / price_i)。价格为空的行（证券不在价格数据框中）跳过，贡献为 0。
        cost_drag = (
            wc_priced.with_columns(
                _drag=pl.when(pl.col("_px").is_not_null() & (pl.col("_px") > 0))
                .then(pl.col("abs_change") * (per_share + pl.col("_hs")) / pl.col("_px"))
                .otherwise(0.0)
            )
            .group_by("timestamp")
            .agg(cost_drag=pl.col("_drag").sum())
        )
        port_ret = port_ret.join(cost_drag, on="timestamp", how="left").with_columns(
            pl.col("cost_drag").fill_null(0.0),
            net_ret=pl.col("gross_ret") - pl.col("cost_drag"),
        )
    else:
        cost_rate = (
            float(cost_spec.get("commission_bps", 0.0)) + float(cost_spec.get("slippage_bps", 0.0))
        ) / 10_000
        port_ret = port_ret.with_columns(
            net_ret=pl.col("gross_ret") - pl.col("turnover") * cost_rate,
        )

    # 将 port_ret 截取至标准（案例、标签、分区）窗口，使相同组合的各策略无论预测覆盖的日期有何不同，写出的 daily_returns Parquet 都覆盖相同日期。对应 _run_engine 第 740–786 行及 805–816 行的切片。否则，向量化 daily_returns 会随预测窗口两端移动，无法一致地比较配置。切片在施加风险控制之前执行，保证回撤熔断只针对窗口内损失触发，避免被早于标准窗口的旧回撤触发。
    if prediction_hash and case_study and label:
        from case_studies.utils.cv_window import canonical_window, lookup_split

        split = lookup_split(case_study, prediction_hash)
        if split is not None:
            window = canonical_window(case_study, label, split=split)
            if window is not None:
                win_start, win_end = window
                port_ret_filtered = port_ret.filter(
                    (pl.col("timestamp").cast(pl.Date) >= win_start)
                    & (pl.col("timestamp").cast(pl.Date) <= win_end)
                )
                if port_ret_filtered.is_empty():
                    raise RuntimeError(
                        f"Canonical window [{win_start}, {win_end}] for "
                        f"cs={case_study} label={label} split={split} produced "
                        f"empty port_ret (vectorized path; port_ret span "
                        f"{port_ret['timestamp'].min()} → {port_ret['timestamp'].max()})."
                    )
                port_ret = port_ret_filtered

    # 单期损失不应超过账户全部资本，但此路径的算式可能给出这种结果。
    #
    # 上方 `gross_ret` 只计算 `sum(weight * y_true)`，没有经纪商、保证金或两次调仓日期之间的持仓状态。因此乘积中的空头损失没有上限。若仓位为 -1/5 而标的单月前瞻收益为 +8.44，就贡献 -1.69，对应单期损失 169%。实际走到这里的每套规格都声明 `account.allow_leverage: false`，并给出空头维持保证金率（us_firm_characteristics 为 0.3）；经纪商本会在月内关闭该头寸，但 `_run_vectorized` 从不读取 `backtest_config.account`。
    #
    # 2026-11-03 对唯一在此路径运行多空的案例 us_firm_characteristics 实测：2,620 项已登记回测中，46 项至少有一个月的收益率低于 -100%，最差为 -168.9%。其 `fwd_ret_1m` 面板含 1,723 个超过 +100% 的收益，以及 20 个超过 +500% 的收益，选入 5 个标的的空头组合一旦包含这类大涨标的，就会遇到这种情形。其他四个多空案例 cme_futures、crypto_perps_funding、nasdaq100_microstructure 与 us_equities_panel 均采用 `mode: engine`，没有产生任何低于 -100% 的单期收益，因为引擎会平仓。
    #
    # 因此中止运行。直接把损失限制在 -100% 已是在指定清算模型，而清算成交价取决于本路径没有的期内状态；登记这样的值等于承认实际仓位无法产生的收益。纯多头组合不会走到这里：满仓多头的收益下界是所持标的中的最差收益。
    broke_the_account = port_ret.filter(pl.col("gross_ret") < -1.0)
    if not broke_the_account.is_empty():
        worst = (
            bt.join(broke_the_account.select("timestamp"), on="timestamp", how="semi")
            .with_columns(contribution=pl.col("weight") * pl.col("y_true"))
            .sort("contribution")
            .head(3)
        )
        named = ", ".join(
            f"{row['symbol']}@{row['timestamp']} weight={row['weight']:+.4f} "
            f"y_true={row['y_true']:+.4f} -> {row['contribution']:+.4f}"
            for row in worst.iter_rows(named=True)
        )
        worst_period = float(broke_the_account["gross_ret"].min())
        raise ValueError(
            f"{case_study}/{label}: {broke_the_account.height} of {port_ret.height} periods "
            f"lose more than the whole account, worst {worst_period:.4f}. The largest "
            f"contributions are {named}. This path computes sum(weight * y_true) with no "
            "broker between rebalance dates, so a short position's loss is unbounded, while "
            "the account spec forbids leverage and sets a short maintenance margin the "
            "position would have been closed against. Bound the short leg, or run this "
            "configuration on the engine path, which holds the positions it prices."
        )

    # 在收益序列上事后施加组合级风险控制
    trigger_log = RiskTriggerLog()
    if risk_spec:
        port_ret = _apply_vectorized_risk(port_ret, risk_spec, trigger_log)

    # 每日收益数据框
    daily_returns = port_ret.select(
        pl.col("timestamp"),
        pl.col("net_ret").alias("daily_return"),
    )

    # 写出的收益路径与账户在同一时期停止，因此 Parquet、整段指标与各折指标均描述同一序列。
    daily_returns, _ = stop_returns_at_ruin(daily_returns)

    # 通过 ml4t-diagnostic 计算组合指标
    returns_arr = daily_returns["daily_return"].to_numpy()
    n = len(returns_arr)

    # 按本函数实际写出的网格频率年化。它不由调仓频率直接决定，也不一定等于声明值。本路径先把预测抽稀至调仓日，网格可能比登记的约定更粗。`resolve_periods_per_year` 负责核对，`run_backtest` 也对同一数据框使用它计算逐折指标，所以整段与逐折年化不会分歧。
    periods_per_year = resolve_periods_per_year(case_study, daily_returns)

    metrics = compute_portfolio_metrics(returns_arr, periods_per_year=periods_per_year or 252)

    # 向量化路径专有指标（不能仅由收益还原）
    avg_turnover = cast(float, port_ret["turnover"].mean()) if n > 0 else 0.0
    metrics["avg_turnover"] = avg_turnover
    metrics["n_periods"] = n
    metrics.update(trigger_log.as_metrics())

    return {
        "daily_returns": daily_returns,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 向量化风险控制（第 19 章），只支持组合级限制
# ---------------------------------------------------------------------------


def _apply_vectorized_risk(
    port_ret: pl.DataFrame, risk_spec: dict, log: RiskTriggerLog | None = None
) -> pl.DataFrame:
    # 中文说明
    # 对收盘至收盘的收益序列应用组合级风险限制。
    #
    # 用于向量化与 HTM 分派路径（us_firm_characteristics、sp500_options/ret_to_expiry）。事件引擎案例经 ``_build_risk_manager`` 使用 ``ml4t.backtest.risk.RiskManager``，不会进入本函数。
    #
    # 支持的限制：
    #     ``max_drawdown``：模拟在回撤阈值处日内退出。找到累计回撤首次越过 ``-threshold`` 的收盘，用前一收盘净值至 ``peak * (1 - threshold) * (1 - breach_slippage)`` 的变动替换该根价格柱的收益，之后各柱收益均为零。默认 ``breach_slippage`` 为 50 个基点，可通过 ``risk_spec['breach_slippage']`` 配置。
    #
    # 拒绝的限制（抛出 ``ValueError``）：
    #     ``daily_loss``：向量化的收盘至收盘序列不能在无前视的前提下实现逐价格柱的日亏损停机。如果将越过阈值当根的亏损直接归零，却保留所有盈利柱，极限下夏普会被推向无穷。请使用 ``max_drawdown``，或移到事件引擎路径，它通过 ``ml4t.backtest.risk`` 中的 ``DailyLossLimit`` 提供基于更新立即停机的正确语义。
    """Apply portfolio-level risk limits to a close-to-close return series.

    Used by the vectorized + HTM dispatch paths (us_firm_characteristics,
    sp500_options/ret_to_expiry). Engine-path case studies use
    ``ml4t.backtest.risk.RiskManager`` via ``_build_risk_manager`` and never
    enter this function.

    Supported limits:
        ``max_drawdown``: model an intraday exit at the drawdown threshold.
        Find the first close where cumulative drawdown crosses ``-threshold``;
        replace that bar's return with the equity move from the prior close
        down to ``peak * (1 - threshold) * (1 - breach_slippage)``; zero every
        subsequent bar. Default ``breach_slippage`` = 50 bps; configurable
        via ``risk_spec['breach_slippage']``.

    Refused (raises ``ValueError``):
        ``daily_loss``: a vectorized close-to-close series cannot implement
        a per-bar daily-loss halt without lookahead — zeroing the breach
        bar's loss while keeping every winning bar inflates Sharpe to
        infinity in the limit. Use ``max_drawdown`` or move the CS to the
        engine path (which has proper ``DailyLossLimit`` halt-on-update
        semantics through ``ml4t.backtest.risk``).
    """
    # 若在此声明持仓级规则，该路径实际装不上任何规则，因为收盘至收盘收益无法表示柱内止损。登记的身份却会带上从未执行的止损名，这正是 `rules/notebook-standards.md` 的 C17 所描述的失效形式，因此必须在这里中止。
    position_rules = risk_spec.get("position_rules", [])
    if position_rules:
        declared = ", ".join(str(rc.get("name", rc.get("type"))) for rc in position_rules)
        raise ValueError(
            f"position rules ({declared}) cannot be applied on the vectorized path: an "
            "intrabar stop needs position tracking that a close-to-close return series "
            "does not carry. Registering the run anyway would name a result for a control "
            "that never ran. Move the case study to the engine path, or sweep "
            "portfolio-level limits here instead."
        )

    limits = risk_spec.get("portfolio_limits", [])
    if not limits:
        return port_ret

    dd_threshold = None
    for lc in limits:
        ltype = lc["type"]
        if ltype == "max_drawdown":
            dd_threshold = lc["threshold"]
            if log is not None:
                log.declare("max_drawdown")
        elif ltype == "daily_loss":
            raise ValueError(
                "daily_loss portfolio limit is not supported on the "
                "vectorized/HTM path: the only honest implementation needs "
                "intraday position tracking (engine path's "
                "ml4t.backtest.risk.DailyLossLimit). Drop it from the sweep "
                "config or move the case study to the engine path."
            )

    returns = port_ret["net_ret"].to_numpy().copy()

    if dd_threshold is not None:
        breach_slippage = float(risk_spec.get("breach_slippage", 0.005))
        cum = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(cum)
        drawdowns = cum / peak - 1.0
        breach_idx = np.where(drawdowns < -abs(dd_threshold))[0]
        if len(breach_idx) > 0:
            i = int(breach_idx[0])
            prior_eq = float(cum[i - 1]) if i > 0 else 1.0
            # 在 peak * (1 - threshold) 退出，再对退出成交计 breach_slippage。退出时净值 = peak[i] * (1 - threshold) * (1 - slip)。
            exit_eq = float(peak[i]) * (1.0 - abs(dd_threshold)) * (1.0 - breach_slippage)
            returns[i] = exit_eq / prior_eq - 1.0
            returns[i + 1 :] = 0.0
            # 最多触发一次：熔断后清仓，之后每根价格柱收益均为零。
            if log is not None:
                log.record("max_drawdown")

    return port_ret.with_columns(pl.Series("net_ret", returns))


# ---------------------------------------------------------------------------
# 仓位分配方法的分派（第 17 章）
# ---------------------------------------------------------------------------


def _apply_allocation(
    weights: pl.DataFrame,
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    alloc_spec: dict,
    *,
    cadence: str = "",
    label: str = "",
    case_study: str = "",
    prediction_hash: str | None = None,
    conformal_widths: pl.DataFrame | None = None,
    rebalance_step: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 通过指定分配方法对信号权重做后处理。
    #
    # 按 alloc_spec["method"] 分派至 utils.allocation 中的函数。信号权重决定选择哪些资产进入组合；分配方法决定各资产应占多大权重。
    """Post-process signal weights with an allocation method.

    Dispatches to utils.allocation functions based on alloc_spec["method"].
    The signal weights determine asset SELECTION (which assets are in the
    portfolio); the allocation method determines SIZING (how much weight
    each gets).
    """
    method = alloc_spec.get("method", "equal_weight")
    top_k = int(alloc_spec.get("top_k", weights["symbol"].n_unique()))
    long_short = bool(alloc_spec.get("long_short", False))

    if method == "equal_weight":
        return weights

    from case_studies.utils.allocation import (
        _cap_weights,
        compute_conformal_weights,
        compute_hrp_weights,
        compute_inverse_vol_weights,
        compute_mvo_weights,
        compute_risk_parity_weights,
    )

    # 连接前先统一时间戳和证券代码的类型。us_firm 的预测以 UInt32 保存 symbol（stock_id），而价格表中为 String；不处理会使后续按 symbol 的 is_in/join 悄悄返回空结果。证券转换经 ``_align_symbol_dtype``，使真正的股票代码与数字 ID 不匹配时能带案例上下文报错，避免只抛出不明所以的 Polars ``InvalidOperationError``。
    ts_dtype = weights["timestamp"].dtype
    if predictions["timestamp"].dtype != ts_dtype:
        predictions = predictions.cast({"timestamp": ts_dtype})
    predictions = _align_symbol_dtype(
        weights,
        predictions,
        case_study=case_study,
        target_side="weights",
        other_side="predictions",
    )
    if prices["timestamp"].dtype != ts_dtype:
        prices = prices.cast({"timestamp": ts_dtype})
    prices = _align_symbol_dtype(
        weights,
        prices,
        case_study=case_study,
        target_side="weights",
        other_side="prices",
    )

    # 只保留在信号筛选步骤入选的资产的预测
    selected_keys = weights.select(["timestamp", "symbol"]).unique()
    filtered_preds = predictions.join(selected_keys, on=["timestamp", "symbol"], how="inner")

    # 仓位配置只需在实际调仓日计算。如果不按频率抽稀，即使引擎每周或每月才调仓，协方差类分配器也会在每个预测时间戳求解同一个优化问题。
    from case_studies.utils.backtest_loaders import get_rebalance_step, thin_to_rebalance_dates

    if not case_study or not label:
        raise ValueError(
            "_apply_allocation requires both case_study and label to look up "
            "labels.rebalance_step from setup.yaml. Pass them from the caller."
        )
    # 使用规格已记录的步长；只有规格早于此键时才读取 setup.yaml。
    step = rebalance_step if rebalance_step is not None else get_rebalance_step(case_study, label)
    rebal_preds = thin_to_rebalance_dates(filtered_preds, cadence=cadence, step=step)

    # 单项权重上限，在各类协方差分配器之后统一施加
    max_weight = float(alloc_spec.get("max_weight", 0.0))

    if method == "score_weighted":
        from case_studies.utils.signals import build_target_weights

        result = build_target_weights(
            rebal_preds,
            method="score_weighted_top_k",
            top_k=top_k,
            long_short=long_short,
        )
        if max_weight > 0:
            result = _cap_weights(result, max_weight)
        return result

    if method == "conformal_weighted":
        if not prediction_hash:
            raise ValueError(
                "conformal_weighted allocation requires prediction_hash; "
                "caller must pass it through _apply_allocation."
            )
        from case_studies.utils.conformal import (
            CALIBRATION_VERSION,
            DEFAULT_ALPHA,
            DEFAULT_MIN_CALIBRATION_N,
            load_conformal_widths,
        )

        alpha = float(alloc_spec.get("alpha", DEFAULT_ALPHA))
        min_calibration_n = int(alloc_spec.get("min_calibration_n", DEFAULT_MIN_CALIBRATION_N))
        # 默认值必须跟随版本常数。以前这里写死字符串，版本升级后此分支仍索取写入器已不再生成的宽度，让新产物也报出“未找到对应 calibration_version 的宽度”。
        calibration_version = str(alloc_spec.get("calibration_version", CALIBRATION_VERSION))
        widths = conformal_widths
        if widths is None:
            widths = load_conformal_widths(
                case_study,
                prediction_hash,
                alpha=alpha,
                min_calibration_n=min_calibration_n,
                calibration_version=calibration_version,
                label=label or None,
            )
        # 保形宽度的键来自 predictions.parquet 存储的时间戳，保留原时区，而 `normalize_prediction_columns` 已把预测侧转为不带时区。需与权重类型对齐，如同上方对预测与价格所做的处理，否则 crypto_perps_funding 等预测带时区的案例都会在连接时报 SchemaError。
        if widths["timestamp"].dtype != ts_dtype:
            widths = widths.cast({"timestamp": ts_dtype})
        supported_timestamps = widths.select("timestamp").unique()
        rebal_preds = rebal_preds.join(supported_timestamps, on="timestamp", how="inner")
        if rebal_preds.is_empty():
            raise ValueError(
                "conformal_weighted: no prediction timestamps have prior-only calibration"
            )
        floor_q = float(alloc_spec.get("floor_quantile", 0.01))
        result = compute_conformal_weights(
            rebal_preds,
            widths,
            top_k,
            long_short=long_short,
            floor_quantile=floor_q,
        )
        if max_weight > 0:
            result = _cap_weights(result, max_weight)
        return result

    vol_window = int(alloc_spec.get("vol_window", alloc_spec.get("lookback", 63)))

    if method == "inverse_vol":
        result = compute_inverse_vol_weights(
            rebal_preds, prices, top_k, vol_window=vol_window, long_short=long_short
        )
    elif method == "risk_parity":
        result = compute_risk_parity_weights(
            rebal_preds, prices, top_k, vol_window=vol_window, long_short=long_short
        )
    elif method in ("mvo", "mvo_ledoit_wolf"):
        lookback = int(alloc_spec.get("lookback", 126))
        mvo_max_weight = max_weight if max_weight > 0 else 1.0
        result = compute_mvo_weights(
            rebal_preds,
            prices,
            top_k,
            lookback=lookback,
            max_weight=mvo_max_weight,
            long_short=long_short,
        )
    elif method == "hrp":
        result = compute_hrp_weights(
            rebal_preds, prices, top_k, vol_window=vol_window, long_short=long_short
        )
    else:
        import logging

        logging.getLogger(__name__).warning(
            "Unknown allocation method '%s', returning signal weights", method
        )
        return weights

    if max_weight > 0:
        result = _cap_weights(result, max_weight)
    return result


# ---------------------------------------------------------------------------
# 风险规则（第 19 章）：集成到引擎
# ---------------------------------------------------------------------------


def _refuse_an_allocation_that_produced_no_target(
    weights: pl.DataFrame | None,
    daily_returns: pl.DataFrame | None,
    strategy_spec: dict,
) -> None:
    # 中文说明
    # 如果策略在所有调仓时点都未生成任何目标权重，则拒绝登记该次回测。
    #
    # 在非空评估窗口内，权重数据框为空，意味着引擎从未收到任何调仓目标。账户在整个窗口内始终空仓，记录的所有收益类指标也都是空仓账户的指标：`total_return` 为 0，`sharpe` 为 0.0。写入登记库后，这些数值看起来像是某个配置已经过检验且没有亏损，夏普比率 0.0 还会排在所有夏普比率为负的候选配置之前。下游流程仍将其计入试验次数：`cohort_metrics` 直接从 `backtest_runs` 列出组内成员，没有按零交易排除成员的条件。这样，在评估同组每个真实候选配置时，一次实际缺席的试验也被计入了总数。
    #
    # 实测案例是 `fx_pairs` 在 `top_k=2` 时使用 `mvo_ledoit_wolf`。由于每次调仓时的横截面都只有两个货币对，`compute_mvo_weights` 跳过了全部 2,063 次调仓，返回了仅保留字段结构的空数据框。
    #
    # **判断依据是权重数据框是否为空，单凭交易笔数无法作出判断。** `num_trades == 0` 且权重数据框非空是另一种情况，成因不同，其中至少有一种是合理的：CI 测试夹具的面板可能只有一根或四根价格柱，虽然生成了目标权重，但在 `next_bar` 执行模式下，目标生成后已无后续价格柱可供成交。仅按交易笔数拒绝回测，曾导致 `test_research_contract_execution` 和 `test_cme_futures_research` 中共十一项正常的夹具回测被误停。
    #
    # 收益序列为空属于另一类故障，由上游的专门诊断处理。
    """Refuse to register a run whose strategy produced no target weight at any rebalance.

     An empty weight frame over a non-empty evaluation window is not a strategy that traded
     little. It is a strategy the engine was never given anything to trade towards, so it holds
     a flat account for the whole window and every return-derived metric it records is the
     metric of that flat account: `total_return` 0, `sharpe` 0.0. Written to the registry those
     read as a configuration that was tried and lost nothing, and a 0.0 Sharpe then sits above
     every candidate whose Sharpe is negative. Nothing downstream filters it out of the trial
     count - `cohort_metrics` lists cohort members straight from `backtest_runs` with no
     zero-trade clause - so an absence is counted as a trial against every real candidate
     beside it.

     `fx_pairs`' `mvo_ledoit_wolf` at `top_k=2` is the measured case
    : `compute_mvo_weights` skipped every one of 2,063 rebalances
     for having a two-name cross-section and returned the empty schema-only frame.

     **The test is the weight frame, not the trade count.** A run with `num_trades == 0` and a
     non-empty weight frame is a different condition with different causes, and at least one of
     them is legitimate: a CI fixture whose panel is one or four bars long has a target and no
     later bar to fill it on under `next_bar` execution. Refusing on the trade count alone
     stopped eleven such fixture backtests across `test_research_contract_execution` and
     `test_cme_futures_research`, which is the wrong answer - nothing is wrong with them.

     An empty return series is a different failure with its own diagnosis upstream and is left
     to it.
    """
    if weights is None or weights.height > 0:
        return
    if daily_returns is None or daily_returns.height == 0:
        return
    strategy = strategy_spec.get("strategy", strategy_spec)
    raise ValueError(
        "the strategy produced no target weight at any rebalance, over "
        f"{daily_returns.height} periods, so this run is refused rather than registered as a "
        f"Sharpe of 0.0: signal={strategy.get('signal')} "
        f"allocation={strategy.get('allocation')} rebalance={strategy.get('rebalance')}. "
        "A run with no target never opened a position and measured nothing; fix the allocator "
        "or the selection that emptied the weight frame."
    )


def _build_position_rules(risk_spec: dict, log: RiskTriggerLog | None = None):
    # 中文说明
    # 根据风险规格构造 ml4t-backtest 的 PositionRule 对象。
    #
    # 支持 stop_loss、trailing_stop 和 time_exit。返回 RuleChain（多条规则）、单条规则或 None。
    #
    # 以前不认识的 ``type`` 会从 if 链漏过，最终没有安装任何规则，却生成了独立身份哈希并以未曾运行的规则名登记，正是 ``rules/notebook-standards.md`` C17 总结的故障。现在遇到这种情况直接拒绝。
    """Create ml4t-backtest PositionRule objects from risk spec.

    Supports: stop_loss, trailing_stop, time_exit.
    Returns a RuleChain (multiple rules) or single rule, or None.

    An unrecognized ``type`` used to fall through the if-chain and contribute
    nothing, so a spec naming one produced no rule, a distinct identity hash, and
    a registered row named for a control that never ran - the shape
    ``rules/notebook-standards.md`` C17 generalizes. It is refused instead.
    """
    rules_config = risk_spec.get("position_rules", [])
    if not rules_config:
        return None

    from ml4t.backtest.risk import RuleChain, StopLoss, TimeExit, TrailingStop

    rules = []
    for rc in rules_config:
        rtype = rc["type"]
        if rtype == "stop_loss":
            rule = StopLoss(pct=rc["threshold"])
        elif rtype == "trailing_stop":
            rule = TrailingStop(pct=rc["threshold"])
        elif rtype == "time_exit":
            rule = TimeExit(max_bars=rc["bars"])
        else:
            raise ValueError(
                f"unknown position rule type {rtype!r} in strategy.risk.position_rules; "
                f"the engine builds {sorted(RISK_POSITION_RULE_TYPES)}. A type it does not "
                "recognize installs nothing, and the run would register under a distinct "
                f"identity named {rc.get('name', rtype)!r} for a control that never ran."
            )
        rules.append(_CountedPositionRule(rule, rtype, log) if log is not None else rule)

    if not rules:
        return None
    return RuleChain(rules) if len(rules) > 1 else rules[0]


def _build_risk_manager(risk_spec: dict, initial_cash: float, log: RiskTriggerLog | None = None):
    # 中文说明
    # 依据风险规格构造带组合级限制的 RiskManager。
    #
    # 支持 max_drawdown 和 daily_loss。返回已初始化的 RiskManager 或 None。
    #
    # 拒绝无法识别的 ``type``，原因见 ``_build_position_rules``。
    """Create RiskManager with portfolio-level limits from risk spec.

    Supports: max_drawdown, daily_loss.
    Returns initialized RiskManager, or None.

    Refuses an unrecognized ``type`` for the reason given in
    ``_build_position_rules``.
    """
    limits_config = risk_spec.get("portfolio_limits", [])
    if not limits_config:
        return None

    from ml4t.backtest.risk import DailyLossLimit, MaxDrawdownLimit, RiskManager

    limits = []
    for lc in limits_config:
        ltype = lc["type"]
        if ltype == "max_drawdown":
            limit = MaxDrawdownLimit(max_drawdown=lc["threshold"])
        elif ltype == "daily_loss":
            limit = DailyLossLimit(max_daily_loss_pct=lc["threshold"])
        else:
            raise ValueError(
                f"unknown portfolio limit type {ltype!r} in strategy.risk.portfolio_limits; "
                f"the engine builds {sorted(RISK_PORTFOLIO_LIMIT_TYPES)}. A type it does not "
                "recognize installs nothing, and the run would register under a distinct "
                f"identity named {lc.get('name', ltype)!r} for a control that never ran."
            )
        limits.append(_counted_portfolio_limit(limit, ltype, log) if log is not None else limit)

    if not limits:
        return None
    rm = RiskManager(limits=limits)
    rm.initialize(initial_cash)
    return rm


# ---------------------------------------------------------------------------
# 便捷入口：用随机信号做交易流程冒烟测试
# ---------------------------------------------------------------------------


def run_plumbing_test(
    case_study: str,
    prices: pl.DataFrame,
    strategy_spec: dict,
    *,
    predictions: pl.DataFrame | None = None,
    label: str | None = None,
    n_assets: int | None = None,
    top_k: int = 20,
    seed: int = 42,
    initial_cash: float = 1_000_000.0,
    calendar: str = "NYSE",
    contract_specs: dict | None = None,
) -> float:
    # 中文说明
    # 使用随机信号运行回测，返回夏普比率，预期应接近 0。
    #
    # 用于核查回测流程不会从随机输入凭空产生超额收益。
    """Run a random-signal backtest. Returns Sharpe ratio (should be ~0).

    This validates the backtest pipeline produces no spurious alpha
    from random inputs.
    """
    backtest_config = get_backtest_config(case_study)
    strategy_spec = ensure_backtest_spec(
        case_study,
        backtest_config,
        strategy_spec,
        prices=prices,
        prediction_hash="plumbing_test",
        initial_cash=initial_cash,
    )
    strategy = strategy_view(strategy_spec)
    rebal_spec = strategy.get("rebalance", {})

    if rebal_spec["mode"] == "vectorized":
        prediction_hash = "plumbing_test"
        label = label or backtest_config.primary_label
        if predictions is None:
            from case_studies.utils.registry import load_prediction_index, read_predictions

            prediction_index = load_prediction_index(
                case_study,
                label=label,
                split="validation",
            )
            if prediction_index.is_empty():
                raise ValueError(
                    f"Vectorized plumbing test found no validation predictions for "
                    f"{case_study}/{label}"
                )
            prediction_hash = prediction_index.row(0, named=True)["prediction_hash"]
            predictions = read_predictions(case_study, prediction_hash)

        random_predictions = normalize_prediction_columns(predictions)
        rng = np.random.default_rng(seed)
        random_predictions = random_predictions.with_columns(
            pl.Series("y_score", rng.standard_normal(random_predictions.height))
        )
        result = run_backtest(
            case_study,
            prediction_hash,
            strategy_spec,
            prices=prices,
            predictions=random_predictions,
            label=label,
            register=False,
            initial_cash=initial_cash,
            calendar=calendar,
            contract_specs=contract_specs,
        )
        sharpe = result.metrics["sharpe"]
        if sharpe is None or math.isnan(sharpe):
            # 账户若耗尽资本，引擎会停止路径且不登记夏普，此时没有可与容忍阈值比较的数字。真正的问题是某种配置能使没有预测优势的组合破产，这正是流程测试要发现的，应直接说明，而不能在数层调用之后才抛出 TypeError。
            raise ValueError(
                f"{case_study}/{label}: the random-signal plumbing run went bankrupt "
                f"at period {result.metrics.get('ruin_period')} of "
                f"{result.metrics.get('n_periods')}, so it has no Sharpe to test. A "
                "no-edge signal that loses the whole account points at the sizing or "
                "the short leg, not at the signal."
            )
        return float(sharpe)

    # 引擎交易流程测试
    from ml4t.backtest import DataFeed, Engine, RebalanceConfig, Strategy, TargetWeightExecutor

    config = runtime_backtest_config(strategy_spec)
    signal_config = strategy["signal"]
    long_short = bool(signal_config.get("long_short", False))
    signal_direction = str(signal_config.get("direction", "long_only")).strip().lower()
    allow_short = long_short or signal_direction == "short_only"

    # 为随机信号使用交易日历感知的调仓计划
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    cadence = rebal_spec.get("cadence", "monthly_month_end")
    price_ts = prices["timestamp"].unique().sort()
    plumbing_schedule = set(resolve_rebalance_timestamps(price_ts, cadence, calendar).to_list())

    asset_list = sorted(prices["symbol"].unique().to_list())
    k = min(top_k, len(asset_list))
    rng = np.random.default_rng(seed)

    class _RandomStrategy(Strategy):
        def __init__(self):
            self.executor = TargetWeightExecutor(
                config=RebalanceConfig(
                    min_trade_value=100.0,
                    min_weight_change=0.005,
                    allow_fractional=None,  # 沿用 broker.share_type（账户配置）
                    allow_short=allow_short,
                )
            )

        def on_data(self, timestamp, data, context, broker):
            if timestamp not in plumbing_schedule:
                return

            available = [a for a in asset_list if a in data]
            if not available:
                return

            if signal_direction == "short_only":
                selected = rng.choice(available, size=min(k, len(available)), replace=False)
                weight = -1.0 / len(selected)
                targets = {a: weight for a in selected}
            elif long_short:
                side_k = min(k, len(available) // 2)
                if side_k == 0:
                    return
                selected = rng.choice(available, size=side_k * 2, replace=False).tolist()
                longs = selected[:side_k]
                shorts = selected[side_k:]
                long_weight = 1.0 / len(longs)
                short_weight = -1.0 / len(shorts)
                targets = {a: long_weight for a in longs}
                targets.update({a: short_weight for a in shorts})
            else:
                selected = rng.choice(available, size=min(k, len(available)), replace=False)
                weight = 1.0 / len(selected)
                targets = {a: weight for a in selected}

            self.executor.execute(targets, data, broker)

    feed = DataFeed(prices_df=prices, feed_spec=config.feed_spec)
    strategy = _RandomStrategy()
    engine = Engine.from_config(feed, strategy, config, contract_specs=contract_specs)
    result = engine.run()

    return result.metrics.get("sharpe", 0.0)
