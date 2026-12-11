#!/usr/bin/env python3
# 中文说明
# 重新生成 ``case_studies/<cs>/benchmark/<label>.{parquet,json}``。
#
# 这些文件记录了在指定标的池内等权买入并持有的收益率。案例研究中的每项策略
# 都通过 ``case_studies.utils.benchmark.load_benchmark_metrics``
# 与这一基准比较。这些文件提交时，整个仓库中都没有用于生成它们的程序，
# 因此下面的问题一直未被发现。
#
# **基准与策略必须使用相同的时间网格。** 回测器在计算任何指标之前，先将收益率汇总为
# 日度序列（``to_daily_returns`` /
# ``extract_daily_returns_frame``），再用 ``evaluation.periods_per_year`` 对日度指标进行年化。
# 如果按交易频率构建基准，却用 252 作为年化期数，所得指标就无法与策略指标相比，
# 且低估的倍数为 ``sqrt(bars_per_year / periods_per_year)``：在
# nasdaq100_microstructure 的 15 分钟网格上为 5.1x，在 crypto_perps_funding 的 8 小时网格上为 1.7x。因此，
# 本脚本先按复利计算相邻交易日收盘价之间的收益率。``method`` 字段的值
# ``daily_cross_sectional_mean_close_pct_change`` 一直表明采用的是这种算法，但已提交的文件
# 并未按此计算。
#
# 用法：
#     uv run python scripts/build_benchmark.py --case-study nasdaq100_microstructure
#     uv run python scripts/build_benchmark.py --case-study nasdaq100_microstructure --check
"""Regenerate ``case_studies/<cs>/benchmark/<label>.{parquet,json}``.

These files are the buy-and-hold equal-weight return of the declared universe, and every
strategy in a case study is measured against them through
``case_studies.utils.benchmark.load_benchmark_metrics``. They were committed with no
generator anywhere in the repository, which is how the defects
below survived.

**The benchmark must live on the same grid as the strategy.** The backtester aggregates to
a daily series before it measures anything (``to_daily_returns`` /
``extract_daily_returns_frame``) and ``evaluation.periods_per_year`` annualizes that daily
grid. A benchmark built on the trading cadence and annualized at 252 is not comparable to
it and understates itself by ``sqrt(bars_per_year / periods_per_year)`` - 5.1x on
nasdaq100_microstructure's 15-minute grid, 1.7x on crypto_perps_funding's 8-hour one. So
this compounds to a daily close-to-close return first, which is what the ``method`` field
``daily_cross_sectional_mean_close_pct_change`` has always claimed and what the committed
files did not do.

Usage:
    uv run python scripts/build_benchmark.py --case-study nasdaq100_microstructure
    uv run python scripts/build_benchmark.py --case-study nasdaq100_microstructure --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir

# （`data` 包中的加载器名称、要请求的 K 线频率、加载器是否接受 `lazy=` 参数）。
# 要支持一个新的案例研究，只需添加一个条目。只有实际使用该条目重新生成过基准，
# 才算添加完成。
_LOADERS: dict[str, tuple[str, str, bool]] = {
    "nasdaq100_microstructure": ("load_nasdaq100_bars", "1m", True),
    "crypto_perps_funding": ("load_crypto_perps", "8h", False),
}

# 以下案例研究使用未复权的 K 线，因此相邻收盘价之间的收益率会受到期间公司行为的影响。
# AlgoSeek 的 NASDAQ-100 分钟级历史数据包含 `last_trade_price`，但其 63 列中没有复权字段：
# AAPL 在 2020-08-28 的收盘价为 499.23，在 2020-08-31 为 129.04，而
# TSLA 在三天后按 5:1 拆股。两次拆股都发生在验证窗口内。
# `load_sp500_daily_bars` 提供累计复权因子 `adj_factor`，使 `close * adj_factor` 在拆股前后
# 保持连续（AAPL 从 4044.2 -> 4181.4，对应实际涨幅 +3.4%）。
#
# 加密货币永续合约不涉及公司行为，因此这里没有列入这类合约，并非遗漏。
# 也正因如此，只有此映射中列出的案例才执行下文的残余拆股筛查。
_ADJUSTMENT_SOURCE: dict[str, str] = {
    "nasdaq100_microstructure": "load_sp500_daily_bars",
}

# 对于复权数据未覆盖的标的，可通过以下价格比率识别尚未处理的拆股。
# 按价格比率匹配，而非按收益率阈值筛选，就能在横截面中保留真实的 -40% 单日收益率：
# 只有价格比率与下列某个比率的相对偏差在 `_SPLIT_TOLERANCE` 以内时，才剔除该次变动。
_SPLIT_RATIOS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0)
_SPLIT_TOLERANCE = 0.02


def _daily_closes(case_study: str, symbols: list[str], start: str, end: str) -> pl.DataFrame:
    # 中文说明
    # 取 ``[start, end]`` 区间内各标的每个交易日最后一根有成交的 K 线的收盘价。
    """Last traded close per symbol per session, over ``[start, end]``."""
    if case_study not in _LOADERS:
        raise NotImplementedError(
            f"{case_study} has no loader registered in _LOADERS. Add the loader that "
            f"reads its price panel, then regenerate and commit its benchmark files - do "
            f"not leave the committed ones in place, they have no generator behind them."
        )
    import data as _data

    name, frequency, takes_lazy = _LOADERS[case_study]
    kwargs: dict = dict(frequency=frequency, symbols=symbols, start_date=start, end_date=end)
    if takes_lazy:
        kwargs["lazy"] = True
    frame = getattr(_data, name)(**kwargs)
    lf = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    return (
        lf.select(["timestamp", "symbol", "close"])
        .with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["symbol", "date"])
        .agg(pl.col("close").sort_by("timestamp").last())
        .collect(engine="streaming")
    )


def _apply_adjustment(case_study: str, closes: pl.DataFrame, symbols: list[str]) -> pl.DataFrame:
    # 中文说明
    # 添加 ``adj_close``，并在有复权因子时附上计算该价格所用的 ``adj_factor``。
    """Attach ``adj_close`` and the ``adj_factor`` that produced it, where one exists."""
    if case_study not in _ADJUSTMENT_SOURCE:
        return closes.with_columns(
            pl.col("close").alias("adj_close"),
            pl.lit(None, dtype=pl.Float64).alias("adj_factor"),
        )

    import data as _data

    factors = (
        getattr(_data, _ADJUSTMENT_SOURCE[case_study])(
            start_date=str(closes["date"].min()),
            end_date=str(closes["date"].max()),
            symbols=symbols,
        )
        .select(
            pl.col("timestamp").cast(pl.Date).alias("date"),
            "symbol",
            pl.col("adj_factor").cast(pl.Float64),
        )
        .unique(subset=["symbol", "date"], keep="first")
    )
    # 显示文字：复权：`{factors['symbol'].n_unique()}` 个标的具有 adj_factor（共 `{closes['symbol'].n_unique()}` 个标的），对其余标的按拆股比率筛查尚未处理的拆股
    print(
        f"  adjustment: {factors['symbol'].n_unique()} of {closes['symbol'].n_unique()} "
        f"symbols carry an adj_factor; the rest are screened for residual split ratios"
    )
    return closes.join(factors, on=["symbol", "date"], how="left").with_columns(
        pl.when(pl.col("adj_factor").is_not_null())
        .then(pl.col("close") * pl.col("adj_factor"))
        .otherwise(pl.col("close"))
        .alias("adj_close")
    )


def _drop_residual_splits(per_symbol: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    # 中文说明
    # 对未复权的价格对，如果原始价格之比与拆股比率匹配，就将对应的收益率置空。
    #
    # 如果两个端点都有复权因子，价格就已经连续，无需筛查。
    """Null out returns whose raw price ratio is a split ratio, for unadjusted pairs.

    A pair with a factor at both ends is already continuous and is never screened.
    """
    ratio = pl.col("prev_close") / pl.col("close")
    is_split = pl.lit(False)
    for r in _SPLIT_RATIOS:
        for cand in (r, 1.0 / r):
            is_split = is_split | ((ratio / cand - 1.0).abs() < _SPLIT_TOLERANCE)
    flagged = per_symbol.with_columns((is_split & pl.col("unadjusted_pair")).alias("split"))
    return flagged.filter(~pl.col("split")), int(flagged["split"].sum())


def _equal_weight_daily(closes: pl.DataFrame, screen_splits: bool = True) -> pl.DataFrame:
    # 中文说明
    # 计算各标的从前一交易日收盘到当日收盘的收益率，再取横截面等权平均值。
    #
    # 只有当日和前一交易日都有收盘价的标的才参与当日计算，
    # 因此上市或退市本身不会被计为收益。
    #
    # **两个端点的价格必须采用相同的复权口径。** 如果逐行回退到原始收盘价，
    # 那么在复权因子覆盖区间的起点、终点或中间缺失处，就会把复权价与未复权价相除。
    # 例如，收盘价始终为 100，复权因子依次为 [8, null, 8]，算出的收益率却是
    # 先 -87.5% 后 +700%。由于原始价格之比恰好为 1，残余拆股筛查无法发现这一问题。
    # 对于跨越复权因子覆盖边界的价格对，直接剔除，不估算收益率。
    """Cross-sectional equal-weight mean of each symbol's daily close-to-close return.

    A symbol contributes on a session only when it has a close on that session AND on the
    one before it, so a listing or a delisting never enters as a return.

    **Both endpoints must be on the same price scale.** Falling back to the raw close
    per row divides an adjusted price by an unadjusted one wherever factor coverage
    starts, ends or has a hole: unchanged closes of 100 with factors [8, null, 8] read as
    -87.5% then +700%, and the residual screen cannot see it because the RAW ratio is
    exactly 1. A pair straddling a coverage boundary is dropped, not approximated.
    """
    covered = pl.col("adj_factor").is_not_null()
    per_symbol = (
        closes.sort(["symbol", "date"])
        .with_columns(
            pl.col("adj_close").shift(1).over("symbol").alias("prev_adj"),
            pl.col("close").shift(1).over("symbol").alias("prev_close"),
            covered.alias("covered"),
            covered.shift(1).over("symbol").alias("prev_covered"),
        )
        .with_columns(
            pl.when(pl.col("covered") & pl.col("prev_covered"))
            .then(pl.col("adj_close") / pl.col("prev_adj") - 1.0)
            .when(~pl.col("covered") & ~pl.col("prev_covered"))
            .then(pl.col("close") / pl.col("prev_close") - 1.0)
            .otherwise(None)
            .alias("ret"),
            (~pl.col("covered") & ~pl.col("prev_covered")).alias("unadjusted_pair"),
        )
        .drop_nulls("ret")
    )
    n_split = 0
    if screen_splits:
        per_symbol, n_split = _drop_residual_splits(per_symbol)
    if n_split:
        # 显示文字：已剔除 `{n_split}` 条价格比率与拆股比率匹配的标的单日记录
        print(f"  dropped {n_split} symbol-session(s) whose price ratio is a split ratio")
    return (
        per_symbol.group_by("date")
        .agg(pl.col("ret").mean().alias("ew_return"), pl.len().alias("n_symbols"))
        .sort("date")
    )


def _metrics(returns: np.ndarray, periods_per_year: int) -> dict:
    if returns.size < 2:
        return {"sharpe": None, "cagr": None, "vol": None, "n_periods": int(returns.size)}
    sd = float(np.std(returns, ddof=1))
    cum = float(np.prod(1.0 + returns) - 1.0)
    return {
        "sharpe": round(float(np.mean(returns) / sd * np.sqrt(periods_per_year)), 6)
        if sd > 0
        else None,
        "cagr": round(float((1.0 + cum) ** (periods_per_year / returns.size) - 1.0), 6),
        "vol": round(sd * float(np.sqrt(periods_per_year)), 6),
        "n_periods": int(returns.size),
    }


def _evaluation_start(case_study: str, label_path: Path):
    # 中文说明
    # 直接从切分器获取策略评估的首个交易日。
    #
    # ``WalkForwardCV`` 根据 ``n_splits`` 和 ``val_size``，
    # 从留出集边界向前回溯构建各折。因此，从标签的首个交易日起向后推 ``train_size`` 个交易日，
    # 得到的起点会有误。在 nasdaq 案例中，这样算出的是 2020-07-02，而切分器给出的是 2020-06-30，
    # 导致两个本应纳入评估的交易日在没有提示的情况下被遗漏。
    """First session the strategy is measured over, from the splitter itself.

    ``WalkForwardCV`` builds folds BACKWARD from the holdout boundary using ``n_splits``
    and ``val_size``, so advancing the label's first session by ``train_size`` lands in
    the wrong place - on nasdaq it gives 2020-07-02 against the splitter's 2020-06-30,
    silently dropping two evaluated sessions.
    """
    folds = generate_cv_splits(
        pl.scan_parquet(label_path).select("timestamp").unique().collect(),
        case_study_id=case_study,
        date_col="timestamp",
    )
    first = min(f["val_start"] for f in folds)
    return first.date() if hasattr(first, "date") else first


def build(case_study: str, check: bool) -> int:
    case_dir = get_case_study_dir(case_study)
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    symbols = list(setup["universe"]["symbols"])
    ppy = int(setup["evaluation"]["periods_per_year"])
    holdout_start = pl.Series([str(setup["evaluation"]["holdout_start"])[:10]]).str.to_date()[0]
    holdout_end = pl.Series([str(setup["evaluation"]["holdout_end"])[:10]]).str.to_date()[0]

    labels_dir, bench_dir = case_dir / "labels", case_dir / "benchmark"
    label_files = sorted(labels_dir.glob("*.parquet"))
    if not label_files:
        print(f"{case_study}: no label parquets under {labels_dir}", file=sys.stderr)
        return 1

    spans = {}
    for lf in label_files:
        hi = (
            pl.scan_parquet(lf)
            .select(pl.col("timestamp").dt.date().max().alias("hi"))
            .collect()["hi"][0]
        )
        spans[lf.stem] = (_evaluation_start(case_study, lf), hi)

    lo = min(v[0] for v in spans.values())
    hi = max(v[1] for v in spans.values())
    # 向前多取一年的数据，以便用前一交易日的收盘价计算首个评估交易日的收益率。
    closes = _daily_closes(case_study, symbols, str(lo.replace(year=lo.year - 1)), str(hi))
    closes = _apply_adjustment(case_study, closes, symbols)
    ew_all = _equal_weight_daily(closes, screen_splits=case_study in _ADJUSTMENT_SOURCE)

    failures = 0
    for label, (l_lo, l_hi) in sorted(spans.items()):
        ew = ew_all.filter((pl.col("date") >= l_lo) & (pl.col("date") <= l_hi))
        is_hold = (ew["date"] >= holdout_start) & (ew["date"] <= holdout_end)
        r = ew["ew_return"].to_numpy()
        val_rows, hold_rows = ew.filter(~is_hold), ew.filter(is_hold)
        validation = _metrics(val_rows["ew_return"].to_numpy(), ppy)

        meta = {
            "case_study": case_study,
            "label": label,
            "method": "daily_cross_sectional_mean_close_pct_change",
            "periods_per_year": ppy,
            "n_symbols_declared": len(symbols),
            "n_symbols_in_universe": int(
                closes.filter(
                    (pl.col("date") >= ew["date"].min()) & (pl.col("date") <= ew["date"].max())
                )["symbol"].n_unique()
            ),
            **validation,
            "ts_min": str(ew["date"].min()),
            "ts_max": str(ew["date"].max()),
            "by_period": {
                "overall": _metrics(r, ppy),
                "validation": validation,
                "holdout": _metrics(hold_rows["ew_return"].to_numpy(), ppy),
                "validation_window": [str(val_rows["date"].min()), str(val_rows["date"].max())],
                "holdout_window": [str(hold_rows["date"].min()), str(hold_rows["date"].max())],
            },
        }
        pq, js = bench_dir / f"{label}.parquet", bench_dir / f"{label}.json"
        frame = ew.select(pl.col("date").alias("timestamp"), "ew_return")

        if check:
            # 比较调用方读取的全部内容。如果只检查总体指标块，那么即使留出集边界已移动，
            # load_benchmark_metrics 实际返回的验证集和留出集指标块都已过时，
            # 检查仍会报告 MATCHES。
            was = json.loads(js.read_text()) if js.exists() else {}
            diffs = [k for k in meta if k != "by_period" and was.get(k) != meta[k]]
            diffs += [
                f"by_period.{k}"
                for k in meta["by_period"]
                if was.get("by_period", {}).get(k) != meta["by_period"][k]
            ]
            # "parquet" 不是元数据键，因此不将其加入 `diffs`，使其完全不参与下方的查找。
            # 否则，meta[k] 会引发 KeyError，
            # 导致其余所有标签的处理都中止。
            parquet_note = None
            if not pq.exists():
                parquet_note = f"  parquet: missing, would write {frame.height} rows"
            elif not pl.read_parquet(pq).equals(frame):
                parquet_note = (
                    f"  parquet: committed {pl.read_parquet(pq).height} rows against {frame.height}"
                )
            print(f"{label}: {'DIFFERS' if diffs or parquet_note else 'MATCHES'} committed")
            for k in diffs:
                failures += 1
                if k.startswith("by_period."):
                    inner = k.split(".", 1)[1]
                    print(
                        f"  {k}: {was.get('by_period', {}).get(inner)} -> {meta['by_period'][inner]}"
                    )
                else:
                    print(f"  {k}: {was.get(k)} -> {meta[k]}")
            if parquet_note:
                failures += 1
                print(parquet_note)
            continue

        bench_dir.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(pq)
        js.write_text(json.dumps(meta, indent=2) + "\n")
        # 显示文字：`{label}`：`{frame.height}` 个交易日，`{meta['n_symbols_in_universe']}` 个标的，总体 `{meta['by_period']['overall']['sharpe']}`，验证集 `{validation['sharpe']}`，留出集 `{meta['by_period']['holdout']['sharpe']}`
        print(
            f"{label}: {frame.height} sessions, {meta['n_symbols_in_universe']} symbols, "
            f"overall {meta['by_period']['overall']['sharpe']}, "
            f"validation {validation['sharpe']}, "
            f"holdout {meta['by_period']['holdout']['sharpe']}"
        )
    return 1 if (check and failures) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case-study", required=True)
    ap.add_argument("--check", action="store_true", help="compare with the committed files")
    args = ap.parse_args()
    raise SystemExit(build(args.case_study, args.check))
