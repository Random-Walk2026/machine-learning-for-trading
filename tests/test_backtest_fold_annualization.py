# 中文说明
# 每折的回测指标都必须按收益率序列的频率年化。
#
# 无论策略多久调仓一次，`daily_returns` 在每个交易日都有一行。按*调仓频率*年化会低估夏普比率、索提诺比率和波动率，正确值是所得值的 sqrt(true_ppy / cadence_ppy) 倍。对于按月调仓、使用日收益率的 ETF 策略，这一倍数为 sqrt(252/12) = 4.583。这就是 ETF 各折的夏普比率落在 [-0.040, +0.618] 范围内，而同一收益率序列在整个窗口内的夏普比率却为 +1.3256 的原因。复合年增长率（CAGR）的复利指数中含有年化因子，因此 CAGR 也会变化，但不按上述比例变化，卡尔马比率则随 CAGR 变化。total_return 和 max_drawdown 不变。
#
# 应以各案例研究的 setup.yaml 中的 `evaluation.periods_per_year` 为准。只有这一来源能区分真正的月度序列（`us_firm_characteristics`，12）和按月调仓、逐日盯市的策略（`etfs`，252）。查交易日历会算错前者，查调仓频率会算错后者。
"""Per-fold backtest metrics must annualize at the return-series frequency.

`daily_returns` carries one row per session no matter how often the strategy
rebalances. Annualizing it at the *rebalance cadence* under-states Sharpe,
Sortino and volatility by sqrt(true_ppy / cadence_ppy), which for a
monthly-rebalanced ETF strategy on daily returns is sqrt(252/12) = 4.583. That
is how the ETF fold Sharpes came to sit in [-0.040, +0.618] while the
full-window Sharpe of the same return series was +1.3256. CAGR carries the
factor in a compounding exponent, so it moves too but not by that ratio, and
Calmar moves with CAGR. total_return and max_drawdown do not move.

The authority is `evaluation.periods_per_year` in each case study's setup.yaml.
It is the only source that distinguishes a genuinely monthly series
(`us_firm_characteristics`, 12) from a monthly-rebalanced strategy marked to
market daily (`etfs`, 252). A calendar lookup gets the first one wrong and a
cadence lookup gets the second one wrong.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils.uncertainty import periods_per_year_from_setup

CASE_STUDIES = [
    "cme_futures",
    "crypto_perps_funding",
    "etfs",
    "fx_pairs",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_equities_panel",
    "us_firm_characteristics",
]


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_every_case_study_declares_periods_per_year(case_study: str) -> None:
    # 中文说明
    # 这项修复依赖每个案例研究都声明每年期数，因此用测试确保这一点。
    """The fix depends on this being declared everywhere, so pin it."""
    assert periods_per_year_from_setup(case_study) > 0


def test_daily_marked_case_studies_are_not_annualized_at_rebalance_cadence() -> None:
    # 中文说明
    # `etfs` 按月调仓，但逐日盯市 → 每年期数为 252，而非 12。
    #
    # 这个缺陷正是因为混淆了这两种频率。如果有人再从 `rebalance.cadence` 推导年化因子，这个测试就会失败。
    """`etfs` rebalances monthly but marks to market daily → 252, not 12.

    This is the exact confusion the bug was. If someone re-derives the
    annualization factor from `rebalance.cadence`, this fails.
    """
    assert periods_per_year_from_setup("etfs") == 252
    assert periods_per_year_from_setup("crypto_perps_funding") == 365
    # 这是唯一一个收益率确实按月记录的案例研究。
    assert periods_per_year_from_setup("us_firm_characteristics") == 12


def _sharpe(returns: np.ndarray, ppy: int) -> float:
    return float(returns.mean() / returns.std(ddof=1) * math.sqrt(ppy))


def test_fold_metrics_use_setup_value_when_caller_passes_zero(monkeypatch) -> None:
    # 中文说明
    # `periods_per_year=0` 时，必须从 setup.yaml 确定每年期数，不能查交易日历。
    #
    # 修复之前，参数为零时会直接转去查交易所日历。对每个股票交易场所，查到的都是 ~252，与 `us_firm_characteristics` 声明的 12 不符。这里直接提供各折的边界，无需从建模数据集读取，因此测试无需磁盘上的数据就能验证这一取值分支。
    #
    # 这个测试能区分修复前后的实现：修复前算出的夏普比率采用的是 252，第一个断言会失败。
    """`periods_per_year=0` must resolve via setup.yaml, not the calendar.

    Before the fix the zero path fell straight through to an exchange-calendar
    lookup, which returns ~252 for every equity venue and so disagreed with
    `us_firm_characteristics`'s declared 12. Fold boundaries are supplied here
    rather than read from a modeling dataset, so the test pins the resolution
    branch without needing data on disk.

    Discriminating: against the pre-fix implementation the computed Sharpe is
    the 252 one, and the first assertion fails.
    """
    import case_studies.utils.cv_window as cv_window
    from case_studies.utils.registry.metrics import compute_backtest_fold_metrics

    monkeypatch.setattr(
        cv_window,
        "fold_boundaries",
        lambda cs, label: [{"fold": 0, "val_start": "2020-01-31", "val_end": "2021-12-31"}],
    )

    ts = pl.date_range(date(2020, 1, 31), date(2021, 12, 31), interval="1mo", eager=True)
    rng = np.random.default_rng(7)
    rets = rng.normal(0.004, 0.03, len(ts))
    frame = pl.DataFrame({"timestamp": ts, "daily_return": rets})

    out = compute_backtest_fold_metrics(
        frame, "us_firm_characteristics", label="fwd_ret_1m", periods_per_year=0
    )

    assert set(out) == {0}
    assert out[0]["sharpe"] == pytest.approx(_sharpe(rets, 12), rel=1e-6)
    # 回退到交易所日历时本会得到的值。
    assert out[0]["sharpe"] != pytest.approx(_sharpe(rets, 252), rel=1e-6)


def test_fold_metrics_reconcile_the_setup_value_against_a_thinned_grid(monkeypatch) -> None:
    # 中文说明
    # 回填时会省略年化因子参数，这条路径会遇到经过抽稀的时间网格。
    #
    # `BacktestExplorer.backfill_fold_metrics` 读取已保存的 `daily_returns.parquet`，调用 `compute_backtest_fold_metrics` 时不传入年化因子。这些文件有些由向量化路径写出，抽稀后只保留调仓日的数据。如果使用声明的 252，就会把每年约 74 行的序列按日频年化，导致回填的各折指标与一同存储的总体指标相矛盾。
    #
    # 这个测试能区分两种取值方式：在加入频率核对逻辑之前，这条路径会无条件读取 setup.yaml，按 252 年化，而最后一个断言会排除这样算出的值。
    """The omitted-argument path is the backfill path, and it sees thinned grids.

    `BacktestExplorer.backfill_fold_metrics` reads a stored `daily_returns.parquet`
    and calls `compute_backtest_fold_metrics` without a factor. Those artifacts
    include the ones the vectorized path wrote, which are thinned to rebalance
    dates. Taking the declared 252 there annualizes a roughly 74-row year at the
    daily rate, so the backfilled fold metrics would contradict the overall
    metrics stored beside them.

    Discriminating: reading setup.yaml unconditionally, which is what this path
    did before the reconciliation, gives the 252 value the last assertion rejects.
    """
    import case_studies.utils.cv_window as cv_window
    from case_studies.utils.registry.metrics import compute_backtest_fold_metrics

    monkeypatch.setattr(
        cv_window,
        "fold_boundaries",
        lambda cs, label: [{"fold": 0, "val_start": "2014-01-01", "val_end": "2021-12-31"}],
    )

    ts = pl.date_range(
        date(2014, 1, 1), date(2021, 12, 31), interval="1d", eager=True
    ).gather_every(5)
    rng = np.random.default_rng(13)
    rets = rng.normal(0.001, 0.02, len(ts))
    frame = pl.DataFrame({"timestamp": ts, "daily_return": rets})

    out = compute_backtest_fold_metrics(frame, "sp500_options", label="ret_to_expiry")

    observed = int(len(ts) / ((ts[-1] - ts[0]).days / 365.25))
    assert observed < 120, "expected the thinned grid to be materially coarser than daily"
    assert out[0]["sharpe"] == pytest.approx(_sharpe(rets, observed), rel=1e-6)
    assert out[0]["sharpe"] != pytest.approx(_sharpe(rets, 252), rel=1e-6)


def _vectorized(case_study: str, label: str, cadence: str, ts) -> tuple[dict, np.ndarray]:
    from case_studies.utils.backtest_runner import _run_vectorized

    rng = np.random.default_rng(11)
    y_true = rng.normal(0.002, 0.02, len(ts))
    frame = {"timestamp": ts, "symbol": ["AAA"] * len(ts)}
    out = _run_vectorized(
        weights=pl.DataFrame({**frame, "weight": [1.0] * len(ts)}),
        predictions=pl.DataFrame({**frame, "y_true": y_true, "y_pred": y_true}),
        prices=pl.DataFrame({**frame, "close": 100.0}),
        cost_spec={"model": "percentage", "commission_bps": 0.0, "slippage_bps": 0.0},
        cadence=cadence,
        label=label,
        case_study=case_study,
        initial_cash=1e6,
        prediction_hash=None,
    )
    return out, out["daily_returns"]["daily_return"].to_numpy()


def test_vectorized_path_uses_declared_frequency_when_the_grid_matches_it() -> None:
    # 中文说明
    # 生产环境中走这条路径的案例研究是 `us_firm_characteristics`。
    #
    # 它的 rebalance_step 为 1，预测按月生成，因此该函数写出的时间网格也是月度网格，与声明的每年 12 期一致。
    """`us_firm_characteristics` is the case study production sends down this path.

    Its rebalance_step is 1 and its predictions are monthly, so the grid this
    function writes is monthly and the declared 12 describes it.
    """
    ts = pl.date_range(date(2014, 1, 31), date(2021, 12, 31), interval="1mo", eager=True)
    out, realized = _vectorized("us_firm_characteristics", "fwd_ret_1m", "monthly_month_end", ts)

    assert out["metrics"]["sharpe"] == pytest.approx(_sharpe(realized, 12), rel=1e-6)


def test_vectorized_path_defers_to_the_grid_it_wrote_when_thinning_coarsens_it() -> None:
    # 中文说明
    # 声明值描述的是登记的时间网格，未必适用于这里的网格。
    #
    # 这条路径先对预测数据做抽稀，只保留调仓日。`sp500_options` 的 rebalance_step 为 5，因此日频预测网格抽稀后每年约剩 74 行，而声明值为 252。此时按 252 年化，会把夏普比率放大到应有值的 sqrt(252/74) 倍。这个测试能识别两种错误取法：修复前的代码对 "daily" 使用频率表中的 252，无条件读取 setup.yaml 也会得到 252。
    """The declared value describes the registered grid, not always this one.

    This path thins predictions to rebalance dates first. `sp500_options` has
    rebalance_step 5, so a daily prediction grid leaves roughly 74 rows a year
    against a declared 252. Annualizing at 252 there would inflate Sharpe by
    sqrt(252/74). Discriminating both ways: the pre-fix code used the cadence
    table's 252 for "daily", and reading setup.yaml unconditionally gives 252
    as well.
    """
    ts = pl.date_range(date(2014, 1, 1), date(2021, 12, 31), interval="1d", eager=True)
    out, realized = _vectorized("sp500_options", "ret_to_expiry", "daily", ts)

    n = len(realized)
    span_years = (ts[-1] - ts[0]).days / 365.25
    observed = n / span_years
    assert observed < 120, "expected the thinned grid to be materially coarser than daily"
    assert out["metrics"]["sharpe"] == pytest.approx(_sharpe(realized, int(observed)), rel=1e-6)
    assert out["metrics"]["sharpe"] != pytest.approx(_sharpe(realized, 252), rel=1e-6)


def test_overall_and_fold_metrics_resolve_the_same_factor() -> None:
    # 中文说明
    # 同一次回测的总体指标和各折指标必须使用相同的年化因子。
    #
    # `run_backtest` 和 `_run_vectorized` 都对同一个收益率数据框调用 `resolve_periods_per_year`，因此，如果网格抽稀导致总体指标改用不同于声明值的年化因子，各折指标也会随之改用同一因子。
    """One backtest must not annualize its overall and per-fold metrics apart.

    `run_backtest` and `_run_vectorized` both call `resolve_periods_per_year` on
    the same return frame, so a thinned grid that pushes the overall metrics off
    the declared value pushes the fold metrics with it.
    """
    from case_studies.utils.backtest_runner import resolve_periods_per_year

    daily = pl.DataFrame(
        {
            "timestamp": pl.date_range(date(2014, 1, 1), date(2021, 12, 31), "1d", eager=True),
            "daily_return": 0.001,
        }
    )
    assert resolve_periods_per_year("etfs", daily) == 252

    # 如果网格抽稀后的每年期数远低于声明的 252，就不能按 252 年化。
    thinned = daily.gather_every(5)
    assert resolve_periods_per_year("sp500_options", thinned) < 120

    # 如果序列确实是月频，且声明的每年期数为 12，就沿用这个整数值。
    monthly = pl.DataFrame(
        {
            "timestamp": pl.date_range(date(2014, 1, 31), date(2021, 12, 31), "1mo", eager=True),
            "daily_return": 0.001,
        }
    )
    assert resolve_periods_per_year("us_firm_characteristics", monthly) == 12


def test_a_long_internal_gap_does_not_look_like_a_coarser_grid() -> None:
    # 中文说明
    # 日频序列中出现缺口，并不能说明它不是日频序列。
    #
    # 用行数除以总时间跨度，无法区分市场暂停交易和网格抽稀。如果把有缺口的日频序列误判为低频序列，就会以低于该序列惯例的频率年化。因此改用典型时间间隔测量频率，在计算间隔数量和时间跨度时同时剔除缺口。
    #
    # 为确保测试能区分两种算法，断言要求按上述简单方法算出的密度远低于 252，低到足以越过频率校正阈值，取代声明值。
    """A hole in a daily series is not evidence that the series is not daily.

    Rows-over-elapsed-span cannot tell a suspended market from a thinned grid,
    and reading a gapped daily series as coarse would annualize it below its own
    convention. The rate is measured over typical intervals instead, so the hole
    leaves the count and the span together.

    Discriminating: the naive density is asserted to be far enough below 252
    that it would have crossed the reconciliation threshold and overridden the
    declared value.
    """
    from case_studies.utils.backtest_runner import (
        observed_periods_per_year,
        reconcile_periods_per_year,
    )

    sessions = pl.date_range(date(2016, 1, 1), date(2021, 12, 31), "1d", eager=True).filter(
        pl.date_range(date(2016, 1, 1), date(2021, 12, 31), "1d", eager=True).dt.weekday() <= 5
    )
    # 这个市场在六年中休市了三年半。
    gapped = sessions.filter((sessions < date(2017, 7, 1)) | (sessions >= date(2021, 1, 1)))
    frame = pl.DataFrame({"timestamp": gapped, "daily_return": 0.001})

    naive_density = len(gapped) / ((gapped[-1] - gapped[0]).days / 365.25)
    assert naive_density < 126, "test is only meaningful if the naive measure would have fired"

    assert observed_periods_per_year(frame) == pytest.approx(252, rel=0.05)
    assert reconcile_periods_per_year(252, frame, case_study="etfs") == 252

    # 仍然必须能识别真正经过抽稀的网格，否则这项检查就没有作用。
    thinned = pl.DataFrame({"timestamp": sessions.gather_every(5), "daily_return": 0.001})
    assert reconcile_periods_per_year(252, thinned, case_study="sp500_options") < 120


def test_an_intraday_grid_is_not_annualized_above_its_declared_convention() -> None:
    # 中文说明
    # 网格比声明的更密，说明 setup.yaml 已经过时，不能据此调高年化因子。
    #
    # 剔除隔夜间隔会使 NYSE 的 15 分钟序列看起来连续不断，因此测得的频率约为每年 35,000 期，而 `nasdaq100_microstructure` 声明的是 252。采用这个实测频率，会把夏普比率放大到约 12 倍。只有网格比声明的更稀疏时才会覆盖声明值，因为抽稀只会让网格变稀疏。
    """A finer grid than declared is a stale setup.yaml, not a licence to inflate.

    Dropping overnight gaps makes a 15-minute NYSE series look continuous, so
    measuring its rate gives roughly 35,000 a year against the 252 declared for
    `nasdaq100_microstructure`. Deferring to that would multiply Sharpe by about
    12. The override only fires when the grid is coarser than declared, which is
    the one thing thinning can do to it.
    """
    from case_studies.utils.backtest_runner import (
        observed_periods_per_year,
        reconcile_periods_per_year,
    )

    session_bars = []
    for day in pl.date_range(date(2021, 1, 4), date(2021, 12, 31), "1d", eager=True):
        if day.weekday() > 5:
            continue
        session_bars += [
            datetime(day.year, day.month, day.day, 9, 30) + timedelta(minutes=15 * i)
            for i in range(26)
        ]
    frame = pl.DataFrame({"timestamp": session_bars, "daily_return": 0.0001})

    assert observed_periods_per_year(frame) > 20_000, "overnight gaps are dropped by design"
    assert reconcile_periods_per_year(252, frame, case_study="nasdaq100_microstructure") == 252


def test_engine_path_annualizes_like_the_rest_of_the_pipeline() -> None:
    # 中文说明
    # 引擎路径过去从交易所日历读取每年期数，但没有一个案例研究声明要以交易所日历为准。
    #
    # `calendar_periods_per_year` 对所有股票交易场所都返回 252，因此通过引擎运行 `us_firm_characteristics` 时，总体指标按 252 年化，各折指标却使用声明的 12，导致并列存储的两个夏普比率在年化上相差 4.58 倍。这个测试能识别两种取值方式：它直接断言交易日历的取值，因此如果总体指标仍采用日历值，第二个断言就会失败。
    """The engine path read the exchange calendar, which no case study declares.

    `calendar_periods_per_year` returns 252 for every equity venue, so an
    engine-backed `us_firm_characteristics` run annualized its overall metrics
    at 252 while its per-fold metrics used the declared 12 - a factor of 4.58 on
    Sharpe between two numbers stored side by side. Discriminating: the calendar
    value is asserted directly, so taking it again fails the second assertion.
    """
    from case_studies.utils.backtest_runner import (
        calendar_periods_per_year,
        overall_periods_per_year,
    )

    monthly = pl.DataFrame(
        {
            "timestamp": pl.date_range(date(2014, 1, 31), date(2021, 12, 31), "1mo", eager=True),
            "daily_return": 0.001,
        }
    )

    assert calendar_periods_per_year("NYSE") == 252
    assert overall_periods_per_year("us_firm_characteristics", "NYSE", monthly) == 12
    # 未指定案例研究 → 没有声明值，因此沿用交易日历的取值。
    assert overall_periods_per_year(None, "NYSE", monthly) == 252


def test_cadence_table_is_gone() -> None:
    # 中文说明
    # 已移除的频率表是这个缺陷的根源，不能再引入。
    """The removed table was the defect's source; keep it removed."""
    import case_studies.utils.backtest_runner as br

    assert not hasattr(br, "_PERIODS_PER_YEAR")
