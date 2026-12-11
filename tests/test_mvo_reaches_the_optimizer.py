# 中文说明
# `compute_mvo_weights` 不得在没有任何提示的情况下退回等权配置。
#
# 有两个因素决定一条 `mvo_ledoit_wolf` 记录对应的是优化结果还是其回退方案，直至 2026-09-24，这两个因素都无从查看。观测数下限原为 `max(top_k, lookback // 2)`，其中 `top_k` 表示横截面宽度。配置规格省略这一项时，`_apply_allocation` 默认使用整个交易标的池的大小。于是，在 `sp500_options` 中，63 天回看窗口要求至少有 268 个观测值；在 `us_equities_panel` 中，126 天回看窗口要求至少有 3,113 个观测值。没有任何窗口能达到相应下限，因此每次再平衡返回的都是等权配置，却仍标为 MVO，注册表记录对此毫无说明。
"""`compute_mvo_weights` must not silently become equal weight.

Two things decide whether an `mvo_ledoit_wolf` row is an optimization or its own
fallback, and until 2026-09-24 neither was visible anywhere. The observation floor
was `max(top_k, lookback // 2)`, and `top_k` is a cross-section width that
`_apply_allocation` defaults to the size of the whole traded universe when the
allocation spec omits it. On `sp500_options` that put the floor at 268 observations
against a 63-day lookback and on `us_equities_panel` at 3,113 against 126: floors no
window can reach, so every rebalance returned equal weight under an MVO label, with
nothing in the registry row saying so.
"""

import logging

import numpy as np
import polars as pl

from case_studies.utils.allocation import compute_mvo_weights

DAYS = 200
SYMBOLS = [f"S{i:02d}" for i in range(6)]


def _panel(n_days: int = DAYS, symbols: list[str] | None = None) -> pl.DataFrame:
    symbols = symbols or SYMBOLS
    rng = np.random.default_rng(7)
    dates = pl.date_range(
        pl.date(2020, 1, 1), pl.date(2020, 1, 1) + pl.duration(days=n_days - 1), eager=True
    )
    rows = []
    for j, sym in enumerate(symbols):
        price = 100.0 * np.cumprod(1.0 + rng.normal(0.0004 * (j + 1), 0.01, n_days))
        rows.append(pl.DataFrame({"timestamp": dates, "symbol": sym, "close": price}))
    return pl.concat(rows).cast({"timestamp": pl.Datetime("us")})


def _predictions(prices: pl.DataFrame) -> pl.DataFrame:
    rng = np.random.default_rng(11)
    return prices.select("timestamp", "symbol").with_columns(
        y_score=pl.Series(rng.normal(size=prices.height))
    )


def _is_equal_weight(weights: pl.DataFrame) -> pl.DataFrame:
    return weights.group_by("timestamp").agg(
        flat=(pl.col("weight").max() - pl.col("weight").min()).abs() < 1e-12
    )


def test_a_universe_wider_than_the_lookback_still_optimizes():
    # 中文说明
    # 正是这样的数据维度，使 MVO 在 sp500_options 的每次再平衡中都返回等权配置。
    #
    # 传入的 `top_k` 等于标的池大小，远超给定回看期内任何窗口能提供的观测数。下限衡量的是观测数，因此不能随调用方声明的横截面宽度而增大。
    """The shape that made MVO equal weight on every sp500_options rebalance.

    `top_k` arrives as the universe size, far larger than any window the lookback can
    supply. The floor is a count of observations, so it must not scale with the
    cross-section the caller declared.
    """
    prices = _panel()
    weights = compute_mvo_weights(
        _predictions(prices), prices, top_k=268, lookback=63, max_weight=1.0
    )
    assert weights.height > 0
    flat = _is_equal_weight(weights)
    assert not flat["flat"].all(), "every rebalance fell back to equal weight"


def test_the_floor_still_refuses_fewer_observations_than_the_cross_section():
    # 中文说明
    # 这是阴性对照，必须让执行流程通过前置检查，确实到达观测数下限检查。
    #
    # 窗口足够长，可以通过 `height < lookback // 2` 这一关，但完整行数小于横截面宽度：共有 40 个标的，63 天回看窗口中的许多行都有缺失值。估计涉及的资产数超过了可用观测数，这正是设置下限所要处理的情形。
    """The negative control, and it has to reach the floor rather than the guard above it.

    A window long enough to clear `height < lookback // 2` but holding fewer complete
    rows than the cross-section is wide: 40 names against a 63-day lookback whose rows
    are punched through with gaps. The estimate spans more assets than it has
    observations, which is the condition the floor exists for.
    """
    symbols = [f"W{i:02d}" for i in range(40)]
    prices = _panel(n_days=120, symbols=symbols)
    # 将一个标的在大多数日期的数据设为缺失，使得按行删除含 NaN 的记录后，剩余的完整观测数少于列数。
    gapped = prices.with_columns(
        close=pl.when((pl.col("symbol") == symbols[0]) & (pl.col("timestamp").dt.day() % 3 != 0))
        .then(None)
        .otherwise(pl.col("close"))
    )
    weights = compute_mvo_weights(
        _predictions(gapped), gapped, top_k=40, lookback=63, max_weight=1.0
    )
    flat = _is_equal_weight(weights)
    assert flat["flat"].all(), (
        "40 columns with fewer than 40 complete rows is not an estimable covariance"
    )


def test_a_mostly_degenerate_run_says_so(caplog):
    # 中文说明
    # 从运行记录上看，完全退回备用方案的配置器与正常执行优化的配置器没有区别。
    """An allocator that became its own fallback reads exactly like one that ran."""
    prices = _panel(n_days=20)
    with caplog.at_level(logging.WARNING, logger="case_studies.utils.allocation"):
        compute_mvo_weights(_predictions(prices), prices, top_k=6, lookback=126, max_weight=1.0)
    assert any("returned equal weight on" in r.message for r in caplog.records)


def test_a_healthy_run_is_quiet(caplog):
    # 中文说明
    # 同一对照的另一面：当优化器实际完成优化时，不应发出警告。
    """The other side of the same control: no warning when the optimizer does the work."""
    prices = _panel()
    with caplog.at_level(logging.WARNING, logger="case_studies.utils.allocation"):
        compute_mvo_weights(_predictions(prices), prices, top_k=6, lookback=63, max_weight=1.0)
    assert not [r for r in caplog.records if "returned equal weight on" in r.message]
