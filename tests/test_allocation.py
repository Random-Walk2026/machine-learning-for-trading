# 中文说明
# case_studies/utils/allocation.py 的测试——投资组合权重契约。
#
# 这些配置器衔接模型预测与回测引擎。
# 这里一旦出现未被察觉的回归错误，第 17 章及以后各章的所有结果都会出错。
#
# 测试锁定的是*结构性*契约，而非精确数值：
#
# - 在每个时间戳，纯多头组合的权重之和为 1
# - 纯多头组合的所有权重均非负
# - 多空组合的权重须保持资金中性（净敞口 ≈ 0），总杠杆 ≈ 2
#   （逆波动率 / 风险平价 / HRP）或总杠杆 ≈ 1（MVO）
# - 当资产数量充足时，多空两侧各选出恰好 ``top_k`` 项资产
# - 输出列按预期顺序排列为 ``[timestamp, symbol, weight]``
#
# MVO 的具体数值由 SLSQP 求得，可能随 scipy 版本而异，因此数值断言较宽松，
# 只检查总敞口、净敞口和资产数量，不锁定单项资产的权重。
#
# ``synthetic_panel`` 测试夹具生成 8 个标的 × 300 个日期的随机游走价格。
# MVO 需要完整的回看窗口（126 天），HRP 需要 ``vol_window``
# （63 天）。该夹具为两种配置器都提供了足够长的调仓前历史数据。
"""Tests for case_studies/utils/allocation.py — portfolio weight contracts.

These allocators sit between model predictions and the backtest engine.
A silent regression here would corrupt every Ch17+ result.

The tests pin *structural* contracts, not exact numerical values:

- Long-only weights sum to 1 per timestamp
- Long-only weights are all non-negative
- Long/short weights are dollar-neutral (net ≈ 0) with gross leverage ≈ 2
  (inverse-vol / risk-parity / HRP) or gross ≈ 1 (MVO)
- Exactly ``top_k`` assets per side are selected when enough assets exist
- Output columns are ``[timestamp, symbol, weight]`` in the expected order

Exact MVO values come from SLSQP and may vary across scipy versions, so the
numeric pins are loose (gross, net, count) rather than per-asset weights.

The ``synthetic_panel`` fixture builds 8 symbols × 300 dates of random-walk
prices. MVO needs a full lookback window (126 days); HRP needs ``vol_window``
(63 days). The fixture gives both allocators enough runway before the
rebalance timestamps.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils.allocation import (
    compute_hrp_weights,
    compute_inverse_vol_weights,
    compute_mvo_weights,
    compute_risk_parity_weights,
)

# -----------------------------------------------------------------------------
# 测试夹具
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_panel() -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 返回 8 个标的 × 300 天的 (predictions, prices)，含 3 个调仓日。
    #
    # 价格遵循几何随机游走，各项资产的波动率不同（因此逆波动率法
    # 会给出不同的权重）。评分按标的编号（S0..S7）递增，
    # 因此 top_k 的选择结果是确定的。
    """Return (predictions, prices) for 8 symbols × 300 days with 3 rebalance dates.

    Prices: geometric random walk with asset-specific vol (so inverse-vol
    produces distinguishable weights). Scores are ascending by symbol id
    (S0..S7) so top_k picks deterministically.
    """
    rng = np.random.default_rng(42)
    n_symbols = 8
    n_dates = 300
    symbols = [f"S{i}" for i in range(n_symbols)]
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 12, 31), "1d", eager=True)[:n_dates]

    vols = 0.005 + 0.005 * np.arange(n_symbols) / n_symbols  # 0.5% 至 ~1%
    shocks = rng.normal(0.0, vols[None, :], (n_dates, n_symbols))
    prices = 100.0 * np.exp(np.cumsum(shocks, axis=0))

    price_rows: list[dict] = []
    for i, t in enumerate(ts):
        for j, s in enumerate(symbols):
            price_rows.append({"timestamp": t, "symbol": s, "close": float(prices[i, j])})
    prices_df = pl.DataFrame(price_rows)

    pred_dates = ts[-3:]
    pred_rows: list[dict] = []
    for t in pred_dates:
        for j, s in enumerate(symbols):
            pred_rows.append({"timestamp": t, "symbol": s, "y_score": float(j)})
    predictions = pl.DataFrame(pred_rows)

    return predictions, prices_df


# -----------------------------------------------------------------------------
# 通用契约检查
# -----------------------------------------------------------------------------


def _assert_output_shape(out: pl.DataFrame) -> None:
    assert set(out.columns) == {"timestamp", "symbol", "weight"}


def _assert_long_only_sums_to_1(out: pl.DataFrame) -> None:
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum().alias("s")).sort("timestamp")
    for s in per_date["s"].to_list():
        assert abs(s - 1.0) < 1e-6, per_date


def _assert_non_negative(out: pl.DataFrame) -> None:
    assert (out["weight"] < 0).sum() == 0


def _assert_dollar_neutral(out: pl.DataFrame, gross_target: float) -> None:
    per_date = (
        out.group_by("timestamp")
        .agg(
            net=pl.col("weight").sum(),
            gross=pl.col("weight").abs().sum(),
        )
        .sort("timestamp")
    )
    for net, gross in zip(per_date["net"].to_list(), per_date["gross"].to_list(), strict=True):
        assert abs(net) < 1e-6, f"long-short should net to 0, got {net}"
        assert abs(gross - gross_target) < 1e-6, f"expected gross={gross_target}, got {gross}"


def _assert_top_k_selected(out: pl.DataFrame, top_k: int) -> None:
    per_date = (
        out.group_by("timestamp").agg(n=pl.col("symbol").count()).sort("timestamp")["n"].to_list()
    )
    for n in per_date:
        assert n == top_k, f"expected {top_k} selected, got {n}"


# -----------------------------------------------------------------------------
# compute_inverse_vol_weights
# -----------------------------------------------------------------------------


def test_inverse_vol_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=4)
    _assert_output_shape(out)
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)
    _assert_top_k_selected(out, top_k=4)


def test_inverse_vol_picks_top_k_by_score(synthetic_panel) -> None:
    # 中文说明
    # 评分按 S0..S7 递增 → 前 4 名应为 S4..S7。
    """Scores ascending S0..S7 → top 4 should be S4..S7."""
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=4)
    assert set(out["symbol"].unique().to_list()) == {"S4", "S5", "S6", "S7"}


def test_inverse_vol_long_short_is_dollar_neutral(synthetic_panel) -> None:
    # 中文说明
    # 多空组合取 top_k=3 → 3 个多头头寸的权重各为 +w_i，3 个空头头寸的权重各为 -w_j，总敞口≈2（两侧敞口的绝对值各为 1）。
    """Long/short with top_k=3 → 3 longs @ +w_i, 3 shorts @ -w_j, gross≈2 (two sides of 1)."""
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=3, long_short=True)
    _assert_dollar_neutral(out, gross_target=2.0)


def test_inverse_vol_produces_nonuniform_weights(synthetic_panel) -> None:
    # 中文说明
    # 权重由 1/σ 归一化得到。所选资产的波动率各不相同，
    # 因此权重不能退化为等权重（top_k=4 时各为 0.25）。
    """Weights are 1/σ-normalized — selected assets have heterogeneous vols,
    so weights must not collapse to equal-weight (0.25 for top_k=4).
    """
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=4)
    last_ts = out["timestamp"].max()
    slice_ = out.filter(pl.col("timestamp") == last_ts)
    weights = np.array(slice_["weight"].to_list())
    # 最大与最小权重之间应有明显差异（差值 > 1%）
    assert weights.max() - weights.min() > 0.01


def test_inverse_vol_deterministic(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    a = compute_inverse_vol_weights(predictions, prices, top_k=4)
    b = compute_inverse_vol_weights(predictions, prices, top_k=4)
    assert a.sort("timestamp", "symbol").equals(b.sort("timestamp", "symbol"))


# -----------------------------------------------------------------------------
# compute_risk_parity_weights
# -----------------------------------------------------------------------------


def test_risk_parity_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_risk_parity_weights(predictions, prices, top_k=4)
    _assert_output_shape(out)
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)
    _assert_top_k_selected(out, top_k=4)


def test_risk_parity_long_short_is_dollar_neutral(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_risk_parity_weights(predictions, prices, top_k=3, long_short=True)
    _assert_dollar_neutral(out, gross_target=2.0)


def test_risk_parity_assigns_less_to_high_vol_than_inverse_vol(synthetic_panel) -> None:
    # 中文说明
    # 风险平价法使用 1/σ^1.5（对高波动率的惩罚强于逆波动率法的 1/σ）。
    #
    # 与逆波动率法相比，风险平价法赋予高波动率资产的权重
    # 应相对*更低*。
    """Risk-parity uses 1/σ^1.5 (steeper penalty than inverse-vol's 1/σ).

    High-vol assets should be relatively *less* weighted under risk-parity
    than under inverse-vol.
    """
    predictions, prices = synthetic_panel
    iv = compute_inverse_vol_weights(predictions, prices, top_k=4)
    rp = compute_risk_parity_weights(predictions, prices, top_k=4)
    last_ts = iv["timestamp"].max()
    iv_weights = dict(
        zip(
            iv.filter(pl.col("timestamp") == last_ts)["symbol"].to_list(),
            iv.filter(pl.col("timestamp") == last_ts)["weight"].to_list(),
            strict=True,
        )
    )
    rp_weights = dict(
        zip(
            rp.filter(pl.col("timestamp") == last_ts)["symbol"].to_list(),
            rp.filter(pl.col("timestamp") == last_ts)["weight"].to_list(),
            strict=True,
        )
    )
    # S7 是所选资产中波动率最高的，风险平价法赋予它的权重应低于逆波动率法
    assert rp_weights["S7"] < iv_weights["S7"]


def test_risk_parity_deterministic(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    a = compute_risk_parity_weights(predictions, prices, top_k=4)
    b = compute_risk_parity_weights(predictions, prices, top_k=4)
    assert a.sort("timestamp", "symbol").equals(b.sort("timestamp", "symbol"))


@pytest.mark.parametrize(
    "allocator",
    [compute_inverse_vol_weights, compute_risk_parity_weights],
)
def test_volatility_fallback_never_uses_future_prediction_timestamps(allocator) -> None:
    # 中文说明
    # 追加未来的决策不得改变已输出的权重。
    """Appending future decisions must not change already emitted weights."""
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 6), "1d", eager=True)
    prices = pl.DataFrame(
        {
            "timestamp": list(dates) * 2 + list(dates[2:]),
            "symbol": ["A"] * 6 + ["B"] * 6 + ["C"] * 4,
            "ret": [0.01, -0.01, 0.01, -0.01, 0.01, -0.01]
            + [0.05, -0.05, 0.05, -0.05, 0.05, -0.05]
            + [0.20, -0.20, 0.20, -0.20],
        }
    )
    early = pl.DataFrame(
        {
            "timestamp": [dates[2]] * 3,
            "symbol": ["A", "B", "C"],
            "y_score": [3.0, 2.0, 1.0],
        }
    )
    future = pl.DataFrame(
        {
            "timestamp": [dates[-1]] * 3,
            "symbol": ["A", "B", "C"],
            "y_score": [3.0, 2.0, 1.0],
        }
    )

    prefix = allocator(early, prices, top_k=3, vol_window=3).sort("timestamp", "symbol")
    full = (
        allocator(pl.concat([early, future]), prices, top_k=3, vol_window=3)
        .filter(pl.col("timestamp") == dates[2])
        .sort("timestamp", "symbol")
    )

    assert prefix.equals(full)


@pytest.mark.parametrize(
    "allocator",
    [compute_inverse_vol_weights, compute_risk_parity_weights],
)
def test_missing_vol_fill_is_point_in_time(allocator) -> None:
    start = date(2020, 1, 1)
    early = start + timedelta(days=2)
    late = start + timedelta(days=5)
    symbols = ["A", "B", "C"]
    predictions = pl.DataFrame(
        {
            "timestamp": [early] * 3 + [late] * 3,
            "symbol": symbols + symbols,
            "y_score": [3.0, 2.0, 1.0] * 2,
        }
    )

    def prices(perturb_future: bool) -> pl.DataFrame:
        returns = {
            "A": [None, 0.01, 0.02, 0.03, -0.02, 0.01],
            "B": [0.01, 0.03, -0.01, 0.02, 0.01, -0.02],
            "C": [-0.02, 0.01, 0.04, -0.01, 0.02, 0.03],
        }
        if perturb_future:
            returns["B"][3:] = [0.60, -0.55, 0.70]
            returns["C"][3:] = [-0.40, 0.50, -0.65]
        rows = [
            {"timestamp": start + timedelta(days=index), "symbol": symbol, "ret": values[index]}
            for symbol, values in returns.items()
            for index in range(6)
            if values[index] is not None
        ]
        return pl.DataFrame(rows)

    def early_weights(price_frame: pl.DataFrame) -> np.ndarray:
        return (
            allocator(predictions, price_frame, top_k=3, vol_window=3)
            .filter(pl.col("timestamp") == early)
            .sort("symbol")["weight"]
            .to_numpy()
        )

    base = early_weights(prices(False))
    future_perturbed = early_weights(prices(True))
    np.testing.assert_allclose(base, future_perturbed, atol=1e-15, rtol=0.0)


@pytest.mark.parametrize(
    "allocator",
    [
        compute_inverse_vol_weights,
        compute_risk_parity_weights,
        compute_mvo_weights,
        compute_hrp_weights,
    ],
)
def test_future_price_rows_do_not_change_prior_weights(allocator, synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    decision_time = predictions["timestamp"].min()
    perturbed = prices.with_columns(
        pl.when(pl.col("timestamp") > decision_time)
        .then(pl.col("close") * (1 + pl.col("symbol").str.slice(1).cast(pl.Int64)))
        .otherwise(pl.col("close"))
        .alias("close")
    )

    def decision_weights(price_frame: pl.DataFrame) -> pl.DataFrame:
        return (
            allocator(predictions, price_frame, top_k=4)
            .filter(pl.col("timestamp") == decision_time)
            .sort("symbol")
        )

    baseline = decision_weights(prices)
    future_changed = decision_weights(perturbed)
    assert baseline["symbol"].to_list() == future_changed["symbol"].to_list()
    np.testing.assert_allclose(
        baseline["weight"].to_numpy(), future_changed["weight"].to_numpy(), atol=1e-12, rtol=0.0
    )


# -----------------------------------------------------------------------------
# compute_hrp_weights
# -----------------------------------------------------------------------------


def test_hrp_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_hrp_weights(predictions, prices, top_k=4)
    _assert_output_shape(out)
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)
    _assert_top_k_selected(out, top_k=4)


def test_hrp_long_short_is_dollar_neutral(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_hrp_weights(predictions, prices, top_k=3, long_short=True)
    _assert_dollar_neutral(out, gross_target=2.0)


def test_hrp_falls_back_to_equal_weight_on_short_history() -> None:
    # 中文说明
    # 历史数据 <20 天时，HRP 无法构建协方差矩阵 → 改用等权重。
    """With <20 days of history, HRP cannot form a covariance matrix → equal-weight."""
    rng = np.random.default_rng(0)
    n_dates = 10  # 远低于至少 20 个观测值的要求
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 1, 10), "1d", eager=True)
    price_rows = []
    for i, t in enumerate(ts):
        for j, s in enumerate(["A", "B", "C", "D"]):
            price_rows.append({"timestamp": t, "symbol": s, "close": 100.0 + float(rng.normal())})
    prices = pl.DataFrame(price_rows)
    predictions = pl.DataFrame(
        {
            "timestamp": [ts[-1]] * 4,
            "symbol": ["A", "B", "C", "D"],
            "y_score": [0.0, 1.0, 2.0, 3.0],
        }
    )
    out = compute_hrp_weights(predictions, prices, top_k=4)
    # 等权重 = 每项资产各占 1/4
    for w in out["weight"].to_list():
        assert abs(w - 0.25) < 1e-9


def test_hrp_deterministic(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    a = compute_hrp_weights(predictions, prices, top_k=4)
    b = compute_hrp_weights(predictions, prices, top_k=4)
    assert a.sort("timestamp", "symbol").equals(b.sort("timestamp", "symbol"))


# -----------------------------------------------------------------------------
# compute_mvo_weights
# -----------------------------------------------------------------------------


def test_mvo_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_mvo_weights(predictions, prices, top_k=4, max_weight=0.5)
    _assert_output_shape(out)
    _assert_non_negative(out)
    # 如果某些资产的最优权重低于 1e-6，输出中可能会省略这些资产，
    # 因此不要固定资产数量。权重之和仍应为 ~1。
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum().alias("s"))
    for s in per_date["s"].to_list():
        assert abs(s - 1.0) < 1e-6


def test_mvo_long_short_gross_normalized_to_1_and_dollar_neutral(synthetic_panel) -> None:
    # 中文说明
    # MVO 多空配置将总敞口归一化为 1，并施加资金中性约束。
    """MVO long/short normalizes gross to 1 and uses a dollar-neutral constraint."""
    predictions, prices = synthetic_panel
    out = compute_mvo_weights(predictions, prices, top_k=3, long_short=True, max_weight=0.5)
    _assert_dollar_neutral(out, gross_target=1.0)


def test_mvo_respects_position_cap(synthetic_panel) -> None:
    # 中文说明
    # 归一化后，任何权重都不应超过 max_weight（纯多头分支）。
    """No weight should exceed max_weight after normalization (long-only path)."""
    predictions, prices = synthetic_panel
    out = compute_mvo_weights(predictions, prices, top_k=8, max_weight=0.15)
    # 为重新归一化和浮点误差留出少量容差
    assert out["weight"].max() <= 0.15 + 5e-3


def test_mvo_falls_back_to_equal_weight_on_short_history() -> None:
    # 中文说明
    # 历史数据只有 20 天，而 lookback=126，因此 MVO 回退到等权重配置。
    """With 20 dates of history but lookback=126, MVO falls back to equal weight."""
    rng = np.random.default_rng(0)
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 1, 20), "1d", eager=True)
    price_rows = []
    for t in ts:
        for s in ["A", "B", "C", "D"]:
            price_rows.append({"timestamp": t, "symbol": s, "close": 100.0 + float(rng.normal())})
    prices = pl.DataFrame(price_rows)
    predictions = pl.DataFrame(
        {
            "timestamp": [ts[-1]] * 4,
            "symbol": ["A", "B", "C", "D"],
            "y_score": [0.0, 1.0, 2.0, 3.0],
        }
    )
    out = compute_mvo_weights(predictions, prices, top_k=4)
    for w in out["weight"].to_list():
        assert abs(w - 0.25) < 1e-9


def _two_asset_panel(n_dates: int = 200) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 截面中包含两项资产，具备完整的收益率窗口，每个日期都调仓。
    """A two-name cross-section with a full return window, rebalancing on every date."""
    rng = np.random.default_rng(0)
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 12, 31), "1d", eager=True)[:n_dates]
    price_rows = []
    for t in ts:
        for s in ["A", "B"]:
            price_rows.append({"timestamp": t, "symbol": s, "close": 100.0 + float(rng.normal())})
    prices = pl.DataFrame(price_rows)
    rebalances = ts[-20:]
    predictions = pl.DataFrame(
        {
            "timestamp": [t for t in rebalances for _ in range(2)],
            "symbol": ["A", "B"] * len(rebalances),
            "y_score": [float(rng.normal()) for _ in range(2 * len(rebalances))],
        }
    )
    return predictions, prices


def test_mvo_allocates_a_two_asset_cross_section() -> None:
    # 中文说明
    # `top_k=2` 时，均值–方差问题有解，不应跳过调仓。
    #
    # Ledoit-Wolf 对 2x2 协方差矩阵做收缩估计；在两个权重都有界且总和为一的约束下，
    # SLSQP 面对的是一个适定问题。配置器过去要求至少有三项资产，并用 `continue` 跳过
    # 资产数量不足的每个日期。对于纯多头 `top_k=2` 参数扫描，这意味着所有日期都被跳过：
    # 函数返回空数据框，引擎没有建立任何头寸，最终记录的 2,063 个周期的夏普比率为 0.0。
    """`top_k=2` is a solvable mean-variance problem, not a rebalance to skip.

    Ledoit-Wolf shrinks a 2x2 covariance and the SLSQP solve is well posed on two bounded
    weights that sum to one. The allocator used to require three names and `continue` past
    every date with fewer, which for a long-only `top_k=2` sweep meant every date: the
    function returned an empty frame, the engine opened no position, and the run registered
    as a Sharpe of 0.0 over 2,063 periods.
    """
    predictions, prices = _two_asset_panel()
    out = compute_mvo_weights(predictions, prices, top_k=2, lookback=63)

    assert set(out.columns) == {"timestamp", "symbol", "weight"}
    rebalances = predictions["timestamp"].unique()
    assert out["timestamp"].n_unique() == rebalances.len(), (
        "every rebalance must carry a target weight; a skipped one is an unopened position"
    )
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)


def test_mvo_emits_the_one_feasible_weight_for_a_single_name() -> None:
    # 中文说明
    # 只选中一项资产时，无需优化权重，但仍有一个头寸需要持有。
    """A one-name selection has nothing to optimize but still has a position to hold."""
    rng = np.random.default_rng(1)
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 12, 31), "1d", eager=True)[:200]
    price_rows = [{"timestamp": t, "symbol": "A", "close": 100.0 + float(rng.normal())} for t in ts]
    prices = pl.DataFrame(price_rows)
    predictions = pl.DataFrame({"timestamp": [ts[-1]], "symbol": ["A"], "y_score": [1.0]})

    out = compute_mvo_weights(predictions, prices, top_k=2, lookback=63)

    assert out.height == 1
    assert abs(out["weight"][0] - 1.0) < 1e-9


# -----------------------------------------------------------------------------
# 灵活接受输入：prices 中可以提供 'close' 列，也可以提供 'ret' 列
# -----------------------------------------------------------------------------


def test_inverse_vol_accepts_ret_column_directly(synthetic_panel) -> None:
    # 中文说明
    # 如果 prices 已包含 'ret'，配置器就直接使用该列，无需调用 pct_change('close')。
    """If prices already carry 'ret', the allocator uses it instead of pct_change('close')."""
    predictions, prices = synthetic_panel
    ret_prices = (
        prices.sort("timestamp", "symbol")
        .with_columns(ret=pl.col("close").pct_change().over("symbol"))
        .select("timestamp", "symbol", "ret")
    )
    out = compute_inverse_vol_weights(predictions, ret_prices, top_k=4)
    _assert_long_only_sums_to_1(out)
    _assert_top_k_selected(out, top_k=4)


def test_long_short_top_k_is_capped_to_disjoint_sides() -> None:
    # 中文说明
    # 对 19 项资产请求多空两侧各取前 10 项时，每侧必须选出 9 项，且两侧标的不重叠。
    """A 19-asset top-10 request must produce 9 disjoint names per side."""
    from case_studies.utils.signals import build_target_weights

    timestamp = datetime(2024, 1, 2)
    predictions = pl.DataFrame(
        {
            "timestamp": [timestamp] * 19,
            "symbol": [f"S{i:02d}" for i in range(19)],
            "y_score": [float(i + 1) for i in range(19)],
        }
    )
    weights = build_target_weights(
        predictions,
        method="score_weighted_top_k",
        top_k=10,
        long_short=True,
    )

    assert weights.height == 18
    assert weights.select(pl.struct("timestamp", "symbol").is_duplicated().any()).item() is False
    assert weights.filter(pl.col("weight") > 0).height == 9
    assert weights.filter(pl.col("weight") < 0).height == 9
    assert weights.filter(pl.col("symbol") == "S09").is_empty()


def test_a_cap_redistributes_in_equal_shares_and_drops_no_name() -> None:
    # 中文说明
    # ``_cap_weights`` 给每个未达上限的标的增加相同的权重，而非按比例增加。
    #
    # 文档把上限处理的两个方面都写错了。在有人检查循环代码之前，错误的说法已经写进了
    # 两个案例研究笔记本的正文。文档字符串写的是
    # “按比例重新分配超额权重”，代码却计算 ``excess / n_free``，并给每个
    # 仍低于上限的标的加上这一相同的增量。文档还称上限会改变持有哪些标的，
    # 而代码一行也不过滤。上限一旦起作用，改变的是各标的之间的相对敞口，
    # 持仓标的集合保持不变。
    #
    # 测试夹具的设计让两种规则的差异清晰可见。三个未达上限标的的权重
    # 分别为 0.18、0.08 和 0.04，因此均分时各增 +0.10，而按比例分配时
    # 则分别增加 +0.18、+0.08 和 +0.04。如果起始权重相等，两种规则都能
    # 通过测试，也就无法锁定究竟采用哪条规则。
    """``_cap_weights`` bumps every uncapped name by the same amount, not proportionally.

    Both halves of this were documented wrongly and the wrong version reached prose in
    two case-study notebooks before anyone read the loop. The docstring said
    "redistribute excess proportionally"; the code computes ``excess / n_free`` and adds
    that one bump to every name still under the cap. And a cap was described as changing
    which names are held, when it filters no row at all: what a binding cap moves is the
    relative exposure across an unchanged holding set.

    The fixture is built so the two rules disagree visibly. The three uncapped names
    carry 0.18, 0.08 and 0.04, so an equal share gives each +0.10 while a proportional
    share would give +0.18, +0.08 and +0.04. A test with equal starting weights would
    pass under either rule and pin nothing.
    """
    from case_studies.utils.allocation import _cap_weights

    df = pl.DataFrame(
        {
            "timestamp": ["2016-01-31"] * 4,
            "symbol": ["OVER", "BIG", "MID", "SMALL"],
            "weight": [0.70, 0.18, 0.08, 0.04],
        }
    )
    out = _cap_weights(df, max_weight=0.40)

    assert out.height == df.height, "a cap must drop no name"
    assert sorted(out["symbol"]) == sorted(df["symbol"]), "the holding set must not change"

    before = dict(zip(df["symbol"], df["weight"], strict=True))
    after = dict(zip(out["symbol"], out["weight"], strict=True))

    assert after["OVER"] == pytest.approx(0.40), "the over-cap name is clipped to the cap"
    bumps = [after[s] - before[s] for s in ("BIG", "MID", "SMALL")]
    assert bumps == pytest.approx([0.10, 0.10, 0.10]), (
        "each uncapped name takes an equal share of the 0.30 excess, not a proportional one"
    )
    assert sum(after.values()) == pytest.approx(sum(before.values())), "the cap conserves gross"
