# 中文说明
# 第 18 章笔记本与案例研究的 costs.py 共用的交易成本分析函数。
#
# 提供以下函数：
# - corwin_schultz_spread(): 基于最高价和最低价的价差估计量（Corwin & Schultz 2012）
# - roll_spread(): 基于自协方差的价差估计量（Roll 1984）
# - compute_adv(): 滚动日均成交量
# - compute_adv_usd(): 滚动日均成交额（美元）
# - calibrate_sqrt_impact(): 拟合 Impact = σ·η·√(Q/V) 中的 η
# - estimate_kyle_lambda(): 估计 ΔP = λQ 中的线性价格冲击系数 λ
# - estimate_capacity(): 根据给定的冲击系数和 alpha 估算最大资产管理规模（AUM）
# - breakeven_alpha(): 根据给定的换手率和成本计算盈亏平衡所需的毛 alpha
# - get_fee_schedule(): 获取预定义的交易所费率表
#
# 所有函数均可处理 Polars 的 Series/DataFrame。
"""Shared transaction cost analysis for Ch18 notebooks and case study costs.py.

Provides:
- corwin_schultz_spread(): High-low spread estimator (Corwin & Schultz 2012)
- roll_spread(): Serial covariance spread estimator (Roll 1984)
- compute_adv(): Rolling average daily volume
- compute_adv_usd(): Rolling average daily dollar volume
- calibrate_sqrt_impact(): Fit η in Impact = σ·η·√(Q/V)
- estimate_kyle_lambda(): Linear price-impact coefficient ΔP = λQ
- estimate_capacity(): Max AUM given impact coefficient and alpha
- breakeven_alpha(): Required gross alpha given turnover and costs
- get_fee_schedule(): Codified exchange fee schedules

All functions operate on Polars Series/DataFrames.
"""

from __future__ import annotations

import numpy as np
import polars as pl

# =============================================================================
# 买卖价差估计
# =============================================================================


def corwin_schultz_spread(
    high: pl.Series | pl.Expr,
    low: pl.Series | pl.Expr,
    window: int = 1,
) -> pl.Series | pl.Expr:
    # 中文说明
    # Corwin-Schultz（2012）基于最高价和最低价的价差估计量。
    #
    # 日内最高价大多出现在卖方报价上，最低价大多出现在买方报价上。
    # 利用这一规律，可以根据每日最高价和最低价估计买卖价差。
    #
    # 两期估计量使用以下公式：
    #     β = E[ln(H/L)²]  在相邻的单个周期上求期望
    #     γ = ln(H₂/L₂)²   其中 H₂ 和 L₂ 分别为 2 个周期内的最高价和最低价
    #     α = (√2β - √β) / (3 - 2√2) - √(γ / (3 - 2√2))
    #
    # 价差 S = 2(eᵅ - 1) / (1 + eᵅ)
    #
    # 参数：
    #     high: 最高价（Series 或 Expr）
    #     low: 最低价（Series 或 Expr）
    #     window: 用于对 β 求平均的滚动窗口（默认值 1 = 使用原始估计量）
    #
    # 返回值：
    #     以小数表示的估计价差（非基点）。负值设为 0。
    """Corwin-Schultz (2012) high-low spread estimator.

    Estimates the bid-ask spread from daily high and low prices using the
    insight that daily highs (lows) are predominantly at ask (bid) prices.

    The two-period estimator uses:
        β = E[ln(H/L)²]  over consecutive single periods
        γ = ln(H₂/L₂)²   where H₂, L₂ are 2-period high/low
        α = (√2β - √β) / (3 - 2√2) - √(γ / (3 - 2√2))

    Spread S = 2(eᵅ - 1) / (1 + eᵅ)

    Args:
        high: High prices (Series or Expr)
        low: Low prices (Series or Expr)
        window: Rolling window for averaging β (default 1 = raw estimator)

    Returns:
        Estimated spread as fraction (not bps). Negative values clamped to 0.
    """
    ln_hl = (high / low).log()
    ln_hl_sq = ln_hl**2

    # β：对相邻两期各自的对数极差先求平方和，再取平均
    beta = ln_hl_sq + ln_hl_sq.shift(1)

    # γ：根据 2 个周期内的最高价和最低价计算的对数极差平方
    high_2 = high.rolling_max(2)
    low_2 = low.rolling_min(2)
    gamma = (high_2 / low_2).log() ** 2

    if window > 1:
        beta = beta.rolling_mean(window)
        gamma = gamma.rolling_mean(window)

    # α 系数
    denom = 3 - 2 * np.sqrt(2)  # ≈ 0.1716

    alpha = (((2 * beta).sqrt() - beta.sqrt()) / denom) - (gamma / denom).sqrt()

    # Spread = 2(eᵅ - 1) / (1 + eᵅ)
    exp_alpha = alpha.exp()
    spread = 2 * (exp_alpha - 1) / (1 + exp_alpha)

    # 将负值设为零
    return spread.clip(lower_bound=0)


def roll_spread(close: pl.Series | pl.Expr, window: int = 20) -> pl.Series | pl.Expr:
    # 中文说明
    # Roll（1984）基于自协方差的价差估计量。
    #
    # 如果成交价在买卖报价间跳动是收益率序列相关性的主要来源，
    # 则有：Spread = 2√(-Cov(Δpₜ, Δpₜ₋₁))
    #
    # 仅当自协方差为负时才有定义（有效市场条件）。
    #
    # 参数：
    #     close: 收盘价
    #     window: 用于估计协方差的滚动窗口
    #
    # 返回值：
    #     以小数表示的估计价差。当 cov > 0 时返回 0。
    """Roll (1984) serial covariance spread estimator.

    If the bid-ask bounce is the dominant source of serial correlation in
    returns, then: Spread = 2√(-Cov(Δpₜ, Δpₜ₋₁))

    Only defined when autocovariance is negative (efficient market condition).

    Args:
        close: Closing prices
        window: Rolling window for covariance estimation

    Returns:
        Estimated spread as fraction. Returns 0 where cov > 0.
    """
    ret = close.pct_change()
    ret_lag = ret.shift(1)

    # 滚动协方差：Cov(rₜ, rₜ₋₁)
    # 使用公式：Cov(X,Y) = E[XY] - E[X]E[Y]
    cov = (ret * ret_lag).rolling_mean(window) - ret.rolling_mean(window) * ret_lag.rolling_mean(
        window
    )

    # Spread = 2 * sqrt(-cov) where cov < 0, else 0
    neg_cov = (-cov).clip(lower_bound=0)
    return 2 * neg_cov.sqrt()


# =============================================================================
# 成交量与市场冲击
# =============================================================================


def compute_adv(volume: pl.Series | pl.Expr, window: int = 20) -> pl.Series | pl.Expr:
    # 中文说明
    # 滚动日均成交量（股数/合约数）。
    """Rolling average daily volume (shares/contracts)."""
    return volume.rolling_mean(window)


def compute_adv_usd(
    volume: pl.Series | pl.Expr,
    close: pl.Series | pl.Expr,
    window: int = 20,
) -> pl.Series | pl.Expr:
    # 中文说明
    # 滚动日均成交额（美元）。
    """Rolling average daily dollar volume."""
    return (volume * close).rolling_mean(window)


def calibrate_sqrt_impact(
    returns: np.ndarray,
    volume: np.ndarray,
    sigma: np.ndarray,
    adv: np.ndarray,
    *,
    min_adv: float = 1e3,
) -> dict:
    # 中文说明
    # 校准平方根冲击模型 |r| = σ · η · √(V/ADV) 中的 η。
    #
    # 以 |r|/σ 为因变量、√(V/ADV) 为自变量，通过普通最小二乘回归估计 η。
    #
    # 参数：
    #     returns: 日收益率
    #     volume: 日成交量
    #     sigma: 滚动波动率（与收益率频率相同）
    #     adv: 日均成交量
    #     min_adv: 日均成交量的筛选下限，用于避免除以接近零的数
    #
    # 返回值：
    #     字典，键为 eta、r_squared、std_err、n_obs
    """Calibrate η in the square-root impact model: |r| = σ · η · √(V/ADV).

    Uses OLS regression of |r|/σ on √(V/ADV) to estimate η.

    Args:
        returns: Daily returns
        volume: Daily volume
        sigma: Rolling volatility (same frequency as returns)
        adv: Average daily volume
        min_adv: Minimum ADV filter to avoid division by near-zero

    Returns:
        dict with keys: eta, r_squared, std_err, n_obs
    """
    from sklearn.linear_model import LinearRegression

    # 筛选有效观测值
    mask = (
        np.isfinite(returns)
        & np.isfinite(volume)
        & np.isfinite(sigma)
        & np.isfinite(adv)
        & (sigma > 0)
        & (adv > min_adv)
    )
    r = np.abs(returns[mask])
    s = sigma[mask]
    v = volume[mask]
    a = adv[mask]

    if len(r) < 30:
        return {"eta": np.nan, "r_squared": np.nan, "std_err": np.nan, "n_obs": len(r)}

    # y = |r| / σ,  x = √(V / ADV)
    y = r / s
    x = np.sqrt(v / a).reshape(-1, 1)

    reg = LinearRegression(fit_intercept=False)
    reg.fit(x, y)

    y_pred = reg.predict(x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    n = len(y)
    std_err = np.sqrt(ss_res / (n - 1)) / np.sqrt(np.sum(x**2)) if n > 1 else np.nan

    return {
        "eta": float(reg.coef_[0]),
        "r_squared": float(r_squared),
        "std_err": float(std_err),
        "n_obs": n,
    }


def estimate_kyle_lambda(
    price_changes: np.ndarray,
    signed_volume: np.ndarray,
) -> dict:
    # 中文说明
    # 估计 Kyle 的 λ 系数：ΔP = λ · Q + ε。
    #
    # 使用 HuberRegressor 降低异常值对估计的影响。
    #
    # 参数：
    #     price_changes: 价格变动（ΔP）
    #     signed_volume: 带符号的订单流（Q，正值表示买方主动发起交易）
    #
    # 返回值：
    #     字典，键为 lambda_、r_squared、std_err、n_obs
    """Estimate Kyle's lambda: ΔP = λ · Q + ε.

    Uses HuberRegressor for robustness to outliers.

    Args:
        price_changes: Price changes (ΔP)
        signed_volume: Signed order flow (Q, positive = buy-initiated)

    Returns:
        dict with keys: lambda_, r_squared, std_err, n_obs
    """
    from sklearn.linear_model import HuberRegressor

    mask = np.isfinite(price_changes) & np.isfinite(signed_volume) & (signed_volume != 0)
    dp = price_changes[mask]
    sv = signed_volume[mask].reshape(-1, 1)

    if len(dp) < 30:
        return {"lambda_": np.nan, "r_squared": np.nan, "std_err": np.nan, "n_obs": len(dp)}

    reg = HuberRegressor(fit_intercept=True)
    reg.fit(sv, dp)

    y_pred = reg.predict(sv)
    ss_res = np.sum((dp - y_pred) ** 2)
    ss_tot = np.sum((dp - dp.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    n = len(dp)
    std_err = (
        np.sqrt(ss_res / (n - 2)) / np.sqrt(np.sum((sv - sv.mean()) ** 2)) if n > 2 else np.nan
    )

    return {
        "lambda_": float(reg.coef_[0]),
        "r_squared": float(r_squared),
        "std_err": float(std_err),
        "n_obs": n,
    }


# =============================================================================
# 策略容量与盈亏平衡
# =============================================================================


def estimate_capacity(
    adv_usd: float,
    impact_coeff: float,
    gross_alpha_bps: float,
    turnover: float = 1.0,
    max_participation: float = 0.01,
) -> dict:
    # 中文说明
    # 估算策略容量（最大资产管理规模）。
    #
    # 市场冲击会侵蚀毛 alpha，从而限制策略容量。
    # 当资产管理规模达到上限时，净 alpha ≈ 0。
    #
    # 使用公式：Impact_bps ≈ impact_coeff * 10_000 * √(trade_$ / ADV_$)
    # 其中 trade_$ = AUM * turnover * max_participation
    #
    # 参数：
    #     adv_usd: 投资标的池的日均成交额（美元）
    #     impact_coeff: 平方根冲击模型校准得到的 η
    #     gross_alpha_bps: 每次调仓的预期毛 alpha（基点）
    #     turnover: 每次调仓的单边换手率（以小数表示）
    #     max_participation: 最大成交量参与率
    #
    # 返回值：
    #     包含 max_aum_usd、breakeven_participation、impact_at_max_bps 的字典
    """Estimate strategy capacity (maximum AUM).

    A strategy's capacity is limited by market impact eating into gross alpha.
    At max AUM, net alpha ≈ 0.

    Uses: Impact_bps ≈ impact_coeff * 10_000 * √(trade_$ / ADV_$)
    where trade_$ = AUM * turnover * max_participation

    Args:
        adv_usd: Average daily dollar volume of the universe
        impact_coeff: Calibrated η from sqrt impact model
        gross_alpha_bps: Expected gross alpha in bps per rebalance
        turnover: One-way turnover per rebalance (fraction)
        max_participation: Maximum volume participation rate

    Returns:
        dict with max_aum_usd, breakeven_participation, impact_at_max_bps
    """
    if impact_coeff <= 0 or gross_alpha_bps <= 0 or adv_usd <= 0:
        return {"max_aum_usd": 0.0, "breakeven_participation": 0.0, "impact_at_max_bps": 0.0}

    # Solve: gross_alpha_bps = impact_coeff * 10_000 * sqrt(participation)
    # => 成交量参与率 = (gross_alpha_bps / (impact_coeff * 10_000))²
    breakeven_participation = (gross_alpha_bps / (impact_coeff * 10_000)) ** 2
    breakeven_participation = min(breakeven_participation, max_participation)

    # AUM = participation * ADV / turnover
    max_aum = breakeven_participation * adv_usd / max(turnover, 1e-6)

    impact_at_max = impact_coeff * 10_000 * np.sqrt(breakeven_participation)

    return {
        "max_aum_usd": float(max_aum),
        "breakeven_participation": float(breakeven_participation),
        "impact_at_max_bps": float(impact_at_max),
    }


def breakeven_alpha(turnover: float, cost_bps: float) -> float:
    # 中文说明
    # 扣除成本后达到盈亏平衡所需的毛 alpha（以小数表示）。
    #
    # 参数：
    #     turnover: 年度单边换手率（例如，每月调仓时取 12）
    #     cost_bps: 往返交易成本（基点）
    #
    # 返回值：
    #     以小数表示的所需年度毛 alpha（例如，0.01 = 1%）
    """Required gross alpha (as decimal) to break even after costs.

    Args:
        turnover: Annual one-way turnover (e.g., 12 for monthly rebalance)
        cost_bps: Round-trip cost in basis points

    Returns:
        Required annual gross alpha as decimal (e.g., 0.01 = 1%)
    """
    return turnover * cost_bps / 10_000


# =============================================================================
# 费率表
# =============================================================================

FEE_SCHEDULES = {
    "us_equities": {
        "name": "US Equities (IB Pro)",
        "commission_per_share": 0.005,
        "min_commission": 1.00,
        "sec_fee_per_million": 27.80,
        "finra_taf_per_share": 0.000166,
        "exchange_rebate_per_share": -0.002,  # 挂单返佣
        "exchange_fee_per_share": 0.003,  # 吃单手续费
        "notes": "IB Pro tiered pricing. SEC/FINRA fees on sells only.",
    },
    "etfs": {
        "name": "ETFs (IB Pro)",
        "commission_per_share": 0.005,
        "min_commission": 1.00,
        "sec_fee_per_million": 27.80,
        "notes": "Same as equities. Commission-free at some brokers.",
    },
    "crypto_perps": {
        "name": "Crypto Perpetuals (Binance)",
        "taker_bps": 4.0,
        "maker_bps": 2.0,
        "funding_rate_note": "8h funding rate (not a trading cost)",
        "notes": "Binance USDT-M futures. VIP tiers reduce fees.",
    },
    "cme_futures": {
        "name": "CME Futures",
        "commission_per_contract": 2.00,
        "exchange_fee_per_contract": 1.50,
        "nfa_fee_per_contract": 0.02,
        "clearing_fee_per_contract": 0.10,
        "notes": "CME Group all-in costs. Varies by product.",
    },
    "fx_spot": {
        "name": "FX Spot (OANDA-style)",
        "spread_bps_major": 1.5,
        "spread_bps_cross": 4.0,
        "commission_bps": 0.0,
        "swap_points_note": "Overnight roll cost varies by pair and direction",
        "notes": "Spread-only pricing. No separate commission.",
    },
    "sp500_options": {
        "name": "US Equity Options (IB Pro)",
        "commission_per_contract": 0.65,
        "min_commission": 1.00,
        "exchange_fee_per_contract": 0.30,
        "occ_fee_per_contract": 0.055,
        "notes": "Options Clearing Corporation + exchange fees.",
    },
}


def get_fee_schedule(asset_class: str) -> dict:
    # 中文说明
    # 获取指定资产类别的预定义费率表。
    #
    # 参数：
    #     asset_class: 取以下值之一：'us_equities', 'etfs', 'crypto_perps',
    #         'cme_futures', 'fx_spot', 'sp500_options'
    #
    # 返回值：
    #     包含各项费用及备注的字典
    """Get codified fee schedule for an asset class.

    Args:
        asset_class: One of 'us_equities', 'etfs', 'crypto_perps',
            'cme_futures', 'fx_spot', 'sp500_options'

    Returns:
        Dict with fee components and notes
    """
    if asset_class not in FEE_SCHEDULES:
        available = ", ".join(sorted(FEE_SCHEDULES.keys()))
        raise ValueError(f"Unknown asset class '{asset_class}'. Available: {available}")
    return FEE_SCHEDULES[asset_class]


def standardized_cost_per_100k(asset_class: str, price: float = 50.0) -> dict:
    # 中文说明
    # 按资产类别估算一笔 $100K 交易的总成本。
    #
    # 适用于跨资产比较。返回以基点表示的成本明细。
    #
    # 参数：
    #     asset_class: 费率表的键
    #     price: 代表性单价（用于计算按股收取的费用）
    #
    # 返回值：
    #     包含 commission_bps、exchange_bps、total_bps 的字典
    """Estimate total cost for a $100K trade by asset class.

    Useful for cross-asset comparison. Returns cost breakdown in bps.

    Args:
        asset_class: Fee schedule key
        price: Representative price per unit (for per-share fees)

    Returns:
        dict with commission_bps, exchange_bps, total_bps
    """
    trade_usd = 100_000
    fees = get_fee_schedule(asset_class)

    if asset_class in ("us_equities", "etfs"):
        shares = trade_usd / price
        commission = max(shares * fees["commission_per_share"], fees["min_commission"])
        exchange = shares * fees.get("exchange_fee_per_share", 0.003)
        sec = (trade_usd / 1e6) * fees.get("sec_fee_per_million", 27.80)
        total = commission + exchange + sec
    elif asset_class == "crypto_perps":
        total = trade_usd * fees["taker_bps"] / 10_000
        commission = total
        exchange = 0
    elif asset_class == "cme_futures":
        # 代表性 CME 合约：各产品合约名义价值的中位数为 ~$75K
        # （例如，E-mini ES 为 ~$260K，玉米为 ~$23K，原油为 ~$70K，黄金为 ~$230K）
        contracts = trade_usd / 75_000
        per_contract = (
            fees["commission_per_contract"]
            + fees["exchange_fee_per_contract"]
            + fees["nfa_fee_per_contract"]
            + fees["clearing_fee_per_contract"]
        )
        total = contracts * per_contract
        commission = contracts * fees["commission_per_contract"]
        exchange = total - commission
    elif asset_class == "fx_spot":
        total = trade_usd * fees["spread_bps_major"] / 10_000
        commission = 0
        exchange = total
    elif asset_class == "sp500_options":
        # 假设平值期权的每股权利金为 $5，每份合约对应 100 股
        contracts = trade_usd / 500  # $5 * 100
        per_contract = (
            fees["commission_per_contract"]
            + fees["exchange_fee_per_contract"]
            + fees["occ_fee_per_contract"]
        )
        total = contracts * per_contract
        commission = contracts * fees["commission_per_contract"]
        exchange = total - commission
    else:
        return {"commission_bps": 0, "exchange_bps": 0, "total_bps": 0}

    total_bps = total / trade_usd * 10_000
    commission_bps = commission / trade_usd * 10_000
    exchange_bps = (total - commission) / trade_usd * 10_000

    return {
        "commission_bps": round(float(commission_bps), 2),
        "exchange_bps": round(float(exchange_bps), 2),
        "total_bps": round(float(total_bps), 2),
    }
