# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="position-sizing-and-maemfe-analysis"></a>
#
# # 仓位管理与 MAE/MFE 分析
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 将路径风险理论用于具体交易：先实现固定风险比例法和波动率倒数加权法，再分别利用校准期和未来期的价格偏移样本，评估止损位和止盈目标的诊断结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 实现固定风险比例法，设置集中度上限，并核对实际止损风险与风险预算
# - 用滞后波动率的倒数配置资产，并区分这种方法与考虑协方差的风险平价法
# - 分析 MAE/MFE 分布，区分对盈亏交易的区分能力与实际经济价值
# - 在同一组入场点上比较一次性平仓和分批平仓策略
# - 将给定持有期的价格偏移百分位数转换为交易前的止盈/止损位
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第 19 章 §19.4（回撤与路径风险）和 §19.7（自适应风险控制）；
# 图 19.4（止损平仓分布）和图 19.8（MAE/MFE 校准）。
#
# <a id="prerequisites"></a>
#
# ## 前置要求
# 请先完成 [`02_exit_strategies`](02_exit_strategies.ipynb)，了解本笔记本要校准的各类止损规则。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境准备

# %%
# 中文说明
# 实现仓位计算，并评估基于交易期间价格偏移的诊断结果。
"""Implement position sizing and evaluate trade-excursion diagnostics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs
from utils.paths import get_output_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；在持续集成中由 Papermill 注入参数以覆盖默认值
CALIBRATION_END = "2021-12-31"
HOLDING_PERIOD = 20
MAX_HOLDING_DAYS = 30

# %%
OUTPUT_DIR = get_output_dir(19, "position_sizing_mae_mfe")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-data-preparation"></a>
#
# ## 1. 数据准备

# %%
# 从标准 ETF 标的池加载数据
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT"]
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"

etf_filtered = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE).sort(
    ["symbol", "timestamp"]
)

# %%
duplicate_keys = etf_filtered.group_by(["symbol", "timestamp"]).len().filter(pl.col("len") > 1)
ohlc_tolerance = 1e-10
ohlc_violations = etf_filtered.filter(
    (pl.col("low") > pl.min_horizontal("open", "close") + ohlc_tolerance)
    | (pl.col("high") < pl.max_horizontal("open", "close") - ohlc_tolerance)
    | (pl.col("high") < pl.col("low") - ohlc_tolerance)
)
assert duplicate_keys.is_empty(), "ETF data contains duplicate symbol/timestamp keys"
assert ohlc_violations.is_empty(), "ETF data violates OHLC ordering"

prices_wide = (
    etf_filtered.select(["timestamp", "symbol", "close", "high", "low"])
    .to_pandas()
    .pivot(index="timestamp", columns="symbol", values=["close", "high", "low"])
    .dropna()
    .sort_index()
)
prices_wide.index = pd.to_datetime(prices_wide.index)
close_prices = prices_wide["close"].reindex(columns=SYMBOLS)
high_prices = prices_wide["high"].reindex(columns=SYMBOLS)
low_prices = prices_wide["low"].reindex(columns=SYMBOLS)

assert close_prices.index.equals(high_prices.index) and close_prices.index.equals(low_prices.index)
assert close_prices.columns.equals(high_prices.columns) and close_prices.columns.equals(
    low_prices.columns
)
assert not prices_wide.isna().any().any(), "Aligned OHLC panel contains missing values"

# 显示文字：已从标准数据中加载 `{len(close_prices):,}` 根对齐的日 K 线
print(f"Loaded {len(close_prices):,} aligned daily bars from canonical data")

# %% [markdown]
# **解读**：本笔记本选用交易历史长、流动性好的 ETF，因此 MAE/MFE 示例反映的是分散投资的风险资产表现，而非单一标的的特有波动。

# %% [markdown]
# <a id="volatility-lagged"></a>
#
# ### 滞后波动率
#
# 下文的每个权重都对应一个交易日，计算窗口截至前一个交易日。
# 如果不做滞后处理，第 t 日的权重就会用到第 t 日自身的波动率。这个波动率要到当天收盘后才知道，而届时按该权重配置的头寸已经持有了一天。

# %%
returns = close_prices.pct_change()
volatility = returns.rolling(20, min_periods=20).std().shift(1) * np.sqrt(252)
latest_volatility = volatility.dropna().iloc[-1]
volatility_as_of = volatility.dropna().index[-1]

# 显示文字：在 `{volatility_as_of.date()}` 之前可获得的年化波动率：
print(f"\nAnnualized volatility available before {volatility_as_of.date()}:")
print(latest_volatility.round(3))

# %% [markdown]
# **解读**：滞后估计明确了事件的先后顺序：图示配置可以在对应交易日开盘前确定。如果对波动率不同的资产一律采用固定股数，就会错误反映各资产的风险。

# %% [markdown]
# <a id="2-fixed-fractional-position-sizing"></a>
#
# ## 2. 固定风险比例仓位法
#
# 每笔交易承担的风险按投资组合价值的固定比例设定。股数等于风险预算除以每股风险（即入场价与止损价之差的绝对值）：
#
# $$\text{shares} = \frac{V \cdot r}{\lvert P_{\text{entry}} - P_{\text{stop}} \rvert},
#   \qquad \text{risk budget } = V \cdot r,$$
#
# 其中，$V$ 为投资组合价值，$r$ 为每笔交易的风险比例。


# %% [markdown]
# 配置对象单独列出固定风险比例法中的两项风险预算决策：每笔交易愿意拿多少资金承担风险，以及允许单一头寸占多大比例。


# %%
@dataclass
class FixedFractionalConfig:
    # 中文说明
    # 固定风险比例仓位法的配置。
    """Fixed fractional position sizing configuration."""

    risk_per_trade: float = 0.01  # 每笔交易的风险为组合价值的 1%
    max_position_pct: float = 0.25  # 任一头寸最多占组合价值的 25%


# %% [markdown]
# 仓位计算函数根据止损距离换算股数，并执行集中度上限，以免在止损距离较宽时建立过大的头寸。


# %%
def calculate_fixed_fractional_size(
    portfolio_value: float,
    entry_price: float,
    stop_price: float,
    config: FixedFractionalConfig,
) -> dict:
    # 中文说明
    # 使用固定风险比例法计算仓位。
    #
    # Shares = (portfolio_value * risk_per_trade) / |entry - stop|，头寸价值上限为投资组合价值的 max_position_pct。
    """Calculate position size using the fixed-fractional method.

    Shares = (portfolio_value * risk_per_trade) / |entry - stop|, capped at
    max_position_pct of the portfolio.
    """
    if portfolio_value <= 0 or entry_price <= 0:
        raise ValueError("portfolio_value and entry_price must be positive")

    risk_budget = portfolio_value * config.risk_per_trade
    risk_per_share = abs(entry_price - stop_price)

    if risk_per_share <= 0:
        raise ValueError("entry_price and stop_price must differ")

    risk_limited_shares = risk_budget / risk_per_share
    concentration_limited_shares = portfolio_value * config.max_position_pct / entry_price
    shares = int(min(risk_limited_shares, concentration_limited_shares))
    position_value = shares * entry_price
    position_pct = position_value / portfolio_value
    stop_risk = shares * risk_per_share

    return {
        "shares": shares,
        "position_value": position_value,
        "position_pct": position_pct,
        "risk_budget": risk_budget,
        "stop_risk": stop_risk,
        "risk_per_share": risk_per_share,
        "binding_limit": (
            "concentration" if concentration_limited_shares < risk_limited_shares else "risk budget"
        ),
    }


# %%
# 示例：用固定风险比例法计算仓位
portfolio = 100_000
entry = 450.0  # SPY 入场价
stop_levels = [445.0, 440.0, 435.0, 430.0]  # 不同的止损距离

fixed_fractional_rows = []
for stop in stop_levels:
    config = FixedFractionalConfig(risk_per_trade=0.01)
    result = calculate_fixed_fractional_size(portfolio, entry, stop, config)
    fixed_fractional_rows.append(
        {
            "stop_price": stop,
            "stop_distance_pct": (entry - stop) / entry * 100,
            **result,
        }
    )

fixed_fractional_df = pl.DataFrame(fixed_fractional_rows)
fixed_fractional_df

# %% [markdown]
# **解读**：表中分别列出目标风险预算和按实际股数计算的止损风险。当集中度上限起约束作用时，向下取整后的股数使头寸价值和止损风险都不超过各自的上限。随着止损距离扩大，最终起约束作用的将是风险预算。

# %% [markdown]
# <a id="3-inverse-volatility-allocation"></a>
#
# ## 3. 波动率倒数加权配置
#
# 将各资产波动率的倒数归一化后，单项资产的滞后波动率越高，分配到的权重就越小：
#
# $$\widetilde w_i = \frac{1}{\widehat\sigma_{i,t-1}}, \qquad
# w_i = \frac{\widetilde w_i}{\sum_j \widetilde w_j}.$$
#
# 这种启发式方法不使用协方差矩阵，因此既不是组合波动率目标法，也不是等风险贡献法。


# %% [markdown]
# 该辅助函数检查估计值是否有效，再将各资产波动率的倒数归一化，得到资金全部投入的纯多头配置。


# %%
def calculate_inverse_volatility_weights(asset_volatility: pd.Series) -> pd.Series:
    # 中文说明
    # 将各资产自身波动率的倒数归一化。
    """Normalize inverse standalone volatility across assets."""
    if asset_volatility.empty or not np.isfinite(asset_volatility).all():
        raise ValueError("asset volatility must be finite and non-empty")
    if (asset_volatility <= 0).any():
        raise ValueError("asset volatility must be positive")
    inverse_volatility = 1.0 / asset_volatility
    return inverse_volatility / inverse_volatility.sum()


# %%
inverse_volatility_weights = calculate_inverse_volatility_weights(latest_volatility)
inverse_volatility_df = pl.DataFrame(
    {
        "symbol": inverse_volatility_weights.index,
        "lagged_volatility_pct": latest_volatility.to_numpy() * 100,
        "allocation_pct": inverse_volatility_weights.to_numpy() * 100,
    }
).sort("allocation_pct", descending=True)
assert np.isclose(inverse_volatility_weights.sum(), 1.0)
inverse_volatility_df

# %% [markdown]
# **解读**：归一化使各项权重之和为一。波动率最低的 ETF 获得最大权重。由于没有考虑资产之间的相关性，这仍是基于各资产自身波动率的启发式方法，并非风险平价方案。

# %%
top_inverse_vol_symbol = inverse_volatility_df["symbol"][0]
fig = go.Figure(
    go.Bar(
        x=inverse_volatility_df["allocation_pct"],
        y=inverse_volatility_df["symbol"],
        orientation="h",
        marker_color=COLORS["blue"],
    )
)

# 显示文字：按滞后波动率配置时，`{top_inverse_vol_symbol}` 的权重最大
# 显示文字：投资组合配置比例 (%)
fig.update_layout(
    title=f"Lagged volatility gives {top_inverse_vol_symbol} the largest allocation",
    xaxis_title="Portfolio allocation (%)",
    yaxis_title="ETF",
    height=400,
    yaxis={"categoryorder": "total ascending"},
)
# 显示文字：条形表示每只 ETF 按波动率倒数分配得到的权重。波动率最低的基金对应最长的条形，波动率最高的基金对应最短的条形。
show_plotly_with_alt(
    fig,
    "Bars of inverse-volatility weight per ETF, tallest for the least volatile fund and shortest for the most volatile.",
)

# %% [markdown]
# **解读**：图中直观地呈现了权重排序和预算约束。这是一种计算过程透明的启发式方法。当资产间的相关性较高时，考虑协方差的配置方法可能给出明显不同的权重。

# %% [markdown]
# <a id="4-kelly-criterion-cross-reference"></a>
#
# ## 4. 凯利准则（参见相关章节）
#
# 第 17 章（`04_kelly_criterion`）在投资组合构建中介绍了凯利仓位法。这里重点讨论风险管理中的波动率方法和 MAE/MFE 方法。
#
# **要点**：凯利准则以几何增长率为优化目标，但需要准确估计胜率和盈亏比。实务中，采用分数凯利法（½ 或 ¼）来应对估计误差。具体实现见第 17 章。

# %% [markdown]
# <a id="5-partial-exits--scale-out"></a>
#
# ## 5. 部分平仓 / 分批退出
#
# 分批平仓，兼顾获利了结与跟随趋势。
#
# **策略示例**：
# - 达到第一个目标时平掉原头寸的 1/3（锁定利润）
# - 达到第二个目标时平掉原头寸的 1/3（获取更多上涨收益）
# - 触及止盈目标后，将剩余头寸的止损位移至盈亏平衡点


# %% [markdown]
# 在模拟剩余头寸如何随时间变化之前，需要先为分批平仓设定各档止盈目标。


# %%
@dataclass
class ScaleOutConfig:
    # 中文说明
    # 分批退出（部分平仓）的配置。
    """Scale out (partial exit) configuration."""

    tranches: list[tuple[float, float]]  # (profit_target, exit_fraction)
    # 示例：[(0.02, 0.33), (0.04, 0.33), (0.08, 0.34)]


# %% [markdown]
# 该辅助函数以统一的结构记录每一批平仓，使分批平仓模拟器保持简洁。


# %%
def _append_exit(
    exits: list[dict],
    day: int,
    price: float,
    fraction: float,
    exit_type: str,
    pnl: float,
    target: float | None = None,
) -> None:
    record = {
        "day": day,
        "price": price,
        "fraction": fraction,
        "type": exit_type,
        "pnl": pnl,
    }
    if target is not None:
        record["target"] = target
    exits.append(record)


# %% [markdown]
# 价格向有利方向移动后，该辅助函数按各档目标执行平仓。


# %%
def apply_scale_out_targets(
    config: ScaleOutConfig,
    current_return: float,
    current_price: float,
    day: int,
    remaining_position: float,
    total_return: float,
    exits: list[dict],
    executed_targets: set[int],
) -> tuple[float, float]:
    # 每一档只在首次触及目标时触发。如果没有这项检查，只要后续 K 线上的收益率仍高于该档目标，每根 K 线都会再次触发平仓，直至头寸全部平掉。
    for tranche_idx, (target_return, exit_fraction) in enumerate(config.tranches):
        if (
            tranche_idx in executed_targets
            or current_return < target_return
            or remaining_position <= 0
        ):
            continue
        actual_exit = min(exit_fraction, remaining_position)
        pnl = current_return * actual_exit
        total_return += pnl
        _append_exit(
            exits, day, current_price, actual_exit, "take_profit", pnl, target=target_return
        )
        remaining_position -= actual_exit
        executed_targets.add(tranche_idx)
    return remaining_position, total_return


# %% [markdown]
# 止损平仓和持有期届满平仓都按同一方式计算加权收益率，因此用一个小型辅助函数统一处理这项平仓计算。


# %%
def close_remaining_position(
    exits: list[dict],
    day: int,
    current_price: float,
    entry_price: float,
    remaining_position: float,
    exit_type: str,
) -> float:
    pnl = (current_price / entry_price - 1) * remaining_position
    _append_exit(exits, day, current_price, remaining_position, exit_type, pnl)
    return pnl


# %% [markdown]
# 处理每根 K 线时，先检查止损，再检查止盈目标，并返回头寸是否已平仓。


# %%
def process_scale_out_bar(
    config: ScaleOutConfig,
    current_price: float,
    entry_price: float,
    day: int,
    stop_price: float,
    remaining_position: float,
    total_return: float,
    exits: list[dict],
    executed_targets: set[int],
) -> tuple[float, float, float, bool]:
    if current_price <= stop_price:
        total_return += close_remaining_position(
            exits, day, current_price, entry_price, remaining_position, "stop_loss"
        )
        return 0.0, total_return, stop_price, True

    previous_position = remaining_position
    remaining_position, total_return = apply_scale_out_targets(
        config,
        current_price / entry_price - 1,
        current_price,
        day,
        remaining_position,
        total_return,
        exits,
        executed_targets,
    )
    if remaining_position < previous_position:
        stop_price = max(stop_price, entry_price)
    return remaining_position, total_return, stop_price, False


# %% [markdown]
# 模拟器先按收盘价检查止损，再检查止盈目标。触及止盈目标后，止损位仅上调一次，移至盈亏平衡点，并不随价格继续上移。


# %%
def simulate_scale_out(
    prices: np.ndarray,
    entry_idx: int,
    entry_price: float,
    config: ScaleOutConfig,
    stop_loss_pct: float = 0.02,
    max_holding_days: int = MAX_HOLDING_DAYS,
) -> dict:
    remaining_position, total_return = 1.0, 0.0
    exits, executed_targets = [], set()
    stop_price = entry_price * (1 - stop_loss_pct)
    final_idx = min(entry_idx + max_holding_days, len(prices) - 1)
    for i in range(entry_idx + 1, final_idx + 1):
        current_price = prices[i]
        remaining_position, total_return, stop_price, closed = process_scale_out_bar(
            config,
            current_price,
            entry_price,
            i - entry_idx,
            stop_price,
            remaining_position,
            total_return,
            exits,
            executed_targets,
        )
        if closed:
            break
    if remaining_position > 0:
        final_price = prices[final_idx]
        total_return += close_remaining_position(
            exits,
            final_idx - entry_idx,
            final_price,
            entry_price,
            remaining_position,
            "timeout",
        )
    return {"total_return": total_return, "exits": exits, "n_exits": len(exits)}


# %% [markdown]
# 分界点将校准期与后续评估期隔开。候选入场点之间的间隔超过最长持有期，分界点之后另设 30 根 K 线的隔离期。

# %%
spy_prices = close_prices["SPY"].to_numpy()
calibration_end_idx = (
    close_prices.index.searchsorted(pd.Timestamp(CALIBRATION_END), side="right") - 1
)
future_start_idx = calibration_end_idx + MAX_HOLDING_DAYS + 1
entry_spacing = MAX_HOLDING_DAYS + 1

calibration_entry_indices = np.arange(
    50,
    calibration_end_idx - MAX_HOLDING_DAYS + 1,
    entry_spacing,
)
future_entry_indices = np.arange(
    future_start_idx,
    len(spy_prices) - MAX_HOLDING_DAYS,
    entry_spacing,
)
assert calibration_entry_indices[-1] + MAX_HOLDING_DAYS <= calibration_end_idx
assert future_entry_indices[0] > calibration_end_idx + MAX_HOLDING_DAYS
# 显示文字：校准期入场次数：`{len(calibration_entry_indices)}`，截至 `{CALIBRATION_END}`；未来期入场次数：`{len(future_entry_indices)}`，起点在 `{MAX_HOLDING_DAYS}` 根 K 线的隔离期之后
print(
    f"Calibration entries: {len(calibration_entry_indices)} through {CALIBRATION_END}; "
    f"future entries: {len(future_entry_indices)} after a {MAX_HOLDING_DAYS}-bar embargo"
)

# %% [markdown]
# 该辅助函数对给定的一组入场点应用固定的平仓策略，调用时明确指定使用校准期样本还是未来期样本。


# %%
def simulate_entry_set(
    prices: np.ndarray,
    entries: np.ndarray,
    config: ScaleOutConfig,
) -> list[float]:
    return [
        simulate_scale_out(
            prices,
            entry_idx,
            prices[entry_idx],
            config,
            stop_loss_pct=0.02,
        )["total_return"]
        for entry_idx in entries
    ]


# %%
full_exit_config = ScaleOutConfig(tranches=[(0.03, 1.0)])
scale_out_config = ScaleOutConfig(tranches=[(0.02, 0.33), (0.04, 0.33), (0.08, 0.34)])
full_exit_returns = simulate_entry_set(spy_prices, future_entry_indices, full_exit_config)
scale_out_returns = simulate_entry_set(spy_prices, future_entry_indices, scale_out_config)

# %%
exit_comparison = pl.DataFrame(
    {
        "policy": ["Full exit", "Scale out"],
        "mean_return_pct": [np.mean(full_exit_returns) * 100, np.mean(scale_out_returns) * 100],
        "std_return_pct": [np.std(full_exit_returns) * 100, np.std(scale_out_returns) * 100],
        "win_rate_pct": [
            np.mean(np.array(full_exit_returns) > 0) * 100,
            np.mean(np.array(scale_out_returns) > 0) * 100,
        ],
        "future_trades": [len(full_exit_returns), len(scale_out_returns)],
    }
)
exit_comparison

# %% [markdown]
# **解读**：未来期样本表展示了两种策略的取舍，并未预设部分平仓会让收益更平稳。两种策略使用相同的入场点，且各笔交易的持有期互不重叠，由此可以单独比较平仓策略的差异，但样本量小仍是一项局限。

# %%
# 绘制收益率分布图
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=np.array(full_exit_returns) * 100,
        name="Full exit",
        opacity=0.7,
        nbinsx=20,
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Histogram(
        x=np.array(scale_out_returns) * 100,
        name="Scale out",
        opacity=0.7,
        nbinsx=20,
        marker_color=COLORS["amber"],
    )
)

full_exit_mean = np.mean(full_exit_returns) * 100
scale_out_mean = np.mean(scale_out_returns) * 100
leading_policy = "Full exits" if full_exit_mean >= scale_out_mean else "Scale-outs"
mean_return_gap = abs(full_exit_mean - scale_out_mean)
# 显示文字：分批平仓使收益率分布的两端收窄
# 显示文字：单笔交易收益率 (%)
# 显示文字：未来期交易笔数
fig.update_layout(
    title="Scaling out narrows the return distribution at both ends",
    xaxis_title="Trade Return (%)",
    yaxis_title="Future trades",
    barmode="overlay",
    height=400,
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：同一坐标系中展示一次性平仓和分批平仓的收益率分布。分批平仓的分布在两端都更窄。
show_plotly_with_alt(
    fig,
    "Two return distributions on shared axes, full exits against scale-outs. The scale-out distribution is narrower at both ends.",
)

# %% [markdown]
# **解读**：借助零线和相同的分箱，可以看出策略究竟改变了亏损交易的占比，还是主要牺牲了上涨收益。图标题根据计算结果显示实际观察到的均值差异，避免把可能随运行结果变化的数值写死。

# %% [markdown]
# <a id="6-maemfe-analysis"></a>
#
# ## 6. MAE/MFE 分析
#
# **MAE（最大不利偏移）**：交易期间相对入场价的最大回撤
# **MFE（最大有利偏移）**：交易期间相对入场价的最大收益
#
# MAE/MFE 分析描述实际发生的价格路径，并为校准提供依据。如果没有设定盈亏目标函数，就无法据此确定经济上最优的止损位。


# %%
def calculate_mae_mfe(
    lows: np.ndarray,
    highs: np.ndarray,
    entry_idx: int,
    exit_idx: int,
    entry_price: float,
) -> dict:
    # 中文说明
    # 计算单笔交易的 MAE 和 MFE。
    #
    # MAE：最大不利偏移（交易期间相对入场价的最大回撤）
    # MFE：最大有利偏移（交易期间相对入场价的最大收益）
    """
    Calculate MAE and MFE for a trade.

    MAE: Maximum adverse excursion (worst drawdown during trade)
    MFE: Maximum favorable excursion (best gain during trade)
    """
    if exit_idx <= entry_idx:
        return {"mae": 0, "mfe": 0, "mae_pct": 0, "mfe_pct": 0}

    # 收盘时才建立的头寸不会经历入场当根 K 线上更早出现的最高价或最低价。
    trade_lows = lows[entry_idx + 1 : exit_idx + 1]
    trade_highs = highs[entry_idx + 1 : exit_idx + 1]

    lowest_price = trade_lows.min()
    highest_price = trade_highs.max()

    mae = min(0.0, (lowest_price - entry_price) / entry_price)
    mfe = max(0.0, (highest_price - entry_price) / entry_price)

    return {
        "mae": mae,
        "mfe": mfe,
        "mae_pct": mae * 100,
        "mfe_pct": mfe * 100,
        "lowest_price": lowest_price,
        "highest_price": highest_price,
    }


# %% [markdown]
# 构建交易记录时，函数分别处理校准期和未来期的入场点，并记录入场和平仓时间戳，使每项统计量都可追溯到所属的样本区间。


# %%
def build_trade_excursions(
    entries: np.ndarray,
    split: str,
    prices: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    timestamps: pd.DatetimeIndex,
) -> pl.DataFrame:
    records = []
    for entry_idx in entries:
        exit_idx = entry_idx + HOLDING_PERIOD
        entry_price = prices[entry_idx]
        result = calculate_mae_mfe(lows, highs, entry_idx, exit_idx, entry_price)
        trade_return = (prices[exit_idx] / entry_price - 1) * 100
        records.append(
            {
                "split": split,
                "entry_timestamp": timestamps[entry_idx],
                "exit_timestamp": timestamps[exit_idx],
                "mae_pct": result["mae_pct"],
                "mfe_pct": result["mfe_pct"],
                "trade_return": trade_return,
                "is_winner": bool(trade_return > 0),
            }
        )
    return pl.DataFrame(records)


# %%
spy_lows = low_prices["SPY"].values
spy_highs = high_prices["SPY"].values
mae_mfe_df = pl.concat(
    [
        build_trade_excursions(
            calibration_entry_indices,
            "calibration",
            spy_prices,
            spy_lows,
            spy_highs,
            close_prices.index,
        ),
        build_trade_excursions(
            future_entry_indices,
            "future",
            spy_prices,
            spy_lows,
            spy_highs,
            close_prices.index,
        ),
    ]
)

# 保存逐笔交易的 MAE/MFE 数据，供生成出版用图 19.8 左图的脚本使用。
mae_mfe_df.write_parquet(OUTPUT_DIR / "mae_mfe_trades.parquet")

# %%
excursion_summary = (
    mae_mfe_df.with_columns(
        outcome=pl.when("is_winner").then(pl.lit("Winner")).otherwise(pl.lit("Loser"))
    )
    .group_by(["split", "outcome"])
    .agg(
        trades=pl.len(),
        avg_mae_pct=pl.col("mae_pct").mean(),
        avg_mfe_pct=pl.col("mfe_pct").mean(),
        avg_return_pct=pl.col("trade_return").mean(),
    )
    .sort(["split", "outcome"])
)
excursion_summary

# %% [markdown]
# **解读**：按样本区间分别汇总，可以看出校准期观察到的规律是否也适用于未参与校准的交易。MAE/MFE 仍是事后诊断工具：未来的盈亏标签只用于整理证据，绝不进入交易前的特征。

# %%
future_excursions = mae_mfe_df.filter(pl.col("split") == "future").with_columns(
    outcome=pl.when("is_winner").then(pl.lit("Winner")).otherwise(pl.lit("Loser"))
)
future_excursions_pd = future_excursions.to_pandas()
future_mae_by_outcome = future_excursions.group_by("outcome").agg(pl.col("mae_pct").mean())
future_mae_gap = abs(
    future_mae_by_outcome.filter(pl.col("outcome") == "Loser")["mae_pct"][0]
) - abs(future_mae_by_outcome.filter(pl.col("outcome") == "Winner")["mae_pct"][0])

# 显示文字：亏损交易在平仓前相对入场价的不利偏移更大
fig = px.scatter(
    future_excursions_pd,
    x="mae_pct",
    y="trade_return",
    color="outcome",
    color_discrete_map={"Winner": COLORS["positive"], "Loser": COLORS["negative"]},
    title="Losing trades travel further against the entry before they close",
    labels={"mae_pct": "MAE (%)", "trade_return": "Trade return (%)", "outcome": "Outcome"},
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(height=450)
# 显示文字：散点图以最大不利偏移为横轴、交易收益率为纵轴，用颜色区分盈亏。亏损交易集中在不利偏移较深的位置，两组交易在中间区域有较大重叠。
show_plotly_with_alt(
    fig,
    "A scatter of trade return against maximum adverse excursion, coloured by outcome. Losing trades cluster at deeper adverse excursions and the two groups overlap substantially in the middle.",
)

# %% [markdown]
# **解读**：未来期散点图用于检验校准期过后，不利偏移是否仍与最终盈亏相关。这并不意味着在某个特定 MAE 水平止损就能改善盈亏表现。

# %%
future_mfe_by_outcome = future_excursions.group_by("outcome").agg(pl.col("mfe_pct").mean())
future_mfe_gap = (
    future_mfe_by_outcome.filter(pl.col("outcome") == "Winner")["mfe_pct"][0]
    - (future_mfe_by_outcome.filter(pl.col("outcome") == "Loser")["mfe_pct"][0])
)
# 显示文字：盈利交易在平仓前的有利偏移更大
fig = px.scatter(
    future_excursions_pd,
    x="mfe_pct",
    y="trade_return",
    color="outcome",
    color_discrete_map={"Winner": COLORS["positive"], "Loser": COLORS["negative"]},
    title="Winning trades reach further in their favour before they close",
    labels={"mfe_pct": "MFE (%)", "trade_return": "Trade return (%)", "outcome": "Outcome"},
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(height=450)
# 显示文字：散点图以最大有利偏移为横轴、交易收益率为纵轴，用颜色区分盈亏。盈利交易的有利偏移更大，两组交易在原点附近有重叠。
show_plotly_with_alt(
    fig,
    "A scatter of trade return against maximum favorable excursion, coloured by outcome. Winning trades reach further in their favour, with overlap near the origin.",
)

# %% [markdown]
# **解读**：两组交易的有利偏移之差描述的是未来期样本。它可以为初步设定止盈位提供参考，但要得到可用于实盘的阈值，仍需预先固定盈亏目标函数，并在后续时段计入成本进行评估。

# %% [markdown]
# <a id="choosing-a-stop-distance-from-adverse-excursions"></a>
#
# ### 根据不利偏移选择止损距离
#
# 值得考虑的止损距离，是最终亏损的交易曾经触及、而最终盈利的交易大多未曾触及的距离。对于每个候选距离，下面的代码分别统计两个比例：最终亏损的交易中，有多少交易的最大不利偏移触及该距离；最终盈利的交易中，又有多少交易也曾触及该距离。两个比例之差衡量该距离区分盈亏交易的能力。
#
# 这个差值并不是利润。它只统计触及阈值的情况，没有计算止损本可以挽回多少损失，也没有计算它会让交易错过多少收益。即使某个距离的区分能力很强，计入执行成本后仍可能亏损。止损距离用校准期交易选定，此后保持固定，因此未来期一栏是一次检验，而不是再次择优的机会。


# %%
def analyze_stop_separation(
    excursions: pl.DataFrame,
    stop_distances: np.ndarray,
    split: str,
) -> pl.DataFrame:
    # 中文说明
    # 比较在不同止损距离下，亏损交易和盈利交易各自触及阈值的比例。
    """Compare loser and winner breach rates across stop distances."""
    results = []
    losers = excursions.filter(~pl.col("is_winner"))
    winners = excursions.filter(pl.col("is_winner"))
    if losers.is_empty() or winners.is_empty():
        raise ValueError(f"{split} needs both winners and losers")
    for distance in stop_distances:
        loser_rate = losers.select((pl.col("mae_pct") <= -distance).mean()).item() * 100
        winner_rate = winners.select((pl.col("mae_pct") <= -distance).mean()).item() * 100
        results.append(
            {
                "split": split,
                "stop_distance_pct": distance,
                "loser_breach_rate_pct": loser_rate,
                "winner_breach_rate_pct": winner_rate,
                "separation_score_pct": loser_rate - winner_rate,
            }
        )
    return pl.DataFrame(results)


# %%
stop_distances = np.linspace(0.5, 5.0, 20)
calibration_stop_curve = analyze_stop_separation(
    mae_mfe_df.filter(pl.col("split") == "calibration"), stop_distances, "calibration"
)
future_stop_curve = analyze_stop_separation(
    mae_mfe_df.filter(pl.col("split") == "future"), stop_distances, "future"
)
stop_analysis = pl.concat([calibration_stop_curve, future_stop_curve])
selected_stop_distance = calibration_stop_curve.sort("separation_score_pct", descending=True)[
    "stop_distance_pct"
][0]
threshold_summary = stop_analysis.filter(
    pl.col("stop_distance_pct") == selected_stop_distance
).sort("split")
stop_analysis.write_parquet(OUTPUT_DIR / "stop_calibration_tradeoff.parquet")
threshold_summary

# %% [markdown]
# **解读**：第一行给出在校准期交易中区分盈亏能力最强的距离。第二行将这一距离原样应用于后续时段的交易。如果两行结果接近，说明这一距离反映了该标的价格走势的某些特征，而非仅仅反映选取该距离时所用交易的特征。两行都没有计算执行止损的盈亏。

# %%
fig = go.Figure()
_ = fig.add_trace(
    go.Scatter(
        x=calibration_stop_curve["stop_distance_pct"],
        y=calibration_stop_curve["separation_score_pct"],
        name="Calibration",
        line={"color": COLORS["blue"], "width": 2},
    )
)
_ = fig.add_trace(
    go.Scatter(
        x=future_stop_curve["stop_distance_pct"],
        y=future_stop_curve["separation_score_pct"],
        name="Future",
        line={"color": COLORS["amber"], "width": 2, "dash": "dash"},
    )
)
future_selected_score = threshold_summary.filter(pl.col("split") == "future")[
    "separation_score_pct"
][0]
fig.add_vline(
    x=selected_stop_distance,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text=f"Calibration choice: {selected_stop_distance:.1f}%",
)
# 显示文字：校准期选出的止损距离在未来期交易中仍能区分盈亏
# 显示文字：止损距离 (%)
# 显示文字：阈值触及率之差（亏损交易减盈利交易，百分点）
fig.update_layout(
    title="The distance chosen on calibration still separates on future trades",
    xaxis_title="Stop distance (%)",
    yaxis_title="Loser minus winner breach rate (percentage points)",
    height=450,
)
# 显示文字：两条曲线分别展示校准期和未来期的区分度得分如何随止损距离变化，竖直点线标出校准期选定的距离。两条曲线均上升至较宽的峰顶，未来期曲线的波动更大。
show_plotly_with_alt(
    fig,
    "Two curves of separation score against stop distance, calibration and future, with a dotted line at the distance chosen on calibration. Both rise to a broad maximum and the future curve is the noisier of the two.",
)

# %% [markdown]
# **解读**：如果该阈值在未来期的区分能力保持稳定，就有依据将其用作初步诊断的参考，但不能就此认定它是实盘最优值。要用收益或效用评价这一距离，仍需进行计入成本的止损模拟。

# %% [markdown]
# <a id="excursion-percentiles-by-horizon"></a>
#
# ### 不同持有期的价格偏移百分位数
#
# 上文对单笔交易的 MAE/MFE 分析从指定入场点出发，使用盘中最高价和最低价。作为补充，收盘价路径分布只使用收盘入场之后的 K 线，其百分位数在校准窗口内估计。未来窗口用于检验这些描述性的先验估计是否仍具代表性。

# %% [markdown]
# 该函数按持有期记录收盘价路径上的不利偏移和有利偏移。它排除入场当根 K 线，与上文收盘入场的事件顺序一致。


# %%
def build_excursion_percentiles(
    prices: np.ndarray,
    horizons: list[int],
    split: str,
) -> pl.DataFrame:
    rows = []
    for horizon in horizons:
        adverse = []
        favorable = []
        for entry_idx in range(len(prices) - horizon):
            future_path = prices[entry_idx + 1 : entry_idx + horizon + 1] / prices[entry_idx] - 1
            adverse.append(min(0.0, float(future_path.min())))
            favorable.append(max(0.0, float(future_path.max())))
        for side, values in [("mae", adverse), ("mfe", favorable)]:
            rows.append(
                {
                    "split": split,
                    "horizon": horizon,
                    "side": side,
                    **{
                        f"p{percentile}": np.percentile(values, percentile)
                        for percentile in [10, 25, 50, 75, 90]
                    },
                }
            )
    return pl.DataFrame(rows)


# %%
horizons = [10, 20, 40, 60]
calibration_prices = spy_prices[: calibration_end_idx + 1]
future_prices = spy_prices[future_start_idx:]
calibration_percentiles = build_excursion_percentiles(calibration_prices, horizons, "calibration")
future_percentiles = build_excursion_percentiles(future_prices, horizons, "future")
excursion_percentiles = pl.concat([calibration_percentiles, future_percentiles])

# %%
level_rows = []
for horizon in [20, 40, 60]:
    for split in ["calibration", "future"]:
        subset = excursion_percentiles.filter(
            (pl.col("split") == split) & (pl.col("horizon") == horizon)
        )
        level_rows.append(
            {
                "split": split,
                "horizon": horizon,
                "mae_p25_pct": subset.filter(pl.col("side") == "mae")["p25"][0] * 100,
                "mfe_p75_pct": subset.filter(pl.col("side") == "mfe")["p75"][0] * 100,
            }
        )
excursion_level_df = pl.DataFrame(level_rows).sort(["horizon", "split"])
excursion_level_df

# %% [markdown]
# **解读**：校准得到的水平是基于历史数据的先验参考值，并非当前 K 线的标签。未来期各行显示分布的漂移情况，也避免把全样本百分位数当作交易前就能使用的规则。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Favorable excursion", "Adverse excursion"],
    horizontal_spacing=0.12,
)
percentile_colors = dict(zip(["p25", "p50", "p75"], ml4t_palette(3, categorical=True), strict=True))
for col_idx, side in [(1, "mfe"), (2, "mae")]:
    for percentile, color in percentile_colors.items():
        for split, dash in [("calibration", "solid"), ("future", "dash")]:
            subset = excursion_percentiles.filter(
                (pl.col("split") == split) & (pl.col("side") == side)
            ).sort("horizon")
            fig.add_scatter(
                x=subset["horizon"],
                y=subset[percentile] * 100,
                name=f"{percentile.upper()} {split}",
                mode="lines+markers",
                line={"color": color, "dash": dash},
                legendgroup=f"{percentile}-{split}",
                showlegend=col_idx == 1,
                row=1,
                col=col_idx,
            )

# %%
future_60 = excursion_level_df.filter(
    (pl.col("split") == "future") & (pl.col("horizon") == 60)
).row(0, named=True)
# 显示文字：持有期（K 线根数）
fig.update_xaxes(title_text="Horizon (bars)")
fig.update_yaxes(title_text="Excursion (%)")
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
# 显示文字：两侧偏移均随持有期延长而扩大，但扩大幅度并不对称
fig.update_layout(
    title="Both excursions widen with the horizon, and not symmetrically",
    height=430,
)
# 显示文字：价格偏移的百分位区间随持有期延长而展宽。有利偏移位于零线上方，不利偏移位于零线下方，且不利一侧展宽得更快。
show_plotly_with_alt(
    fig,
    "Excursion percentile bands widening with the holding horizon, favorable above zero and adverse below, with the adverse side widening faster.",
)

# %% [markdown]
# **解读**：实线表示校准期，虚线表示未来期，对照两组曲线即可直观看到稳定性检验的结果。策略可将校准期分位数用作初始值，但在实盘部署前仍需设定计入成本的盈亏目标函数。

# %% [markdown]
# **交易层面与路径层面的分析对比**：
#
# | 比较项 | 单笔交易 MAE/MFE | 收盘价路径百分位数 |
# |---|---|---|
# | 目的 | 事后诊断交易 | 估计给定持有期的历史先验值 |
# | 输入 | 入场点、平仓点及入场后的最高价和最低价 | 收盘入场后的收盘价路径 |
# | 输出 | 每笔交易的 MAE/MFE | 校准期和未来期的百分位数矩阵 |
# | 用途 | 解释实际发生的交易路径 | 检验阈值的先验估计是否保持稳定 |
#
# 如果不明确交易执行方式、交易成本和盈亏计算口径，这两种诊断都无法确定止损策略的价值。

# %% [markdown]
# <a id="7-dynamic-position-sizing-based-on-conviction"></a>
#
# ## 7. 根据信心程度动态调整仓位
#
# 根据信号强度或信心评分调整仓位大小。


# %%
def calculate_conviction_based_size(
    base_position_pct: float,
    conviction_score: float,  # 0 到 1
    min_multiplier: float = 0.2,
    max_multiplier: float = 2.0,
) -> float:
    # 中文说明
    # 根据信心程度调整仓位大小。
    #
    # Position = base × (min_multiplier + conviction × (max_multiplier - min_multiplier))
    """
    Scale position size by conviction.

    Position = base × (min_multiplier + conviction × (max_multiplier - min_multiplier))
    """
    if base_position_pct < 0:
        raise ValueError("base_position_pct must be nonnegative")
    if not 0 <= conviction_score <= 1:
        raise ValueError("conviction_score must lie in [0, 1]")
    if min_multiplier < 0 or max_multiplier < min_multiplier:
        raise ValueError("multipliers must be ordered and nonnegative")
    multiplier = min_multiplier + conviction_score * (max_multiplier - min_multiplier)
    return base_position_pct * multiplier


# %%
# 示例：根据信心程度计算仓位
conviction_scores = np.linspace(0, 1, 11)
base_pct = 0.05

conviction_sizing_df = pl.DataFrame(
    {
        "conviction": conviction_scores,
        "position_pct": [calculate_conviction_based_size(base_pct, c) for c in conviction_scores],
    }
)

# %%
fig = go.Figure(
    go.Bar(
        x=conviction_sizing_df["conviction"],
        y=conviction_sizing_df["position_pct"] * 100,
        marker_color=COLORS["blue"],
    )
)
# 显示文字：信心程度使仓位在基准仓位的一半到两倍之间变化
# 显示文字：信心评分
# 显示文字：仓位大小（占组合价值的 %）
fig.update_layout(
    title="Conviction scales the position between half and double the base",
    xaxis_title="Conviction score",
    yaxis_title="Position size (% of portfolio)",
    height=350,
)
# 显示文字：条形图展示仓位占组合价值的比例如何随信心评分变化。在整个评分范围内，随着信心由低到高，仓位占比稳步上升。
show_plotly_with_alt(
    fig,
    "Bars of position size as a share of the portfolio against conviction score, rising steadily from the lowest conviction to the highest across the full range of scores.",
)

# %% [markdown]
# **解读**：给定评分，这个函数就能唯一确定仓位。仓位设有上下限，以免单次信心评分导致组合过度集中。函数本身无法提供评分。如果一个信心分数与实际交易结果的关系未经验证，用它确定仓位就会在错误的方向上加大押注，此时能限制损失的是仓位上下限。

# %% [markdown]
# <a id="8-conformal-prediction-intervals-and-position-sizing"></a>
#
# ## 8. 共形预测区间与仓位管理
#
# 共形预测（第 11 章）为收益率预测提供经过校准的不确定性区间。区间越宽，越有理由降低配置比例，但区间的来源和校准期的边界也必须在仓位规则中明确。
#
# **思路**：按共形预测区间宽度的倒数调整仓位：
#
# $$w_t = w_{\text{base}} \times \frac{\Delta_{\text{median}}}{\Delta_t}$$
#
# 其中，$\Delta_t$ 是 $t$ 时刻的共形预测区间宽度。
#
# 带版本记录的实现及其数据约定见第 17 章（`07_conformal_position_sizing`）。本笔记本有意不加载案例研究的预测结果：如果共形预测的运行过程不透明，或其结果无法取得，就无法为教学结论提供依据。

# %% [markdown]
# <a id="9-key-takeaways"></a>
#
# ## 9. 要点总结
#
# 1. **根据能承受的损失确定仓位，而非根据期待的收益确定仓位。** 固定风险比例法先确定止损距离和风险预算，再计算股数。按这个顺序，每笔交易承担多少风险就是事先作出的决策，而非建仓之后才得知的结果。
#
# 2. **先将股数取整，再报告风险。** 实际下单的股数必须是整数，取整会同时改变头寸价值和止损时的损失。报告未经取整的结果，会让人高估实际风险与预算的吻合程度。
#
# 3. **按实际做法为仓位计算方法命名。** 按各资产自身波动率的倒数加权，可以使各资产单独计算的风险贡献相等，却没有考虑资产之间的相关性。这与风险平价不同。称其为风险平价，会让人以为已经计算过协方差，而实际上并未计算。
#
# 4. **自适应风险控制的每项输入都要做滞后处理。** 某个交易日的权重必须使用截至前一个交易日的窗口计算，因为当日自身的波动率要到收盘后才能知道。
#
# 5. **从入场后的下一根 K 线开始计算价格偏移。** 收盘时建立的头寸不会经历当根 K 线上更早出现的最高价或最低价。计入这些价格会夸大有利和不利偏移，也会高估各个止损位被触及的可能性。
#
# 6. **区分度不等于利润。** 统计亏损交易触及某一距离的比例比盈利交易高多少，可以判断该距离能否区分两类交易。这个差值无法说明执行止损本会带来多少收益或成本。要得出答案，必须应用该规则重新模拟这些交易，并计入相应成本。
#
# 7. **在一个窗口选取阈值，在后续窗口检验。** 仅报告某个止损距离在用于选取它的交易中得分最高，说明不了什么。先校准、后验证的价值在于，第二列完全可能给出令人失望的结果。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 价格偏移分析仅选取四只 ETF 面板中的一只，只覆盖一个校准窗口和一个未来窗口。单个未来窗口的结果可能只是碰巧与校准结果一致。
# - 交易按固定时间表开仓，持有的交易日数也固定，因此偏移分布描述的是这些持有期内的价格变化，而非某个策略的实际交易。
# - 本笔记本所有计算均未计入成本。分三批平仓的策略承担的固定成本是一次性平仓的三倍。按现实中的成本水平，这一差异足以逆转第 5 节的比较结果。
# - 从信心评分到仓位的映射是一个预先给定的函数，本笔记本既不生成评分，也不验证评分。该函数能限制仓位，却不会让评分本身具有信息价值。
# - 波动率倒数权重使用向后回看的窗口计算，而且只报告一个日期的结果，因此展示的是权重的构建方式，无法看出这种配置会产生怎样的换手。
#
# **下一篇**：[`04_factor_exposure`](04_factor_exposure.ipynb) 探讨按这种方式确定仓位的投资组合实际承担了哪些风险敞口。这与应持有多大仓位是两个不同的问题。
