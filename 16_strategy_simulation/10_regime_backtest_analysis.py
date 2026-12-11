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
# <a id="regime-sliced-performance-for-the-section-164-etf-baseline"></a>
#
# # 按市场状态分析第 16.4 节 ETF 基准策略的表现
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 按照预先定义、在当时即可观测的波动率及趋势状态，检查规则固定的 ETF 动量基准策略在不同状态下的表现是否有差异。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 按照每天收益产生*之前*就能观测到的市场条件，标记回测的每一天，并说明为什么用当天收益构造的标签没有解释价值。
# - 将同一条业绩记录分成四类，分别计算各类的收益、风险与回撤。
# - 结合计算统计量所用的天数，解读各状态的条件统计量，判断哪些状态的样本太少，无法得到可靠估计。
# - 使用可以相加的收益变换，按市场状态精确分解从峰值到谷底的损失。
#
# **对应书中内容**：第 16 章第 16.6 节（诊断经济价值）。
#
# **预备知识**：`01_backtest_first_principles` 构建了本笔记本将分类分析的策略。
#
# 这里的分析都是描述性的。没有留出检验期，也没有按结果筛选任何策略。某一状态看上去表现好，只能说明收益发生在什么时候，无法解释成因。

# %% [markdown]
# <a id="1-setup-and-protocol"></a>
#
# ## 1. 设置与回测约定
#
# 基准策略根据月末 ETF 收盘价与当日收盘时的美国国债利差确定目标持仓。目标顺延到下一个交易日，并以当日开盘价成交。日终账户权益按收盘价计值。诊断 $t$ 日收益时，用的是 $t-1$ 日收盘时就已知的市场状态。

# %%
# 中文说明
# 以当时可得的信息，对第 16.4 节 ETF 基准策略进行市场状态诊断。
"""Point-in-time regime diagnostics for the Section 16.4 ETF baseline."""

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import sharpe_ratio

from data import load_etfs, load_macro
from utils import ML4T_DATA_PATH
from utils.style import COLORS, add_message_title, format_pct_axis, show_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
MOMENTUM_LOOKBACK = 126
VOL_LOOKBACK = 60
TREND_LOOKBACK = 126
TOP_N = 3
YIELD_CURVE_THRESHOLD = 0.005
INITIAL_CASH = 100_000.0
FEE_RATE = 0.0005
PERIODS_PER_YEAR = 252

# %%
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD", "VNQ", "DBC"]
DEFENSIVE_MIX = {"AGG": 0.60, "TLT": 0.40}

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# 第一个配置块完整复现 `01_backtest_first_principles`，相关说明见该笔记本。这里值得关注的是构建市场状态所涉及的三个回看设置。
#
# **波动率回看期。** 决定估算已实现波动率时对多长时间的近期历史取平均。窗口约为一个季度的交易日：既要能在一段行情尚未结束时作出反应，又要足够长，避免让单个糟糕的星期决定整个状态。
#
# **趋势回看期。** 衡量指数总收益的时间窗口。它设为与策略自身的动量回看期相同，因此“呈上升趋势”与策略排序考察的是同一段历史。
#
# **为什么采用中位数而不是固定水平？** 两种状态均根据各自统计量历史值的中位数定义。如果采用预设的固定波动率阈值，2017 年几乎全部交易日可能归入同一状态，2020 年几乎全部交易日又归入另一状态。如此划分衡量的更像是所处年份，难以刻画市场条件。用扩展窗口的历史中位数，可以把统计量与自身过去的水平相比较，且无须使用未来信息。

# %%
# 显示文字：策略：从 `{len(ETF_SYMBOLS)}` 只 ETF 中选出排名前 `{TOP_N}` 的品种，排名依据为过去 `{MOMENTUM_LOOKBACK}` 个交易日的
print(f"Strategy:     top {TOP_N} of {len(ETF_SYMBOLS)} ETFs on {MOMENTUM_LOOKBACK}-session")
# 显示文字：风险调整动量，每月调仓，于下一交易日开盘时成交
print("              risk-adjusted momentum, rebalanced monthly at the next open")
print(f"Defensive:    {', '.join(f'{w:.0%} {s}' for s, w in DEFENSIVE_MIX.items())}")
# 显示文字：增加风险敞口的条件：10Y-2Y 利差超过 `{YIELD_CURVE_THRESHOLD:.2%}`
print(f"Risk-on when: the 10Y-2Y spread exceeds {YIELD_CURVE_THRESHOLD:.2%}")
# 显示文字：成本：每交易一美元收取 `{FEE_RATE * 10000:.0f}` 个基点
print(f"Costs:        {FEE_RATE * 10_000:.0f} bps per dollar traded")
# 显示文字：状态指标：波动率回看 `{VOL_LOOKBACK}` 个交易日，趋势回看 `{TREND_LOOKBACK}` 个交易日
print(f"States:       volatility over {VOL_LOOKBACK} sessions, trend over {TREND_LOOKBACK}")
# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample:       {START_DATE} to {END_DATE}")

# %% [markdown]
# 选这十只基金，是因为它们今天仍然存在且持有人广泛。这作为教学样本是合理的，用作模拟历史投资机会的资产池却不合理：样本期内清盘的基金被排除，而在 2010 年尚未发行的基金本来也可能被纳入。下面所有数字描述的都是这十只存续至今的基金。

# %% [markdown]
# <a id="2-load-and-validate-the-market-panel"></a>
#
# ## 2. 加载并验证市场面板数据
#
# 标准加载器返回以 `symbol` 和 `timestamp` 为键的 Polars 数据。开盘价决定成交价格；收盘价决定信号和日终估值。前向填充仅将已知的最后一个观测值向后传递，完整观测筛选则剔除尚不是所有基金都有有效价格的早期数据行。

# %%
etf_long = load_etfs(symbols=ETF_SYMBOLS, start_date=START_DATE, end_date=END_DATE)
duplicate_keys = etf_long.group_by(["symbol", "timestamp"]).len().filter(pl.col("len") > 1).height
assert duplicate_keys == 0, f"Found {duplicate_keys} duplicate ETF keys"

open_wide = etf_long.pivot(on="symbol", index="timestamp", values="open").sort("timestamp")
close_wide = etf_long.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
assert all(symbol in open_wide.columns for symbol in ETF_SYMBOLS)
assert all(symbol in close_wide.columns for symbol in ETF_SYMBOLS)

# %%
price_panel = (
    open_wide.select(
        "timestamp",
        *(pl.col(symbol).alias(f"{symbol}_open") for symbol in ETF_SYMBOLS),
    )
    .join(
        close_wide.select(
            "timestamp",
            *(pl.col(symbol).alias(f"{symbol}_close") for symbol in ETF_SYMBOLS),
        ),
        on="timestamp",
        how="inner",
    )
    .with_columns(pl.exclude("timestamp").forward_fill())
    .drop_nulls()
    .sort("timestamp")
)

dates = price_panel["timestamp"].to_list()
open_prices = price_panel.select(f"{symbol}_open" for symbol in ETF_SYMBOLS).to_numpy()
close_prices = price_panel.select(f"{symbol}_close" for symbol in ETF_SYMBOLS).to_numpy()
assert np.isfinite(open_prices).all() and np.isfinite(close_prices).all()
assert (open_prices > 0).all() and (close_prices > 0).all()
# 显示文字：已加载 `{len(ETF_SYMBOLS)}` 只 ETF 的 `{len(dates):,}` 条完整日线
print(f"Loaded {len(dates):,} complete daily bars for {len(ETF_SYMBOLS)} ETFs")
# 显示文字：日期范围：`{dates[0]}` 至 `{dates[-1]}`
print(f"Date range: {dates[0]} to {dates[-1]}")

# %% [markdown]
# <a id="3-reproduce-the-fixed-baseline"></a>
#
# ## 3. 复现固定规则的基准策略
#
# 向后按时点匹配的数据连接，只会为每个 ETF 日期匹配当日或更早的美国国债观测值。本地 FRED 文件是当前快照，并非记录历次发布版本的 ALFRED 面板。因此日历对齐只用当时及更早的日期，但历史数值可能含有后续修订。

# %%
macro_frame = load_macro(start_date=START_DATE, end_date=END_DATE)
fred_path = ML4T_DATA_PATH / "macro" / "fred_macro.parquet"
fred_coverage_end = pl.read_parquet(fred_path, columns=["date"])["date"].max()
fred_hash = hashlib.sha256(fred_path.read_bytes()).hexdigest()[:12]

# 显示文字：FRED 快照包含截至 `{fred_coverage_end}` 的观测值
print(f"FRED snapshot covers observations through {fred_coverage_end}")
# 显示文字：FRED 快照内容哈希：sha256:`{fred_hash}`
print(f"FRED snapshot content hash: sha256:{fred_hash}")

yield_curve = macro_frame.select(
    "timestamp", (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope")
).drop_nulls()

# %% [markdown]
# 下方的行数只能说明，最迟在首个 ETF 日期当天，国债序列就已有观测值。向后按时点连接会为此后每个日期找到一个匹配值。即使美联储有一段时间没有发布数据，连接也会沿用最近一次观测值，缺口不会体现在行数上。要发现这种缺口，需要计算每个 ETF 日期距其匹配的国债观测日期有多少天，并与输出结果前就已设定的容许天数比较。

# %%
MAX_SLOPE_AGE_DAYS = 4

regime_panel = (
    price_panel.select("timestamp")
    .join_asof(
        yield_curve.sort("timestamp").with_columns(pl.col("timestamp").alias("slope_asof")),
        on="timestamp",
        strategy="backward",
    )
    .drop_nulls()
)
assert regime_panel.height == price_panel.height, (
    "Yield-curve history begins after the ETF panel does"
)

slope_age_days = regime_panel.select(
    (pl.col("timestamp") - pl.col("slope_asof")).dt.total_days()
).to_series()
# 显示文字：读取收益率曲线观测值时距其观测日期的天数：中位数 `{slope_age_days.median():.0f}` 天，最大值 `{slope_age_days.max()}` 天（容许 `{MAX_SLOPE_AGE_DAYS}` 天）
print(
    f"Yield-curve observation age when read: median {slope_age_days.median():.0f}d, "
    f"max {slope_age_days.max()}d (tolerance {MAX_SLOPE_AGE_DAYS}d)"
)
assert slope_age_days.max() <= MAX_SLOPE_AGE_DAYS, (
    f"Yield curve went {slope_age_days.max()} days without a publication"
)

yield_curve_slope = regime_panel["slope"].to_numpy()
allocation_risk_on = yield_curve_slope > YIELD_CURVE_THRESHOLD

close_frame = price_panel.select(
    "timestamp", *(pl.col(f"{symbol}_close").alias(symbol) for symbol in ETF_SYMBOLS)
)

# %% [markdown]
# 每个得分只使用截至当天的收盘价。每个月末独立进行横截面排序，因此选择目标资产时没有使用任何全样本估计值。

# %%
momentum_frame = close_frame.select(
    "timestamp",
    *(
        (
            (pl.col(symbol) / pl.col(symbol).shift(MOMENTUM_LOOKBACK) - 1)
            / (
                (pl.col(symbol) / pl.col(symbol).shift(1) - 1).rolling_std(MOMENTUM_LOOKBACK)
                * np.sqrt(PERIODS_PER_YEAR)
            )
        ).alias(symbol)
        for symbol in ETF_SYMBOLS
    ),
)
momentum_scores = momentum_frame.select(ETF_SYMBOLS).to_numpy()
first_valid = int(np.flatnonzero(np.isfinite(momentum_scores).sum(axis=1) >= TOP_N)[0])

month_end_signal = np.zeros(len(dates), dtype=bool)
for index in range(len(dates) - 1):
    month_end_signal[index] = (dates[index].year, dates[index].month) != (
        dates[index + 1].year,
        dates[index + 1].month,
    )
month_end_signal[-1] = True

# %%
defensive_weights = np.zeros(len(ETF_SYMBOLS))
for symbol, weight in DEFENSIVE_MIX.items():
    defensive_weights[ETF_SYMBOLS.index(symbol)] = weight

signal_weights = np.zeros_like(close_prices)
current_target = defensive_weights.copy()
for index in range(len(dates)):
    if month_end_signal[index]:
        current_target = defensive_weights.copy()
        valid = np.flatnonzero(np.isfinite(momentum_scores[index]))
        if index >= first_valid and allocation_risk_on[index] and len(valid) >= TOP_N:
            selected = valid[np.argsort(momentum_scores[index, valid])[-TOP_N:]]
            current_target = np.zeros(len(ETF_SYMBOLS))
            current_target[selected] = 1 / TOP_N
    signal_weights[index] = current_target

execution_weights = np.vstack([defensive_weights, signal_weights[:-1]])
rebalance_at_open = np.r_[True, month_end_signal[:-1]]
assert np.allclose(execution_weights.sum(axis=1), 1.0)

# %% [markdown]
# 模拟器先卖出并扣除费用，再按可用现金缩放买入量。这一事件顺序可以避免因收费产生未报告的负现金借款。


# %%
def simulate_portfolio(
    opens: np.ndarray,
    closes: np.ndarray,
    target_weights: np.ndarray,
    rebalance_mask: np.ndarray,
    initial_cash: float,
    fee_rate: float,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 模拟仅做多的策略，在下一开盘调仓并按交易金额收取费用。
    """Simulate long-only next-open rebalancing with proportional fees."""
    holdings = np.zeros(closes.shape[1])
    cash = initial_cash
    equity = np.zeros(len(closes))
    cash_path = np.zeros(len(closes))
    for index in range(len(closes)):
        if rebalance_mask[index]:
            open_values = holdings * opens[index]
            target_values = target_weights[index] * (cash + open_values.sum())
            sells = np.maximum(open_values - target_values, 0.0)
            holdings -= sells / opens[index]
            cash += sells.sum() * (1 - fee_rate)
            requested = np.maximum(target_values - holdings * opens[index], 0.0)
            required = requested.sum() * (1 + fee_rate)
            scale = min(1.0, cash / required) if required > 0 else 0.0
            buys = requested * scale
            holdings += buys / opens[index]
            cash -= buys.sum() * (1 + fee_rate)
        if cash < -1e-8:
            raise RuntimeError(f"Cash constraint violated at bar {index}: {cash}")
        cash = max(cash, 0.0)
        cash_path[index] = cash
        equity[index] = cash + float(holdings @ closes[index])
    return {"equity": equity, "cash": cash_path}


# %%
baseline = simulate_portfolio(
    open_prices,
    close_prices,
    execution_weights,
    rebalance_at_open,
    INITIAL_CASH,
    FEE_RATE,
)
baseline_returns = (
    np.diff(np.r_[INITIAL_CASH, baseline["equity"]]) / np.r_[INITIAL_CASH, baseline["equity"]][:-1]
)
assert baseline["cash"].min() >= 0

baseline_total_return = float(np.prod(1 + baseline_returns) - 1)
baseline_cagr = float((1 + baseline_total_return) ** (PERIODS_PER_YEAR / len(dates)) - 1)
baseline_sharpe = float(sharpe_ratio(baseline_returns, periods_per_year=PERIODS_PER_YEAR))
baseline_growth = np.cumprod(1 + baseline_returns)
baseline_max_drawdown = float(
    np.min(baseline_growth / np.maximum.accumulate(np.r_[1.0, baseline_growth])[1:] - 1)
)

# 显示文字：基准策略复合年增长率：`{baseline_cagr:.2%}`
print(f"Baseline CAGR:         {baseline_cagr:.2%}")
# 显示文字：基准策略夏普比率：`{baseline_sharpe:.2f}`
print(f"Baseline Sharpe:       {baseline_sharpe:.2f}")
# 显示文字：基准策略最大回撤：`{baseline_max_drawdown:.1%}`
print(f"Baseline max drawdown: {baseline_max_drawdown:.1%}")
# 显示文字：次一开盘执行的调仓次数：`{rebalance_at_open.sum()}`
print(f"Next-open rebalances:  {rebalance_at_open.sum()}")

# %% [markdown]
# <a id="4-build-point-in-time-volatility-and-trend-states"></a>
#
# ## 4. 用当时可得的信息构建波动率及趋势状态
#
# 令 $\sigma_t$ 表示过去一段时间的已实现波动率，$\rho_t$ 表示同样按回看窗口计算的总收益。两个指标分别与各自严格早于 $t$ 的历史观测值在扩展窗口中的中位数比较：
#
# $$
# v_t = \mathbf{1}\!\left[\sigma_t \geq \operatorname{median}(\sigma_s:s<t)\right],\qquad
# u_t = \mathbf{1}\!\left[\rho_t > \operatorname{median}(\rho_s:s<t)\right].
# $$
#
# 在与策略收益连接前，再将所得状态顺延一根 K 线。


# %%
def expanding_past_median(values: np.ndarray) -> np.ndarray:
    # 中文说明
    # 返回严格早于每一行的所有有限观测值的中位数。
    """Return the median of finite observations strictly before each row."""
    result = np.full(len(values), np.nan)
    observed: list[float] = []
    for index, value in enumerate(values):
        if observed:
            result[index] = float(np.median(observed))
        if np.isfinite(value):
            observed.append(float(value))
    return result


# %%
spy_close = close_frame["SPY"].to_numpy()
spy_return = np.r_[np.nan, np.diff(spy_close) / spy_close[:-1]]
realized_vol = pl.Series(spy_return).rolling_std(VOL_LOOKBACK).to_numpy() * np.sqrt(
    PERIODS_PER_YEAR
)
trend_return = np.full(len(spy_close), np.nan)
trend_return[TREND_LOOKBACK:] = spy_close[TREND_LOOKBACK:] / spy_close[:-TREND_LOOKBACK] - 1

past_vol_median = expanding_past_median(realized_vol)
past_trend_median = expanding_past_median(trend_return)
valid_state = np.isfinite(realized_vol) & np.isfinite(trend_return)
valid_state &= np.isfinite(past_vol_median) & np.isfinite(past_trend_median)

raw_vol_state = np.where(realized_vol < past_vol_median, "Low", "High")
raw_trend_state = np.where(trend_return > past_trend_median, "Up", "Down")

# %% [markdown]
# 两项二元状态的组合对应本章预先规定的四种市场状态。


# %%
def combine_state(volatility: str, trend: str) -> str:
    # 中文说明
    # 将两个二元诊断指标映射到预先规定的四种市场状态。
    """Map the two binary diagnostics to the pre-specified four-state taxonomy."""
    return {
        ("Low", "Up"): "Risk-on",
        ("High", "Up"): "Caution",
        ("High", "Down"): "Crisis",
        ("Low", "Down"): "Recovery",
    }[(volatility, trend)]


# %%
raw_regime = np.full(len(dates), "Warmup", dtype=object)
raw_regime[valid_state] = [
    combine_state(volatility, trend)
    for volatility, trend in zip(
        raw_vol_state[valid_state], raw_trend_state[valid_state], strict=True
    )
]
return_regime = np.concatenate((np.array(["Warmup"], dtype=object), raw_regime[:-1]))

# %% [markdown]
# <a id="5-measure-conditional-performance"></a>
#
# ## 5. 衡量各状态下的表现
#
# 条件复合年增长率（CAGR）先将属于同一状态的交易日作为子序列复利累积，再作年化。条件最大回撤也沿这个子序列计算，因此它描述的是一条由不连续日期拼成的诊断路径。夏普比率用单期平均收益除以单期波动率，再按 $\sqrt{252}$ 年化。


# %%
def summarize_returns(values: np.ndarray) -> dict[str, float]:
    # 中文说明
    # 计算给定状态的增长率、波动率、夏普比率及路径回撤。
    """Compute conditional growth, volatility, Sharpe, and path drawdown."""
    total_return = float(np.prod(1 + values) - 1)
    cagr = float((1 + total_return) ** (PERIODS_PER_YEAR / len(values)) - 1)
    volatility = float(np.std(values, ddof=1) * np.sqrt(PERIODS_PER_YEAR))
    growth = np.cumprod(1 + values)
    running_peak = np.maximum.accumulate(np.r_[1.0, growth])[1:]
    maximum_drawdown = float(np.min(growth / running_peak - 1))
    return {
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": float(sharpe_ratio(values, periods_per_year=PERIODS_PER_YEAR)),
        "maximum_drawdown": maximum_drawdown,
    }


# %%
states = ["Risk-on", "Caution", "Crisis", "Recovery"]
active_mask = return_regime != "Warmup"
active_days = int(active_mask.sum())
rows = []
for state in states:
    state_mask = return_regime == state
    statistics = summarize_returns(baseline_returns[state_mask])
    rows.append(
        {
            "regime": state,
            "days": int(state_mask.sum()),
            "share": float(state_mask.sum() / active_days),
            **statistics,
        }
    )

overall = summarize_returns(baseline_returns[active_mask])
overall_row = {"regime": "All active days", "days": active_days, "share": 1.0, **overall}
regime_summary = pl.DataFrame(rows)
regime_summary_with_total = pl.DataFrame([*rows, overall_row])
regime_summary_with_total

# %% [markdown]
# 最后一行汇总所有活跃日，阅读上方四种状态时都应以该行为参照。单独一个条件夏普比率并不能说明问题。要看某一状态与整体相差多少，以及支持估计的交易日数是否足以让差异具有意义。`days` 和 `share` 两列用于判断后一点，应首先质疑观测最少的状态所得的结果。

# %%
fig, axes = plt.subplots(1, 2)
state_labels = regime_summary["regime"].to_list()
state_colors = [COLORS["blue"], COLORS["amber"], COLORS["negative"], COLORS["positive"]]

axes[0].barh(state_labels, regime_summary["sharpe"], color=state_colors)
axes[0].axvline(overall["sharpe"], color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[0].axvline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：年化夏普比率
axes[0].set_xlabel("Annualized Sharpe ratio")
# 显示文字：波动率与趋势状态
axes[0].set_ylabel("Volatility and trend state")

axes[1].barh(state_labels, regime_summary["maximum_drawdown"], color=state_colors)
axes[1].axvline(overall["maximum_drawdown"], color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[1].axvline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：在该状态自身路径上的回撤
axes[1].set_xlabel("Drawdown along the state's own path")
axes[1].tick_params(labelleft=False)
format_pct_axis(axes[1], axis="x")

# 显示文字：各波动率与趋势状态的夏普比率及回撤
# 显示文字：虚线代表全部活跃日汇总后的数值
add_message_title(
    axes[0],
    "Sharpe ratio and drawdown by volatility and trend state",
    subtitle="Dashed line is the pooled figure across all active days",
)
# 显示文字：两幅水平条形图共用状态轴，每一种波动率与趋势状态对应一根颜色各异的条形，虚线表示全部活跃日汇总后的结果。左图为各状态交易日的年化夏普比率。右图按先后顺序仅将同一状态的交易日复利累积，再计算所得路径的回撤。因此它表示只在这些日子持仓会经历的跌幅，没有包括夹在这些日期之间的行情。两幅图都画出整体参考线，便于将各状态与包含它的总体比较。
show_with_alt(
    fig,
    (
        "Two horizontal bar panels sharing a state axis, one bar per volatility and trend "
        "state, each state in its own colour, with a dashed line marking the pooled figure "
        "across all active days. The left panel is the annualized Sharpe of each state's "
        "days. The right is the drawdown of a path built by compounding only that state's "
        "days in order, so it is the fall a portfolio would have taken holding through those "
        "days alone rather than the fall it lived through between them. The pooled line is "
        "drawn on both so each state can be read against the aggregate it is part of."
    ),
)

# %% [markdown]
# 每幅图的虚线都是汇总值，条形超出它的长度表示该状态与整体的差距。解读差异前有两点需要注意。
#
# 回撤图衡量的是一条实际没有发生的路径。同一状态的交易日散布在样本中，彼此并不连续；仅将这些交易日的收益复利累积，会得到一条没有任何实际账户经历过的合成权益曲线。这样可以在一致的口径上比较各状态，却不能说明投资者沿着真实日历经历了什么。第 7 节会专门处理后者。
#
# 如果某种状态只占样本很小一部分，无论条形看起来怎样，该行所有估计值都可能有很大误差。应先看 `days` 列，再看条形。

# %% [markdown]
# <a id="6-are-the-bad-days-worse-in-a-crisis"></a>
#
# ## 6. 危机中那些亏损最重的交易日，会亏得更多吗？
#
# 风险价值（VaR）是损失阈值：平均每二十个交易日中，表现最差的那一天会突破该阈值。条件风险价值（CVaR）则取这些尾部交易日的损失均值。它能描述尾部到底有多严重，而 VaR 只能指示尾部从哪里开始，因此前者在这里更有用。
#
# 直觉上，危机期间策略收益的尾部应当更厚。但实际结果取决于当时持有什么。本例策略在收益率曲线趋平时会转入债券。下面对全部活跃日和其中的危机日应用同一估计方法，并让两张直方图共用分箱，以便直接比较形状，而不是各自按取值范围缩放。

# %%
overall_returns = baseline_returns[active_mask]
crisis_returns = baseline_returns[return_regime == "Crisis"]
overall_var_95 = float(np.quantile(overall_returns, 0.05))
crisis_var_95 = float(np.quantile(crisis_returns, 0.05))
overall_cvar_95 = float(overall_returns[overall_returns <= overall_var_95].mean())
crisis_cvar_95 = float(crisis_returns[crisis_returns <= crisis_var_95].mean())

shared_bins = np.linspace(
    min(overall_returns.min(), crisis_returns.min()),
    max(overall_returns.max(), crisis_returns.max()),
    60,
)

# %%
fig, ax = plt.subplots()
# 显示文字：全部活跃日
ax.hist(
    overall_returns,
    bins=shared_bins,
    density=True,
    histtype="step",
    linewidth=1.5,
    color=COLORS["neutral"],
    label="All active days",
)
# 显示文字：危机日
ax.hist(
    crisis_returns,
    bins=shared_bins,
    density=True,
    histtype="step",
    linewidth=1.8,
    color=COLORS["negative"],
    label="Crisis days",
)
ax.axvline(overall_cvar_95, color=COLORS["neutral"], linestyle="--", linewidth=1)
ax.axvline(crisis_cvar_95, color=COLORS["negative"], linestyle="--", linewidth=1)
# 显示文字：策略日收益率
ax.set_xlabel("Daily strategy return")
# 显示文字：概率密度
ax.set_ylabel("Probability density")
format_pct_axis(ax, axis="x")
ax.legend(frameon=False)
# 显示文字：日收益率分布：危机日与全部活跃日对比
# 显示文字：虚线标示各样本的 95% 条件风险价值
add_message_title(
    ax,
    "Daily return distribution, crisis days against all active days",
    subtitle="Dashed lines mark each sample's 95% conditional value at risk",
)
# 显示文字：两个阶梯直方图在同一坐标轴上表示策略日收益率，藏蓝色轮廓代表全部活跃日，红色代表危机日。各样本的 95% 条件风险价值用同色竖虚线标示。危机日是全部活跃日的子集，两组数据有重叠：红色分布中的观测值也包含在藏蓝色分布内。
show_with_alt(
    fig,
    (
        "Two step histograms of daily strategy return on a shared axis, all active days "
        "outlined in navy and crisis days in red, with each sample's 95 percent conditional "
        "value at risk marked by a dashed vertical line in its own colour. Crisis days are a "
        "subset of the active days rather than a disjoint sample, so the red distribution is "
        "drawn from observations the navy one also contains."
    ),
)

# %%
# 显示文字：危机日数量：`{len(crisis_returns):,}`
print(f"Crisis days:                 {len(crisis_returns):,}")
# 显示文字：危机日的 95% CVaR：`{crisis_cvar_95:.2%}`
print(f"95% CVaR, crisis days:       {crisis_cvar_95:.2%}")
# 显示文字：全部活跃日的 95% CVaR：`{overall_cvar_95:.2%}`
print(f"95% CVaR, all active days:   {overall_cvar_95:.2%}")
# 显示文字：差值：`{(crisis_cvar_95 - overall_cvar_95) * 10000:.0f}` 个基点
print(f"Difference:                  {(crisis_cvar_95 - overall_cvar_95) * 10_000:.0f} bps")

# %% [markdown]
# 两者实际上接近相同，差异的符号甚至与本节最初预想的相反：危机日的尾部亏损反而略*浅*。这是测量所得的结果，原因在策略自身的持仓机制。收益率曲线平坦时，策略持有债券，而本诊断标作危机的阶段又恰恰经常出现平坦的收益率曲线。因此，策略表现最差的日子大多不在危机状态，而是在仍然持有股票、状态标签尚未跟上变化的那些日子。
#
# 更值得关注的是这种诊断方法的含义。从市场数据定义的状态不能告诉我们策略当时持有什么。如果策略会根据状态改变敞口，实际风险就未必集中在标签似乎暗示的地方。要找出策略的损失究竟积累在哪里，就得围绕已经发生的损失来划分样本，这正是下一节的做法。

# %% [markdown]
# <a id="7-attribute-the-worst-calendar-drawdown"></a>
#
# ## 7. 按状态分解真实日历中的最大回撤
#
# 简单收益率不能在复利计算中直接相加，但对数收益率可以。按状态分别累加 $\log(1+r_t)$，便能以可加的方式精确分解从峰值到谷底的增长比率。

# %%
running_peak = np.maximum.accumulate(np.r_[1.0, baseline_growth])[1:]
drawdown = baseline_growth / running_peak - 1
trough_index = int(np.argmin(drawdown))
peak_index = int(np.argmax(baseline_growth[: trough_index + 1]))
episode_mask = np.zeros(len(dates), dtype=bool)
episode_mask[peak_index + 1 : trough_index + 1] = True

episode_frame = pl.DataFrame(
    {
        "regime": return_regime[episode_mask],
        "log_return": np.log1p(baseline_returns[episode_mask]),
    }
)
attribution = (
    episode_frame.group_by("regime")
    .agg(pl.len().alias("days"), pl.col("log_return").sum().alias("log_return_contribution"))
    .sort("log_return_contribution")
)
assert np.isclose(
    attribution["log_return_contribution"].sum(),
    np.log(baseline_growth[trough_index] / baseline_growth[peak_index]),
)

# %%
fig, ax = plt.subplots()
colors = [
    COLORS["negative"] if value < 0 else COLORS["positive"]
    for value in attribution["log_return_contribution"]
]
ax.barh(attribution["regime"], attribution["log_return_contribution"], color=colors)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：可相加的对数收益贡献
ax.set_xlabel("Additive log-return contribution")
# 显示文字：波动率与趋势状态
ax.set_ylabel("Volatility and trend state")
format_pct_axis(ax, axis="x")
# 显示文字：各状态对最大回撤的贡献
# 显示文字：峰值 `{dates[peak_index]}` 至谷底 `{dates[trough_index]}`；各项贡献之和与总量严格相符
add_message_title(
    ax,
    "Contribution to the worst drawdown, by state",
    subtitle=f"Peak {dates[peak_index]} to trough {dates[trough_index]}; contributions sum exactly",
)
# 显示文字：水平条形图按状态展示对最大回撤的可加贡献，单位为对数收益，每个状态对应一根条形。之所以能按状态分解这次回撤，是因为各交易日的对数收益可以相加；换用简单收益率，各项便无法加总为实际总损失。
show_with_alt(
    fig,
    (
        "Horizontal bar chart of each state's additive contribution to the worst drawdown, in "
        "log return, one bar per state. Log returns are used because they add across "
        "sessions, which is what allows the drawdown to be decomposed by state at all; the "
        "same decomposition in simple returns would not sum to the total."
    ),
)

# %%
# 显示文字：最大回撤：`{dates[peak_index]}` 至 `{dates[trough_index]}`，幅度 `{drawdown[trough_index]:.1%}`
print(f"Worst drawdown: {dates[peak_index]} to {dates[trough_index]}, {drawdown[trough_index]:.1%}")
# 显示文字：该回撤期间的交易日数：`{int(episode_mask.sum()):,}`
print(f"Sessions in the episode: {int(episode_mask.sum()):,}")

# %% [markdown]
# 因为对数收益可以相加，每根条形都精确对应峰谷损失中在相应市场状态下累积的那部分。上方断言检查各项之和等于该期间自身的对数增长比率，没有未分配的余额。条形并不能证明相应状态导致了损失。这些状态中有两种比其他的更常见，因此条形更长也可能仅仅是因为经历的天数更多。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **必须在被标记的收益出现之前，就能读到状态标签。** $t$ 日所用的波动率与趋势数据只使用截至 $t-1$ 的收盘价；两个指标均与各自过去的中位数比较；与收益连接前，所得标签还要顺延一根 K 线。漏掉这三步中的任何一步，待解释的收益本身就会参与定义状态，从而制造出貌似很强、实际没有意义的结果。
# 2. **解读条件统计量时，一定要同时看样本量。** 将一条业绩记录分成四组，也把证据分成了四份。无论是否存在真实效应，样本越少，最好和最差状态的差距通常就越大。
# 3. **某个状态内部的回撤源自无人实际经历的路径。** 将同一状态散布在不同日期的收益复利累积，会产生没有实际账户走过的曲线。这样适合比较各状态，却不适合描述真正的持仓体验。
# 4. **市场状态标签不能代表策略敞口。** 一旦收益率曲线趋平就转持债券的规则，在股票危机日几乎没有多少股票敞口可亏，这正是本例危机日尾部损失没有重于普通交易日的原因。按市场状态切分回答的是“市场何时出现这种情形”，而要回答“策略何时亏损”还需看持仓。
# 5. **用对数收益分解复利累积的损失。** 简单收益不可加，按状态求和会得到与实际损失无法核对一致的结果。对数收益严格可加，因此才可以编写第 7 节的核对断言。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 一个样本划为四种状态，每种状态的统计量都是没有区间的点估计。这里列出天数而没有给出置信带，因为定义状态时使用的重叠窗口会引入依赖，使朴素的区间估计失效。
# - 资产池由今天仍然存在的十只基金组成，因此所有分析都受到幸存者偏差影响。
# - 状态仅基于 SPY 这一个指数代理来构建。换用其他市场代理指标，日期标签会改变，各项条件统计量也会随之变化。
# - 宏观序列是当前快照，没有完整记录当时实际发布的版本。因此，某个历史日期所用的利差此后可能经过修订。
#
# **下一步：** `11_sharpe_ratio_inference` 将为本笔记本当作点估计的整体夏普比率构造区间，`14_cost_sensitivity` 则在不同费用假设下重新运行基准策略。
