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
# <a id="single-asset-backtest-with-vectorbt"></a>
#
# # 使用 VectorBT 进行单资产回测
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本介绍 **VectorBT**，一个可以快速模拟交易策略的向量化回测库。
# 我们先从一个简单的比特币单资产 RSI 均值回归策略入手，再转向多资产组合策略。
# 这里的所有绩效结果都仅用于样本内教学，既不是留出集上的估计，
# 也不代表策略可以部署。
#
# **学习目标：**
#
# 1. 理解 VectorBT 的核心 API 和投资组合模拟方法
# 2. 根据技术指标生成入场和出场信号
# 3. 分析绩效指标和可视化结果
# 4. 将策略与买入并持有基准进行比较
#
# **对应章节：** 第 16 章第 16.3 节——向量化引擎与事件驱动引擎。
#
# **预备知识：** 第 16 章笔记本 01（回测的基本原理）。
#
# **策略：** BTC 的 RSI 均值回归策略
#
# - **多头入场**：RSI 低于设定的下阈值
# - **出场**：RSI 高于设定的上阈值
# - **再平衡**：每日
# - **交易成本**：每笔成交均计入手续费和滑点

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 使用向量化回测模拟单资产 RSI 均值回归策略。
"""Single-asset RSI mean-reversion strategy using vectorized backtesting."""

import plotly.graph_objects as go
import polars as pl
import vectorbt as vbt
from IPython.display import Markdown, display
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from plotly.subplots import make_subplots

from data import load_crypto_perps
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境的默认值——在持续集成中，Papermill 会注入参数以覆盖这些默认值
START_DATE = "2020-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 100_000
RSI_WINDOW = 14
RSI_LOWER = 30
RSI_UPPER = 70
SIZE_FRACTION = 0.95
FEES = 0.001
SLIPPAGE = 0.0005

# %%
# 显示文字：当前规则使用 **`{RSI_WINDOW}` 日 RSI**，RSI 低于 **`{RSI_LOWER}`** 时入场，高于 **`{RSI_UPPER}`** 时出场，投入可用资金的 **`{SIZE_FRACTION:.0%}`**。每笔成交均计入 **`{FEES:.2%}` 的手续费**和 **`{SLIPPAGE:.2%}` 的滑点**。
display(
    Markdown(
        f"The configured rule uses a **{RSI_WINDOW}-day RSI**, enters below **{RSI_LOWER}**, "
        f"exits above **{RSI_UPPER}**, and allocates **{SIZE_FRACTION:.0%}** of available capital. "
        f"Each fill pays a **{FEES:.2%} fee** plus **{SLIPPAGE:.2%} slippage**."
    )
)

# %% [markdown]
# <a id="1-data-acquisition"></a>
#
# ## 1. 获取数据
#
# 从本地加密货币永续合约数据集中加载 BTC/USDT 日 K 线，
# 在传入 VectorBT 时将数据转换为以时间戳为索引的 pandas Series。按 UTC 自然日聚合
# 是对连续交易市场划分日期的约定，并不对应交易所的收盘时间。

# %%
_crypto = load_crypto_perps(
    symbols=["BTCUSDT"],
    start_date=START_DATE,
    end_date=END_DATE,
)
btc_df = (
    _crypto.filter(
        (pl.col("symbol") == "BTCUSDT")
        & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime().dt.replace_time_zone("UTC"))
        & (pl.col("timestamp") < pl.lit(END_DATE).str.to_datetime().dt.replace_time_zone("UTC"))
    )
    .sort("timestamp")
    .with_columns(pl.col("timestamp").dt.replace_time_zone(None))
    .group_by_dynamic("timestamp", every="1d", group_by="symbol")
    .agg(
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )
    .sort(["symbol", "timestamp"])
)

# %% [markdown]
# 聚合过程中，标准键必须保持唯一。在将数据传入 VectorBT 之前，
# 检查每根 OHLC K 线的价格是否为正且彼此一致，以免异常价格记录影响回测。

# %%
assert btc_df.n_unique(["symbol", "timestamp"]) == len(btc_df)
assert btc_df["symbol"].unique().to_list() == ["BTCUSDT"]
price_columns = ["open", "high", "low", "close"]
assert btc_df.select(pl.col(price_columns).is_not_null().all()).row(0) == (True,) * 4
assert btc_df.select((pl.col(price_columns) > 0).all()).row(0) == (True,) * 4
assert btc_df.select((pl.col("high") >= pl.max_horizontal("open", "close", "low")).all()).item()
assert btc_df.select((pl.col("low") <= pl.min_horizontal("open", "close", "high")).all()).item()
assert len(btc_df) > RSI_WINDOW

# 在将数据传入库时进行转换，后续的 pandas 对象由 VectorBT 生成。
btc_pd = btc_df.to_pandas()
btc_pd.set_index("timestamp", inplace=True)
close = btc_pd["close"]
execution_price = btc_pd["open"]

# 显示文字：已从加密货币永续合约数据集加载 `{len(btc_df):,}` 根 BTCUSDT 日 K 线
print(f"Loaded {len(btc_df):,} daily bars for BTCUSDT from the crypto perpetuals dataset")
# 显示文字：日期范围：`{btc_df['timestamp'].min()}` 至 `{btc_df['timestamp'].max()}`
print(f"Date range: {btc_df['timestamp'].min()} to {btc_df['timestamp'].max()}")

# %%
close.head(10)

# %% [markdown]
# <a id="2-rsi-indicator-calculation"></a>
#
# ## 2. 计算 RSI 指标
#
# VectorBT 提供了经过优化的指标计算方法。对于多个参数取值，
# 可以同时计算各自对应的 RSI。

# %%
rsi = vbt.RSI.run(close, window=RSI_WINDOW)

# %%
rsi_series = rsi.rsi

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    row_heights=[0.7, 0.3],
    subplot_titles=["BTC/USDT Price", f"RSI ({RSI_WINDOW})"],
)

fig.add_trace(
    go.Scatter(x=close.index, y=close, name="BTC", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(x=rsi_series.index, y=rsi_series, name="RSI", line=dict(color=COLORS["amber"])),
    row=2,
    col=1,
)

fig.add_hline(y=RSI_LOWER, line_dash="dash", line_color=COLORS["positive"], row=2, col=1)
fig.add_hline(y=RSI_UPPER, line_dash="dash", line_color=COLORS["negative"], row=2, col=1)

# 显示文字：价格 (USDT)
fig.update_layout(
    height=600,
    title=(
        "BTC/USDT close and its RSI, with the entry and exit thresholds marked"
        "<br><sup>Daily BTCUSDT; trailing close-based indicator</sup>"
    ),
    showlegend=True,
    xaxis2_title="Date",
    yaxis_title="Price (USDT)",
    yaxis2_title="RSI",
)
# 显示文字：上下两幅图共用日期轴。上图显示以 USDT 计价的 BTC/USDT 每日收盘价。下图的琥珀色曲线是用同一组收盘价计算的 `{RSI_WINDOW}` 期 RSI，水平虚线标出入场和出场阈值。沿同一日期轴对齐后，可以对照历史价格，查看由这些价格算出的 RSI 及其与交易阈值的关系。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels on a shared date axis. The upper panel is the BTC/USDT daily "
        f"close in USDT. The lower panel is the {RSI_WINDOW}-period RSI computed from those "
        "same closes, in amber, with dashed horizontal lines at the entry and exit "
        "thresholds. Stacked on one date axis so the indicator and the thresholds that act on "
        "it can be read against the price history they are derived from."
    ),
)

# %% [markdown]
# <a id="3-generate-trading-signals"></a>
#
# ## 3. 生成交易信号
#
# RSI 均值回归策略的逻辑：
#
# - **多头入场**：前一日收盘时的 RSI 低于下阈值
# - **多头出场**：前一日收盘时的 RSI 高于上阈值
#
# 只有在每日收盘后才能观测到 RSI。将两个条件都向后移一行，订单便要到下一个 UTC 自然日开盘时才可成交，
# 从而避免按当日收盘价成交造成的前视偏差。

# %%
entry_condition = rsi_series < RSI_LOWER
exit_condition = rsi_series > RSI_UPPER
entries = entry_condition.shift(1, fill_value=False)
exits = exit_condition.shift(1, fill_value=False)

# %%
entry_days = int(entries.sum())
exit_days = int(exits.sum())
# 显示文字：按上述条件，**有 `{entry_days}` 天符合入场条件**，**有 `{exit_days}` 天符合出场条件**。持仓期间重复出现的入场信号不会产生额外交易。
display(
    Markdown(
        f"The conditions mark **{entry_days} entry-eligible days** and "
        f"**{exit_days} exit-eligible days**. Repeated signals while a position is already "
        "open do not create additional trades."
    )
)

# %% [markdown]
# <a id="4-run-backtest-with-vectorbt"></a>
#
# ## 4. 使用 VectorBT 运行回测
#
# `Portfolio.from_signals()` 是 VectorBT 的核心回测函数。
# 它根据入场和出场信号模拟投资组合。

# %%
portfolio = vbt.Portfolio.from_signals(
    close=close,
    entries=entries,
    exits=exits,
    price=execution_price,
    open=execution_price,
    size=SIZE_FRACTION,
    size_type="percent",
    init_cash=INITIAL_CASH,
    fees=FEES,
    slippage=SLIPPAGE,
    freq="1D",
)

# %% [markdown]
# **投资组合绩效汇总**（VectorBT 内置的策略统计指标）：
#
# 下文将构建成本假设与策略一致的基准。为避免混用不同的成交假设，
# 这里不显示 VectorBT 默认使用的无摩擦基准，该基准按相邻收盘价计算收益。

# %%
strategy_stats = portfolio.stats()
strategy_stats.drop(labels=["Benchmark Return [%]"], errors="ignore")

# %% [markdown]
#
# %%
baseline_return = float(portfolio.total_return())
baseline_sharpe = float(portfolio.sharpe_ratio())
# 显示文字：当前设定的 RSI 规则在本样本中的收益率为 **`{baseline_return:.2%}`**，**夏普比率为 `{baseline_sharpe:.2f}`**。这一描述性结果反映了规则在样本内的表现，但无法据此识别持续存在的均值回归溢价，也无法估计样本外表现。
display(
    Markdown(
        f"The configured RSI rule returns **{baseline_return:.2%}** with a "
        f"**{baseline_sharpe:.2f} Sharpe ratio** in this sample. This descriptive output shows "
        "what the rule did, but does not identify a persistent mean-reversion premium or estimate "
        "out-of-sample performance."
    )
)

# %% [markdown]
# <a id="5-analyze-trade-statistics"></a>
#
# ## 5. 分析交易统计数据
#
# VectorBT 记录每笔交易从开仓起的全过程，也包括样本期末尚未平仓的头寸。
# 表中列出入场价和出场价，便于核查成交规则是否得到执行。

# %%
trades = portfolio.trades.records_readable
# 显示文字：本次模拟共有 **`{len(trades)}` 条交易记录**。
display(Markdown(f"The simulation contains **{len(trades)} trade records**."))

# %% [markdown]
# **交易统计**（汇总各笔交易的入场和出场情况、盈亏及持仓时间）：

# %%
portfolio.trades.stats()

# %% [markdown]
# **单笔交易示例**，列出入场和出场时间及已实现盈亏：

# %%
display_cols = [
    "Entry Timestamp",
    "Exit Timestamp",
    "Size",
    "Entry Price",
    "Exit Price",
    "PnL",
    "Return",
]
available_cols = [c for c in display_cols if c in trades.columns]
trades[available_cols].head(10)

# %% [markdown]
# <a id="6-performance-visualization"></a>
#
# ## 6. 绩效可视化
#
# 从投资组合价值的变化可以看出策略何时持仓、何时资金闲置。回撤曲线
# 衡量每日收盘时组合价值相对截至当日峰值的跌幅，零点固定在图表顶部。

# %%
portfolio_value = portfolio.value()
fig = go.Figure(
    go.Scatter(
        x=portfolio_value.index,
        y=portfolio_value,
        name="Portfolio value",
        line=dict(color=COLORS["blue"]),
    )
)
# 显示文字：日期
# 显示文字：投资组合价值 (USDT)
fig.update_layout(
    title=(
        "Portfolio value under the RSI rule"
        "<br><sup>Net of configured fees and slippage; full sample, in-sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio Value (USDT)",
    height=450,
    hovermode="x unified",
)
# 显示文字：折线图以设定的初始现金为起点，展示样本期内 RSI 规则下的投资组合价值，以 USDT 计价。策略仅在每次入场至相应出场之间持仓，因此空仓时曲线保持水平，只有持仓的交易日组合价值才会变动。曲线展示了间歇性交易而非持续持仓时的组合价值走势。
show_plotly_with_alt(
    fig,
    (
        "Line chart of the RSI rule's portfolio value in USDT over the sample, starting from "
        "the configured initial cash. The rule is in the market only between an entry and its "
        "exit, so the series is flat wherever it holds no position and moves only on the "
        "sessions it is invested. Drawn to show the shape of a rule that trades "
        "intermittently rather than holding continuously."
    ),
)

# %%
portfolio_drawdown = portfolio.drawdown() * 100
drawdown_floor = min(float(portfolio_drawdown.min()) * 1.05, -1.0)
fig_dd = go.Figure(
    go.Scatter(
        x=portfolio_drawdown.index,
        y=portfolio_drawdown,
        name="Drawdown",
        line=dict(color=COLORS["negative"]),
        fill="tozeroy",
        fillcolor=COLORS["silver_muted"],
    )
)
# 显示文字：日期
# 显示文字：回撤 (%)
fig_dd.update_layout(
    title=(
        "Drawdown of the RSI portfolio from its running peak"
        "<br><sup>Close-to-close peak-to-trough drawdown; net, in-sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    yaxis_range=[drawdown_floor, 0],
    height=400,
    hovermode="x unified",
)
# 显示文字：填充区域图以百分比显示 RSI 投资组合相对其历史峰值的回撤。零点位于顶部，亏损位于下方。每个点表示组合价值与截至当日最高值的百分比差距，因此曲线只有在组合价值创新高时才回到零。这张图与上方的资金曲线配合阅读：将同一条资金曲线与其自身的历史最高值比较，就能看出组合价值从高点回落了多少。
show_plotly_with_alt(
    fig_dd,
    (
        "Filled drawdown chart of the RSI portfolio measured from its own running peak, zero "
        "at the top and losses below, in percent. Each point is the distance from the highest "
        "portfolio value reached up to that date, so the series returns to zero only on a new "
        "high. Drawn beside the equity curve above because the same path answers a different "
        "question when it is measured against its own maximum."
    ),
)

# %% [markdown]
# <a id="7-compare-to-buy-and-hold-benchmark"></a>
#
# ## 7. 与买入并持有基准比较
#
# 买入并持有是衡量市场敞口的简单基准。策略和基准投入相同比例的资金，
# 均假设按次日开盘价成交，手续费和滑点假设也相同。样本期末基准仍持有头寸，
# 因此无需支付期末平仓成本。

# %%
bh_portfolio = vbt.Portfolio.from_holding(
    close=close,
    price=execution_price,
    open=execution_price,
    size=SIZE_FRACTION,
    size_type="percent",
    init_cash=INITIAL_CASH,
    fees=FEES,
    slippage=SLIPPAGE,
    freq="1D",
)

# %%
comparison = pl.DataFrame(
    {
        "metric": [
            "Total Return (%)",
            "Sharpe Ratio",
            "Max Drawdown (%)",
            "Total Trades",
            "Sortino Ratio",
            "Calmar Ratio",
        ],
        "RSI Strategy": [
            float(portfolio.total_return() * 100),
            float(portfolio.sharpe_ratio()),
            float(portfolio.max_drawdown() * 100),
            float(portfolio.trades.count()),
            float(portfolio.sortino_ratio()),
            float(portfolio.calmar_ratio()),
        ],
        "Buy & Hold": [
            float(bh_portfolio.total_return() * 100),
            float(bh_portfolio.sharpe_ratio()),
            float(bh_portfolio.max_drawdown() * 100),
            float(bh_portfolio.trades.count()),
            float(bh_portfolio.sortino_ratio()),
            float(bh_portfolio.calmar_ratio()),
        ],
    }
)

# %% [markdown]
# **策略与买入并持有基准的比较**（使用日频数据，风险比率按日频年化）：

# %%
comparison.with_columns(pl.col(["RSI Strategy", "Buy & Hold"]).round(3))

# %% [markdown]
#
# %%
benchmark_return = float(bh_portfolio.total_return())
benchmark_sharpe = float(bh_portfolio.sharpe_ratio())
strategy_drawdown = float(portfolio.max_drawdown())
benchmark_drawdown = float(bh_portfolio.max_drawdown())
return_leader = "Buy-and-hold" if benchmark_return > baseline_return else "The RSI strategy"
# 显示文字：**`{return_leader}`** 在本样本中的总收益率更高：买入并持有为 **`{benchmark_return:.2%}`**，RSI 策略为 **`{baseline_return:.2%}`**。两者的夏普比率分别为 **`{benchmark_sharpe:.2f}`** 和 **`{baseline_sharpe:.2f}`**，最大回撤分别为 **`{benchmark_drawdown:.2%}`** 和 **`{strategy_drawdown:.2%}`**。这只是样本内的市场敞口比较，不能据此认定哪种规则在样本外会占优。
display(
    Markdown(
        f"**{return_leader}** leads total return in this sample: "
        f"**{benchmark_return:.2%}** for buy-and-hold versus **{baseline_return:.2%}** for RSI. "
        f"Their Sharpe ratios are **{benchmark_sharpe:.2f}** and **{baseline_sharpe:.2f}**; maximum "
        f"drawdowns are **{benchmark_drawdown:.2%}** and **{strategy_drawdown:.2%}**, respectively. "
        "This is an in-sample exposure comparison, not evidence that either rule will dominate "
        "out of sample."
    )
)

# %%
fig = go.Figure()

strategy_cum = portfolio.cumulative_returns() * 100
bh_cum = bh_portfolio.cumulative_returns() * 100

fig.add_trace(
    go.Scatter(
        x=strategy_cum.index,
        y=strategy_cum,
        name="RSI Strategy",
        line=dict(color=COLORS["blue"]),
    )
)

fig.add_trace(
    go.Scatter(
        x=bh_cum.index,
        y=bh_cum,
        name="Buy & Hold",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)

# 显示文字：日期
# 显示文字：累计收益率 (%)
fig.update_layout(
    title=(
        "Cumulative return, RSI rule against buy-and-hold"
        "<br><sup>Matched capital allocation and costs; full sample, in-sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Cumulative Return (%)",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    hovermode="x unified",
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=1)
# 显示文字：两条曲线共用一个线性坐标轴，以百分比表示累计收益率。深蓝色实线代表 RSI 规则，灰色虚线代表买入并持有。两者使用相同的 K 线和初始资金，并按相同的手续费和滑点假设扣除成本，因此唯一区别是各自在何时持仓。共用坐标轴便于直接比较，但也会在视觉上压缩数值较小的那条曲线。
show_plotly_with_alt(
    fig,
    (
        "Cumulative return in percent for the RSI rule in solid navy and buy-and-hold in "
        "dashed grey, on one linear axis. Both are run on the same bars, from the same "
        "capital, and net of the same fees and slippage, so the only difference between them "
        "is when each is in the market. Drawn on a shared axis, which is what makes the two "
        "directly comparable and also what compresses the smaller of them."
    ),
)

# %% [markdown]
# <a id="8-parameter-sensitivity"></a>
#
# ## 8. 参数敏感性
#
# 使用 VectorBT 遍历参数组合的计算成本很低。本节衡量样本内的参数敏感性。
# 由于未使用留出集，不能将夏普比率最高的一行作为实际部署的参数选择。

# %%
rsi_windows = [7, 14, 21]
lower_thresholds = [20, 25, 30, 35]
upper_thresholds = [65, 70, 75, 80]

# %%
results = []

for window in rsi_windows:
    rsi_vals = vbt.RSI.run(close, window=window).rsi

    for lower in lower_thresholds:
        for upper in upper_thresholds:
            if lower >= upper:
                continue

            entries = (rsi_vals < lower).shift(1, fill_value=False)
            exits = (rsi_vals > upper).shift(1, fill_value=False)

            pf = vbt.Portfolio.from_signals(
                close=close,
                entries=entries,
                exits=exits,
                price=execution_price,
                open=execution_price,
                size=SIZE_FRACTION,
                size_type="percent",
                init_cash=INITIAL_CASH,
                fees=FEES,
                slippage=SLIPPAGE,
                freq="1D",
            )

            results.append(
                {
                    "window": window,
                    "lower": lower,
                    "upper": upper,
                    "total_return": pf.total_return() * 100,
                    "sharpe": pf.sharpe_ratio(),
                    "max_dd": pf.max_drawdown() * 100,
                    "trades": pf.trades.count(),
                }
            )

# %%
results_df = pl.DataFrame(results)
ranked_results = results_df.filter(pl.col("sharpe").is_finite()).sort("sharpe", descending=True)
assert len(ranked_results) > 0

# %% [markdown]
# **夏普比率最高的 RSI 参数组合**（样本内参数扫描）：

# %%
ranked_results.head(10)

# %%
window_results = results_df.filter(pl.col("window") == RSI_WINDOW)
heatmap_z = [
    [
        window_results.filter((pl.col("lower") == lower) & (pl.col("upper") == upper))[
            "sharpe"
        ].item()
        for lower in lower_thresholds
    ]
    for upper in upper_thresholds
]
best_parameters = ranked_results.row(0, named=True)
window_best = (
    window_results.filter(pl.col("sharpe").is_finite())
    .sort("sharpe", descending=True)
    .row(0, named=True)
)

# %% [markdown]
# 热力图固定 RSI 窗口，展示夏普比率随上下阈值变化的曲面。以零为中心的发散色标
# 区分了正负样本内夏普比率，但数值最高的单元格并不代表
# 该参数组合已经过验证。

# %%
fig = go.Figure(
    data=go.Heatmap(
        x=lower_thresholds,
        y=upper_thresholds,
        z=heatmap_z,
        colorscale=ml4t_diverging(),
        zmid=0,
        colorbar=dict(title="Sharpe Ratio"),
    )
)

# 显示文字：下阈值
# 显示文字：上阈值
fig.update_layout(
    title=(
        f"In-sample Sharpe by threshold pair, RSI window {RSI_WINDOW}"
        "<br><sup>Full-sample sensitivity, net of costs; no holdout ranking</sup>"
    ),
    xaxis_title="Lower Threshold",
    yaxis_title="Upper Threshold",
    height=500,
)
# 显示文字：热力图展示 RSI 阈值网格上各组合的样本内夏普比率。横轴为下阈值，纵轴为上阈值，每个单元格对应一对阈值，采用以零为中心的发散色标。RSI 窗口始终固定为 `{RSI_WINDOW}`，因此曲面只随上下两个阈值变化。每个单元格都用全样本评分，未使用留出集，所以这张图展示的是参数敏感性，并不构成参数选择程序。
show_plotly_with_alt(
    fig,
    (
        "Heatmap of in-sample Sharpe ratio over the RSI threshold grid, lower threshold on "
        "the horizontal axis and upper threshold on the vertical, one cell per pair, on a "
        f"diverging colour scale centred at zero. The RSI window is held at {RSI_WINDOW} "
        "throughout, so the surface varies in the two thresholds alone. Every cell is scored "
        "on the whole sample with no holdout, which is what makes this a sensitivity surface "
        "rather than a selection procedure."
    ),
)

# %% [markdown]
#
# %%
lower_column = window_results.filter(pl.col("lower") == window_best["lower"])["sharpe"]

# 显示文字：参数网格中最高的样本内夏普比率达到 **`{best_parameters['sharpe']:.2f}`**，而按既定参数运行的基准策略为 **`{baseline_sharpe:.2f}`**。这一差距反映的是在全样本上筛选参数的效果，不能说明预测有所改善，因为所有候选组合都是在观察了同一条收益路径后才排名的。笔记本 12 将介绍用于处理这一多重检验问题的折减夏普比率。
#
# 在窗口为 `{RSI_WINDOW}` 的曲面上，峰值位于 `{window_best['lower']}`/`{window_best['upper']}`，对应的夏普比率为 `{window_best['sharpe']:.2f}`。但在下阈值为 `{window_best['lower']}` 的整列中，四个上阈值对应的夏普比率仅从 `{float(lower_column.min()):.2f}` 到 `{float(lower_column.max()):.2f}`。曲面的起伏主要取决于下阈值。仅凭数值最高的单元格选择上阈值，就是把噪声当成了依据。
display(
    Markdown(
        f"The highest-Sharpe grid row reaches **{best_parameters['sharpe']:.2f}** in sample, versus "
        f"**{baseline_sharpe:.2f}** for the configured baseline. That gap measures full-sample "
        "selection, not forecast improvement: every candidate was ranked after observing the same "
        "return path. NB 12 introduces the Deflated Sharpe Ratio for this multiple-testing problem."
        f"\n\nInside the window-{RSI_WINDOW} surface the peak sits at "
        f"{window_best['lower']}/{window_best['upper']} with a Sharpe of "
        f"{window_best['sharpe']:.2f}, but the whole lower-threshold-{window_best['lower']} column "
        f"spans only {float(lower_column.min()):.2f} to {float(lower_column.max()):.2f} across the "
        "four upper thresholds. The lower threshold is what moves this surface; reading the single "
        "best cell as a choice of upper threshold reads noise."
    )
)

# %% [markdown]
# <a id="9-evaluate-with-ml4t-diagnostic"></a>
#
# ## 9. 使用 ml4t-diagnostic 评估绩效
#
# `PortfolioAnalysis` 根据收益率序列重新计算投资组合统计指标。核对两个库算出的总收益率和最大回撤
# 是否一致，可以交叉验证组合核算结果。其余各行补充了收益率分布
# 以及相对基准表现的诊断指标。

# %%
strategy_returns = portfolio.returns().values
benchmark_returns = bh_portfolio.returns().values

analysis = PortfolioAnalysis(
    returns=strategy_returns,
    benchmark=benchmark_returns,
    dates=portfolio.returns().index,
    periods_per_year=365,  # 加密货币每年交易 365 天
)

metrics = analysis.compute_summary_stats()
assert abs(metrics.total_return - baseline_return) < 1e-10
assert abs(metrics.max_drawdown - strategy_drawdown) < 1e-10

# %% [markdown]
# **ml4t-diagnostic 的部分投资组合统计指标：**

# %%
percentage_metrics = [
    "total_return",
    "annual_return",
    "annual_volatility",
    "max_drawdown",
    "var_95",
    "cvar_95",
    "win_rate",
    "avg_win",
    "avg_loss",
    "alpha",
]
metrics_table = (
    metrics.to_dataframe()
    .unpivot(variable_name="metric", value_name="value")
    .filter(~pl.col("metric").is_in(["up_capture", "down_capture"]))
    .with_columns(
        pl.when(pl.col("metric").is_in(percentage_metrics))
        .then((pl.col("value") * 100).round(2))
        .otherwise(pl.col("value").round(3))
        .alias("value"),
        pl.when(pl.col("metric").is_in(percentage_metrics))
        .then(pl.lit("%"))
        .otherwise(pl.lit("unitless"))
        .alias("unit"),
    )
)
metrics_table

# %% [markdown]
# <a id="see-also"></a>
#
# ## 另请参阅
#
# **ml4t-backtest 实现**：同一策略在 ml4t-backtest 事件驱动引擎中的实现，见 [`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb)。
# 两者的主要差别在于策略逻辑的表达方式，而非功能：
# VectorBT 同样支持止损、成交处理和风险规则。
# ml4t-backtest 将策略逻辑写成带有显式状态的 Python 类，
# 与实盘交易代码的常见结构一致。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **VectorBT API**：`Portfolio.from_signals()` 是基于信号进行回测的核心函数
#
# 2. **信号时点**：根据收盘价得出的条件要推迟到下一个 UTC 自然日开盘时才用于交易
#
# 3. **参数敏感性**：向量化运算可以快速遍历参数组合，但仅凭单一样本上各候选组合的排名，
#    无法证明样本外表现有所改善
#
# 4. **交易成本**：策略与基准采用相同的手续费和滑点假设
#
# 5. **基准比较**：使用相同资金预算的买入并持有基准，可以区分择时与被动市场敞口的影响
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - **06_framework_parity**：比较向量化实现与事件驱动实现
# - **08_signal_method_comparison**：比较信号转换方法
