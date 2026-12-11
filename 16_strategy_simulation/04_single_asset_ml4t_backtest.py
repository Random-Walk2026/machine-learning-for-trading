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
# <a id="single-asset-backtest-with-ml4t-backtest"></a>
#
# # 使用 ml4t-backtest 进行单资产回测
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本介绍事件驱动回测引擎 **ml4t-backtest**。
# 我们将笔记本 03（VectorBT）中的 RSI 均值回归规则实现为一系列依次发生的事件：
# 策略作出决策，订单进入待成交状态，订单成交，投资组合状态随之更新。
#
# <a id="when-to-use-ml4t-backtest-vs-vectorbt"></a>
#
# ## 何时使用 ml4t-backtest，何时使用 VectorBT
#
# | 比较维度 | ml4t-backtest | VectorBT |
# |----------|---------------|----------|
# | **自然的表达方式** | 依次发生的决策和状态转换 | 带时间戳的数组和投资组合信号 |
# | **状态如何呈现** | 显式呈现订单、成交、现金和持仓 | 通过向量化的投资组合规则表达状态 |
# | **研究优势** | 实现依赖路径的策略逻辑 | 快速分析参数和信号 |
# | **结果可信的条件** | 引擎设置与交易协议一致 | 数组运算的含义与交易协议一致 |
#
# 两种表示方式都不会天然贴合实际。要使结果可信，就必须明确有关信息可用时点、
# 成交、仓位大小、成本和核算的假设，并加以检验。
#
# **学习目标：**
# 1. 实现一个采用生产环境设计方式、带有 `on_data` 回调的 `Strategy` 类。
# 2. 运行事件驱动回测，在下一根 K 线开盘时成交，并显式计入成本。
# 3. 核对成交记录、已平仓交易的盈亏，以及采用相同协议的基准结果。
#
# **对应书中内容：** 第 16 章第 16.3-16.5 节（模拟流程与报告）。
#
# **先修要求：** 请先完成 [`03_single_asset_vectorbt`](03_single_asset_vectorbt.ipynb)。
#
# <a id="key-concepts-introduced"></a>
#
# ## 本节引入的核心概念
#
# 1. **Strategy 类**：将交易逻辑封装在 `on_data()` 方法中
# 2. **DataFeed**：将 OHLCV 行情数据与上下文数据（指标）结合起来
# 3. **Engine**：统筹回测执行，计入佣金和滑点
# 4. **Broker**：管理订单、持仓和投资组合状态
# 5. **ExecutionMode**：控制订单成交时点（当前 K 线或下一根 K 线）
#
# <a id="strategy-rsi-mean-reversion-on-btc"></a>
#
# ## 策略：BTC 的 RSI 均值回归策略
#
# - **多头入场**：RSI < 30（超卖）
# - **出场**：RSI > 70（超买）
# - **仓位大小**：每笔交易使用资金的 95%
# - **交易成本**：10 个基点的佣金 + 5 个基点的滑点

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 单资产事件驱动回测，明确交易时点、仓位大小和成本核算方式。
"""Single-asset event-driven backtest with explicit timing, sizing, and cost accounting."""

from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.analytics import MAEMFEAnalyzer, TradeAnalyzer
from ml4t.backtest.config import ShareType
from ml4t.backtest.sessions import SessionConfig, compute_session_pnl
from plotly.subplots import make_subplots

from data import load_crypto_perps
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值 - Papermill 在持续集成时注入参数以覆盖默认值
START_DATE = "2020-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 100_000
FEES = 0.001  # 每笔交易 10 个基点
SLIPPAGE = 0.0005  # 滑点为 5 个基点
RSI_PERIOD = 14
RSI_LOWER = 30  # 超卖阈值
RSI_UPPER = 70  # 超买阈值
POSITION_SIZE = 0.95  # 每笔交易使用资金的 95%

# %%
# 显示文字：该规则使用 **`{RSI_PERIOD}` 日 RSI**，在 RSI 低于 **`{RSI_LOWER}`** 时入场，高于 **`{RSI_UPPER}`** 时出场，目标敞口为 **`{POSITION_SIZE:.0%}`**。每笔成交计入 **`{FEES:.2%}` 的手续费**和 **`{SLIPPAGE:.2%}` 的滑点**。
display(
    Markdown(
        f"The rule uses a **{RSI_PERIOD}-day RSI**, enters below **{RSI_LOWER}**, "
        f"exits above **{RSI_UPPER}**, and targets **{POSITION_SIZE:.0%}** exposure. "
        f"Each fill pays a **{FEES:.2%} fee** plus **{SLIPPAGE:.2%} slippage**."
    )
)

# %% [markdown]
# <a id="1-data-acquisition"></a>
#
# ## 1. 获取数据
#
# 加载 BTC/USDT 永续合约 K 线，将每个 UTC 日内的三条 8 小时观测记录聚合为日线，
# 并保留标准键 `symbol` 和 `timestamp`。按 UTC 日聚合是连续交易市场的一种日历划分约定，
# 其分界点并不代表交易所收盘。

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

prices_df = btc_df

# %% [markdown]
# 聚合后，标准键的组合仍须唯一。确保 OHLC 各价格为正且彼此一致，
# 可以防止异常输入影响指标计算和经纪商模拟。

# %%
assert prices_df.n_unique(["symbol", "timestamp"]) == len(prices_df)
assert prices_df["symbol"].unique().to_list() == ["BTCUSDT"]
price_columns = ["open", "high", "low", "close"]
assert prices_df.select(pl.col(price_columns).is_not_null().all()).row(0) == (True,) * 4
assert prices_df.select((pl.col(price_columns) > 0).all()).row(0) == (True,) * 4
assert prices_df.select((pl.col("high") >= pl.max_horizontal("open", "close", "low")).all()).item()
assert prices_df.select((pl.col("low") <= pl.min_horizontal("open", "close", "high")).all()).item()
assert len(prices_df) > RSI_PERIOD

# 显示文字：已从本地加密货币数据集加载 `{len(prices_df):,}` 根日 K 线
print(f"Loaded {len(prices_df):,} daily bars from local crypto dataset")
# 显示文字：日期范围：`{prices_df['timestamp'].min()}` 至 `{prices_df['timestamp'].max()}`
print(f"Date range: {prices_df['timestamp'].min()} to {prices_df['timestamp'].max()}")

# %% [markdown]
# <a id="2-rsi-indicator-calculation"></a>
#
# ## 2. 计算 RSI 指标
#
# 分别对上涨额和下跌额取简单滚动平均值来计算 RSI，与 VectorBT 默认指标的算法一致。


# %%
def compute_rsi(close: pl.Series, period: int = 14) -> pl.Series:
    # 中文说明
    # 根据上涨额和下跌额各自的简单滚动平均值计算 RSI。
    """Compute RSI from simple rolling mean gains and losses."""
    delta = close.diff()
    gain = delta.clip(lower_bound=0.0)
    loss = (-delta).clip(lower_bound=0.0)
    avg_gain = gain.rolling_mean(window_size=period, min_samples=period)
    avg_loss = loss.rolling_mean(window_size=period, min_samples=period)

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# 计算 RSI 并将其加入上下文
rsi_values = compute_rsi(prices_df["close"], RSI_PERIOD)

# 创建包含 RSI 的上下文 DataFrame
context_df = prices_df.select(["timestamp"]).with_columns(rsi_values.alias("rsi"))

rsi_valid = context_df["rsi"].drop_nulls().drop_nans()
assert len(rsi_valid) <= len(context_df) - RSI_PERIOD
assert rsi_valid.is_between(0, 100, closed="both").all()
# 显示文字：RSI 统计（有效值 `{len(rsi_valid)}`/`{len(context_df)}`）：
print(f"RSI Statistics ({len(rsi_valid)}/{len(context_df)} valid):")
# 显示文字：均值：`{rsi_valid.mean():.1f}`
print(f"  Mean: {rsi_valid.mean():.1f}")
print(f"  Std:  {rsi_valid.std():.1f}")
print(f"  Min:  {rsi_valid.min():.1f}")
print(f"  Max:  {rsi_valid.max():.1f}")

# %%
# 绘制价格和 RSI
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    row_heights=[0.7, 0.3],
    subplot_titles=["BTC/USDT Price", "RSI (14)"],
)

fig.add_trace(
    go.Scatter(
        x=prices_df["timestamp"].to_list(),
        y=prices_df["close"].to_list(),
        name="BTC",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=context_df["timestamp"].to_list(),
        y=context_df["rsi"].to_list(),
        name="RSI",
        line=dict(color=COLORS["amber"]),
    ),
    row=2,
    col=1,
)

# 添加 RSI 阈值线
fig.add_hline(y=RSI_LOWER, line_dash="dash", line_color=COLORS["positive"], row=2, col=1)
# 将调用结果赋给变量：add_hline 会返回图形对象，若在单元格的最后一条语句中直接调用而不赋值，
# Jupyter 会额外显示一幅没有替代文本的图。
_ = fig.add_hline(y=RSI_UPPER, line_dash="dash", line_color=COLORS["negative"], row=2, col=1)

# %%
# 设置布局并显示图形
# 显示文字：价格（USDT）
fig.update_layout(
    height=600,
    title=(
        "BTC/USDT close and its RSI, with the entry and exit thresholds marked"
        "<br><sup>14-day simple rolling gain/loss means; UTC daily bars</sup>"
    ),
    showlegend=True,
    xaxis2_title="Date",
    yaxis_title="Price (USDT)",
    yaxis2_title="RSI",
)
# 显示文字：上下两幅图共用日期轴。上图显示以 USDT 计价的 BTC/USDT 收盘价。下图的琥珀色曲线表示根据这些收盘价计算的 `{RSI_PERIOD}` 周期 RSI，水平虚线标出入场和出场阈值。此图与向量化回测笔记本中的第一幅图采用相同的绘制方法，以便在相同的起点上比较两个引擎。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels on a shared date axis. The upper panel is the BTC/USDT close in "
        f"USDT. The lower panel is the {RSI_PERIOD}-period RSI computed from those closes, in "
        "amber, with dashed horizontal lines at the entry and exit thresholds. Same "
        "construction as the vectorized notebook's first figure, drawn here so the two "
        "engines can be compared on an identical starting point."
    ),
)

# %% [markdown]
# <a id="3-define-strategy-class"></a>
#
# ## 3. 定义策略类
#
# `Strategy` 类是 ml4t-backtest 的核心。我们需要继承该类并实现
# `on_data()` 方法，回测时每根 K 线都会触发一次该方法。
#
# <a id="two-conventions-the-subclass-has-to-follow"></a>
#
# ### 子类必须遵循的两项约定
#
# 1. **通过构造函数接收参数。** 构造策略时传入阈值和回看期，
#    这样无需修改类本身，就能用同一个类运行不同设置。
#    如果将数值直接写入 `on_data()`，就只能通过修改代码来更改它。
#
# 2. **使用 `broker.get_position()` 检查持仓**：无持仓时返回 `None`，
#    有持仓时返回带有 `quantity`、`entry_price` 和 `unrealized_pnl` 属性的 `Position` 对象。
#
# 3. **通过 `context.get()` 访问上下文数据**：可以在这里读取预先计算并通过
#    `context_df` 传入的指标。务必检查指标值是否为 `None`/`NaN`。
#
# 4. **明确指定仓位大小**：`broker.order_target_percent()` 使用信号所在 K 线上可获得的信息，
#    将目标投资组合权重转换为订单。
#
# 5. **妥善处理数据不足的情况**：最初几根 K 线可能缺少计算指标所需的历史数据。
#    交易前应先检查。
#
# <a id="rsi-mean-reversion-logic"></a>
#
# ### RSI 均值回归逻辑
#
# - **建立多头头寸**：RSI < 30（超卖，预期价格因均值回归而反弹）
# - **平掉多头头寸**：RSI > 70（超买，止盈）


# %%
class RSIMeanReversionStrategy(Strategy):
    # 中文说明
    # 仅做多的 RSI 阈值策略。
    """Long-only RSI threshold strategy."""

    def __init__(
        self,
        rsi_lower: float = 30,
        rsi_upper: float = 70,
        position_size: float = 0.95,
    ):
        # 中文说明
        # 保存入场阈值、出场阈值和目标权重参数。
        """Store entry, exit, and target-weight parameters."""
        self.rsi_lower = rsi_lower
        self.rsi_upper = rsi_upper
        self.position_size = position_size

    def on_data(self, timestamp, data, context, broker):
        # 中文说明
        # 根据以收盘价计算的 RSI 所处的区间提交目标权重订单。
        """Submit target-weight orders from the close-based RSI state."""
        rsi = context.get("rsi")
        if rsi is None or np.isnan(rsi):
            return

        asset = "BTCUSDT"
        if data.get(asset) is None:
            return

        position = broker.get_position(asset)
        is_in_position = position is not None and position.quantity > 0

        if not is_in_position and rsi < self.rsi_lower:
            broker.order_target_percent(asset, self.position_size)
        elif is_in_position and rsi > self.rsi_upper:
            broker.order_target_percent(asset, 0.0)


# %% [markdown]
# <a id="4-run-backtest"></a>
#
# ## 4. 运行回测
#
# 运行回测需要三个组件：
#
# 1. **DataFeed**：逐根 K 线提供 OHLCV 数据和上下文（指标）
# 2. **Strategy**：包含上文实现的交易逻辑
# 3. **Engine**：统筹执行、计入成本并跟踪投资组合
#
# <a id="execution-mode"></a>
#
# ### 执行模式
#
# `execution_mode` 参数控制订单成交时点：
#
# - `SAME_BAR`：订单可以在信号所在的 K 线内成交，但必须给出合理的依据，说明成交时点在这根 K 线内为何可行。
# - `NEXT_BAR`：决策后提交的订单在下一根 K 线开盘时成交。
#
# 对于这个根据日收盘价计算的信号，`NEXT_BAR` 确立了合理的事件顺序：
# 在 UTC 日收盘后观察 RSI，提交订单，并在下一个 UTC 日开盘时成交。其他策略需要根据
# 自身的交易延迟说明所选模式的合理性，没有适用于所有策略的模式。

# %% [markdown]
# `DataFeed` 将 OHLCV 行情数据与上下文数据框结合起来，策略从后者读取指标。
# 行情数据框必须包含 `timestamp`、`symbol`、`open`、`high`、`low`、`close` 和
# `volume`。上下文数据框可选，其中各列以上下文字典的形式传给策略，
# 其 `timestamp` 列必须与行情数据框中的对应列对齐。

# %%
feed = DataFeed(
    prices_df=prices_df,
    context_df=context_df,
)

strategy = RSIMeanReversionStrategy(
    rsi_lower=RSI_LOWER,
    rsi_upper=RSI_UPPER,
    position_size=POSITION_SIZE,
)

config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    commission_rate=FEES,
    slippage_rate=SLIPPAGE,
    share_type=ShareType.FRACTIONAL,
    calendar="crypto",
)

engine = Engine(feed=feed, strategy=strategy, config=config)

# %%
print("Running backtest...")
results = engine.run()
assert results.equity is not None
assert results.equity.periods_per_year == 365
assert all(fill.asset == "BTCUSDT" for fill in results.fills)

closed_trades = [trade for trade in results.trades if trade.status == "closed"]
open_trades = [trade for trade in results.trades if trade.status == "open"]
assert len(closed_trades) == int(results["num_trades"])
assert len(open_trades) <= 1

# %% [markdown]
# **投资组合表现概览**（通过 ml4t-backtest 实现的 RSI 均值回归策略）：

# %%
pl.DataFrame(
    {
        "metric": [
            "Final value ($)",
            "Total return (%)",
            "Sharpe ratio",
            "Max drawdown (%)",
            "Closed round trips",
            "Win rate (%)",
        ],
        "value": [
            float(results["final_value"]),
            float(results["total_return_pct"]),
            float(results["sharpe"]),
            float(results["max_drawdown_pct"]),
            float(results["num_trades"]),
            float(results.get("win_rate", 0) * 100),
        ],
    }
)

# %% [markdown]
# 全样本结果仅供描述：报告涵盖的每个日期也都用于选择这条规则。
# 下一个单元格直接嵌入本次运行结果，
# 以确保数据或引擎语义发生变化时，解读仍与结果一致。

# %%
# 显示文字：事件驱动 RSI 规则的期末组合价值为 **$`{results['final_value']:,.0f}`**（收益率为 **`{results['total_return_pct']:.2f}`%**），**夏普比率为 `{results['sharpe']:.2f}`**，**最大回撤为 -`{results['max_drawdown_pct']:.2f}`%**。该策略共完成 **`{len(closed_trades)}` 笔往返交易**
# 显示文字：，样本期末仍有 **`{len(open_trades)}` 笔交易尚未平仓**。
# 显示文字：这些样本内结果描述的是当前配置下的模拟表现，不能证明均值回归溢价持续存在。
display(
    Markdown(
        f"The event-driven RSI rule finishes at **${results['final_value']:,.0f}** "
        f"(**{results['total_return_pct']:.2f}%**) with a **{results['sharpe']:.2f} Sharpe ratio** "
        f"and **-{results['max_drawdown_pct']:.2f}% maximum drawdown**. It completes "
        f"**{len(closed_trades)} closed round trips**"
        + (f" and has **{len(open_trades)} open trade** at the sample end." if open_trades else ".")
        + " These in-sample results describe the configured simulation; they do not establish a "
        "persistent mean-reversion premium."
    )
)

# %% [markdown]
# <a id="5-daily-returns-artifact-calendar-vs-session-alignment"></a>
#
# ## 5. 日收益率数据文件（按日历日或交易时段对齐）

# %%
# 根据净值曲线生成日收益率数据文件（按日历日聚合）
ec = results.equity
equity_df = pl.DataFrame(
    {
        "timestamp": pl.Series("timestamp", ec.timestamps, dtype=pl.Datetime, strict=False),
        "equity": pl.Series("equity", ec.values, dtype=pl.Float64, strict=False),
    }
).sort("timestamp")

calendar_daily = (
    equity_df.with_columns(pl.col("timestamp").dt.truncate("1d").alias("timestamp"))
    .group_by("timestamp")
    .agg(
        open_equity=pl.col("equity").first(),
        close_equity=pl.col("equity").last(),
    )
    .sort("timestamp")
)
calendar_daily = calendar_daily.with_columns(
    pl.lit("BTCUSDT").alias("symbol"),
    ((pl.col("close_equity") - pl.col("close_equity").shift(1)) / pl.col("close_equity").shift(1))
    .fill_null(0.0)
    .alias("daily_return"),
)
assert calendar_daily.n_unique(["symbol", "timestamp"]) == len(calendar_daily)
assert calendar_daily.schema["timestamp"].base_type() == pl.Datetime

OUTPUT_DIR = get_output_dir(16, "single_asset_ml4t_backtest")
daily_returns_path = OUTPUT_DIR / "daily_returns_calendar.parquet"
calendar_daily.select(["symbol", "timestamp", "daily_return"]).write_parquet(daily_returns_path)
# 显示文字：已保存日收益率数据文件：`{daily_returns_path.name}`
print(f"Saved daily returns artifact: {daily_returns_path.name}")

# %% [markdown]
# 下面用 CME 的三条观测记录说明，为什么隔夜交易时段的分界点与日历日的分界点不同。
# 美国中部时间 17:00 之后的观测记录标记为下一个交易时段。

# %%
cme_equity_demo = [
    (datetime(2024, 1, 8, 16, 30), 100_000.0),  # 周一交易时段（17:00 之前）
    (datetime(2024, 1, 8, 17, 30), 100_400.0),  # 周二交易时段（17:00 之后）
    (datetime(2024, 1, 9, 16, 0), 100_900.0),  # 周二收盘
]
session_demo = compute_session_pnl(
    cme_equity_demo,
    SessionConfig(calendar="CME_Equity", timezone="America/Chicago"),
)
# %% [markdown]
# 按 CME 交易时段对齐的日收益率（示例中的 3 根 K 线跨越美国中部时间 17:00 这一分界点）：

# %%
session_demo.select(["session_date", "return_pct"])

# %% [markdown]
# 期货数据必须按交易时段聚合，因为交易时段会跨越日历日，例如 CME 的晚间开盘就标志着下一个交易时段开始。
# 本笔记本的 BTC 数据文件则针对连续交易市场，明确采用
# 按 UTC 日划分的约定。

# %% [markdown]
# <a id="6-analyze-trade-statistics"></a>
#
# ## 6. 分析交易统计指标
#
# 投资组合指标描述净值的变化路径，已平仓交易指标描述已完成的往返交易。
# 计算投资组合净值时，未平仓头寸按市价估值，但计算胜率和盈亏比等统计指标时，
# 不计入这些头寸。

# %%
analyzer = TradeAnalyzer(closed_trades)
assert analyzer.num_trades > 0
net_trade_returns = np.array([trade.net_return for trade in closed_trades])
net_wins = net_trade_returns[net_trade_returns > 0]
net_losses = net_trade_returns[net_trade_returns < 0]
assert len(net_wins) > 0 and len(net_losses) > 0
net_payoff_ratio = float(net_wins.mean() / abs(net_losses.mean()))

pl.DataFrame(
    {
        "metric": [
            "Closed round trips",
            "Win rate (%)",
            "Profit factor",
            "Net payoff ratio",
            "Average net trade (%)",
            "Average bars held",
        ],
        "value": [
            float(analyzer.num_trades),
            analyzer.win_rate * 100,
            analyzer.profit_factor,
            net_payoff_ratio,
            float(net_trade_returns.mean() * 100),
            analyzer.avg_bars_held,
        ],
    }
)

# %% [markdown]
# <a id="reconcile-the-trade-log-and-execution-costs"></a>
#
# ## 核对交易日志与执行成本
#
# 引擎记录的入场价和出场价都已计入滑点。要还原扣除模型执行成本前的盈亏，
# 先从成交价中剔除入场和出场滑点的影响，再从还原的盈亏中明确扣除滑点金额和佣金。
# 每笔交易都满足以下恒等式：
#
# $$\text{net P\&L}=\text{reference-price P\&L}-\text{slippage cost}-\text{commission}. $$
#
# 下面的断言对每笔已完成的往返交易独立核验这一恒等式。

# %%
trades_df = results.to_trades_dataframe().filter(pl.col("status") == "closed")
assert trades_df["direction"].unique().to_list() == ["long"]

trades_df = (
    trades_df.with_columns(
        entry_reference_price=pl.col("entry_price") - pl.col("entry_slippage"),
        exit_reference_price=pl.col("exit_price") + pl.col("exit_slippage"),
    )
    .with_columns(
        reference_gross_pnl=(pl.col("exit_reference_price") - pl.col("entry_reference_price"))
        * pl.col("quantity")
        * pl.col("multiplier"),
        execution_costs=pl.col("fees")
        + (pl.col("entry_slippage") + pl.col("exit_slippage"))
        * pl.col("quantity").abs()
        * pl.col("multiplier"),
    )
    .with_columns(reconciled_net_pnl=pl.col("reference_gross_pnl") - pl.col("execution_costs"))
)
assert np.allclose(trades_df["reconciled_net_pnl"], trades_df["pnl"], rtol=0, atol=1e-8)

trades_df.select(
    "symbol",
    "entry_time",
    "exit_time",
    "quantity",
    "reference_gross_pnl",
    "execution_costs",
    "pnl",
    "pnl_percent",
).head(10)

# %% [markdown]
# 下面仅汇总已平仓交易，以便核对已实现交易盈亏，
# 避免混入样本期末尚未平仓的头寸或其未实现收益。

# %%
closed_gross_pnl = float(trades_df["reference_gross_pnl"].sum())
closed_execution_costs = float(trades_df["execution_costs"].sum())
closed_net_pnl = float(trades_df["pnl"].sum())
assert np.isclose(closed_gross_pnl - closed_execution_costs, closed_net_pnl, atol=1e-8)

pl.DataFrame(
    {
        "component": ["Reference-price P&L", "Execution costs", "Net closed-trade P&L"],
        "value_usdt": [closed_gross_pnl, -closed_execution_costs, closed_net_pnl],
    }
)

# %%
round_trip_cost_bps = 2 * (FEES + SLIPPAGE) * 10_000
# 显示文字：按设定的费率计算，在不考虑跳空和仓位大小影响的情况下，一次完整入场和出场的成本约为**固定名义金额的 `{round_trip_cost_bps:.0f}` 个基点**。经独立核对，这里所有已平仓交易的执行成本合计为 **$`{closed_execution_costs:,.0f}`**。
display(
    Markdown(
        f"At the configured rates, a completed entry and exit costs approximately "
        f"**{round_trip_cost_bps:.0f} bps of fixed notional** before gap and sizing effects. "
        f"Across the closed trades here, the independently reconciled execution cost is "
        f"**${closed_execution_costs:,.0f}**."
    )
)

# %% [markdown]
# <a id="7-performance-visualization"></a>
#
# ## 7. 绩效可视化
#
# 从投资组合价值的变化可以看出策略何时持仓、何时持有现金。回撤衡量净值相对于
# 截至当时峰值的百分比损失，回撤图的零点固定在顶部。

# %%
ec = results.equity
fig = go.Figure(
    go.Scatter(
        x=ec.timestamps,
        y=ec.values,
        name="Portfolio Value",
        line=dict(color=COLORS["blue"], width=2),
    )
)
# 显示文字：日期
# 显示文字：投资组合价值（USDT）
fig.update_layout(
    title=(
        "Portfolio value under the RSI rule"
        "<br><sup>Portfolio value net of configured fees and slippage; full sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio Value (USDT)",
    height=450,
    hovermode="x unified",
)
# 显示文字：折线图显示事件驱动引擎计算的 RSI 规则在样本期内的投资组合价值，以 USDT 计价，起点为设定的初始现金。策略从出场到下一次入场之间持有现金，因此在每个空仓时段，曲线都保持水平。
show_plotly_with_alt(
    fig,
    (
        "Line chart of the RSI rule's portfolio value in USDT over the sample, starting from "
        "the configured initial cash, as the event-driven engine computes it. The rule holds "
        "cash between an exit and the next entry, so the series is flat on every session it "
        "is not invested."
    ),
)

# %%
drawdown_pct = ec.drawdown_series() * 100
drawdown_floor = min(float(drawdown_pct.min()) * 1.05, -1.0)
fig_dd = go.Figure(
    go.Scatter(
        x=ec.timestamps,
        y=drawdown_pct,
        name="Drawdown",
        fill="tozeroy",
        fillcolor=COLORS["silver_muted"],
        line=dict(color=COLORS["negative"]),
    )
)
# 显示文字：日期
# 显示文字：回撤（%）
fig_dd.update_layout(
    title=(
        "Drawdown of the RSI portfolio from its running peak"
        "<br><sup>Close-to-close peak-to-trough loss; net, full sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    yaxis_range=[drawdown_floor, 0],
    height=400,
    hovermode="x unified",
)
# 显示文字：填充式回撤图以百分比显示投资组合相对于自身历史峰值的跌幅，零点在顶部，亏损在下方。每个点表示当日组合价值较截至当日最高值低了百分之多少。
show_plotly_with_alt(
    fig_dd,
    (
        "Filled drawdown chart measured from the portfolio's own running peak, zero at the "
        "top and losses below, in percent. Each point is the distance from the highest value "
        "reached up to that date."
    ),
)

# %% [markdown]
# <a id="8-compare-to-buy-and-hold-benchmark"></a>
#
# ## 8. 与买入并持有基准比较
#
# 只有采用可比的交易协议，基准才有意义。下面的买入并持有策略采用相同的引擎、
# 信号时点目标权重、下一次开盘成交约定、可分割交易单位、手续费率和滑点率，
# 也采用相同的加密货币年化口径和样本。该策略仅入场一次，到样本期末
# 仍未平仓。


# %%
class BuyAndHoldStrategy(Strategy):
    # 中文说明
    # 按目标权重提交一次入场订单，并持仓至样本期末。
    """Submit one target-weight entry and retain it through the sample."""

    def __init__(self, position_size: float = 0.95):
        self.position_size = position_size
        self.submitted = False

    def on_data(self, timestamp, data, context, broker):
        # 中文说明
        # 在第一根可用的 K 线上提交基准策略的入场订单。
        """Submit the benchmark entry on the first available bar."""
        asset = "BTCUSDT"
        if not self.submitted and data.get(asset) is not None:
            broker.order_target_percent(asset, self.position_size)
            self.submitted = True


# %%
benchmark_feed = DataFeed(prices_df=prices_df)
benchmark_engine = Engine(
    feed=benchmark_feed,
    strategy=BuyAndHoldStrategy(position_size=POSITION_SIZE),
    config=config,
)
benchmark_results = benchmark_engine.run()
assert benchmark_results.equity is not None
assert benchmark_results.equity.periods_per_year == 365
assert len(benchmark_results.fills) == 1
assert len(benchmark_results.trades) == 1
assert benchmark_results.trades[0].status == "open"

# %% [markdown]
# **相同交易协议下的策略比较**（按加密货币市场每年 365 个日周期对日收益率进行年化）：

# %%
comparison = pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Fill count"],
        "rsi_strategy": [
            float(results["total_return_pct"]),
            float(results["sharpe"]),
            float(results["max_drawdown_pct"]),
            float(len(results.fills)),
        ],
        "buy_and_hold": [
            float(benchmark_results["total_return_pct"]),
            float(benchmark_results["sharpe"]),
            float(benchmark_results["max_drawdown_pct"]),
            float(len(benchmark_results.fills)),
        ],
    }
)
comparison.with_columns(pl.col(["rsi_strategy", "buy_and_hold"]).round(3))

# %%
strategy_return = float(results["total_return_pct"])
benchmark_return = float(benchmark_results["total_return_pct"])
return_leader = "Buy-and-hold" if benchmark_return > strategy_return else "The RSI strategy"
# 显示文字：**`{return_leader}`** 在本样本中的总收益率领先：买入并持有策略为 **`{benchmark_return:.2f}`%**，RSI 策略为 **`{strategy_return:.2f}`%**。两者的夏普比率分别为 **`{benchmark_results['sharpe']:.2f}`** 和 **`{results['sharpe']:.2f}`**，最大回撤分别为 **-`{benchmark_results['max_drawdown_pct']:.2f}`%** 和 **-`{results['max_drawdown_pct']:.2f}`%**。这只是对两种策略样本内市场敞口表现的比较，不能据此断定哪种规则在样本外会占优。
display(
    Markdown(
        f"**{return_leader}** leads total return in this sample: **{benchmark_return:.2f}%** "
        f"for buy-and-hold versus **{strategy_return:.2f}%** for RSI. Their Sharpe ratios are "
        f"**{benchmark_results['sharpe']:.2f}** and **{results['sharpe']:.2f}**; maximum "
        f"drawdowns are **-{benchmark_results['max_drawdown_pct']:.2f}%** and "
        f"**-{results['max_drawdown_pct']:.2f}%**, respectively. This is an in-sample exposure "
        "comparison, not evidence that either rule will dominate out of sample."
    )
)

# %%
benchmark_ec = benchmark_results.equity
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=ec.timestamps,
        y=ec.values,
        name="RSI Strategy",
        line=dict(color=COLORS["blue"]),
    )
)
fig.add_trace(
    go.Scatter(
        x=benchmark_ec.timestamps,
        y=benchmark_ec.values,
        name="Buy & Hold",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)
# 显示文字：日期
# 显示文字：投资组合价值（USDT，对数刻度）
fig.update_layout(
    title=(
        "Portfolio value, RSI rule against buy-and-hold on one protocol"
        "<br><sup>Portfolio value; same engine, allocation, next-open fills, and costs</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio Value (USDT, log scale)",
    yaxis_type="log",
    yaxis_tickformat="~s",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    hovermode="x unified",
)
# 显示文字：图中以对数刻度显示投资组合价值，深蓝色实线代表 RSI 规则，灰色虚线代表买入并持有策略。两者使用相同的初始资金、引擎和配置比例，均在下一次开盘时成交，成本设置也相同，因此唯一的区别是入场和出场规则。使用对数刻度后，无论各序列当前的数值是多少，相同比例的变动在图上都对应相同的距离，因此可以在同一幅图中比较两条量级不同的曲线。
show_plotly_with_alt(
    fig,
    (
        "Portfolio value for the RSI rule in solid navy and buy-and-hold in dashed grey, on a "
        "logarithmic axis. Both are run through the same engine with the same allocation, the "
        "same next-open fills and the same costs, from the same starting capital, so the only "
        "difference between them is the entry and exit rule. The axis is logarithmic so that "
        "equal proportional moves are equal distances on the page whatever each series' "
        "level, which is what lets two curves of different magnitude share a panel."
    ),
)

# %% [markdown]
# <a id="9-mfemae-analysis"></a>
#
# ## 9. MFE/MAE 分析
#
# 最大有利变动（MFE）和最大不利变动（MAE）反映每笔已平仓交易
# 从入场到出场的收益率变化路径。下列全样本水平用于事后诊断：
# 它们直接取自被分析的这批交易，
# 因此不能作为止损或止盈建议。

# %%
mfe_analyzer = MAEMFEAnalyzer(closed_trades)
levels = mfe_analyzer.optimal_exit_levels()
excursion_df = trades_df.with_row_index("trade_id", offset=1)

# %% [markdown]
# 柱形表示每笔交易持仓期间按市价计算的最高和最低收益率，菱形表示
# 最终实现的收益率。图中将不利变动画在零线下方。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=excursion_df["trade_id"],
        y=excursion_df["mfe"] * 100,
        name="Maximum favorable excursion",
        marker_color=COLORS["positive"],
    )
)
fig.add_trace(
    go.Bar(
        x=excursion_df["trade_id"],
        y=excursion_df["mae"] * 100,
        name="Maximum adverse excursion",
        marker_color=COLORS["negative"],
    )
)
fig.add_trace(
    go.Scatter(
        x=excursion_df["trade_id"],
        y=excursion_df["pnl_percent"] * 100,
        name="Realized return",
        mode="markers",
        marker=dict(color=COLORS["blue"], size=8, symbol="diamond"),
    )
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=1)
# 显示文字：已平仓交易编号
# 显示文字：相对入场时的收益率（%）
fig.update_layout(
    title=(
        "Favorable and adverse excursion against realized return, by closed trade"
        "<br><sup>Closed RSI round trips; full-sample retrospective diagnostic</sup>"
    ),
    xaxis_title="Closed Trade Number",
    yaxis_title="Return from Entry (%)",
    barmode="relative",
    height=450,
)
# 显示文字：柱状图按平仓顺序展示已完成的往返交易，每笔交易对应一对柱形：零线上方为最大有利变动，下方为最大不利变动，菱形标出已实现收益率。两项变动分别对应持仓期间最高和最低的未实现收益率，因此菱形位于这对柱形所界定的范围内。这样可以区分交易在持仓期间的表现和最终平仓时的结果。
show_plotly_with_alt(
    fig,
    (
        "Bar chart over the closed round trips, one pair of bars per trade in the order they "
        "closed: maximum favorable excursion above zero, maximum adverse excursion below, "
        "with the realized return marked as a diamond. The two excursions are the best and "
        "worst unrealized returns reached while the trade was open, so each pair brackets the "
        "diamond between them. Drawn to separate what a trade did while it was open from what "
        "it settled at."
    ),
)

# %%
# 显示文字：已平仓交易的 **MFE 与 |MAE| 的优势比为 `{mfe_analyzer.edge_ratio:.2f}`**。分析器给出的全样本百分位参考值，不利变动为 **`{levels['stop_loss']:.2%}`**，有利变动为 **`{levels['take_profit']:.2%}`**，后者与前者绝对值之比为 **`{levels['risk_reward']:.2f}`**。这些水平须经单独验证后才能纳入交易规则。
display(
    Markdown(
        f"The closed trades have an **{mfe_analyzer.edge_ratio:.2f} MFE-to-|MAE| edge ratio**. "
        f"The analyzer's full-sample percentile references are **{levels['stop_loss']:.2%}** for "
        f"adverse excursion and **{levels['take_profit']:.2%}** for favorable excursion, with a "
        f"**{levels['risk_reward']:.2f}** ratio. These levels require separate validation before "
        "they can enter a trading rule."
    )
)

# %% [markdown]
# <a id="10-relating-the-event-driven-and-vectorized-implementations"></a>
#
# ## 10. 事件驱动实现与向量化实现的对照
#
# 笔记本 03 与本笔记本现在采用相同的 BTC 输入数据、UTC 日聚合方式和简单滚动 RSI，
# 都在前一根 K 线收盘时决策、下一根 K 线开盘时成交，均允许交易非整数单位，
# 并按百分比计入成本。两种实现特意保留了一个仓位计算上的差别：
#
# - **VectorBT** 按成交行对应的开盘价，将仓位比例换算为交易数量。
# - **ml4t-backtest** 在作出决策的收盘时点，将同一个信号目标权重换算为交易数量，
#   把该数量的订单加入队列，并在下一次开盘时成交。因此，隔夜跳空会使成交时的实际权重
#   偏离目标。
#
# 仅凭主要绩效指标的差异无法确定原因。笔记本 06 通过专门的一致性检验协议
# 分离各项引擎约定的影响，避免事后为剩余差距归因。

# %% [markdown]
# **执行方式：VectorBT 与 ml4t-backtest 的比较。**
#
# | 比较维度              | VectorBT（笔记本 03）     | ml4t-backtest（笔记本 04）    |
# |---------------------|----------------------|--------------------------|
# | 执行模型     | 向量化           | 事件驱动             |
# | 订单表示方式 | 带时间戳的信号 | 待成交订单对象    |
# | 持仓状态      | 通过投资组合模拟体现 | 经纪商显式维护状态    |
# | 参数分析  | 直接使用数组分析 | 多次按时间顺序运行回测 |
# | 交易路径记录  | 投资组合记录    | 每笔交易的状态及有利和不利变动 |

# %% [markdown]
# <a id="see-also"></a>
#
# ## 另请参阅
#
# - **`03_single_asset_vectorbt`** 以数组表示投资组合，实现相同的 RSI 规则。
# - **`06_framework_parity`** 通过专门的一致性检验协议对齐引擎约定。
# - **`09_performance_reporting`** 在回测结果的基础上生成诊断报告。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 以下总结根据本次运行生成，确保对结果的陈述与笔记本的实际执行结果
# 保持一致。

# %%
display(
    Markdown(
        f"""
### 1. Sequential state is the reason to use the event loop

`DataFeed`, `Strategy`, `Engine`, and `Broker` make decisions, pending orders, fills, cash, and
positions explicit. That visibility supports path-dependent logic, but does not make unspecified
assumptions realistic.

### 2. Event ordering is part of the strategy definition

The {RSI_PERIOD}-day close-derived RSI is observed after the UTC day closes. `NEXT_BAR` then fills
the queued fractional order at the next open. The target weight is converted to units at signal
time, so an overnight gap can move the realized fill-time weight.

### 3. Accounting should reconcile independently

The run completes **{len(closed_trades)} closed round trips**. Reference-price P&L less modeled
slippage and commission reconciles to closed-trade net P&L within the asserted tolerance.

### 4. Benchmarks and diagnostics need the same protocol boundary

**{return_leader}** leads this matched in-sample comparison. MFE/MAE levels describe the observed
trade paths; they are not validated exit rules.

**Next:** `06_framework_parity` isolates engine semantics, and `09_performance_reporting` builds the
reporting layer described in Chapter 16, Sections 16.3-16.5.
"""
    )
)
