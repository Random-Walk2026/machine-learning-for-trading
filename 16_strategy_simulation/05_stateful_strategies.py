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
# <a id="stateful-strategy-patterns"></a>
#
# # 有状态策略模式
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本展示在什么情况下，顺序回测最能清楚地表达交易策略。
# 本章所说的“向量化”，是指用预先计算并对齐的数组来表达策略，例如信号、排名、目标权重或成本估计值。
# “顺序”是指逐根 K 线评估策略，并在相邻步骤之间保留可变状态，例如头寸、已实现盈亏、账户净值或待成交订单。
#
# 许多策略用两种方式都能实现。如果可以事先完整定义交易协议，基于数组的方法就很有吸引力，因为它速度快，也很容易通过广播运算遍历参数网格，代价是需要在内存中存放较大的中间对象。当后续决策依赖先前的执行结果，或依赖难以用固定矩阵表示的经纪商端状态时，顺序引擎就能体现其价值。
#
# 这种差异也体现在策略的描述方式上。交易本身就是一个循环：观察市场、更新状态、决策、执行，然后重复。基于数组的回测把这个循环压缩为对齐的矩阵。这样既提高了速度，也便于大范围扫描参数，但逻辑随之变得更抽象。如果没有明确写出时序、成交规则或状态转换，错误也可能更难发现。顺序回测更接近向交易员描述策略的方式，也更接近策略在实盘系统中的实现方式。
#
# <a id="the-core-distinction"></a>
#
# ## 核心区别
#
# 基于数组：根据已观测的数据和预定规则计算 `signals[t]`、`weights[t]` 或 `orders[t]`，然后更新投资组合。
#
# 顺序执行：根据已观测的数据和不断变化的状态更新 `action[t]`，例如 `action[t] = g(data[0:t], positions[t-1], fills[0:t-1], equity[t-1])`。
#
# 本笔记本使用 `ml4t-backtest` 实现顺序模拟。这些示例旨在说明显式维护状态在何时有用，并不意味着其他框架无法复现同一交易协议。
#
# <a id="three-patterns-demonstrated"></a>
#
# ## 本笔记本演示的三种模式
#
# | 模式 | 为什么适合在顺序模拟中维护状态 |
# |---------|---------------------------------------|
# | **自适应凯利仓位管理** | 仓位大小取决于已实现的交易结果，因此需要递归更新，难以用固定权重矩阵表示 |
# | **配对交易** | 两条交易腿共用现金和保证金，成交也须相互协调，显式维护状态更容易理清这些关系 |
# | **回撤熔断机制** | 风险敞口随实际净值路径变化，因此后续操作取决于投资组合此前的变化过程 |
#
# **学习目标：**
# 1. 区分基于数组的回测与有状态的顺序模拟。
# 2. 实现交易规则依赖先前成交、头寸或净值的策略。
# 3. 判断顺序模拟带来的额外灵活性何时值得付出相应代价。
#
# **本书对应章节：** 第 16 章第 16.3 节讨论事件驱动模拟何时最能清楚地表达交易策略。
#
# **预备知识：** 参阅 [`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb)，了解 `ml4t-backtest` API（Engine、Strategy、DataFeed）。
#
# **库参考文档：** 参阅[有状态策略](https://github.com/stefan-jansen/ml4t-backtest/blob/main/docs/user-guide/stateful-strategies.md)
# 指南，了解全部五类模式及经纪商状态 API。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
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
from ml4t.backtest.config import ShareType
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格之后注入覆盖值
N_BARS = 500
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="data-real-etf-bars-from-load_etfs"></a>
#
# ## 数据：来自 `load_etfs` 的真实 ETF K 线
#
# 每种模式都使用一段真实的 ETF 行情，所选时段能检验该模式依赖状态的行为。数据获取方式与第 16 章其他笔记本相同（`load_etfs` 返回本书所用标的的日频 OHLCV 数据）。下文各节按需加载这三个时间窗口。


# %%
def _load_single_window(symbol: str, start: str, n_bars: int) -> pl.DataFrame:
    # 中文说明
    # 从 ``start`` 起，加载 ``symbol`` 的前 ``n_bars`` 根 OHLCV 日 K 线。
    #
    # 返回纵向堆叠的 Polars DataFrame，字段结构符合 ``DataFeed`` 要求的 timestamp/symbol/OHLCV 格式（timestamp 使用 datetime 类型，以兼容引擎）。
    """Load the first ``n_bars`` daily OHLCV bars for ``symbol`` from ``start``.

    Returns a stacked Polars DataFrame with the timestamp/symbol/OHLCV schema
    expected by ``DataFeed`` (datetime-typed timestamp for engine compatibility).
    """
    df = (
        load_etfs()
        .filter((pl.col("symbol") == symbol) & (pl.col("timestamp") >= pl.lit(start).str.to_date()))
        .sort("timestamp")
        .head(n_bars)
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    )
    if df.height < n_bars:
        raise ValueError(
            f"load_etfs returned {df.height} bars for {symbol} from {start}; need {n_bars}"
        )
    result = df.select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    assert result.n_unique(["symbol", "timestamp"]) == len(result)
    assert result["symbol"].unique().to_list() == [symbol]
    return result


# %% [markdown]
# 配对交易需要另一个加载函数，先只保留两个标的都有数据的时间戳，再截取共同窗口。


# %%
def _load_pair_window(symbol_a: str, symbol_b: str, start: str, n_bars: int) -> pl.DataFrame:
    # 中文说明
    # 加载两个标的对齐后的日频 OHLCV 数据，仅保留共同时间戳。
    #
    # 两条交易腿都只取前 ``n_bars`` 个共同交易日。
    """Load aligned daily OHLCV for two symbols, restricted to common timestamps.

    Both legs are truncated to the first ``n_bars`` shared trading days.
    """
    raw = (
        load_etfs()
        .filter(
            pl.col("symbol").is_in([symbol_a, symbol_b])
            & (pl.col("timestamp") >= pl.lit(start).str.to_date())
        )
        .sort(["timestamp", "symbol"])
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    )
    # 按时间戳对两条交易腿做内连接，使面板数据逐根 K 线对齐。
    counts = raw.group_by("timestamp").len()
    shared = counts.filter(pl.col("len") == 2)["timestamp"]
    panel = raw.join(
        counts.filter(pl.col("len") == 2).select("timestamp"), on="timestamp", how="semi"
    ).sort(["timestamp", "symbol"])
    # 两条交易腿都有数据的前 n_bars 个时间戳。
    shared_sorted = sorted(shared.to_list())[:n_bars]
    if len(shared_sorted) < n_bars:
        raise ValueError(
            f"Only {len(shared_sorted)} aligned bars for {symbol_a}/{symbol_b} "
            f"from {start}; need {n_bars}"
        )
    result = panel.filter(pl.col("timestamp").is_in(shared_sorted)).select(
        ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    )
    assert result.n_unique(["symbol", "timestamp"]) == len(result)
    assert sorted(result["symbol"].unique().to_list()) == sorted([symbol_a, symbol_b])
    assert result.group_by("symbol").len()["len"].unique().to_list() == [n_bars]
    return result


# %% [markdown]
# <a id="signal-generator"></a>
#
# ### 信号生成器
#
# 为已加载的价格数据生成动量信号、随机信号或正负交替信号。


# %%
def make_signals(
    prices: pl.DataFrame,
    signal_fn: str = "momentum",
    lookback: int = 20,
    seed: int = 42,
) -> pl.DataFrame:
    # 中文说明
    # 生成动量信号、使用指定种子的随机信号或正负交替信号。
    """Generate momentum, seeded random, or alternating signals."""
    parts = []
    for asset in prices["symbol"].unique().to_list():
        asset_df = prices.filter(pl.col("symbol") == asset).sort("timestamp")
        close = asset_df["close"]

        if signal_fn == "momentum":
            signal = (close / close.shift(lookback) - 1).fill_null(0.0)
        elif signal_fn == "random":
            asset_seed = seed + sum(ord(c) for c in asset)
            signal = pl.Series(np.random.default_rng(asset_seed).uniform(-1, 1, len(close)))
        elif signal_fn == "alternating":
            vals = np.zeros(len(close))
            for i in range(len(close)):
                vals[i] = 1.0 if (i // lookback) % 2 == 0 else -1.0
            signal = pl.Series(vals)
        else:
            raise ValueError(f"Unknown signal_fn: {signal_fn}")

        parts.append(
            pl.DataFrame(
                {
                    "timestamp": asset_df["timestamp"],
                    "symbol": asset_df["symbol"],
                    "signal": signal,
                }
            )
        )

    return pl.concat(parts).sort(["timestamp", "symbol"])


# %% [markdown]
# <a id="pattern-1-adaptive-kelly-sizing-feedback-loop"></a>
#
# ## 模式 1：自适应凯利仓位管理（反馈循环）
#
# **基本思路**：每次入场时，根据此前交易的实际胜率和盈亏比调整仓位。反馈循环如下：
#
# ```
# position_size → P&L → Kelly_fraction → next_position_size
# ```
#
# **为什么难以用固定矩阵表示**：第 N 根 K 线上的凯利比例取决于第 0..N-1 根 K 线上的交易结果，而这些结果本身又受先前凯利仓位的影响。这条规则天然具有递归性。可以用代码实现这种递归，但无法用一个预先计算好的信号矩阵来表达它。
#
# <a id="kelly-formula"></a>
#
# ### 凯利公式
#
# 凯利准则给出应投入风险头寸的最优资金比例：
#
# $$f^* = W - \frac{1 - W}{R}$$
#
# 其中 $W$ = 胜率，$R$ = 平均盈利额 / 平均亏损额。
# 为控制风险，我们采用**半凯利**，即取公式所得比例的一半。


# %% [markdown]
# 仓位计算函数只读取当前决策时点能从经纪商端获取的已实现盈亏记录。在盈利和亏损交易尚不足以支持按半凯利公式更新仓位时，函数一直返回基础目标仓位。


# %%
def _kelly_size(self, broker, asset):
    # 中文说明
    # 根据此前已平仓交易的结果，计算设有上下限的半凯利目标仓位。
    """Compute a bounded half-Kelly target from prior realized trades."""
    stats = broker.get_asset_stats(asset)
    if stats.total_trades < self.min_trades:
        return self.base_size

    wins = [pnl for pnl in stats.recent_pnls if pnl > 0]
    losses = [pnl for pnl in stats.recent_pnls if pnl <= 0]
    if not wins or not losses:
        return self.base_size

    avg_win = sum(wins) / len(wins)
    avg_loss = abs(sum(losses) / len(losses))
    if avg_loss == 0:
        return self.max_size

    payoff_ratio = avg_win / avg_loss
    full_kelly = stats.recent_win_rate - (1 - stats.recent_win_rate) / payoff_ratio
    fractional_kelly = max(0.0, full_kelly) * self.kelly_fraction
    return max(self.min_size, min(self.max_size, fractional_kelly))


# %% [markdown]
# 事件回调在每次决定入场时记录目标仓位并提交订单，订单在下一根 K 线上执行。出场也遵循相同的延迟执行约定。


# %%
def _kelly_on_data(self, timestamp, data, context, broker):
    for asset, bar in data.items():
        signals = bar.get("signals", {})
        signal = signals.get(self.signal_column, 0) if signals else 0
        signal = 0 if signal is None else signal
        if bar.get("close", 0) <= 0:
            continue

        position = broker.get_position(asset)
        if position is None and signal > self.entry_threshold:
            size_fraction = self._kelly_size(broker, asset)
            self.size_history.append(size_fraction)
            self.entry_times.append(timestamp)
            broker.order_target_percent(asset, size_fraction)
        elif position is not None and signal < self.exit_threshold:
            broker.close_position(asset)


# %% [markdown]
# 策略对象保存持续更新的历史记录，各步操作由上面两个简短的辅助函数完成。


# %%
class AdaptiveKellySizingStrategy(Strategy):
    # 中文说明
    # 仓位大小随实际胜率和盈亏比调整。
    """Position size adapts based on realized win rate and payoff ratio."""

    _kelly_size = _kelly_size
    on_data = _kelly_on_data

    def __init__(
        self,
        signal_column: str = "signal",
        entry_threshold: float = 0.01,
        exit_threshold: float = -0.01,
        base_size: float = 0.10,
        min_size: float = 0.02,
        max_size: float = 0.25,
        kelly_fraction: float = 0.5,
        min_trades: int = 5,
    ):
        self.signal_column = signal_column
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.base_size = base_size
        self.min_size = min_size
        self.max_size = max_size
        self.kelly_fraction = kelly_fraction
        self.min_trades = min_trades
        self.size_history: list[float] = []
        self.entry_times: list[datetime] = []


# %% [markdown]
# <a id="run-kelly-strategy"></a>
#
# ### 运行凯利策略
#
# 我们使用 2018-01 至 2019-12 的 QQQ 日 K 线（500 个交易日）。该窗口涵盖 2018 年第四季度的市场调整和随后 2019 年的复苏，实际胜率和盈亏比的变化足以让凯利反馈循环发挥作用。

# %%
prices = _load_single_window(symbol="QQQ", start="2018-01-01", n_bars=N_BARS)
signals = make_signals(prices, signal_fn="momentum", lookback=20, seed=SEED)
KELLY_SYMBOL = "QQQ"

config = BacktestConfig(
    initial_cash=100_000,
    commission_rate=0.001,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
    share_type=ShareType.FRACTIONAL,
    calendar="NYSE",
)

# 凯利策略
kelly_strategy = AdaptiveKellySizingStrategy(
    entry_threshold=0.02,
    exit_threshold=-0.01,
    base_size=0.10,
    min_size=0.02,
    max_size=0.25,
    kelly_fraction=0.5,
    min_trades=3,
)

feed = DataFeed(prices_df=prices, signals_df=signals)
engine = Engine(feed=feed, strategy=kelly_strategy, config=config)
kelly_result = engine.run()

# %% [markdown]
# **自适应凯利仓位管理——回测摘要：**

# %%
m = kelly_result.metrics
pl.DataFrame(
    {
        "metric": [
            "Total return (%)",
            "Sharpe ratio",
            "Max drawdown (%)",
            "Total trades",
            "Win rate (%)",
        ],
        "value": [
            float(m["total_return_pct"]),
            float(m["sharpe"]),
            float(m["max_drawdown_pct"]),
            float(m["num_trades"]),
            float(m.get("win_rate", 0) * 100),
        ],
    }
)

# %% [markdown]
# 下方输出给出信号产生时目标仓位比例的实际取值范围。由此可以区分反馈循环确实起作用的策略，以及虽有自适应代码却从未触发调整的策略。

# %% [markdown]
# <a id="visualize-position-size-adaptation"></a>
#
# ### 绘制仓位调整过程
#
# 重点观察仓位如何随时间变化：策略根据自身交易结果不断调整仓位。

# %%
if kelly_strategy.size_history:
    trade_numbers = np.arange(1, len(kelly_strategy.size_history) + 1)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trade_numbers,
            y=kelly_strategy.size_history,
            mode="lines+markers",
            name="Adaptive target",
            line=dict(color=COLORS["blue"]),
            marker=dict(size=4),
        )
    )
    fig.add_hline(
        y=kelly_strategy.base_size,
        line_dash="dash",
        line_color=COLORS["neutral"],
        annotation_text=f"Base target ({kelly_strategy.base_size:.0%})",
    )
    # 显示文字：交易序号
    # 显示文字：目标仓位占净值的比例
    fig.update_layout(
        title=(
            "Kelly target fraction of equity, by entry"
            "<br><sup>QQQ, signal-time target fraction by entry; full teaching sample</sup>"
        ),
        xaxis_title="Trade Number",
        yaxis_title="Target Fraction of Equity",
        height=400,
    )
    # 这里只统计开头连续采用基础目标的次数，并非总次数，因为函数之后仍可能再次返回基础目标。
    # 显示文字：折线图按交易序号展示凯利目标仓位占净值的比例。每个点代表一次入场，按交易发生顺序排列，水平虚线标出设定的基础目标仓位。在已平仓交易足以估计胜率和盈亏比，且其中既有盈利也有亏损之前，仓位计算函数一直返回基础目标。满足这些条件后，仓位比例由凯利公式确定。横轴采用交易序号而非日期，因为仓位是随交易事件调整的，并不按日历调整。
    show_plotly_with_alt(
        fig,
        (
            "Line chart of the Kelly target fraction of equity against trade number, one point per "
            "entry in the order the trades were taken, with a dashed horizontal line at the "
            "configured base target. The sizing helper returns the base target until enough "
            "trades have closed to estimate a win rate and a payoff ratio, and until the closed "
            "trades include both a win and a loss; past that point the Kelly formula sets the "
            "fraction. Drawn against trade number rather than date because the sizing changes on "
            "trade events, not on the calendar."
        ),
    )

# %%
kelly_size_min = min(kelly_strategy.size_history)
kelly_size_max = max(kelly_strategy.size_history)
kelly_size_mean = float(np.mean(kelly_strategy.size_history))
kelly_adapted_entries = sum(
    not np.isclose(size, kelly_strategy.base_size) for size in kelly_strategy.size_history
)
# 显示文字：规则调整了目标仓位的入场订单有 **`{kelly_adapted_entries}` 笔，共提交 `{len(kelly_strategy.size_history)}` 笔**。目标仓位介于 **`{kelly_size_min:.1%}` 至 `{kelly_size_max:.1%}`** 之间，平均为 **`{kelly_size_mean:.1%}`**，基础仓位为 `{kelly_strategy.base_size:.0%}`。
display(
    Markdown(
        f"The rule changes its target on **{kelly_adapted_entries} of "
        f"{len(kelly_strategy.size_history)} entry submissions**. Targets range from "
        f"**{kelly_size_min:.1%} to {kelly_size_max:.1%}** and average "
        f"**{kelly_size_mean:.1%}**, compared with the {kelly_strategy.base_size:.0%} base."
    )
)

# %% [markdown]
# <a id="compare-to-fixed-size-baseline"></a>
#
# ### 与固定仓位基准比较
#
# 为观察自适应仓位管理的影响，使用相同信号，以固定的基础仓位比例运行回测。


# %%
class FixedSizeStrategy(Strategy):
    # 中文说明
    # 基准策略：始终使用固定仓位（不做自适应调整）。
    """Baseline: always uses fixed position size (no adaptation)."""

    def __init__(self, size=0.10, entry_threshold=0.02, exit_threshold=-0.01):
        self.size = size
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def on_data(self, timestamp, data, context, broker):
        for asset, bar in data.items():
            signals = bar.get("signals", {})
            signal = signals.get("signal", 0) if signals else 0
            if signal is None:
                signal = 0
            price = bar.get("close", 0)
            if price <= 0:
                continue

            position = broker.get_position(asset)
            if position is None and signal > self.entry_threshold:
                broker.order_target_percent(asset, self.size)
            elif position is not None and signal < self.exit_threshold:
                broker.close_position(asset)


fixed_strategy = FixedSizeStrategy(size=0.10, entry_threshold=0.02, exit_threshold=-0.01)
feed_fixed = DataFeed(prices_df=prices, signals_df=signals)
engine_fixed = Engine(feed=feed_fixed, strategy=fixed_strategy, config=config)
fixed_result = engine_fixed.run()

# %% [markdown]
# **自适应凯利仓位与固定仓位基准对比**——信号相同，仓位规则不同：

# %%
fm = fixed_result.metrics
pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Total trades"],
        "adaptive_kelly": [
            float(m["total_return_pct"]),
            float(m["sharpe"]),
            float(m["max_drawdown_pct"]),
            float(m["num_trades"]),
        ],
        "fixed_10pct": [
            float(fm["total_return_pct"]),
            float(fm["sharpe"]),
            float(fm["max_drawdown_pct"]),
            float(fm["num_trades"]),
        ],
    }
)

# %%
kelly_return = float(m["total_return_pct"])
fixed_return = float(fm["total_return_pct"])
kelly_trades = int(m["num_trades"])
fixed_trades = int(fm["num_trades"])
assert kelly_trades == fixed_trades
kelly_leader = "Adaptive Kelly" if kelly_return > fixed_return else "Fixed 10% sizing"
# 显示文字：**`{kelly_leader}`** 的全样本收益率更高：自适应仓位规则的收益率为 **`{kelly_return:.2f}`%**，固定仓位规则为 **`{fixed_return:.2f}`%**。两者使用相同信号，并且都完成了 **`{kelly_trades}` 笔已平仓交易**，因此这项比较可以单独衡量递归仓位决策在本样本中的影响。
display(
    Markdown(
        f"**{kelly_leader}** has the higher full-sample return: "
        f"**{kelly_return:.2f}%** for adaptive sizing versus **{fixed_return:.2f}%** for the "
        f"fixed rule. Both use the same signals and complete **{kelly_trades} closed "
        "trades**, so the comparison isolates the recursive sizing decisions in this sample."
    )
)

# %% [markdown]
# **主要观察**：两种策略接收相同的入场和出场信号，但凯利策略会根据已实现的交易结果更新风险敞口。连续亏损后，它会缩小仓位；连续盈利后，它可以重新扩大仓位。这种递归状态更新在顺序引擎中很容易实现，却难以用静态数组运算表达。

# %% [markdown]
# <a id="pattern-2-pairs-trading-contingent-multi-leg-execution"></a>
#
# ## 模式 2：配对交易（按成交情况分步执行多条交易腿）
#
# **基本思路**：交易两种相关资产之间的价差，分阶段建立配对头寸。策略先建立先行腿，等到观察到实际成交后，再按实际成交的名义金额确定对冲仓位，而非按理想化的目标权重计算。
#
# **为什么难以用固定矩阵表示**：价差信号很容易预先计算，但后续交易管理取决于执行情况。对冲仓位取决于先行腿的实际成交数量和入场价格，而两者都是模拟的输出。如果无法迅速建立对冲，就应平掉先行腿，不能将它当作一笔有效的独立交易。
#
# <a id="spread-trading-logic"></a>
#
# ### 价差交易逻辑
#
# 1. 计算价格比 B/A 的滚动 z 分数
# 2. 高于入场阈值时，先做多 A，再做空 B 对冲
# 3. 低于负的入场阈值时，先做多 B，再做空 A 对冲
# 4. 按先行腿的实际成交情况确定对冲仓位，而非按预定目标计算
# 5. 当 z 分数进入出场区间，或无法完成对冲时，平掉配对头寸


# %% [markdown]
# 这些简短的状态辅助函数将先行腿入场、对冲仓位计算和状态重置分别写成清晰可见的状态转换。


# %%
def _reset_pair_state(self) -> None:
    self.pair_status = "flat"
    self.lead_asset = None
    self.hedge_asset = None
    self.pending_bars = 0


# %%
def _start_pair(self, long_asset: str, short_asset: str, long_price: float, broker) -> None:
    shares = broker.get_account_value() * self.position_size / long_price
    if shares <= 0:
        return
    broker.submit_order(long_asset, shares)
    self.lead_asset = long_asset
    self.hedge_asset = short_asset
    self.pair_status = "waiting_for_lead_fill"
    self.pending_bars = 0


# %%
def _submit_hedge(self, short_price: float, broker) -> None:
    if self.lead_asset is None or self.hedge_asset is None:
        return
    lead_position = broker.get_position(self.lead_asset)
    if lead_position is None or lead_position.quantity <= 0:
        return

    realized_notional = abs(lead_position.quantity) * lead_position.entry_price
    hedge_shares = realized_notional / short_price
    if hedge_shares <= 0:
        return
    broker.submit_order(self.hedge_asset, -hedge_shares)
    self.pair_status = "waiting_for_hedge_fill"
    self.pending_bars = 0


# %% [markdown]
# z 分数仅使用截至当前收盘时回看窗口内的历史价格比。


# %%
def _compute_pair_zscore(self):
    if len(self.price_history_a) < self.lookback:
        return None
    ratios = [
        b / a
        for a, b in zip(
            self.price_history_a[-self.lookback :],
            self.price_history_b[-self.lookback :],
            strict=False,
        )
        if a > 0
    ]
    if len(ratios) < 2:
        return None
    mean_ratio = sum(ratios) / len(ratios)
    variance = sum((ratio - mean_ratio) ** 2 for ratio in ratios) / (len(ratios) - 1)
    standard_deviation = variance**0.5
    if standard_deviation == 0:
        return None
    current_ratio = self.price_history_b[-1] / self.price_history_a[-1]
    return (current_ratio - mean_ratio) / standard_deviation


# %% [markdown]
# 在等待成交的状态下，策略先检查实际持仓，再决定继续建立配对头寸还是将其平仓。返回 `True` 告知事件回调，当前 K 线已由该状态处理完毕。


# %%
def _handle_pending_pair(self, price_a: float, price_b: float, broker) -> bool:
    lead_position = broker.get_position(self.lead_asset) if self.lead_asset else None
    hedge_position = broker.get_position(self.hedge_asset) if self.hedge_asset else None
    if self.pair_status == "waiting_for_lead_fill":
        if lead_position is not None and lead_position.quantity > 0:
            hedge_price = price_b if self.hedge_asset == self.asset_b else price_a
            self._submit_hedge(hedge_price, broker)
        else:
            self.pending_bars += 1
            if self.pending_bars > 1:
                self._reset_pair_state()
        return True

    if self.pair_status != "waiting_for_hedge_fill":
        return False
    if lead_position is not None and hedge_position is not None and hedge_position.quantity < 0:
        self.pair_status = "paired"
        self.pending_bars = 0
        self.pairs_established += 1
    else:
        self.pending_bars += 1
        if self.pending_bars > 1:
            if self.lead_asset is not None:
                broker.close_position(self.lead_asset)
            self.failed_hedges += 1
            self._reset_pair_state()
    return True


# %% [markdown]
# 只有在待成交订单的处理结束后，空仓和已配对状态才会根据回看窗口的 z 分数作出响应。


# %%
def _update_pair_position(self, zscore: float, price_a: float, price_b: float, broker) -> None:
    if self.pair_status == "flat":
        if zscore > self.entry_zscore:
            self._start_pair(self.asset_a, self.asset_b, price_a, broker)
        elif zscore < -self.entry_zscore:
            self._start_pair(self.asset_b, self.asset_a, price_b, broker)
    elif self.pair_status == "paired" and abs(zscore) < self.exit_zscore:
        broker.close_position(self.asset_a)
        broker.close_position(self.asset_b)
        self.pairs_exited += 1
        self._reset_pair_state()


# %% [markdown]
# 事件回调将读取行情、处理待成交状态转换和根据 z 分数决策合并为状态机的一个简短步骤。


# %%
def _pairs_on_data(self, timestamp, data, context, broker):
    bar_a = data.get(self.asset_a)
    bar_b = data.get(self.asset_b)
    if bar_a is None or bar_b is None:
        return
    price_a, price_b = bar_a.get("close", 0), bar_b.get("close", 0)
    if price_a <= 0 or price_b <= 0:
        return

    self.price_history_a.append(price_a)
    self.price_history_b.append(price_b)
    zscore = self._compute_zscore()
    self.zscore_history.append(0.0 if zscore is None else zscore)
    if zscore is None:
        self.status_history.append(self.pair_status)
        return

    if not self._handle_pending_pair(price_a, price_b, broker):
        self._update_pair_position(zscore, price_a, price_b, broker)
    self.status_history.append(self.pair_status)


# %% [markdown]
# 策略自身维护可变状态，并绑定上述状态转换辅助函数。


# %%
class PairsTradingStrategy(Strategy):
    # 中文说明
    # 通过维护状态、分阶段建立配对头寸来交易价差。
    """Trade a spread using staged, stateful pair entry."""

    _reset_pair_state = _reset_pair_state
    _start_pair = _start_pair
    _submit_hedge = _submit_hedge
    _compute_zscore = _compute_pair_zscore
    _handle_pending_pair = _handle_pending_pair
    _update_pair_position = _update_pair_position
    on_data = _pairs_on_data

    def __init__(
        self,
        asset_a: str = "XLF",
        asset_b: str = "KRE",
        lookback: int = 20,
        entry_zscore: float = 2.0,
        exit_zscore: float = 0.5,
        position_size: float = 0.10,
    ):
        self.asset_a, self.asset_b = asset_a, asset_b
        self.lookback, self.entry_zscore = lookback, entry_zscore
        self.exit_zscore, self.position_size = exit_zscore, position_size
        self.price_history_a: list[float] = []
        self.price_history_b: list[float] = []
        self.pair_status: str = "flat"
        self.lead_asset: str | None = None
        self.hedge_asset: str | None = None
        self.pending_bars = self.failed_hedges = 0
        self.pairs_established = self.pairs_exited = 0
        self.zscore_history: list[float] = []
        self.status_history: list[str] = []


# %% [markdown]
# <a id="load-a-correlated-etf-pair"></a>
#
# ### 加载一对走势相关的 ETF
#
# 金融板块 ETF（XLF）与地区性银行 ETF（KRE）通常走势同步，但在地区性银行承压时，两者的价格比会大幅偏离常态，最突出的例子是 2023 年 3 月硅谷银行倒闭。平时紧密联动、价差却不时急剧扩大的行情，正适合检验分阶段入场机制。整股交易约束迫使策略根据先行腿的实际成交来确定对冲腿仓位，而不能照搬允许零碎股的理想目标。


# %%
pair_prices = _load_pair_window(symbol_a="XLF", symbol_b="KRE", start="2022-01-01", n_bars=N_BARS)
PAIR_A, PAIR_B = "XLF", "KRE"
pair_close = pair_prices.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
pair_return_corr = pair_close.select(
    pl.corr(pl.col(PAIR_A).pct_change(), pl.col(PAIR_B).pct_change())
).item()

pair_config = BacktestConfig(
    initial_cash=100_000,
    allow_short_selling=True,
    commission_rate=0.001,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
    share_type=ShareType.INTEGER,
    calendar="NYSE",
)

pairs_strategy = PairsTradingStrategy(
    asset_a=PAIR_A,
    asset_b=PAIR_B,
    lookback=20,
    entry_zscore=2.0,
    exit_zscore=0.5,
    position_size=0.15,
)

feed = DataFeed(prices_df=pair_prices)
engine = Engine(feed=feed, strategy=pairs_strategy, config=pair_config)
pairs_result = engine.run()

# %% [markdown]
# **配对交易——回测摘要：**

# %%
pm = pairs_result.metrics
pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Total trades"],
        "value": [
            float(pm["total_return_pct"]),
            float(pm["sharpe"]),
            float(pm["max_drawdown_pct"]),
            float(pm["num_trades"]),
        ],
    }
)

# %% [markdown]
# 下一个单元格填入本次运行的联动程度、策略收益率以及状态机记录的各项次数。收益率高度相关并不能保证价格比平稳，这正是这条刻意简化的规则所揭示的风险。

# %%
# 显示文字：在本样本中，XLF 与 KRE 的日收益率**相关系数为 `{pair_return_corr:.2f}`**，但分阶段入场规则的收益率为 **`{pm['total_return_pct']:.2f}`%**。策略建立了 **`{pairs_strategy.pairs_established}` 个配对头寸**，为其中 **`{pairs_strategy.pairs_exited}` 个**提交了平仓订单，并记录了 **`{pairs_strategy.failed_hedges}` 次对冲失败**。引擎中的每笔交易只对应一条资产腿，因此直接统计已平仓交易笔数，得到的并非完整配对交易的次数。模拟结束时，配对状态为 **`{pairs_strategy.pair_status}`**。
display(
    Markdown(
        f"XLF and KRE daily returns have **{pair_return_corr:.2f} correlation** in this sample, "
        f"yet the staged rule returns **{pm['total_return_pct']:.2f}%**. It establishes "
        f"**{pairs_strategy.pairs_established} pairs**, submits exits for "
        f"**{pairs_strategy.pairs_exited}**, and records **{pairs_strategy.failed_hedges} failed "
        "hedges**. Each engine trade is one asset leg, so the raw closed-trade count is not a "
        f"count of completed pairs. The simulation ends in the **{pairs_strategy.pair_status}** "
        "pair state."
    )
)

# %% [markdown]
# <a id="visualize-spread-z-score-and-trading-activity"></a>
#
# ### 绘制价差 z 分数与交易活动

# %%
# 准备配对交易的绘图数据
if pairs_strategy.zscore_history:
    close_a = pair_prices.filter(pl.col("symbol") == PAIR_A).sort("timestamp")["close"].to_numpy()
    close_b = pair_prices.filter(pl.col("symbol") == PAIR_B).sort("timestamp")["close"].to_numpy()
    dates = pair_prices.filter(pl.col("symbol") == PAIR_A).sort("timestamp")["timestamp"].to_list()
    z_dates = dates[len(dates) - len(pairs_strategy.zscore_history) :]
    z_vals = pairs_strategy.zscore_history

# %%
# 绘制配对交易图
if pairs_strategy.zscore_history:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=["Asset Prices", "Price Ratio (B/A)", "Spread Z-Score"],
    )

# %% [markdown]
# 在不同子图中分别绘制两种资产的价格、两者的价格比以及滚动 z 分数。

# %%
if pairs_strategy.zscore_history:
    fig.add_trace(
        go.Scatter(x=dates, y=close_a.tolist(), name=PAIR_A, line=dict(color=COLORS["blue"])),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=close_b.tolist(), name=PAIR_B, line=dict(color=COLORS["copper"])),
        row=1,
        col=1,
    )

    ratio = close_b / close_a
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ratio.tolist(),
            name=f"{PAIR_B}/{PAIR_A} Ratio",
            line=dict(color=COLORS["amber"]),
        ),
        row=2,
        col=1,
    )

    _ = fig.add_trace(
        go.Scatter(x=z_dates, y=z_vals, name="Z-Score", line=dict(color=COLORS["blue"])),
        row=3,
        col=1,
    )

# %%
# 添加阈值线并显示图表
if pairs_strategy.zscore_history:
    fig.add_hline(y=2.0, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)
    fig.add_hline(y=-2.0, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)
    fig.add_hline(y=0.5, line_dash="dot", line_color=COLORS["neutral"], row=3, col=1)
    fig.add_hline(y=-0.5, line_dash="dot", line_color=COLORS["neutral"], row=3, col=1)

    fig.update_layout(
        height=700,
        title=(
            "XLF and KRE prices, their ratio, and the ratio z-score"
            "<br><sup>XLF/KRE, 20-day ratio z-score; full teaching sample</sup>"
        ),
        showlegend=True,
    )
    # 显示文字：价格（美元）
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="KRE / XLF", row=2, col=1)
    fig.update_yaxes(title_text="Z-Score", row=3, col=1)
    # 显示文字：日期
    fig.update_xaxes(title_text="Date", row=3, col=1)
    # 显示文字：三幅子图上下排列，共用日期轴。上图用同一纵轴绘制 `{PAIR_A}` 和 `{PAIR_B}` 的收盘价。中图展示两者的价格比。下图展示该价格比的滚动 z 分数，虚线标出入场区间边界，点线标出出场区间边界。z 分数按滚动窗口而非全样本计算，因此用作中心的均值会随价格比的水平变化。三幅子图上下对齐，便于在同一日期对照规则每一步变换的结果。
    show_plotly_with_alt(
        fig,
        (
            f"Three stacked panels on a shared date axis. The top panel is the {PAIR_A} and "
            f"{PAIR_B} closing prices on one axis. The middle panel is their ratio. The bottom "
            "panel is that ratio's rolling z-score, with dashed lines at the entry bands and "
            "dotted lines at the exit bands. The z-score is taken over a rolling window rather "
            "than the whole sample, so it re-centres as the ratio's level moves, and the three "
            "panels are stacked to show the same dates through each transform the rule applies."
        ),
    )

# %% [markdown]
# **主要观察**：价差信号可以预先计算，但交易本身需要作为有状态的对象来管理。策略先建立先行腿，根据先行腿的实际成交确定对冲仓位，若无法迅速建立对冲，就平掉该笔交易的头寸。这种应变处理既取决于 z 分数的走势，也取决于模拟中的执行状态。

# %% [markdown]
# <a id="pattern-3-drawdown-circuit-breaker-path-dependent-sizing"></a>
#
# ## 模式 3：回撤熔断机制（依赖路径的仓位管理）
#
# **基本思路**：监测投资组合回撤，随着回撤加深，逐步缩小开仓规模。达到临界阈值时，暂停所有新开仓。随着投资组合净值回升，逐步恢复正常开仓规模。
#
# **为什么难以用固定矩阵表示**：第 N 根 K 线的仓位乘数取决于截至第 N-1 根 K 线的回撤，而实际净值路径又取决于此前交易采用的仓位。净值和风险敞口相互影响，因此把规则写成递归状态更新，比写成预先设定的权重更容易。
#
# <a id="three-drawdown-zones"></a>
#
# ### 三个回撤区间
#
# 回撤以相对于截至当时净值峰值的损失比例衡量，损失记为正值。因此数值越大，回撤越严重，各区间从零开始按数值递增的顺序排列。
#
# | 区间 | 相对峰值的回撤 | 策略行为 |
# |------|------------------------|----------|
# | **正常** | 低于警戒阈值 | 按正常规模开仓，乘数逐步恢复至一 |
# | **警戒** | 介于两个阈值之间 | 缩小开仓规模，按线性插值降至零 |
# | **暂停** | 达到或超过暂停阈值 | 停止新开仓，乘数为零 |
#
# 下方回测显式设定两个阈值，并在回撤子图中分别标注。因此，每次运行实际采用的区间边界都可以从该次输出中读出，无需在本表中固定取值。


# %% [markdown]
# 状态更新根据账户当前的回撤确定下一个目标仓位乘数。


# %%
def _update_circuit_state(self, equity: float) -> None:
    self.peak_equity = max(self.peak_equity, equity)
    drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity else 0.0
    if drawdown < self.caution_threshold:
        self.sizing_multiplier = min(1.0, self.sizing_multiplier + self.recovery_rate)
    elif drawdown < self.halt_threshold:
        range_fraction = (drawdown - self.caution_threshold) / (
            self.halt_threshold - self.caution_threshold
        )
        self.sizing_multiplier = self.reduction_factor * (1 - range_fraction)
    else:
        self.sizing_multiplier = 0.0
    self.multiplier_history.append(self.sizing_multiplier)
    self.drawdown_history.append(drawdown)


# %% [markdown]
# 事件回调仅将当前仓位乘数用于新开仓。已有头寸仍按各自的出场信号平仓，因此熔断机制无法靠限制新开仓来止住这些头寸正在遭受的亏损。


# %%
def _circuit_on_data(self, timestamp, data, context, broker):
    equity = broker.get_account_value()
    self._update_circuit_state(equity)
    for asset, bar in data.items():
        signals = bar.get("signals", {})
        signal = signals.get(self.signal_column, 0) if signals else 0
        signal = 0 if signal is None else signal
        if bar.get("close", 0) <= 0:
            continue

        position = broker.get_position(asset)
        if position is None and signal > self.entry_threshold:
            if self.sizing_multiplier <= 0:
                continue
            broker.order_target_percent(asset, self.base_size * self.sizing_multiplier)
        elif position is not None and signal < self.exit_threshold:
            broker.close_position(asset)


# %% [markdown]
# 策略对象仅保存参数和递归更新的账户状态。


# %%
class DrawdownCircuitBreakerStrategy(Strategy):
    # 中文说明
    # 当投资组合回撤超过相应阈值时，缩小交易规模或暂停交易。
    """Reduce or halt trading when portfolio drawdown exceeds thresholds."""

    _update_circuit_state = _update_circuit_state
    on_data = _circuit_on_data

    def __init__(
        self,
        signal_column: str = "signal",
        entry_threshold: float = 0.01,
        exit_threshold: float = -0.01,
        base_size: float = 0.10,
        caution_threshold: float = 0.05,
        halt_threshold: float = 0.10,
        reduction_factor: float = 0.5,
        recovery_rate: float = 0.01,
    ):
        self.signal_column = signal_column
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.base_size = base_size
        self.caution_threshold = caution_threshold
        self.halt_threshold = halt_threshold
        self.reduction_factor = reduction_factor
        self.recovery_rate = recovery_rate
        self.peak_equity = 0.0
        self.sizing_multiplier = 1.0
        self.multiplier_history: list[float] = []
        self.drawdown_history: list[float] = []


# %% [markdown]
# <a id="run-circuit-breaker-strategy"></a>
#
# ### 运行熔断策略
#
# 我们加载 2019-08 至 2021-07 的 SPY 日 K 线（500 个交易日）。该窗口涵盖平静的 2019 年末、2020 年 2 月至 3 月的新冠疫情暴跌（五周内从峰值到谷底的回撤约为三分之一），以及随后持续至 2021 年的复苏。交替出现的入场和出场信号迫使策略在净值仍未恢复时考虑重新入场，而这恰是熔断机制必须优先于交易信号起作用的时候。

# %%
crash_prices = _load_single_window(symbol="SPY", start="2019-08-01", n_bars=N_BARS)
crash_signals = make_signals(crash_prices, signal_fn="alternating", lookback=12)
CRASH_SYMBOL = "SPY"

# 熔断策略
cb_strategy = DrawdownCircuitBreakerStrategy(
    entry_threshold=0.0,
    exit_threshold=0.0,
    base_size=0.30,
    caution_threshold=0.03,
    halt_threshold=0.06,
    reduction_factor=0.5,
    recovery_rate=0.02,
)

feed = DataFeed(prices_df=crash_prices, signals_df=crash_signals)
engine = Engine(feed=feed, strategy=cb_strategy, config=config)
cb_result = engine.run()

# 无保护的基准策略（信号相同，无熔断机制）
unprotected = FixedSizeStrategy(size=0.30, entry_threshold=0.0, exit_threshold=0.0)
feed_base = DataFeed(prices_df=crash_prices, signals_df=crash_signals)
engine_base = Engine(feed=feed_base, strategy=unprotected, config=config)
base_result = engine_base.run()

cbm = cb_result.metrics
bm = base_result.metrics

# %% [markdown]
# **回撤熔断策略与无保护基准对比**（信号相同，一旦受保护策略触及警戒或暂停阈值，两者的仓位规则就会产生差异）：

# %%
pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Total trades"],
        "with_breaker": [
            float(cbm["total_return_pct"]),
            float(cbm["sharpe"]),
            float(cbm["max_drawdown_pct"]),
            float(cbm["num_trades"]),
        ],
        "unprotected": [
            float(bm["total_return_pct"]),
            float(bm["sharpe"]),
            float(bm["max_drawdown_pct"]),
            float(bm["num_trades"]),
        ],
    }
)

# %%
cb_trades = int(cbm["num_trades"])
base_trades = int(bm["num_trades"])
trade_reduction = 1 - cb_trades / base_trades
halt_bars = sum(np.isclose(value, 0.0) for value in cb_strategy.multiplier_history)
# 显示文字：熔断策略完成了 **`{cb_trades}` 笔已平仓交易**，无保护策略为 **`{base_trades}` 笔**，交易笔数**减少了 `{trade_reduction:.0%}`**。回撤达到 `{cb_strategy.halt_threshold:.0%}` 的暂停阈值后，熔断机制在 **`{halt_bars}` 根 K 线**上禁止新开仓。有熔断机制时最大回撤为 **`{cbm['max_drawdown_pct']:.2f}`%**，无熔断机制时为 **`{bm['max_drawdown_pct']:.2f}`%**，因为第一波暴跌发生时，受保护策略已经持有头寸。
display(
    Markdown(
        f"The breaker completes **{cb_trades} closed trades**, versus **{base_trades}** for the "
        f"unprotected rule, a **{trade_reduction:.0%} reduction**. It blocks new entries on "
        f"**{halt_bars} bars** after the drawdown reaches the {cb_strategy.halt_threshold:.0%} "
        f"halt threshold. Maximum drawdown is **{cbm['max_drawdown_pct']:.2f}%** with the breaker "
        f"and **{bm['max_drawdown_pct']:.2f}%** without it because the first crash leg occurs "
        "while the protected strategy already holds a position."
    )
)

# %% [markdown]
# <a id="visualize-circuit-breaker-behavior"></a>
#
# ### 绘制熔断机制的运行过程
#
# 图中重点展示回撤区间及其对应的仓位乘数。

# %%
# 准备熔断机制的绘图数据和净值曲线
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    dates = (
        crash_prices.filter(pl.col("symbol") == CRASH_SYMBOL)
        .sort("timestamp")["timestamp"]
        .to_list()
    )
    n = min(len(dates), len(cb_strategy.multiplier_history))

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=["Portfolio Equity", "Drawdown (%)", "Sizing Multiplier"],
    )

# %% [markdown]
# 第一幅子图比较有保护和无保护两种情况下的账户净值。

# %%
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    eq = cb_result.to_equity_dataframe()
    fig.add_trace(
        go.Scatter(
            x=eq["timestamp"].to_list(),
            y=eq["equity"].to_list(),
            name="Equity (Protected)",
            line=dict(color=COLORS["blue"]),
        ),
        row=1,
        col=1,
    )

    eq_base = base_result.to_equity_dataframe()
    fig.add_trace(
        go.Scatter(
            x=eq_base["timestamp"].to_list(),
            y=eq_base["equity"].to_list(),
            name="Equity (Unprotected)",
            line=dict(color=COLORS["neutral"], dash="dash"),
        ),
        row=1,
        col=1,
    )

# %%
# 添加回撤曲线和阈值线
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    dd_pct = [-d * 100 for d in cb_strategy.drawdown_history[:n]]
    fig.add_trace(
        go.Scatter(
            x=dates[:n],
            y=dd_pct,
            name="Drawdown",
            fill="tozeroy",
            line=dict(color=COLORS["negative"]),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=-100 * cb_strategy.caution_threshold,
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text=f"Caution ({cb_strategy.caution_threshold:.0%})",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=-100 * cb_strategy.halt_threshold,
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text=f"Halt ({cb_strategy.halt_threshold:.0%})",
        row=2,
        col=1,
    )

# %% [markdown]
# 最后一幅子图展示风险敞口如何通过递归更新得到控制。

# %%
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    fig.add_trace(
        go.Scatter(
            x=dates[:n],
            y=cb_strategy.multiplier_history[:n],
            name="Sizing Multiplier",
            line=dict(color=COLORS["positive"]),
        ),
        row=3,
        col=1,
    )

# %%
# 添加阈值参考线并显示图表
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"], row=3, col=1)
    fig.add_hline(y=1, line_dash="dot", line_color=COLORS["neutral"], row=3, col=1)

    fig.update_layout(
        height=800,
        title=(
            "Equity, drawdown and sizing multiplier under the circuit breaker"
            "<br><sup>SPY, protected and unprotected rules; full teaching sample</sup>"
        ),
    )
    # 显示文字：投资组合价值（美元）
    fig.update_yaxes(title_text="Portfolio Value (USD)", row=1, col=1)
    # 显示文字：回撤（%）
    fig.update_yaxes(title_text="Drawdown (%)", range=[min(dd_pct) * 1.1, 0], row=2, col=1)
    # 显示文字：目标仓位乘数
    fig.update_yaxes(title_text="Target Multiplier", range=[-0.05, 1.05], row=3, col=1)
    # 显示文字：日期
    fig.update_xaxes(title_text="Date", row=3, col=1)
    # 显示文字：三幅子图上下排列，共用日期轴。上图的两条净值曲线来自相同的交易信号，一条启用熔断机制，另一条未启用，两者唯一的区别就是熔断机制。中图以零线下方的负百分比表示受保护策略的回撤，警戒和暂停阈值也按相同的负号约定画成虚线。熔断机制内部用取正值的损失比例与阈值比较，绘图时将其取负，使亏损在图上向下延伸。下图展示熔断机制实际使用的仓位乘数，另外两幅子图正是通过这一机制联系起来的。
    show_plotly_with_alt(
        fig,
        (
            "Three stacked panels on a shared date axis. The top panel holds two equity curves "
            "built from the same signals, one with the circuit breaker active and one without, so "
            "the only difference between them is the breaker. The middle panel is the protected "
            "rule's drawdown as a negative percentage below zero, against dashed lines at the "
            "caution and halt thresholds drawn with the same sign; the breaker itself compares a "
            "positive loss fraction internally, and the panel negates it so losses read downward. "
            "The bottom panel is the sizing multiplier the breaker applies, which is the mechanism "
            "connecting the other two panels."
        ),
    )

# %% [markdown]
# **主要观察**：限制新开仓的熔断机制无法挽回已有头寸的亏损。本次回测中，回撤超过暂停阈值后，策略一旦平仓转为持有现金，净值就无法自行回升，策略也会一直暂停开仓。因此，用于生产环境的策略需要明确约定如何重置状态、注入外部资金或重新入场。这个例子说明后续操作依赖投资组合的实际状态，并不意味着熔断机制会自动提高收益。

# %% [markdown]
# <a id="summary-when-sequential-state-helps"></a>
#
# ## 总结：何时适合用顺序模拟维护状态
#
# | 模式 | 静态数组形式 | 顺序引擎 | 原因 |
# |---------|-------------------|-------------------|------|
# | 按信号买入和卖出 | 容易实现 | 同样可行 | 决策只依赖可观测数据 |
# | 等权重再平衡 | 容易实现 | 同样可行 | 协议一经确定，目标权重就已知 |
# | 根据已实现盈亏调整仓位 | 涉及递归，表达起来较为困难 | 自然适用 | 仓位取决于此前已实现的交易结果 |
# | 跨资产资金协调 | 可以实现，但记账较繁琐 | 自然适用 | 各交易腿通过成交、现金和保证金相互关联 |
# | 依赖净值路径的行为 | 涉及递归，表达起来较为困难 | 自然适用 | 净值与仓位相互影响 |
# | 响应成交的订单管理 | 无法用固定矩阵表示 | 自然适用 | 成交会触发新的条件订单 |
# | 金字塔式加仓（条件入场） | 无法用固定矩阵表示 | 自然适用 | 第 N 次入场取决于先前的入场情况 |
#
# **经验法则**：如果能把完整的交易协议预先计算为对齐的数组，就采用基于数组的方法。如果后续操作依赖不断变化的投资组合状态，显式维护状态的顺序模拟通常更清晰，也更安全。
#
# <a id="additional-patterns"></a>
#
# ## 其他模式
#
# 该库的 `examples/stateful_strategies.py` 还包含这里未展示的两种模式：
#
# - **金字塔式加仓**：当未实现盈亏达到阈值时，对已有浮盈的头寸加仓
# - **网格交易**：根据成交情况管理限价单，每次成交都会在相邻价位触发新订单
#
# 参阅[有状态策略用户指南](https://github.com/stefan-jansen/ml4t-backtest/blob/main/docs/user-guide/stateful-strategies.md)
# 可查阅全部五种模式的代码、说明和测试指导。
#
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **基于数组的回测速度快，因为它直接对预先计算好的数组执行运算**，也很容易通过广播运算遍历参数网格，但当状态空间扩大时，可能会占用大量内存。
#
# 2. **脱离具体策略追问“向量化还是事件驱动”并没有抓住重点**。真正需要判断的是，交易协议能否在执行开始前确定，还是后续操作取决于不断变化的状态。
#
# 3. **顺序模拟往往更自然地描述了交易过程**。它保留了观察、更新状态、采取行动和处理结果这一循环，各步之间的转换不会隐藏在数组对齐操作之中。
#
# 4. **当成交、已实现盈亏、净值**或跨资产协调情况会反馈到后续决策中时，顺序模拟就能体现其价值。
#
# 5. **这些示例展示的是建模模式，并不代表各个库都存在这些限制**。重点是让状态依赖关系清晰可见、便于检查。
#
# **接下来**：第 19 章将这些模式用于生产环境中的风险管理。
# **本书对应内容**：第 16.3 节解释了速度与仿真保真度之间的一系列权衡，以及为什么事件驱动模拟最适合表达有状态策略。
