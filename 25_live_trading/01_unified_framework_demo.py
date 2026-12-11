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
# <a id="unified-framework-demo-same-strategy-backtest-to-live"></a>
#
# # 统一框架演示：同一策略，从回测到实盘
#
# **Docker 镜像**: `ml4t`
#
# 部署策略时，代价高昂的失败并非源于模型不好，而是源于同一个想法有两套实现：为回测写一套，为实盘再写一套。两者在某个细节上有出入，直到投入真金白银才有人察觉。两套实现之间的每一处差异，都是回测发现不了的缺陷，因为回测运行的并不是实际交易的那套代码。
#
# 本章的框架从设计上避免了这个问题：一个 `Strategy` 类，两个引擎。本笔记本实际检验这一说法。同一个类分别通过 `ml4t.backtest.Engine` 和 `ml4t.live.LiveEngine` 处理相同的 K 线，然后逐字段比较两次生成的信号序列。只要有一处不匹配，就说明框架有缺陷，比较程序会明确指出这一点。
#
# **学习目标**:
# - 让两个引擎运行同一个 `Strategy` 子类，无须改动其中任何一行代码
# - 逐字段比较两组信号序列，发现差异就判定比较失败，而非仅仅描述差异
# - 说明用回放的 K 线做一致性测试能验证什么，以及哪些情况尚未测试
#
# **书中对应章节**: 第 25 章，第 25.1 节（从研究到生产的统一框架）
#
# **预备知识**: 熟悉 `Strategy` 接口，了解从历史数据中拉取 K 线的引擎与从行情源接收 K 线的引擎有何区别。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作
#
# 以下安排旨在只改变一个因素。两次运行采用相同的策略、K 线、参数和成交规则，因此一旦输出不同，可能的原因就只剩下引擎。
#
# 导入模块时设置了一条警告过滤规则。经纪商适配器会引入 websockets 的 legacy 模块，该模块在导入时会发出自身已弃用的警告。这属于库本身的问题，与本笔记本的结果无关。另一条导入时出现的弃用警告来自 `nest_asyncio`，触发它的调用位于 `async_utils.run_async` 内部，因此也在那里过滤。

# %%
# 中文说明
# 用同一个策略类验证回测与实盘的信号是否一致。
"""Verify backtest-to-live signal parity with a single strategy class."""

import asyncio
import logging
import warnings
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
from async_utils import run_async

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, Strategy
from ml4t.backtest.types import Order, OrderSide, OrderStatus, OrderType, Position
from ml4t.live import (
    LiveEngine,
    VirtualPortfolio,
)

from data import load_etfs
from utils.style import COLORS, add_message_title, show_with_alt

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# %% [markdown]
# <a id="1-settings"></a>
#
# ## 1. 参数设置
#
# 以下各项设置在两次运行中完全相同，因此比较所检验的就是两个引擎。
#
# `START_DATE` 和 `END_DATE` 划定了一年的日 K 线范围，足以让 30 日均线完成预热，并观察到几次均线交叉。
#
# `FAST_MA` 和 `SLOW_MA` 是两个均线窗口的长度，单位为交易日。十日与三十日是常见搭配，但本例并不依赖这组取值。重点在于，无论如何设置，都能检验一致性是否成立。
#
# `MAX_SYMBOLS` 限制三只 ETF 中最多加载几只，零表示全部加载。这个设置可以缩短运行时间，无须编辑笔记本。无论如何设置，策略都只交易 SPY。加载另外两只 ETF 是为了让数据通路传递多个标的的行情，这样比较也能覆盖行情源对各标的数据的处理。
#
# `INITIAL_CASH` 决定账户的初始资金规模。它会影响输出的投资组合价值，但不会改变哪些信号被触发，因为策略每次固定交易一百股。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2023-01-01"
END_DATE = "2024-01-01"

# %%
ALL_SYMBOLS = ["SPY", "QQQ", "IWM"]
SYMBOLS = ALL_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_SYMBOLS.copy()
INITIAL_CASH = 100_000
FAST_MA = 10
SLOW_MA = 30

print(f"Symbols: {SYMBOLS}")
# 显示文字：期间：`{START_DATE}` 至 `{END_DATE}`
print(f"Period: {START_DATE} to {END_DATE}")

# %% [markdown]
# <a id="2-data-acquisition"></a>
#
# ## 2. 获取数据
#
# 数据只加载一次、筛选一次、清洗一次，两个引擎都读取同一份结果。这份共享的行情序列是本笔记本的控制变量：如果两个引擎收到不同的 K 线，那么即使后续信号不匹配，也无法据此判断任一引擎是否有问题。

# %%
# 显示文字：正在从基准数据源加载 ETF 数据...
print("Loading ETF data from canonical source...")
etf_data = load_etfs()

# 按演示所用的标的和日期范围筛选
etf_filtered = etf_data.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
).sort("timestamp")

# 转换为类似 yfinance 输出的 MultiIndex 格式，以兼容笔记本后续代码
# 分别对各列做透视变换，再合并结果
ohlcv_cols = ["open", "high", "low", "close", "volume"]
raw_data_dict = {}
for col in ohlcv_cols:
    pivot = (
        etf_filtered.select(["timestamp", "symbol", col])
        .pivot(on="symbol", index="timestamp", values=col)
        .sort("timestamp")
        .to_pandas()
        .set_index("timestamp")
    )
    raw_data_dict[col.title()] = pivot

# 创建与 yfinance 输出类似的 MultiIndex 列索引
raw_data = pd.concat(raw_data_dict, axis=1)
raw_data = raw_data.ffill().dropna()
raw_data.index = pd.to_datetime(raw_data.index, utc=True)

# 更新 SYMBOLS，仅保留有数据的标的代码
available_symbols = [s for s in SYMBOLS if s in raw_data["Close"].columns]
SYMBOLS = available_symbols

# 显示文字：已加载 `{len(raw_data):,}` 根日 K 线，涵盖 `{len(SYMBOLS)}` 个标的
print(f"Loaded {len(raw_data):,} daily bars for {len(SYMBOLS)} symbols")

# 保存策略生成信号所用的收盘价（供后续比较使用）
close_prices = raw_data["Close"].ffill()

# %% [markdown]
# 两个引擎都只从 `raw_data` 读取数据。固定行情序列后，笔记本后续检验的就是两个引擎，而非比较两份数据集。
# %% [markdown]
# <a id="3-one-strategy-implementation"></a>
#
# ## 3. 共用一套策略实现
#
# **双均线交叉**策略在短期均线上穿长期均线时买入，在短期均线回落并下穿长期均线时卖出。两条均线分别概括较短和较长一段时间的价格，因此交叉意味着短期和长期价格走势在方向上出现分歧。
#
# 之所以选择这个策略，正是因为它平淡无奇。下方列出了每一行代码，读者可以跟踪它的全部状态，也没有什么参数值得调优。这样一来，两个引擎后续若出现差异，就可以归因于引擎本身。


# %%
class DualMAStrategy(Strategy):
    # 中文说明
    # 双均线交叉策略，只需编写一次，两个引擎均可使用。
    #
    # 两个引擎用相同的参数调用同一个 `on_data`。笔记本后续会检验这一点，而非预设它成立。
    #
    # 属性:
    #     fast_period: 短期均线的交易日数
    #     slow_period: 长期均线的交易日数
    #     signal_log: 记录所有信号以供核验
    """Dual moving average crossover, written once for both engines.

    Both engines call the same `on_data` with the same arguments, which is the
    property the rest of the notebook tests rather than assumes.

    Attributes:
        fast_period: Sessions in the shorter average
        slow_period: Sessions in the longer average
        signal_log: Records all signals for verification
    """

    def __init__(self, symbol: str, fast_period: int, slow_period: int):
        self.symbol = symbol
        self.fast_period = fast_period
        self.slow_period = slow_period

        # 计算均线所需的历史价格
        self.prices: list[float] = []

        # 供比较使用的信号日志
        self.signal_log: list[dict] = []

    def on_start(self, broker):
        # 中文说明
        # 引擎启动时调用。
        """Called when engine starts."""
        self.prices = []
        self.signal_log = []

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        # 中文说明
        # 处理一根 K 线，在均线交叉时发出信号。
        #
        # 参数:
        #     timestamp: K 线时间戳
        #     data: {symbol: {'open', 'high', 'low', 'close', 'volume'}}
        #     context: 附加元数据
        #     broker: 经纪商接口（两种模式下均为同步接口）
        """Process one bar and emit a signal when the averages cross.

        Args:
            timestamp: Bar timestamp
            data: {symbol: {'open', 'high', 'low', 'close', 'volume'}}
            context: Additional metadata
            broker: Broker interface (sync in both modes)
        """
        # 获取策略所交易标的的 K 线
        bar = data.get(self.symbol)
        if not bar:
            return

        close = bar["close"]
        self.prices.append(close)

        # 计算慢速均线需要足够的历史数据
        if len(self.prices) < self.slow_period:
            return

        # 计算移动平均线
        fast_ma = sum(self.prices[-self.fast_period :]) / self.fast_period
        slow_ma = sum(self.prices[-self.slow_period :]) / self.slow_period

        # 获取当前持仓
        position = broker.get_position(self.symbol)
        has_position = position is not None and position.quantity > 0

        # 生成信号
        signal = None
        if fast_ma > slow_ma and not has_position:
            signal = "BUY"
            broker.submit_order(self.symbol, 100, side=OrderSide.BUY)

        elif fast_ma < slow_ma and has_position:
            signal = "SELL"
            broker.submit_order(self.symbol, 100, side=OrderSide.SELL)

        # 记录信号以供比较
        if signal:
            self.signal_log.append(
                {
                    "timestamp": timestamp,
                    "symbol": self.symbol,
                    "signal": signal,
                    "fast_ma": round(fast_ma, 2),
                    "slow_ma": round(slow_ma, 2),
                    "price": round(close, 2),
                }
            )

    def on_end(self, broker):
        # 中文说明
        # 引擎停止时调用。
        """Called when engine stops."""
        pass


# %% [markdown]
# <a id="4-backtest-mode"></a>
#
# ## 4. 回测模式
#
# 先运行 `ml4t.backtest.Engine`，生成回放时必须与之匹配的基准信号序列。

# %%
# 为回测引擎准备数据（长表格式）
data_records = []
for date in raw_data.index:
    for symbol in SYMBOLS:
        if pd.notna(raw_data["Close"].loc[date, symbol]):
            data_records.append(
                {
                    "timestamp": date.to_pydatetime(),
                    "symbol": symbol,
                    "open": float(raw_data["Open"].loc[date, symbol]),
                    "high": float(raw_data["High"].loc[date, symbol]),
                    "low": float(raw_data["Low"].loc[date, symbol]),
                    "close": float(raw_data["Close"].loc[date, symbol]),
                    "volume": float(raw_data["Volume"].loc[date, symbol]),
                }
            )

prices_df = pl.DataFrame(data_records)
# 显示文字：已为回测准备 `{len(prices_df):,}` 条价格记录
print(f"Prepared {len(prices_df):,} price records for backtest")
# %% [markdown]
# 两个引擎接收 K 线的格式不同：回测引擎读取长表，每个标的在每个日期占一行；下方的回放行情源则为每根 K 线生成一个字典。这种格式差异不可避免，也正是一致性测试必须跨越的接口差异。两种格式的数据都来自 `raw_data`，因此后续若有不匹配，原因不可能是价格本身不同。
# %%
# 创建回测组件
feed_backtest = DataFeed(prices_df=prices_df)
strategy_backtest = DualMAStrategy(symbol="SPY", fast_period=FAST_MA, slow_period=SLOW_MA)

engine_backtest = Engine(
    feed=feed_backtest,
    strategy=strategy_backtest,
    config=BacktestConfig(
        initial_cash=INITIAL_CASH,
        # 回放所用的经纪商也按当前 K 线已确定的收盘价成交。因此，SAME_BAR
        # 可以单独检验两个引擎运行策略时的一致性。这里不估算策略业绩，
        # 也不意味着实际交易能以这些收盘价成交。
        execution_mode=ExecutionMode.SAME_BAR,
        commission_rate=0.0005,
    ),
)

# 运行回测
results = engine_backtest.run()

# 显示文字：期末价值:       $`{results['final_value']:,.2f}`
print(f"Final value:       ${results['final_value']:,.2f}")
# 显示文字：总收益率:      `{results['total_return_pct']:.2f}`%
print(f"Total return:      {results['total_return_pct']:.2f}%")
# 显示文字：交易总数:      `{results['num_trades']}`
print(f"Total trades:      {results['num_trades']}")
# 显示文字：生成的信号数: `{len(strategy_backtest.signal_log)}`
print(f"Signals generated: {len(strategy_backtest.signal_log)}")

backtest_signals = strategy_backtest.signal_log.copy()

# %% [markdown]
# 信号数与交易数不同，这个差额值得仔细看。这里的一个信号对应一笔订单，而分析器所说的一笔交易，是一次完整的开仓和平仓。策略交替买入和卖出，因此，信号数为奇数就意味着数据结束时仍有一个头寸尚未平仓，交易数也就比开仓次数少一次。任何并列输出这两个数字的笔记本都应向读者交代这一点，否则读者也可能理解成“有订单丢失了”。

# %% [markdown]
# <a id="5-what-the-live-path-needs"></a>
#
# ## 5. 实盘执行需要什么
#
# `LiveEngine` 无须知道 K 线来自哪里，也无须知道订单由谁执行。它需要两个对象：一个符合经纪商协议，另一个符合行情源协议。提供一个模拟经纪商和一个能回放历史行情的数据源，就能在不连接经纪商的情况下，于非交易时段测试实盘执行流程。
#
# 这两个对象都刻意保持简单。经纪商让每笔订单立即按当前收盘价成交，行情源则无延迟地送出已经收盘的 K 线。这样就从比较中排除了成交执行和时序的影响，这既是本例的目的，也是文末所述的局限。


# %%
class SimulatedBroker:
    # 中文说明
    # 用于演示的模拟经纪商。
    #
    # 实现 AsyncBrokerProtocol，以配合 LiveEngine 使用。
    # 使用 VirtualPortfolio 模拟实际持仓的变化。
    """Simulated broker for demo purposes.

    Implements AsyncBrokerProtocol to work with LiveEngine.
    Uses VirtualPortfolio for realistic position tracking.
    """

    def __init__(self, initial_cash: float = 100_000.0):
        self._portfolio = VirtualPortfolio(initial_cash=initial_cash)
        self._connected = False
        self._pending_orders: list[Order] = []
        self._order_count = 0

        # 市价单使用的当前价格
        self._current_prices: dict[str, float] = {}
        self._current_timestamp: datetime | None = None

    async def connect(self) -> None:
        # 中文说明
        # 建立连接（模拟时无须实际连接）。
        """Connect (no-op for simulation)."""
        self._connected = True

    async def disconnect(self) -> None:
        # 中文说明
        # 断开连接（模拟时无须实际断开连接）。
        """Disconnect (no-op for simulation)."""
        self._connected = False

    async def is_connected_async(self) -> bool:
        return self._connected

    @property
    def positions(self) -> dict[str, Position]:
        return self._portfolio.positions

    @property
    def pending_orders(self) -> list[Order]:
        return self._pending_orders

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_position(self, asset: str) -> Position | None:
        return self._portfolio.positions.get(asset)

    async def get_positions_async(self) -> dict[str, Position]:
        return self._portfolio.positions

    async def get_pending_orders_async(self) -> list[Order]:
        return self._pending_orders

    async def get_position_async(self, asset: str) -> Position | None:
        return self.get_position(asset)

    async def get_account_value_async(self) -> float:
        return self._portfolio.account_value

    async def get_cash_async(self) -> float:
        return self._portfolio.cash

    def update_price(self, asset: str, price: float, timestamp: datetime) -> None:
        # 中文说明
        # 更新市价单使用的当前价格。
        """Update current price for market orders."""
        self._current_prices[asset] = price
        self._current_timestamp = timestamp
        self._portfolio.update_prices({asset: price})

    async def submit_order_async(
        self,
        asset: str,
        quantity: int,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        **kwargs,
    ) -> Order:
        # 中文说明
        # 提交订单并立即成交（模拟）。
        """Submit and immediately fill order (simulation)."""
        if side is None:
            side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            quantity = abs(quantity)

        if limit_price is not None:
            price = limit_price
        elif asset in self._current_prices:
            price = self._current_prices[asset]
        else:
            raise KeyError(
                f"No price for {asset}: the feed has not delivered a bar for it. "
                "Filling at a default would put a price into the tape that no bar carried."
            )

        self._order_count += 1
        fill_timestamp = self._current_timestamp or datetime.min

        # 创建已成交的订单
        order = Order(
            asset=asset,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            order_id=f"SIM-{self._order_count:04d}",
            status=OrderStatus.FILLED,
            filled_quantity=quantity,
            filled_price=price,
            filled_at=fill_timestamp,
        )

        # 更新投资组合
        self._portfolio.process_fill(order)

        return order

    async def cancel_order_async(self, order_id: str) -> bool:
        return False

    async def close_position_async(self, asset: str) -> Order | None:
        pos = self.get_position(asset)
        if pos and pos.quantity != 0:
            side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            return await self.submit_order_async(asset, abs(pos.quantity), side)
        return None


# %% [markdown]
# <a id="historical-replay-feed"></a>
#
# ### 历史行情回放源
#
# 本笔记本用历史行情回放源代替真实的流式行情源。它在保持市场数据不变的同时，保留了实盘引擎处理行情的方式。
#
# 这里一旦缺少 K 线，就会抛出异常，不会跳过。验证一致性的前提是两个引擎读取同一份行情序列。如果行情源在某些日期悄无声息地漏掉某个标的，实盘引擎收到的历史序列就会变短，算出的均线也会随之改变，最终这种差异会被误报为引擎不一致。


# %%
class HistoricalReplayFeed:
    # 中文说明
    # 以实时行情源的形式回放历史数据。
    #
    # 实现 DataFeedProtocol，供 LiveEngine 使用。
    # 支持在非交易时段演示实盘模式。
    """Replays historical data as a live feed.

    Implements DataFeedProtocol for use with LiveEngine.
    Enables live mode demos without requiring market hours.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        symbols: list[str],
        broker: SimulatedBroker | None = None,
    ):
        # 中文说明
        # 初始化回放行情源。
        #
        # 参数:
        #     data: 包含 OHLCV 数据的 DataFrame（MultiIndex 列索引依次为指标、标的代码）
        #     symbols: 要纳入的标的代码列表
        #     broker: 接收价格更新的经纪商对象，可选
        """Initialize replay feed.

        Args:
            data: DataFrame with OHLCV data (MultiIndex columns: metric, symbol)
            symbols: List of symbols to include
            broker: Optional broker to update prices
        """
        self._data = data
        self._symbols = symbols
        self._broker = broker
        self._running = False
        self._index = 0
        self._dates = list(data.index)
        self._stats = {"bars_emitted": 0}

    async def start(self) -> None:
        # 中文说明
        # 启动行情源。
        """Start the feed."""
        self._running = True
        self._index = 0

    def stop(self) -> None:
        # 中文说明
        # 停止行情源。
        """Stop the feed."""
        self._running = False

    @property
    def stats(self) -> dict[str, Any]:
        return self._stats

    def __aiter__(
        self,
    ) -> AsyncIterator[tuple[datetime, dict[str, dict[str, Any]], dict[str, Any]]]:
        return self

    async def __anext__(
        self,
    ) -> tuple[datetime, dict[str, dict[str, Any]], dict[str, Any]]:
        # 中文说明
        # 获取下一根 K 线。
        """Get next bar."""
        if not self._running or self._index >= len(self._dates):
            raise StopAsyncIteration

        date = self._dates[self._index]
        self._index += 1

        timestamp = date.to_pydatetime() if hasattr(date, "to_pydatetime") else date
        data: dict[str, dict[str, Any]] = {}
        for symbol in self._symbols:
            bar = {
                field.lower(): float(self._data[field.title()].loc[date, symbol])
                for field in ("open", "high", "low", "close", "volume")
            }
            data[symbol] = bar
            if self._broker:
                self._broker.update_price(symbol, bar["close"], timestamp)

        self._stats["bars_emitted"] += 1

        # 将控制权交还事件循环，模拟真实行情源等待套接字数据时的行为。
        await asyncio.sleep(0)

        return timestamp, data, {}


# %% [markdown]
# <a id="6-live-mode"></a>
#
# ## 6. 实盘模式
#
# 为同一个策略类创建新实例，使其从空的历史记录开始，再通过 `LiveEngine` 处理相同的 K 线。


# %%
async def run_live_mode():
    # 中文说明
    # 用历史行情回放在实盘模式下运行策略。
    """Run strategy in live mode with historical replay."""
    # 直接使用经纪商对象，不经 SafeBroker 封装：风控可能拒绝订单，使一致性测试
    # 变成对风控措施的测试。10_safety_risk_demo 会加入这些措施。
    broker = SimulatedBroker(initial_cash=INITIAL_CASH)

    # 创建历史行情回放源
    feed = HistoricalReplayFeed(data=raw_data, symbols=SYMBOLS, broker=broker)

    strategy_live = DualMAStrategy(symbol="SPY", fast_period=FAST_MA, slow_period=SLOW_MA)

    # 创建 LiveEngine
    engine = LiveEngine(
        strategy=strategy_live,
        broker=broker,
        feed=feed,
    )

    # 连接并运行
    await engine.connect()

    try:
        await engine.run()
    finally:
        await engine.stop()

    # 显示文字：已处理的 K 线数:    `{engine.stats['bar_count']}`
    print(f"Bars processed:    {engine.stats['bar_count']}")
    # 显示文字：生成的信号数: `{len(strategy_live.signal_log)}`
    print(f"Signals generated: {len(strategy_live.signal_log)}")

    return strategy_live.signal_log


# 运行异步实盘模式
live_signals = run_async(run_live_mode())
# %% [markdown]
# 行情源停止时，引擎会记录警告，上面的运行结果就显示了 `feed_terminated`、`runtime degraded`、`auto recovery disabled`。这个行为是正确的，值得仔细理解。在生产环境中，行情源停止推送意味着故障；如果引擎不声不响地继续运行，就会依据过时的价格交易。在回放中，这意味着已经读到文件的最后一根 K 线。引擎无法区分这两种情况，只依赖这行日志的监控规则同样无法区分。这也是通过实盘流程回放行情只能算一致性测试、不能算实盘演练的原因之一。
# %% [markdown]
# <a id="7-the-comparison"></a>
#
# ## 7. 比较信号
#
# 两个引擎在同一份行情序列上是否生成了相同的信号？本单元格之前的所有安排，都是为了让这个问题既有答案，也能查明差异来自哪里。

# %%
# 显示文字：回测信号数: `{len(backtest_signals)}`
print(f"Backtest signals: {len(backtest_signals)}")
# 显示文字：实盘信号数:     `{len(live_signals)}`
print(f"Live signals:     {len(live_signals)}")

# 先检查能直接判定不一致的条件：信号数量只要不同，一致性测试就已失败。
# 只有数量相同，逐对比较才有意义，
# 因此数量不同时立即抛出异常。
assert len(backtest_signals) == len(live_signals), (
    f"Signal count mismatch: backtest={len(backtest_signals)} "
    f"vs live={len(live_signals)} - the engines disagree on the "
    "signal tape, not just on signal values."
)

# %% [markdown]
# 以信号序号为键构建一张比较表，列包括 `engine`、`timestamp`、`symbol`、`side`、`price`、`fast_ma`、`slow_ma`，以及 `match`。只有所有字段都在容差范围内一致，最后一列才为 True。出现不匹配时，可以在这张表中核查具体差异。


# %%
def _rows_for(engine: str, signals: list[dict]) -> list[dict]:
    return [
        {
            "engine": engine,
            "i": i,
            "timestamp": sig["timestamp"],
            "symbol": "SPY",
            "side": sig["signal"],
            "price": sig["price"],
            "fast_ma": sig["fast_ma"],
            "slow_ma": sig["slow_ma"],
        }
        for i, sig in enumerate(signals)
    ]


comparison = pl.DataFrame(
    _rows_for("backtest", backtest_signals) + _rows_for("live", live_signals)
).sort(["i", "engine"])

# 通过透视变换让每个信号序号占一行，并比较记录的每个字段。
pairs = (
    comparison.pivot(
        values=["timestamp", "symbol", "side", "price", "fast_ma", "slow_ma"],
        index="i",
        on="engine",
    )
    .with_columns(
        match=(
            (pl.col("timestamp_backtest") == pl.col("timestamp_live"))
            & (pl.col("symbol_backtest") == pl.col("symbol_live"))
            & (pl.col("side_backtest") == pl.col("side_live"))
            & ((pl.col("price_backtest") - pl.col("price_live")).abs() < 0.01)
            & ((pl.col("fast_ma_backtest") - pl.col("fast_ma_live")).abs() < 0.01)
            & ((pl.col("slow_ma_backtest") - pl.col("slow_ma_live")).abs() < 0.01)
        ),
    )
    .sort("i")
)

matches = int(pairs["match"].sum())
# 显示文字：匹配的信号数: `{matches}`/`{len(backtest_signals)}`
print(f"Matching signals: {matches}/{len(backtest_signals)}")
if matches != len(backtest_signals):
    # 显示文字：前 三处不匹配：
    print("\nFirst three mismatches:")
    print(pairs.filter(~pl.col("match")).head(3))

# 供读者并排查看的比较表（每行标明引擎）。
comparison.head(10)
# %% [markdown]
# 本笔记本要验证的结论全在这项比较中，而且比较程序允许检验失败。信号数不相等时，还没开始逐字段比较就会抛出异常；数量相等时，每一对信号的每个字段都必须一致。这里不报告相似度分数，只判断框架两次生成的信号序列是否相同。
# %% [markdown]
# <a id="8-the-signal-logs"></a>
#
# ## 8. 信号日志
#
# 比较信号数和各个字段，可以判断两组信号序列是否匹配。日志则展示序列的具体内容。


# %%
def _signals_to_frame(signals: list[dict]) -> pl.DataFrame:
    # 中文说明
    # 将信号日志转换为 Polars 数据框，以便并排展示。
    """Render the signal log as a polars frame for side-by-side display."""
    rows = []
    for sig in signals:
        ts = sig["timestamp"]
        ts_str = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)[:10]
        rows.append(
            {
                "date": ts_str,
                "signal": sig["signal"],
                "price": round(sig["price"], 2),
                "fast_ma": round(sig["fast_ma"], 2),
                "slow_ma": round(sig["slow_ma"], 2),
            }
        )
    return pl.DataFrame(rows)


# %%
backtest_log = _signals_to_frame(backtest_signals).head(5)
backtest_log

# %%
live_log = _signals_to_frame(live_signals).head(5)
live_log

# %% [markdown]
# 两份日志分开输出，不做合并，便于读者用肉眼完成与上面断言自动执行的相同核对。一致性测试失败时，在这里看到的就不只是一个计数，还能查到具体日期和均线值。

# %% [markdown]
# <a id="where-the-strategy-traded"></a>
#
# ## 策略何时交易
#
# 上面的表格展示了每份日志的前几行。它们无法告诉我们均线交叉出现在全年哪些时候。这需要观察交叉点的分布：策略的交易是均匀分布，还是集中在少数几次反转前后？两个引擎是在相同时刻发出信号，还是仅仅发出了相同数量的信号？
#
# 画出全年的走势，就能回答这两个问题。两条均线在信号所在处交叉，两个引擎的信号分别标记：实心标记表示回测信号，叠加在上层的空心圆环表示实盘回放信号。两组序列一致时，每个圆环都落在一个实心标记上；如果某个圆环单独出现，就表示只有一个引擎发出了该信号。

# %%
spy_close = close_prices["SPY"]
fast_line = spy_close.rolling(FAST_MA).mean()
slow_line = spy_close.rolling(SLOW_MA).mean()


def _marker_series(signals: list[dict], side: str) -> tuple[list, list]:
    # 中文说明
    # 返回指定买卖方向的信号时间戳和价格。
    """Return the timestamps and prices of one side's signals."""
    picked = [s for s in signals if s["signal"] == side]
    return [s["timestamp"] for s in picked], [s["price"] for s in picked]


fig, ax = plt.subplots()
# 淡化收盘价线，使其成为观察均线的背景；在当前线宽下，
# 如果它与快速均线使用相同的深色，两者就难以区分。
# 显示文字：SPY 收盘价
ax.plot(
    spy_close.index, spy_close.to_numpy(), color=COLORS["recede"], linewidth=1, label="SPY close"
)
# 显示文字：`{FAST_MA}` 日均线
ax.plot(
    fast_line.index,
    fast_line.to_numpy(),
    color=COLORS["blue"],
    linewidth=1.2,
    label=f"{FAST_MA}-day average",
)
# 显示文字：`{SLOW_MA}` 日均线
ax.plot(
    slow_line.index,
    slow_line.to_numpy(),
    color=COLORS["amber"],
    linewidth=1.2,
    label=f"{SLOW_MA}-day average",
)

for side, marker, color in [("BUY", "^", COLORS["positive"]), ("SELL", "v", COLORS["negative"])]:
    bx, by = _marker_series(backtest_signals, side)
    lx, ly = _marker_series(live_signals, side)
    ax.scatter(bx, by, marker=marker, s=90, color=color, zorder=3, label=f"Backtest {side.lower()}")
    ax.scatter(
        lx,
        ly,
        marker="o",
        s=170,
        facecolors="none",
        edgecolors=COLORS["slate"],
        linewidths=1.2,
        zorder=4,
        label=f"Live {side.lower()}" if side == "BUY" else None,
    )

# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：SPY 收盘价（美元）
ax.set_ylabel("SPY close (USD)")
# 显示文字：SPY 收盘价、两条均线及两个引擎各自的信号
# 显示文字：实心标记表示回测信号，空心圆环表示实盘回放信号
add_message_title(
    ax,
    "SPY close, its two moving averages, and each engine's signals",
    subtitle="Filled markers are the backtest, hollow rings the live replay",
)
ax.legend(loc="lower right", fontsize=8)
# 显示文字：`{START_DATE}` 至 `{END_DATE}` 期间的 SPY 收盘价，以及 `{FAST_MA}` 日和 `{SLOW_MA}` 日均线。图中标出了 `{len(backtest_signals)}` 个均线交叉信号，买入标记向上，卖出标记向下，每个标记都配有一个根据实盘回放自身的信号列表绘制的空心圆环。
# 显示文字：每个圆环都与一个实心标记重合。
# 显示文字：有些圆环单独出现，下方没有实心标记。
show_with_alt(
    fig,
    f"SPY close for {START_DATE} to {END_DATE} with its {FAST_MA}-day and {SLOW_MA}-day moving "
    f"averages. {len(backtest_signals)} crossover signals are marked, buys pointing up and sells "
    "pointing down, each with a hollow ring drawn from the live replay's own signal list. "
    + (
        "Every ring sits on a marker."
        if matches == len(backtest_signals)
        else "Some rings stand alone, with no marker underneath."
    ),
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **一个类、两个引擎，一致性要用测试验证。** 统一框架的价值在于，回测过的代码就是实际交易的代码。这是对代码库的一个判断，只有一项能够检出失败的比较才能证实它。
# 2. **比较完整的信号序列，不能只看汇总结果。** 两次运行的期末价值可能相同，交易时点却可能不同。这里对每个信号逐字段比较，并用断言执行检查：只要信号数不同，就会在单元格中的其余代码运行前抛出异常。
# 3. **一致性判定不能用于估算业绩。** 选择按当前 K 线的收盘价成交，是为了排除执行方式造成差异的可能。这不意味着实际交易能以这些价格成交，也不应将这里输出的收益率当作回测业绩引用。
# 4. **信号数与交易数含义不同。** 策略在每次均线交叉时发出一笔订单，分析器统计的则是已完成的往返交易。两个数字不同，但都正确，读者理应知道其中的区别。
# 5. **行情源停止，在生产环境中意味着故障，在回放中意味着读到了文件末尾。** 实盘引擎在两种情况下记录的警告相同。凡是通过实盘流程回放历史数据，都会遇到这种歧义。如果监控规则无法区分两种情况，每次历史数据回填结束时都会向值班人员发出告警。
#
# **本例尚未验证的情况。** 测试范围是一个标的、一年的日 K 线和一个策略。回放行情源向引擎提供已经收盘的 K 线，过程中没有延迟、部分成交、拒单或断线，因此本例无法说明一旦出现其中任何一种情况，两个引擎是否仍然一致。[`07_order_state_machine`](07_order_state_machine.ipynb)、
# [`08_pipeline_verification`](08_pipeline_verification.ipynb) 和
# [`12_ib_basket_rebalance_demo`](12_ib_basket_rebalance_demo.ipynb) 就是用来检验这些情况的。一致性也不代表策略质量：即便策略很差，两个引擎的结果照样可以完全一致。
#
# **下一步**: [`08_pipeline_verification`](08_pipeline_verification.ipynb) 将这项比较转化为回归测试，[`10_safety_risk_demo`](10_safety_risk_demo.ipynb) 则加入了本例实盘流程刻意省略的经纪商端风控措施。

# %%
parity = "identical" if matches == len(backtest_signals) == len(live_signals) else "divergent"
# 显示文字：回测期末价值: $`{results['final_value']:,.2f}`
print(f"Backtest final value: ${results['final_value']:,.2f}")
# 显示文字：信号序列:         `{parity}` (`{matches}`/`{len(backtest_signals)}` 个字段匹配)
print(f"Signal tapes:         {parity} ({matches}/{len(backtest_signals)} fields match)")
