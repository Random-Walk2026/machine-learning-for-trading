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
# <a id="pipeline-verification-backtest-vs-live-parity"></a>
#
# # 流水线验证：回测与实盘的一致性
#
# **Docker 镜像**：`ml4t`
#
# **对应书中内容**：第 25 章第 25.6 节（通过流水线验证确保技术一致性）。
#
# [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 比较了两个引擎针对交叉策略生成的信号。这个比较足以说明思路，却还不够支持部署。实盘流水线可能在信号上一致，却在产生信号的特征、以特征为输入的预测，或由信号换算出的订单规模上出现差异。这些故障分别发生在书中系统的不同层次。
#
# 因此，一致性要分阶段检查，且每个阶段都是必须通过的检查关卡。同样的 K 线应产生相同特征，同样的特征应产生相同预测，同样的信号应产生相同订单规模。如果测试只是打印差异而不报错，很容易没人发现它失败。因此下面的测试套件统计各项必过检查，最后一个单元用断言核对计数。
#
# **学习目标**
# - 将笼统的一致性主张拆成各阶段，使故障能够定位到具体层次。
# - 构造可供两套流水线重放的确定性市场数据流，结果不受读者机器上可变设置的影响。
# - 区分绝不应出现的差异，以及预期内但必须事先声明的差异。
# - 留下一套可在持续集成中明确报错的测试。
#
# **预备知识**：[`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 演示了这种比较的单阶段版本。

# %%
# 中文说明
# 流水线验证：逐阶段检查回测与实盘的一致性。
"""Pipeline Verification: stage-by-stage backtest vs live parity checks."""

import asyncio
import logging
import os
import sys
import tempfile
import warnings
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# 经纪商适配器会导入 websockets 的旧版模块，而该模块在导入时会发出弃用警告。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

import numpy as np
from async_utils import run_async
from ml4t.backtest import OrderSide, Strategy
from ml4t.backtest.types import Order, OrderStatus, OrderType
from ml4t.live import LiveRiskConfig
from ml4t.live.safety import SafeBroker, VirtualPortfolio
from ml4t.live.wrappers import ThreadSafeBrokerWrapper

from utils.reproducibility import set_global_seeds

# force=True is deliberate: an imported library may already have attached a root handler, and
# 若无该设置，basicConfig 会悄然不执行配置，因此笔记本的日志行不会显示。
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("pipeline_verification")

# 显示文字：[通过] 组件已导入
print("[OK] Components imported")

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `N_BARS` 指定合成行情流的 K 线根数。三十根足以让最长特征窗口完成预热，并留下足够的后续 K 线用于比较各阶段，又不至于多到出现差异时无法逐行阅读。
#
# `SEED` 固定这份数据流。测试是在两套流水线之间比较，因此重要的不是具体使用哪段行情，而是在每台机器、每次运行时两者都读取同一份。

# %% tags=["parameters"]
N_BARS = 30
SEED = 12345

# %%
set_global_seeds(SEED)

# %% [markdown]
# **学习目标**
# - 构造可同时驱动回测与实盘流水线的确定性数据。
# - 逐阶段比较特征、预测与订单逻辑。
# - 将一致性检查转化为回归测试，在行为偏离时明确报错。

# %% [markdown]
# **观察结果：** 能否在同一笔记本中成功导入回测与实盘组件，本身就是第一项一致性测试。如果这些基础组件无法共存于同一环境，本章所说的统一框架在策略逻辑尚未运行前就已无法成立。

# %% [markdown]
# <a id="1-define-test-strategy"></a>
#
# ## 1. 定义测试策略
#
# 采用确定性策略，使任何回测与实盘输出之间的不一致都指向技术问题，而不会与统计波动混淆。


# %%
@dataclass
class VerificationResult:
    # 中文说明
    # 单项验证测试的结果。
    """Result of a single verification test."""

    test_name: str
    passed: bool
    expected: Any
    actual: Any
    message: str = ""
    skipped: bool = False
    expected_difference: bool = False


# 一致性测试不应为了方便而放过不匹配的结果。任何刻意保留的差异都应有独立、显式且经过测试的行为约定。
EXPECTED_DIFFERENCE: set[str] = set()


# %% [markdown]
# <a id="deterministic-policy-functions"></a>
#
# ### 确定性的策略函数
#
# 使用纯函数分隔两个执行路径都必须复现的四项决策。


# %%
def compute_features(prices: list[float], lookback: int) -> dict[str, float]:
    # 中文说明
    # 根据最新的完整回看窗口计算特征向量。
    """Compute the feature vector from the latest complete lookback window."""
    if len(prices) < lookback:
        return {}
    values = np.asarray(prices[-lookback:])
    returns = np.diff(values) / values[:-1]
    return {
        "momentum": (values[-1] / values[0]) - 1,
        "volatility": float(np.std(returns)),
        "mean": float(np.mean(values)),
        "current": float(values[-1]),
    }


# %% [markdown]
# 预测采用固定线性规则，因此不一致只能来自实现的偏离。


# %%
def compute_prediction(features: dict[str, float]) -> float:
    # 中文说明
    # 将完整特征向量映射为一个确定性得分。
    """Map a complete feature vector to one deterministic score."""
    if not features:
        return 0.0
    return (
        features["momentum"] * 0.5
        - features["volatility"] * 0.3
        + (features["current"] / features["mean"] - 1) * 0.2
    )


# %% [markdown]
# 入场与退出均受当前持仓状态约束；在不交易区间内，唯一动作是 HOLD（持有）。


# %%
def compute_signal(prediction: float, threshold: float, has_position: bool) -> str:
    # 中文说明
    # 根据得分与当前头寸状态生成下单意图。
    """Convert a score and current position state to an order intent."""
    if prediction > threshold and not has_position:
        return "BUY"
    if prediction < -threshold and has_position:
        return "SELL"
    return "HOLD"


# %% [markdown]
# 使用固定比例确定下单量，让一致性练习聚焦于输入与状态相同时结果是否相同。


# %%
def compute_size(signal: str, price: float, cash: float, position_quantity: int) -> int:
    # 中文说明
    # 根据现金确定入场规模，并以当前多头持仓为退出数量的上限。
    """Size entries from cash and bound exits by the current long position."""
    if signal == "HOLD":
        return 0
    target = max(0, int(cash * 0.1 / price))
    return target if signal == "BUY" else min(target, max(0, position_quantity))


# %% [markdown]
# 成交记录保存实际执行的订单以及提交后的经纪商状态。


# %%
def fill_record(
    timestamp: datetime,
    symbol: str,
    signal: str,
    size: int,
    price: float,
    order: Order,
    broker: Any,
) -> dict[str, Any]:
    positions = tuple(
        sorted((asset, int(item.quantity)) for asset, item in broker.positions.items())
    )
    return {
        "timestamp": timestamp,
        "symbol": symbol,
        "signal": signal,
        "size": size,
        "price": price,
        "order_id": order.order_id,
        "status": order.status.value,
        "filled_quantity": int(order.filled_quantity),
        "filled_price": float(order.filled_price),
        "cash": float(broker.get_cash()),
        "positions": positions,
    }


# %% [markdown]
# 逐品种处理步骤在提交可执行的下单意图前记录全部中间值。


# %%
def process_symbol(strategy: Any, timestamp: datetime, symbol: str, bar: dict, broker: Any) -> None:
    # 中文说明
    # 将一个品种推进完整的决策流程。
    """Advance one symbol through the complete decision pipeline."""
    prices = strategy.prices.setdefault(symbol, deque(maxlen=strategy.lookback + 5))
    close = bar["close"]
    prices.append(close)
    features = compute_features(list(prices), strategy.lookback)
    strategy.feature_log.append(
        {"timestamp": timestamp, "symbol": symbol, "features": features.copy()}
    )
    if not features:
        return

    prediction = compute_prediction(features)
    strategy.prediction_log.append(
        {"timestamp": timestamp, "symbol": symbol, "prediction": prediction}
    )
    position = broker.get_position(symbol)
    signal = compute_signal(
        prediction, strategy.threshold, bool(position and position.quantity > 0)
    )
    strategy.signal_log.append(
        {"timestamp": timestamp, "symbol": symbol, "signal": signal, "prediction": prediction}
    )
    if signal == "HOLD":
        return

    cash = broker.get_cash()
    position_quantity = int(position.quantity) if position else 0
    size = compute_size(signal, close, cash, position_quantity)
    if size <= 0:
        return
    side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
    order = broker.submit_order(symbol, size, side=side)
    strategy.order_log.append(fill_record(timestamp, symbol, signal, size, close, order, broker))


# %% [markdown]
# <a id="verifiable-strategy"></a>
#
# ### 可验证的策略
#
# 策略维护自身状态，并将各品种交给上方可观测的决策步骤逐一处理。


# %%
class VerifiableStrategy(Strategy):
    # 中文说明
    # 记录各阶段日志，以便比较回测与实盘的策略。
    """Strategy with stage logs for backtest-live comparison."""

    def __init__(self, lookback: int = 10, threshold: float = 0.02):
        self.lookback = lookback
        self.threshold = threshold
        self.prices: dict[str, deque] = {}
        self.feature_log: list[dict] = []
        self.prediction_log: list[dict] = []
        self.signal_log: list[dict] = []
        self.order_log: list[dict] = []

    def on_start(self, broker: Any) -> None:
        logger.info("VerifiableStrategy started")

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker: Any) -> None:
        for symbol, bar in data.items():
            process_symbol(self, timestamp, symbol, bar, broker)

    def on_end(self, broker: Any) -> None:
        logger.info("Strategy ended: %s orders", len(self.order_log))


# %% [markdown]
# <a id="2-create-test-data"></a>
#
# ## 2. 创建测试数据
#
# 构造两条流水线共同处理的确定性测试数据。
#
# 这里要求确定性，因为任何随机差异都会削弱“不一致是由某条代码路径导致”的因果联系。本笔记本要分离技术偏差，排除市场噪声。

# %% [markdown]
# 两条流水线读取相同的行情流，是一致性测试成立的前提；任何运行它的机器也都必须产生同一份数据。固定生成器种子只是容易的一半。另一个细节是每个品种的偏移量不能来自 Python 内置的 `hash()`：若解释器启动时没有固定 `PYTHONHASHSEED`，字符串的 `hash()` 会在进程间随机变化；而笔记本无法在已启动的解释器中为自身补设启动参数。这样两次运行就可能读取不同的行情流，出现差异也难以归因。因此这里明确写出各品种的偏移量。

# %%
set_global_seeds(SEED)

SYMBOLS = ["SPY", "QQQ"]
SYMBOL_OFFSETS = {"SPY": 101, "QQQ": 202}


# %%
def generate_test_data() -> list[tuple[datetime, dict]]:
    # 中文说明
    # 生成确定性的 OHLCV K 线。
    """Generate deterministic OHLCV bars."""
    data = []
    base_prices = {"SPY": 500.0, "QQQ": 400.0}

    for i in range(N_BARS):
        timestamp = datetime(2025, 1, 1, 10, 0) + timedelta(minutes=i)
        bar_data = {}

        for symbol in SYMBOLS:
            np.random.seed(SEED + i * 100 + SYMBOL_OFFSETS[symbol])
            # SPY 行情先涨后跌，QQQ 则构造相反的镜像路径，确保测试套件实际覆盖 BUY 与 SELL 订单，而不仅是 HOLD。
            regime = 1.0 if i < N_BARS // 2 else -1.0
            direction = regime if symbol == "SPY" else -regime
            change = direction * 0.004 + np.random.normal(0, 0.0005)
            base_prices[symbol] *= 1 + change
            price = base_prices[symbol]

            bar_data[symbol] = {
                "open": price * 0.999,
                "high": price * 1.002,
                "low": price * 0.998,
                "close": price,
                "volume": 1000000,
            }

        data.append((timestamp, bar_data))

    return data


# %%
TEST_DATA = generate_test_data()
# 显示文字：[通过] 已为 `{SYMBOLS}` 生成 `{len(TEST_DATA)}` 根测试 K 线
print(f"[OK] Generated {len(TEST_DATA)} test bars for {SYMBOLS}")

# %% [markdown]
# **观察结果：** 上方生成的 K 线为两个引擎建立了共享的输入行情流。正是因为输入相同，才可以把不一致归因于实现细节，而不是两个引擎面对了不同的市场状态。

# %% [markdown]
# <a id="3-run-backtest-pipeline"></a>
#
# ## 3. 运行回测流水线
#
# 回测生成参考输出。之后的每次比较都检查：在同一段合成行情上，实盘式路径是否再现了相同的特征值、预测与下单意图。


# %%
class TestDataFeed:
    # 中文说明
    # 用于重放测试数据的简单行情源。
    """Simple feed that replays test data."""

    def __init__(self, data: list):
        self._data = data
        self._index = 0
        self._running = False

    async def start(self):
        self._running = True
        self._index = 0

    def stop(self):
        self._running = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._running or self._index >= len(self._data):
            raise StopAsyncIteration
        timestamp, bar_data = self._data[self._index]
        self._index += 1
        await asyncio.sleep(0.001)  # 最小延迟
        return timestamp, bar_data, {}

    @property
    def stats(self):
        return {"bars": self._index}


# %% [markdown]
# <a id="in-memory-reference-broker"></a>
#
# ### 内存中的参考经纪商
#
# 参考经纪商按最新模拟价格立即成交，并更新一个虚拟组合。


# %%
class BacktestBroker:
    # 中文说明
    # 用于参考重放的最小同步经纪商。
    """Minimal synchronous broker for the reference replay."""

    order_prefix = "BT"

    def __init__(self):
        self._portfolio = VirtualPortfolio(initial_cash=100_000.0)
        self._prices: dict[str, float] = {}
        self._next_order_id = 1

    @property
    def positions(self):
        return self._portfolio.positions

    def get_position(self, asset):
        return self._portfolio.positions.get(asset)

    def get_cash(self):
        return self._portfolio.cash

    def update_price(self, symbol, price):
        self._prices[symbol] = price

    def submit_order(self, asset, quantity, side=None, **kwargs):
        price = self._prices.get(asset, 100.0)
        order_id = f"{self.order_prefix}-{self._next_order_id:04d}"
        self._next_order_id += 1
        order = Order(
            asset=asset,
            side=side or OrderSide.BUY,
            quantity=quantity,
            order_type=OrderType.MARKET,
            order_id=order_id,
            status=OrderStatus.FILLED,
            created_at=datetime.now(),
            filled_price=price,
            filled_quantity=quantity,
        )
        self._portfolio.process_fill(order)
        return order


# %% [markdown]
# <a id="backtest-driver"></a>
#
# ### 回测驱动程序
#
# 参考驱动程序记录所有阶段，不引入线程或风险控制封装。


# %%
backtest_strategy = VerifiableStrategy(lookback=10, threshold=0.01)


async def run_backtest():
    # 中文说明
    # 通过参考策略与经纪商重放固定的行情流。
    """Replay the fixed tape through the reference strategy and broker."""

    broker = BacktestBroker()
    backtest_strategy.on_start(broker)

    for timestamp, bar_data in TEST_DATA:
        for symbol, bar in bar_data.items():
            broker.update_price(symbol, bar["close"])
        backtest_strategy.on_data(timestamp, bar_data, {}, broker)

    backtest_strategy.on_end(broker)


# %%
print("BACKTEST PIPELINE")
backtest_executed = False
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        run_async(run_backtest())
    backtest_executed = True
except RuntimeError as _e:
    if "Timeout" in str(_e) or "task" in str(_e).lower():
        # 显示文字：已跳过异步回测（Papermill 环境）：`{_e}`
        print(f"Async backtest skipped (Papermill environment): {_e}")
    else:
        raise

# 显示文字：回测结果：
print("\nBacktest Results:")
# 显示文字：已计算的特征数：`{len(backtest_strategy.feature_log)}`
print(f"   Features computed: {len(backtest_strategy.feature_log)}")
# 显示文字：已生成的预测数：`{len(backtest_strategy.prediction_log)}`
print(f"   Predictions made: {len(backtest_strategy.prediction_log)}")
# 显示文字：已生成的信号数：`{len(backtest_strategy.signal_log)}`
print(f"   Signals generated: {len(backtest_strategy.signal_log)}")
# 显示文字：已提交的订单数：`{len(backtest_strategy.order_log)}`
print(f"   Orders submitted: {len(backtest_strategy.order_log)}")
if backtest_strategy.order_log:
    # 显示文字：最终现金：$`{backtest_strategy.order_log[-1]['cash']:,.2f}`
    print(f"   Final cash: ${backtest_strategy.order_log[-1]['cash']:,.2f}")
    # 显示文字：最终头寸：`{backtest_strategy.order_log[-1]['positions']}`
    print(f"   Final positions: {backtest_strategy.order_log[-1]['positions']}")

# %% [markdown]
# **观察结果：** 在固定合成行情上，回测给出了流水线每个阶段的参考计数。
#
# **交易含义：** 没有这种基准运行，就缺少双方认可的正确输出，后续实盘式运行若出现差异，也很难判断差异属于哪一类。
# %% [markdown]
# <a id="4-run-live-pipeline-simulated"></a>
#
# ## 4. 运行实盘流水线（模拟）
#
# 实盘流水线使用模拟基础设施，使笔记本能够单独检验框架行为，不引入经纪商或网络噪声。

# %%
print("\n" + "=" * 60)
# 显示文字：实盘流水线（模拟）
print("LIVE PIPELINE (Simulated)")
print("=" * 60)

live_strategy = VerifiableStrategy(lookback=10, threshold=0.01)


def _temporary_state_path() -> str:
    # 中文说明
    # 返回一个尚不存在的临时路径，用于 SafeBroker 状态文件。
    """Return a non-existent temporary path for SafeBroker state."""
    fd, name = tempfile.mkstemp(prefix="nb08_safe_broker_", suffix=".json")
    os.close(fd)
    Path(name).unlink(missing_ok=True)
    return name


# %% [markdown]
# 实盘式经纪商复用与参考经纪商相同的成交记账逻辑，额外提供 `SafeBroker` 所需的异步接口。


# %%
class LiveBroker(BacktestBroker):
    # 中文说明
    # 对内存参考经纪商的异步适配器。
    """Asynchronous adapter around the in-memory reference broker."""

    order_prefix = "LIVE"

    def __init__(self):
        super().__init__()
        self._connected = False

    @property
    def execution_capabilities(self):
        return frozenset()

    async def connect(self):
        self._connected = True

    async def disconnect(self):
        self._connected = False

    async def is_connected_async(self):
        return self._connected

    @property
    def pending_orders(self):
        return []

    async def get_positions_async(self):
        return self.positions

    async def get_account_value_async(self):
        return self._portfolio.cash

    async def get_cash_async(self):
        return self._portfolio.cash

    async def submit_order_async(self, asset, quantity, side=None, **kwargs):
        return self.submit_order(asset, quantity, side=side, **kwargs)

    async def cancel_order_async(self, order_id):
        return False

    async def close_position_async(self, asset):
        return None


# %% [markdown]
# 实盘驱动程序增加风险控制封装与同步策略适配器，然后重放同一份行情。


# %%
async def run_live():
    # 中文说明
    # 在固定行情流上经实盘式封装运行策略。
    """Run the strategy through the live-style wrapper on the fixed tape."""
    broker = LiveBroker()
    state_path = Path(_temporary_state_path())
    risk_config = LiveRiskConfig(
        shadow_mode=True,
        max_position_value=100_000.0,
        max_order_value=50_000.0,
        dedup_window_seconds=0.0,
        state_file=str(state_path),
    )
    safe_broker = SafeBroker(broker, risk_config)
    loop = asyncio.get_running_loop()
    wrapped_broker = ThreadSafeBrokerWrapper(safe_broker, loop)
    feed = TestDataFeed(TEST_DATA)
    try:
        await safe_broker.connect()
        live_strategy.on_start(wrapped_broker)
        await feed.start()
        async for timestamp, data, context in feed:
            for symbol, bar in data.items():
                broker.update_price(symbol, bar["close"])
                safe_broker.record_market_snapshot(symbol, bar["close"], timestamp)
            await asyncio.to_thread(live_strategy.on_data, timestamp, data, context, wrapped_broker)
        live_strategy.on_end(wrapped_broker)
    finally:
        feed.stop()
        await safe_broker.disconnect()
        state_path.unlink(missing_ok=True)


# %%
live_executed = False
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        run_async(run_live())
    live_executed = True
except RuntimeError as _e:
    if "Timeout" in str(_e) or "task" in str(_e).lower():
        # 显示文字：已跳过异步实盘测试（Papermill 环境）：`{_e}`
        print(f"Async live test skipped (Papermill environment): {_e}")
    else:
        raise

# 显示文字：实盘式运行结果：
print("\nLive Results:")
# 显示文字：已计算的特征数：`{len(live_strategy.feature_log)}`
print(f"   Features computed: {len(live_strategy.feature_log)}")
# 显示文字：已生成的预测数：`{len(live_strategy.prediction_log)}`
print(f"   Predictions made: {len(live_strategy.prediction_log)}")
# 显示文字：已生成的信号数：`{len(live_strategy.signal_log)}`
print(f"   Signals generated: {len(live_strategy.signal_log)}")
# 显示文字：已提交的订单数：`{len(live_strategy.order_log)}`
print(f"   Orders submitted: {len(live_strategy.order_log)}")
if live_strategy.order_log:
    # 显示文字：最终现金：$`{live_strategy.order_log[-1]['cash']:,.2f}`
    print(f"   Final cash: ${live_strategy.order_log[-1]['cash']:,.2f}")
    # 显示文字：最终头寸：`{live_strategy.order_log[-1]['positions']}`
    print(f"   Final positions: {live_strategy.order_log[-1]['positions']}")

# %% [markdown]
# **观察结果：** 使用同一数据进行实盘式重放，可得到第二套带有完整逐阶段观测记录的执行轨迹，使回测与实盘的差异成为能够直接测量的问题。
#
# **交易含义：** 技术一致性应在完全相同的输入上通过逐阶段日志验证，仅看汇总收益大致接近并不充分。
# %% [markdown]
# <a id="5-verification-tests"></a>
#
# ## 5. 验证测试
#
# 以下测试逐阶段比较回测与实盘输出。它们构成发布关卡，决定一致性要求是否满足。


# %%
TEST_NAMES = (
    "Feature Count Parity",
    "Feature Value Parity",
    "Prediction Parity",
    "Signal Parity",
    "Order Count Parity",
    "Order Fill Parity",
    "Cash Path Parity",
    "Position Path Parity",
    "Order ID Uniqueness",
)


# %% [markdown]
# 若任一路径被跳过，就生成明确的失败记录并保留原因，阻止该候选版本获准发布。


# %%
def skipped_results() -> list[VerificationResult]:
    # 中文说明
    # 任一重放未执行时，构造完整的失败结果集。
    """Build the complete failed result set when either replay did not execute."""
    message = "SKIPPED: one replay did not execute, so parity cannot be evaluated"
    return [
        VerificationResult(
            test_name=name,
            passed=False,
            expected="N/A",
            actual="N/A",
            message=message,
            skipped=True,
            expected_difference=name in EXPECTED_DIFFERENCE,
        )
        for name in TEST_NAMES
    ]


# %% [markdown]
# 先核对记录数，防止用 zip 逐值比较时把缺失的尾部记录掩盖掉。


# %%
def count_result(name: str, reference: list[dict], candidate: list[dict]) -> VerificationResult:
    # 中文说明
    # 比较同一流水线阶段两侧的完整记录数。
    """Compare complete record counts for one pipeline stage."""
    return VerificationResult(
        test_name=name,
        passed=len(reference) == len(candidate),
        expected=len(reference),
        actual=len(candidate),
        message=f"Backtest: {len(reference)}, Live: {len(candidate)}",
    )


# %% [markdown]
# 逐条核查记录时，同时比较身份标识与数值；仅对已明确列出的浮点字段使用容差。


# %%
def matching_records(
    reference: list[dict],
    candidate: list[dict],
    fields: tuple[str, ...],
    float_fields: tuple[str, ...] = (),
) -> int:
    # 中文说明
    # 统计在有序记录中，指定字段彼此匹配的记录数。
    """Count ordered records whose selected fields match."""
    matches = 0
    for left, right in zip(reference, candidate, strict=False):
        same = True
        for field in fields:
            if field in float_fields:
                same &= abs(float(left[field]) - float(right[field])) < 1e-10
            else:
                same &= left[field] == right[field]
        matches += int(same)
    return matches


# %% [markdown]
# 两侧日志为空或不相等时，序列检查都会失败，避免因无数据可比较而空泛地通过。


# %%
def sequence_result(
    name: str,
    reference: list[dict],
    candidate: list[dict],
    fields: tuple[str, ...],
    float_fields: tuple[str, ...] = (),
) -> VerificationResult:
    # 中文说明
    # 比较两个完整且有序的阶段日志。
    """Compare two complete, ordered stage logs."""
    matches = matching_records(reference, candidate, fields, float_fields)
    complete = bool(reference) and len(reference) == len(candidate)
    ratio = matches / len(reference) if complete else 0.0
    return VerificationResult(
        test_name=name,
        passed=ratio == 1.0,
        expected=1.0,
        actual=ratio,
        message=f"{matches}/{len(reference)} reference records match",
    )


# %% [markdown]
# 各路径还必须生成唯一订单标识符，便于追溯成交。


# %%
def unique_order_ids_result(reference: list[dict], candidate: list[dict]) -> VerificationResult:
    # 中文说明
    # 分别要求两条执行路径的订单 ID 都非空且唯一。
    """Require nonempty, unique order IDs independently on both execution paths."""
    reference_ids = [record["order_id"] for record in reference]
    candidate_ids = [record["order_id"] for record in candidate]
    passed = bool(reference_ids) and len(reference_ids) == len(set(reference_ids))
    passed &= bool(candidate_ids) and len(candidate_ids) == len(set(candidate_ids))
    return VerificationResult(
        test_name="Order ID Uniqueness",
        passed=passed,
        expected="unique IDs on both paths",
        actual=f"backtest={reference_ids}; live={candidate_ids}",
        message=f"Backtest: {len(set(reference_ids))}/{len(reference_ids)} unique; "
        f"Live: {len(set(candidate_ids))}/{len(candidate_ids)} unique",
    )


# %% [markdown]
# 第一组结果涵盖提交订单之前的特征、预测及信号。


# %%
def pipeline_results(bt: VerifiableStrategy, live: VerifiableStrategy) -> list[VerificationResult]:
    # 中文说明
    # 比较订单提交前的确定性决策流水线。
    """Compare the deterministic decision pipeline before order submission."""
    return [
        count_result("Feature Count Parity", bt.feature_log, live.feature_log),
        sequence_result(
            "Feature Value Parity",
            bt.feature_log,
            live.feature_log,
            ("timestamp", "symbol", "features"),
        ),
        sequence_result(
            "Prediction Parity",
            bt.prediction_log,
            live.prediction_log,
            ("timestamp", "symbol", "prediction"),
            ("prediction",),
        ),
        sequence_result(
            "Signal Parity",
            bt.signal_log,
            live.signal_log,
            ("timestamp", "symbol", "signal"),
        ),
    ]


# %% [markdown]
# 第二组检查已提交订单、实际成交与经纪商状态变化路径。


# %%
def execution_results(bt: VerifiableStrategy, live: VerifiableStrategy) -> list[VerificationResult]:
    # 中文说明
    # 比较订单成交及成交后的经纪商状态。
    """Compare order fills and post-fill broker state."""
    return [
        count_result("Order Count Parity", bt.order_log, live.order_log),
        sequence_result(
            "Order Fill Parity",
            bt.order_log,
            live.order_log,
            (
                "timestamp",
                "symbol",
                "signal",
                "size",
                "price",
                "status",
                "filled_quantity",
                "filled_price",
            ),
            ("price", "filled_price"),
        ),
        sequence_result("Cash Path Parity", bt.order_log, live.order_log, ("cash",), ("cash",)),
        sequence_result("Position Path Parity", bt.order_log, live.order_log, ("positions",)),
        unique_order_ids_result(bt.order_log, live.order_log),
    ]


# %% [markdown]
# 发布关卡合并两组结果。如果任一重放被跳过，就拒绝放行。


# %%
def run_verification_tests() -> list[VerificationResult]:
    # 中文说明
    # 运行所有约定的一致性检查。
    """Run the complete parity contract."""
    if not (backtest_executed and live_executed):
        return skipped_results()
    return pipeline_results(backtest_strategy, live_strategy) + execution_results(
        backtest_strategy, live_strategy
    )


# %% [markdown]
# 面向读者的报告展示每项检查，包括被跳过以及预先约定存在差异的阶段。


# %%
print("\n" + "=" * 60)
print("VERIFICATION RESULTS")
print("=" * 60)
results = run_verification_tests()


# %% [markdown]
# 使用精简状态标签，使详细表格在笔记本或 CI 输出中都便于阅读。


# %%
def result_status(result: VerificationResult) -> str:
    if result.skipped:
        return "[SKIP]"
    if result.passed:
        return "[OK] PASS"
    if result.expected_difference:
        return "[EXPECTED] DIFF"
    return "[FAIL] FAIL"


# %%
for result in results:
    print(f"\n{result_status(result)}: {result.test_name}")
    print(f"   {result.message}")
    if not result.passed and not result.skipped:
        print(f"   Expected: {result.expected}")
        print(f"   Actual: {result.actual}")

# %% [markdown]
# **观察结果：** 验证代码将多个一致性问题转化为明确的通过或失败判断，产生可由 CI 系统强制执行的部署就绪标准。
#
# **交易含义：** 如果一致性检查没有自动化，团队最终可能在时间压力下跳过它们，回测与实盘的落差就会在运行中突然显现。
# %% [markdown]
# <a id="6-regression-test-output"></a>
#
# ## 6. 回归测试输出
#
# 以下汇总面向 CI 集成，能让笔记本作为可复现的部署关卡使用。

# %%
print("\n" + "=" * 60)
print("CI REGRESSION TEST SUMMARY")
print("=" * 60)

# CI 只统计实际执行且不属于 EXPECTED_DIFFERENCE 的测试。跳过的测试与明确约定的差异都不占用通过/失败名额。目前本套件预期不存在差异。
gate_results = [r for r in results if not r.skipped and not r.expected_difference]
passed = sum(1 for r in gate_results if r.passed)
failed = sum(1 for r in gate_results if not r.passed)
skipped = sum(1 for r in results if r.skipped)
expected_diff = sum(1 for r in results if r.expected_difference)

# 显示文字：已通过的必过检查：`{passed}`/`{len(gate_results)}`
print(f"\nGate tests passed:  {passed}/{len(gate_results)}")
# 显示文字：未通过的必过检查：`{failed}`/`{len(gate_results)}`
print(f"Gate tests failed:  {failed}/{len(gate_results)}")
# 显示文字：预期差异（仅供参考）：`{expected_diff}`
print(f"Expected differences (informational): {expected_diff}")
print(f"Skipped:           {skipped}")

if skipped == len(results):
    print("\n[FAIL] LIVE PIPELINE NOT EXECUTED")
    # 显示文字：无法评估一致性；候选版本不能进入下一发布阶段
    print("   Parity could not be evaluated; this candidate cannot be promoted")
    exit_code = 1
elif failed == 0 and len(gate_results) > 0:
    print("\n[OK] ALL GATED VERIFICATION TESTS PASSED")
    # 显示文字：已确认回测与实盘流水线技术一致
    print("   Technical parity confirmed between backtest and live pipelines")
    exit_code = 0
else:
    print("\n[FAIL] VERIFICATION FAILED")
    # 显示文字：实盘部署前，请调查未通过的测试
    print("   Investigate failing tests before deploying live")
    for r in gate_results:
        if not r.passed:
            print(f"   - {r.test_name}: {r.message}")
    exit_code = 1

# 显示文字：退出码：`{exit_code}`
print(f"\nExit code: {exit_code}")

# %% [markdown]
# **观察结果：** CI 风格的汇总将笔记本结果转化为机器可读的发布条件。
#
# **交易含义：** 只有能向自动化工具清楚表达一致性成功或失败的代码路径，才应获准进入生产环境。
# %% [markdown]
# <a id="pytest-assertion-pattern"></a>
#
# ## Pytest 断言写法
#
# 在库的测试套件中，可以直接断言同样的一致性条件。下面的写法对应于将本笔记本改造为 CI 测试后，项目中的 `tests/live/test_parity.py` 应包含的内容。


# %%
def test_parity_gate(results: list[VerificationResult]) -> None:
    # 中文说明
    # 用于一致性关卡的 Pytest 断言写法。
    #
    # 若跳过一条流水线，一致性没有得到评估，因此须阻止发布。EXPECTED_DIFFERENCE 结果仅供参考，只有被列入发布关卡的测试才必须通过。
    """Pytest assertion pattern for the parity gate.

    A skipped pipeline blocks promotion because parity was not evaluated.
    EXPECTED_DIFFERENCE results are informational. Only gated results must pass.
    """
    if all(r.skipped for r in results):
        raise AssertionError("Live pipeline did not execute; parity gate is incomplete")

    gated = [r for r in results if not r.skipped and not r.expected_difference]
    failed = [r for r in gated if not r.passed]
    assert not failed, "Parity gate failed: " + ", ".join(r.test_name for r in failed)


if __name__ == "__main__":
    test_parity_gate(results)

# %%
print("\n" + "=" * 60)
print("PIPELINE VERIFICATION COMPLETE")
print("=" * 60)
if skipped == len(results):
    # 显示文字：结果：[失败] 实盘流水线未执行
    print("Result: [FAIL] live pipeline did not execute")
elif failed == 0:
    # 显示文字：结果：[通过] 必过测试 `{passed}`/`{len(gate_results)}` 项通过；有 `{expected_diff}` 项预期差异
    print(
        f"Result: [OK] {passed}/{len(gate_results)} gated tests passed; "
        f"{expected_diff} expected differences"
    )
else:
    # 显示文字：结果：[失败] 必过测试 `{failed}`/`{len(gate_results)}` 项未通过
    print(f"Result: [FAIL] {failed}/{len(gate_results)} gated tests failed")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **四个一致性阶段各能捕捉不同类型的缺陷。** 特征一致性暴露数据排序及浮点运算顺序问题；预测一致性发现模型版本或预处理的偏离；信号一致性捕捉阈值和持仓状态错误；订单一致性检查规模计算及舍入差异。
# - **发现不匹配就应当失败，除非另有独立约定证明该差异合理。** 两侧读取相同的行情流，特征数量、身份标识和值都必须匹配，测试不会豁免预热阶段的差异。
# - **跳过不能算通过。** 如果 Papermill 的异步限制导致实盘流水线无法执行，测试套件会报告 `FAIL`，而不会拿一份空日志做对比并宣布通过。只有两条路径都运行后，候选版本才能继续接受评估。
# - **确定性数据仍须真正触及决策分支。** 固定各品种的种子偏移，与包含两个行情阶段的固定序列结合，既能跨进程复现，也保证确实能比较 BUY 与 SELL 动作。
#
# **下一步：** 将同一套一致性测试扩展到真实特征流水线和已保存的模型文件；每次修改经纪商封装、头寸规模逻辑或预处理代码后都应重跑。
