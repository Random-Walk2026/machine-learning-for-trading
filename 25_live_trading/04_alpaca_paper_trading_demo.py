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
# <a id="alpaca-paper-trading-demo"></a>
#
# # Alpaca 模拟盘交易演示
#
# **Docker 镜像**：`ml4t`
#
# **对应书中章节**：第 25 章第 25.3 节（接入 Alpaca）
#
# [`03_ib_paper_trading_demo`](03_ib_paper_trading_demo.ipynb) 将同一策略接入了 Interactive Brokers。本笔记本将它接入 Alpaca，值得注意的是，改动很少：只换了券商类和行情源类，`Strategy`、影子模式和订单日志都和原来一样。两家券商的接入成本不同，策略需要了解的券商细节却没有变化。
#
# 即使没有 Alpaca 账户，本笔记本也能按默认设置运行。离线路径使用模拟券商处理可复现的 K 线数据，因此既可以在持续集成环境中执行，也方便从未注册过任何服务的读者跟着学习。这条路径实际演示了策略接口的行为，但凡涉及 Alpaca 本身的行为都只是模拟。笔记本在每一步都明确区分了两者。
#
# **学习目标**
# - 在允许策略接入券商之前，分别检查环境、SDK 和账户状态，每一项都必须单独通过检查
# - 让策略在影子模式下运行，使订单只记入日志，始终不发送
# - 使用模拟券商时，分清一次运行验证了什么，又仅仅演练了什么
#
# **先修内容**：参见 [`01_unified_framework_demo`](01_unified_framework_demo.ipynb)，了解共用的 `Strategy` 接口。只有默认关闭的实时接入路径才需要 Alpaca 模拟盘账户和 `ALPACA_API_KEY` / `ALPACA_SECRET_KEY`。

# %%
# 中文说明
# 将 ml4t 策略接入 Alpaca，并使用影子模式进行风险控制。
"""Connect ml4t strategies to Alpaca with shadow-mode risk controls."""

import asyncio
import logging
import os
import warnings
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from async_utils import run_async
from ml4t.backtest import OrderSide, Strategy

from utils.paths import display_path, get_output_dir
from utils.reproducibility import set_global_seeds

# 券商适配器会引入 websockets 的 legacy 模块，该模块在导入时就会发出弃用警告，
# 因此过滤器必须在导入前生效，导入后再设置就晚了。这条警告来自库本身，
# 与本笔记本无关，也不影响任何运行结果。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

# alpaca-py 是可选的券商 SDK，模拟路径无需安装它也能运行。
# 本笔记本只有这一处使用 try/except 处理可选依赖的导入。
HAS_ALPACA_SDK = False
try:
    import alpaca  # noqa: F401
    from alpaca.trading.client import TradingClient
    from ml4t.live import AlpacaBroker, AlpacaDataFeed, LiveEngine, LiveRiskConfig
    from ml4t.live.safety import SafeBroker

    HAS_ALPACA_SDK = True
except ImportError:
    pass

# 为本笔记本单独设置日志记录器：一旦导入的库为根日志记录器添加了处理器，
# basicConfig 就不会再起作用。此时重新配置根日志记录器，要么没有效果，
# 要么会让每一行日志都打印两次。
logger = logging.getLogger("alpaca_paper_demo")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(_handler)
logging.getLogger("alpaca").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

if HAS_ALPACA_SDK:
    # 显示文字：[OK] 已导入 ml4t.live 的 Alpaca 组件
    print("[OK] ml4t.live Alpaca components imported")
else:
    # 显示文字：未安装 Alpaca SDK（uv add alpaca-py），仅运行模拟
    print("Alpaca SDK not installed (uv add alpaca-py); running simulation only")

# %% tags=["parameters"]
DEMO_DURATION_SECONDS = 60
MAX_SYMBOLS = 0
SIMULATION_STEPS = 10
LIVE_FEED = 0  # 须显式启用；默认离线运行，不会发送真实订单
SEED = 42

# %% [markdown]
# 首先根据运行环境覆盖一项设置。Alpaca 的 WebSocket 循环与无界面笔记本运行器设置的嵌套事件循环不兼容：`asyncio.wait_for` 无法可靠地取消内层流式任务，因此无人值守的运行即使超过设定时限也可能一直无法结束。检测到该运行器时，笔记本会关闭实时行情源，执行模拟路径。交互式 Jupyter 会话不受影响。
#
# 在无法可靠控制自身运行时长的环境中，默认强制采用安全路径是合理的。程序会在输出中说明这一选择，而不会悄然切换分支。

# %%
if os.environ.get("ML4T_HEADLESS_PAPERMILL") == "1":
    LIVE_FEED = 0
    # 显示文字：检测到 papermill 正在无界面运行：已禁用 LIVE_FEED，将执行模拟路径
    print("Headless papermill detected: LIVE_FEED disabled, simulated path will run")

set_global_seeds(SEED)

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
PAPER_TRADING = True

ALL_SYMBOLS = ["SPY", "QQQ", "IWM"]
SYMBOLS = ALL_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_SYMBOLS.copy()

# %% [markdown]
# <a id="1-credential-verification"></a>
#
# ## 1. 验证凭据
#
# Alpaca 使用 API 密钥进行身份验证。使用模拟盘时：
# - 在 https://alpaca.markets 注册
# - 在控制台生成 API 密钥
# - 设置环境变量（切勿将密钥硬编码！）


# %%
def verify_credentials():
    # 中文说明
    # 检查 API 凭据和 SDK 是否可用。
    """Check that API credentials and SDK are available."""
    if not HAS_ALPACA_SDK:
        print("\n" + "=" * 60)
        print("ALPACA SDK NOT INSTALLED")
        print("=" * 60)
        # 显示文字：要连接 Alpaca，请安装 SDK：
        print("\nTo connect to Alpaca, install the SDK:")
        print("   uv add alpaca-py")
        # 显示文字：正在演示模式下使用模拟券商运行……
        print("\nRunning in DEMO MODE with simulated broker...")
        return False

    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        print("\n" + "=" * 60)
        print("ALPACA CREDENTIALS NOT FOUND")
        print("=" * 60)
        # 显示文字：要通过真实的 Alpaca 连接运行本笔记本：
        print("\nTo run this notebook with real Alpaca connection:")
        print("1. Create an Alpaca account at https://alpaca.markets")
        # 显示文字：2. 在控制台生成 API 密钥
        print("2. Generate API keys in the dashboard")
        # 显示文字：3. 设置环境变量：
        print("3. Set environment variables:")
        print("   export ALPACA_API_KEY='PKXXXXXXXX'")
        print("   export ALPACA_SECRET_KEY='xxxxxxxxxx'")
        print("\nRunning in DEMO MODE with simulated broker...")
        return False

    print("\n" + "=" * 60)
    print("ALPACA CREDENTIALS VERIFIED")
    print("=" * 60)
    # 显示文字：模拟盘交易：`{('YES' if PAPER_TRADING else 'NO (LIVE!)')}`
    print(f"Paper Trading: {'YES' if PAPER_TRADING else 'NO (LIVE!)'}")
    return True


HAS_CREDENTIALS = verify_credentials()

# %% [markdown]
# **观察结果**：凭据检查会明确区分 SDK 缺失和密钥缺失，因此在笔记本连接券商之前，就能看出程序将以哪种模式运行。
#
# **对交易的启示**：用于实盘的笔记本应始终明确显示当前是否已通过身份验证、是否在影子模式下运行，或是否完全采用模拟，因为这些状态决定了每一步后续操作的运行风险。
# %% [markdown]
# <a id="2-connect-to-alpaca"></a>
#
# ## 2. 连接 Alpaca
#
# AlpacaBroker 类负责：
# - 通过 REST API 处理订单并获取账户信息
# - 通过 WebSocket 接收实时订单更新
# - 自动同步持仓和订单


# %%
def get_alpaca_account_snapshot():
    # 中文说明
    # 获取账户快照，无需启动与券商的流式会话。
    """Fetch an account snapshot without starting the streaming broker session."""
    if not HAS_CREDENTIALS:
        return None, None, None, None

    print("\n" + "=" * 60)
    print("CONNECTING TO ALPACA")
    print("=" * 60)

    trading_client = TradingClient(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=PAPER_TRADING,
    )
    account = trading_client.get_account()
    raw_positions = trading_client.get_all_positions()

    broker = AlpacaBroker(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=PAPER_TRADING,
    )

    # 显示文字：已连接到 Alpaca
    print("\nConnected to Alpaca")
    # 显示文字：模拟盘交易：`{('YES' if PAPER_TRADING else 'NO')}`
    print(f"   Paper Trading: {'YES' if PAPER_TRADING else 'NO'}")

    nlv = float(account.equity)
    cash = float(account.cash)

    print("\nACCOUNT READINESS")
    # 显示文字：已收到账户数值：[OK]
    print("   Account values received: [OK]")

    # 获取持仓
    positions = {
        position.symbol: {
            "quantity": float(position.qty),
            "entry_price": float(position.avg_entry_price),
            "current_price": float(position.current_price or position.avg_entry_price),
        }
        for position in raw_positions
    }
    # 显示文字：已收到的未平仓头寸数量：`{len(positions)}`
    print(f"   Open positions received: {len(positions)}")

    return broker, nlv, cash, positions


# 建立连接
if LIVE_FEED and HAS_CREDENTIALS and HAS_ALPACA_SDK:
    try:
        broker, nlv, cash, positions = get_alpaca_account_snapshot()
    except Exception as e:
        # 显示文字：连接失败：`{e}`
        print(f"\nConnection failed: {e}")
        print("\nTroubleshooting:")
        # 显示文字：1. API 密钥是否正确？
        print("1. Are your API keys correct?")
        # 显示文字：2. 账户是否已开通模拟盘交易？
        print("2. Is your account enabled for paper trading?")
        print("3. Check https://status.alpaca.markets for outages")
        raise RuntimeError("Alpaca paper session unavailable") from e
else:
    broker = None
    # 显示文字：已选择离线模式，未向 Alpaca 发出账户查询请求。
    print("Offline mode selected; no Alpaca account request was made.")

# %% [markdown]
# **观察结果**：账户摘要确认，券商适配器提供的现金余额、账户净值和持仓状态，正是策略在本次会话中随后要用到的数据。
#
# **对交易的启示**：实盘策略在开始监听行情之前，应先确认券商账户快照合理。否则，即使信号正确，也可能根据过时的持仓信息发送订单。
# %% [markdown]
# <a id="3-etf-momentum-strategy"></a>
#
# ## 3. ETF 动量策略
#
# 这套策略与回测所用的策略**完全相同**。
# 这里沿用 ETF 案例研究中的 SPY、QQQ 和 IWM。


# %%
class ETFMomentumStrategy(Strategy):
    # 中文说明
    # 用于实盘交易的 ETF 动量策略。
    #
    # 跟踪各只 ETF 的 5 日动量，
    # 在动量越过阈值时生成信号。
    #
    # 这就是回测所用的同一份代码，转到实盘无需任何改动！
    """ETF momentum strategy for live trading.

    Tracks 5-day momentum across ETFs and generates signals
    when momentum crosses thresholds.

    This is the SAME code used in backtest - zero changes for live!
    """

    def __init__(self, lookback: int = 5, threshold: float = 0.02, position_size: int = 10):
        self.lookback = lookback
        self.threshold = threshold
        self.position_size = position_size
        self.prices: dict[str, list[float]] = {}
        self.signals: list[dict] = []

    def on_start(self, broker):
        # 中文说明
        # 引擎启动时调用。
        """Called when engine starts."""
        logger.info(f"Strategy started: ETFMomentum(lookback={self.lookback})")
        for symbol in SYMBOLS:
            self.prices[symbol] = []

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        # 中文说明
        # 每收到一根 K 线时调用。
        #
        # 参数：
        #     timestamp: K 线时间戳
        #     data: {symbol: {'open', 'high', 'low', 'close', 'volume'}}
        #     context: 附加元数据（vwap、trade_count 等）
        #     broker: 券商实例（同步接口）
        """Called for each bar.

        Args:
            timestamp: Bar timestamp
            data: {symbol: {'open', 'high', 'low', 'close', 'volume'}}
            context: Additional metadata (vwap, trade_count, etc.)
            broker: Broker instance (sync interface)
        """
        for symbol, bar in data.items():
            if symbol not in self.prices:
                self.prices[symbol] = []

            close = bar["close"]
            self.prices[symbol].append(close)

            # 计算动量
            if len(self.prices[symbol]) > self.lookback:
                old_price = self.prices[symbol][-self.lookback - 1]
                momentum = (close - old_price) / old_price

                # 获取当前持仓
                position = broker.get_position(symbol)
                has_position = position is not None and position.quantity > 0

                # 生成信号
                if momentum > self.threshold and not has_position:
                    signal = {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "BUY",
                        "momentum": momentum,
                        "price": close,
                    }
                    self.signals.append(signal)
                    logger.info(f"BUY {symbol}: Momentum {momentum:.2%} > {self.threshold:.2%}")
                    broker.submit_order(symbol, self.position_size, side=OrderSide.BUY)

                elif momentum < -self.threshold and has_position:
                    signal = {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "SELL",
                        "momentum": momentum,
                        "price": close,
                    }
                    self.signals.append(signal)
                    logger.info(f"SELL {symbol}: Momentum {momentum:.2%} < -{self.threshold:.2%}")
                    broker.submit_order(symbol, self.position_size, side=OrderSide.SELL)

    def on_end(self, broker):
        # 中文说明
        # 引擎停止时调用。
        """Called when engine stops."""
        logger.info(f"Strategy ended. Signals generated: {len(self.signals)}")


# %% [markdown]
# <a id="structured-signal-and-order-log"></a>
#
# ### 结构化信号与订单日志
#
# 实时接入路径和模拟路径都会汇总信号与下单意图，存入 Polars 数据框。这样，无论使用 Alpaca 还是笔记本内的模拟券商，审阅者都能以相同的数据格式查看策略在每一步做出的决定。


# %%
def signals_to_frame(signals: list[dict]) -> pl.DataFrame:
    # 中文说明
    # 将策略累积的信号转换为 Polars 数据框以供展示。
    """Render the strategy's signal accumulator as a Polars frame for display."""
    if not signals:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime,
                "symbol": pl.String,
                "action": pl.String,
                "momentum": pl.Float64,
                "price": pl.Float64,
            }
        )
    return pl.DataFrame(signals)


# %% [markdown]
# <a id="4-safe-broker-configuration"></a>
#
# ## 4. 配置券商风控
#
# 在接入实盘前，我们用 `SafeBroker` 封装券商接口，以提供以下功能：
# - 影子模式（仅生成虚拟订单）
# - 持仓限额
# - 下单频率限制
# - 交易紧急停止开关


# %%
def create_safe_broker(underlying_broker):
    # 中文说明
    # 按风控配置创建 SafeBroker。
    """Create SafeBroker with risk configuration."""
    risk_state_path = get_output_dir(25, "alpaca_paper_demo") / "risk_state.json"
    risk_config = LiveRiskConfig(
        shadow_mode=True,  # 重要：仅生成虚拟订单！
        max_position_value=50_000.0,
        max_order_value=10_000.0,
        max_orders_per_minute=10,
        dedup_window_seconds=0.0,  # 演示时禁用去重
        state_file=str(risk_state_path),
    )

    safe_broker = SafeBroker(underlying_broker, risk_config)

    print("\n" + "=" * 60)
    print("RISK CONFIGURATION (SHADOW MODE)")
    print("=" * 60)
    # 显示文字：影子模式：已启用（不发送真实订单）
    print("   Shadow Mode: ENABLED (no real orders)")
    # 显示文字：持仓市值上限：$`{risk_config.max_position_value:,.0f}`
    print(f"   Max Position Value: ${risk_config.max_position_value:,.0f}")
    # 显示文字：单笔订单金额上限：$`{risk_config.max_order_value:,.0f}`
    print(f"   Max Order Value: ${risk_config.max_order_value:,.0f}")
    # 显示文字：下单频率上限：`{risk_config.max_orders_per_minute}` 笔/分钟
    print(f"   Rate Limit: {risk_config.max_orders_per_minute}/minute")
    # 显示文字：风控状态：`{display_path(risk_state_path)}`
    print(f"   Risk State: {display_path(risk_state_path)}")

    return safe_broker, risk_config


# %% [markdown]
# **观察结果**：在实时行情源开始推送数据之前，输出的风控配置就已显示影子模式的状态和风险敞口限额。
#
# **对交易的启示**：券商接口的封装层应明确显示当前生效的限制，因为实盘部署是否安全，取决于运行时实际启用的风控措施。
# %% [markdown]
# <a id="5-real-time-data-feed"></a>
#
# ## 5. 实时行情源
#
# AlpacaDataFeed 可订阅以下实时市场数据：
# - **K 线**：汇总开盘价、最高价、最低价、收盘价和成交量（OHLCV，默认周期为 1 分钟）
# - **报价**：买卖报价及各自的挂单量
# - **成交**：逐笔成交记录
#
# 数据来源：
# - **IEX**：免费，部分标的的行情延迟 15 分钟
# - **SIP**：付费，提供所有交易所的实时行情


# %% [markdown]
# <a id="simulated-path-flat-dict-portfolio"></a>
#
# ### 模拟路径：用扁平字典表示投资组合
#
# 缺少凭据或 SDK 时，演示会使用笔记本内的一个极简模拟券商。投资组合采用扁平字典（`{"cash": float, "positions": {symbol: {qty, entry_price}}}`），而非嵌套的数据类，这样就能将模拟状态直接读入 Polars 数据框，与实时接入路径的结果并列展示。


# %%
class MockBroker:
    # 中文说明
    # 供无凭据模拟路径使用的极简同步券商接口。
    #
    # 投资组合采用扁平字典，便于查看模拟状态。这里有意不用 SafeBroker 封装，
    # 因为影子模式要求使用最新报价，
    # 而模拟过程不产生这类报价。
    """Minimal sync broker for the no-credential simulation path.

    The portfolio is a flat dict to keep the simulation state inspectable; it is
    intentionally not a SafeBroker wrapper because shadow-mode requires fresh
    quotes that the simulation does not produce.
    """

    REF_PRICES = {"SPY": 600.0, "QQQ": 520.0, "IWM": 225.0}

    def __init__(self, initial_cash: float = 100_000.0):
        self.portfolio = {"cash": initial_cash, "positions": {}}
        self.order_log: list[dict] = []
        self.current_prices = dict(self.REF_PRICES)
        self.current_timestamp = datetime(2025, 1, 2, tzinfo=UTC)

    def update_market(self, timestamp: datetime, prices: dict[str, float]) -> None:
        # 中文说明
        # 更新模拟行情，供后续订单成交时使用。
        """Update the simulated market used for subsequent fills."""
        self.current_timestamp = timestamp
        self.current_prices.update(prices)

    def get_position(self, symbol: str):
        pos = self.portfolio["positions"].get(symbol)
        if pos is None:
            return None

        class _PosView:
            quantity = pos["quantity"]

        return _PosView()

    def submit_order(self, asset: str, quantity: int, side=None, **kwargs) -> dict:
        price = self.current_prices[asset]
        if isinstance(side, OrderSide):
            side_name = side.value.upper()
        elif side is None:
            side_name = "BUY"
        else:
            side_name = str(getattr(side, "value", side)).upper()
        status = "rejected"
        if side is None or side == OrderSide.BUY:
            cost = quantity * price
            if cost <= self.portfolio["cash"]:
                self.portfolio["cash"] -= cost
                pos = self.portfolio["positions"].get(asset)
                if pos is None:
                    self.portfolio["positions"][asset] = {
                        "quantity": quantity,
                        "entry_price": price,
                    }
                else:
                    total_qty = pos["quantity"] + quantity
                    avg = (pos["quantity"] * pos["entry_price"] + quantity * price) / total_qty
                    self.portfolio["positions"][asset] = {
                        "quantity": total_qty,
                        "entry_price": avg,
                    }
                status = "filled"
        elif side == OrderSide.SELL:
            pos = self.portfolio["positions"].get(asset)
            if pos is not None and pos["quantity"] >= quantity:
                self.portfolio["cash"] += quantity * price
                remaining = pos["quantity"] - quantity
                if remaining == 0:
                    del self.portfolio["positions"][asset]
                else:
                    self.portfolio["positions"][asset] = {
                        "quantity": remaining,
                        "entry_price": pos["entry_price"],
                    }
                status = "filled"
        else:
            status = "unsupported"
        order = {
            "order_id": f"SIM-{len(self.order_log) + 1}",
            "timestamp": self.current_timestamp,
            "symbol": asset,
            "side": side_name,
            "quantity": quantity,
            "price": price,
            "status": status,
        }
        self.order_log.append(order)
        return order


# %% [markdown]
# <a id="live-path-engine-wiring"></a>
#
# ### 实时接入路径：连接引擎组件
#
# 实时接入路径将各组件连接为 `AlpacaDataFeed > SafeBroker > LiveEngine`。每个辅助函数都很短，一眼就能看懂。只有 `run_engine_for_duration` 采用异步方式，`display_engine_results` 则只对结果做只读后处理。


# %%
def create_alpaca_engine(strategy):
    # 中文说明
    # 将 AlpacaDataFeed、SafeBroker 和 LiveEngine 连接起来。
    """Build the AlpacaDataFeed, SafeBroker, and LiveEngine wiring."""
    safe_broker, _ = create_safe_broker(broker)
    feed = AlpacaDataFeed(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        symbols=SYMBOLS,
        data_type="bars",
        feed="iex",
    )
    engine = LiveEngine(strategy=strategy, broker=safe_broker, feed=feed)
    # Alpaca SDK 在 nest_asyncio 下会频繁重试，因此抑制重试日志输出。
    for name in [
        "alpaca",
        "alpaca.data",
        "alpaca.data.live",
        "alpaca.data.live.websocket",
        "alpaca.trading.stream",
        "websockets",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)
    return engine, safe_broker, feed


# %%
async def run_engine_for_duration(engine, duration_s: int):
    # 中文说明
    # 让引擎建立连接并处理数据流，最长运行 `duration_s` 秒。
    """Connect the engine and let it stream for at most `duration_s` seconds."""
    await asyncio.wait_for(engine.connect(), timeout=10)
    try:
        await asyncio.wait_for(engine.run(), timeout=duration_s)
    except TimeoutError:
        # 显示文字：已达到演示时限（`{duration_s}` 秒）
        print(f"Demo duration ({duration_s}s) reached")


# %%
def display_engine_results(strategy, safe_broker, feed, engine):
    # 中文说明
    # 打印引擎统计信息，并以 Polars 数据框展示策略的信号日志。
    """Print engine stats and render the strategy's signal log as a Polars frame."""
    # 显示文字：引擎统计信息：
    print("Engine stats:", {k: engine.stats[k] for k in list(engine.stats)[:6]})
    # 显示文字：行情源统计信息：
    print("Feed stats: ", {k: feed.stats[k] for k in list(feed.stats)[:6]})

    vp = safe_broker._virtual_portfolio
    # 显示文字：虚拟投资组合现金余额：$`{vp.cash:,.2f}`
    print(f"Virtual Portfolio cash: ${vp.cash:,.2f}")
    for symbol, pos in vp.positions.items():
        value = pos.quantity * (pos.current_price or pos.entry_price)
        print(f"   {symbol}: {pos.quantity} shares @ ${pos.entry_price:.2f} = ${value:,.2f}")

    # 显示文字：信号数：`{len(strategy.signals)}`
    print(f"\nSignals: {len(strategy.signals)}")
    return signals_to_frame(strategy.signals)


# %%
async def run_live_demo_with_feed():
    # 中文说明
    # 根据显式设置，执行 Alpaca 接入路径或离线模拟路径。
    """Run the explicitly selected Alpaca or offline simulation path."""
    if not LIVE_FEED:
        # 显示文字：LIVE_FEED=`{LIVE_FEED}`：正在运行离线模拟
        print(f"LIVE_FEED={LIVE_FEED}: running the offline simulation")
        return await run_simulated_demo()
    if not HAS_CREDENTIALS or broker is None:
        raise RuntimeError("LIVE_FEED requires the Alpaca SDK and paper credentials")

    # 显示文字：实盘交易演示（影子模式）
    print("LIVE TRADING DEMO (Shadow Mode)")
    strategy = ETFMomentumStrategy(lookback=5, threshold=0.02, position_size=10)
    engine, safe_broker, feed = create_alpaca_engine(strategy)
    # 显示文字：正在启动实盘引擎，运行时长为 `{DEMO_DURATION_SECONDS}` 秒，监控标的为 `{', '.join(SYMBOLS)}`
    print(f"Starting live engine for {DEMO_DURATION_SECONDS}s; watching {', '.join(SYMBOLS)}")

    try:
        await run_engine_for_duration(engine, DEMO_DURATION_SECONDS)
    finally:
        feed.stop()
    return display_engine_results(strategy, safe_broker, feed, engine), pl.DataFrame()


# %%
async def run_simulated_demo() -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 使用以扁平字典保存投资组合的 MockBroker 运行策略，并返回信号日志。
    """Run the strategy against the flat-dict MockBroker; return the signal log."""
    # 显示文字：模拟演示（无 Alpaca 实时行情）
    print("SIMULATED DEMO (no live Alpaca feed)")
    strategy = ETFMomentumStrategy(lookback=3, threshold=0.01, position_size=10)
    mock_broker = MockBroker()
    strategy.on_start(mock_broker)

    set_global_seeds(SEED)
    base_prices = dict(MockBroker.REF_PRICES)
    start = datetime(2025, 1, 2, 14, 30, tzinfo=UTC)
    for step in range(SIMULATION_STEPS):
        timestamp = start + timedelta(minutes=step)
        data = {}
        for symbol in SYMBOLS:
            base_prices[symbol] *= 1 + np.random.normal(0.001, 0.01)
            data[symbol] = {
                "open": base_prices[symbol] * 0.999,
                "high": base_prices[symbol] * 1.002,
                "low": base_prices[symbol] * 0.998,
                "close": base_prices[symbol],
                "volume": int(np.random.randint(100000, 1000000)),
            }
        mock_broker.update_market(timestamp, {symbol: bar["close"] for symbol, bar in data.items()})
        strategy.on_data(timestamp, data, {}, mock_broker)
    strategy.on_end(mock_broker)

    # 显示文字：模拟现金余额：$`{mock_broker.portfolio['cash']:,.2f}`
    print(f"Simulated cash: ${mock_broker.portfolio['cash']:,.2f}")
    for symbol, pos in mock_broker.portfolio["positions"].items():
        value = pos["quantity"] * pos["entry_price"]
        print(f"   {symbol}: {pos['quantity']} shares @ ${pos['entry_price']:.2f} = ${value:,.2f}")
    # 显示文字：信号数：`{len(strategy.signals)}`；订单数：`{len(mock_broker.order_log)}`
    print(f"Signals: {len(strategy.signals)}; Orders: {len(mock_broker.order_log)}")

    signal_frame = signals_to_frame(strategy.signals)
    order_frame = (
        pl.DataFrame(mock_broker.order_log)
        if mock_broker.order_log
        else pl.DataFrame(
            schema={
                "order_id": pl.String,
                "timestamp": pl.Datetime,
                "symbol": pl.String,
                "side": pl.String,
                "quantity": pl.Int64,
                "price": pl.Float64,
                "status": pl.String,
            }
        )
    )
    return signal_frame, order_frame


# %%
# 运行演示
demo_signal_log, demo_order_log = run_async(run_live_demo_with_feed())
demo_signal_log

# %%
demo_order_log

# %% [markdown]
# **观察结果**：程序明确标出了所选的执行模式。离线路径通过一个可查看内部状态的模拟券商运行同一策略接口，而须显式启用的实时接入路径还加入了 `SafeBroker` 和 Alpaca 的通信控制机制。
#
# **对交易的启示**：让实时接入路径和模拟路径保持相同的结构，有助于识别真正出在券商端的问题，避免把调试时间花在演示环境引入的差异上。
# %% [markdown]
# <a id="6-order-type-demonstrations"></a>
#
# ## 6. 订单类型演示
#
# Alpaca 支持多种订单类型：
# - **MARKET**：按当前可得的最优价格立即执行
# - **LIMIT**：按指定价格或更优价格执行
# - **STOP**：当价格达到止损触发价时，触发市价单
# - **STOP_LIMIT**：当价格达到止损触发价时，触发限价单


# %%
async def demonstrate_order_types():
    # 中文说明
    # 演示不同类型的订单（影子模式）。
    """Demonstrate different order types (shadow mode)."""
    if not HAS_CREDENTIALS or broker is None:
        # 显示文字：缺少凭据，跳过订单演示
        print("\nSkipping order demo - no credentials")
        return
    if not LIVE_FEED:
        # SafeBroker 需要最新行情来检查数据是否过时。如果没有实时 WebSocket 行情源，
        # 就无法获得近期报价，submit_order_async 因而会抛出 RiskLimitError。
        # 使用 papermill 无界面运行时跳过此演示。
        # 显示文字：LIVE_FEED=`{LIVE_FEED}`：跳过订单类型演示（需要实时行情）
        print(f"\nLIVE_FEED={LIVE_FEED}: skipping order-type demo (needs live market data)")
        return

    print("\n" + "=" * 60)
    # 显示文字：订单类型演示（影子模式）
    print("ORDER TYPE DEMONSTRATIONS (Shadow Mode)")
    print("=" * 60)

    safe_broker, _ = create_safe_broker(broker)

    from ml4t.backtest.types import OrderType

    # 市价单
    print("\n1. MARKET ORDER")
    order = await safe_broker.submit_order_async("SPY", 10, side=OrderSide.BUY)
    # 显示文字：订单 ID：`{order.order_id}`
    print(f"   Order ID: {order.order_id}")
    # 显示文字：类型：市价单
    print("   Type: MARKET")
    print(f"   Status: {order.status.value}")

    # 限价单
    print("\n2. LIMIT ORDER")
    order = await safe_broker.submit_order_async(
        "QQQ", 5, side=OrderSide.BUY, order_type=OrderType.LIMIT, limit_price=500.00
    )
    print(f"   Order ID: {order.order_id}")
    # 显示文字：类型：限价单 @ $500.00
    print("   Type: LIMIT @ $500.00")
    print(f"   Status: {order.status.value}")

    # 止损单
    print("\n3. STOP ORDER")
    order = await safe_broker.submit_order_async(
        "IWM", 10, side=OrderSide.SELL, order_type=OrderType.STOP, stop_price=220.00
    )
    print(f"   Order ID: {order.order_id}")
    # 显示文字：类型：止损单 @ $220.00
    print("   Type: STOP @ $220.00")
    print(f"   Status: {order.status.value}")

    # 显示虚拟投资组合
    vp = safe_broker._virtual_portfolio
    # 显示文字：下单后的虚拟投资组合：
    print("\nVirtual Portfolio After Orders:")
    print(f"   Cash: ${vp.cash:,.2f}")
    for symbol, pos in vp.positions.items():
        print(f"   {symbol}: {pos.quantity} shares")


run_async(demonstrate_order_types())

# %% [markdown]
# **观察结果**：可选的实时接入路径为各类订单提供了影子模式示例。默认的离线运行没有 Alpaca 客户端、实时行情源或 `SafeBroker`，因此会明确跳过这些订单的提交。
#
# **对交易的启示**：备好凭据并接通模拟盘的实时行情后，可以先在影子模式下提交订单。这个中间阶段可以测试订单路由、校验和风控措施，同时避免产生风险敞口。
# %% [markdown]
# <a id="7-clean-shutdown"></a>
#
# ## 7. 正常关闭连接
#
# 会话结束时应显式断开连接，使下次运行从已知的券商状态开始，避免沿用过时的行情订阅或对先前会话状态的假设。


# %%
# 断开与 Alpaca 的连接
if broker is not None:
    run_async(broker.disconnect())
    # 显示文字：已断开与 Alpaca 的连接
    print("\nDisconnected from Alpaca")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本笔记本给出了完整的可选 Alpaca 接入流程。默认情况下，策略通过模拟券商在离线环境中运行，结果可复现。设置 `LIVE_FEED=True` 并备好凭据和 SDK 后，还可以演练以下环节：
#
# 1. **身份验证**：通过环境变量提供 API 密钥及其对应的密钥口令
# 2. **连接**：访问模拟盘交易账户
# 3. **账户信息**：查询账户净值、现金余额和持仓
# 4. **实时行情**：订阅 K 线、报价和逐笔成交数据
# 5. **交易风控**：在影子模式下使用 SafeBroker
# 6. **订单类型**：市价单、限价单和止损单
#
# <a id="alpaca-vs-ib-comparison"></a>
#
# ### Alpaca 与 IB 对比
#
# | 特性 | Alpaca | Interactive Brokers |
# |---------|--------|---------------------|
# | 最低余额要求 | 无 | 无（但保证金要求较高） |
# | 佣金 | 免费 | 每笔交易 $0-1 |
# | 实时行情 | 免费（IEX） | 付费订阅 |
# | API 复杂度 | 简单的 REST 接口 | 复杂的套接字协议 |
# | 加密货币交易 | 支持（24/7） | 支持有限 |
# | 模拟盘交易 | 支持 | 支持 |
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# 1. 在影子模式下运行 1-2 周
# 2. 验证信号是否符合回测预期
# 3. 启用模拟盘交易（`shadow_mode=False`）
# 4. 在模拟盘中监控 2-4 周
# 5. 从小额头寸开始，逐步转入实盘交易
#
# <a id="crypto-trading"></a>
#
# ### 加密货币交易
#
# 有关 24/7 加密货币交易的演示，请参见 `05_alpaca_crypto_live_demo.py`。

# %%
print("\n" + "=" * 60)
print("ALPACA PAPER TRADING DEMO COMPLETE")
print("=" * 60)
print(f"Symbols: {', '.join(SYMBOLS)}")
# 显示文字：模拟盘交易：`{('YES' if PAPER_TRADING else 'NO')}`
print(f"Paper Trading: {'YES' if PAPER_TRADING else 'NO'}")
shadow_mode_state = "ENABLED" if LIVE_FEED else "NOT ACTIVE (offline simulation)"
# 显示文字：影子模式：`{shadow_mode_state}`
print(f"Shadow Mode: {shadow_mode_state}")
execution_mode = "Alpaca shadow feed" if LIVE_FEED else "offline simulation"
# 显示文字：执行模式：`{execution_mode}`
print(f"Execution Mode: {execution_mode}")
# 显示文字：所选执行路径由同一个 ETFMomentumStrategy 接口驱动。
print("The same ETFMomentumStrategy interface drives the selected execution path.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **更换券商所需的改动最少。** 从 Interactive Brokers 切换到 Alpaca，只需替换一个券商类和一个行情源类。策略、风控封装层、订单日志和引擎仍使用相同的对象。这正是抽象出券商接口的目的，也正因如此，选择交易场所属于运营决策，而非研究决策。
# 2. **分别检查环境、SDK 和账户。** 三者出错的原因各异，处理方法也不同：缺少密钥是配置问题，缺少软件包是安装问题，账户访问被拒是权限问题。笼统地报一句“连接失败”，会掩盖这三种原因。
# 3. **实盘部署应从影子模式开始。** 使用真实价格、真实账户状态和实际策略，订单只记入日志，不对外发送。除了不可撤回的发送操作，其余环节都照常运行。
# 4. **说清楚哪些环节实际运行过。** 本次演示离线运行，因此验证了策略接口和订单日志能够正常工作，但对 Alpaca 的成交、延迟或拒单情况没有验证作用。演示若不区分这两类结果，读者就会误信未经验证的部分。
#
# **本实现的已知局限。** 默认路径始终不与 Alpaca 通信，因此实盘中需要关注的异常情况——订单被拒、部分成交、套接字断开、报价过时——在这条路径中都没有出现。模拟 K 线由固定随机种子生成，并非取自市场。影子模式可以证明订单没有发出，却不能证明这些订单原本会按假设的价格成交。
#
# **下一篇**：[`05_alpaca_crypto_live_demo`](05_alpaca_crypto_live_demo.ipynb) 将同一部署模式用于一个永不休市的市场，因此也就没有了本笔记本可以依赖的交易时段边界。
