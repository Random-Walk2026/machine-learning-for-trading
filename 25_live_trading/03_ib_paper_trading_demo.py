# ---
# jupyter:
#   jupytext:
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
# <a id="interactive-brokers-paper-trading-demo"></a>
#
# # Interactive Brokers 模拟交易演示
#
# **章节**：25 - 实盘交易系统
# **对应小节**：25.2（接入 Interactive Brokers）
# **学习成果**：LO2 - 将 ml4t-backtest 策略接入实盘券商
#
# **Docker 镜像**：`ml4t`（要求 IB TWS/Gateway 在宿主机的 7497 端口运行）
#
# 本笔记本演示以下内容：
# 1. 连接 IB TWS 模拟交易账户
# 2. 查询账户信息和持仓
# 3. 请求历史数据以预热策略
# 4. 接入实时行情并聚合逐笔数据
# 5. 在影子模式下安全提交订单
#
# **学习目标**：
# - 在实盘引擎启动前验证 IB 连接、账户状态和预热数据。
# - 在影子模式的实盘流程中复用同一个回测策略。
# - 练习使用故障时明确报错的配置检查清单：当无法连接 TWS/Gateway 或市场休市时，笔记本不会用历史数据模拟实盘行为。
#
# **前提条件**：
# - IB TWS 或 Gateway 正在运行，且已启用 API
# - 模拟交易端口：7497（TWS）或 4002（Gateway）
# - 将环境变量 `IB_ACCOUNT` 设为你的 IB 模拟账户 ID（例如 `DU1234567`）。如果未设置，笔记本会将 `None` 传给 `IBBroker`，由券商选择当前会话的默认账户。
# - 熟悉实盘交易一章贯穿使用的 ETF 动量策略示例

# %%
# 中文说明
# 将 ml4t 策略接入 IB，并在影子模式下实施风控。
"""Connect ml4t strategies to IB with shadow-mode risk controls."""

import os

# %% [markdown]
# `MARKET_DATA_TYPE` 决定 TWS 返回哪种报价。保留 `None` 即可沿用
# 当前会话的配置。模拟账户已订阅实时 Level 1 行情时，
# 应选用这一设置。没有这些订阅的模拟账户会拒绝 MARKET 订单，并提示“无可用
# 行情数据……”，因此本笔记本改为请求延迟报价。TWS 接受四个值：
# 1 表示实时行情，2 表示冻结行情，3 表示延迟行情，4 表示延迟冻结行情。

# %% tags=["parameters"]
# 生产环境的默认值。Papermill 可在 CI 中注入参数以覆盖这些值。
IB_HOST = "127.0.0.1"
IB_PORT = 7497  # 模拟交易端口
CLIENT_ID = 10  # 每个笔记本使用唯一的 ID
ACCOUNT = os.environ.get(
    "IB_ACCOUNT"
)  # 运行前设置 IB_ACCOUNT=DU...；None 表示使用当前会话的默认账户
MARKET_DATA_TYPE: int | None = 3  # 延迟报价，见上文
SYMBOLS = ["SPY", "QQQ", "IWM"]  # 要监控的 ETF
WARMUP_DAYS = 10  # 必须提供至少 lookback + 1 个日收盘价
LIVE_DURATION_SECONDS = 75

# %%
import asyncio
import logging
import warnings
from datetime import datetime

os.environ.setdefault("NUMEXPR_MAX_THREADS", "16")

from async_utils import run_async

from utils.paths import display_path, get_output_dir

# %%
# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 减少 ib_async 的冗余日志
logging.getLogger("ib_async").setLevel(logging.WARNING)
logging.getLogger("ml4t.live.brokers.ib").setLevel(logging.WARNING)

# %%
# 导入 ml4t.live 组件
from ml4t.backtest import OrderSide, Strategy
from ml4t.live import LiveEngine, LiveRiskConfig
from ml4t.live.brokers.ib import IBBroker
from ml4t.live.feeds import BarAggregator, IBDataFeed
from ml4t.live.safety import SafeBroker

# 显示文字：[OK] 已成功导入 ml4t.live 组件
print("[OK] ml4t.live components imported successfully")

# %% [markdown]
# 程序在尝试连接 Interactive Brokers 之前先检查组件能否导入，因此环境中缺少软件包时，
# 报错会与会话无法连接 TWS 时有所不同。如果两种故障只给出同一条含糊的错误信息，
# 实盘部署时就要花更多时间排查。

# %% [markdown]
# <a id="1-connect-to-interactive-brokers"></a>
#
# ## 1. 连接 Interactive Brokers
#
# TWS/Gateway 必须正在运行，并满足以下条件：
# - 已启用 API 访问（编辑 > 全局配置 > API > 设置）
# - 已设置套接字端口（模拟交易默认为 7497）
# - 已勾选“启用 ActiveX 和套接字客户端”

# %%
# 创建 IBBroker 实例
broker = IBBroker(
    host=IB_HOST,
    port=IB_PORT,
    client_id=CLIENT_ID,
    account=ACCOUNT,
    market_data_type=MARKET_DATA_TYPE,
)

# 显示文字：IBBroker 的连接地址已设为 `{IB_HOST}`:`{IB_PORT}`
print(f"IBBroker configured for {IB_HOST}:{IB_PORT}")
# 显示文字：账户选择：`{('configured paper account' if ACCOUNT else 'session default')}`
print(f"Account selection: {'configured paper account' if ACCOUNT else 'session default'}")
# 显示文字：客户端 ID：`{CLIENT_ID}`
print(f"Client ID: {CLIENT_ID}")


# %% [markdown]
# 主机、端口、账户和客户端 ID 除了作为常量写在上面的单元格里，还会打印出来，
# 因为账户或会话不匹配是实盘中最常见的故障之一，
# 往往要等到订单已经提交到了错误的地方才会察觉。


# %%
async def connect_to_ib():
    # 中文说明
    # 连接 IB 并显示账户摘要。
    """Connect to IB and show account summary."""
    print("\n" + "=" * 60)
    print("CONNECTING TO INTERACTIVE BROKERS")
    print("=" * 60)

    await broker.connect()

    account = str(broker._account or "")
    if not account.startswith("DU"):
        await broker.disconnect()
        raise RuntimeError("Refusing to continue: connected IB account is not a paper account")

    # 显示文字：[OK] 已连接 IB
    print("\n[OK] Connected to IB")
    # 显示文字：模拟账户身份：[OK]
    print("   Paper account identity: [OK]")
    # 获取账户资产数据
    nlv = await broker.get_account_value_async()
    cash = await broker.get_cash_async()

    print("\nACCOUNT READINESS")
    # 显示文字：已收到账户资产数据：[OK]
    print("   Account values received: [OK]")

    # 获取持仓
    positions = await broker.get_positions_async()
    # 显示文字：已收到的未平仓头寸数：`{len(positions)}`
    print(f"   Open positions received: {len(positions)}")

    return nlv, cash, positions


# %%
# 建立连接
try:
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
    nlv, cash, positions = run_async(connect_to_ib())
except Exception as exc:
    print()
    print("=" * 60)
    # 显示文字：错误：无法连接 IB 模拟交易会话
    print("ERROR: IB paper session unreachable")
    print("=" * 60)
    # 显示文字：无法连接到 `{IB_HOST}`:`{IB_PORT}`
    print(f"Could not connect to {IB_HOST}:{IB_PORT}")
    # 显示文字：底层错误：`{type(exc).__name__}`: `{exc}`
    print(f"Underlying error: {type(exc).__name__}: {exc}")
    print()
    # 显示文字：配置检查清单：
    print("Setup checklist:")
    # 显示文字：1. 启动 TWS 或 IB Gateway 并登录模拟账户。
    print("  1. Start TWS or IB Gateway and log into a paper account.")
    # 显示文字：2. 编辑 -> 全局配置 -> API -> 设置：
    print("  2. Edit -> Global Configuration -> API -> Settings:")
    # 显示文字：- 必须勾选“启用 ActiveX 和套接字客户端”。
    print("     - 'Enable ActiveX and Socket Clients' must be checked.")
    # 显示文字：- 套接字端口必须为 `{IB_PORT}`（TWS 模拟交易=7497，Gateway 模拟交易=4002）。
    print(f"     - Socket port must be {IB_PORT} (TWS paper=7497, Gateway paper=4002).")
    # 显示文字：- 必须将 127.0.0.1 列入“受信任的 IP”，或取消勾选“只读 API”。
    print("     - 127.0.0.1 must be in 'Trusted IPs', or 'Read-Only API' unchecked.")
    # 显示文字：3. 确认没有其他客户端正在使用这个 client_id。
    print("  3. Confirm no other client is using this client_id.")
    print()
    # 显示文字：可以连接 TWS 后，重新运行本笔记本。
    print("Re-run this notebook once TWS is reachable.")
    raise RuntimeError("IB paper session unreachable") from exc

# %% [markdown]
# 无法连接 TWS 时，连接代码块会打印检查清单并停止运行，
# 不会用占位数据替代行情，让笔记本后续的输出看起来像是已经进行过交易。
# 券商连接断开是系统的一种运行状态，因此程序会在进入信号循环之前检查连接，
# 而不是等到循环内部再检查。

# %% [markdown]
# <a id="2-request-historical-data"></a>
#
# ## 2. 请求历史数据
#
# 在实盘运行策略之前，需要用历史数据完成以下工作：
# - 计算指标的初始值（如移动平均线）
# - 为确定头寸规模建立基准
# - 验证数据质量
#
# IB 通过 `reqHistoricalData` 提供历史 K 线。

# %%
from ib_async import Stock


async def get_historical_data(symbol: str, days: int = 5) -> list[dict]:
    # 中文说明
    # 向 IB 请求历史日 K 线并返回 OHLCV 记录。
    """Request historical daily bars from IB and return OHLCV records."""
    contract = Stock(symbol, "SMART", "USD")
    qualified = await broker.ib.qualifyContractsAsync(contract)
    if not qualified:
        raise RuntimeError(f"IB could not qualify the {symbol} contract")

    # `timeout=0` 会禁用 ib_async 内部的 `asyncio.wait_for` 包装层，
    # 因为在 Python 3.14 中使用 nest_asyncio 时，该包装层会失效。
    bars = await broker.ib.reqHistoricalDataAsync(
        contract,
        endDateTime="",
        durationStr=f"{days} D",
        barSizeSetting="1 day",
        whatToShow="TRADES",
        useRTH=True,
        timeout=0,
    )

    result = []
    for bar in bars:
        result.append(
            {
                "timestamp": bar.date,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
            }
        )

    if not result:
        raise RuntimeError(f"IB returned no warm-up bars for {symbol}")
    return result


# %%
# 请求所监控标的的历史数据
print("\n" + "=" * 60)
# 显示文字：历史数据（预热）
print("HISTORICAL DATA (Warm-up)")
print("=" * 60)

historical_data = {}
try:
    for symbol in SYMBOLS:
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
        bars = run_async(get_historical_data(symbol, WARMUP_DAYS))
        if len(bars) < 6:
            raise RuntimeError(f"{symbol} returned {len(bars)} bars; at least 6 are required")
        historical_data[symbol] = bars
        latest = bars[-1]
        # 显示文字：`{symbol}`：`{len(bars)}` 天的数据
        print(f"\n{symbol}: {len(bars)} days of data")
        # 显示文字：最新：`{latest['timestamp']}` - 收盘价：$`{latest['close']:.2f}`，成交量：`{latest['volume']:,}`
        print(
            f"   Latest: {latest['timestamp']} - Close: ${latest['close']:.2f}, Volume: {latest['volume']:,}"
        )
except Exception:
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
    run_async(broker.disconnect())
    raise

assert set(historical_data) == set(SYMBOLS)

# %% [markdown]
# 预热时会打印实际用于初始化指标的 K 线。如果预热流程不能产生确定的结果，
# 那么在重新连接或开盘后的最初几分钟里，策略就会根据尚未积累足够数据的指标
# 来确定头寸规模。

# %% [markdown]
# <a id="3-strategy-definition"></a>
#
# ## 3. 定义策略
#
# 这个策略与回测中使用的策略**完全相同**。
# `on_data` 的方法签名同时适用于 `ml4t.backtest.Engine` 和 `ml4t.live.LiveEngine`。


# %%
class MomentumStrategy(Strategy):
    # 中文说明
    # 回测引擎和实盘引擎共用的五日 ETF 动量策略。
    """Five-day ETF momentum strategy shared by backtest and live engines."""

    def __init__(self, lookback: int = 5, threshold: float = 0.02):
        self.lookback = lookback
        self.threshold = threshold
        self.prices: dict[str, list[float]] = {}
        self.signals: list[dict] = []

    def on_start(self, broker):
        # 中文说明
        # 引擎启动时调用。
        """Called when engine starts."""
        logger.info(f"Strategy started: Momentum({self.lookback}, {self.threshold})")
        for symbol, bars in historical_data.items():
            self.prices[symbol] = [bar["close"] for bar in bars]
            logger.info(f"  {symbol}: Loaded {len(self.prices[symbol])} historical prices")

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        # 中文说明
        # 更新回看期动量，并在动量越过阈值时提交相应订单。
        """Update trailing momentum and route threshold crossings."""
        for symbol, bar in data.items():
            prices = self.prices.setdefault(symbol, [])
            close = bar["close"]
            prices.append(close)
            if len(prices) <= self.lookback:
                continue
            momentum = (close - prices[-self.lookback - 1]) / prices[-self.lookback - 1]
            position = broker.get_position(symbol)
            has_position = position is not None and position.quantity > 0
            side = None
            if momentum > self.threshold and not has_position:
                side = OrderSide.BUY
            elif momentum < -self.threshold and has_position:
                side = OrderSide.SELL
            if side is None:
                continue
            action = side.value.upper()
            self.signals.append(
                {"timestamp": timestamp, "symbol": symbol, "action": action, "momentum": momentum}
            )
            logger.info(f"{action} {symbol}: momentum {momentum:.2%}")
            broker.submit_order(symbol, 100, side=side)

    def on_end(self, broker):
        # 中文说明
        # 引擎停止时调用。
        """Called when engine stops."""
        logger.info(f"Strategy ended. Signals generated: {len(self.signals)}")


# %% [markdown]
# <a id="4-safe-broker-configuration"></a>
#
# ## 4. 配置券商接口的风控措施
#
# 在实盘运行前，我们用 `SafeBroker` 封装券商接口，以提供以下功能：
# - 影子模式（虚拟订单交由 `VirtualPortfolio` 处理，绝不会发往 IB）
# - 持仓市值和订单金额上限、下单频率限制、紧急停止开关
# - 持久化保存 `RiskState`，以便重启后读回当日累计亏损
# - 启动对账：`safe_broker.connect()` 将上次运行时持久化保存的快照
#   与券商当前的持仓和待处理订单进行比对，找出差异


# %%
RISK_STATE_PATH = get_output_dir(25, "ib_paper_demo") / "risk_state.json"
risk_config = LiveRiskConfig(
    shadow_mode=True,  # 重要：仅允许虚拟订单！
    max_position_value=50_000.0,
    max_order_value=10_000.0,
    max_orders_per_minute=5,
    max_daily_loss=2_500.0,
    max_data_staleness_seconds=60,
    dedup_window_seconds=0.0,  # 演示时禁用
    state_file=str(RISK_STATE_PATH),
)

safe_broker = SafeBroker(broker, risk_config)
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
run_async(safe_broker.connect())

print("\n" + "=" * 60)
print("RISK CONFIGURATION (SHADOW MODE)")
print("=" * 60)
# 显示文字：影子模式：[OK] 已启用（不提交真实订单）
print("   Shadow Mode: [OK] ENABLED (no real orders)")
# 显示文字：持仓市值上限：$`{risk_config.max_position_value:,.0f}`
print(f"   Max Position Value: ${risk_config.max_position_value:,.0f}")
# 显示文字：订单金额上限：$`{risk_config.max_order_value:,.0f}`
print(f"   Max Order Value: ${risk_config.max_order_value:,.0f}")
# 显示文字：当日亏损上限：$`{risk_config.max_daily_loss:,.0f}`
print(f"   Max Daily Loss: ${risk_config.max_daily_loss:,.0f}")
# 显示文字：数据最大允许滞后时间：`{risk_config.max_data_staleness_seconds}`s
print(f"   Max Data Staleness: {risk_config.max_data_staleness_seconds}s")
# 显示文字：下单频率上限：`{risk_config.max_orders_per_minute}`/分钟
print(f"   Rate Limit: {risk_config.max_orders_per_minute}/minute")
# 显示文字：风控状态：`{display_path(RISK_STATE_PATH)}`
print(f"   Risk State: {display_path(RISK_STATE_PATH)}")
report = safe_broker.reconciliation_report
# 显示文字：启动对账：`{('clean' if report and report['clean'] else 'review report')}`
print(f"   Startup Reconciliation: {'clean' if report and report['clean'] else 'review report'}")

# %% [markdown]
# <a id="5-real-time-data-feed"></a>
#
# ## 5. 实时行情源
#
# `IBDataFeed` 从 IB 订阅实时逐笔行情，`BarAggregator` 将这些
# 逐笔数据聚合为分钟 K 线，供策略使用。实盘笔记本只有在
# 开市期间运行才有意义。如果在收盘后启动，
# 笔记本会明确报错并停止运行，不会用历史 K 线替代实时行情
# （那样只是把回测伪装成实盘）。


# %%
def _is_rth_now(zone: str = "America/New_York") -> bool:
    # 中文说明
    # 当且仅当当前时钟时间处于美股常规交易时段时返回 True。
    """Return True iff wall-clock now is inside US-equity regular trading hours."""
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo(zone))
    if now.weekday() >= 5:
        return False
    open_t = now.replace(hour=9, minute=30, second=0, microsecond=0)
    close_t = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_t <= now <= close_t


# %% [markdown]
# 一个辅助函数负责组装行情源、聚合器和引擎，因此下面的限时运行代码
# 只需管理运行生命周期和资源清理。


# %%
def build_live_stack() -> tuple[BarAggregator, LiveEngine]:
    # 中文说明
    # 构建 IB 行情源、分钟 K 线聚合器和影子执行引擎。
    """Build the IB feed, minute aggregator, and shadow execution engine."""
    ib_feed = IBDataFeed(ib=broker.ib, symbols=SYMBOLS, tick_throttle_ms=1000)
    feed = BarAggregator(source_feed=ib_feed, bar_size_minutes=1, assets=SYMBOLS)
    strategy = MomentumStrategy(lookback=5, threshold=0.02)
    engine = LiveEngine(strategy=strategy, broker=safe_broker, feed=feed)
    return feed, engine


# %% [markdown]
# 在常规交易时段（RTH）内运行一段固定时间，既能验证连接，
# 又能避免策略循环在无人值守时继续运行。


# %%
async def run_live_demo(duration_seconds: int = 30):
    # 中文说明
    # 使用 IB 实时行情运行策略，持续指定时长。
    """Run strategy with live IB data for specified duration."""
    print("\n" + "=" * 60)
    # 显示文字：实盘交易演示（影子模式）
    print("LIVE TRADING DEMO (Shadow Mode)")
    print("=" * 60)

    if not _is_rth_now():
        print()
        # 显示文字：错误：市场已休市。本笔记本要求在常规交易时段开市期间运行。
        print("ERROR: Market is closed. This notebook requires an open RTH session.")
        # 显示文字：美股常规交易时段：周一至周五 09:30-16:00，America/New_York 时区。
        print("US equity RTH: 09:30-16:00 America/New_York, Mon-Fri.")
        # 显示文字：请在常规交易时段重新运行；笔记本不会用历史数据模拟实盘行为。
        print("Re-run during RTH; the notebook will not synthesize live behaviour from history.")
        raise RuntimeError("IB live-feed gate requires an open US-equity RTH session")

    feed, engine = build_live_stack()
    # 显示文字：正在启动实盘引擎，将运行 `{duration_seconds}` 秒……
    print(f"\nStarting live engine for {duration_seconds} seconds...")
    print("   Watching: " + ", ".join(SYMBOLS))

    engine_task: asyncio.Task | None = None
    try:
        await engine.connect()

        # 运行固定时长。在笔记本内核中使用
        # nest_asyncio 时，`asyncio.wait_for` 并不可靠，因此这里手动控制超时。
        engine_task = asyncio.create_task(engine.run())
        await asyncio.sleep(duration_seconds)
        # 显示文字：已到达演示的预定时长（`{duration_seconds}`s）
        print(f"\nDemo duration ({duration_seconds}s) reached")
    finally:
        if engine_task is not None and not engine_task.done():
            engine_task.cancel()
            try:
                await engine_task
            except asyncio.CancelledError:
                pass
        feed.stop()
        # 显示文字：引擎统计信息：
        print("\nEngine Statistics:")
        for key, value in engine.stats.items():
            print(f"   {key}: {value}")


# 先定义影子订单处理函数，再运行实盘流程，这样只需一个
# 外层 `finally` 块就能确保释放 IB 会话。

# %% [markdown]
# 无论实时行情源是否启用，策略和风控配置都保持一致，
# 只有传输方式发生变化。明确这条边界，整套系统就可以测试，
# 更换行情源也不会改变交易规则。

# %% [markdown]
# <a id="6-order-submission-demo"></a>
#
# ## 6. 订单提交演示
#
# 下面演示如何在影子模式下提交订单。
# 系统会在虚拟组合中跟踪订单，但绝不会将订单发往 IB。


# %%
async def fetch_ib_snapshot(symbol: str) -> float | None:
    # 中文说明
    # 从 IB 获取 `symbol` 的一份延迟最优买卖报价快照，并返回买卖中间价。
    """Fetch one delayed top-of-book snapshot from IB for `symbol` and return mid price."""
    contract = Stock(symbol, "SMART", "USD")
    qualified = await broker.ib.qualifyContractsAsync(contract)
    if not qualified:
        return None
    ticker = broker.ib.reqMktData(qualified[0], "", snapshot=True, regulatorySnapshot=False)
    deadline = datetime.now().timestamp() + 5.0
    while datetime.now().timestamp() < deadline:
        bid = float(ticker.bid) if ticker.bid and ticker.bid > 0 else None
        ask = float(ticker.ask) if ticker.ask and ticker.ask > 0 else None
        last = float(ticker.last) if ticker.last and ticker.last > 0 else None
        close = float(ticker.close) if ticker.close and ticker.close > 0 else None
        if bid and ask:
            return (bid + ask) / 2
        if last:
            return last
        if close:
            return close
        await asyncio.sleep(0.2)
    return None


# %% [markdown]
# 提交下面的每笔订单前，程序都会先从 IB 获取真实的报价快照并记录到
# `SafeBroker` 中，绝不使用研究阶段的价格或内存中的模拟报价。这样的先后顺序
# 正是本章要传授的操作规范。用延迟行情就足以演示这一点；
# 是否订阅了实时行情取决于具体账户。
#
# 两笔订单的数量都是按 SPY 和 QQQ 当前价格设定的，金额均在 `max_order_value` 限额内，
# 因此演示展示的是虚拟成交，而非触及上限导致的拒单。其余各项风控措施仍然适用于
# 每一笔交易。


# %%
async def demonstrate_order_submission():
    # 中文说明
    # 使用运行时从 IB 获取的报价快照，演示如何在影子模式下提交订单。
    """Show order submission in shadow mode using live IB snapshot quotes."""
    print("\n" + "=" * 60)
    # 显示文字：订单提交演示（影子模式）
    print("ORDER SUBMISSION DEMO (Shadow Mode)")
    print("=" * 60)

    # 显示文字：正在从 IB 获取延迟报价快照……
    print("\nFetching delayed snapshot quotes from IB...")
    snapshot_prices = {}
    for symbol in SYMBOLS:
        price = await fetch_ib_snapshot(symbol)
        if price is None:
            raise RuntimeError(f"No IB snapshot quote received for {symbol} within 5 seconds")
        safe_broker.record_market_snapshot(symbol, price)
        snapshot_prices[symbol] = price
        print(f"   {symbol}: ${price:,.2f}")
    assert set(snapshot_prices) == set(SYMBOLS)

    orders = [("SPY", 10), ("QQQ", 12)]

    for symbol, qty in orders:
        # 显示文字：正在提交虚拟买单：买入 `{qty}` 股 `{symbol}`
        print(f"\nSubmitting virtual BUY order: {qty} shares {symbol}")
        order = await safe_broker.submit_order_async(symbol, qty, side=OrderSide.BUY)
        # 显示文字：订单 ID：`{order.order_id}`
        print(f"   Order ID: {order.order_id}")
        print(f"   Status: {order.status.value}")
        print(f"   Side: {order.side.value}")
        print(f"   Quantity: {order.quantity}")

    vp = safe_broker._virtual_portfolio
    # 显示文字：最终虚拟投资组合：
    print("\nFinal Virtual Portfolio:")
    print(f"   Cash: ${vp.cash:,.2f}")
    for symbol, pos in vp.positions.items():
        value = pos.quantity * (pos.current_price or pos.entry_price)
        print(f"   {symbol}: {pos.quantity} shares @ ${pos.entry_price:.2f} = ${value:,.2f}")


# %% [markdown]
# 实时行情演示和虚拟订单演示共用同一个
# 外层资源清理机制。


# %%
async def run_shadow_workflow() -> None:
    # 中文说明
    # 运行带有前置检查的实时行情和影子订单流程，并确保清理资源。
    """Run the live-feed and shadow-order gates with guaranteed cleanup."""
    try:
        await run_live_demo(duration_seconds=LIVE_DURATION_SECONDS)
        await demonstrate_order_submission()
    finally:
        await safe_broker.disconnect()


warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
run_async(run_shadow_workflow())

# %% [markdown]
# 每次提交订单后都会打印影子投资组合，因此无需让资金承担风险，就能看到
# 交易意图如何转化为实际持仓。生产环境中的缺陷最先在这条路径上显现，因为策略、
# 券商适配器和风控机制都会在此处相互作用。

# %% [markdown]
# <a id="7-clean-shutdown"></a>
#
# ## 7. 正常关闭
#
# 每次运行结束时都应正常断开连接，以免影响下次连接。按规定顺序关闭系统是保障实盘可靠性的一环，
# 因为失效的会话和未释放的订阅同样属于运行故障。

# %%
# 显示文字：[OK] 影子模式流程已完成，已断开与 IB 的连接
print("\n[OK] Shadow workflow completed and disconnected from IB")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本笔记本演示了接入 IB 的完整流程：
#
# 1. **连接**：连接 TWS/Gateway 模拟交易会话
# 2. **账户信息**：查询净清算价值（NLV）、现金和持仓
# 3. **历史数据**：请求 K 线以预热策略
# 4. **实时行情**：订阅逐笔数据并聚合为 K 线
# 5. **安全交易**：在影子模式下使用 SafeBroker
# 6. **订单提交**：在 VirtualPortfolio 中跟踪虚拟订单
#
# <a id="key-takeaways"></a>
#
# ### 要点
#
# - **同一个 Strategy 类**可同时用于回测和实盘
# - **先用影子模式** - 每次投入真实交易前都应先测试
# - **SafeBroker** 提供 8 层保护
# - **IBBroker** 处理 IB 特有的所有细节
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# 1. 在影子模式下运行 1-2 周
# 2. 验证信号是否与回测预期一致
# 3. 启用模拟交易（`shadow_mode=False`）
# 4. 在模拟交易中监控 2-4 周
# 5. 从小额头寸开始，逐步过渡到实盘交易

# %%
print("\n" + "=" * 60)
print("DEMO COMPLETE")
print("=" * 60)
# 显示文字：模拟账户就绪状态：已验证
print("Paper account readiness: verified")
# 显示文字：监控标的：`{', '.join(SYMBOLS)}`
print(f"Symbols Monitored: {', '.join(SYMBOLS)}")
# 显示文字：影子模式：已启用 [OK]
print("Shadow Mode: ENABLED [OK]")
# 显示文字：回测中使用的同一个 MomentumStrategy
print("\nThe same MomentumStrategy that runs in backtest")
# 显示文字：完成了 IB 影子模式流程，全程未向交易场所发送任何订单。
print("completed the IB shadow workflow without sending an order to the venue.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# IB 的连接机制和市场结构比 Alpaca 更复杂，但上述执行架构封装了
# 所有这些细节，策略无需感知。连接、预热和影子模式下的风控措施一旦标准化，
# 将策略从一家券商迁移到另一家时就只需修改配置，
# 无需重写策略。
#
# **下一步**：对比 `04_alpaca_paper_trading_demo` 中更简单的 REST 风格接入方式，再转到
# `08_pipeline_verification` 检查研究输出与实盘输入是否仍然一致。
