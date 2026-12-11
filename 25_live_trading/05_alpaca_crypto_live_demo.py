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
# <a id="alpaca-crypto-live-trading-demo"></a>
#
# # Alpaca 加密货币实时交易演示
#
# **Docker 镜像**：`ml4t`
#
# **对应章节**：第 25 章第 25.3 节（接入 Alpaca）
#
# **目的**：演示接入 Alpaca 的加密货币策略如何全天候运行：案例研究中的 19 种永续合约如何映射到 Alpaca 的美元现货市场，
# 如何通过经纪商连接执行基于动量 z 分数的交易信号，
# 以及执行循环在哪个环节考虑资金费结算时点。
#
# **数据约定与实现范围**：
# - 实际部署的信号是**动量 z 分数代理指标**，并非第 6 章的永续合约相对现货溢价指数。
#   在生产环境中，第 6 章的溢价指数需要从交易场所的行情源读取永续合约和现货价格，计算
#   `(perp - spot) / spot`，再求滚动 z 分数。本笔记本未接入这些行情，而是使用
#   相邻收盘价计算的动量 z 分数作为形式相同的替代指标。
# - 模拟路径（无凭证）使用极简的模拟经纪商，**不属于** SafeBroker 影子模式测试。
#   在本笔记本中，只有具备凭证的实时路径通过 SafeBroker 执行。
# - 案例研究的目标范围是 19 种永续合约，Alpaca 仅为其中一部分提供对应的美元现货交易对。
#   下方的交易标的映射表列出了具体差异。
#
# **学习目标**
# - 比较 24/7 运行的加密货币策略与仅在常规交易时段运行的股票策略在部署运维上的不同要求。
# - 查看案例中的哪些永续合约在 Alpaca 有可交易的对应现货，哪些因平台不支持而被排除。
# - 在与经纪商对接的加密货币交易执行循环中，按资金费结算窗口记录日志。
#
# **先决条件**：
# - 已开通加密货币交易的 Alpaca 账户（实时路径）
# - 环境变量：ALPACA_API_KEY、ALPACA_SECRET_KEY（实时路径）

# %%
# 中文说明
# 演示如何在全天候市场中以模拟交易方式安全运行加密货币策略部署循环。
"""Demonstrate a paper-safe crypto deployment loop for an always-on market."""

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

# 经纪商适配器会引入 websockets 的 legacy 模块，而该模块在导入时就会发出弃用警告，
# 因此过滤器必须在导入前生效，导入后再设置就晚了。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

HAS_ALPACA_SDK = False
try:
    import alpaca  # noqa: F401
    from ml4t.live import AlpacaBroker, AlpacaDataFeed, LiveEngine, LiveRiskConfig
    from ml4t.live.safety import SafeBroker

    HAS_ALPACA_SDK = True
except ImportError:
    pass


# 一旦某个已导入的库给根日志记录器添加了处理器，basicConfig 就不再起作用，因此本笔记本
# 使用自己的日志记录器，避免依赖各个库的导入顺序。
logger = logging.getLogger("alpaca_crypto_demo")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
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
SIMULATION_STEPS = 20
LIVE_FEED = 0  # 须显式启用，默认离线运行，仅做模拟交易
SEED = 42

# %% [markdown]
# 首先根据运行环境覆盖一项设置，原因与
# [`04_alpaca_paper_trading_demo`](04_alpaca_paper_trading_demo.ipynb) 相同：Alpaca 的 WebSocket 循环与
# 无头运行器设置的嵌套事件循环不兼容，因此无人值守运行时程序会卡住，
# 超过设定的时限也不会结束。检测到运行器设置的环境标志后，程序会
# 关闭实时行情，转而运行模拟路径。Jupyter 交互式运行不受影响。

# %%
if os.environ.get("ML4T_HEADLESS_PAPERMILL") == "1":
    LIVE_FEED = 0

set_global_seeds(SEED)

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
PAPER_TRADING = True

# %% [markdown]
# <a id="1-universe-mapping-case-study-to-alpaca"></a>
#
# ## 1. 交易标的映射：从案例研究到 Alpaca
#
# crypto_perps_funding 案例研究选取了 Binance 的 19 种永续合约（代码后缀为 USDT）。Alpaca 经营美元
# 现货市场，仅为其中一部分标的提供现货交易。下表列出了具体差异，读者可以据此看出，
# 策略中的哪些持仓可以通过 Alpaca 交易，哪些需要其他交易场所。


# %%
# 来源：case_studies/crypto_perps_funding/config/setup.yaml :: universe.symbols (n_assets = 19)
CASE_STUDY_PERP_UNIVERSE = [
    "AAVEUSDT",
    "ADAUSDT",
    "APTUSDT",
    "ATOMUSDT",
    "AVAXUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "COMPUSDT",
    "DOGEUSDT",
    "DOTUSDT",
    "ETHUSDT",
    "INJUSDT",
    "LINKUSDT",
    "MKRUSDT",
    "NEARUSDT",
    "SOLUSDT",
    "SUIUSDT",
    "UNIUSDT",
    "XRPUSDT",
]

# 以下 Alpaca 美元现货代码与案例中的永续合约对应，已于 2026-07-22
# 对照 <https://alpaca.markets/support/what-cryptocurrencies-does-alpaca-currently-support> 核实。
# 由于平台支持的标的可能变化，仍以 Alpaca 的 Assets API 为准。
PERP_TO_ALPACA_USD = {
    "AAVEUSDT": "AAVE/USD",
    "ADAUSDT": "ADA/USD",
    "AVAXUSDT": "AVAX/USD",
    "BTCUSDT": "BTC/USD",
    "DOGEUSDT": "DOGE/USD",
    "DOTUSDT": "DOT/USD",
    "ETHUSDT": "ETH/USD",
    "LINKUSDT": "LINK/USD",
    "MKRUSDT": "MKR/USD",
    "SOLUSDT": "SOL/USD",
    "UNIUSDT": "UNI/USD",
    "XRPUSDT": "XRP/USD",
}

UNIVERSE_MAPPING = pl.DataFrame(
    [
        {
            "perp_symbol": perp,
            "alpaca_usd_pair": PERP_TO_ALPACA_USD.get(perp),
            "tradeable_on_alpaca": perp in PERP_TO_ALPACA_USD,
        }
        for perp in CASE_STUDY_PERP_UNIVERSE
    ]
)
UNIVERSE_MAPPING

# %%
COVERAGE_FRACTION = UNIVERSE_MAPPING["tradeable_on_alpaca"].mean()
# 显示文字：覆盖率：`{len(PERP_TO_ALPACA_USD)}`/`{len(CASE_STUDY_PERP_UNIVERSE)}` 的永续合约在 Alpaca 美元现货市场有可交易的对应标的（`{COVERAGE_FRACTION:.0%}`）。
print(
    f"\nCoverage: {len(PERP_TO_ALPACA_USD)}/{len(CASE_STUDY_PERP_UNIVERSE)} perps "
    f"({COVERAGE_FRACTION:.0%}) tradeable on Alpaca USD spot."
)

# 本笔记本后续可运行的标的子集（按案例研究中的顺序排列）
ALL_CRYPTO_SYMBOLS = [
    PERP_TO_ALPACA_USD[p] for p in CASE_STUDY_PERP_UNIVERSE if p in PERP_TO_ALPACA_USD
]
CRYPTO_SYMBOLS = ALL_CRYPTO_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_CRYPTO_SYMBOLS.copy()

# %% [markdown]
# <a id="2-crypto-market-characteristics"></a>
#
# ## 2. 加密货币市场的特征
#
# 加密货币市场与股票市场的差异如下：
#
# | 比较项目 | 股票 | 加密货币 |
# |--------|----------|--------|
# | 交易时间 | 9:30-16:00 ET | 24/7/365 |
# | 结算 | T+2 | 即时 |
# | 最小交易量 | 1 股 | 可交易不足一个单位的数量 |
# | 波动率 | 较低 | 高出数倍 |
# | 资金费率 | 不适用 | 每 8 小时结算一次 |

# %%
# 显示文字：市场 24/7 开放，通过 Alpaca 美元现货市场交易的标的：`{', '.join(CRYPTO_SYMBOLS)}`
print(f"24/7 market access; symbols routed via Alpaca USD spot: {', '.join(CRYPTO_SYMBOLS)}")

# %% [markdown]
# <a id="3-credential-check"></a>
#
# ## 3. 凭证检查
#
# 凭证检查决定笔记本运行哪条路径：实时路径（Alpaca 美元现货）或模拟路径（模拟
# 经纪商）。模拟路径不属于影子模式测试。区分两者很重要，因为影子模式
# 需要连接真实经纪商并对订单进行虚拟路由，而模拟路径没有这样的连接。

# %%
HAS_CREDENTIALS = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY) and HAS_ALPACA_SDK
if HAS_CREDENTIALS:
    # 显示文字：Alpaca 模拟交易凭证可用，启用实时连接仍需设置 LIVE_FEED=1。
    print("Alpaca paper credentials are available; live transport still requires LIVE_FEED=1.")
else:
    # 显示文字：未找到 Alpaca 凭证，使用模拟经纪商运行仿真（非 SafeBroker 影子模式）
    print("No Alpaca credentials; running mock-broker simulation (not SafeBroker shadow mode)")

# %% [markdown]
# **观察结果**：在创建任何策略状态之前，凭证检查代码就会显示笔记本是已连接、处于模拟模式，
# 还是仅完成了部分配置。
#
# **交易启示**：加密货币交易笔记本应清楚标明执行模式，因为在夜间和周末运行时，
# 混淆影子模式会话和实际向经纪商路由订单的会话会带来更高的代价。
# %% [markdown]
# <a id="4-momentum-z-score-strategy-premium-proxy"></a>
#
# ## 4. 动量 z 分数策略（溢价代理指标）
#
# 实际部署的信号是**动量 z 分数代理指标**，并非第 6 章的溢价指数。策略先计算
# 每根 K 线的收益率，再用滚动均值和标准差将其转换为 z 分数。该指标与溢价信号的
# *形式*相同（都是以零为中心、驱动均值回归交易的无量纲指标），同时无需永续合约
# 行情，因此策略可以在 Alpaca 美元现货市场上完整运行。
#
# **生产环境的接入方式（此处未实现）**：从交易场所的行情源读取永续合约和现货收盘价，计算
# `(perp - spot) / spot`，再求滚动 z 分数。下方策略可直接使用
# 所得序列替代动量代理指标。


# %% [markdown]
# <a id="funding-windows"></a>
#
# ### 资金费结算窗口
#
# 永续合约没有到期日，促使其价格向现货价格靠拢的唯一机制，是多空双方
# 按**资金费率**定期收付现金，并在固定时点结算。
# 持仓跨过任一结算时点，就要支付或收取资金费，因此结算时点关系到
# 交易执行决策，并非单纯的记账细节。
#
# 结算时点以 UTC 表示，因此必须先统一时区再比较。不带时区的
# 时间戳按 UTC 解读，带时区的时间戳则转换为 UTC，否则按其他时区的时钟
# 核对，看似在检查结算窗口，实际上却会悄无声息地错过每一个窗口。

# %%
FUNDING_HOURS_UTC = [0, 8, 16]


def _is_funding_hour(timestamp: datetime) -> bool:
    # 中文说明
    # 如果 `timestamp` 按 UTC 计算落在 Binance 的资金费结算小时内，则返回 True。
    #
    # 不带时区的时间戳按 UTC 解读，带时区的时间戳先转换为 UTC，
    # 再进行比较。
    """Return True if `timestamp` falls on a Binance funding hour, in UTC.

    Naive timestamps are interpreted as UTC; tz-aware timestamps are converted
    before comparison.
    """
    if timestamp.tzinfo is None:
        ts_utc = timestamp.replace(tzinfo=UTC)
    else:
        ts_utc = timestamp.astimezone(UTC)
    return ts_utc.hour in FUNDING_HOURS_UTC


def _compute_momentum_zscore(prices: list[float], lookback: int) -> float:
    # 中文说明
    # 溢价代理指标：相邻收盘价之间收益率的滚动 z 分数。
    """Premium-proxy: rolling z-score of close-to-close returns."""
    if len(prices) < lookback + 2:
        return 0.0
    baseline_prices = prices[-lookback - 2 : -1]
    baseline_returns = [
        (baseline_prices[i] - baseline_prices[i - 1]) / baseline_prices[i - 1]
        for i in range(1, len(baseline_prices))
    ]
    mean_ret = float(np.mean(baseline_returns))
    std_ret = float(np.std(baseline_returns))
    if std_ret < 1e-8:
        return 0.0
    current_ret = (prices[-1] - prices[-2]) / prices[-2] if len(prices) >= 2 else 0.0
    return (current_ret - mean_ret) / std_ret


# %%
# compliance: skip cell_size - Strategy 的实现将信号与经纪商状态紧密关联，需保持完整
class CryptoPremiumStrategy(Strategy):
    # 中文说明
    # 基于动量 z 分数代理指标进行均值回归交易，通过加密货币经纪商路由订单。
    """Mean-reversion on a momentum z-score proxy, routed through a crypto broker."""

    def __init__(
        self,
        lookback: int = 10,
        entry_threshold: float = 1.5,
        exit_threshold: float = 0.25,
        position_size: float = 0.1,
    ):
        self.lookback = lookback
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.position_size = position_size

        self.prices: dict[str, list[float]] = {}
        self.signals: list[dict] = []
        self.funding_events: list[dict] = []

    def on_start(self, broker):
        logger.info(
            f"Strategy started: lookback={self.lookback}, entry={self.entry_threshold:.2f}z"
        )
        for symbol in CRYPTO_SYMBOLS:
            self.prices[symbol] = []

    def _route_signal(self, broker, timestamp, symbol, close, zscore, current_qty):
        # 中文说明
        # 将 z 分数转换为只做多的现货策略的开仓或平仓指令。
        """Translate a z-score into a long-only spot entry or exit."""
        if zscore < -self.entry_threshold and current_qty <= 0:
            action, side = "BUY", OrderSide.BUY
            qty = self.position_size
            reason = "z-score below -entry_threshold (mean reversion long)"
        elif zscore >= -self.exit_threshold and current_qty > 0:
            action = "CLOSE"
            side = OrderSide.SELL
            qty = current_qty
            reason = "negative z-score reverted toward zero"
        else:
            return
        self.signals.append(
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "action": action,
                "zscore": zscore,
                "price": close,
                "reason": reason,
            }
        )
        logger.info(f"{action} {symbol}: z-score={zscore:.2f}")
        order = broker.submit_order(symbol, qty, side=side)
        if isinstance(order, dict):
            self.signals[-1]["order_status"] = order["status"]

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        for symbol, bar in data.items():
            if symbol not in self.prices:
                self.prices[symbol] = []
            close = bar["close"]
            self.prices[symbol].append(close)

            zscore = _compute_momentum_zscore(self.prices[symbol], self.lookback)
            position = broker.get_position(symbol)
            current_qty = position.quantity if position else 0.0

            if _is_funding_hour(timestamp):
                self.funding_events.append(
                    {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "position": current_qty,
                        "zscore": zscore,
                    }
                )

            self._route_signal(broker, timestamp, symbol, close, zscore, current_qty)

    def on_end(self, broker):
        logger.info(
            f"Strategy ended. Signals: {len(self.signals)}; funding events: {len(self.funding_events)}"
        )


# %% [markdown]
# <a id="5-simulated-path-flat-dict-mock-broker"></a>
#
# ## 5. 模拟路径：使用扁平字典的模拟经纪商
#
# 缺少凭证时，演示使用一个极简的模拟经纪商运行。投资组合用扁平字典表示，
# 无需查看嵌套的数据类即可检查模拟状态。这**不属于** SafeBroker 影子模式
# 测试，因为影子模式需要在底层连接真实经纪商。


# %%
DEFAULT_REF_PRICES = {
    "AAVE/USD": 280.0,
    "ADA/USD": 0.65,
    "AVAX/USD": 35.0,
    "BTC/USD": 43000.0,
    "DOGE/USD": 0.15,
    "DOT/USD": 7.0,
    "ETH/USD": 2200.0,
    "LINK/USD": 14.0,
    "MKR/USD": 1700.0,
    "SOL/USD": 100.0,
    "UNI/USD": 6.5,
    "XRP/USD": 0.55,
}


class MockCryptoBroker:
    # 中文说明
    # 用于无凭证模拟路径的极简同步经纪商。
    #
    # 仅支持做多：当前持仓不足时，SELL 订单将被拒绝。
    # 策略遵循这一现货市场约束，绝不开立空头头寸。
    """Minimal sync broker for the no-credential simulation path.

    Long-only: a SELL without sufficient existing inventory is rejected.
    The strategy matches this spot-venue constraint and never opens shorts.
    """

    def __init__(self, initial_cash: float = 10_000.0):
        self.portfolio = {"cash": initial_cash, "positions": {}}
        self.order_log: list[dict] = []
        self.current_prices = dict(DEFAULT_REF_PRICES)
        self.current_timestamp = datetime(2026, 1, 1, tzinfo=UTC)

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

    def submit_order(self, asset: str, quantity: float, side=None, **kwargs) -> dict:
        price = self.current_prices[asset]
        side_name = side.value if hasattr(side, "value") else str(side or "BUY")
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
                    self.portfolio["positions"][asset] = {"quantity": total_qty, "entry_price": avg}
                status = "filled"
        elif side == OrderSide.SELL:
            pos = self.portfolio["positions"].get(asset)
            if pos is not None and pos["quantity"] >= quantity:
                self.portfolio["cash"] += quantity * price
                remaining = pos["quantity"] - quantity
                if remaining > 0:
                    self.portfolio["positions"][asset] = {
                        "quantity": remaining,
                        "entry_price": pos["entry_price"],
                    }
                else:
                    del self.portfolio["positions"][asset]
                status = "filled"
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


# %%
async def run_simulated_crypto_demo() -> dict:
    # 中文说明
    # 使用模拟经纪商运行策略，返回一个简短的结果字典。
    """Drive the strategy against the mock broker; return a small results dict."""
    # 显示文字：模拟经纪商仿真（未连接 Alpaca）
    print("MOCK-BROKER SIMULATION (no Alpaca connection)")
    strategy = CryptoPremiumStrategy(
        lookback=10,
        entry_threshold=1.5,
        exit_threshold=0.25,
        position_size=0.01,
    )
    mock = MockCryptoBroker()
    strategy.on_start(mock)

    set_global_seeds(SEED)
    base_prices = {sym: DEFAULT_REF_PRICES[sym] for sym in CRYPTO_SYMBOLS}
    # 从一个已知的 UTC 资金费结算时点开始，以便在捕获资金费事件时检验新增的时区处理逻辑。
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i in range(SIMULATION_STEPS):
        timestamp = start + timedelta(hours=i)
        data = {}
        for symbol in CRYPTO_SYMBOLS:
            base_prices[symbol] *= 1 + np.random.normal(0.001, 0.03)
            data[symbol] = {
                "open": base_prices[symbol] * 0.998,
                "high": base_prices[symbol] * 1.01,
                "low": base_prices[symbol] * 0.99,
                "close": base_prices[symbol],
                "volume": int(np.random.randint(100, 10000)),
            }
        mock.update_market(timestamp, {symbol: bar["close"] for symbol, bar in data.items()})
        strategy.on_data(timestamp, data, {}, mock)
    strategy.on_end(mock)

    signals_df = pl.DataFrame(strategy.signals) if strategy.signals else pl.DataFrame()
    funding_df = (
        pl.DataFrame(strategy.funding_events) if strategy.funding_events else pl.DataFrame()
    )
    orders_df = pl.DataFrame(mock.order_log) if mock.order_log else pl.DataFrame()
    if len(orders_df):
        assert orders_df.filter(pl.col("status") == "rejected").is_empty()
    return {
        "signals": signals_df,
        "funding_events": funding_df,
        "orders": orders_df,
        "broker": mock,
    }


# %% [markdown]
# <a id="6-live-path-alpaca-engine-wiring"></a>
#
# ## 6. 实时路径：接入 Alpaca 引擎
#
# 凭证可用且满足 `LIVE_FEED=1` 时，演示按 `AlpacaDataFeed > SafeBroker > LiveEngine` 连接各组件，
# 运行时间不超过 `DEMO_DURATION_SECONDS`。本笔记本仅在 SafeBroker 层涉及
# 影子模式。模拟路径使用上面的模拟经纪商，不属于影子模式测试。


# %%
def create_alpaca_crypto_engine(strategy):
    # 中文说明
    # 连接 AlpacaDataFeed、SafeBroker 和 LiveEngine，用于加密货币实时交易演示。
    """Wire AlpacaDataFeed, SafeBroker, and LiveEngine for the live crypto demo."""
    broker = AlpacaBroker(api_key=ALPACA_API_KEY, secret_key=ALPACA_SECRET_KEY, paper=PAPER_TRADING)
    risk_state_path = get_output_dir(25, "alpaca_crypto_demo") / "risk_state.json"
    risk_config = LiveRiskConfig(
        shadow_mode=True,
        max_position_value=5_000.0,
        max_order_value=1_000.0,
        max_orders_per_minute=20,
        state_file=str(risk_state_path),
    )
    safe_broker = SafeBroker(broker, risk_config)
    feed = AlpacaDataFeed(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        symbols=CRYPTO_SYMBOLS,
        data_type="bars",
    )
    engine = LiveEngine(strategy=strategy, broker=safe_broker, feed=feed)
    for name in [
        "alpaca",
        "alpaca.data",
        "alpaca.data.live",
        "alpaca.data.live.websocket",
        "alpaca.trading.stream",
        "websockets",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)
    # 显示文字：风险状态：`{display_path(risk_state_path)}`
    print(f"Risk State: {display_path(risk_state_path)}")
    return engine, safe_broker, feed, broker


# %%
async def run_live_alpaca_demo() -> dict:
    # 中文说明
    # 运行显式选定的 Alpaca 实时模拟交易路径。
    """Drive the explicitly selected live Alpaca paper path."""
    strategy = CryptoPremiumStrategy(
        lookback=10,
        entry_threshold=1.5,
        exit_threshold=0.25,
        position_size=0.01,
    )
    engine, safe_broker, feed, raw_broker = create_alpaca_crypto_engine(strategy)
    # 显示文字：正在启动 Alpaca 加密货币交易引擎，运行时长为 `{DEMO_DURATION_SECONDS}` 秒，交易标的为 `{', '.join(CRYPTO_SYMBOLS)}`
    print(
        f"Starting Alpaca crypto engine for {DEMO_DURATION_SECONDS}s; symbols {', '.join(CRYPTO_SYMBOLS)}"
    )
    try:
        await asyncio.wait_for(engine.connect(), timeout=10)
        await asyncio.wait_for(engine.run(), timeout=DEMO_DURATION_SECONDS)
    except TimeoutError:
        # 显示文字：已达到演示时限
        print("Demo duration reached")
    finally:
        feed.stop()
        await raw_broker.disconnect()

    signals_df = pl.DataFrame(strategy.signals) if strategy.signals else pl.DataFrame()
    funding_df = (
        pl.DataFrame(strategy.funding_events) if strategy.funding_events else pl.DataFrame()
    )
    return {
        "signals": signals_df,
        "funding_events": funding_df,
        "orders": pl.DataFrame(),
        "broker": safe_broker,
    }


# %%
# 路径选择：只有显式启用 LIVE_FEED 才会运行实时路径。
async def crypto_demo_dispatch():
    if not LIVE_FEED:
        # 显示文字：LIVE_FEED=`{LIVE_FEED}`：正在使用模拟经纪商运行离线仿真
        print(f"LIVE_FEED={LIVE_FEED}: running the offline mock-broker simulation")
        return await run_simulated_crypto_demo()
    if not HAS_CREDENTIALS:
        raise RuntimeError("LIVE_FEED requires the Alpaca SDK and paper credentials")
    return await run_live_alpaca_demo()


crypto_results = run_async(crypto_demo_dispatch())

# 显示文字：结果
print("\nRESULTS")
# 显示文字：信号数：`{len(crypto_results['signals'])}`，资金费事件数：`{len(crypto_results['funding_events'])}`，订单数：`{len(crypto_results['orders'])}`
print(
    f"Signals: {len(crypto_results['signals'])}; "
    f"Funding events: {len(crypto_results['funding_events'])}; "
    f"Orders: {len(crypto_results['orders'])}"
)
crypto_results["signals"]

# %%
crypto_results["funding_events"]

# %%
crypto_results["orders"]

# %% [markdown]
# **观察结果**：结果部分在同一次回放中关联了交易信号、资金费事件和投资组合状态。
# 读者由此可以从经纪商执行的角度观察策略在纯回测之外的表现。
#
# **交易启示**：这些时间戳仅用作运行时的时间标记。Alpaca 现货头寸不会收到
# 永续合约资金费。生产环境中的资金费策略需要永续合约交易场所的现金流记录。
# %% [markdown]
# <a id="7-247-trading-considerations"></a>
#
# ## 7. 24/7 交易注意事项
#
# 部署加密货币策略时，应考虑以下事项：
#
# 1. **基础设施**：
#    - 部署在云端，保持全天候运行
#    - 实现心跳监控
#    - 妥善处理断线重连
#
# 2. **风险管理**：
#    - 波动率越高 = 止损幅度越窄
#    - 考虑杠杆头寸的强制平仓风险
#    - 监控交易所维护窗口
#
# 3. **资金费率**：
#    - Binance：00:00、08:00、16:00 UTC
#    - 跟踪资金费，优化开仓和平仓时机
#    - 资金费长期累积，金额可能相当可观

# %%
print("\n" + "=" * 60)
print("24/7 TRADING CONSIDERATIONS")
print("=" * 60)

# 显示文字：1. 全天候运行的基础设施：
print("\n1. Always-On Infrastructure:")
# 显示文字：- 部署到云虚拟机或容器
print("   - Cloud VM or container deployment")
# 显示文字：- 故障后自动重启
print("   - Automatic restart on failure")
# 显示文字：- 健康检查端点
print("   - Health check endpoints")

# 显示文字：2. 资金费结算时点：
print("\n2. Funding Rate Timing:")
# 显示文字：- Binance：00:00、08:00、16:00 UTC
print("   - Binance: 00:00, 08:00, 16:00 UTC")
# 显示文字：- 在 Alpaca 现货市场中，这些时点仅用作时间标记，不代表资金费现金流
print("   - Treat these as clock markers on Alpaca spot, not funding cash flows")
# 显示文字：- 仅在永续合约交易场所核对实际资金费损益
print("   - Reconcile actual funding PnL only on the perpetual venue")

# 显示文字：3. 周末交易注意事项：
print("\n3. Weekend Considerations:")
# 显示文字：- 流动性可能较低
print("   - Liquidity may be lower")
# 显示文字：- 波动率可能骤升
print("   - Volatility can spike")
# 显示文字：- 止损单没有“收盘”时点
print("   - No 'market close' for stops")

# %% [markdown]
# **观察结果**：这份运行检查清单表明，24/7 交易对基础设施的要求
# 与对交易信号的要求同样重要。
#
# **交易启示**：即使策略在回测中表现稳定，如果它沿用股票常规交易时段的
# 维护窗口或值守安排，实际运行时仍可能失败。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **交易标的的映射受交易场所硬性约束，不能当作弹性目标。** 根据 Alpaca 目前的交易清单，ADA 也已纳入
#   可映射的标的子集。上面的输出给出了当前覆盖率，未获支持的永续合约需要其他适配器。
# - **实际部署的信号是动量 z 分数代理指标，并非第 6 章的溢价指数。** 在生产环境中，需要
#   从交易场所的行情源读取永续合约和现货收盘价，计算 `(perp - spot) / spot`。策略结构相同，
#   Alpaca 美元现货市场缺少的是所需的输入序列。
# - **检测资金费结算窗口前，必须先将时间统一为 UTC。** 检查时，不带时区的时间戳按 UTC 解读，
#   带时区的时间戳先转换为 UTC，再与结算小时比较。如果时钟使用其他时区，
#   程序看似在检查，实际上却会漏掉每一个资金费事件。这种故障
#   既不会报错，也不会留下任何日志。
# - **模拟路径不属于影子模式。** 没有凭证时，演示使用基于扁平字典的 `MockCryptoBroker`，
#   仅供检查模拟状态。影子模式需要用 `SafeBroker` 封装真实经纪商连接，
#   具备凭证的实时路径提供了这样的连接。
#
# **下一步**：参见 `09_crypto_funding_deployment_loop.py`，了解以 OKX 为交易场所、
# 按生产环境方式构建的永续合约部署循环。
