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
# <a id="safebroker-risk-controls-demo"></a>
#
# # SafeBroker 风险控制演示
#
# **Docker 镜像**：`ml4t`
#
# **对应小节**：25.7（运行准备）。
#
# **实现技能**：
# - ml4t.live.safety：SafeBroker、LiveRiskConfig、RiskState、RiskLimitError。
# - ml4t.live.safety：在影子模式中用 VirtualPortfolio 跟踪持仓。
# - 紧急停机开关、持仓限额、订单限额和回撤监控。
#
# **学习重点**：
# 本笔记本针对一个模拟经纪商，构造触发 SafeBroker 下述六种风控措施的情景：
#
# 1. **单笔订单规模上限**：每笔最大股数与最大金额。
# 2. **持仓限额**：头寸的最大价值、最大股数及总敞口。
# 3. **速率限制**：每分钟允许的最大订单数。
# 4. **资产限制**：允许或禁止交易的资产清单。
# 5. **紧急停机开关**：触发后，进程重启也会保持停止状态。
# 6. **影子模式**：VirtualPortfolio 跟踪成交，但不触碰经纪商账户。
#
# 另外还有重复订单过滤、价格偏离检查以及当日亏损监控三项控制，可以通过 `LiveRiskConfig` 设置，本例没有演示。`13_runtime_safety_showcase` 将实际触发每日亏损紧急停机与过期数据拒单。
#
# **为什么重要**：
# 实盘交易会损失真实资金。这些保障在多个层次上防范程序缺陷、API 错误、输错数字和策略失控。
#
# **学习目标**
# - 观察当策略请求不安全操作时，各保护层如何拒绝请求。
# - 区分订单级检查、组合级检查，以及跨运行持久化的紧急停机。
# - 将风险控制输出作为操作检查清单，判断运行中每项保护是否真正生效。
#
# **预备知识**
# - 复习第 25.7 节的运行准备，以及本章前文介绍的经纪商封装。
# - 熟悉影子模式，理解为什么仅靠模拟交易不足以决定是否上线。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 设置有意保持简洁，以便看清风险引擎作出的判断。一个轻量级的模拟经纪商就足以展示失败情景及相应的保护措施。

# %%
# 中文说明
# SafeBroker 风险控制演示：检验六项控制以及影子账户的记账机制。
"""SafeBroker Risk Controls Demo: exercise six controls plus shadow accounting."""

import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from async_utils import run_async
from ml4t.backtest.types import Order, OrderSide, OrderStatus, OrderType, Position
from ml4t.live import LiveRiskConfig, RiskLimitError, SafeBroker, VirtualPortfolio
from ml4t.live.protocols import ExecutionCapability

from utils.paths import get_output_dir

# 显示文字：[通过] 已导入 ml4t.live 风险控制组件
print("[OK] ml4t.live risk controls imported")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# %% tags=["parameters"]
# 正式运行的默认设置；papermill 可为 CI 注入覆盖参数
RATE_LIMIT_PER_MINUTE = 3
STATE_DIR = get_output_dir(25, "safety_risk_demo") / "temporary_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
MANAGED_STATE_PATHS: list[Path] = []


# %% [markdown]
# 每个风险控制情景都使用专用的状态路径，便于在不共享文件的情况下测试持久化行为。


# %%
def _temporary_state_path(prefix: str = "nb10_state_") -> str:
    # 中文说明
    # 返回一个独立状态路径，并跟踪对应的状态文件与日志文件。
    """Return one isolated state path and track its state and journal files."""
    state_path = STATE_DIR / f"{prefix}{len(MANAGED_STATE_PATHS) // 2 + 1:02d}.json"
    journal_path = state_path.with_name(f"{state_path.stem}-journal{state_path.suffix}l")
    for path in (state_path, journal_path):
        path.unlink(missing_ok=True)
        MANAGED_STATE_PATHS.append(path)
    return str(state_path)


# %% [markdown]
# <a id="1-mock-broker-for-testing"></a>
#
# ## 1. 用于测试的模拟经纪商
#
# 查询接口将经纪商状态与成交机制分开。这样每次拒单都可归因于风险层，不受连接问题或行情噪声干扰。


# %%
class MockBrokerQueries:
    # 中文说明
    # 提供 `SafeBroker` 所需的连接方法与只读方法。
    """Read-only and connection methods required by `SafeBroker`."""

    async def connect(self) -> None:
        self._connected = True
        logger.info("MockBroker: Connected")

    async def disconnect(self) -> None:
        self._connected = False
        logger.info("MockBroker: Disconnected")

    async def is_connected_async(self) -> bool:
        return self._connected

    @property
    def execution_capabilities(self):
        return frozenset({ExecutionCapability.LIMIT})

    def assert_paper_trading(self) -> None:
        return None

    @property
    def positions(self) -> dict[str, Position]:
        return self._positions.copy()

    @property
    def pending_orders(self) -> list[Order]:
        return self._pending_orders.copy()

    def get_position(self, asset: str) -> Position | None:
        return self._positions.get(asset)

    async def get_positions_async(self) -> dict[str, Position]:
        return self._positions.copy()

    async def get_pending_orders_async(self) -> list[Order]:
        return self._pending_orders.copy()

    async def get_position_async(self, asset: str) -> Position | None:
        return self._positions.get(asset)

    async def get_account_value_async(self) -> float:
        position_value = sum(
            abs(p.quantity) * (p.current_price or p.entry_price) for p in self._positions.values()
        )
        return self._cash + position_value

    async def get_cash_async(self) -> float:
        return self._cash


# %% [markdown]
# 除经纪商本地递增的序号以外，构造订单不会改变状态。


# %%
def make_filled_order(
    broker: Any,
    asset: str,
    quantity: int,
    side: OrderSide,
    order_type: OrderType,
    limit_price: float | None,
    stop_price: float | None,
) -> Order:
    # 中文说明
    # 构造一笔立即成交的模拟订单。
    """Construct one immediately filled synthetic order."""
    broker._order_counter += 1
    price = limit_price or 100.0
    return Order(
        asset=asset,
        side=side,
        quantity=quantity,
        order_type=order_type,
        limit_price=limit_price,
        stop_price=stop_price,
        order_id=f"MOCK-{broker._order_counter}",
        status=OrderStatus.FILLED,
        filled_quantity=quantity,
        filled_price=price,
        filled_at=datetime.now(UTC),
    )


# %% [markdown]
# 成交记账根据同一笔带方向的交易，同步更新持仓数量及现金。


# %%
def apply_mock_fill(broker: Any, order: Order) -> None:
    # 中文说明
    # 将一笔已成交订单应用到模拟经纪商状态。
    """Apply one filled order to synthetic broker state."""
    asset, quantity, side = order.asset, order.quantity, order.side
    price = float(order.filled_price)
    signed_qty = quantity if side == OrderSide.BUY else -quantity
    current = broker._positions.get(asset)
    if current:
        new_qty = current.quantity + signed_qty
        if new_qty == 0:
            del broker._positions[asset]
        else:
            current.quantity = new_qty
    else:
        broker._positions[asset] = Position(
            asset=asset,
            quantity=signed_qty,
            entry_price=price,
            entry_time=datetime.now(UTC),
            current_price=price,
        )
    transaction = quantity * price
    broker._cash += transaction if side == OrderSide.SELL else -transaction


# %% [markdown]
# 可更改状态的经纪商在查询接口之外，增加了提交后立即成交的能力。


# %%
class MockBroker(MockBrokerQueries):
    # 中文说明
    # 用于检验 `SafeBroker` 各项控制的模拟经纪商。
    """Synthetic broker for exercising `SafeBroker` controls."""

    def __init__(self, initial_cash: float = 100_000.0):
        self._cash = initial_cash
        self._positions: dict[str, Position] = {}
        self._pending_orders: list[Order] = []
        self._connected = False
        self._order_counter = 0

    async def submit_order_async(
        self,
        asset: str,
        quantity: int,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        **_: Any,
    ) -> Order:
        # 中文说明
        # 立即成交一笔订单，并更新模拟账户状态。
        """Fill one order immediately and update synthetic account state."""
        if side is None:
            side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            quantity = abs(quantity)
        order = make_filled_order(self, asset, quantity, side, order_type, limit_price, stop_price)
        apply_mock_fill(self, order)
        logger.info("MockBroker: %s %s %s @ $%.2f", side.value, quantity, asset, order.filled_price)
        return order

    async def cancel_order_async(self, order_id: str) -> bool:
        return False

    async def close_position_async(self, asset: str) -> Order | None:
        pos = self._positions.get(asset)
        if pos and pos.quantity != 0:
            side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            return await self.submit_order_async(asset, abs(pos.quantity), side)
        return None


# %% [markdown]
# <a id="2-demo-helper-function"></a>
#
# ## 2. 演示辅助函数
#
# 所有尝试提交的订单都由同一辅助函数运行并打印结果，读起来就像操作员控制台：请求要么获准，要么由控制层说明拒绝理由。每个预期放行或拦截的结果都转化为可执行断言。


# %%
def run_demo(coro, expect_error: bool = False):
    # 中文说明
    # 运行异步演示；若出现非预期结果，使笔记本直接失败。
    """Run an async demo and fail the notebook on an unexpected outcome."""
    try:
        result = run_async(coro)
    except RiskLimitError as e:
        if not expect_error:
            raise AssertionError(f"Unexpected risk block: {e}") from e
        # 显示文字：[通过] 订单按预期被拦截：`{e}`
        print(f"   [OK] Blocked as expected: {e}")
        return None
    if expect_error:
        raise AssertionError("Expected RiskLimitError, but the order was accepted")
    # 显示文字：[通过] 风险控制层已接受订单
    print("   [OK] Order accepted by control layer")
    return result


# %% [markdown]
# 下方各演示都用同一辅助函数报告结果，放行与拦截一目了然。生产风控层也需要这样的特性：在时间紧迫的真实事件中，如果不同错误的报告方式不一致，诊断就会变得困难。

# %% [markdown]
# <a id="3-demonstration-order-size-limits"></a>
#
# ## 3. 演示：单笔订单规模上限
#
# SafeBroker 对每笔订单的股数及金额设上限。
#
# 第一个演示回答一个最简单的生产问题：在其他组件来得及反应前，一笔出错的订单是否就能造成灾难性损失？

# %%
print("\n" + "=" * 70)
# 显示文字：演示 1：单笔订单规模上限
print("DEMO 1: Order Size Limits")
print("=" * 70)

# 用临时文件保存状态，避免冲突
state_file = _temporary_state_path()

broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_order_shares=50,  # 每笔订单最多 50 股
    max_order_value=5_000.0,  # 每笔订单最多 $5,000
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
# 为本例涉及的每项资产预置参考报价，供数据过期检查使用。
safe_broker.record_market_snapshot("AAPL", 100.0)
safe_broker.record_market_snapshot("TSLA", 600.0)

# 显示文字：1. 订单在限额内（10 股 × $100 = $1,000）：
print("\n1. Order within limits (10 shares @ $100 = $1,000):")
run_demo(safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))

# 显示文字：2. 订单超过股数上限（100 股，上限为 50）：
print("\n2. Order exceeds share limit (100 shares, limit is 50):")
run_demo(
    safe_broker.submit_order_async("AAPL", 100, OrderSide.BUY),
    expect_error=True,
)

# 显示文字：3. 订单超过金额上限（10 股 × $600 = $6,000）：
print("\n3. Order exceeds value limit (10 shares @ $600 = $6,000):")
# 先建立一个头寸，以设置价格
broker._positions["TSLA"] = Position(
    asset="TSLA",
    quantity=1,
    entry_price=600.0,
    entry_time=datetime.now(UTC),
    current_price=600.0,
)
run_demo(
    safe_broker.submit_order_async(
        "TSLA", 10, OrderSide.BUY, order_type=OrderType.LIMIT, limit_price=600.0
    ),
    expect_error=True,
)

# %% [markdown]
# 股数超限与名义金额超限都会在经纪商看到订单请求之前被拦截，从而限制单个误输指令可能造成的损失。

# %% [markdown]
# <a id="4-demonstration-position-limits"></a>
#
# ## 4. 演示：持仓限额
#
# SafeBroker 约束单个头寸的最大规模及组合总敞口。这里要回答的是一个组合层面的问题：一连串单独看来都有效的订单，会不会使账户累积到不安全的状态？

# %%
print("\n" + "=" * 70)
# 显示文字：演示 2：持仓限额
print("DEMO 2: Position Limits")
print("=" * 70)

# 将金额限额设得远高于准备建立的头寸，单独检验股数上限。
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_position_value=100_000.0,
    max_position_shares=100,
    max_total_exposure=200_000.0,
    max_order_value=20_000.0,
    max_order_shares=200,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("AAPL", 100.0)

# 显示文字：1. 股数上限：先按每股 $100 建仓 50 股：
print("\n1. Share cap: start with 50 shares @ $100:")
run_demo(safe_broker.submit_order_async("AAPL", 50, OrderSide.BUY))
# 显示文字：2. 股数上限：再买 60 股就会达到 110 股：
print("\n2. Share cap: adding 60 would reach 110 shares:")
run_demo(
    safe_broker.submit_order_async("AAPL", 60, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 使用另一个独立经纪商，将单头寸金额上限与股数、总敞口检查分开。

# %%
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())
config = LiveRiskConfig(
    execution_mode="paper",
    max_position_value=10_000.0,
    max_position_shares=200,
    max_total_exposure=200_000.0,
    max_order_value=20_000.0,
    max_order_shares=200,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("MSFT", 150.0)

# 显示文字：3. 头寸金额上限：以 $150 买入 100 股 MSFT 将达到 $15,000：
print("\n3. Position-value cap: 100 MSFT @ $150 would be $15,000:")
run_demo(
    safe_broker.submit_order_async(
        "MSFT", 100, OrderSide.BUY, order_type=OrderType.LIMIT, limit_price=150.0
    ),
    expect_error=True,
)

# %% [markdown]
# 第三个经纪商先建立两个有效头寸，随后用一笔新订单单独触发总敞口上限。

# %%
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())
config = LiveRiskConfig(
    execution_mode="paper",
    max_position_value=20_000.0,
    max_position_shares=200,
    max_total_exposure=15_000.0,
    max_order_value=20_000.0,
    max_order_shares=200,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
for symbol in ("AAPL", "MSFT", "GOOGL"):
    safe_broker.record_market_snapshot(symbol, 100.0)

# 显示文字：4. 总敞口：建立 $5,000 和 $8,000 的有效头寸：
print("\n4. Total exposure: build valid $5,000 and $8,000 positions:")
run_demo(safe_broker.submit_order_async("AAPL", 50, OrderSide.BUY))
run_demo(safe_broker.submit_order_async("MSFT", 80, OrderSide.BUY))
# 显示文字：5. 总敞口：再增加 $3,000 将使敞口升至 $16,000：
print("\n5. Total exposure: another $3,000 would raise exposure to $16,000:")
run_demo(
    safe_broker.submit_order_async("GOOGL", 30, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 上述每个情景都使用独立的经纪商实例，以便分别触发股数上限、单头寸金额上限和总敞口上限，避免先执行的检查掩盖正在测试的拒单条件。之所以需要组合层面的限额，是因为一连串订单即使每笔单独看都合理，累积起来也可能形成过大的持仓。

# %% [markdown]
# <a id="5-demonstration-rate-limiting"></a>
#
# ## 5. 演示：速率限制
#
# SafeBroker 限制每分钟的订单数。当循环在无人值守的情况下运行时，反复发生的小错误可能与一笔巨额错单一样具有破坏性。

# %%
print("\n" + "=" * 70)
# 显示文字：演示 3：速率限制
print("DEMO 3: Rate Limiting")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_orders_per_minute=RATE_LIMIT_PER_MINUTE,
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    dedup_window_seconds=0.0,  # 本演示关闭重复订单过滤
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)

# 显示文字：快速提交 5 笔订单（上限为每分钟 3 笔）：
print("\nSubmitting 5 orders rapidly (limit is 3/minute):")
symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]  # 使用不同品种，避免重复订单检查
for sym in symbols:
    safe_broker.record_market_snapshot(sym, 100.0)
for i in range(5):
    print(f"\nOrder {i + 1} ({symbols[i]}):")
    run_demo(
        safe_broker.submit_order_async(symbols[i], 10, OrderSide.BUY),
        expect_error=(i >= 3),  # 预期第 3 笔订单之后出现错误
    )

# %% [markdown]
# 尽管这批订单中的每一笔都能通过其余所有检查，连续快速提交时，第四笔订单仍会被拒绝。订单速率上限可以保护账户，限制失控循环或重复信号引发的连续下单，也能避免执行代码因请求过于频繁而触发经纪商的限流封禁。

# %% [markdown]
# <a id="6-demonstration-asset-restrictions"></a>
#
# ## 6. 演示：资产限制
#
# SafeBroker 可以只允许交易指定资产，也可以禁止特定资产。这样即使选股逻辑出错，实盘系统仍能将策略限制在已获授权的投资范围内。

# %%
print("\n" + "=" * 70)
# 显示文字：演示 4：资产限制
print("DEMO 4: Asset Restrictions")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

# 只允许指定 ETF
config = LiveRiskConfig(
    execution_mode="paper",
    allowed_assets={"SPY", "QQQ", "IWM"},  # 允许名单
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
# 只为 SPY 预置报价：AAPL 会先被资产限制检查拦截，尚未进入数据过期检查。
safe_broker.record_market_snapshot("SPY", 100.0)

# 显示文字：1. 交易 SPY（允许）：
print("\n1. Trading SPY (allowed):")
run_demo(safe_broker.submit_order_async("SPY", 10, OrderSide.BUY))

# 显示文字：2. 交易 AAPL（不在允许名单）：
print("\n2. Trading AAPL (not in allowed list):")
run_demo(
    safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 接着检查禁止名单路径：未受限资产的订单获准，名单内任何品种的订单都会在到达经纪商之前被拒绝。

# %%
# 显示文字：--- 测试禁止交易的资产 ---
print("\n--- Testing Blocked Assets ---")
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    blocked_assets={"TSLA", "GME", "AMC"},  # 将波动较大的股票列入禁止名单
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
# 只为 AAPL 预置报价：GME 会先被资产限制检查拦截，尚未进入数据过期检查。
safe_broker.record_market_snapshot("AAPL", 100.0)

# 显示文字：3. 交易 AAPL（未被禁止）：
print("\n3. Trading AAPL (not blocked):")
run_demo(safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))

# 显示文字：4. 交易 GME（被禁止）：
print("\n4. Trading GME (blocked):")
run_demo(
    safe_broker.submit_order_async("GME", 10, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 允许名单与禁止名单共同划定策略能够触碰的硬性边界。这是一项运行保障，可以阻止选股程序的错误将订单送往不支持或明确禁用的品种。

# %% [markdown]
# <a id="7-demonstration-kill-switch"></a>
#
# ## 7. 演示：紧急停机开关
#
# 紧急停机开关一旦触发，进程重启后仍保持锁定。它适用于应当暂停所有新订单、直到人工明确恢复系统的情况。

# %%
print("\n" + "=" * 70)
# 显示文字：演示 5：紧急停机开关
print("DEMO 5: Kill Switch")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    dedup_window_seconds=0.0,  # 在本演示中关闭
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("AAPL", 100.0)

# 显示文字：1. 紧急停机前的正常交易：
print("\n1. Normal trading before kill switch:")
run_demo(safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))

# 显示文字：2. 激活紧急开关（人工紧急停机）：
print("\n2. Activating kill switch (manual emergency halt):")
safe_broker.enable_kill_switch("Manual test - simulating emergency")
# 显示文字：紧急停机开关已激活！
print("   Kill switch activated!")

# 显示文字：3. 尝试在紧急开关激活时交易：
print("\n3. Attempting to trade with kill switch active:")
run_demo(
    safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 从同一状态文件重建 `SafeBroker`。若锁定状态不能在新实例中恢复，单改进程内的开关并不能起到持久保护作用。

# %%
# 显示文字：4. 检查状态持久化……
print("\n4. Checking state persistence...")
safe_broker.close_persistence()
new_safe_broker = SafeBroker(MockBroker(), config)
# 显示文字：紧急停机开关是否仍然激活：`{new_safe_broker._state.kill_switch_activated}`
print(f"   Kill switch still active: {new_safe_broker._state.kill_switch_activated}")
print(f"   Reason: {new_safe_broker._state.kill_switch_reason}")
assert new_safe_broker._state.kill_switch_activated

# 显示文字：5. 解除紧急停机（人工恢复）：
print("\n5. Disabling kill switch (manual recovery):")
new_safe_broker.disable_kill_switch()
# 显示文字：紧急停机开关已解除！
print("   Kill switch disabled!")

# 显示文字：6. 恢复后的交易：
print("\n6. Trading after recovery:")
new_safe_broker.record_market_snapshot("AAPL", 100.0)
_ = run_demo(new_safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))
new_safe_broker.close_persistence()

# %% [markdown]
# 第二个 `SafeBroker` 从状态文件读取锁定标志，因此停机会持续到触发它的进程结束之后，不会随内核退出而消失。若停机状态不能跨进程保存，重启操作就可能悄然重新启用一项因真实风险事件被暂停的策略。

# %% [markdown]
# <a id="8-demonstration-shadow-mode"></a>
#
# ## 8. 演示：影子模式
#
# 影子模式记录订单，但不执行订单。它用 VirtualPortfolio 逼真地跟踪持仓，防止策略因误以为尚未持仓而无限循环买入。

# %%
print("\n" + "=" * 70)
# 显示文字：演示 6：影子模式（不向经纪商提交）
print("DEMO 6: Shadow Mode (No Broker Submission)")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    shadow_mode=True,  # 启用影子模式
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("AAPL", 100.0)

# 显示文字：1. 在影子模式下提交订单：
print("\n1. Submitting order in shadow mode:")
order = run_demo(safe_broker.submit_order_async("AAPL", 100, OrderSide.BUY))

# 显示文字：2. 查看虚拟头寸（模拟实际经纪商执行该订单后会形成的持仓）：
print("\n2. Checking virtual position (shadows real broker):")
pos = safe_broker.get_position("AAPL")
if pos:
    # 显示文字：虚拟头寸：`{pos.quantity}` 股，每股 $`{pos.entry_price:.2f}`
    print(f"   Virtual position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
else:
    raise AssertionError("Shadow order did not update the virtual position")

# 显示文字：3. 检查实际经纪商头寸（应为空）：
print("\n3. Checking real broker position (should be empty):")
real_pos = broker.get_position("AAPL")
if real_pos:
    raise AssertionError(f"Shadow order reached the real broker: {real_pos.quantity} shares")
else:
    # 显示文字：实际经纪商没有头寸（正确，当前为影子模式）
    print("   Real broker has NO position (correct - shadow mode)")

# 显示文字：4. 虚拟组合的账户价值：
print("\n4. Virtual portfolio account value:")
value = run_async(safe_broker.get_account_value_async())
# 显示文字：虚拟账户价值：$`{value:,.2f}`
print(f"   Virtual account value: ${value:,.2f}")

# %% [markdown]
# 影子模式更新虚拟投资组合，而底层经纪商仍为空仓。因此无需改变实际库存，就能观察整条路由路径。这使它适合作为端到端路由的首次验证，先于模拟账户，更先于实资交易。

# %% [markdown]
# <a id="9-demonstration-virtualportfolio-details"></a>
#
# ## 9. 演示：VirtualPortfolio 的细节
#
# VirtualPortfolio 负责影子模式下的持仓跟踪，包括按数量加权的成本基础，以及头寸由多翻空或由空翻多。

# %%
print("\n" + "=" * 70)
# 显示文字：演示 7：用 VirtualPortfolio 跟踪头寸
print("DEMO 7: VirtualPortfolio Position Tracking")
print("=" * 70)

portfolio = VirtualPortfolio(initial_cash=100_000.0)

# 显示文字：1. 初始状态：
print("\n1. Initial state:")
print(f"   Cash: ${portfolio.cash:,.2f}")
print(f"   Positions: {len(portfolio.positions)}")

# 模拟买单
buy_order = Order(
    asset="AAPL",
    side=OrderSide.BUY,
    quantity=100,
    filled_quantity=100,
    filled_price=150.0,
    status=OrderStatus.FILLED,
)
portfolio.process_fill(buy_order)

# 显示文字：2. 以每股 $150 买入 100 股 AAPL 后：
print("\n2. After buying 100 AAPL @ $150:")
pos = portfolio.positions.get("AAPL")
# 显示文字：头寸：`{pos.quantity}` 股，每股 $`{pos.entry_price:.2f}`
print(f"   Position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
print(f"   Cash: ${portfolio.cash:,.2f}")
# 显示文字：账户价值：$`{portfolio.account_value:,.2f}`
print(f"   Account value: ${portfolio.account_value:,.2f}")
assert pos.quantity == 100
assert pos.entry_price == 150.0
assert portfolio.account_value == 100_000.0

# %%
# 以更高价格加仓
buy_order2 = Order(
    asset="AAPL",
    side=OrderSide.BUY,
    quantity=100,
    filled_quantity=100,
    filled_price=160.0,
    status=OrderStatus.FILLED,
)
portfolio.process_fill(buy_order2)

# 显示文字：3. 以每股 $160 再买 100 股 AAPL 后（加权平均成本）：
print("\n3. After buying 100 more AAPL @ $160 (weighted avg cost):")
pos = portfolio.positions.get("AAPL")
# 显示文字：头寸：`{pos.quantity}` 股，每股 $`{pos.entry_price:.2f}`
print(f"   Position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
print(f"   Cash: ${portfolio.cash:,.2f}")
assert pos.quantity == 200
assert pos.entry_price == 155.0

# 部分卖出
sell_order = Order(
    asset="AAPL",
    side=OrderSide.SELL,
    quantity=50,
    filled_quantity=50,
    filled_price=170.0,
    status=OrderStatus.FILLED,
)
portfolio.process_fill(sell_order)

# 显示文字：4. 以每股 $170 卖出 50 股 AAPL 后：
print("\n4. After selling 50 AAPL @ $170:")
pos = portfolio.positions.get("AAPL")
print(f"   Position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
print(f"   Cash: ${portfolio.cash:,.2f}")
# 显示文字：账户价值：$`{portfolio.account_value:,.2f}`
print(f"   Account value: ${portfolio.account_value:,.2f}")
assert pos.quantity == 150
assert pos.entry_price == 155.0
assert portfolio.account_value == 103_000.0

# %%
for managed_path in MANAGED_STATE_PATHS:
    for candidate in (
        managed_path,
        managed_path.with_name(f"{managed_path.name}.lock"),
        managed_path.with_name(f"{managed_path.name}.head"),
    ):
        candidate.unlink(missing_ok=True)

unexpected_state_files = list(STATE_DIR.iterdir())
assert not unexpected_state_files, f"Temporary state residue: {unexpected_state_files}"
STATE_DIR.rmdir()
# 显示文字：[通过] 已清理 `{len(MANAGED_STATE_PATHS)}` 个受管理的状态及日志路径
print(f"[OK] Cleaned {len(MANAGED_STATE_PATHS)} managed state and journal paths")

# %% [markdown]
# 虚拟组合显式记录成本基础和部分平仓，不把这些细节留给不透明的实现。影子或模拟环境若缺少这类记账，会遮蔽本应借它发现的状态管理缺陷；而在实盘中，这些缺陷会造成真实损失。

# %% [markdown]
# <a id="summary-controls-exercised-above"></a>
#
# ## 总结：本例实际检验的控制
#
# | 控制 | 本笔记本演示的行为 |
# |---------|---------------------------|
# | **单笔订单规模上限** | 股数或金额超限的订单在到达经纪商之前被拒绝 |
# | **持仓限额** | 按单个头寸限制价值和股数，阻止不安全的累积持仓 |
# | **速率限制** | 连续提交的一批有效订单在达到每分钟上限时被拦截 |
# | **资产限制** | 允许与禁止名单维持既定的资产边界 |
# | **紧急停机开关** | 手工停机后，即使重建 `SafeBroker` 仍保留锁定状态 |
# | **影子模式** | `VirtualPortfolio` 跟踪成交，而底层经纪商仍为空仓 |
#
# **在其他位置介绍的控制**：
# - **重复订单过滤**与**价格偏离检查**分别通过 `LiveRiskConfig.dedup_window_seconds` 和 `LiveRiskConfig.max_price_deviation_pct` 配置；本例没有将二者列为实际执行的结果。
# - **每日亏损回撤监控**与**拒绝过期数据**见 `13_runtime_safety_showcase`，其中让同一 `SafeBroker` 实例经历两种故障情景，展示紧急停机锁定的完整行为。
#
# **演示依赖的其他功能**：
# - **状态持久化**：紧急开关与每日计数器在重启后保留。
# - **原子写入**：状态文件采用原子 JSON 写入，防止文件损坏。
#
# **实践建议**：
# 1. 总是从 `shadow_mode=True` 开始。
# 2. 逐步过渡到模拟账户交易。
# 3. 转入实盘时使用保守的限额。
# 4. 监控状态文件，注意紧急停机开关是否被激活。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **多层防护**：SafeBroker 将相互独立的控制叠加，避免一项配置错误就使订单完全绕开检查。本例实际演示六项；其余的重复订单、误输价格与回撤检查也通过同一 `LiveRiskConfig` 接口接入，但没有列为此次演示的输出。
# 2. **通过 LiveRiskConfig 配置**：订单规模、头寸敞口、速率上限与回撤阈值均为可配置参数，不必改动逻辑。
# 3. **紧急停机跨重启保持有效**：发生紧急停机后，即使进程重启也必须人工解除，防止无意间重新启用已被停掉的策略。
# 4. **用 VirtualPortfolio 实现影子模式**：系统记录并跟踪订单，按实际口径核算成本基础，同时不改变经纪商状态，因此适合作为最安全的初始部署步骤。
#
# **下一步**：将这些控制与 `08_pipeline_verification` 的一致性检查结合，此后在从影子模式过渡到模拟交易时保留相同的 SafeBroker 配置。
