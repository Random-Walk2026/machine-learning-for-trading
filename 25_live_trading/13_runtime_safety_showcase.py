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
# <a id="runtime-safety-showcase-stale-data-kill-switch-reconciliation-health"></a>
#
# # 运行时安全演示：行情过期、紧急停机、对账与健康状态
#
# **Docker 镜像**：`ml4t`
#
# **对应小节**：25.7（运行准备）。
#
# **实现技能**：
# - `ml4t.live.safety`：实际执行 `max_data_staleness_seconds` 和 `max_daily_loss` 两项控制。
# - `ml4t.live.safety`：持久化的 `RiskState` 和 `SafeBroker.connect()` 启动对账。
# - `ml4t.live.engine`：`LiveEngine.runtime_status()`，以及 `ok` / `waiting_for_data` / `feed_silent` / `idle_market_closed` / `broker_disconnected` / `stopped` 等健康状态。
# - 使用 `ml4t-live` 命令行界面在进程外查看运行情况。
#
# **为什么要做这个演示？**
#
# `10_safety_risk_demo` 介绍策略作者提供给操作人员的可配置风控设置。本笔记本检查运行时的保障：在实盘部署必须承受的情景中，系统*发生故障时*究竟会怎样。运行前检查清单要有价值，必须验证其控制在相应风险真正发生时确实生效。这里将各项控制置于其设计所针对的故障情景中。
#
# **学习目标**
# - 观察 `SafeBroker` 在 `MarketSnapshot` 过期或当日亏损超限时拒绝订单，并确认重建 `SafeBroker` 后紧急停机开关仍然锁定。
# - 构造一份刻意与经纪商不一致的持久化状态文件，检查有差异的 `reconciliation_report`，处理差异后重连并得到一致的报告。
# - 读取 `LiveEngine.runtime_status()`，观察引擎在第 25.7 节列出的健康状态之间转换。
# - 使用 `ml4t-live` 命令行界面在进程外检查持久化状态文件。
#
# **预备知识**
# - 已按 `pyproject.toml` 锁定的版本安装 `ml4t-live`（从仓库根目录运行 `uv sync`）。
# - 阅读第 25.7 节了解运维背景；可配置的风控设置见 `10_safety_risk_demo`。
# - 无需经纪商凭证或交易所访问权限；每个演示都使用模拟经纪商。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 配置依赖、日志和一个满足 `SafeBroker` 接口要求的最小异步经纪商。模拟经纪商有意维护自身状态，使每个演示都能设置头寸、订单和账户价值快照，无须连接真实交易场所。

# %%
# 中文说明
# 运行时安全演示：数据过期、当日亏损、对账以及引擎健康状态。
"""Runtime Safety Showcase: stale-data, daily-loss, reconciliation, and engine health states."""

import asyncio
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from ml4t.backtest.strategy import Strategy
from ml4t.backtest.types import Order, OrderSide, OrderStatus, OrderType, Position
from ml4t.live import LiveRiskConfig, RiskLimitError, RiskState, SafeBroker
from ml4t.live.engine import LiveEngine

from utils.paths import get_output_dir

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_demo(awaitable):
    # 中文说明
    # 在笔记本内核当前活动的事件循环之外运行异步演示。
    """Run an async demo outside the notebook kernel's active event loop."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(awaitable)).result()


# %% tags=["parameters"]
# 正式运行使用的默认值；papermill 可注入覆盖参数
STALE_DATA_WAIT_SECONDS = 1.5  # 等待多长时间后，使用已经过期的数据再次尝试
KILL_SWITCH_LOSS_USD = 1_000.0  # 用来触发保护机制的模拟权益回撤
HEALTH_OBSERVATION_SECONDS = 6  # 观察引擎健康状态的总实际经过时间
STATE_DIR = get_output_dir(25, "runtime_safety_showcase") / "temporary_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="a-synthetic-broker"></a>
#
# ### 模拟经纪商
#
# 查询接口只暴露 `SafeBroker` 所需的状态。提交订单的代码放在后面的独立单元，使读者能够区分读取经纪商状态和改变它的状态。


# %%
class DemoBrokerQueries:
    # 中文说明
    # 提供 `SafeBroker` 所要求的连接方法及只读方法。
    """Connection and read-only methods required by `SafeBroker`."""

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def is_connected_async(self) -> bool:
        return self._connected

    @property
    def execution_capabilities(self):
        return frozenset()

    def assert_paper_trading(self) -> None:
        return None

    def get_position(self, asset: str) -> Position | None:
        return self.positions.get(asset)

    async def get_position_async(self, asset: str) -> Position | None:
        return self.positions.get(asset)

    async def get_positions_async(self) -> dict[str, Position]:
        return dict(self.positions)

    async def get_pending_orders_async(self) -> list[Order]:
        return list(self.pending_orders)

    async def get_account_value_async(self) -> float:
        return self.account_value

    async def get_cash_async(self) -> float:
        return self.account_value


# %% [markdown]
# 可改变状态的模拟经纪商只在本地添加模拟订单，从不打开外部连接。


# %%
class DemoBroker(DemoBrokerQueries):
    def __init__(
        self,
        *,
        positions: dict[str, Position] | None = None,
        pending_orders: list[Order] | None = None,
        account_value: float = 100_000.0,
    ) -> None:
        self._connected = False
        self.positions = dict(positions or {})
        self.pending_orders = list(pending_orders or [])
        self.account_value = float(account_value)
        self._order_counter = 0

    async def submit_order_async(
        self,
        asset: str,
        quantity: float,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        **_: Any,
    ) -> Order:
        if side is None:
            side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            quantity = abs(quantity)
        self._order_counter += 1
        order = Order(
            asset=asset,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            order_id=f"DEMO-{self._order_counter:04d}",
            status=OrderStatus.PENDING,
            created_at=datetime.now(UTC),
        )
        self.pending_orders.append(order)
        return order

    async def cancel_order_async(self, order_id: str) -> bool:
        return False

    async def close_position_async(self, asset: str) -> Order | None:
        return None


# %% [markdown]
# <a id="1-stale-data-rejection"></a>
#
# ## 1. 拒绝基于过期数据的订单
#
# 每当引擎接收到 K 线，`SafeBroker` 就为相应资产保存一份 `MarketSnapshot`。每次处理下单意图时，都要比较该快照的年龄与 `LiveRiskConfig.max_data_staleness_seconds`。快照超过门槛时抛出 `RiskLimitError`，因为最后已知价格已不够可靠，不能再拿来确定头寸规模。
#
# 下方将过期门槛设为 1 秒。先用新鲜快照提交一笔订单并获得接受，再等待超过门槛后提交另一笔。第二笔必须失败。此时没有自动重试，也不会退回旧价格；策略只能等待新数据或暂停行动。


# %%
def _temp_state_path(prefix: str) -> Path:
    # 中文说明
    # 返回笔记本独立输出目录中一条尚不存在的路径。
    """Return a non-existent path inside the isolated notebook output directory."""
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=STATE_DIR)
    os.close(fd)
    p = Path(name)
    p.unlink(missing_ok=True)
    return p


def _cleanup_state_path(path: Path) -> None:
    # 中文说明
    # 移除临时风险状态文件，以及同目录默认配套的日志文件。
    """Remove a temporary risk-state file and its default sibling journal."""
    journal = path.with_name(f"{path.stem}-journal{path.suffix or '.json'}l")
    for candidate in (
        path,
        path.with_name(f"{path.name}.lock"),
        journal,
        journal.with_name(f"{journal.name}.lock"),
        journal.with_name(f"{journal.name}.head"),
    ):
        candidate.unlink(missing_ok=True)


stale_state = _temp_state_path("nb13_stale_")
stale_broker = DemoBroker()
stale_safe = SafeBroker(
    stale_broker,
    LiveRiskConfig(
        execution_mode="paper",
        max_order_value=10_000.0,
        max_data_staleness_seconds=1.0,
        state_file=str(stale_state),
    ),
)
run_demo(stale_safe.connect())

# 快照新鲜，订单被接受
stale_safe._record_market_data(datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})
fresh_order = run_demo(stale_safe.submit_order_async("DEMO", 10))
# 显示文字：fresh_data_order：已接受（`{fresh_order.order_type.value}` `{fresh_order.quantity}` DEMO）
print(f"fresh_data_order: accepted ({fresh_order.order_type.value} {fresh_order.quantity} DEMO)")

# 等待时间超过行情过期门槛
time.sleep(STALE_DATA_WAIT_SECONDS)

try:
    run_demo(stale_safe.submit_order_async("DEMO", 1))
except RiskLimitError as exc:
    print(f"stale_data_block: {exc}")
else:
    raise AssertionError("Stale market data did not block the second order")

run_demo(stale_safe.disconnect())
_cleanup_state_path(stale_state)

# %% [markdown]
# 第二笔订单不会到达经纪商适配器。`RiskLimitError` 同时携带测得的快照年龄和配置阈值，据此操作人员才能决定是放宽时限、调查行情源，还是暂停运行。
#
# 交易场所中断时行情源停止更新，是实盘中常见的故障。若在中断期间继续按最后已知价格交易，原本为了止损而设计的策略可能适得其反。过期检查让第 25.7 节中“价格必须是最新的”这一运行前要求，在执行时真正得到强制落实。

# %% [markdown]
# <a id="2-auto-kill-switch-trip-on-daily-loss-breach"></a>
#
# ## 2. 当日亏损超限时自动触发紧急停机
#
# 每次提交订单也会读取经纪商的账户价值。第一次读取确定本时段的初始权益，此后以当前值相对该基准的下降额衡量日内亏损，最低按零计。当亏损超过 `LiveRiskConfig.max_daily_loss`，紧急停机开关锁定，订单被拒绝。
#
# 本例在交易时段中途修改模拟经纪商的 `account_value`，以模拟权益回撤。第一笔订单确定起始权益，随后权益下降，下一笔订单触发停机。持久化的 `RiskState` 记录触发原因，使同日重启后仍保持锁定。

# %%
killswitch_state = _temp_state_path("nb13_killswitch_")
killswitch_broker = DemoBroker(account_value=100_000.0)
killswitch_safe = SafeBroker(
    killswitch_broker,
    LiveRiskConfig(
        execution_mode="paper",
        max_order_value=10_000.0,
        max_daily_loss=KILL_SWITCH_LOSS_USD,
        max_data_staleness_seconds=60.0,
        state_file=str(killswitch_state),
    ),
)
run_demo(killswitch_safe.connect())
killswitch_safe._record_market_data(datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})

# 将 session_start_equity 的基准设为 $100k（十万美元）
run_demo(killswitch_safe.submit_order_async("DEMO", 1))
print(f"pre_drawdown_state: kill_switch={killswitch_safe._state.kill_switch_activated}")

# 模拟账户权益下降
killswitch_broker.account_value = 100_000.0 - (KILL_SWITCH_LOSS_USD + 250.0)
killswitch_safe._record_market_data(datetime.now(UTC), {"DEMO": {"close": 99.0}}, {})

try:
    run_demo(killswitch_safe.submit_order_async("DEMO", 1))
except RiskLimitError as exc:
    print(f"daily_loss_block: {exc}")
else:
    raise AssertionError("Daily-loss breach did not block the order")

print(
    "post_breach_state: "
    f"kill_switch={killswitch_safe._state.kill_switch_activated} "
    f"daily_loss=${killswitch_safe._state.daily_loss:,.0f} "
    f"reason={killswitch_safe._state.kill_switch_reason!r}"
)
run_demo(killswitch_safe.disconnect())

# %% [markdown]
# <a id="2a-reconstructing-safebroker-from-the-state-file"></a>
#
# ### 2a. 从状态文件重建 `SafeBroker`
#
# 实际引擎重启会根据状态文件重新实例化 `SafeBroker`。锁定状态和触发原因会保留，下一笔订单将在到达停机开关之后的任何风险检查前直接被拒绝。

# %%
killswitch_safe2 = SafeBroker(
    DemoBroker(account_value=100_000.0),
    LiveRiskConfig(
        execution_mode="paper",
        max_order_value=10_000.0,
        max_daily_loss=KILL_SWITCH_LOSS_USD,
        max_data_staleness_seconds=60.0,
        state_file=str(killswitch_state),
    ),
)
print(
    "after_restart_state: "
    f"kill_switch={killswitch_safe2._state.kill_switch_activated} "
    f"reason={killswitch_safe2._state.kill_switch_reason!r}"
)
run_demo(killswitch_safe2.connect())
killswitch_safe2._record_market_data(datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})
try:
    run_demo(killswitch_safe2.submit_order_async("DEMO", 1))
except RiskLimitError as exc:
    print(f"post_restart_block: {exc}")
else:
    raise AssertionError("Persisted kill switch did not block the restarted broker")
run_demo(killswitch_safe2.disconnect())

# 为后续演示重置状态
_cleanup_state_path(killswitch_state)

# %% [markdown]
# 紧急停机开关落实了第 25.7 节的要求，即控制机制应独立于被控制的部件。由于锁定状态保存在文件中，引擎崩溃、重新连接都不会悄然恢复交易；操作员必须显式解除锁定，引擎才能继续。促使 `12_ib_basket_rebalance_demo` 加入启动对账的周五盘后头寸累积事件，本质是相同类型的问题，只是发生在持仓而非损益层面。
#
# 将锁定状态持久化，才能让紧急开关在紧急情况下真正可用。若没有持久化，开关只是进程内存中的一个标志，而在混乱交易日后的恢复过程中才发现这一区别，时机最为糟糕。

# %% [markdown]
# <a id="3-reconciliation-report-on-a-divergent-state-file"></a>
#
# ## 3. 对账报告如何呈现状态文件与经纪商之间的差异？
#
# `SafeBroker.connect()` 将上一时段持久化的快照与经纪商当前的权威状态逐项比较。下面的状态文件声称策略在上个时段结束时持有 10 股 AAPL 多头，还有一笔有效的 LIMIT 限价单；随后连接的经纪商却查不到这两项。对账报告列出所有差异。在报告一致或操作员明确清理持久化状态之前，生产启动器会拒绝新一轮交易。

# %%
recon_state = _temp_state_path("nb13_recon_")
divergent = RiskState(
    date=datetime.now(UTC).date().isoformat(),
    persisted_positions={"AAPL": 10.0},
    persisted_pending_orders=[
        {
            "asset": "AAPL",
            "side": "buy",
            "quantity": 10.0,
            "order_type": "limit",
            "limit_price": 150.0,
        }
    ],
)
recon_state.write_text(json.dumps(divergent.to_dict(), indent=2))
recon_state.chmod(0o600)

recon_broker = DemoBroker(
    positions={
        "MSFT": Position(
            asset="MSFT",
            quantity=5,
            entry_price=410.0,
            entry_time=datetime.now(UTC),
        )
    }
)
recon_safe = SafeBroker(
    recon_broker,
    LiveRiskConfig(execution_mode="paper", state_file=str(recon_state)),
)
run_demo(recon_safe.connect())

report = recon_safe.reconciliation_report
print(f"clean: {report['clean']}")
print(f"missing_positions:    {report['missing_positions']}")
print(f"unexpected_positions: {report['unexpected_positions']}")
print(f"quantity_mismatches:  {report['quantity_mismatches']}")
# 显示文字：missing_pending_orders（缺少的挂单）：`{len(report['missing_pending_orders'])}` 笔
print(f"missing_pending_orders:    {len(report['missing_pending_orders'])} order(s)")
# 显示文字：unexpected_pending_orders（未预期的挂单）：`{len(report['unexpected_pending_orders'])}` 笔
print(f"unexpected_pending_orders: {len(report['unexpected_pending_orders'])} order(s)")
assert report["clean"] is False
assert report["missing_positions"] == {"AAPL": 10.0}
assert report["unexpected_positions"] == {"MSFT": 5.0}
assert len(report["missing_pending_orders"]) == 1

# %% [markdown]
# 报告指出哪些头寸与订单不一致，以及差异的方向。`missing_positions` 表示持久化状态预计仍应存在、但经纪商不再报告的头寸，通常见于手工平仓、盘后成交或隔夜公司行动。`unexpected_positions` 表示经纪商已有而本地持久化状态不知道的头寸，通常是上次落盘之后发生的成交，或在系统外建立的头寸。
#
# 读懂报告只完成一半工作，还必须解决差异。操作员可以在经纪商图形界面中调查原因，弄清后重新运行；对于确认无害的差异，也可清理持久化状态，再连接到干净的基准状态。

# %%
run_demo(recon_safe.disconnect())
_cleanup_state_path(recon_state)

# 一致的基准状态：持久化头寸与经纪商完全相符
clean_state = _temp_state_path("nb13_recon_clean_")
matched_state = RiskState(
    date=datetime.now(UTC).date().isoformat(),
    persisted_positions={"MSFT": 5.0},
    persisted_pending_orders=[],
)
clean_state.write_text(json.dumps(matched_state.to_dict(), indent=2))
clean_state.chmod(0o600)

recon_broker_clean = DemoBroker(
    positions={
        "MSFT": Position(
            asset="MSFT",
            quantity=5,
            entry_price=410.0,
            entry_time=datetime.now(UTC),
        )
    }
)
recon_safe_clean = SafeBroker(
    recon_broker_clean,
    LiveRiskConfig(execution_mode="paper", state_file=str(clean_state)),
)
run_demo(recon_safe_clean.connect())
clean_report = recon_safe_clean.reconciliation_report
print(f"after_reset clean: {clean_report['clean']}")
assert clean_report["clean"] is True
run_demo(recon_safe_clean.disconnect())
_cleanup_state_path(clean_state)

# %% [markdown]
# 生产启动器对待有差异的对账报告，应像对待身份验证探针失败一样：拒绝启动，等待操作员处理。`12_ib_basket_rebalance_demo` 实现了这一策略，IB 篮子循环在对账存在差异时不会提交订单。

# %% [markdown]
# <a id="4-engine-health-states"></a>
#
# ## 4. 引擎健康状态
#
# `LiveEngine.runtime_status()` 返回一个字典，其中 `health` 字段将引擎及行情源状态归为少量操作人员可读的类别，包括 `stopped`、`waiting_for_data`、`ok`、`feed_silent`、`idle_market_closed` 和 `broker_disconnected`。下文用模拟行情源及空操作策略构造小型引擎，仅运行一个很短、有明确上限的观察窗口，然后让行情源停发并记录状态变化。整个过程只观察引擎自己的状态记录，既无真实交易场所，也不连接经纪商。
#
# 演示用行情源没有声明股票品种，因此引擎把它视为连续市场。这样就不依赖当前是否处于股票交易时段，任何时间都能复现相同的健康状态序列。


# %%
@dataclass
class IdleStrategy(Strategy):
    # 中文说明
    # 忽略所有 K 线的策略，使观察对象仅限于健康状态。
    """Strategy that ignores every bar, so only the health state is under observation."""

    bars_seen: int = 0

    def __post_init__(self) -> None:
        try:
            super().__init__()
        except TypeError:
            pass

    def on_data(self, *args: Any, **kwargs: Any) -> None:
        self.bars_seen += 1

    def on_start(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_end(self, *args: Any, **kwargs: Any) -> None:
        return None


# %% [markdown]
# <a id="toy-market-data-feed"></a>
#
# #### 简化的市场行情源
#
# 这是一个最小异步行情源，发出固定数量的 K 线后便停止更新。与 `IdleStrategy` 配合后，无需真实市场即可观察 LiveEngine 的健康状态变化（`waiting_for_data` → `ok` → `feed_silent`）。


# %%
@dataclass
class _ToyFeed:
    # 中文说明
    # 模拟行情源发出一根 K 线，随后保持沉默，直到被停止。
    """Synthetic feed that emits one bar then goes silent until stopped."""

    initial_bars: int = 1
    start_delay_seconds: float = 0.2
    bar_interval_seconds: float = 0.1
    silent_after_initial: bool = True
    stopped: bool = field(default=False)

    async def start(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True

    def __aiter__(self):
        return self._stream()

    async def _stream(self):
        await asyncio.sleep(self.start_delay_seconds)
        for _ in range(self.initial_bars):
            if self.stopped:
                return
            yield (datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})
            await asyncio.sleep(self.bar_interval_seconds)
        # 停止更新：不再产生 K 线，仅保持迭代器打开
        while not self.stopped:
            await asyncio.sleep(0.1)


# %% [markdown]
# 将行情源、策略与模拟经纪商接入 `LiveEngine`，并缩短无行情超时设置，以便简化行情源停发 K 线后，监控机制能迅速切换到 `feed_silent`。

# %%
broker_h = DemoBroker()
feed_h = _ToyFeed(initial_bars=2, start_delay_seconds=0.2, bar_interval_seconds=0.05)
strategy_h = IdleStrategy()
engine = LiveEngine(
    strategy=strategy_h,
    broker=broker_h,
    feed=feed_h,
    feed_silence_seconds=1.0,
    watchdog_poll_seconds=0.25,
)


# %% [markdown]
# `observe_engine` 在有时间上限的窗口中轮询 `runtime_status()`，并在各个预期健康状态实际出现时记录转换。


# %%
async def observe_engine() -> list[tuple[float, str]]:
    # 中文说明
    # 运行引擎，直到预期的各个健康状态转换依次出现。
    """Run the engine until each expected health transition occurs."""
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    deadline = started_at + HEALTH_OBSERVATION_SECONDS
    transitions = [(0.0, engine.runtime_status()["health"])]

    async def wait_for_health(expected: str) -> None:
        while loop.time() < deadline:
            health = engine.runtime_status()["health"]
            if health == expected:
                transitions.append((round(loop.time() - started_at, 2), health))
                return
            await asyncio.sleep(0.01)
        observed = [health for _, health in transitions]
        raise AssertionError(f"expected health {expected!r}; observed {observed}")

    await engine.connect()
    run_task = asyncio.create_task(engine.run())
    for expected in ("waiting_for_data", "ok", "feed_silent"):
        await wait_for_health(expected)
    await engine.stop()
    run_task.cancel()
    try:
        await run_task
    except asyncio.CancelledError:
        pass
    transitions.append((round(loop.time() - started_at, 2), engine.runtime_status()["health"]))
    return transitions


# %%
timeline = run_demo(observe_engine())

# %%
last = None
transitions: list[dict] = []
for t, health in timeline:
    if health != last:
        transitions.append({"t_seconds": round(t, 2), "health": health})
        last = health
health_timeline = pl.DataFrame(transitions)
observed_health = health_timeline["health"].to_list()
assert observed_health == [
    "stopped",
    "waiting_for_data",
    "ok",
    "feed_silent",
    "stopped",
], observed_health
health_timeline

# %% [markdown]
# 打印时会合并相邻且相同的健康状态，因此观测到的序列为 `stopped → waiting_for_data → ok → feed_silent → stopped`。起初短暂延迟，让等待状态可被看到；行情源遵守连续市场约定，排除了股票交易时段的影响。这些状态变化都不依赖真实交易场所。
#
# 监控器或监督进程读取的是 `runtime_status()`。这些类别刻意设计得明确且数量有限，因为操作员需要在压力下据此行动。虽然从策略循环内部看，`feed_silent` 和 `broker_disconnected` 都像“数据停了”，两者却需要不同的响应方式。

# %%
assert not list(STATE_DIR.iterdir()), list(STATE_DIR.iterdir())
STATE_DIR.rmdir()
assert not STATE_DIR.exists(), STATE_DIR
# 显示文字：临时状态文件：已清理
print("Temporary state artifacts: cleaned")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **拒绝过期数据**，可防止策略按运行系统已不再信任的价格交易。每个下单意图都会按资产分别检查该阈值。
# 2. **每日亏损紧急开关**会把锁定状态持久化；重建对象不会解除它，这正是它能够用作应急控制的原因。
# 3. **启动对账**揭示持久化快照与经纪商权威状态之间的全部差异。若报告显示差异，生产启动器就拒绝开启新一轮交易。
# 4. **引擎健康状态**将复杂运行情况归纳成少量面向操作员的类别，监督进程也能直接读取。
#
# **下一步**：`10_safety_risk_demo` 涵盖可以配置的风险控制设置；`12_ib_basket_rebalance_demo` 在 IB 模拟账户的一篮子资产再平衡中演示相同控制；第 25.7 节则把抽象的运行前检查要求与本例中真正执行的运行时行为联系起来。
