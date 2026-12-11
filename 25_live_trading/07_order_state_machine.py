# %% [markdown]
# <a id="order-lifecycle-state-machine"></a>
#
# # 订单生命周期状态机
#
# **Docker 镜像**：`ml4t`
#
# **第 25 章：实盘交易系统**
# **对应小节**：概念讨论见第 25.5 节（订单生命周期管理）。
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用有限状态机实现订单生命周期，并将其可视化。
#
# <a id="implementation-skills"></a>
#
# ## 实现技能
#
# - 对订单状态及其转换建模。
# - 处理部分成交与撤单。
# - 区分内存中的生命周期验证与支持崩溃恢复的持久化控制。
# - 为合规检查保留审计轨迹。
#
# **学习目标**
#
# - 将经纪商事件映射到有限个有效订单状态。
# - 识别哪些状态转换是安全的，哪些会进入终态，哪些在实际操作中存在歧义。
# - 利用状态日志进行对账，理解它在系统实现之外的用途。
#
# **预备知识**
#
# - 复习第 25.5 节关于经纪商接单确认、部分成交以及撤单与改单流程的内容。
# - 理解为何生产环境的审计轨迹需要持久化存储，单靠本例的内存记录还不够。
#
# <a id="order-lifecycle-overview"></a>
#
# ## 订单生命周期概览
#
# 书中图 25.2 展示了完整的状态图。下文构建的状态转换表是该图的权威定义。笔记本稍后绘制的图可帮助读者理解操作员最常遇到的状态转换路径。

# %%
# 中文说明
# 为订单状态、状态转换与审计轨迹建模。
"""Model order states, transitions, and audit trails."""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import polars as pl

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% [markdown]
# <a id="1-order-states-definition"></a>
#
# ## 1. 定义订单状态
#
# 订单状态遵循交易所与经纪商的惯例。每种状态具有特定属性，决定当前允许采取哪些动作。


# %%
# compliance: skip cell_size - 一个 Enum 定义及其三个属性辅助方法
class OrderState(Enum):
    # 中文说明
    # 订单生命周期中所有可能的状态。
    """All possible order states in the lifecycle."""

    # 初始状态
    PENDING_NEW = auto()  # 订单已提交，等待经纪商确认
    NEW = auto()  # 经纪商已确认收到订单

    # 活跃状态
    ACCEPTED = auto()  # 交易所已接受订单
    PARTIALLY_FILLED = auto()  # 已成交部分数量

    # 变更过程中的状态
    PENDING_CANCEL = auto()  # 已提交撤单请求

    # 终止状态（无法继续转换）
    FILLED = auto()  # 已全部成交
    CANCELED = auto()  # 已成功撤单
    REJECTED = auto()  # 经纪商或交易所拒单
    EXPIRED = auto()  # 订单有效期届满
    SUSPENDED = auto()  # 交易暂停

    @property
    def is_terminal(self) -> bool:
        # 中文说明
        # 检查是否处于终止（最终）状态。
        """Check if this is a terminal (final) state."""
        return self in {
            OrderState.FILLED,
            OrderState.CANCELED,
            OrderState.REJECTED,
            OrderState.EXPIRED,
        }

    @property
    def is_active(self) -> bool:
        # 中文说明
        # 检查订单是否活跃，即当前能否成交。
        """Check if order is active (can be filled)."""
        return self in {
            OrderState.NEW,
            OrderState.ACCEPTED,
            OrderState.PARTIALLY_FILLED,
        }

    @property
    def can_cancel(self) -> bool:
        # 中文说明
        # 检查当前是否可撤单。
        """Check if order can be canceled."""
        return self in {
            OrderState.NEW,
            OrderState.ACCEPTED,
            OrderState.PARTIALLY_FILLED,
            OrderState.SUSPENDED,
        }


# %%
state_properties = pl.DataFrame(
    [
        {
            "state": s.name,
            "terminal": s.is_terminal,
            "active": s.is_active,
            "can_cancel": s.can_cancel,
        }
        for s in OrderState
    ]
)
state_properties

# %% [markdown]
# 上面的状态属性表说明了一个运行约束：能看到的订单未必都可以修改或撤销。因此实盘系统需要按具体状态作判断，不能只依赖“未结/已结”这样的布尔标志。


# %% [markdown]
# <a id="2-state-transition-rules"></a>
#
# ## 2. 状态转换规则
#
# 定义有效转换并明确标出不合法的路径。实盘系统应及早拒绝非法转换，避免从相互矛盾的经纪商回调中猜测原意。


# %%
class OrderEvent(Enum):
    # 中文说明
    # 触发状态转换的事件。
    """Events that trigger state transitions."""

    ACKNOWLEDGE = auto()  # 经纪商确认收到订单
    ACCEPT = auto()  # 交易所接受订单
    PARTIAL_FILL = auto()  # 部分成交
    FILL = auto()  # 全部成交
    CANCEL_REQUEST = auto()  # 已请求撤单
    CANCEL_CONFIRM = auto()  # 撤单获确认
    REJECT = auto()  # 订单被拒绝
    EXPIRE = auto()  # 订单有效期届满
    SUSPEND = auto()  # 交易被暂停


# %% [markdown]
# <a id="transition-table"></a>
#
# ### 状态转换表
#
# `VALID_TRANSITIONS` 将每个 `(state, event)` 组合映射到下一状态。终态的转换字典为空，明确表示“没有出边”。`SUSPENDED` 是一种转出方式较特殊的非终态：既可以恢复交易（回到 `ACCEPTED`），也仍然可以撤单。
#
# 改单流程指修改尚未结束订单的价格或数量，**不在本教学笔记本范围内**。生产环境的改单处理位于 `ml4t.live.safety`，它在下述生命周期之上另行实现。如果与核心状态转换混为一谈，就难以看清审计轨迹。


# %%
# compliance: skip cell_size - 用一个字典字面量表示状态机的所有边
VALID_TRANSITIONS: dict[OrderState, dict[OrderEvent, OrderState]] = {
    OrderState.PENDING_NEW: {
        OrderEvent.ACKNOWLEDGE: OrderState.NEW,
        OrderEvent.REJECT: OrderState.REJECTED,
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,  # 成交先于接单确认到达
        OrderEvent.FILL: OrderState.FILLED,  # 成交先于接单确认到达
    },
    OrderState.NEW: {
        OrderEvent.ACCEPT: OrderState.ACCEPTED,
        OrderEvent.REJECT: OrderState.REJECTED,
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,  # 成交先于交易所受理通知到达
        OrderEvent.FILL: OrderState.FILLED,
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
    },
    OrderState.ACCEPTED: {
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,
        OrderEvent.FILL: OrderState.FILLED,
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
        OrderEvent.EXPIRE: OrderState.EXPIRED,
        OrderEvent.SUSPEND: OrderState.SUSPENDED,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,
        OrderEvent.FILL: OrderState.FILLED,
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
    },
    OrderState.PENDING_CANCEL: {
        OrderEvent.CANCEL_CONFIRM: OrderState.CANCELED,
        OrderEvent.FILL: OrderState.FILLED,  # 撤单确认前仍可能成交
        OrderEvent.REJECT: OrderState.ACCEPTED,  # 撤单被拒，回到活跃状态
    },
    # 终态没有出边
    OrderState.FILLED: {},
    OrderState.CANCELED: {},
    OrderState.REJECTED: {},
    OrderState.EXPIRED: {},
    OrderState.SUSPENDED: {
        OrderEvent.ACCEPT: OrderState.ACCEPTED,  # 暂停后恢复交易
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
    },
}


# %% [markdown]
# <a id="the-pending_cancel-race"></a>
#
# ### PENDING_CANCEL（等待撤单确认）中的竞态
#
# 观察 `PENDING_CANCEL` 的三条出边：撤单可能成功获确认（通过 `CANCEL_CONFIRM` 转入 `CANCELED`），原订单也可能在撤单请求抵达撮合引擎前已经成交（通过 `FILL` 转入 `FILLED`），还可能被拒绝撤单而返回 `ACCEPTED`。这是正在传送的撤单请求与原订单成交之间的典型竞态。如果系统在 `CANCEL_REQUEST` 时就将订单标为已撤销，一旦成交先发生，本地记录就会悄悄偏离经纪商账簿。显式的 `PENDING_CANCEL` 状态使这种竞态成为普通转换，无须事后作为账目异常处理。


# %% [markdown]
# <a id="valid-events-helper"></a>
#
# ### 查询有效事件的辅助函数
#
# 该函数列出当前状态允许的事件，使操作员能判断收到的经纪商更新属于预期事件、延迟到达的事件，还是结构上不可能发生的事件。


# %%
def get_valid_events(state: OrderState) -> list[OrderEvent]:
    # 中文说明
    # 获取给定状态所允许的有效事件。
    """Get valid events for a given state."""
    return list(VALID_TRANSITIONS.get(state, {}).keys())


valid_events = pl.DataFrame(
    [
        {
            "state": s.name,
            "valid_events": ", ".join(e.name for e in get_valid_events(s)) or "(terminal)",
        }
        for s in OrderState
    ]
)
valid_events

# %% [markdown]
# 有效事件清单是本笔记本第一项对账辅助工具。它明确说明哪些状态转换合法，因此面对意外回调时，可以区分合理的到达次序异常（例如接单确认滞后）与真正的程序缺陷。


# %% [markdown]
# <a id="3-order-state-machine-implementation"></a>
#
# ## 3. 实现订单状态机
#
# 状态机强制执行有效转换，并保留审计历史。
#
# 这一实现将抽象流程图转化为能够校验真实经纪商回调的代码。内存日志仅支持单个进程；为了崩溃后恢复而进行的持久化存储与幂等重放，属于生产环境的额外控制，不在本笔记本的实现范围内。


# %%
@dataclass
class StateTransition:
    # 中文说明
    # 一次状态转换的记录。
    """Record of a state transition."""

    timestamp: datetime
    from_state: OrderState
    to_state: OrderState
    event: OrderEvent
    metadata: dict = field(default_factory=dict)


# %% [markdown]
# <a id="stateful-order"></a>
#
# ### 带状态的订单
#
# 订单对象强制执行合法转换并保留历史。
#
# 它显式表示状态、成交与回调。在实盘订单管理中，如果把这些职责藏在彼此松散关联的标志后面，就容易发生故障。


# %%
# compliance: skip cell_size - 一个 dataclass 统一维护状态转换与成交必须满足的约束
@dataclass
class Order:
    # 中文说明
    # 具有状态机行为的订单。
    """Order with state machine behavior."""

    id: str
    symbol: str
    side: str
    qty: float
    order_type: str

    # 跟踪状态
    state: OrderState = OrderState.PENDING_NEW
    history: list[StateTransition] = field(default_factory=list)

    # 跟踪成交
    filled_qty: float = 0
    avg_fill_price: float | None = None

    # 回调函数
    on_transition: "Callable[[Order, StateTransition], None] | None" = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.qty) or self.qty <= 0:
            raise ValueError("Order quantity must be finite and positive")

    def apply_event(
        self,
        event: OrderEvent,
        metadata: dict | None = None,
    ) -> OrderState:
        # 中文说明
        # 应用事件，触发状态转换。
        #
        # 参数
        # ----------
        # event : OrderEvent
        #     要应用的事件。
        # metadata : dict, optional
        #     附加数据，例如成交价格及数量。
        #
        # 返回
        # -------
        # OrderState
        #     转换后的新状态。
        #
        # 抛出
        # ------
        # ValueError
        #     转换非法时抛出。
        """
        Apply an event to trigger state transition.

        Parameters
        ----------
        event : OrderEvent
            The event to apply
        metadata : dict, optional
            Additional data (e.g., fill price, quantity)

        Returns
        -------
        OrderState
            The new state after transition

        Raises
        ------
        ValueError
            If transition is invalid
        """
        valid_events = VALID_TRANSITIONS.get(self.state, {})

        if event not in valid_events:
            raise ValueError(
                f"Invalid transition: {self.state.name} + {event.name}. "
                f"Valid events: {[e.name for e in valid_events.keys()]}"
            )

        metadata_snapshot = dict(metadata or {})
        fill = self._validate_fill(event, metadata_snapshot)
        old_state = self.state
        new_state = valid_events[event]

        # 创建状态转换记录
        transition = StateTransition(
            timestamp=datetime.now(),
            from_state=old_state,
            to_state=new_state,
            event=event,
            metadata=metadata_snapshot,
        )

        # 只有所有约束都通过后，才同时更新状态、历史与成交账目。因此无效的成交元数据会被拒绝，订单不受影响。
        self.state = new_state
        self.history.append(transition)
        if fill is not None:
            fill_qty, fill_price = fill
            prior_value = (self.avg_fill_price or 0.0) * self.filled_qty
            self.filled_qty += fill_qty
            self.avg_fill_price = (prior_value + fill_price * fill_qty) / self.filled_qty

        # 调用状态转换回调
        if self.on_transition:
            self.on_transition(self, transition)

        return new_state

    def _validate_fill(self, event: OrderEvent, metadata: dict) -> tuple[float, float] | None:
        # 中文说明
        # 在不改动订单的前提下校验成交元数据。
        """Validate fill metadata without mutating the order."""
        if event not in {OrderEvent.FILL, OrderEvent.PARTIAL_FILL}:
            return None
        if "qty" not in metadata or "price" not in metadata:
            raise ValueError(f"{event.name} requires qty and price metadata")
        fill_qty = float(metadata["qty"])
        fill_price = float(metadata["price"])
        if not math.isfinite(fill_qty) or not math.isfinite(fill_price):
            raise ValueError("Fill quantity and price must be finite")
        if fill_qty <= 0 or fill_price <= 0:
            raise ValueError("Fill quantity and price must be positive")

        remaining = self.remaining_qty
        tolerance = 1e-9
        if event is OrderEvent.PARTIAL_FILL and not fill_qty < remaining - tolerance:
            raise ValueError(
                f"PARTIAL_FILL quantity {fill_qty:g} must be below remaining {remaining:g}"
            )
        if event is OrderEvent.FILL and not math.isclose(
            fill_qty, remaining, rel_tol=0.0, abs_tol=tolerance
        ):
            raise ValueError(f"FILL quantity {fill_qty:g} must equal remaining {remaining:g}")
        return fill_qty, fill_price

    @property
    def remaining_qty(self) -> float:
        # 中文说明
        # 尚待成交的数量。
        """Quantity remaining to fill."""
        return max(0.0, self.qty - self.filled_qty)

    @property
    def fill_pct(self) -> float:
        # 中文说明
        # 已成交百分比。
        """Percentage filled."""
        return self.filled_qty / self.qty if self.qty > 0 else 0


# %% [markdown]
# <a id="transition-logger"></a>
#
# ### 状态转换日志
#
# 当经纪商回报与策略内部状态不一致时，实务人员依靠转换日志追溯事件。没有这份记录，对账只能靠猜测。
#
# 演示中，回调会打印每次转换。


# %%
def log_transition(order: Order, transition: StateTransition):
    # 中文说明
    # 用于记录状态转换的回调。
    """Callback to log transitions."""
    print(
        f"  [{transition.timestamp.strftime('%H:%M:%S')}] "
        f"{transition.from_state.name} -> {transition.to_state.name} "
        f"(event: {transition.event.name})"
    )


# %% [markdown]
# <a id="lifecycle-walkthrough"></a>
#
# ### 逐步观察生命周期
#
# 一笔买单依次经历经纪商确认、交易所受理、部分成交和最终全部成交。通过已注册回调逐次打印状态变化，审计轨迹就会按顺序积累。


# %%
order = Order(
    id="ORD-001",
    symbol="AAPL",
    side="buy",
    qty=100,
    order_type="limit",
    on_transition=log_transition,
)

print(f"Order {order.id}: {order.side} {order.qty} {order.symbol}")
print("\nLifecycle:")

order.apply_event(OrderEvent.ACKNOWLEDGE)
order.apply_event(OrderEvent.ACCEPT)
order.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 50, "price": 175.50})
order.apply_event(OrderEvent.FILL, {"qty": 50, "price": 175.75})

# 显示文字：最终状态：`{order.state.name}`
print(f"\nFinal State: {order.state.name}")
print(f"Filled: {order.filled_qty}/{order.qty} @ ${order.avg_fill_price:.2f}")

# %% [markdown]
# 示例展示了从接单确认到部分成交再到最终完成的一条具体路径，每次状态转换一发生就记录下来。
#
# 生产系统日后如果要解释某笔订单为何最终以某个数量和平均价格成交，至少需要保留这样的事件轨迹。
# %%
# 演示非法转换的处理
# 显示文字：尝试非法状态转换：
print("Attempting invalid transition:")

# 尝试撤销已经全部成交的订单
try:
    order.apply_event(OrderEvent.CANCEL_REQUEST)
except ValueError as e:
    # 显示文字：错误：`{e}`
    print(f"  Error: {e}")

# 成交先于接单确认到达属于有效的顺序异常，并非错误
order2 = Order(id="ORD-002", symbol="MSFT", side="sell", qty=50, order_type="market")
# 显示文字：订单 `{order2.id}` 的状态：`{order2.state.name}`
print(f"\nOrder {order2.id} state: {order2.state.name}")
order2.apply_event(OrderEvent.FILL, {"qty": 50, "price": 415.20})
# 显示文字：成交先于确认到达 → `{order2.state.name}`，已成交 `{order2.filled_qty:g}`
print(f"  Fill before acknowledgment -> {order2.state.name}, filled {order2.filled_qty:g}")

# 成交元数据无效时，处理必须具有原子性：拒绝后，状态、历史及成交账目均不改变。
atomic_probe = Order(id="ORD-ATOMIC", symbol="SPY", side="buy", qty=10, order_type="limit")
atomic_probe.apply_event(OrderEvent.ACKNOWLEDGE)
atomic_probe.apply_event(OrderEvent.ACCEPT)
before_invalid_fill = (
    atomic_probe.state,
    len(atomic_probe.history),
    atomic_probe.filled_qty,
    atomic_probe.avg_fill_price,
)
try:
    atomic_probe.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 12, "price": 500})
except ValueError as e:
    # 显示文字：成交原子性检查：`{e}`
    print(f"  Atomic fill guard: {e}")
after_invalid_fill = (
    atomic_probe.state,
    len(atomic_probe.history),
    atomic_probe.filled_qty,
    atomic_probe.avg_fill_price,
)
assert after_invalid_fill == before_invalid_fill


# %% [markdown]
# 上面的流程展示了正常推进、成交先于接单确认到达，以及对非法转换的明确拒绝。ORD-002 在成交后才收到的确认没有带来新信息：当订单已经走过某条确认对应的状态，经纪商适配器会丢弃这类迟到确认，不再传给状态机；否则终态 `FILLED` 本来就会拒绝该转换。
#
# 状态机的价值在于，运行错误不能再被忽略：不合法的经纪商事件会产生具体异常，而不会默默破坏状态。

# %% [markdown]
# <a id="drawing-the-state-machine"></a>
#
# ## 绘制状态机
#
# 转换表是权威定义，但很难全记在脑中。下图把这些关系重新排列，便于阅读：成功订单的主路径沿单列向下，正常流程一线贯通；各种例外则在对应高度向右分支，避免箭头重叠，也能从每个起始状态直接追踪到相应的异常结果。
#
# 在实际订单处理中，误解状态路径比语法出错更常造成故障，这正是把路径画出来的原因。

# %%
STATE_POSITIONS = {
    OrderState.PENDING_NEW: (2, 9),
    OrderState.NEW: (2, 7),
    OrderState.ACCEPTED: (2, 5),
    OrderState.PARTIALLY_FILLED: (2, 3),
    OrderState.FILLED: (2, 1),
    OrderState.REJECTED: (6, 7),
    OrderState.SUSPENDED: (6.5, 6),
    OrderState.PENDING_CANCEL: (6, 4),
    OrderState.CANCELED: (10, 4),
    OrderState.EXPIRED: (6, 2.5),
}

CATEGORY_COLORS = {
    "initial": COLORS["silver_muted"],
    "active": COLORS["blue_light"],
    "pending": COLORS["amber"],
    "terminal_good": COLORS["positive"],
    "terminal_bad": COLORS["negative"],
}
STATE_COLORS = {
    OrderState.PENDING_NEW: CATEGORY_COLORS["initial"],
    OrderState.NEW: CATEGORY_COLORS["active"],
    OrderState.ACCEPTED: CATEGORY_COLORS["active"],
    OrderState.PARTIALLY_FILLED: CATEGORY_COLORS["active"],
    OrderState.FILLED: CATEGORY_COLORS["terminal_good"],
    OrderState.PENDING_CANCEL: CATEGORY_COLORS["pending"],
    OrderState.CANCELED: CATEGORY_COLORS["terminal_bad"],
    OrderState.REJECTED: CATEGORY_COLORS["terminal_bad"],
    OrderState.EXPIRED: CATEGORY_COLORS["terminal_bad"],
    OrderState.SUSPENDED: CATEGORY_COLORS["pending"],
}

# 选取操作员常见的路径。ACCEPTED 到 FILLED 的直接转换画成弧线，以免覆盖主干中的 PARTIALLY_FILLED 节点。
DIAGRAM_TRANSITIONS = [
    (OrderState.PENDING_NEW, OrderState.NEW, "ACK"),
    (OrderState.NEW, OrderState.ACCEPTED, "ACCEPT"),
    (OrderState.ACCEPTED, OrderState.PARTIALLY_FILLED, "PARTIAL"),
    (OrderState.PARTIALLY_FILLED, OrderState.FILLED, "FILL"),
    (OrderState.ACCEPTED, OrderState.FILLED, "FILL"),
    (OrderState.NEW, OrderState.REJECTED, "REJECT"),
    (OrderState.ACCEPTED, OrderState.PENDING_CANCEL, "CANCEL"),
    (OrderState.PENDING_CANCEL, OrderState.CANCELED, "CONFIRM"),
    (OrderState.ACCEPTED, OrderState.EXPIRED, "EXPIRE"),
    (OrderState.ACCEPTED, OrderState.SUSPENDED, "SUSPEND"),
]
DIAGRAM_LABEL_POSITIONS = {
    (OrderState.PENDING_NEW, OrderState.NEW): (3.2, 8.0),
    (OrderState.NEW, OrderState.ACCEPTED): (0.7, 6.0),
    (OrderState.ACCEPTED, OrderState.PARTIALLY_FILLED): (0.6, 4.0),
    (OrderState.PARTIALLY_FILLED, OrderState.FILLED): (3.2, 2.0),
    (OrderState.ACCEPTED, OrderState.FILLED): (0.15, 3.0),
    (OrderState.NEW, OrderState.REJECTED): (4.0, 7.55),
    (OrderState.ACCEPTED, OrderState.PENDING_CANCEL): (4.2, 4.55),
    (OrderState.PENDING_CANCEL, OrderState.CANCELED): (8.0, 4.55),
    (OrderState.ACCEPTED, OrderState.EXPIRED): (4.0, 3.35),
    (OrderState.ACCEPTED, OrderState.SUSPENDED): (3.15, 6.25),
}


# %%
# compliance: skip cell_size - 状态框、箭头与图例的循环共享一个画布
def visualize_state_machine():
    # 中文说明
    # 根据权威状态转换表绘制选定的常见操作路径。
    """Render selected operator paths from the authoritative transition table."""
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
    ax.set_xlim(-0.5, 13)
    ax.set_ylim(-0.2, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    # 显示文字：正常流程沿主干向下，例外情形向右分支
    # 显示文字：图中展示选定的操作路径，完整规则以状态转换表为准
    add_message_title(
        ax,
        "Success descends the spine while exceptions branch right",
        subtitle="Selected operator paths; the transition table is authoritative",
    )

    box_hw, box_hh = 0.95, 0.42
    for state, (x, y) in STATE_POSITIONS.items():
        rect = mpatches.FancyBboxPatch(
            (x - box_hw, y - box_hh),
            2 * box_hw,
            2 * box_hh,
            boxstyle="round,pad=0.03,rounding_size=0.18",
            facecolor=STATE_COLORS[state],
            edgecolor=COLORS["blue"],
            linewidth=2 if state.is_terminal else 1,
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y,
            state.name.replace("_", "\n"),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=(
                COLORS["silver"]
                if state
                in {
                    OrderState.NEW,
                    OrderState.ACCEPTED,
                    OrderState.PARTIALLY_FILLED,
                    OrderState.FILLED,
                    OrderState.CANCELED,
                    OrderState.REJECTED,
                    OrderState.EXPIRED,
                }
                else COLORS["neutral"]
            ),
        )

    for from_state, to_state, label in DIAGRAM_TRANSITIONS:
        x1, y1 = STATE_POSITIONS[from_state]
        x2, y2 = STATE_POSITIONS[to_state]
        dx, dy = x2 - x1, y2 - y1
        dist = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / dist, dy / dist

        pull = box_hw + 0.08 if abs(ux) > abs(uy) else box_hh + 0.08
        sx, sy = x1 + ux * pull, y1 + uy * pull
        ex, ey = x2 - ux * pull, y2 - uy * pull

        arced = (from_state, to_state) == (OrderState.ACCEPTED, OrderState.FILLED)
        connstyle = "arc3,rad=-0.55" if arced else "arc3,rad=0"

        ax.annotate(
            "",
            xy=(ex, ey),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="->",
                color=COLORS["neutral"],
                lw=1.4,
                connectionstyle=connstyle,
            ),
        )

        label_x, label_y = DIAGRAM_LABEL_POSITIONS[(from_state, to_state)]

        ax.text(
            label_x,
            label_y,
            label,
            fontsize=8,
            color=COLORS["neutral"],
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.9},
        )

    legend_items = [
        (CATEGORY_COLORS["initial"], "Initial state"),
        (CATEGORY_COLORS["active"], "Active (can fill)"),
        (CATEGORY_COLORS["pending"], "Pending action"),
        (CATEGORY_COLORS["terminal_good"], "Success (terminal)"),
        (CATEGORY_COLORS["terminal_bad"], "Failure (terminal)"),
    ]
    legend_x, legend_y_top = 11.6, 9.0
    for i, (color, label) in enumerate(legend_items):
        ax.add_patch(
            mpatches.Rectangle(
                (legend_x, legend_y_top - i * 0.55),
                0.32,
                0.32,
                facecolor=color,
                edgecolor=COLORS["blue"],
            )
        )
        ax.text(
            legend_x + 0.45,
            legend_y_top + 0.16 - i * 0.55,
            label,
            fontsize=9,
            va="center",
        )

    return fig


fig = visualize_state_machine()
# 显示文字：订单生命周期状态图。左侧从上往下依次为等待确认、已接受、工作中、部分成交、全部成交。拒绝、撤单和到期分支从主干向右伸出；终态没有向外的箭头。
show_with_alt(
    fig,
    "State diagram of the order lifecycle. The path a filled order takes runs down the left as "
    "pending, accepted, working, partially filled, filled. Rejection, cancellation and expiry "
    "branch off to the right, and the terminal states have no outgoing arrows.",
)

# %% [markdown]
# 图中标明哪些路径正常完成，哪些最终被拒绝、撤销或因过期终止。
#
# 运营团队需要这样的简化状态图，因为同一笔订单在结果确定前可能先后经历多个活跃状态与等待状态。
# %% [markdown]
# <a id="5-order-history-analysis"></a>
#
# ## 5. 分析订单历史
#
# 订单历史分析将视角从一笔订单扩展到一组不同的生命周期结果，这更接近对账与合规团队检查实际执行日志的方式。

# %%
# 创建生命周期各不相同的多笔订单
orders = []

# 订单 1：正常成交
o1 = Order(id="ORD-001", symbol="AAPL", side="buy", qty=100, order_type="market")
o1.apply_event(OrderEvent.ACKNOWLEDGE)
o1.apply_event(OrderEvent.ACCEPT)
o1.apply_event(OrderEvent.FILL, {"qty": 100, "price": 175.50})
orders.append(o1)

# 订单 2：部分成交后撤单
o2 = Order(id="ORD-002", symbol="MSFT", side="buy", qty=200, order_type="limit")
o2.apply_event(OrderEvent.ACKNOWLEDGE)
o2.apply_event(OrderEvent.ACCEPT)
o2.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 75, "price": 380.00})
o2.apply_event(OrderEvent.CANCEL_REQUEST)
o2.apply_event(OrderEvent.CANCEL_CONFIRM)
orders.append(o2)

# 订单 3：被拒绝
o3 = Order(id="ORD-003", symbol="GOOGL", side="sell", qty=50, order_type="limit")
o3.apply_event(OrderEvent.ACKNOWLEDGE)
o3.apply_event(OrderEvent.REJECT)
orders.append(o3)

# 订单 4：多次部分成交
o4 = Order(id="ORD-004", symbol="AMZN", side="buy", qty=150, order_type="limit")
o4.apply_event(OrderEvent.ACKNOWLEDGE)
o4.apply_event(OrderEvent.ACCEPT)
o4.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 30, "price": 178.00})
o4.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 50, "price": 178.25})
o4.apply_event(OrderEvent.FILL, {"qty": 70, "price": 178.10})
orders.append(o4)

# %%
order_summary = pl.DataFrame(
    [
        {
            "id": o.id,
            "symbol": o.symbol,
            "side": o.side,
            "qty": int(o.qty),
            "filled": int(o.filled_qty),
            "state": o.state.name,
            "transitions": len(o.history),
        }
        for o in orders
    ]
)
order_summary

# %% [markdown]
# 汇总表说明，两笔订单即便以相同逻辑提交，也可能沿不同的转换路径最终成交、撤销或被拒绝。因此，对账需要查看整个生命周期，不能只看终态。
#
# 生产日志应同时保存最终状态及转换次数，以便团队在异常漫长或复杂的路径升级为运行事故前就识别出来。
# %%
# 绘制订单时间线
fig, ax = plt.subplots(figsize=FIGSIZE["single"])

colors_by_state = {
    OrderState.PENDING_NEW: COLORS["silver_muted"],
    OrderState.NEW: COLORS["blue_light"],
    OrderState.ACCEPTED: COLORS["blue_light"],
    OrderState.PARTIALLY_FILLED: COLORS["amber"],
    OrderState.FILLED: COLORS["positive"],
    OrderState.PENDING_CANCEL: COLORS["amber_light"],
    OrderState.CANCELED: COLORS["negative"],
    OrderState.REJECTED: COLORS["negative"],
}

for i, order in enumerate(orders):
    y = len(orders) - i - 1

    # 绘制状态框
    for j, transition in enumerate(order.history):
        color = colors_by_state.get(transition.to_state, COLORS["neutral"])
        rect = mpatches.Rectangle(
            (j, y - 0.3),
            0.9,
            0.6,
            facecolor=color,
            edgecolor=COLORS["blue"],
        )
        ax.add_patch(rect)

        # 状态名称
        name = transition.to_state.name.replace("_", "\n")
        text_color = (
            COLORS["silver"]
            if transition.to_state
            in {OrderState.NEW, OrderState.ACCEPTED, OrderState.FILLED, OrderState.REJECTED}
            else COLORS["neutral"]
        )
        ax.text(
            j + 0.45,
            y,
            name,
            ha="center",
            va="center",
            fontsize=7,
            color=text_color,
        )

    # 订单标签
    ax.text(-0.5, y, f"{order.id}\n{order.symbol}", ha="right", va="center", fontsize=9)

n_steps = max(len(o.history) for o in orders)
ax.set_xlim(-1, n_steps + 0.5)
ax.set_ylim(-1, len(orders))
# 显示文字：状态转换序列
ax.set_xlabel("State Transition Sequence", fontsize=12)
# 显示文字：相同的提交方式也可能走向不同的生命周期路径
# 显示文字：四条确定性的订单事件序列
add_message_title(
    ax,
    "Identical submissions can end along different lifecycle paths",
    subtitle="Four deterministic order-event sequences",
)
ax.set_yticks([])
ax.set_xticks(range(n_steps))
ax.set_xticklabels([f"T{i}" for i in range(n_steps)])

# 显示文字：图中按行展示 `{len(orders)}` 笔订单的生命周期，横跨 `{n_steps}` 个事件步骤。相同的初始提交随后分化：有些最终成交，有些被拒或被撤销，横轴上可看到各笔订单从哪一步起走向不同。
show_with_alt(
    fig,
    f"Timeline of {len(orders)} order lifecycles across {n_steps} event steps, one row each. "
    "Identical submissions diverge: some run to filled, others end in rejection or "
    "cancellation, and the step at which each diverges is visible on the horizontal axis.",
)

# %% [markdown]
# 以完全相同方式提交的两笔订单，最后也可能处于不同状态。时间线揭示它们分别在哪一步转向，这正是除终态外还要保存整条路径的原因。某笔订单的最终状态显示 `CANCELED`，并不能说明它此前是否在市场上有效挂了一小时；但这个答案决定应将对账差异归因于经纪商还是策略。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 订单管理是一个受约束的状态转换问题。用十种明确状态和一张转换表，替代会掩盖生产缺陷的含糊“未结/已结”标志。
# - `PENDING_CANCEL` 是典型例子：它将撤单与成交之间的竞态变成合法的正常转换，而非事后对账事故。
# - 生产系统须持久化保存状态和历史，并对重放的经纪商事件去重。本例的内存教学实现仅负责转换校验。
# - 改单流程见 `ml4t.live.safety`，它是叠加在上述生命周期之上的另一层，并未扩大本例定义的核心状态范围。
#
# **下一步**：参阅 `04_alpaca_paper_trading_demo.ipynb` 和 `03_ib_paper_trading_demo.ipynb`，了解生命周期规则怎样接入真实经纪商的订单提交流程，再阅读 `08_pipeline_verification.ipynb`，查看这些控制在第 25 章完整部署系统中的位置。
