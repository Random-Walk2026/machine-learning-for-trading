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
# <a id="circuit-breakers-for-trading-systems"></a>
#
# # 交易系统中的熔断机制
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **教材对应内容**：第 26 章第 26.5 节
# **先修内容**：第 25 章的部署验证，以及第 26 章有关监控的各节。
#
# **学习目标**：
# - 构建一个状态机，决定自动化系统何时停止交易、何时可以试探性恢复交易、何时恢复正常运行，并让所有能暂停交易的规则共用这个状态机。
# - 编写四条停机规则，分别识别策略的不同失效方式，并将它们合并起来，统一回答交易引擎的问题：“现在可以交易吗？”
# - 建立审计日志，记录每一次状态转换，使运维人员事后能够查明哪条规则暂停了交易，以及触发原因。
# - 区分由市场状况触发的停机和由基础设施问题触发的停机，因为两者需要不同的应对措施。
#
# **熔断器**是一种规则，测量值越过限值时便关闭系统，只有通过规定的检验才会重新开启。这个概念借自电气工程，在这里沿用相同的含义。关键不在限值本身，而在于越限会自动停机，停机后却不会无条件自动复机。
#
# 下文构建四种熔断器，分别监控账户净值曲线的回撤、单日亏损、连续亏损和系统延迟。教材第 26.5 节还列出了针对周度回撤、仓位规模、行业、波动率、价差和日内价格变动的规则。每条规则都使用同一个状态机，只是触发条件不同，因此先将共用的状态机单独实现。

# %%
# 中文说明
# 交易系统熔断器：四种独立规则共用同一个停机状态机。
"""Circuit Breakers for Trading Systems: a shared halt state machine with four independent rules."""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, auto
from typing import cast

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# 按名称精确屏蔽警告。直接忽略全部警告，还会掩盖读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")


# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# **模拟设置。** `SIMULATION_START` 和 `N_STEPS` 指定熔断器所用的市场历史，即从该日期开始的前 `N_STEPS` 个 SPY 交易日。`INITIAL_VALUE` 是模拟账户的初始资金，只决定数值规模。
#
# **四项限值。** `MAX_DRAWDOWN` 规定账户净值相对持续更新的历史峰值最多可跌多少；`MAX_DAILY_LOSS` 规定单个交易日最多损失多少，以该日开盘账户价值为基准；`MAX_CONSECUTIVE_LOSSES` 规定允许连续亏损多少个交易日；`MAX_LATENCY_MS` 规定系统自身一次往返操作最多可有多慢。这些限值取实务交易台能够理解的水平，并非从本例校准得出。一个交易台能承受多少风险取决于其资金和投资人，本笔记本无法替它计算答案。
#
# **重新开启。** 各熔断器都有各自的恢复等待时间，长短取决于触发条件的消退速度。队列清空后，延迟可能数分钟内恢复，而回撤通常不会这么快消失，所以后者的等待时间以小时计。等待结束后不会直接闭合，而是进入半开状态，让下一次观测决定。
#
# **熔断器读取什么。** `LATENCY_WINDOW` 指定延迟熔断器先对多少次近期观测取平均再与阈值比较，因此单次较慢的往返不会让交易停下来；`LATENCY_HISTORY` 限制保留的观测数量。
#
# **合成延迟流。** 仓库中没有实测的系统延迟序列，因此用指数分布抽样驱动延迟熔断器。系统健康时均值为 `LATENCY_NORMAL_MS`；运行经过 `LATENCY_STRESS_FRACTION` 之后均值变为 `LATENCY_STRESSED_MS`，随后滚动均值超过限值。市场价格路径则取自真实数据。

# %% tags=["parameters"]
SIMULATION_START = "2020-01-02"
N_STEPS = 100
INITIAL_VALUE = 100_000
MAX_DRAWDOWN = 0.10
MAX_DAILY_LOSS = 0.02
MAX_CONSECUTIVE_LOSSES = 5
MAX_LATENCY_MS = 100.0
DRAWDOWN_RECOVERY_HOURS = 4
DAILY_LOSS_RECOVERY_HOURS = 1
CONSECUTIVE_LOSS_RECOVERY_MINUTES = 30
LATENCY_RECOVERY_MINUTES = 5
LATENCY_WINDOW = 10
LATENCY_HISTORY = 100
LATENCY_NORMAL_MS = 20.0
LATENCY_STRESSED_MS = 150.0
LATENCY_STRESS_FRACTION = 0.8
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="1-the-state-machine-every-breaker-shares"></a>
#
# ## 1. 所有熔断器共用的状态机
#
# 熔断器有三种状态。**闭合（closed）**沿用电气意义，电路接通，允许交易。**断开（open）**表示电路断开，一切交易暂停。**半开（half-open）**介于两者之间：等待时间已经足够，可以再次观察；下一次观测要么使其闭合，要么触发另一个完整的断开等待期。
#
# 半开状态值得专门实现，也需要界定准确。等待时间届满的那个时刻，熔断器从断开变为半开，并在重新检查触发条件之前先允许本次交易。下一次观测再决定：问题消失便闭合，若仍存在则再次断开并等待一个完整周期。
#
# 因此半开只是试运行，这正是原本电气术语所表达的含义。若一到时间就完全闭合，系统会在问题仍存在时恢复正常操作，直到再次触发；若必须人工闭合，又得有人始终值守。这里先恢复尝试，而紧接着的一次观测就能撤销许可。


# %%
class BreakerState(Enum):
    # 中文说明
    # 熔断器状态。
    """Circuit breaker state."""

    CLOSED = auto()  # 正常运行
    OPEN = auto()  # 暂停，不允许交易
    HALF_OPEN = auto()  # 试运行，仅允许有限交易


# %% [markdown]
# 熔断事件构成审计轨迹。每一次状态变化都记录原因与触发阈值。


# %%
@dataclass
class BreakerEvent:
    # 中文说明
    # 触发熔断器的事件。
    """Event that triggered breaker."""

    timestamp: datetime
    breaker_name: str
    old_state: BreakerState
    new_state: BreakerState
    reason: str
    value: float | None = None
    threshold: float | None = None


# %% [markdown]
# 基础熔断器实现共享状态机，各种具体熔断器只需定义自己的触发条件。


# %%
def transition_breaker(
    breaker,
    new_state: BreakerState,
    reason: str,
    value: float | None = None,
    threshold: float | None = None,
    event_time: datetime | None = None,
) -> None:
    event_time = event_time or datetime.now()
    event = BreakerEvent(
        timestamp=event_time,
        breaker_name=breaker.name,
        old_state=breaker.state,
        new_state=new_state,
        reason=reason,
        value=value,
        threshold=threshold,
    )
    breaker.history.append(event)
    breaker.state = new_state
    if new_state == BreakerState.OPEN and event.old_state != BreakerState.OPEN:
        breaker.trip_count += 1
        breaker.trip_time = event_time
    # 每次状态转换（CLOSED↔OPEN、OPEN→HALF_OPEN、HALF_OPEN↔CLOSED/OPEN）都调用审计回调。on_trip 仅在转入 OPEN 时触发，使管理器的告警专门对应熔断事件。
    if breaker.on_transition:
        breaker.on_transition(event)
    if breaker.on_trip and new_state == BreakerState.OPEN:
        breaker.on_trip(event)


# %% [markdown]
# 将状态转换逻辑放在类外，使各具体熔断器能够继承简洁易读的状态机。


# %%
def advance_breaker_state(
    breaker, event_time: datetime | None = None, **kwargs: object
) -> BreakerState:
    event_time = event_time or datetime.now()
    if breaker.state == BreakerState.OPEN:
        if breaker.trip_time and event_time - breaker.trip_time >= breaker.recovery_timeout:
            transition_breaker(
                breaker, BreakerState.HALF_OPEN, "Recovery timeout elapsed", event_time=event_time
            )
        return breaker.state

    should_trip, reason, value, threshold = breaker.check_condition(**kwargs)
    if should_trip:
        if breaker.state == BreakerState.HALF_OPEN:
            transition_breaker(
                breaker,
                BreakerState.OPEN,
                f"Recovery failed: {reason}",
                value,
                threshold,
                event_time,
            )
        else:
            transition_breaker(breaker, BreakerState.OPEN, reason, value, threshold, event_time)
    elif breaker.state == BreakerState.HALF_OPEN:
        transition_breaker(
            breaker, BreakerState.CLOSED, "Recovery successful", event_time=event_time
        )
    return breaker.state


# %% [markdown]
# 抽象基类将具体机制委托给辅助函数，仅保留各类熔断器共享的公开接口。


# %%
class CircuitBreaker(ABC):
    def __init__(
        self,
        name: str,
        recovery_timeout: timedelta = timedelta(hours=1),
        on_trip: Callable[[BreakerEvent], None] | None = None,
        on_transition: Callable[[BreakerEvent], None] | None = None,
    ):
        self.name = name
        self.recovery_timeout = recovery_timeout
        self.on_trip = on_trip
        self.on_transition = on_transition

        self.state = BreakerState.CLOSED
        self.trip_time: datetime | None = None
        self.trip_count = 0
        self.history: list[BreakerEvent] = []

    @abstractmethod
    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        pass

    def update(self, event_time: datetime | None = None, **kwargs: object) -> BreakerState:
        return advance_breaker_state(self, event_time=event_time, **kwargs)

    def _transition(self, new_state, reason, value=None, threshold=None, event_time=None):
        transition_breaker(self, new_state, reason, value, threshold, event_time)

    def reset(self, event_time: datetime | None = None):
        # 中文说明
        # 手工将熔断器重置为 CLOSED。
        """Manually reset breaker to CLOSED."""
        self._transition(BreakerState.CLOSED, "Manual reset", event_time=event_time)
        self.trip_time = None

    def is_open(self) -> bool:
        # 中文说明
        # 检查交易是否暂停。
        """Check if trading is halted."""
        return self.state == BreakerState.OPEN

    def allows_trading(self) -> bool:
        # 中文说明
        # 检查是否允许交易。
        """Check if trading is allowed."""
        return self.state in [BreakerState.CLOSED, BreakerState.HALF_OPEN]


# %% [markdown]
# 以上内容全部共享。下文具体熔断器只需提供 `check_condition`，用以回答“是否越过我的限值”，并返回实测值与阈值，使审计日志能够记录原因。新增规则只须定义一个条件，无须再造一套框架。

# %% [markdown]
# <a id="2-specific-circuit-breaker-implementations"></a>
#
# ## 2. 各类熔断器的具体实现
#
# 当当前净值相对不断更新的历史峰值跌幅超过阈值时，回撤熔断器触发：
#
# $$DD_t = 1 - \frac{V_t}{\max_{u \le t} V_u}$$
#
# 其中 $V_t$ 是第 $t$ 步的投资组合价值。


# %%
class DrawdownBreaker(CircuitBreaker):
    # 中文说明
    # 当相对历史峰值的回撤超过阈值时触发。
    """Trips when drawdown from the running peak exceeds a threshold."""

    def __init__(
        self,
        name: str,
        max_drawdown: float = MAX_DRAWDOWN,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_drawdown = max_drawdown
        self.peak_value = 0

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if portfolio_value is None:
            return False, "", None, None

        # 更新历史峰值
        self.peak_value = max(self.peak_value, portfolio_value)

        if self.peak_value == 0:
            return False, "", None, None

        drawdown = (self.peak_value - portfolio_value) / self.peak_value

        if drawdown >= self.max_drawdown:
            return True, f"Drawdown {drawdown:.1%} exceeds limit", drawdown, self.max_drawdown

        return False, "", drawdown, self.max_drawdown


# %% [markdown]
# 单日亏损与连续亏损控制捕捉不同失效模式，前者针对一天内的剧烈冲击，后者针对策略一再作出亏损决策。


# %%
class DailyLossBreaker(CircuitBreaker):
    # 中文说明
    # 当单日损失超过阈值时触发。
    """
    Trips when daily loss exceeds threshold.
    """

    def __init__(
        self,
        name: str,
        max_daily_loss: float = MAX_DAILY_LOSS,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_daily_loss = max_daily_loss
        self.start_of_day_value: float | None = None

    def reset_day(self, current_value: float):
        # 中文说明
        # 每个交易日开始时调用。
        """Call at start of trading day."""
        self.start_of_day_value = current_value

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if portfolio_value is None:
            return False, "", None, None

        if self.start_of_day_value is None:
            self.start_of_day_value = portfolio_value
            return False, "", None, None

        daily_pnl = (portfolio_value - self.start_of_day_value) / self.start_of_day_value

        if daily_pnl <= -self.max_daily_loss:
            return (
                True,
                f"Daily loss {abs(daily_pnl):.1%} exceeds limit",
                daily_pnl,
                -self.max_daily_loss,
            )

        return False, "", daily_pnl, -self.max_daily_loss


# %% [markdown]
# 若亏损来自连续错误预测，而非单次市场冲击，连续亏损规则可作为轻量的策略健康指标。


# %%
class ConsecutiveLossBreaker(CircuitBreaker):
    # 中文说明
    # 连续 N 笔交易亏损后触发。
    """
    Trips after N consecutive losing trades.
    """

    def __init__(
        self,
        name: str,
        max_consecutive: int = MAX_CONSECUTIVE_LOSSES,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_consecutive = max_consecutive
        self.consecutive_losses = 0

    def record_trade(self, pnl: float):
        # 中文说明
        # 记录交易结果。
        """Record trade result."""
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if self.consecutive_losses >= self.max_consecutive:
            return (
                True,
                f"{self.consecutive_losses} consecutive losses",
                float(self.consecutive_losses),
                float(self.max_consecutive),
            )

        return False, "", float(self.consecutive_losses), float(self.max_consecutive)


# %% [markdown]
# 第四种熔断器监控系统本身。交易系统一旦变慢，就可能还在按已经变化的价格行事，由此产生的亏损无法被市场风险规则直接识别。它使用同一状态机，因为当交易引擎询问是否允许交易时，需要一个统一的答案。


# %%
class LatencyBreaker(CircuitBreaker):
    # 中文说明
    # 当系统延迟超过阈值时触发。
    """
    Trips when system latency exceeds threshold.
    """

    def __init__(
        self,
        name: str,
        max_latency_ms: float = MAX_LATENCY_MS,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_latency_ms = max_latency_ms
        self.latency_history: list[float] = []

    def record_latency(self, latency_ms: float):
        # 中文说明
        # 记录操作延迟。
        """Record operation latency."""
        self.latency_history.append(latency_ms)
        self.latency_history = self.latency_history[-LATENCY_HISTORY:]

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if not self.latency_history:
            return False, "", None, None

        avg_latency = float(np.mean(self.latency_history[-LATENCY_WINDOW:]))

        if avg_latency > self.max_latency_ms:
            return (
                True,
                f"Latency {avg_latency:.1f}ms exceeds limit",
                avg_latency,
                self.max_latency_ms,
            )

        return False, "", avg_latency, self.max_latency_ms


# %% [markdown]
# 四种触发条件都很简单，这是有意为之。它们之所以能保护交易台，是因为各自在不同的情形下触发：一次剧烈冲击会触发单日损失规则，持续的小额亏损会触发回撤规则，失效的信号会触发连亏规则，系统性能下降会触发延迟规则。一条更复杂的规则能更好地应对其中一种情形，却完全覆盖不了另外三种。

# %% [markdown]
# <a id="3-breaker-manager-multi-level-defense"></a>
#
# ## 3. 熔断管理器：分层防护


# %%
def make_trip_callback(
    manager,
    breaker: CircuitBreaker,
) -> Callable[[BreakerEvent], None]:
    # 中文说明
    # 包装熔断器的 on_trip，使管理器级别的熔断告警也能触发。
    """Wrap the breaker's on_trip so manager-level trip alerts also fire."""
    original_callback = breaker.on_trip

    def wrapped_callback(event: BreakerEvent):
        if original_callback:
            original_callback(event)
        if manager.on_any_trip:
            manager.on_any_trip(event)

    return wrapped_callback


# %%
def make_transition_logger(manager) -> Callable[[BreakerEvent], None]:
    # 中文说明
    # 将每个熔断器的全部状态转换追加到管理器审计日志。
    """Append every breaker transition to the manager's audit log."""

    def log_transition(event: BreakerEvent):
        manager.event_log.append(event)

    return log_transition


# %% [markdown]
# 管理器主要负责少量协调工作：注册规则、集中查看状态，并为所有熔断事件维护同一份日志。


# %%
class BreakerManager:
    # 中文说明
    # 按层级管理多个熔断器。
    #
    # 任何一个熔断器触发，都将暂停交易。
    """
    Manages multiple circuit breakers with hierarchical levels.

    If any breaker trips, trading is halted.
    """

    def __init__(self, on_any_trip: Callable[[BreakerEvent], None] | None = None):
        self.breakers: dict[str, CircuitBreaker] = {}
        self.on_any_trip = on_any_trip
        self.event_log: list[BreakerEvent] = []

    def add_breaker(self, breaker: CircuitBreaker):
        breaker.on_trip = make_trip_callback(self, breaker)
        breaker.on_transition = make_transition_logger(self)
        self.breakers[breaker.name] = breaker

    def check_all(self, **kwargs) -> bool:
        for breaker in self.breakers.values():
            breaker.update(**kwargs)
        return all(b.allows_trading() for b in self.breakers.values())

    def get_status(self) -> dict[str, dict]:
        # 中文说明
        # 获取全部熔断器的状态。
        """Get status of all breakers."""
        return {
            name: {
                "state": breaker.state.name,
                "trip_count": breaker.trip_count,
                "allows_trading": breaker.allows_trading(),
            }
            for name, breaker in self.breakers.items()
        }

    def reset_all(self, event_time: datetime | None = None):
        # 中文说明
        # 重置全部熔断器。
        """Reset all breakers."""
        for breaker in self.breakers.values():
            breaker.reset(event_time=event_time)


# %% [markdown]
# 管理器集中登记事件，并就运行中最重要的问题给交易引擎一个答案：现在仍然允许交易吗？


# %%
announced_breakers: set[str] = set()


def alert_handler(event: BreakerEvent):
    # 中文说明
    # 各熔断器只对首次触发发出提示，完整细节保存在事件日志中。
    """Emit the first trip per breaker; full detail lives in the event log."""
    if event.breaker_name in announced_breakers:
        return
    announced_breakers.add(event.breaker_name)
    detail = f" ({event.value:.4f} vs {event.threshold:.4f})" if event.value is not None else ""
    print(f"ALERT {event.breaker_name}: {event.reason}{detail}")


# %% [markdown]
# 每个风险层配置一种熔断器，以便在后续模拟中观察各项独立保护如何共同作用。

# %%
manager = BreakerManager(on_any_trip=alert_handler)

# 在不同层级添加熔断器
DRAWDOWN_BREAKER = f"drawdown_{MAX_DRAWDOWN:.0%}"
DAILY_LOSS_BREAKER = f"daily_loss_{MAX_DAILY_LOSS:.0%}"
CONSECUTIVE_LOSS_BREAKER = f"consecutive_{MAX_CONSECUTIVE_LOSSES}"
LATENCY_BREAKER = f"latency_{MAX_LATENCY_MS:.0f}ms"

manager.add_breaker(
    DrawdownBreaker(
        name=DRAWDOWN_BREAKER,
        max_drawdown=MAX_DRAWDOWN,
        recovery_timeout=timedelta(hours=DRAWDOWN_RECOVERY_HOURS),
    )
)

manager.add_breaker(
    DailyLossBreaker(
        name=DAILY_LOSS_BREAKER,
        max_daily_loss=MAX_DAILY_LOSS,
        recovery_timeout=timedelta(hours=DAILY_LOSS_RECOVERY_HOURS),
    )
)

manager.add_breaker(
    ConsecutiveLossBreaker(
        name=CONSECUTIVE_LOSS_BREAKER,
        max_consecutive=MAX_CONSECUTIVE_LOSSES,
        recovery_timeout=timedelta(minutes=CONSECUTIVE_LOSS_RECOVERY_MINUTES),
    )
)

manager.add_breaker(
    LatencyBreaker(
        name=LATENCY_BREAKER,
        max_latency_ms=MAX_LATENCY_MS,
        recovery_timeout=timedelta(minutes=LATENCY_RECOVERY_MINUTES),
    )
)

# 显示文字：熔断管理器已配置 `{len(manager.breakers)}` 个熔断器。
print(f"Breaker Manager configured with {len(manager.breakers)} breakers.")


# %% [markdown]
# 四种熔断器对应四种失效模式，共用一个停机决策和一份日志。只有全部熔断器都允许交易，`check_all` 才返回真，因此增加熔断器只可能让系统更谨慎。

# %% [markdown]
# <a id="4-run-the-breakers-over-a-real-market-shock"></a>
#
# ## 4. 用真实市场冲击运行熔断器
#
# 市场路径使用来自 `SIMULATION_START` 的 SPY 日收益。窗口从 2020 年 1 月开始，涵盖当年 2 至 3 月的抛售，因此两种亏损熔断器面对的是实际交易日及其真实跌幅，无须特意挑选一个会触发阈值的分布。
#
# 唯一例外是延迟序列。仓库没有实测系统延迟记录，因而从指数分布抽样。随机种子紧邻循环之前设置，使这些抽样可复现；运行中的其他量均不含随机性。
#
# 运行过程中从熔断器记录两条限值，供下图显示。二者都在移动，因此应直接读取其真实轨迹：回撤限值跟随历史峰值，单日损失限值则每个交易日重设为以当日开盘账户价值计算的水平。

# %%
set_global_seeds(SEED)

portfolio_values = [INITIAL_VALUE]
trading_allowed = []
breaker_states = {name: [] for name in manager.breakers.keys()}
drawdown_limits: list[float] = []
daily_loss_limits: list[float] = []


# %% [markdown]
# 解读下图须先弄清账户价值的含义。即使某个熔断器停止交易，该序列仍继续跟踪 SPY，因此从首次停机起，它表示一个*反事实*：若不曾停止交易，账户原本会如何变化。这有助于看清各次停机，但并非任何人实际赚取或亏损的资金。

# %%
covid_returns = (
    load_etfs()
    .filter(
        (pl.col("symbol") == "SPY")
        & (pl.col("timestamp") >= pl.lit(SIMULATION_START).str.to_date())
    )
    .sort("timestamp")
    .with_columns(pl.col("close").pct_change().alias("ret"))
    .drop_nulls("ret")
    .head(N_STEPS)
    .select("timestamp", "ret")
)
if covid_returns.height < N_STEPS:
    raise ValueError(
        f"SPY from {SIMULATION_START} returned {covid_returns.height} sessions; "
        f"the simulation needs {N_STEPS}"
    )

# %%
simulation_dates = covid_returns["timestamp"].to_list()
manager.reset_all(event_time=pd.Timestamp(simulation_dates[0]).to_pydatetime())
manager.event_log.clear()  # 剔除 CLOSED→CLOSED 的重置记录，使审计轨迹清楚
drawdown_breaker = cast(DrawdownBreaker, manager.breakers[DRAWDOWN_BREAKER])
daily_loss_breaker = cast(DailyLossBreaker, manager.breakers[DAILY_LOSS_BREAKER])
consecutive_loss_breaker = cast(ConsecutiveLossBreaker, manager.breakers[CONSECUTIVE_LOSS_BREAKER])
latency_breaker = cast(LatencyBreaker, manager.breakers[LATENCY_BREAKER])

n_steps = N_STEPS
real_returns = covid_returns["ret"].to_numpy()
for i in range(n_steps):
    event_time = pd.Timestamp(simulation_dates[i]).to_pydatetime()
    # 在应用当日收益之前执行；若无此步骤，熔断器衡量的是相对账户初始值的亏损。
    start_of_day_value = portfolio_values[-1]
    daily_loss_breaker.reset_day(start_of_day_value)

    returns = float(real_returns[i])
    new_value = start_of_day_value * (1 + returns)
    portfolio_values.append(new_value)

    trade_pnl = new_value - start_of_day_value
    consecutive_loss_breaker.record_trade(trade_pnl)

    stressed = i >= int(n_steps * LATENCY_STRESS_FRACTION)
    latency = np.random.exponential(LATENCY_STRESSED_MS if stressed else LATENCY_NORMAL_MS)
    latency_breaker.record_latency(latency)

    can_trade = manager.check_all(portfolio_value=new_value, event_time=event_time)
    trading_allowed.append(can_trade)
    drawdown_limits.append(drawdown_breaker.peak_value * (1 - drawdown_breaker.max_drawdown))
    daily_loss_limits.append(start_of_day_value * (1 - daily_loss_breaker.max_daily_loss))

    # 记录状态
    for name, breaker in manager.breakers.items():
        breaker_states[name].append(breaker.state.value)


# %%
# 显示文字：模拟完成：`{n_steps}` 步
print(f"\nSimulation complete: {n_steps} steps")
# 显示文字：最终投资组合价值：`{portfolio_values[-1]:,.2f}` 美元
print(f"Final portfolio value: ${portfolio_values[-1]:,.2f}")
# 显示文字：交易暂停 `{sum((not x for x in trading_allowed))}` 次
print(f"Trading halted {sum(not x for x in trading_allowed)} times")


# %% [markdown]
# 模拟将一次真实的市场冲击与一次合成的基础设施冲击组合起来，两者发生于不同时点。下图分层正是为看清这一点：两种情况都会暂停交易，但运维人员接下来的应对方式不同。

# %%
state_colors = {
    BreakerState.CLOSED.value: COLORS["positive"],
    BreakerState.OPEN.value: COLORS["negative"],
    BreakerState.HALF_OPEN.value: COLORS["amber"],
}

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], constrained_layout=True)

ax1 = axes[0]
ax1.plot(simulation_dates, portfolio_values[1:], color=COLORS["blue"], linewidth=1.5)
y_min = min(portfolio_values) * 0.985
y_max = max(portfolio_values) * 1.005
ax1.set_ylim(y_min, y_max)
# 显示文字：交易暂停
ax1.fill_between(
    simulation_dates,
    portfolio_values[1:],
    y_min,
    where=[not allowed for allowed in trading_allowed],
    color=COLORS["negative"],
    alpha=0.18,
    label="Trading halted",
)
ax1.axhline(INITIAL_VALUE, color=COLORS["neutral"], linestyle="--", alpha=0.5)
# 显示文字：单日损失限值
ax1.plot(
    simulation_dates,
    daily_loss_limits,
    color=COLORS["amber"],
    linestyle="--",
    linewidth=1,
    label="Daily-loss limit",
)
# 显示文字：回撤限值
ax1.plot(
    simulation_dates,
    drawdown_limits,
    color=COLORS["negative"],
    linestyle="--",
    linewidth=1,
    label="Drawdown limit",
)
# 显示文字：反事实账户价值（美元）
ax1.set_ylabel("Counterfactual account value ($)")
# 显示文字：账户价值与两条随之变化的限值
# 显示文字：组合控制决定停机的期间以阴影标出
add_message_title(
    ax1,
    "Account value against the two limits that move with it",
    subtitle="Shaded where the combined control halts trading",
)
ax1.legend(loc="lower left", fontsize=8)

ax2 = axes[1]
for y_pos, (name, states) in enumerate(breaker_states.items()):
    for i, s in enumerate(states):
        ax2.barh(
            y_pos,
            1,
            left=mdates.date2num(simulation_dates[i]),
            color=state_colors[s],
            height=0.8,
        )
ax2.set_yticks(range(len(breaker_states)))
ax2.set_yticklabels(list(breaker_states.keys()), fontsize=9)
ax2.set_xlim(simulation_dates[0], simulation_dates[-1])
ax2.set_ylim(-0.5, len(breaker_states) - 0.5)
# 显示文字：监控日期
ax2.set_xlabel("Monitoring date")
# 显示文字：各熔断器状态，每行一个熔断器
# 显示文字：`{BreakerState.CLOSED.name}`=绿色，`{BreakerState.OPEN.name}`=红色，`{BreakerState.HALF_OPEN.name}`=琥珀色
add_message_title(
    ax2,
    "State of each breaker, one row per breaker",
    subtitle=(
        f"{BreakerState.CLOSED.name}=green, {BreakerState.OPEN.name}=red, "
        f"{BreakerState.HALF_OPEN.name}=amber"
    ),
)

ax3 = axes[2]
# 显示文字：允许交易
ax3.fill_between(
    simulation_dates,
    [1 if x else 0 for x in trading_allowed],
    step="mid",
    color=COLORS["positive"],
    alpha=0.5,
    label="Trading allowed",
)
ax3.fill_between(
    simulation_dates,
    [0 if x else 1 for x in trading_allowed],
    step="mid",
    color=COLORS["negative"],
    alpha=0.5,
    label="Trading halted",
)
ax3.set_xlim(simulation_dates[0], simulation_dates[-1])
ax3.set_ylim(-0.1, 1.1)
ax3.set_yticks([0, 1])
ax3.set_yticklabels(["Halted", "Active"])
ax3.set_xlabel("Monitoring date")
# 显示文字：汇总四个熔断器后的停机决定
# 显示文字：只有全部熔断器都允许才继续交易
add_message_title(
    ax3,
    "Combined halt decision across all four breakers",
    subtitle="Trading proceeds only where every breaker allows it",
)
ax3.legend()

for ax in axes:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

# 显示文字：三幅上下排列的面板共享日期轴。上图用折线画出账户价值，同时叠加随其移动的琥珀色单日损失虚线和红色回撤虚线，并在停机交易日加红色阴影。中图每行一个熔断器，每个交易日按状态着色：闭合为绿、断开为红、半开为琥珀色。下图是一条填色带，绿色表示允许交易，红色表示暂停。
show_with_alt(
    fig,
    "Three stacked panels sharing a date axis. Top: the account value as a line, with a "
    "dashed amber daily-loss limit and a dashed red drawdown limit that both move with it, "
    "and red shading over the sessions on which trading is halted. Middle: one horizontal "
    "row per breaker, each session coloured green for closed, red for open and amber for "
    "half-open. Bottom: a filled band that is green where trading is allowed and red where "
    "it is halted.",
)


# %% [markdown]
# 要诊断原因，应看中间面板而不能只看停机次数。横读一行，可以看到单一熔断器断开多久、半开试运行之后是闭合还是再次断开。竖读一列，则能看出哪些熔断器同时断开。若多次重叠，就呈现了单一事件触发多条规则的模式。
#
# 图中能显示的是时序与重叠。这里不会将一个熔断器的停机传到另一个的输入中：无论是否获准交易，市场收益、损失和延迟都独立于该许可产生。因此，本次运行的同时触发仅表示两条规则对同一交易日作出反应，不能解释为一方导致另一方。实际系统中，停机可能阻止成交，从而改变下一次观测赖以计算的交易数据；这时二者的因果区别是真实的，而这类时间线正是调查的起点。

# %% [markdown]
# <a id="5-final-status-report"></a>
#
# ## 5. 最终状态报告
#
# 模拟结果概览：

# %%
final_return = portfolio_values[-1] / INITIAL_VALUE - 1
# 显示文字：模拟：`{n_steps}` 步 | 初始 `{INITIAL_VALUE:,.0f}` 美元 → 最终 `{portfolio_values[-1]:,.0f}` 美元（`{final_return:+.2%}`）
print(
    f"Simulation: {n_steps} steps | "
    f"initial ${INITIAL_VALUE:,.0f} -> final ${portfolio_values[-1]:,.0f} "
    f"({final_return:+.2%})"
)


# %% [markdown]
# <a id="breaker-status-at-end-of-simulation"></a>
#
# ### 模拟结束时的熔断器状态

# %%
breaker_status_df = pl.DataFrame(
    [
        {
            "breaker": name,
            "state": status["state"],
            "trips": status["trip_count"],
            "status": "Active" if status["allows_trading"] else "HALTED",
        }
        for name, status in manager.get_status().items()
    ]
)
breaker_status_df


# %% [markdown]
# <a id="event-log-last-five-transitions"></a>
#
# ### 事件日志（最后五次状态转换）

# %%
event_log_df = pl.DataFrame(
    [
        {
            "timestamp": event.timestamp.date().isoformat(),
            "breaker": event.breaker_name,
            "transition": f"{event.old_state.name} -> {event.new_state.name}",
            "reason": event.reason,
        }
        for event in manager.event_log[-5:]
    ]
)
event_log_df


# %% [markdown]
# 日志记录每次转换，包括半开试探和恢复闭合，并非仅记录触发。这使它能用于事后复盘：在事件之后到场的运维人员可以还原完整过程，而不只看到一串告警。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 将状态机与触发条件分开。每个熔断器共用闭合、断开、半开的生命周期，交易引擎因而只需一个停机决定和一份日志，添加规则只需实现一个 `check_condition` 方法。
# 2. 恢复正常前先试运行。等待期届满，熔断器进入半开，允许一个观测周期的交易；这次观测可以使其闭合，也可以将其送回另一个完整等待期。若计时一到便直接闭合，系统会在原触发原因可能仍存在时恢复正常操作。
# 3. 选取对不同情形作出反应的规则。回撤规则与单日损失规则听来相似，捕捉的却是不同现象。单日损失之所以独立有效，是因为基准每个交易日重置；若漏掉重置，它会衡量相对最初资金的损失，近似变成换了阈值的回撤控制。
# 4. 记录每次状态变化。半开试探和恢复闭合，正是运维人员事后重构过程所需的信息；若只发布触发告警，这些环节就会丢失。
# 5. 将基础设施熔断器放在同一个控制层。变慢的系统按陈旧报价交易，而市场风险规则看不到这一点。
#
# **已知局限**
#
# - 此处账户路径跟踪 SPY，并非某个真实策略；停机后仍继续跟踪。因此它呈现的是“如果没有停机，账户本会如何”的反事实，首次停机后的收益并非实际取得。
# - 仓库没有实测系统延迟序列，所以延迟流从指数分布生成。它只能展示熔断器如何转换状态，无法说明真实延迟长什么样。
# - 四项阈值看似符合实务常识，但均未校准。交易台能够承受的风险取决于其资金与投资人，本篇没有回答这一问题。
# - 每次迭代代表一个交易日，所以单日亏损熔断器只观察全日总变动，看不到盘中路径。真实的日内熔断器会沿价格路径触发。
# - 由于同一原因，本例无法区分四种恢复等待时间。它们分别为 4 小时、1 小时、30 分钟和 5 分钟，而两次迭代最少也相隔 24 小时，因此到下一步时任何一种等待期都已结束。无论设为哪一值，处于 OPEN 的熔断器次日总会尝试恢复。上文回撤熔断器的 31 次触发反映的是这个循环，并非其政策本身：SPY 在窗口的大多数时间中回撤超过 10% 阈值，而熔断器每次尝试恢复后的次日又断开，就会在该段时间大约每两天触发一次。给出的四个时间值符合真实部署中可采用的设置，若想观察它们的差异，模拟则需要以分钟为步长。
#
# **下一篇**：继续阅读 [`05_feast_feature_store`](05_feast_feature_store.ipynb)，
# 了解这些控制如何与数据治理层衔接，使训练和线上服务的输入保持一致。
