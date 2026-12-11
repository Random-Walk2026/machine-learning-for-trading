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
# <a id="composable-exit-rules-and-portfolio-limits"></a>
#
# # 可组合的退出规则与组合风险限额
# **Docker 镜像**：`ml4t`
#
# **第 19 章：风险管理**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用 `ml4t.backtest.risk` 库评估头寸层面的退出规则，按优先级组合多条规则，并评估投资组合层面的风险限额。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 配置头寸层面的退出规则（`StopLoss`、`TrailingStop`、`TakeProfit`）；
# - 通过优先级和布尔逻辑组合规则（`RuleChain`、`AllOf`、`AnyOf`）；
# - 设置适用于整个投资组合的风险限额（`MaxDrawdownLimit`、`DailyLossLimit`）；
# - 解读每条规则的动作、成交价格及原因。
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
#
# 第 19.4 节（回撤与恢复）、第 19.7 节（自适应控制）和第 19.8 节（紧急停机与治理）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 熟悉第 16 章介绍的回测框架；
# - 先阅读 `02_exit_strategies` 和 `03_position_sizing_mae_mfe`，了解设计这些规则的分析依据。

# %%
# 中文说明
# 配置并评估头寸规则与投资组合限额。
"""Configure and evaluate position rules and portfolio limits."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.backtest.risk import (
    AllOf,
    AnyOf,
    DailyLossLimit,
    GrossExposureLimit,
    MaxDrawdownLimit,
    MaxPositionsLimit,
    NetExposureLimit,
    PortfolioState,
    PositionState,
    RuleChain,
    ScaledExit,
    StopLoss,
    TakeProfit,
    TighteningTrailingStop,
    TimeExit,
    TrailingStop,
)

from data import load_etfs
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
N_BARS = 252

# %% [markdown]
# <a id="1-position-level-exit-rules"></a>
#
# ## 1. 头寸层面的退出规则
#
# `ml4t.backtest.risk.position` 模块提供对单个头寸生效的退出规则。每条规则评估一个 `PositionState` 并返回一个 `PositionAction`，可能是 HOLD（持有）、EXIT_FULL（全部退出）、EXIT_PARTIAL（部分退出）或 ADJUST_STOP（调整止损）。

# %% [markdown]
# <a id="creating-position-states"></a>
#
# ### 构造头寸状态
#
# 用一个精简的状态构造函数，让示例聚焦于规则本身的行为。无论做多还是做空，计算收益率时都以入场名义金额为分母。


# %%
def create_position_state(
    symbol: str = "SPY",
    side: str = "long",
    entry_price: float = 100.0,
    current_price: float = 100.0,
    bars_held: int = 0,
    bar_open: float | None = None,
    bar_high: float | None = None,
    bar_low: float | None = None,
    high_water_mark: float | None = None,
    low_water_mark: float | None = None,
) -> PositionState:
    # 中文说明
    # 创建供规则评估的 PositionState 头寸状态。
    """Create a PositionState for rule evaluation."""
    if side not in {"long", "short"}:
        raise ValueError("side must be 'long' or 'short'")

    direction = 1.0 if side == "long" else -1.0
    unrealized_return = direction * (current_price - entry_price) / entry_price
    high_mark = max(entry_price, current_price) if high_water_mark is None else high_water_mark
    low_mark = min(entry_price, current_price) if low_water_mark is None else low_water_mark

    return PositionState(
        asset=symbol,
        side=side,
        entry_price=entry_price,
        current_price=current_price,
        bar_open=current_price if bar_open is None else bar_open,
        bar_high=current_price if bar_high is None else bar_high,
        bar_low=current_price if bar_low is None else bar_low,
        quantity=100.0,
        initial_quantity=100.0,
        unrealized_pnl=direction * (current_price - entry_price) * 100.0,
        unrealized_return=unrealized_return,
        bars_held=bars_held,
        high_water_mark=high_mark,
        low_water_mark=low_mark,
        max_favorable_excursion=max(0, unrealized_return),
        max_adverse_excursion=min(0, unrealized_return),
    )


# %% [markdown]
# <a id="static-exit-rules"></a>
#
# ### 静态退出规则
#
# 静态规则使用固定阈值，阈值在整个持仓期间都不改变。

# %%
stop_loss = StopLoss(pct=0.05)
take_profit = TakeProfit(pct=0.10)
time_exit = TimeExit(max_bars=20)

# %% [markdown]
# **`StopLoss`** 在相对入场价的亏损达到配置百分比时退出。它始终以入场价为基准，因此即便头寸已有浮盈，退出水平也不移动。

# %%
scenarios = [
    ("Entry price", 100.0, 100.0),
    ("Down 3%", 100.0, 97.0),
    ("Down 5% (trigger)", 100.0, 95.0),
    ("Down 7%", 100.0, 93.0),
]

for name, entry, current in scenarios:
    state = create_position_state(entry_price=entry, current_price=current)
    action = stop_loss.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    # 显示文字：`{name}`：入场价=$`{entry}`, current=$`{current}` → `{status}`
    print(f"  {name}: entry=${entry}, current=${current} -> {status}")
    if action.reason:
        print(f"    Reason: {action.reason}")

# %% [markdown]
# **`TakeProfit`** 则是对称的止盈规则：当相对入场价的盈利达到目标时退出。

# %%
scenarios = [
    ("Entry price", 100.0, 100.0),
    ("Up 5%", 100.0, 105.0),
    ("Above 10% (trigger)", 100.0, 110.01),
    ("Up 15%", 100.0, 115.0),
]

for name, entry, current in scenarios:
    state = create_position_state(entry_price=entry, current_price=current)
    action = take_profit.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    # 显示文字：`{name}`：入场价=$`{entry}`, current=$`{current}` → `{status}`
    print(f"  {name}: entry=${entry}, current=${current} -> {status}")

# %% [markdown]
# **`TimeExit(max_bars=20)`** 无论盈亏多少，持有 20 根 K 线后都会退出。

# %%
for bars in [5, 15, 19, 20, 25]:
    state = create_position_state(bars_held=bars)
    action = time_exit.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    # 显示文字：已持有 K 线数：`{bars}` → `{status}`
    print(f"  Bars held: {bars} -> {status}")

# %% [markdown]
# <a id="dynamic-exit-rules"></a>
#
# ### 动态退出规则
#
# 动态规则的阈值会根据头寸表现进行调整。

# %% [markdown]
# **`TrailingStop`** 从入场以来达到的最高价衡量回落幅度，因此退出水平会随头寸上涨而逐步上移，之后不会下调。规则先使用截至上一根已完成 K 线的高水位，在评估当前 K 线后才更新该状态。

# %%
trailing_stop = TrailingStop(pct=0.05)

states = [
    create_position_state(entry_price=100, current_price=100),
    create_position_state(entry_price=100, current_price=110),
    create_position_state(entry_price=100, current_price=120),  # 创下新高
    create_position_state(entry_price=100, current_price=116),  # 下跌 3.3%
    create_position_state(entry_price=100, current_price=114),  # 下跌 5%（触发）
]

hwm = 100.0
for state in states:
    state.high_water_mark = hwm
    action = trailing_stop.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    trail_level = hwm * 0.95
    # 显示文字：价格 $`{state.current_price}`: prior HWM=$`{hwm}`，移动止损价为 $`{trail_level:.1f}` → `{status}`
    print(f"  Price ${state.current_price}: prior HWM=${hwm}, trail=${trail_level:.1f} -> {status}")
    hwm = max(hwm, state.current_price)

# %% [markdown]
# **`TighteningTrailingStop`** 按一组“达到的收益率、移动止损幅度”配对设置，在头寸收益上升时收紧止损。其逻辑是，已有浮盈比尚未证明有效的头寸更值得严密保护；代价则是可能过早退出原本还会继续上涨的头寸。

# %%
tightening = TighteningTrailingStop(
    [
        (0.00, 0.05),
        (0.10, 0.03),
        (0.20, 0.02),
    ]
)

for peak_price in [108.0, 116.0, 128.0]:
    current_price = peak_price * 0.96
    state = create_position_state(
        entry_price=100,
        current_price=current_price,
        high_water_mark=peak_price,
    )
    action = tightening.evaluate(state)
    status = action.reason if action.reason else "hold"
    # 显示文字：峰值 $`{peak_price:.0f}`，当前 $`{current_price:.2f}`：`{status}`
    print(f"  Peak ${peak_price:.0f}, current ${current_price:.2f}: {status}")

# %% [markdown]
# **`ScaledExit`** 设置一系列盈利目标，每到一个目标便卖出剩余头寸的指定比例。与这里其他规则不同，它会记录已触发过哪些目标。因此一个实例只能服务于一个头寸，用到另一个头寸之前必须重置。

# %%
scaled = ScaledExit(
    [
        (0.05, 0.25),
        (0.10, 0.33),
        (0.15, 0.50),
    ]
)

# 让测试价格略微越过每个十进制阈值，避免二进制浮点表示将本应越界的情形变成恰好相等的数值假象。
for return_pct in [0.03, 0.0501, 0.08, 0.1001, 0.1501]:
    state = create_position_state(entry_price=100, current_price=100 * (1 + return_pct))
    action = scaled.evaluate(state)
    if action.action.name == "EXIT_PARTIAL":
        # 显示文字：达到 `{return_pct:.2%}`：退出头寸的 `{action.pct:.0%}`（`{action.reason}`）
        print(f"  At {return_pct:.2%}: EXIT {action.pct:.0%} of position ({action.reason})")
    else:
        # 显示文字：达到 `{return_pct:.2%}`：继续持有
        print(f"  At {return_pct:.2%}: hold")

scaled.reset()

# %% [markdown]
# <a id="2-rule-composition"></a>
#
# ## 2. 组合规则
#
# `ml4t.backtest.risk` 模块提供以下规则组合模式：
#
# - **RuleChain**：按优先级顺序，以第一条返回非 HOLD（持有）动作的规则为准。
# - **AllOf**：所有规则均须触发（与逻辑）。
# - **AnyOf**：任意一条规则触发即可（或逻辑，是 RuleChain 的别名）。

# %% [markdown]
# **`RuleChain`** 按顺序评估各条规则，一旦某条规则返回 HOLD 以外的动作，就立即返回该结果。因此，规则顺序决定了执行策略。如果将止损规则放在首位，当同一根 K 线既触及止损位又触及止盈目标时，就记录为止损。由于无法从这根 K 线判断哪个价位先被触及，这是一种保守的处理方式。

# %%
chain = RuleChain(
    [
        StopLoss(pct=0.05),
        TakeProfit(pct=0.10),
        TrailingStop(pct=0.03),
        TimeExit(max_bars=20),
    ]
)

# 测试情景
test_cases = [
    ("Loss triggers stop", 100, 94, 5, 100),  # 止损
    ("Profit triggers TP", 100, 112, 5, 112),  # 止盈
    ("Trail triggers", 100, 108, 5, 115),  # 从 115 跌至 108（跌幅 >3%）
    ("Time triggers", 100, 102, 22, 105),  # 已持有 22 根 K 线
    ("Nothing triggers", 100, 102, 5, 102),  # 全部规则均要求持有
]

for name, entry, current, bars, hwm in test_cases:
    state = create_position_state(entry_price=entry, current_price=current, bars_held=bars)
    state.high_water_mark = hwm
    action = chain.evaluate(state)
    if action.action.name != "HOLD":
        print(f"  {name}: {action.reason}")
    else:
        # 显示文字：`{name}`：持有（HOLD）
        print(f"  {name}: HOLD")

# %% [markdown]
# **`AllOf`** 要求每条规则都触发才退出。下例将收益率门槛与最短持有期组合，因此短时间内快速获利，或长期持有但价格不变，这两种情形单独出现时都不会退出。

# %%
all_of = AllOf(
    [
        TakeProfit(pct=0.01),
        TimeExit(max_bars=5),
    ]
)

test_cases = [
    ("Profitable, 3 bars", 0.05, 3),
    ("Profitable, 5 bars", 0.05, 5),
    ("Loss, 10 bars", -0.02, 10),
    ("Breakeven, 5 bars", 0.0, 5),
]

for name, ret, bars in test_cases:
    state = create_position_state(entry_price=100, current_price=100 * (1 + ret), bars_held=bars)
    state.unrealized_return = ret
    action = all_of.evaluate(state)
    status = "EXIT" if action.action.name != "HOLD" else "HOLD"
    # 显示文字：`{name}`（收益率=`{ret:.0%}`，K 线数=`{bars}`）：`{status}`
    print(f"  {name} (ret={ret:.0%}, bars={bars}): {status}")

# %% [markdown]
# **`AnyOf`** 在任意一条规则触发时退出，因而等同于 `RuleChain`。`02_exit_strategies` 中的一个观察也适用于此处：一条几乎每根 K 线都触发的规则，无论放进哪个组合都会主导其行为。

# %%
any_of = AnyOf(
    [
        StopLoss(pct=0.05),
        TakeProfit(pct=0.10),
        TimeExit(max_bars=20),
    ]
)
{
    "AnyOf type": type(any_of).__name__,
    "rules in chain": len(any_of.rules),
    "doc": (AnyOf.__doc__ or "").strip().splitlines()[0] if AnyOf.__doc__ else "",
}

# %% [markdown]
# <a id="3-portfolio-level-limits"></a>
#
# ## 3. 投资组合层面的限额
#
# 组合限额针对整个投资组合的状态生效。它们实现了第 19.8 节讨论的**紧急停机机制**与**风险约束**。

# %% [markdown]
# `create_portfolio_state` 将权益、高水位、持仓和当日损益等输入打包为一个 `PortfolioState`，让每项限额检查都可以针对一个对象作出判断。下文用它构造演示状态；在生产环境中，回测器会在每根 K 线上根据经纪商状态重新构建 `PortfolioState`。


# %%
def create_portfolio_state(
    equity: float = 100000,
    initial_equity: float = 100000,
    high_water_mark: float = 100000,
    num_positions: int = 5,
    positions: dict[str, float] | None = None,
    daily_pnl: float = 0,
) -> PortfolioState:
    # 中文说明
    # 创建供限额检查使用的 PortfolioState 组合状态。
    """Create a PortfolioState for limit checks."""
    if positions is None:
        positions = {f"ASSET_{i}": equity / 10 for i in range(num_positions)}
    else:
        num_positions = len(positions)

    gross = sum(abs(v) for v in positions.values())
    net = sum(positions.values())

    drawdown = (
        (high_water_mark - equity) / high_water_mark
        if high_water_mark > 0 and equity < high_water_mark
        else 0.0
    )

    return PortfolioState(
        equity=equity,
        initial_equity=initial_equity,
        high_water_mark=high_water_mark,
        current_drawdown=drawdown,
        num_positions=num_positions,
        positions=positions,
        daily_pnl=daily_pnl,
        gross_exposure=gross,
        net_exposure=net,
    )


# %% [markdown]
# **`MaxDrawdownLimit`** 设置警告与清仓两条阈值，将如何从“需要关注”升级为“全部平仓”预先写入规则，避免在压力下临时做决定。

# %%
dd_limit = MaxDrawdownLimit(max_drawdown=0.20, warn_threshold=0.15)

for dd_pct in [0.05, 0.10, 0.15, 0.18, 0.20, 0.25]:
    equity = 100000 * (1 - dd_pct)
    state = create_portfolio_state(equity=equity, high_water_mark=100000)
    result = dd_limit.check(state)
    if result.breached:
        # 显示文字：回撤 `{dd_pct:.0%}`：`{result.action.upper()}`；原因：`{result.reason}`
        print(f"  Drawdown {dd_pct:.0%}: {result.action.upper()} - {result.reason}")
    else:
        # 显示文字：回撤 `{dd_pct:.0%}`：未超限
        print(f"  Drawdown {dd_pct:.0%}: OK")

# %% [markdown]
# **`DailyLossLimit`** 在当日损失占当前权益的比例超过阈值时清仓。由于分母采用当前权益，随着账户规模缩水，以金额计的限额也会收紧。

# %%
daily_limit = DailyLossLimit(max_daily_loss_pct=0.02)

for daily_pnl in [500, 0, -1000, -2000, -2500]:
    state = create_portfolio_state(equity=100000, daily_pnl=daily_pnl)
    result = daily_limit.check(state)
    pct = daily_pnl / 100000 * 100
    if result.breached:
        # 显示文字：当日损益 $`{daily_pnl:+,}`（`{pct:+.1f}`%）：`{result.action.upper()}`
        print(f"  Daily P&L ${daily_pnl:+,} ({pct:+.1f}%): {result.action.upper()}")
    else:
        # 显示文字：当日损益 $`{daily_pnl:+,}`（`{pct:+.1f}`%）：未超限
        print(f"  Daily P&L ${daily_pnl:+,} ({pct:+.1f}%): OK")

# %% [markdown]
# **`MaxPositionsLimit`** 在未平仓头寸数达到 10 个时停止交易。

# %%
pos_limit = MaxPositionsLimit(max_positions=10)

for n_pos in [5, 8, 10, 12]:
    positions = {f"ASSET_{i}": 10000 for i in range(n_pos)}
    state = create_portfolio_state(num_positions=n_pos, positions=positions)
    result = pos_limit.check(state)
    if result.breached:
        print(f"  {n_pos} positions: {result.action.upper()} - {result.reason}")
    else:
        # 显示文字：`{n_pos}` 个头寸：未超限
        print(f"  {n_pos} positions: OK")

# %% [markdown]
# **`GrossExposureLimit`** 在超过阈值时暂停新交易。总敞口累加每个头寸价值的绝对值，所以同等规模的一多一空要计入两份，不会抵消为零；这是有意的，因为两者可能同时亏损。

# %%
gross_limit = GrossExposureLimit(max_gross_exposure=1.5)

for leverage in [0.8, 1.0, 1.3, 1.5, 2.0]:
    positions = {"LONG": 100000 * leverage / 2, "SHORT": -100000 * leverage / 2}
    state = create_portfolio_state(
        equity=100000,
        positions=positions,
        num_positions=2,
    )
    result = gross_limit.check(state)
    if result.breached:
        print(f"  {leverage:.0%} gross: {result.action.upper()} - {result.reason}")
    else:
        # 显示文字：总敞口 `{leverage:.0%}`：未超限
        print(f"  {leverage:.0%} gross: OK")

# %% [markdown]
# **`NetExposureLimit`** 约束的是保留正负号的头寸之和，即方向性市场敞口。组合完全可能在很窄的净敞口范围内持有大额多空头寸。因此总敞口和净敞口限额约束的风险不同，组合需要两者兼顾。

# %%
net_limit = NetExposureLimit(max_net_exposure=0.10, min_net_exposure=-0.10)

test_cases = [
    ("Neutral", {"LONG": 50000, "SHORT": -50000}),
    ("+5% net", {"LONG": 55000, "SHORT": -50000}),
    ("+15% net", {"LONG": 60000, "SHORT": -45000}),
    ("-12% net", {"LONG": 44000, "SHORT": -56000}),
]

for name, positions in test_cases:
    state = create_portfolio_state(equity=100000, positions=positions, num_positions=2)
    result = net_limit.check(state)
    if result.breached:
        print(f"  {name}: {result.action.upper()} - {result.reason}")
    else:
        print(f"  {name}: OK")

# %% [markdown]
# <a id="4-practical-example-layered-rule-configuration"></a>
#
# ## 4. 实例：配置分层规则
#
# 头寸规则与组合限额处理不同层次的决策。下列配置演示两个层次；至于升级处理、审批及恢复交易的程序，仍需在这些类之外建立。

# %%
# 定义头寸层面的规则
position_rules = RuleChain(
    [
        StopLoss(pct=0.03),  # 3% 的硬性止损
        TighteningTrailingStop(
            [
                (0.00, 0.05),  # 初始移动止损为 5%
                (0.10, 0.03),  # 收益达到 +10% 时收紧至 3%
                (0.20, 0.02),  # 收益达到 +20% 时收紧至 2%
            ]
        ),
        TakeProfit(pct=0.30),  # 30% 的止盈目标
        TimeExit(max_bars=60),  # 持有 60 根 K 线后退出
    ]
)

# 定义投资组合层面的限额
portfolio_limits = [
    MaxDrawdownLimit(max_drawdown=0.15, warn_threshold=0.10),
    DailyLossLimit(max_daily_loss_pct=0.02),
    MaxPositionsLimit(max_positions=20),
    GrossExposureLimit(max_gross_exposure=1.0),
]

# %% [markdown]
# 两个层次回答不同问题，缺一不可。头寸规则按优先顺序决定如何处理一笔交易：以入场价为基准的硬性止损、随浮盈增加而收紧的移动止损、最终止盈目标，以及防止无限期持有的持仓时间上限。组合限额则判断何时完全暂停交易，无须先确定是哪个头寸引发了问题。它们根据账户权益相对高水位的回撤、单日损失、未平仓头寸数和总敞口来判断。
#
# 头寸规则看不到整个组合，组合限额也不会指定该平掉哪笔交易。具体配置值见上方单元，下方单元将其打印出来，确保读者看到的就是正在评估的配置。

# %%
# 显示文字：按优先级排列的头寸规则：
print("Position rules, in priority order:")
for rule in position_rules.rules:
    print(f"  {type(rule).__name__}")
# 显示文字：组合限额：
print("\nPortfolio limits:")
for limit in portfolio_limits:
    print(f"  {type(limit).__name__}")

# %% [markdown]
# <a id="evaluate-illustrative-position-paths"></a>
#
# ### 评估示例头寸路径

# %%
positions_sim = [
    {
        "symbol": "AAPL",
        "entry_price": 150.0,
        "prices": [150, 148, 146, 145.5, 145],  # 下跌，触发止损
    },
    {
        "symbol": "GOOGL",
        "entry_price": 100.0,
        "prices": [100, 108, 115, 118, 113],  # 先上涨，再触发移动止损
    },
    {
        "symbol": "MSFT",
        "entry_price": 300.0,
        "prices": [300, 305, 310, 308, 312],  # 稳步上涨，继续持有
    },
]

# %%
for pos in positions_sim:
    print(f"\n{pos['symbol']} (entry: ${pos['entry_price']})")

    hwm = pos["entry_price"]
    for i, price in enumerate(pos["prices"]):
        state = create_position_state(
            symbol=pos["symbol"],
            entry_price=pos["entry_price"],
            current_price=price,
            bars_held=i,
            high_water_mark=hwm,
        )

        action = position_rules.evaluate(state)
        ret = (price / pos["entry_price"] - 1) * 100

        if action.action.name != "HOLD":
            # 显示文字：第 `{i}` 根 K 线：$`{price}` (`{ret:+.1f}`%) HWM=$`{hwm:.0f}` → 退出，原因：`{action.reason}`
            print(f"  Bar {i}: ${price} ({ret:+.1f}%) HWM=${hwm:.0f} -> EXIT: {action.reason}")
            break
        else:
            # 显示文字：第 `{i}` 根 K 线：$`{price}` (`{ret:+.1f}`%) HWM=$`{hwm:.0f}` → 继续持有
            print(f"  Bar {i}: ${price} ({ret:+.1f}%) HWM=${hwm:.0f} -> hold")
        hwm = max(hwm, price)

# %% [markdown]
# <a id="portfolio-limit-check"></a>
#
# ### 检查组合限额

# %%
portfolio = create_portfolio_state(
    equity=92000,  # 从 100k（十万）回落
    initial_equity=100000,
    high_water_mark=105000,  # 峰值时曾上涨 5%
    daily_pnl=-1800,  # 今天亏损 $1,800
    num_positions=8,
    positions={f"POS_{i}": 11500 for i in range(8)},  # 总敞口为 100%
)

# 显示文字：组合状态：
print("\nPortfolio State:")
# 显示文字：权益：$`{portfolio.equity:,.0f}`
print(f"  Equity: ${portfolio.equity:,.0f}")
# 显示文字：历史高水位：$`{portfolio.high_water_mark:,.0f}`
print(f"  High Water Mark: ${portfolio.high_water_mark:,.0f}")
# 显示文字：当前回撤：`{portfolio.current_drawdown:.1%}`
print(f"  Current Drawdown: {portfolio.current_drawdown:.1%}")
# 显示文字：当日损益：$`{portfolio.daily_pnl:+,.0f}`（`{portfolio.daily_pnl / portfolio.equity:.1%}`）
print(f"  Daily P&L: ${portfolio.daily_pnl:+,.0f} ({portfolio.daily_pnl / portfolio.equity:.1%})")
print(f"  Positions: {portfolio.num_positions}")
# 显示文字：总敞口：`{portfolio.gross_exposure / portfolio.equity:.0%}`
print(f"  Gross Exposure: {portfolio.gross_exposure / portfolio.equity:.0%}")

# 显示文字：限额检查：
print("\nLimit Checks:")
for limit in portfolio_limits:
    result = limit.check(portfolio)
    limit_name = limit.__class__.__name__
    if result.breached:
        print(f"  {limit_name}: {result.action.upper()} - {result.reason}")
    else:
        print(f"  {limit_name}: OK")

# %% [markdown]
# <a id="5-rule-diagnostics"></a>
#
# ## 5. 规则诊断
#
# 下列图表展示规则如何运作，不衡量策略绩效。所有阈值都在评估前固定。绘制每张曲面图时，都将受控状态传入库函数，以返回的动作确定图中各点的取值。整个过程不涉及截断或改写已实现收益。

# %% [markdown]
# <a id="trigger-timing-on-a-real-price-path"></a>
#
# ### 真实价格路径上的触发时点
#
# 在 SPY 形成 2020 年首个收盘价后建仓。此后，每根 K 线都提供实际观测到的开盘价、最高价、最低价和收盘价。移动止损规则使用自入场起截至上一根已完成 K 线的最高价作为高水位。这样既遵循了库默认的滞后时序，也避免了在根据当前 K 线的最低价检查止损之前使用该 K 线的最高价。

# %%
spy = (
    load_etfs(symbols=["SPY"], start_date="2020-01-01", end_date="2020-12-31")
    .sort("timestamp")
    .head(N_BARS)
)
entry_date = spy.item(0, "timestamp")
entry_price = float(spy.item(0, "close"))
# 显示文字：`{entry_date}` 后入场：SPY 收盘价 $`{entry_price:.2f}`；已加载 K 线数：`{spy.height}`
print(f"Entry after {entry_date}: SPY close ${entry_price:.2f}; bars loaded: {spy.height}")

# %% [markdown]
# `first_trigger` 明确规定事件顺序。不会测试入场 K 线；已经生效的止损单可以观察当前 K 线的 OHLC；只有在整根 K 线结束且没有退出之后，才更新高低水位。


# %%
def first_trigger(frame: pl.DataFrame, rule_name: str, rule: object) -> dict[str, object]:
    # 中文说明
    # 对在首个收盘价入场的多头头寸，返回规则首次给出的动作。
    """Return the first action from a rule on a long position entered at the first close."""
    entry = float(frame.item(0, "close"))
    high_water_mark = entry
    low_water_mark = entry

    for bars_held, bar in enumerate(frame.iter_rows(named=True), start=0):
        if bars_held == 0:
            continue
        state = create_position_state(
            entry_price=entry,
            current_price=float(bar["close"]),
            bars_held=bars_held,
            bar_open=float(bar["open"]),
            bar_high=float(bar["high"]),
            bar_low=float(bar["low"]),
            high_water_mark=high_water_mark,
            low_water_mark=low_water_mark,
        )
        action = rule.evaluate(state)
        if action.action.name != "HOLD":
            return {
                "rule": rule_name,
                "timestamp": bar["timestamp"],
                "bars_held": bars_held,
                "close": float(bar["close"]),
                "fill_price": action.fill_price,
                "reason": action.reason,
            }
        high_water_mark = max(high_water_mark, float(bar["high"]))
        low_water_mark = min(low_water_mark, float(bar["low"]))

    raise RuntimeError(f"{rule_name} did not trigger within the observed path")


# %% [markdown]
# 将相同的入场价与 K 线分别输入三条独立规则。各规则的首次动作均保留库的成交价格约定及可读的触发原因。

# %%
timeline_rules = {
    "Stop loss 5%": StopLoss(pct=0.05),
    "Trailing stop 3%": TrailingStop(pct=0.03),
    "Take profit 15%": TakeProfit(pct=0.15),
}
trigger_results = pl.DataFrame(
    [first_trigger(spy, rule_name, rule) for rule_name, rule in timeline_rules.items()]
).sort("timestamp")
trigger_results

# %% [markdown]
# 图上的触发标记使用成交价，折线则显示每日收盘价。各规则共用日期轴，避免在时间相近的下跌触发点上叠放说明文字。

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spy["timestamp"].to_list(),
        y=spy["close"].to_list(),
        name="SPY close",
        line=dict(color=COLORS["neutral"], width=2),
    )
)
for result, color in zip(
    trigger_results.iter_rows(named=True),
    ml4t_palette(trigger_results.height, categorical=True),
    strict=True,
):
    fig.add_trace(
        go.Scatter(
            x=[result["timestamp"]],
            y=[result["fill_price"]],
            mode="markers",
            name=result["rule"],
            marker=dict(color=color, size=11, line=dict(color=COLORS["bg_light"], width=1)),
            hovertemplate=(
                f"{result['rule']}<br>%{{x|%Y-%m-%d}}<br>Fill $%{{y:.2f}}<extra></extra>"
            ),
        )
    )
# 显示文字：日期
# 显示文字：SPY 价格（美元）
# 显示文字：首次动作
fig.update_layout(
    title=(
        "SPY Trigger Dates Differ Across Exit Rules"
        "<br><sup>Long entry after the first 2020 close; default stop-price fills</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="SPY price ($)",
    height=430,
    legend_title_text="First action",
)
# 显示文字：在同一条价格路径上用标记注明规则链中每条规则会在哪里触发，便于观察触发顺序。
show_plotly_with_alt(
    fig,
    "A price path with markers showing where each rule in the chain would have triggered, so the order in which they fire is visible against the same series.",
)

# %% [markdown]
# <a id="rule-priority-across-position-states"></a>
#
# ### 不同头寸状态下的规则优先级
#
# 使用仅含收盘数据的网格，单独检验组合规则的行为。持有 20 根 K 线的时间退出规则与价格规则同时满足时，`RuleChain` 返回两者中声明顺序较早的规则。

# %%
return_grid = np.arange(-10, 16, 1)
bars_grid = np.arange(0, 31, 2)
exit_chain = RuleChain([StopLoss(pct=0.05), TakeProfit(pct=0.10), TimeExit(max_bars=20)])
exit_code = {"HOLD": 0, "stop_loss": 1, "take_profit": 2, "time_exit": 3}
exit_surface = np.zeros((len(bars_grid), len(return_grid)), dtype=int)

for row_idx, bars_held in enumerate(bars_grid):
    for col_idx, return_pct in enumerate(return_grid):
        state = create_position_state(
            entry_price=100.0,
            current_price=100.0 * (1 + return_pct / 100),
            bars_held=int(bars_held),
        )
        action = exit_chain.evaluate(state)
        reason_key = next((key for key in exit_code if action.reason.startswith(key)), "HOLD")
        exit_surface[row_idx, col_idx] = exit_code[reason_key]

# %% [markdown]
# 分类图将 `HOLD`、入场止损、盈利目标及到期退出分开。颜色表示动作类别。

# %%
exit_colors = [
    COLORS["silver_muted"],
    COLORS["negative"],
    COLORS["positive"],
    COLORS["amber"],
]
exit_scale = [
    [0.0, exit_colors[0]],
    [1 / 6, exit_colors[0]],
    [1 / 6, exit_colors[1]],
    [0.5, exit_colors[1]],
    [0.5, exit_colors[2]],
    [5 / 6, exit_colors[2]],
    [5 / 6, exit_colors[3]],
    [1.0, exit_colors[3]],
]

# %% [markdown]
# 色条直接标出各个动作的名称，读者无须自行解释分类编码。

# %%
fig = go.Figure(
    go.Heatmap(
        x=return_grid,
        y=bars_grid,
        z=exit_surface,
        zmin=0,
        zmax=3,
        colorscale=exit_scale,
        colorbar=dict(
            title="First action",
            tickmode="array",
            tickvals=[0, 1, 2, 3],
            ticktext=["HOLD", "STOP", "PROFIT", "TIME"],
        ),
        hovertemplate="Return %{x}%<br>Bars %{y}<br>Action code %{z}<extra></extra>",
    )
)
# 显示文字：相对入场价的收益率（%）
# 显示文字：已持有的 K 线数
fig.update_layout(
    title=(
        "Rule Priority Resolves Overlapping Exit Conditions"
        "<br><sup>Close-only state grid; stop loss precedes take profit and time exit</sup>"
    ),
    xaxis_title="Return from entry (%)",
    yaxis_title="Bars held",
    height=430,
)
# 显示文字：头寸状态网格图按各条规则返回的动作着色，可看出在规则链指定的优先级下，状态空间的每个区域由哪条规则决定。
show_plotly_with_alt(
    fig,
    "A grid of position states by rule, coloured by the action each rule returns, showing which rule claims each region of the state space under the chain's priority order.",
)

# %% [markdown]
# <a id="portfolio-escalation-surface"></a>
#
# ### 组合风险处置升级图
#
# 组合状态图将两项独立检查合并，不虚构已实现收益。每个网格都构造一个 `PortfolioState`，调用两条限额规则；如果两者均被突破，就报告更严厉的处置动作。

# %%
drawdown_grid = np.arange(0, 26, 2.5)
daily_loss_grid = np.arange(0, 4.1, 0.5)
portfolio_surface = np.zeros((len(drawdown_grid), len(daily_loss_grid)), dtype=int)

for row_idx, drawdown_pct in enumerate(drawdown_grid):
    for col_idx, daily_loss_pct in enumerate(daily_loss_grid):
        equity = 100000 * (1 - drawdown_pct / 100)
        state = create_portfolio_state(
            equity=equity,
            high_water_mark=100000,
            daily_pnl=-equity * daily_loss_pct / 100,
            num_positions=0,
            positions={},
        )
        actions = {
            result.action
            for result in (dd_limit.check(state), daily_limit.check(state))
            if result.breached
        }
        portfolio_surface[row_idx, col_idx] = (
            2 if "liquidate" in actions else 1 if "warn" in actions else 0
        )

# %% [markdown]
# 图中的边界直接来自各限额类所规定的阈值。对于设有两档的限额，在一个配置水平上警告，在另一个水平上清仓；每日损失限额则没有警告区，一旦触发便直接升级至清仓。

# %%
portfolio_colors = [COLORS["silver_muted"], COLORS["amber"], COLORS["negative"]]
portfolio_scale = [
    [0.0, portfolio_colors[0]],
    [0.25, portfolio_colors[0]],
    [0.25, portfolio_colors[1]],
    [0.75, portfolio_colors[1]],
    [0.75, portfolio_colors[2]],
    [1.0, portfolio_colors[2]],
]
fig = go.Figure(
    go.Heatmap(
        x=daily_loss_grid,
        y=drawdown_grid,
        z=portfolio_surface,
        zmin=0,
        zmax=2,
        colorscale=portfolio_scale,
        colorbar=dict(
            title="Action",
            tickmode="array",
            tickvals=[0, 1, 2],
            ticktext=["OK", "WARN", "LIQUIDATE"],
        ),
        hovertemplate="Daily loss %{x}%<br>Drawdown %{y}%<extra></extra>",
    )
)
# 显示文字：每日损失（占当前权益的百分比）
# 显示文字：相对历史高水位的回撤（%）
fig.update_layout(
    title=(
        "Drawdown and Daily-Loss Limits Form an Escalation Surface"
        "<br><sup>MaxDrawdownLimit(20%, warn 15%) and DailyLossLimit(2%)</sup>"
    ),
    xaxis_title="Daily loss (% of current equity)",
    yaxis_title="Drawdown from high-water mark (%)",
    height=430,
)
# 显示文字：组合状态图将限额结果划为三个区间：无动作、警告与清仓。只有明确定义警告阈值的限额才会显示警告区。
show_plotly_with_alt(
    fig,
    "A surface of portfolio state by limit outcome in three bands - no action, warn, and liquidate - with the warning band visible only for the limits that define one.",
)

# %% [markdown]
# <a id="6-demonstrated-api-coverage"></a>
#
# ## 6. 本例演示的 API
#
# 此处仅汇总上文真正使用过的类。数量根据名称列表直接计算，确保与展示的清单一致。

# %%
demonstrated_api = {
    "Position rules": (
        "StopLoss",
        "TakeProfit",
        "TimeExit",
        "TrailingStop",
        "TighteningTrailingStop",
        "ScaledExit",
    ),
    "Composition patterns": ("RuleChain", "AllOf", "AnyOf"),
    "Portfolio limits": (
        "MaxDrawdownLimit",
        "DailyLossLimit",
        "MaxPositionsLimit",
        "GrossExposureLimit",
        "NetExposureLimit",
    ),
}
library_coverage = pl.DataFrame(
    {
        "category": list(demonstrated_api),
        "count": [len(names) for names in demonstrated_api.values()],
        "examples": [", ".join(names) for names in demonstrated_api.values()],
    }
)
library_coverage

# %% [markdown]
# **与书中各节的联系**：
#
# - 第 19.4 节以 `StopLoss`、`TrailingStop` 及 `TighteningTrailingStop` 为例管理回撤与恢复。
# - 第 19.7 节使用 `RuleChain` 说明自适应控制。
# - 第 19.8 节使用 `MaxDrawdownLimit`、`DailyLossLimit` 说明紧急停机机制。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **退出规则与组合限额各管一层，无法相互替代。** 头寸规则观察一笔交易并决定是否平仓；组合限额观察全部持仓，决定是否还应继续交易。即便每个头寸单独看都正常，整个组合也可能已超过回撤限额；反过来，组合状态正常也不代表每个头寸都应保留。
#
# 2. **规则链中的先后顺序体现风险政策。** 第一条触发的规则决定结果。如果先检查止盈，再检查止损，那么一根同时触及两者的 K 线就会被记为盈利退出。应像 `02_exit_strategies` 那样，有意识地选定并公开这个顺序。
#
# 3. **弄清哪些规则保存状态。** 大部分规则每根 K 线都会重新评估头寸。分批退出规则会记住哪些目标已经触发；若让多个头寸复用同一实例，第二个及之后的头寸就会在没有提示的情况下跳过某些目标。
#
# 4. **检查各规则在当前 K 线上有权看到什么。** 如果移动止损规则先用当前 K 线的最高价更新高水位，再据此检查同一根 K 线，就使用了订单在当时尚未掌握的信息。这里默认只用已完成 K 线的高水位。
#
# 5. **区分总敞口与净敞口，并同时设限。** 总敞口按头寸绝对值求和，净敞口则保留符号。市场中性组合的净敞口可以接近零，总敞口却很大；如果组合不断提高杠杆，只有总敞口限额能识别这种情况。
#
# 6. **限额类只负责执行阈值。** 阈值本身来自风险授权；通知谁、谁有权覆盖决定、恢复交易须满足哪些条件，都需要在库之外制定。这些程序决定紧急停机机制能否真正使用。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 这里的每个例子都是对构造状态的评估，没有进行策略回测。它们显示规则何时触发，没有度量应用这些规则会赚多少钱或付出多少成本，也未判断触发得是否合适。
# - 头寸状态由手工构造，使其分别落在阈值两侧。这适合演示规则行为，却无法判断真实价格路径有多经常达到这些状态。
# - 退出时没有收取成本，而规则间的主要差异正是平仓频率，这恰好决定了成本的影响。
# - 组合限额只对一个账户快照执行检查，没有输入连续的状态序列，因此未检验限额突破、暂停交易之后会发生什么。
#
# API 参考资料：`ml4t.backtest.risk`。
#
# **下一步**：[系统化扫描风险参数 `11_systematic_risk_sweep`](11_systematic_risk_sweep.ipynb) 将这些头寸规则应用于多组阈值，并解读相应的结果图。
