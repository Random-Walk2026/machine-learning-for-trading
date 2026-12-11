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
# <a id="the-cost-cliff-intraday-strategy-reality-check"></a>
#
# # 成本悬崖：检验日内策略的现实可行性
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本展示交易成本如何压垮日内策略。即使毛夏普比率很高，一旦按换手规模扣除明确列出的各项执行成本，策略也可能亏损或只剩微利。
#
# **核心认识**：“成本悬崖”指执行成本恰好耗尽毛收益时的换手水平。成本须按实际交易的名义金额计算，因此衡量交易活跃度应使用相对于组合净资产（NAV）的换手率，单凭交易笔数不足以衡量成本。
#
# **为什么值得关注**
#
# - 日内策略是否可行，取决于实际执行时能够实现的成本水平。
# - 应区分成本假设和市场实测输入。
# - 对同一假设毛收益，采用不同的执行成本组合，策略可能可行，也可能失效。
#
# **学习目标**
#
# - 量化各项日内执行成本造成的毛表现与净表现之差。
# - 对同一策略配置，比较直接跨价差成交、管理订单执行以争取较优成交价（worked-order execution）和被动成交三种执行假设。
# - 估计目标净夏普比率所隐含的换手上限。
# - 用成本悬崖对有关日内策略的论断进行可用于发表的合理性检验。
#
# **书中位置：**第 18 章第 18.8 节（设计实用的交易成本约束）。
#
# **预备知识：**关于如何为价差选取现实依据，见 [`02_spread_estimation`](02_spread_estimation.ipynb)。关于较低频交易的成本约束思路，见 [`09_frequency_tradeoff`](09_frequency_tradeoff.ipynb)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 成本悬崖：分析日内策略夏普比率的急剧下滑与盈亏平衡换手率。
"""The Cost Cliff - Intraday Sharpe collapse and break-even turnover analysis."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

import utils  # noqa: F401
from data import load_nasdaq100_bars
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 各情景以零售交易跨价差成交时支付的半价差为基准。该数值依据下方设定窗口内 AlgoSeek 纳斯达克 100 成分股分钟行情中的真实报价计算。

# %% tags=["parameters"]
SPREAD_START_DATE = "2021-12-01"
SPREAD_END_DATE = "2021-12-31"

# %% [markdown]
# <a id="1-anchoring-the-spread-to-real-nasdaq-100-quotes"></a>
#
# ## 1. 用纳斯达克 100 成分股真实报价确定价差基准
#
# 只有以真实价差为依据，成本悬崖才可信。这里读取 AlgoSeek 的纳斯达克 100 成分股分钟行情，计算各区间的相对报价价差，再考察各只股票成交量加权价差的**横截面**分布。对交易整个指数的策略，合适的基准是处于中位数的股票，流动性最强的超大盘股缺乏代表性。


# %%
def measure_nasdaq100_spreads(start_date: str, end_date: str) -> pl.DataFrame:
    # 中文说明
    # 计算常规交易时段各标的成交量加权的相对报价价差（基点）。
    """Per-symbol volume-weighted relative quoted spread (bps) over the regular session."""
    return (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .select("symbol", "timestamp", "volume", "close_bid_price", "close_ask_price")
        .filter(
            (pl.col("close_bid_price") > 0)
            & (pl.col("close_ask_price") >= pl.col("close_bid_price"))
            & (pl.col("volume") > 0)
        )
        .with_columns(
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32),
            rel_spread_bps=(
                (pl.col("close_ask_price") - pl.col("close_bid_price"))
                / ((pl.col("close_ask_price") + pl.col("close_bid_price")) / 2)
                * 1e4
            ),
        )
        .filter((pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960))
        .group_by("symbol")
        .agg(
            vw_rel_spread_bps=(pl.col("rel_spread_bps") * pl.col("volume")).sum()
            / pl.col("volume").sum()
        )
        .sort("vw_rel_spread_bps")
        .collect()
    )


# %% [markdown]
# <a id="measure-the-empirical-spread-anchor"></a>
#
# ### 测量用作基准的实际价差

# %%
spread_df = measure_nasdaq100_spreads(SPREAD_START_DATE, SPREAD_END_DATE)
if spread_df.is_empty():
    raise ValueError("no valid NASDAQ-100 spread observations were available")
median_rel_spread_bps = float(spread_df["vw_rel_spread_bps"].median())
if not math.isfinite(median_rel_spread_bps) or median_rel_spread_bps <= 0:
    raise ValueError("the measured median relative spread must be finite and positive")
# 一次跨价差成交的成本是报价价差的一半。
MEASURED_HALF_SPREAD_BPS = median_rel_spread_bps / 2.0

# 显示文字：纳入测量的纳斯达克 100 成分股数量：`{spread_df.height}`
print(f"NASDAQ-100 symbols measured: {spread_df.height}")
# 显示文字：各标的相对价差的中位数：`{median_rel_spread_bps:.2f}` 个基点
print(f"Median per-symbol relative spread: {median_rel_spread_bps:.2f} bps")
# 显示文字：实测半价差（跨价差成交成本）：`{MEASURED_HALF_SPREAD_BPS:.2f}` 个基点
print(f"Measured half-spread (cost to cross): {MEASURED_HALF_SPREAD_BPS:.2f} bps")
# 显示文字：流动性最高的标的：`{spread_df['vw_rel_spread_bps'][0]:.2f}` 个基点
print(f"Most liquid name:  {spread_df['vw_rel_spread_bps'][0]:.2f} bps")
# 显示文字：流动性最低的标的：`{spread_df['vw_rel_spread_bps'][-1]:.2f}` 个基点
print(f"Least liquid name: {spread_df['vw_rel_spread_bps'][-1]:.2f} bps")

# %% [markdown]
# <a id="inspect-the-cross-sectional-distribution"></a>
#
# ### 检查横截面分布

# %%
fig = go.Figure()
fig.add_histogram(
    x=spread_df["vw_rel_spread_bps"].to_list(), nbinsx=30, marker_color=COLORS["blue"]
)
fig.add_vline(
    x=median_rel_spread_bps,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"Median {median_rel_spread_bps:.1f} bps",
)
# 显示文字：纳斯达克 100 各标的的相对价差
# 显示文字：相对价差（基点）
# 显示文字：标的数量
fig.update_layout(
    title="Relative spread across the NASDAQ-100 symbols",
    xaxis_title="Relative spread (bps)",
    yaxis_title="Number of symbols",
    height=380,
)
# 显示文字：直方图展示成交量加权相对价差，每只指数成分股对应一个观测值，纵轴表示数量。分布右偏：大部分标的集中在左边价差较窄的区间，少数标的形成稀疏的右尾，一直延伸到中位数的约三倍。一条带数值标注的垂直虚线标出中位数。
show_plotly_with_alt(
    fig,
    "A histogram of volume-weighted relative spread, one observation per index member, counts "
    "on the vertical axis. The distribution is right-skewed: most symbols fall in the "
    "narrow-spread bars on the left, and a thin tail of individual symbols runs out to roughly "
    "three times the median. A dashed vertical line marks the median and is labelled with it.",
)

# %% [markdown]
# **观察结果**：横截面分布说明，交易广泛股票池的策略若只用超大盘股报价估算执行成本，基准就没有代表性。下文采用各标的价差的中位数作为实测的跨价差成本输入。按成交量加权的估计特别适合交易参与程度随市场成交量变化的情形。样本只包括授权数据在所选窗口中出现的标的；本笔记本没有声称使用逐时点有效的指数成分，也未据此对收益筛选作出断言。

# %% [markdown]
# <a id="2-intraday-cost-components"></a>
#
# ## 2. 日内成本构成
#
# 日内交易在多个环节产生成本。价差项取上文实测的半价差，在此之上加入机构交易情景所假设的市场冲击、滑点和费用。


# %%
@dataclass
class IntradayCostStack:
    # 中文说明
    # 示例执行成本，按每一侧交易名义金额的基点数计。
    """Illustrative execution costs in bps of traded notional, per side."""

    spread_half: float = 3.0
    market_impact: float = 2.0
    slippage: float = 1.5
    commission: float = 0.5
    exchange_fee: float = 0.3
    clearing_fee: float = 0.1

    @property
    def one_way_bps(self) -> float:
        # 中文说明
        # 单向总成本，按交易名义金额的基点数计。
        """Total one-way cost in bps of traded notional."""
        return (
            self.spread_half
            + self.market_impact
            + self.slippage
            + self.commission
            + self.exchange_fee
            + self.clearing_fee
        )

    @property
    def round_trip_bps(self) -> float:
        # 中文说明
        # 往返总成本，按往返交易名义金额的基点数计。
        """Total round-trip cost in bps of round-trip notional."""
        return 2 * self.one_way_bps


# %% [markdown]
# <a id="cost-scenario-presets"></a>
#
# ### 预设成本情景
#
# 只有直接跨价差成交所用的价差来自实测。通过管理订单执行来争取较优成交价时所支付的价差比例、被动成交的价差成本，以及市场冲击、滑点和费用，均为示例假设。这些假设用于单独考察结果对执行质量的敏感性，并不代表对某家经纪商、某家机构或某种高频交易策略的成本估计。

# %%
CROSSING = IntradayCostStack(
    spread_half=MEASURED_HALF_SPREAD_BPS,  # 跨价差成交，支付完整的实测半价差
    market_impact=3.0,
    slippage=2.0,
    commission=0.0,  # 零佣金经纪商
    exchange_fee=0.3,
    clearing_fee=0.1,
)

WORKED_ORDER = IntradayCostStack(
    spread_half=0.375 * MEASURED_HALF_SPREAD_BPS,  # 通过管理订单执行争取较优成交价，只跨过部分价差
    market_impact=2.5,
    slippage=1.0,
    commission=0.3,
    exchange_fee=0.2,
    clearing_fee=0.05,
)

PASSIVE_LOW_COST = IntradayCostStack(
    spread_half=0.0,  # 假设能被动成交，并且没有逆向选择导致的价差拖累
    market_impact=0.5,
    slippage=0.2,
    commission=0.05,
    exchange_fee=-0.2,  # 示例挂单流动性返佣
    clearing_fee=0.02,
)

# %% [markdown]
# <a id="compare-scenario-inputs"></a>
#
# ### 比较各情景的输入

# %%
# 显示文字：日内成本比较（基点）：
print("Intraday Cost Comparison (bps):")
cost_rows = []
for component in [
    "spread_half",
    "market_impact",
    "slippage",
    "commission",
    "exchange_fee",
    "clearing_fee",
]:
    cost_rows.append(
        {
            "Component": component,
            "Crossing": getattr(CROSSING, component),
            "Worked order": getattr(WORKED_ORDER, component),
            "Passive low-cost": getattr(PASSIVE_LOW_COST, component),
        }
    )
cost_rows.append(
    {
        "Component": "TOTAL (one-way)",
        "Crossing": CROSSING.one_way_bps,
        "Worked order": WORKED_ORDER.one_way_bps,
        "Passive low-cost": PASSIVE_LOW_COST.one_way_bps,
    }
)
cost_rows.append(
    {
        "Component": "TOTAL (round-trip)",
        "Crossing": CROSSING.round_trip_bps,
        "Worked order": WORKED_ORDER.round_trip_bps,
        "Passive low-cost": PASSIVE_LOW_COST.round_trip_bps,
    }
)
pl.DataFrame(cost_rows)

# %% [markdown]
# **观察结果**：往返成本组合确定了基本门槛。跨价差成交情景在计入阿尔法之前，就已经落后数个基点。其余两组较低成本属于敏感性情景，部署前必须对照真实执行流程验证其假设。

# %% [markdown]
# <a id="3-hypothetical-intraday-strategy-profiles"></a>
#
# ## 3. 假设的日内策略配置
#
# 这些配置有意采用假设值，指定毛夏普比率、年波动率，以及按组合净资产计的往返换手率。这里没有拟合或测试任何信号。每日往返换手率以净资产的倍数衡量当日开仓又平仓的名义金额，无论这些交易分成多少笔子单执行。


# %%
class IntradayStrategy(NamedTuple):
    # 中文说明
    # 假设的毛表现与组合换手参数。
    """Hypothetical gross performance and portfolio-turnover assumptions."""

    name: str
    gross_sharpe: float  # 毛夏普比率
    annual_vol: float  # 年波动率
    round_trip_nav_turnover_per_day: float


HIGH_TURNOVER = IntradayStrategy(
    name="High turnover",
    gross_sharpe=2.5,
    annual_vol=0.20,
    round_trip_nav_turnover_per_day=1.0,
)

MODERATE_TURNOVER = IntradayStrategy(
    name="Moderate turnover",
    gross_sharpe=2.0,
    annual_vol=0.15,
    round_trip_nav_turnover_per_day=0.4,
)

LOW_TURNOVER = IntradayStrategy(
    name="Low turnover",
    gross_sharpe=1.5,
    annual_vol=0.12,
    round_trip_nav_turnover_per_day=0.1,
)


# %% [markdown]
# <a id="net-performance-calculator"></a>
#
# ### 净表现计算器
#
# 以 $\tau$ 表示每日按净资产计的往返换手率，$c_{rt}$ 为以基点计的往返执行成本，$S_g$ 为毛夏普比率，$\sigma$ 为年波动率。若一年有 $D$ 个交易日，且成本拖累是确定性的，则：
#
# $$C_{ann} = D\tau\frac{c_{rt}}{10^4}, \qquad
# S_n = \frac{S_g\sigma - C_{ann}}{\sigma}.$$
#
# 这种近似会改变年收益，却让年波动率保持不变。


# %%
def calculate_intraday_net_performance(
    strategy: IntradayStrategy,
    costs: IntradayCostStack,
    trading_days: int = 252,
) -> dict[str, float | str]:
    # 中文说明
    # 将确定性的执行成本拖累计入假设毛表现。
    """Apply deterministic execution-cost drag to a hypothetical gross profile."""
    if strategy.annual_vol <= 0:
        raise ValueError("annual_vol must be positive")
    if strategy.round_trip_nav_turnover_per_day < 0:
        raise ValueError("round-trip NAV turnover cannot be negative")
    if trading_days <= 0:
        raise ValueError("trading_days must be positive")

    gross_return = strategy.gross_sharpe * strategy.annual_vol
    annual_round_trip_nav_turnover = strategy.round_trip_nav_turnover_per_day * trading_days

    annual_cost_bps = annual_round_trip_nav_turnover * costs.round_trip_bps
    annual_cost = annual_cost_bps / 10000
    net_return = gross_return - annual_cost

    net_sharpe = net_return / strategy.annual_vol

    return {
        "strategy": strategy.name,
        "gross_sharpe": strategy.gross_sharpe,
        "gross_return": gross_return,
        "daily_round_trip_nav_turnover": strategy.round_trip_nav_turnover_per_day,
        "annual_round_trip_nav_turnover": annual_round_trip_nav_turnover,
        "round_trip_cost_bps": costs.round_trip_bps,
        "annual_cost_bps": annual_cost_bps,
        "annual_cost": annual_cost,
        "net_return": net_return,
        "net_sharpe": net_sharpe,
    }


# %% [markdown]
# <a id="4-the-cost-cliff-demonstration"></a>
#
# ## 4. 演示成本悬崖
#
# 现在将每一套示例执行成本施加于每一种假设策略配置。计算将成本视为对收益的确定性扣减，并固定年波动率。它没有计入融资、税收、被动订单未能成交的风险以及实际冲击的不确定性，因此属于敏感性分析，不能用作回测或容量估计。

# %%
strategies = [HIGH_TURNOVER, MODERATE_TURNOVER, LOW_TURNOVER]
cost_scenarios = [
    ("Crossing", CROSSING),
    ("Worked order", WORKED_ORDER),
    ("Passive low-cost", PASSIVE_LOW_COST),
]

results = []
for strategy in strategies:
    for cost_name, costs in cost_scenarios:
        perf = calculate_intraday_net_performance(strategy, costs)
        perf["cost_type"] = cost_name
        results.append(perf)

results_df = pl.DataFrame(results)

# %% [markdown]
# <a id="5-visualizing-the-cost-cliff"></a>
#
# ## 5. 绘制成本悬崖

# %%
colors = {
    "Crossing": COLORS["negative"],
    "Worked order": COLORS["amber"],
    "Passive low-cost": COLORS["positive"],
}
patterns = {"Crossing": "/", "Worked order": "x", "Passive low-cost": "."}
fig = go.Figure()
x_labels = [strategy.name for strategy in strategies]
fig.add_trace(
    go.Bar(
        x=x_labels,
        y=[strategy.gross_sharpe for strategy in strategies],
        name="Gross Sharpe",
        marker_color=COLORS["blue"],
        text=[f"{strategy.gross_sharpe:.2f}" for strategy in strategies],
        textposition="outside",
    )
)

for cost_name, _costs in cost_scenarios:
    subset = results_df.filter(pl.col("cost_type") == cost_name)
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=subset["net_sharpe"].to_list(),
            name=cost_name,
            marker_color=colors[cost_name],
            marker_pattern_shape=patterns[cost_name],
            text=[f"{value:.2f}" for value in subset["net_sharpe"]],
            textposition="outside",
        )
    )

# %% [markdown]
# <a id="add-the-scenario-threshold"></a>
#
# ### 添加情景门槛

# %%
fig.add_hline(
    y=0.5,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="Scenario threshold",
    annotation_position="top left",
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"])
# 显示文字：各成本结构与换手配置的毛夏普比率和净夏普比率
# 显示文字：夏普比率
# 显示文字：假设策略配置
fig.update_layout(
    title="Gross and net Sharpe by cost structure and turnover profile",
    yaxis_title="Sharpe Ratio",
    xaxis_title="Hypothetical strategy profile",
    barmode="group",
    height=450,
    showlegend=True,
)

# 显示文字：分组柱展示夏普比率，每组对应一种换手配置，包含毛夏普比率及三种成本结构下的净夏普比率，各柱均标注数值。每组中，毛值柱最高，跨价差成交柱最低，三根净值柱中以低成本被动成交最高。从高换手组到低换手组，净值柱之间的差距迅速缩小，低换手组的三根净值柱都接近毛值柱。水平虚线标示情景门槛，只有高换手组的跨价差成交柱跌破它。
show_plotly_with_alt(
    fig,
    "Grouped bars of Sharpe ratio, one group per turnover profile, each holding the gross Sharpe "
    "and the net Sharpe under three cost structures, every bar labelled with its value. The gross "
    "bar is the tallest in every group and the crossing bar the shortest, with passive low-cost "
    "the tallest of the three net bars. The spread between the net bars narrows sharply from the "
    "high-turnover group to the low-turnover one, where all three land close to the gross bar. A "
    "dashed horizontal line marks the scenario threshold, and the high-turnover crossing bar is "
    "the only one that falls below it.",
)

# %% [markdown]
# <a id="quantitative-reading"></a>
#
# ### 数值解读

# %%
high_crossing = results_df.filter(
    (pl.col("strategy") == HIGH_TURNOVER.name) & (pl.col("cost_type") == "Crossing")
).row(0, named=True)
# 显示文字：**观察结果**：在高换手配置中，跨价差成交的成本组合使夏普比率从 **`{HIGH_TURNOVER.gross_sharpe:.2f}`** 降到 **`{high_crossing['net_sharpe']:.2f}`**，每年的成本拖累相当于**净资产的 `{high_crossing['annual_cost']:.1%}`**。
display(
    Markdown(
        f"**Finding**: for the high-turnover profile, the crossing stack reduces "
        f"Sharpe from **{HIGH_TURNOVER.gross_sharpe:.2f}** to "
        f"**{high_crossing['net_sharpe']:.2f}**, with annual cost drag of "
        f"**{high_crossing['annual_cost']:.1%} of NAV**."
    )
)

# %% [markdown]
# 这项比较单独考察成本假设的影响。它并未证实该策略实际能够被动成交，或能够采用管理订单执行以争取较优成交价的方式。

# %% [markdown]
# <a id="6-annual-cost-as-percentage-of-gross-return"></a>
#
# ## 6. 年度成本占毛收益的百分比

# %% [markdown]
# 在波动率固定的近似下，下面的比值也等于夏普比率下降的百分比，因此另绘一张夏普比率降幅图只会重复同样的信息。

# %%
cost_share_df = results_df.with_columns(
    (pl.col("annual_cost") / pl.col("gross_return") * 100).alias("cost_pct_gross")
)

# %% [markdown]
# <a id="compare-return-budget-consumption"></a>
#
# ### 比较收益预算被消耗的比例

# %%
fig = go.Figure()

strategy_colors = {
    "High turnover": COLORS["negative"],
    "Moderate turnover": COLORS["amber"],
    "Low turnover": COLORS["blue"],
}
strategy_patterns = {"High turnover": "/", "Moderate turnover": "x", "Low turnover": "."}

for strategy in strategies:
    subset = cost_share_df.filter(pl.col("strategy") == strategy.name)

    fig.add_trace(
        go.Bar(
            x=subset["cost_type"].to_list(),
            y=subset["cost_pct_gross"].to_list(),
            name=strategy.name,
            marker_color=strategy_colors[strategy.name],
            marker_pattern_shape=strategy_patterns[strategy.name],
            text=[f"{value:.0f}%" for value in subset["cost_pct_gross"]],
            textposition="outside",
        )
    )

fig.add_hline(
    y=100,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="100% = gross return consumed",
)

# 显示文字：各成本结构下年度成本占毛收益的比例
# 显示文字：成本占毛收益的百分比
# 显示文字：成本结构
fig.update_layout(
    title="Annual cost as a share of gross return, by cost structure",
    yaxis_title="Cost as % of Gross Return",
    xaxis_title="Cost Structure",
    barmode="group",
    height=400,
)

# 显示文字：分组柱展示年度成本占毛收益的比例。每组对应一种成本结构，每根柱对应一种换手配置，均有数值标注。各组内的柱从高换手到低换手依次变矮。跨价差成交组比其他组高出许多，其中高换手柱几乎触及代表全部毛收益的虚线；低成本被动成交组的柱仅略高于横轴。
show_plotly_with_alt(
    fig,
    "Grouped bars of annual cost as a share of gross return, one group per cost structure and "
    "one bar per turnover profile, every bar labelled. Within each group the bars fall from high "
    "to low turnover. The crossing group is by far the tallest and its high-turnover bar nearly "
    "reaches the dashed line marking the whole of gross return; the passive low-cost group is "
    "barely off the axis.",
)

# %% [markdown]
# **观察结果**：检验有关日内策略的论断时，最直观的办法是看成本占毛收益的份额。一旦年度成本接近全部毛收益，策略就没有余量去承受模型误差、滑点估算偏差或实盘表现退化。

# %% [markdown]
# <a id="7-break-even-turnover-analysis"></a>
#
# ## 7. 盈亏平衡换手率分析


# %%
def calculate_break_even_turnover(
    target_net_sharpe: float,
    gross_sharpe: float,
    annual_vol: float,
    costs: IntradayCostStack,
    trading_days: int = 252,
) -> float:
    # 中文说明
    # 计算给定目标净夏普比率时允许的最大每日往返净资产换手率。
    """Maximum daily round-trip NAV turnover for a target net Sharpe."""
    if annual_vol <= 0:
        raise ValueError("annual_vol must be positive")
    if trading_days <= 0:
        raise ValueError("trading_days must be positive")

    gross_return = gross_sharpe * annual_vol
    target_net_return = target_net_sharpe * annual_vol
    max_annual_cost = max(0.0, gross_return - target_net_return)

    round_trip_cost = costs.round_trip_bps / 10000

    if round_trip_cost <= 0:
        return math.inf if max_annual_cost > 0 else 0.0

    max_annual_turnover = max_annual_cost / round_trip_cost
    return max_annual_turnover / trading_days


# %% [markdown]
# <a id="compute-the-turnover-ceilings"></a>
#
# ### 计算换手率上限

# %%
be_rows = []
for gs in [1.5, 2.0, 2.5, 3.0]:
    row = {"Gross Sharpe": gs}
    for cost_name, cost_obj in cost_scenarios:
        max_turnover = calculate_break_even_turnover(
            target_net_sharpe=0.5,
            gross_sharpe=gs,
            annual_vol=0.15,
            costs=cost_obj,
        )
        row[cost_name] = max_turnover
    be_rows.append(row)
break_even_df = pl.DataFrame(be_rows)

# %% [markdown]
# <a id="compare-the-cost-scenarios"></a>
#
# ### 比较成本情景
#
# 低成本情景允许的换手率远高于跨价差成交情景，因此纵轴使用对数刻度，使三条曲线都能清晰辨认。

# %%
line_dashes = {
    "Crossing": "solid",
    "Worked order": "dash",
    "Passive low-cost": "dot",
}
marker_symbols = {
    "Crossing": "circle",
    "Worked order": "square",
    "Passive low-cost": "diamond",
}

fig = go.Figure()
for cost_name, _cost_obj in cost_scenarios:
    values = break_even_df[cost_name].to_list()
    fig.add_trace(
        go.Scatter(
            x=break_even_df["Gross Sharpe"].to_list(),
            y=values,
            name=cost_name,
            mode="lines+markers+text",
            line=dict(color=colors[cost_name], dash=line_dashes[cost_name]),
            marker=dict(symbol=marker_symbols[cost_name], size=8),
            text=["", "", "", f"{values[-1]:.2f}"],
            textposition="top center",
        )
    )

# 显示文字：不同成本结构下，最大每日换手率随毛夏普比率的变化
# 显示文字：毛夏普比率
# 显示文字：每日往返净资产换手率上限（对数刻度）
fig.update_layout(
    title="Maximum daily turnover against gross Sharpe, by cost structure",
    xaxis_title="Gross Sharpe",
    yaxis_title="Maximum daily round-trip NAV turnover (log scale)",
    yaxis_type="log",
    height=430,
)
# 显示文字：三条上升曲线分别展示不同成本结构下，最高可持续每日换手率与毛夏普比率的关系。纵轴取对数，并在曲线右端标注数值。三条线没有交叉：在整个夏普比率范围内，低成本被动成交线都比跨价差成交线高一个数量级，分批执行订单的线居中。
show_plotly_with_alt(
    fig,
    "Three rising lines of maximum sustainable daily turnover against gross Sharpe, one per cost "
    "structure, on a logarithmic vertical axis with the right-hand endpoints labelled. The lines "
    "never cross: the passive low-cost line sits an order of magnitude above the crossing line "
    "across the whole Sharpe range, with the worked-order line between them.",
)

# %% [markdown]
# **解读**：盈亏平衡曲线将成本假设换算为组合换手率上限。如果不知道每笔交易的名义金额，单纯设定交易笔数上限就没有意义。

# %% [markdown]
# <a id="8-cost-structure-comparison"></a>
#
# ## 8. 成本结构比较

# %% [markdown]
# <a id="key-insights"></a>
#
# ### 主要认识
#
# 1. **高换手下跨价差成交十分脆弱。**计入价差、冲击和费用后，高换手配置可能跌破情景门槛。
# 2. **执行质量至关重要。**相对于跨价差成交，降低每单位交易名义金额的成本可以大幅扩大可行的换手容量。
# 3. **可行性门槛。**所选的净夏普比率门槛用于诊断该情景，不能当作普适的部署规则。
# 4. **回测为何高估日内优势。**过于乐观的滑点假设以及对价差、冲击建模不全，都可能掩盖真正的成本悬崖。
# 5. **实务规则。**在拟采用的净资产换手率下，如果保守的成本假设就会耗尽收益预算，应否决该日内策略提案。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **成本悬崖是由换手驱动的现象。**年化往返成本与组合净资产换手率成正比，未经金额尺度调整的交易笔数不能衡量这一关系。
# - **跨价差成交的要求最苛刻。**以实测的纳斯达克 100 成分股半价差中位数为基准时，跨价差成交成本组合带来的收益拖累最大。
# - **成本占毛收益的比例是最清晰的诊断指标。**如果年度成本已经超过毛收益，策略就没有余量去承受模型误差、实盘退化或滑点估算偏差。
# - **盈亏平衡换手率可以作为部署约束。**在目标净夏普比率下解出的每日往返净资产换手率上限，可以直接与拟议组合比较。
# - **实测值与假设值范围不同。**半价差由纳斯达克 100 成分股真实报价计算。市场冲击、滑点和费用采用示例假设，毛夏普比率与换手配置则是假设的敏感性情景。本笔记本没有估计订单流不平衡（OFI）信号，也未估计高频交易的实际成交。
#
# **下一步**：显式费用的分解见 [`12_commission_slippage_comparison`](12_commission_slippage_comparison.ipynb)。
#
# **书中位置**：第 18 章第 18.8 节讨论实用的成本约束。
