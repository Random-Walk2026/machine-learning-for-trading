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

# %% [markdown] tags=[]
# <a id="gross-vs-net-performance-analysis"></a>
#
# # 毛表现与净表现分析
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本提供描述性分析框架，用于在明确给定成本的情景中衡量毛表现（理论表现）与净表现之间的差距。
#
# **学习目标**
#
# - 理解从毛收益到净收益需要逐层计入的全部成本。
# - 将参数化成本应用于不同收益序列情景。
# - 在给定成本组合参数下计算净夏普比率。
# - 在同一成本组合下比较三种策略原型，每种原型都以真实 ETF 收益序列为基础。
#
# **书中位置：**第 18 章第 18.8 节（设计实用的交易成本约束）。
#
# **预备知识：**成本构成见 [`01_cost_taxonomy`](01_cost_taxonomy.ipynb)，如何由换手率推导盈亏平衡门槛见 [`09_frequency_tradeoff`](09_frequency_tradeoff.ipynb)。

# %% [markdown] tags=[]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %% tags=[]
# 中文说明
# 毛表现与净表现：在描述性情景中逐项核算成本。
"""Gross vs Net Performance - descriptive cost-stack scenario arithmetic."""

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 没有繁重计算，几秒钟即可运行完毕。为兼容 Papermill 保留此设置。
SEED = 42
# 三种原型均采用真实 ETF 日收益序列，彼此的配置差异只在换手、杠杆和空头头寸。
GROSS_START_DATE = "2021-01-01"
GROSS_END_DATE = "2023-12-31"

# %% tags=[]
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="2-the-cost-stack"></a>
#
# ## 2. 成本构成
#
# 从毛收益到净收益需要逐层扣除成本：
#
# ```
# Gross Strategy Return
#     - Bid-Ask Spread Costs
#     - Market Impact Costs
#     = Trading P&L
#     - Commission/Fees
#     - Financing Costs (margin interest, borrow costs)
#     = Net Trading P&L
#     - Fund Expenses (mgmt fee, admin)
#     = Investor Net Return
# ```
#
# <!-- ml4t-zh-fence:cceffe2bd793f341 -->
# **围栏内容（中文对照）**
#
# ```text
# 策略毛收益
#     减：买卖价差成本
#     减：市场冲击成本
#     等于交易损益；下一行再扣除佣金及其他费用
#     - Commission/Fees
#     减：融资成本（保证金融资利息、借券费）
#     等于交易净损益
#     减：基金运营费用（管理费、行政费）
#     等于投资者净收益
# ```
# <!-- /ml4t-zh-fence -->


# %% [markdown] tags=[]
# <a id="coststack-dataclass-fields"></a>
#
# ### CostStack 数据类的字段
#
# 这个数据类将交易、融资和基金运营费用的参数集中在一起，一个实例就包含了整本笔记本使用的全部摩擦项。


# %% tags=[]
@dataclass
class CostStack:
    spread_cost_bps: float = 2.0
    impact_cost_bps: float = 5.0
    commission_bps: float = 1.0
    exchange_fee_bps: float = 0.5
    margin_rate_annual: float = 0.05
    borrow_rate_annual: float = 0.01
    management_fee_annual: float = 0.02
    admin_fee_annual: float = 0.002

    def trading_cost_per_trade(self, trade_size_pct: float = 0.1) -> float:
        scaled_impact = self.impact_cost_bps * np.sqrt(trade_size_pct / 0.1)
        return self.spread_cost_bps + scaled_impact

    def annual_trading_cost(self, annual_turnover: float) -> float:
        cost_bps = self.trading_cost_per_trade()
        commission_bps = self.commission_bps + self.exchange_fee_bps
        total_bps = cost_bps + commission_bps
        return annual_turnover * 2 * (total_bps / 10000)

    def annual_financing_cost(
        self,
        gross_leverage: float = 1.0,
        short_pct: float = 0.0,
    ) -> float:
        margin_cost = max(0, gross_leverage - 1) * self.margin_rate_annual
        # 参数 ``short_pct`` 表示空头名义金额占总敞口的比例。
        short_notional = gross_leverage * short_pct
        borrow_cost = short_notional * self.borrow_rate_annual
        return margin_cost + borrow_cost

    def annual_expense_cost(self) -> float:
        return self.management_fee_annual + self.admin_fee_annual


# %% [markdown] tags=[]
# <a id="default-cost-stack-instance"></a>
#
# ### 默认成本组合实例

# %% tags=[]
# 默认成本组合
costs = CostStack()

# 显示文字：成本组合汇总：
print("Cost Stack Summary:")
# 显示文字：交易成本（每笔）：`{costs.trading_cost_per_trade():.1f}` 个基点
print(f"  Trading cost (per trade): {costs.trading_cost_per_trade():.1f} bps")
# 显示文字：佣金及费用：`{costs.commission_bps + costs.exchange_fee_bps:.1f}` 个基点
print(f"  Commission + fees: {costs.commission_bps + costs.exchange_fee_bps:.1f} bps")
# 显示文字：保证金融资利率：每年 `{costs.margin_rate_annual:.1%}`
print(f"  Margin interest: {costs.margin_rate_annual:.1%} p.a.")
# 显示文字：卖空借券费率：每年 `{costs.borrow_rate_annual:.1%}`
print(f"  Short borrow cost: {costs.borrow_rate_annual:.1%} p.a.")
# 显示文字：管理费率：每年 `{costs.management_fee_annual:.1%}`
print(f"  Management fee: {costs.management_fee_annual:.1%} p.a.")

# %% [markdown] tags=[]
# <a id="3-real-return-series-and-strategy-configurations"></a>
#
# ## 3. 真实收益序列与策略配置
#
# **范围**：本节运行三种策略*配置*：高换手 ETF、杠杆多空和低换手。三者均采用**真实 ETF 日收益序列**。固定成本组合、改变换手与杠杆，就能看出各项成本如何将毛表现变为净表现。毛收益序列是真实的（分别为 QQQ、金额中性的 QQQ–IWM 价差组合，以及 SPY）；换手和杠杆属于配置选择，不作为生成收益的假设。使用真实数据对 ETF 动量策略做完整回测，超出了本节描述性成本练习的范围。


# %% [markdown] tags=[]
# <a id="load-real-etf-return-series"></a>
#
# ### 加载真实 ETF 收益序列

# %% tags=[]
_panel = load_etfs(
    symbols=["SPY", "QQQ", "IWM"], start_date=GROSS_START_DATE, end_date=GROSS_END_DATE
)
_wide = (
    _panel.sort("symbol", "timestamp")
    .with_columns(r=pl.col("close").pct_change().over("symbol"))
    .pivot(values="r", index="timestamp", on="symbol")
    .sort("timestamp")
    .drop_nulls()
)
spy_ret = _wide["SPY"].to_numpy()
qqq_ret = _wide["QQQ"].to_numpy()
iwm_ret = _wide["IWM"].to_numpy()
ls_ret = qqq_ret - iwm_ret  # 金额中性的价差组合：做多 QQQ，做空 IWM
# 显示文字：已加载 SPY、QQQ 和 IWM 的 `{_wide.height}` 个日收益观测（`{GROSS_START_DATE}` 至 `{GROSS_END_DATE}`）
print(
    f"Loaded {_wide.height} daily returns ({GROSS_START_DATE}..{GROSS_END_DATE}) for SPY, QQQ, IWM"
)


# %% [markdown] tags=[]
# <a id="strategy-builder"></a>
#
# ### 构建策略配置
#
# 将真实毛收益序列与换手、杠杆和空头配置组合起来。每日单边换手率由给定的年换手率推算。


# %% tags=[]
def build_strategy(
    gross_returns: np.ndarray,
    annual_turnover: float,
    gross_leverage: float = 1.0,
    short_pct: float = 0.0,
    name: str = "Strategy",
) -> dict:
    # 中文说明
    # 将真实收益序列与换手、杠杆配置配对。
    """Pair a real return series with a turnover/leverage configuration."""
    daily_turnover = annual_turnover / 252
    return {
        "name": name,
        "gross_returns": gross_returns,
        "turnover": np.full(len(gross_returns), daily_turnover),
        "annual_turnover": annual_turnover,
        "gross_leverage": gross_leverage,
        "short_pct": short_pct,
    }


# %% tags=[]
# 三种描述性配置覆盖从低到高的换手与杠杆水平，每种都基于真实收益序列。

# 高换手 ETF 配置：QQQ，仅做多，不加杠杆，年换手 24 倍。
high_turnover_etf = build_strategy(
    qqq_ret,
    annual_turnover=24.0,  # 年换手 2400%
    gross_leverage=1.0,
    short_pct=0.0,
    name="High Turnover ETF (24x, Long-Only)",
)

# 杠杆多空情景：QQQ–IWM 价差组合，总敞口为净资产的 200%，空头占总敞口的 50%（相当于净资产的 100%），年换手 6 倍。
long_short = build_strategy(
    ls_ret,
    annual_turnover=6.0,  # 年换手 600%
    gross_leverage=2.0,  # 总敞口为净资产的 200%
    short_pct=0.5,
    name="Leveraged Long-Short (6x, 2x Gross)",
)

# 低换手 ETF 配置：SPY，仅做多，不加杠杆，年换手 1 倍。
value_strategy = build_strategy(
    spy_ret,
    annual_turnover=1.0,  # 年换手 100%
    gross_leverage=1.0,
    short_pct=0.0,
    name="Low Turnover (1x, Long-Only)",
)

strategies = [high_turnover_etf, long_short, value_strategy]

# %% [markdown] tags=[]
# <a id="4-apply-costs-and-compute-net-returns"></a>
#
# ## 4. 计入成本并计算净收益


# %% tags=[]
def apply_cost_stack(
    strategy: dict,
    costs: CostStack,
) -> dict:
    # 中文说明
    # 扣除全部成本以得到净收益。
    """Apply full cost stack to get net returns."""
    gross_returns = strategy["gross_returns"]
    turnover = strategy["turnover"]

    # 每日交易成本
    trading_cost_bps = costs.trading_cost_per_trade()
    commission_bps = costs.commission_bps + costs.exchange_fee_bps
    daily_trading_cost = turnover * 2 * ((trading_cost_bps + commission_bps) / 10000)

    # 每日融资成本
    financing_annual = costs.annual_financing_cost(
        strategy["gross_leverage"], strategy["short_pct"]
    )
    daily_financing = financing_annual / 252

    # 每日基金运营费用
    expense_annual = costs.annual_expense_cost()
    daily_expense = expense_annual / 252

    # 净收益
    net_returns = gross_returns - daily_trading_cost - daily_financing - daily_expense

    return {
        **strategy,
        "net_returns": net_returns,
        "trading_cost": daily_trading_cost,
        "financing_cost": np.full_like(gross_returns, daily_financing),
        "expense_cost": np.full_like(gross_returns, daily_expense),
    }


# 计入成本
for i, strat in enumerate(strategies):
    strategies[i] = apply_cost_stack(strat, costs)

# %% [markdown] tags=[]
# <a id="5-performance-comparison"></a>
#
# ## 5. 业绩比较


# %% tags=[]
def compute_performance(returns: np.ndarray) -> dict:
    # 中文说明
    # 计算业绩指标。
    """Compute performance metrics."""
    ann_return = np.mean(returns) * 252
    ann_vol = np.std(returns, ddof=1) * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    cumulative = np.cumprod(1 + returns)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - rolling_max) / rolling_max
    max_dd = drawdown.min()

    return {
        "Annual Return": ann_return,
        "Annual Vol": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_dd,
    }


# %% tags=[]
# 生成汇总行，供图表标注和后续核查使用。
comparison_rows = []
for strat in strategies:
    gross_perf = compute_performance(strat["gross_returns"])
    net_perf = compute_performance(strat["net_returns"])
    drag = gross_perf["Annual Return"] - net_perf["Annual Return"]
    comparison_rows.append(
        {
            "Configuration": strat["name"],
            "Turnover (x)": strat["annual_turnover"],
            "Gross SR": round(gross_perf["Sharpe Ratio"], 2),
            "Net SR": round(net_perf["Sharpe Ratio"], 2),
            "Cost Drag (%)": round(drag * 100, 1),
        }
    )
for row in comparison_rows:
    # 显示文字：`{row['Configuration']}`：毛夏普比率 `{row['Gross SR']:.2f}` → 净夏普比率 `{row['Net SR']:.2f}`，成本拖累 `{row['Cost Drag (%)']:.1f}`%
    print(
        f"{row['Configuration']}: gross SR {row['Gross SR']:.2f} -> "
        f"net SR {row['Net SR']:.2f}; cost drag {row['Cost Drag (%)']:.1f}%"
    )

# %% [markdown] tags=[]
# **解读**：计算出的汇总行显示，采用不同换手和杠杆配置后，同一套示例成本如何改变三组真实 ETF 收益序列。这些全样本描述性情景不能视为实盘策略业绩估计。

# %% [markdown] tags=[]
# <a id="6-equity-curve-comparison"></a>
#
# ## 6. 净值曲线比较

# %% [markdown] tags=[]
# <a id="build-cumulative-equity-series"></a>
#
# ### 构造累计净值序列

# %% tags=[]
equity_series = [
    {
        "name": strat["name"],
        "cum_gross": np.cumprod(1 + strat["gross_returns"]),
        "cum_net": np.cumprod(1 + strat["net_returns"]),
        "timestamp": _wide["timestamp"].to_list(),
    }
    for strat in strategies
]

# %% [markdown] tags=[]
# <a id="stacked-subplot-of-gross-vs-net-equity-curves"></a>
#
# ### 用纵向排列的分图比较毛净值与扣费后净值曲线

# %% tags=[]
fig = make_subplots(
    rows=len(strategies),
    cols=1,
    subplot_titles=[s["name"] for s in equity_series],
    shared_xaxes=True,
    shared_yaxes=True,
)

for i, eq in enumerate(equity_series):
    fig.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=eq["cum_gross"],
            mode="lines",
            name="Gross",
            line=dict(color=COLORS["blue"], dash="dash"),
            showlegend=(i == 0),
        ),
        row=i + 1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=eq["cum_net"],
            mode="lines",
            name="Net",
            line=dict(color=COLORS["amber"]),
            showlegend=(i == 0),
        ),
        row=i + 1,
        col=1,
    )

# 显示文字：三种策略配置的毛累计财富与扣费后累计财富
fig.update_layout(
    title="Gross and net cumulative wealth, three strategy profiles",
    height=200 * len(equity_series) + 100,
)
# 显示文字：日历日期
fig.update_xaxes(title_text="Calendar date")
# 显示文字：累计财富（初始值 = 1.0）
fig.update_yaxes(title_text="Cumulative wealth (start = 1.0)")
# 显示文字：三张纵向排列的图展示累计财富随日历日期的变化，每图对应一种策略配置。毛曲线用虚线，净曲线用实线，均从同一数值出发。每张图中，两条线起初重合，净曲线随后逐渐落后。杠杆多空配置的差距最大，净曲线结束时接近起点，而毛曲线远高于起点。低换手配置的差距最小，两条曲线始终靠得很近。
show_plotly_with_alt(
    fig,
    "Three stacked panels of cumulative wealth against calendar date, one per strategy profile, "
    "each carrying a dashed gross line and a solid net line from a common starting value. In "
    "every panel the two lines begin together and the net line falls progressively further "
    "below the gross one. The gap is widest in the leveraged long-short panel, where the net "
    "line ends near where it started while the gross line ends well above it, and narrowest in "
    "the low-turnover panel, where the two stay close throughout.",
)

# %% [markdown] tags=[]
# **解读**：净值曲线具体展示成本拖累如何随路径累积。每日扣除的微小成本，经复利累积后形成肉眼可见的财富路径差异，尤其体现在换手最高的策略中。

# %% [markdown] tags=[]
# <a id="7-cost-attribution"></a>
#
# ## 7. 成本归因

# %% tags=[]
# 各策略的成本分解。
cost_breakdown = []

for strat in strategies:
    # 年度成本
    trading_annual = np.mean(strat["trading_cost"]) * 252
    financing_annual = np.mean(strat["financing_cost"]) * 252
    expense_annual = np.mean(strat["expense_cost"]) * 252
    total_annual = trading_annual + financing_annual + expense_annual

    cost_breakdown.append(
        {
            "Strategy": strat["name"],
            "Trading Costs": trading_annual,
            "Financing Costs": financing_annual,
            "Fund Expenses": expense_annual,
            "Total Costs": total_annual,
        }
    )

cost_df = pl.DataFrame(cost_breakdown)

# %% [markdown] tags=[]
# **观察结果**：计算所得的归因结果将执行造成的拖累与融资造成的拖累分开。这一区分很重要，因为当杠杆和借券成本主导策略的经济结果时，降低换手并不能解决问题。

# %% [markdown] tags=[]
# 下方的分组柱状图直接使用归因结果。此处不会另行写入文件。

# %% tags=[]
# 分组柱状图
fig = go.Figure()
categories = ["Trading Costs", "Financing Costs", "Fund Expenses"]
colors = ml4t_palette(3, categorical=True)

for i, strat in enumerate(cost_breakdown):
    fig.add_trace(
        go.Bar(
            name=strat["Strategy"],
            x=categories,
            y=[strat[c] for c in categories],
            marker_color=colors[i],
        )
    )

# 显示文字：各策略配置分项年度成本
# 显示文字：年度成本（%）
fig.update_layout(
    title="Annual cost by component and strategy profile",
    yaxis_title="Annual cost (%)",
    yaxis_tickformat=".1%",
    barmode="group",
    height=430,
)
# 显示文字：分组柱按成本项目展示年度成本，每个项目包括三种配置。交易成本主要集中在高换手配置，低换手配置的交易成本接近零。融资成本完全由杠杆配置承担，其余两种均无此项。三种配置的基金运营费用柱高度相同。
show_plotly_with_alt(
    fig,
    "Grouped bars of annual cost by component, three profiles per component. Trading costs are "
    "dominated by the high-turnover profile and are near zero for the low-turnover one. "
    "Financing costs are borne entirely by the leveraged profile and are absent from the other "
    "two. Fund expenses are the same height for all three.",
)

# %% [markdown] tags=[]
# **观察结果**：分组柱表明，成本没有一个统一的调节参数。不同策略原型失效的原因各异，应针对占主导的拖累来源进行调整，不能将所有摩擦视作可以互换。

# %% [markdown] tags=[]
# <a id="8-sensitivity-analysis-costs-vs-turnover"></a>
#
# ## 8. 敏感性分析：成本与换手

# %% tags=[]
# 给定不同的单向交易成本，净夏普比率会怎样随换手率变化？
turnovers = np.linspace(0.5, 30, 50)
one_way_cost_bps = [5, 10, 20, 40]  # 单向交易成本，单位为基点

sensitivity_data = []

for cost_bps in one_way_cost_bps:
    for turnover in turnovers:
        # 毛夏普比率为 1.5，波动率为 15%
        gross_daily_ret = 1.5 * 0.15 / 252
        # 年换手率与 cost_bps 都使用单边口径，一次往返交易包括买卖两端。
        daily_cost = 2 * turnover / 252 * (cost_bps / 10000)
        net_daily_ret = gross_daily_ret - daily_cost
        net_sharpe = net_daily_ret * 252 / 0.15

        sensitivity_data.append(
            {
                "Turnover": turnover,
                "One-Way Cost (bps)": cost_bps,
                "Net Sharpe": net_sharpe,
            }
        )

sens_df = pl.DataFrame(sensitivity_data)

# %% tags=[]
fig = go.Figure()

for cost_bps, cost_color in zip(
    one_way_cost_bps, ml4t_palette(len(one_way_cost_bps), categorical=True), strict=True
):
    subset = sens_df.filter(pl.col("One-Way Cost (bps)") == cost_bps)
    fig.add_trace(
        go.Scatter(
            x=subset["Turnover"].to_list(),
            y=subset["Net Sharpe"].to_list(),
            mode="lines",
            name=f"{cost_bps} bps one-way",
            line=dict(color=cost_color),
        )
    )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["slate"])
fig.add_hline(
    y=0.5,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="Net SR = 0.5 reference",
    annotation_position="top left",
)

# 显示文字：净夏普比率随年换手率的变化，每条线对应一种单向成本
# 显示文字：单边年换手率（倍）
# 显示文字：净夏普比率
fig.update_layout(
    title="Net Sharpe against annual turnover, one line per one-way cost",
    xaxis_title="Annual One-Way Turnover (x)",
    yaxis_title="Net Sharpe Ratio",
    height=450,
)
# 显示文字：四条直线展示不同单向成本下，净夏普比率与年换手率的关系。它们从零换手处的同一点出发，向下呈扇形分开。成本最高的一条最陡，也只有这一条在图示换手范围内先跌破点状参考线，随后跌破零。
show_plotly_with_alt(
    fig,
    "Four straight lines of net Sharpe against annual turnover, one per one-way cost level, all "
    "starting from the same point at zero turnover and fanning downward. The steepest line is "
    "the most expensive one, and it is the only one to fall below the dotted reference and then "
    "below zero inside the plotted turnover range.",
)

# %% [markdown] tags=[]
# **解读**：这张敏感性图展示案例背后通用的策略规则。每条线固定一个单向成本水平，表示净夏普比率如何随单边年换手率变化。即使毛信号质量不变，随着每笔单向交易成本上升，可行换手范围也会急剧收窄。

# %% [markdown] tags=[]
# <a id="9-vector-l2-turnover-diagnostic"></a>
#
# ## 9. 用向量 L2 范数诊断换手
#
# 标准换手指标衡量权重变动：$\sum_i |w_{i,t} - w_{i,t-1}|$。此处诊断由给定风险输入路径引起的权重变化，不能据此识别由阿尔法信号导致的换手。
#
# 向量 L2 换手指标衡量每个权重变化向量的大小。
#
# 这里仅以向量范数为例，既非因子组合矩阵的范数，也没有对阿尔法信号进行分解。

# %% [markdown] tags=[]
# <a id="set-up-the-covariance-input-scenario"></a>
#
# ### 设置协方差输入情景
#
# 本例有 20 种资产，基础协方差保持固定，仅在每期对前两条轴作小幅旋转，以模拟市场状态漂移。最小方差权重随这一风险输入变化而调整，由此构成一个描述性协方差漂移情景。

# %% tags=[]
n_assets = 20
n_periods = 60

np.random.seed(SEED)
base_cov = np.random.randn(n_assets, n_assets)
base_cov = base_cov @ base_cov.T / n_assets + np.eye(n_assets) * 0.5

# %% [markdown] tags=[]
# <a id="roll-the-min-var-portfolio-through-the-rotating-covariance"></a>
#
# ### 沿旋转的协方差序列逐期计算最小方差组合

# %% tags=[]
turnovers_fro = []
turnovers_l1 = []
prev_weights = np.ones(n_assets) / n_assets  # 以等权起步

for t in range(n_periods):
    angle = 0.05 * t
    rotation = np.eye(n_assets)
    rotation[0, 0] = np.cos(angle)
    rotation[0, 1] = -np.sin(angle)
    rotation[1, 0] = np.sin(angle)
    rotation[1, 1] = np.cos(angle)
    cov_t = rotation @ base_cov @ rotation.T

    inv_cov = np.linalg.inv(cov_t)
    w = inv_cov @ np.ones(n_assets)
    w = w / w.sum()

    delta = w - prev_weights
    turnovers_fro.append(np.linalg.norm(delta))
    turnovers_l1.append(np.sum(np.abs(delta)))
    prev_weights = w

# %% [markdown] tags=[]
# <a id="summarize-covariance-drift-maintenance-turnover"></a>
#
# ### 汇总协方差漂移造成的维护性换手

# %% tags=[]
maintenance_l1 = np.asarray(turnovers_l1[1:])
maintenance_l2 = np.asarray(turnovers_fro[1:])
# 显示文字：协方差漂移造成的维护性换手（20 种资产的最小方差情景）
print("Covariance-Drift Maintenance Turnover (20-asset minimum-variance scenario)")
# 显示文字：建仓后的平均单边 L1 换手率：`{0.5 * np.mean(maintenance_l1):.4f}`
print(f"  Mean one-way L1 turnover after construction: {0.5 * np.mean(maintenance_l1):.4f}")
# 显示文字：建仓后的平均向量 L2 换手：`{np.mean(maintenance_l2):.4f}`
print(f"  Mean vector L2 turnover after construction:   {np.mean(maintenance_l2):.4f}")

# %% [markdown] tags=[]
# **观察结果**：排除初始建仓之后，旋转协方差的情景描述了由协方差变化驱动的维护性换手。它没有分解阿尔法信号，也未对零组合提出结论。

# %% tags=[]
fig = go.Figure()
fig.add_scatter(
    x=list(range(1, n_periods)),
    y=turnovers_l1[1:],
    mode="lines",
    name="L1 turnover",
    line_color=COLORS["blue"],
)
fig.add_scatter(
    x=list(range(1, n_periods)),
    y=turnovers_fro[1:],
    mode="lines",
    name="Vector L2 turnover",
    line_color=COLORS["amber"],
)
# 显示文字：每个调仓期的最小方差权重变化
# 显示文字：调仓期
# 显示文字：权重变化（L1 或向量 L2）
fig.update_layout(
    title="Minimum-variance weight change per rebalancing period",
    xaxis_title="Rebalancing period",
    yaxis_title="Weight change (L1 or vector L2)",
    height=420,
)
# 显示文字：两条基本平坦的序列按调仓期展示每期权重变化。在整个范围内，L1 指标约为向量 L2 指标的三倍。两者均略有漂移但没有趋势，也始终未靠拢。
show_plotly_with_alt(
    fig,
    "Two flat series of per-period weight change against rebalancing period. The L1 measure sits "
    "roughly three times higher than the vector L2 measure across the whole range; both drift "
    "slightly without trending, and the two never approach one another.",
)

# %% [markdown] tags=[]
# **观察结果**：在这个固定规则的情景中，协方差漂移会带来维护性换手。图中的 L1 和向量 L2 路径采用不同范数，并非可相加的阿尔法信号分解项。

# %% [markdown] tags=[]
# <a id="10-mechanism-summary"></a>
#
# ## 10. 机制小结
#
# 以下各项分别回顾输入参数（换手、杠杆、费率和协方差漂移）与成本核算结果之间的关系。毛收益序列来自真实 ETF，换手和杠杆是配置选择。因此成本拖累数值反映的是将这些配置施加在真实收益上的结果。
#
# 1. **交易拖累随换手增加。**计算出的汇总行显示，调高年换手率会如何影响成本组合的结果。
# 2. **杠杆策略需要计入融资。**杠杆多空配置既支付保证金融资利息，也按空头名义金额支付借券费，两者均有明确假设。
# 3. **基金运营费用形成持续拖累。**无论毛收益如何，设定的管理和行政费用都会发生。
# 4. **净夏普比率的排序取决于完整的成本组合。**汇总行根据相同的收益路径和明确的成本假设，为每种配置重新计算毛、净指标，仅看毛表现不足以决定排序。
# 5. **协方差漂移会改变风险输入。**第 9 节情景描述了建仓后在协方差矩阵旋转时，为维护组合所需的权重变动。

# %% [markdown] tags=[]
# <a id="11-net-sharpe-by-configuration"></a>
#
# ## 11. 不同配置的净夏普比率

# %% tags=[]
# 汇总三种参数化配置的净夏普比率。
# 显示文字：按配置列出的净夏普比率：
print("\nNet Sharpe by Configuration:")
viability_rows = []
for strat in strategies:
    gross_sr = compute_performance(strat["gross_returns"])["Sharpe Ratio"]
    net_sr = compute_performance(strat["net_returns"])["Sharpe Ratio"]
    if net_sr > 1.0:
        net_sr_bucket = "Net SR > 1.0"
    elif net_sr > 0.5:
        net_sr_bucket = "Net SR in (0.5, 1.0]"
    else:
        net_sr_bucket = "Net SR <= 0.5"
    viability_rows.append(
        {
            "Configuration": strat["name"],
            "Gross SR": round(gross_sr, 2),
            "Net SR": round(net_sr, 2),
            "Net SR Bucket": net_sr_bucket,
        }
    )

# %% [markdown] tags=[]
# **机制**：将算出的净夏普比率按配置分到三个区间中。两个分界值在上面的单元中设定，只是对示例结果进行分组展示的门槛，并不用于判断这些配置能否在真实数据上部署。这些计算行的用途是清楚呈现每种换手和杠杆配置下，毛表现与净表现之间的差距。
#
# **下一步**：[`11_cost_cliff`](11_cost_cliff.ipynb) 展示相同成本核算的日内版本，[`12_commission_slippage_comparison`](12_commission_slippage_comparison.ipynb) 显式分析结果对模型选择的敏感程度。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **成本需要分层核算。**从毛收益到净收益，需要分别扣除交易摩擦、融资和基金运营费用。各项由不同的设计选择决定，降低换手解决不了由杠杆驱动的成本问题。
# - **融资成本主导杠杆多空配置。**在默认成本设定下，杠杆多空配置因融资利息和借券费损失的夏普比率超过交易摩擦造成的损失。高换手纯多头配置的大部分夏普比率损失则来自逐笔交易成本。
# - **假设固定时，换手敏感度呈线性。**第 8 节的敏感性结果显示，在每一种固定单向成本水平下，净夏普比率随换手率线性下降。
# - **风险输入漂移会带来维护性换手。**在最小方差情景中，协方差旋转会改变组合权重，但不能由此得出关于阿尔法信号的结论。
