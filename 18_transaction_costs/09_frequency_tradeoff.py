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
# <a id="frequency-dependent-transaction-costs"></a>
#
# # 交易成本如何随调仓频率变化
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本用一个独立完整的历史示例，展示调仓节奏如何同时改变能够捕捉的信号和交易成本。
#
# **核心认识**：交易越快，不一定能捕捉到更多可利用的信号。加快交易会增加换手，而提前行动所带来的收益能否抵消新增成本，取决于信号的衰减速度。
#
# **讨论主题**
#
# - 盈亏平衡阿尔法分析：抵补成本所需的最低阿尔法。
# - 频率比较：每日、每周、每两周及每月调仓。
# - 成本侵蚀曲线：夏普比率如何随交易提速而下降。
# - 给定成本结构下，情景分析倾向于选择哪种调仓节奏。
#
# **学习目标**
#
# - 将换手假设转换为盈亏平衡阿尔法门槛。
# - 比较历史样本中不同调仓节奏的毛夏普比率和净夏普比率。
# - 为信号衰减与交易成本之间的相互作用建立模型。
# - 用持续性与成本情景解释快速衰减的信号在什么条件下仍值得交易。
#
# **书中位置：**第 18 章第 18.8 节（设计实用的交易成本约束）。
#
# **预备知识：**盈亏平衡的分析思路见 [`01_cost_taxonomy`](01_cost_taxonomy.ipynb)，从毛表现到扣费后表现的完整分项分析见 [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 交易成本如何随频率变化：权衡调仓频率与成本。
"""Frequency-Dependent Transaction Costs - Rebalancing frequency vs cost tradeoff."""

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% [markdown]
# 历史示例使用固定的 ETF 标的池和四种调仓节奏。关于成本、衰减以及持续性与成本的章节都属于描述性情景分析。

# %% tags=["parameters"]
SEED = 42
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "XLF", "EEM", "XLE", "XLU", "FXI"]
GROSS_START_DATE = "2019-01-01"
GROSS_END_DATE = "2023-12-31"
MOMENTUM_LOOKBACK = 63  # 交易日数（约一个季度）
TOP_N = 3  # 按历史动量排名选取前 N 个标的，等权配置
SCENARIO_GROSS_SHARPE = 2.0
SCENARIO_ANNUAL_VOL = 0.15
EXAMPLE_DECAY_RATE = 0.05
DECAY_RATES = [0.01, 0.03, 0.05, 0.10, 0.20]

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-cost-model-assumptions"></a>
#
# ## 1. 成本模型假设
#
# 我们依据换手率对交易成本作如下参数化：
#
# - **价差成本**：每笔交易支付半个买卖价差。
# - **市场冲击预留**：在每一种情景中，每笔单向交易计固定基点数。
# - **佣金**：每笔交易计固定基点数。
#
# 每次往返总成本 = 2 ×（半价差 + 冲击 + 佣金）。


# %%
@dataclass
class CostAssumptions:
    # 中文说明
    # 示例交易成本假设。
    """Illustrative transaction cost assumptions."""

    name: str
    spread_bps: float  # 每笔交易的半价差
    impact_bps: float  # 每笔交易的市场冲击
    commission_bps: float  # 每笔交易的佣金

    @property
    def total_one_way(self) -> float:
        # 中文说明
        # 每笔单向交易的总成本，单位为基点。
        """Total cost per one-way trade in bps."""
        return self.spread_bps + self.impact_bps + self.commission_bps

    @property
    def round_trip(self) -> float:
        # 中文说明
        # 往返交易的总成本，单位为基点。
        """Total round-trip cost in bps."""
        return 2 * self.total_one_way


# %% [markdown]
# <a id="illustrative-cost-scenarios"></a>
#
# ### 示例成本情景
#
# 高、中、低摩擦三套成本组合均属教学假设，并非对某几类投资者的实测估计。每个分项都是单向成本，将各项相加后乘二，得到与本笔记本单边换手率口径配套的往返成本。

# %%
HIGH_FRICTION_COSTS = CostAssumptions(
    name="High-friction scenario",
    spread_bps=3.0,
    impact_bps=2.0,
    commission_bps=0.0,
)

MEDIUM_FRICTION_COSTS = CostAssumptions(
    name="Medium-friction scenario",
    spread_bps=1.0,
    impact_bps=3.0,
    commission_bps=0.5,
)

LOW_FRICTION_COSTS = CostAssumptions(
    name="Low-friction scenario",
    spread_bps=0.2,
    impact_bps=0.5,
    commission_bps=0.1,
)

COST_SCENARIOS = [HIGH_FRICTION_COSTS, MEDIUM_FRICTION_COSTS, LOW_FRICTION_COSTS]

# %%
pl.DataFrame(
    [
        {
            "Scenario": c.name,
            "Spread (bps)": c.spread_bps,
            "Impact (bps)": c.impact_bps,
            "Commission (bps)": c.commission_bps,
            "Round-trip (bps)": c.round_trip,
        }
        for c in COST_SCENARIOS
    ]
)

# %% [markdown]
# **观察结果**：情景表浓缩了整个问题的设定。只有当毛信号足够大，扣除设定的往返成本后仍有收益，提高交易频率才会创造价值。

# %% [markdown]
# <a id="2-a-historical-momentum-illustration-at-four-cadences"></a>
#
# ## 2. 四种调仓节奏下的历史动量示例
#
# 我们在历史示例中直接测量各节奏的换手率。在固定 ETF 标的池内，按滞后历史动量排序并等权持有排名靠前的标的，用供应商复权收盘价比较若干调仓节奏。标的池和样本均为固定的教学输入，没有按各历史时点筛选成分，也没有保留从未动用的留出集。这里提供描述性比较，无法估计生产环境的最优调仓节奏。在两个预定调仓日之间，各资产实际收益造成组合权重漂移；下次计收换手成本时，用新目标权重与交易前已经漂移的权重作比较。


# %%
def momentum_frequency_backtest(
    prices: np.ndarray, rebalance_days: int, lookback: int, top_n: int
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 在固定调仓节奏下运行持有历史动量前 N 名的组合。
    #
    # `prices` 是一个形状为 (T, S) 的日收盘价数组。使用截至 t-1 日收盘的信息形成信号，在 t 日收盘执行，所得权重赚取从 t 到 t+1 的收益。返回日期已对齐的每日毛收益和单边换手率。
    """Run a top-N trailing-momentum portfolio at a fixed rebalance cadence.

    `prices` is a (T, S) array of daily closes. A signal observed through close
    t-1 is executed at close t, and the resulting weights earn the t-to-t+1
    return. Returns aligned daily gross returns and one-way turnover.
    """
    if lookback < 1 or rebalance_days < 1:
        raise ValueError("lookback and rebalance_days must be positive")
    n_days, n_assets = prices.shape
    if not 1 <= top_n <= n_assets:
        raise ValueError("top_n must be between one and the number of assets")
    if n_days <= lookback + 2:
        raise ValueError("prices do not cover the lookback and execution lag")

    rets = prices[1:] / prices[:-1] - 1
    held = np.zeros(n_assets)
    port_returns = []
    one_way_turnover = []
    first_execution = lookback + 1
    for t in range(first_execution, n_days - 1):
        daily_turnover = 0.0
        if (t - first_execution) % rebalance_days == 0:
            signal_end = t - 1
            mom = prices[signal_end] / prices[signal_end - lookback] - 1
            new_w = np.zeros(n_assets)
            new_w[np.argsort(mom)[-top_n:]] = 1.0 / top_n
            daily_turnover = 0.5 * np.abs(new_w - held).sum()
            held = new_w
        period_return = float((held * rets[t]).sum())
        port_returns.append(period_return)
        one_way_turnover.append(daily_turnover)
        ending_values = held * (1 + rets[t])
        held = ending_values / ending_values.sum()
    return np.asarray(port_returns), np.asarray(one_way_turnover)


# %% [markdown]
# 下面的报告辅助函数使用样本波动率对日收益序列进行年化。将这一计算单独处理，可以独立测试上面的成本核算流程。


# %%
def annualized_sharpe(returns: np.ndarray) -> float:
    # 中文说明
    # 计算日收益序列的年化夏普比率。
    """Annualized Sharpe of a daily return series."""
    volatility = returns.std(ddof=1)
    return float(returns.mean() / volatility * np.sqrt(252)) if volatility > 0 else 0.0


# %%
_panel = load_etfs(symbols=ETF_SYMBOLS, start_date=GROSS_START_DATE, end_date=GROSS_END_DATE)
_wide = (
    _panel.sort("symbol", "timestamp")
    .pivot(values="close", index="timestamp", on="symbol")
    .sort("timestamp")
    .drop_nulls()
)
_symbols = sorted(ETF_SYMBOLS)
_wide = _wide.select("timestamp", *_symbols)
_prices = _wide.select(_symbols).to_numpy()
assert set(_panel["symbol"].unique()) == set(ETF_SYMBOLS)
assert _panel.select(pl.struct("symbol", "timestamp").n_unique()).item() == _panel.height
# 显示文字：已加载 `{_wide.height}` 个交易时段、`{_prices.shape[1]}` 只 ETF（`{GROSS_START_DATE}` 至 `{GROSS_END_DATE}`）
print(
    f"Loaded {_wide.height} sessions x {_prices.shape[1]} ETFs "
    f"({GROSS_START_DATE}..{GROSS_END_DATE})"
)

# 测量历史示例中每种调仓节奏的年换手率和毛夏普比率。
FREQUENCIES = {
    "Daily": {"trading_days_per_rebalance": 1, "rebalances_per_year": 252},
    "Weekly": {"trading_days_per_rebalance": 5, "rebalances_per_year": 52},
    "Biweekly": {"trading_days_per_rebalance": 10, "rebalances_per_year": 26},
    "Monthly": {"trading_days_per_rebalance": 21, "rebalances_per_year": 12},
}
for freq, params in FREQUENCIES.items():
    port, one_way_turnover = momentum_frequency_backtest(
        _prices, params["trading_days_per_rebalance"], MOMENTUM_LOOKBACK, TOP_N
    )
    params["gross_returns"] = port
    params["one_way_turnover"] = one_way_turnover
    params["annual_turnover"] = float(one_way_turnover.mean() * 252)
    params["gross_sharpe"] = annualized_sharpe(port)
    params["gross_return"] = float(port.mean() * 252)
    params["annual_vol"] = float(port.std(ddof=1) * np.sqrt(252))

# %%
frequency_metrics = pl.DataFrame(
    [
        {
            "Frequency": freq,
            "Rebal/Year": p["rebalances_per_year"],
            "Annual TO (x)": round(p["annual_turnover"], 1),
            "Gross SR": round(p["gross_sharpe"], 2),
            "Ann Vol (%)": round(p["annual_vol"] * 100, 1),
        }
        for freq, p in FREQUENCIES.items()
    ]
)
frequency_metrics

# %%
_daily = FREQUENCIES["Daily"]
_monthly = FREQUENCIES["Monthly"]
# 显示文字：**观察结果**：换手率来自实测。在这段固定的历史样本中，滞后动量规则按月调仓的年换手为 `{_monthly['annual_turnover']:.1f}` 倍，按日调仓为 `{_daily['annual_turnover']:.1f}` 倍。对应的毛夏普比率分别为 `{_monthly['gross_sharpe']:.2f}` 和 `{_daily['gross_sharpe']:.2f}`。这些是全样本描述性估计，不能当作从未动用的留出集表现。
display(
    Markdown(
        f"""**Finding**: Turnover is measured, not assumed. In this fixed historical sample, """
        f"""the lagged momentum rule turns over {_monthly["annual_turnover"]:.1f}x annually at """
        f"""monthly cadence and {_daily["annual_turnover"]:.1f}x at daily cadence. Its gross """
        f"""Sharpe is {_monthly["gross_sharpe"]:.2f} monthly and """
        f"""{_daily["gross_sharpe"]:.2f} daily. These are descriptive full-sample estimates, """
        """not performance on an untouched holdout."""
    )
)

# %% [markdown]
# <a id="3-break-even-alpha-analysis"></a>
#
# ## 3. 盈亏平衡阿尔法分析
#
# 盈亏平衡阿尔法就是覆盖交易成本所需的最低毛阿尔法：
#
# $$\text{Break-even Alpha} = \text{Annual One-way Turnover} \times \text{Round-trip Cost}$$
#
# 单边换手率等于各权重变动绝对值之和的一半。将它乘以往返成本，同时计入买入和卖出两端的费用，且不会重复计数。如果毛阿尔法低于这一门槛，该情景估算的成本就超过了策略的预期收益。


# %%
def calculate_break_even_alpha(annual_turnover: float, round_trip_cost_bps: float) -> float:
    # 中文说明
    # 计算实现盈亏平衡所需的最低阿尔法。
    #
    # 参数：
    #     annual_turnover：单边年换手率，用小数表示（例如 2.5 = 250%）
    #     round_trip_cost_bps：往返交易成本，单位为基点
    #
    # 返回：
    #     年化盈亏平衡阿尔法，单位为基点
    """
    Calculate minimum alpha needed to break even.

    Args:
        annual_turnover: One-way annual turnover as decimal (e.g., 2.5 = 250%)
        round_trip_cost_bps: Round-trip cost in basis points

    Returns:
        Break-even alpha in basis points (annualized)
    """
    return annual_turnover * round_trip_cost_bps


# %%
be_rows = []
for freq, params in FREQUENCIES.items():
    row = {"Frequency": freq}
    for costs in COST_SCENARIOS:
        label = costs.name.removesuffix(" scenario")
        row[label] = round(calculate_break_even_alpha(params["annual_turnover"], costs.round_trip))
    be_rows.append(row)
pl.DataFrame(be_rows)

# %% [markdown]
# **观察结果**：盈亏平衡阿尔法随换手率线性增长。只有信号既强又短暂，每日调仓才有意义。在给定成本情景下，较慢的调仓节奏保留的优势更多。

# %% [markdown]
# <a id="4-net-sharpe-by-frequency-in-the-historical-illustration"></a>
#
# ## 4. 历史示例中各频率的净夏普比率
#
# 每种节奏都有自身实测的每日毛收益序列和换手路径。我们在各调仓日扣除情景成本，然后对净收益、波动率和夏普比率进行年化。这样既保留了交易成本发生的具体时点，也保留了成本对波动率的贡献。它仍是样本内示例，无法据此估计未来表现。


# %%
def real_net_by_frequency(cost_assumptions: CostAssumptions) -> pl.DataFrame:
    # 中文说明
    # 对每次实际发生的调仓计费后，分别计算各节奏的净表现。
    """Net performance per cadence after charging each observed rebalance."""
    results = []
    for freq, params in FREQUENCIES.items():
        gross_daily = params["gross_returns"]
        daily_cost = params["one_way_turnover"] * cost_assumptions.round_trip / 10000
        net_daily = gross_daily - daily_cost
        annual_cost = float(daily_cost.mean() * 252)
        net_return = float(net_daily.mean() * 252)
        net_vol = float(net_daily.std(ddof=1) * np.sqrt(252))
        results.append(
            {
                "frequency": freq,
                "gross_sharpe": params["gross_sharpe"],
                "gross_return": params["gross_return"],
                "annual_turnover": params["annual_turnover"],
                "annual_cost": annual_cost,
                "net_return": net_return,
                "net_sharpe": annualized_sharpe(net_daily),
                "cost_pct_gross": (
                    annual_cost / params["gross_return"]
                    if params["gross_return"] > 0
                    else float("inf")
                ),
                "net_vol": net_vol,
            }
        )
    return pl.DataFrame(results)


# %% [markdown]
# <a id="analytical-helper-for-the-signal-decay-section"></a>
#
# ### 信号衰减分析所用的辅助函数
#
# 后面的第 7 节用参数化的净夏普比率与频率曲线研究，信号衰减如何改变给定情景下的优选节奏。该函数为各调仓节奏使用*同一个*毛夏普比率，并分别代入该节奏的实测换手率。


# %%
def simulate_frequency_comparison(
    gross_sharpe: float,
    annual_vol: float,
    cost_assumptions: CostAssumptions,
) -> pl.DataFrame:
    # 中文说明
    # 在假设的毛夏普比率下计算不同调仓节奏的净表现。
    """Net performance across cadences for a hypothetical gross Sharpe."""
    results = []
    for freq, params in FREQUENCIES.items():
        gross_return = gross_sharpe * annual_vol
        annual_cost = params["annual_turnover"] * cost_assumptions.round_trip / 10000
        net_return = gross_return - annual_cost
        results.append(
            {
                "frequency": freq,
                "gross_sharpe": gross_sharpe,
                "gross_return": gross_return,
                "annual_turnover": params["annual_turnover"],
                "annual_cost": annual_cost,
                "net_return": net_return,
                "net_sharpe": net_return / annual_vol if annual_vol > 0 else 0,
                "cost_pct_gross": annual_cost / gross_return if gross_return > 0 else float("inf"),
            }
        )
    return pl.DataFrame(results)


# %%
results_df = pl.concat(
    [
        real_net_by_frequency(costs).with_columns(pl.lit(costs.name).alias("cost_type"))
        for costs in [HIGH_FRICTION_COSTS, MEDIUM_FRICTION_COSTS]
    ]
)

results_df.filter(pl.col("cost_type") == HIGH_FRICTION_COSTS.name).select(
    "frequency",
    pl.col("gross_sharpe").round(2),
    pl.col("net_sharpe").round(2),
    (pl.col("annual_cost") * 100).round(1).alias("cost_drag_%"),
)

# %%
_high_friction_results = results_df.filter(pl.col("cost_type") == HIGH_FRICTION_COSTS.name)
_best_historical = _high_friction_results.sort("net_sharpe", descending=True).row(0, named=True)
# 显示文字：**观察结果**：在往返成本为 `{HIGH_FRICTION_COSTS.round_trip:.1f}` 个基点的示例情景下，全时段样本中净夏普比率最高的调仓节奏为 `{_best_historical['frequency'].lower()}`。这是描述性结果，并未据此选择实盘调仓节奏。
display(
    Markdown(
        f"""**Finding**: Under the illustrative {HIGH_FRICTION_COSTS.round_trip:.1f} bps """
        f"""round-trip stack, {_best_historical["frequency"].lower()} has the highest net Sharpe """
        """in this full-period sample. This is a descriptive result, not a selected production """
        """cadence."""
    )
)

# %% [markdown]
# <a id="5-visualization-frequency-vs-net-sharpe"></a>
#
# ## 5. 图示：调仓频率与净夏普比率

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["High friction", "Medium friction"],
    shared_yaxes=True,
)

freq_order = ["Monthly", "Biweekly", "Weekly", "Daily"]

for col, cost_type in enumerate([HIGH_FRICTION_COSTS.name, MEDIUM_FRICTION_COSTS.name], 1):
    subset = results_df.filter(pl.col("cost_type") == cost_type).sort(
        pl.col("frequency").map_elements(lambda x: freq_order.index(x), return_dtype=pl.Int64)
    )
    fig.add_trace(
        go.Scatter(
            x=subset["frequency"].to_list(),
            y=subset["net_sharpe"].to_list(),
            mode="lines+markers",
            name="Net Sharpe",
            line=dict(color=COLORS["blue"], width=3),
            marker=dict(size=10),
            showlegend=(col == 1),
        ),
        row=1,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=subset["frequency"].to_list(),
            y=subset["gross_sharpe"].to_list(),
            mode="lines+markers",
            name="Gross Sharpe",
            line=dict(color=COLORS["amber"], width=2, dash="dash"),
            marker=dict(size=8),
            showlegend=(col == 1),
        ),
        row=1,
        col=col,
    )

# %% [markdown]
# <a id="add-an-illustrative-sharpe-hurdle"></a>
#
# ### 添加示例夏普比率门槛

# %%
for col in [1, 2]:
    if col == 1:
        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color=COLORS["neutral"],
            annotation_text="Illustrative hurdle",
            annotation_position="top left",
            row=1,
            col=col,
        )
    else:
        fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["neutral"], row=1, col=col)
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"], row=1, col=col)

# 显示文字：夏普比率
fig.update_layout(
    title=(
        "Gross and net Sharpe by rebalancing cadence, two friction scenarios"
        f"<br><sup>Fixed ETF illustration, {GROSS_START_DATE} to "
        f"{GROSS_END_DATE}; {MOMENTUM_LOOKBACK}-day signal lagged one close</sup>"
    ),
    yaxis_title="Sharpe Ratio",
    height=500,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    margin=dict(t=160, b=65),
)
# 显示文字：调仓节奏
fig.update_xaxes(title_text="Rebalancing cadence")

# 显示文字：两幅图共用夏普比率纵轴，各对应一种交易摩擦情景。横轴从每月到每日列出四种调仓节奏，虚线表示毛夏普比率，实线表示净夏普比率。两幅图中，两条线都从左向右下降，净夏普比率降得更快，因此在每日调仓处两线相距最远。两幅图几乎相同。水平虚线标出示例夏普比率门槛，净夏普比率曲线在每周调仓与每日调仓两个点之间下穿该门槛。
show_plotly_with_alt(
    fig,
    "Two panels sharing a vertical Sharpe axis, one per friction scenario, each with a dashed "
    "gross line and a solid net line over the four cadences from monthly to daily. Both lines "
    "fall from left to right in both panels, the net line faster than the gross one, so the gap "
    "between them is widest at the daily end. The two panels are almost indistinguishable from "
    "one another. A dashed horizontal reference line marks the illustrative hurdle, and the net "
    "line crosses below it between the weekly and daily points.",
)

# %% [markdown]
# **观察结果**：毛夏普比率（虚线）与净夏普比率（实线）之间的差距反映了成本拖累。在本样本中，调仓节奏越接近每日一次，差距就越大。即使在扣除成本前，毛夏普比率也已随调仓加快而下降，因此两种影响相互加强。这是对全时段样本的描述性比较，不能视为留出样本上的排名。
#
# 两幅图几乎相同，原因值得细看。高摩擦与中摩擦两套成本设定的每次往返成本仅相差一个基点。按这项策略的换手率计算，如此小的差异不足以让两个情景的净夏普比率曲线明显分开。这里的夏普比率变化主要由调仓节奏驱动。只有两套成本设定的差距更大，选用哪一套才会改变结论。

# %% [markdown]
# <a id="6-cost-erosion-analysis"></a>
#
# ## 6. 成本侵蚀分析
#
# 对于每种频率，有多少毛阿尔法被成本吃掉？

# %%
erosion = results_df.filter(pl.col("cost_type") == HIGH_FRICTION_COSTS.name).sort(
    pl.col("frequency").map_elements(lambda x: freq_order.index(x), return_dtype=pl.Int64)
)

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=erosion["frequency"].to_list(),
        y=[r * 100 for r in erosion["gross_return"].to_list()],
        name="Gross Return",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=erosion["frequency"].to_list(),
        y=[r * 100 for r in erosion["net_return"].to_list()],
        name="Net Return",
        marker_color=COLORS["amber"],
    )
)
# 显示文字：年收益率（%）
# 显示文字：调仓频率
fig.update_layout(
    title=(
        "Gross and net annual return by rebalancing frequency"
        "<br><sup>High-friction scenario; costs charged on each observed rebalance</sup>"
    ),
    yaxis_title="Annual Return (%)",
    xaxis_title="Rebalancing Frequency",
    barmode="group",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    margin=dict(t=105),
)
# 显示文字：四种调仓频率各用一对柱表示毛年收益率和净年收益率。从月度过渡到每日时，两根柱都逐渐变矮，净收益柱的降幅更大。因此两柱在每月调仓时最接近，在每日调仓时差距最大。
show_plotly_with_alt(
    fig,
    "Paired bars of gross and net annual return at each of the four rebalancing frequencies. "
    "Both bars shorten from monthly through daily, and the net bar falls further than the gross "
    "one, so the pair is closest at monthly cadence and furthest apart at daily.",
)

# %% [markdown]
# <a id="7-frequency-choice-under-signal-decay"></a>
#
# ## 7. 信号衰减下的频率选择
#
# 上文的历史规则没有估计信号衰减函数。为了说明交易提速在何时*可能*有所回报，本节改用一个**假设的快速衰减信号**：给定毛夏普比率，能够捕捉的阿尔法随着调仓间隔的延长呈指数衰减。这是在各频率实测换手率之上进行的参数研究，并不是基于 ETF 数据校准出的结果。


# %%
def evaluate_decay_scenario(
    gross_sharpe: float,
    annual_vol: float,
    cost_assumptions: CostAssumptions,
    signal_decay_rate: float = 0.1,
) -> dict:
    # 中文说明
    # 施加指定的信号衰减后，比较各节奏在该情景下的净夏普比率。
    """Compare scenario net Sharpe after applying a specified signal decay."""
    results = []

    for freq, params in FREQUENCIES.items():
        days_delay = params["trading_days_per_rebalance"]
        decay_factor = np.exp(-signal_decay_rate * days_delay)
        effective_gross_sharpe = gross_sharpe * decay_factor

        sim = simulate_frequency_comparison(effective_gross_sharpe, annual_vol, cost_assumptions)
        freq_result = sim.filter(pl.col("frequency") == freq).to_dicts()[0]
        freq_result["effective_gross_sharpe"] = effective_gross_sharpe
        freq_result["decay_factor"] = decay_factor
        results.append(freq_result)

    results_df = pl.DataFrame(results)
    preferred = results_df.sort("net_sharpe", descending=True).row(0, named=True)

    return {
        "all_results": results_df,
        "preferred_frequency": preferred["frequency"],
        "preferred_net_sharpe": preferred["net_sharpe"],
    }


# %%
# 示例：假设信号快速衰减
result = evaluate_decay_scenario(
    gross_sharpe=SCENARIO_GROSS_SHARPE,
    annual_vol=SCENARIO_ANNUAL_VOL,
    cost_assumptions=HIGH_FRICTION_COSTS,
    signal_decay_rate=EXAMPLE_DECAY_RATE,
)

result["all_results"].select(
    "frequency",
    pl.col("effective_gross_sharpe").round(2).alias("eff_gross_sr"),
    pl.col("decay_factor").round(3),
    pl.col("annual_cost").round(4),
    pl.col("net_sharpe").round(2),
)

# %%
# 显示文字：**观察结果**：在日衰减率为 `{EXAMPLE_DECAY_RATE:.0%}` 且交易摩擦较高的假设下，情景中优选的调仓节奏为 `{result['preferred_frequency'].lower()}`，其净夏普比率约为 `{result['preferred_net_sharpe']:.2f}`。这是敏感性计算，不能当作 ETF 表现的估计。
display(
    Markdown(
        f"""**Finding**: At the stated {EXAMPLE_DECAY_RATE:.0%} daily decay and """
        """high-friction assumptions, the """
        f"""scenario-preferred cadence is {result["preferred_frequency"].lower()} with an """
        f"""approximate net Sharpe of {result["preferred_net_sharpe"]:.2f}. This is a sensitivity """
        """calculation, not an ETF performance estimate."""
    )
)

# %% [markdown]
# <a id="8-sensitivity-analysis-cost-vs-signal-decay"></a>
#
# ## 8. 敏感性分析：成本与信号衰减
#
# 情景中优选的调仓频率取决于：
#
# 1. 成本结构（成本越高，低频率越有利）。
# 2. 信号衰减率（衰减越快，高频率越有利）。

# %%
# 在衰减率网格上搜索
sensitivity_results = []

for decay in DECAY_RATES:
    for costs in [HIGH_FRICTION_COSTS, LOW_FRICTION_COSTS]:
        result = evaluate_decay_scenario(
            gross_sharpe=SCENARIO_GROSS_SHARPE,
            annual_vol=SCENARIO_ANNUAL_VOL,
            cost_assumptions=costs,
            signal_decay_rate=decay,
        )
        sensitivity_results.append(
            {
                "decay_rate": decay,
                "cost_type": costs.name,
                "preferred_freq": result["preferred_frequency"],
                "preferred_net_sharpe": result["preferred_net_sharpe"],
            }
        )

sensitivity_df = pl.DataFrame(sensitivity_results)

# %%
fig = go.Figure()
for index, costs in enumerate([HIGH_FRICTION_COSTS, LOW_FRICTION_COSTS]):
    subset = sensitivity_df.filter(pl.col("cost_type") == costs.name).sort("decay_rate")
    fig.add_trace(
        go.Scatter(
            x=(subset["decay_rate"] * 100).to_list(),
            y=subset["preferred_freq"].to_list(),
            mode="lines+markers",
            name=f"{costs.name} ({costs.round_trip:.1f} bps round-trip)",
            line=dict(
                color=COLORS["blue"] if index == 0 else COLORS["amber"],
                width=3 if index == 0 else 2,
                dash="solid" if index == 0 else "dash",
            ),
            marker=dict(symbol="circle" if index == 0 else "diamond", size=9),
        )
    )
# 显示文字：假设信号每日衰减率（%）
# 显示文字：情景中优选的调仓节奏
fig.update_layout(
    title=(
        "Scenario-preferred cadence against assumed signal decay"
        f"<br><sup>Hypothetical gross Sharpe {SCENARIO_GROSS_SHARPE:.1f} and "
        f"{SCENARIO_ANNUAL_VOL:.0%} volatility; historical turnover inputs</sup>"
    ),
    xaxis_title="Assumed signal decay per day (%)",
    yaxis_title="Scenario-preferred cadence",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    margin=dict(t=110),
)
fig.update_yaxes(categoryorder="array", categoryarray=freq_order)
# 显示文字：阶梯图用横轴表示假设的日信号衰减率，纵轴列出不同调仓节奏，每种交易摩擦情景对应一条线。低摩擦线在整个衰减范围内都位于每日调仓这一档。高摩擦线在衰减最慢处低一档，在第二个衰减点升至每日调仓，并一直保持在该档。
show_plotly_with_alt(
    fig,
    "A step plot of the preferred cadence against assumed daily signal decay, one line per "
    "friction scenario, on a categorical cadence axis. The low-friction line sits on the daily "
    "category across the whole decay range. The high-friction line starts one category below it "
    "at the slowest decay and joins it at the second decay point, staying there afterwards.",
)

# %% [markdown]
# **观察结果**：两者何处交会，取决于设定的衰减率、毛夏普比率、波动率、成本和历史换手率。这展示了影响取舍的方向，无法据此估计一个普遍适用的最佳频率。

# %% [markdown]
# <a id="9-persistence-cost-score-alpha-to-go-intuition"></a>
#
# ## 9. 持续性与成本评分：理解剩余阿尔法（alpha-to-go）
#
# 严格意义上的 alpha-to-go 是一个动态优化量，取决于预测、风险、持仓和执行成本模型。本笔记本没有估计这一模型，而是用无量纲的教学近似指标，单独考察 AR(1) 持续性参数 $\varphi$ 和成本压力参数 $\Gamma$ 的比较静态效应：
#
# $$S(\varphi, \Gamma) = \frac{\varphi}{1 - \varphi + \Gamma}$$
#
# 持续性越强，得分越高；成本压力越大，得分越低。该分数没有按基点校准，不能解读为阿尔法的保留比例，取值也可以超过一。它只用于情景排序，不衡量已实现净阿尔法，也没有复现 Paleologo 完整的 alpha-to-go 优化方法。

# %%
# 持续性与成本评分热力图
phi_values = np.linspace(0.1, 0.99, 50)  # 持续性
gamma_values = np.linspace(0.01, 1.0, 50)  # 无量纲成本压力参数
PHI, GAMMA = np.meshgrid(phi_values, gamma_values)

persistence_cost_score = PHI / (1 - PHI + GAMMA)
score_ticks = np.array([0.1, 0.5, 1.0, 5.0, 10.0, 40.0])

fig = go.Figure(
    data=go.Heatmap(
        z=np.log10(persistence_cost_score),
        customdata=persistence_cost_score,
        x=np.round(phi_values, 2),
        y=np.round(gamma_values, 2),
        colorscale=[
            [0.0, COLORS["silver_muted"]],
            [0.5, COLORS["amber"]],
            [1.0, COLORS["blue"]],
        ],
        colorbar=dict(
            title="Unitless score<br>(log scale)",
            tickvals=np.log10(score_ticks),
            ticktext=[f"{tick:g}" for tick in score_ticks],
        ),
        hovertemplate=(
            "Persistence=%{x:.2f}<br>Cost pressure=%{y:.2f}"
            "<br>Score=%{customdata:.2f}<extra></extra>"
        ),
    )
)
# 显示文字：信号持续性（φ）
# 显示文字：无量纲成本压力（Γ）
fig.update_layout(
    title=(
        "Teaching score over signal persistence and cost pressure"
        "<br><sup>Illustrative proxy only; not a calibrated alpha-to-go estimate</sup>"
    ),
    xaxis_title="Signal Persistence (φ)",
    yaxis_title="Unitless Cost Pressure (Γ)",
    height=500,
    margin=dict(t=105),
)
# 显示文字：热力图用横轴表示信号持续性、纵轴表示成本压力，采用对数色标展示评分。网格中大部分颜色很浅，进入右下角时急剧变深。这里持续性最高、成本压力最低，颜色变深的趋势几乎完全沿持续性轴展开。
show_plotly_with_alt(
    fig,
    "A heatmap of the score over signal persistence on the horizontal axis and cost pressure on "
    "the vertical, shaded on a logarithmic colour scale. The surface is pale over most of the "
    "grid and darkens sharply into the bottom-right corner, where persistence is highest and "
    "cost pressure lowest; the darkening runs almost entirely along the persistence axis.",
)

# %% [markdown]
# **解读**：热力图右下角持续性高、成本压力低，因此得分最高。这里特意不把评分解释成某种阿尔法比例。虽然角落存在陡峭峰值，对数色标仍能让读者看清曲面其余部分；它只改变颜色映射，不改变分数或排序。图中表明，持续性与成本可以改变信号排名。

# %%
# 信号重新排序示例
signals = pl.DataFrame(
    {
        "signal": ["Momentum 1m", "Momentum 6m", "Value", "Quality"],
        "raw_ic": [0.04, 0.03, 0.025, 0.02],
        "persistence": [0.3, 0.85, 0.95, 0.92],
        "gamma": [0.8, 0.3, 0.1, 0.05],
    }
)
signals = signals.with_columns(
    (
        pl.col("raw_ic") * pl.col("persistence") / (1 - pl.col("persistence") + pl.col("gamma"))
    ).alias("priority_score")
)
signals = signals.with_columns(
    pl.col("raw_ic").rank(descending=True).alias("raw_rank"),
    pl.col("priority_score").rank(descending=True).alias("score_rank"),
)

# %%
fig = go.Figure()
rank_colors = ml4t_palette(4, categorical=True)
for row, color in zip(signals.sort("raw_rank").iter_rows(named=True), rank_colors, strict=True):
    fig.add_trace(
        go.Scatter(
            x=["Raw IC rank", "Persistence-cost score rank"],
            y=[row["raw_rank"], row["score_rank"]],
            mode="lines+markers+text",
            name=row["signal"],
            line=dict(color=color, width=2),
            marker=dict(size=9),
            text=[row["signal"], row["signal"]],
            textposition=["top center", "middle right"],
            cliponaxis=False,
        )
    )
# 显示文字：排序依据
# 显示文字：排名（1 = 最高）
fig.update_layout(
    title=(
        "Signal rank by raw IC and by the persistence-cost score"
        "<br><sup>Illustrative inputs; the score is not a measured cost-adjusted IC</sup>"
    ),
    xaxis_title="Ranking basis",
    yaxis_title="Rank (1 = highest)",
    yaxis=dict(autorange="reversed", tickmode="linear", dtick=1),
    height=500,
    showlegend=False,
    margin=dict(t=105, l=125, r=145),
)
# 显示文字：斜率图让每个信号对应一条线，连接左右两列排名：左列按原始 IC 排，右列按持续性与成本评分排，第一名在顶部，每条线的两端均有标签。线条大量交叉：原始 IC 排第一的信号降至末位，原末位升到第二，原第三升到第一。只有原第二名仍接近原位，下滑一位至第三。
show_plotly_with_alt(
    fig,
    "A slope chart with one line per signal running between two ranking columns, raw IC on the "
    "left and the persistence-cost score on the right, with rank one at the top and every line "
    "labelled at both ends. The lines cross heavily: the signal ranked first on raw IC falls to "
    "last, the one ranked last rises to second, the one ranked third rises to first, and only "
    "the second-ranked signal stays near where it started, slipping one place to third.",
)

# %% [markdown]
# **解读**：在这些假设输入下，短期动量最初的原始 IC 最高，但按持续性与成本近似指标排名却落至末位。价值和质量信号的名次上升，因为假设它们持续性更强、成本压力较低。该练习展示对假设的敏感程度，并未对这些信号作实证比较。

# %% [markdown]
# <a id="10-summary-statistics"></a>
#
# ## 10. 汇总统计

# %%
# 最终汇总表使用各调仓节奏的实测毛收益和换手率。
summary_data = []
for costs in [HIGH_FRICTION_COSTS, MEDIUM_FRICTION_COSTS]:
    for freq, params in FREQUENCIES.items():
        be_alpha = calculate_break_even_alpha(params["annual_turnover"], costs.round_trip)
        net_row = (
            real_net_by_frequency(costs).filter(pl.col("frequency") == freq).row(0, named=True)
        )

        summary_data.append(
            {
                "Cost Scenario": costs.name.removesuffix(" scenario").title(),
                "Frequency": freq,
                "Annual TO (x)": round(params["annual_turnover"], 1),
                "Gross SR": round(params["gross_sharpe"], 2),
                "Break-even Alpha (bps)": round(be_alpha),
                "Net Sharpe": round(net_row["net_sharpe"], 2),
            }
        )

summary_df = pl.DataFrame(summary_data)
summary_df

# %% [markdown]
# **观察结果**：汇总表将整本笔记本的分析归结为一条可用的交易规则。选择频率时，应结合净夏普比率和盈亏平衡阿尔法判断。仅看毛表现或仅看换手率，都无法完成这一判断。

# %% [markdown]
# <a id="11-key-takeaways"></a>
#
# ## 11. 要点回顾
# %%
_daily_high = _high_friction_results.filter(pl.col("frequency") == "Daily").row(0, named=True)
_monthly_high = _high_friction_results.filter(pl.col("frequency") == "Monthly").row(0, named=True)
# 此处调用盈亏平衡表所用的同一个函数，避免直接复制函数体。目前两者一致，是因为函数体恰好计算那个乘积；一旦函数改用其他计算方式，复制来的表达式便会与之脱节，也没有任何机制会提示说明文字和表格已经不一致。
_daily_break_even = calculate_break_even_alpha(
    _daily["annual_turnover"], HIGH_FRICTION_COSTS.round_trip
)
_monthly_break_even = calculate_break_even_alpha(
    _monthly["annual_turnover"], HIGH_FRICTION_COSTS.round_trip
)
display(
    Markdown(
        f"""
1. **Break-even alpha scales with measured turnover**: daily turnover is
   {_daily["annual_turnover"]:.1f}x and requires {_daily_break_even:.0f}
   bps under the high-friction scenario; monthly turnover is {_monthly["annual_turnover"]:.1f}x
   and requires {_monthly_break_even:.0f} bps.

2. **The historical cadence comparison is descriptive**: in the fixed {GROSS_START_DATE} to
   {GROSS_END_DATE} sample,
   monthly net Sharpe is {_monthly_high["net_sharpe"]:.2f} versus
   {_daily_high["net_sharpe"]:.2f} daily under the high-friction stack. No untouched holdout or
   production-optimal cadence is claimed.

3. **Cost labels are scenarios, not trader estimates**: each stack is a transparent parameterization
   that readers can replace with their own spread, impact, and commission estimates.

4. **Signal decay can change the ranking**: the parametric study shows when acting sooner can offset
   extra turnover, conditional on the stated gross Sharpe, volatility, decay, and cost assumptions.

5. **The persistence-cost score is a teaching proxy**: it demonstrates comparative statics and
   reranking, but it is neither calibrated alpha-to-go nor measured cost-adjusted IC.

6. **Practical rule**: increase frequency only when an independently estimated signal half-life and
   implementable cost model support the extra turnover.
"""
    )
)

# %% [markdown]
# **下一步**：从毛表现到净表现的完整分项分析见 [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb)。
# **书中位置**：第 18 章第 18.8 节讨论如何为执行成本设置实用约束。
