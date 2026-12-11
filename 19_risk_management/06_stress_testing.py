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
# <a id="stress-testing-and-scenario-analysis"></a>
#
# # 压力测试与情景分析
# **Docker 镜像**: `ml4t`
#
# **目的**: 针对一组典型 ETF 配置重演历史危机，施加用户定义的情景冲击，
# 并运行蒙特卡洛模拟，以量化收益分布的尾部特征，
# 比较各投资组合的稳健性。
#
# **学习目标**:
# 1. 重现四种参考配置（60/40、全天候、进取型股票、防御型）在 2008 年全球金融危机、
#    2020 年新冠疫情和 2022 年美联储收紧货币政策
#    期间的组合损失。
# 2. 手动设定各资产同时受到冲击的情景，并通过加权求和计算其影响。
# 3. 运行基于对称 Student-t 分布的蒙特卡洛模拟，使自由度与峰度匹配，
#    并解读数周内的损失分位数和预期损失。
# 4. 比较不同市场状态（牛市 / 平稳 / 高波动 / 熊市）下的条件收益率统计量。
#
# **对应书中章节**: §19.6（压力测试与情景分析）；§19.1 和 §19.2
# 也引用了本笔记本。
#
# **预备知识**: 通过 `01_var_cvar` 了解 VaR 和 CVaR 衡量什么以及如何定义回撤，
# 通过第 17 章了解投资组合构建，并能将压力测试表用于辅助决策，而不将其视为点预测。
# 本笔记本自行加载价格面板数据，不读取其他笔记本的
# 任何输出。
#
# **数据**: 通过 `data.load_etfs()` 获取 SPY、EFA、EEM、AGG、
# TLT、GLD、VNQ 的标准 ETF 面板数据；时间窗口为 2007-01-01 至 2024-01-01。

# %% [markdown]
# <a id="setup"></a>
#
# ## 初始化设置

# %%
# 中文说明
# 重演历史危机，设计情景，并模拟投资组合收益率分布的尾部。
"""Replay historical crises, design scenarios, and simulate portfolio tails."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
N_SIMULATIONS = 10_000
HORIZON_DAYS = 20
CONFIDENCE_LEVELS = (0.95, 0.99, 0.999)
REGIME_LOOKBACK = 60
BEAR_TREND_THRESHOLD = -0.05
BULL_TREND_THRESHOLD = 0.10
HIGH_VOL_MULTIPLE = 1.3

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用如下：
#
# - `N_SIMULATIONS` 和 `HORIZON_DAYS` 决定蒙特卡洛模拟的规模，即抽取多少条路径，
#   以及每条路径向前模拟多久。模拟期限为几个交易周，风险委员会通常关心的正是
#   在这段时间内，不利结果会是什么样。
# - `CONFIDENCE_LEVELS` 决定报告哪些损失分位数。其中最靠近尾端的分位数仅由少数几条
#   模拟路径估计，因此更换随机种子后，估计值会明显变化，只宜用来判断
#   数量级。
# - `REGIME_LOOKBACK` 指定判断市场状态的回看窗口，趋势和波动率都据此计算。
#   它也决定分类器在首次标注状态前需要等待多久。
# - `BEAR_TREND_THRESHOLD` 和 `BULL_TREND_THRESHOLD` 是区分市场下跌与上涨的回看期年化收益率阈值。
#   `HIGH_VOL_MULTIPLE` 则规定回看期波动率必须超过其自身历史中位数的多少倍，
#   才将当天判为压力状态。这三个阈值都取便于划分样本的整值，
#   并非估计得出的分界点。

# %% [markdown]
# `max_drawdown` 返回净值曲线相对于截至当时的峰值所出现的最大跌幅，
# 以负百分比表示，而非以财富的绝对差额表示。
# 下文的压力期重演、敏感性分析和市场状态表
# 统一采用这一定义计算回撤。


# %%
def max_drawdown(returns_array: np.ndarray) -> float:
    # 中文说明
    # 根据一维收益率序列计算以百分比表示的最大回撤。
    """Compute percentage maximum drawdown from a 1D returns series."""

    values = np.asarray(returns_array, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("returns_array must be one-dimensional and finite")
    if values.size == 0:
        return 0.0
    if np.any(values <= -1):
        raise ValueError("simple returns must be greater than -100%")

    equity_curve = np.concatenate(([1.0], np.cumprod(1 + values)))
    running_peak = np.maximum.accumulate(equity_curve)
    drawdown = equity_curve / running_peak - 1
    return float(drawdown.min())


# %% [markdown]
# <a id="1-historical-data"></a>
#
# ## 1. 历史数据

# %%
# 从标准 ETF 标的池加载分散化投资组合
SYMBOLS = {
    "SPY": "US Equity",
    "EFA": "Int'l Equity",
    "EEM": "EM Equity",
    "AGG": "US Bonds",
    "TLT": "Long Treasury",
    "GLD": "Gold",
    "VNQ": "Real Estate",
}

START_DATE = "2007-01-01"  # 涵盖 2008 年金融危机
END_DATE = "2024-01-01"

etf_filtered = load_etfs(
    symbols=list(SYMBOLS),
    start_date=START_DATE,
    end_date=END_DATE,
).sort(["symbol", "timestamp"])

# 透视转换为宽表
close_prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .select("timestamp", *SYMBOLS)
    .with_columns(pl.col(list(SYMBOLS)).forward_fill())
    .drop_nulls()
)
returns = (
    close_prices.with_columns(
        (pl.col(symbol) / pl.col(symbol).shift(1) - 1).alias(symbol) for symbol in SYMBOLS
    )
    .drop_nulls()
    .sort("timestamp")
)

# 显示文字：已从标准数据集加载 `{returns.height:,}` 条日收益率记录
print(f"Loaded {returns.height:,} daily returns from canonical data")

# %% [markdown]
# 收益率面板覆盖了要重演的危机，因此本笔记本可以使用同一份基础数据集
# 分析历史压力、施加假设冲击并模拟尾部情景。

# %% [markdown]
# <a id="2-historical-crisis-periods"></a>
#
# ## 2. 历史危机时期
#
# 定义要分析的重大市场压力事件。每个元组的两个端点
# 都对应有实际观测记录的交易日收盘时点。组合收益率按复利在
# `(start close, end close]` 区间内累积，因此期初资本有明确的基准时点，
# 计入的第一笔收益率来自 `start` 之后的第一个交易日。

# %%
# 历史上的主要压力期
STRESS_PERIODS = {
    "2008 GFC Selloff": ("2008-09-02", "2009-03-09"),
    "2010 Flash Crash and Next Session": ("2010-05-05", "2010-05-07"),
    "2011 US Debt Downgrade Selloff": ("2011-08-03", "2011-08-08"),
    "2015 China Devaluation Selloff": ("2015-08-17", "2015-08-25"),
    "2018 Q4 Selloff": ("2018-10-01", "2018-12-24"),
    "2020 COVID Peak-to-Trough": ("2020-02-19", "2020-03-23"),
    "2022 Tightening Jan-to-Oct Selloff": ("2022-01-03", "2022-10-12"),
}
STRESS_PLOT_LABELS = {
    "2008 GFC Selloff": "2008 GFC",
    "2010 Flash Crash and Next Session": "2010 Flash Crash",
    "2011 US Debt Downgrade Selloff": "2011 Debt Downgrade",
    "2015 China Devaluation Selloff": "2015 China Devaluation",
    "2018 Q4 Selloff": "2018 Q4 Selloff",
    "2020 COVID Peak-to-Trough": "2020 COVID",
    "2022 Tightening Jan-to-Oct Selloff": "2022 Tightening",
}

# %% [markdown]
# 下文汇总组合收益率时，要求各资产收益率完整且权重之和为一。
# 这里采用固定权重组合，假设每天收盘时再平衡，未扣除成本。
# 这一假设使不同危机的比较口径一致，但可能高估压力期间实际执行的可行性。


# %%
def aggregate_portfolio_returns(
    asset_returns: pl.DataFrame,
    portfolio_weights: dict[str, float],
) -> pl.DataFrame:
    # 中文说明
    # 使用已校验的每日固定权重汇总完整的资产收益率。
    """Aggregate complete asset returns with validated constant daily weights."""

    if not np.isclose(sum(portfolio_weights.values()), 1.0, rtol=0, atol=1e-12):
        raise ValueError("portfolio weights must sum to one")
    missing_assets = sorted(set(portfolio_weights) - set(asset_returns.columns))
    if missing_assets:
        raise KeyError(f"missing return columns: {missing_assets}")

    selected = asset_returns.select("timestamp", *portfolio_weights)
    invalid = selected.select(
        pl.any_horizontal(
            [pl.col(asset).is_null() | pl.col(asset).is_nan() for asset in portfolio_weights]
        ).any()
    ).item()
    if invalid:
        raise ValueError("portfolio aggregation does not permit missing returns")
    return selected.select(
        "timestamp",
        pl.sum_horizontal(
            [pl.col(asset) * weight for asset, weight in portfolio_weights.items()]
        ).alias("portfolio_return"),
    )


# %% [markdown]
# 压力测试辅助函数将两个边界都视为收盘时点，验证它们是否均为有观测记录的交易日，
# 并报告实际纳入的收益率日期。这样可以避免在边界恰逢节假日或周末时自动改用其他日期，
# 从而在不知不觉中改变所考察的市场时段。


# %%
def slice_stress_window(
    returns: pl.DataFrame,
    start_date: str,
    end_date: str,
) -> tuple[pl.DataFrame, date, date]:
    # 中文说明
    # 选取明确落在 `(start close, end close]` 区间内的收益率日期标签。
    """Select return labels in an explicit `(start close, end close]` interval."""

    if returns.schema.get("timestamp") != pl.Date:
        raise TypeError("stress replay requires canonical daily timestamps with Polars Date dtype")
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    endpoints = returns.filter(pl.col("timestamp").is_in([start, end]))["timestamp"].n_unique()
    if endpoints != 2:
        raise ValueError(f"stress endpoints must be observed sessions: {start} to {end}")
    if start >= end:
        raise ValueError("stress start endpoint must precede the end endpoint")
    period_returns = returns.filter(pl.col("timestamp") > start, pl.col("timestamp") <= end)
    if period_returns.is_empty():
        raise ValueError("stress window contains no return observations")
    return period_returns, start, end


# %% [markdown]
# 区间确定后，分析辅助函数使用经过校验的组合汇总方法，
# 根据连续交易日收盘到收盘的收益率计算压力期统计量。


# %%
def analyze_stress_period(
    returns: pl.DataFrame,
    start_date: str,
    end_date: str,
    portfolio_weights: dict[str, float] | None = None,
) -> dict:
    # 中文说明
    # 分析投资组合在压力期内的表现。
    """Analyze portfolio performance during a stress period."""

    period_returns, start, end = slice_stress_window(returns, start_date, end_date)
    if portfolio_weights is None:
        assets = [column for column in returns.columns if column != "timestamp"]
        portfolio_weights = {symbol: 1 / len(assets) for symbol in assets}
    portfolio_ret = aggregate_portfolio_returns(period_returns, portfolio_weights)
    portfolio_values = portfolio_ret["portfolio_return"].to_numpy()
    cum_return = np.prod(1 + portfolio_values) - 1
    max_dd = max_drawdown(portfolio_values)
    asset_cumulative = {
        asset: np.prod(1 + period_returns[asset].to_numpy()) - 1
        for asset in returns.columns
        if asset != "timestamp"
    }
    return {
        "first_return_label": period_returns["timestamp"].min(),
        "end_close": end,
        "cum_return": cum_return,
        "max_drawdown": max_dd,
        "days": period_returns.height,
        "worst_day": portfolio_values.min(),
        "best_day": portfolio_values.max(),
        "volatility": portfolio_values.std(ddof=1) * np.sqrt(252),
        "asset_returns": asset_cumulative,
    }


# %%
# 用等权重组合分析所有压力期
# 显示文字：历史压力期分析
print("Historical Stress Period Analysis")
print("=" * 70)

stress_results = {}
for name, (start, end) in STRESS_PERIODS.items():
    result = analyze_stress_period(returns, start, end)
    stress_results[name] = result
    # 显示文字：`{name}`：从 `{start}` 收盘至 `{end}` 收盘
    print(f"\n{name}: close {start} to close {end}")
    # 显示文字：收益率日期：`{result['first_return_label']:%Y-%m-%d}` 至 `{result['end_close']:%Y-%m-%d}`（`{result['days']}` 个交易日）
    print(
        f"  Return labels: {result['first_return_label']:%Y-%m-%d} to "
        f"{result['end_close']:%Y-%m-%d} ({result['days']} sessions)"
    )
    # 显示文字：组合收益率：    `{result['cum_return'] * 100:+.2f}`%
    print(f"  Portfolio:    {result['cum_return'] * 100:+.2f}%")
    # 显示文字：最大回撤： `{result['max_drawdown'] * 100:.2f}`%
    print(f"  Max Drawdown: {result['max_drawdown'] * 100:.2f}%")
    # 显示文字：最差单日收益率：    `{result['worst_day'] * 100:.2f}`%
    print(f"  Worst Day:    {result['worst_day'] * 100:.2f}%")
    # 显示文字：波动率：   `{result['volatility'] * 100:.1f}`%（年化）
    print(f"  Volatility:   {result['volatility'] * 100:.1f}% (ann.)")

# %% [markdown]
# 历史重演展示了当资产间的相关性趋同、防御性持仓与股票一同承压时，分散化组合会有怎样的表现。
# 下图便于比较不同危机中各类资产的
# 受损情况。

# %%
# 绘制压力期收益率图
stress_df = pl.DataFrame(
    [
        {
            "Period": name,
            "Period Return": result["cum_return"] * 100,
            **{SYMBOLS[symbol]: value * 100 for symbol, value in result["asset_returns"].items()},
        }
        for name, result in stress_results.items()
    ]
)
stress_long = stress_df.unpivot(
    index="Period", variable_name="Asset", value_name="Return"
).to_pandas()

# 显示文字：没有哪一种资产能抵御历史上所有压力期的冲击
fig = px.bar(
    stress_long,
    x="Period",
    y="Return",
    color="Asset",
    barmode="group",
    title="No single asset defends every historical stress window",
    color_discrete_sequence=[
        COLORS["blue"],
        COLORS["amber"],
        COLORS["slate"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["neutral"],
        COLORS["blue_light"],
    ],
)
# 显示文字：压力期
# 显示文字：收益率 (%)
fig.update_layout(
    xaxis_title="Stress Period",
    yaxis_title="Return (%)",
    height=520,
    margin={"b": 100},
)
fig.update_xaxes(
    tickmode="array",
    tickvals=list(STRESS_PLOT_LABELS),
    ticktext=list(STRESS_PLOT_LABELS.values()),
    tickangle=-20,
    automargin=True,
)
# 显示文字：分组柱状图展示了各资产在每个历史压力窗口的收益率。在股市主导的抛售和 2022 年利率主导的抛售中，资产收益率的排名不同。2022 年，长久期债券的收益率与股票一样转为负值，未能抵消股票损失。
show_plotly_with_alt(
    fig,
    "Grouped bars of return by asset for each historical stress window. The ordering of the assets differs between the equity-led selloffs and the 2022 rate-led one, where the long-duration bond bars turn negative alongside the equity bars instead of offsetting them.",
)

# %% [markdown]
# 分组柱状图揭示了风险治理中的一个要点：哪些配置能抵御冲击、哪些配置会受损，
# 因危机类型而有很大差异。因此，仅凭一次历史事件不足以确定
# 风险限额的大小。

# %% [markdown]
# <a id="3-portfolio-comparison-under-stress"></a>
#
# ## 3. 压力下的投资组合比较
#
# 比较不同投资组合配置在压力期的表现。

# %%
# 定义投资组合配置
PORTFOLIOS = {
    "60/40 Stocks/Bonds": {"SPY": 0.60, "AGG": 0.40},
    "All Weather": {"SPY": 0.30, "TLT": 0.40, "GLD": 0.15, "VNQ": 0.15},
    "Aggressive Equity": {"SPY": 0.60, "EFA": 0.20, "EEM": 0.20},
    "Defensive": {"AGG": 0.40, "TLT": 0.30, "GLD": 0.20, "SPY": 0.10},
}

# %% [markdown]
# 比较函数对每种配置使用相同的收盘起止时点和固定权重汇总方法，
# 输出的表格中，每行对应一个组合在一个窗口内的结果。


# %%
def compare_portfolios_stress(
    returns: pl.DataFrame,
    portfolios: dict[str, dict[str, float]],
    stress_periods: dict[str, tuple],
) -> pl.DataFrame:
    # 中文说明
    # 比较各投资组合在不同压力期的表现。
    """Compare portfolio performance across stress periods."""
    results = []

    for period_name, (start, end) in stress_periods.items():
        for port_name, weights in portfolios.items():
            result = analyze_stress_period(returns, start, end, weights)
            results.append(
                {
                    "Period": period_name,
                    "Portfolio": port_name,
                    "Return": result["cum_return"] * 100,
                    "Max DD": result["max_drawdown"] * 100,
                    "Worst Day": result["worst_day"] * 100,
                }
            )

    return pl.DataFrame(results)


# %%
comparison_df = compare_portfolios_stress(returns, PORTFOLIOS, STRESS_PERIODS)

pivot_return = comparison_df.pivot(on="Portfolio", index="Period", values="Return")
portfolio_order = list(PORTFOLIOS)
pivot_return_pd = pivot_return.to_pandas().set_index("Period")

# %% [markdown]
# 在相同的危机窗口比较不同配置，可以看出防范下跌与参与市场行情之间的权衡。
# 防御型配置在股市崩盘中损失较少，但一旦压力来自利率而非经济增长，
# 这类配置就未必总是表现最好。

# %%
# 压力期表现热力图
fig = go.Figure(
    data=go.Heatmap(
        z=pivot_return.select(portfolio_order).to_numpy(),
        x=portfolio_order,
        y=pivot_return["Period"].to_list(),
        colorscale=ml4t_diverging(),
        zmid=0,
        text=np.round(pivot_return.select(portfolio_order).to_numpy(), 1),
        texttemplate="%{text}%",
        textfont={"size": 10},
    )
)

# 显示文字：当债券能分散股票下跌风险时，防御型配置最有效
# 显示文字：投资组合
# 显示文字：压力窗口
fig.update_layout(
    title="Defensive allocations help most when bonds diversify equity losses",
    height=450,
    xaxis_title="Portfolio",
    yaxis_title="Stress window",
    margin={"l": 155},
)
fig.update_yaxes(
    tickmode="array",
    tickvals=list(STRESS_PLOT_LABELS),
    ticktext=list(STRESS_PLOT_LABELS.values()),
    automargin=True,
)
# 显示文字：热力图以颜色表示各配置在不同危机窗口的收益率。最严重的损失集中在股市主导的危机中股票权重较高的配置上。
show_plotly_with_alt(
    fig,
    "A heatmap of allocation against crisis window, coloured by return, with the deepest losses concentrated in the equity-heavy allocations during the equity-led crises.",
)

# %% [markdown]
# 这张热力图便于风险委员会快速掌握全貌：哪些组合在多次历史危机中都表现稳健，
# 哪些组合只有在特定类型的危机中才表现良好，一目了然。

# %% [markdown]
# <a id="4-hypothetical-scenario-analysis"></a>
#
# ## 4. 假设情景分析
#
# 创建用户定义的压力情景，检验投资组合抵御冲击的能力。这些冲击向量描述了
# 人为设定的各资产同步变动。它们并非由协方差矩阵估计得出，
# 也不应解读为经过统计校准的相关冲击。


# %% [markdown]
# 假设情景使我们能够检验投资组合面对合理但与任何一个历史窗口都不完全相同的冲击时的风险敞口。
# 我们先定义一个简单的情景对象。


# %%
@dataclass
class StressScenario:
    # 中文说明
    # 用户定义的压力情景。
    """User-defined stress scenario."""

    name: str
    shocks: dict[str, float]  # 资产 -> 冲击幅度
    description: str = ""


# %%
# 定义假设情景
SCENARIOS = [
    StressScenario(
        name="Equity Crash (-30%)",
        shocks={
            "SPY": -0.30,
            "EFA": -0.35,
            "EEM": -0.40,
            "VNQ": -0.25,
            "AGG": 0.02,
            "TLT": 0.10,
            "GLD": 0.05,
        },
        description="Major equity selloff, flight to quality",
    ),
    StressScenario(
        name="Rising Rates (+200bps)",
        shocks={
            "SPY": -0.10,
            "EFA": -0.08,
            "EEM": -0.15,
            "VNQ": -0.20,
            "AGG": -0.10,
            "TLT": -0.25,
            "GLD": -0.05,
        },
        description="Fed tightening, bond selloff",
    ),
]

# %%
SCENARIOS.append(
    StressScenario(
        name="Stagflation",
        shocks={
            "SPY": -0.20,
            "EFA": -0.25,
            "EEM": -0.30,
            "VNQ": -0.15,
            "AGG": -0.05,
            "TLT": -0.10,
            "GLD": 0.20,
        },
        description="High inflation + recession",
    ),
)

# %%
SCENARIOS.extend(
    [
        StressScenario(
            name="Deflation Crisis",
            shocks={
                "SPY": -0.25,
                "EFA": -0.30,
                "EEM": -0.35,
                "VNQ": -0.30,
                "AGG": 0.05,
                "TLT": 0.20,
                "GLD": -0.10,
            },
            description="Severe deflation, long bonds rally",
        ),
        StressScenario(
            name="EM Crisis",
            shocks={
                "SPY": -0.10,
                "EFA": -0.15,
                "EEM": -0.40,
                "VNQ": -0.05,
                "AGG": 0.02,
                "TLT": 0.05,
                "GLD": 0.10,
            },
            description="Emerging market contagion",
        ),
    ]
)

# %% [markdown]
# 计算情景对组合的影响，只需对各资产的冲击加权求和。
# 将这部分计算逻辑独立出来，便于审核和复用情景表。


# %%
def apply_scenario(
    portfolio_weights: dict[str, float],
    scenario: StressScenario,
) -> dict:
    # 中文说明
    # 计算压力情景对投资组合的影响。
    """Calculate portfolio impact from a stress scenario."""
    if not np.isclose(sum(portfolio_weights.values()), 1.0, rtol=0, atol=1e-12):
        raise ValueError("portfolio weights must sum to one")
    missing_shocks = sorted(set(portfolio_weights) - set(scenario.shocks))
    if missing_shocks:
        raise KeyError(f"scenario is missing shocks for: {missing_shocks}")
    portfolio_shock = sum(
        weight * scenario.shocks[asset] for asset, weight in portfolio_weights.items()
    )

    return {
        "scenario": scenario.name,
        "portfolio_shock": portfolio_shock,
        "description": scenario.description,
    }


# %%
# 将各情景应用于所有投资组合
# 显示文字：假设情景分析
print("Hypothetical Scenario Analysis")
print("=" * 70)

scenario_results = []
for scenario in SCENARIOS:
    print(f"\n{scenario.name}: {scenario.description}")
    for port_name, weights in PORTFOLIOS.items():
        result = apply_scenario(weights, scenario)
        scenario_results.append(
            {
                "Scenario": scenario.name,
                "Portfolio": port_name,
                "Impact": result["portfolio_shock"] * 100,
            }
        )
        print(f"  {port_name}: {result['portfolio_shock'] * 100:+.1f}%")

scenario_df = pl.DataFrame(scenario_results)

# %% [markdown]
# 要检验投资组合是否在无意中押注于单一宏观判断，例如利率下降或通胀温和，
# 最快的方法是查看情景表。

# %%
# 绘制情景影响图
pivot_scenario = scenario_df.pivot(on="Portfolio", index="Scenario", values="Impact")

fig = go.Figure(
    data=go.Heatmap(
        z=pivot_scenario.select(portfolio_order).to_numpy(),
        x=portfolio_order,
        y=pivot_scenario["Scenario"].to_list(),
        colorscale=ml4t_diverging(),
        zmid=0,
        text=np.round(pivot_scenario.select(portfolio_order).to_numpy(), 1),
        texttemplate="%{text}%",
    )
)

# 显示文字：人为设定的同步冲击揭示了各投资组合依赖哪些宏观条件
# 显示文字：投资组合
fig.update_layout(
    title="Hand-authored simultaneous shocks expose each portfolio's macro dependency",
    height=400,
    xaxis_title="Portfolio",
    yaxis_title="Scenario",
    margin={"l": 135},
)
fig.update_yaxes(automargin=True)
# 显示文字：热力图以颜色表示模型算出的各个自设情景对不同配置的影响。利率冲击所在行呈现的配置间差异，与股票冲击各行不同。
show_plotly_with_alt(
    fig,
    "A heatmap of allocation against hand-authored scenario, coloured by modelled impact. The rate-shock row separates the allocations differently from the equity-shock rows.",
)

# %% [markdown]
# 假设情景热力图补充了历史热力图：我们可以考察同一个分散化问题，
# 只是冲击来自我们主动选择的情景，而非历史上实际发生的事件。

# %% [markdown]
# <a id="5-univariate-portfolio-return-student-t-monte-carlo"></a>
#
# ## 5. 投资组合收益率的单变量 Student-t 蒙特卡洛模拟
#
# 根据全样本均值、方差和超额峰度拟合对称 Student-t 分布，模拟*投资组合收益率序列*，
# 而非底层资产收益率。每日抽样独立同分布：模型未纳入序列依赖、
# 波动聚集、市场状态转换和资产间依赖关系的变化。
# 固定权重意味着每天再平衡，收益未扣除成本。Student-t 分布的支撑集
# 没有下界，而简单收益率的损失极限是亏光全部本金。
# 如果给定随机种子生成的样本触及或越过这一边界，代码会抛出异常，
# 避免对不可能的路径计算复合收益。


# %%
def student_t_parameters(excess_kurtosis: float, target_std: float) -> tuple[float, float]:
    # 中文说明
    # 返回 Student-t 分布的自由度及与目标方差匹配的尺度参数。
    """Return Student-t degrees of freedom and variance-matched scale."""

    if excess_kurtosis <= 0:
        raise ValueError("a Student-t distribution cannot match non-positive excess kurtosis")
    if target_std <= 0:
        raise ValueError("target standard deviation must be positive")
    df_t = 6 / excess_kurtosis + 4
    scale_t = target_std * np.sqrt((df_t - 2) / df_t)
    implied_variance = scale_t**2 * df_t / (df_t - 2)
    np.testing.assert_allclose(implied_variance, target_std**2, rtol=1e-12, atol=0)
    return df_t, scale_t


# %% [markdown]
# 局部随机数生成器在抽样中落实独立同分布假设，并检查取值范围。
# 它返回抽取的日收益率路径及拟合参数，遇到无效的简单收益率便不再计算复合收益。


# %%
def simulate_student_t_paths(
    mu: float,
    sigma: float,
    excess_kurtosis: float,
    n_simulations: int,
    horizon_days: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    # 中文说明
    # 使用与目标方差匹配的尺度参数，从对称 Student-t 分布独立同分布抽样，生成收益率路径。
    """Draw iid symmetric Student-t paths with variance-matched scale."""

    df_t, scale_t = student_t_parameters(excess_kurtosis, sigma)
    rng = np.random.default_rng(seed)
    simulated_daily = stats.t.rvs(
        df_t,
        loc=mu,
        scale=scale_t,
        size=(n_simulations, horizon_days),
        random_state=rng,
    )
    support_violations = int((simulated_daily <= -1).sum())
    if support_violations:
        raise ValueError(f"Student-t sampled {support_violations} simple returns at or below -100%")
    return simulated_daily, df_t, scale_t


# %% [markdown]
# 尾部统计与抽样分开处理，以明确计算口径。VaR 是模拟累计收益率的下侧分位数。
# CVaR 取所设第一个置信水平对应的 VaR 为阈值，计算累计收益率小于或等于该阈值的
# 所有路径的平均累计收益率。


# %%
def summarize_simulated_returns(
    simulated_cum: np.ndarray,
    confidence_levels: tuple[float, ...],
) -> dict[str, float]:
    # 中文说明
    # 汇总模拟累计收益率的尾部统计量。
    """Summarize simulated cumulative-return tails."""

    var_results = {
        f"VaR_{level:.1%}": np.percentile(simulated_cum, (1 - level) * 100)
        for level in confidence_levels
    }
    cvar_95 = simulated_cum[simulated_cum <= var_results["VaR_95.0%"]].mean()
    return {
        "mean": simulated_cum.mean(),
        "min": simulated_cum.min(),
        **var_results,
        "CVaR_95": cvar_95,
    }


# %% [markdown]
# 组合层面的封装函数按复利累积各路径的日收益率，附上拟合诊断指标，
# 并保留原始模拟分布以供绘图比较。


# %%
def monte_carlo_stress_test(
    returns: pl.DataFrame,
    portfolio_weights: dict[str, float],
    n_simulations: int = N_SIMULATIONS,
    horizon_days: int = HORIZON_DAYS,
    confidence_levels: tuple[float, ...] = CONFIDENCE_LEVELS,
    seed: int = SEED,
) -> dict:
    # 中文说明
    # 用单变量 Student-t 蒙特卡洛模拟估计组合收益率的尾部 VaR/CVaR。
    #
    # 从对称 Student-t 分布独立抽样，模拟投资组合收益率。
    # 根据经验超额峰度确定自由度，并调整尺度参数，
    # 使分布的日方差与目标值一致。
    """
    Univariate portfolio-return Student-t Monte Carlo for tail VaR/CVaR.

    Simulate independent symmetric Student-t portfolio returns with degrees
    of freedom matched to empirical excess kurtosis and scale adjusted to
    reproduce the target daily variance.
    """
    portfolio_returns = aggregate_portfolio_returns(returns, portfolio_weights)[
        "portfolio_return"
    ].to_numpy()

    mu = portfolio_returns.mean()
    sigma = portfolio_returns.std(ddof=1)
    empirical_skew = stats.skew(portfolio_returns, bias=False)
    excess_kurtosis = stats.kurtosis(portfolio_returns, fisher=True, bias=False)
    simulated_daily, df_t, scale_t = simulate_student_t_paths(
        mu, sigma, excess_kurtosis, n_simulations, horizon_days, seed
    )
    simulated_cum = (1 + simulated_daily).prod(axis=1) - 1

    return {
        **summarize_simulated_returns(simulated_cum, confidence_levels),
        "df_t": df_t,
        "scale_t": scale_t,
        "empirical_excess_kurtosis": excess_kurtosis,
        "empirical_skew_diagnostic_only": empirical_skew,
        "support_violations": 0,
        "distribution": simulated_cum,
    }


# %%
# 为每个投资组合运行蒙特卡洛模拟
# 显示文字：蒙特卡洛压力测试：`{N_SIMULATIONS:,}` 条路径，每条覆盖 `{HORIZON_DAYS}` 个交易日
print(f"Monte Carlo stress test: {N_SIMULATIONS:,} paths over {HORIZON_DAYS} trading days")
print("=" * 70)

mc_results = {}
for port_name, weights in PORTFOLIOS.items():
    result = monte_carlo_stress_test(returns, weights)
    mc_results[port_name] = result

    print(f"\n{port_name}:")
    print(f"  Expected:    {result['mean'] * 100:+.2f}%")
    print(f"  95% VaR:     {result['VaR_95.0%'] * 100:.2f}%")
    print(f"  99% VaR:     {result['VaR_99.0%'] * 100:.2f}%")
    print(f"  99.9% VaR:   {result['VaR_99.9%'] * 100:.2f}%")
    print(f"  95% CVaR:    {result['CVaR_95'] * 100:.2f}%")
    # 显示文字：最差结果：  `{result['min'] * 100:.2f}`%
    print(f"  Worst Case:  {result['min'] * 100:.2f}%")
    # 显示文字：Student-t 自由度：`{result['df_t']:.2f}`（对称分布，未拟合偏度）
    print(f"  Student-t df: {result['df_t']:.2f} (symmetric; skew not fitted)")
    # 显示文字：超出允许取值范围的样本数：`{result['support_violations']}`
    print(f"  Support violations: {result['support_violations']}")

# %% [markdown]
# 这部分蒙特卡洛模拟并不预测下一次危机。它在对称且独立同分布的假设下，根据组合收益率的
# 全样本矩给出一种可能的尾部范围。经验偏度仅作为诊断指标展示，
# 对称 Student-t 分布并不拟合偏度。

# %%
# 绘制收益率分布图
fig = go.Figure()

for port_name, result in mc_results.items():
    fig.add_trace(
        go.Histogram(x=result["distribution"] * 100, name=port_name, opacity=0.55, nbinsx=100)
    )

fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])

# 显示文字：独立同分布的 Student-t 模拟揭示了各配置 20 日尾部损失的严重程度
# 显示文字：收益率 (%)
# 显示文字：频数
fig.update_layout(
    title="IID Student-t simulations reveal allocation-specific 20-day tail severity",
    xaxis_title="Return (%)",
    yaxis_title="Frequency",
    barmode="overlay",
    height=450,
    colorway=ml4t_palette(4, categorical=True),
)
# 显示文字：四幅叠加的直方图分别展示四种配置的模拟二十日累计收益率，零收益率处以虚线标出。股票权重较高的配置，其分布明显向两端延伸得更远。
show_plotly_with_alt(
    fig,
    "Four overlapping histograms of simulated twenty-day cumulative return, one per allocation, with a dashed line at zero. The equity-heavy distributions are visibly wider on both sides.",
)

# %% [markdown]
# 这些模拟分布最适合用来比较不同配置的尾部损失，并按严重程度排序。
# 应重点考察左尾，因为资本约束和治理约束会在这里起作用。

# %% [markdown]
# **各投资组合的分布参数。** 当经验超额峰度满足
# $\kappa > 0$ 时，Student-t 分布的自由度为 $\nu = 6 / \kappa + 4$。
# 其尺度参数为 $s = \sigma\sqrt{(\nu-2)/\nu}$，这一取值能保持目标日方差，
# 因为 $\operatorname{Var}(T)=s^2\nu/(\nu-2)$。$\nu$ 越小，
# 尾部就越厚。由于拟合的分布对称，偏度仅用于诊断。

# %% tags=["results"]
mc_df_table = pl.DataFrame(
    [
        {
            "portfolio": name,
            "df_t": result["df_t"],
            "excess_kurtosis": result["empirical_excess_kurtosis"],
            "empirical_skew_diagnostic_only": result["empirical_skew_diagnostic_only"],
            "support_violations": result["support_violations"],
        }
        for name, result in mc_results.items()
    ]
)
display(mc_df_table.to_pandas().round(3))

# %% [markdown]
# <a id="6-sensitivity-analysis"></a>
#
# ## 6. 敏感性分析
#
# 检验参数变化时投资组合的表现如何变化。


# %%
def sensitivity_analysis(
    returns: pl.DataFrame,
    base_weights: dict[str, float],
    asset_to_vary: str,
    weight_range: np.ndarray,
    adjust_asset: str,  # 改变目标资产权重时需要相应调整权重的资产
) -> pl.DataFrame:
    # 中文说明
    # 分析投资组合指标对权重变化的敏感性。
    #
    # 提高一种资产的权重时，将另一种资产的权重下调相同的百分点。
    """
    Analyze sensitivity of portfolio metrics to weight changes.

    When increasing one asset's weight, decrease another's proportionally.
    """
    results = []

    for new_weight in weight_range:
        # 调整权重
        weights = base_weights.copy()
        weight_change = new_weight - base_weights[asset_to_vary]
        weights[asset_to_vary] = new_weight
        weights[adjust_asset] = base_weights[adjust_asset] - weight_change

        port_returns = aggregate_portfolio_returns(returns, weights)["portfolio_return"].to_numpy()
        annual_ret = port_returns.mean() * 252
        annual_vol = port_returns.std(ddof=1) * np.sqrt(252)
        sharpe = annual_ret / annual_vol
        max_dd = max_drawdown(port_returns)

        results.append(
            {
                "weight": new_weight,
                "annual_return": annual_ret,
                "volatility": annual_vol,
                "sharpe": sharpe,
                "max_drawdown": max_dd,
            }
        )

    return pl.DataFrame(results)


# %% [markdown]
# 敏感性分析每次单独考察一项设计选择。这里改变简单 60/40 组合中的股票权重，
# 观察收益率、波动率和回撤如何随之变化。

# %%
# 敏感性分析：改变 60/40 组合中的股票（SPY）配置比例
base_60_40 = {"SPY": 0.60, "AGG": 0.40}
weight_range = np.linspace(0.20, 0.80, 13)

sensitivity_df = sensitivity_analysis(returns, base_60_40, "SPY", weight_range, "AGG")
sensitivity_pd = sensitivity_df.to_pandas()

# %% [markdown]
# 四项指标分别绘制在共用横轴的四幅子图中。它们的计量单位不同，
# 彼此不能直接比较；如果共用同一纵轴刻度，
# 就容易让人误以为可以直接比较。

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Return vs Equity %",
        "Volatility vs Equity %",
        "Sharpe vs Equity %",
        "Max DD vs Equity %",
    ],
)

fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["annual_return"] * 100,
        mode="lines+markers",
        line_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)

_ = fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["volatility"] * 100,
        mode="lines+markers",
        line_color=COLORS["amber"],
    ),
    row=1,
    col=2,
)

# %% [markdown]
# 先将上排子图保留在内存中，待下排也绘制完毕后，笔记本才渲染整张图。
# 这样可避免输出不完整的 Plotly 中间图。

# %%
fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["sharpe"],
        mode="lines+markers",
        line_color=COLORS["slate"],
    ),
    row=2,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["max_drawdown"] * 100,
        mode="lines+markers",
        line_color=COLORS["negative"],
    ),
    row=2,
    col=2,
)

# 显示文字：SPY 权重 (%)
fig.update_xaxes(title_text="SPY weight (%)", row=1, col=1)
fig.update_xaxes(title_text="SPY weight (%)", row=1, col=2)
fig.update_xaxes(title_text="SPY weight (%)", row=2, col=1)
fig.update_xaxes(title_text="SPY weight (%)", row=2, col=2)
# 显示文字：年化收益率 (%)
fig.update_yaxes(title_text="Annualized return (%)", row=1, col=1)
# 显示文字：年化波动率 (%)
fig.update_yaxes(title_text="Annualized volatility (%)", row=1, col=2)
# 显示文字：夏普比率
fig.update_yaxes(title_text="Sharpe ratio", row=2, col=1)
# 显示文字：最大回撤 (%)
fig.update_yaxes(
    title_text="Maximum drawdown (%)",
    range=[sensitivity_df["max_drawdown"].min() * 110, 0],
    row=2,
    col=2,
)
# 显示文字：股票权重的变化揭示了收益与回撤之间的权衡
fig.update_layout(
    title="Equity weight exposes the return-drawdown tradeoff", height=650, showlegend=False
)
# 显示文字：四幅子图分别展示年化收益率、年化波动率、夏普比率和最大回撤与股票权重的关系。各图使用相同的横轴范围和各自的纵轴刻度。随着股票权重增加，收益率和波动率上升，夏普比率下降，回撤加深。
show_plotly_with_alt(
    fig,
    "Four panels of annualized return, annualized volatility, Sharpe ratio and maximum drawdown against equity weight, each on its own vertical scale over the same horizontal range. Return and volatility rise with equity weight while the Sharpe ratio falls and the drawdown deepens.",
)

# %% [markdown]
# 这组图从权衡边界的角度考察压力管理，而不寻求单一最优解。它展示了随着股票权重上升，
# 收益率、波动率、风险调整后表现和回撤如何一同变化，
# 并不假设使样本内夏普比率最高的配置在样本外仍然最优。

# %% [markdown]
# <a id="7-regime-based-stress-analysis-with-lagged-state"></a>
#
# ## 7. 基于滞后市场状态的压力分析
#
# 用于标注 $t$ 日收益率的市场状态，必须在该日收益实现前就能确定。
# 因此，趋势和波动率均使用此前已结束的 60 个 SPY 交易日计算。判断高波动的基准
# 是用扩展窗口计算的回看期波动率中位数，同样滞后一个交易日。这种仅依据当时信息确定的状态
# 既避免了使用全样本中位数造成的前视偏差，也避免了使用当日收益率造成的内生性问题。
# 这些标签只是一条简单诊断规则的结果，并非经过优化或验证的交易信号。


# %%
def classify_regime(returns: pl.DataFrame, lookback: int = REGIME_LOOKBACK) -> pl.DataFrame:
    # 中文说明
    # 根据截至 t-1 日收盘时已知的 SPY 状态，对 t 日进行分类。
    """Classify day t from SPY state available through the close of t-1."""

    values = returns["SPY"].to_numpy()
    trailing_vol = np.full(values.size, np.nan)
    labels: list[str | None] = [None] * values.size
    for end in range(lookback - 1, values.size):
        trailing_vol[end] = values[end - lookback + 1 : end + 1].std(ddof=1) * np.sqrt(252)

    for t in range(lookback, values.size):
        historical_vol = trailing_vol[:t][np.isfinite(trailing_vol[:t])]
        if historical_vol.size < lookback:
            continue
        trend = values[t - lookback : t].mean() * 252
        volatility = trailing_vol[t - 1]
        vol_reference = np.median(historical_vol)
        if trend < BEAR_TREND_THRESHOLD:
            labels[t] = "Bear"
        elif trend > BULL_TREND_THRESHOLD and volatility < vol_reference:
            labels[t] = "Bull"
        elif volatility > vol_reference * HIGH_VOL_MULTIPLE:
            labels[t] = "High Vol"
        else:
            labels[t] = "Calm"

    return pl.DataFrame({"timestamp": returns["timestamp"], "regime": labels})


# %% tags=["results"]
# 使用 SPY 划分市场状态
regimes = classify_regime(returns.select("timestamp", "SPY"))

# 显示文字：市场状态分布
print("Market Regime Distribution")
print("=" * 40)
display(regimes.group_by("regime", maintain_order=True).len().to_pandas())

# %% [markdown]
# 统计各市场状态的观测数，可以判断样本是否以平稳市场为主，还是包含足够多的压力期观测，
# 足以让不同状态之间的比较具有参考价值。

# %% [markdown]
# 下面的辅助函数根据上述市场状态标签，分别汇总投资组合在各状态下的表现。


# %%
def analyze_by_regime(
    returns: pl.DataFrame,
    regimes: pl.DataFrame,
    portfolio_weights: dict[str, float],
) -> pl.DataFrame:
    # 中文说明
    # 按滞后市场状态计算投资组合的单日条件指标。
    """Calculate conditional one-day portfolio metrics by lagged regime."""

    aligned = aggregate_portfolio_returns(returns, portfolio_weights).join(regimes, on="timestamp")
    return (
        aligned.drop_nulls("regime")
        .group_by("regime", maintain_order=True)
        .agg(
            pl.len().alias("Days"),
            (pl.col("portfolio_return").mean() * 252 * 100).alias("Ann Return"),
            (pl.col("portfolio_return").std() * np.sqrt(252) * 100).alias("Ann Vol"),
            (
                pl.col("portfolio_return").mean() / pl.col("portfolio_return").std() * np.sqrt(252)
            ).alias("Sharpe"),
            (pl.col("portfolio_return").min() * 100).alias("Worst Day"),
        )
        .filter(pl.col("Days") > 20)
        .rename({"regime": "Regime"})
    )


# %% tags=["results"]
# 按市场状态分析各投资组合
# 显示文字：不同市场状态下的表现
print("\nPerformance by Market Regime")
print("=" * 70)

regime_results = {}
regime_tables = []
for port_name, weights in PORTFOLIOS.items():
    regime_df = analyze_by_regime(returns, regimes, weights)
    regime_results[port_name] = regime_df
    regime_tables.append(regime_df.with_columns(pl.lit(port_name).alias("Portfolio")))

regime_summary = pl.concat(regime_tables).select(
    "Portfolio", "Regime", "Days", "Ann Return", "Ann Vol", "Sharpe", "Worst Day"
)
display(regime_summary.to_pandas().round(2))

# %% [markdown]
# 分状态计算的单日指标将静态压力测试与随时间变化的风险联系起来。
# 一个组合的全样本平均表现可能尚可，但在熊市或高波动状态下，
# 收益率仍可能很差。这里有意省略了最大回撤，因为把同一状态下
# 互不连续的交易日拼接起来，会虚构出一条没有投资者实际经历过的财富路径。

# %% [markdown]
# <a id="8-stress-test-summary-report"></a>
#
# ## 8. 压力测试汇总报告
#
# 一张简洁的决策表汇集了每种配置表现最差的历史窗口、冲击最严重的自设情景以及
# 模拟尾部指标，无需重新计算或重复展示前面各节的内容。


# %% tags=["results"]
summary_rows = []
for portfolio_name in PORTFOLIOS:
    historical = (
        comparison_df.filter(pl.col("Portfolio") == portfolio_name)
        .sort("Return")
        .row(0, named=True)
    )
    hypothetical = (
        scenario_df.filter(pl.col("Portfolio") == portfolio_name).sort("Impact").row(0, named=True)
    )
    mc = mc_results[portfolio_name]
    summary_rows.append(
        {
            "Portfolio": portfolio_name,
            "Worst Historical Window": historical["Period"],
            "Historical Return (%)": historical["Return"],
            "Worst Hand-Authored Scenario": hypothetical["Scenario"],
            "Scenario Impact (%)": hypothetical["Impact"],
            "Simulated 95% VaR (%)": mc["VaR_95.0%"] * 100,
            "Simulated 95% CVaR (%)": mc["CVaR_95"] * 100,
        }
    )

stress_report = pl.DataFrame(summary_rows)
display(stress_report.to_pandas().round(2))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %% tags=["results"]
gfc = pivot_return_pd.loc["2008 GFC Selloff"]
tightening = pivot_return_pd.loc["2022 Tightening Jan-to-Oct Selloff"]
tail_cvar = {name: result["CVaR_95"] * 100 for name, result in mc_results.items()}
aggressive_bear = (
    regime_results["Aggressive Equity"].filter(pl.col("Regime") == "Bear").row(0, named=True)
)
gfc_best, gfc_worst = gfc.idxmax(), gfc.idxmin()
tightening_best, tightening_worst = tightening.idxmax(), tightening.idxmin()
tail_best = max(tail_cvar, key=tail_cvar.get)
tail_worst = min(tail_cvar, key=tail_cvar.get)
# 显示文字：在 2008 年的抛售中，`{gfc_best}` 的收益率为 `{gfc[gfc_best]:+.1f}`%，`{gfc_worst}` 的收益率为 `{gfc[gfc_worst]:+.1f}`%。在 2022 年的货币紧缩期，各配置的排名发生变化：`{tightening_best}` 的收益率为 `{tightening[tightening_best]:+.1f}`%，`{tightening_worst}` 的收益率为 `{tightening[tightening_worst]:+.1f}`%。模拟预期损失的范围从 `{tail_cvar[tail_best]:.1f}`%（`{tail_best}`）到 `{tail_cvar[tail_worst]:.1f}`%（`{tail_worst}`）。进取型股票组合在熊市状态下观测到的最差单日收益率为 `{aggressive_bear['Worst Day']:.1f}`%。
display(
    Markdown(
        f"In the 2008 selloff, {gfc_best} returned {gfc[gfc_best]:+.1f}% against "
        f"{gfc_worst}'s {gfc[gfc_worst]:+.1f}%. In the 2022 tightening the ordering changed: "
        f"{tightening_best} returned {tightening[tightening_best]:+.1f}% and "
        f"{tightening_worst} returned {tightening[tightening_worst]:+.1f}%. Simulated expected "
        f"shortfall runs from {tail_cvar[tail_best]:.1f}% for {tail_best} to "
        f"{tail_cvar[tail_worst]:.1f}% for {tail_worst}. Aggressive Equity's worst observed day "
        f"in a Bear state was {aggressive_bear['Worst Day']:.1f}%."
    )
)

# %% [markdown]
# 1. **重演多场危机，因为不同危机的冲击机制并不相同。** 2008 年，起到保护作用的是没有股票敞口的资产；
#    到了 2022 年，同样的资产却成了损失来源，因为这一次受冲击的是利率而非经济增长。
#    如果只用一个历史窗口测试某项配置，
#    就只检验了它面对一种冲击机制时的表现。
#
# 2. **设定情景时，要写明所有资产同时受到的冲击，不能只写一种资产。** 危机会同时影响所有资产，
#    资产间的相关性也随之变化。如果只对一项持仓施加冲击，让其他持仓沿用历史关系，
#    就会低估损失，原因恰恰在于这种做法保留了
#    危机中会消失的分散化效应。
#
# 3. **先让模拟的尾部与数据匹配，再解读分位数。** 即使校准到相同的均值和方差，
#    正态抽样仍会低估这里的每一项尾部损失，因为日收益率出现极端值的概率
#    远高于正态分布所允许的水平。最起码要根据观测到的超额峰度确定自由度，
#    并重新调整尺度以保持方差。
#
# 4. **说明模拟忽略了什么。** 独立的每日抽样没有波动聚集、没有市场状态转换，
#    也没有资产间依赖关系的变化。换言之，塑造真实危机的这些机制，
#    模拟一个也没包含。模拟结果仅根据分布矩给出一个尾部范围，
#    并非未来结果的概率分布。
#
# 5. **划分某一天的市场状态，只使用该日之前已知的信息。** 这里计算趋势和波动率时，
#    数据都只用到前一个收盘时点，而用作比较基准的数据窗口随时间扩展。
#    如果状态标签使用当天自身的收益率，任何条件风险指标看起来
#    都会比实际情况好得多。
#
# 6. **解读最极端的分位数时，要考虑有多少条路径支撑估计。** 这里报告的最高置信水平
#    所对应的分位数仅由少数几条模拟路径估计，因此结果会随随机种子变化。
#    报告时应只给出其数量级，或者抽取足够多的路径，使估计稳定下来。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 历史窗口的起止日期由人工选定。将一个边界移动几周，就会改变该次重演中各项收益率，
#   而这里并未检验比较结果对这些日期有多敏感。
# - 自设情景体现了对冲击可能呈现何种形态的判断。这些情景内部自洽，
#   但未经任何校准。
# - 模拟使用整个样本拟合一个对称分布。实际收益率存在偏度，
#   这里将其作为诊断指标报告，但拟合对称分布时并未使用它。
# - 固定权重意味着假设组合每天都能无成本再平衡。在危机期间每日再平衡，
#   意味着在流动性最差时交易量最大。`18_transaction_costs` 对此计入了成本，
#   本笔记本则未计入。
# - 市场状态阈值是参照样本自身的波动率分布选取的整值，因此这些状态
#   是相对于该时期实际出现过的市场状况而言的。
#
# **下一节**: `07_drift_detection` 从离线情景测试转向监控实盘模型，
# 以便发现模型输入何时开始偏离训练时的数据。
#
# **对应书中章节**: 第 19 章，第 19.6 节。
