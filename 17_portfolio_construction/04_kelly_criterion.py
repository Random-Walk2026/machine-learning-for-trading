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
# <a id="how-much-to-bet-and-why-the-answer-is-unusable-as-given"></a>
#
# # 应押上多少资金，为何算出的答案不能直接使用
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 前面的笔记本研究应持有哪些资产。本篇讨论另一个问题：应让账户中多大比例的资金承担风险？它有一个明确的数学答案，即选择使期末财富对数的期望最大化的比例。凯利最初针对赔率已知的抛硬币赌局推导出这一结论，同一思路也可以推广到连续收益和多资产组合。
#
# 推导是严格的，但将估计得到的市场参数代入后，不能直接照用算出的结果。从抛硬币一路推导到多资产组合，原因就会显现出来。公式本身没有错，只是它优化增长，目标中没有破产项，也没有借款上限，而最终仓位又与无人能精确估计的预期收益率成正比。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 推导二元赌局的最优下注比例，通过模拟说明下注高于或低于该比例时，结果的分布如何变化。
# - 将结果推广到连续收益，说明采用了哪一种近似，以及这种近似在什么条件下成立。
# - 计算多资产解，读出其隐含杠杆，并算出在该杠杆下多大的不利变动足以耗尽账户。
# - 在滚动窗口内重新计算同一比例，判断如此不稳定的估计能否用于实际下单。
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
# 第 17 章第 17.4 节（定义基准配置方法）。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# - `02_mean_variance_optimization`，了解协方差估计及其不稳定性。
# - 基础概率知识：期望、方差及乘积的对数。

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %%
# 中文说明
# 推导并应用不确定性下的凯利仓位管理方法。
"""Derive and apply Kelly position sizing under uncertainty."""

from collections.abc import Callable

import numpy as np
import plotly.graph_objects as go
import polars as pl
import sympy
from IPython.display import Markdown, display

# 投资组合分析
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from plotly.subplots import make_subplots
from scipy.optimize import minimize_scalar
from scipy.stats import binom
from sklearn.covariance import LedoitWolf
from sympy import diff, log, pprint, series, solve, symbols

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境的默认参数值；运行持续集成测试时，Papermill 会覆盖这些值。
SEED = 42
RISK_FREE_RATE = 0.02
TRAIN_END = "2019-12-31"
ROLLING_WINDOW_YEARS = 5

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="part-1-kelly-criterion-for-binary-outcomes"></a>
#
# ## 第一部分：二元结果下的凯利准则
#
# 凯利最初研究的是胜负概率固定、只有两种结果的游戏（如抛硬币）。获胜时收回押上的本金，再加上按赔率计算的盈利。
#
# **主要变量：**
# - $W_n$：下注 n 次后的财富
# - $b$：赔率（每押一单位资金获胜时赚取的金额）
# - $p$：获胜概率
# - $f$：以当前财富为基数的下注比例

# %% [markdown]
# <a id="derivation-of-the-kelly-formula"></a>
#
# ### 推导凯利公式
#
# 进行 $n$ 次试验，其中胜 $W$ 次、负 $L = n - W$ 次后：
#
# $$W_n = W_0 (1 + bf)^W (1 - f)^L$$
#
# 凯利准则最大化期望增长率：
#
# $$g(f) = p \log(1 + bf) + (1-p) \log(1 - f)$$
#
# 求导并令其为零，可得最优比例：
#
# $$f^* = \frac{bp - (1-p)}{b} = \frac{\text{edge}}{\text{odds}}$$

# %%
# 使用 SymPy 进行符号推导
f, b, p = symbols("f b p", positive=True, real=True)

# 期望增长率
growth_rate = p * log(1 + b * f) + (1 - p) * log(1 - f)

# 显示文字：增长率函数：
print("Growth rate function:")
pprint(growth_rate)

# %%
# 一阶导数（一阶条件）
first_deriv = diff(growth_rate, f)
# 显示文字：一阶导数：
print("\nFirst derivative:")
pprint(first_deriv)

# %%
# 求最优 f
f_star = solve(first_deriv, f)
# 显示文字：最优凯利比例：
print("\nOptimal Kelly fraction:")
pprint(f_star[0])

# 化简为：f* = (bp + p - 1) / b = (bp - q) / b，其中 q = 1 - p
# 显示文字：化简为：f* =（每单位赌注的期望优势）/（赔率）= (bp - q) / b
print("\nSimplified: f* = (edge) / (odds) = (bp - q) / b")

# %%
# 检验二阶条件（极大值处二阶导数必须为负）
second_deriv = diff(first_deriv, f)
# 显示文字：二阶导数：
print("Second derivative:")
pprint(second_deriv)

# 代入一个具体点，验证结果为负
soc_value = second_deriv.subs([(b, 1), (p, 0.6), (f, 0.2)])
# 显示文字：在 b=1、p=0.6、f=0.2 处的二阶条件：`{float(soc_value):.4f}`（负值表示极大值）
print(f"\nSOC at b=1, p=0.6, f=0.2: {float(soc_value):.4f} (negative = maximum)")

# %% [markdown]
# <a id="kelly-fraction-examples"></a>
#
# ### 凯利比例示例


# %%
def compute_kelly_fraction(win_prob: float, odds: float = 1.0) -> float:
    # 中文说明
    # 根据给定胜率和赔率计算凯利比例。
    """Compute the Kelly fraction for given win probability and odds."""
    edge = odds * win_prob - (1 - win_prob)
    return edge / odds if edge > 0 else 0.0


# %% [markdown]
# 某一押注比例下的期望增长率，表示长期反复下注时每次下注的复合增长速度。


# %%
def compute_growth_rate(win_prob: float, fraction: float, odds: float = 1.0) -> float:
    # 中文说明
    # 根据给定参数计算期望增长率。
    """Compute expected growth rate for given parameters."""
    if fraction <= 0 or fraction >= 1:
        return -np.inf
    return win_prob * np.log(1 + odds * fraction) + (1 - win_prob) * np.log(1 - fraction)


# 计算示例
examples = [
    (0.55, 1.0),  # 优势较小，赔率一赔一
    (0.60, 1.0),  # 优势较明显，赔率一赔一
    (0.55, 2.0),  # 优势较小，赔率 2:1
    (0.70, 0.5),  # 优势很强，赔率不利
]

pl.DataFrame(
    [
        {
            "win probability": prob,
            "odds won per unit staked": odds,
            "Kelly fraction": compute_kelly_fraction(prob, odds),
            "growth rate per bet": compute_growth_rate(
                prob, compute_kelly_fraction(prob, odds), odds
            ),
        }
        for prob, odds in examples
    ]
)

# %% [markdown]
# <a id="growth-rate-as-function-of-bet-size"></a>
#
# ### 下注比例与增长率的关系

# %%
# 计算不同胜率和下注比例下的增长率
fractions = np.linspace(0.01, 0.99, 100)
probabilities = [0.55, 0.60, 0.65, 0.70, 0.75]

fig = go.Figure()

colors = ml4t_palette(len(probabilities), categorical=True)

for i, prob in enumerate(probabilities):
    kelly = compute_kelly_fraction(prob)
    growth_rates = [compute_growth_rate(prob, f) for f in fractions]

    fig.add_scatter(
        x=fractions,
        y=growth_rates,
        mode="lines",
        name=f"P={prob:.0%}",
        line=dict(color=colors[i % len(colors)], width=2),
    )

    # 标记最优凯利比例
    optimal_growth = compute_growth_rate(prob, kelly)
    fig.add_scatter(
        x=[kelly],
        y=[optimal_growth],
        mode="markers",
        marker=dict(size=10, color=colors[i % len(colors)], symbol="diamond"),
        showlegend=False,
        hovertemplate=f"Kelly={kelly:.1%}<br>Growth={optimal_growth:.4f}",
    )

# %%
# 显示文字：不同胜率下，期望增长率随下注比例的变化
# 显示文字：下注比例（f）
# 显示文字：期望增长率
fig.update_layout(
    title="Expected growth rate against bet fraction, by win probability",
    xaxis_title="Bet Fraction (f)",
    yaxis_title="Expected Growth Rate",
    xaxis_tickformat=".0%",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
# 显示文字：五条曲线分别对应五种胜率，展示期望增长率随下注比例的变化。每条曲线先升至菱形标记的内部峰值，再随下注比例逼近一而迅速下降。
show_plotly_with_alt(
    fig,
    "Five curves of expected growth rate against bet fraction, one per win probability, each rising to an interior peak marked with a diamond and then falling away steeply towards a bet fraction of one.",
)

# %% [markdown]
# <a id="simulating-wealth-paths"></a>
#
# ### 模拟财富路径


# %%
def simulate_wealth_paths(
    outcomes: np.ndarray,
    fraction: float,
    odds: float = 1.0,
    initial_wealth: float = 100.0,
) -> np.ndarray:
    # 中文说明
    # 模拟按凯利规则下注时的财富路径。
    """Simulate wealth paths for Kelly betting."""
    # 计算增长因子
    growth_factors = np.where(
        outcomes,
        1 + odds * fraction,  # 胜
        1 - fraction,  # 负
    )

    # 累计财富
    wealth = initial_wealth * np.cumprod(growth_factors, axis=0)
    return wealth


# %% [markdown]
# 下方各面板使用同一组抛硬币结果，因此差异只来自下注比例，属于配对比较，避免分别抽取两组随机结果所带来的干扰。图中展示各条模拟路径之间的分布：中位数路径、覆盖中间一半路径的区间带，以及覆盖中间十分之九路径的区间带。


# %%
def add_percentile_bands(
    fig: go.Figure, trials: np.ndarray, wealth_pcts: np.ndarray, col_idx: int, showlegend: bool
) -> None:
    # 中文说明
    # 添加 5-95 和 25-75 百分位区间带，以及中位数路径。
    """Add 5-95 and 25-75 percentile bands with median path."""
    bands = [
        (4, None),
        (0, "rgba(10, 22, 40, 0.2)"),
        (3, None),
        (1, "rgba(10, 22, 40, 0.4)"),
    ]
    for idx, fillcolor in bands:
        fig.add_scatter(
            x=trials,
            y=wealth_pcts[idx],
            mode="lines",
            line=dict(width=0),
            fill="tonexty" if fillcolor else None,
            fillcolor=fillcolor,
            showlegend=False,
            row=1,
            col=col_idx,
        )
    fig.add_scatter(
        x=trials,
        y=wealth_pcts[2],
        mode="lines",
        line=dict(color=COLORS["blue"], width=2),
        name="Median",
        showlegend=showlegend,
        row=1,
        col=col_idx,
    )


# %%
# 模拟不同凯利倍数下的路径
n_trials = 1000  # 每条路径的下注次数
n_simulations = 500  # 相互独立的路径，这些路径构成计算百分位区间带的样本
win_prob = 0.55
odds = 1.0
INITIAL_WEALTH = 100.0
kelly = compute_kelly_fraction(win_prob, odds)
kelly_multiples = [0.25, 0.5, 1.0, 1.5, 2.0]
common_outcomes = np.random.default_rng(SEED).random((n_trials, n_simulations)) < win_prob

# 显示文字：`{n_simulations:,}` 条独立路径，每条包含 `{n_trials:,}` 次下注；各下注比例共用同一组随机结果。
print(f"{n_simulations:,} independent paths of {n_trials:,} bets each, one shared outcome draw.")

fig = make_subplots(
    rows=1,
    cols=len(kelly_multiples),
    subplot_titles=[f"{mult:.0%} Kelly" for mult in kelly_multiples],
    shared_yaxes=True,
)

for i, mult in enumerate(kelly_multiples):
    fraction = kelly * mult
    wealth = simulate_wealth_paths(common_outcomes, fraction, odds, INITIAL_WEALTH)
    wealth_pcts = np.percentile(wealth, [5, 25, 50, 75, 95], axis=1)
    add_percentile_bands(fig, np.arange(n_trials), wealth_pcts, col_idx=i + 1, showlegend=(i == 0))

# %%
fig.update_xaxes(title_text="Trial")
fig.update_yaxes(type="log", title_text="Wealth")
# 显示文字：五种凯利比例倍数下的模拟财富
fig.update_layout(
    title="Simulated wealth at five multiples of the Kelly fraction",
    height=400,
    showlegend=True,
)
# 显示文字：五幅面板用对数纵轴表示财富，横轴为试验次数，下注比例依次为四分之一、二分之一、一倍、一倍半和两倍凯利。图中可见中位数路径上升，阴影表示的百分位区间随倍数增加而扩大。
show_plotly_with_alt(
    fig,
    "Five panels of simulated wealth on a logarithmic axis against trial number, at a quarter, a half, one, one and a half, and twice the Kelly fraction, the median path rising and the shaded percentile bands widening as the multiple grows.",
)

# 显示文字：胜率为 `{win_prob:.0%}`、赔率一赔一时的凯利比例：`{kelly:.1%}`
print(f"Kelly fraction at a win probability of {win_prob:.0%} and even odds: {kelly:.1%}")
# 显示文字：从 `{INITIAL_WEALTH:,.0f}` 的本金开始，下注 `{n_trials:,}` 次后的期末财富：
print(f"Terminal wealth after {n_trials:,} bets, from {INITIAL_WEALTH:,.0f} of capital:")

terminal_rows = []
for mult in kelly_multiples:
    terminal = simulate_wealth_paths(common_outcomes, kelly * mult, odds, INITIAL_WEALTH)[-1]
    p05, p50, p95 = np.percentile(terminal, [5, 50, 95])
    terminal_rows.append(
        {
            "multiple of Kelly": f"{mult:.0%}",
            "5th percentile": p05,
            "median": p50,
            "95th percentile": p95,
        }
    )
pl.DataFrame(terminal_rows)

# %% [markdown]
# <a id="distribution-of-terminal-wealth"></a>
#
# ### 期末财富的分布


# %%
def terminal_wealth_distribution(
    n_trials: int,
    win_prob: float,
    fraction: float,
    odds: float = 1.0,
    initial_wealth: float = 100.0,
) -> pl.DataFrame:
    # 中文说明
    # 计算期末财富的理论分布。
    """Compute theoretical distribution of terminal wealth."""
    rv = binom(n=n_trials, p=win_prob)

    results = []
    for n_wins in range(n_trials + 1):
        n_losses = n_trials - n_wins
        log_wealth = (
            np.log(initial_wealth)
            + n_wins * np.log(1 + odds * fraction)
            + n_losses * np.log(1 - fraction)
        )
        prob = rv.pmf(n_wins)
        results.append(
            {
                "n_wins": n_wins,
                "log_wealth": log_wealth,
                "wealth": np.exp(log_wealth),
                "probability": prob,
            }
        )

    return pl.DataFrame(results)


# %%
# 比较期末财富分布
n_trials = 100
win_prob = 0.55
kelly = compute_kelly_fraction(win_prob)

fig = go.Figure()

for mult in [0.5, 1.0, 1.5, 2.0]:
    dist = terminal_wealth_distribution(n_trials, win_prob, kelly * mult)

    # 计算对数财富的期望
    expected_log_wealth = (dist["log_wealth"] * dist["probability"]).sum()

    fig.add_scatter(
        x=dist["log_wealth"].to_list(),
        y=dist["probability"].to_list(),
        mode="lines",
        name=f"{mult:.0%} Kelly (E[log W]={expected_log_wealth:.1f})",
        line=dict(width=2),
    )

# 显示文字：不同凯利倍数下的期末对数财富分布
# 显示文字：财富的对数
# 显示文字：概率
fig.update_layout(
    title="Terminal log-wealth distribution, by multiple of the Kelly fraction",
    xaxis_title="Log(Wealth)",
    yaxis_title="Probability",
    height=450,
)
# 显示文字：下注一百次后的四条期末对数财富分布曲线，分别对应半凯利、全凯利、一倍半和两倍凯利。全凯利分布的中心最高，进一步加大倍数后，分布更为分散，且向左延伸得更远。
show_plotly_with_alt(
    fig,
    "Four terminal log-wealth distributions after a hundred bets, at a half, one, one and a half and twice Kelly, the full-Kelly curve centred highest and the larger multiples spread wider and further left.",
)

# %% [markdown]
# <a id="part-2-kelly-for-continuous-returns-single-asset"></a>
#
# ## 第二部分：连续收益下的凯利准则（单项资产）
#
# 对于连续收益分布，使用 $\log(1+x)$ 的泰勒展开：
#
# $$\log(1+x) \approx x - \frac{x^2}{2} + \frac{x^3}{3} - ...$$
#
# 收益率较小时，最优凯利比例近似为：
#
# $$f^* \approx \frac{\mu - r_f}{\sigma^2}$$
#
# 其中 $\mu$ 为预期收益率，$r_f$ 为无风险利率，$\sigma^2$ 为方差。

# %% [markdown]
# <a id="taylor-expansion-visualization"></a>
#
# ### 泰勒展开的可视化


# %%
def taylor_polynomial(n_terms: int) -> Callable:
    # 中文说明
    # 返回 log(1+x) 的泰勒多项式近似。
    """Return Taylor polynomial approximation of log(1+x)."""
    x = symbols("x")
    expansion = series(log(1 + x), x, x0=0, n=n_terms).removeO()
    return sympy.lambdify(x, expansion, "numpy")


# %%
# 比较不同阶数的泰勒近似
x_vals = np.linspace(-0.5, 1.0, 200)
true_log = np.log(1 + x_vals)

fig = go.Figure()

fig.add_scatter(
    x=x_vals,
    y=true_log,
    mode="lines",
    name="log(1+x)",
    line=dict(width=3, color=COLORS["blue"]),
)

colors = ml4t_palette(4, categorical=True)
for i, n in enumerate([2, 3, 4, 5]):
    taylor = taylor_polynomial(n)
    approx = taylor(x_vals)
    fig.add_scatter(
        x=x_vals,
        y=approx,
        mode="lines",
        name=f"Taylor (n={n})",
        line=dict(width=2, dash="dash", color=colors[i]),
    )

# 显示文字：log(1+x) 及其二至五阶泰勒多项式
fig.update_layout(
    title="log(1+x) and its Taylor polynomials of order two to five",
    xaxis_title="x",
    yaxis_title="y",
    yaxis_range=[-2, 1.5],
    height=450,
)
fig.add_vline(x=0, line_dash="dot", line_color=COLORS["neutral"])
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
# 显示文字：图中横轴为 x，纵轴为一加 x 的对数，叠加四个阶数依次递增的泰勒多项式。各近似曲线在零附近紧贴原函数，离零越远，偏离越大。
show_plotly_with_alt(
    fig,
    "The logarithm of one plus x against x, with four Taylor polynomials of increasing order overlaid, each tracking the curve near zero and departing from it further out.",
)

# %% [markdown]
# <a id="kelly-fraction-for-market-returns"></a>
#
# ### 根据市场收益率计算凯利比例


# %%
def kelly_fraction_continuous(
    mean_return: float, std_return: float, risk_free: float = 0.0
) -> float:
    # 中文说明
    # 从对数财富的二阶展开推导的凯利比例。
    """Kelly fraction from the second-order expansion of log wealth."""
    excess_return = mean_return - risk_free
    return excess_return / (std_return**2)


# %% [markdown]
# 直接用实际收益序列计算待最大化的增长率，无须假设收益服从某种分布，所以这一版本没有使用正态近似。


# %%
def empirical_growth_rate(returns: np.ndarray, fraction: float, risk_free: float = 0.0) -> float:
    # 中文说明
    # 对观测到的日收益率计算年化平均对数增长率。
    """Annualized mean log growth over observed daily returns."""
    daily_risk_free = (1 + risk_free) ** (1 / 252) - 1
    wealth_multiples = 1 + daily_risk_free + fraction * (returns - daily_risk_free)
    if np.any(wealth_multiples <= 0):
        return -np.inf
    return float(np.log(wealth_multiples).mean() * 252)


# %% [markdown]
# 若某个比例会使财富在某个历史收益下变成负数，则对数无定义。因此，搜索范围受样本中最差收益率的约束。


# %%
def optimal_kelly_empirical(returns: np.ndarray, risk_free: float = 0.0) -> tuple[float, float]:
    # 中文说明
    # 在每个已观测收益下均保持财富为正的约束下优化增长。
    """Optimize growth while keeping wealth positive for every observed return."""
    daily_risk_free = (1 + risk_free) ** (1 / 252) - 1
    excess_returns = returns - daily_risk_free
    worst_excess_return = float(excess_returns.min())
    if worst_excess_return >= 0:
        raise ValueError("Observed returns do not establish a finite leverage boundary")
    max_observed_safe = (1 + daily_risk_free) / -worst_excess_return
    result = minimize_scalar(
        lambda fraction: -empirical_growth_rate(returns, fraction, risk_free),
        bounds=(0.0, max_observed_safe * (1 - 1e-9)),
        method="bounded",
    )
    return float(result.x), max_observed_safe


# %%
# 从标准数据集加载 SPY，作为标普 500 指数的代理
etf_data = load_etfs()
spy_data = etf_data.filter(pl.col("symbol") == "SPY").sort("timestamp")
sp500_returns = spy_data.select(
    "timestamp",
    pl.col("close").pct_change().alias("return"),
).drop_nulls()

# 计算年度统计量
annual_ret = float(sp500_returns["return"].mean() * 252)
annual_vol = float(sp500_returns["return"].std() * np.sqrt(252))

# 显示文字：SPY 统计量（`{sp500_returns['timestamp'].min().year}`-`{sp500_returns['timestamp'].max().year}`）：
print(
    f"SPY statistics ({sp500_returns['timestamp'].min().year}-"
    f"{sp500_returns['timestamp'].max().year}):"
)
# 显示文字：年化收益率：`{annual_ret:.2%}`
print(f"  Annual Return: {annual_ret:.2%}")
# 显示文字：年化波动率：`{annual_vol:.2%}`
print(f"  Annual Volatility: {annual_vol:.2%}")
# 显示文字：夏普比率：`{(annual_ret - RISK_FREE_RATE) / annual_vol:.2f}`
print(f"  Sharpe Ratio: {(annual_ret - RISK_FREE_RATE) / annual_vol:.2f}")

# 两种估计器采用相同的年化无风险利率，以便在同一口径下比较解析泰勒近似与数值优化结果。
kelly_approx = kelly_fraction_continuous(annual_ret, annual_vol, RISK_FREE_RATE)
kelly_empirical, max_observed_safe = optimal_kelly_empirical(
    sp500_returns["return"].to_numpy(), RISK_FREE_RATE
)

# 显示文字：凯利比例：
print("\nKelly Fractions:")
# 显示文字：解析解（泰勒近似）：`{kelly_approx:.1%}`
print(f"  Analytical (Taylor approx): {kelly_approx:.1%}")
# 显示文字：经验对数增长率最优解：`{kelly_empirical:.1%}`
print(f"  Empirical log-growth optimum: {kelly_empirical:.1%}")
# 显示文字：由已观测收益决定的杠杆边界：`{max_observed_safe:.1%}`
print(f"  Observed-return leverage boundary: {max_observed_safe:.1%}")

# %% [markdown]
# 经验优化器确保在每个已观测 SPY 收益率下财富均为正。这使基于历史数据取值范围的约束清晰可见，但不能保证未来不会出现更差的收益。

# %% [markdown]
# <a id="rolling-kelly-fraction"></a>
#
# ### 滚动凯利比例
#
# 上述比例是整段历史计算得出的单一数值。在移动窗口内重新估计，更贴近决定仓位时真正面对的问题：在历史上的各个时点，如果当时照公式行事，它会给出什么指示？
#
# 取舍在于窗口长度。凯利公式以预期收益率除以方差，而前者尤其难以准确估计。均值估计的标准误差与窗口长度的平方根成反比，因此窗口太短，比例便会随噪声大幅摆动。五年足够长，可避免由单个年度的收益主导估计，又足够短，序列仍会明显变化，从而能看见不稳定性，而不至于被平滑掩盖。缩短窗口会扩大下图中的摆幅，延长则会把曲线压平，却不会令估计更适合直接据以执行。

# %%
rolling_window = int(ROLLING_WINDOW_YEARS * 252)
# 在 N 个收益观测上使用长度为 W 的窗口，会产生 N - W + 1 个估计值。下图要看比例波动的幅度，因此必须保留足够多的估计值供其变化，至少需要一年的估计序列。
rolling_estimates = sp500_returns.height - rolling_window + 1
if rolling_estimates < 252:
    raise ValueError(
        f"A {ROLLING_WINDOW_YEARS}-year window over {sp500_returns.height:,} returns leaves "
        f"{rolling_estimates} rolling estimates, fewer than the 252 this chart needs to show "
        "how the fraction moves. Shorten the window or extend the history."
    )

# 滚动均值与标准差
rolling_stats = sp500_returns.with_columns(
    [
        pl.col("return").rolling_mean(window_size=rolling_window).alias("rolling_mean"),
        pl.col("return").rolling_std(window_size=rolling_window).alias("rolling_std"),
    ]
).drop_nulls()

# 计算凯利比例
rolling_stats = rolling_stats.with_columns(
    [
        (
            (pl.col("rolling_mean") * 252 - RISK_FREE_RATE) / (pl.col("rolling_std") ** 2 * 252)
        ).alias("kelly"),
    ]
)

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=[
        f"Annualized return and volatility over a {ROLLING_WINDOW_YEARS}-year window",
        "Kelly fraction those two moments imply",
    ],
)

# 滚动收益率与波动率
fig.add_scatter(
    x=rolling_stats["timestamp"].to_list(),
    y=(rolling_stats["rolling_mean"] * 252).to_list(),
    name="Annual Return",
    line=dict(color=COLORS["blue"]),
    row=1,
    col=1,
)
fig.add_scatter(
    x=rolling_stats["timestamp"].to_list(),
    y=(rolling_stats["rolling_std"] * np.sqrt(252)).to_list(),
    name="Annual Volatility",
    line=dict(color=COLORS["amber"]),
    row=1,
    col=1,
)

# 凯利比例
kelly_values = rolling_stats["kelly"].to_list()
fig.add_scatter(
    x=rolling_stats["timestamp"].to_list(),
    y=kelly_values,
    name="Kelly Fraction",
    line=dict(color=COLORS["copper"]),
    row=2,
    col=1,
)
_ = fig.add_hline(y=1.0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

# %%
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=2, col=1)
# 显示文字：年化数值
fig.update_yaxes(title_text="Annualized value", tickformat=".0%", row=1, col=1)
# 显示文字：凯利比例
fig.update_yaxes(title_text="Kelly fraction", tickformat=".0%", row=2, col=1)
# 显示文字：滚动年化收益率、波动率及其隐含的凯利比例
fig.update_layout(
    height=600,
    title="Rolling annualized return and volatility, and the Kelly fraction they imply",
)
# 显示文字：两幅面板按日期上下排列。上图展示滚动年化收益率和波动率，下图展示二者隐含的凯利比例。该比例摆动范围极大，图中以一倍为参考线。
show_plotly_with_alt(
    fig,
    "Two stacked panels against date: rolling annualized return and volatility on top, and the Kelly fraction they imply below, which swings across a very wide range with a reference line at one.",
)

# 显示文字：凯利比例统计量：
print("\nKelly Fraction Statistics:")
# 显示文字：均值：`{np.mean(kelly_values):.1%}`
print(f"  Mean: {np.mean(kelly_values):.1%}")
print(f"  Std:  {np.std(kelly_values):.1%}")
print(f"  Min:  {np.min(kelly_values):.1%}")
print(f"  Max:  {np.max(kelly_values):.1%}")

# %% [markdown]
# <a id="part-3-kelly-for-multiple-assets"></a>
#
# ## 第三部分：多资产凯利配置
#
# 对含 $n$ 项资产的投资组合，最优凯利配置为：
#
# $$\mathbf{f}^* = \Sigma^{-1} \boldsymbol{\mu}$$
#
# 其中 $\Sigma^{-1}$ 是**精度矩阵**（协方差矩阵的逆），$\boldsymbol{\mu}$ 是预期超额收益率向量。
#
# 在假设一致时，该向量的方向与最大夏普比率组合相同，区别在于怎样处理其长度。均值－方差解会将权重缩放至总和为一，舍去长度，只留下资产配比。凯利则保留这一维度：向量的规模*就是*杠杆，而公式没有为它设置上限。

# %% [markdown]
# <a id="load-multi-asset-data"></a>
#
# ### 加载多资产数据

# %%
# 从标准数据集加载若干只 ETF 的数据
SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
START_DATE = "2010-01-01"
END_DATE = "2024-12-01"

# 从标准 ETF 数据集加载
multi_etf = etf_data.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_datetime())
)
prices = (
    multi_etf.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)
assets = [column for column in prices.columns if column != "timestamp"]
returns = prices.select(
    "timestamp",
    *[pl.col(symbol).pct_change().alias(symbol) for symbol in assets],
).drop_nulls()
train_returns = returns.filter(pl.col("timestamp") <= pl.lit(TRAIN_END).str.to_datetime())
test_returns = returns.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_datetime())

# %%
if train_returns.is_empty() or test_returns.is_empty():
    raise ValueError("Both train and test windows must contain returns")
if train_returns["timestamp"].max() >= test_returns["timestamp"].min():
    raise ValueError("Train and test windows overlap")

# 显示文字：训练期：`{train_returns['timestamp'].min()}` 至 `{train_returns['timestamp'].max()}`（`{train_returns.height:,}` 个收益观测值）
print(
    f"Training: {train_returns['timestamp'].min()} to "
    f"{train_returns['timestamp'].max()} ({train_returns.height:,} returns)"
)
# 显示文字：测试期：`{test_returns['timestamp'].min()}` 至 `{test_returns['timestamp'].max()}`（`{test_returns.height:,}` 个收益观测值）
print(
    f"Test: {test_returns['timestamp'].min()} to "
    f"{test_returns['timestamp'].max()} ({test_returns.height:,} returns)"
)

# %%
# 显示文字：历史数据完整的资产数：`{len(assets)}`
print(f"Assets with complete history: {len(assets)}")

# %% [markdown]
# 这组固定选取的八只 ETF 使用当前版本的历史数据，用于演示配置机制。它没有按历史各时点重建投资范围，也没有消除幸存者偏差。

# %%
# 计算统计量
train_matrix = train_returns.select(assets).to_numpy()
annual_total_returns = train_matrix.mean(axis=0) * 252
annual_excess_returns = annual_total_returns - RISK_FREE_RATE
annual_cov = np.cov(train_matrix, rowvar=False, ddof=1) * 252

training_moments = pl.DataFrame(
    {
        "symbol": assets,
        "annual_return": annual_total_returns,
        "annual_excess_return": annual_excess_returns,
    }
)
# 显示文字：训练协方差矩阵的条件数：`{np.linalg.cond(annual_cov):.1f}`
print(f"Training covariance condition number: {np.linalg.cond(annual_cov):.1f}")
training_moments

# %% [markdown]
# <a id="kelly-portfolio-allocation"></a>
#
# ### 凯利投资组合配置

# %%
# 凯利配置
kelly_allocation = np.linalg.solve(annual_cov, annual_excess_returns)

# 显示文字：原始凯利解的总杠杆：`{np.abs(kelly_allocation).sum():.1%}`
print(f"Raw Kelly gross leverage: {np.abs(kelly_allocation).sum():.1%}")
# 显示文字：原始凯利解的净敞口：`{kelly_allocation.sum():.1%}`
print(f"Raw Kelly net exposure: {kelly_allocation.sum():.1%}")

# %%
fig = go.Figure()

fig.add_bar(
    x=assets,
    y=kelly_allocation,
    name="Kelly (Raw)",
    marker_color=COLORS["blue"],
)

# 添加等权参考线
fig.add_hline(
    y=1 / len(assets),
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"Equal Weight: {1 / len(assets):.1%}",
    annotation_position="top left",
)

# 显示文字：各 ETF 的原始凯利权重与等权参考线
# 显示文字：资产
# 显示文字：配置比例（可超过 100%）
fig.update_layout(
    title="Raw Kelly allocation per ETF against the equal-weight reference",
    xaxis_title="Asset",
    yaxis_title="Allocation (Can Exceed 100%)",
    yaxis_tickformat=".0%",
    height=400,
)
# 显示文字：各 ETF 原始凯利权重的条形图，其中几项远高于等权参考线，也有几项低于零。
show_plotly_with_alt(
    fig,
    "Bars of the raw Kelly allocation per ETF, several of them far above the equal-weight reference line and some below zero.",
)

# %% [markdown]
# <a id="fractional-kelly-for-risk-management"></a>
#
# ### 使用分数凯利管理风险
#
# 在实践中，全凯利往往过于激进，原因包括：
# - $\mu$ 和 $\Sigma$ 的估计误差
# - 非正态收益分布（厚尾）
# - 借款约束
#
# 实务中常采用**半凯利**（$f^*/2$），牺牲一部分增长以换取稳定性。

# %% [markdown]
# 下方的分数权重按相应倍数缩放原始凯利解，此后不再归一化，因此各倍数确实代表不同的杠杆水平，而非缩放后又还原成同一组合。另加入总敞口恰好为一的等权组合，作为解读表中所有数字的参照。

# %%
kelly_multiples = [0.25, 0.5, 1.0]
test_matrix = test_returns.select(assets).to_numpy()

portfolio_returns = {}
portfolio_gross = {}
for mult in kelly_multiples:
    weights = kelly_allocation * mult
    gross = float(np.abs(weights).sum())

    pf_returns = test_matrix @ weights
    portfolio_returns[f"{mult:.0%} Kelly"] = pf_returns
    portfolio_gross[f"{mult:.0%} Kelly"] = gross

# 加入等权组合作为比较（按构造总敞口 = 1.0）
equal_weights = np.full(len(assets), 1 / len(assets))
portfolio_returns["Equal Weight"] = test_matrix @ equal_weights
portfolio_gross["Equal Weight"] = float(np.abs(equal_weights).sum())

# %% [markdown]
# **总敞口**等于所有仓位绝对值之和。例如，持有相当于账户资金三倍的多头、两倍的空头，总敞口为五倍，净多头为一倍。若多头和空头各为两倍半，总敞口同为五倍，但净敞口为零。总敞口的倒数给出了可能耗尽账户的逆向波幅。这是最坏情形，并非市场整体所需的跌幅：必须在同一天，所有多头都下跌该比例，同时所有空头都上涨该比例。由于净敞口远小于总敞口，市场统一下跌相同比例不会耗尽账户。这个数字说明的是，杠杆很高时，最坏情形可能落在普通交易日的波幅之内。

# %%
pl.DataFrame(
    [
        {
            "allocation": name,
            "gross exposure (x account)": gross,
            "adverse move against every leg that empties the account": 1.0 / gross,
        }
        for name, gross in portfolio_gross.items()
    ]
)

# %% [markdown]
# <a id="what-each-kelly-multiple-did-on-the-test-window"></a>
#
# ### 各凯利倍数在测试窗口内的表现

# %%
dates = test_returns["timestamp"]
comparison_metrics = []

for name, pf_ret in portfolio_returns.items():
    # 这里取累计财富路径触及的最低点，不取最差的单期收益。解读净值图需要看这个数字，因为曲线代表整条路径。
    minimum_wealth_multiple = float(np.min(np.cumprod(1 + pf_ret)))
    if minimum_wealth_multiple <= 0:
        raise ValueError(f"{name} reaches nonpositive wealth in the test window")
    pa = PortfolioAnalysis(
        returns=pl.Series("returns", pf_ret),
        dates=dates,
        risk_free=RISK_FREE_RATE,
        periods_per_year=252,
    )

    metrics = pa.compute_summary_stats()
    comparison_metrics.append(
        {
            "strategy": name,
            "annual_return": metrics.annual_return,
            "annual_vol": metrics.annual_volatility,
            "sharpe": metrics.sharpe_ratio,
            "max_dd": metrics.max_drawdown,
            "gross_exposure": portfolio_gross[name],
            "min_wealth_multiple": minimum_wealth_multiple,
        }
    )

metrics_df = pl.DataFrame(comparison_metrics).sort("gross_exposure", descending=True)
metrics_df

# %% [markdown]
# 各行按总敞口排序。如果按夏普比率排序，使账户几近损失殆尽的配置反而会排在最前。这不是排序出了错：夏普比率用平均日收益除以日标准差，分子和分母都无法表明据以计算的财富路径一度接近零，实际中根本无法继续持有。应将 `min_wealth_multiple` 列（复合财富路径的最低点）与旁边的夏普比率一起看。
#
# 在这些观测中，每条路径的财富始终严格大于零，因此对数与回撤均有定义。这只是算术结果，对账户实际能否存续并无保证，也不能说明遭遇比本窗口最差值更差的收益时会怎样。

# %%
# 累计收益率对比
fig = go.Figure()

strategy_colors = dict(
    zip(
        portfolio_returns,
        ml4t_palette(len(portfolio_returns), categorical=True),
        strict=True,
    )
)

for name, pf_ret in portfolio_returns.items():
    cum_ret = (1 + pf_ret).cumprod()
    fig.add_scatter(
        x=dates,
        y=cum_ret,
        mode="lines",
        name=name,
        line=dict(color=strategy_colors[name], width=2),
    )

# 显示文字：不同配置下测试窗口内一美元本金的增长
# 显示文字：日期
# 显示文字：初始 1 美元的净值
fig.update_layout(
    title="Growth of one dollar on the test window, by allocation",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
)
# 显示文字：测试期中一美元的四条净值路径分别采用四分之一凯利、半凯利、全凯利以及等权配置。杠杆路径的波动跨越多个数量级，等权净值则始终接近一。
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths on the test window at a quarter, a half and one times Kelly, and at equal weight, the leveraged paths swinging across orders of magnitude while equal weight stays near one.",
)

# %%
fig = go.Figure()
for row in metrics_df.iter_rows(named=True):
    fig.add_scatter(
        x=[row["annual_vol"]],
        y=[row["annual_return"]],
        mode="markers+text",
        name=row["strategy"],
        text=[row["strategy"]],
        textposition="middle right" if row["strategy"] == "Equal Weight" else "top center",
        marker=dict(
            size=max(10, abs(row["sharpe"]) * 15),
            color=strategy_colors[row["strategy"]],
        ),
    )
# 显示文字：各种配置的年化收益率与年化波动率
# 显示文字：年化波动率
# 显示文字：年化收益率
fig.update_layout(
    title="Annualized return against annualized volatility, by allocation",
    xaxis_title="Annualized volatility",
    yaxis_title="Annualized return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=450,
)
# 显示文字：四种配置的散点图，横轴为年化波动率，纵轴为年化收益率，标记大小取决于夏普比率的绝对值。全凯利点在波动率轴上远离其他点，且年化收益率低于零。
show_plotly_with_alt(
    fig,
    "Scatter of the four allocations, annualized volatility against annualized return, marker size scaled by absolute Sharpe ratio, the full-Kelly point far out on the volatility axis and below zero on the return axis.",
)

# %% [markdown]
# <a id="part-4-what-the-derivation-assumed"></a>
#
# ## 第四部分：推导使用了哪些假设
#
# 本笔记本给出两类结果，只有第一类是精确解。在二元赌局中，$f^* = (bp - q)/b$ 恰好是使期望对数财富最大化的下注比例。用于资产配置的均值除以方差公式则是近似解，它来自对 $\log(1 + x)$ 的展开，只保留到二次项。近似是否准确，取决于代入对数的杠杆收益率幅度有多大，不能靠收益率分布是否接近正态来判断。两类结果都依赖市场无法保证的条件。逐项核对这些条件，就能看出哪些结论在实际数据中仍然成立，哪些不再成立。
#
# **赔率已知。** 在二元赌局中，胜率 $p$ 和赔率 $b$ 都是给定的。到了市场中，获利的概率和幅度都需要估计。在上面的单资产示例中，具体做法是用估计的平均超额收益率除以估计的收益率方差。因此，在估计方差不变时，凯利仓位比例与估计的平均超额收益率成正比。滚动窗口示例表明，即使对同一项资产，估算出的仓位比例也会大幅波动。
#
# **赌局重复很多次，每次押上当前财富的一部分。** 凯利准则讨论长期增长，其优势在赌局重复次数趋于无穷时成立。它没有说明投资者在自己的投资期限内会取得怎样的结果。在抛硬币的赌局中，每次只押上*当前*财富的一部分，即使输掉这一注，剩余财富仍为正，因此不会破产。一旦杠杆超过一倍，这一性质就不再成立，因为大于账户净值的仓位可能造成超过账户净值的损失。
#
# **杠杆收益率足够小，使二阶展开有效。** 均值除以方差的公式舍去了二次项之后的所有项。代入对数的收益率幅度越大，这些舍弃项的影响就越大，而杠杆恰好会放大这一幅度。分布接近正态也无法保证近似准确。厚尾会使舍弃项更加重要，但即使分布形态良好，只要仓位足够大，近似也会失效。
#
# **借款免息且没有额度上限。** 目标函数中没有融资利率，模型也没有总敞口上限或强制平仓规则。第三部分量化了这一假设在本样本中的影响。

# %%
# 示例：用收缩估计获得更稳定的凯利配置
lw = LedoitWolf()
lw.fit(train_matrix)
shrunk_cov = lw.covariance_ * 252

kelly_shrunk = np.linalg.solve(shrunk_cov, annual_excess_returns)

# 显示文字：总杠杆（原始估计）：`{np.abs(kelly_allocation).sum():.1%}`
print(f"Total leverage (raw):    {np.abs(kelly_allocation).sum():.1%}")
# 显示文字：总杠杆（收缩估计）：`{np.abs(kelly_shrunk).sum():.1%}`
print(f"Total leverage (shrunk): {np.abs(kelly_shrunk).sum():.1%}")

comparison = pl.DataFrame(
    {
        "symbol": assets,
        "kelly_raw": kelly_allocation,
        "kelly_shrunk": kelly_shrunk,
        "difference": kelly_allocation - kelly_shrunk,
    }
).with_columns(pl.col(pl.Float64).round(3))
comparison

# %% [markdown]
# <a id="what-the-test-window-actually-says"></a>
#
# ## 测试窗口究竟说明了什么

# %% [markdown]
# 下段的全部数字均直接从上表读取，因此会随本次运行更新，无须手工输入，也不会沿用旧结果。

# %%
rows = {row["strategy"]: row for row in metrics_df.iter_rows(named=True)}
full, half, quarter = rows["100% Kelly"], rows["50% Kelly"], rows["25% Kelly"]
ruin_move_full = 1.0 / full["gross_exposure"]

# 显示文字：解读上图，先看全凯利财富路径的最低点。最差时，财富仅剩初始本金的 `{full['min_wealth_multiple']:.1e}` 倍，却承担相当于本金 `{full['gross_exposure']:.0f}` 倍的总仓位。这与 `max_dd` 列显示 `{full['max_dd']:.3f}` 表达的是同一件事。图上纵轴取对数，即便跌到这一程度，页面上仍能画出一条线，具体数字才揭示账户在实务上已耗尽。没有经纪商会允许把这笔持仓一直维持下去。上面的算术给出了原因：在该总敞口下，只要所有头寸同时逆向变动 `{ruin_move_full:.2%}`，即每项多头都跌这么多、每项空头都涨这么多，账户便会归零。这是最坏情形所需的变动，并非市场整体跌幅。由于净敞口只是总敞口的一小部分，市场统一下跌并不足以导致归零。值得关注的是，`{full['gross_exposure']:.0f}` 倍杠杆使最坏情形进入普通交易日可能出现的波幅内。
#
# 将比例减半也未能解决问题：半凯利财富最低跌至初始本金的 `{half['min_wealth_multiple']:.2f}` 倍，回撤 `{abs(half['max_dd']):.1%}`。只有降至四分之一凯利时，最低财富才保持在 `{quarter['min_wealth_multiple']:.2f}` 倍以上。差别来自基于这些估计承担了多少杠杆，而非估计值的正负。
#
# 所以，这些曲线不能视作实际业绩记录。它们展示的是在可以无限、免息且永不被追缴借款的条件下，照公式操作会有什么结果。计算它们的价值，恰在于这些假设所带来的杠杆清楚可见。
display(
    Markdown(
        "The lowest point of the full-Kelly wealth path is what decides how to read the growth "
        f"chart above. At its worst the path is down to {full['min_wealth_multiple']:.1e} times "
        f"the capital it started with, while carrying {full['gross_exposure']:.0f} times that "
        "capital in gross positions - which is the same thing the `max_dd` column says when it "
        f"reads {full['max_dd']:.3f}. The chart's vertical axis is logarithmic, so a fall of that "
        "size still looks like a line on the page; the number is what says the account is gone. "
        "No broker holds a position through it, and the arithmetic above says why: at that gross "
        f"exposure it takes {ruin_move_full:.2%} against every leg at once - every long down that "
        "much and every short up that much - to empty the account. That is a worst case rather "
        "than a market move, since net exposure is a fraction of gross and a uniform decline does "
        f"not do it; what matters is that {full['gross_exposure']:.0f} times leverage puts the "
        "worst case inside a single ordinary session.\n\n"
        f"Halving the fraction does not rescue it: half Kelly bottoms at "
        f"{half['min_wealth_multiple']:.2f} times its starting capital, with a drawdown of "
        f"{abs(half['max_dd']):.1%}, and only at a quarter does the worst point stay above "
        f"{quarter['min_wealth_multiple']:.2f} times. What separates them is not the sign of the "
        "estimates but how much leverage is taken on the strength of them.\n\n"
        "So the curves are not a track record. They are what the formula's answer would have "
        "produced given borrowing that is unlimited, free of interest and never called, and the "
        "value of computing them is precisely that the assumption is visible in the leverage "
        "number rather than hidden."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **凯利回答的是增长问题，对生存路径没有约束。** 最大化期末财富对数的期望是一个有依据的目标，但它不规定中途路径，因此为获得更高的期望，解可以接受途中损失几乎全部本金。
# 2. **公式没有预算概念。** 以协方差矩阵的逆作用于预期收益向量会得出一个数值结果，而其中没有任何成分受可用本金限制。实务应用需要在公式之外另加杠杆约束，该约束发挥的作用至少与公式本身同样重要。
# 3. **分数凯利能按比例压低杠杆，却不能消除问题。** 按比例缩小解会同样缩小杠杆，无法执行的组合缩到四分之一，只是把原有规模压到四分之一，本身仍无可执行性的保证。使用分数的原因是输入依赖估计，解也会随输入误差而放大；它之所以不充分，则是因为无界数值乘以固定比例后仍然无界。
# 4. **单资产滚动估计直接展示了输入端的问题。** 在同一资产上用同一公式、按五年滚动窗口计算，所得比例的波动范围大到无法据以实际定仓。这反映的是估计不稳定，并非市场本身如此变化。
# 5. **除收益序列外，还要检查财富路径。** 杠杆收益序列可以产生看似不错的年化数字，却可能在途中跌至足以令账户终结的财富倍数。计算最低财富倍数只需一行代码，却能揭示这一差别。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 全文假设借款免费、额度无限，而且永远不会被追缴保证金。只要引入融资利率、杠杆上限或强平规则中的任何一项，第三部分的每个结果都会改变。
# - 输入只在训练窗口估计一次，随后固定。若滚动重估，仓位会不断变化；滚动凯利一节已展示这种变化可能有多大。
# - 均值除以方差的公式只保留对数展开至二次项。输入对数的杠杆收益较小时，它较准确；杠杆恰会放大收益，因此对公式倚赖最重的高杠杆情形，往往也是该近似最薄弱之处。
# - 投资范围只有少量基金，之所以入选，是因为它们今天仍然存在。
#
# **下一篇：** [`05_factor_allocation_evidence`](05_factor_allocation_evidence.ipynb) 将检验资产特征究竟能否解释其后的收益率。教材第 17.4 节在介绍基准配置方法时讨论了凯利仓位。
