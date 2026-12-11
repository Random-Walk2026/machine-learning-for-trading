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
# <a id="value-at-risk-and-conditional-value-at-risk"></a>
#
# # 风险价值与条件风险价值
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# **风险价值**回答这样一个问题：如果下一个交易日行情很差，却还没到灾难性的地步，一个头寸可能亏损多少？例如，选定 95% 的置信水平，意味着平均每二十个交易日中，有十九天的损失不会超过 VaR。VaR 只表示损失分布的一个分位数。
#
# 这也是 VaR 的局限，而**条件风险价值**弥补了这一点。VaR 给出损失阈值，却没有说明越过阈值后损失会有多大。CVaR 又称预期短缺，指*在损失已超过阈值的条件下*的平均损失，因此它反映的是整个尾部，而非尾部的一个点。
#
# 本笔记本使用十九年的真实 ETF 收益率，以四种方法估计 VaR 和 CVaR，再用实际损失检验估计结果，并探讨公布的 VaR 数值通常没有回答的两个问题：分散投资能降低多少尾部风险？在尾部风险最值得关注的市场状态下，风险又会加重多少？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
#
# - 用四种方法估计损失分位数，并说明各方法的假设：直接使用观测收益率、拟合正态分布、根据观测分布的形态修正正态分位数，以及通过模拟进行估计
# - 统计实际损失超过风险估计值的次数，检验这一次数是否与设定的置信水平相符，从而判断估计是否准确
# - 衡量分散投资能降低多少组合尾部风险，并说明为何 VaR 的下降是样本中的观察结果，而组合 CVaR 不超过各资产单独 CVaR 的加权和则有数学保证
# - 按市场状态估计条件风险，使用在相应收益率出现前就已知晓的状态标签
# - 用损失函数为不同的波动率预测评分，对低估波动率施以比高估更重的惩罚，以反映风险管理实际面对的不对称性
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# - 第 19.3 节 - 衡量尾部风险：VaR 与 CVaR
# - 第 19.4 节 - 回撤、路径风险与恢复时间
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 熟悉日收益率序列和滚动波动率估计
# - 能够解读基于分位数的损失指标和回测中的超限次数

# %%
# 中文说明
# 基于真实 ETF 收益率计算风险价值与条件风险价值。
"""Value at Risk and Conditional Value at Risk on real ETF returns."""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from arch import arch_model
from IPython.display import Markdown, display
from ml4t.diagnostic.evaluation.distribution import analyze_distribution
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

logging.disable(logging.INFO)

# %% tags=["parameters"]
SYMBOL = "SPY"
SEED = 42
PORTFOLIO_SYMBOLS = ["SPY", "AGG", "GLD", "EFA", "EEM"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
ROLLING_WINDOW = 252
REGIME_WINDOW = 63
REGIME_MIN_HISTORY = 252
FORECAST_EVALUATION_START = "2020-01-02"
N_MC_SIMULATIONS = 10_000
CONFIDENCE_LEVELS = [0.90, 0.95, 0.99]
BACKTEST_CONFIDENCE = 0.95
ROLLING_VAR_WINDOW = 21
EWMA_LAMBDA = 0.94

# %%
OUTPUT_DIR = get_output_dir(19, "var_cvar")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `SYMBOL` 指定单资产分析的标的，`PORTFOLIO_SYMBOLS` 指定分散投资分析的标的。五只 ETF 涵盖美国股票、美国债券、黄金、美国以外的发达市场和新兴市场，因此组合成分不一定会一起下跌。
# - `START_DATE` 和 `END_DATE` 界定样本区间。样本特意从 2008 年之前开始，因为如果样本不包含危机，尾部风险分析就无法衡量它真正要衡量的风险。
# - `ROLLING_WINDOW` 是每次计算滚动 VaR 时使用的回看窗口，约为一个交易年。较短的窗口能更快反映波动率变化，但用于估计远端尾部的观测值也更少：这里报告的最高置信水平大致只依据窗口内表现最差的两三天。
# - `REGIME_WINDOW` 是判定波动状态所用的窗口，约为一个季度。`REGIME_MIN_HISTORY` 指定至少要积累多少历史数据，才开始按三分位数划分波动率。
# - `FORECAST_EVALUATION_START` 是开始比较波动率预测的日期。GARCH 模型仅用该日期之前的数据估计，因此所有方法都在样本外进行比较。
# - `CONFIDENCE_LEVELS` 指定并列报告的各个覆盖水平，`BACKTEST_CONFIDENCE` 指定其中用于回测的水平。
# - `ROLLING_VAR_WINDOW` 和 `EWMA_LAMBDA` 分别设定三种波动率预测中两种方法的参数。lambda 采用 RiskMetrics 的惯例：计算当天方差时，以该比例作为前一天方差估计值的权重，其余权重分配给前一天收益率的平方。
# - `N_MC_SIMULATIONS` 指定模拟 VaR 时抽取的路径数，只影响这一项估计的精度。

# %% [markdown]
# <a id="1-load-etf-returns"></a>
#
# ## 1. 加载 ETF 收益率
#
# 我们用 SPY 分析单资产 VaR，并用五只 ETF 组成的分散化组合（美国股票、美国综合债券、黄金、美国以外的发达市场和新兴市场）衡量分散投资在组合层面的降险效果。

# %%
etf_panel = (
    load_etfs()
    .filter(
        (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
        & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
        & pl.col("symbol").is_in(PORTFOLIO_SYMBOLS)
    )
    .sort(["symbol", "timestamp"])
)

returns_panel = (
    etf_panel.with_columns(ret=(pl.col("close") / pl.col("close").shift(1) - 1).over("symbol"))
    .drop_nulls("ret")
    .select(["timestamp", "symbol", "ret"])
)

# 单资产分析使用 SPY 的完整历史数据。下文的组合 VaR 分析使用 returns_wide，其中仅保留五只 ETF 共有的交易日期。
returns_spy = (
    returns_panel.filter(pl.col("symbol") == SYMBOL).sort("timestamp").select(["timestamp", "ret"])
)
returns_wide = returns_panel.pivot(values="ret", index="timestamp", on="symbol").drop_nulls()
# 显示文字：已加载 `{returns_spy.height:,}` 条 `{SYMBOL}` 日收益率记录（单资产分析）
print(f"Loaded {returns_spy.height:,} {SYMBOL} daily returns (single-asset path)")
# 显示文字：已加载 `{returns_wide.height:,}` 组按日期对齐的日收益率，涵盖 `{len(PORTFOLIO_SYMBOLS)}` 只 ETF（组合分析）
print(
    f"Loaded {returns_wide.height:,} aligned daily returns across "
    f"{len(PORTFOLIO_SYMBOLS)} ETFs (portfolio path)"
)
print(f"  {SYMBOL}: {returns_spy['timestamp'].min()} to {returns_spy['timestamp'].max()}")
# 显示文字：投资组合（对齐后）：`{returns_wide['timestamp'].min()}` 至 `{returns_wide['timestamp'].max()}`
print(
    f"  Portfolio (aligned): {returns_wide['timestamp'].min()} to {returns_wide['timestamp'].max()}"
)

dates = returns_spy["timestamp"].to_numpy()
returns = returns_spy["ret"].to_numpy()
N_DAYS = len(returns)

# %%
summary_stats = pl.DataFrame(
    {
        "metric": ["Mean (%)", "Std (%)", "Skewness", "Excess kurtosis"],
        SYMBOL: [
            np.mean(returns) * 100,
            np.std(returns) * 100,
            stats.skew(returns),
            stats.kurtosis(returns),
        ],
    }
).with_columns(pl.col(SYMBOL).round(4))
summary_stats

# %% [markdown]
# <a id="2-var-computation-methods"></a>
#
# ## 2. VaR 的计算方法
#
# 各方法从不同的分布假设出发，估计同一个损失分位数。历史 VaR 使用非参数方法，参数 VaR 假设收益率服从高斯分布，Cornish-Fisher 法根据偏度和峰度修正高斯分位数，蒙特卡洛 VaR 则从拟合的 Student-t 分布中抽样，以刻画厚尾特征。

# %% [markdown]
# <a id="historical-var"></a>
#
# ### 历史 VaR
#
# 历史 VaR 使用收益率的经验分布，不预设分布的参数形式。


# %%
def historical_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    # 中文说明
    # 历史（非参数）VaR：$\text{VaR}_\alpha = -q_{1-\alpha}(r)$。
    """Historical (non-parametric) VaR: $\\text{VaR}_\\alpha = -q_{1-\\alpha}(r)$."""
    alpha = 1 - confidence
    return -np.percentile(returns, alpha * 100)


# %% [markdown]
# <a id="parametric-var"></a>
#
# ### 参数 VaR
#
# 当我们假设收益率近似服从正态分布时，高斯 VaR 提供了一个简明的比较基准。


# %%
def parametric_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    # 中文说明
    # 参数（高斯）VaR：$-\mu + \sigma\,\Phi^{-1}(1-\alpha)$。
    """Parametric (Gaussian) VaR: $-\\mu + \\sigma\\,\\Phi^{-1}(1-\\alpha)$."""
    mu = np.mean(returns)
    sigma = np.std(returns)
    alpha = 1 - confidence
    z = stats.norm.ppf(1 - alpha)
    return -(mu - z * sigma)


# %% [markdown]
# ### Cornish-Fisher VaR
#
# Cornish-Fisher VaR 根据偏度和峰度修正高斯分位数。


# %%
def cornish_fisher_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    # 中文说明
    # 用偏度和峰度修正高斯分位数，计算 Cornish-Fisher VaR。
    """Cornish-Fisher VaR with a skew/kurtosis adjustment to the Gaussian quantile."""
    mu = np.mean(returns)
    sigma = np.std(returns)
    s = stats.skew(returns)
    k = stats.kurtosis(returns)

    alpha = 1 - confidence
    z = stats.norm.ppf(alpha)
    z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return -(mu + z_cf * sigma)


# %% [markdown]
# <a id="monte-carlo-var"></a>
#
# ### 蒙特卡洛 VaR
#
# 蒙特卡洛 VaR 从拟合的 Student-t 分布中抽样，模拟未来路径，从而估计损失阈值。这里使用简单收益率，因此 `horizon` 天的路径收益按复利连乘计算，而简单收益率不能使财富降至零以下。拟合的 Student-t 分布没有下界，可能抽到会使财富变为负值的收益率，因此抽样器会先检查抽样结果，再计算复合收益。`06_stress_testing` 在多日期限内也遵循这两项原则。


# %%
def monte_carlo_var(
    returns: np.ndarray,
    confidence: float = 0.95,
    n_simulations: int = N_MC_SIMULATIONS,
    horizon: int = 1,
    seed: int = SEED,
) -> float:
    # 中文说明
    # 从拟合的 Student-t 分布中抽样，计算蒙特卡洛 VaR。
    #
    # 这里使用简单收益率，因此路径收益按 $\prod_t (1 + r_t) - 1$ 连乘计算，不能直接相加。
    # 当 `horizon=1` 时，两种算法的结果在舍入精度内一致；随着期限延长，结果逐渐分化。
    """Monte Carlo VaR by sampling from a fitted Student-t.

    The returns are simple, so a path compounds as $\\prod_t (1 + r_t) - 1$ rather than summing.
    The two agree to rounding at `horizon=1` and diverge as the horizon grows.
    """
    df, loc, scale = stats.t.fit(returns)
    rng = np.random.default_rng(seed)
    simulated = rng.standard_t(df, size=(n_simulations, horizon)) * scale + loc
    support_violations = int((simulated <= -1).sum())
    if support_violations:
        raise ValueError(
            f"Student-t sampled {support_violations} simple returns at or below -100%: "
            f"a t fitted with df={df:.2f} puts mass below the floor on a simple return, so "
            f"{n_simulations:,} paths of {horizon} days cannot all be compounded. Fit the "
            f"distribution to log returns, or shorten the horizon."
        )
    cumulative = np.prod(1 + simulated, axis=1) - 1
    alpha = 1 - confidence
    return -np.percentile(cumulative, alpha * 100)


# %% [markdown]
# <a id="method-comparison"></a>
#
# ### 方法比较
#
# 在尾部形态假设影响最大的地方，各方法的结果也最不一致。尤其当样本超额峰度较大时，截断的 Cornish-Fisher 展开式可能不稳定，因此需要回测其估计值的覆盖率，不能直接认定它优于更简单的方法。

# %%
var_results = []
for conf in CONFIDENCE_LEVELS:
    var_results.append(
        {
            "confidence": conf,
            "historical": historical_var(returns, conf) * 100,
            "parametric": parametric_var(returns, conf) * 100,
            "cornish_fisher": cornish_fisher_var(returns, conf) * 100,
            "monte_carlo": monte_carlo_var(returns, conf) * 100,
        }
    )
var_df = pl.DataFrame(var_results)

# %%
fig = go.Figure()
x = [f"{round(c * 100)}%" for c in CONFIDENCE_LEVELS]
for method in ["historical", "parametric", "cornish_fisher", "monte_carlo"]:
    fig.add_trace(go.Bar(x=x, y=var_df[method], name=method.replace("_", " ").title()))
# 显示文字：四种估计方法在各置信水平下的 VaR
# 显示文字：VaR（占资产净值的 %）
fig.update_layout(
    title="VaR by confidence level, four estimation methods",
    xaxis=dict(title="Confidence level", type="category"),
    yaxis_title="VaR (% of NAV)",
    barmode="group",
    height=400,
)
# 显示文字：分组柱状图按置信水平展示 VaR，每组包含四种方法。在最低置信水平下，三种方法的柱高相近，Cornish-Fisher 的柱高只有它们的一小部分。到最高置信水平时，Cornish-Fisher 的柱子远高于其余三根，其他三根之间的差距也已拉开，此时尾部形态假设开始影响结果。
show_plotly_with_alt(
    fig,
    "Grouped bars of VaR by confidence level, four methods per level. Three of the four sit "
    "close together at the shallowest level while Cornish-Fisher is a fraction of their height; "
    "by the deepest level Cornish-Fisher is the tallest bar by a wide margin and the other "
    "three have fanned apart, which is where the assumption about tail shape starts to matter.",
)

# %% [markdown]
# <a id="3-conditional-value-at-risk-cvar--expected-shortfall"></a>
#
# ## 3. 条件风险价值（CVaR / 预期短缺）
#
# CVaR 又称预期短缺，是最差的 $1-\alpha$ 比例的结果所对应的平均损失。对于连续分布，它等于损失超过 VaR 阈值时的条件平均损失。与 VaR 不同，CVaR 具有次可加性，并能反映整个尾部的信息。当尾部损失的严重程度比发生频率更重要时，这两项性质使 CVaR 成为首选的一致性风险度量。

# %% [markdown]
# <a id="historical-cvar"></a>
#
# ### 历史 CVaR
#
# 历史 CVaR 取最差的 $(1-\alpha) \cdot n$ 个已实现收益率计算平均损失。如果这个数量不是整数，就用其小数部分作为边界观测值的权重。一旦出现相同的收益率，对所有不高于 VaR 对应分位数的收益率求平均就不再是同一种估计方法：如果分位点落在一组收益率持平的交易日上，这些天就会全部计入平均值，尾部包含的概率质量会超过规定的 $1-\alpha$，结果也就不再具有次可加性。


# %%
def historical_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    # 中文说明
    # 历史预期短缺：样本中最差的 $1-\alpha$ 部分的平均损失。
    #
    # n 个观测值各自对应的概率为 1/n。令 m = (1 - confidence) * n，最差的 floor(m) 个收益率全部计入，下一个收益率以 m 的小数部分为权重计入。这样，即使多个观测值并列落在 VaR 阈值上，尾部的概率质量也不会超过规定值。
    """Historical expected shortfall: the mean loss over the worst $1-\\alpha$ of the sample.

    Each of the n observations carries probability 1/n. The worst floor(m) returns enter in
    full and the next one with the fractional remainder of m = (1 - confidence) * n, so ties
    at the VaR threshold cannot widen the tail beyond its stated probability mass.
    """
    m = (1 - confidence) * len(returns)
    weights = np.clip(m - np.arange(len(returns)), 0, 1)
    return -float(np.dot(np.sort(returns), weights) / m)


# %% [markdown]
# <a id="parametric-cvar"></a>
#
# ### 参数 CVaR
#
# 参数 CVaR 将高斯假设用于尾部，以解析方式估计尾部的预期损失。


# %%
def parametric_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    # 中文说明
    # 参数（高斯）CVaR：$-\mu + \sigma \frac{\phi(\Phi^{-1}(1-\alpha))}{\alpha}$。
    """Parametric (Gaussian) CVaR: $-\\mu + \\sigma \\frac{\\phi(\\Phi^{-1}(1-\\alpha))}{\\alpha}$."""
    mu = np.mean(returns)
    sigma = np.std(returns)
    alpha = 1 - confidence
    z = stats.norm.ppf(1 - alpha)
    phi_z = stats.norm.pdf(z)
    return -(mu - sigma * phi_z / alpha)


# %% [markdown]
# ### Student-t CVaR
#
# 与高斯模型相比，Student-t CVaR 能刻画更厚的尾部。


# %%
def student_t_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    # 中文说明
    # 拟合的 Student-t 分布下的 CVaR（闭式表达式）。
    """CVaR under a fitted Student-t distribution (closed-form expression)."""
    df, loc, scale = stats.t.fit(returns)
    alpha = 1 - confidence
    t_val = stats.t.ppf(alpha, df)
    f_t = stats.t.pdf(t_val, df)
    return -loc + scale * (df + t_val**2) / ((df - 1) * alpha) * f_t


# %% [markdown]
# <a id="comparing-var-with-cvar"></a>
#
# ### 比较 VaR 与 CVaR

# %%
risk_measures = []
for conf in CONFIDENCE_LEVELS:
    risk_measures.append(
        {
            "confidence": conf,
            "var_historical": historical_var(returns, conf) * 100,
            "cvar_historical": historical_cvar(returns, conf) * 100,
            "var_parametric": parametric_var(returns, conf) * 100,
            "cvar_parametric": parametric_cvar(returns, conf) * 100,
            "cvar_student_t": student_t_cvar(returns, conf) * 100,
        }
    )
risk_df = pl.DataFrame(risk_measures)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["VaR comparison", "CVaR comparison"],
    shared_yaxes=True,
)
fig.add_trace(go.Bar(x=x, y=risk_df["var_historical"], name="VaR Historical"), row=1, col=1)
fig.add_trace(go.Bar(x=x, y=risk_df["var_parametric"], name="VaR Parametric"), row=1, col=1)
fig.add_trace(go.Bar(x=x, y=risk_df["cvar_historical"], name="CVaR Historical"), row=1, col=2)
fig.add_trace(go.Bar(x=x, y=risk_df["cvar_parametric"], name="CVaR Parametric"), row=1, col=2)
fig.add_trace(go.Bar(x=x, y=risk_df["cvar_student_t"], name="CVaR Student-t"), row=1, col=2)
# 显示文字：风险（%）
fig.update_yaxes(title_text="Risk (%)", row=1, col=1)
fig.update_yaxes(title_text="Risk (%)", row=1, col=2)
for col in [1, 2]:
    # 显示文字：置信水平
    fig.update_xaxes(
        title_text="Confidence level",
        type="category",
        tickmode="array",
        tickvals=x,
        ticktext=x,
        row=1,
        col=col,
    )
# 显示文字：各置信水平下的 VaR 与 CVaR 估计值
fig.update_layout(title="VaR and CVaR estimates by confidence level", barmode="group", height=400)
# 显示文字：两幅分组柱状图共用纵轴刻度，左图展示 VaR 估计值，右图展示 CVaR 估计值，每个置信水平各为一组。同一方法和置信水平下，CVaR 的柱子都高于 VaR 的柱子。两者的差距取决于方法：置信水平越高，历史法的两根柱子相差越大，而参数法的差距始终大致相同。
show_plotly_with_alt(
    fig,
    "Two grouped bar panels on a shared vertical scale, VaR estimates on the left and CVaR "
    "estimates on the right, each with one group per confidence level. Every CVaR bar stands "
    "taller than the VaR bar for the same method and confidence level. How far it stands above "
    "depends on the method: the historical pair separates further at each deeper level while "
    "the parametric pair stays about as far apart throughout.",
)

# %% [markdown]
# 在每个置信水平下，CVaR 都高于 VaR，且置信水平越高，两者的差距越大。这正是 CVaR 的意义所在：阈值越深入尾部，超过阈值的损失与阈值本身相差就越大。在最高置信水平下，Student-t 估计值高于高斯估计值，这正是拟合分布尾部较厚的结果。

# %% [markdown]
# <a id="4-a-bound-that-assumes-nothing-about-the-distribution"></a>
#
# ## 4. 不依赖分布假设的上界
#
# Cantelli 不等式（单侧切比雪夫不等式）给出最坏情况下尾部概率的上界，只要求均值与方差有限，无须假设分布形式：
#
# $$P(X - \mu \geq k\sigma) \leq \frac{1}{1 + k^2}$$
#
# 这个上界比高斯上界宽松得多，但适用于满足上述条件的*任何*分布。因此，当分布假设存疑时，它可以作为保守的压力测试基准。

# %%
k_values = [1.0, 1.5, 2.0, 3.0]
standardized_losses = (np.mean(returns) - returns) / np.std(returns)
cantelli_df = pl.DataFrame(
    {
        "k": k_values,
        "cantelli_bound": [1.0 / (1.0 + k**2) for k in k_values],
        "gaussian_tail": [stats.norm.sf(k) for k in k_values],
        "empirical_spy_tail": [np.mean(standardized_losses >= k) for k in k_values],
    }
).with_columns(pl.exclude("k").round(4))

fig = go.Figure()
for column, label in [
    ("cantelli_bound", "Cantelli bound"),
    ("gaussian_tail", "Gaussian tail"),
    ("empirical_spy_tail", "Empirical SPY tail"),
]:
    fig.add_trace(go.Scatter(x=k_values, y=cantelli_df[column], mode="lines+markers", name=label))
# 显示文字：尾部概率随下行偏离幅度的变化：三种估计
# 显示文字：低于均值的幅度（标准差个数）
# 显示文字：尾部概率
fig.update_layout(
    title="Tail probability against downside deviation, three estimates",
    xaxis_title="Downside deviation from mean (standard deviations)",
    yaxis_title="Tail probability",
    yaxis_tickformat=".1%",
    height=400,
)
# 显示文字：三条曲线展示收益率低于均值若干个标准差时的尾部概率。在每个取值处，Cantelli 上界都远高于高斯曲线和 SPY 的实际观测频率。
show_plotly_with_alt(
    fig,
    "Three curves of tail probability against standard deviations below the mean. The Cantelli bound sits far above both the Gaussian curve and the observed SPY frequencies at every point.",
)

# %% tags=["results"]
cantelli_k2 = cantelli_df.filter(pl.col("k") == 2.0).row(0, named=True)
# 显示文字：当 $k=2$ 时，Cantelli 上界为 `{cantelli_k2['cantelli_bound']:.1%}`，相比之下，高斯模型下的尾部概率为 `{cantelli_k2['gaussian_tail']:.1%}`，这组 SPY 样本中的实际频率为 `{cantelli_k2['empirical_spy_tail']:.1%}`。这个上界不依赖分布形式，但作为日常预测过于保守，用途有限。
display(
    Markdown(
        f"At $k=2$, the Cantelli bound is {cantelli_k2['cantelli_bound']:.1%}, "
        f"compared with {cantelli_k2['gaussian_tail']:.1%} under a Gaussian model and "
        f"{cantelli_k2['empirical_spy_tail']:.1%} in this SPY sample. The bound is "
        "distribution-free, but its conservatism limits its use as a day-to-day forecast."
    )
)

# %% [markdown]
# <a id="5-what-shape-is-the-return-distribution"></a>
#
# ## 5. 收益率分布是什么形状
#
# `analyze_distribution` 和 `analyze_tails` 均来自 `ml4t.diagnostic`，集成了矩的计算、正态性检验、Hill 估计和 QQ 图诊断。这些工具为在参数法、Cornish-Fisher 法和 Student-t 法之间作选择提供了实证依据。

# %%
dist_result = analyze_distribution(returns)
tail_analysis = dist_result.tail_analysis_result
distribution_summary = pl.DataFrame(
    {
        "metric": [
            "Jarque-Bera p-value",
            "Shapiro-Wilk p-value",
            "Hill tail index",
            "Normal QQ R-squared",
            "Student-t QQ R-squared",
            "Recommended distribution",
        ],
        "value": [
            f"{dist_result.jarque_bera_result.p_value:.4g}",
            f"{dist_result.shapiro_wilk_result.p_value:.4g}",
            f"{tail_analysis.hill_result.tail_index:.3f}",
            f"{tail_analysis.qq_normal.r_squared:.3f}",
            f"{tail_analysis.qq_t.r_squared:.3f}",
            dist_result.recommended_distribution,
        ],
    }
)
distribution_summary

# %% [markdown]
# <a id="6-did-the-estimates-hold-up"></a>
#
# ## 6. 估计值经得起检验吗
#
# VaR 估计是否可靠，要看实际超限率。Kupiec 失败比例检验将观测到的超限率与设定覆盖水平所对应的预期超限率进行比较。在原假设下，超限次数服从以该预期超限率为成功概率的二项分布。


# %% [markdown]
# <a id="kupiec-proportion-of-failures-test"></a>
#
# ### Kupiec 失败比例检验


# %%
def kupiec_test(exceptions: np.ndarray, expected_rate: float) -> tuple[float, float]:
    # 中文说明
    # 返回 Kupiec 似然比统计量及其 p 值。
    """Return the Kupiec likelihood-ratio statistic and its p-value."""
    n = len(exceptions)
    x = int(np.sum(exceptions))
    p = expected_rate
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        lr = 2 * (x * np.log(x / (n * p)) + (n - x) * np.log((n - x) / (n * (1 - p))))
    return lr, float(stats.chi2.sf(lr, 1))


# %% [markdown]
# <a id="rolling-var-backtest-helper"></a>
#
# ### 滚动 VaR 回测辅助函数


# %%
def backtest_var(
    returns: np.ndarray,
    window: int = ROLLING_WINDOW,
    confidence: float = 0.95,
    method: str = "historical",
) -> dict:
    # 中文说明
    # 用实际发生的单期损失回测滚动 VaR 估计值。
    """Backtest rolling VaR estimates against realized one-step losses."""
    var_func = {
        "historical": historical_var,
        "parametric": parametric_var,
        "cornish_fisher": cornish_fisher_var,
    }[method]

    var_estimates, exceptions = [], []
    for i in range(window, len(returns)):
        past = returns[i - window : i]
        v = var_func(past, confidence)
        var_estimates.append(v)
        exceptions.append(-returns[i] > v)

    var_estimates = np.array(var_estimates)
    exceptions = np.array(exceptions)
    n_exc = int(exceptions.sum())
    rate = n_exc / len(exceptions)
    expected = 1 - confidence
    lr, p_value = kupiec_test(exceptions, expected)

    return {
        "method": method,
        "n_observations": len(exceptions),
        "n_exceptions": n_exc,
        "exception_rate": rate,
        "expected_rate": expected,
        "exception_ratio": rate / expected,
        "kupiec_pvalue": p_value,
        "var_estimates": var_estimates,
        "exceptions": exceptions,
    }


# %%
backtest_results = []
for method in ["historical", "parametric", "cornish_fisher"]:
    backtest_results.append(
        backtest_var(returns, window=ROLLING_WINDOW, confidence=BACKTEST_CONFIDENCE, method=method)
    )

backtest_summary = pl.DataFrame(
    [
        {
            "method": r["method"],
            "exceptions": r["n_exceptions"],
            "rate_pct": r["exception_rate"] * 100,
            "ratio": r["exception_ratio"],
            "kupiec_p": r["kupiec_pvalue"],
            "reject_5pct": bool(r["kupiec_pvalue"] < 0.05),
        }
        for r in backtest_results
    ]
).with_columns(
    pl.col("rate_pct").round(4),
    pl.col("ratio").round(4),
    pl.col("kupiec_p").round(4),
)
backtest_summary

# %% [markdown]
# 实际与预期超限次数之比衡量覆盖率偏离设定目标的程度。Kupiec 检验判断实际无条件覆盖率与目标值的差异是否具有统计显著性。未能拒绝原假设只能为判断覆盖率提供证据，不能证明模型有效。

# %% tags=["results"]
best_result = min(backtest_results, key=lambda r: abs(r["exception_ratio"] - 1))
backtest_by_method = {result["method"]: result for result in backtest_results}
historical_result = backtest_by_method["historical"]
parametric_result = backtest_by_method["parametric"]
cornish_fisher_result = backtest_by_method["cornish_fisher"]
# 显示文字：历史 VaR 的实际与预期超限次数之比为 `{historical_result['exception_ratio']:.2f}`，Kupiec 检验的 $p=`{historical_result['kupiec_pvalue']:.3f}`$。参数 VaR 和 Cornish-Fisher VaR 的这一比值分别为 `{parametric_result['exception_ratio']:.2f}` 和 `{cornish_fisher_result['exception_ratio']:.2f}`，对应的 Kupiec 检验 p 值分别为 `{parametric_result['kupiec_pvalue']:.3f}` 和 `{cornish_fisher_result['kupiec_pvalue']:.3f}`。
display(
    Markdown(
        f"Historical VaR has an exception ratio of {historical_result['exception_ratio']:.2f} "
        f"with Kupiec $p={historical_result['kupiec_pvalue']:.3f}$. Parametric and "
        f"Cornish-Fisher VaR produce ratios of {parametric_result['exception_ratio']:.2f} "
        f"and {cornish_fisher_result['exception_ratio']:.2f}; their Kupiec p-values are "
        f"{parametric_result['kupiec_pvalue']:.3f} and "
        f"{cornish_fisher_result['kupiec_pvalue']:.3f}."
    )
)

# %%
test_dates = dates[ROLLING_WINDOW:]
test_returns = returns[ROLLING_WINDOW:]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=test_dates,
        y=test_returns * 100,
        mode="lines",
        name="Returns",
        line=dict(color=COLORS["neutral"], width=1),
    )
)
fig.add_trace(
    go.Scatter(
        x=test_dates,
        y=-best_result["var_estimates"] * 100,
        mode="lines",
        name="VaR (95%)",
        line=dict(color=COLORS["blue"], dash="dash"),
    )
)
mask = best_result["exceptions"]
fig.add_trace(
    go.Scatter(
        x=test_dates[mask],
        y=test_returns[mask] * 100,
        mode="markers",
        name="VaR exceptions",
        marker=dict(color=COLORS["negative"], size=6, symbol="x"),
    )
)
# 显示文字：样本期内的日收益率与 VaR 阈值线
# 显示文字：日期
# 显示文字：收益率（%）
fig.update_layout(
    title="Daily returns against the VaR line over the sample",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    height=500,
)
# 显示文字：图中是日收益率序列，下方的虚线表示 VaR，叉号标出损失超过该阈值的交易日。叉号分布不均，在 2008 年和 2020 年高度集中，在这两年之间则有很长时间都很稀疏。
show_plotly_with_alt(
    fig,
    "A daily return series with a dashed VaR line beneath it and crosses marking the days the loss exceeded that line. The crosses are not spread evenly: they bunch tightly in 2008 and 2020 and are sparse for long stretches between.",
)

# %% [markdown]
# <a id="7-rolling-var-and-cvar"></a>
#
# ## 7. 滚动 VaR 与 CVaR

# %%
rolling_var, rolling_cvar = [], []
for i in range(ROLLING_WINDOW, len(returns)):
    past = returns[i - ROLLING_WINDOW : i]
    rolling_var.append(historical_var(past, 0.95))
    rolling_cvar.append(historical_cvar(past, 0.95))
rolling_var = np.array(rolling_var)
rolling_cvar = np.array(rolling_cvar)
rolling_dates = dates[ROLLING_WINDOW:]

rolling_summary = pl.DataFrame(
    {
        "metric": ["Mean VaR(95%)", "Mean CVaR(95%)", "Mean CVaR/VaR ratio"],
        "value": [
            f"{np.mean(rolling_var) * 100:.3f}%",
            f"{np.mean(rolling_cvar) * 100:.3f}%",
            f"{np.mean(rolling_cvar) / np.mean(rolling_var):.2f}x",
        ],
    }
)
rolling_summary

# %%
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, subplot_titles=["Rolling VaR and CVaR", "CVaR / VaR ratio"]
)
fig.add_trace(
    go.Scatter(
        x=rolling_dates,
        y=rolling_var * 100,
        mode="lines",
        name="VaR 95%",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)
_ = fig

# %% [markdown]
# 两个序列都使用过去 252 个交易日的滚动窗口，以未经年化的日收益率计算。下图将预期短缺（CVaR）除以 VaR，以显示仅靠损失阈值上升无法解释的尾部损失严重程度变化。

# %%
fig.add_trace(
    go.Scatter(
        x=rolling_dates,
        y=rolling_cvar * 100,
        mode="lines",
        name="CVaR 95%",
        line=dict(color=COLORS["negative"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=rolling_dates,
        y=rolling_cvar / rolling_var,
        mode="lines",
        name="Ratio",
        line=dict(color=COLORS["copper"]),
    ),
    row=2,
    col=1,
)
# 显示文字：风险（%）
fig.update_yaxes(title_text="Risk (%)", row=1, col=1)
fig.update_yaxes(title_text="CVaR / VaR", row=2, col=1)
fig.update_layout(
    title=(
        "Rolling VaR and CVaR, and the ratio between them"
        "<br><sup>252-trading-day trailing window; daily, unannualized returns</sup>"
    ),
    height=600,
)
# 显示文字：上下两幅图覆盖整个样本期。上图中，滚动 VaR 与 CVaR 同向变动，并在 2008 年和 2020 年急剧上升。下图显示两者的比值，该比值始终大于一，其变化独立于上图的风险水平。
show_plotly_with_alt(
    fig,
    "Two stacked panels over the full sample. The upper shows rolling VaR and CVaR moving together, spiking in 2008 and 2020. The lower shows their ratio, which stays above one throughout and moves independently of the level above it.",
)

# %% [markdown]
# <a id="8-tail-risk-conditioned-on-the-volatility-state"></a>
#
# ## 8. 不同波动状态下的条件尾部风险
#
# 无条件 VaR 综合了不同市场状态，掩盖了高波动时期尾部风险的放大。每天都使用截至前一交易日收盘的 63 个交易日的日波动率，并用当时可得的历史数据在扩展窗口内计算三分位阈值。当日收益率从不参与判定自身所属的市场状态。

# %%
regime_frame = returns_spy.with_columns(
    rolling_vol=pl.col("ret").rolling_std(window_size=REGIME_WINDOW).shift(1)
)
rolling_vol = regime_frame["rolling_vol"].to_numpy()
low_threshold = np.full(len(rolling_vol), np.nan)
high_threshold = np.full(len(rolling_vol), np.nan)
regimes = np.full(len(rolling_vol), None, dtype=object)

# %% [markdown]
# 每天计算阈值时，扩展窗口仅使用当天早晨已知的滞后波动率观测值。设定最短历史长度，可避免在样本初期使用不稳定的三分位数。

# %%
for i, current_vol in enumerate(rolling_vol):
    available_history = rolling_vol[: i + 1]
    available_history = available_history[np.isfinite(available_history)]
    if np.isfinite(current_vol) and len(available_history) >= REGIME_MIN_HISTORY:
        low_threshold[i], high_threshold[i] = np.quantile(available_history, [0.33, 0.67])
        regimes[i] = (
            "Low Vol"
            if current_vol <= low_threshold[i]
            else "Mid Vol"
            if current_vol <= high_threshold[i]
            else "High Vol"
        )

valid_regimes = np.array([regime is not None for regime in regimes])
vol_dates = dates[valid_regimes]
vol_returns = returns[valid_regimes]
regimes = regimes[valid_regimes]

regime_rows = []
regime_stats = {}
for regime in ["Low Vol", "Mid Vol", "High Vol"]:
    mask = regimes == regime
    regime_ret = vol_returns[mask]
    var_val = historical_var(regime_ret, 0.95) * 100
    cvar_val = historical_cvar(regime_ret, 0.95) * 100
    regime_stats[regime] = {"var": var_val, "cvar": cvar_val, "n": int(mask.sum())}
    regime_rows.append(
        {
            "regime": regime,
            "n_days": int(mask.sum()),
            "var_95_pct": var_val,
            "cvar_95_pct": cvar_val,
            "cvar_var_ratio": cvar_val / var_val,
        }
    )
regime_df = pl.DataFrame(regime_rows).with_columns(pl.exclude("regime").round(3))

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["VaR by regime", "CVaR by regime"])
regime_names = list(regime_stats.keys())
colors = [COLORS["positive"], COLORS["amber"], COLORS["negative"]]
for col_i, metric in enumerate(["var", "cvar"], 1):
    vals = [regime_stats[r][metric] for r in regime_names]
    fig.add_trace(
        go.Bar(x=regime_names, y=vals, marker_color=colors, showlegend=False),
        row=1,
        col=col_i,
    )
    fig.update_yaxes(title_text=f"{metric.upper()} (%)", row=1, col=col_i)
fig.update_layout(
    title=(
        "VaR and CVaR by point-in-time volatility state"
        "<br><sup>Prior-close 63-trading-day volatility; expanding point-in-time terciles</sup>"
    ),
    height=400,
)
# 显示文字：两幅柱状图分别展示 VaR（左）与 CVaR（右），每根柱子对应一种波动状态。从低波动状态到高波动状态，两项指标均大幅上升。
show_plotly_with_alt(
    fig,
    "Two bar panels, VaR on the left and CVaR on the right, each with one bar per volatility state. Both rise steeply from the low state to the high one.",
)

# %% tags=["results"]
low_vol_stats = regime_stats["Low Vol"]
high_vol_stats = regime_stats["High Vol"]
# 显示文字：CVaR 从低波动状态的 `{low_vol_stats['cvar']:.2f}`% 升至高波动状态的 `{high_vol_stats['cvar']:.2f}`%，达到原水平的 `{high_vol_stats['cvar'] / low_vol_stats['cvar']:.1f}`x。每个状态标签在相应收益率出现之前就已知，因此风控可以使用该状态，而不会引入同一根 K 线内的前视偏差。
display(
    Markdown(
        f"CVaR rises from {low_vol_stats['cvar']:.2f}% in the low-volatility state to "
        f"{high_vol_stats['cvar']:.2f}% in the high-volatility state, a "
        f"{high_vol_stats['cvar'] / low_vol_stats['cvar']:.1f}x increase. Because each "
        "label is available before the return it classifies, a risk control can use this "
        "state without same-bar look-ahead."
    )
)

# %% [markdown]
# <a id="9-how-deep-the-losses-went-and-how-long-recovery-took"></a>
#
# ## 9. 损失有多深，恢复用了多久
#
# VaR 和 CVaR 衡量单期损失，回撤则刻画*路径*风险，即损失有多深、恢复需要多久。对于同一收益率序列，回撤指标与尾部指标侧重于同一分布的不同方面。


# %%
def drawdown_path(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 返回累计财富、截至各期的历史峰值和回撤（以负百分比 % 表示）三个序列。
    """Return cumulative wealth, running peak, and drawdown (negative %) series."""
    wealth = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    dd = wealth / peak - 1
    return wealth, peak, dd


wealth, peak, drawdown = drawdown_path(returns)
max_dd = float(drawdown.min())
max_dd_idx = int(drawdown.argmin())
# 索引 -1 表示首个收益率之前的价格观测值。
peak_idx = int(np.argmax(np.r_[1.0, wealth[: max_dd_idx + 1]])) - 1
peak_date = (
    etf_panel.filter(pl.col("symbol") == SYMBOL)["timestamp"].min()
    if peak_idx == -1
    else dates[peak_idx]
)
recovery_offset = np.where(wealth[max_dd_idx:] >= peak[max_dd_idx])[0]
recovery_idx = int(max_dd_idx + recovery_offset[0]) if recovery_offset.size else None

drawdown_summary = pl.DataFrame(
    {
        "metric": [
            "Max drawdown",
            "Max-drawdown trough date",
            "Prior peak date",
            "Recovery date",
            "Drawdown duration (trading days)",
            "Recovery duration (trading days)",
        ],
        "value": [
            f"{max_dd * 100:.2f}%",
            str(pd.Timestamp(dates[max_dd_idx]).date()),
            str(pd.Timestamp(peak_date).date()),
            str(pd.Timestamp(dates[recovery_idx]).date())
            if recovery_idx is not None
            else "not recovered in sample",
            str(max_dd_idx - peak_idx),
            str(recovery_idx - max_dd_idx) if recovery_idx is not None else "not recovered",
        ],
    }
)
drawdown_summary

# %%
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, subplot_titles=[f"{SYMBOL} growth of $1", "Drawdown"]
)
fig.add_trace(
    go.Scatter(x=dates, y=wealth, mode="lines", name="Wealth", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=peak,
        mode="lines",
        name="Peak",
        line=dict(color=COLORS["neutral"], dash="dash"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=drawdown * 100,
        mode="lines",
        name="Drawdown",
        fill="tozeroy",
        line=dict(color=COLORS["negative"]),
    ),
    row=2,
    col=1,
)
_ = fig

# %% [markdown]
# 下图按惯例用负百分比绘制回撤，零位于纵轴顶端。财富序列每创新高，回撤曲线就回到零；财富下跌时，曲线从零向下延伸，因此可以直接从纵轴读出每个谷底的深度。

# %%
# 显示文字：财富（$1 → x）
fig.update_yaxes(title_text="Wealth ($1 → x)", row=1, col=1)
# 显示文字：回撤（%）
fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
# 显示文字：`{SYMBOL}` 的财富曲线与回撤
fig.update_layout(
    title=f"{SYMBOL} wealth curve and drawdown",
    height=600,
    showlegend=True,
)
# 显示文字：上下两幅图共用日期轴。上图显示一美元投资的财富变化及截至各期的历史峰值，下图以顶部为零线，用负百分比绘制回撤。2008 年的谷底远深于其他谷底，之后用了数年才恢复到此前的峰值。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis: growth of one dollar with its running peak above, and drawdown below plotted as a negative percentage from a zero line at the top. The 2008 trough is by far the deepest and the recovery back to the previous peak takes years.",
)

# %% [markdown]
# 最大回撤衡量样本路径上最严重的损失，而从谷底恢复到前期峰值所用的时间，反映了资金配置者和风控人员在实际运作中要承受多久的压力。尾部指标（CVaR）与路径指标（最大回撤）往往同向变动，但路径指标还取决于损失发生的*顺序*：两个 CVaR 相同的分布可能带来截然不同的回撤经历。

# %% [markdown]
# <a id="10-how-much-diversification-removes"></a>
#
# ## 10. 分散投资能降低多少风险
#
# 将各资产单独估计的尾部风险加权求和，再减去组合的尾部风险，所得差额衡量的是样本中观察到的分散化效益。与 CVaR 不同，VaR 一般不具有次可加性，因此本样本中分散投资降低了 VaR，只是经验观察，并无数学保证。


# %%
def portfolio_tail_risk(
    returns_matrix: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.95,
) -> dict:
    # 中文说明
    # 计算投资组合的经验 VaR 和 CVaR，并与各资产单独估计值的加权和比较。
    """Compute empirical portfolio VaR and CVaR against weighted stand-alone estimates."""
    portfolio_returns = returns_matrix @ weights
    individual_var = np.array(
        [historical_var(returns_matrix[:, i], confidence) for i in range(returns_matrix.shape[1])]
    )
    individual_cvar = np.array(
        [historical_cvar(returns_matrix[:, i], confidence) for i in range(returns_matrix.shape[1])]
    )
    undiversified_var = float(np.sum(weights * individual_var))
    undiversified_cvar = float(np.sum(weights * individual_cvar))
    diversified_var = float(historical_var(portfolio_returns, confidence))
    diversified_cvar = float(historical_cvar(portfolio_returns, confidence))
    return {
        "portfolio_var": diversified_var,
        "portfolio_cvar": diversified_cvar,
        "undiversified_var": undiversified_var,
        "undiversified_cvar": undiversified_cvar,
        "var_benefit": 1 - diversified_var / undiversified_var,
        "cvar_benefit": 1 - diversified_cvar / undiversified_cvar,
        "portfolio_returns": portfolio_returns,
    }


# %%
asset_returns = returns_wide.select(PORTFOLIO_SYMBOLS).to_numpy()
weights = np.ones(len(PORTFOLIO_SYMBOLS)) / len(PORTFOLIO_SYMBOLS)
port_var_result = portfolio_tail_risk(asset_returns, weights, confidence=0.95)

portfolio_summary = pl.DataFrame(
    {
        "metric": ["VaR", "CVaR"],
        "portfolio_pct": [
            port_var_result["portfolio_var"] * 100,
            port_var_result["portfolio_cvar"] * 100,
        ],
        "weighted_standalone_pct": [
            port_var_result["undiversified_var"] * 100,
            port_var_result["undiversified_cvar"] * 100,
        ],
    }
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=portfolio_summary["metric"],
        y=portfolio_summary["portfolio_pct"],
        name="Equal-weight portfolio",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=portfolio_summary["metric"],
        y=portfolio_summary["weighted_standalone_pct"],
        name="Weighted stand-alone risk",
        marker_color=COLORS["amber"],
    )
)
# 显示文字：组合尾部风险与各资产单独风险加权和的比较
# 显示文字：尾部风险指标（95% 置信水平）
# 显示文字：损失（占资产净值的 %）
fig.update_layout(
    title="Portfolio tail risk against the weighted stand-alone sum",
    xaxis_title="Tail measure (95% confidence)",
    yaxis_title="Loss (% of NAV)",
    barmode="group",
    height=400,
)
# 显示文字：分组柱状图将等权组合的 VaR 和 CVaR 分别与各基金单独计算的对应指标的加权和进行比较。代表组合的柱子明显较矮。
show_plotly_with_alt(
    fig,
    "Grouped bars comparing the equal-weight portfolio's VaR and CVaR against the weighted sum of the same measures computed for each fund on its own. The portfolio bars are visibly shorter.",
)

# %% tags=["results"]
# 显示文字：等权组合的 VaR 为 `{port_var_result['portfolio_var']:.2%}`，各资产单独估计的 VaR 加权和为 `{port_var_result['undiversified_var']:.2%}`，样本中观察到的风险降幅为 `{port_var_result['var_benefit']:.1%}`。CVaR 降低了 `{port_var_result['cvar_benefit']:.1%}`；与 VaR 的情况不同，这一降险效果符合 CVaR 普遍具有的次可加性。
display(
    Markdown(
        f"The equal-weight portfolio's VaR is {port_var_result['portfolio_var']:.2%}, "
        f"compared with {port_var_result['undiversified_var']:.2%} for the weighted "
        f"stand-alone estimates, an empirical benefit of {port_var_result['var_benefit']:.1%}. "
        f"CVaR falls by {port_var_result['cvar_benefit']:.1%}; unlike VaR, this benefit is "
        "consistent with CVaR's general subadditivity property."
    )
)

# %% [markdown]
# <a id="does-the-benefit-hold-when-it-is-needed"></a>
#
# ### 需要分散投资时，它还能降低风险吗
#
# 如果全样本中测得的分散化效益在损失真正发生的市场状态下消失，那么这一结果就几乎没有用处。众所周知，危机期间各资产类别间的相关性高于市场平静时。将相同的波动状态标签用于已按日期对齐的 ETF 面板数据，就可以分别衡量每种状态下的分散化效益。每个标签在对应收益率出现之前就已知，因此当时本可以据此配置组合头寸。

# %%
regime_labels = pl.DataFrame({"timestamp": vol_dates, "regime": regimes})
portfolio_by_regime = returns_wide.join(regime_labels, on="timestamp", how="inner")
regime_portfolio_rows = []
for regime in ["Low Vol", "Mid Vol", "High Vol"]:
    regime_matrix = portfolio_by_regime.filter(pl.col("regime") == regime).select(PORTFOLIO_SYMBOLS)
    result = portfolio_tail_risk(regime_matrix.to_numpy(), weights, confidence=0.95)
    regime_portfolio_rows.append(
        {
            "regime": regime,
            "n_days": regime_matrix.height,
            "var_benefit_pct": result["var_benefit"] * 100,
            "cvar_benefit_pct": result["cvar_benefit"] * 100,
        }
    )
regime_portfolio_df = pl.DataFrame(regime_portfolio_rows)

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=regime_portfolio_df["regime"],
        y=regime_portfolio_df["var_benefit_pct"],
        name="VaR benefit",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=regime_portfolio_df["regime"],
        y=regime_portfolio_df["cvar_benefit_pct"],
        name="CVaR benefit",
        marker_color=COLORS["copper"],
    )
)
# 显示文字：各波动状态下的实测分散化效益
# 显示文字：当时可判定的波动状态
# 显示文字：实测分散化效益（%）
fig.update_layout(
    title="Empirical diversification benefit by volatility state",
    xaxis_title="Point-in-time volatility state",
    yaxis_title="Empirical diversification benefit (%)",
    barmode="group",
    height=400,
)
# 显示文字：分组柱状图展示 VaR 和 CVaR 的分散化效益，每种波动状态对应一对柱子，表示在该状态下，相对于各资产单独承担的尾部风险，构建组合能降低多少风险。
show_plotly_with_alt(
    fig,
    "Grouped bars of the VaR and CVaR diversification benefit, one pair per volatility state, showing how much of the standalone tail risk the portfolio removes in each.",
)

# %% tags=["results"]
regime_portfolio_lookup = {row["regime"]: row for row in regime_portfolio_df.iter_rows(named=True)}
low_regime_benefit = regime_portfolio_lookup["Low Vol"]["cvar_benefit_pct"]
high_regime_benefit = regime_portfolio_lookup["High Vol"]["cvar_benefit_pct"]
benefit_direction = "contracts" if high_regime_benefit < low_regime_benefit else "expands"
# 显示文字：实测的 CVaR 降幅从低波动状态下的 `{low_regime_benefit:.1f}`% `{benefit_direction}`至高波动状态下的 `{high_regime_benefit:.1f}`%。这一结果仅针对本样本；由于状态标签在当时就已知，风控当时就可以据此区分状态并采取行动。
display(
    Markdown(
        f"The empirical CVaR benefit {benefit_direction} from {low_regime_benefit:.1f}% "
        f"in the low-volatility state to {high_regime_benefit:.1f}% in the "
        "high-volatility state. The result is sample-specific; the point-in-time labels "
        "make the comparison one a risk control could have acted on at the time."
    )
)

# %% [markdown]
# <a id="11-scoring-volatility-forecasts"></a>
#
# ## 11. 为波动率预测评分
#
# 风险管理依赖准确的波动率预测。可以用两个互补的损失函数评价预测质量：
#
# $$\text{MSE} = \frac{1}{T}\sum_{t=1}^T (\hat{\sigma}_t^2 - \sigma_t^2)^2$$
#
# $$\text{QLIKE} = \frac{1}{T}\sum_{t=1}^T \left[\log(\hat{\sigma}_t^2) + \frac{\sigma_t^2}{\hat{\sigma}_t^2}\right]$$
#
# QLIKE 的惩罚不对称，更适合风险管理：低估波动率会给风险管理带来危险，因此受到的惩罚比高估更重。我们用日收益率的平方作为波动率的代理指标 $\sigma_t^2$。第 9 章更深入地讨论了 GARCH；这里拟合一个简洁的 GARCH(1,1) 模型，仅供比较。


# %% [markdown]
# <a id="qlike-loss"></a>
#
# ### QLIKE 损失
#
# QLIKE 对低估波动率的惩罚重于对高估波动率的惩罚。


# %%
def qlike_loss(forecast_var: np.ndarray, proxy_var: np.ndarray) -> float:
    # 中文说明
    # QLIKE 损失：$\log(\hat{\sigma}^2) + \sigma^2_{\text{proxy}} / \hat{\sigma}^2$。
    """QLIKE loss: $\\log(\\hat{\\sigma}^2) + \\sigma^2_{\\text{proxy}} / \\hat{\\sigma}^2$."""
    mask = (forecast_var > 0) & np.isfinite(forecast_var) & np.isfinite(proxy_var)
    f, p = forecast_var[mask], proxy_var[mask]
    return float(np.mean(np.log(f) + p / f))


# %% [markdown]
# <a id="variance-mse"></a>
#
# ### 方差预测的均方误差
#
# 在比较波动率预测时，均方误差（MSE）提供了对称的基准损失函数。


# %%
def variance_mse(forecast_var: np.ndarray, proxy_var: np.ndarray) -> float:
    # 中文说明
    # 方差预测的均方误差：$(\hat{\sigma}^2 - \sigma^2_{\text{proxy}})^2$。
    """Variance MSE: $(\\hat{\\sigma}^2 - \\sigma^2_{\\text{proxy}})^2$."""
    return float(np.mean((forecast_var - proxy_var) ** 2))


# %%
ret_series = pd.Series(returns, index=pd.DatetimeIndex(dates))
proxy_var = ret_series**2

# 第 t 天的滚动方差和 EWMA 方差仅使用截至 t-1 日的收益率。GARCH 参数仅用评估期开始之前的观测值估计一次；之后模型参数保持固定，每当评估期内出现新的收益率，就递推更新条件方差。
rolling_var_21 = ret_series.rolling(ROLLING_VAR_WINDOW).var().shift(1).dropna()
# RiskMetrics EWMA：sigma^2_t = lambda * sigma^2_{t-1} + (1 - lambda) * r^2_{t-1}，计算的是收益率平方的指数加权平均值。pandas 的 .ewm().var() 使用另一种估计量，计算相对于加权均值并经偏差校正的加权方差，因此与此处 lambda 对应的估计量不同。
ewma_var = (ret_series**2).ewm(alpha=1 - EWMA_LAMBDA).mean().shift(1).dropna()
garch_model = arch_model(ret_series * 100, vol="Garch", p=1, q=1, dist="normal")
garch_fit = garch_model.fit(last_obs=FORECAST_EVALUATION_START, disp="off")
garch_forecast = garch_fit.forecast(
    horizon=1,
    start=FORECAST_EVALUATION_START,
    align="target",
    reindex=True,
)
garch_var = (garch_forecast.variance["h.1"] / 10_000).dropna()

common_idx = rolling_var_21.index.intersection(ewma_var.index).intersection(garch_var.index)
common_idx = common_idx[common_idx >= pd.Timestamp(FORECAST_EVALUATION_START)]
proxy_aligned = proxy_var.loc[common_idx].values
rolling_aligned = rolling_var_21.loc[common_idx].values
ewma_aligned = ewma_var.loc[common_idx].values
garch_aligned = garch_var.loc[common_idx].values

forecast_eval_df = pl.DataFrame(
    [
        {
            "method": name,
            "qlike": qlike_loss(fcast, proxy_aligned),
            "mse_x_1e6": variance_mse(fcast, proxy_aligned) * 1e6,
        }
        for name, fcast in [
            ("Rolling 21d", rolling_aligned),
            (f"EWMA λ={EWMA_LAMBDA}", ewma_aligned),
            ("GARCH(1,1)", garch_aligned),
        ]
    ]
).with_columns(pl.exclude("method").round(4))

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["QLIKE", "Variance MSE"])
fig.add_trace(
    go.Scatter(
        x=forecast_eval_df["method"],
        y=forecast_eval_df["qlike"],
        mode="markers+text",
        text=[f"{value:.3f}" for value in forecast_eval_df["qlike"]],
        textposition="top center",
        marker=dict(color=COLORS["blue"], size=12),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=forecast_eval_df["method"],
        y=forecast_eval_df["mse_x_1e6"],
        mode="markers+text",
        text=[f"{value:.3f}" for value in forecast_eval_df["mse_x_1e6"]],
        textposition="top center",
        marker=dict(color=COLORS["copper"], size=12),
        showlegend=False,
    ),
    row=1,
    col=2,
)
# 显示文字：平均 QLIKE（越低越好）
fig.update_yaxes(title_text="Average QLIKE (lower is better)", row=1, col=1)
# 显示文字：MSE（x 1e-6；越低越好）
fig.update_yaxes(title_text="MSE (x 1e-6; lower is better)", row=1, col=2)
# 显示文字：用 QLIKE 和方差均方误差为波动率预测评分
fig.update_layout(
    title="Volatility forecasts scored by QLIKE and by variance MSE",
    height=400,
)
# 显示文字：两幅图用带标签的数据点比较三种波动率预测，左图使用 QLIKE，右图使用方差预测的均方误差。两种损失函数对这三种方法给出的排名并不完全相同。
show_plotly_with_alt(
    fig,
    "Two panels of labelled points comparing three volatility forecasts, by QLIKE on the left and variance MSE on the right. The two loss functions do not order the three methods identically.",
)

# %% tags=["results"]
qlike_winner = forecast_eval_df.sort("qlike").row(0, named=True)
mse_winner = forecast_eval_df.sort("mse_x_1e6").row(0, named=True)
# 显示文字：从 `{common_idx.min().date()}` 至 `{common_idx.max().date()}`，`{qlike_winner['method']}` 的 QLIKE 最低（`{qlike_winner['qlike']:.3f}`），`{mse_winner['method']}` 的方差预测均方误差最低（`{mse_winner['mse_x_1e6']:.3f}` x $10^{-6}$）。GARCH 参数在该区间开始前估计，滚动预测和 EWMA 预测则均显式作了滞后处理。收益率平方作为波动率代理指标仍有很大噪声，因此不能仅凭损失值的微小差异判定哪种方法在经济意义上更优。
display(
    Markdown(
        f"From {common_idx.min().date()} through {common_idx.max().date()}, "
        f"{qlike_winner['method']} has the lowest QLIKE ({qlike_winner['qlike']:.3f}) and "
        f"{mse_winner['method']} has the lowest variance MSE "
        f"({mse_winner['mse_x_1e6']:.3f} x $10^{{-6}}$). GARCH parameters are estimated "
        "before this interval, while rolling and EWMA forecasts are explicitly lagged. "
        "Squared returns remain a noisy volatility proxy, so small loss gaps should not be "
        "treated as economically decisive."
    )
)

# %% [markdown]
# <a id="12-persist-the-two-artifacts-the-books-figures-read"></a>
#
# ## 12. 保存书中绘图所用的两张数据表
#
# 纸质书本章中的两幅图使用本笔记本的输出数据重新绘制，没有直接采用笔记本中的图表，因此需要将对应的两张表写入磁盘。除此之外不保存其他输出：每多保存一份没有明确使用者的结果，就多一份可能已经过时却无人察觉的数据。

# %%
var_comparison_df = pl.DataFrame(
    {
        "confidence": [f"{round(c * 100)}%" for c in CONFIDENCE_LEVELS] * 4,
        "method": ["historical"] * 3
        + ["parametric"] * 3
        + ["cornish_fisher"] * 3
        + ["monte_carlo"] * 3,
        "var_pct": list(var_df["historical"])
        + list(var_df["parametric"])
        + list(var_df["cornish_fisher"])
        + list(var_df["monte_carlo"]),
    }
)
var_comparison_df.write_parquet(OUTPUT_DIR / "var_method_comparison.parquet")
regime_df.write_parquet(OUTPUT_DIR / "regime_conditional_risk.parquet")
# 显示文字：var_method_comparison.parquet   `{len(var_comparison_df)}` 行 -> 书中图 19.2
# regime_conditional_risk.parquet `{len(regime_df)}` 行 -> 书中图 19.3
print(
    f"var_method_comparison.parquet   {len(var_comparison_df)} rows -> book figure 19.2\n"
    f"regime_conditional_risk.parquet {len(regime_df)} rows -> book figure 19.3"
)

# %% tags=["results"]
high_low_cvar_ratio = high_vol_stats["cvar"] / low_vol_stats["cvar"]
rolling_cvar_var_ratio = np.mean(rolling_cvar) / np.mean(rolling_var)
# 显示文字：在 `{N_DAYS:,}` 个交易日中，`{best_result['method']}` VaR 的实际超限次数最接近预期，实际与预期超限次数之比为 `{best_result['exception_ratio']:.2f}`，Kupiec 检验的 $p=`{best_result['kupiec_pvalue']:.3f}`$。滚动 CVaR 的均值是滚动 VaR 均值的 `{rolling_cvar_var_ratio:.2f}` 倍。按波动状态分组后，压力最大的三分位组的 CVaR 是最平静组的 `{high_low_cvar_ratio:.1f}` 倍。相对于各资产单独估计的 CVaR 加权和，等权组合降低了 `{port_var_result['cvar_benefit']:.1%}` 的风险。`{SYMBOL}` 的最大回撤为 `{max_dd:.1%}`，从谷底回到前期峰值用了 `{recovery_idx - max_dd_idx:,}` 个交易日。
display(
    Markdown(
        f"Across {N_DAYS:,} sessions, {best_result['method']} VaR came closest to its exception "
        f"budget, with an exception ratio of {best_result['exception_ratio']:.2f} and Kupiec "
        f"$p={best_result['kupiec_pvalue']:.3f}$. Rolling CVaR averaged "
        f"{rolling_cvar_var_ratio:.2f} times rolling VaR. Conditioning on "
        f"the volatility state raised CVaR by a factor of {high_low_cvar_ratio:.1f} between the "
        f"calmest and most stressed terciles. The equal-weight basket removed "
        f"{port_var_result['cvar_benefit']:.1%} of the weighted stand-alone CVaR. "
        f"{SYMBOL}'s worst drawdown was {max_dd:.1%}, taking "
        f"{recovery_idx - max_dd_idx:,} trading days to recover."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **风险数值隐含了对损失超限频率的判断，应以实际超限频率检验它。** 给定置信水平的 VaR
#    对应一个预期超限率。统计实际超限次数，与该置信水平隐含的预期次数比较，
#    再用统计检验判断差异是否超出了抽样噪声所能解释的范围。
#    从未经过回测的估计只是一个未经验证的判断。
#
# 2. **既要报告损失超限的频率，也要报告超限损失的严重程度。** VaR 只给出损失阈值。
#    CVaR 衡量损失超过阈值时的平均损失。阈值越深入尾部，两者的差距就越大，
#    而这恰恰是风险限额应当发挥约束作用的地方。
#
# 3. **用偏度和峰度修正正态分布是有代价的。** Cornish-Fisher
#    展开采用截断多项式。对于厚尾收益率，它对分位数的调整可能无法改善覆盖率。
#    在这里的回测中，它的表现并不优于未经修正的正态模型。
#
# 4. **判断市场状态时，要使用相应收益率产生之前就已知的信息。** 用于判定每日市场状态的
#    波动率只用到前一日收盘时的数据。划分波动率区间的阈值根据逐日扩展的历史样本计算，
#    而非用全样本拟合。如果状态标签用到了未来信息，
#    那么据此得到的任何条件风险估计都无法用于指导原本要据此实施的
#    风险控制。
#
# 5. **检查分散投资能否在需要时降低风险。** 在长期样本中，平静时期占大多数，
#    因此全样本的平均分散化效益可能主要反映这些时期的情况。按波动率状态分别衡量这种效益，
#    才能回答投资组合实际面临的问题。
#
# 6. **选择能反映决策后果不对称性的损失函数。** 平方误差对同等幅度的波动率高估和低估
#    给予相同的惩罚。在风险管理中，两者的后果不同：低估波动率会使头寸在行情不利的日子到来时仍然过大，
#    而 QLIKE 对低估的惩罚更重。这两种损失函数可能会对同样的三个预测
#    给出不同的排名。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 所有估计都只预测下一日，除波动率状态外，不以其他因素为条件。
#   只有当各日收益率相互独立时，才能将单日风险数值乘以十的平方根，
#   换算为监管要求的十日风险数值。第 6 节中超限事件成簇出现的现象
#   并不支持这一假设。
# - Kupiec 检验只看超限次数，不看超限时间。即使模型的所有超限事件都集中在同一个月，
#   只要总次数符合预期，它就能通过检验，尽管模型存在严重偏差。
# - 历史 VaR 的损失估计不会超过窗口内的最大损失，因此恰恰在近期市场平静时，
#   它会低估风险。
# - 比较预测时，使用日收益率的平方作为波动率的代理指标。该指标无偏，但噪声极大。
#   无论使用哪种损失函数，微小的差异都不足以判定优劣。
# - 划分市场状态的三分位点根据本样本自身的波动率分布计算，因此各状态反映的是波动率在这一时期的
#   相对高低，而非绝对水平。
# - 分散化分析仅使用一个样本，对五只 ETF 等权配置。结果描述的是这个投资组合
#   在这一时期的表现。
#
# **下一篇**：[`06_stress_testing`](06_stress_testing.ipynb) 探讨一个问题：对于拟合时未纳入的危机，
# 这些估计会给出怎样的风险判断？
