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
# <a id="garch-volatility-features"></a>
#
# # GARCH 波动率特征
#
# **第 9 章｜第 9.3 节**
#
# **Docker 镜像**：`ml4t`
#
# 上一本笔记本拟合收益的均值，几乎找不到可预测的部分。方差则不同：大幅波动成簇出现，因此今天的变动幅度对明天的波动大小有较强提示。**GARCH** 对此建模，每个交易日给出一个数，估计下一交易日预期有多波动，恰好可以构成特征列。
#
# **学习目标**
#
# - 拟合波动率模型之前，先检验序列是否具有模型要描述的性质。
# - 从实际作用解读两个 GARCH 参数：新变动能把估计推动多少，此前的估计会保留多久。
# - 提取条件波动率作为一列，并检验模型是否捕捉到准备刻画的特性。
# - 扩展模型，使下跌比同幅度上涨更能推高波动率，并衡量新增参数是否值得。
# - 将波动率估计转换成风险指标，并用实际结果核验。
#
# **对应书中内容**
#
# 第 9 章第 9.3 节（波动率特征）。
#
# **先修知识**
#
# ARCH-LM 检验与波动聚集的图形特征见 `01_visual_diagnostics`。预测值与可用特征列的区别见 `07_arima_features`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# GARCH 波动率特征：条件波动率、持续性与非对称性。
"""GARCH Volatility Features - conditional volatility, persistence, and asymmetry."""

import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from arch import arch_model
from arch.univariate.base import DataScaleWarning
from IPython.display import display
from ml4t.diagnostic.evaluation.volatility import arch_lm_test
from ml4t.engineer.features.volatility import (
    ewma_volatility,
    garch_forecast,
    realized_volatility,
    volatility_of_volatility,
    volatility_percentile_rank,
)
from scipy.stats import norm, probplot
from statsmodels.graphics.tsaplots import plot_acf

from case_studies.utils.temporal import garch11_conditional_volatility
from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"
MAX_SYMBOLS = 0  # 设为 0 时读取面板中的所有证券
SEED = 42

# %% [markdown]
# <a id="returns-and-the-scale-they-are-measured-in"></a>
#
# ## 收益率及其计量尺度
#
# 有一个细节影响下面许多数值。`arch` 在方差上作最大似然估计，若日收益以小数表示，其方差约为百分之零点零一，小到使优化器进入数值条件较差的区域并发出警告。将收益乘一百换成百分比可解决问题，而不改变模型实质：关键的两个参数是比例，不随尺度变化，常数项则按缩放倍数的平方变化。
#
# 本篇的收益全部以**百分比**表示，各次拟合得到的波动率是每交易日百分比标准差。展示年化数值时，再乘以每年交易日数的平方根。

# %%
RETURN_SCALE = 100  # 收益取百分比，这是 `arch` 数值条件较好的尺度
SESSIONS_PER_YEAR = 252
DEMONSTRATION_SYMBOL = "SPY"
MINIMUM_SESSIONS = 500

start, end = (datetime.strptime(value, "%Y-%m-%d").date() for value in (START_DATE, END_DATE))
etfs = (
    load_etfs()
    .filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
    .sort("timestamp")
)

symbols = etfs["symbol"].unique().sort().to_list()
if MAX_SYMBOLS > 0:
    symbols = symbols[:MAX_SYMBOLS]


def symbol_returns(symbol: str) -> pd.Series | None:
    # 中文说明
    # 返回单个证券的百分比对数收益；若历史太短则返回 None。
    """Log returns in percent for one symbol, or None where the history is too short."""
    frame = (
        etfs.filter(pl.col("symbol") == symbol)
        .select(["timestamp", "close"])
        .with_columns(returns=pl.col("close").log().diff() * RETURN_SCALE)
        .drop_nulls()
    )
    if frame.height < MINIMUM_SESSIONS:
        return None
    series = frame.to_pandas().set_index("timestamp")["returns"]
    series.index = pd.DatetimeIndex(series.index)
    return series


returns = symbol_returns(DEMONSTRATION_SYMBOL)
assert returns is not None, f"{DEMONSTRATION_SYMBOL} has fewer than {MINIMUM_SESSIONS} sessions"

# 显示文字：面板：`{len(symbols)}` 只证券，`{START_DATE}` 至 `{END_DATE}`
print(f"Panel: {len(symbols)} symbols over {START_DATE} to {END_DATE}")
# 显示文字：`{DEMONSTRATION_SYMBOL}`：`{len(returns):,}` 个交易日，`{returns.index.min().date()}` 至 `{returns.index.max().date()}`
print(
    f"{DEMONSTRATION_SYMBOL}: {len(returns):,} sessions, "
    f"{returns.index.min().date()} to {returns.index.max().date()}"
)
# 显示文字：日收益：均值 `{returns.mean():.4f}`%，标准差 `{returns.std():.4f}`
print(f"Daily return: mean {returns.mean():.4f} percent, standard deviation {returns.std():.4f}")

# %% [markdown]
# <a id="the-property-the-model-assumes"></a>
#
# ## 模型假定的性质
#
# 只有序列方差随时间变化，且这种变化与自身过去有关，才值得拟合 GARCH。**ARCH-LM 检验**正是问这一点：把平方收益率对其自身滞后回归，联合检验这些滞后是否有解释力。原假设是没有。拒绝意味着近期变动的幅度能预测下一次变动有多大。
#
# 正式检验前先看图。下面三图以原收益、平方收益与滚动标准差三种形式展示同一现象。

# %%
ROLLING_WINDOW = 21  # 计算滚动标准差的交易日数，约一个月

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(returns.index, returns.to_numpy(), linewidth=0.4, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Percent")
# 显示文字：日对数收益率
ax.set_title("Daily log returns")

ax = axes[1]
ax.plot(returns.index, returns.to_numpy() ** 2, linewidth=0.4, color=COLORS["copper"])
# 显示文字：百分数的平方
ax.set_ylabel("Percent squared")
# 显示文字：平方收益率：去掉方向后的同一序列
ax.set_title("Squared returns: the same series with the sign removed")

rolling = returns.rolling(ROLLING_WINDOW).std() * np.sqrt(SESSIONS_PER_YEAR)
ax = axes[2]
ax.fill_between(rolling.index, 0, rolling.to_numpy(), alpha=0.3, color=COLORS["blue"])
ax.plot(rolling.index, rolling.to_numpy(), linewidth=0.8, color=COLORS["blue"])
ax.axhline(rolling.median(), color=COLORS["negative"], linestyle="--", linewidth=0.7)
# 显示文字：全样本中位数
ax.annotate(
    "Median over the sample",
    xy=(0.005, rolling.median()),
    xycoords=("axes fraction", "data"),
    xytext=(0, 4),
    textcoords="offset points",
    fontsize=7,
    color=COLORS["negative"],
)
# 显示文字：年化百分比
ax.set_ylabel("Percent, annualized")
ax.set_xlabel("Session")
# 显示文字：`{ROLLING_WINDOW}` 个交易日的滚动标准差
ax.set_title(f"{ROLLING_WINDOW}-session rolling standard deviation")

# 显示文字：大幅波动经常紧挨着其他大幅波动出现
fig.suptitle("Large moves arrive next to other large moves")
# 显示文字：三幅图共用时间轴。上图是日对数收益率，振幅分阶段扩张、收缩。中图将收益平方，这些阶段就变成集中于 2011、2018、2020 和 2022 年的一簇簇高峰。下图把年化滚动标准差与其中位数比较，可见它常长时间停在中位数的一侧。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top draws daily log returns, whose "
    "amplitude visibly widens and narrows in blocks rather than staying constant. The "
    "middle draws the squared returns, where those blocks become tall spikes clustered in "
    "2011, 2018, 2020 and 2022. The bottom draws a rolling annualized standard deviation "
    "against its median, spending long stretches on one side of it at a time.",
)

# %%
arch_test = arch_lm_test(returns.dropna().to_numpy())
# 显示文字：ARCH-LM 统计量：`{arch_test.test_statistic:.2f}`
print(f"ARCH-LM statistic: {arch_test.test_statistic:.2f}")
print(f"P-value:           {arch_test.p_value:.2e}")
# 显示文字：ARCH 效应：`{arch_test.has_arch_effects}`
print(f"ARCH effects:      {arch_test.has_arch_effects}")

# %% [markdown]
# <a id="the-model"></a>
#
# ## 模型
#
# GARCH(1,1) 将下一交易日方差写为三项的加权组合：常数项、上次波动的平方和上次的方差估计。
#
# $$\sigma^2_t = \omega + \alpha\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}$$
#
# 两个权重决定了模型行为。$\alpha$ 决定新一次变动能改变估计多少，因此 $\alpha$ 较大时估计跳动更剧烈。$\beta$ 决定昨天的估计延续多少，因此 $\beta$ 较大时估计更平滑，冲高后也要更久才回落。二者之和是**持续性**。要使方差具有长期均值，该值须低于一；恰好等于一时，冲击不再衰减。
#
# 将递推展开，估计相当于对过去平方收益做指数加权，衰减系数为 $\beta$，再加由 $\omega$ 决定的底值。这说明模型可跟踪近期有多波动，但对于过去从未显现的信息，它没有提前预知的机制。

# %%
garch = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")

omega, alpha, beta = (garch.params[name] for name in ("omega", "alpha[1]", "beta[1]"))
persistence = alpha + beta
half_life = np.log(0.5) / np.log(persistence)
long_run_volatility = np.sqrt(omega / (1 - persistence)) * np.sqrt(SESSIONS_PER_YEAR)

display(
    pd.DataFrame(
        [
            {
                "quantity": "omega, the constant",
                "value": omega,
                "what it sets": "the floor under the variance",
            },
            {
                "quantity": "alpha",
                "value": alpha,
                "what it sets": "how much a new move moves the estimate",
            },
            {
                "quantity": "beta",
                "value": beta,
                "what it sets": "how much of yesterday's estimate carries over",
            },
            {
                "quantity": "persistence, alpha + beta",
                "value": persistence,
                "what it sets": "how slowly a shock decays",
            },
            {
                "quantity": "half-life, sessions",
                "value": half_life,
                "what it sets": "when half a shock has decayed",
            },
            {
                "quantity": "long-run volatility, annualized percent",
                "value": long_run_volatility,
                "what it sets": "where the estimate returns to",
            },
        ]
    )
)

# %% [markdown]
# 将表中数值连起来看。持续性如此接近一，使波动率估计有参考价值，也使它反应缓慢。表中的半衰期表示一次冲击要过多少个交易日才消退一半，在此期间估计仍带着上一场危机的影响。两个参数作的取舍与前文滚动统计量的窗口长度类似，区别在于这里是从数据估出。

# %% [markdown]
# <a id="asymmetry"></a>
#
# ## 非对称性
#
# 上述模型只让 $\varepsilon^2$ 进入方程，因此把同幅度上涨与下跌完全等同。但在股票中，同幅度下跌通常比上涨更能抬高之后的波动率。**EGARCH** 对方差的对数建模，加入读取上次变动符号的一项，通过新增参数衡量不对称程度。

# %%
egarch = arch_model(returns, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="normal").fit(
    disp="off"
)

display(
    pd.DataFrame(
        [
            {
                "model": "GARCH(1,1)",
                "parameters": len(garch.params),
                "AIC": garch.aic,
                "BIC": garch.bic,
            },
            {
                "model": "EGARCH(1,1,1)",
                "parameters": len(egarch.params),
                "AIC": egarch.aic,
                "BIC": egarch.bic,
            },
        ]
    )
)
# 显示文字：非对称参数：`{egarch.params['gamma[1]']:+.4f}`
print(f"Asymmetry parameter: {egarch.params['gamma[1]']:+.4f}")
# 显示文字：负值表示同幅度下跌比上涨更能推高波动率估计
print("A negative value means a fall raises the volatility estimate more than a rise")

# %% [markdown]
# <a id="did-the-model-capture-what-it-was-fitted-to-capture"></a>
#
# ## 模型是否捕捉到了它要解释的现象？
#
# 检查波动率模型，应看**标准化残差**：将每期收益除以模型估计的当期波动率。若方差模型正确，它们应具有单位方差，且不再发生波动聚集，因此平方残差应无自相关。仍然残留的结构，就是模型遗漏的部分。

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_3x2"])

annualize = np.sqrt(SESSIONS_PER_YEAR)
ax = axes[0, 0]
ax.plot(
    garch.conditional_volatility.index,
    garch.conditional_volatility.to_numpy() * annualize,
    linewidth=0.7,
    color=COLORS["blue"],
    label="GARCH",
)
ax.plot(
    egarch.conditional_volatility.index,
    egarch.conditional_volatility.to_numpy() * annualize,
    linewidth=0.7,
    color=COLORS["amber"],
    alpha=0.8,
    label="EGARCH",
)
# 显示文字：年化百分比
ax.set_ylabel("Percent, annualized")
# 显示文字：两种条件波动率
ax.set_title("The two conditional volatilities")
ax.legend(fontsize=7)

standardized = garch.std_resid.dropna()
ax = axes[0, 1]
ax.plot(standardized.index, standardized.to_numpy(), linewidth=0.3, color=COLORS["blue"])
for level in (-2, 0, 2):
    ax.axhline(level, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：标准差倍数
ax.set_ylabel("Standard deviations")
# 显示文字：标准化残差
ax.set_title("Standardized residuals")

ax = axes[1, 0]
probplot(standardized, dist="norm", plot=ax)
ax.get_lines()[0].set(color=COLORS["blue"], markerfacecolor=COLORS["blue"], markersize=2)
ax.get_lines()[1].set_color(COLORS["negative"])
# 显示文字：与正态分布对照
ax.set_title("Against a normal")
# 显示文字：正态分位数
ax.set_xlabel("Normal quantile")
# 显示文字：样本分位数
ax.set_ylabel("Sample quantile")

ax = axes[1, 1]
plot_acf(standardized**2, lags=40, zero=False, ax=ax)
# 显示文字：平方残差的 ACF
ax.set_title("Squared residuals, ACF")
# 显示文字：滞后交易日数
ax.set_xlabel("Lag, sessions")
# 显示文字：相关系数
ax.set_ylabel("Correlation")

# 显示文字：聚集消失了，厚尾还在
fig.suptitle("The clustering is gone; the tails are not")
# 显示文字：四幅图。左上叠画 GARCH 与 EGARCH 的年化条件波动率，两者通常贴近，急跌时才拉开。右上是标准化残差，正负二处画虚线，部分残差远远越过。左下用分位数图与正态分布比较，左尾明显偏离参考线，右尾只略高于它。右下绘平方残差的自相关，各阶柱均靠近零。
show_with_alt(
    fig,
    "Four panels. Top left overlays the GARCH and EGARCH annualized conditional volatility, "
    "which track each other closely and separate during the sharpest falls. Top right draws "
    "the standardized residuals against dashed lines at plus and minus two, with excursions "
    "well beyond them. Bottom left is a quantile plot of those residuals against a normal, "
    "bending well away from the line in the lower tail and only slightly above it in the "
    "upper. Bottom right is the autocorrelation of the "
    "squared residuals, whose bars sit close to zero at every lag.",
)

# %%
# 显示文字：标准化残差：标准差 `{standardized.std():.4f}`，目标为 1
print(f"Standardized residuals: standard deviation {standardized.std():.4f}, target 1")
# 显示文字：超额峰度：`{standardized.kurtosis():.3f}`，正态分布的目标为 0
print(f"Excess kurtosis: {standardized.kurtosis():.3f}, target 0 for a normal")
beyond_three = float((standardized.abs() > 3).mean())
# 显示文字：超过三个标准差的比例：`{beyond_three:.2%}`，正态分布对应 `{2 * norm.sf(3):.2%}`
print(
    f"Beyond three standard deviations: {beyond_three:.2%}, against {2 * norm.sf(3):.2%} for a normal"
)

# %% [markdown]
# 三项检查通过两项，另一项没有通过。这是常见结果，也说明下一节为何重要。平方残差不再自相关，意味着模型要去除的波动聚集已经消失。但残差明显不服从正态分布：超过三个标准差的频率是正态假设下的数倍，分位数图上看到的正是这一点。
#
# 问题出在假定的新息**分布**。GARCH 对方差的刻画成功，分布形状却不符。可改用尾部更厚的分布，常用 Student-t。下一节的计算恰好对这项差异最敏感。

# %% [markdown]
# <a id="from-a-volatility-estimate-to-a-risk-number"></a>
#
# ## 从波动率估计得到风险指标
#
# 给定置信水平的**风险价值**（VaR）是一个损失门槛，损失超过它的概率应仅为剩余的尾部概率。在正态假设下，可用预测均值加上预测波动率乘相应分位数得到收益口径的界限；有了波动率估计，只需一行计算。
#
# 这项计算也最容易受上一节发现的厚尾影响，不能停在算出数字。下文对样本中每一个交易日，均按该日条件波动率应用同一规则，再数实际超限的次数，看是否符合置信水平所承诺的频率。

# %%
CONFIDENCE_LEVELS = [0.95, 0.99]

conditional = garch.conditional_volatility
mean_return = garch.params["mu"]

# 历史计数使用各交易日本身的条件波动率。风险系统今天要登记的是**下一交易日**的预测。最后一个条件值是对刚刚结束交易日的估计，两者不同。
next_session = garch.forecast(horizon=1, reindex=False)
forecast_mean = float(next_session.mean.iloc[-1, 0])
forecast_volatility = float(np.sqrt(next_session.variance.iloc[-1, 0]))

backtest = pd.DataFrame(
    [
        {
            "confidence": level,
            "promised exceedance rate": 1 - level,
            "observed exceedance rate": float(
                (
                    returns.loc[conditional.index] < mean_return + conditional * norm.ppf(1 - level)
                ).mean()
            ),
            "next-session value at risk, percent": forecast_mean
            + forecast_volatility * norm.ppf(1 - level),
        }
        for level in CONFIDENCE_LEVELS
    ]
)
display(backtest)
# 显示文字：刚结束交易日的条件波动率：`{conditional.iloc[-1]:.4f}`%
print(f"Conditional volatility of the session just ended: {conditional.iloc[-1]:.4f} percent")
# 显示文字：下一交易日的一步预测：`{forecast_volatility:.4f}`%
print(f"One-step forecast for the next session:           {forecast_volatility:.4f} percent")

# %% [markdown]
# 观察到的超限频率高于各置信水平的承诺，而且越深的尾部偏差越大。这正是将正态假设用于厚尾收益的结果：越往尾部走，低估越严重。这里要换的是新息分布，调整方差方程并不能针对性地弥补差距。
#
# 最后一列是风险系统今天会采用的数字。结合旁边一列可知，这个损失门槛在历史上的实际突破频率高于其标签承诺的频率。

# %% [markdown]
# <a id="the-same-estimate-as-a-column-across-the-panel"></a>
#
# ## 将相同的估计构造成跨面板特征列
#
# `arch` 用于拟合模型。在整个面板构建特征时，还有两种实现形式值得了解。
#
# `case_studies.utils.temporal.garch11_conditional_volatility` 在给定参数下向前执行递推，符合逐期特征的需要：训练段拟合，随后对其余时段滤波，确保以后的收益不进入之前的估计。它是 `07_arima_features` 所用 ARIMA 滤波在波动率场景的对应形式。
#
# `ml4t.engineer.features.volatility` 提供可在 `with_columns` 调用中计算波动率特征的 Polars 表达式。有两项细节决定列是否有意义，光看调用本身却不明显。
#
# **每个表达式有的接价格列，有的接收益列，必要时内部自行转换。** `realized_volatility` 与 `garch_forecast` 接收益；`ewma_volatility`、`volatility_of_volatility` 和 `volatility_percentile_rank` 接价格并在内部做差分。若将收益误传给接价格的函数，它也会输出一列，只是又对收益作变化率计算，得到一个本身会穿过零的序列的百分比变化。结果看似是波动率排名，实则含义已变。
#
# **参数有默认值，不能把默认值当成证券的拟合结果。** `garch_forecast` 的 $\omega$ 默认为一个固定小数，而 $\omega$ 的单位是收益率的平方。若直接用默认值，特征水平就由与该数据无关的数字设定。下文显式传入拟合值。

# %%
TRAIN_FRACTION = 0.7

split = int(len(returns) * TRAIN_FRACTION)
train_returns = returns.iloc[:split]
train_fit = arch_model(train_returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(
    disp="off"
)

filtered = garch11_conditional_volatility(
    returns.to_numpy(),
    mu=train_fit.params["mu"],
    omega=train_fit.params["omega"],
    alpha=train_fit.params["alpha[1]"],
    beta=train_fit.params["beta[1]"],
    backcast=float(np.mean(train_returns.to_numpy() ** 2)),
)

walk_forward = pd.Series(filtered, index=returns.index)
# 显示文字：使用 `{split:,}` 个交易日拟合，在全部 `{len(returns):,}` 个交易日上滤波
print(f"Fitted on {split:,} sessions, filtered across all {len(returns):,}")
# 显示文字：与全样本拟合结果在留出段的相关系数：`{np.corrcoef(walk_forward.iloc[split:], conditional.iloc[split:])[0, 1]:.4f}`
print(
    "Correlation with the whole-sample fit over the held-out block: "
    f"{np.corrcoef(walk_forward.iloc[split:], conditional.iloc[split:])[0, 1]:.4f}"
)

# %% [markdown]
# 留出段上两者非常接近，这支持采用滤波版。递推结果主要由读入的数据决定，相比之下参数细节影响小，重拟合的收益有限；滤波版却保证早期估计不会依赖尚未发生的收益。核对相关性成本很低，仅凭事后拟合却得不到这一时点保证。

# %%
EWMA_SPAN = 120
PERCENTILE_WINDOW = 60  # 计算待排名波动率的窗口交易日数
PERCENTILE_LOOKBACK = 252  # 计算排名的回看交易日数，使用表达式默认值

features = (
    etfs.filter(pl.col("symbol") == DEMONSTRATION_SYMBOL)
    .select(["timestamp", "close"])
    .with_columns(returns=pl.col("close").log().diff() * RETURN_SCALE)
    .drop_nulls()
    .with_columns(
        realized=realized_volatility("returns", period=ROLLING_WINDOW),
        ewma=ewma_volatility("close", span=EWMA_SPAN),
        garch=garch_forecast("returns", horizon=1, omega=omega, alpha=alpha, beta=beta),
        vol_of_vol=volatility_of_volatility("close", vol_period=ROLLING_WINDOW),
        percentile=volatility_percentile_rank(
            "close", period=PERCENTILE_WINDOW, lookback=PERCENTILE_LOOKBACK
        ),
    )
)
display(features.select(["timestamp", "realized", "garch", "vol_of_vol", "percentile"]).tail(5))

# %%
frame = features.to_pandas().set_index("timestamp")

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(
    frame.index,
    frame["garch"] * annualize,
    linewidth=0.6,
    color=COLORS["recede"],
    label="GARCH",
)
# 显示文字：已实现波动率，`{ROLLING_WINDOW}` 个交易日
ax.plot(
    frame.index,
    frame["realized"],
    linewidth=0.9,
    color=COLORS["blue"],
    label=f"Realized, {ROLLING_WINDOW} sessions",
)
# 显示文字：EWMA，跨度 `{EWMA_SPAN}`
ax.plot(
    frame.index,
    frame["ewma"] * annualize * RETURN_SCALE,
    linewidth=0.7,
    color=COLORS["amber"],
    label=f"EWMA, span {EWMA_SPAN}",
)
# 显示文字：年化百分比
ax.set_ylabel("Percent, annualized")
# 显示文字：同一目标的三种估计
ax.set_title("Three estimates of the same quantity")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(frame.index, frame["vol_of_vol"], linewidth=0.7, color=COLORS["copper"])
# 显示文字：比值
ax.set_ylabel("Ratio")
# 显示文字：波动率估计本身有多不稳定？
ax.set_title("How unstable the volatility estimate itself is")

ax = axes[2]
ax.fill_between(frame.index, 0, frame["percentile"], alpha=0.4, color=COLORS["blue"])
ax.set_ylim(0, 100)
ax.set_ylabel("Percentile")
ax.set_xlabel("Session")
# 显示文字：将 `{PERCENTILE_WINDOW}` 个交易日的波动率在 `{PERCENTILE_LOOKBACK}` 期窗口内排名
ax.set_title(f"{PERCENTILE_WINDOW}-session volatility ranked over {PERCENTILE_LOOKBACK}")

# 显示文字：一个目标、三种估计量，以及两种据此描述市场状态的指标
fig.suptitle("One quantity, three estimators, and two ways of conditioning on it")
# 显示文字：三幅图上下排列，共用时间轴。上图叠加了 GARCH、已实现波动率和指数加权波动率三条估计曲线。三者同步起落。GARCH 估计每日更新，曲线的锯齿最明显。已实现波动率在其计算窗口内得到平滑，指数加权波动率的曲线最平滑，从尖峰回落也最慢。中图显示波动率的波动率，尖峰频繁，其达到最高点的日期与上图不同。下图用填充图展示百分位排名。第一年因排名窗口尚未填满而留白，此后排名在 0 到 100 之间起伏，多次触及两端。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top overlays a GARCH, a realized and an "
    "exponentially weighted volatility estimate: all three rise and fall together, the "
    "GARCH one updates daily and is the most jagged, the realized one is smoothed over its "
    "own window, and the exponentially weighted one is the smoothest and comes down from a "
    "spike most slowly. The middle shows the volatility of volatility, which spikes often "
    "and reaches its highest points on dates the top panel does not. The bottom is a "
    "filled percentile rank, blank for the first year while its ranking window fills and "
    "then cycling between zero and one hundred, reaching both ends repeatedly.",
)

# %% [markdown]
# 上图有两点。三个估计量对哪些时期波动较大判断一致，区别在于多快认定高波动结束：GARCH 每个交易日更新，已实现波动率是固定窗口平均，长跨度指数加权则可花数月从高峰回落。哪一种合适，要看用它作的决策需多快反应。
#
# 作为特征，尤其值得看的是底图的百分位排名。其他序列以年化百分比计，在样本内可变动一个数量级，模型还得学何为「高」。排名有界，在 2012 年与 2020 年含义相同，可直接回答条件特征常问的问题：当前状态对这只资产来说是否异常？

# %% [markdown]
# <a id="across-the-panel"></a>
#
# ## 扩展到面板
#
# 一只证券只能给出一个持续性估计。在面板上逐个拟合得到分布，才能判断 SPY 的结果是股票收益的普遍性质，还是该证券特有。

# %%
panel_rows = []
for symbol in symbols:
    series = symbol_returns(symbol)
    if series is None:
        panel_rows.append({"symbol": symbol, "status": "too short"})
        continue
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always", DataScaleWarning)
        try:
            fit = arch_model(series, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(
                disp="off", show_warning=False
            )
        except (ValueError, np.linalg.LinAlgError) as failure:
            panel_rows.append({"symbol": symbol, "status": type(failure).__name__})
            continue
    panel_rows.append(
        {
            "symbol": symbol,
            "status": "fitted",
            "alpha": fit.params["alpha[1]"],
            "beta": fit.params["beta[1]"],
            "persistence": fit.params["alpha[1]"] + fit.params["beta[1]"],
            "rescaled": any(issubclass(entry.category, DataScaleWarning) for entry in raised),
        }
    )

panel = pd.DataFrame(panel_rows)
fitted_panel = panel[panel["status"] == "fitted"]

# 显示文字：已拟合证券数：共 `{len(panel)}` 只，其中 `{len(fitted_panel)}` 只完成
print(f"Symbols fitted: {len(fitted_panel)} of {len(panel)}")
# 显示文字：面板持续性：中位数 `{fitted_panel['persistence'].median():.4f}`，范围 `{fitted_panel['persistence'].min():.4f}` 至 `{fitted_panel['persistence'].max():.4f}`
print(
    "Persistence across the panel: "
    f"median {fitted_panel['persistence'].median():.4f}, "
    f"range {fitted_panel['persistence'].min():.4f} to {fitted_panel['persistence'].max():.4f}"
)
# 显示文字：持续性高于 0.99 的拟合数：`{(fitted_panel['persistence'] > 0.99).sum()}`
print(f"Fits above 0.99: {(fitted_panel['persistence'] > 0.99).sum()}")
# 显示文字：持续性达到或超过 1、方差没有长期均值的拟合数：`{(fitted_panel['persistence'] >= 1.0).sum()}`
print(
    f"Fits at or above 1, where the variance has no long-run average: {(fitted_panel['persistence'] >= 1.0).sum()}"
)
# 显示文字：`arch` 判定收益率数值尺度不佳的证券数：`{fitted_panel['rescaled'].sum()}`
print(f"Symbols whose returns `arch` considered badly scaled: {fitted_panel['rescaled'].sum()}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(fitted_panel["persistence"], bins=30, color=COLORS["blue"])
ax.axvline(1.0, color=COLORS["negative"], linestyle="--", linewidth=0.8)
# 显示文字：持续性等于 1 时，冲击永不衰减
ax.annotate(
    "One: a shock that never decays",
    xy=(1.0, 0.98),
    xycoords=("data", "axes fraction"),
    xytext=(-4, 0),
    textcoords="offset points",
    ha="right",
    va="top",
    fontsize=7,
    color=COLORS["negative"],
)
# 显示文字：持续性，即 alpha 加 beta
ax.set_xlabel("Persistence, alpha plus beta")
ax.set_ylabel("Symbols")
# 显示文字：波动率持续性集中于略低于一的窄区间，一个拟合恰好触及一
ax.set_title("Volatility persistence clusters just below one, and one fit reaches it")
# 显示文字：直方图展示面板中所有已拟合证券的持续性参数，在持续性等于 1 的位置画有一条虚线。大部分观测集中在略低于 1 的狭窄区间，向较小值延伸出一条短尾。上边界触及虚线的组内只有一只证券，没有观测值超过 1。
show_with_alt(
    fig,
    "A histogram of the persistence parameter across every fitted symbol in the panel, with "
    "a dashed line at one. The mass sits in a narrow band just below the line, with a short "
    "tail reaching down, a single symbol in the bin that touches the line, and nothing "
    "past it.",
)

# %% [markdown]
# 结果集中在略低于一处，这说明持续性通常不值得单独当作横截面特征。几乎所有证券都接近同一个数，这一列难以区分资产。随证券及时间真正变化的是条件波动率的*水平*，更应保留的是那一列。
#
# 面板中也有估计达到一，这个边界要单独理解，失效的范围比听起来小。给定初值，条件方差递推在任意持续性下都有定义，每个交易日都有一个数，任何有限的 $h$ 上，向前 $h$ 步的预测也为有限值。$\omega/(1-\alpha-\beta)$ 则是期限越来越长时这些预测趋向的极限，它只在持续性低于一时存在。恰好等于一时，期望方差预测不断增大，没有稳定点，因为每多前进一步就加上 $\omega$，而没有均值回归将它拉回。
#
# 因此边界拟合不会使条件波动率列或一步预测失效。失效的是对长期水平的所有论断，包括本篇报告的长期波动率和半衰期，以及那些期限长到主要依赖均值回归的预测。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 含义 | 何时满足历史时点要求 |
# |---|---|---|
# | 滤波条件波动率 | 用训练段估计的参数向前递推 | 仅在留出段 |
# | 标准化残差 | 当期收益除以该期估计的波动率 | 取决于作为分母的估计何时满足要求 |
# | 波动率百分位排名 | 当前估计在历史窗口中的位置 | 全程 |
# | 波动率的波动率 | 估计本身的波动程度 | 全程 |
# | 持续性 | 每只证券一个拟合参数，不是逐日列 | 拟合区间之后的时段 |
#
# 尤须阅读最右列，因为「符合时点」取决于某个值在时间轴上的位置。滤波序列只在其参数已于此前估出的时期具有保证，即训练划分之后；训练段内部的值也使用同一组参数，而这些参数部分由该段数据本身估出。前面绘制的标准化残差来自全样本拟合，只作诊断。面板中的持续性同样用了每只证券的全部历史，只能作描述。下方单元标出滤波序列真正有时点保证的部分。

# %%
held_out = np.zeros(len(returns), dtype=bool)
held_out[split:] = True
# 显示文字：满足时点要求的滤波交易日数：共 `{len(returns):,}` 个，其中 `{held_out.sum():,}` 个
print(f"Filtered sessions with the timing guarantee: {held_out.sum():,} of {len(returns):,}")
# 显示文字：该部分条件波动率：平均每交易日 `{walk_forward[held_out].mean():.4f}`%
print(f"Their conditional volatility: mean {walk_forward[held_out].mean():.4f} percent per session")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **波动率是收益序列中相对可预测的部分。** GARCH 是将这一性质转化为每交易日一个数的标准方法；上篇则已看到，均值很难预测。
# 2. **两个权重决定模型的记忆。** 一个控制最新变动如何改变估计，另一个控制旧估计保留多少。其和决定冲击衰减速度，在几乎所有流动性充足的资产上都略低于一。
# 3. **检查标准化残差时，可能同时得到两个不同结论。** 聚集消失，说明方差模型有效；尾部仍过厚，说明新息分布需要另行调整。
# 4. **风险指标包含可核验的频率承诺。** 每个交易日应用 VaR 规则，统计实际超限频率即可检验。在厚尾数据上套用正态假设会低估尾部损失风险。
# 5. **先在训练段估计，再向前滤波生成特征。** 这样留出期的任何估计都不依赖将来的收益，在本数据上它与样本内版本本来也很接近。
#
# **已知限制。** 这里全部拟合均假设新息服从正态分布，残差诊断不支持此假设。改成 Student-t 尤其会改变 VaR 数值，其他结果影响较小。超限次数使用的是全样本拟合的样本内结果。面板各证券重叠，持续性分布并非一百次独立观测。本篇也没有超出一步期的预测；到更长期限，方差向长期水平的均值回归将逐渐占主导。
#
# **上一篇**：`07_arima_features` 对收益均值建模。
# **下一步**：`09_har_rough_volatility` 介绍能表达更长记忆的波动率模型，超越
# 单一衰减率的表示能力。
