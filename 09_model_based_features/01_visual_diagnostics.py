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
# <a id="visual-diagnostics-and-stationarity-testing"></a>
#
# # 可视化诊断与平稳性检验
#
# **第 9 章｜第 9.1 节**
#
# **Docker 镜像**：`ml4t`
#
# 建模之前，先弄清序列的特性。本笔记本用几类诊断辨认价格序列的时间特征：先观察图形，检验统计性质是否稳定，衡量今天的数据能在多大程度上预测明天，再将这些检验沿时间滚动重算，得到可随样本更新的特征。
#
# **学习目标**
#
# - 阅读价格序列的四联诊断图，判断各幅图是否支持存在趋势、波动聚集或比正态分布更厚的尾部。
# - 将两种原假设方向相反的检验结合起来判断序列是否可直接建模。
# - 衡量序列的过去能否预测它的未来，以及历史*平方值*能否预测未来变动的幅度。
# - 在移动窗口上重算检验，将「这个序列表现是否稳定」变成一列随时间变化的数据。
#
# **对应书中内容**
#
# 第 9 章第 9.1 节（诊断与平稳性特征）。
#
# **先修知识**
#
# 无。本篇是第 9 章的起点。后续根据这些诊断选择的变换见 `02_structural_breaks` 与 `03_fractional_differencing`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 可视化诊断与平稳性检验的操作流程。
"""Visual Diagnostics and Stationarity Testing - the diagnostic workflow."""

import warnings
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.evaluation.distribution import analyze_distribution
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from ml4t.diagnostic.evaluation.volatility import arch_lm_test
from ml4t.diagnostic.logging import LogLevel, configure_logging
from scipy.stats import norm, probplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from data import load_etfs, load_macro
from utils.style import COLORS, FIGSIZE, show_with_alt

# KPSS 的 p 值通过查已发表的表格得到，统计量超出表格两端时，每次调用都会发出这项警告。返回的 p 值已体现边界截断，后面也会讲解，因此仅按名称屏蔽这一条警告。
warnings.filterwarnings(
    "ignore",
    message="The test statistic is outside of the range of p-values",
    category=InterpolationWarning,
)
# 导入 ml4t.diagnostic 会安装 INFO 日志处理器，这里只保留结果输出。
configure_logging(LogLevel.WARNING)

# %% tags=["parameters"]
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"
ROLLING_WINDOW = 252
ROLLING_STEP = 5

# %% [markdown]
# <a id="the-two-series-and-why-these-two"></a>
#
# ## 两条序列，以及为何选它们
#
# 为观察诊断能否区分，选一条有趋势的序列，再选一条没有趋势的序列。跟踪标普 500 指数的 ETF——SPY——属于前者。它的价格在二十多年里整体上涨，某年的平均价格几乎不能说明次年均价。芝加哥期权交易所的波动率指数 VIX 属于后者。它衡量期权市场对短期波动率的预期，危机时急升，事后又回到十几点的区间，因此其长期平均水平对模型有参考意义。
#
# `START_DATE` 与 `END_DATE` 限定本篇各项检验可读取的交易时段。ETF 面板中 SPY 的历史始于 2006 年，因此设定的起始日期实际上只限制 VIX，两者在不同样本上检验。下表分别给出各自的跨度，每项检验也附上实际使用的观测数。

# %%
etfs = load_etfs(symbols=["SPY"])
spy = etfs.select(["timestamp", "close"]).rename({"close": "value"}).sort("timestamp")

macro = load_macro()
vix = (
    macro.select(["timestamp", "vixcls"]).drop_nulls().rename({"vixcls": "value"}).sort("timestamp")
)

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")
spy = spy.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))
vix = vix.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))

spy = spy.with_columns(returns=pl.col("value").pct_change() * 100).drop_nulls()

spy_pd = spy.to_pandas().set_index("timestamp")
vix_pd = vix.to_pandas().set_index("timestamp")
returns = spy_pd["returns"]

# %%
coverage = pd.DataFrame(
    [
        {
            "series": name,
            "unit": unit,
            "observations": len(series),
            "first session": series.index.min().date(),
            "last session": series.index.max().date(),
        }
        for name, unit, series in [
            ("SPY close", "US dollars", spy_pd["value"]),
            ("SPY daily return", "percent", returns),
            ("VIX level", "annualized percent", vix_pd["value"]),
        ]
    ]
)
display(coverage)

# %% [markdown]
# <a id="four-panels-before-any-test"></a>
#
# ## 正式检验之前，先看四幅图
#
# 以下每项正式检验都在回答这四幅图提出的问题。价格图显示水平是否游走，收益图显示大幅波动是独立出现还是成簇到来，VIX 图展示重复回到相近水平的序列，直方图则将收益分布与相同均值及标准差的正态钟形曲线比较。

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])

ax = axes[0, 0]
ax.plot(spy_pd.index, spy_pd["value"].values, linewidth=0.8)
# 显示文字：SPY 收盘价
ax.set_title("SPY close")
# 显示文字：美元
ax.set_ylabel("US dollars")

ax = axes[0, 1]
ax.plot(returns.index, returns.values, linewidth=0.5, alpha=0.8)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：SPY 日收益率
ax.set_title("SPY daily return")
ax.set_ylabel("Percent")

ax = axes[1, 0]
ax.plot(vix_pd.index, vix_pd["value"].values, linewidth=0.8, color=COLORS["amber"])
# 显示文字：VIX 水平
ax.set_title("VIX level")
# 显示文字：年化百分比
ax.set_ylabel("Annualized percent")

ax = axes[1, 1]
ax.hist(returns.values, bins=100, density=True, alpha=0.7, edgecolor="white")
grid = np.linspace(returns.min(), returns.max(), 200)
# 显示文字：拟合的正态分布
ax.plot(
    grid,
    norm.pdf(grid, returns.mean(), returns.std()),
    color=COLORS["copper"],
    linewidth=2,
    label="Fitted normal",
)
# 显示文字：日收益率分布
ax.set_title("Daily return distribution")
ax.set_xlabel("Percent")
# 显示文字：密度
ax.set_ylabel("Density")
ax.legend(fontsize=7)

# 显示文字：价格水平游走，收益波动聚集，尾部厚于正态分布
fig.suptitle("Prices wander, returns cluster, and the tails are too heavy for a normal")
# 显示文字：四幅图。左上：SPY 收盘价总体上行，其间经历深度回撤。右上：日收益率围绕零上下波动，可见成簇的大幅变动。左下：VIX 急升后回落至十几点。右下：日收益直方图较拟合的正态曲线峰更尖、尾更厚。
show_with_alt(
    fig,
    "Four panels. Top left: the SPY closing price drifts upward with deep drawdowns. "
    "Top right: daily returns oscillate around zero with visible bursts of large moves. "
    "Bottom left: the VIX spikes and returns to the teens. Bottom right: a histogram of "
    "daily returns is more peaked than the fitted normal curve and has heavier tails.",
)

# %% [markdown]
# <a id="stationarity-two-tests-opposite-nulls"></a>
#
# ## 平稳性：两个检验，原假设相反
#
# **平稳**指统计性质不随样本所处位置而变，即前后半段具有相同的均值、方差与自相关结构。只有这种稳定性成立，一个时期拟合出的模型才可能沿用到另一个时期，因此首先要检验它。
#
# 对价格序列，尤其要排查**单位根**：今天的数值等于昨天的数值再加上不会衰减的冲击，水平没有长期均值可回归，历次冲击不断累积。随机游走便是典型例子。
#
# 每种检验只能给出反对其原假设的证据。将两个原假设不同的检验放在一起，能从两个方向判断：
#
# | 检验 | 原假设 | 拒绝原假设意味着什么 |
# |:--|:--|:--|
# | 增广 Dickey-Fuller（ADF） | 序列有单位根 | 不存在单位根 |
# | Kwiatkowski-Phillips-Schmidt-Shin（KPSS） | 序列围绕常数水平平稳 | 水平并非常数 |
#
# 综合解读，可以区分单项检验无法判明的情形：
#
# | ADF | KPSS | 解读 |
# |:--|:--|:--|
# | 拒绝 | 未拒绝 | 两项一致，支持平稳 |
# | 未拒绝 | 拒绝 | 两项一致，支持单位根 |
# | 拒绝 | 拒绝 | 结果矛盾，先诊断再变换 |
# | 未拒绝 | 未拒绝 | 样本不足以作出判断 |
#
# 两项检验都采用常用的百分之五显著性水平。
#
# 第三行需要格外小心。这里都仅含常数项，没有趋势项，同时拒绝并不单独证明存在趋势，只说明两项检验指向相反。可能原因有三种。序列可能围绕确定性趋势平稳，而两个设定均漏掉该项，可分别加入趋势项再检验。也可能存在改变水平、却不带来趋势的结构突变，可用 `02_structural_breaks` 定位。还可能是样本使两项检验的真实拒绝概率都偏离名义水平，例如序列高度持久却没有单位根。先区分原因，再决定如何变换。


# %%
def run_stationarity_tests(series: pd.Series, name: str) -> dict:
    # 中文说明
    # 对一条序列运行 ADF 与 KPSS，并合成为一个联合判断。
    """Run ADF and KPSS on one series and combine them into a single reading."""
    series = series.dropna()

    adf_stat, adf_pval, _lags, nobs, _crit, _icbest = adfuller(series, autolag="AIC")
    kpss_stat, kpss_pval, _kpss_lags, _kpss_crit = kpss(series, regression="c", nlags="auto")

    adf_rejects = adf_pval < 0.05
    kpss_rejects = kpss_pval < 0.05
    if adf_rejects and not kpss_rejects:
        reading = "stationary (both agree)"
    elif not adf_rejects and kpss_rejects:
        reading = "unit root (both agree)"
    elif adf_rejects and kpss_rejects:
        reading = "the two tests disagree"
    else:
        reading = "sample does not settle it"

    return {
        "series": name,
        "nobs": nobs,
        "adf_stat": round(adf_stat, 4),
        "adf_pval": round(adf_pval, 4),
        "kpss_stat": round(kpss_stat, 4),
        "kpss_pval": round(kpss_pval, 4),
        "reading": reading,
    }


stationarity = pd.DataFrame(
    [
        run_stationarity_tests(spy_pd["value"], "SPY close"),
        run_stationarity_tests(returns, "SPY daily return"),
        run_stationarity_tests(vix_pd["value"], "VIX level"),
    ]
)
display(stationarity)

# %% [markdown]
# 表中有两个现象反映的是检验方法本身，并非这些序列的特性。每次解读都应记住。
#
# KPSS 的 p 值是在已发表的表格上插值得到，表格范围从百分之一到百分之十。超出任一端只会返回边界值。恰好为百分之一应读作「至多百分之一」，恰好为百分之十则是「至少百分之十」。两者都不能衡量统计量超出边界多远。
#
# `nobs` 并非原序列长度。ADF 将差分序列对其过去各期做回归，由 `autolag="AIC"` 决定滞后阶数。每增加一阶都会损失一个观测，显示的是回归最终可用的数量。

# %% [markdown]
# <a id="the-same-decision-from-the-library"></a>
#
# ### 用现成的库得出同类判断
#
# 值得先手动做一遍。上面的决策矩阵概括了如何解读两种检验，查表可以看出每种检验能排除什么。往后，`analyze_stationarity` 一次调用便能完成同类工作。它另外加入 Phillips-Perron 检验，与 ADF 同以单位根为原假设，但用不同方法修正残差自相关与异方差。最后返回综合标签与一致程度评分。

# %%
consensus_rows = []
for name, series in [
    ("SPY close", spy_pd["value"]),
    ("SPY daily return", returns),
    ("VIX level", vix_pd["value"]),
]:
    result = analyze_stationarity(series.dropna().to_numpy())
    consensus_rows.append(
        {
            "series": name,
            "tests run": result.n_tests_run,
            "consensus": result.consensus,
            "agreement": round(result.agreement_score, 2),
        }
    )

display(pd.DataFrame(consensus_rows))

# %% [markdown]
# 综合标签按票数决定。三项一致为 `strong_`，三项中两项一致为 `likely_`，票数均分为 `inconclusive`。一致程度是投多数一方的检验所占比例。因此三项一致时为一，有一项异议时为三分之二；三票中的多数至少两票，所以不可能低于三分之二。
#
# 两张表对某个序列的判断不同时，差别在于对相同检验结果的归票方式。联合矩阵保留分歧，交回给读者进一步诊断；综合标签没有这种分支，直接报告多数意见。后者较方便，信息却较少，应用时应结合上面 `stationarity` 表中各项统计量阅读。

# %% [markdown]
# <a id="autocorrelation-what-the-past-says-about-the-future"></a>
#
# ## 自相关：过去能告诉我们多少关于未来的信息？
#
# 滞后 $k$ 的**自相关函数**（ACF）是序列与其向后移动 $k$ 期之后的相关系数，回答「知道 $k$ 天前的值，能将今天取值的不确定范围缩小多少？」**偏自相关函数**（PACF）进一步控制中间各阶滞后，以区分与第 $k$ 阶的直接关联和通过第 $1$ 到第 $k-1$ 阶间接传递的关联。
#
# 合看这两幅**相关图**时，主要辨认三类形状：
#
# - 自相关缓慢衰减、很多阶都为正，提示序列水平游走，即 ADF 要查找的单位根现象。
# - PACF 在第 $p$ 阶后突然降至零，提示 $p$ 阶自回归过程，即当前值依赖最近 $p$ 个历史值。
# - ACF 在第 $q$ 阶后突然降至零，提示 $q$ 阶移动平均过程，即当前值依赖最近 $q$ 次冲击。
#
# 图上的阴影带表示在百分之五显著性水平下，相关系数与零无法区分的范围。落在其中的柱没有提供存在依赖的证据。


# %%
def plot_correlogram(series: pd.Series, claim: str, lags: int = 40):
    # 中文说明
    # 绘制四联图：时间序列及其滚动均值、Q-Q 图、ACF、PACF。
    """Draw the four-panel correlogram: series with rolling mean, Q-Q, ACF, PACF."""
    series = series.dropna()
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])

    ax = axes[0, 0]
    # 显示文字：每日
    ax.plot(series.index, series.values, linewidth=0.5, alpha=0.45, label="Daily")
    # 显示文字：21 个交易日均值
    ax.plot(
        series.index,
        series.rolling(21).mean().values,
        linewidth=1.5,
        color=COLORS["copper"],
        label="21-session mean",
    )
    # 显示文字：时间序列与滚动均值
    ax.set_title("Series and its rolling mean")
    ax.set_ylabel("Percent")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    probplot(series, dist="norm", plot=ax)
    ax.get_lines()[0].set(color=COLORS["blue"], markerfacecolor=COLORS["blue"], markersize=3)
    ax.get_lines()[1].set_color(COLORS["negative"])
    # 显示文字：与正态分布比较分位数
    ax.set_title("Quantiles against a normal")
    # 显示文字：正态分位数
    ax.set_xlabel("Normal quantile")
    # 显示文字：样本分位数（百分比）
    ax.set_ylabel("Sample quantile (percent)")

    plot_acf(series, lags=lags, zero=False, ax=axes[1, 0])
    axes[1, 0].set_title("ACF")

    plot_pacf(series, lags=lags, zero=False, ax=axes[1, 1], method="ywm")
    axes[1, 1].set_title("PACF")

    # 两幅图回答同一个问题，需要对照阅读，因此采用相同的纵轴范围。该范围由两图所绘相关系数的最大绝对值确定。
    largest = max(
        np.abs(acf(series, nlags=lags)[1:]).max(),
        np.abs(pacf(series, nlags=lags, method="ywm")[1:]).max(),
    )
    for ax in axes[1]:
        ax.set_ylim(-1.4 * largest, 1.4 * largest)
        # 显示文字：滞后阶数（交易日）
        ax.set_xlabel("Lag (sessions)")
        # 显示文字：相关系数
        ax.set_ylabel("Correlation")

    fig.suptitle(claim)
    return fig


fig = plot_correlogram(returns, "Small autocorrelations, heavy tails: daily equity returns")
# 显示文字：SPY 日收益率四联图。左上：日序列及始终接近零的 21 个交易日滚动均值。右上：与正态分布比较的分位数图，两端偏离参考线。下方：ACF 与 PACF 各阶均接近零，只有少数柱略微超出置信带。
show_with_alt(
    fig,
    "Four panels for SPY daily returns. Upper left: the daily series with a 21-session "
    "rolling mean that stays close to zero. Upper right: a quantile-quantile plot against "
    "the normal that bends away from the reference line at both ends. Lower left and "
    "right: the ACF and PACF, whose bars sit near zero at every lag with a handful "
    "reaching just past the confidence band.",
)

# %% [markdown]
# 滚动均值图显示，收益水平全程靠近零，没有游走，符合平稳序列的表现。分位数图两端均偏离参考线，说明涨跌两端最大的实际变动，远超相同标准差的正态分布所预期的幅度。各阶 ACF 与 PACF 柱都靠近零，单一滞后对下一期收益的提示不大。这些小相关系数合起来是否显著不同于零，则由下面的 Ljung-Box 检验判断。

# %% [markdown]
# <a id="order-suggestion-from-the-library"></a>
#
# ### 由库建议模型阶数
#
# `analyze_autocorrelation` 读取同样的 ACF 和 PACF 形状，据此提出 ARIMA 的起始阶数，`07_arima_features` 将从这一设定开始拟合。

# %%
acf_result = analyze_autocorrelation(returns.dropna().to_numpy())
# 显示文字：建议的 ARIMA 阶数 (p, d, q)：`{acf_result.suggested_arima_order}`
print(f"Suggested ARIMA order (p, d, q): {acf_result.suggested_arima_order}")

# %% [markdown]
# <a id="ljung-box-are-the-autocorrelations-jointly-zero"></a>
#
# ## Ljung-Box：各阶自相关是否联合为零？
#
# 把每根 ACF 柱与置信带逐一对照，相当于每次只检验一阶。当检查四十阶时，有些会纯属偶然地越过界线。**Ljung-Box** 检验将最前面 $m$ 阶自相关汇入一个统计量进行联合检验，可以回答相关图引出的问题，而不必分别看四十次。
#
# 选择四个日频策略常关心的期限，分别约对应一周、两周、一个月和两个月的交易日。
#
# 然后对**平方**收益率重复检验。平方去掉正负号、保留幅度，因此平方收益率的自相关意味着大幅波动之后容易再有大幅波动，不论涨跌。这就是波动聚集，也是 `08_garch_volatility` 中 GARCH 模型要描述的现象。

# %%
LJUNG_BOX_LAGS = [5, 10, 20, 40]

lb_returns = acorr_ljungbox(returns, lags=LJUNG_BOX_LAGS, return_df=True)
# 显示文字：收益率：
# 显示文字：检测到自相关
# 显示文字：未检测到自相关
print(
    "Returns:",
    "autocorrelation detected"
    if (lb_returns["lb_pvalue"] < 0.05).any()
    else "no autocorrelation detected",
)
display(lb_returns)

lb_squared = acorr_ljungbox(returns**2, lags=LJUNG_BOX_LAGS, return_df=True)
# 显示文字：平方收益率：
print(
    "Squared returns:",
    "autocorrelation detected"
    if (lb_squared["lb_pvalue"] < 0.05).any()
    else "no autocorrelation detected",
)
display(lb_squared)

# %% [markdown]
# 应区分两种结果。原始收益率的检验拒绝原假设，说明下一期走势与近期变动并非完全独立，却不能说明这种关联有多大；在如此长的样本里，极小的自相关也足以触发拒绝。平方收益率的检验拒绝，则说明下一期波动的*幅度*可由近期幅度预测，这种依赖才是波动率模型要解释的。

# %% [markdown]
# <a id="turning-the-tests-into-features"></a>
#
# ## 将检验结果转化为特征
#
# 平稳性并非序列固定不变的属性。若把一次全样本检验当作定论，就会丢失平稳性随时间变化的信息。在向前滚动的窗口上重复运行这两项检验，每项检验都能生成一列特征。一个序列连续多年通过平稳性检验，随后却不再通过，这正是模型需要捕捉的变化。同样的方法还能在价差停止均值回归之前，检测到协整关系正在减弱。
#
# `ROLLING_WINDOW` 决定每次检验使用多少个交易日的数据。设为 252 时，窗口约为一个交易年，既足以让两项检验具有检验功效，又能让持续几个季度的市场状态显现出来，避免其被平均掉。`ROLLING_STEP` 决定重算检验的频率。设为 5 个交易日，即每个交易周重算一次，与每周再平衡模型更新该特征的频率一致。
#
# 每个窗口都截至特征记录日期的前一个交易日。因此，标记在某一日期的值，用截至前一交易日收盘时已知的数据即可算出，可作为当日特征使用，没有前视偏差。临界值直接取自各项检验的输出，因为两项检验的临界值都取决于样本量，ADF 的临界值还取决于 `autolag` 选定的滞后阶数。

# %%
rolling_rows = []
skipped = 0

for end in range(ROLLING_WINDOW, len(returns), ROLLING_STEP):
    window = returns.iloc[end - ROLLING_WINDOW : end]
    try:
        adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(window, autolag="AIC")
        kpss_stat, kpss_pval, _, kpss_crit = kpss(window, regression="c", nlags="auto")
    except ValueError:
        skipped += 1
        continue
    rolling_rows.append(
        {
            "timestamp": returns.index[end],
            "adf_statistic": adf_stat,
            "adf_pvalue": adf_pval,
            "adf_critical_5pct": adf_crit["5%"],
            "kpss_statistic": kpss_stat,
            "kpss_pvalue": kpss_pval,
            "kpss_critical_5pct": kpss_crit["5%"],
            "stationarity_regime": int(adf_pval < 0.05 and kpss_pval >= 0.05),
        }
    )

rolling_df = pd.DataFrame(rolling_rows).set_index("timestamp")
# 显示文字：已计算的窗口数：`{len(rolling_df)}`；检验拒绝处理的窗口数：`{skipped}`
print(f"Windows computed: {len(rolling_df)}; windows a test refused: {skipped}")

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

for ax, column, critical, color, title in [
    (
        axes[0],
        "adf_statistic",
        "adf_critical_5pct",
        COLORS["blue"],
        "ADF statistic, below the critical value means no unit root",
    ),
    (
        axes[1],
        "kpss_statistic",
        "kpss_critical_5pct",
        COLORS["amber"],
        "KPSS statistic, above the critical value means the level moves",
    ),
]:
    ax.plot(rolling_df.index, rolling_df[column], linewidth=0.8, color=color)
    ax.plot(
        rolling_df.index,
        rolling_df[critical],
        color=COLORS["negative"],
        linestyle="--",
        linewidth=0.8,
    )
    # 临界值直接标在线上，因为对此处图形而言，无论把图例放在哪个角落都会遮住数据。
    # 显示文字：百分之五显著性水平的临界值
    ax.annotate(
        "Five percent critical value",
        xy=(0.005, rolling_df[critical].median()),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        fontsize=7,
        color=COLORS["negative"],
    )
    ax.set_title(title)
    ax.set_ylabel("Statistic")

ax = axes[2]
ax.fill_between(
    rolling_df.index, 0, rolling_df["stationarity_regime"], alpha=0.5, color=COLORS["positive"]
)
# 显示文字：两项检验一致支持序列平稳的窗口
ax.set_title("Windows where both tests agree the series is stationary")
ax.set_ylabel("Agree")
ax.set_yticks([0, 1])
# 显示文字：窗口结束日
ax.set_xlabel("Window end")

# 显示文字：平稳性是 `{ROLLING_WINDOW}` 个交易日窗口的属性
fig.suptitle(f"Stationarity is a property of the {ROLLING_WINDOW}-session window")
# 显示文字：样本期内上下叠放三幅图，每 `{ROLLING_STEP}` 个交易日一个点。上图将滚动 ADF 统计量与百分之五临界值对照，样本大部分时间明显低于临界值。中图中的滚动 KPSS 统计量有时超过其百分之五临界值。下图用填充色标出两项检验一致支持收益率平稳的窗口，留白表示两者未达成一致。
show_with_alt(
    fig,
    f"Three stacked panels over the sample, one point per {ROLLING_STEP} sessions. Top: "
    "the rolling ADF statistic against its five percent critical value, staying well "
    "below it for most of the sample. Middle: the rolling KPSS statistic against its "
    "five percent critical value, crossing above it in places. Bottom: a filled band "
    "marking the windows in which both tests agree the returns are stationary, with gaps "
    "where they disagree.",
)

# %% [markdown]
# <a id="distribution-what-shape-are-the-returns"></a>
#
# ## 分布：收益率是什么形状？
#
# 平稳性与自相关描述序列怎样随时间变化。单个时点上分布的形状是另一个问题，会影响其他判断，例如风险指标要探到多深的尾部、方向性押注是否对称，以及假定误差服从正态分布会不会低估极端变动。
#
# `analyze_distribution` 报告前四阶矩，并提供把偏度与峰度结合起来检验正态性的 **Jarque-Bera** 检验。留意口径：**超额峰度**是相对正态分布衡量的。正态分布的超额峰度为零，正值表示在相同标准差下，尾部出现的概率较高。

# %%
dist_result = analyze_distribution(returns.dropna().to_numpy())
moments = dist_result.moments_result
# 显示文字：日均收益率（百分比）：`{moments.mean:.4f}`
print(f"Mean daily return (percent):     {moments.mean:.4f}")
# 显示文字：标准差（百分比）：`{moments.std:.4f}`
print(f"Standard deviation (percent):    {moments.std:.4f}")
print(f"Skewness:                        {moments.skewness:.4f}")
# 显示文字：超额峰度（正态分布为 0）：`{moments.excess_kurtosis:.4f}`
print(f"Excess kurtosis (normal is 0):   {moments.excess_kurtosis:.4f}")
# 显示文字：Jarque-Bera 检验 p 值：`{dist_result.jarque_bera_result.p_value:.6f}`
print(f"Jarque-Bera p-value:             {dist_result.jarque_bera_result.p_value:.6f}")
# 显示文字：与正态分布相符：`{dist_result.is_normal}`
print(f"Consistent with a normal:        {dist_result.is_normal}")

# %% [markdown]
# 超额峰度远大于零，解释了假定误差正态的模型为何会低估大幅变动的频率，也说明不宜直接读正态分位数计算风险价值。建模波动率后，这一现象也未完全消失：`08_garch_volatility` 用正态新息拟合 GARCH，再把标准化残差与正态分布作图比较，两尾依然过厚。对剩余厚尾可考虑 Student-t 等尾部更重的新息分布。

# %% [markdown]
# <a id="arch-effects-the-formal-test"></a>
#
# ## ARCH 效应的正式检验
#
# 平方收益率的 Ljung-Box 结果提示了波动聚集。ARCH-LM 将同一问题写成回归：将平方收益率对其自身滞后回归，联合检验这些滞后是否有解释力。原假设是没有。拒绝意味着下一期收益的条件方差与近期平方收益有关。GARCH 等**条件异方差**模型就建立在这一性质上，而恒定方差模型无法描述它。

# %%
arch_result = arch_lm_test(returns.dropna().to_numpy())
# 显示文字：ARCH-LM 统计量：`{arch_result.test_statistic:.4f}`
print(f"ARCH-LM statistic:  {arch_result.test_statistic:.4f}")
print(f"P-value:            {arch_result.p_value:.6f}")
# 显示文字：ARCH 效应：`{arch_result.has_arch_effects}`
print(f"ARCH effects:       {arch_result.has_arch_effects}")

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 计算依据 | 重算频率 |
# |---|---|---|
# | `adf_statistic` | 回看窗口的 ADF 检验 | 每 `ROLLING_STEP` 个交易日 |
# | `adf_pvalue` | 回看窗口的 ADF 检验 | 每 `ROLLING_STEP` 个交易日 |
# | `kpss_statistic` | 回看窗口的 KPSS 检验 | 每 `ROLLING_STEP` 个交易日 |
# | `kpss_pvalue` | 回看窗口的 KPSS 检验 | 每 `ROLLING_STEP` 个交易日 |
# | `stationarity_regime` | 两种检验的联合判断 | 每 `ROLLING_STEP` 个交易日 |
#
# 各特征保存在 `rolling_df`，标记时间为窗口结束后的下一个交易日。因此模型在该日读取的内容都已在此前可知。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先看图，再检验。** 一个单元便能生成四联图，提出后续正式检验要回答的问题。
# 2. **两种检验，原假设相反。** 单用 ADF 或 KPSS，都无法完全区分「平稳」与「样本无法决定」。配合使用可以分开四种情形，`analyze_stationarity` 则再加入一项检验提供综合判断。
# 3. **差分是常见修正，也有代价。** 价格不平稳而收益率平稳，但一阶差分会将水平信息完全丢弃。`03_fractional_differencing` 尝试在满足平稳性的前提下尽可能保留这部分信息。
# 4. **也要检验平方值。** 平方收益率的自相关使波动率成为收益序列中最容易预测的部分，`08_garch_volatility` 就对此建模。
# 5. **滚动重算的诊断量就是特征。** 同样两种检验，全样本上各只回答一次，滚动计算则能产生随序列变化而变的列，前提是每个窗口标记在当时确实可算出结果的日期。
#
# **已知限制。** 两种检验都假设窗口内仅有一种生成过程。如果中途发生突变，可能只看到检验拒绝原假设，却不知突变在哪里，`02_structural_breaks` 可用于定位。滚动窗口彼此重叠，因此以上各列的相邻数值高度相关，其变化不能当作多次独立抽样的证据。窗口长度还涉及检验功效与响应速度的取舍：短窗口能更早发现变化，但当序列确实不再平稳时，拒绝的频率也可能较低。
#
# **下一步**：用 `02_structural_breaks` 定位结构突变，并用
# `03_fractional_differencing` 在保留水平信息的同时实现平稳化。
