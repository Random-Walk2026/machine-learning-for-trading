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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="how-much-do-you-actually-know-from-a-sharpe-ratio"></a>
#
# # 从一个夏普比率究竟能知道多少？
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 夏普比率是用样本算出的估计值。和其他估计值一样，它会围绕所估计的真值形成一个分布。这个分布比许多人预想的宽得多。一年日度数据算出的年化夏普比率，其标准误约为一。因此，夏普比率明显为正的策略与毫无优势的策略，可能给出十分相似的样本证据。
#
# 本笔记本介绍如何衡量单一策略的夏普比率有多少说服力：真实夏普比率超过基准的概率有多大？需要多长的历史记录，这一概率才令人信服？当收益呈偏态、厚尾或存在序列依赖时，答案如何变化？真实收益往往同时具备这三种性质。
#
# 这里研究的是预先选定的单个策略。如果公布的是搜索众多候选策略后得到的最高夏普比率，还需要另一种校正。这个更难的问题留给 `12_dsr_validation`。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 为夏普比率构造置信区间，结合区间解读点估计。
# - 根据样本自身的偏度和峰度，计算策略的真实夏普比率超过阈值的概率，无须假定收益服从正态分布。
# - 计算需要多少个观测值才能将目标夏普比率与零区分开，并据此判断是否值得启动实验。
# - 在收益存在序列依赖时将夏普比率年化，并判断样本长度符合实际情况时，这种校正有多可靠。
# - 解释为什么从大量候选策略中挑出的高夏普比率，即使单策略统计量看上去令人信服，也不足以作为证据。
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
#
# 第 16 章第 16.7 节（策略层面的过拟合控制）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 熟悉日收益序列、年化夏普比率，并对抽样分布有基本认识。
#
# <a id="the-vocabulary-defined-once"></a>
#
# ## 术语对照
#
# | | |
# |---|---|
# | **PSR**，概率夏普比率 | 给定样本长度和分布形状，策略的真实夏普比率超过指定基准的概率 |
# | **MinTRL**，最短业绩记录长度 | 要让观察到的夏普比率通过显著性门槛，至少需要多少个观测值 |
# | **统计功效规划** | 在收集数据*之前*，计算如果目标夏普比率确实存在，要以指定概率检出它需要多少个观测值 |
# | **DSR**，折减夏普比率 | 对从多个候选中挑选最大值这一行为做校正后的 PSR。`12_dsr_validation` |
# | **Lo 年化法** | 在收益存在序列依赖时，将夏普比率从一种频率换算为另一种频率，调整通常采用的频率比平方根缩放法 |
#
# <a id="references"></a>
#
# ## 参考文献
#
# - López de Prado 等（2025），《如何使用夏普比率》（“How to Use the Sharpe Ratio”），ADIA Lab。
# - Bailey 与 López de Prado（2014），《折减夏普比率》（“The Deflated Sharpe Ratio”）。
# - Lo（2002），《夏普比率的统计性质》（“The Statistics of Sharpe Ratios”）。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 固定策略的夏普比率推断与业绩记录长度规划。
"""Fixed-strategy Sharpe inference and track-record planning."""

# 可视化
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from ml4t.diagnostic.evaluation.stats import (
    compute_min_trl,
)
from ml4t.diagnostic.evaluation.stats import (
    deflated_sharpe_ratio as lib_dsr,
)
from scipy.stats import norm

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
N_SIMULATIONS = 1000
SAMPLE_START = "2020"
SAMPLE_END = "2023"
DEMO_TRUE_SR = 0.5
DEMO_SAMPLE_DAYS = 252
DEMO_ANNUAL_VOL = 0.15
SEARCH_STRATEGIES = 30
SEARCH_REAL = 5
SEARCH_DAYS = 504
SEARCH_TRUE_SR = 0.8
SEED = 42

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# **蒙特卡洛抽样次数。** 决定抽样分布演示要生成多少条模拟业绩记录。增加抽样次数能让直方图更平滑，估计方法本身不变。
#
# **样本窗口。** 决定所有真实数据案例使用哪几年的 SPY 历史数据。这个长度符合现实中的评估周期；不过正如下文所示，人们习惯用这些数据计算的一些统计量，其实需要长得多的记录。
#
# **示例策略。** 指定真实年化夏普比率、样本长度和年化波动率。只有前两项影响结果。波动率在夏普比率的分子与分母中抵消，设置它只是为了让模拟收益处在读者熟悉的量级。
#
# **搜索实验。** 指定测试多少个策略、其中多少个真正有效、每条业绩记录有多长，以及有效策略的真实夏普比率。这些设置决定了直接解读胜出策略的统计量会造成多大的偏差，这正是第 6 节要研究的问题。

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)
spy = load_etfs(symbols=["SPY"]).to_pandas()
spy = spy.set_index("timestamp").sort_index()
spy_returns = spy["close"].pct_change().dropna()
spy_sample = spy_returns.loc[SAMPLE_START:SAMPLE_END]
# 显示文字：已载入 SPY 历史数据：`{spy_returns.index[0]:%Y-%m-%d}` 至 `{spy_returns.index[-1]:%Y-%m-%d}`
print(f"SPY history loaded: {spy_returns.index[0]:%Y-%m-%d} to {spy_returns.index[-1]:%Y-%m-%d}")
# 显示文字：以下使用的样本：`{spy_sample.index[0]:%Y-%m-%d}` 至 `{spy_sample.index[-1]:%Y-%m-%d}`
print(f"Sample used below:  {spy_sample.index[0]:%Y-%m-%d} to {spy_sample.index[-1]:%Y-%m-%d}")
# 显示文字：样本观测数：`{len(spy_sample):,}`
print(f"Observations in the sample: {len(spy_sample):,}")

# %% [markdown]
# <a id="1-what-a-sharpe-ratios-sampling-distribution-looks-like"></a>
#
# ## 1. 夏普比率的抽样分布是什么样的？
#
# 夏普比率是一个带有抽样不确定性的**点估计**。若原始频率上的收益独立同分布且服从正态分布，则有：
#
# $$\hat{SR} \sim \mathcal{N}\!\left(SR,\;\sqrt{\frac{1 + \tfrac{1}{2}SR^{2}}{T}}\right).$$
#
# 真实收益既可能偏离正态分布，又可能存在序列依赖。两者都会改变 $\widehat{SR}$ 的标准误。下面分别处理。
#
# 1. **独立同分布但非正态（Mertens，2002）。** 设样本偏度为 $\gamma_3$、峰度为 $\gamma_4$，则单期方差为
#
#    $$\text{Var}\bigl(\widehat{SR}\bigr) = \frac{1}{T}\!\left[1 - \gamma_3\,\widehat{SR} + \tfrac{\gamma_4 - 1}{4}\widehat{SR}^{\,2}\right].$$
#
#    上式是渐近形式。实际实现采用 $T-1$，以纳入推导 PSR 时的有限样本贝塞尔校正。
#
# 2. **自相关校正后的年化（Lo，2002，式 17）。** 在原始频率上估计 $\widehat{SR}(1)$ 时，如果收益自相关，年化值便不等于 $\sqrt{q}\,\widehat{SR}(1)$。第 4 节实现 Lo 校正，并用真实收益展示两种结果的差距。
#
# 若要**同时**考虑非正态和 AR(1) 对方差的影响，`ml4t.diagnostic.evaluation.stats.sharpe_inference.compute_sharpe_variance` 实现了 López de Prado（2025）的闭式公式。第 8 节将用该实现进行对照。


# %%
def sharpe_ratio_variance(
    sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0, periods_per_year: int = 252
) -> float:
    # 中文说明
    # 返回 Mertens 给出的年化夏普比率方差，适用于独立同分布的非正态收益。
    #
    # 此处未纳入自相关。若年化时要考虑序列相关，请使用 ``lo_2002_annualized_sharpe``；若要同时校正非正态和 AR(1)，请使用库中的方差计算函数。
    """Return Mertens' iid, non-normal variance for annualized Sharpe.

    Autocorrelation is excluded. Use ``lo_2002_annualized_sharpe`` for
    serial-correlation-aware annualization or the library variance routine for
    the combined non-normal and AR(1) correction.
    """
    if n < 2:
        raise ValueError("Need at least 2 observations for Sharpe-ratio inference.")

    # 将年化 SR 换算为单期 SR，再代入 Mertens 公式。
    sr_period = sr / np.sqrt(periods_per_year)
    excess_kurtosis = kurtosis - 3

    # 有限样本的 PSR 方差使用 n - 1（贝塞尔校正）。
    variance_numerator = 1 - sr_period * skewness + 0.25 * sr_period**2 * (excess_kurtosis + 2)
    if variance_numerator <= 0:
        raise ValueError("The estimated Sharpe-ratio variance must be positive.")
    var_period = variance_numerator / (n - 1)

    # 换回年化尺度：Var(SR_annual) = q * Var(SR_period)
    var_annual = var_period * periods_per_year
    return max(var_annual, 1e-10)


# %% [markdown]
# <a id="annualizing-a-sharpe-when-returns-are-serially-dependent"></a>
#
# ### 收益存在序列依赖时如何将夏普比率年化
#
# Lo（2002，式 17）表明，收益自相关时，教科书中的 $\widehat{SR}(q) = \sqrt{q}\,\widehat{SR}(1)$ 法则并不适用。给定样本自相关系数 $\hat\rho_k$，年化 SR 为
#
# $$\widehat{SR}(q) = \widehat{SR}(1)\cdot
#     \frac{q}{\sqrt{q + 2\sum_{k=1}^{q-1}(q-k)\hat\rho_k}}.$$
#
# 当所有 $\hat\rho_k = 0$ 时，上式简化为 $\sqrt{q}\,\widehat{SR}(1)$。正自相关使分母变大，从而压低年化夏普比率；负自相关的影响相反。日收益不满足独立同分布时，应当这样将日夏普比率换算为年夏普比率。有限样本很难稳定估计全部 $q-1$ 个自相关系数，因此除非使用者指定截断点，实现中默认采用 Newey-West 滞后截断。第 4 节将用 SPY 的真实收益演示。


# %%
def _sample_autocorrelations(values: np.ndarray, max_lag: int) -> np.ndarray:
    # 中文说明
    # 返回截至 ``max_lag`` 阶的中心化样本自相关系数。
    """Return centered sample autocorrelations through ``max_lag``."""
    centered = values - values.mean()
    energy = float((centered**2).sum())
    return np.array(
        [float((centered[:-lag] * centered[lag:]).sum()) / energy for lag in range(1, max_lag + 1)]
    )


# %%
def lo_2002_annualized_sharpe(
    returns: pd.Series, periods_per_year: int = 252, max_lag: int | None = None
) -> dict:
    # 中文说明
    # 按 Lo（2002，式 17）将夏普比率年化；默认采用 Newey-West 滞后截断。
    """Annualize Sharpe with Lo (2002, Eq. 17); default to a Newey-West lag."""
    r = pd.Series(returns).dropna().to_numpy()
    if r.size < 4:
        raise ValueError("Need at least 4 observations to estimate autocorrelations.")

    sr_period = float(r.mean() / r.std(ddof=1))
    q = int(periods_per_year)
    if q < 2:
        raise ValueError("periods_per_year must be at least 2.")
    if max_lag is None:
        max_lag = max(1, int(np.floor(4 * (r.size / 100) ** (2 / 9))))
    if max_lag < 1:
        raise ValueError("max_lag must be positive.")
    max_lag = min(max_lag, r.size - 2)

    rho = _sample_autocorrelations(r, max_lag)

    weights = np.array([q - k for k in range(1, max_lag + 1)], dtype=float)
    weighted_sum = float((weights * rho).sum())

    denom = q + 2.0 * weighted_sum
    if denom <= 0:
        raise ValueError("Lo annualization denominator is not positive for these returns.")
    multiplier = q / np.sqrt(denom)
    sr_annual_lo = sr_period * multiplier
    sr_annual_iid = sr_period * np.sqrt(q)

    return {
        "sr_period": sr_period,
        "sr_annual_iid": float(sr_annual_iid),
        "sr_annual_lo": float(sr_annual_lo),
        "annualization_multiplier_iid": float(np.sqrt(q)),
        "annualization_multiplier_lo": float(multiplier),
        "weighted_autocorrelation_sum": weighted_sum,
        "rho_lag1": float(rho[0]) if rho.size else 0.0,
        "max_lag": max_lag,
    }


# %% [markdown]
# <a id="from-variance-to-standard-error"></a>
#
# ### 从方差到标准误
#
# 将夏普比率的估计方差换算为标准误。


# %%
def sharpe_ratio_se(
    sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0, periods_per_year: int = 252
) -> float:
    # 中文说明
    # 年化夏普比率的标准误。
    """Standard error of annualized Sharpe ratio."""
    return np.sqrt(sharpe_ratio_variance(sr, n, skewness, kurtosis, periods_per_year))


# %% [markdown]
# 想直观了解这个分布有多宽，一种省事的办法是从真实夏普比率已知的策略生成多条业绩记录，像实务中一样逐条计算夏普比率，再查看估计值的分散程度。图中将根据理论标准误得到的曲线叠加在直方图上，方便用模拟结果检验上面的公式。

# %%
daily_vol = DEMO_ANNUAL_VOL / np.sqrt(252)
daily_mean = DEMO_TRUE_SR * DEMO_ANNUAL_VOL / 252
simulated_srs = np.array(
    [
        np.mean(draw) / np.std(draw, ddof=1) * np.sqrt(252)
        for draw in rng.normal(daily_mean, daily_vol, size=(N_SIMULATIONS, DEMO_SAMPLE_DAYS))
    ]
)
theoretical_se = sharpe_ratio_se(DEMO_TRUE_SR, DEMO_SAMPLE_DAYS)

# 显示文字：真实年化夏普比率：`{DEMO_TRUE_SR}`
print(f"True annualized Sharpe:  {DEMO_TRUE_SR}")
# 显示文字：每次抽样的观测数：`{DEMO_SAMPLE_DAYS}`
print(f"Observations per draw:   {DEMO_SAMPLE_DAYS}")
# 显示文字：估计值均值：`{np.mean(simulated_srs):.3f}`
print(f"Mean of the estimates:   {np.mean(simulated_srs):.3f}")
# 显示文字：估计值的离散程度：`{np.std(simulated_srs, ddof=1):.3f}`
print(f"Spread of the estimates: {np.std(simulated_srs, ddof=1):.3f}")
# 显示文字：公式计算的标准误：`{theoretical_se:.3f}`
print(f"Standard error, formula: {theoretical_se:.3f}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：模拟估计值
ax.hist(
    simulated_srs,
    bins=50,
    density=True,
    alpha=0.55,
    color=COLORS["blue_light"],
    label="Simulated estimates",
)
grid = np.linspace(simulated_srs.min(), simulated_srs.max(), 300)
# 显示文字：根据公式得到的抽样分布
ax.plot(
    grid,
    norm.pdf(grid, loc=DEMO_TRUE_SR, scale=theoretical_se),
    color=COLORS["amber"],
    lw=2,
    label="Sampling distribution from the formula",
)
# 显示文字：真实夏普比率
ax.axvline(DEMO_TRUE_SR, color=COLORS["positive"], linestyle="--", lw=2, label="True Sharpe ratio")
ax.axvline(0, color=COLORS["neutral"], linestyle=":", alpha=0.6)
# 显示文字：年化夏普比率估计值
ax.set_xlabel("Estimated annualized Sharpe ratio")
# 显示文字：密度
ax.set_ylabel("Density")
# 显示文字：夏普比率估计值的抽样分布
# 显示文字：`{N_SIMULATIONS:,}` 条各含 `{DEMO_SAMPLE_DAYS}` 天的模拟业绩记录，全部来自真实年化夏普比率为 `{DEMO_TRUE_SR}` 的同一策略
add_message_title(
    ax,
    "Sampling distribution of the estimated Sharpe ratio",
    subtitle=(
        f"{N_SIMULATIONS:,} simulated track records of {DEMO_SAMPLE_DAYS} days, "
        f"all from one strategy with a true annualized Sharpe of {DEMO_TRUE_SR}"
    ),
)
ax.legend()
_share_negative = float((simulated_srs < 0).mean())
# 显示文字：灰色直方图显示 `{N_SIMULATIONS:,}` 个模拟夏普比率估计值，琥珀色曲线表示解析抽样分布。竖直点线标在零处，绿色竖虚线标在生成这些样本所用的真实夏普比率处。每次抽样的长度和背后的生成过程都相同，因此直方图的宽度完全来自估计噪声。叠加公式曲线可以看出闭式解如何描述这种噪声。
show_with_alt(
    fig,
    (
        f"Histogram of {N_SIMULATIONS:,} simulated Sharpe estimates in grey with the "
        "analytical sampling distribution drawn over it as an amber curve, a dotted vertical "
        "line at zero and a dashed green line at the true Sharpe the draws were generated "
        "from. Every draw is the same length and the same underlying process, so the width of "
        "the histogram is estimation noise alone. Drawn with the formula on top to show what "
        "the closed form is claiming about that noise."
    ),
)

# %% [markdown]
# 估计值以真值为中心，这是结果中唯一令人放心之处。它们的离散幅度大约为一个夏普比率单位，因此即便策略确实赚钱，仍有约四分之一的抽样得到负值。随便拿出其中一条业绩记录，问策略是否有效，实务人员仅凭夏普比率无法回答。

# %% [markdown]
# <a id="2-the-probability-that-the-true-sharpe-clears-a-benchmark"></a>
#
# ## 2. 真实夏普比率超过基准的概率
#
# PSR 回答的是：**真实 SR 超过某个基准的概率是多少？**
#
# $$PSR(\hat{SR}, SR^*) = \Phi\left(\frac{\hat{SR} - SR^*}{\hat{\sigma}(\hat{SR})}\right)$$
#
# 其中 $SR^*$ 是基准值（通常取 0 或无风险利率）。


# %%
def probabilistic_sharpe_ratio(
    observed_sr: float, benchmark_sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0
) -> dict:
    # 中文说明
    # 返回相对于年化基准的单侧 PSR 推断结果。
    #
    # 方差考虑了样本量、偏度以及皮尔逊峰度。
    """Return one-sided PSR inference against an annualized benchmark.

    The variance incorporates sample size, skewness, and Pearson kurtosis.
    """
    if not np.isfinite(observed_sr) or not np.isfinite(benchmark_sr):
        raise ValueError("Sharpe ratios must be finite.")
    se = sharpe_ratio_se(observed_sr, n, skewness, kurtosis)
    z_score = (observed_sr - benchmark_sr) / se
    psr = norm.cdf(z_score)

    # 使用 `sf` 而不使用 `1 - psr`：用一减去非常接近一的概率会发生相消，只有相消后剩余的数位有效；从 z = 9 起，相减的结果恰好为零。
    upper_tail = float(norm.sf(z_score))
    one_sided_p_value = upper_tail
    two_sided_p_value = 2 * min(psr, upper_tail)

    return {
        "psr": psr,
        "z_score": z_score,
        "standard_error": se,
        "p_value": one_sided_p_value,
        "p_value_two_sided": two_sided_p_value,
        "ci_95_lower": observed_sr - 1.96 * se,
        "ci_95_upper": observed_sr + 1.96 * se,
    }


# %%
# 示例：评估一个策略
observed_sr = 1.2
n_obs = 252  # 1 年
benchmark = 0  # 相对于零进行检验

psr_result = probabilistic_sharpe_ratio(observed_sr, benchmark, n_obs)

# 显示文字：=== 概率夏普比率 ===
print("=== Probabilistic Sharpe Ratio ===")
# 显示文字：观测 SR：`{observed_sr}`
print(f"\nObserved SR: {observed_sr}")
# 显示文字：样本量：`{n_obs}` 天
print(f"Sample size: {n_obs} days")
# 显示文字：基准：`{benchmark}`
print(f"Benchmark: {benchmark}")
# 显示文字：PSR（真实 SR > `{benchmark}` 的概率）：`{psr_result['psr']:.1%}`
print(f"\nPSR (P(true SR > {benchmark})): {psr_result['psr']:.1%}")
print(f"Z-score: {psr_result['z_score']:.2f}")
# 显示文字：p 值（单侧）：`{psr_result['p_value']:.4f}`
print(f"P-value (one-sided): {psr_result['p_value']:.4f}")
# 显示文字：p 值（双侧）：`{psr_result['p_value_two_sided']:.4f}`
print(f"P-value (two-sided): {psr_result['p_value_two_sided']:.4f}")
print(f"95% CI: [{psr_result['ci_95_lower']:.2f}, {psr_result['ci_95_upper']:.2f}]")

# %% [markdown]
# 同一个观测夏普比率在不同长度的样本中意义不同。沿着下表的 `psr` 列往下读，可以看出对策略的信心在多大程度上来自业绩记录的长度，而不是来自业绩本身。置信区间传达同一信息，所用单位则可让读者直接据此决策。

# %%
sample_sizes = [63, 126, 252, 504, 756, 1008]
observed_sr = 0.8

# %%
psr_rows = []
for n in sample_sizes:
    result = probabilistic_sharpe_ratio(observed_sr, 0, n)
    psr_rows.append(
        {
            "days": n,
            "years": n / 252,
            "standard_error": result["standard_error"],
            "psr": result["psr"],
            "ci_95_lower": result["ci_95_lower"],
            "ci_95_upper": result["ci_95_upper"],
        }
    )

pl.DataFrame(psr_rows)

# %% [markdown]
# <a id="3-how-much-history-a-sharpe-needs-before-it-means-anything"></a>
#
# ## 3. 夏普比率需要多长的历史记录才有意义？
#
# MinTRL 回答的是：**在给定置信水平下，至少需要多少数据才能判断夏普比率超过基准？**
#
# 给定观测 SR 和显著性水平，标准 MinTRL 算出所需的最少观测数。另一个用于事前规划的计算还会在收集数据前指定目标统计功效。
#
# 令 $SR_p = SR_{ann}/\sqrt{q}$ 表示收益序列原始频率上的夏普比率，其中 $q$ 为每年期数。标准的有限样本 MinTRL 为
#
# $$T_{min} = 1 +
# \frac{z_{1-\alpha}^{2}\left[1-\gamma_3SR_p+
# \frac{\gamma_4-1}{4}SR_p^2\right]}{(SR_p-SR_p^*)^2}.$$
#
# 若以 $SR_p^*=0$ 作事前规划，并假设收益服从正态分布，用同样的单期夏普比率单位可得：
#
# $$T_\text{plan} \approx
# \frac{(z_{1-\alpha}+z_{1-\beta})^2\left(1 + \tfrac{1}{2}SR_p^2\right)}{SR_p^2}.$$


# %%
def _validate_mintrl_inputs(
    target_sr: float, benchmark_sr: float, alpha: float, power: float, periods_per_year: int
) -> None:
    # 中文说明
    # 拒绝用于业绩记录长度规划的无效输入。
    """Reject invalid track-record planning inputs."""
    if target_sr <= benchmark_sr:
        raise ValueError("target_sr must exceed benchmark_sr.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1.")
    if not 0 < power < 1:
        raise ValueError("power must lie strictly between 0 and 1.")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive.")


# %%
def minimum_track_record_length(
    target_sr: float,
    benchmark_sr: float = 0,
    alpha: float = 0.05,
    power: float = 0.80,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
) -> dict:
    # 中文说明
    # 返回标准 MinTRL 以及依据目标统计功效计算的事前规划期限。
    """Return canonical MinTRL and a prospective power-planning horizon."""
    _validate_mintrl_inputs(target_sr, benchmark_sr, alpha, power, periods_per_year)

    z_alpha = norm.ppf(1 - alpha)
    z_beta = norm.ppf(power)

    sr_period = target_sr / np.sqrt(periods_per_year)
    bench_period = benchmark_sr / np.sqrt(periods_per_year)
    excess_kurtosis = kurtosis - 3

    # 单期方差的分子
    numer = 1 - sr_period * skewness + 0.25 * sr_period**2 * (excess_kurtosis + 2)
    sr_diff = sr_period - bench_period

    # 标准的有限样本 MinTRL 包含贝塞尔校正的偏移项。
    min_trl_sig = 1 + z_alpha**2 * numer / (sr_diff**2)

    # 本章的事前大样本规划近似还加入目标功效对应的分位数。它用于设计实验，不是第二次 p 值检验。
    planning_length = (z_alpha + z_beta) ** 2 * numer / (sr_diff**2)

    return {
        "min_trl_significance": int(np.ceil(min_trl_sig)),
        "planning_length_with_power": int(np.ceil(planning_length)),
        "target_sr": target_sr,
        "benchmark_sr": benchmark_sr,
        "alpha": alpha,
        "power": power,
        "z_alpha": z_alpha,
        "z_beta": z_beta,
    }


# %%
# 不同夏普比率对应的 MinTRL
# %% [markdown]
# 每个目标夏普比率对应两个数字。第一个表示若观察到相应效应，业绩记录达到何种长度就能跨过显著性门槛。第二个还要求效应真实存在时能以指定的概率将其检出，因此期限更长。决定实验是否值得启动时，应使用第二个数字。

# %%
mintrl_rows = []
for sr in [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]:
    result = minimum_track_record_length(sr)
    mintrl_rows.append(
        {
            "target_sr": sr,
            "min_trl_significance_days": result["min_trl_significance"],
            "planning_length_days": result["planning_length_with_power"],
            "planning_length_years": result["planning_length_with_power"] / 252,
        }
    )
pl.DataFrame(mintrl_rows)

# %%
# 绘制 MinTRL
sr_range = np.linspace(0.2, 2.5, 100)
min_trl_values = [minimum_track_record_length(sr)["planning_length_with_power"] for sr in sr_range]

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(sr_range, min_trl_values, color=COLORS["blue"], lw=2)
# 显示文字：1 年
ax.axhline(252, color=COLORS["positive"], linestyle="--", label="1 year")
# 显示文字：2 年
ax.axhline(504, color=COLORS["amber"], linestyle="--", label="2 years")
# 显示文字：3 年
ax.axhline(756, color=COLORS["negative"], linestyle="--", label="3 years")

# 显示文字：目标年化夏普比率
ax.set_xlabel("Target annualized Sharpe ratio")
# 显示文字：所需交易日数（对数刻度）
ax.set_ylabel("Trading days required (log scale)")
# 显示文字：不同目标夏普比率所需的交易日数
# 显示文字：对数刻度；事前规划采用单侧显著性水平 0.05、统计功效 0.80
add_message_title(
    ax,
    "Trading days required against the target Sharpe ratio",
    subtitle="Log scale; prospective horizon at one-sided alpha 0.05 and power 0.80",
)
ax.set_yscale("log")
ax.legend()
ax.grid(True, alpha=0.3)


# 显示文字：折线图展示要将不同的目标年化夏普比率与零区分开，需要多少个交易日。纵轴采用对数刻度，水平虚线分别标出一年、两年、三年的交易日数。使用对数刻度是因为所需样本数与目标值的平方成反比；参考线方便把纵轴读数换算成日历时间。
show_with_alt(
    fig,
    (
        "Line chart of the trading days required to distinguish a Sharpe ratio from zero "
        "against the target annualized Sharpe, on a logarithmic vertical axis, with dashed "
        "horizontal lines at one, two and three years of sessions. The axis is logarithmic "
        "because the requirement scales with the inverse square of the target; the reference "
        "lines convert the vertical axis into calendar terms."
    ),
)

sr_05 = minimum_track_record_length(0.5)
# 显示文字：规划结果：目标年化 SR 为 0.5 时，要达到 80% 的统计功效需要 `{sr_05['planning_length_with_power'] / 252:.1f}` 年。
print(
    "\nPlanning result: a target annualized SR of 0.5 needs "
    f"{sr_05['planning_length_with_power'] / 252:.1f} years for 80% power."
)

# %% [markdown]
# <a id="4-what-changes-when-returns-are-neither-normal-nor-independent"></a>
#
# ## 4. 收益既非正态又不独立时有什么变化？
#
# 真实收益具有以下性质：
# - **负偏度**（暴跌风险）
# - **超额峰度**（厚尾）
# - **自相关**（动量或均值回归）
#
# 偏度和峰度通过第 1 节的 Mertens（2002）公式（`sharpe_ratio_variance`）影响夏普比率的**方差**。下表展示这两者如何进一步影响 PSR。自相关通过另一条途径产生影响，即 Lo（2002，式 17）的年化方法，因此教科书的 $\sqrt{q}\,\widehat{SR}(1)$ 法则与自相关校正后的年化数值会有差距。下面用 SPY 真实收益度量这两方面的影响。


# %%
def compute_return_moments(returns: pd.Series) -> dict:
    # 中文说明
    # 计算收益率的均值、标准差、偏度和峰度。
    """Compute mean, std, skewness, kurtosis of returns."""
    from scipy.stats import kurtosis, skew

    return {
        "mean": returns.mean(),
        "std": returns.std(),
        "skewness": skew(returns),
        "kurtosis": kurtosis(returns, fisher=False),  # 通常定义的峰度（正态分布为 3）
        "excess_kurtosis": kurtosis(returns),  # 超额峰度（正态分布为 0）
        "sharpe": returns.mean() / returns.std() * np.sqrt(252),
    }


# %%
# 分析真实收益分布的各阶矩
moments = compute_return_moments(spy_sample)

# 显示文字：SPY 日收益率的各阶矩，`{SAMPLE_START}` 至 `{SAMPLE_END}`
print(f"SPY daily return moments, {SAMPLE_START} to {SAMPLE_END}")
for key, value in moments.items():
    print(f"{key:20}: {value:.4f}")

# %%
# 比较调整与未调整非正态性时的 PSR
observed_sr = moments["sharpe"]
n = len(spy_sample)

# 假定服从正态分布
psr_normal = probabilistic_sharpe_ratio(observed_sr, 0, n, skewness=0, kurtosis=3)

# 按实际分布矩进行调整
psr_adjusted = probabilistic_sharpe_ratio(
    observed_sr, 0, n, skewness=moments["skewness"], kurtosis=moments["kurtosis"]
)

# %% [markdown]
# **PSR 对比：正态假设与偏度、峰度调整**（观测 SR 和样本量见上文）。此处仅校正*非正态性*。自相关通过 Lo（2002）的年化方法单独校正，演示紧接在下面。

# %%
pl.DataFrame(
    {
        "metric": [
            "Standard error",
            "PSR",
            "One-sided p-value",
            "95% CI lower",
            "95% CI upper",
        ],
        "normal": [
            psr_normal["standard_error"],
            psr_normal["psr"],
            psr_normal["p_value"],
            psr_normal["ci_95_lower"],
            psr_normal["ci_95_upper"],
        ],
        "adjusted": [
            psr_adjusted["standard_error"],
            psr_adjusted["psr"],
            psr_adjusted["p_value"],
            psr_adjusted["ci_95_lower"],
            psr_adjusted["ci_95_upper"],
        ],
    }
)

# %% [markdown]
# <a id="the-correction-on-real-spy-returns"></a>
#
# ### 对真实 SPY 收益进行校正
#
# 对 SPY 的 2020-2023 年序列应用 `lo_2002_annualized_sharpe`。按教科书的独立同分布法则，结果为 $\sqrt{252}\,\widehat{SR}(1)$；Lo 校正则在分母中加入加权自相关项。这两种年化结果之间的差距，正是书中第 16.7 节提醒读者注意的自相关效应。

# %%
lo_result = lo_2002_annualized_sharpe(spy_sample, periods_per_year=252)
pl.DataFrame(
    {
        "quantity": [
            "Native (daily) SR",
            "Annualized SR - IID (sqrt(q) rule)",
            "Annualized SR - Lo (2002, Eq. 17)",
            "Annualization multiplier - IID",
            "Annualization multiplier - Lo",
            f"Sum_{{k=1}}^{{{lo_result['max_lag']}}}(q-k) * rho_k",
            "rho at lag 1",
        ],
        "value": [
            lo_result["sr_period"],
            lo_result["sr_annual_iid"],
            lo_result["sr_annual_lo"],
            lo_result["annualization_multiplier_iid"],
            lo_result["annualization_multiplier_lo"],
            lo_result["weighted_autocorrelation_sum"],
            lo_result["rho_lag1"],
        ],
    }
)

# %% [markdown]
# 年化乘数未必等于 $\sqrt{252}$，在本例中两者相去甚远。加权自相关为正时，方差随期限增长的速度超过线性增长，因此年化夏普比率会降低；而在本样本中，加权自相关为负，会提高年化夏普比率。
#
# 在采信校正后的数字前，先看看它是怎么算出来的。每个 $\hat\rho_k$ 的标准误大约为 $1/\sqrt{T}$，一千个观测值约对应三个百分点；在公式中，每个相关系数又要乘以接近 $q$ 的权重，本例约为 250。因此单个自相关系数中三个百分点的抽样误差，便会使分母变动约十五，相当于 $q$ 的百分之六，而此时并没有任何真实效应发生。对于这里的滞后结构，这项校正原理正确，但实际估计的噪声相当大。
#
# 要直观查看噪声大小，最省事的方法是逐年分别计算。

# %%
lo_by_year = pl.DataFrame(
    [
        {
            "year": year,
            "days": int(len(spy_sample.loc[year])),
            "sr_annual_iid": lo_2002_annualized_sharpe(spy_sample.loc[year])["sr_annual_iid"],
            "sr_annual_lo": lo_2002_annualized_sharpe(spy_sample.loc[year])["sr_annual_lo"],
            "multiplier_lo": lo_2002_annualized_sharpe(spy_sample.loc[year])[
                "annualization_multiplier_lo"
            ],
            "rho_lag1": lo_2002_annualized_sharpe(spy_sample.loc[year])["rho_lag1"],
        }
        for year in [str(y) for y in range(int(SAMPLE_START), int(SAMPLE_END) + 1)]
    ]
)
lo_by_year

# %% [markdown]
# 同一种资产的四年间，年化乘数的变动幅度约为五个单位，与合并样本的整项校正幅度相当。其背后滞后 1 阶的自相关系数在不同年份甚至改变符号。这是估计量被抽样误差主导时的典型表现。
#
# 这并不说明校正有错，忽略序列依赖也并非更稳妥：未校正的规则只是使用了另一种估计量，它假定各阶自相关严格等于零。应当像看待未校正的夏普比率一样看待校正后的比率：它只是一个点估计，周围仍有很宽的区间。这也是整本笔记本讨论的问题。

# %% [markdown]
# <a id="what-five-years-of-a-sharpe-of-one-is-worth"></a>
#
# ### 五年记录、夏普比率为一，能说明什么？
#
# 单说“区间很宽”容易被忽视，不妨看一个具体数字。一项策略按五年日度数据报告的年化夏普比率为一，多数资金配置者会认为这样的记录已有相当分量。下面分别计算两个区间，一个假定收益服从正态分布，另一个采用上文从 SPY 真实收益测出的偏度和峰度。

# %%
five_year_days = 252 * 5
five_year_normal = probabilistic_sharpe_ratio(1.0, 0, five_year_days, skewness=0.0, kurtosis=3.0)
five_year_actual = probabilistic_sharpe_ratio(
    1.0, 0, five_year_days, skewness=moments["skewness"], kurtosis=moments["kurtosis"]
)
pl.DataFrame(
    {
        "assumption": ["Normal returns", "Measured skew and kurtosis"],
        "standard_error": [five_year_normal["standard_error"], five_year_actual["standard_error"]],
        "ci_95_lower": [five_year_normal["ci_95_lower"], five_year_actual["ci_95_lower"]],
        "ci_95_upper": [five_year_normal["ci_95_upper"], five_year_actual["ci_95_upper"]],
        "ci_width": [
            five_year_normal["ci_95_upper"] - five_year_normal["ci_95_lower"],
            five_year_actual["ci_95_upper"] - five_year_actual["ci_95_lower"],
        ],
    }
)

# %% [markdown]
# <a id="5-putting-it-together-for-one-strategy"></a>
#
# ## 5. 综合分析一项策略
#
# 以下显著性结论采用 Mertens 对偏度和峰度的校正，并假设收益在时间上独立。旁边另列 Lo 校正后的夏普比率供诊断，刻意不将其用于显著性计算：上一节已经展示，在这种样本长度下，经过校正的年化结果波动太大，难以据此判断是否跨过门槛。


# %%
def _sharpe_sample_statistics(returns: pd.Series) -> tuple[pd.Series, int, float, float, float]:
    # 中文说明
    # 返回清洗后的观测值，以及计算其夏普比率分布所需的输入。
    """Return cleaned observations and their Sharpe-distribution inputs."""
    from scipy.stats import kurtosis, skew

    clean = pd.Series(returns).dropna()
    if len(clean) < 4:
        raise ValueError("Need at least 4 finite returns for complete Sharpe inference.")
    std_ret = clean.std(ddof=1)
    if std_ret <= 0:
        raise ValueError("Return standard deviation must be positive.")
    observed_sr = clean.mean() / std_ret * np.sqrt(252)
    return clean, len(clean), observed_sr, skew(clean), kurtosis(clean, fisher=False)


# %%
def _observed_mintrl(
    observed_sr: float,
    benchmark_sr: float,
    alpha: float,
    skewness: float,
    kurtosis: float,
) -> dict:
    # 中文说明
    # 返回标准 MinTRL；若低于基准，则返回无穷大。
    """Return canonical MinTRL or infinities below the benchmark."""
    if observed_sr <= benchmark_sr:
        return {
            "min_trl_significance": np.inf,
            "planning_length_with_power": np.inf,
        }
    return minimum_track_record_length(
        observed_sr,
        benchmark_sr,
        alpha=alpha,
        power=0.80,
        skewness=skewness,
        kurtosis=kurtosis,
    )


# %%
def complete_sharpe_inference(
    returns: pd.Series, benchmark_sr: float = 0, alpha: float = 0.05
) -> dict:
    # 中文说明
    # 综合固定策略的 PSR、MinTRL 和 Lo 年化结果。
    #
    # 选择偏差由笔记本 12 中单独的 DSR 步骤校正。
    """Combine fixed-strategy PSR, MinTRL, and Lo annualization.

    Selection adjustment remains the separate DSR layer in Notebook 12.
    """
    clean, n, observed_sr, skew_val, kurt_val = _sharpe_sample_statistics(returns)
    psr_result = probabilistic_sharpe_ratio(observed_sr, benchmark_sr, n, skew_val, kurt_val)
    mintrl_result = _observed_mintrl(observed_sr, benchmark_sr, alpha, skew_val, kurt_val)
    lo_block = lo_2002_annualized_sharpe(clean, periods_per_year=252)
    is_significant_psr = psr_result["p_value"] < alpha
    has_sufficient_data = n >= mintrl_result.get("min_trl_significance", np.inf)
    iid_mertens_inference_status = "SIGNIFICANT" if is_significant_psr else "NOT SIGNIFICANT"

    return {
        "n_observations": n,
        "observed_sr_iid": observed_sr,
        "observed_sr_lo": lo_block["sr_annual_lo"],
        "annualization_multiplier_lo": lo_block["annualization_multiplier_lo"],
        "weighted_autocorrelation_sum": lo_block["weighted_autocorrelation_sum"],
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "psr": psr_result["psr"],
        "psr_p_value": psr_result["p_value"],
        "ci_95": (psr_result["ci_95_lower"], psr_result["ci_95_upper"]),
        "min_trl": mintrl_result.get("min_trl_significance", np.inf),
        "planning_length_80pct_power": mintrl_result.get("planning_length_with_power", np.inf),
        "has_sufficient_data": has_sufficient_data,
        "iid_mertens_inference_status": iid_mertens_inference_status,
        "iid_mertens_p_value": psr_result["p_value"],
    }


# %%
# 应用于 SPY
spy_inference = complete_sharpe_inference(spy_sample, benchmark_sr=0)

# 显示文字：=== 完整夏普比率推断：SPY（2020-2023）===
print("=== Complete Sharpe Ratio Inference: SPY (2020-2023) ===")
# 显示文字：--- 基本统计量 ---
print("\n--- Basic Statistics ---")
# 显示文字：观测数：`{spy_inference['n_observations']}`
print(f"Observations:                       {spy_inference['n_observations']}")
# 显示文字：观测年化 SR（独立同分布法则）：`{spy_inference['observed_sr_iid']:.3f}`
print(f"Observed annualized SR (IID rule):  {spy_inference['observed_sr_iid']:.3f}")
# 显示文字：观测年化 SR（Lo 2002）：`{spy_inference['observed_sr_lo']:.3f}`
print(f"Observed annualized SR (Lo 2002):   {spy_inference['observed_sr_lo']:.3f}")
# 显示文字：Lo 年化乘数：`{spy_inference['annualization_multiplier_lo']:.3f}`
print(f"Lo annualization multiplier:        {spy_inference['annualization_multiplier_lo']:.3f}")
print(f"Skewness:                           {spy_inference['skewness']:.3f}")
print(f"Kurtosis:                           {spy_inference['kurtosis']:.2f}")

# 显示文字：--- 概率夏普比率 ---
print("\n--- Probabilistic Sharpe Ratio ---")
# 显示文字：PSR（真实 SR > 0 的概率）：`{spy_inference['psr']:.1%}`
print(f"PSR (P(true SR > 0)): {spy_inference['psr']:.1%}")
# 显示文字：单侧 p 值：`{spy_inference['psr_p_value']:.4f}`
print(f"One-sided p-value: {spy_inference['psr_p_value']:.4f}")
print(f"95% CI: [{spy_inference['ci_95'][0]:.3f}, {spy_inference['ci_95'][1]:.3f}]")

# 显示文字：--- 统计功效分析 ---
print("\n--- Power Analysis ---")
# 显示文字：MinTRL（天）：`{spy_inference['min_trl']}`
print(f"MinTRL (days): {spy_inference['min_trl']}")
# 显示文字：MinTRL（年）：`{spy_inference['min_trl'] / 252:.1f}`
print(f"MinTRL (years): {spy_inference['min_trl'] / 252:.1f}")
# 显示文字：数据量是否足够：`{spy_inference['has_sufficient_data']}`
print(f"Has sufficient data: {spy_inference['has_sufficient_data']}")

# 显示文字：独立同分布假设下的 Mertens PSR 推断结果：`{spy_inference['iid_mertens_inference_status']}`
print(f"\nIID Mertens PSR inference outcome: {spy_inference['iid_mertens_inference_status']}")

# %% [markdown]
# <a id="6-what-the-same-machinery-does-to-a-strategy-that-was-searched-for"></a>
#
# ## 6. 将同一套方法用于搜索筛选出来的策略会怎样？
#
# 演示从多个策略中进行选择时，整套框架会给出什么结果。

# %%
selection_rng = np.random.default_rng(SEED)
true_sr_values = selection_rng.permutation(
    [SEARCH_TRUE_SR] * SEARCH_REAL + [0.0] * (SEARCH_STRATEGIES - SEARCH_REAL)
).tolist()

search_daily_vol = DEMO_ANNUAL_VOL / np.sqrt(252)
strategy_returns = {
    f"Strategy_{index + 1}": pd.Series(
        selection_rng.normal(true_sr * DEMO_ANNUAL_VOL / 252, search_daily_vol, SEARCH_DAYS)
    )
    for index, true_sr in enumerate(true_sr_values)
}
observed_sharpes = {
    name: (rets.mean() / rets.std(ddof=1) * np.sqrt(252), true_sr_values[index])
    for index, (name, rets) in enumerate(strategy_returns.items())
}
sorted_strategies = sorted(observed_sharpes.items(), key=lambda item: -item[1][0])

# 显示文字：测试的策略数：`{SEARCH_STRATEGIES}`
print(f"Strategies tested:        {SEARCH_STRATEGIES}")
# 显示文字：其中真正有效的策略数：`{SEARCH_REAL}`，真实年化夏普比率为 `{SEARCH_TRUE_SR}`
print(f"Of which genuinely work:  {SEARCH_REAL}, at a true annualized Sharpe of {SEARCH_TRUE_SR}")
# 显示文字：业绩记录长度：每条 `{SEARCH_DAYS}` 天
print(f"Track record length:      {SEARCH_DAYS} days each")

# %% [markdown]
# 这里我们知道真值，却不将它提供给统计方法。只有这样才能看清选择程序的作用。不做校正的研究流程会按观测夏普比率排序，然后查看表格顶部。`true_sr` 列中的信息，则是这样的流程看不到的。

# %%
top10 = pl.DataFrame(
    [
        {
            "strategy": name,
            "observed_sr": obs_sr,
            "true_sr": true_sr,
            "is_real": "YES" if true_sr > 0 else "no",
        }
        for name, (obs_sr, true_sr) in sorted_strategies[:10]
    ]
)
top10

# %% [markdown]
# 排名第一的策略究竟属于有效还是无效的那一组，取决于具体抽样，因此演示不应依赖这个结果。值得关注的是真实夏普比率为零的策略中排名最高的那个。每次抽样都有这样的策略，而一个未做校正的研究流程可能会接受它，所依据的证据与接受真正有效的策略时完全一样。

# %%
best_name, (best_sr, best_true_sr) = sorted_strategies[0]
best_returns = strategy_returns[best_name]

best_null_name, (best_null_sr, _) = next(
    (name, values) for name, values in sorted_strategies if values[1] == 0.0
)
best_null_returns = strategy_returns[best_null_name]
best_null_rank = [name for name, _ in sorted_strategies].index(best_null_name) + 1

# 显示文字：排名第一的策略：`{best_name}`，观测值 `{best_sr:.3f}`
print(f"Top-ranked strategy:            {best_name}, observed {best_sr:.3f}")
# 显示文字：其真实年化夏普比率：`{best_true_sr}`
print(f"Its true annualized Sharpe:     {best_true_sr}")
# 显示文字：无优势策略中排名最高者：`{best_null_name}`，第 `{best_null_rank}` 名
print(f"Highest-ranked strategy with no edge: {best_null_name}, rank {best_null_rank}")
# 显示文字：其观测年化夏普比率：`{best_null_sr:.3f}`
print(f"Its observed annualized Sharpe: {best_null_sr:.3f}")
# 显示文字：前 `{SEARCH_REAL}` 名中真正有效的策略数：`{sum((1 for (_, (_, true_sr)) in sorted_strategies[:SEARCH_REAL] if true_sr > 0))}`
print(
    f"Real strategies inside the top {SEARCH_REAL}: "
    f"{sum(1 for _, (_, true_sr) in sorted_strategies[:SEARCH_REAL] if true_sr > 0)}"
)

# %% [markdown]
# 现在将完整的单策略推断流程用于这个真实效应为零的策略。它在某次抽样中能否通过显著性门槛取决于运气；重要的是，不知道真值的读者看到这些数值会怎么想。一项毫无优势的策略也能给出颇像样的年化夏普比率、真实夏普比率为正的较高概率，还能排在前列。统计量的计算没有错，只是回答了针对一条序列的问题；它们并不知道，其他二十九项策略都要先落败，这条序列才会引起研究者的注意。
#
# 延长业绩记录或扩大搜索范围，同样的选择程序便会开始让一些毫无效果的策略通过门槛。`12_dsr_validation` 给出了相应的校正。

# %%
null_inference = complete_sharpe_inference(best_null_returns, benchmark_sr=0, alpha=0.05)
# 显示文字：完全没有优势的策略：`{best_null_name}`
print(f"Strategy with no edge at all: {best_null_name}")
# 显示文字：观测年化夏普比率：`{null_inference['observed_sr_iid']:.3f}`
print(f"  Observed annualized Sharpe: {null_inference['observed_sr_iid']:.3f}")
# 显示文字：PSR，即真实夏普比率超过零的概率：`{null_inference['psr']:.1%}`
print(f"  PSR, probability true Sharpe exceeds zero: {null_inference['psr']:.1%}")
# 显示文字：单侧 p 值：`{null_inference['psr_p_value']:.4f}`
print(f"  One-sided p-value: {null_inference['psr_p_value']:.4f}")
print(f"  95% interval: [{null_inference['ci_95'][0]:.3f}, {null_inference['ci_95'][1]:.3f}]")
# 显示文字：单策略推断结论：`{null_inference['iid_mertens_inference_status']}`
print(f"  Single-strategy conclusion: {null_inference['iid_mertens_inference_status']}")

inference_result = complete_sharpe_inference(best_returns, benchmark_sr=0, alpha=0.05)

# 显示文字：=== 单策略推断：“`{best_name}`”（从 30 个策略中选出）===
print(f"\n=== Per-strategy inference: '{best_name}' (selected from 30) ===")
# 显示文字：真实 SR（未提供给统计方法的真值）：`{best_true_sr:.1f}`
print(f"\nTrue SR (hidden ground truth): {best_true_sr:.1f}")
# 显示文字：观测年化 SR（独立同分布法则）：`{inference_result['observed_sr_iid']:.3f}`
print(f"Observed annualized SR (IID rule):   {inference_result['observed_sr_iid']:.3f}")
# 显示文字：观测年化 SR（Lo 2002）：`{inference_result['observed_sr_lo']:.3f}`
print(f"Observed annualized SR (Lo 2002):    {inference_result['observed_sr_lo']:.3f}")
# 显示文字：Lo 年化乘数：`{inference_result['annualization_multiplier_lo']:.3f}`
print(f"Lo annualization multiplier:         {inference_result['annualization_multiplier_lo']:.3f}")

# 显示文字：--- 单策略视角（PSR）---
print("\n--- Single-strategy view (PSR) ---")
# 显示文字：PSR（真实 SR > 0 的概率）：`{inference_result['psr']:.1%}`
print(f"PSR (P(true SR > 0)): {inference_result['psr']:.1%}")
# 显示文字：单侧 p 值：`{inference_result['psr_p_value']:.4f}`
print(f"One-sided p-value: {inference_result['psr_p_value']:.4f}")
print(f"95% CI: [{inference_result['ci_95'][0]:.3f}, {inference_result['ci_95'][1]:.3f}]")

# 显示文字：独立同分布假设下该策略的 Mertens PSR 推断结果：`{inference_result['iid_mertens_inference_status']}`
print(
    "\nPer-strategy IID Mertens PSR inference outcome: "
    f"{inference_result['iid_mertens_inference_status']}"
)
# 显示文字：注意，这一结论忽略了筛选中落败的其他 29 项策略。笔记本 12 应用 DSR 校正；案例研究的 cohort_metrics 表列出了生产策略的 DSR。
print(
    "\nNote: this verdict ignores the 29 other strategies that lost the "
    "selection contest. Notebook 12 applies the DSR correction; the case-"
    "study cohort_metrics table reports DSR for production strategies."
)

# %% [markdown]
# <a id="7-when-to-do-which-of-these"></a>
#
# ## 7. 各项检查应在什么时候做？
#
# <a id="before-running-the-backtest"></a>
#
# ### 运行回测之前
#
# 1. **确定目标 SR**：达到怎样的 SR，策略才值得实施？
# 2. **规划统计功效**：数据是否足以检出目标效应？
# 3. **规划多重检验**：会测试多少个变体？
#
# <a id="after-running-the-backtest"></a>
#
# ### 运行回测之后
#
# 1. **计算观测 SR**，同时给出置信区间（PSR）。
# 2. **校正非正态性**，使用实际偏度和峰度。
# 3. 若测试了多个策略，**校正多重检验**（DSR）。
# 4. **与标准 MinTRL 比较**：观测效应是否通过相应置信门槛？


# %%
def _print_checklist_statistics(inference: dict) -> None:
    # 中文说明
    # 输出样本和收益分布两部分的结果。
    """Print the sample and return-distribution sections."""
    print("\n[1] BASIC STATISTICS")
    # 显示文字：观测数：`{inference['n_observations']}`
    print(f"    Observations:        {inference['n_observations']}")
    # 显示文字：SR（独立同分布法则）：`{inference['observed_sr_iid']:.3f}`
    print(f"    SR (IID rule):       {inference['observed_sr_iid']:.3f}")
    # 显示文字：SR（Lo 2002，式 17）：`{inference['observed_sr_lo']:.3f}`
    print(f"    SR (Lo 2002, Eq.17): {inference['observed_sr_lo']:.3f}")
    # 显示文字：Lo 年化乘数：`{inference['annualization_multiplier_lo']:.3f}`（sqrt(252) = 15.875）
    print(
        f"    Lo annualizer:       {inference['annualization_multiplier_lo']:.3f}"
        f"   (sqrt(252) = 15.875)"
    )
    print(f"    95% CI (PSR):        [{inference['ci_95'][0]:.3f}, {inference['ci_95'][1]:.3f}]")

    print("\n[2] RETURN DISTRIBUTION")
    skew_flag = "near-normal" if abs(inference["skewness"]) < 0.5 else "non-normal"
    kurt_flag = "near-normal" if abs(inference["kurtosis"] - 3) < 1 else "fat tails"
    print(f"    Skewness:         {inference['skewness']:.3f}  ({skew_flag})")
    print(f"    Kurtosis:         {inference['kurtosis']:.2f}   ({kurt_flag})")


# %%
def _print_checklist_planning(
    inference: dict, mintrl: dict, target_sr: float, alpha: float
) -> None:
    # 中文说明
    # 输出事前规划与固定策略 PSR 两部分的结果。
    """Print prospective planning and fixed-strategy PSR sections."""
    print("\n[3] PROSPECTIVE POWER PLANNING")
    # 显示文字：目标 SR：`{target_sr:.2f}`
    print(f"    Target SR:        {target_sr:.2f}")
    # 显示文字：规划长度：`{mintrl['planning_length_with_power']}` 天（`{mintrl['planning_length_with_power'] / 252:.1f}` 年）
    print(
        f"    Planning length:  {mintrl['planning_length_with_power']} days "
        f"({mintrl['planning_length_with_power'] / 252:.1f} years)"
    )
    sufficient = inference["n_observations"] >= mintrl["planning_length_with_power"]
    shortfall = mintrl["planning_length_with_power"] - inference["n_observations"]
    suffix = "sufficient" if sufficient else f"shortfall {shortfall} days"
    # 显示文字：现有数据：`{inference['n_observations']}` 天（`{suffix}`）
    print(f"    Current data:     {inference['n_observations']} days  ({suffix})")

    print("\n[4] PER-STRATEGY PSR")
    psr_flag = "below alpha" if inference["psr_p_value"] < alpha else "above alpha"
    print(f"    PSR:              {inference['psr']:.1%}")
    # 显示文字：单侧 p 值：`{inference['psr_p_value']:.4f}`（`{psr_flag}`）
    print(f"    One-sided p:      {inference['psr_p_value']:.4f}  ({psr_flag})")


# %%
def sharpe_ratio_checklist(returns: pd.Series, target_sr: float, alpha: float = 0.05) -> None:
    # 中文说明
    # 输出单策略夏普比率推断检查清单（PSR + MinTRL + Lo）。
    #
    # 有关选择偏差（多重检验）的处理，见笔记本 12。
    """Print a single-strategy Sharpe inference checklist (PSR + MinTRL + Lo).

    For the selection-bias (multiple-testing) layer, see Notebook 12.
    """
    inference = complete_sharpe_inference(returns, benchmark_sr=0, alpha=alpha)
    mintrl = minimum_track_record_length(target_sr, alpha=alpha, power=0.80)

    print("=" * 60)
    # 显示文字：夏普比率推断检查清单（单策略）
    print("SHARPE RATIO INFERENCE CHECKLIST (single strategy)")
    print("=" * 60)
    _print_checklist_statistics(inference)
    _print_checklist_planning(inference, mintrl, target_sr, alpha)
    print("\n" + "=" * 60)
    # 显示文字：独立同分布假设下该策略的 Mertens PSR 推断结果：`{inference['iid_mertens_inference_status']}`
    print(
        "Per-strategy IID Mertens PSR inference outcome: "
        f"{inference['iid_mertens_inference_status']}"
    )
    # 显示文字：关于多个候选策略之间的选择偏差，见笔记本 12。
    print("For selection bias across candidate strategies, see Notebook 12.")
    print("=" * 60)


# %%
# 对 SPY 运行检查清单
sharpe_ratio_checklist(spy_sample, target_sr=0.5)

# %% [markdown]
# 对模拟中排名第一的策略执行同一张检查清单。其中每项计算都正确，但据此得出的结论有误：所有输入都没有记录这条序列是从搜索中挑出来的。

# %%
sharpe_ratio_checklist(best_returns, target_sr=SEARCH_TRUE_SR)

# %% [markdown]
# 采用全文一致的显著性水平和检出概率，查看不同目标夏普比率对应的规划期限。应将它用于决定是否投入实验之前的可行性检查，而不是用来评价已经收集的数据。

# %%
mintrl_summary = pl.DataFrame(
    [
        {
            "target_sr": sr_val,
            "planning_days": minimum_track_record_length(sr_val)["planning_length_with_power"],
            "planning_years": minimum_track_record_length(sr_val)["planning_length_with_power"]
            / 252,
        }
        for sr_val in [0.3, 0.5, 0.8, 1.0, 1.5]
    ]
)
mintrl_summary

# %% [markdown]
# 还可以用更直观、也更常成为讨论焦点的单位表达同一结果：随着记录变长，观测夏普比率周围的区间半宽如何变化。

# %%
ci_width_rows = []
for n_ci in [126, 252, 504, 1260]:
    se_ci = sharpe_ratio_se(0.5, n_ci)
    ci_width_rows.append({"days": n_ci, "ci_half_width": 1.96 * se_ci})
pl.DataFrame(ci_width_rows)

# %% [markdown]
# <a id="8-the-same-calculations-from-the-library"></a>
#
# ## 8. 用库函数进行同样的计算
#
# 上面的实现展示了固定策略 PSR、标准 MinTRL、事前功效规划及 Lo 年化的计算细节。在生产环境中，库直接接收原始收益，加入针对 AR(1) 的方差校正；对一组候选策略，还会应用 DSR 搜索校正。

# %%
# --- 使用库计算 PSR（单策略，K=1）---
spy_result = lib_dsr(spy_sample.values, frequency="daily")

# 显示文字：=== 库计算的 PSR：SPY（2020-2023）===
print("=== Library PSR: SPY (2020-2023) ===")
# 显示文字：夏普比率（年化）：`{spy_result.sharpe_ratio_annualized:.3f}`
print(f"  Sharpe (annualized): {spy_result.sharpe_ratio_annualized:.3f}")
# 显示文字：SR > 0 的概率：`{spy_result.probability:.1%}`
print(f"  Probability SR > 0:  {spy_result.probability:.1%}")
print(f"  Significant (95%):   {spy_result.is_significant}")
# 显示文字：最短业绩记录长度：`{spy_result.min_trl_years:.1f}` 年
print(f"  Min TRL:             {spy_result.min_trl_years:.1f} years")
# 显示文字：样本是否充足：`{spy_result.has_adequate_sample}`
print(f"  Adequate sample:     {spy_result.has_adequate_sample}")

# 比较时应检查假设，而不要预期结果相等：本地 PSR 是 Mertens 的独立同分布、非正态结果，库还使用了滞后 1 阶的依赖性。
local_psr = probabilistic_sharpe_ratio(
    spy_inference["observed_sr_iid"],
    0,
    spy_inference["n_observations"],
    skewness=spy_inference["skewness"],
    kurtosis=spy_inference["kurtosis"],
)
pl.DataFrame(
    {
        "method": ["Local Mertens", "ml4t-diagnostic"],
        "dependence_model": ["IID", "AR(1)"],
        "probability_sr_above_zero": [local_psr["psr"], spy_result.probability],
        "one_sided_p_value": [local_psr["p_value"], spy_result.p_value],
    }
)

# %%
# --- 使用库计算 DSR（多策略，K=30）---
strategy_arrays = [strategy_returns[name].values for name in strategy_returns]
dsr_result = lib_dsr(strategy_arrays, frequency="daily")

# 库返回单期的预期最大值与折减夏普比率。要与最佳夏普比率比较，先将两者年化。
annualizer = np.sqrt(252)
# 显示文字：=== 库计算的 DSR：30 个模拟策略 ===
print("=== Library DSR: 30 Simulated Strategies ===")
# 显示文字：最佳夏普比率（年化）：`{dsr_result.sharpe_ratio_annualized:.3f}`
print(f"  Best Sharpe (annualized):             {dsr_result.sharpe_ratio_annualized:.3f}")
# 显示文字：DSR 概率：`{dsr_result.probability:.1%}`
print(f"  DSR probability:                      {dsr_result.probability:.1%}")
# 显示文字：纯噪声导致的预期最大值（年化）：`{dsr_result.expected_max_sharpe * annualizer:.3f}`
print(f"  Expected max from noise (annualized): {dsr_result.expected_max_sharpe * annualizer:.3f}")
# 显示文字：折减夏普比率（年化）：`{dsr_result.deflated_sharpe * annualizer:.3f}`
print(f"  Deflated Sharpe (annualized):         {dsr_result.deflated_sharpe * annualizer:.3f}")
print(f"  Significant (95%):                    {dsr_result.is_significant}")

# %%
# --- 使用库计算 MinTRL ---
mintrl_result = compute_min_trl(
    returns=best_returns.values,
    target_sharpe=0.5 / np.sqrt(252),  # 将年化 0.5 换算为日度值
    frequency="daily",
)

# 显示文字：=== 库计算的 MinTRL ===
print("=== Library MinTRL ===")
# 显示文字：观测夏普比率：`{mintrl_result.observed_sharpe * np.sqrt(252):.3f}`（年化）
print(f"  Observed Sharpe: {mintrl_result.observed_sharpe * np.sqrt(252):.3f} (annualized)")
# 显示文字：基准夏普比率：0.5（年化）
print("  Benchmark Sharpe: 0.5 (annualized)")
# 显示文字：MinTRL：`{mintrl_result.min_trl_years:.1f}` 年（`{mintrl_result.min_trl}` 天）
print(f"  MinTRL: {mintrl_result.min_trl_years:.1f} years ({mintrl_result.min_trl} days)")
# 显示文字：库会自动处理频率换算、自相关
print("\nThe library handles frequency conversion, autocorrelation,")
# 显示文字：以及高阶矩。DSR 与 RAS 见 NB12/NB13。
print("and higher moments automatically. See NB12/NB13 for DSR + RAS.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **报告区间。** 用一年日度数据估计年化夏普比率，标准误约为一。脱离样本长度的夏普比率无法解读；即便给出样本长度，许多夏普比率在统计上仍无法与零区分。
# 2. **在收集数据前算出所需历史长度。** 输入目标夏普比率，规划公式会给出要以相当概率检出它所需的记录长度。应先做这一步。如果目标需要十年数据才能检出，那就值得重新寻找更强的效应，而不是直接把目标当作可行的研究计划。
# 3. **使用样本自身的分布形状。** 偏度与峰度直接进入夏普比率的方差。对厚尾收益假定正态会低估不确定性，使策略显得比实际更可靠。
# 4. **原理正确的校正，在实际样本上也可能难以使用。** 收益有依赖性时，考虑自相关的年化方法是正确的估计方法；但就本例的样本长度而言，其乘数的年际波动甚至大于校正本身的幅度。在根据调整改变决策前，应先检查它是否稳定。
# 5. **单策略统计量看不到搜索过程。** 第 6 节清单里对入选策略的每项计算都正确，结论却有误，因为没有一项输入说明该序列是三十项策略中的最大者。要让这些统计量足以回应研究问题，就要报告试过多少个候选策略。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 这里的方差公式是渐近公式。在这里展示的最短样本上，它们本身只是近似，所得区间偏乐观。
# - 自相关校正在 Newey-West 选定的滞后阶数处截断，相当于假定更高各阶自相关严格为零。这是一个假设，未经实际测量。
# - 搜索实验生成的是相互独立的策略。实际候选策略通常相关，独立试验的有效次数因而少于候选数；折减夏普比率要估计的就包括这个量。
# - 本例没有检验收益序列是否平稳。如果策略优势在样本中途已经衰减，仍可能得到不错的夏普比率，却得到没有意义的区间。
#
# <a id="further-reading"></a>
#
# ## 延伸阅读
#
# - [López de Prado 等（2025），《如何使用夏普比率》（“How to Use the Sharpe Ratio”）](https://www.adialab.ae/research-series/how-to-use-the-sharpe-ratio)
# - [GitHub：zoonek/2025-sharpe-ratio](https://github.com/zoonek/2025-sharpe-ratio)
# - [Bailey 与 López de Prado（2014），《折减夏普比率》（“The Deflated Sharpe Ratio”）](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)
# - [Lo（2002），《夏普比率的统计性质》（“The Statistics of Sharpe Ratios”）](https://www.jstor.org/stable/4480291)
