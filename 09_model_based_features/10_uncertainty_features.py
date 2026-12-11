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
# <a id="uncertainty-features"></a>
#
# # 不确定性特征
#
# **第 9 章｜第 9.4 节**
#
# **Docker 镜像**：`ml4t`
#
# 本章此前的每个模型都会给出一个估计值。如果还能说明对这个估计有多大把握，模型实际上就提供了两个特征，而第二个往往更有用。模型很有信心的信号和几乎在猜测的信号，不宜采用相同仓位。只有第二个特征能帮助区分它们。
#
# **学习目标**
#
# - 拟合能给出估计量分布的波动率模型，提取这个分布的宽度作为一列。
# - 随样本向前重估，使后验分布只依赖当时可得数据，并说明每次拟合都要数分钟时，要为此付出什么代价。
# - 用诊断量检验后验采样器是否真正收敛，并识别用来判断的两项主要指标。
# - 将预测区间转换成特征，辨别该区间何时反映数据的变化，何时只反映模型自身的设定。
#
# **对应书中内容**
#
# 第 9 章第 9.4 节（不确定性特征）。
#
# **先修知识**
#
# `08_garch_volatility` 介绍给出点估计的波动率模型以及向前滤波方法；本篇受计算成本所限，只能近似后一构造。作为预测目标的 Garman-Klass 估计量见 `09_har_rough_volatility`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 不确定性特征：将后验分布宽度和预测区间构造成列。
"""Uncertainty features - posterior widths and forecast intervals as columns."""

import logging
import warnings
from datetime import datetime

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from ml4t.diagnostic.logging import LogLevel, configure_logging
from ml4t.engineer.features.volatility import garman_klass_volatility
from statsforecast import StatsForecast
from statsforecast.models import ARIMA, AutoARIMA
from statsmodels.tools.sm_exceptions import InterpolationWarning

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# KPSS 的 p 值从已发表表格查得，超出边界即截在表格两端。返回值本身已体现这一点，下文也会解读。
warnings.filterwarnings(
    "ignore",
    message="The test statistic is outside of the range of p-values",
    category=InterpolationWarning,
)
configure_logging(LogLevel.WARNING)  # 诊断库以 INFO 级别记录每次检验
# 线搜索只是优化器的一步，其未收敛并不直接评价后验。每次拟合会重复数千次这类消息。此处只按名称屏蔽这两种消息，仍显示溢出、除零与无效值。
warnings.filterwarnings(
    "ignore", message="The line search algorithm did not converge", category=RuntimeWarning
)
warnings.filterwarnings(
    "ignore",
    message="Rounding errors prevent the line search from converging",
    category=RuntimeWarning,
)
# PyTensor 在导入时会提示是否找到 BLAS 库。它只反映机器环境，每次运行都会重复，与模型无关。
warnings.filterwarnings("ignore", message="PyTensor could not link to a BLAS", category=UserWarning)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
N_DRAWS = 1000
N_TUNE = 2000
N_CHAINS = 2
REFIT_INTERVAL = 63  # 两次重估相隔的交易日数，约一个季度
TRAIN_DAYS = 252  # 每次拟合读取的交易日数，约一年
ARIMA_WINDOW = 252
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 使用 SPY 日线，收益按百分比计，后半部分用 Garman-Klass 波动率做预测目标。`09_har_rough_volatility` 比较了它与其他估计量。本例选用它，是因为它利用整根日线的信息。

# %%
SESSIONS_PER_YEAR = 252
VOLATILITY_WINDOW = 21

spy = (
    load_etfs(symbols=["SPY"])
    .select(["timestamp", "open", "high", "low", "close"])
    .filter(pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d").date())
    .filter(pl.col("timestamp") <= datetime.strptime(END_DATE, "%Y-%m-%d").date())
    .sort("timestamp")
    .with_columns(
        returns=pl.col("close").pct_change() * 100,
        volatility=garman_klass_volatility(
            "open", "high", "low", "close", period=VOLATILITY_WINDOW
        ),
    )
    .drop_nulls()
)

frame = spy.to_pandas().set_index("timestamp")
returns = frame["returns"]
realized_volatility = frame["volatility"]

# 显示文字：SPY：`{len(frame):,}` 个交易日，`{frame.index.min().date()}` 至 `{frame.index.max().date()}`
print(f"SPY: {len(frame):,} sessions, {frame.index.min().date()} to {frame.index.max().date()}")
# 显示文字：日收益：均值 `{returns.mean():.4f}`%，标准差 `{returns.std():.4f}`
print(f"Daily return: mean {returns.mean():.4f} percent, standard deviation {returns.std():.4f}")
# 显示文字：`{VOLATILITY_WINDOW}` 个交易日的 Garman-Klass 波动率：均值 `{realized_volatility.mean():.4f}`
print(
    f"Garman-Klass volatility over {VOLATILITY_WINDOW} sessions: mean {realized_volatility.mean():.4f}"
)

# %% [markdown]
# <a id="what-an-uncertainty-feature-is"></a>
#
# ## 什么是不确定性特征？
#
# 对模型输出的任意统计量，最大似然估计通常给一个数，后验采样则给出一个分布。分布的宽度提供第二个量，它随时间变化的原因可能与点估计完全不同。以一百个交易日和一千个交易日估出的夏普比率，即便数值相同，其可信程度也可截然不同。
#
# 下方是最简单的例子。这里只算出一个全样本夏普比率，没有任何伴随信息说明它可能离真值有多远。第 17 章会完整讨论贝叶斯版本。本篇则将同一思路用于随时间变动的波动率，因此收益更明显。

# %%
sharpe = returns.mean() / returns.std() * np.sqrt(SESSIONS_PER_YEAR)
# 显示文字：全样本夏普比率：`{sharpe:.3f}`
print(f"Sharpe ratio over the whole sample: {sharpe:.3f}")
# 显示文字：用于计算的交易日数：`{len(returns):,}`
print(f"Sessions it was computed from: {len(returns):,}")

# %% [markdown]
# <a id="a-volatility-model-that-returns-a-distribution"></a>
#
# ## 一个能输出分布的波动率模型
#
# **随机波动率**模型将对数波动率视为无法直接观测、遵循自身自回归过程的序列，并将收益视为按该隐藏序列所定尺度抽出的样本：
#
# $$\log \sigma_t = \mu_h + \phi\,(\log \sigma_{t-1} - \mu_h) + \sigma_\eta\,\eta_t$$
#
# 它与 GARCH 的区别在于什么量被当成未知。GARCH 认为方差是过去收益的确定性函数，因此给定参数后只有一条方差路径。随机波动率则允许方差有自己的噪声，即使已知参数，路径仍不确定。拟合后每个交易日得到的是分布而非单值。
#
# 模型主要涉及三个参数。$\phi$ 是波动率持续性，$\sigma_\eta$ 是波动率过程本身的变动幅度，观测分布则选用 Student-t，并估计自由度 $\nu$。若 $\nu$ 较小，表示收益具有正态分布无法再现的厚尾；很大则表示正态近似可能足够。


# %%
def fit_stochastic_volatility(observations: np.ndarray):
    # 中文说明
    # 对自回归随机波动率模型的后验进行抽样。
    """Sample the posterior of an autoregressive stochastic volatility model."""
    with pm.Model():
        mu_h = pm.Normal("mu_h", mu=0, sigma=5)
        phi = pm.Uniform("phi", lower=0, upper=1)
        sigma_eta = pm.Exponential("sigma_eta", lam=2)
        nu = pm.Deterministic("nu", pm.Gamma("nu_minus_two", alpha=2, beta=0.1) + 2)

        centered = pm.AR(
            "centered",
            rho=[phi],
            sigma=sigma_eta,
            init_dist=pm.Normal.dist(0, 1),
            shape=len(observations),
        )
        volatility = pm.Deterministic("volatility", pm.math.exp((centered + mu_h) / 2))
        pm.StudentT("observed_returns", nu=nu, mu=0, sigma=volatility, observed=observations)

        return pm.sample(
            N_DRAWS,
            tune=N_TUNE,
            chains=N_CHAINS,
            cores=1,
            progressbar=False,
            random_seed=SEED,
            target_accept=0.99,
        )


# %% [markdown]
# <a id="refitting-forward-and-what-it-costs"></a>
#
# ## 逐期重估及其成本
#
# 每次拟合都要数分钟，后文的设计因而受到实际约束。本例按季用此前一年的收益重新拟合。每次拟合可提取两类特征。
#
# **参数**本来就是每次拟合各产生一个数。波动率的持续性及其自身变动幅度描述整段窗口，因此在两次重估之间持有固定值并不会损失本应逐日更新的信息。
#
# **水平**则不同。此处取训练窗口最后一个交易日的后验，它只以截至当时的观测为条件，属于符合历史时点要求的滤波量。但若整整一个季度都沿用，到季末它描述的仍是三个月前的交易日，已称不上当前波动率估计。对参数列可以照此使用；对水平，可参考 `08_garch_volatility` 用低成本递推在重估间隔内向前滤波。要让本随机波动率模型做到同一件事，标准方法是粒子滤波，超出本篇范围。

# %%
forecast_start = len(returns) - TRAIN_DAYS
refit_points = list(range(forecast_start, len(returns), REFIT_INTERVAL))

# 显示文字：重估 `{len(refit_points)}` 次，每 `{REFIT_INTERVAL}` 个交易日一次
print(f"Refits: {len(refit_points)}, one every {REFIT_INTERVAL} sessions")
# 显示文字：每次读取此前 `{TRAIN_DAYS}` 个交易日
print(f"Each reads the preceding {TRAIN_DAYS} sessions")
# 显示文字：覆盖交易日数：`{len(returns) - forecast_start}`
print(f"Sessions covered: {len(returns) - forecast_start}")

# %%
posterior_rows = []
traces = []

for index, cut in enumerate(refit_points, start=1):
    training = returns.iloc[max(0, cut - TRAIN_DAYS) : cut].to_numpy()
    trace = fit_stochastic_volatility(training)
    traces.append(trace)

    final_volatility = trace.posterior["volatility"].values[:, :, -1].flatten()
    features = {
        "posterior_mean": float(final_volatility.mean()),
        "posterior_std": float(final_volatility.std()),
        "interval_width": float(np.diff(np.percentile(final_volatility, [2.5, 97.5]))[0]),
        "vol_of_vol": float(trace.posterior["sigma_eta"].values.mean()),
        "persistence": float(trace.posterior["phi"].values.mean()),
        "tail_parameter": float(trace.posterior["nu"].values.mean()),
        "divergences": int(trace.sample_stats["diverging"].values.sum()),
    }
    for stamp in returns.index[cut : min(cut + REFIT_INTERVAL, len(returns))]:
        posterior_rows.append({"timestamp": stamp, "refit": index, **features})

posteriors = pd.DataFrame(posterior_rows).set_index("timestamp")
per_refit = posteriors.groupby("refit").first()
display(per_refit)

# %% [markdown]
# <a id="did-the-sampler-converge"></a>
#
# ## 采样器是否收敛？
#
# 只有采样器充分探索了后验分布，后验才值得解读。可以通过三个数来判断。**发散次数**记录采样器未能顺利走完的步数，上文已给出计数。哪怕只出现一次，也应视为警示。$\hat{R}$ 比较链间方差与链内方差，其值应等于或非常接近一。**有效样本量**表示这些彼此相关的抽样相当于多少次独立抽样。要稳定估计后验均值，通常至少需要数百个有效样本。
#
# 这个模型给采样器带来的困难源于模型结构，并非调参问题。仅凭数据无法分别识别持续性、波动率的波动率和隐藏路径，因此后验分布中有一条狭窄弯曲的区域，采样器必须沿着它探索。与那些可由收益率直接确定的参数相比，预计这两个参数的有效样本量会更低。

# %%
R_HAT_CEILING = 1.01
EFFECTIVE_SAMPLE_FLOOR = 200
DIAGNOSTIC_PARAMETERS = ["phi", "sigma_eta", "mu_h", "nu"]

diagnostics = (
    pd.concat(
        az.summary(trace, var_names=DIAGNOSTIC_PARAMETERS)[
            ["mean", "sd", "r_hat", "ess_bulk", "mcse_mean"]
        ]
        .rename_axis("parameter")
        .assign(refit=index)
        for index, trace in enumerate(traces, start=1)
    )
    .set_index("refit", append=True)
    .reorder_levels(["refit", "parameter"])
    .sort_index()
)
display(diagnostics)

# 显示文字：参数拟合总数：`{len(diagnostics)}`
print(f"Parameter fits in total: {len(diagnostics)}")
# 显示文字：超过 r_hat 上限的数量：`{(diagnostics['r_hat'] > R_HAT_CEILING).sum()}`
print(f"Above the r_hat ceiling: {(diagnostics['r_hat'] > R_HAT_CEILING).sum()}")
# 显示文字：低于有效样本量下限的数量：`{(diagnostics['ess_bulk'] < EFFECTIVE_SAMPLE_FLOOR).sum()}`
print(
    f"Below the effective sample floor: {(diagnostics['ess_bulk'] < EFFECTIVE_SAMPLE_FLOOR).sum()}"
)
# 显示文字：最严重一次重估的发散数：`{posteriors['divergences'].max()}`
print(f"Divergences in the worst refit: {posteriors['divergences'].max()}")

# %% [markdown]
# <a id="whether-the-sampler-noise-is-large-enough-to-matter"></a>
#
# ## 采样噪声大到值得担心吗？
#
# 其中两个参数要用作特征，因此诊断失败并非纯理论问题，它决定相应的列是否有信息。可并列看两个量。**蒙特卡洛标准误**表示仅因抽取次数有限，单次拟合的后验均值可能偏离采样器试图估计的均值多少。它随重估改变，所以上面逐次报告。**跨重估的离散程度**是特征在不同季度之间实际变化多少，即模型会读取的变化。
#
# 将最大的采样误差与这种离散程度并列，能判断采样误差是否大到有实际影响，却不能据此将总变化拆成信号和噪声。每次拟合有自己的误差，而且诊断失败时，其误差估计本身也不可靠。

# %%
FEATURE_PARAMETERS = {"phi": "persistence", "sigma_eta": "vol_of_vol"}


def sampling_error_row(name: str, column: str) -> dict:
    # 中文说明
    # 对比噪声最高一次拟合的蒙特卡洛标准误与全部拟合间的离散程度。
    """The Monte Carlo error of the noisiest fit against the spread across all of them."""
    errors = diagnostics.xs(name, level="parameter")["mcse_mean"]
    spread = per_refit[column].std()
    return {
        "parameter": column,
        "smallest Monte Carlo error across refits": errors.min(),
        "largest Monte Carlo error across refits": errors.max(),
        "spread across refits": spread,
        "ratio of the largest error to the spread": errors.max() / spread,
    }


display(
    pd.DataFrame([sampling_error_row(name, column) for name, column in FEATURE_PARAMETERS.items()])
)

# %% [markdown]
# 将任一参数用作特征前先看最后一列。如果比值相对于一已不可忽略，仅采样误差就能让该列的变动接近季度间的实际变化，在这一级别上季度路径不可靠。这个比值不等于路径中采样误差所占比例；要确定后者，需增加抽样次数重跑，并观察跨期离散程度是否稳定。若想再把误差压低若干倍，所需抽样数按该倍数的平方增长。
#
# 这是模型的性质，值得了解哪些模型会有此问题。似然若有狭窄弯曲的高密度区域，无论以何种方式采样，要探索充分通常都需大量抽样。常见对策包括对潜在路径作非中心化参数化、延长采样链，或用专为状态空间模型设计的采样器。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

covered = posteriors.index
ax = axes[0]
# 显示文字：收益率
ax.plot(
    covered, returns.loc[covered], linewidth=0.5, alpha=0.7, color=COLORS["neutral"], label="Return"
)
# 显示文字：向前沿用的后验平均尺度的两倍
ax.fill_between(
    covered,
    -2 * posteriors["posterior_mean"],
    2 * posteriors["posterior_mean"],
    alpha=0.2,
    color=COLORS["blue"],
    label="Twice the carried-forward posterior mean scale",
)
ax.set_ylabel("Percent")
# 显示文字：收益率与模型为其给出的两倍尺度带
ax.set_title("Returns against twice the scale the model carries for them")
ax.legend(fontsize=7)

ax = axes[1]
# 显示文字：后验均值
ax.plot(
    covered,
    posteriors["posterior_mean"],
    linewidth=1.4,
    drawstyle="steps-post",
    color=COLORS["blue"],
    label="Posterior mean",
)
# 显示文字：可信区间宽度
ax.fill_between(
    covered,
    posteriors["posterior_mean"] - posteriors["interval_width"] / 2,
    posteriors["posterior_mean"] + posteriors["interval_width"] / 2,
    step="post",
    alpha=0.3,
    color=COLORS["blue"],
    label="Credible interval width",
)
for cut in refit_points:
    ax.axvline(returns.index[cut], color=COLORS["recede"], linestyle=":", linewidth=0.6)
# 显示文字：每交易日百分比
ax.set_ylabel("Percent per session")
ax.set_xlabel("Session")
# 显示文字：水平形成阶梯，每一级横跨一个季度
ax.set_title("The level is a step function, and each step is a quarter wide")
ax.legend(fontsize=7)

# 显示文字：按季重估能提供哪些信息？
fig.suptitle("What a quarterly refit can and cannot give you")
# 显示文字：两幅图覆盖样本最后一年。上图绘每日收益，并以两倍后验平均尺度画阴影带，边界只在重估日跳变，季度内不追随收益变化。下图以后验均值画阶梯线，旁边的阴影为可信区间，重估日用竖向点线标记。每一级的水平不同，区间宽度也会随之改变。
show_with_alt(
    fig,
    "Two stacked panels over the last year of the sample. The top draws daily returns "
    "against a shaded band at twice the posterior mean of the scale parameter, which steps "
    "to a new level at each refit and does not follow the returns within a quarter. The "
    "bottom draws the "
    "posterior mean as a step function with its credible interval shaded around it and "
    "dotted vertical lines at the refit dates; the steps differ in level and the interval "
    "differs in width between them.",
)

# %% [markdown]
# 下图直观呈现了上述限制。水平每季跳一次后不变，因而无法分辨季内哪些交易日波动较大。在该频率下仍能提供信息的是区间宽度相对水平的比值，以及参数在各次拟合之间如何改变。

# %%
posteriors["relative_width"] = posteriors["interval_width"] / posteriors["posterior_mean"]
display(
    per_refit.assign(relative_width=per_refit["interval_width"] / per_refit["posterior_mean"])[
        ["posterior_mean", "interval_width", "relative_width", "persistence", "vol_of_vol"]
    ]
)

# %% [markdown]
# <a id="the-parameter-posteriors"></a>
#
# ## 参数的后验分布
#
# 四幅直方图展示了在这个模型中，数据能把各参数确定到什么程度。后验分布窄，说明数据确定了该参数的取值。后验分布宽且横跨先验分布的大部分范围，说明数据对该参数提供的信息很少。此时若把后验均值当作参数估计，读出的其实是先验信息。

# %%
POSTERIOR_LABELS = {
    "phi": "Persistence of volatility",
    "sigma_eta": "Volatility of volatility",
    "mu_h": "Mean log-volatility",
    "nu": "Student-t degrees of freedom",
}

fig, axes = plt.subplots(1, len(POSTERIOR_LABELS), figsize=FIGSIZE["dashboard_2x3"])

for ax, (name, label) in zip(axes, POSTERIOR_LABELS.items()):
    samples = traces[-1].posterior[name].values.flatten()
    ax.hist(samples, bins=30, density=True, color=COLORS["blue"])
    ax.axvline(samples.mean(), color=COLORS["negative"], linestyle="--", linewidth=1)
    ax.set_xlabel(label, fontsize=7)
    ax.tick_params(labelsize=6)
# 显示文字：密度
axes[0].set_ylabel("Density")

# 显示文字：数据将各参数约束到了什么程度？
fig.suptitle("How much the data determined each parameter")
# 显示文字：最近一次拟合的四个参数各用一幅后验直方图，虚线表示均值。持续性和平均对数波动率相对集中，波动率的波动率更窄。Student-t 自由度却很分散并向右偏，覆盖较宽范围。
show_with_alt(
    fig,
    "Four histograms of the posterior draws from the most recent fit, one per parameter, "
    "each with a dashed line at its mean. The persistence and the mean log-volatility are "
    "concentrated; the volatility of volatility is narrower still; the Student-t degrees of "
    "freedom is broad and skewed to the right, spanning a wide range of values.",
)

# %% [markdown]
# 自由度后验尤其需要仔细阅读。其下界为二，上不封顶，数值很大时 Student-t 接近正态。宽广右尾表示数据无法排除正态分布，不能简单解读成尾部一定很厚。面对这种形状，参数均值也不是很好的单一摘要。

# %% [markdown]
# <a id="forecast-intervals-as-a-feature"></a>
#
# ## 将预测区间转为特征
#
# 本篇第二种不确定性来源成本更低，性质也不同。ARIMA 预测可附带预测区间；当模型未能良好解释近期数据时，区间可能变宽。每个交易日都可用很小成本得到，这与前面的采样模型形成相反的取舍。
#
# 在波动率的**对数**上拟合模型有两个原因。对数预测取指数后自然为正，符合波动率定义；且对数波动率模型的残差通常比直接拟合波动率更接近正态，较符合区间的构造假设。
#
# 反变换可精确计算，但要分清得到的是哪种量。若对数预测服从均值 $\mu$、标准差 $s$ 的正态分布，变回原尺度后 $e^{\mu}$ 是**中位数**，$e^{\mu + s^2/2}$ 才是均值。对数区间的两个端点分别取指数，在原始尺度上仍精确保持所标的覆盖概率。原尺度区间围绕中位数不对称，上侧比下侧宽，这符合波动率下限为零、没有上限的特点。

# %%
log_volatility = np.log(realized_volatility.clip(lower=1e-8))

stationarity = analyze_stationarity(log_volatility.dropna().to_numpy())
autocorrelation = analyze_autocorrelation(log_volatility.dropna().to_numpy())

display(stationarity.summary_df)
# 显示文字：综合判断：`{stationarity.consensus}`，一致程度 `{stationarity.agreement_score:.2f}`
print(f"Consensus: {stationarity.consensus}, agreement {stationarity.agreement_score:.2f}")
# 显示文字：相关图建议阶数：`{autocorrelation.suggested_arima_order}`
print(f"Order suggested from the correlogram: {autocorrelation.suggested_arima_order}")

# %% [markdown]
# 三项检验未达成一致，恰好指出了真正的不确定之处：是否以及如何差分。因此不单取某个检验的答案，改用第一个训练窗口上的信息准则选择阶数，此后固定，并在下方打印选定值。

# %%
NIXTLA_FREQUENCY = "B"
CONFIDENCE = 95
Z_SCORE = 1.959964

series = pd.DataFrame(
    {
        "unique_id": "SPY",
        "ds": log_volatility.dropna().index,
        "y": log_volatility.dropna().to_numpy(),
    }
)

selector = StatsForecast(models=[AutoARIMA(season_length=1)], freq=NIXTLA_FREQUENCY, n_jobs=1)
selector.fit(series.head(ARIMA_WINDOW))
p, q, _seasonal_p, _seasonal_q, _season, d, _seasonal_d = selector.fitted_[0, 0].model_["arma"]
# 显示文字：在前 `{ARIMA_WINDOW}` 个交易日选出的阶数：ARIMA(`{p}`, `{d}`, `{q}`)
print(f"Order selected on the first {ARIMA_WINDOW} sessions: ARIMA({p}, {d}, {q})")

# %%
rolling = StatsForecast(
    models=[ARIMA(order=(p, d, q), season_length=1)], freq=NIXTLA_FREQUENCY, n_jobs=1
).cross_validation(
    df=series, h=1, step_size=1, n_windows=len(series) - ARIMA_WINDOW, level=[CONFIDENCE]
)

forecasts = pd.DataFrame(
    {
        "timestamp": rolling["ds"].to_numpy(),
        # 在对数尺度上区间对称，因此其半宽除以相应 z 值可还原预测标准差。变回原尺度后，这一计算不再具有相同的标准差含义。
        "log_forecast_std": (
            rolling[f"ARIMA-hi-{CONFIDENCE}"].to_numpy()
            - rolling[f"ARIMA-lo-{CONFIDENCE}"].to_numpy()
        )
        / (2 * Z_SCORE),
        "median_forecast": np.exp(rolling["ARIMA"].to_numpy()),
        "lower": np.exp(rolling[f"ARIMA-lo-{CONFIDENCE}"].to_numpy()),
        "upper": np.exp(rolling[f"ARIMA-hi-{CONFIDENCE}"].to_numpy()),
        "actual": np.exp(rolling["y"].to_numpy()),
    }
).set_index("timestamp")

forecasts["interval_ratio"] = forecasts["upper"] / forecasts["lower"]
forecasts["interval_width"] = forecasts["upper"] - forecasts["lower"]

# 显示文字：一步预测数：`{len(forecasts):,}`
print(f"One-step forecasts: {len(forecasts):,}")
# 显示文字：所报区间的实际覆盖率：`{((forecasts['actual'] >= forecasts['lower']) & (forecasts['actual'] <= forecasts['upper'])).mean():.1%}`，名义覆盖率 `{CONFIDENCE}`%
print(
    "Coverage of the stated interval: "
    f"{((forecasts['actual'] >= forecasts['lower']) & (forecasts['actual'] <= forecasts['upper'])).mean():.1%}"
    f", against the {CONFIDENCE}% claimed"
)

# %% [markdown]
# 覆盖率是检验区间是否可信的关键，也是本节直接衡量不确定性估计好坏的一个数。覆盖明显高于名义值，说明区间太宽；低于名义值则太窄。无论哪种，区间宽度都未达到标签所承诺的含义。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
# 显示文字：`{CONFIDENCE}`% 区间
ax.fill_between(
    forecasts.index,
    forecasts["lower"],
    forecasts["upper"],
    alpha=0.25,
    color=COLORS["blue"],
    label=f"{CONFIDENCE} percent interval",
)
ax.plot(
    forecasts.index,
    forecasts["actual"],
    linewidth=0.5,
    alpha=0.7,
    color=COLORS["neutral"],
    label="Realized",
)
# 显示文字：预测中位数
ax.plot(
    forecasts.index,
    forecasts["median_forecast"],
    linewidth=0.8,
    color=COLORS["blue"],
    label="Median forecast",
)
# 显示文字：年化波动率
ax.set_ylabel("Annualized volatility")
# 显示文字：预测及区间，由对数尺度反变换
ax.set_title("Forecast and interval, back-transformed from the log scale")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(forecasts.index, forecasts["log_forecast_std"], linewidth=0.8, color=COLORS["amber"])
# 显示文字：对数点
ax.set_ylabel("Log points")
# 显示文字：在具有标准差含义的对数尺度上展示预测标准差
ax.set_title("Forecast standard deviation, on the scale where it is one")

ax = axes[2]
ax.plot(forecasts.index, forecasts["interval_ratio"], linewidth=0.8, color=COLORS["copper"])
# 显示文字：上界除以下界
ax.set_ylabel("Upper over lower")
ax.set_xlabel("Session")
# 显示文字：将区间表示为倍数：对数正态区间的自然表示
ax.set_title("The interval as a multiple, which is what a log-normal interval is")

# 显示文字：哪些不确定性在变，哪些几乎不变？
fig.suptitle("Uncertainty that moves, and uncertainty that does not")
# 显示文字：三幅图共用时间轴。上图将已实现波动率与预测中位数画在阴影区间内，波动率越高区间越宽。中图是对数尺度的预测标准差，在样本内逐渐下降，每次重估略有上跳，并未随波动率大起大落。下图是区间上界与下界之比，全程在较窄范围内。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top draws the realized volatility and "
    "the median forecast inside a shaded interval that widens where volatility is high. "
    "The middle draws the forecast standard deviation on the log scale, which drifts down "
    "across the sample with a small step up at each refit rather than rises "
    "and falls over the sample. The bottom draws the ratio of the interval's upper end to "
    "its lower end, which stays within a narrow band throughout.",
)

# %%
display(
    forecasts[["log_forecast_std", "interval_width", "interval_ratio"]]
    .describe()
    .loc[["mean", "std", "min", "max"]]
    .round(4)
)

# %% [markdown]
# 这三列没有提供三项独立的特征。对于对数正态区间，若 z 为给定置信水平对应的分位数，σ 为对数尺度上的预测标准差，上端点与下端点之比就是 exp(2zσ)。在置信水平固定时，这个比值只由 σ 决定，提供的信息与中图完全相同。原文接着将原尺度宽度写成“同一个量乘以水平”。**译注：** 按本例代码，若预测中位数为 m，上、下端点分别为 m·exp(zσ) 和 m·exp(−zσ)，宽度是两端之差 m·[exp(zσ) − exp(−zσ)]。因此宽度确实随水平 m 比例变化，但它的乘数和端点比不同；当 σ 几乎不变时，用宽度作“不确定性”特征，衡量到的主要是波动率水平。
#
# 描述统计表显示，端点比在全样本中的波动幅度与其均值相比很小，因为这个固定阶数模型的预测标准差几乎不变。**这个模型预测的不确定性接近常数。** 高波动期的区间较宽，主要是因为它所围绕的波动率水平更高；单凭原尺度的区间变宽，不能推断模型更没把握。直接使用这个宽度，得到的主要仍是波动率特征。
#
# 这个没有提供额外信息的结果，区分了本笔记本讨论的两种不确定性来源。上半部分的后验宽度会变化，因为新数据会改变我们对未知量的了解程度；固定阶数 ARIMA 的区间宽度则几乎完全随其中心水平而变化。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 含义 | 更新频率 |
# |---|---|---|
# | `persistence`、`vol_of_vol` | 波动率过程两个参数的后验均值 | 每次重估一个值，只在蒙特卡洛误差相对跨期离散程度较小时使用 |
# | `posterior_std`、`interval_width` | 滤波波动率的后验分布宽度 | 每次重估一个值 |
# | `relative_width` | 以后验宽度除以水平，使不同重估期可比 | 每次重估一个值 |
# | `log_forecast_std` | 对数尺度上的预测标准差 | 每个交易日 |
# | `median_forecast` | 反变换后的点预测 | 每个交易日 |
#
# 表中有意未列 `interval_ratio` 和原尺度的 `interval_width`。前者只取决于 `log_forecast_std`；后者是预测中位数乘以另一个同样只依赖该标准差的因子（见上一段译注）。与上述列一起提供给模型，都没有新增信息。
#
# 后验列符合历史时点要求。各值来自某个训练窗口最后一日的后验，而在各值生效的交易日之前，该窗口已经结束。水平列也满足同样的时点条件，但按上文所述会逐渐陈旧。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **得到点估计时，无须额外拟合就能得到第二项特征，即后验宽度。** 用采样法拟合的模型会为每个交易日生成一个分布，其宽度包含点估计无法给出的信息。
# 2. **成本决定重估频率，重估频率决定哪些特征仍然有用。** 单次拟合需要数分钟，因此模型按季重估。对于描述整个窗口的参数，这样做是合适的。对于描述单个交易日的水平，把同一个值沿用一季就失去了作用。
# 3. **先检查采样器是否收敛，再检查采样误差是否足以影响特征。** 发散次数、链间方差与链内方差之比以及有效样本量，反映了采样器是否充分探索了后验分布。要判断参数能否用作特征，还要把它的蒙特卡洛标准误与它在各次重估之间的变动幅度作比较。受这个模型的后验几何形状影响，恰好是原本可用作特征的那两个参数，在这两项数值上的表现都不理想。
# 4. **在对数尺度上，预测标准差具有标准差的含义；反变换后，区间中没有哪个量还可直接这样解释。** 应在估计所用的尺度上保留不确定性度量，只对区间端点取指数，即可精确地变换区间。
# 5. **检查不确定性特征是否发生变化。** 固定阶数模型的区间宽度随其中心水平变化，因此这个冠以不确定性之名的特征实际衡量的是波动率。检查覆盖率和区间端点比的离散程度，可以揭示这一点。
#
# **已知局限。** 一年内仅重估四次，不足以判断后验宽度在不同市场状态下如何变化。持续性和波动率的波动率这两个参数的有效样本量偏低，其后验均值带有不可忽略的蒙特卡洛误差。本篇报告了这项误差，未作校正。ARIMA 阶数仅在第一个窗口选择一次，并在整个样本期内固定。覆盖率检验仅针对一只证券，且使用相互重叠的窗口，因此只能确定覆盖水平，无法据此确定覆盖率的标准误。
#
# **上一篇**：`09_har_rough_volatility` 介绍本篇使用的波动率目标。
# **下一篇**：`11_hmm_regimes` 将推断对象从隐藏水平转为隐藏状态。
