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
# <a id="kalman-filters-for-financial-feature-extraction"></a>
#
# # 用卡尔曼滤波提取金融特征
#
# **第 9 章｜第 9.2 节**
#
# **Docker 镜像**：`ml4t`
#
# 移动平均用固定权重对过去一定数量的观测取平均，以回答「排除噪声，价格是多少」。**卡尔曼滤波**则明确描述价格如何变化、观测的噪声有多大，并据此决定对每个新观测信任多少。移动平均用一个窗口设定，滤波器用一套模型；每次获得新观测，估计值及其不确定性都会更新。
#
# **学习目标**
#
# - 写出价格序列的两部分模型，分别描述潜在水平及其变化速度怎样演变、观测价格含有多大噪声，并实现随着观测到来更新状态与不确定性的递推。
# - 将递推产生的四个量作为特征解读：估计水平、水平变化率、新观测的意外程度及估计的不确定性。
# - 用最大似然从数据拟合噪声参数，并随着样本向前推进重新拟合，使特征不会使用根据自身未来数据估出的设置。
# - 估计随时间可变的两资产对冲比率，并说明滤波器相较滚动回归有哪些不同。
#
# **对应书中内容**
#
# 第 9 章第 9.2 节（通过信号变换揭示潜在结构）。
#
# **先修知识**
#
# 矩阵乘法与求逆。平稳序列的含义见 `01_visual_diagnostics`；在模型设定正确时，下文的新息应是平稳的。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 卡尔曼滤波：用状态空间模型为交易系统提取特征。
"""Kalman Filters - state-space feature extraction for trading systems."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from scipy.optimize import minimize
from scipy.stats import linregress

from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "2018-01-01"
END_DATE = "2023-12-31"

# %% [markdown]
# <a id="the-series"></a>
#
# ## 示例序列
#
# 取六年的 SPY 日收盘价，配对示例另取同一时段的 QQQ。滤波作用在价格水平上，因为目标是从跳动的观测中估计缓慢移动的潜在水平。

# %%
etfs = load_etfs()

spy = (
    etfs.filter(pl.col("symbol") == "SPY")
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
)

prices = spy["close"].to_numpy()
sessions = spy["timestamp"].to_list()
# 显示文字：SPY：`{len(prices):,}` 个交易日（`{sessions[0]}` 至 `{sessions[-1]}`）
print(f"SPY: {len(prices):,} sessions ({sessions[0]} to {sessions[-1]})")

# %% [markdown]
# <a id="the-model"></a>
#
# ## 模型
#
# 滤波器要求指定两个关系：待估对象在没有观测时如何演化，以及实际观测与它有什么关系。
#
# **状态**是追踪的对象，本例含两部分：价格水平，以及该水平每个交易日的变化量。
#
# $$\mathbf{x}_t = [\text{level}_t, \; \text{slope}_t]^\top$$
#
# **状态转移**规定水平按当前斜率前进，斜率延续自身原值，两者另受噪声扰动。这是*局部线性趋势*模型：水平有漂移，漂移速度本身也会漂移。
#
# $$\mathbf{x}_t = \mathbf{F}\mathbf{x}_{t-1} + \mathbf{w}_t, \qquad
# \mathbf{F} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad
# \mathbf{w}_t \sim N(\mathbf{0}, \mathbf{Q})$$
#
# **观测方程**规定收盘价等于潜在水平加噪声。斜率无法直接观察，完全由水平的运动推断。
#
# $$y_t = \mathbf{H}\mathbf{x}_t + v_t, \qquad \mathbf{H} = [1, \; 0], \qquad
# v_t \sim N(0, R)$$
#
# $\mathbf{Q}$ 和 $R$ 是决定滤波表现的两组设定。$\mathbf{Q}$ 规定状态本身能变化多少，$R$ 规定观测有多大噪声。两者的相对大小决定行为：若 $R$ 大而 $\mathbf{Q}$ 小，表示观测很吵、状态稳定，估计就很少移动；反过来，观测近似真实水平，估计就会紧跟观测。

# %% [markdown]
# <a id="the-recursion"></a>
#
# ## 递推
#
# 每个交易日执行三步。
#
# **预测。** 按状态转移方程将上期的状态估计及其协方差向前推进一期。预测协方差中加入了 $\mathbf{Q}$，以计入这一步新增的不确定性。
#
# **计算新息。** **新息**是新观测中预测未能解释的部分，即 $y_t - \mathbf{H}\hat{\mathbf{x}}_{t|t-1}$。如果模型正确，新息就是不可预测的噪声，因此它既可用于诊断滤波器，也可作为特征。新息的绝对值越大，说明该交易日的观测越出乎模型预期。
#
# **更新。** **卡尔曼增益** $\mathbf{K}$ 决定用多大比例的新息修正估计。它反映状态不确定性与预测总不确定性的比值，因此状态估计越不确定，增益越大；观测噪声越大，增益越小。估计值的调整量等于增益乘以新息，协方差随之缩小。
#
# 函数还累计给定这些参数时各次观测的**对数似然**，这就是下一节要最大化的量。开头几项主要受刻意设得较大的初始协方差支配，噪声参数的影响较小，因此用 `burn_in` 舍去这几项。


# %%
def kalman_local_linear(
    prices: np.ndarray,
    observation_noise: float | np.ndarray,
    level_noise: float | np.ndarray,
    slope_noise: float | np.ndarray,
    burn_in: int = 0,
) -> dict:
    # 中文说明
    # 局部线性趋势滤波。噪声设定可以是标量，也可以是逐交易日的数组。
    """Local linear trend filter. Noise settings may be scalars or per-session arrays."""
    n = len(prices)
    obs_noise = np.broadcast_to(np.asarray(observation_noise, dtype=float), (n,))
    lvl_noise = np.broadcast_to(np.asarray(level_noise, dtype=float), (n,))
    slp_noise = np.broadcast_to(np.asarray(slope_noise, dtype=float), (n,))

    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    observation = np.array([[1.0, 0.0]])

    state = np.array([prices[0], 0.0])
    covariance = np.eye(2) * 10.0

    out = {name: np.zeros(n) for name in ("level", "slope", "innovation", "uncertainty")}
    log_likelihood = 0.0

    for t in range(n):
        state_pred = transition @ state
        cov_pred = transition @ covariance @ transition.T + np.diag([lvl_noise[t], slp_noise[t]])

        innovation = prices[t] - observation @ state_pred
        innovation_var = observation @ cov_pred @ observation.T + obs_noise[t]

        if t >= burn_in:
            log_likelihood += -0.5 * (
                np.log(2 * np.pi * innovation_var[0, 0]) + innovation[0] ** 2 / innovation_var[0, 0]
            )

        gain = cov_pred @ observation.T @ np.linalg.inv(innovation_var)
        state = state_pred + gain @ innovation
        covariance = (np.eye(2) - gain @ observation) @ cov_pred

        out["level"][t], out["slope"][t] = state
        out["innovation"][t] = innovation[0]
        out["uncertainty"][t] = covariance[0, 0]

    out["log_likelihood"] = log_likelihood
    return out


# %% [markdown]
# <a id="what-the-filter-produces"></a>
#
# ## 滤波器输出什么？
#
# 先用手选参数跑一次，刻意偏向平滑：令观测方差明显高于水平方差，使滤波器把每次收盘价视为含有较多噪声，缓慢修正估计。四幅图分别对应四项特征。

# %%
HAND_SET = {"observation_noise": 1.0, "level_noise": 0.01, "slope_noise": 0.001}
LIKELIHOOD_BURN_IN = 20  # 较宽的初始协方差占主导的交易日数

kf_hand = kalman_local_linear(prices, **HAND_SET, burn_in=LIKELIHOOD_BURN_IN)

# %%
fig, axes = plt.subplots(4, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
# 显示文字：收盘价
ax.plot(sessions, prices, linewidth=0.5, alpha=0.5, color=COLORS["neutral"], label="Close")
# 显示文字：估计水平
ax.plot(sessions, kf_hand["level"], linewidth=1, color=COLORS["blue"], label="Estimated level")
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：收盘价与估计水平
ax.set_title("Close and estimated level")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(sessions, kf_hand["slope"], linewidth=0.8, color=COLORS["amber"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：每个交易日的美元变化量
ax.set_ylabel("Dollars per session")
# 显示文字：斜率：水平移动得多快
ax.set_title("Slope: how fast the level is moving")

ax = axes[2]
ax.plot(sessions, kf_hand["innovation"], linewidth=0.5, alpha=0.8, color=COLORS["copper"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("US dollars")
# 显示文字：新息：各交易日的实际收盘价减去其预测值
ax.set_title("Innovation: what each close did that the prediction did not expect")

ax = axes[3]
ax.plot(sessions, kf_hand["uncertainty"], linewidth=0.8, color=COLORS["slate"])
# 显示文字：方差
ax.set_ylabel("Variance")
ax.set_xlabel("Session")
# 显示文字：见到足够多观测后，不确定性趋于稳定
ax.set_title("Uncertainty settles once the filter has seen enough")

# 显示文字：滤波一次生成四条序列
fig.suptitle("One pass of the filter produces four series")
# 显示文字：四幅图上下排列并共用时间轴。首幅用灰线绘 SPY 收盘价，叠加估计水平，在当前纵轴尺度下几乎重合。第二幅是斜率，围绕零变化，在 2022 年转负。第三幅是新息，形成围绕零的噪声带，2020 年初偏离最大。第四幅是水平方差，最初几个交易日急降，随后在其余样本期几乎不变。
show_with_alt(
    fig,
    "Four stacked panels sharing a time axis. The first draws the SPY close in grey with "
    "the estimated level over it; the two are indistinguishable at this vertical scale. "
    "The second is "
    "the slope, oscillating around zero and turning negative through 2022. The third is "
    "the innovation, a band of noise around zero with the widest excursions in early 2020. "
    "The fourth is the level variance, which falls steeply over the first few sessions and "
    "is then flat for the rest of the sample.",
)

# %% [markdown]
# 首图纵轴跨数百美元，而估计值与收盘价之间一直只差几美元，因此两线几乎重叠。参数控制的正是两线的间距；下一节直接量化，而不靠目测。
#
# 特别留意底图。初始协方差表达滤波器起初所知甚少，因此最早的估计不确定性高。几个交易日后它收敛并保持在固定水平。该水平由参数决定：当 $\mathbf{Q}$ 与 $R$ 固定时，协方差递推收敛到固定点，增益也随之收敛。此后它成为固定的线性滤波器，直到参数再次改变，不确定性特征都不再提供变化中的信息。

# %% [markdown]
# <a id="fitting-the-two-settings-instead-of-choosing-them"></a>
#
# ## 用数据拟合噪声参数
#
# 上图已体现手选参数的后果：观测噪声设为水平噪声的一百倍，使估计水平反应滞后。这是未经验证的 SPY 假设。**最大似然**改用数据进行估计。既然滤波器已能计算给定噪声方差时观测价格的似然，在这些方差上最大化似然就能选出最能解释数据的设定。
#
# 优化器搜索方差的对数，如此换算回来的方差总为正。这里只在**训练区间**拟合，原因是这些参数也是拟合结果，而下文关心的是它们在未参与拟合的数据上如何表现。

# %%
TRAIN_FRACTION = 0.6
train_end = int(len(prices) * TRAIN_FRACTION)
LOG_START = np.log([1.0, 0.01, 0.001])


def negative_log_likelihood(log_params: np.ndarray, series: np.ndarray) -> float:
    # 中文说明
    # 将滤波器的负对数似然写成噪声对数方差的函数。
    """The filter's log-likelihood, negated, as a function of the log noise variances."""
    result = kalman_local_linear(series, *np.exp(log_params), burn_in=LIKELIHOOD_BURN_IN)
    return -result["log_likelihood"]


fit = minimize(
    negative_log_likelihood,
    LOG_START,
    args=(prices[:train_end],),
    method="Nelder-Mead",
    options={"maxiter": 500},
)
fitted = np.exp(fit.x)

display(
    pd.DataFrame(
        [
            {
                "setting": "observation variance R",
                "hand set": HAND_SET["observation_noise"],
                "fitted": fitted[0],
            },
            {
                "setting": "level variance, Q",
                "hand set": HAND_SET["level_noise"],
                "fitted": fitted[1],
            },
            {
                "setting": "slope variance, Q",
                "hand set": HAND_SET["slope_noise"],
                "fitted": fitted[2],
            },
        ]
    )
)

# %% [markdown]
# 几个方差直接并列不易解释，更直观的是比较两套参数使滤波器怎样行动。估计水平到收盘价的美元差距，说明它更偏平滑还是跟踪；对数似然则说明数据更支持哪套参数。

# %%
behaviour = []
for label, params in [("hand set", tuple(HAND_SET.values())), ("fitted", tuple(fitted))]:
    run = kalman_local_linear(prices, *params, burn_in=LIKELIHOOD_BURN_IN)
    behaviour.append(
        {
            "settings": label,
            "mean gap to the close, dollars": np.abs(run["level"] - prices).mean(),
            "log-likelihood": run["log_likelihood"],
        }
    )
display(pd.DataFrame(behaviour))

# %% [markdown]
# 拟合明显削弱了平滑。无论从似然还是估计与收盘价的距离看，手选参数对 SPY 的误判方向一致：在日频下，收盘价近乎精确地观测到一个自身变化颇大的水平，也可以说该序列看起来接近随机游走。按这组参数滤波时，估计紧跟收盘价，斜率也更接近上个交易日的价格变化，而非数周趋势。
#
# 数据较能确定两种状态方差中至少有一个必须吸收这些波动，却难以分辨究竟是哪一个。水平可能因其自身噪声变化，也可能被有噪声的斜率带动；两者均未被直接观测。似然面沿这种替代关系近乎平坦，无界搜索从其他初值出发可能落在另一角落，却有近似的似然。因此下方逐期拟合改用有界优化器，以处理弱识别。

# %% [markdown]
# <a id="refitting-forward"></a>
#
# ## 滚动重估
#
# 在单一训练区间拟合，仍是把同一组数值用到它从未见过的后续多年。滚动重估使每一段使用其开始之前已结束的窗口估计参数。`REFIT_WINDOW` 是每次使用的历史长度，`REFIT_STEP` 是重估间隔；参数边界让优化器避开上面无界搜索走入的平坦角落。

# %%
REFIT_WINDOW = 504  # 每次拟合的交易日数，约两年
REFIT_STEP = 63  # 两次拟合间隔的交易日数，约一季
LOG_BOUNDS = [(-5, 5), (-5, 5), (-15, 5)]  # 对数方差；第三项允许更小的值

refits = []
for start in range(0, len(prices) - REFIT_WINDOW, REFIT_STEP):
    window = prices[start : start + REFIT_WINDOW]
    fit_window = minimize(
        negative_log_likelihood,
        LOG_START,
        args=(window,),
        method="L-BFGS-B",
        bounds=LOG_BOUNDS,
        options={"maxiter": 200},
    )
    obs, level, slope = np.exp(fit_window.x)
    refits.append(
        {
            "effective_from": sessions[start + REFIT_WINDOW],
            "observation_variance": obs,
            "level_variance": level,
            "slope_variance": slope,
            "level_over_observation": level / obs,
        }
    )

refit_df = pd.DataFrame(refits).set_index("effective_from")
display(refit_df.head())

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax = axes[0]
ax.plot(
    refit_df.index, refit_df["observation_variance"], linewidth=1, color=COLORS["blue"], label="R"
)
# 显示文字：水平分量的 Q
ax.plot(
    refit_df.index,
    refit_df["level_variance"],
    linewidth=1,
    color=COLORS["amber"],
    label="Q for the level",
)
ax.set_yscale("log")
# 显示文字：方差，对数刻度
ax.set_ylabel("Variance, log scale")
# 显示文字：两种方差均随窗口改变
ax.set_title("Both variances move with the window")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(refit_df.index, refit_df["level_over_observation"], linewidth=1, color=COLORS["copper"])
ax.axhline(1, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_yscale("log")
# 显示文字：比值，对数刻度
ax.set_ylabel("Ratio, log scale")
# 显示文字：参数开始生效的交易日
ax.set_xlabel("Session the settings take effect")
# 显示文字：线以上偏向跟踪，线以下偏向平滑
ax.set_title("Above the line the filter tracks; below it the filter smooths")

# 显示文字：每 `{REFIT_STEP}` 个交易日重估参数，每次用 `{REFIT_WINDOW}` 个交易日
fig.suptitle(f"Settings refitted every {REFIT_STEP} sessions, on {REFIT_WINDOW} sessions")
# 显示文字：两幅图上下排列，横轴为各次重估日期。上图以对数刻度绘出观测方差和水平方差：水平方差稳步上升，观测方差则在最后几个窗口降至下限。下图同样以对数刻度绘出两者的比值，并在 1 处画出参考虚线。比值始终高于这条虚线，末段上升了三个数量级。
show_with_alt(
    fig,
    "Two stacked panels over the refit dates. The top panel plots the observation variance "
    "and the level variance on a log scale: the level variance rises steadily while the "
    "observation variance falls away to a floor in the last few windows. The bottom panel "
    "plots their ratio, also on a log scale, against a dashed reference at one; it stays "
    "above the line throughout and climbs by three orders of magnitude at the end.",
)

# %% [markdown]
# 比值较容易解读：大于一时，相较模型推演，滤波器更相信观测，因而跟踪价格；小于一时更相信模型，因而平滑。样本期间比值变化了几个数量级，说明有必要重估。把同一组参数用于六年，就等于断定水平自身的波动与观测噪声的相对重要性一直不变，而图中显示它改变了。
#
# 后期窗口也体现了边界的作用。数一数有几次拟合的观测方差停在规定下限：这些窗口中似然本会推动它继续缩小，相当于模型认为收盘价无测量误差，滤波器直接复制即可。此时滤波器没有退化为恒等变换，全靠人为所设的边界，这属于建模选择。

# %%
at_lower_bound = np.isclose(np.log(refit_df["observation_variance"]), LOG_BOUNDS[0][0])
# 显示文字：观测方差达到下限的重估次数：共 `{len(refit_df)}` 次，其中 `{at_lower_bound.sum()}` 次触及下限
print(
    f"Refits with the observation variance on its lower bound: {at_lower_bound.sum()} of {len(refit_df)}"
)

# %% [markdown]
# <a id="features-from-settings-the-feature-did-not-see"></a>
#
# ## 使用特征日期之前拟合的参数
#
# 把最近一次拟合的参数向前沿用，再运行一次滤波，就能将各次重估转化为特征。每个交易日使用的参数都来自该日之前已关闭的窗口。首次拟合之前没有可用设置，后文会排除这段时期，以免用猜测参数生成数值。


# %%
def schedule_from_refits(refit_frame: pd.DataFrame, index: list, column: str) -> np.ndarray:
    # 中文说明
    # 每个交易日一个数值，沿用最近已生效的重估结果。
    """One value per session, held from the refit that most recently took effect."""
    series = pd.Series(refit_frame[column].to_numpy(), index=refit_frame.index)
    return series.reindex(pd.DatetimeIndex(index), method="ffill").to_numpy()


schedule = {
    name: schedule_from_refits(refit_df, sessions, column)
    for name, column in [
        ("observation_noise", "observation_variance"),
        ("level_noise", "level_variance"),
        ("slope_noise", "slope_variance"),
    ]
}
fitted_from = ~np.isnan(schedule["observation_noise"])
filled = {name: np.nan_to_num(values, nan=1.0) for name, values in schedule.items()}

kf_walk = kalman_local_linear(prices, **filled)
# 显示文字：使用事前拟合参数完成滤波的交易日：共 `{len(prices):,}` 个，其中 `{fitted_from.sum():,}` 个有效
print(
    f"Sessions filtered with settings fitted before them: {fitted_from.sum():,} of {len(prices):,}"
)

# %% [markdown]
# <a id="against-a-moving-average-and-a-rolling-regression"></a>
#
# ## 与移动平均及滚动回归比较
#
# 两个基准均采用固定的窗口设定。指数移动平均以固定衰减率平滑价格水平；滚动普通最小二乘回归对最近 `BASELINE_WINDOW` 个收盘价拟合直线，以斜率估计趋势。两者在各种市场中使用相同权重，也不会输出答案有多不确定。滤波器则按参数改变权重，而参数又随拟合窗口改变。
#
# 下图与稍后的评分都只覆盖已有重估结果的交易日，因为首次拟合前没有可用的参数。

# %%
BASELINE_WINDOW = 20

ema = pd.Series(prices).ewm(span=BASELINE_WINDOW, adjust=False).mean().to_numpy()

rolling_slope = np.full(len(prices), np.nan)
steps = np.arange(BASELINE_WINDOW)
for t in range(BASELINE_WINDOW, len(prices)):
    rolling_slope[t] = linregress(steps, prices[t - BASELINE_WINDOW : t]).slope

# %%
shown = np.where(fitted_from, 1.0, np.nan)  # 将尚无生效重估结果的交易日留空

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax = axes[0]
# 显示文字：滤波水平
ax.plot(
    sessions,
    (kf_walk["level"] - prices) * shown,
    linewidth=0.8,
    color=COLORS["blue"],
    label="Filter level",
)
# 显示文字：`{BASELINE_WINDOW}` 个交易日的 EMA
ax.plot(
    sessions,
    (ema - prices) * shown,
    linewidth=0.8,
    color=COLORS["amber"],
    alpha=0.8,
    label=f"{BASELINE_WINDOW}-session EMA",
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：与收盘价之差：衡量各估计的平滑程度
ax.set_title("Distance from the close: how much each estimate smooths")
ax.legend(fontsize=7)

ax = axes[1]
# 显示文字：滤波斜率
ax.plot(
    sessions,
    kf_walk["slope"] * shown / np.nanstd(kf_walk["slope"][fitted_from]),
    linewidth=0.8,
    color=COLORS["blue"],
    label="Filter slope",
)
# 显示文字：`{BASELINE_WINDOW}` 个交易日的 OLS 斜率
ax.plot(
    sessions,
    rolling_slope * shown / np.nanstd(rolling_slope[fitted_from]),
    linewidth=0.8,
    color=COLORS["amber"],
    alpha=0.8,
    label=f"{BASELINE_WINDOW}-session OLS slope",
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：标准差倍数
ax.set_ylabel("Standard deviations")
ax.set_xlabel("Session")
# 显示文字：两种趋势估计的平滑程度不同
ax.set_title("The two trend estimates are not equally smooth")
ax.legend(fontsize=7)

# 显示文字：自适应权重与固定权重的比较
fig.suptitle("Adaptive weights against fixed weights")
# 显示文字：两幅图覆盖参数重估已生效的交易日。上图绘出各水平估计与收盘价之差：滤波结果始终在零附近几美元内，移动平均向正负两侧偏离得更远，单次最大偏离出现在 2020 年初，连续的大幅偏离则出现在 2022 年。下图按标准差单位比较趋势估计：滚动回归斜率多次穿过零线，滤波斜率则平滑得多，会长时间维持同一符号。
show_with_alt(
    fig,
    "Two stacked panels covering the sessions the refits reach. The top plots how far each "
    "level estimate sits from the close: the filter stays within a few dollars of zero "
    "throughout while the moving average swings much further either side, its largest "
    "single excursion at the start of 2020 and its widest run of them through 2022. The "
    "bottom plots the two trend estimates in standard-deviation units: "
    "the rolling regression slope crosses zero repeatedly while the filter slope is much "
    "smoother and stays on one side for long stretches.",
)

# %% [markdown]
# <a id="do-they-predict-anything"></a>
#
# ## 它们能预测什么？
#
# **信息系数**是某个交易日读取的特征与随后若干交易日收益之间的相关系数。它衡量特征是否包含关于后续行情的信号，符号则给出方向。
#
# 只给使用事前拟合参数处理的交易日评分，前瞻收益是生成当时特征时还看不见的结果。

# %%
FORWARD_SESSIONS = 5

forward_return = np.full(len(prices), np.nan)
forward_return[:-FORWARD_SESSIONS] = (
    prices[FORWARD_SESSIONS:] - prices[:-FORWARD_SESSIONS]
) / prices[:-FORWARD_SESSIONS]

candidates = {
    "filter slope": kf_walk["slope"],
    "filter innovation": kf_walk["innovation"],
    f"{BASELINE_WINDOW}-session OLS slope": rolling_slope,
}

ic_rows = []
for name, feature in candidates.items():
    scored = fitted_from & ~np.isnan(feature) & ~np.isnan(forward_return)
    ic_rows.append(
        {
            "feature": name,
            "sessions scored": int(scored.sum()),
            "information coefficient": np.corrcoef(feature[scored], forward_return[scored])[0, 1],
        }
    )

display(pd.DataFrame(ic_rows))

# %% [markdown]
# 先看方向再看大小。信息系数为负，表示上升中的估计之后较常伴随价格下跌，指向短期反转。这与宽基指数在该期限上的预期符号相符。
#
# 无论符号还是大小都不等于显著性检验。相邻的五日收益窗口共享其中四天，参与评分的交易日远远不等于同样数量的独立观测。若按独立假设计算，标准误可能小上数倍。`01_visual_diagnostics` 的结尾也讨论了滚动平稳性列的相同问题，其重估窗口彼此重叠，数值同样有依赖。
#
# 信息系数大小容易引出一个已被前图否定的比较。有界拟合将几乎全部状态变动归到水平，留给斜率的极少，因此滤波斜率变化远慢于四周回归直线。上图一条反复改变符号，另一条可维持几个月。两个估计衡量的趋势期限不同，却一起对五个交易日的前瞻收益评分。无论谁领先，所比较的主要是期限。
#
# 若要比较估计方法，应先让期限可比。可以约束滤波参数，使水平估计的平滑程度与滚动窗口相当；也可让各个估计分别与自身所代表期限的前瞻收益比较。两种方案都须做比读取表格中的两个数更多的工作。

# %% [markdown]
# <a id="a-hedge-ratio-that-is-allowed-to-move"></a>
#
# ## 随时间变动的对冲比率
#
# 配对交易持有一种资产，同时以另一种资产的一定倍数作对冲。这个倍数就是**对冲比率**。固定窗口回归逼人作一个棘手选择：短窗口噪声大，长窗口反应慢，而无论怎样选，真实比率也未必固定。
#
# 同一套滤波方程换个解释即可估计它。状态变成两个回归系数，转移方程令它们按随机游走变化，观测方程的行向量中放入解释变量资产的价格，得到 $y_t = \beta_t x_t + \alpha_t + \varepsilon_t$，两个系数均可漂移。
#
# 两个参数控制行为。`DELTA` 通过 $\mathbf{Q} = \frac{\delta}{1-\delta}\mathbf{I}$ 规定每个交易日系数可以移动多少。本例取值使其单日变化很小，但一年可累积明显变动。`PAIR_OBS_VAR` 是以美元平方计的定价误差方差，从固定回归残差估计。该回归仅在开头的预热期内拟合，本节也不报告预热区间的结果。若从整段配对数据估计方差，未来价格就会通过增益进入每个较早的对冲比率。


# %%
def kalman_hedge_ratio(x: np.ndarray, y: np.ndarray, delta: float, obs_var: float) -> dict:
    # 中文说明
    # 以 *x* 解释 *y* 的时变回归，系数按随机游走演变。
    """Time-varying regression of *y* on *x* with random-walk coefficients."""
    n = len(x)
    state = np.array([0.0, 0.0])
    covariance = np.eye(2)
    drift = delta / (1 - delta) * np.eye(2)

    out = {name: np.zeros(n) for name in ("beta", "alpha", "innovation", "uncertainty")}
    for t in range(n):
        observation = np.array([[x[t], 1.0]])
        cov_pred = covariance + drift

        innovation = y[t] - (observation @ state)[0]
        innovation_var = (observation @ cov_pred @ observation.T)[0, 0] + obs_var

        gain = (cov_pred @ observation.T / innovation_var).flatten()
        state = state + gain * innovation
        covariance = (np.eye(2) - np.outer(gain, observation)) @ cov_pred

        out["beta"][t], out["alpha"][t] = state
        out["innovation"][t] = innovation
        out["uncertainty"][t] = covariance[0, 0]
    return out


# %%
PAIR_SYMBOL = "QQQ"
DELTA = 1e-3
HEDGE_WINDOW = 60  # 用于与滤波器比较的滚动回归窗口交易日数
HEDGE_BURN_IN = 252  # 用于设定观测方差的交易日数，该段不纳入结果报告

pair = (
    etfs.filter(pl.col("symbol") == PAIR_SYMBOL)
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .select(["timestamp", "close"])
    .rename({"close": "pair_close"})
)
paired = (
    spy.select(["timestamp", "close"]).join(pair, on="timestamp", how="inner").sort("timestamp")
)

spy_px = paired["close"].to_numpy()
pair_px = paired["pair_close"].to_numpy()
pair_sessions = paired["timestamp"].to_list()

# 观测方差取自一个固定回归的残差方差，此回归只在预热期拟合。如果从全段配对数据估计，就会把未来价格引入决定较早对冲比率的增益。
burn_in = slice(0, HEDGE_BURN_IN)
static = linregress(pair_px[burn_in], spy_px[burn_in])
PAIR_OBS_VAR = float(np.var(spy_px[burn_in] - (static.slope * pair_px[burn_in] + static.intercept)))

hedge = kalman_hedge_ratio(pair_px, spy_px, delta=DELTA, obs_var=PAIR_OBS_VAR)

rolling_hedge = np.full(len(spy_px), np.nan)
for t in range(HEDGE_WINDOW, len(spy_px)):
    rolling_hedge[t] = linregress(pair_px[t - HEDGE_WINDOW : t], spy_px[t - HEDGE_WINDOW : t]).slope

# 预热期为训练期，其中计算的结果都不展示，也不用于后续评价。
after_burn_in = np.where(np.arange(len(spy_px)) >= HEDGE_BURN_IN, 1.0, np.nan)

# 显示文字：用 `{HEDGE_BURN_IN}` 个交易日拟合的预热期回归斜率：`{static.slope:.3f}`
print(f"Burn-in regression slope, fitted on {HEDGE_BURN_IN} sessions: {static.slope:.3f}")
# 显示文字：按其残差设定的观测方差：`{PAIR_OBS_VAR:,.1f}` 美元平方
print(f"Observation variance set from its residual: {PAIR_OBS_VAR:,.1f} squared dollars")
# 显示文字：配对分析部分报告的交易日数：共 `{len(spy_px):,}` 个，报告 `{len(spy_px) - HEDGE_BURN_IN:,}` 个
print(f"Sessions the pair section reports: {len(spy_px) - HEDGE_BURN_IN:,} of {len(spy_px):,}")

# %% [markdown]
# 对冲后剩余的是价差，即一种资产的价格减去估计倍数乘以另一种资产的价格。上下带用**扩展窗口**标准差绘制，因此任一天的边界仅用该日及之前的数据计算。标成极端的价差，是相对于当时实际可见的历史而言。

# %%
spread = (spy_px - hedge["beta"] * pair_px - hedge["alpha"]) * after_burn_in
expanding_std = pd.Series(spread).expanding(min_periods=HEDGE_WINDOW).std().to_numpy()

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(
    pair_sessions, hedge["beta"] * after_burn_in, linewidth=1, color=COLORS["blue"], label="Filter"
)
# 显示文字：`{HEDGE_WINDOW}` 个交易日的回归
ax.plot(
    pair_sessions,
    rolling_hedge * after_burn_in,
    linewidth=1,
    linestyle="--",
    color=COLORS["amber"],
    alpha=0.8,
    label=f"{HEDGE_WINDOW}-session regression",
)
# 显示文字：对冲比率
ax.set_ylabel("Hedge ratio")
# 显示文字：SPY 对 `{PAIR_SYMBOL}`：两种让对冲比率随时间变化的方法
ax.set_title(f"SPY against {PAIR_SYMBOL}, two ways of letting the ratio move")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(pair_sessions, spread, linewidth=0.8, color=COLORS["blue"])
ax.plot(pair_sessions, 2 * expanding_std, linewidth=0.6, linestyle=":", color=COLORS["negative"])
ax.plot(pair_sessions, -2 * expanding_std, linewidth=0.6, linestyle=":", color=COLORS["negative"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：价差及上下两个扩展窗口标准差
ax.set_title("Spread, against two expanding standard deviations")

ax = axes[2]
ax.plot(
    pair_sessions,
    np.sqrt(hedge["uncertainty"]) * after_burn_in,
    linewidth=0.8,
    color=COLORS["slate"],
)
# 显示文字：标准差倍数
ax.set_ylabel("Standard deviations")
ax.set_xlabel("Session")
# 显示文字：对冲比率有多不确定？
ax.set_title("How uncertain the hedge ratio is")

# 显示文字：配对价格改变时，滤波器相应修订对冲比率
fig.suptitle("A hedge ratio the filter revises as the pair moves")
# 显示文字：三幅图覆盖预热结束后的交易日。上图比较滤波对冲比率与六十个交易日的滚动回归估计；两者均随样本漂移，滚动回归的摆幅大得多。中图以虚线标出残差价差正负两个扩展窗口标准差的边界，数月内趋稳。下图展示对冲比率估计的标准差，开始时快速收窄，2022 年再扩大，到样本末期最窄。
show_with_alt(
    fig,
    "Three stacked panels covering the sessions after the burn-in. The top compares the "
    "filter's hedge ratio with a sixty-session rolling regression estimate: both drift "
    "over the sample and the regression estimate swings far more widely. The middle draws "
    "the residual spread against dotted bands at plus and minus two expanding standard "
    "deviations, which settle within a few months. The bottom draws the standard deviation "
    "of the hedge-ratio estimate, which narrows sharply at first, widens again through "
    "2022, and is at its narrowest at the end of the sample.",
)

# %% [markdown]
# 两种估计的分歧有具体原因。大观测进入或退出窗口都会让滚动回归跳动，所以即便这对资产当前并无新变化，估计也可能改变。滤波器没有观测到期退出的窗口，只在新息显示旧比率无法解释新价格时调整。然而滤波仍要选响应速度，`DELTA` 起着类似窗口长度的作用，设定直接决定反应灵敏程度。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 含义 | 用途 |
# |---|---|---|
# | `level` | 价格的滤波水平 | 平滑强度随数据改变的价格 |
# | `slope` | 滤波所得变化率 | 不用固定窗口长度的趋势估计 |
# | `innovation` | 每日收盘价中预测未解释的部分 | 衡量当天的意外程度 |
# | `uncertainty` | 水平估计的方差 | 衡量其他三项有多可信 |
# | `beta` | 两种资产间的滤波对冲比率 | 确定持仓配比与相应价差 |
#
# 所有特征用的都是**滤波**：某日数值只用截至该日的观测。若改做平滑，就会读入未来观测来修订过去状态，虽能更准确地回顾历史，却不能作为过去那个交易日的特征。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **参数设定决定模型，两者的比值决定滤波器的行为。** 状态可变动的幅度与观测噪声的相对大小决定滤波器如何响应。在固定权重方法中，窗口长度起着相应的作用。
# 2. **通过最大似然拟合，模型参数就有了样本估计值。** 让窗口沿时间向前滚动并逐次拟合，可以避免估计时读到未来数据。在本样本中，拟合结果完全推翻了手动设参时的假设。
# 3. **没有窗口的斜率估计仍有时间尺度**，这个尺度由拟合所得的参数决定。如果不先统一时间尺度，将它与固定窗口的斜率估计作比较，比较的就是两个时间尺度。
# 4. **特征一律取滤波值，不取平滑值。** 这里每个量都只使用截至相应交易日的观测。平滑值能更准确地估计过去的状态，却不能用作当时的特征。
# 5. **时变对冲比率随配对资产的行情而调整。** 滚动回归估计还会因旧观测移出窗口而变动。
#
# **已知局限。** 局部线性趋势模型假设每个重新拟合窗口内的噪声服从正态分布且方差恒定，但新息图显示方差并不恒定。自然的修正方法是采用观测噪声随时间变化的滤波器，本章后面介绍的波动率模型估计的正是这种变化。这里的每个信息系数都是针对单一标的、单一预测期限计算的一个数值，没有置信区间。此外，参数固定时，不确定性特征会收敛为常数，因此只有跨次重新拟合时，这一特征的变化才携带信息。
#
# **下一步**：`05_spectral_features` 介绍如何按频率描述序列，`06_path_signatures` 介绍如何提取反映路径本身的特征，而非仅描述序列的水平。
