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
# <a id="regime-detection-with-hidden-markov-models"></a>
#
# # 用隐马尔可夫模型识别市场状态
#
# **第 9 章｜第 9.5 节**
#
# **Docker 镜像**：`ml4t`
#
# **市场状态**（regime）指市场在一段时期呈现某种行为，例如平静或承压、趋势运行或均值回归。它本身不能直接观测。状态模型利用可见数据，在少量隐藏状态中推断市场目前最可能处于哪一种，以及明天切换状态的可能性。
#
# 比模型形式更重要的是区分两种推断：一种只用截至该交易日已发生的事情，另一种利用完整样本。后者回顾历史往往更准确，却无法在当时使用。
#
# **学习目标**
#
# - 只用可见量构建两个状态指标，以它们作为估计型模型必须超越的基准。
# - 用小到可以手算核对的例子，演示怎样按观测逐一递推隐藏状态的概率。
# - 区分递推结果与全样本回看结果，并在真实数据上衡量差异。
# - 对收益数据拟合状态模型，处理估计时的三个常见问题，将结果构造成列。
#
# **对应书中内容**
#
# 第 9 章第 9.5 节（市场状态特征）。
#
# **先修知识**
#
# 平稳性见 `01_visual_diagnostics`。还需了解概率与矩阵乘法。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 用隐马尔可夫模型识别状态：滤波推断及由此生成的特征。
"""Regime detection with hidden Markov models - filtered inference and its features."""

import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from hmmlearn.hmm import GaussianHMM
from IPython.display import display
from ml4t.engineer.features.regime import (
    choppiness_index,
    fractal_efficiency,
    hurst_exponent,
    market_regime_classifier,
    trend_intensity_index,
)
from ml4t.engineer.logging import setup_logging
from scipy import stats
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from case_studies.utils.temporal import (
    filtered_state_probs,
    fit_hmm_kmeans_init,
    relabel_states,
    sort_states_by_variance,
)
from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 状态切换模型按位置索引，每次拟合都会提示传入的日期索引未声明固定频率。交易日原本就没有固定的自然日频率可声明。
warnings.filterwarnings("ignore", category=ValueWarning, module="statsmodels.tsa.base.tsa_model")
setup_logging(level=logging.ERROR)  # 指标库每次调用给出的耗时提示

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
N_INITS = 10
N_ITER = 200
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 使用 SPY 日线及三个派生序列：对数收益率、其滚动标准差、价格长期移动平均。模型读取前两项；第三项用于第 1 部分的其中一条规则。
#
# 即使只读收益率，高斯模型也能区分仅方差不同的状态，因为相同均值与不同方差仍对应不同分布。加入波动率列的理由，是它概括过去一个月，而非只描述单日。因此每日推断的状态能体现近期历史。
#
# 表中只保留三个派生量都有效的交易日，首行因此要在原始数据起点之后等待一个移动平均窗口。这些预热日是使用第 1 部分规则的代价：若均线缺失，某些比较会把「价格低于均线」记作假；若保留便会误报成这些天价格并未低于均线。

# %%
VOLATILITY_WINDOW = 21
TREND_WINDOW = 200  # 长期移动平均的交易日数，约十个月
SESSIONS_PER_YEAR = 252

spy = (
    load_etfs(symbols=["SPY"])
    .select(["timestamp", "open", "high", "low", "close", "volume"])
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
    .with_columns(
        returns=pl.col("close").log().diff() * 100,
        volatility=pl.col("close").log().diff().rolling_std(VOLATILITY_WINDOW)
        * 100
        * np.sqrt(SESSIONS_PER_YEAR),
        moving_average=pl.col("close").rolling_mean(TREND_WINDOW),
    )
    .drop_nulls()
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
)

frame = spy.to_pandas().set_index("timestamp")
frame.index = pd.DatetimeIndex(frame.index)

# 显示文字：SPY：`{len(frame):,}` 个交易日，`{frame.index.min().date()}` 至 `{frame.index.max().date()}`
print(f"SPY: {len(frame):,} sessions, {frame.index.min().date()} to {frame.index.max().date()}")
# 显示文字：存在派生量缺失的交易日数：`{int(frame.isna().sum().sum())}`
print(f"Sessions with a missing derived value: {int(frame.isna().sum().sum())}")

# %% [markdown]
# <a id="part-1-what-a-rule-can-do-without-estimating-anything"></a>
#
# # 第 1 部分：不估计参数，规则能做到什么？
#
# 下列两项指标都可手算，数据一到即可使用。它们是检验后文模型价值的基准：若估计型模型不比简单规则多提供什么，就不值得承担估计风险。先明确基准，后文才是比较。
#
# **波动率指数**超过某一水平，是经典的压力识别规则。指数衡量期权市场对近期波动率的预期，前瞻性来自观测价格，无须自行拟合。几十年来，二十左右常被当作平静与承压的经验分界。
#
# 价格与其自身**长期移动平均**的相对位置，是经典趋势规则。线上为上升趋势，线下为下降趋势，需选的只是窗口长度。

# %%
VOLATILITY_INDEX_THRESHOLD = 20  # 平静与承压的惯用分界

macro = load_macro().select(["timestamp", "vixcls"]).drop_nulls().rename({"vixcls": "vix"})
vix = macro.to_pandas().set_index("timestamp")
vix.index = pd.DatetimeIndex(vix.index)

frame = frame.join(vix, how="left").ffill()
frame["stressed_by_index"] = (frame["vix"] > VOLATILITY_INDEX_THRESHOLD).astype(int)
frame["below_average"] = (frame["close"] < frame["moving_average"]).astype(int)

# 显示文字：指数高于 `{VOLATILITY_INDEX_THRESHOLD}` 的交易日占比：`{frame['stressed_by_index'].mean():.1%}`
print(
    f"Sessions with the index above {VOLATILITY_INDEX_THRESHOLD}: {frame['stressed_by_index'].mean():.1%}"
)
# 显示文字：价格低于 `{TREND_WINDOW}` 个交易日均线的交易日占比：`{frame['below_average'].mean():.1%}`
print(f"Sessions below the {TREND_WINDOW}-session average: {frame['below_average'].mean():.1%}")
# 显示文字：两条规则同时触发的交易日占比：`{(frame['stressed_by_index'] & frame['below_average']).mean():.1%}`
print(
    f"Sessions flagged by both: {(frame['stressed_by_index'] & frame['below_average']).mean():.1%}"
)

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
# 显示文字：收盘价
ax.plot(frame.index, frame["close"], linewidth=0.7, color=COLORS["blue"], label="Close")
# 显示文字：`{TREND_WINDOW}` 个交易日均线
ax.plot(
    frame.index,
    frame["moving_average"],
    linewidth=1,
    color=COLORS["amber"],
    label=f"{TREND_WINDOW}-session average",
)
ax.fill_between(
    frame.index,
    frame["close"].min(),
    frame["close"].max(),
    where=frame["below_average"] == 1,
    alpha=0.12,
    color=COLORS["negative"],
)
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：价格与其长期均线，低于均线时加阴影
ax.set_title("Price against its own long average, shaded where it is below")
ax.legend(fontsize=7)

ax = axes[1]
ax.fill_between(frame.index, 0, frame["vix"], alpha=0.35, color=COLORS["amber"])
ax.axhline(VOLATILITY_INDEX_THRESHOLD, color=COLORS["negative"], linestyle="--", linewidth=0.7)
# 显示文字：指数水平
ax.set_ylabel("Index level")
# 显示文字：波动率指数与惯用阈值
ax.set_title("The volatility index against the conventional threshold")

ax = axes[2]
ax.fill_between(
    frame.index,
    0,
    frame["stressed_by_index"] + frame["below_average"],
    alpha=0.5,
    color=COLORS["copper"],
)
ax.set_yticks([0, 1, 2])
# 显示文字：已触发规则数
ax.set_ylabel("Rules firing")
ax.set_xlabel("Session")
# 显示文字：两条规则中有几条同时触发？
ax.set_title("How many of the two rules fire at once")

# 显示文字：两条无需拟合的规则，其判断有多常一致？
fig.suptitle("Two rules that need no fitting, and how often they agree")
# 显示文字：三幅图共用时间轴。上图绘出 SPY 收盘价与 200 日均线，标出低于均线的时期，主要集中于 2008、2020 和 2022 年前后。中图绘波动率指数与二十处的虚线，在相同时期指数也越过该线。下图以阶梯线记录触发规则数，在上述阶段达到二。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The upper panel draws the SPY close with "
    "its 200-session average and shades the periods below it, which cluster around 2008, "
    "2020 and 2022. The middle draws the volatility index against a dashed line at twenty, "
    "which it exceeds in the same periods. The bottom is a step series counting how many "
    "of the two rules fire, reaching two during the same episodes.",
)

# %% [markdown]
# <a id="part-2-inferring-a-state-you-cannot-see"></a>
#
# # 第 2 部分：推断看不见的状态
#
# **隐马尔可夫模型**包括少量隐藏状态、一张规定各状态相互切换概率的**转移矩阵**，以及说明各状态倾向生成什么观测的**发射分布**。我们看不到状态，只能观察一串数，模型要推断每个数最可能由哪种状态产生。
#
# **前向算法**逐个处理观测。先保留上一时点的各状态概率，通过转移矩阵推进，再乘以各状态下新观测的似然并重新归一化。每一步得到 $P(\text{state}_t \mid \text{observations up to } t)$，称为**滤波概率**，也是实时特征所需要的推断口径。
#
# 下例是已知参数的双状态模型产生的十次观测，足够小，可以读表手算核查。

# %%
N_STATES_TOY = 2
TOY_LENGTH = 10

transition = np.array([[0.95, 0.05], [0.10, 0.90]])  # 两个状态都倾向于延续自身
state_means = np.array([0.05, -0.10])  # 平静时略向上漂移，承压时略向下漂移
state_deviations = np.array([0.06, 0.08])  # 承压状态的波动也更大
initial = np.array([0.8, 0.2])


def sample_toy_path(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 一条隐藏状态路径及它依次发出的观测。
    """One path of hidden states and the observations they emitted."""
    states = np.zeros(TOY_LENGTH, dtype=int)
    observations = np.zeros(TOY_LENGTH)
    states[0] = rng.choice(N_STATES_TOY, p=initial)
    observations[0] = rng.normal(state_means[states[0]], state_deviations[states[0]])
    for step in range(1, TOY_LENGTH):
        states[step] = rng.choice(N_STATES_TOY, p=transition[states[step - 1]])
        observations[step] = rng.normal(state_means[states[step]], state_deviations[states[step]])
    return states, observations


# 一条从未切换状态的路径无法说明问题，所以在随机种子中选择首次产生两种状态的那个。使用局部随机生成器，避免影响笔记本的其他结果。
for toy_seed in range(500):
    true_states, observations = sample_toy_path(np.random.default_rng(toy_seed))
    if true_states.min() == 0 and true_states.max() == 1:
        break

# 显示文字：隐藏状态：`{true_states}`
print(f"Hidden states: {true_states}")
# 显示文字：观测值：`{np.round(observations, 4)}`
print(f"Observations:  {np.round(observations, 4)}")


# %% [markdown]
# 两行即可写出递推。初始状态分布先按各状态下首个观测的似然加权：
#
# $$\alpha_1(k) = \pi_k\, b_k(o_1)$$
#
# 然后逐步推进：
#
# $$\alpha_t(k) = b_k(o_t) \sum_{j} \alpha_{t-1}(j)\, A_{jk}$$
#
# 在所有状态间对 $\alpha_t$ 归一化，得到滤波概率。第 $t$ 步之后的任何数据都不进入这一步的计算。


# %%
def forward_algorithm(
    observations: np.ndarray,
    transition: np.ndarray,
    means: np.ndarray,
    deviations: np.ndarray,
    initial: np.ndarray,
) -> np.ndarray:
    # 中文说明
    # 滤波状态概率，每次观测一行。
    """Filtered state probabilities, one row per observation."""
    n_states = len(initial)
    alpha = np.zeros((len(observations), n_states))
    alpha[0] = initial * stats.norm.pdf(observations[0], means, deviations)
    for step in range(1, len(observations)):
        emission = stats.norm.pdf(observations[step], means, deviations)
        alpha[step] = emission * (alpha[step - 1] @ transition)
    return alpha / alpha.sum(axis=1, keepdims=True)


toy_filtered = forward_algorithm(observations, transition, state_means, state_deviations, initial)

display(
    pd.DataFrame(
        {
            "observation": np.round(observations, 4),
            "true state": true_states,
            "P(calm)": toy_filtered[:, 0].round(4),
            "P(stressed)": toy_filtered[:, 1].round(4),
            "most likely": toy_filtered.argmax(axis=1),
        }
    )
)
# 显示文字：概率最高的状态与真实状态一致的交易日占比：`{(toy_filtered.argmax(axis=1) == true_states).mean():.0%}`
print(
    f"Sessions where the most likely state is the true one: {(toy_filtered.argmax(axis=1) == true_states).mean():.0%}"
)

# %% [markdown]
# <a id="filtered-against-smoothed"></a>
#
# ## 对比滤波与平滑
#
# **平滑**概率 $P(\text{state}_t \mid \text{all observations})$ 回答的是另一个问题：已知最终发生的全部事情，市场在 $t$ 处于什么状态？它通常能更好地回顾过去，却不能作为当时特征，因为在 $t$，当作条件的未来观测尚未发生。
#
# 这一区别会实际影响回测。平滑概率可能在状态转换前就已上升，因为转换之后的观测反过来影响了此前状态的判断。如果用这列训练，模型就在用已知道事件发生的特征去「预测」该事件。

# %%
toy_hmm = GaussianHMM(n_components=N_STATES_TOY, covariance_type="diag", n_iter=1)
toy_hmm.startprob_ = initial
toy_hmm.transmat_ = transition
toy_hmm.means_ = state_means.reshape(-1, 1)
toy_hmm.covars_ = (state_deviations**2).reshape(-1, 1)

toy_smoothed = toy_hmm.predict_proba(observations.reshape(-1, 1))
toy_difference = toy_smoothed[:, 0] - toy_filtered[:, 0]

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

steps = np.arange(TOY_LENGTH)
ax = axes[0]
ax.plot(steps, toy_filtered[:, 0], marker="o", markersize=5, color=COLORS["blue"], label="Filtered")
ax.plot(
    steps,
    toy_smoothed[:, 0],
    marker="s",
    markersize=5,
    linestyle="--",
    color=COLORS["copper"],
    label="Smoothed",
)
ax.set_ylim(-0.05, 1.05)
ax.ticklabel_format(useOffset=False, axis="y")
# 显示文字：平静状态的概率
ax.set_ylabel("Probability of the calm state")
# 显示文字：同样十个观测，两种读法
ax.set_title("The same ten observations, read two ways")
ax.legend(fontsize=7)

ax = axes[1]
ax.bar(steps, toy_difference, color=COLORS["copper"])
ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
# 显示文字：平滑概率减滤波概率
ax.set_ylabel("Smoothed minus filtered")
ax.set_xlabel("Step")
# 显示文字：逐步观察未来信息额外带来多少变化
ax.set_title("What the future adds, step by step")

# 显示文字：平滑结果已经知道序列如何结束
fig.suptitle("The smoothed reading knows how the sequence ends")
# 显示文字：两幅图涵盖十个步骤。上图对照平静状态的滤波与平滑概率，大多数时候一致，转换附近则出现分歧，平滑序列已转向，滤波尚未转向。下图用柱表示两者之差，大多接近零，只有转换当时及稍前的几根柱较大。
show_with_alt(
    fig,
    "Two stacked panels over ten steps. The top plots the filtered and smoothed probability "
    "of the calm state; the two agree at most steps and separate around the transition, "
    "where the smoothed series has already moved and the filtered one has not. The bottom "
    "is a bar chart of the difference between them, near zero at most steps with a few "
    "large bars at and just before the transition.",
)

# %%
# 显示文字：十步的平均绝对差：`{np.abs(toy_difference).mean():.4f}`
print(f"Mean absolute difference across the ten steps: {np.abs(toy_difference).mean():.4f}")
# 显示文字：单步最大差：`{np.abs(toy_difference).max():.4f}`，出现在第 `{np.abs(toy_difference).argmax()}` 步
print(
    f"Largest at a single step: {np.abs(toy_difference).max():.4f}, at step {np.abs(toy_difference).argmax()}"
)

# %% [markdown]
# <a id="part-3-fitting-it-to-returns"></a>
#
# # 第 3 部分：用收益拟合模型
#
# 参数由数据估计、而非事前已知时，会遇到三个常见问题，各有相应处理办法。
#
# **优化器可能到达局部极大值。** 期望最大化算法从初值不断向上，停在遇到的第一个峰，不同起点可能产生不同模型。可从多个起点重复拟合，保留似然最高的版本；也可用合理初值，例如先将观测聚类，让各状态初始发射参数接近最终位置。
#
# **状态数需要选择。** 更多状态总能提高样本内拟合，因此选型准则要对额外状态收费。
#
# **状态编号没有天然顺序。** 同一模型拟合两次可能交换编号，若直接按数字构造特征，不同窗口中的同一列可能含义相反。可按模型定义的某个量重新排序，本例以各状态方差大小为序。
#
# 下方四个辅助函数都放在 `case_studies.utils.temporal` 中，便于统一维护。滤波推断尤其依赖 hmmlearn 的一个私有调用：`predict_proba` 返回平滑后验，而该库没有公开方法单独返回前向递推所需的发射项。

# %%
observations_matrix = frame[["returns", "volatility"]].to_numpy()
# 显示文字：观测：`{observations_matrix.shape[0]:,}` 个交易日，`{observations_matrix.shape[1]}` 条序列
print(
    f"Observations: {observations_matrix.shape[0]:,} sessions, {observations_matrix.shape[1]} series"
)

# %%
restart_scores = []
for seed in range(N_INITS):
    restart = GaussianHMM(
        n_components=2, covariance_type="full", n_iter=N_ITER, random_state=seed, tol=1e-4
    ).fit(observations_matrix)
    restart_scores.append(restart.score(observations_matrix))

seeded = fit_hmm_kmeans_init(observations_matrix, n_states=2, random_state=SEED, n_iter=N_ITER)
seeded_score = seeded.score(observations_matrix)

display(
    pd.DataFrame(
        [
            {
                "start": f"{N_INITS} random starts",
                "best log-likelihood": max(restart_scores),
                "worst": min(restart_scores),
                "spread": max(restart_scores) - min(restart_scores),
            },
            {
                "start": "seeded from a clustering",
                "best log-likelihood": seeded_score,
                "worst": seeded_score,
                "spread": 0.0,
            },
        ]
    )
)

# %% [markdown]
# 随机起点造成的对数似然离散程度，就是初值问题的规模：它量化有多少拟合差异源自优化器从哪里出发。按聚类等方式选定初值，能一次到达可重复的结果，却不保证该结果更好。将两种结果并列才能判断本例如何。

# %% [markdown]
# <a id="how-many-states"></a>
#
# ## 应用几个状态？
#
# **贝叶斯信息准则**随样本量增加而提高每个参数的惩罚，数值越小越优。对 $d$ 条序列、$K$ 个状态的高斯模型，自由参数来自初始分布、转移矩阵、各状态均值和协方差。

# %%
STATE_COUNTS = [2, 3, 4]


def parameter_count(n_states: int, n_series: int) -> int:
    # 中文说明
    # 计算使用完整协方差矩阵的高斯隐马尔可夫模型的自由参数数。
    """Free parameters of a Gaussian hidden Markov model with full covariances."""
    return (
        (n_states - 1)
        + n_states * (n_states - 1)
        + n_states * n_series
        + n_states * n_series * (n_series + 1) // 2
    )


n_sessions, n_series = observations_matrix.shape
fitted_models = {}
selection_rows = []
for n_states in STATE_COUNTS:
    candidate = fit_hmm_kmeans_init(
        observations_matrix, n_states=n_states, random_state=SEED, n_iter=N_ITER
    )
    fitted_models[n_states] = candidate
    parameters = parameter_count(n_states, n_series)
    selection_rows.append(
        {
            "states": n_states,
            "log-likelihood": candidate.score(observations_matrix),
            "parameters": parameters,
            "BIC": -2 * candidate.score(observations_matrix) + parameters * np.log(n_sessions),
        }
    )

selection = pd.DataFrame(selection_rows)
display(selection)
# 显示文字：BIC 在 `{selection.loc[selection['BIC'].idxmin(), 'states']}` 个状态时最低
print(f"Lowest BIC at {selection.loc[selection['BIC'].idxmin(), 'states']} states")

# %% [markdown]
# 准则给的答案与本篇实际使用的状态数并不相同，应说明原因。样本内准则会奖励模型能拟合的结构；在长收益序列里，更多状态往往能描述更多波动聚集。但这些额外状态是否构成可据以行动的市场阶段，并不是该准则会问的问题。
#
# 后文采用两个状态，因为特征想区分的就是平静和承压，而且双状态模型重估后标签仍较容易解释。这属于对特征用途的判断，明确说出依据，读者可以据此选择其他设定。

# %%
N_STATES = 2
# 上面的网格决定拟合了哪些状态数，这一行则决定后文读取哪个结果。两处没有额外联动，如果修改 STATE_COUNTS 并移除 2，下面读取 `fitted_models[N_STATES]` 就会直接抛出 KeyError。
assert N_STATES in STATE_COUNTS, (
    f"N_STATES={N_STATES} was never fitted; STATE_COUNTS={STATE_COUNTS}"
)

spy_hmm = fitted_models[N_STATES]
order = sort_states_by_variance(spy_hmm)
filtered = filtered_state_probs(spy_hmm, observations_matrix)[:, order]
smoothed = spy_hmm.predict_proba(observations_matrix)[:, order]
states, _ = relabel_states(spy_hmm.predict(observations_matrix), smoothed, order)

frame["filtered_stressed"] = filtered[:, -1]
frame["smoothed_stressed"] = smoothed[:, -1]
frame["state"] = filtered.argmax(axis=1)

display(
    frame.groupby("state").agg(
        sessions=("returns", "size"),
        share=("returns", lambda column: len(column) / len(frame)),
        mean_return=("returns", "mean"),
        mean_volatility=("volatility", "mean"),
    )
)

# %% [markdown]
# 按方差排序让上表的行具有稳定含义，这也最容易被遗漏。如果不排序，编号为零的只是优化器恰好排在第一的状态，同一列在两个窗口中可能表示截然相反的市场环境，跨重估训练的模型就无法学到一致关系。
#
# 这里的硬状态标签是**滤波概率**的最大值索引，而不是模型自己的 `predict`。后者用 Viterbi 算法解码整段序列，会读取未来。同一批日期可得两种标签，只有前一种在推断方式上适合当特征。

# %% [markdown]
# <a id="the-same-difference-on-real-data"></a>
#
# ## 在真实数据上比较两种推断

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(frame.index, frame["close"], linewidth=0.6, color=COLORS["blue"])
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：SPY 收盘价
ax.set_title("SPY close")

ax = axes[1]
ax.plot(
    frame.index, frame["filtered_stressed"], linewidth=0.6, color=COLORS["blue"], label="Filtered"
)
ax.plot(
    frame.index,
    frame["smoothed_stressed"],
    linewidth=0.6,
    alpha=0.75,
    color=COLORS["copper"],
    label="Smoothed",
)
# 显示文字：概率
ax.set_ylabel("Probability")
# 显示文字：较高方差状态的概率，两种推断
ax.set_title("Probability of the higher-variance state, both readings")
ax.legend(fontsize=7)

ax = axes[2]
ax.plot(
    frame.index,
    frame["smoothed_stressed"] - frame["filtered_stressed"],
    linewidth=0.5,
    color=COLORS["copper"],
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
# 显示文字：平滑概率减滤波概率
ax.set_ylabel("Smoothed minus filtered")
ax.set_xlabel("Session")
# 显示文字：逐日量度读取整个样本带来的差额
ax.set_title("What reading the whole sample buys, session by session")

# 显示文字：同一次拟合的两种解读及其分歧
fig.suptitle("Two readings of one fit, and the gap between them")
# 显示文字：三幅图共用时间轴。上图为 SPY 收盘价；中图为较高方差状态的滤波与平滑概率，两者在长段接近零或一的时期基本一致，在各段压力期的边缘出现分歧；下图绘两者之差，大多接近零，却在这些边缘集中出现向上或向下的尖峰。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top draws the SPY close. The middle "
    "draws the filtered and smoothed probability of the higher-variance state, which agree "
    "for long stretches near zero and near one and separate at the edges of each stressed "
    "period. The bottom draws their difference, near zero most of the time with sharp "
    "excursions in both directions clustered at those edges.",
)

# %%
difference = frame["smoothed_stressed"] - frame["filtered_stressed"]
# 显示文字：平均绝对差：`{difference.abs().mean():.4f}`
print(f"Mean absolute difference: {difference.abs().mean():.4f}")
# 显示文字：两种概率的绝对差超过十分之一的交易日占比：`{(difference.abs() > 0.1).mean():.1%}`
print(f"Sessions where it exceeds a tenth: {(difference.abs() > 0.1).mean():.1%}")
# 显示文字：两种推断对市场当日最可能处于的状态判断不一致的交易日占比：`{((frame['smoothed_stressed'] > 0.5) != (frame['filtered_stressed'] > 0.5)).mean():.1%}`
print(
    "Sessions where the two disagree about which state is more likely: "
    f"{((frame['smoothed_stressed'] > 0.5) != (frame['filtered_stressed'] > 0.5)).mean():.1%}"
)

# %% [markdown]
# 大多数时期两者一致，却在最需要状态特征的地方分歧：压力期的起点和终点，平滑已转向，滤波尚未转向。应记住最后一行所衡量的比例：这些交易日里两种方法会给出不同状态，基于平滑列的回测无须付出任何代价就获得了来自未来的信息。

# %% [markdown]
# <a id="part-4-the-columns"></a>
#
# # 第 4 部分：特征列
#
# 从已拟合模型提取四类性质不同的量。状态概率每个交易日改变；转移概率及由其推得的预期持续期属于拟合参数，只有重估才变；状态分布的熵则表明模型自己有多确信，它就是 `10_uncertainty_features` 讨论的不确定性特征，在这里无需另行拟合。

# %%
transition_matrix = spy_hmm.transmat_[order][:, order]
expected_duration = 1 / (1 - np.diag(transition_matrix))

display(
    pd.DataFrame(
        transition_matrix,
        index=[f"from state {k}" for k in range(N_STATES)],
        columns=[f"to state {k}" for k in range(N_STATES)],
    )
)
# 显示文字：各状态在退出前预期持续的交易日数：
print(
    "Expected sessions in each state before leaving: "
    + ", ".join(f"state {k} {duration:.0f}" for k, duration in enumerate(expected_duration))
)

# %%
frame["expected_duration"] = expected_duration[frame["state"].to_numpy()]
frame["state_entropy"] = -(filtered * np.log(np.clip(filtered, 1e-12, None))).sum(axis=1)

display(
    frame[["filtered_stressed", "state_entropy", "expected_duration"]]
    .describe()
    .loc[["mean", "std", "min", "max"]]
    .round(4)
)

# %% [markdown]
# 预期持续期仅由转移矩阵对角线决定。若某状态每交易日以概率 $p$ 退出，平均便会持续 $1/p$ 个交易日。一次拟合中它的不同取值数只等于状态数，所以把它做成逐日列，只是给状态标签加了单位。只有重估足够频繁、对角线确实会变化时，才值得携带。
#
# 熵是信息很直观的一列。当滤波概率靠近零或一，熵趋于零；模型在两种状态间难以判断时，熵最大。所以可用它标出哪些交易日不应过分信任状态判断。模型如果同时得到概率与熵，可以学习在熵高时淡化概率。

# %% [markdown]
# <a id="part-5-a-second-model-of-the-same-idea"></a>
#
# # 第 5 部分：用第二种模型描述同一想法
#
# **马尔可夫状态切换自回归**用不同机制描述同一现象。它拟合自回归过程，让方差及可选的回归系数随状态转换，而不是直接描述各状态会发出何种观测。此处用最大似然优化估计，与上面的期望最大化实现不同，同样能产生滤波与平滑两种结果。
#
# 多拟合一次值得，因为两种设定不同的模型若都识别出相同状态，比只听某一个模型说自己很确信更有说服力。

# %%
switching = MarkovAutoregression(
    frame["returns"], k_regimes=N_STATES, order=1, switching_ar=False, switching_variance=True
).fit(disp=False)

variances = np.array([switching.params[f"sigma2[{k}]"] for k in range(N_STATES)])
higher_variance_regime = int(np.argmax(variances))
# 显示文字：按状态估出的方差：`{np.round(variances, 4)}`
print(f"Fitted variance by regime: {np.round(variances, 4)}")
# 显示文字：方差较高的是状态 `{higher_variance_regime}`
print(f"The higher-variance regime is regime {higher_variance_regime}")

switching_filtered = switching.filtered_marginal_probabilities[higher_variance_regime]
frame["switching_stressed"] = switching_filtered.reindex(frame.index)

# %% [markdown]
# <a id="where-the-four-readings-agree"></a>
#
# ## 四种判断何时一致？
#
# 对同一批交易日，我们有第 1 部分的两条规则，以及隐马尔可夫和状态切换模型的滤波概率，共四种陈述。它们衡量的对象不同：指数阈值反映期权市场预期，移动平均描述趋势，两种拟合模型则读取近期波动幅度。一致值得关注，分歧也不能简单判为某个方法出错。

# %%
comparison = frame[
    ["stressed_by_index", "below_average", "filtered_stressed", "switching_stressed"]
].dropna()
indicators = pd.DataFrame(
    {
        "volatility index above the threshold": comparison["stressed_by_index"].astype(bool),
        "price below its long average": comparison["below_average"].astype(bool),
        "hidden Markov model, filtered": comparison["filtered_stressed"] > 0.5,
        "switching model, filtered": comparison["switching_stressed"] > 0.5,
    }
)

display(
    pd.DataFrame(
        {
            "share of sessions flagged": indicators.mean(),
            "agreement with the hidden Markov model": indicators.apply(
                lambda column: (column == indicators["hidden Markov model, filtered"]).mean()
            ),
        }
    ).round(3)
)
# 显示文字：四项指标全部触发的交易日占比：`{indicators.all(axis=1).mean():.1%}`
print(f"Sessions flagged by all four: {indicators.all(axis=1).mean():.1%}")
# 显示文字：四项指标均未触发的交易日占比：`{(~indicators).all(axis=1).mean():.1%}`
print(f"Sessions flagged by none: {(~indicators).all(axis=1).mean():.1%}")

# %%
fig, axes = plt.subplots(4, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(frame.index, frame["close"], linewidth=0.6, color=COLORS["blue"])
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：SPY 收盘价
ax.set_title("SPY close")

for ax, column, color, title in [
    (axes[1], "stressed_by_index", COLORS["amber"], "Volatility index above the threshold"),
    (axes[2], "filtered_stressed", COLORS["blue"], "Hidden Markov model, filtered probability"),
    (axes[3], "switching_stressed", COLORS["copper"], "Switching model, filtered probability"),
]:
    ax.fill_between(frame.index, 0, frame[column].fillna(0), alpha=0.7, color=color)
    ax.set_ylim(0, 1)
    # 显示文字：概率
    ax.set_ylabel("Flag" if column == "stressed_by_index" else "Probability")
    ax.set_title(title)
axes[-1].set_xlabel("Session")

# 显示文字：同一批交易日上，三种市场压力判断
fig.suptitle("Three readings of stress, on the same sessions")
# 显示文字：四幅图共用时间轴，最上方为 SPY 收盘价，下方三个填充序列依次为波动率指数的二元标志、隐马尔可夫模型及状态切换模型的滤波概率。2008、2011、2020 和 2022 年三者均明显着色。切换模型改变状态最频繁，隐马尔可夫模型常长期维持同一状态，期间指数标志则会来回闪动。
show_with_alt(
    fig,
    "Four stacked panels sharing a time axis. The top draws the SPY close. Below it, three "
    "filled series: a binary flag from the volatility index, and the filtered probabilities "
    "from the hidden Markov model and the switching model. All three fill in during 2008, "
    "2011, 2020 and 2022, with the switching model changing state far more often than "
    "either of the others and the hidden Markov model holding a state for long blocks "
    "while the index flag flickers within them.",
)

# %% [markdown]
# <a id="part-6-regime-without-a-model"></a>
#
# # 第 6 部分：无需拟合模型的状态识别
#
# `ml4t.engineer.features.regime` 提供按固定规则、只依据价格结构分类的指标。它们是确定性的，不需拟合，当日即可取得。它们分类的是趋势状态，而非波动率状态，因此与前述模型回答不同问题。重叠程度可量化描述，却不能用来相互验证。

# %%
INDICATOR_WINDOWS = {"choppiness": 14, "hurst": 100, "efficiency": 20, "trend": 30}

indicator_frame = (
    spy.with_columns(
        choppiness=choppiness_index("high", "low", "close", period=INDICATOR_WINDOWS["choppiness"]),
        hurst=hurst_exponent("close", period=INDICATOR_WINDOWS["hurst"]),
        efficiency=fractal_efficiency("close", period=INDICATOR_WINDOWS["efficiency"]),
        trend_intensity=trend_intensity_index("close", period=INDICATOR_WINDOWS["trend"]),
        classification=market_regime_classifier("high", "low", "close", "volume"),
    )
    .drop_nulls()
    .to_pandas()
    .set_index("timestamp")
)
indicator_frame.index = pd.DatetimeIndex(indicator_frame.index)

display(
    indicator_frame[["choppiness", "hurst", "efficiency", "trend_intensity"]]
    .describe()
    .loc[["mean", "std", "min", "max"]]
    .round(3)
)
# 显示文字：各类别所占的交易日比例：
print(
    "Share of sessions in each classification: "
    + ", ".join(
        f"{value} {share:.1%}"
        for value, share in indicator_frame["classification"].value_counts(normalize=True).items()
    )
)

# %%
shared = frame.index.intersection(indicator_frame.index)
model_stressed = frame.loc[shared, "filtered_stressed"] > 0.5
classifier_range_bound = indicator_frame.loc[shared, "classification"] == -1

# 显示文字：模型判为承压的交易日占比：`{model_stressed.mean():.1%}`
print(f"Sessions the model calls stressed: {model_stressed.mean():.1%}")
# 显示文字：分类器判为区间震荡的交易日占比：`{classifier_range_bound.mean():.1%}`
print(f"Sessions the classifier calls range-bound: {classifier_range_bound.mean():.1%}")
# 显示文字：两者判断一致的交易日占比：`{(model_stressed == classifier_range_bound).mean():.1%}`
print(f"Sessions where the two agree: {(model_stressed == classifier_range_bound).mean():.1%}")
joint = float((model_stressed & classifier_range_bound).mean())
independent = float(model_stressed.mean() * classifier_range_bound.mean())
# 显示文字：同时判为承压与区间震荡：`{joint:.1%}`
print(f"Stressed and range-bound together: {joint:.1%}")
# 显示文字：假设两者独立时的预期值：`{independent:.1%}`
print(f"What independence would give: {independent:.1%}")
# 显示文字：两者之比：`{joint / independent:.2f}`
print(f"Ratio of the two: {joint / independent:.2f}")

# %% [markdown]
# 不宜把总体一致率作为重点。两标签各自触发的日期占比相差很大，多数「一致」只是都没有触发，在这里超过一半也不能说明太多。
#
# 最后三行才揭示实际现象：两个标签的共现次数*低于*假设两者无关时的预期。
#
# 先明确分类器中的 -1：它指区间震荡，当 ADX 与震荡度规则都认为价格没有趋势时触发。它不描述方向，也不描述波幅有多大，震荡市场完全可能大起大落。因此两个标签确实衡量不同性质，重叠低于独立预期多少，是本样本的结果；定义并不要求如此，另一段样本也可能相反。
#
# 所以两者都值得保留。一项说明波幅有多大，另一项说明是否存在趋势。条件规则通常需要分别看到这两个维度，若合并为一个标签反会丢失信息。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 含义 | 是否只用当时及此前信息 |
# |---|---|---|
# | `filtered_stressed` | 前向递推得到的较高方差状态概率 | 推断阶段满足，参数估计不满足 |
# | `state` | 此概率更支持哪个状态 | 同上 |
# | `state_entropy` | 模型在各状态间有多犹豫 | 同上 |
# | `expected_duration` | 模型预计当前状态能维持多久 | 属于拟合结果的性质 |
# | `switching_stressed` | 状态切换模型给出的同类概率 | 同上 |
# | `stressed_by_index`、`below_average` | 第 1 部分的两条规则 | 完全满足，不需估计参数 |
#
# 读表时要留意这个限定：各概率均为滤波值，因此**推断**只用截至本交易日的观测。但**参数**是用全样本估出来的，计算较早交易日概率的转移矩阵已间接见过所有后续数据。严格遵守历史时点的流程要在每一折的训练段重新拟合，再逐折提取滤波概率。`case_studies/etfs/04_model_based_features.py` 实现了这种做法，回测应读取那样得出的结果。
#
# 为集中比较滤波与平滑推断，这里只用一次拟合；若逐折重估，图上就会混入第二种差异。本例不向磁盘写入这些结果，避免下游把含有未来参数信息的列误作回测特征。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **以两条无需拟合的规则设立基准。** 指数阈值与长期均线都透明、即时，不承担参数估计风险。拟合模型必须在某个方面胜过它们，才有使用理由。
# 2. **特征应采用滤波推断。** 前向递推只以过去为条件，平滑后验使用整个样本。它们尤其容易在状态特征最关心的切换点分歧，本篇已量化这类交易日的占比。
# 3. **硬标签与概率一样要查时间口径。** 模型自带的 `predict` 对全序列解码，因此即使旁边的概率没有读未来，由它给出的状态标签却可能有前视。
# 4. **拟合状态模型时有三个典型问题。** 局部最优可用有依据的初值或多次初始化缓解；状态数可先用惩罚复杂度的准则参考，再依据特征用途判断；标签顺序任意，则按模型定义的可解释量重排。
# 5. **滤波推断本身不足以保证历史时点正确。** 参数也需拟合，全样本拟合会把未来信息带入较早时点的概率。逐折重估可以解决，代价是每折多做一次拟合，见 `case_studies/etfs/04_model_based_features.py`。
#
# **已知限制。** 本例只有一只证券、一次拟合和一个样本。双状态是基于已明确说明的判断选定，并非信息准则的最优结果，读者可以对其理由持不同看法。模型与规则的比较仅衡量两种状态定义的重叠，无法单独验证任一方。这里也未评价状态特征能否改善下游模型，而这才是决定是否值得保留它的直接问题，见 `13_regime_as_feature`。
#
# **下一步**：`12_wasserstein_regimes` 通过聚类整个分布来识别状态，
# `13_regime_as_feature` 则将状态概率加入下游模型，衡量实际效果。
