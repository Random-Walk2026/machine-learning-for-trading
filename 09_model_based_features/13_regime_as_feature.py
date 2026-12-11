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
# <a id="regime-as-feature"></a>
#
# # 将市场状态用作特征
#
# **第 9 章 | 第 9.5 节**
#
# **Docker 镜像**：`ml4t`
#
# 前三本笔记本构造了市场状态标签和概率，本篇将实际使用它们。问题在于预测模型应如何接收状态信息，而非市场状态是否真实存在。我们比较两种设计，二者的区别在状态判断错误时尤其明显。
#
# 将状态概率作为额外的一列交给模型，就只需在全部交易日上拟合一个模型，它可以利用或忽略这一列。另一种设计按状态切分训练数据，每种状态各拟合一个模型。这样每个模型只见过自身状态下的交易日，在预测时一旦某天的状态被误判，它就会被交给从未见过该类样本的模型。
#
# 只有按生产环境中实际可行的方式构造状态特征，两种设计的比较才有意义。这一要求贯穿全篇：在每一个折内，仅用训练区间重新拟合隐马尔可夫模型，再通过只以过去为条件的前向递推计算状态概率。
#
# **学习目标**
#
# - 在向前滚动验证的循环内部构造状态特征，确保任一折的特征拟合都未使用该折的测试区间。
# - 用同一个预测模型分别拟合有、无状态特征的版本，对照折间表现的离散程度解读两者差异。
# - 构建混合专家模型，观察切分训练数据所付出的代价。
# - 解释接近零的特征重要性，区分这一结果能说明以及不能说明的问题。
#
# **书中对应内容**
#
# 第 9 章第 9.5 节（市场状态特征）。
#
# **预备知识**
#
# `11_hmm_regimes` 介绍隐马尔可夫模型以及滤波概率与平滑概率的区别。`12_wasserstein_regimes` 介绍聚类这一替代方法。`06_strategy_definition/02_cv_foundations` 解释下文为何在折内保留间隔。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 将市场状态用作特征：在向前滚动的预测模型中加入状态概率。
"""Regime as feature - regime probabilities inside a walk-forward predictive model."""

import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.engineer.features.ml import regime_conditional_features, rolling_entropy
from ml4t.engineer.features.regime import (
    choppiness_index,
    hurst_exponent,
    market_regime_classifier,
)
from ml4t.engineer.features.volatility import (
    garch_forecast,
    realized_volatility,
    volatility_regime_probability,
)
from ml4t.engineer.logging import setup_logging
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from case_studies.utils.temporal import (
    filtered_state_probs,
    fit_hmm_restarts,
    relabel_states,
    sort_states_by_variance,
)
from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

setup_logging(level=logging.ERROR)  # 指标库在每次调用时发出的耗时提示

# %% tags=["parameters"]
START_DATE = "2005-01-01"
END_DATE = "2024-06-30"
FORECAST_HORIZON = 5
VOLATILITY_WINDOW = 21
MOMENTUM_WINDOWS = (21, 63)
N_STATES = 2
N_RESTARTS = 3
N_SPLITS = 5
MINIMUM_REGIME_SESSIONS = 20
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data-and-the-target"></a>
#
# ## 数据与预测目标
#
# 使用 SPY 日收盘价与波动率指数，按交易日连接。特征均在前文出现过：收益率、收益率的滚动标准差、两个不同周期的累计动量，以及相对于其近期水平衡量的波动率指数。这样，即使波动率指数的平均水平在二十年间有所变化，不同时期的这一列仍可比较。
#
# 预测目标是接下来 `FORECAST_HORIZON` 个收益率之和。这个目标向前覆盖相同数量的交易日，因而必须在下面的训练集与测试集之间留出间隔。若训练区间在交易日 $t$ 结束，其中标签就会用到截至 $t + 5$ 的收益（将 $t+5$ 时点的滚动和按预测期限回移，得到 $r_{t+1}+\ldots+r_{t+5}$）。因此，若从 $t + 1$ 开始测试，就会预测训练标签已间接见过的交易日。

# %%
SESSIONS_PER_YEAR = 252

prices = load_etfs(symbols=["SPY"]).select(["timestamp", "close"]).sort("timestamp")
volatility_index = (
    load_macro().select(["timestamp", "vixcls"]).rename({"vixcls": "volatility_index"})
)

panel = (
    prices.join(volatility_index, on="timestamp", how="inner")
    .drop_nulls()
    .sort("timestamp")
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .with_columns(returns=pl.col("close").log().diff() * 100)
    .with_columns(
        volatility=pl.col("returns").rolling_std(VOLATILITY_WINDOW) * np.sqrt(SESSIONS_PER_YEAR),
        momentum_short=pl.col("returns").rolling_sum(MOMENTUM_WINDOWS[0]),
        momentum_long=pl.col("returns").rolling_sum(MOMENTUM_WINDOWS[1]),
        index_level=pl.col("volatility_index").rolling_mean(VOLATILITY_WINDOW),
    )
    .with_columns(
        index_deviation=(pl.col("volatility_index") - pl.col("index_level"))
        / pl.col("volatility_index").rolling_std(MOMENTUM_WINDOWS[1])
    )
    .with_columns(target=pl.col("returns").rolling_sum(FORECAST_HORIZON).shift(-FORECAST_HORIZON))
    .drop_nulls()
)

frame = panel.to_pandas().set_index("timestamp")
frame.index = pd.DatetimeIndex(frame.index)

BASE_FEATURES = ["returns", "volatility", "momentum_short", "momentum_long", "index_deviation"]
REGIME_FEATURE = "probability_of_the_volatile_state"

# 显示文字：交易日数：`{len(frame):,}`，自 `{frame.index.min().date()}` 至 `{frame.index.max().date()}`
print(f"Sessions: {len(frame):,}, {frame.index.min().date()} to {frame.index.max().date()}")
# 显示文字：预测目标：未来 `{FORECAST_HORIZON}` 个交易日的收益率之和，以百分比表示
print(f"Target: sum of the next {FORECAST_HORIZON} returns, in percent")
# 显示文字：目标均值 `{frame['target'].mean():.4f}`，标准差 `{frame['target'].std():.4f}`
print(f"Target mean {frame['target'].mean():.4f}, standard deviation {frame['target'].std():.4f}")
display(frame[[*BASE_FEATURES, "target"]].tail(3))

# %% [markdown]
# <a id="the-regime-feature-built-one-fold-at-a-time"></a>
#
# ## 在每个折内单独构造状态特征
#
# 这是本篇的核心单元格。`TimeSeriesSplit` 产生五个逐步扩展的训练区间，各自后接一个测试区间，中间留出 `FORECAST_HORIZON` 个交易日的间隔，避免训练目标覆盖任何测试日。每一折执行以下步骤：
#
# 1. 从多个初始值出发，使用训练区间的收益和波动率拟合隐马尔可夫模型，保留训练似然最大的结果。测试区间的数据完全不参与拟合。
# 2. 按拟合方差对状态重新编号，保证状态一在每一折均指波动较大的状态。期望最大化算法给出的状态顺序是任意的，跳过这一步，以某一状态命名的特征在不同折便可能代表不同含义。
# 3. 对截至测试区间末尾的所有交易日进行前向递推，计算滤波概率。交易日 $t$ 的递推只使用截至 $t$ 的观测，模型参数则只用训练区间拟合，因此测试区间内的每个特征值在对应当天都可以算出。
#
# 其代价是特征实际有五列，每一折一列；即使同一交易日在多个折里出现，不同列给出的数值也可能不同。这准确反映了现实：状态概率取决于当时已经拟合好的模型，同一交易日的概率是多少，要看从哪一个折来问。

# %%
splits = list(TimeSeriesSplit(n_splits=N_SPLITS, gap=FORECAST_HORIZON).split(frame))
observations = frame[["returns", "volatility"]].to_numpy()

VOLATILE_STATE = N_STATES - 1

fold_probability: list[np.ndarray] = []
fold_state: list[np.ndarray] = []
fold_rows = []

for fold, (train_index, test_index) in enumerate(splits, start=1):
    fitted = fit_hmm_restarts(
        observations[train_index], n_states=N_STATES, random_state=SEED, n_restarts=N_RESTARTS
    )
    prefix = observations[: test_index[-1] + 1]
    raw = filtered_state_probs(fitted.model, prefix)
    states, probabilities = relabel_states(
        raw.argmax(axis=1), raw, sort_states_by_variance(fitted.model)
    )
    fold_probability.append(probabilities[:, VOLATILE_STATE])
    fold_state.append(states)

    volatile = probabilities[test_index, VOLATILE_STATE]
    fold_rows.append(
        {
            "fold": fold,
            "training sessions": len(train_index),
            "test sessions": len(test_index),
            "test block starts": frame.index[test_index[0]].date(),
            "training log likelihood": fitted.log_likelihood,
            "restarts rejected or failed": fitted.n_rejected + fitted.n_failed,
            "mean probability of the volatile state, test block": float(volatile.mean()),
            "test sessions called volatile": int((volatile > 0.5).sum()),
        }
    )

display(pd.DataFrame(fold_rows).set_index("fold").T)

# %% [markdown]
# 高波动状态的平均概率在各测试区间有所不同，这本是状态特征应反映的变化，可以检查覆盖 2020 年的那一折来对照。也应留意重新初始化的统计列：若某折中有若干次重新拟合失败，生成该折特征时，可供比较的有效初始值就比其他折少。

# %% [markdown]
# <a id="three-designs-one-loop"></a>
#
# ## 三种设计，共用一个循环
#
# 所有设计共用相同的折、基础特征和折内拟合的状态特征，唯一差别是如何使用状态信息。
#
# - **基准模型**只在 `BASE_FEATURES` 上拟合一个模型，完全不使用状态信息。
# - **将状态用作特征**在 `BASE_FEATURES` 之外加入高波动状态的滤波概率，拟合一个模型。
# - **混合专家模型**只使用 `BASE_FEATURES` 作为特征，按训练区间的离散状态标签拆分训练行，每个状态各拟合一个模型。每个测试日交由对应状态的模型预测。若某一状态的训练行少于 `MINIMUM_REGIME_SESSIONS`，就不为其单独拟合模型，它的测试日改用另一状态的模型。
#
# 标准化器也在每一折的训练区间重新拟合，再应用到测试区间。这一步容易低估：如果用全样本拟合标准化器，测试区间的均值和方差便会悄悄进入训练数据。


# %%
def evaluate_single_model(estimator, features: list[str], regime_column: bool) -> pd.DataFrame:
    # 中文说明
    # 每一折均在 `features` 上拟合一个模型，可选择加入该折的状态概率。
    """Fit one model per fold on `features`, optionally with the fold's regime probability."""
    rows = []
    for fold, ((train_index, test_index), probability) in enumerate(
        zip(splits, fold_probability, strict=True), start=1
    ):
        design = frame[features].to_numpy()
        if regime_column:
            # 各折的递推到相应测试区间末尾即停止，因此该特征列只定义到那里；两个循环所用的索引均落在有效范围内。
            column = np.full(len(frame), np.nan)
            column[: len(probability)] = probability
            design = np.column_stack([design, column])

        scaler = StandardScaler()
        model = clone(estimator)
        model.fit(
            scaler.fit_transform(design[train_index]), frame["target"].to_numpy()[train_index]
        )
        predicted = model.predict(scaler.transform(design[test_index]))
        actual = frame["target"].to_numpy()[test_index]
        rows.append(
            {
                "fold": fold,
                "root mean squared error": float(np.sqrt(mean_squared_error(actual, predicted))),
                "r squared": float(r2_score(actual, predicted)),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


def evaluate_mixture_of_experts(estimator, features: list[str]) -> pd.DataFrame:
    # 中文说明
    # 每种状态各建一个模型，只用对应状态的训练行拟合，预测时按状态选择模型。
    """One model per state, fitted on that state's training rows and routed to by state."""
    rows = []
    for fold, ((train_index, test_index), states) in enumerate(
        zip(splits, fold_state, strict=True), start=1
    ):
        design = frame[features].to_numpy()
        target = frame["target"].to_numpy()

        scaler = StandardScaler()
        train_design = scaler.fit_transform(design[train_index])
        test_design = scaler.transform(design[test_index])

        experts = {}
        for state in range(N_STATES):
            inside = states[train_index] == state
            if inside.sum() < MINIMUM_REGIME_SESSIONS:
                continue
            expert = clone(estimator)
            expert.fit(train_design[inside], target[train_index][inside])
            experts[state] = expert

        predicted = np.empty(len(test_index))
        fallback = next(iter(experts.values()))
        routed = states[test_index]
        for state in range(N_STATES):
            selected = routed == state
            if selected.any():
                predicted[selected] = experts.get(state, fallback).predict(test_design[selected])

        actual = target[test_index]
        rows.append(
            {
                "fold": fold,
                "root mean squared error": float(np.sqrt(mean_squared_error(actual, predicted))),
                "r squared": float(r2_score(actual, predicted)),
                "experts fitted": len(experts),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


# %%
ESTIMATORS = {
    "ridge": Ridge(alpha=1.0),
    "gradient boosting": GradientBoostingRegressor(
        n_estimators=100, max_depth=3, random_state=SEED
    ),
}

per_fold = {}
for name, estimator in ESTIMATORS.items():
    per_fold[(name, "baseline")] = evaluate_single_model(estimator, BASE_FEATURES, False)
    per_fold[(name, "regime as feature")] = evaluate_single_model(estimator, BASE_FEATURES, True)
    per_fold[(name, "mixture of experts")] = evaluate_mixture_of_experts(estimator, BASE_FEATURES)

summary = pd.DataFrame(
    [
        {
            "estimator": name,
            "design": design,
            "mean error across folds": table["root mean squared error"].mean(),
            "spread of the error across folds": table["root mean squared error"].std(),
            "worst fold's error": table["root mean squared error"].max(),
            "mean r squared": table["r squared"].mean(),
        }
        for (name, design), table in per_fold.items()
    ]
).set_index(["estimator", "design"])

display(summary)

# %% [markdown]
# 先看折间离散程度，再看均值。五个折覆盖不同市场环境，误差在折与折之间的变动比三种设计之间的变动大约高一个数量级。这是表格首先揭示的事实，只报一个平均值而不附离散程度会让读者误判。
#
# 还应看决定系数 R² 一列，各处都为负或接近零。R² 为负意味着对测试区间的预测甚至不如直接使用该区间自身的均值。用五个特征预测未来五个交易日的收益时，这样的结果并不罕见，也说明本章为何把状态信息用来刻画预测条件，而不当作独立的交易信号。

# %% [markdown]
# <a id="the-paired-difference-and-what-five-folds-can-support"></a>
#
# ## 配对差异，以及五个折能支持怎样的判断
#
# 三种设计共用相同的折，逐折取差便能抵消该折本身难以预测的影响。这种比较有价值，但并不是显著性检验。配对差的方差为 $\mathrm{Var}(A) + \mathrm{Var}(B) - 2\,\mathrm{Cov}(A, B)$，因此配对带来的好处取决于协方差。这里只有五个相互嵌套的折，无法凭五个数可靠估计该协方差。下面这列能说明差异的方向和大小，不能据此声称差异显著。

# %%
paired = pd.DataFrame(
    {
        f"{name}: {design} minus baseline": (
            per_fold[(name, design)]["root mean squared error"]
            - per_fold[(name, "baseline")]["root mean squared error"]
        )
        for name in ESTIMATORS
        for design in ("regime as feature", "mixture of experts")
    }
)
display(paired.T.assign(mean=paired.mean(), folds_improved=(paired < 0).sum()))

# %% [markdown]
# <a id="the-last-fold-drawn"></a>
#
# ## 图解最后一折
#
# 下面各图均来自最后一折：它的训练区间最长，测试区间离现在最近。所用模型是将状态当作特征的梯度提升模型；此处重新拟合一次，以便直接观察模型预测，而不只记录分数。

# %%
final_train, final_test = splits[-1]
final_probability = fold_probability[-1]
final_state = fold_state[-1]

regime_column = np.full(len(frame), np.nan)
regime_column[: len(final_probability)] = final_probability
final_design = np.column_stack([frame[BASE_FEATURES].to_numpy(), regime_column])

final_scaler = StandardScaler()
final_model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED)
final_model.fit(
    final_scaler.fit_transform(final_design[final_train]),
    frame["target"].to_numpy()[final_train],
)
final_predicted = final_model.predict(final_scaler.transform(final_design[final_test]))

test_dates = frame.index[final_test]
test_actual = frame["target"].to_numpy()[final_test]
test_probability = final_probability[final_test]
test_state = final_state[final_test]

# 显示文字：最后一折测试区间：`{test_dates[0].date()}` 至 `{test_dates[-1].date()}`
print(f"Final fold test block: {test_dates[0].date()} to {test_dates[-1].date()}")
# 显示文字：处于高波动状态的测试日：共 `{len(test_state)}` 日，其中 `{int((test_state == VOLATILE_STATE).sum())}` 日
print(
    f"Test sessions in the volatile state: {int((test_state == VOLATILE_STATE).sum())} of {len(test_state)}"
)

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(test_dates, frame["close"].to_numpy()[final_test], linewidth=0.9, color=COLORS["blue"])
ax.fill_between(
    test_dates,
    frame["close"].to_numpy()[final_test].min(),
    frame["close"].to_numpy()[final_test].max(),
    where=test_state == VOLATILE_STATE,
    alpha=0.2,
    color=COLORS["copper"],
)
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：高波动状态落在测试区间发生回撤的时候
ax.set_title("The volatile state falls on the drawdowns of the test block", fontsize=9)

ax = axes[1]
ax.fill_between(test_dates, 0, test_probability, alpha=0.6, color=COLORS["copper"])
ax.axhline(0.5, color=COLORS["recede"], linestyle="--", linewidth=0.7)
# 显示文字：概率
ax.set_ylabel("Probability")
# 显示文字：滤波概率可连续变化，并非二值开关
ax.set_title("The filtered probability is continuous, not a switch", fontsize=9)

ax = axes[2]
for state, color, name in (
    (0, COLORS["blue"], "calm"),
    (VOLATILE_STATE, COLORS["copper"], "volatile"),
):
    selected = test_state == state
    ax.scatter(
        test_dates[selected],
        (final_predicted - test_actual)[selected],
        s=5,
        alpha=0.6,
        color=color,
        label=name,
    )
ax.axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.7)
ax.set_ylabel("Percent")
ax.set_xlabel("Session")
# 显示文字：高波动状态下的误差分布更宽
ax.set_title("The errors are wider in the volatile state", fontsize=9)
ax.legend(fontsize=7)

# 显示文字：最后一折：状态特征何时取高值，带来了什么
fig.suptitle("The final fold: where the regime feature was high and what it bought")
# 显示文字：三幅上下排列的图覆盖最后一折的测试区间。上图绘制收盘价，按离散标签将高波动状态标为阴影，阴影覆盖了下跌阶段。中图以填色曲线显示该状态的滤波概率，并用二分之一处的虚线作参照；概率平滑起伏，而非阶梯跳变。下图按状态给预测误差散点着色，与平静状态相比，高波动状态的点偏离零更远。
show_with_alt(
    fig,
    "Three stacked panels over the final fold's test block. The top plots the closing price "
    "with shaded bands where the hard state is the volatile one, and the bands cover the "
    "declines. The middle fills the filtered probability of that state against a dashed line "
    "at one half; it rises and falls smoothly rather than stepping. The bottom scatters the "
    "prediction error colored by state, and the volatile points spread further from zero "
    "than the calm ones.",
)

# %%
errors = pd.DataFrame(
    [
        {
            "state": name,
            "sessions": int((test_state == state).sum()),
            "root mean squared error": float(
                np.sqrt(
                    mean_squared_error(
                        test_actual[test_state == state], final_predicted[test_state == state]
                    )
                )
            ),
            "standard deviation of the target": float(test_actual[test_state == state].std()),
        }
        for state, name in ((0, "calm"), (VOLATILE_STATE, "volatile"))
    ]
).set_index("state")

display(errors)

# %% [markdown]
# 高波动状态下误差较大，但最后一列提醒我们，不能直接把它看成模型的特性：目标变量自身的离散程度在该状态下也扩大了大致相同的幅度。因此，大部分差异来自预测任务变难，而并非模型相对变差。
#
# 排除这一因素后，剩下的差异才值得解读。高波动状态下的误差略大于目标自身的标准差，这正是单独看这一状态时 R² 为负的表现：若总是预测该状态的均值，表现反而会更好。平静状态下的误差则稍小于目标标准差。只报误差看不出这两点。

# %% [markdown]
# <a id="what-the-importance-says-and-what-it-does-not"></a>
#
# ## 特征重要性可以说明什么，有哪些局限
#
# 下面使用基于不纯度的特征重要性：对每个特征，将所有用到它的分裂带来的平方误差下降量加总。它描述的是拟合后的树实际上做了什么，其含义比读者往往希望赋予它的含义要窄。

# %%
importance = (
    pd.DataFrame(
        {
            "feature": [*BASE_FEATURES, REGIME_FEATURE],
            "importance": final_model.feature_importances_,
        }
    )
    .sort_values("importance")
    .set_index("feature")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(importance.index, importance["importance"], color=COLORS["blue"])
# 显示文字：使用该特征的分裂所带来的平方误差下降量
ax.set_xlabel("Reduction in squared error over the splits that used it")
# 显示文字：波动率已包含状态概率原本可能补充的信息
ax.set_title("Volatility carries the regime information the probability would add", fontsize=9)
# 显示文字：水平条形图按基于不纯度的重要性排列六个特征。滚动波动率和两个累计动量的条形最长，状态概率则属于最短的几项。
show_with_alt(
    fig,
    "A horizontal bar chart of six features ordered by impurity-based importance. The "
    "rolling volatility and the two momentum sums take the largest bars, and the regime "
    "probability takes one of the smallest.",
)

display(importance.T)

# %% [markdown]
# 在此处重要性接近零，并不说明市场状态没有信息。它说明对当前特征集合与模型而言，这项特征很少提供 `volatility` 尚未提供的分裂依据；而 `volatility` 本就是用来拟合隐马尔可夫模型的两条序列之一。状态概率是在相同信息上加入状态持续性假设形成的非线性概括，树如果能直接按原始序列分裂，就已经能获取其中的大部分信息。
#
# 有两点推论。第一，若基础特征没有包含状态模型读取的信息，同一列的重要性可能高得多；第 16 章起的案例将状态特征与自身不包含波动信息的横截面信号并用。第二，两列相关时，分裂所产生的重要性可能以任意比例分摊给它们。相关特征中某一列分数较低，无法据此判断二者各自是否有用。

# %% [markdown]
# <a id="the-same-idea-as-a-feature-catalog"></a>
#
# ## 将同一思路整理为特征目录
#
# 上面的状态特征是从已拟合模型手工构造的。`ml4t-engineer` 将一组状态和波动率指标封装为 Polars 表达式，可在同一个 `with_columns()` 中组合计算。第 11、12 章的下游流程收到的就是这样的特征。
#
# 参数约定需要特别说明，传错不会报错，只会返回一列看似合理的数。各表达式的输入并不统一：`realized_volatility`、`garch_forecast` 和 `rolling_entropy` 读取**收益率**列，而 `hurst_exponent`、`choppiness_index`、`market_regime_classifier` 和 `volatility_regime_probability` 读取**价格**并在内部计算差分。将收益率传给需要价格的表达式，结果形状正确，经济含义却错了。

# %%
CATALOG_WINDOW = 20
HURST_WINDOW = 100
CHOPPINESS_WINDOW = 14
ENTROPY_WINDOW = 50

catalog = (
    load_etfs(symbols=["SPY"])
    .select(["timestamp", "open", "high", "low", "close", "volume"])
    .sort("timestamp")
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
    .with_columns(
        hurst=hurst_exponent("close", period=HURST_WINDOW),
        choppiness=choppiness_index("high", "low", "close", period=CHOPPINESS_WINDOW),
        trend_regime=market_regime_classifier("high", "low", "close", "volume"),
        realized=realized_volatility("returns", period=CATALOG_WINDOW),
        garch=garch_forecast("returns", horizon=1, alpha=0.1, beta=0.85),
        entropy=rolling_entropy("returns", window=ENTROPY_WINDOW, n_bins=10),
    )
    .with_columns(**volatility_regime_probability("close", period=CATALOG_WINDOW))
)

# 显示文字：特征目录：`{catalog.height:,}` 个交易日，`{catalog.width}` 列
print(f"Catalog: {catalog.height:,} sessions, {catalog.width} columns")
display(
    catalog.select(
        ["timestamp", "hurst", "choppiness", "trend_regime", "realized", "garch", "entropy"]
    ).tail(3)
)

# %% [markdown]
# <a id="interactions-without-writing-them-out"></a>
#
# ### 自动生成交互项
#
# `regime_conditional_features` 将某一特征分别乘以状态列每个可能取值的指示变量。所得每个输出列只在相应状态内保留原特征，在其他状态均为零。线性模型无需分支即可为每种状态估计独立系数；对树模型而言，它直接提供了原本需要通过两次分裂才能发现的交互项。
#
# 下文的状态值是 `market_regime_classifier` 给出的三种取值，都不表示方向：一表示趋势行情，零表示过渡行情，负一表示区间震荡或反复波动的行情。分类器读取趋势强度和震荡程度指标，两者都没有方向符号，因此强劲下跌与强劲上涨都会得到一。
#
# `regime_conditional_features` 按负一、零、一这三个值把输出列依次命名为 `feat_bear`、`feat_neutral` 和 `feat_bull`。这种名称原本适用于区分行情方向的分类器，用在此处会造成误解，只有其数值具有相应含义。下面列出并核对数值与状态的实际对应关系。

# %%
REGIME_VALUES = [-1, 0, 1]  # 分类器输出的取值；下文说明各取值的含义
REGIME_COLUMNS = ["feat_bear", "feat_neutral", "feat_bull"]
REGIME_MEANING = ["range-bound", "transitional", "trending"]

conditional = regime_conditional_features("returns", "trend_regime", regime_values=REGIME_VALUES)
assert sorted(conditional) == sorted(REGIME_COLUMNS), sorted(conditional)
with_interactions = catalog.with_columns(**conditional)

display(
    pl.DataFrame(
        [
            {
                "regime": regime,
                "what the value means": meaning,
                "column the helper named it": name,
                "sessions in this regime": int((with_interactions["trend_regime"] == regime).sum()),
                "sessions where the column is not zero": int((with_interactions[name] != 0).sum()),
            }
            for regime, name, meaning in zip(
                REGIME_VALUES, REGIME_COLUMNS, REGIME_MEANING, strict=True
            )
        ]
    )
)

# %% [markdown]
# 这里要留意两点。按状态统计的交易日数恰好将样本分完，因为每一天都只归入一个状态。分类器把几乎所有交易日都判为过渡期，因此中间一列包含了绝大多数观测，趋势列和震荡列则十分稀疏。后两种状态的系数各自只能靠几百个交易日估计，这相当于程度较轻的混合专家样本不足问题。
#
# 同一行中的两个计数也有差别。若某日属于某一状态，但收益恰好为零，那么它在对应列也为零，因此数非零值会少算该状态的交易日。这不影响模型，因为模型读取的是取值。表中并列展示两个计数，就是为了避免将两者混为一谈。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 本篇要点
#
# 1. **状态特征必须在使用它的折内重新拟合。** 如果先用全样本拟合一次隐马尔可夫模型，再划分各折，每折测试区间的信息都会进入该折状态特征所用的模型参数。正确做法的代价是每折都要拟合一次，而且对于各折共有的交易日，不同折算出的特征值并不一致。
# 2. **应使用滤波概率，避免使用平滑概率。** `predict_proba` 和维特比解码都以整条序列为条件。前向递推只使用截至当时的观测，这些信息在当天计算特征值时已经可得。
# 3. **先看折间的离散程度，再看均值。** 本例中，误差在不同折之间的变化大于不同设计之间的差异。只报平均值会掩盖这一点。无论如何配对，五个嵌套折都不足以支持差异具有统计显著性的结论。
# 4. **混合专家模型按状态硬性分配样本，代价是每个专家可用的训练样本减少。** 每个专家只见过属于自身状态的训练行。测试日一旦被分错，就会交给从未见过该类样本的模型。使用状态概率列的单一模型在状态判断失准时，预测效果会下降，但仍由同一个模型给出预测。
# 5. **状态列基于不纯度的重要性较低，反映了其他特征列已经提供的信息。** 当 `volatility` 已经是特征时，用波动率拟合出的状态概率很少能再提供树无法直接获取的信息。当基础特征本身不含波动率信息时，同一列的重要性排名会更高。
# 6. **核实库中每个表达式接收哪种输入。** 上述目录中有一半表达式读取价格并在内部计算差分。若向这些表达式传入收益率列，仍会得到看似合理的数值，程序也不会报错。
#
# **前文**：`11_hmm_regimes` 拟合了用于生成本篇所用状态概率的模型，`12_wasserstein_regimes` 介绍了聚类这一替代方法。**下一篇**：`14_panel_features` 将分析从单条序列扩展到横截面。
