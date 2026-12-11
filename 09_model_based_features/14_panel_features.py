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
# <a id="panel-features"></a>
#
# # 面板数据特征
#
# **第 9 章 | 第 9.6 节**
#
# **Docker 镜像**：`ml4t`
#
# 此前所有特征都只用一条序列计算。本篇讨论至少需要两条序列才能计算的特征。它们有两种形式，除都需要面板数据外，两者几乎没有共通之处。
#
# **配对特征**读取两条价格序列，并询问：如果两者单独看都不平稳，其某种组合能否平稳？这就是协整问题，由此得到价差、对冲比率和均值回复速度。
#
# **横截面特征**读取同一日期多个资产的某个量，并以该量在这批资产中的相对位置取代原来的水平。同样是四分之一的年化波动率，对国债基金和能源基金的含义不同；看横截面排名，即使不熟悉资产本身，也能分辨它们各处于什么位置。
#
# **学习目标**
#
# - 用两种方法检验一对资产的协整性，解释检验结果不一致的含义。
# - 用卡尔曼滤波估计随时间变化的对冲比率，观察它与全样本回归给出的单一数值在哪些时期不同。
# - 用最初一个时间段估计均值回复半衰期，据此选择计算交易信号的窗口长度，避免用未来数据选窗口。
# - 将时间序列特征转换为横截面排名和相对基准的数值，并判断下游模型需要哪一种。
# - 在资产池内汇总各资产的状态指标，同时避免将单个资产与它自己的未来相比排名。
#
# **书中对应内容**
#
# 第 9 章第 9.6 节（横截面与面板数据特征）。
#
# **预备知识**
#
# `04_kalman_filter` 介绍估计对冲比率的递推方法。`11_hmm_regimes` 介绍末节将要汇总的状态指标。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 面板数据特征：协整配对、横截面排名和资产池层面的汇总指标。
"""Panel features - cointegrated pairs, cross-sectional ranks and universe aggregates."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.engineer.features.cross_asset import (
    beta_to_market,
    co_integration_score,
    correlation_regime_indicator,
    rolling_correlation,
)
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

with warnings.catch_warnings():
    # filterpy 的一个文档字符串含有无效转义序列，Python 只会在首次把模块编译成字节码时报告，之后不再提示。这不影响滤波器的行为。
    warnings.simplefilter("ignore", SyntaxWarning)
    from filterpy.kalman import KalmanFilter

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
MAX_SYMBOLS = 0  # 值设为零时载入资产池中的全部标的
SIGNIFICANCE = 0.05
TRAIN_FRACTION = 0.5
ENTRY_THRESHOLD = 2.0
MINIMUM_LOOKBACK = 20
MINIMUM_SESSIONS = 252
CORRELATION_WINDOW = 60
COINTEGRATION_WINDOW = 120
FEATURE_WINDOW = 60
REGIME_WINDOW = 252
SESSIONS_PER_YEAR = 252

# %% [markdown]
# <a id="the-universe"></a>
#
# ## 资产池
#
# 本篇采用 ETF 资产池。配对需要两条在经济上有理由存在关联的序列，而 ETF 的投资对象通常已经写明这种关联。前半篇主要使用一只能源板块基金和一只原油基金；在精简的测试数据中，则用两只宽基股票基金作为备用配对。

# %%
universe = load_etfs().filter(
    pl.col("timestamp").is_between(pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date())
)
if MAX_SYMBOLS > 0:
    kept = universe["symbol"].unique().sort().to_list()[:MAX_SYMBOLS]
    universe = universe.filter(pl.col("symbol").is_in(kept))

available = set(universe["symbol"].unique().to_list())
DEPENDENT, INDEPENDENT = ("XLE", "USO") if {"XLE", "USO"} <= available else ("SPY", "QQQ")


def pair_frame(dependent: str, independent: str) -> pd.DataFrame:
    # 中文说明
    # 取两只标的均有交易的日期，以日期为索引返回双方收盘价。
    """Closing prices of two symbols on the sessions both traded, indexed by date."""
    columns = []
    for symbol, name in ((dependent, "dependent"), (independent, "independent")):
        columns.append(
            universe.filter(pl.col("symbol") == symbol)
            .select(["timestamp", "close"])
            .rename({"close": name})
            .sort("timestamp")
        )
    joined = columns[0].join(columns[1], on="timestamp", how="inner").drop_nulls()
    frame = joined.to_pandas().set_index("timestamp")
    frame.index = pd.DatetimeIndex(frame.index)
    return frame


pair = pair_frame(DEPENDENT, INDEPENDENT)
train_end = int(len(pair) * TRAIN_FRACTION)

# 显示文字：资产池：`{len(available)}` 只标的，`{universe.height:,}` 行
print(f"Universe: {len(available)} symbols, {universe.height:,} rows")
# 显示文字：配对：`{DEPENDENT}` 对 `{INDEPENDENT}`，共有 `{len(pair):,}` 个共同交易日
print(f"Pair: {DEPENDENT} against {INDEPENDENT}, {len(pair):,} shared sessions")
# 显示文字：开始使用信号前专用于估计的交易日数：`{train_end:,}`
print(f"Sessions used to estimate before any signal is taken: {train_end:,}")
display(pair.tail(3))

# %% [markdown]
# <a id="two-tests-for-one-question"></a>
#
# ## 同一个问题，两种检验
#
# 如果两条价格序列各自都不平稳，但存在一个平稳的固定组合，就称它们**协整**。这一条件比相关性更强，含义也不同：两条序列可能每天同涨同跌，多年间的差距却能无限扩大。决定价差能否回复的，正是长期是否存在这种漂移。
#
# 两种标准检验从不同方向回答问题。**Engle–Granger 检验**先将一条序列对另一条做回归，再检验残差有无单位根。因此需要选定因变量，若交换双方角色，结果可能不同。**Johansen 检验**把序列视为同一个系统，检验存在多少个平稳组合。两条序列的地位对称，方法还可推广至两条以上。
#
# 此处两种检验都在全样本上运行，这符合本次用途。是否值得交易某个配对，是在开始交易前依据当时已有历史提出的问题；此处的检验结论并不是特征，也不会进入设计矩阵。下面的信号实际读取的各项数据则必须避免使用全样本。

# %%
statistic, p_value, _ = coint(pair["dependent"], pair["independent"], trend="c")[:3]

johansen = coint_johansen(pair[["dependent", "independent"]].to_numpy(), det_order=0, k_ar_diff=1)
trace_statistics = johansen.lr1
critical_values = johansen.cvt[:, 1]
johansen_rejects = bool(trace_statistics[0] > critical_values[0])
johansen_vector = johansen.evec[:, 0]

display(
    pd.DataFrame(
        [
            {
                "test": "Engle-Granger",
                "statistic": statistic,
                "threshold": np.nan,
                "p value": p_value,
                "rejects no cointegration": bool(p_value < SIGNIFICANCE),
            },
            {
                "test": "Johansen, no stationary combination",
                "statistic": trace_statistics[0],
                "threshold": critical_values[0],
                "p value": np.nan,
                "rejects no cointegration": johansen_rejects,
            },
            {
                "test": "Johansen, at most one",
                "statistic": trace_statistics[1],
                "threshold": critical_values[1],
                "p value": np.nan,
                "rejects no cointegration": bool(trace_statistics[1] > critical_values[1]),
            },
        ]
    ).set_index("test")
)

# 显示文字：由 Johansen 第一特征向量得到的对冲比率：`{-johansen_vector[1] / johansen_vector[0]:.4f}`
print(
    f"Hedge ratio implied by the leading Johansen vector: {-johansen_vector[1] / johansen_vector[0]:.4f}"
)

# %% [markdown]
# 这组配对带来的教训，比验证方法本身更有价值。一句话就能解释能源板块基金与原油基金为何相关，但在这一样本中，两种检验都未认定二者协整。从持仓即可看出缘由：一只持有盈利受油价影响的企业股票，另一只持有期货并承担展期成本。展期成本长期累积成漂移，无法通过固定组合消除。
#
# 上面打印的隐含对冲比率有助于理解未通过检验意味着什么。它与回归比率相差甚远。如果找不到平稳组合，第一特征向量也不会估计出这样一个组合：它只是从一个没有稳定方向的系统中，挑出相对没那么糟的方向。不能据此比率建立头寸。
#
# 以下步骤仍然值得逐项走一遍：即使配对未通过检验，每一步都能算出结果，各步的输出也都揭示了这组配对的一些特性。

# %% [markdown]
# <a id="two-hedge-ratios"></a>
#
# ## 两种对冲比率
#
# 构造价差需要一个比率，即持有一单位某资产时，反向应持有多少单位的另一资产。全样本回归给出一个数，滤波器给出一条序列，两者区别事关当时能否使用。
#
# 回归使用了全部数据，因此除了最后一天，任何一个日期都拿不到这个比率。这里报告它，是因为协整检验使用的就是这个数，并且下面的平稳性检验是在由它构造的价差上完成的。
#
# **卡尔曼滤波**将截距和对冲比率视作遵循随机游走的二维状态，每个交易日更新一次。其在交易日 $t$ 的估计只见过截至 $t$ 的数据，这才符合根据比率建立头寸的要求。控制滤波行为的是观测噪声和过程噪声，调节的关键在于两者的比值。过程噪声越大，比率调整越快，能更早跟上真正的结构变化，也更容易追逐噪声。

# %%
MEASUREMENT_NOISE = 1e-3
PROCESS_NOISE = 1e-5

regression = LinearRegression().fit(pair[["independent"]], pair["dependent"])
static_ratio = float(regression.coef_[0])
pair["spread_static"] = pair["dependent"] - static_ratio * pair["independent"]

adf_statistic, adf_p_value = adfuller(pair["spread_static"], autolag="AIC")[:2]


def kalman_hedge_ratio(
    dependent: np.ndarray, independent: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 逐个交易日向前滤波，更新截距和对冲比率。
    """Filter an intercept and a hedge ratio forward, one session at a time."""
    filter_ = KalmanFilter(dim_x=2, dim_z=1)
    filter_.F = np.eye(2)
    filter_.x = np.array([[0.0], [1.0]])
    filter_.P = np.eye(2)
    filter_.R = np.array([[MEASUREMENT_NOISE]])
    filter_.Q = np.eye(2) * PROCESS_NOISE

    intercepts = np.empty(len(dependent))
    ratios = np.empty(len(dependent))
    for step in range(len(dependent)):
        filter_.H = np.array([[1.0, independent[step]]])
        filter_.predict()
        filter_.update(np.array([[dependent[step]]]))
        intercepts[step] = filter_.x[0, 0]
        ratios[step] = filter_.x[1, 0]
    return ratios, intercepts


pair["hedge_ratio"], _ = kalman_hedge_ratio(
    pair["dependent"].to_numpy(), pair["independent"].to_numpy()
)
pair["spread"] = pair["dependent"] - pair["hedge_ratio"] * pair["independent"]

# 显示文字：用全样本回归得到的对冲比率：`{static_ratio:.4f}`
print(f"Hedge ratio from a regression on the whole sample: {static_ratio:.4f}")
# 显示文字：对相应价差做增广 Dickey–Fuller 检验：统计量 `{adf_statistic:.4f}`，p 值 `{adf_p_value:.4f}`
print(
    f"Its spread, augmented Dickey-Fuller: statistic {adf_statistic:.4f}, p value {adf_p_value:.4f}"
)
# 显示文字：滤波对冲比率：范围从 `{pair['hedge_ratio'].min():.4f}` 到 `{pair['hedge_ratio'].max():.4f}`，期末为 `{pair['hedge_ratio'].iloc[-1]:.4f}`
print(
    f"Filtered hedge ratio: from {pair['hedge_ratio'].min():.4f} to "
    f"{pair['hedge_ratio'].max():.4f}, ending at {pair['hedge_ratio'].iloc[-1]:.4f}"
)

# %% [markdown]
# <a id="how-fast-the-spread-comes-back"></a>
#
# ## 价差的回复速度
#
# 对价差拟合一阶自回归模型。模型系数说明偏离原有水平的部分，经过一个交易日后平均还剩多少。将模型写成变化量形式，
#
# $$\Delta s_t = \alpha + \phi\, s_{t-1} + \varepsilon_t$$
#
# 若 $\phi$ 为负，表示价差受到拉回其原有水平的力量。**半衰期**是偏离幅度预计缩减一半所需的交易日数，计算式为 $-\ln 2 / \ln(1 + \phi)$。若 $\phi$ 非负，则没有回拉力量，也没有可报告的半衰期。
#
# 下面将用半衰期确定计算交易信号均值和标准差的窗口长度，因此只用样本最初的 `TRAIN_FRACTION` 来估计。如果用全样本来选择窗口长度，就会有少量信息泄漏。因为看似普通的长度也属于模型参数，这类泄漏很容易被忽视。


# %%
def estimate_half_life(spread: pd.Series) -> float:
    # 中文说明
    # 从一阶自回归模型估计偏离幅度衰减一半所需的交易日数。
    """Sessions over which half a deviation decays, from an autoregression of order one."""
    level = spread.dropna()
    change = level.diff().dropna()
    lagged = level.shift(1).dropna().loc[change.index]

    coefficient = float(
        LinearRegression().fit(lagged.to_numpy().reshape(-1, 1), change.to_numpy()).coef_[0]
    )
    if coefficient >= 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log1p(coefficient))


half_life_train = estimate_half_life(pair["spread"].iloc[:train_end])
half_life_full = estimate_half_life(pair["spread"])
LOOKBACK = max(int(2 * half_life_train), MINIMUM_LOOKBACK)

# 显示文字：在最初时间段估计的半衰期：`{half_life_train:.1f}` 个交易日
print(f"Half-life on the first block: {half_life_train:.1f} sessions")
# 显示文字：全样本半衰期，仅供对照：`{half_life_full:.1f}` 个交易日
print(f"Half-life on the whole sample, for comparison only: {half_life_full:.1f} sessions")
# 显示文字：信号窗口长度为首段半衰期的两倍：`{LOOKBACK}` 个交易日
print(f"Signal window, twice the first block's half-life: {LOOKBACK} sessions")

# %% [markdown]
# 两个半衰期并不相同，其差距说明，若使用另一段数据，窗口长度会随之变化到何种程度。作为估计值，两者并无谁更正确；但在必须选定窗口的当时，只有第一个估计值可用。

# %% [markdown]
# <a id="from-spread-to-position"></a>
#
# ## 从价差到头寸
#
# 将价差与其近期历史相比来构造信号：减去滚动均值，再除以滚动标准差，结果便以其自身波动幅度为单位。价差低于近期均值 `ENTRY_THRESHOLD` 个标准差时，建立价差多头，即做多因变量对应资产，同时做空 `hedge_ratio` 单位的另一资产，直到价差反向穿越均值时平仓。
#
# 均值与标准差都滚动计算，均使用上一步选定的窗口，因此每个数值在相应交易日均可取得。头寸由前一日递推而来，不能简单用一次向量运算替代：开仓后，只要价差还没有回复，就必须继续持有。

# %%
rolling_mean = pair["spread"].rolling(LOOKBACK).mean()
rolling_deviation = pair["spread"].rolling(LOOKBACK).std()
pair["spread_mean"] = rolling_mean
pair["upper_band"] = rolling_mean + ENTRY_THRESHOLD * rolling_deviation
pair["lower_band"] = rolling_mean - ENTRY_THRESHOLD * rolling_deviation
pair["z_score"] = (pair["spread"] - rolling_mean) / rolling_deviation

scores = pair["z_score"].to_numpy()
position = np.zeros(len(pair), dtype=np.int64)
held = 0
for step in range(1, len(pair)):
    if step < train_end:
        continue
    if scores[step] < -ENTRY_THRESHOLD:
        held = 1
    elif scores[step] > ENTRY_THRESHOLD:
        held = -1
    elif held * scores[step] > 0:
        held = 0
    position[step] = held

pair["position"] = position

held_positions = pair["position"].to_numpy()
previous_positions = np.concatenate([[0], held_positions[:-1]])
entries = int(((held_positions != previous_positions) & (held_positions != 0)).sum())

# 显示文字：有未平头寸的交易日数：`{int((held_positions != 0).sum()):,}`
print(f"Sessions with a position open: {int((held_positions != 0).sum()):,}")
# 显示文字：开仓次数，反向开仓计作一次新开仓：`{entries:,}`
print(f"Entries, counting a reversal as a new one: {entries:,}")

# %%
fig, axes = plt.subplots(4, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(pair.index, pair["dependent"], linewidth=0.8, color=COLORS["blue"], label=DEPENDENT)
ax.plot(pair.index, pair["independent"], linewidth=0.8, color=COLORS["copper"], label=INDEPENDENT)
# 显示文字：美元
ax.set_ylabel("US dollars")
# 显示文字：两只有理由同步波动的基金
ax.set_title("Two funds with a reason to move together", fontsize=9)
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(pair.index, pair["hedge_ratio"], linewidth=0.9, color=COLORS["blue"], label="filtered")
# 显示文字：全样本
ax.axhline(static_ratio, color=COLORS["amber"], linestyle="--", linewidth=0.9, label="whole sample")
# 显示文字：卖空份额
ax.set_ylabel("Units held short")
# 显示文字：滤波对冲比率随时间变化，全样本回归比率保持固定
ax.set_title("The filtered hedge ratio moves; the regression cannot", fontsize=9)
ax.legend(fontsize=7)

ax = axes[2]
ax.plot(pair.index, pair["spread"], linewidth=0.8, color=COLORS["blue"])
ax.plot(pair.index, pair["spread_mean"], linewidth=0.8, color=COLORS["amber"], linestyle="--")
ax.fill_between(
    pair.index, pair["lower_band"], pair["upper_band"], alpha=0.2, color=COLORS["silver_muted"]
)
ax.set_ylabel("US dollars")
# 显示文字：将价差与按其近期波动程度画出的区间比较
ax.set_title("The spread against a band of its own recent variability", fontsize=9)

ax = axes[3]
ax.plot(pair.index, pair["z_score"], linewidth=0.8, color=COLORS["blue"])
for level in (-ENTRY_THRESHOLD, ENTRY_THRESHOLD):
    ax.axhline(level, color=COLORS["negative"], linestyle="--", linewidth=0.7)
ax.axhline(0, color=COLORS["recede"], linewidth=0.7)
ax.axvline(pair.index[train_end], color=COLORS["neutral"], linestyle=":", linewidth=0.9)
# 显示文字：标准差倍数
ax.set_ylabel("Standard deviations")
ax.set_xlabel("Session")
# 显示文字：触及虚线时开仓，回穿均线时平仓
ax.set_title("Entries at the dashed lines, exits at the crossing", fontsize=9)

# 显示文字：`{DEPENDENT}` 对 `{INDEPENDENT}`：价差、波动区间和信号
fig.suptitle(f"{DEPENDENT} against {INDEPENDENT}: spread, band and signal")
# 显示文字：四幅图上下排列，均为同一对基金。第一幅显示两条价格序列。第二幅把随时间变化的滤波比率与代表全样本回归的水平虚线画在一起，两者在不少较长时间段内相去甚远。第三幅绘制价差，并用阴影标出滚动均值虚线两侧的波动区间。最下幅画价差的标准化偏离值，零线上下的虚线是开仓阈值，竖向点线标明估计阶段结束。
show_with_alt(
    fig,
    "Four stacked panels for one pair of funds. The top plots both price series. The second "
    "plots the filtered hedge ratio as a moving line against a flat dashed line for the "
    "whole-sample regression, and the two are far apart for long stretches. The third plots the "
    "spread with a shaded band around a dashed rolling mean. The bottom plots the spread's "
    "standardized deviation with dashed entry lines above and below zero and a dotted vertical "
    "line where the estimation block ends.",
)

# %% [markdown]
# <a id="what-the-position-would-have-returned"></a>
#
# ## 实际持有该头寸会获得什么收益
#
# 在交易日 $t$ 内实际持有的是一份因变量对应的基金，以及方向相反的 $\beta_{t-1}$ 份另一基金，因为 $\beta_{t-1}$ 是前一个交易日收盘时滤波器已经给出的比率。按美元计的损益是两只基金各自的价格变动按上述持仓份额加权：
#
# $$\Delta P_t - \beta_{t-1}\, \Delta Q_t$$
#
# 要表示为收益率，再除以两条腿占用的总资金，即第一只基金一份的价值，加上第二只基金 $|\beta_{t-1}|$ 份的价值。
#
# 这里刻意没有采用 `spread` 列的一阶差分。$t$ 时的价差由 $\beta_t$ 定义，对它做差分，就会把当日价格变动和对冲比率自身的变化混在一起。投资者无法按本日收盘才知道的比率预先调仓。只有在滤波比率不变时，两种算法才相同。
#
# 这里也没有将两个基金的收益率直接相减。收益率之差对应两条腿投入相等美元金额的损益，衡量的是等金额对冲，完全没有用到估计出的份额比率。策略可以自行决定采用哪种对冲，但估计了一种，报告损益时却用另一种，并不成立。
#
# 这里有三个来自设计本身、无法在本例中修补的局限。没有计入交易成本和滑点，而价差策略的交易频率足以让二者产生影响。假设做空一腿所需的券源随时可得，借券成本为零。另一个局限是配对本身也参考了同一段历史选出，后面的筛选部分会讨论这一点。

# %%
evaluated = pair.index >= pair.index[train_end]

profit = pair["position"].shift(1) * (
    pair["dependent"].diff() - pair["hedge_ratio"].shift(1) * pair["independent"].diff()
)
committed = pair["dependent"].shift(1) + pair["hedge_ratio"].shift(1).abs() * pair[
    "independent"
].shift(1)
pair["strategy_return"] = (profit / committed).fillna(0.0)

realized = pair.loc[evaluated, "strategy_return"]
curve = (1.0 + realized).cumprod()

display(
    pd.DataFrame(
        [
            {
                "sessions evaluated": int(len(realized)),
                "sessions with a position": int((pair.loc[evaluated, "position"] != 0).sum()),
                "total return": float(curve.iloc[-1] - 1.0),
                "annualized mean return": float(realized.mean() * SESSIONS_PER_YEAR),
                "annualized volatility": float(realized.std() * np.sqrt(SESSIONS_PER_YEAR)),
                "deepest drawdown": float((curve / curve.cummax() - 1.0).min()),
            }
        ]
    ).T.rename(columns={0: DEPENDENT + " against " + INDEPENDENT})
)

# %% [markdown]
# 此处最值得看的是开仓次数，这也是本节的结论。以月计的半衰期会给出约一年的窗口，如此宽的区间很少被突破。结果是在评估覆盖的若干年里只开仓几次，却有超过一半的交易日都在持仓。这实际上是在长期押注价差将往某个方向运动，已经失去均值回复策略的含义。前面的检验没有发现平稳组合时，就已经预示了这种结果。
#
# 因此，这个收益率不能用来证明方法有效。整段表现只是由那么几次交易组成的一条实现路径，交易数可以直接从开仓计数读出。真正值得记住的数字是回撤：它显示了持仓者这样长时间等待价差回复所承受的风险，而该价差本身缺乏保证这种回复的机制。

# %% [markdown]
# <a id="screening-and-what-a-screen-costs"></a>
#
# ## 配对筛选及其代价
#
# 对六对候选资产实施同样的两种检验，每一对都有明确的经济联系。表格要说明的是，有理由提出假设不等于有证据支持，两种检验也并非总能达成一致。
#
# 表格还看不出筛选本身的代价。以同一显著性水平检验六组配对，只报告通过的那一组，会让报告中的显著性水平产生误导。即使六项检验独立，只要零假设均为真，至少一次误拒的概率也远高于任一单项检验的水平。本例不再另作校正；解读时应知道，通过一道多候选筛选所跨过的门槛，比单独检验某一配对更低，其价差还需接受筛选时未见过的数据检验。

# %%
CANDIDATE_PAIRS = [
    ("GLD", "SLV", "gold against silver"),
    ("XLE", "USO", "energy equity against crude oil"),
    ("QQQ", "SMH", "the Nasdaq 100 against semiconductors"),
    ("SPY", "VTI", "the S&P 500 against the total market"),
    ("TLT", "IEF", "long against intermediate Treasuries"),
    ("EEM", "VWO", "two emerging market funds"),
]

screen_rows = []
for dependent, independent, description in CANDIDATE_PAIRS:
    if not {dependent, independent} <= available:
        continue
    candidate = pair_frame(dependent, independent)
    if len(candidate) < MINIMUM_SESSIONS:
        continue

    candidate_p_value = coint(candidate["dependent"], candidate["independent"], trend="c")[1]
    candidate_johansen = coint_johansen(
        candidate[["dependent", "independent"]].to_numpy(), det_order=0, k_ar_diff=1
    )
    ratio = float(
        LinearRegression().fit(candidate[["independent"]], candidate["dependent"]).coef_[0]
    )
    spread = candidate["dependent"] - ratio * candidate["independent"]

    screen_rows.append(
        {
            "pair": f"{dependent} / {independent}",
            "why it might hold": description,
            "sessions": len(candidate),
            "Engle-Granger p value": candidate_p_value,
            "Johansen rejects": bool(candidate_johansen.lr1[0] > candidate_johansen.cvt[0, 1]),
            "hedge ratio": ratio,
            "half-life in sessions": estimate_half_life(spread),
        }
    )

screen = pd.DataFrame(screen_rows).set_index("pair")
display(screen)

# 显示文字：两种检验均拒绝“无协整”零假设的配对数：`{int(((screen['Engle-Granger p value'] < SIGNIFICANCE) & screen['Johansen rejects']).sum())}`
print(
    f"Pairs both tests reject no cointegration for: {int(((screen['Engle-Granger p value'] < SIGNIFICANCE) & screen['Johansen rejects']).sum())}"
)
# 显示文字：仅一种检验拒绝该零假设的配对数：`{int(((screen['Engle-Granger p value'] < SIGNIFICANCE) ^ screen['Johansen rejects']).sum())}`
print(
    f"Pairs exactly one test rejects for: {int(((screen['Engle-Granger p value'] < SIGNIFICANCE) ^ screen['Johansen rejects']).sum())}"
)

# %% [markdown]
# 先看表格下方打印的两个计数。在本样本及给定显著性水平上，没有任何配对通过 Engle–Granger 检验，仅有一组被 Johansen 检验单独判定为协整。六个都有道理的候选，只出现一个微弱信号。这比列出一张成功案例表更有启发，恰恰因为原先提出这些配对的理由并不差。
#
# 半衰期这一列回答的是有别于“关系是否存在”的问题。若半衰期只有几个交易日，回复过程中有足够的机会进出场。这里所有半衰期都以月计，即使最短的也得跨季持仓，而这一个季度里，两者的关系可能已出于历史检验无法预见的原因发生变化。适于交易的配对需要同时满足两点：价差会回复，并且回复得够快。

# %% [markdown]
# <a id="the-same-features-as-library-expressions"></a>
#
# ## 用库表达式构造相同特征
#
# 上面的配对分析逐对使用 statsmodels 和 numpy 展开编写。`ml4t-engineer` 将滚动版本封装为 Polars 表达式，这种形式适合批量处理多个配对的流水线：`rolling_correlation` 和 `beta_to_market` 读取收益率列，`co_integration_score` 读取价格列，`correlation_regime_indicator` 则读取相关系数列，并为其水平生成标志。
#
# 这些表达式不能替代上面的协整检验。滚动得分描述的是某个窗口内的状况；协整断言的是一段较长时期内存在某种稳定关系。两者回答不同的问题。

# %%
LIBRARY_PAIR = ("GLD", "SLV") if {"GLD", "SLV"} <= available else (DEPENDENT, INDEPENDENT)

library = (
    pair_frame(*LIBRARY_PAIR)
    .pipe(pl.from_pandas, include_index=True)
    .rename({"dependent": "first_close", "independent": "second_close"})
    .with_columns(
        first_return=pl.col("first_close").pct_change(),
        second_return=pl.col("second_close").pct_change(),
    )
    .drop_nulls()
    .with_columns(
        correlation=rolling_correlation("first_return", "second_return", window=CORRELATION_WINDOW),
        beta=beta_to_market("second_return", "first_return", window=CORRELATION_WINDOW),
        cointegration_score=co_integration_score(
            "first_close", "second_close", window=COINTEGRATION_WINDOW
        ),
    )
)
library = library.with_columns(**correlation_regime_indicator("correlation"))

# 显示文字：使用库计算的配对：`{LIBRARY_PAIR[0]}` 对 `{LIBRARY_PAIR[1]}`，共 `{library.height:,}` 个交易日
print(f"Library pair: {LIBRARY_PAIR[0]} against {LIBRARY_PAIR[1]}, {library.height:,} sessions")
display(
    library.select(["correlation", "beta", "cointegration_score"])
    .describe()
    .filter(pl.col("statistic").is_in(["mean", "std", "min", "max"]))
)
display(library.select(pl.col("^corr_regime.*$")).mean())

# %% [markdown]
# <a id="a-level-replaced-by-a-position"></a>
#
# ## 从绝对水平转为相对位置
#
# 后半篇转而改变特征计算所跨越的维度。这里没有滚动窗口：每次读取同一天多个资产的数据，返回每只资产当天在这批资产中的相对位置。
#
# 同一思路有三种实现，不能互换。**排名**是一个整数位次，上限取决于资产数，不反映资产之间相差多远。**百分位**以排名除以资产数，让十只资产的池与五百只资产的池也可比较。**z 分数**先减横截面均值，再除以横截面标准差，保留距离，也保留离群值。若某天某只资产的变动幅度是其他资产的五倍，三种指标中只有它能反映这一点。
#
# 三者都不会用到未来日期。值得明确这一点，因为它看似和本章其他地方一样引出因果性的问题，答案却不同：横截面操作只沿同一日期横向读取资产，不管还做了什么运算，本身都不会沿时间向前看。

# %%
RANK_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "XLE", "XLF", "XLV"]
selected = [symbol for symbol in RANK_SYMBOLS if symbol in available]

panel = (
    universe.filter(pl.col("symbol").is_in(selected))
    .select(["timestamp", "symbol", "close"])
    .sort(["symbol", "timestamp"])
    .with_columns(returns=pl.col("close").pct_change().over("symbol"))
    .with_columns(
        momentum=pl.col("returns").rolling_mean(FEATURE_WINDOW).over("symbol"),
        volatility=pl.col("returns").rolling_std(FEATURE_WINDOW).over("symbol")
        * np.sqrt(SESSIONS_PER_YEAR),
    )
    .drop_nulls()
    .with_columns(
        momentum_rank=pl.col("momentum").rank().over("timestamp"),
        volatility_rank=pl.col("volatility").rank().over("timestamp"),
        momentum_percentile=(pl.col("momentum").rank().over("timestamp") - 1)
        / (pl.col("momentum").count().over("timestamp") - 1),
        momentum_z_score=(pl.col("momentum") - pl.col("momentum").mean().over("timestamp"))
        / pl.col("momentum").std().over("timestamp"),
    )
)

# 显示文字：面板数据：`{panel['symbol'].n_unique()}` 只标的，`{panel.height:,}` 行
print(f"Panel: {panel['symbol'].n_unique()} symbols, {panel.height:,} rows")
snapshot_date = panel["timestamp"].unique().sort().to_list()[-REGIME_WINDOW]
display(
    panel.filter(pl.col("timestamp") == snapshot_date)
    .select(["symbol", "momentum", "momentum_rank", "momentum_percentile", "momentum_z_score"])
    .sort("momentum_rank")
)

# %% [markdown]
# 比较快照表的最后两列。无论原始动量值如何，依照定义，每增加一只资产百分位就均匀前进一格。z 分数则不是这样；当几个 z 分数挤在一起时，百分位仍会给原本极为相近的资产划出明显次序。这正是取舍所在：丢弃距离使排名更稳健，也使它可能产生误导。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)
HIGHLIGHT = [symbol for symbol in ("SPY", "GLD", "XLE") if symbol in selected]
palette = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

for symbol, color in zip(HIGHLIGHT, palette, strict=False):
    series = panel.filter(pl.col("symbol") == symbol).to_pandas()
    axes[0].plot(
        series["timestamp"],
        series["momentum_percentile"],
        linewidth=0.8,
        color=color,
        label=symbol,
    )
    axes[1].plot(
        series["timestamp"], series["volatility_rank"], linewidth=0.8, color=color, label=symbol
    )

axes[0].axhline(0.5, color=COLORS["recede"], linestyle="--", linewidth=0.7)
axes[0].set_ylabel("Percentile")
# 显示文字：在整个资产池中比较动量
axes[0].set_title("Momentum measured against the rest of the universe", fontsize=9)
axes[0].legend(fontsize=7)

# 显示文字：排名
axes[1].set_ylabel("Rank")
axes[1].set_xlabel("Session")
# 显示文字：波动率排名，第一名为资产池中最平稳者
axes[1].set_title("Volatility rank, where one is the calmest of the universe", fontsize=9)

# 显示文字：无论市场如何波动，横截面排名的取值都有边界
fig.suptitle("A cross-sectional feature is bounded whatever the market does")
# 显示文字：两幅上下排列的图跟踪三只基金。上图绘制各基金的动量百分位，以二分之一处虚线为参照，各线走遍整个区间且频繁交叉。下图绘制波动率排名，呈整数阶梯状，有时连续数月保持同一名次。
show_with_alt(
    fig,
    "Two stacked panels tracking three funds. The top plots each fund's momentum percentile "
    "against a dashed line at one half; the lines travel the full range and cross often. The "
    "bottom plots each fund's volatility rank, which steps between integer levels and holds "
    "for months at a time.",
)

# %% [markdown]
# 下图的排名长时间不变，偶尔跳一格，其统计特性已不同于原始序列。滚动标准差每个交易日都可能变化，排名却只有在先后次序变化时才改变。下游模型读取排名时看到的是阶梯函数，读取原始波动率时看到的则是连续变化的序列。应选哪一个，取决于要问某只资产波动有多大，还是想识别哪些资产波动更大。

# %% [markdown]
# <a id="a-level-replaced-by-a-difference-from-a-benchmark"></a>
#
# ## 从绝对水平转为相对基准的差异
#
# 另一种给特征加入参照的方法，是扣除基准的同一项指标，保留有意义的单位。动量减去市场动量，所得仍是相同单位的动量，只是剔除了各资产共同经历的部分。资产波动率除以市场波动率则是比值，大于一表示该资产比市场波动更剧烈。
#
# 应用减法还是除法，取决于基准成分怎样进入该特征。动量是收益率之和，市场项以加法形式进入，因此用减法剔除。波动率是一种尺度，市场压力以乘法放大它，因此比值能消去这个尺度，简单作差则不能。

# %%
BENCHMARK = "SPY" if "SPY" in selected else selected[0]
COMPARED = "XLE" if "XLE" in selected else selected[-1]

benchmark = (
    panel.filter(pl.col("symbol") == BENCHMARK)
    .select(["timestamp", "momentum", "volatility"])
    .rename({"momentum": "market_momentum", "volatility": "market_volatility"})
)

relative = panel.join(benchmark, on="timestamp", how="inner").with_columns(
    momentum_less_market=pl.col("momentum") - pl.col("market_momentum"),
    volatility_over_market=pl.col("volatility") / pl.col("market_volatility"),
)

compared = relative.filter(pl.col("symbol") == COMPARED).to_pandas()

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

# 显示文字：基金自身
axes[0].plot(
    compared["timestamp"],
    compared["momentum"],
    linewidth=0.8,
    color=COLORS["blue"],
    label="its own",
)
# 显示文字：扣除市场动量后
axes[0].plot(
    compared["timestamp"],
    compared["momentum_less_market"],
    linewidth=0.8,
    color=COLORS["copper"],
    label="less the market's",
)
axes[0].axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.7)
# 显示文字：日均收益率
axes[0].set_ylabel("Mean daily return")
# 显示文字：扣除市场成分后留下基金特有的部分
axes[0].set_title("Subtracting the market leaves what was specific to the fund", fontsize=9)
axes[0].legend(fontsize=7)

axes[1].plot(
    compared["timestamp"],
    compared["volatility_over_market"],
    linewidth=0.8,
    color=COLORS["blue"],
)
axes[1].axhline(1.0, color=COLORS["recede"], linestyle="--", linewidth=0.7)
# 显示文字：比率
axes[1].set_ylabel("Ratio")
axes[1].set_xlabel("Session")
# 显示文字：以市场波动率的倍数表示基金波动率
axes[1].set_title("Volatility as a multiple of the market's, not a difference", fontsize=9)

# 显示文字：`{COMPARED}` 与 `{BENCHMARK}`：用适合比较的单位
fig.suptitle(f"{COMPARED} against {BENCHMARK}, in units that survive the comparison")
# 显示文字：两幅图均以 `{COMPARED}` 为对象。上图对照绘制其自身动量与扣除 `{BENCHMARK}` 动量后的结果，虚线表示零；市场自身变动越大，两条线分得越开。下图绘制其波动率与市场波动率的比值，以一为虚线，大部分样本期比值都高于一。
show_with_alt(
    fig,
    f"Two stacked panels for {COMPARED}. The top plots its own momentum and its momentum less "
    f"{BENCHMARK}'s, both against a dashed zero line; the two diverge most where the market "
    "itself moved. The bottom plots the ratio of its volatility to the market's against a "
    "dashed line at one, and the ratio stays above one for most of the sample.",
)

# %% [markdown]
# 下图能改变对数据的理解。在全市场遭遇抛售时，比值接近一说明该基金的波动并不高于其他资产。绝对波动率看不出这一点，因为当时所有资产的绝对波动率都很高。

# %% [markdown]
# <a id="one-measure-aggregated-across-the-universe"></a>
#
# ## 在整个资产池内汇总同一项指标
#
# 最后一种构造把逐资产计算的状态指标汇总成资产池层面的特征。下面三项汇总分别回答关于同一日期的不同问题：
#
# - 各资产压力的**均值**，表示整体水平。
# - **广度**，即压力超过阈值的资产占比，可区分只有少数资产承压和全体都在承压。
# - **离散度**，即资产间的横截面标准差。各资产一致行动时离散度低，资产池出现分化时则高。
#
# 这里逐资产计算的量，是该资产当前波动率在最近 `REGIME_WINDOW` 个交易日窗口内的排名，用来代替 `11_hmm_regimes` 生成的状态滤波概率。之所以能避免泄漏，关键在 `rolling_rank`：如果在每只资产的全部历史中排名，今天的波动率就会被拿去与多年后才出现的观测相比较。这样得到的序列看起来很像状态指标，却只有最后一天的值在当天能够取得。

# %%
STRESS_THRESHOLD = 0.7

stress = (
    panel.select(["timestamp", "symbol", "volatility"])
    .sort(["symbol", "timestamp"])
    .with_columns(
        stress=pl.col("volatility").rolling_rank(window_size=REGIME_WINDOW).over("symbol")
        / REGIME_WINDOW
    )
    .drop_nulls()
)

aggregates = (
    stress.group_by("timestamp")
    .agg(
        mean_stress=pl.col("stress").mean(),
        breadth=(pl.col("stress") > STRESS_THRESHOLD).mean(),
        dispersion=pl.col("stress").std(),
        assets=pl.len(),
    )
    .sort("timestamp")
)

benchmark_level = (
    universe.filter(pl.col("symbol") == BENCHMARK)
    .select(["timestamp", "close"])
    .sort("timestamp")
    .with_columns(cumulative=(pl.col("close") / pl.col("close").first() - 1.0) * 100)
)

aggregated = aggregates.join(
    benchmark_level.select(["timestamp", "cumulative"]), on="timestamp", how="inner"
).to_pandas()

# 显示文字：汇总行数：`{len(aggregated):,}`，每日资产数从 `{aggregates['assets'].min()}` 至 `{aggregates['assets'].max()}`
print(
    f"Aggregate rows: {len(aggregated):,}, assets per date: {aggregates['assets'].min()} to {aggregates['assets'].max()}"
)
display(aggregates.select(["mean_stress", "breadth", "dispersion"]).describe())

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

axes[0].plot(
    aggregated["timestamp"], aggregated["cumulative"], linewidth=0.8, color=COLORS["neutral"]
)
axes[0].set_ylabel("Percent")
# 显示文字：`{BENCHMARK}` 的累计收益，供参照
axes[0].set_title(f"{BENCHMARK} cumulative return, for context", fontsize=9)

axes[1].fill_between(
    aggregated["timestamp"], 0, aggregated["breadth"], alpha=0.4, color=COLORS["copper"]
)
axes[1].set_ylabel("Fraction")
# 显示文字：广度：资产池中有多大比例进入各自的高压区间
axes[1].set_title("Breadth: how much of the universe is in its own high-stress range", fontsize=9)

axes[2].plot(aggregated["timestamp"], aggregated["dispersion"], linewidth=0.8, color=COLORS["blue"])
# 显示文字：标准差
axes[2].set_ylabel("Standard deviation")
axes[2].set_xlabel("Session")
# 显示文字：离散度：资产池内各资产的承压情况是否一致
axes[2].set_title("Dispersion: whether the universe agrees about the stress", fontsize=9)

# 显示文字：对同一个逐资产指标做三种汇总，各自反映不同问题
fig.suptitle("Three aggregates of one per-asset measure, each saying something different")
# 显示文字：三幅上下排列的图。上图绘制 `{BENCHMARK}` 的累计收益。中图用填色曲线表示资产池中处于自身高压区间的比例；在上图出现急跌时，该比例上升到接近一。下图绘制压力指标的横截面离散度，在压力广度最高时反而下降。
show_with_alt(
    fig,
    f"Three stacked panels. The top plots {BENCHMARK}'s cumulative return. The middle fills the "
    "fraction of the universe in its own high-stress range, which rises to near one during the "
    "sharp declines above it. The bottom plots the cross-sectional dispersion of the stress "
    "measure, which falls when the breadth is at its highest.",
)

# %% [markdown]
# 在极端情形下，广度与离散度反向变化，这正是要同时保留二者的原因。当所有资产都承压，广度接近一，资产间已没有多少分歧，因此离散度降至接近零。高离散度说明有些资产正在承压而另一些没有，是性质不同的市场环境，不能简单理解为同一种压力的较温和版本。
#
# 两者都根据向后看的窗口排名计算，因此在其描述的交易日当天均可取得。它们都不是状态概率：排名告诉你今天的数值在同一资产过去 `REGIME_WINDOW` 个交易日中处于什么位置，拟合模型给出的则是考虑所有已观测数据后某种状态出现的可能性。不论采用哪一种作为输入，汇总机制都相同，这正是本节要演示的内容。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 本篇要点
#
# 1. **协整检验的是长期漂移。** 两只基金可以每天紧密联动，却同时未能通过两种检验。仅一只基金需要支付展期成本，就足以造成这种情况。经济理由是开始筛选的起点，不能当作证据。六组有充分理由的配对，在此处使用的水平上没有一组使 Engle–Granger 检验拒绝无协整的零假设。
# 2. **Engle–Granger 与 Johansen 可能给出不同结论，这种差异本身就有信息。** 前者需要选一个因变量，后者把两条序列视为一个系统。若只有一种检验拒绝零假设，说明对两者关系的判断取决于提问方式。
# 3. **实际持仓使用的对冲比率应当经过前向滤波。** 全样本回归只给出一个数，在最后一天之前都不可得。卡尔曼递推生成一条随时间变化的序列，选择过程噪声大小，就是在尽快跟上真实变化与追逐观测噪声之间取舍。
# 4. **窗口长度也是参数，同样可能泄漏未来信息。** 用来确定信号窗口的半衰期只在首段样本上估计。用全样本选择长度会造成一种不易觉察的信息泄漏。
# 5. **应按实际持仓计算损益。** 用前一交易日的持仓份额对两条腿的价格变动加权，才是当日损益。对采用时变比率的价差直接做差分，会把比率自身的变化算进去；将两只基金的收益率相减，得到的是等金额两腿持仓的损益，与估计出的份额对冲比率并不相同。
# 6. **排名、百分位和 z 分数舍弃的信息不同。** 排名和百分位丢弃资产之间的距离，因此更稳健，但也会把本来差异极小的资产人为区分开。
# 7. **同一天做横截面运算不会读取未来，对单个资产按自身历史排名却可能如此。** 前者沿资产维度读取同一日期；后者沿时间维度排名，需要像其他时间序列特征一样限制在向后看的窗口内。
#
# **上一篇**：`13_regime_as_feature` 将市场状态列用于下游模型。
# **下一篇**：`case_study_temporal_summary` 汇总本章各笔记本的产出。
