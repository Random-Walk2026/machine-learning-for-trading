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
# <a id="structural-break-detection"></a>
#
# # 结构突变检测
#
# **第 9 章｜第 9.1 节**
#
# **Docker 镜像**：`ml4t`
#
# **结构突变**是指从某一天起，生成序列的过程发生改变。平均水平可能迁移，典型波动幅度可能改变，相邻观测的依赖关系也可能改变。用较早样本拟合的模型仍在描述一种已不再发生的过程，因此建模前值得定位突变，建模后也应持续监测。
#
# 本篇由具体到一般介绍三种方法：只允许一次突变的检验、能定位多次突变的分段，以及利用候选日期前后两段的比较统计量、从样例学习突变形态的分类器。
#
# **学习目标**
#
# - 使用能够自行估计突变日期的检验检查价格序列，无须事先指定日期。
# - 将长序列分为若干段，使每段内部均值稳定，并解读分段产生的日期。
# - 将检测到的突变整理成模型可在某日读取的特征列，不使用该日之后的信息。
# - 当新观测到来时，分别用累计证据的统计量和只看近期窗口的统计量监测突变，并说明两者的适用场景。
# - 构建比较相邻窗口均值、离散程度、整体分布与依赖关系的统计量，将它们组合成一个检测器。
#
# **对应书中内容**
#
# 第 9 章第 9.1 节（诊断与平稳性特征）。
#
# **先修知识**
#
# 平稳性与 ADF 检验见 `01_visual_diagnostics`。应熟悉假设检验以及 p 值的含义。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 结构突变检测：经典检验、只用当时已知信息的特征，以及分类方法。
"""Structural Break Detection - classical tests, causal features, and classification."""

import logging
import warnings
from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import ruptures as rpt
from arch.unitroot import ZivotAndrews
from IPython.display import display
from lightgbm import LGBMClassifier
from ml4t.engineer.features.statistics import (
    coefficient_of_variation,
    rolling_drift,
    rolling_kl_divergence,
    rolling_wasserstein,
)
from ml4t.engineer.logging import setup_logging
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_curve
from sklearn.model_selection import cross_val_predict, cross_val_score

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# 特征库每次调用打印的耗时反映本机性能，与数据无关。各特征日志器创建时读取该级别，所以要在首次使用前设置。
setup_logging(level=logging.ERROR)
# `ruptures` 每次拟合都会提示默认 jump 参数将改变。下方拟合均显式传参，因此不受默认值变化影响。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ruptures")

# %% tags=["parameters"]
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-series"></a>
#
# ## 示例序列
#
# 例子使用跟踪标普 500 指数的 ETF——SPY。约二十年的日收盘价既涵盖两个公认的突变事件——2008 年信贷危机和 2020 年 3 月停摆——也包含大量未发生突变的常规行情。好的检测器应能区分两者。
#
# `START_DATE` 和 `END_DATE` 限定本篇各方法可读取的交易日。ETF 面板中的 SPY 历史始于 2006 年，指定的起始日期更早，没有进一步限制样本，所以实际范围取决于面板内容。
#
# 收益采用**对数收益率**，即收盘价对数的一阶差分，再换算成百分数。这样多日收益等于每日收益之和，后面的累计统计量就利用这一性质。

# %%
etfs = load_etfs(symbols=["SPY"])

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")

spy = (
    etfs.filter((pl.col("timestamp") >= START.date()) & (pl.col("timestamp") <= END.date()))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

spy_pd = spy.to_pandas().set_index("timestamp")
spy_pd.index = pd.DatetimeIndex(spy_pd.index)
spy_pd["returns"] = np.log(spy_pd["close"]).diff() * 100
returns = spy_pd["returns"].dropna()

# 显示文字：SPY：`{len(spy_pd):,}` 个交易日（`{spy_pd.index.min().date()}` 至 `{spy_pd.index.max().date()}`），共 `{len(returns):,}` 条日收益率
print(
    f"SPY: {len(spy_pd):,} sessions "
    f"({spy_pd.index.min().date()} to {spy_pd.index.max().date()}), "
    f"{len(returns):,} daily returns"
)

# %% [markdown]
# <a id="part-1-finding-breaks-in-a-price-series"></a>
#
# # 第 1 部分：在价格序列中查找突变

# %% [markdown]
# <a id="one-break-with-its-date-estimated-zivot-andrews"></a>
#
# ## 估计一个突变日期：Zivot-Andrews 检验
#
# ADF 在整个样本由同一过程生成的假设下，检验序列是否有单位根。如果样本存在突变，假设会朝特定方向失效：均值仅跳变一次、其余时间平稳的序列，在无法识别这一跳变的检验看来，会像是水平持续游走。ADF 可能因而无法拒绝并不存在的单位根。
#
# **Zivot-Andrews** 放宽了这一假设。它针对每个候选突变日拟合一次 ADF 回归，允许截距和趋势在当日改变，并选取对单位根最不利的日期。原假设是含单位根且没有突变；拒绝它表示序列围绕可发生一次变动的水平和趋势平稳。
#
# 三个设置决定能识别什么。`trend="ct"` 允许水平与斜率同时改变，适用于价格序列的一般情况。`trim` 排除样本首尾的一定比例，本例两端各为百分之十五，因为仅凭寥寥几个观测无法可靠估计突变。`lags=12` 是回归中的滞后差分阶数，要足以吸收日频短期动态，又不能耗费过多观测。


# %%
def run_zivot_andrews(series: pd.Series, name: str) -> dict:
    # 中文说明
    # 运行 Zivot-Andrews 检验并报告选定的突变日期。
    """Run the Zivot-Andrews test and report the break date it selected."""
    series = series.dropna()
    za = ZivotAndrews(series, lags=12, trend="ct", trim=0.15)

    return {
        "series": name,
        "statistic": za.stat,
        "p_value": za.pvalue,
        "critical_1pct": za.critical_values["1%"],
        "critical_5pct": za.critical_values["5%"],
        "rejects_unit_root": bool(za.pvalue < 0.05),
    }


za_results = pd.DataFrame(
    [
        run_zivot_andrews(spy_pd["close"], "SPY close"),
        run_zivot_andrews(returns, "SPY daily return"),
    ]
)
display(za_results)

# %% [markdown]
# 与其他单突变检验一样，解读这一检验时需要注意，未能拒绝原假设会留下两种无法区分的可能：序列有单位根，或者序列有多次突变，单次突变不足以描述它。下一节的方法允许出现多次突变。

# %% [markdown]
# <a id="several-breaks-segmenting-the-series"></a>
#
# ## 多次突变：为序列分段
#
# **分段**采用另一种思路：将序列拆成连续的若干段，选择使所有段内总成本最小的切点。若成本为平方误差，每段的拟合值就是其均值，所以算法寻找的正是平均水平发生移动的位置。
#
# `ruptures` 提供两种实现，主要差别在于需要指定什么：
#
# - **PELT** 要求设定每增加一个突变的惩罚，只要额外分段减少的成本足以补偿惩罚，就会接受。本例的惩罚为样本量的对数乘以序列方差，其形式类似贝叶斯信息准则：方差将惩罚换算到与成本相同的单位，对数则让增加一个突变的代价随样本量缓慢提高。
# - **二元分段**需要预先给定突变数。它递归切分，每次选择使成本下降最多的切点，再用相同方法处理两侧。
#
# `min_size=60` 拒绝短于约一个季度的分段，避免两种算法为了单独一次抛售就耗用一个突变点。

# %%
MIN_SEGMENT = 60
REQUESTED_BREAKS = 4


def detect_multiple_breaks(series: np.ndarray, n_breaks: int, model: str = "l2") -> dict:
    # 中文说明
    # 用两种方法对 *series* 分段：带惩罚的 PELT 和固定切点数量的方法。
    """Segment *series* two ways: PELT under a penalty, and a fixed number of splits."""
    penalty = np.log(len(series)) * series.var()
    pelt = rpt.Pelt(model=model, min_size=MIN_SEGMENT).fit(series).predict(pen=penalty)
    binseg = rpt.Binseg(model=model, min_size=MIN_SEGMENT).fit(series).predict(n_bkps=n_breaks)

    # 两种方法返回的最后一个边界都是序列终点，不计作突变。
    return {"pelt": pelt[:-1], "binseg": binseg[:-1]}


prices = spy_pd["close"].to_numpy()
dates = spy_pd.index
breaks = detect_multiple_breaks(prices, n_breaks=REQUESTED_BREAKS)

# 显示文字：按指定惩罚运行 PELT：发现 `{len(breaks['pelt'])}` 个突变
print(f"PELT, under the penalty: {len(breaks['pelt'])} breaks")
# 显示文字：按指定数量执行二元分段：`{len(breaks['binseg'])}` 个突变
print(f"Binary segmentation, as requested: {len(breaks['binseg'])} breaks")

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

for ax, key, title in [
    (axes[0], "pelt", "PELT chooses how many breaks the penalty will pay for"),
    (axes[1], "binseg", f"Binary segmentation splits {REQUESTED_BREAKS} times as asked"),
]:
    ax.plot(dates, prices, linewidth=0.8, color=COLORS["blue"])
    for position in breaks[key]:
        ax.axvline(dates[position], color=COLORS["negative"], linestyle="--", alpha=0.7)
    ax.set_title(title)
    # 显示文字：美元
    ax.set_ylabel("US dollars")

axes[1].set_xlabel("Session")
# 显示文字：SPY 收盘价平均水平在哪些位置发生变化？
fig.suptitle("Where the average level of the SPY close moves")
# 显示文字：上下两幅图都绘出样本期内的 SPY 收盘价，以垂直虚线标出检测的突变。上图为带惩罚的 PELT，共有八条线，2012 年前没有，四条在 2020 年之后。下图为二元分段，共四条，最早在 2014 年。两幅图都没标出 2008 年谷底或 2020 年急跌。
show_with_alt(
    fig,
    "Two stacked panels, each drawing the SPY closing price over the sample with vertical "
    "dashed lines at the detected breaks. The upper panel, from PELT under a penalty, "
    "carries eight lines, none of them before 2012 and four of them after 2020. The lower "
    "panel, from binary segmentation, carries four lines, the earliest in 2014. Neither "
    "panel marks the 2008 trough or the 2020 drop.",
)

# %% [markdown]
# 两幅图给出的结果不同，这个差异正是要观察的现象。二元分段按预先指定的突变数，在最合适的位置找出相应数量的切点。PELT 则按指定的惩罚确定突变数，增加切点带来的成本降幅须足以抵偿惩罚。两种方法得出的数量都不能视为真实突变数，因为分段本身并未定义这样的数量。它给出的是在所选成本函数和约束下成本最低的划分。
#
# 更能说明问题的是两幅图共同漏掉的事件。两次崩盘都没有被标出，原因在于算法最小化的是价格相对于各段均值的平方误差，而价格在样本期内的涨幅达百分之几百。下方两个数字给出了影响切点选择的两类变动各自的量级。最深回撤远小于各年平均收盘价之间的最大差距，因此切点落在平均价格水平发生变化的位置，两次崩盘发生时都没有出现切点。
#
# 这一结果由问题的设定决定，算法本身并无缺陷。在价格水平序列上使用检测均值变化的成本函数，找到的就是价格水平的变化。要检测波动率突变，需要使用另一条序列和不同的成本函数。这也是本笔记本后续讨论的内容。

# %%
annual_mean = spy_pd["close"].resample("YE").mean()
deepest_fall = (spy_pd["close"].cummax() - spy_pd["close"]).max()
# 显示文字：样本内从峰值跌到谷底的最大落差：`{deepest_fall:,.0f}` 美元
print(f"Deepest peak-to-trough fall in the sample: {deepest_fall:,.0f} dollars")
# 显示文字：任意两年平均收盘价间的最大差距：`{annual_mean.max() - annual_mean.min():,.0f}` 美元
print(
    "Widest gap between two annual average closes: "
    f"{annual_mean.max() - annual_mean.min():,.0f} dollars"
)

# %% [markdown]
# <a id="turning-a-break-into-a-feature-the-reader-could-have-had"></a>
#
# ## 将突变转成当时确实可获得的特征
#
# 以上定位都用到全样本，这对回顾历史是适宜的，却不宜直接生成特征。在 PELT 标出的 2012 年某个交易日，当时看不到随后十二年让它显得像突变的数据。如果把这样得到的切点做成训练列，模型就在读取当时无法知道的日期。
#
# 解决办法是沿时间重新拟合。每到重估日，只在当时已经有的交易日数据上分段，并将本次生成的特征沿用到下一次重估。`REFIT_EVERY` 是重估频率，本例按季，符合这种有一定计算成本的特征在实践中的更新节奏。`LOOKBACK` 是每次所用历史，本例取五年，因为要回答的是当前状态从何时开始，二十年前的突变通常不改变答案，且历史越长拟合成本越高。`LEVEL_WINDOW` 限定突变前后分别取多少数据求均值，以估计水平迁移幅度。
#
# 应明确有限回看期的后果：`sessions_since_break` 在回看边界处被截断。窗口未找到突变，只能说明「五年内未发现」，不能推断此前从未发生。

# %%
LOOKBACK = 1260  # 每次拟合读取的交易日数，约五年
REFIT_EVERY = 63  # 两次拟合间隔的交易日数，约一个季度
LEVEL_WINDOW = 252  # 衡量水平迁移时，在突变两侧分别用于求均值的交易日数


def causal_break_features(series: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    # 中文说明
    # 随样本向前推进重估分段，始终仅读取过去。
    """Refit the segmentation forward through the sample, reading only the past."""
    rows = []
    for stop in range(LOOKBACK, len(series), REFIT_EVERY):
        history = series[stop - LOOKBACK : stop]
        penalty = np.log(len(history)) * history.var()
        found = rpt.Pelt(model="l2", min_size=MIN_SEGMENT).fit(history).predict(pen=penalty)
        # 这些位置是回看窗口内的偏移量，最后一个是窗口终点，不是突变。
        found = [stop - LOOKBACK + position for position in found if position < LOOKBACK]

        last = max(found) if found else None
        row = {
            "timestamp": index[stop],
            "breaks_in_lookback": len(found),
            "break_detected": int(bool(found)),
            "sessions_since_break": stop - last if last is not None else np.nan,
            "level_shift_usd": np.nan,
        }
        if last is not None:
            before = series[max(0, last - LEVEL_WINDOW) : last]
            after = series[last : min(stop, last + LEVEL_WINDOW)]
            if len(before) and len(after):
                row["level_shift_usd"] = after.mean() - before.mean()
        rows.append(row)

    refits = pd.DataFrame(rows).set_index("timestamp")
    # 每次拟合的结果适用于下一次拟合前的各个交易日，所以要把季度记录向前填充到交易日索引。首次拟合前保持缺失，因为当时尚无估计；若用未来结果倒填就会捏造特征。
    return refits.reindex(index, method="ffill")


break_features = causal_break_features(prices, dates)
display(break_features.dropna(how="all").head(10))

# %% [markdown]
# 将最初几行与前面的回顾图对照，可看到全样本切点不会立即显示在表中。必须等某次重估的窗口既包括该日期，又累积足够多后续数据使分段收益超过惩罚，才会显示。`sessions_since_break` 从当时已经可检测到的突变起计，因此某日所标数值在当日上午便能算出。`level_shift_usd` 沿用原序列单位；对未复权价格水平，同样的相对变动在 2008 年和 2024 年会对应不同绝对数值，跨全样本建模需考虑缩放。
#
# `breaks_in_lookback` 在各期重估之间可比，却不能直接与之前的全样本突变数比较。惩罚是样本量对数乘以被分段序列的方差，因而尺度取决于当次窗口的方差。各次重估都使用相同数量的交易日，使这列能够沿时间解读；全样本拟合则按十九年间的方差为切点定价，因此接受的突变少得多。
#
# 这种构造有两点同样适用于其他定期重估的特征。其一，两次重估之间特征呈阶梯状，日频模型连续一个季度可能都看见同一个值，全样本中的变化远少于标的序列。其二，数据增多后，下次重估可能移动以前估出的突变位置，因此这列是持续更新的估计，并非固定不变的事件清单。

# %% [markdown]
# <a id="monitoring-cusum-and-mosum"></a>
#
# ## 在线监测：CUSUM 与 MOSUM
#
# 分段在手头已有的样本上离线回答「突变在哪里」，监测则随新观测到来在线回答「刚刚是否发生了突变」。下面两种统计量都对照同一基准：在样本起始的**预热期**估计一次，将该时期视为有代表性，之后不再重估。因此任一后续日期只用预热期和截至当日的观测，具有因果可用性。
#
# **累计和**（CUSUM）累加每个观测偏离基准均值的差异。没有变化时围绕零上下游走，出现迁移后则沿迁移方向持续漂移并留在那里，因为每个新观测都会加入总和。
#
# **移动和**（MOSUM）只在截至当日的固定宽度窗口内累加相同的偏差，再按基准尺度标准化：
#
# $$M_t = \frac{1}{\hat{\sigma}\sqrt{h}} \sum_{i=t-h+1}^{t} (x_i - \bar{x}_{\text{burn-in}})$$
#
# 项数固定，统计量因而只由最近 $h$ 次观测决定，每来一个新值就会挤掉一个旧值。这是它与 CUSUM 的本质区别。对于**暂时**偏离，窗口移过去之后，影响就会退出统计量，所以 MOSUM 仍适合定位下一次事件。若为幅度 $\Delta$ 的**永久**迁移，影响不会消失，但也不会一直累加：统计量的期望转到 $\Delta\sqrt{h}/\hat{\sigma}$ 并停留，实际统计量则在该值附近波动。若均值持续移动，统计量也会继续变动。固定窗口限制的是*恒定*水平迁移的累计影响，并非任何变动都受同样限制。

# %%
BURN_IN = 252  # 用于估算基准均值和尺度的交易日数
MOSUM_BANDWIDTHS = [20, 50]


def cusum_and_mosum(series: np.ndarray, burn_in: int, bandwidths: list[int]) -> pd.DataFrame:
    # 中文说明
    # 两种监测统计量都使用前 *burn_in* 个观测点确定的固定基准。
    """Both monitoring statistics against a reference fixed on the first *burn_in* points."""
    reference_mean = series[:burn_in].mean()
    reference_std = series[:burn_in].std()
    deviations = series - reference_mean

    out = {"cusum": np.cumsum(deviations)}
    for bandwidth in bandwidths:
        moving = pd.Series(deviations).rolling(bandwidth).sum().to_numpy()
        out[f"mosum_{bandwidth}"] = moving / (reference_std * np.sqrt(bandwidth))

    frame = pd.DataFrame(out)
    frame.iloc[:burn_in] = np.nan  # 预热期用于建立基准，不属于受监测期间
    return frame


monitoring = cusum_and_mosum(returns.to_numpy(), BURN_IN, MOSUM_BANDWIDTHS)
monitoring.index = returns.index

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(returns.index, returns.to_numpy(), linewidth=0.3, alpha=0.5, color=COLORS["blue"])
# 显示文字：SPY 日对数收益率
ax.set_title("SPY daily log return")
ax.set_ylabel("Percent")

ax = axes[1]
ax.plot(monitoring.index, monitoring["cusum"], linewidth=0.8, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：CUSUM 保留此前见到的每次偏差
ax.set_title("CUSUM keeps every deviation it has seen")
# 显示文字：累计百分比
ax.set_ylabel("Cumulative percent")

ax = axes[2]
for bandwidth, color in zip(MOSUM_BANDWIDTHS, [COLORS["amber"], COLORS["blue"]]):
    # 显示文字：`{bandwidth}` 个交易日的窗口
    ax.plot(
        monitoring.index,
        monitoring[f"mosum_{bandwidth}"],
        linewidth=0.8,
        color=color,
        alpha=0.8,
        label=f"{bandwidth}-session window",
    )
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：MOSUM 不保留窗口以外的信息
ax.set_title("MOSUM forgets everything outside its window")
# 显示文字：标准化后的和
ax.set_ylabel("Standardized sum")
ax.set_xlabel("Session")
ax.legend(fontsize=7, loc="lower left")

# 显示文字：相对 `{BURN_IN}` 个交易日基准期的两种监测量
fig.suptitle(f"Two monitors against a {BURN_IN}-session reference")
# 显示文字：三幅图上下排列，共用时间轴。上图绘出 SPY 日对数收益率，2008 年和 2020 年均出现成簇的大幅波动。中图为 CUSUM，2008 年急转向下，此后十五年一直远低于零。下图是二十与五十个交易日窗口的 MOSUM，均在零附近波动，危机日出现剧烈偏离，随后数月内回到零附近。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. Top: SPY daily log returns, with visible "
    "bursts of large moves in 2008 and 2020. Middle: the CUSUM statistic, which turns "
    "sharply downward through 2008 and then stays far below zero for the remaining "
    "fifteen years without recovering. Bottom: two MOSUM series at twenty and fifty "
    "session windows, both oscillating around zero with sharp excursions at the crisis "
    "dates and a return to zero within a few months afterwards.",
)

# %% [markdown]
# 两幅监测图显示了取舍。CUSUM 保留所有偏差，一次迁移会永久改变累计量，使第二次迁移只能在被第一次移过的基线上解读；2008 年和 2020 年的偏离始终留在其中。MOSUM 只保留窗口内的影响，一次固定迁移被整个窗口吸收后就不再继续累加，仍能读出下一事件，但可能看不见缓慢到在 $h$ 个观测里尚不明显的漂移。图中回到零，是因为各次危机后平均收益又接近预热期均值，不能由此推断它会忘掉永久性迁移。
#
# 窗口宽度体现了同一种取舍。短窗口反应快，却也更容易仅因噪声越过阈值；长窗口更稳，反应更迟。没有统一默认值，应根据变动至少持续多久才值得行动来选。

# %% [markdown]
# <a id="part-2-break-detection-as-a-classification-problem"></a>
#
# # 第 2 部分：把突变检测写成分类问题
#
# ADIA Lab 结构突变挑战采用第三种表述。给定一条序列和一个候选边界日期，判断生成过程是否在该日改变。输入是一条序列和一个日期，输出是概率。这成为监督学习问题：检测器从带标签的样例学习，无须从某个原假设推导，且可以利用任何能够区分边界两侧的证据。
#
# 主要工作因此转向特征。每个特征都概括对边界前后窗口的一项比较，下列特征涵盖两样本之间的四类差异：位置、离散程度、整体分布形状，以及各观测对前一观测的依赖。

# %% [markdown]
# <a id="labelled-examples"></a>
#
# ## 带标签的样例
#
# 真正的突变稀少，日期也常有争议，所以先在已知生成机制的序列上训练。每个样例长 500 步，候选边界位于中点。一半在那里没有变化，另一半分别经历四类变化中的一种，各有相应的特征族可识别。
#
# 下图画出四类变化中的三类。第四类仅改变相邻值的依赖强度，不改变水平、离散程度或边际分布，只改变同一批数值出现的顺序，所以上下两幅图都看不出来。这正是五个特征族中必须专设一个衡量依赖关系的原因，另外四族无法可靠识别它。
#
# 生成依赖变化但尺度不变的样例，要留意三个细节。一阶自回归系数为 $\phi$、创新方差为一时，边际方差是 $1/(1-\phi^2)$。提高 $\phi$ 也会增大离散程度，所以将创新按 $\sqrt{1-\phi^2}$ 缩放，让两侧边际方差都保持为一。把 $\phi$ 控制在一以下，可使两段均平稳。最后从具有平稳方差的分布中抽取初值，一次递推通过全序列。如果在零处重新启动，第 $i$ 步的方差为 $1 - \phi^{2i}$；若两半分别初始化，就会在待检边界恰好造出一段过渡方差，与样例本意相违。

# %%
N_EXAMPLES = 200
SERIES_LENGTH = 500
BREAK_TYPES = ["mean_shift", "var_shift", "trend_shift", "autocorr_shift"]
AR_PHI_BEFORE = 0.2  # 边界前的系数，边界后随变化强度增大


def generate_break_series(
    n: int, break_type: str, magnitude: float = 1.0, seed: int | None = None
) -> np.ndarray:
    # 中文说明
    # 生成长度为 *n* 的序列，在中点施加指定变化，或保持不变。
    """A series of length *n* with the named change at its midpoint, or none."""
    rng = np.random.RandomState(seed)
    mid = n // 2

    if break_type == "none":
        return rng.randn(n)
    if break_type == "mean_shift":
        return np.concatenate([rng.randn(mid), rng.randn(n - mid) + magnitude])
    if break_type == "var_shift":
        return np.concatenate([rng.randn(mid), rng.randn(n - mid) * (1 + magnitude)])
    if break_type == "trend_shift":
        steps = np.arange(n, dtype=float)
        before = 0.001 * steps[:mid]
        after = before[-1] + magnitude * 0.01 * (steps[mid:] - steps[mid])
        return np.concatenate([before, after]) + rng.randn(n) * 0.5
    if break_type == "autocorr_shift":
        phi_after = AR_PHI_BEFORE + 0.35 * magnitude
        values = np.zeros(n)
        values[0] = rng.randn()
        for i in range(1, n):
            phi = AR_PHI_BEFORE if i < mid else phi_after
            values[i] = phi * values[i - 1] + np.sqrt(1 - phi**2) * rng.randn()
        return values

    msg = f"Unknown break_type: {break_type}"
    raise ValueError(msg)


magnitude_rng = np.random.RandomState(SEED)
series_list = []
labels = []

for i in range(N_EXAMPLES):
    if i < N_EXAMPLES // 2:
        series_list.append(generate_break_series(SERIES_LENGTH, "none", seed=i))
        labels.append(0)
    else:
        break_type = BREAK_TYPES[(i - N_EXAMPLES // 2) % len(BREAK_TYPES)]
        magnitude = magnitude_rng.uniform(0.3, 2.0)
        series_list.append(
            generate_break_series(SERIES_LENGTH, break_type, magnitude=magnitude, seed=i)
        )
        labels.append(1)

labels = np.array(labels)
# 显示文字：`{N_EXAMPLES}` 个样例：`{(labels == 0).sum()}` 个无突变，`{(labels == 1).sum()}` 个有突变
print(f"{N_EXAMPLES} examples: {(labels == 0).sum()} without a break, {(labels == 1).sum()} with")

# %%
fig, axes = plt.subplots(2, 4, figsize=FIGSIZE["dashboard_2x3"], sharex="row")

for column, break_type in enumerate(["none", *BREAK_TYPES[:3]]):
    example = generate_break_series(SERIES_LENGTH, break_type, magnitude=1.0, seed=99)
    mid = SERIES_LENGTH // 2

    ax = axes[0, column]
    ax.plot(example, linewidth=0.5, color=COLORS["blue"])
    ax.axvline(mid, color=COLORS["negative"], linestyle="--", alpha=0.7)
    ax.set_title(break_type.replace("_", " "))
    if column == 0:
        # 显示文字：数值
        ax.set_ylabel("Value")

    ax = axes[1, column]
    ax.hist(example[:mid], bins=30, alpha=0.55, density=True, color=COLORS["blue"], label="Before")
    ax.hist(example[mid:], bins=30, alpha=0.55, density=True, color=COLORS["amber"], label="After")
    if column == 0:
        # 显示文字：密度
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

axes[0, 0].set_xlabel("Step")
axes[1, 0].set_xlabel("Value")
# 显示文字：四种合成突变中的三种，以及一个无变化边界
fig.suptitle("Three of the four constructed changes, and a boundary with none")
# 显示文字：二行四列的图。上行每列画一个示例，以虚线标记中点，依次为无变化、水平上移、离散程度扩大、斜率增大。下行将边界前后的直方图叠画。水平突变表现为两个错开的峰，方差突变则表现为较窄的峰落在较宽的峰内。
show_with_alt(
    fig,
    "A two by four grid. The top row draws one example series per column with a dashed "
    "line at the midpoint boundary: no change, a level that steps up, a spread that "
    "widens, and a slope that steepens. The bottom row overlays the histogram of the "
    "values before the boundary on the histogram after it, so the level shift appears as "
    "two offset humps and the variance shift as one hump inside a wider one.",
)

# %% [markdown]
# <a id="family-1-where-the-two-windows-sit"></a>
#
# ## 第一类：两个窗口的位置差异
#
# **Welch t 检验**比较两组均值，不要求两样本方差相同；突变常同时改变均值与方差，因此这一点很重要。先对原始值做检验，再对绝对值用三种窗口宽度检验。取绝对值会把尺度改变转换为平均水平变化，使同一方法也能探测原始值比较容易漏掉的方差变化。
#
# 再用 **Fisher 合并法**整合三种宽度的结果，将各个独立 p 值的对数相加后得到综合值。这是用来判断多个弱信号合在一起是否超过偶然水平的标准方法。这里窗口重叠，各 p 值并不独立，合并值不是经过校准的概率。我们只用它作为特征，此处所需的是分数随证据强弱单调变化。

# %%
FISHER_WINDOWS = [50, 100, 250]


def location_shift_features(series: np.ndarray, boundary: int) -> dict:
    # 中文说明
    # 比较两窗口的水平：对原始值和绝对值分别做 Welch t 检验。
    """Compare where the two windows sit: Welch's t-test, raw and on absolute values."""
    features = {}
    before = series[:boundary]
    after = series[boundary:]

    t_stat, p_value = stats.ttest_ind(before, after, equal_var=False)
    features["welch_t_pval"] = p_value
    features["welch_t_stat"] = abs(t_stat)

    for window in FISHER_WINDOWS:
        width = min(window, len(before), len(after))
        if width < 10:
            features[f"local_t_abs_{window}"] = 0.5
            continue
        _, p_value = stats.ttest_ind(
            np.abs(before[-width:]), np.abs(after[:width]), equal_var=False
        )
        features[f"local_t_abs_{window}"] = p_value

    # 对同样三个窗口运用 Fisher 合并法，给 p 值设正下限，以免计算 log(0)。
    p_values = [max(features[f"local_t_abs_{w}"], 1e-300) for w in FISHER_WINDOWS]
    fisher_stat = -2 * sum(np.log(p) for p in p_values)
    features["fisher_location"] = stats.chi2.sf(fisher_stat, df=2 * len(p_values))

    pooled_std = np.sqrt((before.var() + after.var()) / 2)
    features["mean_diff_std"] = (
        abs(before.mean() - after.mean()) / pooled_std if pooled_std > 0 else 0.0
    )
    return features


# %% [markdown]
# <a id="family-2-how-spread-out-they-are"></a>
#
# ## 第二类：两个窗口的离散程度
#
# 三种检验回答同一个问题，假设不同。在两个样本均为正态时，对方差比的 **F 检验**是精确检验；非正态时则不可靠，而金融收益几乎不会严格正态。**Levene 检验**比较各组相对自身中心的平均绝对偏差，在非正态样本上也较可靠。**Fligner-Killeen 检验**先把偏差转成秩，因此单个最极端数值不能仅凭幅度主导结果。在金融数据中后两者较值得参考；仍保留全部三种，让分类器自行学习它们在哪些情况下有分歧。


# %%
def scale_shift_features(series: np.ndarray, boundary: int) -> dict:
    # 中文说明
    # 比较窗口的离散程度：方差比、Levene 和 Fligner 检验。
    """Compare how spread out the two windows are: variance ratio, Levene, Fligner."""
    features = {}
    before = series[:boundary]
    after = series[boundary:]

    var_before = max(before.var(ddof=1), 1e-10)
    var_after = max(after.var(ddof=1), 1e-10)
    features["var_ratio"] = var_after / var_before
    features["log_var_ratio"] = abs(np.log(features["var_ratio"]))

    # F 统计量的分子取较大方差，自由度也应跟随对应的样本。若固定两组先后次序，当第二个窗口较平静时就会计算错误的尾部概率。
    if var_after >= var_before:
        f_stat, df_numerator, df_denominator = (
            var_after / var_before,
            len(after) - 1,
            len(before) - 1,
        )
    else:
        f_stat, df_numerator, df_denominator = (
            var_before / var_after,
            len(before) - 1,
            len(after) - 1,
        )
    f_pval = 2 * stats.f.sf(f_stat, df_numerator, df_denominator)
    features["f_test_pval"] = f_pval
    features["neg_log10_f_pval"] = -np.log10(max(f_pval, 1e-300))

    features["fligner_pval"] = stats.fligner(before, after).pvalue
    features["levene_pval"] = stats.levene(before, after).pvalue
    return features


# %% [markdown]
# <a id="family-3-what-shape-they-are"></a>
#
# ## 第三类：两个窗口的分布形状
#
# 突变可以保持均值和方差不变，却改变整个分布，所以这组特征比较两个样本的全貌。**Kolmogorov-Smirnov** 统计量是两个累积分布间的最大距离。**Jensen-Shannon 散度**与 **Hellinger 距离**都衡量两个直方图有多不同，前者源于用一个分布近似另一个所损失的信息，后者依据几何距离。两者有界，便于跨序列比较。**Wasserstein 距离**衡量将一个分布的概率质量搬到另一个分布的成本，会随搬运距离增大，单位也与原数据一致。


# %%
def distribution_shift_features(series: np.ndarray, boundary: int, n_bins: int = 50) -> dict:
    # 中文说明
    # 将两窗口作为分布比较：KS、Jensen-Shannon、Hellinger 和 Wasserstein。
    """Compare the two windows as distributions: KS, Jensen-Shannon, Hellinger, Wasserstein."""
    features = {}
    before = series[:boundary]
    after = series[boundary:]

    ks = stats.ks_2samp(before, after)
    features["ks_stat"] = ks.statistic
    features["ks_pval"] = ks.pvalue

    # 下方三个距离或散度以分布为输入，因此两个窗口使用同一分箱网格，各直方图在归一化前设正下限以避免零值。
    edges = np.linspace(series.min() - 0.1, series.max() + 0.1, n_bins + 1)
    before_hist = np.histogram(before, bins=edges)[0] + 1e-10
    after_hist = np.histogram(after, bins=edges)[0] + 1e-10
    before_hist = before_hist / before_hist.sum()
    after_hist = after_hist / after_hist.sum()

    features["jsd"] = jensenshannon(before_hist, after_hist) ** 2
    features["hellinger"] = np.sqrt(1 - np.sum(np.sqrt(before_hist * after_hist)))
    features["wasserstein"] = stats.wasserstein_distance(before, after)
    return features


# %% [markdown]
# <a id="family-4-how-each-observation-depends-on-the-last"></a>
#
# ## 第四类：每个观测怎样依赖前一个观测？
#
# 前述分布统计量可能全部相同，序列排序却仍有差异，因为边际分布并不描述先后次序。一阶自相关衡量数值本身的时序依赖；对平方值计算同一统计量，可以辨认大幅波动是否成簇，这正是波动率状态改变时可能变化的依赖关系。


# %%
def dependence_shift_features(series: np.ndarray, boundary: int) -> dict:
    # 中文说明
    # 比较边界两侧原始值及平方值的一阶依赖。
    """Compare lag-one dependence across the boundary, in the values and in their squares."""

    def lag_one(window: np.ndarray) -> float:
        if len(window) < 3 or window.std() == 0:
            return 0.0
        return float(np.corrcoef(window[:-1], window[1:])[0, 1])

    before = series[:boundary]
    after = series[boundary:]

    features = {
        "autocorr_pre": lag_one(before),
        "autocorr_post": lag_one(after),
        "sq_autocorr_diff": abs(lag_one(after**2) - lag_one(before**2)),
    }
    features["autocorr_diff"] = abs(features["autocorr_post"] - features["autocorr_pre"])
    return features


# %% [markdown]
# <a id="family-5-does-the-data-agree-on-where-the-boundary-is"></a>
#
# ## 第五类：数据自己选出的边界在哪里？
#
# 前四组把边界当作已知，考察其前后哪些量有变化。这一组则检验边界位置本身：运行可自由选择日期的变点检测器，量度其估计与候选边界的距离。若候选日期确有突变，两个检测器都应被吸引到附近；若无突变，估计位置可能落在任意地方。


# %%
def alignment_features(series: np.ndarray, boundary: int) -> dict:
    # 中文说明
    # 量度自由估计的变点与候选边界有多接近。
    """Measure how close a free change point estimate lands to the candidate boundary."""
    features = {}
    n = len(series)

    cusum = np.cumsum(series - series.mean())
    cusum_position = int(np.argmax(np.abs(cusum)))
    features["cusum_dist_to_boundary"] = abs(cusum_position - boundary) / n
    features["cusum_max"] = abs(cusum[cusum_position]) / (series.std() * np.sqrt(n))

    # 分段是优化问题，在短且近似恒定的序列上可能没有可用结果。距离设为一，是该归一化允许的最大值。
    try:
        found = rpt.Pelt(model="l2", min_size=20).fit(series).predict(pen=np.log(n) * series.var())
        found = [position for position in found if position < n]
    except (ValueError, RuntimeError):
        found = []
    features["ruptures_dist_to_boundary"] = (
        min(abs(position - boundary) for position in found) / n if found else 1.0
    )
    return features


# %% [markdown]
# <a id="the-feature-matrix"></a>
#
# ## 特征矩阵
#
# 每个特征族都是序列及候选边界的函数，将五组函数用于每个示例便得到矩阵。列与特征族的对应关系由同一批函数生成，避免手工维护。这样某一族增加或减少列时，下方的贡献图仍能反映实际构成。

# %%
FEATURE_FAMILIES = {
    "location": location_shift_features,
    "scale": scale_shift_features,
    "distribution": distribution_shift_features,
    "dependence": dependence_shift_features,
    "alignment": alignment_features,
}


def compute_all_break_features(series: np.ndarray, boundary: int) -> dict:
    # 中文说明
    # 为一条序列的一个候选边界计算全部特征族。
    """Every family, for one series and one candidate boundary."""
    features = {}
    for family in FEATURE_FAMILIES.values():
        features.update(family(series, boundary))
    return features


X = (
    pd.DataFrame([compute_all_break_features(series, len(series) // 2) for series in series_list])
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)
y = labels

column_family = {
    column: name
    for name, family in FEATURE_FAMILIES.items()
    for column in family(series_list[0], SERIES_LENGTH // 2)
}

# 显示文字：特征矩阵：`{X.shape[0]}` 个样例，`{X.shape[1]}` 列
print(f"Feature matrix: {X.shape[0]} examples, {X.shape[1]} columns")
display(
    pd.Series(column_family)
    .groupby(lambda column: column_family[column])
    .apply(lambda group: ", ".join(group.index))
    .rename("columns")
    .to_frame()
)
display(X.head())

# %% [markdown]
# <a id="classification"></a>
#
# ## 分类
#
# 使用梯度提升树集成组合各列。不同特征族的判断分歧取决于突变类型，涉及特征交互；树模型无须预先指定位置就能表达交互，适合这个问题。以五折交叉验证评分，ROC 曲线的折外预测也来自相同的折，因此每个样例的得分都由未拿它训练的模型给出。

# %%
CV_FOLDS = 5

classifier = LGBMClassifier(n_estimators=100, max_depth=3, random_state=SEED, verbose=-1)
cv_auc = cross_val_score(classifier, X, y, cv=CV_FOLDS, scoring="roc_auc")
out_of_fold = cross_val_predict(classifier, X, y, cv=CV_FOLDS, method="predict_proba")[:, 1]

classifier.fit(X, y)
importances = pd.Series(classifier.feature_importances_, index=X.columns).sort_values()

# 显示文字：`{CV_FOLDS}` 折交叉验证 AUC：`{cv_auc.mean():.4f}`（标准差 `{cv_auc.std():.4f}`）
print(
    f"{CV_FOLDS}-fold cross-validated AUC: {cv_auc.mean():.4f} (standard deviation {cv_auc.std():.4f})"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
top = importances.tail(15)
ax.barh(top.index, top.to_numpy(), color=COLORS["blue"])
# 显示文字：决策树在哪些特征列上分裂？
ax.set_title("Which columns the trees split on")
# 显示文字：分裂次数
ax.set_xlabel("Split count")
ax.tick_params(axis="y", labelsize=6)

ax = axes[1]
false_positive, true_positive, _ = roc_curve(y, out_of_fold)
ax.plot(false_positive, true_positive, linewidth=2, color=COLORS["blue"])
ax.plot([0, 1], [0, 1], linestyle="--", linewidth=0.5, color=COLORS["neutral"])
# 显示文字：假阳性率
ax.set_xlabel("False positive rate")
# 显示文字：真阳性率
ax.set_ylabel("True positive rate")
# 显示文字：折外区分能力
ax.set_title("Out-of-fold separation")

# 显示文字：合成突变易于识别，得分反映的是这种构造
fig.suptitle("Constructed breaks are easy; the score belongs to the construction")
# 显示文字：两幅图。左图按水平柱显示分裂次数最多的十五列，居前的是最宽窗口的绝对值 t 检验，以及边界后窗口的自相关。右图为折外 ROC 曲线，快速升至左上角后沿顶部走平，远高于代表随机判断的对角线。
show_with_alt(
    fig,
    "Two panels. Left: a horizontal bar chart of the fifteen most-split feature columns, "
    "led by the absolute-value t-test at the widest window and by the autocorrelation of "
    "the window after the boundary. Right: the out-of-fold ROC curve, which rises to the "
    "top left corner and runs flat along the top, far above the diagonal chance line.",
)

# %% [markdown]
# 分数描述的是生成出来的测试样例，而它们恰好植入了这些特征针对的变化。它能验证整套流程能够工作，却不能说明检测器在市场数据上的实际表现。市场验证留到最后一节。

# %% [markdown]
# <a id="which-family-carries-the-signal"></a>
#
# ## 哪类特征承载了信号？
#
# 按特征族汇总分裂次数，可以看到树模型从哪些族中找到分割依据。应将它理解为对本训练样例的描述：生成器等比例植入四类突变，只识别其中一类的特征族，即使该项表现极佳，最多也只负责四分之一的任务。

# %%
family_totals = importances.groupby(importances.index.map(column_family)).sum().sort_values()

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(family_totals.index, family_totals.to_numpy(), color=COLORS["blue"])
# 显示文字：位置类特征的分裂次数居首，各族都有使用
# 显示文字：合成样例上 LightGBM 各特征族的总分裂次数
add_message_title(
    ax,
    "Location leads the splits and every family gets used",
    subtitle="Total LightGBM split count per family, over the constructed examples",
)
# 显示文字：分裂次数
ax.set_xlabel("Split count")
# 显示文字：水平柱状图按五类特征的总分裂次数排序。位置类的柱远长于其余，之后是依赖和分布；尺度及边界对齐的柱较短，但均大于零。
show_with_alt(
    fig,
    "A horizontal bar chart of five feature families ordered by total split count. "
    "Location is much the longest bar, followed by dependence and distribution, with "
    "scale and alignment short but not zero.",
)

# %% [markdown]
# <a id="the-same-detector-on-market-data"></a>
#
# ## 将同一检测器应用于市场数据
#
# 真正的考验是从合成突变训练出的检测器能否迁移。下面每段都取某个命名日期前后相同数量的交易日，以该日为候选边界评分。三个日期对应公认的大事件，另外三个选在附近没有同类事件的平静年中时段。

# %%
PERIOD_SESSIONS = 250

PERIODS = [
    ("2008-09-15", "2008 credit crisis"),
    ("2020-03-11", "2020 shutdown"),
    ("2011-08-05", "2011 US downgrade"),
    ("2015-06-15", "mid-2015"),
    ("2017-06-15", "mid-2017"),
    ("2019-06-15", "mid-2019"),
]


def features_around(series: pd.Series, center_date: str, label: str) -> dict[str, Any] | None:
    # 中文说明
    # 对 *center_date* 处的候选边界计算突变特征，窗口按交易日数计。
    """Break features for the candidate boundary at *center_date*, in session counts."""
    position = int(series.index.searchsorted(pd.Timestamp(center_date)))
    start = max(0, position - PERIOD_SESSIONS)
    stop = min(len(series), position + PERIOD_SESSIONS)
    window = series.iloc[start:stop].to_numpy()
    if len(window) < 100:
        return None

    features = compute_all_break_features(window, position - start)
    features["period"] = label
    features["sessions"] = len(window)
    return features


period_df = pd.DataFrame(
    [
        features
        for date, label in PERIODS
        if (features := features_around(returns, date, label)) is not None
    ]
)
period_df["break_probability"] = classifier.predict_proba(
    period_df[X.columns].replace([np.inf, -np.inf], np.nan).fillna(0)
)[:, 1]

display(
    period_df[
        ["period", "sessions", "ks_stat", "jsd", "wasserstein", "var_ratio", "break_probability"]
    ]
)

# %%
ordered = period_df.sort_values("break_probability")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(ordered["period"], ordered["break_probability"], color=COLORS["blue"], alpha=0.85)
# 显示文字：突变概率
ax.set_xlabel("Break probability")
ax.set_xlim(0, 1)
# 显示文字：检测器将几乎每个市场窗口都判成突变
# 显示文字：每个日期前后各取 `{PERIOD_SESSIONS}` 个 SPY 交易日，用上面已拟合的分类器打分
add_message_title(
    ax,
    "The detector calls almost every market window a break",
    subtitle=f"{PERIOD_SESSIONS} SPY sessions either side of each date, scored by the "
    "classifier fitted above",
)
# 显示文字：水平柱状图按检测器给出的概率排列六个 SPY 窗口。四根柱几乎触及最右端，接近确定，其中一个竟是平静的年中日期；第五根也接近右端，最后一根则短到几乎看不见。
show_with_alt(
    fig,
    "A horizontal bar chart of six SPY windows ordered by the probability the detector "
    "assigns them. Four bars reach the right-hand edge at close to certainty, one of them "
    "a quiet mid-year date; a fifth stops just short of the edge; and the last is too "
    "short to see.",
)

# %%
quiet = period_df[period_df["period"].str.startswith("mid-")]
flagged = int((quiet["break_probability"] > 0.5).sum())
# 显示文字：平静窗口中概率超过二分之一的数量：共 `{len(quiet)}` 个，其中 `{flagged}` 个
print(f"Quiet windows scored above one half: {flagged} of {len(quiet)}")
# 显示文字：平静窗口的最大分布差距：`{quiet['wasserstein'].max():.3f}`，危机窗口为 `{period_df.loc[~period_df.index.isin(quiet.index), 'wasserstein'].max():.3f}`
print(
    "Widest distributional gap among the quiet windows: "
    f"{quiet['wasserstein'].max():.3f}, against "
    f"{period_df.loc[~period_df.index.isin(quiet.index), 'wasserstein'].max():.3f} "
    "among the crisis windows"
)

# %% [markdown]
# 检测器没有写错，特征也并非无用。表中的分布统计量为各时期排出了合理次序，危机前后的差异大于平静时段。失效的是概率校准，根源在训练集。样例是 500 步的恒方差过程，中点仅有一次规定幅度的变化。真实指数的 500 个交易日内，在发生人们会称为危机的事件前，往往已有十多次类似幅度的变化。因此在这个检测器看来，几乎所有实际窗口都像正类。
#
# 这一教训也适用于其他问题。监督检测器从标签继承对正类的定义，而合成标签按构造方式定义突变，未考虑它的实际后果。有两种出路：按可确定日期的历史事件标注真实样本，得到可供他人检视和质疑的定义；或舍弃未经校准的概率，直接将特征列交给下游模型。本章余下示例对基于模型的特征大多采用后一种做法。

# %% [markdown]
# <a id="the-same-statistics-as-polars-expressions"></a>
#
# ## 将相同统计量写成 Polars 表达式
#
# 上述函数接收 NumPy 数组与单个边界，适合给某个候选日期打分。实际特征流程的输入输出形状则相反：一张长表，每项统计一列，在滚动窗口上重算。`ml4t.engineer` 提供相应的 Polars 表达式，可直接作用于本章其余例子所用的数据表。
#
# `coefficient_of_variation` 是标准差除以均值绝对值，所以只在均值明显远离零的序列上有意义。日收益率的均值几乎为零，会让比值爆大。这里改对绝对收益率使用，它的均值为正，此时该比值表示波动幅度的相对变异程度。

# %%
ENGINEER_WINDOWS = {"short": 50, "long": 100}

engineered = (
    spy.with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
    .with_columns(
        cv_abs_return=coefficient_of_variation(
            pl.col("returns").abs(), window=ENGINEER_WINDOWS["short"]
        ),
        kl_divergence=rolling_kl_divergence("returns", window=ENGINEER_WINDOWS["long"]),
        wasserstein=rolling_wasserstein("returns", window=ENGINEER_WINDOWS["long"]),
        drift=rolling_drift("returns", window=ENGINEER_WINDOWS["long"]),
    )
)

display(
    engineered.select(["cv_abs_return", "kl_divergence", "wasserstein", "drift"])
    .drop_nulls()
    .describe()
    .to_pandas()
)

# %% [markdown]
# 每列都将近期窗口与其前一个窗口比较，合起来相当于前述分布特征族的滚动版。每个交易日都能读取，无须重估模型。因此它们能和监测统计量一起作为连续输入，这也是前两节讨论校准局限时建议的使用方式。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **单突变检验与分段回答的是不同的问题。** Zivot-Andrews 检验单位根假设，并估计一个突变日期。分段通过最小化代价来确定突变日期，返回的日期数取决于惩罚项或预先指定的突变数。两种方法都不报告真实突变数，因为它们都没有定义这个量。
# 2. **在全样本上检测到的突变不能直接用作特征。** 按时间顺序反复拟合检测器，使每个特征值都能用此前已有的信息算出。这样得到的因果特征在时间上较为粗略，突变位置的估计也会随着历史观测的积累而修订。
# 3. **CUSUM 与 MOSUM 在保留历史信息和便于解读之间有所取舍。** 累积和保留每一次偏差，因此不会自动复位。移动和只保留窗口内的偏差，因而下一次突变发生时，其变化仍易于解读。为保证这里的统计量具有因果性，两者都须用固定的参考期估计基准，并在后续监测中保持该基准不变。
# 4. **五个特征族涵盖两个窗口可能存在的差异。** 它们分别考察位置、离散程度、分布形状、每个观测值对前一个值的依赖，以及允许自由选择变点的检测器是否也将变化定位在候选边界。只使用一个特征族的检测器，只能识别该族敏感的突变。
# 5. **学习型检测器从标签继承对突变的定义。** 在合成样例上训练的检测器能够区分有突变和无突变的合成样例。将同一模型用于市场窗口时，对其输出概率设阈值已没有判别意义，但底层统计量仍能为这些窗口排出合理的次序。
#
# **已知局限。** 分类部分的训练和评估样例来自同一合成分布，因此交叉验证得分无法给出模型在市场数据上表现的上界或下界。构造因果特征时，出于计算成本的考虑，检测器每季度重新拟合一次。若突变恰好发生在重新拟合之后，最长可能要过一个季度才能发现。监测统计图中也没有画出决策阈值。统计量越过哪个水平就应触发行动，取决于误报的代价，而本笔记本没有足够的信息确定这个水平。
#
# **上一篇**：`01_visual_diagnostics` 介绍平稳性检验。
# **下一篇**：`03_fractional_differencing` 介绍如何在保留序列水平信息的同时实现平稳化。
