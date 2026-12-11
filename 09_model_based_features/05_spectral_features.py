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
# <a id="spectral-and-wavelet-features"></a>
#
# # 频谱与小波特征
#
# **第 9 章｜第 9.2 节**
#
# **Docker 镜像**：`ml4t`
#
# 此前的每种方法都从序列随时间如何变化来描述它。**频谱**方法则从序列的组成来描述它：序列可以表示为不同频率的振荡之和，每种振荡都有自己的强度。问题从“序列的水平将往哪里走”变成了“有多少变动发生在周周期上，又有多少发生在季度周期上”。有些现象在价格图上看不出来，按频率分解后却一目了然。
#
# **学习目标**
#
# - 将收益率序列拆成不同时间尺度的分量，判断大部分变动集中在哪些尺度。
# - 解释为什么标准分解的结果不能用作当时的特征，并根据分解揭示的现象，构造可用作特征的滚动统计量。
# - 计算移动窗口内的频率成分，并生成四列特征，分别表示总变动强度、最强振荡所在的周期、功率在各频率上的分散程度，以及最慢频带所占的功率份额。
# - 通过对重叠分段的估计取平均，更稳定地估计同样的频率成分，并从时频图中解读结果。
# - 识别哪些频谱量只是已有指标换了尺度。
#
# **对应书中内容**
#
# 第 9 章第 9.2 节（通过信号变换揭示潜在结构）。
#
# **先修知识**
#
# 平稳性见 `01_visual_diagnostics`。平稳性使频谱具有明确含义。如果序列的统计性质随时间改变，对整段序列计算频谱就会把性质不同的时期平均在一起。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 频谱与小波特征：在频域中进行特征工程。
"""Spectral and Wavelet Features - frequency-domain feature engineering."""

import importlib
import logging
from datetime import datetime
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from ml4t.engineer.features.ml import fourier_features, rolling_entropy
from ml4t.engineer.logging import setup_logging
from scipy.signal import welch

from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

setup_logging(level=logging.ERROR)  # 每次调用的耗时提示，与结果无关

pywt = cast(Any, importlib.import_module("pywt"))

# 从调色板选色，构建由浅至深、单方向变化的热力图色阶，转换为灰度图后仍可辨认。
SPECTRUM_CMAP = LinearSegmentedColormap.from_list(
    "ml4t_spectrum", [COLORS["bg_light"], COLORS["amber"], COLORS["copper"], COLORS["blue"]]
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %% [markdown]
# <a id="the-series"></a>
#
# ## 示例序列
#
# 使用十年的 SPY 日收益率。频谱将序列分解为围绕固定水平的振荡，而价格没有这样一个固定中心；若直接对价格计算频谱，趋势便会淹没其他信息。

# %%
etfs = load_etfs(symbols=["SPY"])
spy = etfs.select(["timestamp", "close"]).sort("timestamp")

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")
spy = spy.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))
spy = spy.with_columns(returns=pl.col("close").pct_change()).drop_nulls()

spy_pd = spy.to_pandas().set_index("timestamp")
returns = spy_pd["returns"].to_numpy(dtype=float, copy=True)
prices = spy_pd["close"].to_numpy(dtype=float, copy=True)
sessions = spy_pd.index

# 显示文字：SPY：`{len(spy_pd):,}` 个交易日（`{sessions.min().date()}` 至 `{sessions.max().date()}`）
print(f"SPY: {len(spy_pd):,} sessions ({sessions.min().date()} to {sessions.max().date()})")

# %% [markdown]
# <a id="part-1-wavelets-and-why-they-stay-in-the-research-notebook"></a>
#
# # 第 1 部分：小波为何用于研究分析
#
# **小波分解**把序列拆成时间尺度逐级翻倍的分量。第一层细节分量保留最快的变化，第二层保留速度约为其一半的变化，依次类推，最终的余量就是最慢的运动。对日频数据做五层分解，对应约二至四、四至八、八至十六、十六至三十二、三十二至六十四个交易日，以及比这些都慢的变化。
#
# 本例的各尺度分量是研究用的分析工具，原因在构造方式。离散小波变换的完整分解与重构对整段序列前后施加滤波，于是任一交易日的分量会受随后交易日影响。这里的各分量都是非因果的，直接用作训练特征会读到未来。它们的用途是帮助挑选值得构建因果特征的尺度，本部分后半将实际演示。

# %% [markdown]
# <a id="three-wavelet-families"></a>
#
# ## 三种小波族
#
# **小波族**决定变换使用的滤波器形状。下列三个族的长度和对称性不同，体现时间定位与频率定位之间的取舍：滤波器较长能更清楚地分辨频率，同时也会把突发事件摊到更多交易日上。

# %%
WAVELET_FAMILIES = {"db6": "Daubechies-6", "sym6": "Symlet-6", "coif3": "Coiflet-3"}
DEFAULT_WAVELET = "db6"
DECOMPOSITION_LEVELS = 5

display(
    pd.DataFrame(
        [
            {
                "wavelet": name,
                "code": code,
                "filter length": pywt.Wavelet(code).dec_len,
                "vanishing moments": pywt.Wavelet(code).vanishing_moments_psi,
                "symmetry": pywt.Wavelet(code).symmetry,
            }
            for code, name in WAVELET_FAMILIES.items()
        ]
    )
)


# %%
def wavelet_decompose(signal: np.ndarray, wavelet: str, level: int) -> dict[str, np.ndarray]:
    # 中文说明
    # 将 *signal* 拆成每个尺度一个分量。此为非因果计算，用到整条序列。
    """Split *signal* into one component per scale. Non-causal: reads the whole series."""
    coefficients = pywt.wavedec(signal, wavelet, level=level)

    components = {
        f"A{level}": pywt.upcoef("a", coefficients[0], wavelet, level=level, take=len(signal))
    }
    for i, detail in enumerate(coefficients[1:], 1):
        components[f"D{level - i + 1}"] = pywt.upcoef(
            "d", detail, wavelet, level=level - i + 1, take=len(signal)
        )
    return components


SCALE_LABELS = {
    "D1": "D1, 2 to 4 sessions",
    "D2": "D2, 4 to 8 sessions",
    "D3": "D3, 8 to 16 sessions",
    "D4": "D4, 16 to 32 sessions",
    "D5": "D5, 32 to 64 sessions",
    "A5": "A5, slower than 64 sessions",
}

decomposition = wavelet_decompose(returns, DEFAULT_WAVELET, DECOMPOSITION_LEVELS)

# %% [markdown]
# 下图与后面的方差图都从最快尺度读起，因此按快慢显式排列。若按分量名的字母顺序排列，由于 `A` 在 `D` 之前，最慢的分量反会排到最前。

# %%
ordered_scales = [f"D{level}" for level in range(1, DECOMPOSITION_LEVELS + 1)] + [
    f"A{DECOMPOSITION_LEVELS}"
]
fig, axes = plt.subplots(len(ordered_scales) + 1, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

axes[0].plot(sessions, returns, linewidth=0.3, alpha=0.7, color=COLORS["neutral"])
# 显示文字：收益率
axes[0].set_title("Returns")
for ax, name in zip(axes[1:], ordered_scales):
    ax.plot(sessions, decomposition[name], linewidth=0.5, color=COLORS["blue"])
    ax.set_title(SCALE_LABELS[name])
axes[-1].set_xlabel("Session")

# 显示文字：将同一收益序列拆到 `{DECOMPOSITION_LEVELS}` 个逐级翻倍的时间尺度
fig.suptitle(f"The same returns split across {DECOMPOSITION_LEVELS} doubling time scales")
# 显示文字：七幅图共用时间轴。最上方是 SPY 日收益率，下方从最快到最慢每个尺度一幅图。快速分量形似原收益，保留了大部分振幅；越往下越平滑、振幅越小，最慢分量只像零附近轻缓的波。除最慢分量外，各幅图在 2020 年初都明显变宽，最慢分量也在该时段出现最大偏移。
show_with_alt(
    fig,
    "Seven stacked panels sharing a time axis. The top is the SPY daily return series. "
    "Below it, one panel per scale from the fastest to the slowest: the fast panels look "
    "like the return series itself and carry most of its amplitude, and each successive "
    "panel is smoother and smaller, with the slowest panel a gentle wave close to zero. "
    "Every panel but the slowest widens sharply in early 2020, and the slowest makes its "
    "largest excursion there.",
)

# %% [markdown]
# <a id="which-scales-carry-the-movement"></a>
#
# ## 哪些尺度承载了主要变化？
#
# 各分量相加还原为原序列，因此各自方差能说明收益的总变动怎样分布在不同时间尺度上。这就是做分解主要想得到的数字。

# %%
scale_variance = pd.DataFrame(
    [
        {
            "scale": SCALE_LABELS[name],
            "share of return variance, percent": 100
            * np.var(decomposition[name])
            / np.var(returns),
        }
        for name in ordered_scales
    ]
)
display(scale_variance)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(
    scale_variance["scale"],
    scale_variance["share of return variance, percent"],
    color=COLORS["blue"],
)
ax.invert_yaxis()
# 显示文字：占收益率方差的百分比
ax.set_xlabel("Percent of return variance")
# 显示文字：日收益率的大部分变动集中在最快的尺度
ax.set_title("Most of the variation of daily returns is at the fastest scale")
# 显示文字：水平柱状图从上到下按快慢排列六个小波尺度。最快一层的柱明显最长，随后逐级缩短，最慢两层几乎看不见。
show_with_alt(
    fig,
    "A horizontal bar chart of six wavelet scales ordered from fastest at the top to "
    "slowest at the bottom. The fastest scale's bar is much the longest and each "
    "successive bar is shorter, with the slowest two barely visible.",
)

# %% [markdown]
# <a id="do-the-families-disagree"></a>
#
# ## 不同小波族给出的结论一样吗？
#
# 选哪个小波族常是首先被问到的问题，但在这里影响最小。将三种族各自最慢与最快的分量放在一起，就能看出哪里可能受选择影响。

# %%
fig, axes = plt.subplots(len(WAVELET_FAMILIES), 2, figsize=FIGSIZE["grid_3x2"], sharex=True)

for row, (code, name) in enumerate(WAVELET_FAMILIES.items()):
    components = wavelet_decompose(returns, code, DECOMPOSITION_LEVELS)
    axes[row, 0].plot(
        sessions, components[f"A{DECOMPOSITION_LEVELS}"], linewidth=0.8, color=COLORS["blue"]
    )
    # 显示文字：`{name}`：最慢分量
    axes[row, 0].set_title(f"{name}: slowest component")
    axes[row, 1].plot(sessions, components["D1"], linewidth=0.3, alpha=0.7, color=COLORS["copper"])
    # 显示文字：`{name}`：最快分量
    axes[row, 1].set_title(f"{name}: fastest component")

axes[-1, 0].set_xlabel("Session")
axes[-1, 1].set_xlabel("Session")
# 显示文字：更换小波族几乎不影响慢速分量
fig.suptitle("The family barely moves the slow component")
# 显示文字：三行两列，每行一种小波族。左列绘各自最慢分量，三图几乎相同；右列为最快分量，细部形状明显有差异，但大幅偏移出现的位置一致。
show_with_alt(
    fig,
    "A three by two grid, one row per wavelet family. The left column shows the slowest "
    "component under each family and the three panels are almost identical. The right "
    "column shows the fastest component and the three differ visibly in their fine detail "
    "while agreeing on where the large excursions are.",
)

# %% [markdown]
# 三种族的慢速分量近乎一致，快速分量则细节有别。这符合预期：慢速分量揉合了数百个交易日的变化，十二或十八抽头滤波器在形状上的差别被冲淡；快速分量只有几天宽，其形状很大程度由滤波器决定。更关键的是分解层数，因为它决定了「慢」具体是多慢。

# %% [markdown]
# <a id="from-a-scale-to-a-feature-that-can-be-computed"></a>
#
# ## 把时间尺度转成可实际计算的特征
#
# 每个尺度都对应一段周期范围，以相近长度的回看窗口计算滚动量，即可得到覆盖类似时间范围的因果特征。下表检验这一低成本替代方法能多大程度跟踪非因果分解：对每个尺度，计算相应窗口的滚动收益标准差，与该尺度分量幅度的滚动均值之间的相关系数。
#
# 高相关意味着滚动统计量捕捉到了小波在该尺度看到的活动。而滚动统计量才是模型当时可读的特征。

# %%
SCALE_TO_WINDOW = {"D1": 3, "D2": 5, "D3": 10, "D4": 21, "D5": 63, "A5": 126}


def trailing(values: np.ndarray, window: int, statistic) -> np.ndarray:
    # 中文说明
    # 在每个交易日之前的 *window* 个交易日上计算 *statistic*；窗口不足时返回 NaN。
    """*statistic* over the *window* sessions before each session; NaN until it fits."""
    out = np.full(len(values), np.nan)
    for t in range(window, len(values)):
        out[t] = statistic(values[t - window : t])
    return out


proxy_rows = []
for scale, window in SCALE_TO_WINDOW.items():
    causal = trailing(returns, window, np.std)
    scale_size = trailing(np.abs(decomposition[scale]), window, np.mean)
    both = ~np.isnan(causal) & ~np.isnan(scale_size)
    proxy_rows.append(
        {
            "scale": scale,
            "rolling window, sessions": window,
            "correlation with the scale's size": np.corrcoef(causal[both], scale_size[both])[0, 1],
        }
    )

display(pd.DataFrame(proxy_rows))

# %% [markdown]
# <a id="part-2-the-frequency-content-of-a-moving-window"></a>
#
# # 第 2 部分：移动窗口的频率成分
#
# **离散傅里叶变换**将有限序列写成一组正弦振荡的和。各振荡在序列长度内恰完成整数个周期，变换给出各频率所占的强度。若对历史移动窗口使用，构造上就是因果的：某日的值只依赖其窗口，不读取后续数据。
#
# 从每个窗口的**功率谱**（各频率振荡的强度）得到四个量：
#
# - **谱能量**：所有频率强度之和。
# - **主导周期**：最强振荡的周期长度。
# - **谱熵**：功率在各频率上的分布是否均匀。若各频率贡献近似相等，像噪声一样，则谱熵高；若某一振荡主导，则谱熵低。
# - **低频功率占比**：窗口可分辨的两个最慢振荡占总功率的比例。
#
# 将熵除以相应频率数量下的理论最大值，使结果介于零和一之间，便于比较不同长度的窗口。不作归一化时，仅因长窗口提供更多频率可供分散，熵就会更高。
#
# 汇总功率时须处理一个细节。实数序列的正、负频率成对出现，`rfft` 对每对只返回一次。常数项没有配对；窗口长度为偶数时，最高频率也没有配对。因此偶数长度窗口中对最高频率箱使用一半权重，保证无论窗口长度如何，总功率都等于窗口内信号的能量。


# %%
def rolling_fft_features(
    signal: np.ndarray, window: int, target_periods: list[int]
) -> dict[str, np.ndarray]:
    # 中文说明
    # 对每个交易日之前 *window* 个交易日的观测计算频谱摘要。
    """Spectral summaries of the *window* sessions before each session."""
    n = len(signal)
    names = ["spectral_energy", "dominant_period", "spectral_entropy", "low_freq_ratio"]
    out = {name: np.full(n, np.nan) for name in names}
    out.update({f"energy_period_{p}": np.full(n, np.nan) for p in target_periods})
    out["valid"] = np.zeros(n, dtype=bool)

    frequencies = np.fft.rfftfreq(window)
    # 使用窗口可分辨的两个最慢振荡。按频率箱个数定义频带，可以保证在不同窗口长度下该频带都非空。
    slow_band = (frequencies > 0) & (frequencies < 3.0 / window)

    for t in range(window, n):
        segment = signal[t - window : t]
        power = np.abs(np.fft.rfft(segment - segment.mean())) ** 2
        if window % 2 == 0:
            power[-1] *= 0.5  # 未配对的最高频率箱，见此函数上方说明
        total = power[1:].sum()
        if total <= 0:
            continue

        out["spectral_energy"][t] = total
        out["dominant_period"][t] = 1.0 / frequencies[np.argmax(power[1:]) + 1]

        share = power[1:] / total
        share = share[share > 0]
        out["spectral_entropy"][t] = -np.sum(share * np.log(share)) / np.log(len(power) - 1)

        out["low_freq_ratio"][t] = power[slow_band].sum() / total

        for period in target_periods:
            centre = int(np.argmin(np.abs(frequencies - 1.0 / period)))
            out[f"energy_period_{period}"][t] = power[max(1, centre - 1) : centre + 2].sum()

        out["valid"][t] = True
    return out


# %%
FFT_WINDOW = 63  # 每个窗口内的交易日数，约一季度
TARGET_PERIODS = [5, 21, 63]  # 约对应一周、一月和一季度的交易日数

fft_out = rolling_fft_features(returns, FFT_WINDOW, TARGET_PERIODS)
covered = fft_out["valid"]

# %% [markdown]
# <a id="one-of-the-four-is-not-a-new-feature"></a>
#
# ## 四项指标中有一项没有新增信息
#
# 在解读这四列前，先弄清第一列究竟是什么。根据帕塞瓦尔定理，片段的总功率对应于各值偏离本段均值的平方和。因此窗口谱能量就是窗口方差乘以一个仅取决于窗口长度的常数，本身没有提供关于频率分布的信息。
#
# 以下分别用一个奇数窗口和一个偶数窗口验证。奈奎斯特频率箱的处理会直接影响这条恒等式：实数变换的正负频率一般成对，但偶数长度下最高频率没有配对，若对它按完整权重求和，总量中就会多出一个随数据变化的项。

# %%
parseval_rows = []
for window in [FFT_WINDOW, FFT_WINDOW + 1]:
    energy = rolling_fft_features(returns, window, TARGET_PERIODS)["spectral_energy"]
    variance = trailing(returns, window, np.var)
    usable = ~np.isnan(energy) & ~np.isnan(variance)
    ratio = energy[usable] / variance[usable]
    parseval_rows.append(
        {
            "window": window,
            "length": "odd" if window % 2 else "even",
            "correlation with the variance": np.corrcoef(energy[usable], variance[usable])[0, 1],
            "mean ratio": ratio.mean(),
            "spread of the ratio": ratio.std(),
            "half the squared window": window**2 / 2,
        }
    )
display(pd.DataFrame(parseval_rows))

# %% [markdown]
# 两种窗口长度下相关性都为一，二者之比均等于相应的固定常数，即窗口长度平方的一半。把谱能量和滚动方差同时交给模型，就等于重复提供同一列。保留较容易计算的一项即可。若关心究竟是*哪些*频率在贡献，应读其余三列。
#
# 这个原则不限于本例。如果变换保持总能量，要求总和时总会得到换过尺度的方差。新增派生特征之前先检查它可化简为什么。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(sessions[covered], fft_out["dominant_period"][covered], linewidth=0.8, color=COLORS["blue"])
for period, label in [(5, "One week"), (21, "One month")]:
    ax.axhline(period, color=COLORS["negative"], linestyle="--", linewidth=0.5)
    ax.annotate(
        label,
        xy=(0.005, period),
        xycoords=("axes fraction", "data"),
        xytext=(0, 2),
        textcoords="offset points",
        fontsize=7,
        color=COLORS["negative"],
    )
ax.set_ylabel("Sessions")
# 显示文字：主导周期：最强振荡位于哪个周期
ax.set_title("Dominant period: where the strongest oscillation sits")

ax = axes[1]
ax.plot(
    sessions[covered], fft_out["spectral_entropy"][covered], linewidth=0.8, color=COLORS["amber"]
)
ax.set_ylim(0, 1)
# 显示文字：占最大值的比例
ax.set_ylabel("Share of the maximum")
# 显示文字：谱熵：功率在各频率上分散得有多均匀
ax.set_title("Spectral entropy: how evenly the power is spread")

ax = axes[2]
ax.plot(
    sessions[covered], fft_out["low_freq_ratio"][covered], linewidth=0.8, color=COLORS["copper"]
)
SLOW_BINS = 2  # 低频占比所用的频带，以频率箱数表示
white_noise_share = SLOW_BINS / (FFT_WINDOW // 2)
ax.axhline(white_noise_share, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
# 显示文字：`{FFT_WINDOW // 2}` 个频率中的 `{SLOW_BINS}` 个：白噪声在该频带的预期份额
ax.annotate(
    f"{SLOW_BINS} of {FFT_WINDOW // 2} frequencies: the share under white noise",
    xy=(0.995, white_noise_share),
    xycoords=("axes fraction", "data"),
    xytext=(0, 4),
    textcoords="offset points",
    ha="right",
    fontsize=7,
    color=COLORS["neutral"],
)
# 显示文字：占总功率的比例
ax.set_ylabel("Share of total power")
ax.set_xlabel("Session")
# 显示文字：低频占比：两个最慢振荡的功率份额
ax.set_title("Low-frequency ratio: the share in the two slowest oscillations")

# 显示文字：`{FFT_WINDOW}` 个交易日窗口上的三项频谱特征
fig.suptitle(f"Three spectral features over a {FFT_WINDOW}-session window")
# 显示文字：三幅图共用时间轴。上图以交易日表示主导周期，序列起伏尖锐，多数时候靠近代表一周的短周期参考线，偶尔跳至远长的周期。中图的归一化谱熵较高且平坦，接近上界。下图将低频占比与白噪声在相同频带的预期份额（虚线）比较，实际值在其周围振荡，多数时候略低于它。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top plots the dominant period in "
    "sessions, a spiky series that mostly sits at the short end near the weekly reference "
    "line with occasional jumps to much longer periods. The middle plots the normalised "
    "spectral entropy, a high and fairly flat series close to the top of its range. The "
    "bottom plots the low-frequency ratio against a dashed reference at the share white "
    "noise would put in the same band, oscillating around and mostly below it.",
)

# %% [markdown]
# 三图从不同角度描述了日频指数收益的同一性质。熵接近最大值，意味着功率接近均匀分散；低频占比在白噪声对相同两箱的预期份额附近波动；频谱近乎平坦，哪个箱偶然最大主要由噪声决定，故主导周期来回跳。这正是接近白噪声序列的频谱特征。这些列的价值主要是识别对这种状态的*偏离*，而非本身带有结构性周期。

# %% [markdown]
# <a id="energy-at-calendar-periods"></a>
#
# ## 特定日历周期上的能量
#
# 除寻找峰值，还可事先指定关心的周期，考察附近有多少功率。`energy_period_*` 返回目标周期附近三个频率箱的原始功率，它会像其他功率量一样随窗口波动率升降。下图将每一项除以窗口总功率，使三者可相互比较且不依赖波动率水平。模型若直接读取原始列也应这样处理，否则很可能只是重复读了三次波动率。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for period, label, color in [
    (5, "Weekly", COLORS["blue"]),
    (21, "Monthly", COLORS["amber"]),
    (63, "Quarterly", COLORS["copper"]),
]:
    share = fft_out[f"energy_period_{period}"][covered] / fft_out["spectral_energy"][covered]
    ax.plot(sessions[covered], share, linewidth=0.7, color=color, label=label, alpha=0.85)
# 显示文字：占窗口总功率的比例
ax.set_ylabel("Share of window power")
ax.set_xlabel("Session")
# 显示文字：没有一个日历周期长期占据较高功率份额
ax.set_title("No calendar period holds a lasting share of the power")
ax.legend(fontsize=7)
# 显示文字：三条线分别代表各窗口在周频、月频和季频附近的功率份额。十年期间三者都在相同的较低范围波动，没有持续拉开差距或形成趋势。周频份额的单次峰值最高，季频最低。
show_with_alt(
    fig,
    "Three overlaid series showing the share of each window's power near the weekly, "
    "monthly and quarterly frequencies. All three oscillate in the same low range with no "
    "persistent separation and no trend over the decade; the weekly share reaches the "
    "highest individual peaks and the quarterly share the lowest.",
)

# %% [markdown]
# <a id="part-3-a-steadier-estimate-of-the-same-thing"></a>
#
# # 第 3 部分：更稳定地估计同一个频谱
#
# 单个窗口的傅里叶变换是有噪声的频谱估计。窗口加长并不会使估计方差下降，因为它带来的是更多频率，而非每个频率更精确的估计。**Welch 法**用频率分辨率换稳定性：将序列切成重叠片段，分别变换再取平均。可分辨频率变少，逐频率估计却更稳。

# %%
WELCH_SEGMENT = 128  # 每段的交易日数
WELCH_OVERLAP = 64  # 相邻分段重叠的交易日数

welch_freqs, welch_psd = welch(returns, fs=1.0, nperseg=WELCH_SEGMENT, noverlap=WELCH_OVERLAP)
welch_periods = np.where(welch_freqs > 0, 1.0 / np.maximum(welch_freqs, 1e-12), np.inf)

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
ax.semilogy(welch_freqs[1:], welch_psd[1:], linewidth=1, color=COLORS["blue"])
for frequency, label in [(1 / 5, "Weekly"), (1 / 21, "Monthly"), (1 / 63, "Quarterly")]:
    ax.axvline(frequency, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
    ax.annotate(
        label,
        xy=(frequency, 0.98),
        xycoords=("data", "axes fraction"),
        rotation=90,
        fontsize=6,
        va="top",
        ha="right",
        color=COLORS["neutral"],
    )
# 显示文字：每个交易日的周期数
ax.set_xlabel("Cycles per session")
# 显示文字：功率，对数刻度
ax.set_ylabel("Power, log scale")
# 显示文字：全部频率
ax.set_title("Across all frequencies")

ax = axes[1]
slow_half = slice(1, 50)
ax.plot(
    welch_periods[slow_half],
    welch_psd[slow_half],
    linewidth=1,
    marker="o",
    markersize=2,
    color=COLORS["blue"],
)
# 显示文字：周期，交易日数
ax.set_xlabel("Period, sessions")
ax.set_ylabel("Power")
# 显示文字：低频部分，以周期为横轴
ax.set_title("The slow half, on a period axis")

# 显示文字：收益率的频谱近乎平坦
fig.suptitle("The return spectrum is close to flat")
# 显示文字：同一 Welch 估计的两种视图。左图以频率为横轴、功率为对数纵轴，虚线分别标出周频、月频和季频。整条曲线接近水平，标记处均无突出峰值。右图截取较慢的一半，横轴换成以交易日计的周期，同样接近平坦，只见一些小幅起伏。
show_with_alt(
    fig,
    "Two panels of the same Welch estimate. The left plots power against frequency on a "
    "log vertical axis with dashed markers at the weekly, monthly and quarterly "
    "frequencies; the curve is close to horizontal across the whole range with no peak at "
    "any marker. The right plots the slow half against period in sessions and shows the "
    "same near-flat level with scattered small fluctuations.",
)

# %% [markdown]
# 白噪声的频谱平坦，日频指数收益非常接近这一情形。没有突出的日历频率本身就是结果：流动性充足的指数若存在可交易的周周期，很可能早已被套利消除。在这里真找到一个，倒应先怀疑计算。会随时间变化的是整条曲线的*高度*，对应波动率，下图将展示。

# %% [markdown]
# <a id="frequency-against-time"></a>
#
# ## 频率与时间
#
# 在移动窗口重复相同估计并将结果排成矩阵，一轴是时间，一轴是周期长度，以颜色表示相应组合的功率。竖向色带表示某段时间各频率一起波动加剧；横向色带则指某一周期长期保持较强，图中并无此现象。

# %%
PSD_WINDOW = 252  # 每次估计使用的交易日数，约一年
PSD_STEP = 5  # 两次估计相隔的交易日数，约一周
PSD_SEGMENT = 64  # 每次估计内部各分段的交易日数，也决定可分辨的最长周期


def rolling_welch_psd(signal: np.ndarray, window: int, step: int, segment: int):
    # 中文说明
    # 在连续窗口上取得 Welch 估计，返回窗口终点索引、频率及功率。
    """Welch estimates over successive windows; returns their end indices, frequencies, power."""
    ends, estimates, frequencies = [], [], None
    for end in range(window, len(signal), step):
        freqs, power = welch(
            signal[end - window : end],
            fs=1.0,
            nperseg=min(segment, window // 2),
            noverlap=segment // 2,
        )
        frequencies = freqs if frequencies is None else frequencies
        ends.append(end)
        estimates.append(power)
    return np.array(ends), frequencies, np.array(estimates)


psd_ends, psd_freqs, psd_matrix = rolling_welch_psd(returns, PSD_WINDOW, PSD_STEP, PSD_SEGMENT)

# %%
drawn = psd_freqs > 0
periods = 1.0 / psd_freqs[drawn]
power = np.log10(psd_matrix[:, drawn].T)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
# 色域覆盖数据中段，不取极端值作端点，以免少数单元格压缩其余颜色差异。
mesh = ax.pcolormesh(
    sessions[psd_ends],
    periods,
    power,
    cmap=SPECTRUM_CMAP,
    shading="auto",
    vmin=np.percentile(power, 2),
    vmax=np.percentile(power, 98),
)
ax.set_ylim(periods.min(), periods.max())
# 显示文字：周期，交易日数
ax.set_ylabel("Period, sessions")
# 显示文字：窗口结束的交易日
ax.set_xlabel("Session the window ends")
# 显示文字：功率随波动率升降，没有集中在某个固定周期
ax.set_title("Power moves with volatility, not with any period")
# 显示文字：功率，以 10 为底的对数
fig.colorbar(mesh, ax=ax, label="Power, log base 10")
# 显示文字：热力图横轴为时间，纵轴为振荡周期，浅色代表低功率，深色代表高功率。同一时点的纵向颜色接近一致，没有哪个周期突出。自 2020 年中至 2021 年出现一条覆盖全部高度的宽深色带，2023 年前后又出现一条较浅的色带。
show_with_alt(
    fig,
    "A heat map with time across the bottom and oscillation period up the side, shaded "
    "from pale for low power to dark for high. The shading is close to uniform vertically "
    "at any given time, so no period stands out. It darkens across the whole height for a "
    "wide band running from mid-2020 into 2021, and again more faintly around 2023.",
)

# %% [markdown]
# 解读时有两点。首先，深色带出现晚于触发事件，结束也更晚：每列基于*截至*该交易日的一年，一段高波动月份会令所有仍包含它的后续窗口变深，影响可延续一年。其次，可见的最长周期受窗口内的分段长度限制。之所以用 64 个交易日的片段平均，是为了提升稳定性，其代价便是最长只能分辨 64 个交易日的振荡。

# %% [markdown]
# <a id="part-4-the-feature-table"></a>
#
# # 第 4 部分：特征表
#
# 在三种窗口长度下计算相同的三列。短窗口可分辨频率少，更新快；长窗口频率分辨率高，反应慢。保留三种窗口，让模型使用有信息的时间尺度。

# %%
FEATURE_WINDOWS = [21, 63, 126]

feature_columns = {"timestamp": sessions}
for window in FEATURE_WINDOWS:
    computed = rolling_fft_features(returns, window, TARGET_PERIODS)
    for name in ["spectral_entropy", "low_freq_ratio", "dominant_period"]:
        feature_columns[f"{name}_{window}d"] = computed[name]

# Polars 区分 NaN 与 null，`drop_nulls` 只删除后者，因此先转换预热行再删除。
feature_df = (
    pl.DataFrame(feature_columns).with_columns(pl.exclude("timestamp").fill_nan(None)).drop_nulls()
)
# 显示文字：特征表：`{feature_df.height:,}` 行，`{feature_df.width - 1}` 个特征列
print(f"Feature table: {feature_df.height:,} rows, {feature_df.width - 1} feature columns")
display(feature_df.tail(5))

# %% [markdown]
# <a id="what-they-are-worth"></a>
#
# ## 这些特征有多少预测价值？
#
# 本例的**信息系数**是某个特征与随后五个交易日收益之间的皮尔逊相关。要注意两点。前瞻窗口重叠，相邻行不独立，不能仅凭行数推断显著性。另外，十年样本只算一个相关系数，无法说明该关系是否在十年间始终存在。

# %%
FORWARD_SESSIONS = 5

forward = np.full(len(prices), np.nan)
forward[:-FORWARD_SESSIONS] = (prices[FORWARD_SESSIONS:] - prices[:-FORWARD_SESSIONS]) / prices[
    :-FORWARD_SESSIONS
]

scored = feature_df.join(
    pl.DataFrame({"timestamp": sessions, "forward_return": forward}).with_columns(
        pl.col("forward_return").fill_nan(None)
    ),
    on="timestamp",
    how="inner",
).drop_nulls()
forward_values = scored["forward_return"].to_numpy()

ic_df = pd.DataFrame(
    [
        {
            "feature": column,
            "information coefficient": np.corrcoef(scored[column].to_numpy(), forward_values)[0, 1],
            "sessions": scored.height,
        }
        for column in scored.columns
        if column not in ("timestamp", "forward_return")
    ]
).sort_values("information coefficient", key=abs, ascending=False)
display(ic_df)

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 度量内容 | 是否只用当时及此前信息 |
# |---|---|---|
# | `spectral_entropy` | 功率在频率间分布的均匀程度，按最大值归一化 | 是 |
# | `dominant_period` | 窗口内最强振荡的周期 | 是 |
# | `low_freq_ratio` | 窗口可分辨的两个最慢振荡所占功率份额 | 是 |
# | `energy_period_*` | 指定日历周期附近几个频率箱的原始功率 | 是 |
# | 小波分量 | 按时间尺度分解的序列 | **否**，变换读取整个序列 |
#
# 此处特意未列 `spectral_energy`。它只是换过尺度的窗口方差，直接算滚动方差即可。

# %% [markdown]
# <a id="the-librarys-spectral-helpers"></a>
#
# ## 库中的频谱辅助函数
#
# `ml4t.engineer` 提供两个相关表达式，回答的问题与上述特征有所不同。
#
# `rolling_entropy` 将窗口观测值分箱，计算所得直方图的香农熵，单位为**比特**。它描述收益分布的熵。上文的谱熵问的是功率如何分散到各频率，这里问的是观测值如何分散到各取值区间。最大值为箱数以二为底的对数，打印的均值应与之对照。
#
# `fourier_features` 并不衡量观测序列本身，尽管名称可能使人如此理解。它根据调用者给定的基础周期，在若干谐波上为**行索引**生成成对的正弦、余弦列，完全不使用价格。这能让线性模型表达已知长度的平滑周期，是另一种正当用途。默认基础周期为 390，即美股常规交易时段的分钟数；用于日频数据时必须明确传入真正想表达的周期。

# %%
ENTROPY_WINDOW = 50
ENTROPY_BINS = 10
SEASONAL_PERIOD = 252  # 一年内的交易日数，也是正弦、余弦列要描述的周期
SEASONAL_COMPONENTS = 3

seasonal = fourier_features("close", n_components=SEASONAL_COMPONENTS, period=SEASONAL_PERIOD)
engineered = spy.with_columns(**seasonal).with_columns(
    return_entropy=rolling_entropy("returns", window=ENTROPY_WINDOW, n_bins=ENTROPY_BINS)
)

entropy_values = engineered["return_entropy"].drop_nulls()
# 显示文字：收益率滚动熵：均值 `{entropy_values.mean():.3f}` 比特
print(f"Rolling entropy of returns: mean {entropy_values.mean():.3f} bits")
# 显示文字：`{ENTROPY_BINS}` 个箱的最大可能熵：`{np.log2(ENTROPY_BINS):.3f}` 比特
print(f"Maximum possible with {ENTROPY_BINS} bins: {np.log2(ENTROPY_BINS):.3f} bits")
# 显示文字：季节性基函数列：`{SEASONAL_COMPONENTS}` 个谐波对应 `{len(seasonal)}` 列
print(f"Seasonal basis columns: {len(seasonal)} for {SEASONAL_COMPONENTS} harmonics")
display(
    engineered.select(["timestamp", "fourier_sin_1", "fourier_cos_1", "return_entropy"]).tail(3)
)

# %% [markdown]
# 这个熵接近最大值，是对前述平坦频谱的一个分布侧描述。五十个交易日窗口内的收益值在所设分箱中分布得相当均匀。若某个窗口中的值变得集中，分数就会降低，这才是该特征要侦测的偏离。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **小波分解是研究工具。** 本例的分解使用整段序列，因此任何分量都不能直接用作相应时点的特征。分解结果可帮助判断哪些时间尺度值得用来计算滚动特征。
# 2. **小波族的选择不如分解层数重要。** 三种小波族给出的慢速分量几乎相同，差别主要体现在最快的细节分量上。分解层数决定各尺度覆盖的周期范围。
# 3. **检查派生特征可以化简为什么。** 对给定的窗口长度，总谱能量等于窗口方差乘以一个常数。两者的相关系数为 1，且比值恒定，这两项结果共同印证了这一关系。把两列都交给模型，相当于把同一列输入两次。
# 4. **比较不同长度的窗口前，先对依赖窗口长度的量做尺度调整。** 窗口内的频率越多，谱熵的上限就越高，因此这里将谱熵除以其理论最大值。使用原始谱熵时，长窗口可能仅因可分辨的频率更多就排在短窗口之前。
# 5. **频谱平坦本身就是一项发现。** 指数日收益率几乎没有周期结构，频谱特征有助于识别收益率何时偏离这种状态。随时间变化的是整个频谱的水平，它反映波动率。`08_garch_volatility` 直接对波动率建模。
#
# **已知限制。** 这里的每个频谱量都假定窗口内的数据来自同一个保持不变的过程。如果窗口内出现波动率突变，估计结果就把两种状态平均在了一起。信息系数根据单只证券的数据计算，且用于计算未来收益率的窗口相互重叠，无法据此判断统计显著性。小波尺度与滚动窗口长度的对应关系是经验规则，本例仅通过相关性加以检验，未作理论推导。
#
# **下一步**：`06_path_signatures` 从路径本身提取特征，`07_arima_features` 介绍在时域中拟合的模型。
