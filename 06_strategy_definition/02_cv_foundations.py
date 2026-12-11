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
# <a id="cross-validation-for-financial-machine-learning"></a>
#
# # 金融机器学习中的交叉验证
#
# **《机器学习交易》第三版 · 第 6 章：策略研究框架**
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本从基本原理出发，逐步构建时间序列的交叉验证方法：
#
# 1. **决策时点的样本可用性**——设计验证方案的核心约束
# 2. **数据集的三种用途**——训练、验证和最终留出测试
# 3. **K 折交叉验证**——随机打乱时间序列为什么会出问题
# 4. **向前滚动交叉验证**——扩展窗口与滚动窗口
# 5. **标签缓冲区（剔除，purging）**——防止前瞻标签造成信息泄漏
# 6. **特征缓冲区（隔离，embargo）**——防止回看特征造成信息泄漏
# 7. **按交易日历交叉验证**——交易日与自然日的区别
# 8. **嵌套向前滚动验证**——为多个测试年份分别重新调参
# 9. **组合剔除交叉验证（CPCV）**——构建多条回测路径
# 10. **综合应用**——将配置转换为评估规程
#
# **对应书中内容**：第 6.5 节（时间序列评估规程）。
#
# **参考文献**：
# - López de Prado（2018），*《金融机器学习进阶》（Advances in Financial Machine Learning）*，第 7 章。
# - Bailey、Borwein、López de Prado 和 Zhu（2014），《回测过拟合的概率》（The Probability of Backtest Overfitting）。

# %%
# 中文说明
# 第 6 章的交叉验证基础。
"""Cross-validation foundations for Chapter 6."""

from math import comb

import exchange_calendars as xcals
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.patches import Patch, Rectangle
from ml4t.diagnostic.splitters import CombinatorialCV, WalkForwardCV
from ml4t.diagnostic.splitters.config import WalkForwardConfig
from plotly.subplots import make_subplots
from sklearn.model_selection import KFold

from utils.modeling import get_cv_config
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% [markdown]
# 交叉验证示意图始终使用三种角色配色：训练集用主色，验证折用琥珀色突出显示，缓冲区用浅中性色。

# %%
TRAIN_C, TRAIN_EDGE = COLORS["slate"], COLORS["blue"]
VAL_C, VAL_EDGE = COLORS["amber"], COLORS["copper"]
BUFFER_C, BUFFER_EDGE = COLORS["silver_muted"], COLORS["neutral"]

# %% tags=["parameters"]
N_VIZ = 504
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# ---
#
# <a id="data-setup"></a>
#
# ## 数据准备
#
# 本笔记本全程使用纽约证券交易所（NYSE）2014–2025 年的交易日历，覆盖 12 年。

# %%
nyse = xcals.get_calendar("XNYS")
sessions = nyse.sessions_in_range("2014-01-01", "2025-12-31")
dates = pd.DatetimeIndex(sessions, tz="UTC")
df_dates = pd.DataFrame({"idx": np.arange(len(dates))}, index=dates)

# 显示文字：纽约证券交易所 2014–2025 年的交易日数：`{len(dates):,}`
print(f"NYSE sessions 2014–2025: {len(dates):,}")


# %% [markdown]
# <a id="visualization-helper"></a>
#
# ### 绘图辅助函数


# %%
def plot_splits(splits, dates, *, title="", figsize=(12, 3.5)):
    # 中文说明
    # 以实际日期为横轴，用水平条绘制向前滚动划分。
    """Plot walk-forward splits as horizontal bars with real dates."""
    n_folds = len(splits)
    fig, ax = plt.subplots(figsize=figsize)

    for i, (tr, va) in enumerate(splits):
        y = n_folds - i
        tr_start, tr_end = dates[tr[0]], dates[tr[-1]]
        va_start, va_end = dates[va[0]], dates[va[-1]]

        # 识别剔除间隔（训练终点与验证起点的索引之差大于 1）
        gap = va[0] - tr[-1]

        ax.barh(
            y, tr_end - tr_start, left=tr_start, height=0.6, color=TRAIN_C, edgecolor=TRAIN_EDGE
        )
        ax.barh(y, va_end - va_start, left=va_start, height=0.6, color=VAL_C, edgecolor=VAL_EDGE)

        if gap > 2:
            ax.barh(
                y,
                va_start - tr_end,
                left=tr_end,
                height=0.6,
                color=BUFFER_C,
                edgecolor=BUFFER_EDGE,
                hatch="//",
                linewidth=0.5,
            )

    ax.set_yticks(range(1, n_folds + 1))
    ax.set_yticklabels([f"Fold {n_folds - i}" for i in range(n_folds)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.set_title(title)

    handles = [
        Patch(facecolor=TRAIN_C, label="Training"),
        Patch(facecolor=VAL_C, label="Validation"),
    ]
    if any(va[0] - tr[-1] > 2 for tr, va in splits):
        handles.insert(
            1, Patch(facecolor=BUFFER_C, edgecolor=BUFFER_EDGE, hatch="//", label="Label buffer")
        )
    ax.legend(handles=handles, loc="upper right")
    return fig


# %% [markdown]
# ---
#
# <a id="1-decision-time-admissibility"></a>
#
# ## 1. 决策时点的样本可用性
#
# 设计交叉验证时，每一项选择都应回答同一个问题：
#
# > **在决策时点 $t$，哪些带标签的样本当时已经可以使用？**
#
# 只要一个样本的标签、特征或筛选条件依赖于 $t$ 时尚不可知的信息，就必须把它排除在训练集之外。第 6.5 节列出了五条未来信息可能渗入过去决策的途径：
#
# | 泄漏途径 | 例子 | 防范方法 |
# |---|---|---|
# | **标签泄漏** | 计算 21 天远期收益率标签所用的价格区间与验证期重叠 | 设置标签缓冲区，剔除重叠样本 |
# | **标准化泄漏** | 用全样本均值和标准差计算 Z 分数 | 使用扩展窗口做变换 |
# | **阈值泄漏** | 按全样本分位数生成标签 | 使用滚动分位数阈值 |
# | **幸存者泄漏** | 仅用存续至今的公司训练模型 | 逐期更新可交易标的范围 |
# | **历史时点泄漏** | 使用决策后才披露的基本面数据 | 为数据披露预留保守的时滞 |
#
# 本笔记本的交叉验证方案通过**标签缓冲区**防范第一类泄漏，即标签泄漏，同时标出其他几类泄漏可能出现的环节。

# %% [markdown]
# ---
#
# <a id="2-three-dataset-roles"></a>
#
# ## 2. 数据集的三种用途
#
# 开始实验前，把数据划分为三个互不重叠的部分：
#
# | 数据集 | 用途 | 何时使用 |
# |---|---|---|
# | **训练集** | 拟合模型参数 | 训练时 |
# | **验证集** | 选择超参数、比较模型 | 开发过程中 |
# | **最终留出测试集** | 对最终表现作无偏估计 | 在研究结束时只使用一次 |
#
# **最终留出测试集应在研究开始时就封存**，开发期间不再打开。用其中的数据作任何开发决策，都会污染最终的评估结果。

# %%
# 数据划分：训练 5 年｜验证 5 年｜留出 2 年
train_end = pd.Timestamp("2018-12-31", tz="UTC")
val_end = pd.Timestamp("2023-12-31", tz="UTC")

train_mask = dates <= train_end
val_mask = (dates > train_end) & (dates <= val_end)
test_mask = dates > val_end

partition_df = pd.DataFrame(
    {
        "Period": ["Training", "Validation", "Holdout Test"],
        "Start": [
            dates[0].date(),
            dates[train_mask.sum()].date(),
            dates[train_mask.sum() + val_mask.sum()].date(),
        ],
        "End": [train_end.date(), val_end.date(), dates[-1].date()],
        "Trading Days": [train_mask.sum(), val_mask.sum(), test_mask.sum()],
    }
)
partition_df

# %% [markdown]
# **规则**：最终留出测试集绝不用于选择模型、调整超参数或作出其他任何开发决策。

# %% [markdown]
# ---
#
# <a id="3-k-fold-cross-validation"></a>
#
# ## 3. K 折交叉验证
#
# 标准 K 折交叉验证会随机打乱样本，并轮流选取一个折作验证。这适用于独立同分布的数据，但会**破坏时间序列的时序结构**：模型可能用未来的数据训练，却被用来预测过去。

# %%
n_samples = 100
sample_indices = np.arange(n_samples)

kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)

fig, axes = plt.subplots(5, 1, figsize=(12, 5), sharex=True)

for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(sample_indices)):
    ax = axes[fold_idx]
    colors = np.zeros(n_samples)
    colors[val_idx] = 1

    for i in range(n_samples):
        color = VAL_C if colors[i] == 1 else TRAIN_C
        ax.bar(i, 1, width=1, color=color, edgecolor="none")

    ax.set_ylabel(f"Fold {fold_idx + 1}", rotation=0, labelpad=30, va="center")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlim(-0.5, n_samples - 0.5)

# 显示文字：样本索引（时间）
axes[-1].set_xlabel("Sample Index (Time)")
# 显示文字：K 折交叉验证：训练与验证样本随机分布
axes[0].set_title("K-Fold CV: Random Train/Validation Distribution")
axes[0].legend(
    handles=[
        Patch(facecolor=TRAIN_C, label="Training"),
        Patch(facecolor=VAL_C, label="Validation"),
    ],
    loc="upper right",
    fontsize=8,
    frameon=True,
    facecolor="white",
    framealpha=0.9,
    edgecolor=COLORS["silver_muted"],
)
# 显示文字：五幅条带图上下排列，每幅代表 K 折中的一折，横轴从左到右按时间顺序排列样本索引。每个样本用一个细条表示，灰蓝色代表训练，琥珀色代表验证。没有任何一幅图中的琥珀色细条组成单个连续区段：五幅图中有四幅从左到右都有零散的验证样本；第四幅在前面三分之一没有验证样本，之后则散布在剩余区间内。
show_with_alt(
    fig,
    "Five stacked strip panels, one per k-fold, each running left to right over the "
    "sample index in time order. Every sample is a thin bar coloured slate for "
    "training or amber for validation. In no panel do the amber bars form one "
    "contiguous block: four of the five scatter them from one edge of the panel to "
    "the other, and the fourth panel puts none in its first third and scatters the "
    "rest across the remainder.",
)

# %% [markdown]
# 在第 1 折中，模型用未来的样本（索引 80–100）训练，再去预测过去。这违反了决策时点的样本可用性约束。

# %% [markdown]
# ---
#
# <a id="4-walk-forward-cross-validation"></a>
#
# ## 4. 向前滚动交叉验证
#
# **向前滚动交叉验证**遵循时间先后：训练始终**早于**验证。常见的两种做法是使用**扩展窗口**和**滚动窗口**。
#
# 这里用 `ml4t.diagnostic.splitters` 中的 `WalkForwardCV`，按纽约证券交易所的实际交易日生成各折。

# %% [markdown]
# <a id="expanding-window"></a>
#
# ### 扩展窗口
#
# 每向前走一折，训练窗口就随之延长，纳入截至当时的全部历史数据。

# %%
cv_exp = WalkForwardCV(n_splits=5, test_size=252, expanding=True)
splits_exp = list(cv_exp.split(df_dates))

fig = plot_splits(splits_exp, dates, title="Expanding Window Walk-Forward CV")
# 显示文字：五个横条分别代表五个折，日历轴覆盖 2014 至 2025 年。每折的灰蓝色训练条都从同一个左端点开始，延伸到琥珀色的一年验证条的起点。随着折数增加，训练条逐折变长。
show_with_alt(
    fig,
    "Five horizontal bars, one per fold, on a calendar axis from 2014 to 2025. Each "
    "fold shows a slate training bar starting at the same left edge and ending where "
    "an amber validation bar of one year begins, and the training bar is longer in "
    "each successive fold.",
)

# %% [markdown]
# **优点**：使用全部可用数据。**缺点**：各折训练集大小不一，可能影响模型的表现。

# %% [markdown]
# <a id="rolling-window"></a>
#
# ### 滚动窗口
#
# 训练窗口长度固定。每向前滚动一步，较早的数据就从窗口中移出。

# %%
cv_roll = WalkForwardCV(n_splits=5, test_size=252, train_size=1260, expanding=False)
splits_roll = list(cv_roll.split(df_dates))

fig = plot_splits(splits_roll, dates, title="Rolling Window Walk-Forward CV")
# 显示文字：日历轴覆盖 2014 至 2025 年，五个横条分别代表五个折。每折都先显示灰蓝色训练条，再接上一年长的琥珀色验证条。前两折的训练条从坐标轴左端开始并逐渐变长，后三折的训练条等长，随各自的验证条一起向右平移。
show_with_alt(
    fig,
    "Five horizontal bars, one per fold, on a calendar axis from 2014 to 2025. Each "
    "fold shows a slate training bar followed by an amber validation bar of one year. "
    "The first two training bars start at the left edge of the axis and grow, and the "
    "last three are the same length and slide to the right with their validation bars.",
)

# %% [markdown]
# **优点**：训练集大小一致，过时的数据不会影响模型。**缺点**：会舍弃一部分数据。如果较早的数据仍有参考价值，可以选择扩展窗口；如果认为市场状态会变化，可以选择滚动窗口。
#
# 图中还能看出训练集大小是从哪一折开始一致的。`train_size` 要求使用五年的交易日，但前两折找不到那么长的历史，因此训练窗口在样本起点被截断，与扩展窗口图中的结果完全相同。只有第 3 到第 5 折拥有完整的指定窗口。滚动方案是在历史长度首次足以容纳整个窗口的那一折起才保证训练集规模固定，并非从第一折起就固定。

# %% [markdown]
# ---
#
# <a id="5-label-buffer-purging"></a>
#
# ## 5. 标签缓冲区：剔除重叠样本
#
# 向前滚动交叉验证遵守了时间顺序，但还有个更隐蔽的问题：**标签往往要过一段时间才能确定**。时点 $t$ 对应的 21 天远期收益率标签使用从 $t$ 到 $t+21$ 的价格。如果验证从 $t+10$ 开始，训练标签就已经“看过”验证期中的 11 个价格。
#
# 这就是**标签泄漏**，也是最常见的一种前视偏差。

# %% [markdown]
# <a id="visualizing-the-overlap-problem"></a>
#
# ### 用图解释区间重叠

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=[52],
        y=[0.5],
        mode="markers",
        marker=dict(size=20, color=COLORS["slate"]),
        name="Training sample",
    )
)
fig.add_trace(
    go.Scatter(
        x=[52, 57],
        y=[0.4, 0.4],
        mode="lines+markers",
        line=dict(color=COLORS["slate"], width=3),
        marker=dict(size=10),
        name="Label horizon (5 days)",
    )
)
fig.add_vrect(x0=53, x1=60, fillcolor=COLORS["amber"], opacity=0.2, line_width=0)
# 显示文字：验证集
fig.add_annotation(x=56.5, y=0.7, text="Validation Set", showarrow=False, font=dict(size=12))

fig.add_vrect(x0=53, x1=57, fillcolor=COLORS["negative"], opacity=0.25, line_width=0)
fig.add_annotation(
    x=55,
    y=0.25,
    text="Overlap",
    showarrow=False,
    font=dict(color=COLORS["negative"], size=14),
)

# 显示文字：训练标签的观察期限延伸进了验证窗口
fig.update_layout(
    title="A training label's horizon reaching into the validation window",
    xaxis_title="Day",
    yaxis_visible=False,
    height=300,
    showlegend=True,
)
# 显示文字：一条以天数为单位的时间轴。训练样本位于第 52 天，其五天标签区间用延伸至第 57 天的短线表示。琥珀色带表示从第 53 天开始的验证集。凡标签区间与验证色带重叠的日期，都用红色标出并注明“重叠”。
show_plotly_with_alt(
    fig,
    "A single day axis. One training sample sits at day 52 with a five-day label "
    "horizon drawn as a short line to day 57. An amber band marks the validation set "
    "from day 53 onward, and the days where the label horizon and the validation band "
    "cover the same range are shaded red and labelled Overlap.",
)

# %% [markdown]
# <a id="the-solution-label-buffer-purge-gap"></a>
#
# ### 解决方法：设置标签缓冲区（剔除间隔）
#
# 训练应至少提前 $h$ 个样本结束，这里 $h$ 是标签期限。López de Prado（2018）将这种做法称为**剔除（purging）**。
#
# $$\text{Training End} \leq \text{Validation Start} - h$$

# %%
fig = go.Figure()

fig.add_vrect(x0=30, x1=47, fillcolor=COLORS["slate"], opacity=0.3, line_width=0)
# 显示文字：训练
fig.add_annotation(
    x=38.5, y=0.8, text="Training", showarrow=False, font=dict(size=12, color=COLORS["slate"])
)

fig.add_vrect(x0=48, x1=52, fillcolor=COLORS["neutral"], opacity=0.2, line_width=0)
# 显示文字：标签缓冲区
# （5 天）
fig.add_annotation(
    x=50,
    y=0.5,
    text="Label Buffer\n(5 days)",
    showarrow=False,
    font=dict(size=10, color=COLORS["neutral"]),
)

fig.add_vrect(x0=53, x1=70, fillcolor=COLORS["amber"], opacity=0.3, line_width=0)
# 显示文字：验证
fig.add_annotation(
    x=61.5, y=0.8, text="Validation", showarrow=False, font=dict(size=12, color=COLORS["copper"])
)

fig.add_trace(
    go.Scatter(
        x=[47],
        y=[0.3],
        mode="markers+text",
        marker=dict(size=15, color=COLORS["slate"]),
        text=["Last train sample"],
        textposition="middle left",
        name="Training",
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=[47, 52],
        y=[0.3, 0.3],
        mode="lines+markers",
        line=dict(color=COLORS["slate"], width=2, dash="dot"),
        marker=dict(size=8),
        name="Label (safe)",
    )
)

# 显示文字：同一条日期轴上的训练期、标签缓冲区与验证期
fig.update_layout(
    title="Training, label buffer and validation on one day axis",
    xaxis_title="Day",
    yaxis_visible=False,
    height=300,
    showlegend=True,
)
# 显示文字：一条日期轴上依次排列三个色带：灰蓝色训练期、灰色的五天标签缓冲区，以及琥珀色验证期。最后一个训练样本标在训练色带的右端。它的五天标签区间用点线表示，并在缓冲区内结束，没有延伸到验证期。
show_plotly_with_alt(
    fig,
    "A single day axis carrying three shaded bands in order: a slate training band, a "
    "grey label buffer band of five days, and an amber validation band. The last "
    "training sample is marked at the right edge of the training band and its "
    "five-day label horizon is drawn as a dotted line that ends inside the buffer, "
    "short of the validation band.",
)

# %% [markdown]
# <a id="walk-forward-cv-with-label-buffer"></a>
#
# ### 带标签缓冲区的向前滚动验证
#
# `WalkForwardCV` 通过 `label_horizon` 参数设置标签缓冲区。指定 `calendar='XNYS'` 后，间隔将按**纽约证券交易所的交易日**计算。

# %%
# 扩展窗口，标签缓冲区为 21 天
cv_purge_exp = WalkForwardCV(
    n_splits=5,
    test_size=252,
    expanding=True,
    label_horizon=21,
    calendar="XNYS",
)
splits_purge_exp = list(cv_purge_exp.split(df_dates))

fig = plot_splits(
    splits_purge_exp, dates, title="Expanding Window with Label Buffer (21 trading days)"
)
# 显示文字：这仍是扩展窗口的分折图。每个灰蓝色训练条的末端与琥珀色验证条的起点之间都插入了一段带斜线纹理的灰色区域。
show_with_alt(
    fig,
    "The expanding-window fold chart again, with a hatched grey band inserted between "
    "the end of each slate training bar and the start of its amber validation bar.",
)

# %%
# 滚动窗口，标签缓冲区为 21 天
cv_purge_roll = WalkForwardCV(
    n_splits=5,
    test_size=252,
    train_size=1260,
    expanding=False,
    label_horizon=21,
    calendar="XNYS",
)
splits_purge_roll = list(cv_purge_roll.split(df_dates))

fig = plot_splits(
    splits_purge_roll, dates, title="Rolling Window with Label Buffer (21 trading days)"
)
# 显示文字：这仍是滚动窗口的分折图。每个灰蓝色训练条的末端与琥珀色验证条的起点之间都插入了一段带斜线纹理的灰色区域。
show_with_alt(
    fig,
    "The rolling-window fold chart again, with a hatched grey band inserted between "
    "the end of each slate training bar and the start of its amber validation bar.",
)

# %% [markdown]
# 带斜线的区域是**标签缓冲区**。在这 21 个纽约证券交易所交易日里，训练标签会与验证期重叠。这些样本从训练集中剔除，也不加入验证集，直接舍弃。

# %% [markdown]
# ---
#
# <a id="6-feature-buffer-embargo"></a>
#
# ## 6. 特征缓冲区：隔离期
#
# 标签缓冲区防止的是**向前看**造成的泄漏，即训练标签偷看了验证期。还有第二条泄漏途径：**向后回看构造的特征**可能使用验证数据，从而把它们带入训练集。
#
# 这种情况在 **CPCV** 和 **K 折**方案中尤其重要：按日历时间排序时，某个训练区块可能出现在验证区块*之后*。例如，验证区块之后的第一个训练样本，如果使用 60 天滚动特征，就可能用到 60 天的验证期价格。
#
# López de Prado（2018）把这种隔离措施称为 **embargo**。
#
# | 缓冲区 | 时间方向 | 防范的问题 | 何时需要 |
# |---|---|---|---|
# | **标签缓冲区**（purge，剔除） | 向前看 | 训练标签使用验证期的信息 | 始终需要 |
# | **特征缓冲区**（embargo，隔离） | 向后看 | 训练特征使用验证数据 | CPCV、K 折 |
#
# 在纯粹的向前滚动交叉验证中，训练始终早于验证，没有训练样本紧随验证区块之后，因此特征缓冲区为**零**。

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

# 图 (a)：标签缓冲区——向前看
ax = axes[0]
ax.barh(1, 5, left=0, height=0.6, color=TRAIN_C, edgecolor=TRAIN_EDGE)
ax.barh(
    1, 1.5, left=5, height=0.6, color=BUFFER_C, edgecolor=BUFFER_EDGE, hatch="//", linewidth=0.5
)
ax.barh(1, 3, left=6.5, height=0.6, color=VAL_C, edgecolor=VAL_EDGE)
ax.annotate(
    "",
    xy=(6.3, 0.55),
    xytext=(5.2, 0.55),
    arrowprops=dict(arrowstyle="->", color=COLORS["neutral"], lw=1.5),
)
# 显示文字：标签期限
ax.text(5.75, 0.45, "label horizon", ha="center", va="center", fontsize=8, color=COLORS["neutral"])
ax.set_xlim(-0.5, 10)
ax.set_ylim(0.3, 1.7)
ax.set_yticks([])
# 显示文字：(a) 标签缓冲区（剔除）
ax.set_title("(a) Label Buffer (Purge)")
ax.legend(
    handles=[
        Patch(facecolor=TRAIN_C, label="Train"),
        Patch(facecolor=BUFFER_C, hatch="//", label="Buffer"),
        Patch(facecolor=VAL_C, label="Validation"),
    ],
    fontsize=7,
    loc="upper right",
)

# 图 (b)：特征缓冲区——向后看（CPCV 情形）
ax = axes[1]
ax.barh(1, 3, left=0, height=0.6, color=VAL_C, edgecolor=VAL_EDGE)
ax.barh(
    1, 1.5, left=3, height=0.6, color=BUFFER_C, edgecolor=BUFFER_EDGE, hatch="\\\\", linewidth=0.5
)
ax.barh(1, 5, left=4.5, height=0.6, color=TRAIN_C, edgecolor=TRAIN_EDGE)
ax.annotate(
    "",
    xy=(3.2, 0.55),
    xytext=(4.3, 0.55),
    arrowprops=dict(arrowstyle="->", color=COLORS["neutral"], lw=1.5),
)
# 显示文字：特征回看窗口
ax.text(
    3.75, 0.45, "feature lookback", ha="center", va="center", fontsize=8, color=COLORS["neutral"]
)
ax.set_xlim(-0.5, 10)
ax.set_ylim(0.3, 1.7)
ax.set_yticks([])
# 显示文字：(b) 特征缓冲区（隔离）
ax.set_title("(b) Feature Buffer (Embargo)")
ax.legend(
    handles=[
        Patch(facecolor=VAL_C, label="Validation"),
        Patch(facecolor=BUFFER_C, hatch="\\\\", label="Buffer"),
        Patch(facecolor=TRAIN_C, label="Train"),
    ],
    fontsize=7,
    loc="upper right",
)

# 显示文字：两幅并排的单条时间轴示意图。图 (a) 从左到右依次为灰蓝色训练期、正向斜线标出的缓冲区与琥珀色验证期，一支标注“标签期限”的箭头从训练区块向右指。图 (b) 的顺序相反：先是琥珀色验证期，再是反向斜线的缓冲区，最后是灰蓝色训练期；一支标注“特征回看窗口”的箭头从训练区块向左指。
show_with_alt(
    fig,
    "Two single-bar schematics side by side. Panel (a) runs slate training, then a "
    "forward-hatched buffer, then amber validation, with an arrow pointing right from "
    "the training block labelled label horizon. Panel (b) reverses the order: amber "
    "validation, a back-hatched buffer, then slate training, with an arrow pointing "
    "left from the training block labelled feature lookback.",
)

# %% [markdown]
# **(a)** 在向前滚动验证中，训练早于验证。标签缓冲区剔除那些标签期限延伸到验证期的训练样本。
#
# **(b)** 在 CPCV 中，训练区块可能位于验证区块之后。特征缓冲区剔除那些因向后回看而使用了验证数据的训练样本。

# %% [markdown]
# ---
#
# <a id="7-calendar-aware-cross-validation"></a>
#
# ## 7. 按交易日历做交叉验证
#
# 一个**容易忽略却很重要的细节**是，金融市场并非每个自然日都交易。纽约证券交易所每年约有 252 个交易日，而非 365 个。按月度远期收益率设定 21 天的标签期限时，这里的 21 天是指 **21 个交易日**。

# %% [markdown]
# <a id="the-problem-naive-calendar-day-purging"></a>
#
# ### 问题：简单按自然日剔除
#
# 2024 年 1 月有 31 个自然日，却只有 21 个纽约证券交易所交易日。若简单地剔除 2 月 1 日之前的 21 个自然日（1 月 11–31 日），实际上只剔除了 14 个交易日，仍有 7 个交易日的信息可能泄漏。

# %%
fig, ax = plt.subplots(figsize=(12, 4))

jan_dates = pd.date_range("2024-01-01", "2024-01-31", freq="D")
holidays = pd.to_datetime(["2024-01-01", "2024-01-15"])  # 元旦、马丁·路德·金纪念日

for i, d in enumerate(jan_dates):
    is_weekend = d.dayofweek >= 5
    is_holiday = d in holidays
    is_non_trading = is_weekend or is_holiday

    color = BUFFER_C if is_non_trading else "white"
    edge = BUFFER_EDGE if is_non_trading else COLORS["silver_muted"]
    rect = Rectangle((i, 0), 0.9, 0.9, facecolor=color, edgecolor=edge, linewidth=0.5)
    ax.add_patch(rect)
    ax.text(i + 0.45, 0.45, str(d.day), ha="center", va="center", fontsize=7)

# 简单按自然日剔除的区域（1 月 11–31 日，即 2 月 1 日前的 21 个自然日）
for i in range(10, 31):
    rect = Rectangle(
        (i, 0),
        0.9,
        0.9,
        facecolor=VAL_C,
        edgecolor=VAL_EDGE,
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax.add_patch(rect)

# 正确处理时还需剔除的区域（1 月 2–10 日）
for i in range(1, 10):
    rect = Rectangle(
        (i, 0),
        0.9,
        0.9,
        facecolor=TRAIN_C,
        edgecolor=TRAIN_EDGE,
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax.add_patch(rect)

# 显示文字：按自然日计算：21 个自然日只有 14 个交易日
ax.text(
    15.5,
    1.4,
    "Naive: 21 calendar days is only 14 trading days",
    ha="center",
    fontsize=9,
    fontweight="bold",
)
# 显示文字：正确做法：延长剔除区间，
# 使其包含 21 个交易日
ax.text(5, -1.2, "Correct: extend the purge to\n21 trading days", ha="center", fontsize=8)

ax.set_xlim(-0.5, 31.5)
ax.set_ylim(-1.6, 1.9)
ax.set_aspect("equal")
ax.axis("off")
# 显示文字：2024 年 1 月：按自然日剔除与按交易日剔除的比较
ax.set_title("January 2024: Naive vs Trading-Day-Aware Purging", pad=14)
ax.legend(
    handles=[
        Rectangle((0, 0), 1, 1, facecolor=VAL_C, edgecolor=VAL_EDGE, label="Naive purge only"),
        Rectangle(
            (0, 0), 1, 1, facecolor=TRAIN_C, edgecolor=TRAIN_EDGE, label="Additional correct purge"
        ),
        Rectangle((0, 0), 1, 1, facecolor=BUFFER_C, edgecolor=BUFFER_EDGE, label="Non-trading day"),
    ],
    loc="lower right",
    bbox_to_anchor=(1.0, -0.05),
    fontsize=7,
    ncol=3,
)
# 显示文字：一行从 1 到 31 编号的方格，代表 2024 年 1 月的每一天。按自然日计算时会剔除的方格用琥珀色标出，从 11 日延续到月底；这种做法会漏掉的较早日期用灰蓝色标出，从 2 日至 10 日。1 日是假期，底色保持浅色。各着色区间内的周末和假日则用相应颜色的深色调表示。两组日期的说明分别标在方格行的上方与下方。
show_with_alt(
    fig,
    "A single row of 31 numbered squares for the days of January 2024. The squares a "
    "naive calendar-day purge would remove are filled amber and run from the 11th to "
    "the end of the month; the earlier squares it would miss are filled slate and run "
    "from the 2nd to the 10th. The 1st is left pale because it is a holiday, and "
    "weekends and holidays inside a filled group show as a darker shade of that "
    "group's colour. The two groups are annotated above and below the row.",
)

# %% [markdown]
# **规则**：剔除间隔始终要按**交易日**计算。将 `calendar` 参数传给 `WalkForwardCV` 后，它会自动处理这个区别。

# %% [markdown]
# <a id="calendar-aware-splits-in-practice"></a>
#
# ### 使用交易日历划分数据
#
# 传入 `calendar='XNYS'` 后，`WalkForwardCV` 就会按纽约证券交易所的交易日计算标签缓冲区，并跳过周末和休市日。

# %%
# 按交易日历划分：标签缓冲区为 21 个交易日
cv_nyse = WalkForwardCV(
    n_splits=3, test_size=252, expanding=True, label_horizon=21, calendar="XNYS"
)
splits_nyse = list(cv_nyse.split(df_dates))

# 显示文字：使用纽约证券交易所日历进行向前滚动验证，标签缓冲区为 21 个交易日：
print("Walk-forward with 21 trading-day label buffer (NYSE calendar):\n")
for i, (tr, va) in enumerate(splits_nyse):
    # va[0] - tr[-1] 计算的是*索引*之差。两个区块之间剔除 21 个交易日时，两个端点的索引相差 22。应报告实际留在两端之间、没有使用的交易日数，这才是 `label_horizon=21` 要求的数量。
    purged_sessions = va[0] - tr[-1] - 1
    train_end_date = dates[tr[-1]]
    val_start_date = dates[va[0]]
    gap_calendar = (val_start_date - train_end_date).days
    # 显示文字：第 `{i + 1}` 折：训练结束于 `{train_end_date.date()}`，验证开始于 `{val_start_date.date()}`
    print(f"  Fold {i + 1}: train ends {train_end_date.date()}, val starts {val_start_date.date()}")
    # 显示文字：剔除了 `{purged_sessions}` 个交易日（`{gap_calendar}` 个自然日）
    print(f"          purged = {purged_sessions} trading sessions ({gap_calendar} calendar days)")

# %% [markdown]
# 每一折都留出 21 个交易日，恰好等于标签期限。把周末和节假日也算上，这 21 个交易日横跨约 30 个自然日。简单剔除 21 个*自然日*（例如 2024 年 1 月 11–31 日），只会移除 14 个交易日，留下 7 个交易日的标签泄漏。`calendar='XNYS'` 这个参数确保缓冲区按实际交易日计数。
#
# 上面的数字容易读错，请留意一个算术细节：训练集最后一行与验证集第一行的*索引*相差 22，而不是 21。剔除 21 个交易日，意味着两个端点之间有 21 行，因此两端相距 22。缓冲区仍是 21；若把 22 当作缓冲区长度来引用，就犯了差一位的错误。

# %% [markdown]
# ---
#
# <a id="8-nested-walk-forward"></a>
#
# ## 8. 嵌套向前滚动验证
#
# 标准向前滚动交叉验证在一段验证期（例如 2019–2023 年）选择超参数，随后在留出期（2024–2025 年）测试一次。等时间来到 2025 年，原先选定的超参数可能已经过时。
#
# **嵌套向前滚动验证**增加一层**外循环**：每向前移动一次测试窗口，就重新选择一次超参数。
#
# - **内循环**：通过向前滚动交叉验证选择超参数 $\lambda^*$。
# - **外循环**：向前移动测试窗口，然后重新运行内循环。
#
# 这样会得到**多个测试时点**，每个时点都使用刚选出来的超参数，因此能够观察调参结果随时间变化有多不稳定。

# %%
# 两个外层折：在 2024 年测试（用 2019–2023 年调参），在 2025 年测试（用 2020–2024 年调参）。
nested_folds = []

for fold in range(5):
    val_year = 2019 + fold
    nested_folds.append(
        {
            "Outer": 1,
            "Inner Fold": fold + 1,
            "Train": f"2014–{val_year - 1}",
            "Validation": str(val_year),
            "Test": 2024,
        }
    )

for fold in range(5):
    val_year = 2020 + fold
    nested_folds.append(
        {
            "Outer": 2,
            "Inner Fold": fold + 1,
            "Train": f"2014–{val_year - 1}",
            "Validation": str(val_year),
            "Test": 2025,
        }
    )

pd.DataFrame(nested_folds)

# %% [markdown]
# <a id="nested-walk-forward-timeline"></a>
#
# ### 嵌套向前滚动验证的时间线
#
# 每个外层折都先完成一整轮内部向前滚动交叉验证，选出 $\lambda^*$，再在自己的测试年份上评估。

# %%
fig, ax = plt.subplots(figsize=(13, 4.5))

outer_folds = [
    {"test_year": 2024, "val_years": list(range(2019, 2024))},
    {"test_year": 2025, "val_years": list(range(2020, 2025))},
]

y = 0
outer_boundaries = []
for oi, outer in enumerate(outer_folds):
    # 内层折
    for fi, val_yr in enumerate(outer["val_years"]):
        y += 1
        train_s = pd.Timestamp("2014-01-02", tz="UTC")
        train_e = pd.Timestamp(f"{val_yr - 1}-12-31", tz="UTC")
        val_s = pd.Timestamp(f"{val_yr}-01-02", tz="UTC")
        val_e = pd.Timestamp(f"{val_yr}-12-31", tz="UTC")

        ax.barh(y, train_e - train_s, left=train_s, height=0.5, color=TRAIN_C, edgecolor=TRAIN_EDGE)
        ax.barh(y, val_e - val_s, left=val_s, height=0.5, color=VAL_C, edgecolor=VAL_EDGE)

    # 测试区块（图中纵向跨越各内层折）
    test_s = pd.Timestamp(f"{outer['test_year']}-01-02", tz="UTC")
    test_e = pd.Timestamp(f"{outer['test_year']}-12-31", tz="UTC")
    y_mid = y - len(outer["val_years"]) / 2 + 0.5
    ax.barh(
        y_mid,
        test_e - test_s,
        left=test_s,
        height=len(outer["val_years"]) * 0.55,
        color=COLORS["neutral"],
        edgecolor=COLORS["blue"],
        alpha=0.3,
    )
    # 显示文字：测试年份 `{outer['test_year']}`
    ax.text(
        test_s + (test_e - test_s) / 2,
        y_mid,
        f"Test {outer['test_year']}",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=COLORS["blue"],
    )

    # 外层折的组标签（位于训练条左侧）
    # 显示文字：外层
    # 第 `{oi + 1}` 折
    ax.text(
        pd.Timestamp("2013-04-01", tz="UTC"),
        y_mid,
        f"Outer\nfold {oi + 1}",
        ha="right",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=COLORS["neutral"],
    )

    outer_boundaries.append(y + 0.5)
    # 外层折之间的分隔线
    if oi < len(outer_folds) - 1:
        y += 1.0

# 在各外层折之间绘制水平分隔线
for boundary in outer_boundaries[:-1]:
    ax.axhline(boundary + 0.5, color=COLORS["neutral"], linestyle="--", linewidth=0.8, alpha=0.7)

ax.set_yticks([])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
# 显示文字：嵌套向前滚动验证：2 个外层折 × 5 个内层折
ax.set_title("Nested Walk-Forward: 2 Outer Folds × 5 Inner Folds")
ax.legend(
    handles=[
        Patch(facecolor=TRAIN_C, label="Train (inner)"),
        Patch(facecolor=VAL_C, label="Validation (inner)"),
        Patch(facecolor=COLORS["neutral"], alpha=0.3, label="Test (outer)"),
    ],
    loc="lower left",
    bbox_to_anchor=(0.0, -0.22),
    ncol=3,
    frameon=True,
    facecolor="white",
    framealpha=0.9,
    edgecolor=COLORS["silver_muted"],
)
# 显示文字：日历轴从 2014 年延伸至 2026 年。十个横条分为两组，每组五个，中间以虚线隔开，分别标为外层第 1 折和外层第 2 折。每个横条都由一个从左端开始的灰蓝色训练段和随后一年长的琥珀色验证段组成。在同组中从上往下看，每个验证段比上一行提早一年，因此最上方的横条最长。每组右侧、越过最长横条的终点后，有一块半透明灰色矩形标示该外层折的测试年份；矩形宽一年，高度约覆盖五个横条中的三个。
show_with_alt(
    fig,
    "Ten horizontal bars on a calendar axis running from 2014 to 2026, in two groups "
    "of five separated by a dashed divider and labelled Outer fold 1 and Outer fold 2. "
    "Each bar is a slate training span starting at the left edge, followed by a "
    "one-year amber validation span that steps back a year with each bar down the "
    "group, so the top bar in each group is the longest. To the right of each group, "
    "past the end of its longest bar, a translucent grey block one year wide and as "
    "tall as three of the five bars marks that outer fold's test year.",
)

# %% [markdown]
# 每个外层折都用刚刚选出的 $\lambda^*$ 生成测试预测。若 $\lambda^*_1 \neq \lambda^*_2$，说明所选超参数在两个调参时期之间并不稳定，不能仅凭其中一个时期的结果就把某个调优值直接用于生产。

# %% [markdown]
# ---
#
# <a id="9-combinatorial-purged-cv-cpcv"></a>
#
# ## 9. 组合剔除交叉验证（CPCV）
#
# 标准向前滚动验证只产生**一条回测路径**，即一串按时间排列的样本外预测。这条路径的好坏可能有运气成分。
#
# **CPCV** 将时间轴划分为 $N$ 个连续区块，每次留出 $k$ 个区块用来验证，在其余 $N - k$ 个区块上训练，并在边界剔除可能泄漏信息的样本。对所有 $\binom{N}{k}$ 种取法重复以上过程。然后将验证预测拼成**多条完整的回测路径**，每条路径都恰好覆盖每个时间区块一次。
#
# 每条路径本身就是一次完整的样本外回测。每个区块的预测来自相应的一次划分，各区块的预测拼接在一起；这样，任一区块的预测都不依赖于将该区块本身用于训练的数据。

# %%
N, K = 6, 2
n_splits = comb(N, K)  # C(6,2) = 15
n_paths = (K * n_splits) // N  # = 5

# 显示文字：共 `{N}` 个区块，每次留出 `{K}` 个（N、k）→ `{n_splits}` 次划分、`{n_paths}` 条回测路径
print(f"N={N} blocks, k={K} held out → {n_splits} splits, {n_paths} backtest paths")

# %% [markdown]
# 下图展示每次划分中各样本属于哪一类区块：纵轴是划分，横轴是样本索引。图上没有任何地方表示某种数值大小，因为划分本身没有数值；它只是一种分组，承载的信息仅限于每个样本属于哪个区块。

# %%
set_global_seeds(SEED)
X_viz = np.random.randn(N_VIZ, 5)

cv_cpcv = CombinatorialCV(n_groups=6, n_test_groups=2, label_horizon=5, embargo_size=2)
splits_cpcv = list(cv_cpcv.split(X_viz))

# 0 = purged/embargoed, 1 = training, 2 = validation
occupancy = np.zeros((len(splits_cpcv), N_VIZ))
for r, (train_idx, val_idx) in enumerate(splits_cpcv):
    occupancy[r, train_idx] = 1
    occupancy[r, val_idx] = 2

fig = go.Figure(
    go.Heatmap(
        z=occupancy,
        x=np.arange(N_VIZ),
        y=[f"Split {i + 1}" for i in range(len(splits_cpcv))],
        colorscale=[
            [0.0, COLORS["neutral"]],
            [0.33, COLORS["neutral"]],
            [0.34, COLORS["slate"]],
            [0.66, COLORS["slate"]],
            [0.67, COLORS["amber"]],
            [1.0, COLORS["amber"]],
        ],
        zmin=0,
        zmax=2,
        showscale=False,
        hovertemplate="Sample %{x}<br>%{y}<extra></extra>",
    )
)
# 显示文字：CPCV 每次划分中的训练样本、验证样本和缓冲区样本
# 显示文字：样本索引
fig.update_layout(
    title="Training, validation and buffer samples in each CPCV split",
    xaxis_title="Sample index",
    height=460,
    width=900,
    yaxis=dict(autorange="reversed"),
)
# 显示文字：一张十五行的热力图，每行对应一次 CPCV 划分，列按样本索引排列。灰蓝色单元格为训练样本，琥珀色为验证样本，灰色为因剔除或隔离而不用的样本。每个区块边界的灰格只有几列宽，按此图的尺寸很难与邻格分清。每行从六个区块中留出两个：若它们不相邻，则显示为两条琥珀色带；若相邻，则连成一条宽带。没有任何两行留出同一对区块。
show_plotly_with_alt(
    fig,
    "A heatmap with fifteen rows, one per CPCV split, and the sample index across the "
    "columns. Each cell is slate for training, amber for validation, or grey for a "
    "purged or embargoed sample; the grey cells are a few columns wide at each block "
    "boundary and are not separable from their neighbours at this size. Each row holds "
    "out two of the six blocks, which read as two amber bands where the two blocks are "
    "apart and as one wide band where they are adjacent, and no two rows hold out the "
    "same pair.",
)

# %% [markdown]
# 琥珀色代表验证，灰蓝色代表训练。经过剔除或隔离的样本为灰色，但在当前比例下，每个区块边缘的灰带只有几个像素宽：缓冲区只有 5 + 2 个样本，而一个区块有 84 个样本。因此，下方直接打印计数，无需靠目测估算。横向比较各行的琥珀色位置：没有两次划分使用同一对区块做验证，这就是“组合”在这里的含义。
#
# <a id="assembling-the-paths"></a>
#
# ### 拼出完整的回测路径
#
# 本节有一个可以具体验证的结论：$C(6,2) = 15$ 次划分能产生 **5** 条回测路径。每条*路径*由若干次划分组成，这些划分的验证区块恰好不重不漏地铺满整条时间线。因此，每条路径需要 $6/2 = 3$ 次划分，全部划分可拼出 $15/3 = 5$ 条路径。每个区块会在 $C(5,1) = 5$ 次不同的划分中用作验证，每条路径恰好一次。
#
# 构造方法与安排循环赛赛程时的配对方法相同：固定一个区块，让其他区块轮转，再依次读出每一轮的配对。

# %%
# 用循环赛的 1-因子分解法，把 6 个区块配成 5 条路径，每条路径含 3 对互不重叠的区块。
blocks = list(range(N))
fixed, rotating = blocks[0], blocks[1:]
paths = []
for round_i in range(N - 1):
    order = rotating[round_i:] + rotating[:round_i]
    pairs = [(fixed, order[0])]
    pairs += [(order[j], order[len(order) - j]) for j in range(1, N // 2)]
    paths.append(sorted(tuple(sorted(pr)) for pr in pairs))

# 记录每次划分用来验证的那一对区块，以便按划分编号标识路径。
block_bounds = np.array_split(np.arange(N_VIZ), N)
split_pair = {}
for r, (_, val_idx) in enumerate(splits_cpcv):
    val_blocks = tuple(
        sorted({b for b, idx in enumerate(block_bounds) if len(np.intersect1d(idx, val_idx))})
    )
    split_pair[r] = val_blocks

n_purged = (occupancy == 0).sum(axis=1)
# 显示文字：每次划分因剔除或隔离而移除的样本数：总计 `{N_VIZ}` 个样本中，移除 `{n_purged.min()}` 至 `{n_purged.max()}` 个（中位数为 `{int(np.median(n_purged))}`）
print(
    f"Purged/embargoed per split: {n_purged.min()} to {n_purged.max()} samples "
    f"of {N_VIZ} (median {int(np.median(n_purged))})"
)
# 显示文字：共 `{len(splits_cpcv)}` 次划分，每次用 `{N}` 个区块中的 `{K}` 个做验证
print(f"{len(splits_cpcv)} splits, each validating {K} of {N} blocks")
# 显示文字：每个区块共被用来验证 `{sum((1 for v in split_pair.values() if 0 in v))}` 次
print(f"Each block is validated {sum(1 for v in split_pair.values() if 0 in v)} times")
# 显示文字：各条路径（每条都恰好覆盖全部 `{N}` 个区块一次）：
print(f"\nPaths (each tiles all {N} blocks exactly once):\n")
for i, pth in enumerate(paths):
    members = [str(r + 1) for pr in pth for r, v in split_pair.items() if v == pr]
    covered = sorted(b for pr in pth for b in pr)
    # 显示文字：路径 `{i + 1}`：验证配对 `{pth}` → 覆盖区块 `{covered}`，对应划分 `{members}`
    print(f"  Path {i + 1}: validation pairs {pth} -> blocks {covered}, splits {members}")
# 显示文字：共 `{len(paths)}` 条路径，与公式 C(N,k)*k/N = `{n_splits}`*`{K}`/`{N}` = `{n_paths}` 的预测一致
print(f"\n{len(paths)} paths, as C(N,k)*k/N = {n_splits}*{K}/{N} = {n_paths} predicts")

# %% [markdown]
# 灰色区域表示在区块边界由标签缓冲区（剔除）和特征缓冲区（隔离）移除的样本。当 $N=6$、$k=2$ 时，15 次划分可以组成 5 条独立的回测路径。
#
# 若各条路径的夏普比率相近 → 结果较稳健。若各条路径差异很大 → 结果依赖具体路径，可能存在过拟合。Bailey 等人（2014）用**回测过拟合概率（PBO）**将这个问题形式化，即样本内排名未能在样本外维持的路径占比。第 17 章汇总完整回测结果时，还会讨论 PBO。

# %% [markdown]
# ---
#
# <a id="10-putting-it-together"></a>
#
# ## 10. 综合应用
#
# <a id="cv-method-comparison"></a>
#
# ### 交叉验证方法比较
#
# | 方法 | 路径数 | 标签缓冲区 | 特征缓冲区 | 适用情形 |
# |---|---|---|---|---|
# | 向前滚动验证 | 1 | 使用 | 不用（训练早于验证） | 常规评估 |
# | 嵌套向前滚动验证 | 每个测试年份 1 条 | 使用 | 不用 | 跨年测试，每年重新调参 |
# | CPCV | 多条 | 使用 | 使用 | 稳健性检验（第 17 章） |

# %% [markdown]
# <a id="from-config-to-protocol"></a>
#
# ### 从配置到规程
#
# `WalkForwardConfig` 用一个对象记录全部交叉验证设计决策。每个案例都在 `config/setup.yaml` 中保存这些事先确定的设定，后续笔记本通过 `get_cv_config()` 加载它们。

# %%
config = WalkForwardConfig(
    n_splits=5,
    test_size=252,
    train_size=1260,
    label_horizon=21,
    fold_direction="forward",
    calendar_id="NYSE",
)

config_table = pd.DataFrame(
    {
        "Parameter": list(config.model_dump().keys()),
        "Value": [str(v) for v in config.model_dump().values()],
    }
)
config_table

# %% [markdown]
# <a id="loading-a-case-study-protocol"></a>
#
# ### 读取案例研究的验证规程
#
# 每个案例将自身的交叉验证规程保存在 `case_studies/{id}/config/setup.yaml`。函数 `get_cv_config()` 负责将其载入 `WalkForwardConfig` 对象。

# %%
etf_config = get_cv_config("etfs")

# 显示文字：ETF 案例的交叉验证规程：
print("ETF case study CV protocol:")
for k, v in etf_config.model_dump().items():
    print(f"  {k}: {v}")

# %% [markdown]
# 该规程规定执行 8 次向前滚动划分：每次使用 10 年长的滚动训练窗口、1 年长的测试窗口，并设置 21 个交易日的标签缓冲区，与未来 1 个月收益率的标签相匹配。留出期（2024–2025 年）单独封存，仅用于最终验证。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="decision-time-admissibility"></a>
#
# ### 决策时点的样本可用性
# - 核心约束：要在时点 $t$ 做预测，训练时只能纳入在 $t$ 时已经可以获得的信息。
# - 五条泄漏途径：标签、标准化、阈值、幸存者筛选和历史时点处理。
#
# <a id="walk-forward-cv"></a>
#
# ### 向前滚动交叉验证
# - 训练始终早于验证，保持时间先后顺序。
# - 扩展窗口保留全部历史，滚动窗口固定长度。如何选择，取决于对市场状态变化的判断。
#
# <a id="label-buffer-purging"></a>
#
# ### 标签缓冲区（剔除）
# - 向前看的标签可能把验证数据泄漏到训练中。
# - 剔除验证开始之前一个标签期限内的训练样本。
# - 使用正确的市场日历，按**交易日**计算间隔。
#
# <a id="feature-buffer-embargo"></a>
#
# ### 特征缓冲区（隔离）
# - 向后回看的特征也可能把验证数据泄漏到训练中。
# - 在 CPCV 或 K 折方案中，训练区块在时间上位于验证区块之后时，需要考虑这种泄漏。
# - 在纯向前滚动验证中缓冲区为零，因为每一折都是先训练、后验证。
#
# <a id="nested-walk-forward"></a>
#
# ### 嵌套向前滚动验证
# - 外循环前移测试窗口，内循环重新选择超参数。
# - 可用来观察调参的不稳定性：理想情况下，$\lambda^*$ 在不同时期应当保持稳定。
#
# <a id="combinatorial-purged-cv"></a>
#
# ### 组合剔除交叉验证
# - 从相同的数据构建多条回测路径，有助于检验结果是否稳健。
# - 与回测过拟合概率有关（Bailey 等，2014）。
# - 第 17 章会详细讲解。
#
# **下一步**：查看 `case_studies/*/01_feasibility_analysis.py`，了解如何把这些概念应用于实际交易策略。
