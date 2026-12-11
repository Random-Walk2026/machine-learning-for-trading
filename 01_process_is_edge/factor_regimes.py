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
# <a id="factor-based-regime-detection"></a>
#
# # 基于因子的市场状态识别
#
# **第 1 章 · §1.4 跟上市场状态的变化**
#
# **Docker 镜像**: `ml4t`
#
# 市场每年的表现并不相同。同一套价值策略可以在漫长的扩张期持续赚取溢价，也可能连续十年亏损；同一套动量策略可能在一个季度内就回吐多年的收益。**市场状态**是指这样一段时期：各项收益率的联合表现足够稳定，可以将这段时期视为同一种市场环境。其间，各项收益率的均值、波动率及彼此间的相关性大致保持稳定，等到这一状态结束时才发生变化。
#
# 没有人发布市场状态标签。本笔记本用**高斯混合模型**（GMM）根据数据估计标签。模型把每个月的因子收益率向量视为从少数几个多元正态分布之一抽取的一个样本，既推断这些分布，也推断每个月的样本最可能来自哪个分布。输入数据是九种因子策略的月收益率，来自 AQR 的 Century of Factor Premia 数据集，该数据集始于 1927 年。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 用月度因子收益率面板拟合高斯混合模型，并读出模型将每个月分到了哪个簇。
# - 比较三项衡量不同特性的准则，选择保留多少个簇，并说明各项准则偏好什么。
# - 将市场状态时间线与已知日期的市场事件对照，判断各簇是否对应读者能够辨认的历史时期。
# - 衡量每个因子在各簇中的收益，据此说明市场状况恶化时，哪些因子能相互分散风险。
# - 解释为什么用全样本拟合得到的标签不能用作交易信号。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 1 章第 1.4 节“跟上市场状态的变化”。配套笔记本 `macro_regimes` 改用宏观经济指标估计市场状态。
#
# <a id="prerequisites"></a>
#
# ## 预备知识与数据
#
# - 熟悉高斯混合模型，以及本笔记本对照使用的两类原理不同的准则：一类是按参数数量对拟合似然施加惩罚的信息准则（BIC、AIC），另一类是衡量簇间分离程度的几何指标（轮廓系数）。下文会解释各项准则偏好什么，以及它们的判断不一致时意味着什么。这里假定你已了解 `GaussianMixture.fit` 背后的 EM 算法，不再讲解混合模型的拟合过程。如需了解这一过程，可参阅本仓库 `second-edition` 分支中的 `13_unsupervised_learning/03_clustering_algorithms/`，其中 `06_gaussian_mixture_models.ipynb` 逐步讲解期望步和最大化步，再拟合与本笔记本相同的模型，同目录的 `02_kmeans_implementation.ipynb` 则手工实现了 k-means。相关统计概念见 https://ml4trading.io/primer/。
# - 熟悉月收益率序列及其标准化方法（减去均值，再除以标准差），使尺度不同的序列对距离的贡献具有可比性。
# - 准备好 AQR 的 Century of Factor Premia 数据集。`AQRFactorProvider` 从 `ML4T_DATA_PATH` 下的 `data/factors/aqr` 读取该数据集。如缺少数据集，请用 `uv run python data/factors/aqr_download.py` 下载。
#
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能说明什么，有哪些局限
#
# 模型用全部历史数据拟合，再给同一段历史中的各个月份分配标签。由此可以描述因子空间是如何划分的，也可以看出有明确日期的事件落在划分出的哪个区域。每个月的标签都用到了其他所有月份的信息，包括之后的月份，因此这些标签只能描述样本，不能用于预测。要得到策略在当时就能据以行动的市场状态标签，需要沿时间向前滚动拟合，每次只使用截至当时可获得的信息。第 6 章起将介绍这种方法，后续案例研究章节会加以应用。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置
#
# AQR 数据提供器通过 `structlog` 记录何时下载数据、何时使用缓存。日志直接写入笔记本，不经过标准库的日志模块。将日志阈值提高到 `WARNING`，可以让数据加载单元格的输出更易读，同时仍能看到报告问题的消息。

# %%
# 中文说明
# 基于因子的市场状态识别 - 用高斯混合模型从 AQR 因子收益率中识别市场状态。
"""Factor-based regime detection - Gaussian mixture regimes over AQR factor returns."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import structlog
from IPython.display import Markdown, display
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from ml4t.data.providers import AQRFactorProvider
from ml4t.diagnostic.metrics import sharpe_ratio
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import utils.style as style
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))

COLORS = style.COLORS

# %% tags=["parameters"]
# 生产环境的默认设置（测试套件运行笔记本时，Papermill 会覆盖这些设置）
SEED = 42

# %% [markdown]
# <a id="settings-and-what-each-one-decides"></a>
#
# ### 各项设置及其作用
#
# `SEED` 固定下文所有估计器的初始化方式。高斯混合模型从随机起点出发，用期望最大化算法拟合。从不同起点运行两次，可能得到不同的局部最优解，也可能换一个簇被编号为 0。固定随机种子使本笔记本中的图可以复现。
#
# `N_REGIMES_GRID` 是要拟合和比较的一组候选簇数。至少要有两个簇才能把数据分开。搜索到六个簇为止：逐一考察这些簇数，是为了观察各项准则如何随簇数增加而变化，到六个簇时，它们的走势已经分化。
#
# `MONTHS_PER_YEAR` 用于将月度统计量年化。月均收益率乘以该值，月收益率的标准差则乘以该值的平方根。
#
# `ROLLING_VOL_MONTHS` 是绘制波动率序列所用的滚动窗口宽度。十二个月的窗口足够短，能反映同一市场状态内的波动变化，也足够长，不至于让某一个月主导估计结果。

# %%
N_REGIMES_GRID = [2, 3, 4, 5, 6]
MONTHS_PER_YEAR = 12
ROLLING_VOL_MONTHS = 12

OUTPUT_DIR = get_output_dir(1, "factor_regimes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

set_global_seeds(SEED)

# %% [markdown]
# <a id="load-the-factor-panel"></a>
#
# ## 加载因子面板
#
# AQR 的 Century of Factor Premia 数据集包含在多个资产类别中构建的多空因子策略的月收益率，以及直接持有各类资产的收益率。数据提供器返回的面板中，每行对应一个月，每列对应一种策略。

# %%
aqr_raw = AQRFactorProvider().fetch("century_premia")

date_range = aqr_raw.select(
    pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last")
)
# 显示文字：AQR Century of Factor Premia：`{aqr_raw.height}` 个月，`{aqr_raw.width - 1}` 个序列
print(f"AQR Century of Factor Premia: {aqr_raw.height} months, {aqr_raw.width - 1} series")
# 显示文字：覆盖期从 `{date_range['first'][0]:%Y-%m}` 至 `{date_range['last'][0]:%Y-%m}`
print(f"Covering {date_range['first'][0]:%Y-%m} to {date_range['last'][0]:%Y-%m}")

# %% [markdown]
# <a id="the-nine-series-used-here"></a>
#
# ### 本文使用的九个序列
#
# 其中四个序列对应跨资产多空策略，每种策略同时应用于股票指数、债券、货币和大宗商品：
#
# - **价值**策略买入相对于基本面基准估值较低的资产，卖出估值较高的资产。
# - **动量**策略买入过去一年上涨的资产，卖出过去一年下跌的资产。
# - **套利收益**策略买入收益率高的资产，卖出收益率低的资产。
# - **防御**策略买入低风险资产，卖出高风险资产。
#
# 另有两个序列分别将价值和动量策略仅用于美国股票市场。最后三个序列是直接持有股票指数、固定收益资产和大宗商品各自取得的收益率，而非多空策略的收益率。正是这三个序列，使我们能够从市场风险环境而不只是投资风格环境来判断每个月的状态。

# %%
FACTOR_COLUMNS = [
    "All asset classes Value",
    "All asset classes Momentum",
    "All asset classes Carry",
    "All asset classes Defensive",
    "US Stock Selection Value",
    "US Stock Selection Momentum",
    "Equity indices Market",
    "Fixed income Market",
    "Commodities Market",
]
EQUITY_COLUMN = "Equity indices Market"

missing = [c for c in FACTOR_COLUMNS if c not in aqr_raw.columns]
if missing:
    raise ValueError(
        f"The AQR file is missing {missing}. Re-fetch it with "
        "`uv run python data/factors/aqr_download.py`."
    )

# 以下图表使用简称，因为坐标轴放不下 AQR 的完整列名。
SHORT_NAMES = {
    "All asset classes Value": "Value",
    "All asset classes Momentum": "Momentum",
    "All asset classes Carry": "Carry",
    "All asset classes Defensive": "Defensive",
    "US Stock Selection Value": "US Value",
    "US Stock Selection Momentum": "US Momentum",
    "Equity indices Market": "Equity",
    "Fixed income Market": "Bonds",
    "Commodities Market": "Commodities",
}

# %% [markdown]
# <a id="what-is-actually-in-the-panel"></a>
#
# ### 面板实际包含哪些数据
#
# 聚类时，每个月都是九维空间中的一个点，因此只有九个序列都有数据的月份才能使用。下表列出每个序列的起始月份、观测数，以及它在原始文件中的均值和标准差。在查看任何基于面板计算的结果前，先读这张表：它说明哪个序列缩短了可用的历史区间，也显示各序列的尺度相差多大。这种尺度差异正是要先标准化再计算距离的原因。

# %%
coverage = pd.DataFrame(
    [
        {
            "Series": SHORT_NAMES[column],
            "First month": aqr_raw.filter(pl.col(column).is_not_null())["timestamp"].min(),
            "Months quoted": aqr_raw.select(pl.col(column).is_not_null().sum()).item(),
            "Mean (% / month)": aqr_raw.select(pl.col(column).mean()).item() * 100,
            "Std (% / month)": aqr_raw.select(pl.col(column).std()).item() * 100,
        }
        for column in FACTOR_COLUMNS
    ]
).set_index("Series")
coverage["First month"] = pd.to_datetime(coverage["First month"]).dt.strftime("%Y-%m")
coverage.style.format({"Mean (% / month)": "{:.2f}", "Std (% / month)": "{:.2f}"})

# %% [markdown]
# <a id="prepare-the-panel-for-clustering"></a>
#
# ## 为聚类准备面板数据
#
# 只要九个序列中有一个缺少某月的数据，就剔除该月，不填补缺失值。向前填充会重复使用上个月的收益率。这并没有找回缺失的观测值，而是虚构了一个观测值，混合模型还会将其当成支持某个簇的证据。
#
# 随后，将九个序列标准化，使均值为零、方差为一。上面的数据覆盖情况表说明了原因：面板中波动最大的序列，其月收益率标准差是波动最小序列的数倍，而欧氏距离主要取决于变化幅度最大的坐标。标准化使所有序列具有相同的尺度，这样划分结果反映的是面板整体变动的方向，而不会被碰巧尺度最大的那一列主导。

# %%
factors_pl = aqr_raw.select(["timestamp", *FACTOR_COLUMNS]).sort("timestamp").drop_nulls()

factors_df = factors_pl.select(FACTOR_COLUMNS).to_pandas()
factors_df.index = pd.DatetimeIndex(factors_pl["timestamp"].to_pandas())

factors_scaled = StandardScaler().fit_transform(factors_df)

start_year = factors_df.index.min().year
end_year = factors_df.index.max().year
# 显示文字：数据完整的月份数：`{len(factors_df)}`（`{start_year}` 至 `{end_year}`）
print(f"Complete months: {len(factors_df)} ({start_year} to {end_year})")

# %% [markdown]
# <a id="fit-a-grid-of-mixture-models"></a>
#
# ## 按候选簇数拟合一组混合模型
#
# 没有哪种检验能给出市场状态的真实数量，因此，选择多少种状态是比较候选模型后作出的建模决定。下面的辅助函数对每个候选簇数拟合一个混合模型，并分别记录三个量。
#
# **BIC** 即贝叶斯信息准则，它根据拟合得到的对数似然评价模型，惩罚项为自由参数个数乘以样本量的对数。**AIC** 即赤池信息准则，思路相同，但每个参数的惩罚固定为二。两项准则都是数值越低越好。BIC 对每个参数的惩罚随样本量增大，因此在时间跨度长的面板上，它比 AIC 更不倾向于增加簇。全协方差混合模型的参数数量增长很快：每增加一个簇，就要多估计一个九维均值向量和一个相应的协方差矩阵。两项准则对这些额外参数施加的惩罚不同。
#
# **轮廓系数**衡量的则是另一种特性。对每个月，先计算它到同簇其他月份的平均距离，再计算它到最近的其他簇中各个月份的平均距离，然后求两者之差并归一化。所有月份的结果取平均，即为整体轮廓系数。其范围是 -1 到 1，越高越好；负值表示典型月份离其他某个簇比离自身所属的簇更近。它从几何角度衡量簇的分离程度，不涉及似然。
#
# 我们还用相同的候选簇数拟合 k-means。它按到质心的距离划分数据，既不估计协方差，也不计算概率。因此，将它的轮廓系数与混合模型的轮廓系数并列比较，可以看出有多少分离效果来自混合模型所能拟合的簇形状。
#
# 最后两列统计的是上述三项准则都没有考察的量：相邻月份的标签改变了多少次，以及月份最少的簇包含多少个月。一项准则只能说明划分对数据的拟合程度。划分结果能否稳定维持足够长的时间，从而称得上是一种市场状态？每个簇的月份是否多到足以描述其特征？这是另外两个问题，而这两项计数是考察它们最省力的方法。


# %%
@dataclass(frozen=True)
class GmmFitResult:
    # 中文说明
    # 一个已拟合的混合模型，以及用于将其与其他模型比较的三个量。
    """One fitted mixture and the three quantities used to compare it against the others."""

    model: GaussianMixture
    labels: np.ndarray
    probabilities: np.ndarray
    bic: float
    aic: float
    silhouette: float


# %%
def fit_gmm_grid(
    x: np.ndarray,
    n_components_list: Iterable[int],
    random_state: int = SEED,
) -> dict[int, GmmFitResult]:
    # 中文说明
    # 对每个指定的簇数拟合一个全协方差混合模型。
    """Fit one full-covariance mixture per requested cluster count."""
    results: dict[int, GmmFitResult] = {}
    for n in n_components_list:
        model = GaussianMixture(
            n_components=n,
            covariance_type="full",
            random_state=random_state,
            n_init=10,
            reg_covar=1e-6,
        )
        model.fit(x)
        labels = model.predict(x)
        results[n] = GmmFitResult(
            model=model,
            labels=labels,
            probabilities=model.predict_proba(x),
            bic=float(model.bic(x)),
            aic=float(model.aic(x)),
            silhouette=float(silhouette_score(x, labels)),
        )
    return results


# %%
gmm_grid = fit_gmm_grid(factors_scaled, N_REGIMES_GRID)

kmeans_labels = {
    n: KMeans(n_clusters=n, random_state=SEED, n_init=10).fit_predict(factors_scaled)
    for n in N_REGIMES_GRID
}


def switch_count(labels: np.ndarray) -> int:
    # 中文说明
    # 相邻月份的标签发生变化的次数。
    """How many times consecutive months carry different labels."""
    return int(np.sum(np.diff(labels) != 0))


selection = pd.DataFrame(
    {
        "Clusters": N_REGIMES_GRID,
        "BIC": [gmm_grid[n].bic for n in N_REGIMES_GRID],
        "AIC": [gmm_grid[n].aic for n in N_REGIMES_GRID],
        "Silhouette (mixture)": [gmm_grid[n].silhouette for n in N_REGIMES_GRID],
        "Silhouette (k-means)": [
            silhouette_score(factors_scaled, kmeans_labels[n]) for n in N_REGIMES_GRID
        ],
        "Switches": [switch_count(gmm_grid[n].labels) for n in N_REGIMES_GRID],
        "Smallest cluster (months)": [
            int(np.bincount(gmm_grid[n].labels).min()) for n in N_REGIMES_GRID
        ],
    }
).set_index("Clusters")
selection.style.format(
    {
        "BIC": "{:,.0f}",
        "AIC": "{:,.0f}",
        "Silhouette (mixture)": "{:.3f}",
        "Silhouette (k-means)": "{:.3f}",
    }
)

# %% [markdown]
# <a id="reading-the-three-criteria-against-each-other"></a>
#
# ### 对照解读三项准则
#
# 下方的柱状图展示了表中的三列数据。两项信息准则的纵轴都放大了局部范围，因为候选模型之间的差异相对于准则值本身很小，如果纵轴从零开始，就看不出这些差异。轮廓系数图使用其本身的尺度，包含零点。


# %%
def plot_selection_criterion(ax: Axes, values: list[float], label: str, best: str) -> None:
    # 中文说明
    # 用柱状图展示一项准则，并突出显示该准则偏好的簇数。
    """Draw one criterion as bars, highlighting the count it favours."""
    bars = ax.bar(N_REGIMES_GRID, values, color=COLORS["recede"])
    chosen = int(np.argmin(values)) if best == "min" else int(np.argmax(values))
    bars[chosen].set_color(COLORS["amber"])
    ax.set_xlabel("Clusters")
    ax.set_ylabel(label)
    ax.set_xticks(N_REGIMES_GRID)


# %%
fig, axes = plt.subplots(1, 3, figsize=style.FIGSIZE["triple_h_tall"])

plot_selection_criterion(axes[0], selection["BIC"].tolist(), "BIC (lower is better)", "min")
plot_selection_criterion(axes[1], selection["AIC"].tolist(), "AIC (lower is better)", "min")
plot_selection_criterion(
    axes[2], selection["Silhouette (mixture)"].tolist(), "Silhouette (higher is better)", "max"
)
for ax, values in ((axes[0], selection["BIC"]), (axes[1], selection["AIC"])):
    span = values.max() - values.min()
    ax.set_ylim(values.min() - 0.15 * span, values.max() + 0.15 * span)

# 显示文字：BIC、AIC 和轮廓系数选出的市场状态数并不完全一致
# 显示文字：高亮柱表示各项准则偏好的簇数；请注意，BIC 和 AIC 的纵轴均放大了局部范围
style.add_message_title(
    axes[0],
    "BIC, AIC and silhouette do not pick the same number of regimes",
    subtitle="Highlighted bar is the count each criterion favours; note the zoomed axes on BIC and AIC",
)
# 显示文字：三幅柱状图的簇数均从二到六。随着簇数增加，BIC 上升，AIC 下降。轮廓系数在簇数超过最小值后急剧下降，在簇数较大时徘徊于零附近。
style.show_with_alt(
    fig,
    "Three bar charts over cluster counts two to six. BIC rises with the count, AIC falls "
    "with it, and the silhouette score falls sharply after the smallest count and hovers "
    "near zero at the larger ones.",
)

# %%
bic_choice = int(selection["BIC"].idxmin())
aic_choice = int(selection["AIC"].idxmin())
silhouette_choice = int(selection["Silhouette (mixture)"].idxmax())
# 显示文字：BIC 在**`{bic_choice}` 个簇**时最低，轮廓系数在簇数为 **`{silhouette_choice}`** 时最高，而 AIC 一直下降到本次拟合的最大簇数 **`{aic_choice}`**。
display(
    Markdown(
        f"BIC is lowest at **{bic_choice} clusters** and the silhouette score is highest at "
        f"**{silhouette_choice}**, while AIC keeps falling out to **{aic_choice}**, the "
        "largest count fitted."
    )
)

# %% [markdown]
# 当各项准则的判断不一致时，应根据模型的用途作出选择。AIC 关注预测似然，只要增加簇能提高预测似然，它就倾向于继续增加。最后两列显示了簇数较大时这样做的结果：标签切换得更频繁，而且至少有一个簇的月份太少，难以描述其特征。让一小部分样本拥有自己的协方差可以改善拟合，却无法让这部分样本成为人们能够说得清的市场状态。
#
# BIC 的惩罚随样本量而变，轮廓系数考察簇间分离程度，两者都要求簇之间的区别清楚到足以描述。要把市场状态写入风险报告，就需要满足这一要求。基于这一点，本笔记本后续采用双簇模型。下一节的时间线将展示簇数更多的模型如何分配新增的簇。

# %%
N_REGIMES_SELECTED = 2
# fit_gmm_grid 只对 N_REGIMES_GRID 中列出的簇数进行了拟合，下方绘制泳道图和分配标签的单元格会读取 gmm_grid[N_REGIMES_SELECTED]。如果缩小候选范围后该常量落在范围之外，却没有相应调整，运行到这些单元格时就会触发 KeyError。
assert N_REGIMES_SELECTED in N_REGIMES_GRID, (
    f"N_REGIMES_SELECTED={N_REGIMES_SELECTED} was never fitted; N_REGIMES_GRID={N_REGIMES_GRID}"
)

# %% [markdown]
# <a id="what-each-cluster-count-partitions"></a>
#
# ## 不同簇数如何划分样本
#
# 下方每个条带对应一个已拟合的模型。每个月都在其所属簇对应的行上着色。连续的水平色块表示模型将这一时段始终归为同一市场状态，零碎的色块则表示状态在这一时段内反复切换。对比各条带可以看出增加簇的实际作用：新增的簇是划出了一个可辨认的历史时期，还是由散布在整个世纪中的月份组成。


# %%
def decade_ticks(dates: pd.DatetimeIndex) -> tuple[list[int], list[str]]:
    # 中文说明
    # 月度索引中每个年代首月的刻度位置和标签。
    """Positions and labels for the first month of each decade in a monthly index."""
    years = dates.year.tolist()
    ticks = [
        j for j, year in enumerate(years) if year % 10 == 0 and (j == 0 or years[j - 1] != year)
    ]
    return ticks, [str(years[j]) for j in ticks]


# %%
def draw_swimlanes(ax: Axes, rows: np.ndarray, n_rows: int, cmap: ListedColormap) -> None:
    # 中文说明
    # 在 *rows* 指定的行上为每个月着色，每种市场状态占一行。
    """Shade each month in the row given by *rows*, one row per regime."""
    matrix = np.zeros((n_rows, len(rows)))
    matrix[rows, np.arange(len(rows))] = 1
    ax.imshow(
        matrix,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=1,
        extent=(0, len(rows), -0.5, n_rows - 0.5),
        interpolation="nearest",
        origin="lower",
    )
    for boundary in range(1, n_rows):
        ax.axhline(y=boundary - 0.5, color=COLORS["bg_light"], linewidth=1.5)


# %%
lane_cmap = ListedColormap([COLORS["bg_light"], COLORS["blue"]])
ticks, tick_labels = decade_ticks(factors_df.index)

fig, axes = plt.subplots(
    len(N_REGIMES_GRID),
    1,
    figsize=(style.PAGE_WIDTH, 1.0 * len(N_REGIMES_GRID) + 1.0),
    sharex=True,
)
for ax, n in zip(axes, N_REGIMES_GRID):
    draw_swimlanes(ax, gmm_grid[n].labels, n, lane_cmap)
    ax.set_yticks([])
    ax.set_ylabel(f"K = {n}", rotation=0, ha="right", va="center")

axes[-1].set_xticks(ticks)
axes[-1].set_xticklabels(tick_labels)
# 显示文字：年份
axes[-1].set_xlabel("Year")
# 显示文字：增加簇数使时间线上的状态切换更频繁，划分并未更清晰
# 显示文字：每幅子图对应一个已拟合的模型，每个月都在其所属簇对应的行上着色
style.add_message_title(
    axes[0],
    "Adding clusters makes the timeline switch more often, not cleaner",
    subtitle="One panel per fitted model; a month is shaded in the row of the cluster it was assigned",
)
# 显示文字：五幅子图上下排列，每幅对应一个簇数。双簇子图中，一行在大部分时间都有颜色，另一行只在零散的短时段着色。越往下，色块越细碎。簇数最大时，没有哪一行还有长段连续的色块。
style.show_with_alt(
    fig,
    "Five stacked panels, one per cluster count. The two-cluster panel shows one row "
    "occupied most of the time and the other taking short scattered stretches. Each panel "
    "below it is more finely speckled than the one above, with no row holding a long "
    "uninterrupted stretch by the largest count.",
)

# %% [markdown]
# 随着簇数增加，没有一个条带呈现出更稳定的状态。新增的簇没有单独划出先前模型合并在一起的某个历史时期，而是从整个世纪的各处选取月份，因此越往下的子图，色块越细碎。混合模型没有时间概念，也不倾向于给相邻月份分配相同的标签，因此没有任何机制能让增加簇数带来更长的连续时段。正因如此，讨论市场状态持续时间的那一节在结尾提到了隐马尔可夫模型，它恰好提供了这里缺少的机制。

# %% [markdown]
# <a id="the-two-cluster-model-risk-on-and-risk-off"></a>
#
# ## 双簇模型：风险偏好与风险规避
#
# 混合模型返回的是簇编号，没有为簇命名。编号本身没有含义，换一个随机种子，两个簇的编号就可能对调。要描述这两个簇，需要借助模型之外的信息来辨认它们。自然的选择是能反映市场整体表现的序列：分别考察各簇中持有股票指数的平均收益率。市场通常把由此区分出的两种环境称为**风险偏好**和**风险规避**，分别指投资者增加和减少风险资产敞口的时期。
#
# 与拟合模型一样，这种命名方式用到了整个样本。它是对最终划分结果的描述，在 1929 年当时无法作为规则使用。

# %%
labels_2 = gmm_grid[N_REGIMES_SELECTED].labels
equity_returns = factors_df[EQUITY_COLUMN]

mean_equity_by_cluster = equity_returns.groupby(labels_2).mean()
risk_on_cluster = int(mean_equity_by_cluster.idxmax())
risk_off_cluster = int(mean_equity_by_cluster.idxmin())

regime_name = pd.Series(
    np.where(labels_2 == risk_on_cluster, "Risk-on", "Risk-off"),
    index=factors_df.index,
    name="regime",
)

# %% [markdown]
# <a id="the-timeline-against-dated-events"></a>
#
# ### 对照历史事件解读时间线
#
# 上图沿用前面的泳道图，只展示双簇模型，并标出了七个历史事件及其发生时间。下图将股票指数收益逐月复利累积，以对数刻度绘制，并按每个月所属的市场状态着色。使用对数刻度，才能直观比较 1930 年代和 2010 年代：相等的纵向距离代表相同的百分比变动，因此无论发生在这个世纪的哪个时点，相同百分比的跌幅在纵轴上占据的距离都一样。

# %%
HISTORICAL_EVENTS = {
    1929: ("Great Crash", "top"),
    1937: ("Recession", "bottom"),
    1973: ("Oil crisis", "top"),
    1987: ("Black Monday", "bottom"),
    2000: ("Dot-com peak", "top"),
    2008: ("Global financial crisis", "bottom"),
    2020: ("COVID-19", "top"),
}


# %%
def mark_events(ax: Axes, years: list[int]) -> None:
    # 中文说明
    # 在每个已知日期的事件发生年份的首月画一条竖线，并标注事件名称。
    """Draw a rule and a label at the first month of each dated episode."""
    for event_year, (event_label, side) in HISTORICAL_EVENTS.items():
        position = next((j for j, year in enumerate(years) if year == event_year), None)
        if position is None:
            continue
        ax.axvline(x=position, color=COLORS["neutral"], alpha=0.6, linewidth=1.0)
        ax.annotate(
            event_label,
            xy=(position, 1.7 if side == "top" else -0.7),
            ha="center",
            va="bottom" if side == "top" else "top",
            fontsize=7,
            color=COLORS["neutral"],
        )


# %%
def plot_by_regime(ax: Axes, values: np.ndarray, in_risk_on: np.ndarray) -> None:
    # 中文说明
    # 绘制一条折线，每段线的颜色取决于其终点所在的月份。
    #
    # 从 t-1 月到 t 月的线段表示 t 月产生的变动，因此按 t 月的市场状态着色。如果改用掩码为每种市场状态单独画一条线，所有跨越状态切换点的线段都会丢失，只持续一个月的状态时段甚至完全画不出来，而这里大部分时段都只持续一个月。
    """Draw one line whose every segment takes the colour of the month it ends in.

    The segment from month t-1 to month t is the move month t produced, so month t's regime
    is the one that colours it. Masking each regime into its own line instead would drop
    every segment that spans a transition, and would draw nothing at all for a one-month
    episode, which is most of them here.
    """
    y = np.asarray(values, dtype=float)
    points = np.column_stack([np.arange(len(y)), y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    drawable = np.isfinite(segments[:, :, 1]).all(axis=1)
    colours = np.where(in_risk_on[1:], COLORS["recede"], COLORS["blue"])
    ax.add_collection(LineCollection(segments[drawable], colors=colours[drawable], linewidths=1.2))
    finite = y[np.isfinite(y)]
    ax.set_xlim(0, len(y) - 1)
    ax.set_ylim(finite.min() * 0.9, finite.max() * 1.1)


# %%
fig, (ax_band, ax_equity) = plt.subplots(
    2, 1, figsize=style.FIGSIZE["dual_v"], height_ratios=[1, 2], sharex=True
)

rows = np.where(labels_2 == risk_on_cluster, 1, 0)
draw_swimlanes(ax_band, rows, 2, lane_cmap)
ax_band.set_yticks([0, 1])
ax_band.set_yticklabels(["Risk-off", "Risk-on"])
ax_band.set_ylim(-0.5, 1.5)
mark_events(ax_band, factors_df.index.year.tolist())

cumulative = (1 + equity_returns).cumprod()
in_risk_on = labels_2 == risk_on_cluster
plot_by_regime(ax_equity, cumulative.to_numpy(), in_risk_on)
ax_equity.set_yscale("log")
# 显示文字：投入 1 单位资金后的净值（对数刻度）
ax_equity.set_ylabel("Growth of 1 unit invested (log scale)")
# 显示文字：年份
ax_equity.set_xlabel("Year")
ax_equity.set_xticks(ticks)
ax_equity.set_xticklabels(tick_labels)
ax_equity.grid(True, alpha=0.3)

# 显示文字：风险规避月份以短时段形式出现，并未连成长熊市
# 显示文字：上图：模型分配的市场状态。下图：股票指数累计收益，按市场状态着色
style.add_message_title(
    ax_band,
    "Risk-off months come in short bursts, not in long bear markets",
    subtitle="Upper: assigned regime. Lower: cumulative equity index return, coloured by regime",
)
# 显示文字：上方是两行市场状态条带，下方是以对数刻度绘制、整体上升的累计收益曲线。风险规避行中的色块分散在整个世纪，形成许多短时段，并未集中成少数几个长时段。下方曲线在相应时段以深色绘制。
style.show_with_alt(
    fig,
    "A two-row regime band above a rising cumulative return curve on a log scale. The "
    "risk-off row is occupied in many short bursts spread across the whole century rather "
    "than in a few long blocks, and the curve is drawn dark through those same stretches.",
)

# %% [markdown]
# <a id="volatility-inside-each-regime"></a>
#
# ## 各市场状态下的波动率
#
# 只有当市场状态标签对应风险经理会据以采取行动的情况时，这个标签才值得保留。首先要检验的是，两种环境下市场的波动幅度是否不同。下图对每个月计算过去十二个月窗口内股票指数收益率的标准差，乘以十二的平方根进行年化，再按模型分配给该月的市场状态着色。虚线表示这一滚动波动率序列在各市场状态下的均值。

# %%
rolling_vol = equity_returns.rolling(ROLLING_VOL_MONTHS).std() * np.sqrt(MONTHS_PER_YEAR)

rolling_vol_by_regime = (
    rolling_vol.groupby(regime_name)
    .agg(["mean", "median", "max"])
    .rename(columns={"mean": "Mean (%)", "median": "Median (%)", "max": "Max (%)"})
    .mul(100)
    .loc[["Risk-on", "Risk-off"]]
)
rolling_vol_by_regime.index.name = "Regime"
rolling_vol_by_regime.style.format("{:.1f}")

# %%
fig, (ax_band, ax_vol) = plt.subplots(
    2, 1, figsize=style.FIGSIZE["dual_v"], height_ratios=[1, 3], sharex=True
)

draw_swimlanes(ax_band, rows, 2, lane_cmap)
ax_band.set_yticks([0, 1])
ax_band.set_yticklabels(["Risk-off", "Risk-on"])
ax_band.set_ylim(-0.5, 1.5)

plot_by_regime(ax_vol, rolling_vol.to_numpy() * 100, in_risk_on)
for regime, colour in (("Risk-on", COLORS["copper"]), ("Risk-off", COLORS["amber"])):
    ax_vol.axhline(
        rolling_vol_by_regime.loc[regime, "Mean (%)"],
        color=colour,
        linestyle="--",
        linewidth=1.2,
        label=f"{regime} average",
    )
# 显示文字：过去 `{ROLLING_VOL_MONTHS}` 个月的年化波动率 (%)
ax_vol.set_ylabel(f"Trailing {ROLLING_VOL_MONTHS}-month volatility, annualized (%)")
# 显示文字：年份
ax_vol.set_xlabel("Year")
ax_vol.set_xticks(ticks)
ax_vol.set_xticklabels(tick_labels)
ax_vol.legend(loc="upper right")
ax_vol.grid(True, alpha=0.3)

# 显示文字：风险规避簇中的月份集中在这个世纪波动率较高的时段
# 显示文字：股票指数收益率在过去 `{ROLLING_VOL_MONTHS}` 个月的标准差，乘以 `{MONTHS_PER_YEAR}` 的平方根进行年化
style.add_message_title(
    ax_band,
    "The risk-off cluster sits on the higher-volatility stretches of the century",
    subtitle=f"Trailing {ROLLING_VOL_MONTHS}-month standard deviation of the equity index, "
    f"annualized by the square root of {MONTHS_PER_YEAR}",
)
# 显示文字：上方是两行市场状态条带，下方是以百分比表示的滚动波动率序列。代表风险规避状态的深色线段集中在波动率序列的峰值附近，风险规避状态的平均波动率水平线高于风险偏好状态的水平线。
style.show_with_alt(
    fig,
    "A two-row regime band above a rolling volatility series in percent. The dark risk-off "
    "segments concentrate on the peaks of the volatility series, and the risk-off average "
    "rule sits above the risk-on one.",
)

# %% [markdown]
# <a id="figure-15-inputs"></a>
#
# ### 图 1.5 的输入数据
#
# 印刷版图 1.5 由本书仓库中的脚本
# `book/01_process_is_edge/figures/scripts/generate_figure_1_5_factor_regimes_volatility.py`
# 绘制。该脚本读取下方写出的数组，因此在构建本书时，绘图直接使用本笔记本的拟合结果，无需重新估计混合模型。

# %%
ARTIFACT_DIR = OUTPUT_DIR / "figure_1_5"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    ARTIFACT_DIR / "inputs.npz",
    dates=factors_df.index.astype("datetime64[ns]").astype("int64"),
    labels_2=np.asarray(labels_2, dtype=np.int64),
    good_regime=np.int64(risk_on_cluster),
    rolling_vol=rolling_vol.to_numpy(dtype=float),
    risk_on_mean_vol=float(rolling_vol_by_regime.loc["Risk-on", "Mean (%)"]) / 100,
    risk_off_mean_vol=float(rolling_vol_by_regime.loc["Risk-off", "Mean (%)"]) / 100,
    start_year=np.int64(start_year),
    end_year=np.int64(end_year),
)

# %% [markdown]
# <a id="what-each-factor-earned-in-each-regime"></a>
#
# ## 各因子在不同市场状态下的收益
#
# 波动率检验表明，两种市场环境下的波动幅度不同。对投资组合构建而言，更有用的问题是策略在两种环境下的表现是否不同。在两种环境中都能赚取溢价的策略可以分散风险，而只在平静环境中赚取溢价的策略实际上只是变相放大了市场敞口。
#
# 下图中，每根柱子都代表一个序列在归入某种市场状态的所有月份里的平均月收益率乘以十二。这是一组月份的平均表现，并不代表在不同状态间切换的策略所获得的收益，因为当时没有任何可实时应用的规则能够得出这样的划分。

# %%
annualized_by_regime = (
    factors_df.groupby(regime_name).mean().mul(MONTHS_PER_YEAR * 100).rename(columns=SHORT_NAMES)
).loc[["Risk-on", "Risk-off"]]

# %%
fig, ax = plt.subplots(figsize=style.FIGSIZE["single_tall"])

x = np.arange(annualized_by_regime.shape[1])
width = 0.38
ax.bar(
    x - width / 2,
    annualized_by_regime.loc["Risk-on"],
    width,
    label="Risk-on",
    color=COLORS["recede"],
)
ax.bar(
    x + width / 2,
    annualized_by_regime.loc["Risk-off"],
    width,
    label="Risk-off",
    color=COLORS["blue"],
)
ax.set_xticks(x)
ax.set_xticklabels(annualized_by_regime.columns, rotation=30, ha="right")
# 显示文字：该市场状态下的年化平均收益率 (%)
ax.set_ylabel("Mean return within the regime, annualized (%)")
style.zero_line(ax)
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.3)

# 显示文字：风险规避月份里，价值策略和债券表现稳健，套利收益策略和防御策略则未能保持收益
# 显示文字：各序列在每种市场状态下的平均月收益率乘以十二
style.add_message_title(
    ax,
    "Value and bonds hold up in the risk-off months; carry and defensive do not",
    subtitle="Mean monthly return within each regime times twelve, by series",
)
# 显示文字：每个因子用一对柱表示。价值策略和债券的风险规避柱高于风险偏好柱。动量策略、股票、套利收益策略和防御策略的风险偏好柱更高，其中套利收益策略和防御策略在风险规避月份的收益率低于零。
style.show_with_alt(
    fig,
    "Paired bars per factor. Value and bonds have taller risk-off bars than risk-on bars; "
    "momentum, equity, carry and defensive have taller risk-on bars, with carry and "
    "defensive falling below zero in the risk-off months.",
)

# %%
annualized_by_regime.T.style.format("{:+.1f}")

# %% [markdown]
# 在平静的市场中，有两种策略看似能提供安全的收益：赚取收益率之差的套利收益策略，以及持有低风险资产多头头寸的防御策略。可一旦市场状况恶化，恰恰是这两种策略不再带来正收益。价值策略和债券的表现则相反，收益反而更高。
#
# 因此，仅凭策略的全样本平均收益率，无法判断它在投资组合需要它发挥作用的市场环境中能否带来收益。要弄清这一点，就得按市场环境分别考察策略的表现。正因如此，即使无法据市场状态标签采取行动，估计这样的标签仍有价值。

# %% [markdown]
# <a id="regime-statistics"></a>
#
# ## 各市场状态的统计量
#
# 下表仅用股票指数来描述每种市场状态。每种状态的所有统计量都由同一个收益率序列计算：取出模型划入该状态的各个月份的月收益率，剔除另一状态的月份，再按日期顺序拼接起来。
#
# 对于均值、标准差和夏普比率，这样算出的都是普通的条件统计量：一组月份的平均收益率不取决于月份的排列顺序。**最大回撤**则不同，因为它是路径统计量：先将收益率逐期复利累积，跟踪截至每个时点的净值高点，再找出从高点到之后某个时点的最大百分比跌幅。把中间的空档删去后再计算复利，得到的并不是指数本身的复利路径。因此，下方数值描述的是投资者只在一种市场状态下持有股票、在另一种状态下空仓的情形。表格后的一节将展示这两种口径得出的回撤相差多大。


# %%
def drawdown_path(returns: pd.Series) -> pd.Series:
    # 中文说明
    # 复利净值相对截至当期的历史高点的跌幅，以小数表示。
    """Fractional decline from the running high-water mark of the compounded stream."""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


# %%
regime_statistics = pd.DataFrame(
    [
        {
            "Regime": regime,
            "Months": int(len(returns)),
            "Share of sample": len(returns) / len(equity_returns),
            "Return, annualized": returns.mean() * MONTHS_PER_YEAR,
            "Volatility, annualized": returns.std() * np.sqrt(MONTHS_PER_YEAR),
            "Sharpe ratio": sharpe_ratio(returns, periods_per_year=MONTHS_PER_YEAR),
            "Max drawdown": float(drawdown_path(returns).min()),
        }
        for regime, returns in (
            (name, equity_returns[regime_name == name]) for name in ("Risk-on", "Risk-off")
        )
    ]
).set_index("Regime")
regime_statistics.style.format(
    {
        "Share of sample": "{:.1%}",
        "Return, annualized": "{:+.1%}",
        "Volatility, annualized": "{:.1%}",
        "Sharpe ratio": "{:.2f}",
        "Max drawdown": "{:.1%}",
    }
)

# %%
pooled_vol_ratio = (
    regime_statistics.loc["Risk-off", "Volatility, annualized"]
    / regime_statistics.loc["Risk-on", "Volatility, annualized"]
)
rolling_vol_ratio = (
    rolling_vol_by_regime.loc["Risk-off", "Mean (%)"]
    / rolling_vol_by_regime.loc["Risk-on", "Mean (%)"]
)
# 显示文字：将各状态内的月收益率分别汇总计算，风险规避状态的波动率是风险偏好状态的 **`{pooled_vol_ratio:.2f}`x**；若取过去十二个月滚动波动率在各状态下的均值，该比值为 **`{rolling_vol_ratio:.2f}`x**。
display(
    Markdown(
        f"Risk-off volatility is **{pooled_vol_ratio:.2f}x** risk-on volatility measured on "
        f"the pooled monthly returns, against **{rolling_vol_ratio:.2f}x** measured as the "
        "average of the trailing twelve-month series."
    )
)

# %% [markdown]
# 这两个比值回答的是不同问题，得出不同结果很正常。滚动序列把每个月与同一窗口内的另外十一个月一起计算，起到了平滑作用，因此一个极端月份会让十二个窗口的波动率各升高一点。汇总月收益率计算标准差时，这个极端值只计入一次，但其全部幅度都会体现出来。汇总口径描述投资组合在该市场状态下持续持仓所经历的波动，滚动口径则是监控面板上会显示的数值。单独报告其中任何一个都有道理，但不能只报告其中一个，就把它称为唯一的“波动率之比”。

# %% [markdown]
# <a id="what-the-restricted-drawdown-actually-measures"></a>
#
# ### 仅用特定状态的月份计算的回撤究竟衡量什么
#
# 风险规避状态下算出的回撤很大，引用这个数值之前，值得先弄清它的来源。下面的单元格找出仅保留风险规避月份后的净值高点，以及净值相对该高点跌幅最大的月份，再将算出的回撤与股票指数本身在同一期间的回撤并列比较。

# %%
risk_off_returns = equity_returns[regime_name == "Risk-off"]
risk_off_drawdown = drawdown_path(risk_off_returns)
trough_month = risk_off_drawdown.idxmin()
peak_month = (1 + risk_off_returns).cumprod().loc[:trough_month].idxmax()

restricted_drawdown = float(risk_off_drawdown.min())
index_over_span = equity_returns.loc[peak_month:trough_month]
index_drawdown = float(drawdown_path(index_over_span).min())
# 显示文字：这条只保留特定月份的收益序列在 **`{peak_month:%B %Y}`** 达到峰值，在 **`{trough_month:%B %Y}`** 降至谷底，跨越 **`{trough_month.year - peak_month.year}` 年**，累计下跌 **`{abs(restricted_drawdown):.1%}`**。同一期间，股票指数自身从前期高点算起的最大跌幅为 **`{abs(index_drawdown):.1%}`**。
display(
    Markdown(
        f"The restricted stream peaks in **{peak_month:%B %Y}** and reaches its low in "
        f"**{trough_month:%B %Y}**, a fall of "
        f"**{abs(restricted_drawdown):.1%}** spread over "
        f"**{trough_month.year - peak_month.year} years**. Over the same span the equity "
        f"index itself fell at most **{abs(index_drawdown):.1%}** from its own high-water "
        "mark."
    )
)

# %% [markdown]
# 现实中没有人亲历过前面两个数字中的第一个。哪些月份被列为风险规避状态，取决于混合模型给出的归类，与当月股票收益率的正负无关。因此，选出的序列既有盈利也有亏损，月均收益率甚至为正。被剔除的是这些月份之间的那些月份。把空档合上，上一个十年的一次亏损就可能紧挨着下一个十年的一次亏损，而原本发生在两者之间的反弹却全部消失了。再按复利计算，几十年里多次彼此分开的市场事件，看上去就成了一场从未中断的下跌。
#
# 统计量并没有算错。对于拿来计算的那条序列，这个回撤是正确的。问题在于，这条序列是本笔记本构造出来的。如果读者把它看作某次真实的市场崩盘，误导就来自那张没有交代统计对象的表。
#
# 更一般地说，条件统计量会继承筛选条件所隐含的假设。求平均数时，观测值以什么顺序出现并不重要；只要统计量依赖路径，情况就不同了。一旦把路径切开再拼接，回撤、连续持续期、恢复到前高所需的时间以及止损结果，衡量的都已是另一件事。如果报告数字时略去这一点，读者就会把一种含义读成另一种。

# %% [markdown]
# <a id="how-long-the-regimes-last"></a>
#
# ## 各种市场状态能持续多久
#
# 一个状态标签只有持续到足以让策略据此采取行动，才对策略有用。下文把连续带有同一标签、向两端都无法再延长的一段月份称为一个**状态区段**。表中给出每种状态出现了多少个区段，以及这些区段各持续多久。

# %%
episode_id = (labels_2 != np.roll(labels_2, 1)).cumsum()
episode_lengths = (
    pd.DataFrame({"regime": regime_name.to_numpy(), "episode": episode_id})
    .groupby(["regime", "episode"])
    .size()
    .rename("months")
    .reset_index()
)

duration = (
    episode_lengths.groupby("regime")["months"]
    .agg(["mean", "max", "count"])
    .rename(
        columns={"mean": "Mean length (months)", "max": "Longest (months)", "count": "Episodes"}
    )
    .loc[["Risk-on", "Risk-off"]]
)
duration.index.name = "Regime"
duration.style.format({"Mean length (months)": "{:.1f}"})

# %%
switches = int(np.sum(np.diff(labels_2) != 0))
months_between_switches = len(labels_2) / switches
# 显示文字：在 `{end_year - start_year}` 年间，两簇模型共切换了 **`{switches}`** 次状态，平均约每 **`{months_between_switches:.1f}` 个月**切换一次。
display(
    Markdown(
        f"The two-cluster model changes regime **{switches}** times over "
        f"{end_year - start_year} years, about once every "
        f"**{months_between_switches:.1f} months**."
    )
)

# %% [markdown]
# 这项结果决定了模型适合怎样使用。一年内反复改变数次的标签难以用来指导资产再配置。每次切换都要付出换手成本，包括模型在一个月后又撤回的切换；无论对市场状态的判断是否正确，交易成本都会发生。同一个标签却可以帮助我们解读历史，也可以作为风险报告的一项输入，这就是第 1.4 节所主张的用法。
#
# 如果要建立能够指导交易行动的模型，设计也应随之改变。要引入状态转移结构，让状态延续的概率高于离开当前状态的概率，隐马尔可夫模型是常见的选择。拟合还需要按时间向前推进，确保每个月的标签只使用这个月之前的信息。`09_model_based_features/11_hmm_regimes` 演示怎样构建前一种模型，`09_model_based_features/13_regime_as_feature` 则把所得结果转化为下游模型能够读取的特征。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **保留几个簇是研究决策。** BIC、AIC 和轮廓系数奖励的是不同性质，给出的答案自然可能不同。先确定标签要用来做什么，再选择目标与用途相符的准则，并说明选了哪一个、为什么这样选。
# - **簇编号本身没有经济含义，只有引入模型之外的信息才能命名。** 此处以各簇内的平均股票收益率命名。换一个随机种子，簇的编号就可能改变，分组本身却完全相同。
# - **先看市场环境，再判断因子的平均收益。** 某个策略在全样本的溢价可能全是在一种环境中赚来的。把所有月份混在一起计算时看不出这一点，但它直接决定该策略能否为其他投资分散风险。
# - **说明条件统计量是怎样构造的。** 仅保留某种状态的月份，再把这些月份的收益拼接起来，得到的是投资者通常没有经历过的回撤，除非这名投资者本来就只在那些月份持仓。同一个数字能帮助读者还是会误导读者，取决于是否交代了构造方法。
# - **全样本拟合能描述历史，不能据此预测。** 这里每个标签都利用了该月之后的信息，不能直接用作预测特征。要让标签可用于策略，需要向前滚动拟合。第 6 章起将介绍这一方法。
#
# **已知局限。** 这个混合模型没有时间概念。它可以把 1932 年 1 月和 2019 年 1 月分入同一簇，也没有任何机制鼓励本月沿用上个月的标签，因此连续区段很短。AQR 数据的频率是月度，本例无法分辨短于一个月的变化。面板还横跨约一个世纪，其间资产类别的构成和市场微观结构已发生显著变化。模型却把 1927 年和 2024 年的观测都视为从同一组分布中抽出的样本。
#
# **下一步**：`macro_regimes` 用宏观经济指标代替因子收益，继续研究同一个问题，并用股票的已实现波动率检验所得分组。
