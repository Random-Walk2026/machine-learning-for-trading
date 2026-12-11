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
# <a id="wasserstein-regime-clustering"></a>
#
# # 用 Wasserstein 距离聚类市场状态
#
# **第 9 章 | 第 9.5 节**
#
# **Docker 镜像**：`ml4t`
#
# 上一本笔记本拟合了一个模型，判断每次收益由两个状态中的哪一个产生。本篇仍用同一份数据，却换一个问题。把收益序列切成窗口，视每个窗口为一个独立的分布，再把形态相近的窗口归为一类。我们不预设状态遵循何种规律或如何切换，只需规定怎样度量两个分布之间的距离。
#
# 这项度量称为 **Wasserstein 距离**。在一维情形下，它是分位数函数之间的距离。引入这套方法，是因为它能比较整个分布形态：两个窗口的均值、方差可能完全相同，亏损集中在分布的什么位置却可能截然不同。
#
# **学习目标**
#
# - 将收益序列切分为窗口，把每个窗口视为一个经验分布。
# - 计算一维 Wasserstein 距离及相应的重心，理解为什么两者都可以通过对排好序的收益进行运算来求得。
# - 用该距离对窗口聚类，再与已知的真实状态对照，衡量用两个矩概括同一批窗口会遗漏什么。
# - 将结果转换为各交易日仅根据当时已有历史就能得到的特征列。做法是只在最初的时间段拟合聚类中心，再沿时间顺序给后续窗口分配类别。
#
# **书中对应内容**
#
# 第 9 章第 9.5 节（市场状态特征）。
#
# **预备知识**
#
# 参见 `11_hmm_regimes` 对滤波与平滑的区分。下文构造特征的整个过程都取决于这一区分。另需了解分位数和 k-means。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# Wasserstein 状态聚类：把收益窗口视为分布并进行聚类。
"""Wasserstein regime clustering - clustering return windows as distributions."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from matplotlib.patches import Patch
from ml4t.diagnostic.evaluation.drift import compute_psi, compute_wasserstein_distance
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from data import load_sp500_index
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "1980-01-01"
END_DATE = "2024-12-31"
WINDOW_LEN = 21
OVERLAP = 5
N_CLUSTERS = 2
WASSERSTEIN_P = 1.0
N_MOMENTS = 4
N_INIT = 10
MAX_ITER = 100
TRAIN_FRACTION = 0.6
N_STEPS = 2000
N_SWITCHES = 6
MMD_BOOTSTRAPS = 200
MMD_SAMPLE_SIZE = 200
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="cutting-the-series-into-distributions"></a>
#
# ## 把时间序列切分成多个分布
#
# **序列提升（stream lift）**是将一条序列变成多个分布的步骤。让一个覆盖 `WINDOW_LEN` 个交易日的窗口沿收益序列每次滑动 `WINDOW_LEN - OVERLAP` 个交易日。窗口每停在一个位置，就得到包含相应数量收益观测的样本。将窗口内的收益排序会丢失它们原来的先后次序，这正合本例的用意：我们关心的是窗口中收益的分布。同一批收益即使出现顺序不同，也应被视为相同。
#
# 窗口长度和步长都有取舍。长窗口能更准确地估计分布，对状态变化的反应也更慢。重叠使同样多的数据可以产生更多窗口，却不会凭空增加信息，因为相邻窗口共享 `OVERLAP` 个交易日。

# %%
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class LiftedStream:
    # 中文说明
    # 保存各窗口内原始和排序后的收益，以及每个窗口的起始索引。
    """Windows of a return series, raw and sorted, with the index each one starts at."""

    segments: FloatArray
    sorted_segments: FloatArray
    starts: IntArray
    window_len: int
    step: int


def lift_stream(returns: FloatArray, window_len: int, overlap: int) -> LiftedStream:
    # 中文说明
    # 将收益序列切分为长度为 `window_len` 的重叠窗口。
    """Cut a return series into overlapping windows of length `window_len`."""
    if returns.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if window_len < 2:
        raise ValueError("window_len must be at least 2")
    if not 0 <= overlap < window_len:
        raise ValueError("overlap must be at least 0 and less than window_len")
    if returns.shape[0] < window_len:
        raise ValueError("returns must be at least window_len long")

    step = window_len - overlap
    windows = np.lib.stride_tricks.sliding_window_view(returns, window_shape=window_len)[::step]
    segments = np.ascontiguousarray(windows, dtype=np.float64)

    return LiftedStream(
        segments=segments,
        sorted_segments=np.sort(segments, axis=1),
        starts=np.arange(0, segments.shape[0] * step, step, dtype=np.int64),
        window_len=window_len,
        step=step,
    )


# %% [markdown]
# <a id="the-distance-and-the-average-it-implies"></a>
#
# ## 距离及其对应的平均方式
#
# 对两个等大的样本，$p$-Wasserstein 距离可以通过对一一匹配的分位数取平均来计算：
#
# $$W_p(a, b) = \left(\frac{1}{n}\sum_{i=1}^{n} |a_{(i)} - b_{(i)}|^p\right)^{1/p}$$
#
# 其中，$a_{(i)}$ 表示从小到大排列后的第 $i$ 个值。实数轴上两个等大样本的最优传输方案就是按顺序配对，因此计算的关键只有排序。每个分位数都会参与计算，即使差别仅限于最差的少数收益，这项度量也能反映方差未能显示的差别。
#
# 聚类除了距离，还需要定义平均。与这一距离相配的平均称为**重心（barycenter）**，即令其与组内各成员的 $W_p^p$ 之和最小的样本。距离可以按配对的分位数分解，最小化问题也一样，因此存在闭式解。对于 $p = 1$，重心是对各成员逐分位数取中位数；对于 $p = 2$，则逐分位数取均值。


# %%
def wasserstein_distance_1d(sorted_a: FloatArray, sorted_b: FloatArray, p: float) -> float:
    # 中文说明
    # 计算两个已经排序且大小相等的样本之间的 p-Wasserstein 距离。
    """The p-Wasserstein distance between two equal-sized samples, both already sorted."""
    if sorted_a.shape != sorted_b.shape:
        raise ValueError("both samples must have the same shape")
    return float((np.abs(sorted_a - sorted_b) ** p).mean() ** (1.0 / p))


def distances_to_centroid(
    sorted_segments: FloatArray, centroid: FloatArray, p: float
) -> FloatArray:
    # 中文说明
    # 计算每个窗口到同一个聚类中心的距离。
    """The distance from every window to one centroid."""
    return (np.abs(sorted_segments - centroid[None, :]) ** p).mean(axis=1) ** (1.0 / p)


def wasserstein_barycenter_1d(sorted_members: FloatArray, p: float) -> FloatArray:
    # 中文说明
    # 对成员逐分位数求中位数（p 等于一）或均值（p 等于二）。
    """The quantile-wise median (p equal to one) or mean (p equal to two) of the members."""
    if sorted_members.ndim != 2:
        raise ValueError("sorted_members must be two-dimensional")
    if sorted_members.shape[0] == 0:
        raise ValueError("a barycenter needs at least one member")
    if p == 1.0:
        return np.median(sorted_members, axis=0).astype(np.float64)
    if p == 2.0:
        return sorted_members.mean(axis=0).astype(np.float64)
    raise ValueError("p must be 1 or 2, the two exponents with a closed-form barycenter")


# %% [markdown]
# <a id="lloyds-algorithm-with-a-different-distance"></a>
#
# ## 给 Lloyd 算法换一种距离
#
# 有了距离和平均的定义，k-means 所需的工具就齐了。先把每个窗口分给离它最近的中心，再用该类成员的重心替换原中心，反复迭代直至中心不再移动。初始化沿用 k-means++ 规则，将其中的欧氏距离换为 Wasserstein 距离。整套拟合重复 `N_INIT` 次，因为 Lloyd 算法得到的是局部最优解，具体落在哪个解上取决于初始位置。


# %%
@dataclass(frozen=True)
class ClusteringResult:
    # 中文说明
    # 记录一次拟合得到的标签、中心，以及达到该结果的拟合细节。
    """Labels and centroids of one fit, with what the fit did to get there."""

    labels: IntArray
    centroids: FloatArray
    inertia: float
    n_iter: int
    converged: bool


class WassersteinKMeans1D:
    # 中文说明
    # 使用 p-Wasserstein 距离，对一维样本执行 k-means 聚类。
    """k-means over one-dimensional samples under the p-Wasserstein distance."""

    def __init__(
        self,
        n_clusters: int,
        p: float,
        n_init: int,
        max_iter: int,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.p = p
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, sorted_segments: FloatArray) -> ClusteringResult:
        # 中文说明
        # 运行 Lloyd 算法 `n_init` 次，保留类内离差（inertia）最小的拟合结果。
        """Run Lloyd's algorithm `n_init` times and keep the fit with the lowest inertia."""
        if sorted_segments.shape[0] < self.n_clusters:
            raise ValueError("there must be at least as many windows as clusters")

        rng = np.random.default_rng(self.random_state)
        best = min(
            (
                self._lloyd(sorted_segments, self._seed_centroids(sorted_segments, rng))
                for _ in range(self.n_init)
            ),
            key=lambda result: result.inertia,
        )
        return best

    def predict(self, sorted_segments: FloatArray, centroids: FloatArray) -> IntArray:
        # 中文说明
        # 将窗口分给最近的中心，所用中心已在其他数据上拟合。
        """Assign windows to the nearest of centroids fitted somewhere else."""
        return self._distance_matrix(sorted_segments, centroids).argmin(axis=1).astype(np.int64)

    def _distance_matrix(self, sorted_segments: FloatArray, centroids: FloatArray) -> FloatArray:
        return np.column_stack(
            [distances_to_centroid(sorted_segments, centroid, self.p) for centroid in centroids]
        )

    def _seed_centroids(self, sorted_segments: FloatArray, rng: np.random.Generator) -> FloatArray:
        n_samples = sorted_segments.shape[0]
        centroids = np.empty((self.n_clusters, sorted_segments.shape[1]), dtype=np.float64)
        centroids[0] = sorted_segments[int(rng.integers(0, n_samples))]

        closest = distances_to_centroid(sorted_segments, centroids[0], self.p) ** 2
        for index in range(1, self.n_clusters):
            centroids[index] = sorted_segments[
                int(rng.choice(n_samples, p=closest / closest.sum()))
            ]
            closest = np.minimum(
                closest, distances_to_centroid(sorted_segments, centroids[index], self.p) ** 2
            )
        return centroids

    def _lloyd(self, sorted_segments: FloatArray, centroids: FloatArray) -> ClusteringResult:
        centroids = centroids.copy()
        converged = False
        iteration = 0

        for iteration in range(1, self.max_iter + 1):
            distances = self._distance_matrix(sorted_segments, centroids)
            labels = distances.argmin(axis=1)
            previous = centroids.copy()

            for index in range(self.n_clusters):
                members = sorted_segments[labels == index]
                if members.shape[0] == 0:
                    centroids[index] = sorted_segments[int(distances.min(axis=1).argmax())]
                else:
                    centroids[index] = wasserstein_barycenter_1d(members, p=self.p)

            movement = sum(
                wasserstein_distance_1d(previous[index], centroids[index], p=self.p)
                for index in range(self.n_clusters)
            )
            if movement < self.tol:
                converged = True
                break

        distances = self._distance_matrix(sorted_segments, centroids)
        return ClusteringResult(
            labels=distances.argmin(axis=1).astype(np.int64),
            centroids=centroids,
            inertia=float(distances.min(axis=1).sum()),
            n_iter=iteration,
            converged=converged,
        )


# %% [markdown]
# <a id="what-a-two-moment-summary-of-the-same-windows-can-do"></a>
#
# ## 用两个矩概括同一批窗口能做到什么
#
# 本节的对照方法用少数几个矩概括分布，再对这些矩聚类。每个窗口用前 `n_moments` 个原点矩表示，各矩乘以对应阶乘的倒数，因此得到的是一组截断级数展开的系数，而非量级悬殊的一串数字。随后再将矩标准化，因为欧氏空间中的 k-means 会受尺度影响。
#
# 分布方法要超过的就是这一基准，而且这个对手并不弱。前两个矩包含了均值与方差的信息，而多数状态模型也靠它们区分状态；若使用 `N_MOMENTS` 个矩，还能捕捉偏度与峰度。
#
# 我们在同一组特征上拟合两种模型，以免把特征和算法的影响混在一起。在这个空间中，k-means 将窗口分给最近的中心，因而偏好等大、球形的簇；高斯混合模型则为每个成分拟合一个协方差矩阵，可以刻画拉长的簇。二者读取的特征一模一样，结果分歧便来自各自容许的几何形状。


# %%
def moment_features(segments: FloatArray, n_moments: int) -> FloatArray:
    # 中文说明
    # 计算各窗口的前 `n_moments` 个原点矩，分别乘以相应阶乘的倒数。
    """The first `n_moments` raw moments of each window, scaled by the reciprocal factorial."""
    return np.column_stack(
        [
            (segments**order).mean(axis=1) / math.factorial(order)
            for order in range(1, n_moments + 1)
        ]
    )


@dataclass(frozen=True)
class MomentClustering:
    # 中文说明
    # 保存对矩特征的拟合结果，以及给新窗口分配类别所需的信息。
    """A fit on moment features, kept together with what it needs to assign more windows."""

    labels: IntArray
    scaler: StandardScaler
    model: KMeans | GaussianMixture

    def predict(self, segments: FloatArray, n_moments: int) -> IntArray:
        # 中文说明
        # 为拟合时未见过的窗口分配类别，标准化方式与拟合时一致。
        """Assign windows the fit never saw, standardizing them the way the fit was."""
        features = self.scaler.transform(moment_features(segments, n_moments))
        return self.model.predict(features).astype(np.int64)


def fit_moment_kmeans(
    segments: FloatArray, n_clusters: int, n_moments: int, random_state: int | None
) -> MomentClustering:
    # 中文说明
    # 对标准化后的矩特征运行 k-means。
    """k-means on standardized moment features."""
    scaler = StandardScaler()
    features = scaler.fit_transform(moment_features(segments, n_moments))
    model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    return MomentClustering(
        labels=model.fit_predict(features).astype(np.int64), scaler=scaler, model=model
    )


def fit_moment_mixture(
    segments: FloatArray, n_components: int, n_moments: int, random_state: int | None
) -> MomentClustering:
    # 中文说明
    # 对同一组标准化的矩特征拟合高斯混合模型。
    """A Gaussian mixture on the same standardized moment features."""
    scaler = StandardScaler()
    features = scaler.fit_transform(moment_features(segments, n_moments))
    model = GaussianMixture(n_components=n_components, random_state=random_state, reg_covar=1e-6)
    model.fit(features)
    return MomentClustering(
        labels=model.predict(features).astype(np.int64), scaler=scaler, model=model
    )


# %% [markdown]
# <a id="reordering-the-clusters-so-the-labels-mean-something"></a>
#
# ## 重新排列类别，让编号具有可比的含义
#
# k-means 的类别编号由初始化时的顺序决定，一次拟合的第零类与另一次拟合的第零类未必相同。下文要比较两次拟合，并将标签用作特征，所以两者都需要一条依据数据固定编号的规则。这里与 `11_hmm_regimes` 一致：按分到各类的窗口的离散程度排序，编号越高的类总是波动越大。


# %%
def order_by_dispersion(segments: FloatArray, labels: IntArray, n_clusters: int) -> IntArray:
    # 中文说明
    # 根据各簇成员的离散程度从低到高重新编号。
    """A relabelling that puts the clusters in increasing order of their members' spread."""
    spreads = [
        segments[labels == index].std() if np.any(labels == index) else np.inf
        for index in range(n_clusters)
    ]
    order = np.argsort(spreads)
    mapping = np.empty(n_clusters, dtype=np.int64)
    mapping[order] = np.arange(n_clusters, dtype=np.int64)
    return mapping


# %% [markdown]
# <a id="a-second-opinion-that-does-not-depend-on-the-distance-used-to-cluster"></a>
#
# ## 用独立于聚类距离的指标再作检验
#
# 两种方法各自在自己的几何空间中报告类内离差，因此不能直接比较这个量。**最大均值差异（MMD）**是两种方法都没有直接优化的指标：用核函数将两个样本映射到特征空间，再计算它们的均值嵌入之间的距离。数值小意味着两个样本看起来像来自同一分布。
#
# 对每种方法计算三组差异：两个簇各自内部的成员之间，以及两个簇之间。这里采用自助重抽样，因为估计量在小样本下有向上偏差，取多次重抽样结果的中位数要比单次取值稳定。
#
# 核函数需要指定带宽，合适的值没有统一常数。若带宽与数据尺度相差太远，各核函数值就会全部趋近一或零，使差异消失。中位数启发式方法根据窗口两两距离的中位数选取带宽。代码打印选定值，让这一选择清晰可见。


# %%
def gaussian_kernel(x: FloatArray, y: FloatArray, sigma: float) -> FloatArray:
    # 中文说明
    # 计算两组向量之间的高斯核矩阵。
    """The Gaussian kernel matrix between two sets of vectors."""
    squared = np.sum(x * x, axis=1, keepdims=True) + np.sum(y * y, axis=1) - 2.0 * (x @ y.T)
    return np.exp(-np.maximum(squared, 0.0) / (2.0 * sigma * sigma))


def median_kernel_width(sample: FloatArray, rng: np.random.Generator, n_pairs: int = 2000) -> float:
    # 中文说明
    # 用中位数启发式确定带宽：对随机配对的距离平方取中位数，除以二，再取平方根。
    """The median heuristic: half the median squared distance between random pairs, rooted."""
    left = rng.integers(0, sample.shape[0], size=n_pairs)
    right = rng.integers(0, sample.shape[0], size=n_pairs)
    squared = np.sum((sample[left] - sample[right]) ** 2, axis=1)
    return float(np.sqrt(np.median(squared[squared > 0.0]) / 2.0))


def maximum_mean_discrepancy(x: FloatArray, y: FloatArray, sigma: float) -> float:
    # 中文说明
    # 计算高斯核下最大均值差异的有偏估计量。
    """The biased estimator of the maximum mean discrepancy under a Gaussian kernel."""
    squared = (
        gaussian_kernel(x, x, sigma).mean()
        - 2.0 * gaussian_kernel(x, y, sigma).mean()
        + gaussian_kernel(y, y, sigma).mean()
    )
    return math.sqrt(max(float(squared), 0.0))


def bootstrap_discrepancy(
    first: FloatArray,
    second: FloatArray | None,
    sigma: float,
    n_bootstrap: int,
    sample_size: int,
    random_state: int | None,
) -> float:
    # 中文说明
    # 取多次重抽样差异的中位数；未指定 `second` 时，两组都从 `first` 抽取。
    """The median discrepancy over resamples; with `second` unset, both draws come from `first`."""
    rng = np.random.default_rng(random_state)
    other = first if second is None else second
    values = [
        maximum_mean_discrepancy(
            first[rng.choice(first.shape[0], size=sample_size, replace=True)],
            other[rng.choice(other.shape[0], size=sample_size, replace=True)],
            sigma,
        )
        for _ in range(n_bootstrap)
    ]
    return float(np.median(values))


# %% [markdown]
# <a id="a-series-whose-regimes-are-known"></a>
#
# ## 一条已知真实状态的序列
#
# 基准比较需要知道真实状态，因此先使用模拟数据。两组参数在固定位置交替使用：一组为微小正漂移、低波动；另一组为微小负漂移，波动率超过前一组的两倍。每一段价格均服从几何布朗运动，因此段内收益相互独立，来自同一个正态分布；状态切换时，改变的只是抽样所用的正态分布。
#
# 这个设计天然有利于任何能读取方差的方法。实验要回答的不是整个分布能否用于聚类，而是当真实状态的差异完全由两个矩决定时，仅使用这两个矩能把状态还原到什么程度。


# %%
def simulate_gbm_log_returns(
    n_steps: int, mu: float, sigma: float, random_state: int
) -> FloatArray:
    # 中文说明
    # 几何布朗运动在 `n_steps` 个单位时间区间上的对数收益。
    """Log returns of a geometric Brownian motion over `n_steps` unit intervals."""
    rng = np.random.default_rng(random_state)
    return (mu - 0.5 * sigma * sigma) + sigma * rng.standard_normal(n_steps)


def simulate_two_regime_stream(
    n_steps: int,
    calm: Mapping[str, float],
    stressed: Mapping[str, float],
    switch_points: Sequence[int],
    random_state: int,
) -> tuple[FloatArray, IntArray]:
    # 中文说明
    # 生成一条在指定索引处切换、交替使用两组参数的收益序列。
    """A return series that alternates between two parameter sets at the given indices."""
    rng = np.random.default_rng(random_state)
    cuts = sorted({int(point) for point in switch_points if 0 < point < n_steps})
    boundaries = [0, *cuts, n_steps]
    returns = np.empty(n_steps, dtype=np.float64)
    regimes = np.empty(n_steps, dtype=np.int64)

    for block, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        regime = block % 2
        parameters = calm if regime == 0 else stressed
        returns[start:end] = simulate_gbm_log_returns(
            end - start,
            mu=parameters["mu"],
            sigma=parameters["sigma"],
            random_state=int(rng.integers(0, 2**32 - 1)),
        )
        regimes[start:end] = regime

    return returns, regimes


# %%
CALM = {"mu": 0.0005, "sigma": 0.01}
STRESSED = {"mu": -0.0003, "sigma": 0.025}

switch_points = [int(N_STEPS * (index + 1) / (N_SWITCHES + 1)) for index in range(N_SWITCHES)]
simulated_returns, true_regime = simulate_two_regime_stream(
    N_STEPS, CALM, STRESSED, switch_points, random_state=SEED
)

simulated = lift_stream(simulated_returns, window_len=WINDOW_LEN, overlap=OVERLAP)
window_truth = np.array(
    [
        int(true_regime[start : start + WINDOW_LEN].mean() > 0.5)
        for start in simulated.starts.tolist()
    ],
    dtype=np.int64,
)

# 显示文字：模拟交易日数：`{N_STEPS:,}`，状态切换次数：`{len(switch_points)}`
print(f"Simulated sessions: {N_STEPS:,}, switches: {len(switch_points)}")
# 显示文字：平静状态的交易日数：`{int((true_regime == 0).sum()):,}`
print(f"Sessions in the calm regime: {int((true_regime == 0).sum()):,}")
# 显示文字：窗口数：`{simulated.segments.shape[0]}`，每个窗口 `{WINDOW_LEN}` 个交易日，步长 `{simulated.step}`
print(f"Windows: {simulated.segments.shape[0]}, each {WINDOW_LEN} sessions, step {simulated.step}")
# 显示文字：压力状态交易日占多数的窗口数：`{int(window_truth.sum())}`
print(f"Windows whose majority regime is the stressed one: {int(window_truth.sum())}")

# %% [markdown]
# 一个横跨切换点的窗口会同时包含两种状态下的收益，因此以占交易日多数的状态作为该窗口的真实标签。这条约定为每个窗口给出明确标签，理论上仍可能拿到满分。但混合窗口最难辨别：收益来自两个分布，两种状态所占天数很接近时，简单多数决定的答案颇具偶然性。

# %%
simulated_wasserstein = WassersteinKMeans1D(
    n_clusters=N_CLUSTERS,
    p=WASSERSTEIN_P,
    n_init=N_INIT,
    max_iter=MAX_ITER,
    random_state=SEED,
).fit(simulated.sorted_segments)

simulated_moments = fit_moment_kmeans(
    simulated.segments, n_clusters=N_CLUSTERS, n_moments=N_MOMENTS, random_state=SEED
)
simulated_mixture = fit_moment_mixture(
    simulated.segments, n_components=N_CLUSTERS, n_moments=N_MOMENTS, random_state=SEED
)


def relabelled(labels: IntArray) -> IntArray:
    # 中文说明
    # 保留原分组并重新编号，让波动较大的簇获得较高编号。
    """The same assignment, renumbered so the more volatile cluster is the higher number."""
    return order_by_dispersion(simulated.segments, labels, N_CLUSTERS)[labels]


methods = {
    "Wasserstein k-means": relabelled(simulated_wasserstein.labels),
    "k-means on moments": relabelled(simulated_moments.labels),
    "Gaussian mixture on moments": relabelled(simulated_mixture.labels),
}

# 显示文字：Wasserstein k-means 是否收敛：`{simulated_wasserstein.converged}`
print(f"Wasserstein k-means converged: {simulated_wasserstein.converged}")
# 显示文字：`{N_INIT}` 次初始化中最佳结果的迭代次数：`{simulated_wasserstein.n_iter}`
print(f"Iterations of the best of {N_INIT} initializations: {simulated_wasserstein.n_iter}")
for name, labels in methods.items():
    # 显示文字：各簇的窗口数，`{name}`：`{np.bincount(labels).tolist()}`
    print(f"Windows per cluster, {name}: {np.bincount(labels).tolist()}")

# %% [markdown]
# **调整兰德指数（adjusted Rand index）**将分组与真实状态比较，不受类别编号影响。它统计两种分组一致地把多少对窗口放在同一类或不同类，并扣除随机分组在保持簇大小不变时也能取得的一致程度。指数为一表示完全一致，为零表示与随机结果相当。
#
# 表中同时列出调整兰德指数、两个簇各自内部的差异和簇间差异。这里没有报告轮廓系数，因为该指标必须选定一个计算空间，而这几种方法各自在不同空间聚类。选用哪一种空间，就容易让在该空间优化的方法显得更好。

# %%
sigma = median_kernel_width(simulated.sorted_segments, np.random.default_rng(SEED))
# 显示文字：中位数启发式方法选出的核带宽：`{sigma:.4f}`
print(f"Kernel width from the median heuristic: {sigma:.4f}")

comparison_rows = []
for name, labels in methods.items():
    members = [simulated.sorted_segments[labels == index] for index in range(N_CLUSTERS)]
    comparison_rows.append(
        {
            "method": name,
            "adjusted Rand index against the truth": adjusted_rand_score(window_truth, labels),
            "discrepancy within the calmer cluster": bootstrap_discrepancy(
                members[0], None, sigma, MMD_BOOTSTRAPS, MMD_SAMPLE_SIZE, SEED
            ),
            "discrepancy within the more volatile cluster": bootstrap_discrepancy(
                members[1], None, sigma, MMD_BOOTSTRAPS, MMD_SAMPLE_SIZE, SEED
            ),
            "discrepancy between the clusters": bootstrap_discrepancy(
                members[0], members[1], sigma, MMD_BOOTSTRAPS, MMD_SAMPLE_SIZE, SEED
            ),
        }
    )

display(pd.DataFrame(comparison_rows).set_index("method"))

# %% [markdown]
# 阅读时应横向比较三行，不能只看第一行与真实状态的吻合程度。模拟中的差异只来自漂移和波动，所以矩特征包含了所有相关信息。即便如此，在同一批矩特征上拟合的两种模型表现仍相去甚远，其中混合模型接近 Wasserstein 方法。两种矩模型能利用的信息相同，差别在于可刻画的簇形状。因此，前两行的差距主要源于 k-means 对标准化矩施加的等大、球形约束，而非矩本身的局限。
#
# 差异指标还揭示了兰德指数没有回答的问题。每种方法划出的簇，其成员彼此都比与另一簇成员相似得多，说明三种方法都捕捉到了某种真实存在的划分；至于找到了哪一种划分，只有与真实标签对照才知道。这也是此类问题常见的难点：无监督方法总能给出清晰的分组，在真实数据里却没有一列标准答案可核对。

# %% [markdown]
# <a id="which-session-carries-a-windows-label"></a>
#
# ## 窗口标签应记在哪一个交易日
#
# 从交易日 $t$ 到 $t + h - 1$ 的窗口要到交易日 $t + h - 1$ 收盘才完整，因此这个收盘日才是其特征最早能够带上窗口标签的日期。另一种看似自然的做法是将标签回填至窗口覆盖的所有交易日。这样，交易日 $t$ 就会带上用截至 $t + h - 1$ 的收益计算出的标签，读取它的模型等于看到了自己的未来。
#
# 因此，下面的函数把每个标签记在对应窗口最后一个交易日，并保持到下个窗口收盘。这会有两个实际后果。首先，在首个窗口收盘前，没有任何交易日拥有标签。其次，只有足够多的新状态交易日进入窗口、使窗口越过分类边界后，才看得见状态变化；延迟最长可达一个窗口再加一个步长。


# %%
def label_at_window_close(
    starts: IntArray, window_len: int, labels: IntArray, n_sessions: int
) -> FloatArray:
    # 中文说明
    # 把每个窗口的标签标在其收盘日，之后沿用至下一窗口收盘。
    """Stamp each window's label on the session it closes on, and hold it until the next."""
    closes = starts + window_len - 1
    inside = closes < n_sessions
    stamped = pd.Series(np.nan, index=np.arange(n_sessions))
    stamped.iloc[closes[inside]] = labels[inside]
    return stamped.ffill().to_numpy()


# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_2x2"])
sessions = np.arange(N_STEPS)

ax = axes[0, 0]
for regime, color, name in ((0, COLORS["blue"], "calm"), (1, COLORS["copper"], "stressed")):
    mask = true_regime == regime
    ax.scatter(sessions[mask], simulated_returns[mask], s=1, alpha=0.5, color=color, label=name)
ax.axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.6)
ax.set_xlabel("Session")
# 显示文字：对数收益
ax.set_ylabel("Log return")
# 显示文字：模拟收益序列，颜色对应生成收益的真实状态
ax.set_title("The simulated series, colored by the regime that drew it", fontsize=9)
ax.legend(fontsize=7, markerscale=4)

ax = axes[0, 1]
window_means = simulated.segments.mean(axis=1)
window_spreads = simulated.segments.std(axis=1)
for regime, color in ((0, COLORS["blue"]), (1, COLORS["copper"])):
    mask = methods["Wasserstein k-means"] == regime
    ax.scatter(window_spreads[mask], window_means[mask], s=10, alpha=0.7, color=color)
# 显示文字：窗口内标准差
ax.set_xlabel("Standard deviation within the window")
# 显示文字：窗口内均值
ax.set_ylabel("Mean within the window")
# 显示文字：各簇主要按窗口收益的离散程度划分
ax.set_title("The clusters divide the windows along the spread", fontsize=9)

ax = axes[1, 0]
inferred = label_at_window_close(
    simulated.starts, WINDOW_LEN, methods["Wasserstein k-means"], N_STEPS
)
ax.step(sessions, true_regime, where="post", linewidth=1, color=COLORS["neutral"], label="drawn")
ax.step(sessions, inferred, where="post", linewidth=1.2, color=COLORS["blue"], label="assigned")
ax.set_yticks([0, 1])
ax.set_yticklabels(["calm", "stressed"])
ax.set_xlabel("Session")
# 显示文字：分类结果在状态切换后约滞后一个窗口
ax.set_title("The assignment follows the switch a window late", fontsize=9)
ax.legend(fontsize=7)

ax = axes[1, 1]
quantiles = np.linspace(0, 1, WINDOW_LEN)
ordered = simulated_wasserstein.centroids[
    np.argsort(order_by_dispersion(simulated.segments, simulated_wasserstein.labels, N_CLUSTERS))
]
for position, color, name in (
    (0, COLORS["blue"], "calmer"),
    (1, COLORS["copper"], "more volatile"),
):
    ax.plot(quantiles, ordered[position], linewidth=1.6, color=color, label=name)
ax.axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.6)
# 显示文字：分位数
ax.set_xlabel("Quantile")
ax.set_ylabel("Log return")
# 显示文字：两条重心曲线在各个分位数上都存在差异
ax.set_title("The two barycenters differ at every quantile", fontsize=9)
ax.legend(fontsize=7)

# 显示文字：当序列的真实状态已知时，聚类能还原什么
fig.suptitle("What the clustering recovers from a series whose regimes are known")
# 显示文字：四幅图均基于模拟数据。左上图按交易日画出收益散点，用不同颜色区分两个真实状态，压力阶段的收益分布明显较宽。右上图用各窗口的标准差和均值绘制散点，颜色表示聚类标签；沿标准差方向可见垂直分界，而均值相互重叠。左下图按交易日画出真实状态与模型分类的阶梯线，除每次切换后的短暂滞后外，两者吻合。右下图将两个簇的重心画为分位数函数，一条较平，一条较陡，整个分位区间都能看到区别。
show_with_alt(
    fig,
    "Four panels on simulated data. The top left scatters returns against session with the "
    "two regimes in different colors, the stressed blocks visibly wider. The top right plots "
    "each window's mean against its standard deviation, colored by cluster, and the split "
    "runs vertically along the standard deviation with the means overlapping. The bottom left "
    "steps the drawn regime and the assigned one against session; they agree except for a "
    "short lag after each switch. The bottom right draws the two cluster barycenters as "
    "quantile functions, one flatter and one steeper, separated across the whole range.",
)

# %% [markdown]
# 从右上图反过来看，可以理解这套方法多花的计算能带来什么。分界沿离散程度展开，而均值重叠，说明它根据波动性划分窗口，并未就漂移作出判断。在这组模拟中，这正是正确的划分，两个矩也足以找到它。右下图则将同一划分画成算法真正处理的对象：两条分位数函数。差别可以在整个取值范围内观察，而不只体现在某一个汇总数字上。

# %% [markdown]
# <a id="the-same-construction-on-the-index-fitted-forward"></a>
#
# ## 在指数数据上沿用同一方法，按时间先拟合再分类
#
# 上文的拟合都使用了全样本。与已知真实状态进行基准比较时需要这样做，构造预测特征时却不能这样做。对于真实的指数历史数据，我们按时间划分窗口，用最早的那部分窗口（占比为 `TRAIN_FRACTION`）拟合聚类中心，再把每个窗口分配给离它最近的固定中心。切分后的窗口都根据这些中心评分。由于相邻窗口有重叠，切分后的第一个窗口与最后一个训练窗口共享 5 个交易日；从第二个窗口起，窗口内的交易日均未参与中心的拟合。
#
# 这里作了一项简化，只切分一次，没有滚动重新拟合。滚动拟合会遇到 `11_hmm_regimes` 描述的问题：同一个簇在不同次拟合中可能得到不同的编号，因此需要根据簇成员的某项特征固定编号。上文的排序规则就能做到这一点。

# %%
index_prices = (
    load_sp500_index()
    .select(["timestamp", "close"])
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
)

index_returns = np.log(index_prices["close"].to_numpy()[1:] / index_prices["close"].to_numpy()[:-1])
index_dates = pd.DatetimeIndex(index_prices["timestamp"].to_list()[1:])

index_windows = lift_stream(index_returns, window_len=WINDOW_LEN, overlap=OVERLAP)
n_train_windows = int(index_windows.segments.shape[0] * TRAIN_FRACTION)
train_windows = index_windows.sorted_segments[:n_train_windows]

# 显示文字：标普 500 指数：`{len(index_returns):,}` 个日收益，时间自 `{index_dates[0].date()}` 至 `{index_dates[-1].date()}`
print(
    f"S&P 500 index: {len(index_returns):,} daily returns, {index_dates[0].date()} to {index_dates[-1].date()}"
)
# 显示文字：窗口数：`{index_windows.segments.shape[0]}`，其中用于拟合的窗口数：`{n_train_windows}`
print(f"Windows: {index_windows.segments.shape[0]}, of which fitted on: {n_train_windows}")
# 显示文字：最早可以使用这些中心的交易日：`{index_dates[n_train_windows * index_windows.step + WINDOW_LEN - 1].date()}`
print(
    f"First session the centroids may be used on: {index_dates[n_train_windows * index_windows.step + WINDOW_LEN - 1].date()}"
)

# %%
estimator = WassersteinKMeans1D(
    n_clusters=N_CLUSTERS, p=WASSERSTEIN_P, n_init=N_INIT, max_iter=MAX_ITER, random_state=SEED
)
index_fit = estimator.fit(train_windows)
index_order = order_by_dispersion(
    index_windows.segments[:n_train_windows], index_fit.labels, N_CLUSTERS
)
index_centroids = index_fit.centroids[np.argsort(index_order)]
index_labels = estimator.predict(index_windows.sorted_segments, index_centroids)

STRESSED_CLUSTER = N_CLUSTERS - 1

# 显示文字：是否收敛：`{index_fit.converged}`，迭代 `{index_fit.n_iter}` 次
print(f"Converged: {index_fit.converged} in {index_fit.n_iter} iterations")
# 显示文字：全样本各簇的窗口数：`{np.bincount(index_labels).tolist()}`
print(f"Windows per cluster over the whole sample: {np.bincount(index_labels).tolist()}")
# 显示文字：拟合期内各簇的窗口数：`{np.bincount(index_labels[:n_train_windows]).tolist()}`
print(
    f"Windows per cluster over the fitted block: {np.bincount(index_labels[:n_train_windows]).tolist()}"
)
# 显示文字：拟合期后各簇的窗口数：`{np.bincount(index_labels[n_train_windows:]).tolist()}`
print(f"Windows per cluster after it: {np.bincount(index_labels[n_train_windows:]).tolist()}")

# %% [markdown]
# 两个时间段中，落入高波动簇的窗口比例不同，这项差异本身就有信息。因为中心保持固定，分割点之后的比例表示后期样本中有多少窗口像前期样本的压力窗口。

# %% [markdown]
# <a id="what-the-two-clusters-were-and-what-holding-through-one-would-have-been"></a>
#
# ## 两个簇分别对应怎样的市场，只在其中一种状态持仓会怎样
#
# 标签在其标注日收盘时才确定，因此用它持仓能获得的是下一个交易日的收益。以下分析只覆盖分割点之后的时间段，每个标签使用一个交易日，并对应下一交易日的收益。
#
# 表格报告两条不同的收益序列，并在每列列名中标明归属。两者回答不同的问题，把它们混在一起取平均，很容易夸大状态研究的结论。
#
# - 标为**处于该状态（in this regime）**的列仅描述标签选出的那些交易日的指数收益，即指数的条件统计量。
# - 标为**仅在此状态持仓（holding only here）**的列描述一条交易规则：在整个评估期内，当标签指示该状态时持有指数，其余日期持有现金。现金日的收益为零，净值曲线走平，因此无论原条件均值为正还是为负，平均收益都向零靠近；所示回撤则是实际遵循规则可能经历的回撤。未计交易成本和滑点。
#
# 更容易写出的实现只对属于某一状态的交易日复利，等于把中间的间隔剪掉。两种做法的最大回撤相同，因为相同的收益按相同顺序复利，只删去了水平段。但凡是按单位时间度量的指标都会受影响：均值和波动率年化时，所用的交易日少于这条规则实际经历的天数；一段花了两年才修复的回撤，看起来可能只用了一年。

# %%
SESSIONS_PER_YEAR = 252

index_label_series = pd.Series(
    label_at_window_close(index_windows.starts, WINDOW_LEN, index_labels, len(index_returns)),
    index=index_dates,
)
held = index_label_series.shift(1)
test_start = index_dates[n_train_windows * index_windows.step + WINDOW_LEN - 1]
evaluated = index_dates > test_start
returns_series = pd.Series(index_returns, index=index_dates)

regime_rows = []
for cluster, name in ((0, "calmer"), (STRESSED_CLUSTER, "more volatile")):
    inside = evaluated & (held == cluster).to_numpy()
    while_inside = returns_series[inside]
    rule = np.where(inside, index_returns, 0.0)[evaluated]
    curve = np.exp(np.cumsum(rule))
    regime_rows.append(
        {
            "regime": name,
            "sessions": int(inside.sum()),
            "share of the evaluated block": inside.sum() / int(evaluated.sum()),
            "annualized mean, in this regime": SESSIONS_PER_YEAR * while_inside.mean(),
            "annualized volatility, in this regime": np.sqrt(SESSIONS_PER_YEAR)
            * while_inside.std(),
            "worst single session, in this regime": while_inside.min(),
            "annualized mean, holding only here": SESSIONS_PER_YEAR * rule.mean(),
            "annualized volatility, holding only here": np.sqrt(SESSIONS_PER_YEAR) * rule.std(),
            "deepest drawdown, holding only here": float(
                (curve / np.maximum.accumulate(curve) - 1.0).min()
            ),
        }
    )

display(pd.DataFrame(regime_rows).set_index("regime").T)

# %% [markdown]
# 簇本来就是按波动大小排序的，所以条件波动率不同在构造上已可预期。这一行的作用是核对排序是否如预期。真正的结果是条件平均收益。后续笔记本利用的正是这种不对称性：两种状态的区别不只是同一分布的宽窄变化。
#
# 读者真正可能在这两种规则间选择，而两条规则都不等于持续持有指数。它们都在部分日期持有指数，其余持有现金，因此每条规则的平均收益等于条件均值乘以持仓日占比。它更接近零，却不一定更小：条件均值为负时反而会升高。策略波动率并不等于按比例缩放的条件波动率，因为在指数持仓日和现金日之间切换本身也会引入变动。表中波动率究竟向哪个方向变化，是本样本的结果。
#
# 只有在比较这两条规则时，双方使用的才是完全相同的一组交易日。

# %% [markdown]
# <a id="the-distance-between-the-two-clusters-returns"></a>
#
# ## 两个簇的收益分布相距多远
#
# 聚类的对象是窗口。另一个问题是，把各簇成员拆成单日收益后，两个收益分布相距多远。`ml4t-diagnostic` 用两项原本为生产环境的模型监控设计的指标来回答。`compute_wasserstein_distance` 通过置换来校准阈值，因此比较基准是两组样本来自同一分布的零假设。`compute_psi` 对两组样本分箱，对各箱对称形式的相对差异求和；它的阈值来自经验惯例，并非统计检验。

# %%
calmer_returns = returns_series[evaluated & (held == 0).to_numpy()].to_numpy()
stressed_returns = returns_series[evaluated & (held == STRESSED_CLUSTER).to_numpy()].to_numpy()

distance = compute_wasserstein_distance(calmer_returns, stressed_returns, random_state=SEED)
stability = compute_psi(calmer_returns, stressed_returns)

# 显示文字：两个簇的收益之间的 Wasserstein 距离：`{distance.distance:.6f}`
print(f"Wasserstein distance between the two clusters' returns: {distance.distance:.6f}")
# 显示文字：默认水平下的置换阈值：`{distance.threshold:.6f}`
print(f"Permutation threshold at the default level: {distance.threshold:.6f}")
# 显示文字：群体稳定性指数：`{stability.psi:.4f}`，库给出的判定为 `{stability.alert_level}`
print(
    f"Population stability index: {stability.psi:.4f}, which the library calls {stability.alert_level}"
)

# %% [markdown]
# 两个数值都很大，也都在意料之中：这两个样本本就是按分布特征划分的。置换阈值给出了一个参照尺度，否则一个以日对数收益为单位的距离数值很难解释。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)
stressed_mask = (held == STRESSED_CLUSTER).to_numpy() & evaluated

ax = axes[0]
cumulative = np.exp(np.cumsum(index_returns))
ax.semilogy(index_dates, cumulative, linewidth=0.6, color=COLORS["blue"])
ax.fill_between(
    index_dates,
    cumulative.min(),
    cumulative.max(),
    where=stressed_mask,
    alpha=0.2,
    color=COLORS["copper"],
)
ax.axvline(test_start, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
# 显示文字：指数，对数刻度
ax.set_ylabel("Index, log scale")
# 显示文字：阴影覆盖下跌本身，并未提前圈出下跌
ax.set_title("The shaded windows fall on the declines, not around them", fontsize=9)
ax.legend(
    handles=[
        Patch(facecolor=COLORS["copper"], alpha=0.3, label="assigned to the volatile cluster")
    ],
    fontsize=7,
    loc="upper left",
)

ax = axes[1]
rolling = pd.Series(index_returns, index=index_dates).rolling(WINDOW_LEN).std() * np.sqrt(
    SESSIONS_PER_YEAR
)
ax.plot(index_dates, rolling, linewidth=0.6, color=COLORS["blue"])
ax.fill_between(
    index_dates, 0, float(rolling.max()), where=stressed_mask, alpha=0.2, color=COLORS["copper"]
)
ax.axvline(test_start, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
# 显示文字：年化值
ax.set_ylabel("Annualized")
# 显示文字：同一组 `{WINDOW_LEN}` 个交易日内的已实现波动率
ax.set_title(f"Realized volatility over the same {WINDOW_LEN} sessions", fontsize=9)

ax = axes[2]
ax.plot(index_dates, index_label_series, linewidth=0.6, color=COLORS["neutral"])
ax.axvline(test_start, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_yticks([0, 1])
ax.set_yticklabels(["calmer", "volatile"])
ax.set_xlabel("Session")
# 显示文字：标签在相邻窗口的收盘日之间保持不变
ax.set_title("The label itself, held between window closes", fontsize=9)

# 显示文字：虚线前拟合聚类中心，虚线后沿时间向前分配标签
fig.suptitle("Centroids fitted before the dashed line, assigned forward after it")
# 显示文字：三幅上下排列的图覆盖指数历史，竖虚线表示拟合期结束。上图采用对数刻度绘制累计指数，阴影标出被归入高波动簇的时间段，可以看到阴影落在急跌期间。中图绘制滚动已实现波动率并沿用同一组阴影，阴影与峰值重合。下图以两级阶梯线绘制状态标签，长时间保持平稳，偶尔在短期内密集切换。
show_with_alt(
    fig,
    "Three stacked panels over the index history with a dashed vertical line at the end of "
    "the fitted block. The top plots the cumulative index on a log scale with shaded bands "
    "where the label is the volatile cluster; the bands sit on the sharp declines. The middle "
    "plots rolling realized volatility with the same shading, and the shaded stretches line "
    "up with the peaks. The bottom draws the label as a two-level line, flat for long "
    "stretches and switching in short bursts.",
)

# %% [markdown]
# 中图最值得质疑之处，是标签与同一窗口的滚动标准差高度一致。既然如此，与直接给标准差设阈值相比，聚类多提供了多少信息？对这条序列和两个簇而言，答案是不多：只有在状态边界附近若干交易日上，两种方法才有分歧。下一本笔记本需要证明，这些分歧确实值得利用。
#
# 聚类的长处是这套构造易于扩展。改用三个簇、加长窗口，或研究区别主要在偏度而非离散程度的分布，都只需调整参数，沿用同一套代码，也不用为任何一种情况挑选阈值。

# %% [markdown]
# <a id="the-three-columns"></a>
#
# ## 三个特征列
#
# 本章的特征目录列出三项。每一项的值都在窗口收盘时标记，并沿用至下次更新；因此，每个值仅由截至其所在交易日（含当日）的收益决定。
#
# - `wasserstein_cluster` 是类别标签，编号越大，代表所在簇的波动越高。
# - `cluster_distance` 是窗口到所属簇中心的距离。无论像不像，一个窗口都会被分给最近的中心，因此这个距离能帮助判断分类有多大意义：数值大说明遇到了拟合期未曾涵盖的市场环境。
# - 如果同一窗口的 Wasserstein 分类与仅用两个矩的分类不一致，`tail_divergence` 在对应交易日取一。两种方法的信息差别在于均值、方差未能刻画的所有分布形态，因此分歧能找出那些完整分布形态和前两个矩给出不同指向的窗口。这一列本身并不记录究竟是哪种形态特征导致了分歧。

# %%
N_MOMENT_BASELINE = 2

moment_fit = fit_moment_kmeans(
    index_windows.segments[:n_train_windows],
    n_clusters=N_CLUSTERS,
    n_moments=N_MOMENT_BASELINE,
    random_state=SEED,
)
moment_order = order_by_dispersion(
    index_windows.segments[:n_train_windows], moment_fit.labels, N_CLUSTERS
)
moment_labels_index = moment_order[
    moment_fit.predict(index_windows.segments, n_moments=N_MOMENT_BASELINE)
]

window_distances = np.array(
    [
        wasserstein_distance_1d(window, index_centroids[label], p=WASSERSTEIN_P)
        for window, label in zip(index_windows.sorted_segments, index_labels.tolist(), strict=True)
    ]
)
disagreement = (index_labels != moment_labels_index).astype(np.int64)

features = (
    pl.DataFrame(
        {
            "timestamp": index_dates,
            "wasserstein_cluster": label_at_window_close(
                index_windows.starts, WINDOW_LEN, index_labels, len(index_returns)
            ),
            "cluster_distance": label_at_window_close(
                index_windows.starts, WINDOW_LEN, window_distances, len(index_returns)
            ),
            "tail_divergence": label_at_window_close(
                index_windows.starts, WINDOW_LEN, disagreement, len(index_returns)
            ),
        }
    )
    .with_columns(pl.exclude("timestamp").fill_nan(None))
    .filter(pl.Series(evaluated))
    .drop_nulls()
)

forward_disagreement = disagreement[n_train_windows:]

# 显示文字：有特征的行数：共 `{len(index_returns):,}` 个交易日，其中 `{features.height:,}` 行有值
print(f"Feature rows: {features.height:,} of {len(index_returns):,} sessions")
# 显示文字：首个具有特征值的交易日：`{features['timestamp'][0].date()}`
print(f"First session carrying a feature: {features['timestamp'][0].date()}")
# 显示文字：向前分类时两种标签不一致的窗口：共 `{forward_disagreement.size}` 个，其中 `{int(forward_disagreement.sum())}` 个
print(
    "Forward windows where the two assignments disagree: "
    f"{int(forward_disagreement.sum())} of {forward_disagreement.size}"
)
display(features.describe())
display(features.tail(3))

# %% [markdown]
# 特征行数远少于交易日数，这有两个原因，都是有意设计的。在第一个窗口收盘之前，没有特征值可供沿用。整个拟合区间也被剔除，因为两组聚类中心及其编号顺序都是用这批窗口算出的。无论把窗口标签记在哪一天，拟合区间上的特征列都只是在用拟合结果描述拟合所用的输入。要把那些年份也纳入特征数据，就要按时间顺序逐段重新拟合，每段拟合一次。案例研究采用的就是这种做法。
#
# 应带入 `13_regime_as_feature` 的数值是分歧率。若分歧率接近零，就说明这一列是常数，没有价值。若接近一半，就说明两种方法互不相关，其中一种判断有误。这里的分歧率介于两者之间，只有在这种情况下，这一列才可能含有信息。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 本篇要点
#
# 1. **滑动窗口把一条序列变成多个样本；完成排序后，计算就很简单。** 两个等大一维样本的 Wasserstein 距离是对配对分位数的距离取平均，相应重心是逐分位数的中位数或均值。因此，可以直接沿用 k-means 的优化步骤。
# 2. **读取完整分布的方法胜过读取四个矩的方法，原因主要在几何形状。** 同样使用四个矩，高斯混合模型接近分布方法的结果，k-means 却相差较远。这说明差距主要源于 k-means 所能刻画的簇形状，而非使用矩所遗漏的信息。
# 3. **窗口的标签应归属于窗口收盘时刻。** 将标签回填到窗口覆盖的所有日期，虽然很容易编程实现，却会把未来收益带入当天的特征。正确的代价是开头需要预热，且每次状态切换后可能滞后一个窗口加一个步长。
# 4. **用全样本拟合的聚类中心也不能直接当作预测特征。** 在最初一段拟合中心，只保留后续交易日的特征列。这样，后来落入各簇的窗口比例才有含义，因为划分簇时没有为照顾这些新窗口而调整中心。要利用拟合期所占的年份，必须按时间顺序重新拟合，仅推迟贴标签的日期做不到。
# 5. **无监督方法总能报告清晰的分组。** 此处所有方法得到的簇之间都有很大的最大均值差异，就连对真实状态还原得最差的方法也是如此。没有真实标签可核对时，分离统计量只说明算法完成了分组，无法证明它找到了真正重要的划分。
#
# **参考文献**：Horvath、Issa 和 Muguruza（2021），《使用 Wasserstein 距离对市场状态进行聚类》（“Clustering Market Regimes Using the
# Wasserstein Distance”）。
#
# **上一篇**：`11_hmm_regimes` 通过拟合模型描述市场状态如何切换，未对
# 窗口聚类。**下一篇**：`13_regime_as_feature` 把状态特征列用于下游预测模型。
