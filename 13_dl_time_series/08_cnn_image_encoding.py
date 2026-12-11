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
# <a id="turning-a-window-into-a-picture-gaf-and-mtf-encodings"></a>
#
# # 将一个时间窗口转换为图像：GAF 与 MTF 编码
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本节此前的架构都将窗口保留为序列，讨论如何用注意力、膨胀卷积、混合或循环状态关联窗口内的各位置。本篇换一条路径：把每个窗口转换成双通道图像，交给普通的图像卷积神经网络（CNN），直接沿用现成的图像处理方法。
#
# 重点在于编码。**格拉姆角场**先将窗口重新缩放到 $[-1, 1]$，把每个值转换为角度，再在单元格 $(i, j)$ 中填入两个角度的某个函数值。这样得到的图像列出了所有位置对，在图上做卷积，读取的是位置对之间的关系。**马尔可夫转移场**则把窗口内的值按分位数分箱，在单元格 $(i, j)$ 中填入序列在这两个位置所属箱子之间转移的频率。
#
# 变换丢掉什么与它构造了什么同样重要。下面两种编码丢掉的是同样的东西：都在每个窗口内归一化，因此在 CNN 看到数据之前，收益的水平与幅度就已消失。形状相同但波动率不同的两个窗口，会变成相同的图像。
#
# **学习目标**：
#
# - 按定义构造两种编码，说明所得矩阵的每个单元格代表什么。
# - 说明逐窗口归一化丢弃了哪些信息，以及为什么这对以收益为尺度的标签很重要。
# - 读懂重采样步骤：一个 `LOOKBACK` 天的窗口变成 `IMAGE_SIZE` × `IMAGE_SIZE` 的图像。在将像素视为观测数据之前，先检查它们来自向上插值还是向下压缩汇总。
# - 将 CNN 与使用相同展平像素的带惩罚线性映射比较，在固定编码的前提下研究 CNN 的作用。
#
# **书中对应内容**：第 13 章第 13.6 节，其他架构与基础模型。
#
# **前置条件**：ETF 特征（`case_studies/etfs/`）。

# %%
# 中文说明
# 时间序列图像编码与 CNN：将时间序列转换为 GAF/MTF 图像，再回归预测远期收益。
"""CNN with Time Series Image Encoding - convert time series to GAF/MTF images for forward-return regression."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import create_sequences_multi_asset, load_dl_dataset, train_model
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 20
IMAGE_SIZE = 32
EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-4
DROPOUT = 0.5
MAX_TRAIN_SAMPLES = 40_000
MAX_VAL_SAMPLES = 10_000
MAX_TEST_SAMPLES = 10_000
INFER_BATCH_SIZE = 1_024
LABEL_HORIZON = 21

# %%

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 载入数据
#
# 使用案例流程生成的 ETF 五日收益特征。两个模型接收完全相同的单特征窗口。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = ["ret_5d"]
TARGET_COL = mds.label_col

missing_features = sorted(set(FEATURE_COLS) - set(mds.feature_names))
if missing_features:
    raise ValueError(f"Missing required ETF return features: {missing_features}")

# 显示文字：特征（`{len(FEATURE_COLS)}` 个）：`{FEATURE_COLS}`
print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
# 显示文字：目标：`{TARGET_COL}`
print(f"Target: {TARGET_COL}")

# %% [markdown]
# <a id="sequence-creation-and-temporal-split"></a>
#
# ## 创建序列并按时间划分数据

# %%
df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
# 显示文字：删除空值后的行数：`{len(df):,}`
print(f"Rows after dropping nulls: {len(df):,}")
per_date = df.group_by(mds.date_col).len().sort(mds.date_col)
# 显示文字：`{df[mds.date_col].min()}` 至 `{df[mds.date_col].max()}`，共 `{df[mds.entity_cols[0]].n_unique()}` 只基金；每日基金数为 `{per_date['len'].min()}` 至 `{per_date['len'].max()}` 只，中位数 `{per_date['len'].median():.0f}`
print(
    f"{df[mds.date_col].min()} to {df[mds.date_col].max()}, "
    f"{df[mds.entity_cols[0]].n_unique()} funds; funds per date "
    f"{per_date['len'].min()} to {per_date['len'].max()}, median {per_date['len'].median():.0f}"
)
# 显示文字：标签 `{TARGET_COL}`：均值 `{df[TARGET_COL].mean():+.5f}`，标准差 `{df[TARGET_COL].std():.5f}`
print(
    f"Label {TARGET_COL}: mean {df[TARGET_COL].mean():+.5f}, "
    f"standard deviation {df[TARGET_COL].std():.5f}"
)

X, y, timestamps, symbols = create_sequences_multi_asset(
    df,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK,
    timestamp_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)
# 显示文字：序列数：`{X.shape[0]:,}`，形状：`{X.shape}`
print(f"Sequences: {X.shape[0]:,}, shape: {X.shape}")

sequence_order = np.lexsort((symbols.astype(str), timestamps))
X = np.nan_to_num(X[sequence_order], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
y = np.nan_to_num(y[sequence_order], nan=0.0).astype(np.float32)
timestamps = timestamps[sequence_order]
symbols = symbols[sequence_order]

# %% [markdown]
# <a id="splitting-by-date-with-a-gap-for-the-label-horizon"></a>
#
# ### 按日期切分，为标签的预测期预留间隔
#
# 以交易日总数的固定比例设定分区边界，根据每个样本所对应的日期确定其分区。标签是未来 `LABEL_HORIZON` 个交易日的收益。每个边界前的最后这么多个交易日内，样本的标签都要用到下一分区的数据才能确定，因此这些样本均予以剔除。输入窗口仍可越过边界回溯，这符合实际，因为模型在决策时可以使用全部历史观测。

# %%
unique_dates = np.sort(np.unique(timestamps))
train_boundary_idx = int(len(unique_dates) * 0.6)
val_boundary_idx = int(len(unique_dates) * 0.8)
train_end_date = unique_dates[train_boundary_idx]
val_end_date = unique_dates[val_boundary_idx]
train_label_cutoff = unique_dates[train_boundary_idx - LABEL_HORIZON]
val_label_cutoff = unique_dates[val_boundary_idx - LABEL_HORIZON]

train_mask = timestamps < train_label_cutoff
val_mask = (timestamps >= train_end_date) & (timestamps < val_label_cutoff)
test_mask = timestamps >= val_end_date

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]
test_dates, test_symbols = timestamps[test_mask], symbols[test_mask]

# 显示文字：训练集：`{len(X_train):,}`，验证集：`{len(X_val):,}`，测试集：`{len(X_test):,}`
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
# 显示文字：在按完整日期抽样前，已于各边界之前剔除 `{LABEL_HORIZON}` 个目标日期：验证集始于 `{train_end_date}`，测试集始于 `{val_end_date}`
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary before complete-date subsampling: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="pedagogical-subsampling"></a>
#
# ### 为方便教学进行子采样
#
# GAF/MTF 编码循环为每个样本生成一个（image_size × image_size × 2）张量，因此编码整个 ETF 面板相当耗时。为控制运行时间，将每个分区的序列数限制在几万条以内。特别需要按**完整日期**抽样：序列数组的起点或终点可能位于某个日期中段，按行切片会留下残缺的横截面。保留最近若干完整日期，可以得到稳定、完整并且重复运行可复现的横截面。


# %%
def _trim_by_complete_dates(X_arr, y_arr, ts_arr, sym_arr, max_samples):
    # 中文说明
    # 自最近的日期向前选取，保留总行数不超过 `max_samples` 的完整日期。
    """Keep the most recent whole dates whose total rows fit under `max_samples`."""
    if len(X_arr) <= max_samples:
        return X_arr, y_arr, ts_arr, sym_arr
    unique_ts = np.sort(np.unique(ts_arr))[::-1]
    cumulative = 0
    keep_dates: list = []
    for ts in unique_ts:
        n = int((ts_arr == ts).sum())
        if cumulative + n > max_samples and keep_dates:
            break
        cumulative += n
        keep_dates.append(ts)
    keep_mask = np.isin(ts_arr, np.array(keep_dates))
    return X_arr[keep_mask], y_arr[keep_mask], ts_arr[keep_mask], sym_arr[keep_mask]


X_train, y_train, _train_ts, _train_sym = _trim_by_complete_dates(
    X_train, y_train, timestamps[train_mask], symbols[train_mask], MAX_TRAIN_SAMPLES
)
X_val, y_val, _val_ts, _val_sym = _trim_by_complete_dates(
    X_val, y_val, timestamps[val_mask], symbols[val_mask], MAX_VAL_SAMPLES
)
X_test, y_test, test_dates, test_symbols = _trim_by_complete_dates(
    X_test, y_test, test_dates, test_symbols, MAX_TEST_SAMPLES
)

# 显示文字：限制样本数后：训练集=`{len(X_train):,}`，验证集=`{len(X_val):,}`，测试集=`{len(X_test):,}`
print(f"Capped split: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 计算横截面 IC 的辅助函数
#
# 逐日计算横截面 Spearman IC，再取平均。本节各篇使用同一指标，因此图像 CNN 与序列模型按同一标准评估。
#
# 若某天对所有基金预测相同数值，排名全部并列，没有相关性可以计算，该日 IC 就没有定义。此时库返回 `NaN`，而 Polars 将 `NaN` 和 null 视为不同值，单用 `drop_nulls` 会留下前者，一个这样的值就会令整个均值变为 `NaN`。这里两种情况都过滤掉，并在均值旁打印实际覆盖的日期数。上文的抽样使参与计算的日期远少于在完整面板上评分的笔记本，因此这里尤其需要注意这一点。


# %%
def cross_sectional_ic_mean(y_true, y_pred, dates, syms):
    # 中文说明
    # 对各日的横截面 Spearman IC 取平均，仅纳入 IC 有定义的日期。
    #
    # 返回该均值、IC 有定义的日期数和日期总数。同时过滤 null 和 NaN，因为 Polars 的 `drop_nulls` 会保留 NaN。
    """Mean cross-sectional Spearman IC over the dates where it is defined.

    Returns the mean and the defined/total date counts. Filters both null and NaN,
    since polars `drop_nulls` leaves NaN in place.
    """
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    defined = ic_per_date.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
    mean_ic = float(defined["ic"].mean()) if defined.height else float("nan")
    return {"ic": mean_ic, "n_defined": defined.height, "n_total": ic_per_date.height}


# %% [markdown]
# <a id="gramian-angular-summation-field-gasf"></a>
#
# ## 格拉姆角和场（GASF）
#
# GASF 将时间序列编码为一张由角度和的三角函数值组成的矩阵。给定归一化后的序列 $\tilde{x}_i \in [-1, 1]$，首先计算角度 $\phi_i = \arccos(\tilde{x}_i)$，再构造：
#
# $$\text{GASF}_{i,j} = \cos(\phi_i + \phi_j)$$
#
# 这样保留了时间顺序。对角线元素等于 $\cos(2\phi_i) = 2\tilde{x}_i^2 - 1$，它是归一化值的确定性函数，而非归一化值本身。非对角元素刻画时间步 $i$ 与 $j$ 的两两角度关系。


# %%
def gramian_angular_field(series: np.ndarray, image_size: int) -> np.ndarray:
    # 中文说明
    # 计算格拉姆角和场（GASF）。
    #
    # 参数：
    #     series：形状为 (T,) 的一维数组，包含一个窗口的原始特征值。
    #     image_size：输出图像的尺寸（image_size × image_size）。
    #
    # 返回值：
    #     形状为 (image_size, image_size) 的 GASF 矩阵，取值范围为 [-1, 1]。
    """Compute the Gramian Angular Summation Field (GASF).

    Args:
        series: 1D array of shape (T,) -- raw feature values for one window
        image_size: Output image dimension (image_size x image_size)

    Returns:
        GASF matrix of shape (image_size, image_size) with values in [-1, 1]
    """
    # 通过线性插值重采样至 image_size
    target_positions = np.linspace(0, len(series) - 1, image_size)
    source_positions = np.arange(len(series))
    resampled = np.interp(target_positions, source_positions, series)

    # 用最小—最大归一化缩放至 [-1, 1]
    s_min, s_max = resampled.min(), resampled.max()
    if s_max - s_min < 1e-8:
        return np.zeros((image_size, image_size), dtype=np.float32)
    scaled = 2.0 * (resampled - s_min) / (s_max - s_min) - 1.0
    scaled = np.clip(scaled, -1.0, 1.0)

    # 计算角度表示
    phi = np.arccos(scaled)

    # GASF 的元素：cos(phi_i + phi_j)
    gasf = np.cos(phi[:, None] + phi[None, :])
    return gasf.astype(np.float32)


# %% [markdown]
# <a id="markov-transition-field-mtf"></a>
#
# ## 马尔可夫转移场（MTF）
#
# MTF 将时间序列离散化为 $Q$ 个分位箱，并构造转移矩阵 $W$。其中 $W_{q_i, q_j}$ 表示由分位箱 $q_i$ 转移到分位箱 $q_j$ 的概率。完整的 MTF 矩阵为：
#
# $$\text{MTF}_{i,j} = W_{q_i, q_j}$$
#
# 其中 $q_i$ 表示第 $i$ 个时间步所属的分位箱。这样可以刻画序列的动态转移结构。


# %%
def markov_transition_field(series: np.ndarray, image_size: int, n_bins: int = 8) -> np.ndarray:
    # 中文说明
    # 计算马尔可夫转移场（MTF）。
    #
    # 参数：
    #     series：形状为 (T,) 的一维数组，包含一个窗口的原始特征值。
    #     image_size：输出图像的尺寸（image_size × image_size）。
    #     n_bins：离散化所用的分位箱数量。
    #
    # 返回值：
    #     形状为 (image_size, image_size) 的 MTF 矩阵，取值范围为 [0, 1]。
    """Compute the Markov Transition Field (MTF).

    Args:
        series: 1D array of shape (T,) -- raw feature values for one window
        image_size: Output image dimension (image_size x image_size)
        n_bins: Number of quantile bins for discretization

    Returns:
        MTF matrix of shape (image_size, image_size) with values in [0, 1]
    """
    # 通过线性插值重采样至 image_size
    target_positions = np.linspace(0, len(series) - 1, image_size)
    source_positions = np.arange(len(series))
    resampled = np.interp(target_positions, source_positions, series)

    # 按分位数离散分箱
    bin_edges = np.percentile(resampled, np.linspace(0, 100, n_bins + 1))
    bin_edges[-1] += 1e-8  # 确保最大值也被纳入
    bin_ids = np.digitize(resampled, bin_edges[1:-1])

    # 构造转移矩阵（n_bins × n_bins）
    transition = np.zeros((n_bins, n_bins), dtype=np.float32)
    for t in range(len(bin_ids) - 1):
        transition[bin_ids[t], bin_ids[t + 1]] += 1

    # 逐行归一化，得到概率
    row_sums = transition.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transition /= row_sums

    # 构造 MTF：元素 (i, j) 表示从时间 i 所在的箱转移到时间 j 所在箱的概率。用高级索引进行向量化，与嵌套循环等价，但约快 100 倍。
    mtf = transition[np.ix_(bin_ids, bin_ids)]

    return mtf.astype(np.float32)


# %% [markdown]
# <a id="create-multi-channel-image-dataset"></a>
#
# ## 构建多通道图像数据集
#
# 对每个单特征序列，用 GASF 和 MTF 分别编码收益历史，再堆叠成一幅 2 通道图像。CNN 因此可以从角度结构（GASF）与转移动力学（MTF）两个互补视角观察数据。
#
# > **简化设置**：演示仅编码五日收益特征的历史。生产系统可为每个特征分别构造 GASF 和 MTF，再堆叠成 $(2 \times F)$ 通道图像。此处使用一个特征，以控制编码时间、专注于方法本身。


# %%
def create_image_dataset(X_sequences: np.ndarray, image_size: int) -> np.ndarray:
    # 中文说明
    # 将特征序列转换为堆叠 GAF 和 MTF 的图像张量。
    #
    # 对每个样本，取收益特征，分别计算 GASF 和 MTF，返回 (N, 2, H, W) 张量。
    #
    # 参数：
    #     X_sequences：形状为 (N, lookback, n_features) 的数组。
    #     image_size：目标图像尺寸（H = W = image_size）。
    #
    # 返回值：
    #     形状为 (N, 2, image_size, image_size) 的图像张量。
    """Convert feature sequences into stacked GAF + MTF image tensors.

    For each sample, takes the return feature and computes both GASF
    and MTF encodings, returning a (N, 2, H, W) tensor.

    Args:
        X_sequences: Array of shape (N, lookback, n_features)
        image_size: Target image dimension (H = W = image_size)

    Returns:
        Image tensor of shape (N, 2, image_size, image_size)
    """
    n_samples = X_sequences.shape[0]
    images = np.zeros((n_samples, 2, image_size, image_size), dtype=np.float32)

    for i in range(n_samples):
        series = X_sequences[i, :, 0]
        images[i, 0] = gramian_angular_field(series, image_size)
        images[i, 1] = markov_transition_field(series, image_size)

        if (i + 1) % 10000 == 0 or i == n_samples - 1:
            # 显示文字：已编码 `{i + 1:,}`/`{n_samples:,}` 个样本
            print(f"  Encoded {i + 1:,}/{n_samples:,} samples")

    return images


# %% [markdown]
# <a id="encode-training-validation-and-test-sets"></a>
#
# ## 对训练集、验证集和测试集进行编码

# %%
# 显示文字：正在编码训练图像……
print("Encoding training images...")
X_train_img = create_image_dataset(X_train, IMAGE_SIZE)
# 显示文字：训练图像：`{X_train_img.shape}`
print(f"Train images: {X_train_img.shape}")

# 显示文字：正在编码验证图像……
print("Encoding validation images...")
X_val_img = create_image_dataset(X_val, IMAGE_SIZE)
# 显示文字：验证图像：`{X_val_img.shape}`
print(f"Val images: {X_val_img.shape}")

# 显示文字：正在编码测试图像……
print("Encoding test images...")
X_test_img = create_image_dataset(X_test, IMAGE_SIZE)
# 显示文字：测试图像：`{X_test_img.shape}`
print(f"Test images: {X_test_img.shape}")

# %% [markdown]
# <a id="visualize-sample-encodings"></a>
#
# ## 查看样本编码图像
#
# 检查几个训练样本的 GASF 和 MTF 通道，确认编码确实产生视觉上可区分的图案。

# %%
fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)

for row in range(3):
    idx = row * 1000  # 从整个数据集分散选取样本
    if idx >= len(X_train_img):
        idx = row

    # 原始特征序列
    axes[row, 0].plot(X_train[idx, :, 0], linewidth=0.8)
    # 显示文字：样本 `{idx}`：原始序列
    # 显示文字：样本 `{idx}`
    axes[row, 0].set_title(f"Sample {idx}: Raw Series" if row == 0 else f"Sample {idx}")
    axes[row, 0].set_xlabel("Timestep")

    # GASF 通道
    im1 = axes[row, 1].imshow(X_train_img[idx, 0], cmap="RdBu_r", aspect="auto")
    axes[row, 1].set_title("GASF" if row == 0 else "")
    plt.colorbar(im1, ax=axes[row, 1], fraction=0.046)

    # MTF 通道
    im2 = axes[row, 2].imshow(X_train_img[idx, 1], cmap="YlOrRd", aspect="auto")
    axes[row, 2].set_title("MTF" if row == 0 else "")
    plt.colorbar(im2, ax=axes[row, 2], fraction=0.046)

# 显示文字：三个训练窗口：分别绘为序列、GASF 和 MTF
fig.suptitle("Three training windows, each as a series, a GASF and an MTF")
# 显示文字：三行三列的网格，每行对应一个训练窗口。左图按时间步画出窗口内的折线；中图显示 GASF 矩阵，使用从负一到正一的蓝红发散色阶；右图显示 MTF 矩阵，从零开始使用黄红色阶。两张矩阵均为方阵，重采样后的每个位置各占一行、一列，每张矩阵各有自己的色条。
show_with_alt(
    fig,
    "A three-by-three grid, one row per training window. The left panel of each row "
    "plots the window as a line against timestep; the middle shows its GASF matrix on "
    "a blue-to-red diverging scale from minus one to one; the right shows its MTF "
    "matrix on a yellow-to-red scale from zero. Both matrices are square with one row "
    "and column per resampled position, and each carries its own colour bar.",
)

# %% [markdown]
# <a id="cnn-architecture"></a>
#
# ## CNN 架构
#
# 依次经过三个卷积块（Conv2d $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool），再做自适应平均池化并连接线性回归头。架构刻意保持简单，以便区分图像编码的贡献与模型复杂度的影响。


# %%
class CNNBlock(nn.Module):
    # 中文说明
    # CNN 的基本模块：Conv2d → BatchNorm → ReLU → MaxPool。
    """Single CNN building block: Conv2d -> BatchNorm -> ReLU -> MaxPool."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


# %% [markdown]
# <a id="full-image-cnn"></a>
#
# ### 完整的图像 CNN
#
# 三个 CNN 块各将空间维度下采样 $2\times$，随后做自适应平均池化。不论输入图像尺寸如何，输出始终是定长向量。最终线性层之前采用 Dropout 进行正则化。


# %%
class ImageCNN(nn.Module):
    # 中文说明
    # 对经过 GAF+MTF 编码的时间序列图像做回归预测的 CNN。
    #
    # 架构：
    #     输入 (N, 2, H, W)
    #     → CNNBlock(2, 32)   → (N, 32, H/2, W/2)
    #     → CNNBlock(32, 64)  → (N, 64, H/4, W/4)
    #     → CNNBlock(64, 128) → (N, 128, H/8, W/8)
    #     → AdaptiveAvgPool2d(1, 1) → (N, 128)
    #     → Dropout → Linear → (N, 1)
    """CNN for regression on GAF+MTF encoded time series images.

    Architecture:
        Input (N, 2, H, W)
        -> CNNBlock(2, 32)   -> (N, 32, H/2, W/2)
        -> CNNBlock(32, 64)  -> (N, 64, H/4, W/4)
        -> CNNBlock(64, 128) -> (N, 128, H/8, W/8)
        -> AdaptiveAvgPool2d(1, 1) -> (N, 128)
        -> Dropout -> Linear -> (N, 1)
    """

    def __init__(self, n_channels: int = 2, dropout: float = 0.5):
        super().__init__()
        self.block1 = CNNBlock(n_channels, 32)
        self.block2 = CNNBlock(32, 64)
        self.block3 = CNNBlock(64, 128)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # 展平为 (N, 128)
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)  # 形状为 (N,)


# %% [markdown]
# <a id="train-the-image-cnn"></a>
#
# ## 训练图像 CNN

# %%
set_global_seeds(SEED)
model = ImageCNN(n_channels=2, dropout=DROPOUT).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
# 显示文字：ImageCNN 的参数数量：`{n_params:,}`
print(f"ImageCNN parameters: {n_params:,}")
# 显示文字：图像尺寸：`{IMAGE_SIZE}` × `{IMAGE_SIZE}`，通道数：2（GASF + MTF），来自 `{LOOKBACK}` 天窗口：`{('interpolated up' if IMAGE_SIZE > LOOKBACK else 'summarised down')}`
print(
    f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}, channels: 2 (GASF + MTF), "
    f"from a {LOOKBACK}-day window: {'interpolated up' if IMAGE_SIZE > LOOKBACK else 'summarised down'}"
)

history = train_model(model, X_train_img, y_train, X_val_img, y_val, EPOCHS, LR, BATCH_SIZE, DEVICE)

# %% [markdown]
# <a id="training-convergence"></a>
#
# ### 训练收敛情况
#
# 两条曲线有助于区分学习和记忆。只看训练曲线无法区分，因为两者都像是在进步。如果训练误差继续下降，验证曲线却持平或转而上升，说明 CNN 拟合了图像中无法延续到下一时段的模式。

# %%
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
epochs_axis = range(1, len(history["train_loss"]) + 1)
# 显示文字：训练集
ax.plot(epochs_axis, history["train_loss"], marker="o", color=COLORS["blue"], label="Train")
# 显示文字：验证集
ax.plot(epochs_axis, history["val_loss"], marker="o", color=COLORS["amber"], label="Validation")
ax.set_xlabel("Epoch")
# 显示文字：均方误差（MSE）损失
ax.set_ylabel("MSE loss")
ax.legend()
# 显示文字：各轮次的训练与验证误差
# 显示文字：GASF 与 MTF 通道，目标为 21 天远期收益
add_message_title(
    ax,
    "Training and validation error per epoch",
    subtitle="GASF and MTF channels, forward 21-day return target",
)
# 显示文字：折线图展示均方误差随训练轮次的变化，一条曲线对应训练集，另一条对应验证集，每个轮次均有标记。
show_with_alt(
    fig,
    "A line chart of mean squared error against epoch, with one line for the training "
    "set and one for the validation set, marked at each epoch.",
)

# %% [markdown]
# <a id="evaluate-on-test-set"></a>
#
# ## 在测试集上评估

# %%
model.eval()
with torch.no_grad():
    preds = []
    for i in range(0, len(X_test_img), INFER_BATCH_SIZE):
        X_test_t = torch.FloatTensor(X_test_img[i : i + INFER_BATCH_SIZE]).to(DEVICE)
        preds.append(model(X_test_t).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)

test_mse = np.mean((y_pred - y_test) ** 2)
cnn_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = cnn_ic["ic"]

# 显示文字：图像 CNN 测试结果：
print("\nImage CNN Test Results:")
print(f"  MSE: {test_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{test_ic:.4f}`
print(f"  Spearman IC: {test_ic:.4f}", end="")
# 显示文字：（`{cnn_ic['n_total']}` 个测试日期中有 `{cnn_ic['n_defined']}` 个可计算 IC）
print(f"  (defined on {cnn_ic['n_defined']} of {cnn_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge--pca-baseline"></a>
#
# ## 岭回归 + PCA 基准
#
# 将 2 通道图像展平为向量，用主成分分析（PCA）降维（100 个成分），再拟合岭回归。该比较用于检验，在相同的像素表示上，CNN 学到的空间结构是否超出线性模型能够提取的内容。

# %%
X_train_flat = X_train_img.reshape(len(X_train_img), -1)
X_test_flat = X_test_img.reshape(len(X_test_img), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

n_components = min(100, X_train_scaled.shape[1], X_train_scaled.shape[0])
pca = PCA(n_components=n_components, random_state=SEED)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_pca, y_train)
y_ridge_pred = ridge.predict(X_test_pca)

ridge_mse = np.mean((y_ridge_pred - y_test) ** 2)
ridge_ic_result = cross_sectional_ic_mean(y_test, y_ridge_pred, test_dates, test_symbols)
ridge_ic = ridge_ic_result["ic"]
zero_mse = float(np.mean(y_test**2))

# 显示文字：岭回归 + PCA（`{n_components}` 个主成分）基准：
print(f"\nRidge + PCA ({n_components} components) Baseline:")
print(f"  MSE: {ridge_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{ridge_ic:.4f}`
print(f"  Spearman IC: {ridge_ic:.4f}", end="")
# 显示文字：（`{ridge_ic_result['n_total']}` 个测试日期中有 `{ridge_ic_result['n_defined']}` 个可计算 IC）
print(f"  (defined on {ridge_ic_result['n_defined']} of {ridge_ic_result['n_total']} test dates)")

# %% [markdown]
# <a id="the-image-cnn-against-the-linear-baseline"></a>
#
# ## 图像 CNN 与线性基准的比较
#
# 两幅图回答两个不同的问题。左图考察每个日期的基金排序是否有用；右图考察模型预测的收益水平是否比预测零更接近实际。模型可能一项更好、另一项更差。两者都要报告，因为据预测行动时用的是排序，而拟合预测时最小化的是平方误差。
#
# 基准从*完全相同的像素*出发，先压缩到 `n_components` 个主成分，再线性映射到标签。保持编码一致使两者有可比性，但并未单独隔离卷积的影响。两条流程还在查看的输入数量、映射是否线性，以及拟合与施加惩罚的方式上有所不同。因此，图中比较的是基于同一编码的两条流程，无法单独测量卷积贡献了多少。
#
# 两种方法的柱高都无法说明编码本身是否值得。回答这个问题，还需要在原始窗口上拟合模型，本节较早的几篇笔记本提供了这样的参照。

# %%
model_names = ["Image CNN", "Ridge + PCA"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"Image CNN": COLORS["blue"], "Ridge + PCA": COLORS["slate"]}

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Mean cross-sectional Spearman IC", "MSE relative to zero-return forecast"),
)
for model_name, ic_value, mse_ratio in zip(model_names, ic_values, mse_ratios, strict=True):
    fig.add_trace(
        go.Bar(
            x=[model_name],
            y=[ic_value],
            name=model_name,
            marker_color=bar_palette[model_name],
            text=[f"{ic_value:.3f}"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[model_name],
            y=[mse_ratio],
            name=model_name,
            marker_color=bar_palette[model_name],
            text=[f"{mse_ratio:.2f}x"],
            # 标签放在柱内，因为点状参照线位于 1，将标签放在接近该水平的柱外时，参照线会从文字中间穿过。
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color=COLORS["bg_light"]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=1, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
# 显示文字：在相同像素上比较图像 CNN 与岭回归的排序和收益水平预测
fig.update_layout(
    title="The image CNN and ridge on the same pixels, ranked and levelled",
    height=480,
)
# 显示文字：Spearman 秩 IC
fig.update_yaxes(title_text="Spearman IC", row=1, col=1)
# 显示文字：MSE / 预测零收益时的 MSE
fig.update_yaxes(title_text="MSE / zero-return MSE", row=1, col=2)
# 显示文字：两幅柱形图，每个模型各占一根柱。左图显示模型的平均横截面 Spearman IC，以零线为参照。右图显示测试 MSE 为预测零时 MSE 的多少倍，点线标记一倍。
show_plotly_with_alt(
    fig,
    "Two bar panels, one bar per model. The left panel gives each model's mean "
    "cross-sectional Spearman IC against a line at zero; the right gives its test MSE "
    "as a multiple of the zero forecast's, against a dotted line at one.",
)

# %% [markdown]
# <a id="what-this-setup-can-and-cannot-be-asked"></a>
#
# ## 这套实验能回答什么问题？
#
# 这里的输入只有一个特征，`FEATURE_COLS` 中只有一列，而本节其他架构都读取八个特征。这并非留待修复的疏漏。只编码一个序列，才能直接观察它的 GASF 图像；八个序列则变成一摞图像，无法像单张图那样查看。这也意味着上图比较的是两种模型在刻意精简的表示上的表现。
#
# 样本上限采用与 `07_mamba_ssm` 相同的方法，因此两项评分都只覆盖打印出来的日期数，而非整个测试期。特征单一、日期受限，决定了本篇是编码方法的演示。若要评判 GAF 与 MTF 是否是有价值的表示，应看对所有特征进行编码并与直接建模序列的方法作比较的已发表实验。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **两种编码均在窗口内部归一化，因此丢失了尺度。** GASF 在取角度前按最小值与最大值将窗口缩放至 $[-1, 1]$；MTF 则仅依当前窗口计算分位箱。形状相同、波动率不同的两个窗口会产生相同图像，而标签是收益，被去掉的恰好就是收益的尺度。因此横截面排名只能来自形状差异。
# 2. **每个格子代表一对位置。** GASF 格子存放位置 $i$ 与 $j$ 所对应角度的函数值；MTF 格子存放序列在这两处所属分位箱之间的转移频率。图像卷积读取的是*位置对*的邻域，而一维卷积读取的是时间步的邻域，两者是不同的对象。
# 3. **重采样可能添加并非新观测的像素。** 先将窗口插值到 `IMAGE_SIZE` 网格，再编码。若 `IMAGE_SIZE` 大于 `LOOKBACK`，多出的行和列来自插值，图像大小超过其所含的信息量。把图像尺寸当作控制模型容量的手段之前，先比较这两个常量。
# 4. **编码是训练前必须逐样本支付的成本。** 程序逐窗口循环生成图像，并把它们全部实例化，消耗预处理时间和内存。直接将原始序列送入循环或注意力模型没有这部分开销。
# 5. **这项比较仅涉及同一编码上的两条流程。** 两个模型从相同图像出发，因此可比较，但差别不只在卷积。岭回归看到的是 `n_components` 个主成分而非全部像素，拟合的是线性映射，惩罚与求解方式也不同。把差距归因于其中任何单项，都超出了实验能说明的范围。编码本身是否值得是另一个问题，需要与在原始窗口上拟合的模型比较。
#
# **已知局限。** 仅一个特征、一次按时间切分、一个标签期限、一个随机种子，而且样本规模受编码成本限制。确定性 PyTorch 算法、固定的 cuBLAS 工作区和显式设置的 PCA 随机状态，使同一软件与 GPU 上重复运行可复现结果；换用其他环境时，末尾小数位可能有所不同。
#
# **下一篇**：`09_foundation_models` 不再在这个面板上训练，而是检验在其他时间序列上预训练的模型能为它带来什么。
