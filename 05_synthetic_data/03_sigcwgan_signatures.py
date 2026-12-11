# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="chapter-5-sig-wgan---signature-based-wasserstein-gans"></a>
#
# # 第 5 章：Sig-WGAN——基于路径签名的 Wasserstein GAN
#
# **第 5 章：合成数据生成**
# **对应小节**：第 5.5 节（用于金融时间序列的 GAN）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **需要 Docker**：本笔记本使用 `signatory` 和 `esig`。这两个包仅支持 x86，
# > 默认环境未包含它们。请使用以下命令运行：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本笔记本实现了**无条件 Sig-Wasserstein GAN**，即 Sig-CWGAN（Ni et al., Mathematical Finance 2024）的核心。它以**路径签名**为基础，使用有理论依据的距离度量来比较时间序列分布。我们构建并训练无条件模型。对于条件扩展 P(future | past)，这里只介绍其原理，不提供实现。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 使用 `signatory` 库将金融时间序列转换为路径签名
# - 实现通过匹配期望签名来训练的（无条件）Sig-Wasserstein GAN
# - 使用基于期望签名的 Sig-W1 作为训练目标，替代需要训练的判别器
# - **理解条件 Sig-CWGAN 如何扩展这一方法**：用蒙特卡洛方法估计期望签名，并以此构造目标函数（这是论文的核心思想，本笔记本介绍条件生成的做法，但不实现它）
# - 使用基于签名的指标和 TSTR 评估生成数据的保真度
#
# <a id="cross-references"></a>
#
# ## 相关内容
#
# - **上游**：ETF 资产池加载器（`data`）
# - **下游**：用于情景分析的条件生成
# - **书中对应内容**：第 5.5 节讨论基于签名的方法
#
# ---
#
# <a id="the-evolution-from-timegan"></a>
#
# ## 从 TimeGAN 到 Sig-CWGAN
#
# TimeGAN（2019）引入了嵌入空间和逐时间步监督。但它的判别器仍使用二分类器区分真实样本与生成样本，无法为生成器训练提供平滑的梯度场。
#
# Sig-CWGAN（2020→2024）引入了两项创新：
#
# 1. **签名距离**：用**期望签名**刻画时间序列分布，取代需要训练的判别器。签名是一组通用特征，可以唯一确定路径空间上的概率测度。
#
# 2. **条件 W1 度量**（论文的完整方法）：学习条件分布 P(future | past)，而非无条件分布。这对金融应用更有用（已知昨天发生了什么，明天可能发生什么？）。本笔记本实现了无条件 Sig-W1 这一核心部分。这里介绍条件度量，将其实现留作扩展。
#
# <a id="what-are-path-signatures"></a>
#
# ## 什么是路径签名？
#
# 路径签名是由迭代积分构成的无穷级数，它可以在不区分重参数化的意义下完整刻画路径：
#
# ```
# Sig(X)_t = (1, ∫dX_s, ∫∫dX_s⊗dX_u, ∫∫∫dX_s⊗dX_u⊗dX_v, ...)
# ```
#
# **主要性质**：
# - **唯一性**：在较弱的条件下，期望签名 E[Sig(X)] 唯一确定随机过程 X 的分布
# - **通用性**：路径上的任意连续函数都可以用签名的线性函数逼近
# - **可计算性**：截断签名在计算上是可行的
#
# <a id="architecture-overview"></a>
#
# ## 架构概览
#
# Sig-CWGAN 由三个主要部分组成：
# 1. **路径增强**：将原始收益率转换为可用于计算签名的路径
# 2. **签名计算**：计算截断路径签名
# 3. **AR-FNN 生成器**：以历史数据为条件的自回归前馈网络
#
# 完整架构图见 `figures/figure_5_10_sigcwgan_architecture.png`。
#
# **核心思想**：损失根据**期望签名**计算，而非根据单个样本的签名计算。对于每条给定的历史路径，我们用不同的噪声生成 m 条未来路径，分别计算签名，取平均后再与目标比较。这就是 Sig-CWGAN 的核心算法。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - **论文**：Ni, H., Szpruch, L., Wiese, M., Liao, S., & Xiao, B. (2024).
#   《用于条件时间序列生成的 Sig-Wasserstein GAN》（Sig-Wasserstein GANs for Conditional Time Series Generation.）
#   Mathematical Finance, 34(4), 1179-1227.
#   https://onlinelibrary.wiley.com/doi/full/10.1111/mafi.12423
# - **ArXiv（2020）**：https://arxiv.org/abs/2006.05421
# - **代码**：https://github.com/SigCGANs/Conditional-Sig-Wasserstein-GANs
#
# ---
#
# <a id="paper-exact-data-source"></a>
#
# ## 与论文完全一致的数据
#
# **本笔记本现在使用与论文完全相同的数据**：
# - **来源**：标普 500 指数每日收盘价
# - **收益率**：对数收益率，计算公式为 `log(close_t) - log(close_{t-1})`
# - **期间**：2005-01-01 至 2020-06-01（论文的样本期间）
# - **单一资产**：论文仅使用 `.SPX`（未使用多种资产）
#
# 原论文使用的 Oxford MAN Realized Library（现已停用）提供了相同的标普 500 指数价格，本笔记本通过 `load_sp500_index()` 加载这些价格。
#
# <a id="warning-signature-dimension-scaling"></a>
#
# ## 警告：签名维数的增长速度
#
# 签名维数按 O(d^depth) 增长，其中 d = 增强后的特征数。
#
# | 资产数 | 增强后 | 深度为 4 时的签名维数 | 可行性 |
# |--------|---------------------|-----------------|-------------|
# | 1      | 5 个特征          | 780 维        | [OK] 快速      |
# | 2      | 7 个特征          | 2,800 维      | [OK] 可行  |
# | 5      | 13 个特征         | 30,940 维     | 警告：较慢     |
# | 10     | 23 个特征         | 303,600 维    | [失败] 内存不足       |
#
# **本笔记本使用 1 种资产（标普 500 指数），与论文完全一致。**

# %%
# 中文说明
# Sig-CWGAN——用于生成时间序列的、基于路径签名的条件 Wasserstein GAN。
"""Sig-CWGAN — Signature-based conditional Wasserstein GAN for time series generation."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim

# %% [markdown]
# <a id="sig-cwgan-architecture"></a>
#
# ## Sig-CWGAN 架构
#
# 该架构使用路径签名构造解析判别器，以具有数学依据的距离度量取代需要训练的神经网络。
# %%
from IPython.display import Image, display
from plotly.subplots import make_subplots
from scipy import stats
from tqdm import tqdm

from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "sigcwgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "sigcwgan_architecture.jpeg", width=800))

# 用于持久化保存模型的检查点路径
CHECKPOINT_PATH = get_output_dir(5, "sigcwgan") / "checkpoints" / "sigcwgan_model.pt"

# %% tags=["parameters"]
N_LAGS = 16  # 路径长度（论文中为 16）
SIG_DEPTH = 4  # 签名截断深度（论文中为 4）
LSTM_HIDDEN_DIM = 50  # LSTM 隐藏状态维数
LSTM_N_LAYERS = 2  # LSTM 层数
TOTAL_STEPS = 2500  # 梯度更新步数（论文中为 2500）
BATCH_SIZE = 2000  # 批大小（论文中为 2000）
MC_SAMPLES_TRAIN = 16  # 训练时的蒙特卡洛样本数
MC_SAMPLES_EVAL = 500  # 评估时的蒙特卡洛样本数
RETRAIN = False  # 设为 True 时，即使已有检查点也会强制重新训练
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# 训练时，autograd 需要能对路径签名的计算过程求导。`signatory` 提供 GPU 加速的可微签名计算。安装前必须已有 torch，然后运行 `pip install --no-build-isolation signatory`。

# %%
import signatory


# %%
def compute_signature_gpu(paths: torch.Tensor, depth: int) -> torch.Tensor:
    # 中文说明
    # 在 GPU 上计算签名（可微）。
    """Compute signatures on GPU (differentiable)."""
    return signatory.signature(paths, depth)


# %%
def compute_signature_np(path: np.ndarray, depth: int) -> np.ndarray:
    # 中文说明
    # 计算单条路径的签名（numpy）。
    """Compute signature of a single path (numpy)."""
    path_tensor = torch.tensor(path, dtype=torch.float32).unsqueeze(0)
    sig = signatory.signature(path_tensor, depth)
    return sig.squeeze(0).numpy()


# %% [markdown]
# <a id="configuration-ni-et-al-mathematical-finance-2024"></a>
#
# ### 配置（Ni et al., Mathematical Finance 2024）
#
# 配置完全遵循原论文：
# - `configs/STOCKS/SigWGAN.json` 给出了具体设置
# - LSTMGenerator 以布朗运动噪声为输入
# - 增强步骤：Scale(2, dim=0) &rarr; AddTime &rarr; LeadLag &rarr; VisiTrans("I")
# - 对各阶签名做阶乘归一化
# - batch_size=2000, depth=4, lr=1e-3, n_gradient_steps=2500
#
# **数据来源**：标普 500 指数每日收盘价（与 Oxford MAN 的数据一致）。论文使用单一资产（.SPX）的收盘价对数收益率，样本期间为 2005-01-01 至 2020-06-01。
#
# 签名维数按 $O(d^{\text{depth}})$ 增长，其中 $d$ 为特征数。采用 depth=4 并配合相应的增强步骤，即与论文的方法一致。

# %% [markdown]
# `PAPER_REFERENCE` 保存了 Ni et al.（2024）在其标普 500 对数收益率样本上报告的数值。本笔记本将这些数值与本次运行的结果并列输出，方便直接比较，无须仅凭文字说明判断。

# %%
PAPER_REFERENCE = {"sig_w1": 2.76, "tstr_ratio": 1.0}

# 进度条写入 stderr，而 papermill 会记录每次刷新，因此默认关闭进度条。训练循环会以相同的间隔向 stdout 输出损失值。在交互式会话中可设为 True，以查看长时间训练的进度。
PROGRESS_BARS = False

# 高斯增量的标准差。按照论文的实现，将这些增量累加即可得到生成器的布朗运动输入路径。
BROWNIAN_NOISE_SCALE = 0.1

CONFIG = {
    # 数据与论文完全一致：单一资产（标普 500 指数）的对数收益率
    "data_source": "sp500",  # 使用随附的标普 500 指数数据
    "start_date": "2005-01-01",  # 论文样本的起始日期
    "end_date": "2020-06-01",  # 论文样本的结束日期（用于训练）
    "holdout_start": "2018-01-01",  # 本笔记本用于 TSTR 评估的留出集起始日期
    # 论文使用 n_lags=16 设置路径长度
    "n_lags": N_LAGS,
    # 签名：论文使用深度 4
    "sig_depth": SIG_DEPTH,
    # 架构：论文使用 LSTM 生成器
    "lstm_hidden_dim": LSTM_HIDDEN_DIM,
    "lstm_n_layers": LSTM_N_LAYERS,
    "noise_dim": 1,  # 单一资产（论文约定：noise_dim = input_dim）
    # 训练设置与论文完全一致
    "total_steps": TOTAL_STEPS,
    "batch_size": BATCH_SIZE,
    "learning_rate": 1e-3,  # 论文使用 1e-3（不是 1e-2）
    "lr_scheduler_step": 128,  # 论文使用 StepLR(128, 0.95)
    "lr_scheduler_gamma": 0.95,
    # 增强步骤（来自 configs/STOCKS/SigWGAN.json）
    "scale_factor": 2.0,
    "scale_dim": 0,
    # 计算期望签名的蒙特卡洛样本数（条件版本）
    "mc_samples_train": MC_SAMPLES_TRAIN,
    "mc_samples_eval": MC_SAMPLES_EVAL,
    # 阶乘归一化（关键设置，论文采用此方法）
    "normalise_sig": True,
}

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：当前使用的设备：`{device}`
print(f"Using device: {device}")

# %% [markdown]
# <a id="data-integrity-and-tstr-methodology"></a>
#
# ## 数据完整性与 TSTR 评估方法
#
# **关键**：本笔记本将数据合理划分为训练集和留出集，以便无偏地评估在合成数据上训练、在真实数据上测试（TSTR）的效果。
#
# <a id="normalization-preserving-sign-critical"></a>
#
# ### 归一化：保留正负号（关键）
#
# **重要**：我们使用 z-score 标准化（均值为 0，标准差为 1），而不使用将数据映射到 [0,1] 的 MinMax 归一化。
#
# 为什么？路径签名用到了累加和。如果将收益率映射到 [0,1]，每个坐标都会单调递增，路径只能“向上走”。这会破坏收益率的正负号结构，而这一结构对于得到有意义的金融路径和签名至关重要。
#
# ```
# WRONG:  returns ∈ [0,1] → cumsum always increases → no "down" moves
# RIGHT:  returns ∈ ℝ (centered) → cumsum goes up and down → realistic paths
# ```
#
# <!-- ml4t-zh-fence:4652d794a977faa8 -->
# **围栏内容（中文对照）**
#
# ```text
# 错误做法： 收益率 ∈ [0,1] → 累积和只会上升或持平 → 没有向下的变动
# 正确做法： 收益率 ∈ ℝ（已中心化） → 累积和有升有降 → 得到更符合实际的路径
# ```
# <!-- /ml4t-zh-fence -->

# %% [markdown]
# <a id="1-load-financial-data"></a>
#
# ## 1. 加载金融数据
#
# **与论文完全一致的数据**：标普 500 指数每日收盘价
#
# 论文使用的 Oxford MAN Realized Library 曾提供标普 500 指数价格，现已停用。我们使用与之等价的随附标普 500 数据。
#
# **与先前实现的主要区别**：
# - **之前**：ETF 的百分比收益率（SPY、QQQ）
# - **现在**：标普 500 指数的对数收益率（单一资产，与论文完全一致）


# %%
def load_sp500_log_returns(
    start_date: str, end_date: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 加载标普 500 指数的对数收益率（与论文完全一致）。
    #
    # 论文使用的公式为：log(close_t) - log(close_{t-1})
    # 而非百分比收益率公式：(close_t - close_{t-1}) / close_{t-1}
    #
    # 收益率较小时，两者几乎相同，但对数收益率具有更好的性质（跨期可加，且具有对称性）。
    #
    # 参数：
    #     start_date：起始日期（YYYY-MM-DD）
    #     end_date：结束日期（YYYY-MM-DD），设为 None 则取全部数据
    #
    # 返回值：
    #     元组 (log_returns, timestamps)，其中：
    #     - log_returns：形状为 (n_days, 1) 的 np.ndarray
    #     - timestamps：由 datetime64 时间戳组成的 np.ndarray
    """
    Load S&P 500 index LOG returns (PAPER-EXACT).

    The paper uses: log(close_t) - log(close_{t-1})
    NOT percent returns: (close_t - close_{t-1}) / close_{t-1}

    For small returns these are nearly identical, but log returns have
    nicer properties (additive over time, symmetric).

    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD), or None for all data

    Returns:
        Tuple of (log_returns, timestamps) where:
        - log_returns: np.ndarray of shape (n_days, 1)
        - timestamps: np.ndarray of datetime64 timestamps
    """
    from data import load_sp500_index

    df = load_sp500_index()

    start_dt = pl.lit(start_date).str.to_date()
    df = df.filter(pl.col("timestamp") >= start_dt)

    if end_date is not None:
        end_dt = pl.lit(end_date).str.to_date()
        df = df.filter(pl.col("timestamp") <= end_dt)

    df = df.sort("timestamp")

    # 计算对数收益率（与论文完全一致）
    # log(close_t) - log(close_{t-1}) = log(close_t / close_{t-1})
    df = df.with_columns(pl.col("close").log().diff().alias("log_return")).drop_nulls()

    timestamps = df.select("timestamp").to_numpy().flatten()
    log_returns = df.select("log_return").to_numpy().astype(np.float32)

    # 显示文字：已加载 `{len(log_returns)}` 天的标普 500 指数对数收益率
    print(f"Loaded {len(log_returns)} days of S&P 500 LOG returns")
    # 显示文字：日期范围：`{timestamps[0]}` 至 `{timestamps[-1]}`
    print(f"Date range: {timestamps[0]} to {timestamps[-1]}")
    # 显示文字：收益率类型：对数收益率（与论文完全一致）
    print("Return type: LOG returns (paper-exact)")

    return log_returns, timestamps


all_returns, all_timestamps = load_sp500_log_returns(CONFIG["start_date"], CONFIG.get("end_date"))
n_total_days, n_assets = all_returns.shape
# 显示文字：数据形状：`{all_returns.shape}`（天数，资产数）
print(f"Data shape: {all_returns.shape} (days, assets)")
# 显示文字：资产数：`{n_assets}`（论文使用 1 种资产，即标普 500 指数）
print(f"Number of assets: {n_assets} (paper uses 1 = S&P 500 only)")

# 关键：以 holdout_start 指定的日期为界划分数据
holdout_dt = np.datetime64(CONFIG["holdout_start"])
train_mask = all_timestamps < holdout_dt

returns_train_raw = all_returns[train_mask]
holdout_returns_raw = all_returns[~train_mask]
train_timestamps = all_timestamps[train_mask]
holdout_timestamps = all_timestamps[~train_mask]
n_days = len(returns_train_raw)

# 显示文字：TSTR 数据划分（按时间划分，以 holdout_start 为界）：
print("\nTSTR Data Split (temporal at holdout_start):")
# 显示文字：训练集：  `{len(returns_train_raw):,}` 天（`{train_timestamps[0]}` 至 `{train_timestamps[-1]}`）
print(
    f"  Training:  {len(returns_train_raw):,} days ({train_timestamps[0]} to {train_timestamps[-1]})"
)
# 显示文字：留出集：   `{len(holdout_returns_raw):,}` 天（`{holdout_timestamps[0]}` 至 `{holdout_timestamps[-1]}`）
print(
    f"  Holdout:   {len(holdout_returns_raw):,} days ({holdout_timestamps[0]} to {holdout_timestamps[-1]})"
)
# 显示文字：论文参考期间：2005-01-01 至 2020-06-01（~3,800 天）
print("\nPaper reference period: 2005-01-01 to 2020-06-01 (~3,800 days)")

# 这里刻意保留原始对数收益率，不做 z-score 标准化。论文使用未经变换的序列，正是因为其数值较小，签名值才能保持在论文所报告的 Sig-W1 数值对应的尺度上。
returns = returns_train_raw
holdout_returns = holdout_returns_raw

# 保存统计量以供参考（但不进行归一化）
train_mean = returns_train_raw.mean(axis=0)
train_std = returns_train_raw.std(axis=0)

# 显示文字：使用原始对数收益率（与论文完全一致，不进行归一化）：
print("\nUsing RAW log returns (paper-exact, no normalization):")
# 显示文字：均值：`{train_mean[0]:.6f}`
print(f"  Mean: {train_mean[0]:.6f}")
print(f"  Std: {train_std[0]:.6f}")
print(f"  Range: [{returns.min():.6f}, {returns.max():.6f}]")
# 显示文字：注意：论文使用原始对数收益率，使签名的数值保持较小
print("  NOTE: Paper uses raw log returns to keep signature magnitudes small")

# 输出时保留原始尺度
returns_original = returns_train_raw
holdout_returns_original = holdout_returns_raw

# %% [markdown]
# <a id="2-path-augmentation-and-signature-computation"></a>
#
# ## 2. 路径增强与签名计算
#
# 计算签名前，需要对原始收益率路径进行**增强**。
#
# **论文的处理流程**（configs/STOCKS/SigWGAN.json）：
# 1. **Scale(2, dim=0)**：将第一个维度的值乘以 2
# 2. **AddTime**：在各坐标之前加入取值范围为 [0,1] 的时间坐标
# 3. **LeadLag**：通过超前-滞后变换恢复二次变差
# 4. **VisiTrans("I")**：I 型可见性变换（增加 2 行 + 1 列）
#
# **关键**：先前的实现使用 cumsum_concat + lag_added，这与论文的做法不同。论文中的增强步骤是专门为基于签名的损失函数设计的。
#
# 采用上述增强步骤，并将签名深度设为 4，即与论文的方法一致。


# %%
def scale_transform(path: np.ndarray, scale: float = 2.0, dim: int = 0) -> np.ndarray:
    # 中文说明
    # 缩放路径的指定维度。
    #
    # 论文配置：{"name": "Scale", "scale": 2, "dim": 0}
    #
    # 参数：
    #     path：形状为 (seq_len, d) 或 (batch, seq_len, d)
    #     scale：缩放因子
    #     dim：要缩放的维度（0 = 第一种资产）
    #
    # 返回值：
    #     缩放后的路径，形状不变
    """
    Scale a specific dimension of the path.

    Paper config: {"name": "Scale", "scale": 2, "dim": 0}

    Args:
        path: Shape (seq_len, d) or (batch, seq_len, d)
        scale: Scaling factor
        dim: Dimension to scale (0 = first asset)

    Returns:
        Scaled path with same shape
    """
    result = path.copy()
    result[..., dim] = scale * result[..., dim]
    return result


# %%
def add_time_transform(path: np.ndarray) -> np.ndarray:
    # 中文说明
    # 将取值范围为 [0,1] 的时间坐标添加为路径的首个坐标。
    #
    # 论文配置：{"name": "AddTime"}
    #
    # 这样，签名就显式包含了时间信息，既能捕捉路径形状，也能捕捉变化速率。
    #
    # 参数：
    #     path：形状为 (seq_len, d)
    #
    # 返回值：
    #     形状为 (seq_len, d+1) 的路径，第一个坐标为时间
    """
    Prepend time coordinate [0,1] to the path.

    Paper config: {"name": "AddTime"}

    This makes time explicit in the signature, allowing it to capture
    the rate of change, not just the path shape.

    Args:
        path: Shape (seq_len, d)

    Returns:
        Shape (seq_len, d+1) with time as first coordinate
    """
    seq_len = path.shape[0]
    time = np.linspace(0, 1, seq_len).reshape(-1, 1).astype(path.dtype)
    return np.concatenate([time, path], axis=-1)


# %% [markdown]
# <a id="lead-lag-transform"></a>
#
# ### 超前-滞后变换
#
# 超前-滞后变换将同一路径的两份副本错位拼接，从离散观测中恢复二次变差。这一步至关重要，因为离散采样会丢失签名所需的连续路径信息。


# %%
def lead_lag_transform(path: np.ndarray) -> np.ndarray:
    # 中文说明
    # 应用超前-滞后变换（论文版本）。
    #
    # 论文配置：{"name": "LeadLag"}
    #
    # 这一步对签名至关重要，因为它能恢复在离散近似中原本会丢失的二次变差信息。
    #
    # 实现来自 lib/augmentations.py：
    #     x_rep = repeat_interleave(x, repeats=2, dim=1)
    #     x_ll = cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)
    #
    # 参数：
    #     path：形状为 (seq_len, d)
    #
    # 返回值：
    #     形状为 (2 * seq_len - 1, 2 * d) 的路径
    """
    Apply lead-lag transformation (PAPER VERSION).

    Paper config: {"name": "LeadLag"}

    This is crucial for signatures because it recovers quadratic variation
    information that would otherwise be lost in discrete approximations.

    Implementation from lib/augmentations.py:
        x_rep = repeat_interleave(x, repeats=2, dim=1)
        x_ll = cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)

    Args:
        path: Shape (seq_len, d)

    Returns:
        Shape (2 * seq_len - 1, 2 * d)
    """
    # 论文的实现：让每个点连续出现两次，再将错位后的序列拼接成超前-滞后对
    seq_len, d = path.shape

    # 沿序列维度让每个点连续出现两次
    x_rep = np.repeat(path, 2, axis=0)  # (2*seq_len, d)

    # 构造超前-滞后对：[x_rep[:-1], x_rep[1:]]
    x_ll = np.concatenate([x_rep[:-1], x_rep[1:]], axis=1)  # (2*seq_len-1, 2*d)

    return x_ll


# %% [markdown]
# <a id="visibility-transform"></a>
#
# ### 可见性变换
#
# I 型可见性变换添加边界行和一列可见性标记，确保各签名项能正确处理路径的初始状态。


# %%
def visibility_transform_I(path: np.ndarray) -> np.ndarray:
    # 中文说明
    # I 型可见性变换（论文版本）。
    #
    # 论文配置：{"name": "VisiTrans", "type": "I"}
    #
    # 实现来自 lib/augmentations.py：
    #     - 在开头添加 2 行（全零行、首行的副本）
    #     - 添加 1 列（可见性标记：0,0,1,1,1,...,1）
    #
    # 参数：
    #     path：形状为 (seq_len, d)
    #
    # 返回值：
    #     形状为 (seq_len + 2, d + 1) 的路径
    """
    I-visibility transform (PAPER VERSION).

    Paper config: {"name": "VisiTrans", "type": "I"}

    Implementation from lib/augmentations.py:
        - Adds 2 rows at start (zeros, copy of first row)
        - Adds 1 column (visibility marker: 0,0,1,1,1,...,1)

    Args:
        path: Shape (seq_len, d)

    Returns:
        Shape (seq_len + 2, d + 1)
    """
    seq_len, d = path.shape

    # 第 0 行：全零
    # 第 1 行：原第 0 行的副本
    # 第 2 行及以后：原始路径
    init_zeros = np.zeros((1, d), dtype=path.dtype)
    init_copy = path[:1, :]  # 原始路径的首行
    main_path = np.concatenate([init_zeros, init_copy, path], axis=0)  # (seq_len+2, d)

    # 新增列：可见性标记 [0, 0, 1, 1, 1, ..., 1]
    new_col = np.concatenate([np.zeros(2), np.ones(seq_len)]).reshape(-1, 1).astype(path.dtype)

    return np.concatenate([main_path, new_col], axis=1)  # (seq_len+2, d+1)


# %%
def cumulative_sum_transform(path: np.ndarray) -> np.ndarray:
    # 中文说明
    # 对收益率逐期累加，得到对数价格路径。
    #
    # 注意：论文的 STOCKS 配置未使用此变换。
    # 保留此变换是为了向后兼容，它不属于论文的处理流程。
    """
    Convert returns to cumulative sum (log-price path).

    NOTE: This is NOT used in the paper's STOCKS config.
    Kept for backwards compatibility but not part of the paper pipeline.
    """
    return np.cumsum(path, axis=0)


# %% [markdown]
# <a id="paper-augmentation-pipeline"></a>
#
# ### 论文的路径增强流程
#
# `configs/STOCKS/SigWGAN.json` 中的完整流程如下：
# Scale(2, dim=0) → AddTime → LeadLag → VisiTrans("I")。
# 要复现论文结果，务必按此顺序执行。


# %%
def augment_path_paper(path: np.ndarray, config: dict) -> np.ndarray:
    # 中文说明
    # 应用与论文完全一致的路径增强流程。
    #
    # 流程来自 configs/STOCKS/SigWGAN.json：
    # 1. Scale(2, dim=0)
    # 2. AddTime
    # 3. LeadLag
    # 4. VisiTrans("I")
    #
    # 参数：
    #     path：原始收益率或价格，形状为 (seq_len, d)
    #     config：包含 scale_factor 和 scale_dim 的配置字典
    #
    # 返回值：
    #     可直接用于计算签名的增强路径
    """
    Apply PAPER-EXACT augmentation pipeline.

    Pipeline from configs/STOCKS/SigWGAN.json:
    1. Scale(2, dim=0)
    2. AddTime
    3. LeadLag
    4. VisiTrans("I")

    Args:
        path: Shape (seq_len, d) - raw returns or prices
        config: Configuration dict with scale_factor, scale_dim

    Returns:
        Augmented path ready for signature computation
    """
    result = path.copy()

    # 步骤 1：Scale(2, dim=0)——将第一个维度的值乘以 2
    result = scale_transform(result, scale=config["scale_factor"], dim=config["scale_dim"])

    # 步骤 2：AddTime——在首位添加时间坐标
    result = add_time_transform(result)

    # 步骤 3：LeadLag——超前-滞后变换
    result = lead_lag_transform(result)

    # 步骤 4：VisiTrans("I")——I 型可见性变换
    result = visibility_transform_I(result)

    return result


# %% [markdown]
# <a id="signature-dimension-helpers"></a>
#
# ### 计算签名维数的辅助函数
#
# 路径维数和签名维数随增强步骤数量和签名深度呈指数增长。这些辅助函数计算确切的维数，以供核验。


# %%
def compute_path_dim_paper(input_dim: int) -> int:
    # 中文说明
    # 计算按论文方法增强后的路径维数。
    #
    # Scale(2, dim=0): d → d（不变）
    # AddTime: d → d+1
    # LeadLag: d+1 → 2*(d+1)
    # VisiTrans("I"): 2*(d+1) → 2*(d+1)+1
    #
    # 最终结果：d → 2*(d+1)+1 = 2d+3
    """
    Compute path dimension after paper augmentations.

    Scale(2, dim=0): d → d (no change)
    AddTime: d → d+1
    LeadLag: d+1 → 2*(d+1)
    VisiTrans("I"): 2*(d+1) → 2*(d+1)+1

    Total: d → 2*(d+1)+1 = 2d+3
    """
    d = input_dim
    d = d + 1  # AddTime
    d = d * 2  # LeadLag
    d = d + 1  # VisiTrans 增加 1 列
    return d


# %%
def compute_sig_dim_paper(input_dim: int, depth: int) -> int:
    # 中文说明
    # 计算按论文方法增强后的签名维数。
    #
    # 签名维数 = sum_{k=1}^{depth} path_dim^k
    """
    Compute signature dimension after paper augmentations.

    Signature dimension = sum_{k=1}^{depth} path_dim^k
    """
    path_dim = compute_path_dim_paper(input_dim)
    return sum(path_dim**k for k in range(1, depth + 1))


# %% [markdown]
# <a id="factorial-normalized-signatures"></a>
#
# ### 经过阶乘归一化的签名
#
# 未经归一化时，第 $k$ 阶签名的量级为 $O(1/k!)$，因此高阶项对损失几乎没有影响。论文将各阶签名分别乘以 $k!$，使各阶的量级相近。


# %%
def compute_signature_with_factorial_norm(
    path: np.ndarray, depth: int, normalise: bool = True
) -> np.ndarray:
    # 中文说明
    # 采用阶乘归一化计算签名（论文方法）。
    #
    # 来自 lib/trainers/sig_wgan.py：
    #     for i in range(depth):
    #         expected_signature[count:count + dim**(i+1)] *= math.factorial(i+1)
    #
    # 按以下方式缩放，使各阶签名的量级相近：
    # - 第 1 阶各项 × 1!
    # - 第 2 阶各项 × 2!
    # - 第 3 阶各项 × 3!
    # - 第 4 阶各项 × 4!
    #
    # 若不做这种缩放，由于迭代积分的结构，高阶项的数值会小得多，导致训练不稳定。
    #
    # 参数：
    #     path：增强后的路径，形状为 (seq_len, d)
    #     depth：签名截断深度
    #     normalise：是否进行阶乘归一化（论文中为 True）
    #
    # 返回值：
    #     签名向量（可能已经归一化）
    """
    Compute signature WITH FACTORIAL NORMALIZATION (paper method).

    From lib/trainers/sig_wgan.py:
        for i in range(depth):
            expected_signature[count:count + dim**(i+1)] *= math.factorial(i+1)

    This rescales signature levels to comparable magnitudes:
    - Level 1 terms × 1!
    - Level 2 terms × 2!
    - Level 3 terms × 3!
    - Level 4 terms × 4!

    Without this, higher-level terms have much smaller magnitudes due to
    the iterated integral structure, causing training instability.

    Args:
        path: Augmented path, shape (seq_len, d)
        depth: Signature truncation depth
        normalise: Whether to apply factorial normalization (paper: True)

    Returns:
        Signature vector (possibly normalized)
    """
    sig = compute_signature_np(path, depth)

    if normalise:
        dim = path.shape[-1]  # 增强后的路径维数
        count = 0
        for level in range(depth):
            level_size = dim ** (level + 1)
            # 将第 (i+1) 阶的各项乘以 (i+1)!
            sig[count : count + level_size] *= math.factorial(level + 1)
            count += level_size

    return sig


# %% [markdown]
# <a id="augment-and-compute-signature"></a>
#
# ### 增强路径并计算签名
#
# 这一便捷函数将完整的路径增强流程与采用阶乘归一化的签名计算结合起来。


# %%
def augment_and_signature_paper(
    path: np.ndarray, depth: int, config: dict, normalise: bool = True
) -> np.ndarray:
    # 中文说明
    # 论文的完整流程：增强路径，再采用阶乘归一化计算签名。
    #
    # 参数：
    #     path：原始路径，形状为 (seq_len, d)
    #     depth：签名截断深度
    #     config：配置字典
    #     normalise：是否进行阶乘归一化
    #
    # 返回值：
    #     签名向量
    """
    Full paper pipeline: augment + compute signature with factorial normalization.

    Args:
        path: Raw path, shape (seq_len, d)
        depth: Signature truncation depth
        config: Configuration dict
        normalise: Whether to apply factorial normalization

    Returns:
        Signature vector
    """
    augmented = augment_path_paper(path, config)
    return compute_signature_with_factorial_norm(augmented, depth, normalise=normalise)


# %% [markdown]
# <a id="verify-augmentation-pipeline"></a>
#
# ### 验证路径增强流程
#
# 确认计算所得的维数与实际输出的签名维数一致。

# %%
# 显示文字：=== 与论文完全一致的签名设置 ===
print("\n=== Paper-Exact Signature Specification ===")
# 显示文字：流程：Scale(2, dim=0) → AddTime → LeadLag → VisiTrans('I')
print("Pipeline: Scale(2, dim=0) → AddTime → LeadLag → VisiTrans('I')")
# 显示文字：输入维数：`{n_assets}`
print(f"Input dimension: {n_assets}")
path_dim = compute_path_dim_paper(n_assets)
sig_dim = compute_sig_dim_paper(n_assets, CONFIG["sig_depth"])
# 显示文字：增强后的路径维数：`{path_dim}`
print(f"Path dimension after augmentations: {path_dim}")
# 显示文字：签名维数（深度=`{CONFIG['sig_depth']}`）：`{sig_dim}`
print(f"Signature dimension (depth={CONFIG['sig_depth']}): {sig_dim}")
# 显示文字：阶乘归一化：`{CONFIG['normalise_sig']}`
print(f"Factorial normalization: {CONFIG['normalise_sig']}")

# 测试签名计算
test_path = returns[: CONFIG["n_lags"]]
test_augmented = augment_path_paper(test_path, CONFIG)
test_sig = compute_signature_with_factorial_norm(
    test_augmented, CONFIG["sig_depth"], normalise=CONFIG["normalise_sig"]
)

# 显示文字：测试路径的形状：`{test_path.shape}`
print(f"\nTest path shape: {test_path.shape}")
# 显示文字：增强后路径的形状：`{test_augmented.shape}`
print(f"Augmented path shape: {test_augmented.shape}")
# 显示文字：签名维数：`{len(test_sig)}`
print(f"Signature dimension: {len(test_sig)}")
# 显示文字：预期的签名维数：`{sig_dim}`
print(f"Expected signature dimension: {sig_dim}")

# 核验维数是否一致
assert len(test_sig) == sig_dim, f"Signature dim {len(test_sig)} != expected {sig_dim}"
# 显示文字：[OK] 签名维数已通过核验
print("[OK] Signature dimensions verified")

# %% [markdown]
# <a id="3-create-training-dataset"></a>
#
# ## 3. 创建训练数据集
#
# **论文方法**：论文训练的是无条件生成模型，目标是匹配完整路径的分布，不以历史数据为条件。
#
# 我们创建长度为 `n_lags` 的滚动窗口，用于计算签名。


# %%
def create_rolling_windows(data: np.ndarray, n_lags: int) -> np.ndarray:
    # 中文说明
    # 创建长度固定、相互重叠的窗口。
    #
    # 论文使用滚动窗口构造训练数据，每个窗口都是一条用于计算签名的完整路径。
    #
    # 参数：
    #     data：形状为 (n_days, n_assets)
    #     n_lags：窗口长度（论文中为 16）
    #
    # 返回值：
    #     形状为 (n_windows, n_lags, n_assets) 的数组
    """
    Create overlapping windows of fixed length.

    Paper uses rolling windows for training data - each window is a
    complete path for signature computation.

    Args:
        data: Shape (n_days, n_assets)
        n_lags: Window length (paper: 16)

    Returns:
        Shape (n_windows, n_lags, n_assets)
    """
    n_windows = len(data) - n_lags + 1
    windows = np.zeros((n_windows, n_lags, data.shape[1]), dtype=data.dtype)

    for i in range(n_windows):
        windows[i] = data[i : i + n_lags]

    return windows


# 创建训练窗口
n_lags = CONFIG["n_lags"]
train_windows = create_rolling_windows(returns, n_lags)
holdout_windows = create_rolling_windows(holdout_returns, n_lags)

# 显示文字：已创建 `{len(train_windows)}` 个训练窗口，每个窗口的长度为 `{n_lags}`
print(f"Created {len(train_windows)} training windows of length {n_lags}")
# 显示文字：训练窗口数组的形状：`{train_windows.shape}`
print(f"Training windows shape: {train_windows.shape}")
# 显示文字：已在留出集中创建 `{len(holdout_windows)}` 个窗口用于评估
print(f"Created {len(holdout_windows)} holdout windows for evaluation")
# 显示文字：留出集窗口数组的形状：`{holdout_windows.shape}`
print(f"Holdout windows shape: {holdout_windows.shape}")

# %% [markdown]
# <a id="4-compute-expected-signature-of-real-data"></a>
#
# ## 4. 计算真实数据的期望签名
#
# **论文方法（无条件）**：Sig-W1 度量比较的是期望签名：
#
# ```
# Sig-W1(μ, ν) = ||E[Sig(X)]_μ - E[Sig(X)]_ν||_2
# ```
#
# 我们预先计算真实训练数据的期望签名。训练时，我们最小化生成路径的期望签名与真实路径的期望签名之间的距离。
#
# **阶乘归一化**：论文将第 k 阶签名的各项乘以 k!，使各阶的量级相近（高阶项的原始数值较小）。


# %%
def compute_signatures_batch_paper(
    paths: np.ndarray, depth: int, config: dict, normalise: bool = True, desc: str = "Computing"
) -> np.ndarray:
    # 中文说明
    # 按照论文的流程计算一批路径的签名。
    #
    # 参数：
    #     paths：形状为 (n_paths, seq_len, n_assets)
    #     depth：签名截断深度
    #     config：包含增强参数的配置字典
    #     normalise：是否进行阶乘归一化
    #     desc：进度条说明文字
    #
    # 返回值：
    #     形状为 (n_paths, sig_dim) 的数组
    """
    Compute signatures for a batch of paths using paper's pipeline.

    Args:
        paths: Shape (n_paths, seq_len, n_assets)
        depth: Signature truncation depth
        config: Configuration dict with augmentation params
        normalise: Whether to apply factorial normalization
        desc: Progress bar description

    Returns:
        Shape (n_paths, sig_dim)
    """
    signatures = []
    for path in tqdm(paths, desc=desc, disable=not PROGRESS_BARS):
        sig = augment_and_signature_paper(path, depth, config, normalise=normalise)
        signatures.append(sig)
    return np.array(signatures)


# 计算真实训练数据的期望签名
# 显示文字：正在计算真实训练窗口的签名……
print("Computing signatures of real training windows...")
# 显示文字：是否使用阶乘归一化：`{CONFIG['normalise_sig']}`
print(f"Using factorial normalization: {CONFIG['normalise_sig']}")

real_signatures = compute_signatures_batch_paper(
    train_windows,
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
    desc="Real signatures",
)

# 期望签名 = 所有训练窗口的签名均值
expected_sig_real = real_signatures.mean(axis=0)

# 显示文字：真实路径签名数组的形状：`{real_signatures.shape}`
print(f"\nReal signatures shape: {real_signatures.shape}")
# 显示文字：期望签名的形状：`{expected_sig_real.shape}`
print(f"Expected signature shape: {expected_sig_real.shape}")
# 显示文字：期望签名的范数：`{np.linalg.norm(expected_sig_real):.4f}`
print(f"Expected signature norm: {np.linalg.norm(expected_sig_real):.4f}")

# =============================================================================
# 验证签名维度
# =============================================================================
expected_sig_dim = compute_sig_dim_paper(n_assets, CONFIG["sig_depth"])
actual_sig_dim = real_signatures.shape[1]

# 显示文字：=== 签名维度检查 ===
print("\n=== Signature Dimension Check ===")
# 显示文字：输入维度（n_assets）：`{n_assets}`
print(f"  Input dimension (n_assets): {n_assets}")
# 显示文字：按论文方法增强后的路径维度：`{compute_path_dim_paper(n_assets)}`
print(f"  Path dim after paper augmentations: {compute_path_dim_paper(n_assets)}")
# 显示文字：预期的签名维度：`{expected_sig_dim}`
print(f"  Expected signature dim: {expected_sig_dim}")
# 显示文字：实际的签名维度：`{actual_sig_dim}`
print(f"  Actual signature dim: {actual_sig_dim}")

if actual_sig_dim != expected_sig_dim:
    # 显示文字：警告：维度不匹配！请检查路径增强步骤。
    print("  WARNING: Dimension mismatch! Check augmentations.")
else:
    # 显示文字：[OK] 维度与预期一致
    print("  [OK] Dimensions match as expected")

# %% [markdown]
# <a id="5-generator-architecture-paper-lstmgenerator"></a>
#
# ## 5. 生成器架构（论文采用 LSTMGenerator）
#
# **关键修正**：论文使用以**布朗运动噪声**为输入的 **LSTMGenerator**，
# 并未使用以独立高斯噪声为输入的 AR-FNN。
#
# 生成器采样高斯增量，按 `BROWNIAN_NOISE_SCALE` 缩放后，
# 通过累积求和得到布朗运动路径，再将路径输入 LSTM，
# 并将结果线性投影到输出维度。
#
# 布朗运动噪声至关重要：它为 LSTM 提供平滑、连续的输入路径，
# LSTM 再将其转换为逼真的输出路径。

# %% [markdown]
# <a id="residual-feedforward-network"></a>
#
# ### 残差前馈网络
#
# 该辅助网络根据输入噪声初始化 LSTM 的隐藏状态。


# %%
class ResFNN(nn.Module):
    # 中文说明
    # 采用残差连接和 Tanh 激活函数的前馈网络。
    #
    # 用于初始化 LSTM 的隐藏状态（论文实现）。
    """
    Feedforward network with residual connections and Tanh activation.

    Used for initializing LSTM hidden states (paper implementation).
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int]):
        super().__init__()

        layers = []
        dims = [input_dim] + hidden_dims

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(dims[-1], output_dim))
        self.net = nn.Sequential(*layers)

        # 若维度不匹配，则对残差分支做投影
        if input_dim != output_dim:
            self.residual = nn.Linear(input_dim, output_dim)
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.residual(x)


# %% [markdown]
# <a id="lstm-generator"></a>
#
# ### LSTM 生成器
#
# 论文中的生成器用 LSTM 处理布朗运动噪声（高斯增量的累积和），
# 生成平滑的输出路径。这与 AR-FNN 的做法不同，
# 后者在每一步都使用独立噪声。


# %%
class LSTMGenerator(nn.Module):
    # 中文说明
    # 论文中的 LSTM 生成器（lib/networks/generators.py）。
    #
    # 与 AR-FNN 的主要区别：
    # 1. 使用布朗运动作为输入噪声（高斯增量的累积和）
    # 2. LSTM 一次处理整个噪声序列
    # 3. 通过线性投影映射到输出维度
    #
    # 这一架构与论文完全一致。
    """
    LSTM Generator from the paper (lib/networks/generators.py).

    Key differences from AR-FNN:
    1. Uses BROWNIAN MOTION as input noise (cumsum of Gaussian)
    2. LSTM processes the entire noise sequence at once
    3. Linear projection to output dimension

    This is the EXACT architecture from the paper.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 50,
        n_layers: int = 2,
        init_fixed: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.init_fixed = init_fixed

        # LSTM 处理布朗运动噪声
        self.rnn = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, batch_first=True
        )

        # 线性投影到输出维度（按论文做法，不使用偏置项）
        self.linear = nn.Linear(hidden_dim, output_dim, bias=False)

        # 可选：用神经网络根据噪声初始化 h0（当 init_fixed=False 时）
        if not init_fixed:
            self.initial_nn = nn.Sequential(
                ResFNN(input_dim, hidden_dim * n_layers, [hidden_dim, hidden_dim]), nn.Tanh()
            )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        # 中文说明
        # 按论文的做法初始化权重。
        """Initialize weights following paper conventions."""
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, batch_size: int, n_lags: int, device: torch.device) -> torch.Tensor:
        # 中文说明
        # 用 LSTM 根据布朗运动噪声生成路径。
        #
        # 参数：
        #     batch_size：要生成的路径数
        #     n_lags：每条路径的长度
        #     device：Torch 设备
        #
        # 返回值：
        #     生成的路径，形状为 (batch_size, n_lags, output_dim)
        """
        Generate paths using LSTM on Brownian motion noise.

        Args:
            batch_size: Number of paths to generate
            n_lags: Length of each path
            device: Torch device

        Returns:
            Generated paths, shape (batch_size, n_lags, output_dim)
        """
        # 按论文的方法构造布朗运动噪声：从原点出发，
        # 累加高斯增量形成路径。
        z = BROWNIAN_NOISE_SCALE * torch.randn(batch_size, n_lags, self.input_dim, device=device)
        z[:, 0, :] = 0  # 将第一个点固定在原点
        z = z.cumsum(dim=1)  # 累积求和 → 布朗运动路径

        # 初始化隐藏状态
        if self.init_fixed:
            h0 = torch.zeros(self.n_layers, batch_size, self.hidden_dim, device=device)
        else:
            z0 = torch.randn(batch_size, self.input_dim, device=device)
            h0 = self.initial_nn(z0)
            h0 = h0.view(batch_size, self.n_layers, self.hidden_dim).permute(1, 0, 2).contiguous()

        c0 = torch.zeros_like(h0)

        # 用 LSTM 处理布朗运动路径
        h1, _ = self.rnn(z, (h0, c0))

        # 投影到输出维度
        x = self.linear(h1)

        assert x.shape[1] == n_lags
        return x


# %% [markdown]
# <a id="initialize-generator"></a>
#
# ### 初始化生成器
#
# 使用论文中的超参数实例化 LSTM 生成器。

# %%
# 初始化生成器（采用论文架构）
generator = LSTMGenerator(
    input_dim=CONFIG["noise_dim"],
    output_dim=n_assets,
    hidden_dim=CONFIG["lstm_hidden_dim"],
    n_layers=CONFIG["lstm_n_layers"],
    init_fixed=True,  # 论文中的默认值
).to(device)

# 显示文字：=== LSTM 生成器（论文架构） ===
print("\n=== LSTM Generator (Paper Architecture) ===")
# 显示文字：输入维度（噪声）：`{CONFIG['noise_dim']}`
print(f"Input dim (noise): {CONFIG['noise_dim']}")
# 显示文字：输出维度（资产）：`{n_assets}`
print(f"Output dim (assets): {n_assets}")
# 显示文字：隐藏状态维度：`{CONFIG['lstm_hidden_dim']}`
print(f"Hidden dim: {CONFIG['lstm_hidden_dim']}")
# 显示文字：LSTM 层数：`{CONFIG['lstm_n_layers']}`
print(f"LSTM layers: {CONFIG['lstm_n_layers']}")
# 显示文字：参数总数：`{sum((p.numel() for p in generator.parameters())):,}`
print(f"Total parameters: {sum(p.numel() for p in generator.parameters()):,}")

# %% [markdown]
# <a id="6-sig-w1-loss-paper-implementation"></a>
#
# ## 6. Sig-W1 损失（论文实现）
#
# **论文中的损失函数**：Sig-W1 度量取两个期望签名之差的 L2 范数，
# 而非均方误差（MSE）：
#
# ```
# Sig-W1(μ, ν) = ||E[Sig(X)]_μ - E[Sig(X)]_ν||_2
# ```
#
# 训练步骤：
# - 生成一批合成路径
# - 计算这些路径的期望签名（对批内签名取均值）
# - 与预先计算的真实数据期望签名比较
# - 损失 = 两者之差的 L2 范数（形式类似 RMSE）
#
# **阶乘归一化**：训练时也要对签名进行阶乘归一化！


# %%
def scale_transform_gpu(paths: torch.Tensor, scale: float = 2.0, dim: int = 0) -> torch.Tensor:
    # 中文说明
    # 缩放指定维度（GPU，可微）。
    #
    # 论文配置：{"name": "Scale", "scale": 2, "dim": 0}
    """
    Scale a specific dimension (GPU, differentiable).

    Paper config: {"name": "Scale", "scale": 2, "dim": 0}
    """
    result = paths.clone()
    result[..., dim] = scale * result[..., dim]
    return result


# %%
def add_time_transform_gpu(paths: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # 将时间坐标 [0,1] 添加为第一个坐标（GPU，可微）。
    #
    # 论文配置：{"name": "AddTime"}
    """
    Prepend time coordinate [0,1] (GPU, differentiable).

    Paper config: {"name": "AddTime"}
    """
    batch_size, seq_len, dim = paths.shape
    time = torch.linspace(0, 1, seq_len, device=paths.device, dtype=paths.dtype)
    time = time.view(1, -1, 1).expand(batch_size, -1, 1)
    return torch.cat([time, paths], dim=-1)


# %% [markdown]
# <a id="gpu-lead-lag-and-visibility-transforms"></a>
#
# ### GPU 上的超前-滞后变换与可见性变换
#
# 这些结构变换的可微实现，使训练时的梯度能够
# 沿签名计算过程反向传播。


# %%
def lead_lag_transform_gpu(paths: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # 超前-滞后变换（GPU，可微）。
    #
    # 论文配置：{"name": "LeadLag"}
    #
    # 实现来自 lib/augmentations.py：
    #     x_rep = repeat_interleave(x, repeats=2, dim=1)
    #     x_ll = cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)
    """
    Lead-lag transformation (GPU, differentiable).

    Paper config: {"name": "LeadLag"}

    Implementation from lib/augmentations.py:
        x_rep = repeat_interleave(x, repeats=2, dim=1)
        x_ll = cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)
    """
    # 沿序列维度将每个点重复两次
    x_rep = paths.repeat_interleave(2, dim=1)  # (batch, 2*seq_len, dim)

    # 构造超前-滞后配对：[x_rep[:-1], x_rep[1:]]
    x_ll = torch.cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)  # (batch, 2*seq_len-1, 2*dim)

    return x_ll


# %%
def visibility_transform_I_gpu(paths: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # I 型可见性变换（GPU，可微）。
    #
    # 论文配置：{"name": "VisiTrans", "type": "I"}
    #
    # 实现来自 lib/augmentations.py：
    #     - 在开头添加 2 行（全零行、首行的副本）
    #     - 添加 1 列（可见性标记：0,0,1,1,1,...,1）
    """
    I-visibility transform (GPU, differentiable).

    Paper config: {"name": "VisiTrans", "type": "I"}

    Implementation from lib/augmentations.py:
        - Adds 2 rows at start (zeros, copy of first row)
        - Adds 1 column (visibility marker: 0,0,1,1,1,...,1)
    """
    batch_size, seq_len, dim = paths.shape
    device = paths.device
    dtype = paths.dtype

    # 第 0 行：全零，第 1 行：原始第 0 行的副本，第 2 行起：原始路径
    init_zeros = torch.zeros(batch_size, 1, dim, device=device, dtype=dtype)
    init_copy = paths[:, :1, :]  # 原始路径的首行
    main_path = torch.cat([init_zeros, init_copy, paths], dim=1)  # (batch, seq_len+2, dim)

    # 新增列：可见性标记 [0, 0, 1, 1, 1, ..., 1]
    vis_marker = torch.cat(
        [
            torch.zeros(2, device=device, dtype=dtype),
            torch.ones(seq_len, device=device, dtype=dtype),
        ]
    )
    vis_marker = vis_marker.view(1, -1, 1).expand(batch_size, -1, 1)

    return torch.cat([main_path, vis_marker], dim=2)  # (batch, seq_len+2, dim+1)


# %% [markdown]
# <a id="gpu-augmentation-pipeline-and-expected-signature"></a>
#
# ### GPU 上的路径增强流程与期望签名
#
# 完整的可微流程：增强路径 → 计算签名 → 求均值 →
# 归一化。训练时使用这一流程计算 Sig-W1 损失。


# %%
def augment_paths_gpu_paper(paths: torch.Tensor, config: dict) -> torch.Tensor:
    # 中文说明
    # 在 GPU 上执行与论文完全一致的增强流程（可微）。
    #
    # 流程来自 configs/STOCKS/SigWGAN.json：
    # 1. Scale(2, dim=0)
    # 2. AddTime
    # 3. LeadLag
    # 4. VisiTrans("I")
    """
    Apply PAPER-EXACT augmentation pipeline on GPU (differentiable).

    Pipeline from configs/STOCKS/SigWGAN.json:
    1. Scale(2, dim=0)
    2. AddTime
    3. LeadLag
    4. VisiTrans("I")
    """
    result = paths

    # 步骤 1：Scale(2, dim=0)
    result = scale_transform_gpu(result, scale=config["scale_factor"], dim=config["scale_dim"])

    # 步骤 2：AddTime
    result = add_time_transform_gpu(result)

    # 步骤 3：LeadLag
    result = lead_lag_transform_gpu(result)

    # 步骤 4：VisiTrans("I")
    result = visibility_transform_I_gpu(result)

    return result


# %% [markdown]
# <a id="expected-signature-with-factorial-normalization-gpu"></a>
#
# ### 采用阶乘归一化的期望签名（GPU）
#
# 对一批增强路径的签名取均值，再将各阶分量按相应的阶乘缩放，
# 使不同阶的分量具有可比的量级。


# %%
def compute_expected_signature_gpu(
    paths: torch.Tensor, depth: int, config: dict, normalise: bool = True
) -> torch.Tensor:
    # 中文说明
    # 计算经过阶乘归一化的期望签名（GPU，可微）。
    #
    # 论文实现来自 lib/trainers/sig_wgan.py：
    #     expected_signature = signatory.signature(x_path_augmented, depth).mean(0)
    #     if normalise:
    #         for i in range(depth):
    #             expected_signature[count:count + dim**(i+1)] *= math.factorial(i+1)
    #
    # 参数：
    #     paths：生成的原始路径，形状为 (batch, seq_len, dim)
    #     depth：签名截断深度
    #     config：配置字典
    #     normalise：是否进行阶乘归一化
    #
    # 返回值：
    #     期望签名向量，形状为 (sig_dim,)
    """
    Compute expected signature WITH FACTORIAL NORMALIZATION (GPU, differentiable).

    Paper implementation from lib/trainers/sig_wgan.py:
        expected_signature = signatory.signature(x_path_augmented, depth).mean(0)
        if normalise:
            for i in range(depth):
                expected_signature[count:count + dim**(i+1)] *= math.factorial(i+1)

    Args:
        paths: Shape (batch, seq_len, dim) - raw generated paths
        depth: Signature truncation depth
        config: Configuration dict
        normalise: Whether to apply factorial normalization

    Returns:
        Expected signature vector, shape (sig_dim,)
    """
    # 增强路径
    augmented = augment_paths_gpu_paper(paths, config)

    # 计算签名
    sigs = compute_signature_gpu(augmented, depth)  # (batch, sig_dim)

    # 期望签名 = 批内签名的均值
    expected_sig = sigs.mean(dim=0)

    # 阶乘归一化
    if normalise:
        dim = augmented.shape[-1]  # 增强后的路径维度
        count = 0
        for level in range(depth):
            level_size = dim ** (level + 1)
            expected_sig[count : count + level_size] = expected_sig[
                count : count + level_size
            ] * math.factorial(level + 1)
            count += level_size

    return expected_sig


# %% [markdown]
# <a id="7-training-loop-paper-unconditional-sig-w1"></a>
#
# ## 7. 训练循环（论文采用无条件 Sig-W1）
#
# **论文算法**（lib/trainers/sig_wgan.py）：
#
# ```python
# for step in range(n_gradient_steps):
#     x_fake = G(batch_size, n_lags, device)  # Generate batch
#     loss = sig_w1_metric(x_fake)            # Sig-W1 loss
#     loss.backward()
#     optimizer.step()
#     scheduler.step()
# ```
#
# <!-- ml4t-zh-fence:df6227742e0dc5ac -->
# **代码注释（中文对照）**
#
# - 第 2 行：生成一批样本
# - 第 3 行：Sig-W1 损失
# <!-- /ml4t-zh-fence -->
#
# **Sig-W1 损失**：
# ```
# loss = ||E[Sig(fake)] - E[Sig(real)]||_2  (RMSE, not MSE!)
# ```
#
# <!-- ml4t-zh-fence:118279fd73f2e820 -->
# **围栏内容（中文对照）**
#
# ```text
# loss = ||E[Sig(fake)] - E[Sig(real)]||_2  (取均方根误差 RMSE，注意与均方误差 MSE 的区别！)
# ```
# <!-- /ml4t-zh-fence -->
#
# 生成器无条件地生成路径，不以历史数据为条件。


# %%
def train_sigwgan_paper(
    generator: nn.Module,
    expected_sig_real: np.ndarray,
    config: dict,
    device: torch.device,
) -> list[float]:
    # 中文说明
    # 使用与论文完全一致的 Sig-W1 目标函数训练 Sig-WGAN 生成器。
    #
    # 这里采用无条件生成：生成器学习生成路径，
    # 使这些路径的期望签名与真实数据的期望签名相匹配。
    #
    # 论文实现见 lib/trainers/sig_wgan.py 中的 SigWGANTrainer.fit()
    """
    Train Sig-WGAN generator using PAPER-EXACT Sig-W1 objective.

    This is UNCONDITIONAL generation - the generator learns to produce
    paths whose expected signature matches the real data's expected signature.

    Paper reference: lib/trainers/sig_wgan.py, SigWGANTrainer.fit()
    """
    # Adam 优化器（论文默认设置）
    optimizer = optim.Adam(generator.parameters(), lr=config["learning_rate"])

    # StepLR 学习率调度器：gamma=0.95，step_size=128（取自论文）
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config["lr_scheduler_step"],
        gamma=config["lr_scheduler_gamma"],
    )

    # 将期望签名转换为张量，作为训练目标
    target_sig = torch.tensor(expected_sig_real, dtype=torch.float32, device=device)

    # 训练参数
    total_steps = config["total_steps"]
    batch_size = config["batch_size"]
    n_lags = config["n_lags"]
    sig_depth = config["sig_depth"]
    normalise = config["normalise_sig"]

    losses = []
    best_loss = None
    best_state = None

    pbar = tqdm(
        range(total_steps), desc=f"Training ({total_steps} steps)", disable=not PROGRESS_BARS
    )

    for step in pbar:
        optimizer.zero_grad()

        # 无条件地生成一批合成路径。
        x_fake = generator(batch_size, n_lags, device)

        # 计算合成路径的期望签名（采用阶乘归一化）
        expected_sig_fake = compute_expected_signature_gpu(
            x_fake, sig_depth, config, normalise=normalise
        )

        # Sig-W1 损失：采用 RMSE 形式（L2 范数），而非均方误差（MSE）
        loss = torch.sqrt(torch.sum((expected_sig_fake - target_sig) ** 2))

        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)

        # 跟踪损失最低的模型
        if best_loss is None or loss_val < best_loss:
            best_loss = loss_val
            best_state = {k: v.cpu().clone() for k, v in generator.state_dict().items()}

        # 记录日志（每 100 步一次，与论文一致）
        if (step + 1) % 100 == 0:
            current_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({"Sig-W1": f"{loss_val:.2e}", "LR": f"{current_lr:.2e}"})
            # 显示文字：第 `{step + 1}` 步：Sig-W1 损失为 `{loss_val:.2e}`
            print(f"  Step {step + 1}: sig-w1 loss: {loss_val:.2e}", flush=True)

    # 加载最佳模型（论文也采用这一做法）
    if best_state is not None:
        generator.load_state_dict(best_state)
        # 显示文字：已加载最佳模型（损失：`{best_loss:.2e}`）
        print(f"\nLoaded best model (loss: {best_loss:.2e})")

    return losses


# %% [markdown]
# <a id="run-training"></a>
#
# ### 运行训练
#
# 使用与论文完全一致的设置执行 Sig-W1 优化循环。

# %%
# 检查检查点是否存在且 RETRAIN 是否为 False
SKIP_TRAINING = CHECKPOINT_PATH.exists() and not RETRAIN

if SKIP_TRAINING:
    print("\n" + "=" * 70)
    # 显示文字：正在加载检查点（设置 RETRAIN=True 可强制重新训练）
    print("LOADING CHECKPOINT (set RETRAIN=True to force retraining)")
    print("=" * 70)
    # 显示文字：检查点路径：`{CHECKPOINT_PATH}`
    print(f"\nCheckpoint path: {CHECKPOINT_PATH}")

    # 加载检查点
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    expected_sig_real = checkpoint["expected_sig_real"]
    training_losses = checkpoint.get("training_history", [])

    # 显示文字：已从检查点加载生成器权重
    print("Loaded generator weights from checkpoint")
    # 显示文字：训练历史：`{len(training_losses)}` 步
    print(f"Training history: {len(training_losses)} steps")
    if training_losses:
        # 显示文字：最终损失：`{training_losses[-1]:.4f}`
        print(f"Final loss: {training_losses[-1]:.4f}")
        # 显示文字：最低损失：`{min(training_losses):.4f}`
        print(f"Best loss: {min(training_losses):.4f}")
else:
    # 训练生成器
    print("\n" + "=" * 70)
    print("TRAINING SIG-WGAN (PAPER-EXACT IMPLEMENTATION)")
    print("=" * 70)
    print("\nSettings from configs/STOCKS/SigWGAN.json:")
    # 显示文字：梯度更新总步数：`{CONFIG['total_steps']}`（论文：2500）
    print(f"  Total gradient steps: {CONFIG['total_steps']} (paper: 2500)")
    # 显示文字：批大小：`{CONFIG['batch_size']}`（论文：2000）
    print(f"  Batch size: {CONFIG['batch_size']} (paper: 2000)")
    # 显示文字：学习率：`{CONFIG['learning_rate']}`（论文：1e-3）
    print(f"  Learning rate: {CONFIG['learning_rate']} (paper: 1e-3)")
    # 显示文字：学习率调度器：StepLR(step=`{CONFIG['lr_scheduler_step']}`, gamma=`{CONFIG['lr_scheduler_gamma']}`)
    print(
        f"  LR scheduler: StepLR(step={CONFIG['lr_scheduler_step']}, gamma={CONFIG['lr_scheduler_gamma']})"
    )
    # 显示文字：签名深度：`{CONFIG['sig_depth']}`（论文：4）
    print(f"  Signature depth: {CONFIG['sig_depth']} (paper: 4)")
    # 显示文字：阶乘归一化：`{CONFIG['normalise_sig']}`
    print(f"  Factorial normalization: {CONFIG['normalise_sig']}")
    # 显示文字：路径长度（n_lags）：`{CONFIG['n_lags']}`（论文：16）
    print(f"  Path length (n_lags): {CONFIG['n_lags']} (paper: 16)")
    # 显示文字：路径增强流程：
    print("\nAugmentation pipeline:")
    # 显示文字：Scale(2, dim=0)（将第 0 维放大 2 倍） → AddTime（添加时间坐标） → LeadLag（超前-滞后变换） → VisiTrans('I')（I 型可见性变换）
    print("  Scale(2, dim=0) → AddTime → LeadLag → VisiTrans('I')")
    # 显示文字：生成器：以布朗运动噪声为输入的 LSTMGenerator
    print("\nGenerator: LSTMGenerator with Brownian motion noise")
    print(f"  Device: {device}")

    training_losses = train_sigwgan_paper(generator, expected_sig_real, CONFIG, device)

# %%
# 训练结束后保存检查点（若已从检查点加载模型，则跳过）
if not SKIP_TRAINING:
    print("\nSaving checkpoint...")
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "expected_sig_real": expected_sig_real,
        "training_history": training_losses,
        "config": CONFIG,
        "train_mean": train_mean.tolist(),
        "train_std": train_std.tolist(),
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    # 显示文字：检查点已保存至：`{CHECKPOINT_PATH}`
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")

# %% [markdown]
# <a id="8-training-progress-visualization"></a>
#
# ## 8. 训练进度可视化

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(y=training_losses, mode="lines", name="Sig-W1 Loss", line=dict(color=COLORS["blue"]))
)
# 显示文字：Sig-W1 距离随生成器更新步数的变化
# 显示文字：生成器更新步数
# 显示文字：Sig-W1 距离（RMSE）
fig.update_layout(
    title="Sig-W1 distance by generator update step",
    xaxis_title="Generator Update Step",
    yaxis_title="Sig-W1 Distance (RMSE)",
    template="ml4t",
)
# 显示文字：图中展示了 Sig-W1 距离随生成器更新步数的变化。曲线起点很高，在最初约一百步内急剧下降。此后直到训练结束，曲线始终在低位波动，整体平坦，没有进一步下降的趋势。
show_plotly_with_alt(
    fig,
    "Sig-W1 distance against generator update step. The curve starts high, drops "
    "very steeply over roughly the first hundred steps, and then runs flat and noisy "
    "at a low level for the rest of training, with no further downward trend.",
)

# 显示文字：最终 Sig-W1 损失：`{training_losses[-1]:.4f}`
print(f"\nFinal Sig-W1 loss: {training_losses[-1]:.4f}")
# 显示文字：最低 Sig-W1 损失：`{min(training_losses):.4f}`
print(f"Best Sig-W1 loss: {min(training_losses):.4f}")
# 显示文字：论文参考值（Ni et al. 2024）：`{PAPER_REFERENCE['sig_w1']}`
print(f"Paper reference (Ni et al. 2024): {PAPER_REFERENCE['sig_w1']}")
# 显示文字：使用与论文完全一致的数据来源：标普 500 指数对数收益率
print("\nUsing paper-exact data source: S&P 500 index log returns")

# %% [markdown]
# **解读**：Sig-W1 损失衡量真实路径的期望签名与生成路径的期望签名之间的
# L2 距离。损失曲线下降，说明生成器正在学着生成路径，
# 使这些路径的签名统计量与训练数据相匹配。
# Sig-W1 的绝对数值**不能**与上方输出的论文参考值直接比较，
# 因为该指标的尺度取决于签名深度、所选的增强方法
# 以及输入序列的量级（见“要点总结”中的说明）。
# 这里要关注的是曲线的形状：损失在最初 ~150 步内迅速下降，
# 随后进入低位且稳定的平台期。

# %% [markdown]
# <a id="9-generate-synthetic-paths"></a>
#
# ## 9. 生成合成路径
#
# LSTM 生成器无条件地生成路径，不以历史数据为条件。
# 每次调用都会根据布朗运动噪声生成一批新的路径。


# %%
def generate_paths(
    generator: nn.Module,
    n_samples: int,
    n_lags: int,
    device: torch.device,
) -> np.ndarray:
    # 中文说明
    # 生成合成路径（无条件生成）。
    #
    # 生成器接收 batch_size、n_lags 和 device，无需条件输入。
    #
    # 参数：
    #     generator：训练好的 LSTMGenerator
    #     n_samples：要生成的路径数
    #     n_lags：每条路径的长度
    #     device：Torch 设备
    #
    # 返回值：
    #     形状为 (n_samples, n_lags, n_assets)
    """
    Generate synthetic paths (UNCONDITIONAL).

    The generator takes batch_size, n_lags, and device - no conditioning input.

    Args:
        generator: Trained LSTMGenerator
        n_samples: Number of paths to generate
        n_lags: Length of each path
        device: Torch device

    Returns:
        Shape (n_samples, n_lags, n_assets)
    """
    generator.eval()

    with torch.no_grad():
        paths = generator(n_samples, n_lags, device)

    return paths.cpu().numpy()


# 生成合成路径
n_synthetic = len(train_windows)  # 使路径数与训练集大小一致
synthetic_paths = generate_paths(generator, n_synthetic, CONFIG["n_lags"], device)
# 显示文字：已生成 `{n_synthetic}` 条合成路径
print(f"Generated {n_synthetic} synthetic paths")
# 显示文字：合成路径的形状：`{synthetic_paths.shape}`
print(f"Synthetic paths shape: {synthetic_paths.shape}")

# 另生成一批合成路径，用于与留出集比较
n_holdout_gen = len(holdout_windows)
synthetic_holdout = generate_paths(generator, n_holdout_gen, CONFIG["n_lags"], device)
# 显示文字：已生成 `{n_holdout_gen}` 条合成路径，用于与留出集比较
print(f"Generated {n_holdout_gen} synthetic paths for holdout comparison")

# %% [markdown]
# <a id="10-evaluation"></a>
#
# ## 10. 评估
#
# <a id="fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ### 保真度：用 PCA 和 t-SNE 进行可视化比较
#
# 我们将真实路径和合成路径都投影到二维空间，以评估生成器是否覆盖了数据流形上与真实路径相同的区域。

# %%
fig = plot_fidelity_comparison(
    holdout_windows,
    synthetic_holdout,
    title="Sig-CWGAN: Real vs Synthetic Distribution",
    n_samples=min(500, len(holdout_windows)),
    flatten_method="flatten",  # 将整条路径展平以便比较
)
# 显示文字：两幅散点图比较了真实路径与合成路径。在 PCA 投影中，两组点在原点附近重叠，形成密集的点簇。真实样本点还沿两条坐标轴向远处散开，分布在四个象限，而合成样本点集中在簇内。在 t-SNE 投影中，合成样本点的分布范围比真实样本点更广，真实样本点更集中于中心区域。
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic paths. In the PCA projection "
    "both sets overlap in a dense cluster at the origin, but the real points also "
    "scatter far out along both axes and into all four quadrants while the "
    "synthetic points stay in the cluster. In the t-SNE projection the synthetic points spread over a wider area "
    "than the real ones, which concentrate toward the centre.",
)

# %% [markdown]
# **解读**：在点最密集的中心区域，合成点云与真实点云重叠，表明生成器再现了分布的主体。PCA 图也揭示了模型的主要弱点：真实收益率中有些离群点远离中心（对应极端行情日），合成样本却没有达到这样的极端程度。这是生成器未能充分再现厚尾的第一个直观迹象，下文的典型事实表将对此作定量比较。接下来，基于签名的指标将提供比单凭目测更严谨的评估。

# %% [markdown]
# <a id="comparing-signature-distributions"></a>
#
# ### 比较签名分布
#
# **论文的评估方法**：比较真实路径与合成路径的期望签名。
# 这里使用的指标与训练时相同，即 Sig-W1。


# %%
def evaluate_sig_w1(
    real_paths: np.ndarray,
    synthetic_paths: np.ndarray,
    depth: int,
    config: dict,
    normalise: bool = True,
) -> dict:
    # 中文说明
    # 使用论文的 Sig-W1 指标进行评估。
    #
    # 计算内容：
    # - Sig-W1 距离（期望签名的均方根误差）
    # - 逐坐标分析
    # - 边际统计量比较
    """
    Evaluate using paper's Sig-W1 metric.

    Computes:
    - Sig-W1 distance (expected signature RMSE)
    - Per-coordinate analysis
    - Marginal statistics comparison
    """
    # 按论文的流程计算期望签名
    # 显示文字：正在计算真实路径的期望签名...
    print("Computing real expected signature...")
    real_sigs = compute_signatures_batch_paper(
        real_paths, depth, config, normalise=normalise, desc="Real"
    )
    expected_sig_real = real_sigs.mean(axis=0)

    # 显示文字：正在计算合成路径的期望签名...
    print("Computing synthetic expected signature...")
    syn_sigs = compute_signatures_batch_paper(
        synthetic_paths, depth, config, normalise=normalise, desc="Synthetic"
    )
    expected_sig_syn = syn_sigs.mean(axis=0)

    # Sig-W1 距离（论文指标）
    sig_w1 = np.sqrt(np.sum((expected_sig_real - expected_sig_syn) ** 2))

    # 逐坐标分析
    diff = expected_sig_real - expected_sig_syn
    per_coord_mae = np.abs(diff).mean()
    per_coord_max = np.abs(diff).max()

    # 边际统计量
    real_mean = real_paths.mean()
    syn_mean = synthetic_paths.mean()
    real_std = real_paths.std()
    syn_std = synthetic_paths.std()

    # 边际分布的 KS 统计量
    real_flat = real_paths.flatten()
    syn_flat = synthetic_paths.flatten()
    ks_stat, _ = stats.ks_2samp(real_flat, syn_flat)

    return {
        "sig_w1": sig_w1,
        "per_coord_mae": per_coord_mae,
        "per_coord_max": per_coord_max,
        "sig_dim": len(expected_sig_real),
        "ks_statistic": ks_stat,
        "real_mean": real_mean,
        "syn_mean": syn_mean,
        "real_std": real_std,
        "syn_std": syn_std,
    }


# %%
# 在留出集上评估
# 显示文字：=== Sig-W1 评估（留出集） ===
print("\n=== Sig-W1 Evaluation (Holdout Data) ===")
eval_results = evaluate_sig_w1(
    holdout_windows,
    synthetic_holdout,
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
)

# 显示文字：--- 结果 ---
print("\n--- Results ---")
# 显示文字：Sig-W1 距离：`{eval_results['sig_w1']:.4f}`
print(f"Sig-W1 Distance: {eval_results['sig_w1']:.4f}")
# 显示文字：（论文参考值：标普 500 指数对数收益率上的结果为 ~2.76）
print("  (Paper reference: ~2.76 on S&P 500 log returns)")
# 显示文字：签名维数：`{eval_results['sig_dim']}`
print(f"Signature dimension: {eval_results['sig_dim']}")
# 显示文字：各坐标的平均绝对误差：`{eval_results['per_coord_mae']:.6f}`
print(f"Per-coordinate MAE: {eval_results['per_coord_mae']:.6f}")
# 显示文字：各坐标中的最大误差：`{eval_results['per_coord_max']:.6f}`
print(f"Per-coordinate Max Error: {eval_results['per_coord_max']:.6f}")
# 显示文字：边际统计量：
print("\nMarginal Statistics:")
# 显示文字：真实数据均值：`{eval_results['real_mean']:.6f}`，标准差：`{eval_results['real_std']:.6f}`
print(f"  Real mean: {eval_results['real_mean']:.6f}, std: {eval_results['real_std']:.6f}")
# 显示文字：合成数据均值：`{eval_results['syn_mean']:.6f}`，标准差：`{eval_results['syn_std']:.6f}`
print(f"  Synth mean: {eval_results['syn_mean']:.6f}, std: {eval_results['syn_std']:.6f}")
# 显示文字：KS 统计量：`{eval_results['ks_statistic']:.4f}`
print(f"  KS statistic: {eval_results['ks_statistic']:.4f}")

# %% [markdown]
# <a id="signature-analysis-why-factorial-normalization-matters"></a>
#
# ### 签名分析：阶乘归一化为何重要
#
# 未经阶乘归一化时，签名各阶的数量级相差很大：
# - 第 1 阶：O(1) 量级
# - 第 2 阶：O(1/2!) 量级
# - 第 3 阶：O(1/3!) 量级
# - 第 4 阶：O(1/4!) 量级
#
# 论文将第 k 阶的各项乘以 k!，使各阶的数量级相近。

# %%
# 诊断：按阶分析签名
# 显示文字：=== 签名各阶分析 ===
print("\n=== Signature Level Analysis ===")

# 获取已算出的期望签名
real_sigs_sample = compute_signatures_batch_paper(
    holdout_windows[:100],
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
    desc="Sample",
)
syn_sigs_sample = compute_signatures_batch_paper(
    synthetic_holdout[:100],
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
    desc="Sample",
)

# 按签名的阶数分析
path_dim = compute_path_dim_paper(n_assets)
# 显示文字：增强后的路径维数：`{path_dim}`
print(f"Path dimension after augmentations: {path_dim}")

count = 0
for level in range(1, CONFIG["sig_depth"] + 1):
    level_size = path_dim**level
    level_real = real_sigs_sample[:, count : count + level_size]
    level_syn = syn_sigs_sample[:, count : count + level_size]

    real_mag = np.abs(level_real).mean()
    syn_mag = np.abs(level_syn).mean()
    level_error = np.abs(level_real.mean(0) - level_syn.mean(0)).mean()

    # 显示文字：第 `{level}` 阶（`{level_size}` 维）：
    print(f"\nLevel {level} ({level_size} dims):")
    # 显示文字：真实签名的平均幅值：`{real_mag:.4f}`
    print(f"  Real magnitude: {real_mag:.4f}")
    # 显示文字：合成签名的平均幅值：`{syn_mag:.4f}`
    print(f"  Synth magnitude: {syn_mag:.4f}")
    # 显示文字：平均误差：`{level_error:.4f}`
    print(f"  Mean error: {level_error:.4f}")
    # 显示文字：阶乘因子：`{math.factorial(level)}`
    print(f"  Factorial factor: {math.factorial(level)}")

    count += level_size

# %% [markdown]
# <a id="11-visualization-real-vs-synthetic-paths"></a>
#
# ## 11. 可视化：真实路径与合成路径
#
# 比较真实路径与合成路径的分布特征。


# %%
def plot_path_comparison_unconditional(
    real_paths: np.ndarray,
    synthetic_paths: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 20,
    asset_idx: int = 0,
) -> go.Figure:
    # 中文说明
    # 比较真实路径和合成路径的分布。
    """Compare distributions of real and synthetic paths."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Real Paths", "Synthetic Paths"],
        shared_yaxes=True,
    )

    # 对收益率求累加和以便绘图
    n_lags = real_paths.shape[1]

    # 真实数据采用相互重叠的滚动窗口，因此前 n 个窗口的起始日期逐日相邻。
    # 若直接绘制这 n 个窗口，就相当于把同一段历史画了 n 遍，而非从历史数据中抽取 n 条路径。
    # 因此，两组路径均采用随机抽样。
    real_idx = rng.choice(len(real_paths), size=min(n_samples, len(real_paths)), replace=False)
    synth_idx = rng.choice(
        len(synthetic_paths), size=min(n_samples, len(synthetic_paths)), replace=False
    )
    real_cumsums = np.stack([real_paths[i, :, asset_idx].cumsum() for i in real_idx])
    synth_cumsums = np.stack([synthetic_paths[i, :, asset_idx].cumsum() for i in synth_idx])

    # 绘制真实路径
    for i, cumsum_path in enumerate(real_cumsums):
        fig.add_trace(
            go.Scatter(
                x=list(range(n_lags)),
                y=cumsum_path,
                mode="lines",
                line=dict(color=COLORS["blue"], width=0.5),
                opacity=0.3,
                showlegend=(i == 0),
                name="Real" if i == 0 else None,
            ),
            row=1,
            col=1,
        )

    # 绘制合成路径
    for i, cumsum_path in enumerate(synth_cumsums):
        fig.add_trace(
            go.Scatter(
                x=list(range(n_lags)),
                y=cumsum_path,
                mode="lines",
                line=dict(color=COLORS["copper"], width=0.5),
                opacity=0.3,
                showlegend=(i == 0),
                name="Synthetic" if i == 0 else None,
            ),
            row=1,
            col=2,
        )

    # 两幅图使用相同的纵轴范围，以便直观比较路径的离散程度
    y_lo = float(min(real_cumsums.min(), synth_cumsums.min()))
    y_hi = float(max(real_cumsums.max(), synth_cumsums.max()))
    pad = 0.05 * (y_hi - y_lo if y_hi > y_lo else 1.0)
    shared_range = [y_lo - pad, y_hi + pad]

    # 显示文字：Sig-WGAN：路径比较（资产 `{asset_idx}`）
    fig.update_layout(
        title=f"Sig-WGAN: Path Comparison (Asset {asset_idx})",
        template="ml4t",
        height=400,
        yaxis=dict(range=shared_range),
        yaxis2=dict(range=shared_range),
    )
    # 关闭零线：右图隐藏了纵轴，两条零线都会出现在绘图区内。
    # 纵轴零线与真实路径同为藏蓝色，合成路径图中若出现这样一条水平线，
    # 很容易被误认为是画在其中的一条真实路径。
    fig.update_xaxes(title_text="Day", zeroline=False, row=1, col=1)
    fig.update_xaxes(title_text="Day", zeroline=False, row=1, col=2)
    # 显示文字：累计收益率
    fig.update_yaxes(title_text="Cumulative Return", zeroline=False, row=1, col=1)
    fig.update_yaxes(zeroline=False, row=1, col=2)

    return fig


# %%
# 使用独立的随机数生成器，以免此次抽样改变本笔记本其他部分的随机数状态。
fig = plot_path_comparison_unconditional(
    holdout_windows,
    synthetic_holdout,
    rng=np.random.default_rng(SEED),
    n_samples=30,
    asset_idx=0,
)
# 显示文字：两幅图各绘制了三十条跨度为十五天的累计收益率路径，左图为真实路径，右图为合成路径。两图采用相同的纵轴刻度，便于直接比较路径的离散程度。每条路径都从所在窗口首日的收益率起步。这个值十分接近零，在当前刻度下与零几乎无法区分。合成路径呈扇形散开，分布更均匀。第十五天位置最高的是一条合成路径，而两图中位置最低的是一条真实路径，其低点低于所有合成路径。
show_plotly_with_alt(
    fig,
    "Two panels of thirty cumulative return paths each over fifteen days, real on "
    "the left and synthetic on the right, drawn on a shared vertical scale so the "
    "two spreads can be compared directly. Each path starts at its window's first "
    "day's return, close enough to zero to be indistinguishable at this scale. The "
    "synthetic paths fan out more evenly and the highest path at day fifteen is a "
    "synthetic one, while the lowest path in either panel is real and falls below "
    "anything the synthetic panel reaches.",
)

# %% [markdown]
# **解读**：两组路径都保持关于零对称，说明生成器正确再现了分布的中心位置。在相同的纵轴刻度下，两组路径的离散程度有所不同。
#
# 应将这一差异理解为这六十个窗口的特征，不能据此推及两个总体分布。每组仅有三十个窗口，样本量很小，而且真实窗口相互重叠，所含的独立信息少于三十条独立路径。下方的典型事实表给出了总体层面的比较。
#
# 序列依赖性可能解释累计收益率离散程度的差异，因为十五天收益率之和的离散程度不仅取决于边际分布，还取决于窗口内各个滞后期的收益率协方差。表中列出了两个序列收益率的滞后 1 期自相关系数。比较两者的正负号时要记住，滞后 1 期只对应求和中的一项。
#
# 前面的 PCA 图是对同一组窗口的另一种投影，所用的数据量并没有变。每个十五天窗口先展平再投影，因此图中远离中心的点表示该窗口内若干天的收益率组合不寻常，未必有某一天的收益率特别极端。要单独判断日收益率的尾部有多厚，可查看表中的峰度一行。

# %% [markdown]
# <a id="12-tstr-evaluation-train-synthetic-test-real"></a>
#
# ## 12. TSTR 评估：用合成数据训练，用真实数据测试
#
# TSTR（用合成数据训练，用真实数据测试）衡量的是：用合成数据训练的模型在预测真实结果时，能否达到用真实数据训练的模型的水平。
#
# 对于无条件生成，我们采用下一期预测任务。


# %%
def tstr_evaluation_unconditional(
    real_train: np.ndarray,
    real_holdout: np.ndarray,
    synthetic_train: np.ndarray,
) -> dict:
    # 中文说明
    # 对无条件生成进行 TSTR 评估。
    #
    # 任务：根据路径特征预测下一期收益率的正负。
    """
    TSTR evaluation for unconditional generation.

    Task: Predict sign of next return from path features.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    # 特征工程：使用路径统计量作为特征
    def extract_features(paths):
        # 中文说明
        # 从路径中提取统计特征。
        """Extract statistical features from paths."""
        features = []
        for path in paths:
            # 滚动统计量
            feat = [
                path.mean(),
                path.std(),
                path[-1, 0] - path[0, 0],  # 资产 0 的总收益率
                path[-1, 1] - path[0, 1] if path.shape[1] > 1 else 0,  # 资产 1
                np.corrcoef(path[:, 0], path[:, 1])[0, 1] if path.shape[1] > 1 else 0,
            ]
            features.append(feat)
        return np.array(features)

    # 提取标签：最后一期收益率的正负
    def extract_labels(paths):
        # 中文说明
        # 标签：最后一期收益率是否为正？
        """Label: was last return positive?"""
        return (paths[:, -1, 0] > 0).astype(int)

    # 准备数据
    X_real_train = extract_features(real_train)
    y_real_train = extract_labels(real_train)

    X_syn_train = extract_features(synthetic_train)
    y_syn_train = extract_labels(synthetic_train)

    X_test = extract_features(real_holdout)
    y_test = extract_labels(real_holdout)

    # 处理相关性特征中的 NaN
    X_real_train = np.nan_to_num(X_real_train, nan=0.0)
    X_syn_train = np.nan_to_num(X_syn_train, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)

    # 对特征进行缩放
    scaler = StandardScaler()
    X_real_train_scaled = scaler.fit_transform(X_real_train)
    X_syn_train_scaled = scaler.transform(X_syn_train)
    X_test_scaled = scaler.transform(X_test)

    # 用真实数据训练，在留出集上测试（基线）
    model_real = LogisticRegression(max_iter=1000)
    model_real.fit(X_real_train_scaled, y_real_train)
    acc_real = model_real.score(X_test_scaled, y_test)

    # 用合成数据训练，在留出集上测试（TSTR）
    n_classes_syn = len(np.unique(y_syn_train))
    if n_classes_syn < 2:
        majority_class = int(y_syn_train.mean() > 0.5)
        acc_syn = (y_test == majority_class).mean()
        # 显示文字：警告：合成数据只有 `{n_classes_syn}` 个类别，采用多数表决
        print(f"Warning: Synthetic data has only {n_classes_syn} class, using majority vote")
    else:
        model_syn = LogisticRegression(max_iter=1000)
        model_syn.fit(X_syn_train_scaled, y_syn_train)
        acc_syn = model_syn.score(X_test_scaled, y_test)

    return {
        "accuracy_train_real": acc_real,
        "accuracy_train_synthetic": acc_syn,
        "tstr_ratio": acc_syn / acc_real if acc_real > 0 else 0,
        "n_train_samples": len(y_real_train),
        "n_test_samples": len(y_test),
    }


# %%
tstr_results = tstr_evaluation_unconditional(train_windows, holdout_windows, synthetic_paths)

# 显示文字：=== TSTR 评估（留出集测试） ===
print("\n=== TSTR Evaluation (Holdout Test Set) ===")
# 显示文字：任务：根据路径特征预测最后一期收益率的正负
print("Task: Predict sign of last return from path features")
# 显示文字：训练样本数：`{tstr_results['n_train_samples']}`
print(f"Training samples: {tstr_results['n_train_samples']}")
# 显示文字：测试样本数：`{tstr_results['n_test_samples']}`
print(f"Test samples: {tstr_results['n_test_samples']}")
# 显示文字：准确率（用真实数据训练）：`{tstr_results['accuracy_train_real']:.4f}`
print(f"Accuracy (trained on REAL): {tstr_results['accuracy_train_real']:.4f}")
# 显示文字：准确率（用合成数据训练）：`{tstr_results['accuracy_train_synthetic']:.4f}`
print(f"Accuracy (trained on SYNTHETIC): {tstr_results['accuracy_train_synthetic']:.4f}")
# 显示文字：TSTR 比率：`{tstr_results['tstr_ratio']:.4f}`
print(f"TSTR Ratio: {tstr_results['tstr_ratio']:.4f}")
# 显示文字：论文参考值（Ni et al. 2024）：`{PAPER_REFERENCE['tstr_ratio']}`
print(f"Paper reference (Ni et al. 2024): {PAPER_REFERENCE['tstr_ratio']}")
# 显示文字：（比率接近论文参考值，表明合成数据保留了预测效用）
print("\n(a ratio near the paper's reference indicates preserved predictive utility)")

# %% [markdown]
# **解读**：TSTR 比率接近 1，表示在真实留出集上，用合成数据训练的分类器与用真实数据训练的分类器表现相当。预测收益率的正负时，无论用哪种数据训练，准确率都接近抛硬币猜测的水平。因此，即使生成质量一般，也可以预期比率会接近 1。诊断时应重点看用合成数据训练的模型是否显著逊于用真实数据训练的基线模型。

# %% [markdown]
# <a id="13-summary-visualization"></a>
#
# ## 13. 评估结果汇总图

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Sig-W1 and Marginal Metrics", "TSTR Performance"],
)

# 左图：签名指标与边际分布指标
metrics = ["Sig-W1 (÷10)", "KS Statistic", "Mean Error"]
values = [
    eval_results["sig_w1"] / 10,  # 缩小数值以便绘图
    eval_results["ks_statistic"],
    abs(eval_results["real_mean"] - eval_results["syn_mean"]),
]

fig.add_trace(
    go.Bar(
        x=metrics,
        y=values,
        marker_color=[COLORS["blue"], COLORS["amber"], COLORS["slate"]],
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
    ),
    row=1,
    col=1,
)

# 右图：TSTR
methods = ["Train Real", "Train Synthetic"]
accuracies = [
    tstr_results["accuracy_train_real"],
    tstr_results["accuracy_train_synthetic"],
]

fig.add_trace(
    go.Bar(
        x=methods,
        y=accuracies,
        marker_color=[COLORS["blue"], COLORS["copper"]],
        text=[f"{a:.3f}" for a in accuracies],
        textposition="outside",
    ),
    row=1,
    col=2,
)

# 显示文字：指标值（越低越好）
fig.update_yaxes(title_text="Metric value (lower is better)", row=1, col=1)
# 显示文字：分类器准确率
fig.update_yaxes(title_text="Classifier accuracy", row=1, col=2, range=[0, 1.05])
# 显示文字：保真度指标与 TSTR 分类器准确率
fig.update_layout(
    title_text="Fidelity metrics and TSTR classifier accuracy",
    showlegend=False,
    template="ml4t",
)

# 显示文字：两幅柱状图。左图在同一坐标轴上展示三个越低越好的保真度指标：缩放后的 Sig-W1 距离、柱子更高的 KS 统计量，以及接近零、柱子几乎看不见的均值误差。右图展示分别用真实数据和合成数据训练的分类器的准确率。两根柱子高度相近，用真实数据训练的一根略高。
show_plotly_with_alt(
    fig,
    "Two bar panels. The left panel shows three fidelity metrics on a common axis "
    "where lower is better: the scaled Sig-W1 distance, a taller KS statistic, and a "
    "mean error bar so close to zero it is barely visible. The right panel shows "
    "classifier accuracy for training on real and on synthetic data, two bars of "
    "similar height with the real-trained one slightly taller.",
)

# %% [markdown]
# **解读**：左图展示三项分布检验指标：基于签名的 Sig-W1 距离（为便于同图展示，数值除以 10）、边际分布的 Kolmogorov-Smirnov 统计量，以及真实样本与合成样本均值之差的绝对值。均值误差柱接近零是好现象，表示生成分布的中心位置正确，并非数值缺失。柱子之所以很低，是因为生成器学到了边际分布的位置。右图展示 TSTR 结果，即分别用真实数据和合成数据训练的分类器的准确率。两根柱子高度相近，说明合成数据保留了效用。如果用真实数据训练的分类器准确率明显更高，则说明合成数据缺少有助于区分类别的结构。评估单元格中输出的 TSTR 比率用一个数值概括了这项比较。

# %% [markdown]
# <a id="13b-additional-evaluation-metrics"></a>
#
# ## 13b. 其他评估指标
#
# 除 Sig-W1 外，我们还评估：
# - 自相关结构（ACF）
# - 跨资产相关性
# - 典型事实（峰度、偏度）


# %%
def compute_stylized_facts(paths: np.ndarray) -> dict:
    # 中文说明
    # 计算刻画金融资产收益率典型事实的统计量。
    """Compute stylized facts of financial returns."""
    # 将数据展平以得到边际分布
    returns = paths.flatten()

    # 基本统计量
    mean = np.mean(returns)
    std = np.std(returns)
    skew = stats.skew(returns)
    kurt = stats.kurtosis(returns)

    # 收益率及其平方的自相关函数（ACF）
    def acf(x, nlags=10):
        # 中文说明
        # 用简单方法计算自相关函数。
        """Simple ACF computation."""
        result = []
        x_centered = x - x.mean()
        var = np.var(x)
        for lag in range(nlags + 1):
            if lag == 0:
                result.append(1.0)
            else:
                result.append(np.corrcoef(x_centered[:-lag], x_centered[lag:])[0, 1])
        return np.array(result)

    acf_returns = acf(returns, nlags=5)
    acf_squared = acf(returns**2, nlags=5)

    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "kurtosis": kurt,
        "acf_returns_lag1": acf_returns[1] if len(acf_returns) > 1 else np.nan,
        "acf_squared_lag1": acf_squared[1] if len(acf_squared) > 1 else np.nan,
    }


print("=" * 70)
print("STYLIZED FACTS COMPARISON")
print("=" * 70)

real_facts = compute_stylized_facts(holdout_windows)
syn_facts = compute_stylized_facts(synthetic_holdout)

print("\n{:<25} {:>12} {:>12}".format("Metric", "Real", "Synthetic"))
print("-" * 50)
for key in real_facts:
    print(f"{key:<25} {real_facts[key]:>12.4f} {syn_facts[key]:>12.4f}")

# 比较互相关性
if n_assets >= 2:
    real_corr = np.corrcoef(holdout_windows[:, :, 0].flatten(), holdout_windows[:, :, 1].flatten())[
        0, 1
    ]
    syn_corr = np.corrcoef(
        synthetic_holdout[:, :, 0].flatten(), synthetic_holdout[:, :, 1].flatten()
    )[0, 1]
    # 显示文字：跨资产相关性：真实数据=`{real_corr:.4f}`，合成数据=`{syn_corr:.4f}`
    print(f"\nCross-asset correlation: Real={real_corr:.4f}, Synth={syn_corr:.4f}")

# %% [markdown]
# **解读**：典型事实的比较揭示了无条件 Sig-WGAN 的局限（此处计算的是*超额*峰度，因此高斯分布的值为 0）。生成器很好地匹配了边际分布的**均值和标准差**，但上面输出的高阶矩更接近高斯分布的取值：超额峰度下降，未能再现真实序列的厚尾；真实收益率的负偏度（不对称的暴跌风险）也没有得到再现；收益率平方的滞后 1 期自相关系数则降至接近零，而这一系数正是识别波动率聚集的标志。具体数值见上表。这是本笔记本的教学重点：匹配低阶期望签名可以确定分布的位置与尺度，但在这个单资产、签名深度为 4 的设置下，**不能**仅凭这一点还原收益率的高阶矩和时间依赖结构。条件 Sig-CWGAN 和更丰富的增强方法，正是为了更好地捕捉波动率聚集和厚尾。

# %% [markdown]
# <a id="14-save-outputs"></a>
#
# ## 14. 保存输出结果

# %%
# 输出目录
output_dir = get_output_dir(5, "sigcwgan")
checkpoint_subdir = "checkpoints"
checkpoint_dir = output_dir / checkpoint_subdir / "sigwgan_paper" / f"depth{CONFIG['sig_depth']}"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# 保存模型检查点
checkpoint = {
    "generator": generator.state_dict(),
    "expected_sig_real": expected_sig_real,
    "train_mean": train_mean.tolist(),  # 仅供参考（未使用归一化）
    "train_std": train_std.tolist(),  # 仅供参考（未使用归一化）
}
torch.save(checkpoint, checkpoint_dir / "checkpoint.pt")

# %%
# 保存元数据中的核心字段
metadata = {
    "version": "2.0",  # 与论文完全一致的实现
    "generator": {
        "name": "sigwgan_paper",
        "architecture": "LSTMGenerator",
        "paper": "Ni et al., Sig-Wasserstein GANs for Time Series Generation, Mathematical Finance 2024",
    },
    "training": {
        "created_at": datetime.now(UTC).isoformat(),
        "device": str(device),
        "random_seed": 42,
        "final_loss": float(training_losses[-1]),
        "best_loss": float(min(training_losses)),
    },
    "data": {
        "source": "sp500_index",
        "description": "S&P 500 daily log returns (paper-exact)",
        "start_date": CONFIG["start_date"],
        "end_date": CONFIG.get("end_date", "present"),
        "holdout_start": CONFIG["holdout_start"],
        "n_lags": int(CONFIG["n_lags"]),
        "n_features": int(n_assets),
        "n_total_days": int(n_total_days),
        "n_train_windows": int(len(train_windows)),
        "n_holdout_windows": int(len(holdout_windows)),
        "split_method": "temporal_at_date",
    },
    "normalization": {
        "method": "none",
        "note": "Paper uses raw log returns without normalization",
        "train_mean": train_mean.tolist(),
        "train_std": train_std.tolist(),
    },
}

# %%
# 保存元数据中的超参数、路径增强配置和评估结果
metadata["hyperparameters"] = {
    "sig_depth": int(CONFIG["sig_depth"]),
    "lstm_hidden_dim": int(CONFIG["lstm_hidden_dim"]),
    "lstm_n_layers": int(CONFIG["lstm_n_layers"]),
    "noise_dim": int(CONFIG["noise_dim"]),
    "total_steps": int(CONFIG["total_steps"]),
    "batch_size": int(CONFIG["batch_size"]),
    "learning_rate": float(CONFIG["learning_rate"]),
    "lr_scheduler_step": int(CONFIG["lr_scheduler_step"]),
    "lr_scheduler_gamma": float(CONFIG["lr_scheduler_gamma"]),
    "normalise_sig": bool(CONFIG["normalise_sig"]),
}
metadata["augmentation_pipeline"] = [
    {"name": "Scale", "scale": CONFIG["scale_factor"], "dim": CONFIG["scale_dim"]},
    {"name": "AddTime"},
    {"name": "LeadLag"},
    {"name": "VisiTrans", "type": "I"},
]
metadata["signature_spec"] = {
    "depth": int(CONFIG["sig_depth"]),
    "path_dim": compute_path_dim_paper(n_assets),
    "sig_dim": compute_sig_dim_paper(n_assets, CONFIG["sig_depth"]),
    "factorial_normalization": bool(CONFIG["normalise_sig"]),
}
metadata["evaluation"] = {
    "sig_w1": float(eval_results["sig_w1"]),
    "ks_statistic": float(eval_results["ks_statistic"]),
    "tstr_ratio": float(tstr_results["tstr_ratio"]),
    "paper_reference_sig_w1": 2.76,  # 用于比较
}

with open(checkpoint_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# %%
# 保存预先生成的样本（已采用对数收益率尺度，无需反归一化）
np.save(checkpoint_dir / "samples.npy", synthetic_paths.astype(np.float32))

# 显示文字：样本统计量（对数收益率尺度）：
print("\nSample statistics (log returns scale):")
# 显示文字：均值：`{synthetic_paths.mean():.6f}`，标准差：`{synthetic_paths.std():.6f}`
print(f"  Mean: {synthetic_paths.mean():.6f}, Std: {synthetic_paths.std():.6f}")
print(f"  Range: [{synthetic_paths.min():.6f}, {synthetic_paths.max():.6f}]")

# 保存留出集数据以供外部评估
np.save(checkpoint_dir / "holdout_returns.npy", holdout_returns_original)
np.save(checkpoint_dir / "train_returns.npy", returns_original)

# 显示文字：输出结果已保存至：
print("\nSaved outputs to:")
print(f"  {checkpoint_dir}/")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# **Sig-WGAN 的特点**：
#
# 1. **无需对抗训练**：期望签名充当“判别器”，
#    消除了模式崩溃和训练不稳定的问题
#
# 2. **有理论依据的距离**：路径签名为比较时间序列分布
#    提供了数学上严谨的方法
#
# 3. **阶乘归一化**：将签名各阶缩放到相近的数量级，
#    这对维持训练稳定、使损失值具有实际意义至关重要
#
# **遵循论文的设置**（Ni et al., Mathematical Finance 2024）。以下各项数值设置
# 均在靠近笔记本开头的 `CONFIG` 单元格中声明，
# 修改时只需在该处调整：
#
# 1. **生成器**：用布朗运动噪声驱动 LSTM。先用 `BROWNIAN_NOISE_SCALE` 缩放高斯增量，
#    再将增量累加成一条路径
#
# 2. **路径增强**：依次执行 Scale → AddTime → LeadLag → VisiTrans("I")。
#    VisiTrans 会改变路径数组的形状，因此笔记本前面的维数检查
#    同时输出签名的预期维数和实际维数
#
# 3. **阶乘归一化**：将第 *k* 阶的各项乘以 *k*!，使各阶的数量级相近。
#    如果不做这一步，高阶项的值会太小，
#    难以影响损失
#
# 4. **损失**：期望签名之差的均方根误差（RMSE），采用 L2 范数，
#    而非平方误差
#
# **与论文完全一致的数据来源**：
#
# 本实现现已采用与论文相同的数据：
# - 标普 500 指数每日收盘价（论文使用的 Oxford MAN 数据库现已停用）
# - 对数收益率：`log(close_t) - log(close_{t-1})`
# - 单一资产（论文中的 `.SPX`）
# - 时段：2005-01-01 至 2020-06-01
#
# **论文参考值**（Ni et al., 2024，基于标普 500 指数对数收益率）：
#
# 配置单元格将参考值声明为 `PAPER_REFERENCE`，评估单元格将其与本次运行得到的
# Sig-W1 和 TSTR 数值并列输出。
#
# Sig-W1 的尺度取决于签名深度、所选的增强方法以及输入序列的幅值，
# 因此只有这些设置一致时，与论文直接比较数值才有意义。
# 上方评估单元格输出的是本笔记本此次运行
# 实际得到的指标值。
#
# **局限性**：
#
# 1. **签名计算成本**：O(d^depth)，其中 d = 增强后的路径维数
# 2. **资产池较小**：深度为 4 时最多可处理 1-5 项资产（维数呈指数增长）
# 3. **单一资产**：论文仅在单资产时间序列上进行了演示
# 4. **高阶矩的保真度**：匹配低阶期望签名可以再现边际均值和方差，
#    但在这个深度为 4 的无条件生成设置下，合成数据的尾部不够厚，
#    偏度和波动率聚集也不够明显（见第 13b 节的
#    典型事实比较）
