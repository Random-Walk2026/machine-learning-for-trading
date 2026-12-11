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
# <a id="chapter-5-gt-gan---neural-odes-for-irregular-time-series"></a>
#
# # 第 5 章：GT-GAN - 用神经 ODE 处理不规则时间序列
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本笔记本实现了一个**受 GT-GAN 启发**的模型（基于 Jeon et al.，NeurIPS 2022），
# 使用**神经 ODE** 处理**时间戳天然不规则**的时间序列。
#
# **学习目标**：
# - 理解神经 ODE 如何利用连续动力学处理不规则的时间间隔
# - 实现一个能处理任意时间戳观测值的 GRU-ODE 编码器
# - 针对不规则序列，训练一个生成器和判别器均基于 ODE 的 GAN
# - 评估模型在未观测时刻的插值质量（GT-GAN 的独特能力）
# - 比较 GT-GAN 处理不规则数据的方法与固定时间网格生成器（TimeGAN、Sig-CWGAN）的方法
#
# **对应书中章节**：第 5 章第 5.5 节（用于金融时间序列的 GAN）- 本节将 GT-GAN
# 视为一种面向不规则观测、结合了 GAN 与连续时间建模的混合生成器。
#
# **预备知识**：熟悉 GAN（`01_timegan_pytorch.py`）和第 3 章的 K 线数据。
#
# <a id="key-innovation-genuine-irregularity"></a>
#
# ## 关键创新：处理真实的不规则性
#
# 其他笔记本使用规则时间网格上的日收益率，而 GT-GAN 专为**天然不规则**的数据设计。
# 这里使用第 3 章基于信息论构建的 K 线：
#
# - **成交笔数 K 线**：成交笔数固定 → K 线之间的时间间隔可变
# - **成交量 K 线**：成交量阈值固定 → K 线之间的时间间隔可变
# - **成交额 K 线**：美元成交额固定 → K 线之间的时间间隔可变
#
# 这些 K 线的时间戳确实不规则，这种不规则性源于市场交易活动，
# 并非人为随机遮蔽观测值的结果。
#
# <a id="neural-odes-the-key-innovation"></a>
#
# ## 神经 ODE：关键创新
#
# 离散递推采用如下形式：
#
# $$h_{t+1} = \text{RNN}(h_t, x_t)$$
#
# 神经 ODE 则定义连续动力学：
#
# $$\frac{dh}{dt} = f_\theta(h, t)$$
#
# 隐藏状态连续演化，可以在任意时刻查询。
# 因此，模型可以自然地处理以下任务：
# - 处理观测之间长短不一的时间间隔
# - 在任意指定的时间网格上插值
# - 在任意时间戳上生成数据
#
# <a id="model-architecture-simplified-gt-gan"></a>
#
# ## 模型架构（简化版 GT-GAN）
#
# GT-GAN 使用神经 ODE 对连续时间动力学建模：
# 1. **GRU-ODE 编码器**：将不规则观测映射到潜在空间
# 2. **ODE 生成器**：生成合成潜在轨迹
# 3. **ODE 判别器**：在潜在空间中区分真实数据与合成数据
# 4. **ODE 解码器**：从潜在空间重建观测值
#
# 完整架构图见 `figures/figure_5_12_gtgan_architecture.png`。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - **GT-GAN 论文**：Jeon et al. (2022). 《GT-GAN：利用生成对抗网络进行通用时间序列合成》（GT-GAN: General Purpose Time Series
#   Synthesis with Generative Adversarial Networks）。NeurIPS 2022.
# - **神经 ODE**：Chen et al. (2018). 《神经常微分方程》（Neural Ordinary Differential Equations）。
# - **信息 K 线**：López de Prado (2018). 《金融机器学习进展》（Advances in Financial Machine Learning）。
#
# ---
#
# <a id="warning-important-data-source-requirement"></a>
#
# ## 警告：数据来源的重要要求
#
# **GT-GAN 需要天然不规则的数据** - 处理这类数据是其核心设计目标。
#
# | 数据来源 | 是否天然不规则？ | 适用性 |
# |-------------|----------------------|-------------|
# | 第 3 章的 K 线数据 | [OK] 是（由交易活动驱动） | [OK] 理想 |
# | 备用合成数据 | 警告：模拟生成 | 警告：仅供演示 |
# | 日收益率 + 遮蔽 | [FAIL] 人为造成 | [FAIL] 不推荐 |
#
# **如果第 3 章的 K 线数据不可用**，本笔记本会改用合成 K 线，
# 其到达间隔服从对数正态分布。这可以演示神经 ODE 的架构，
# 但数据的统计特性是人为设定的。
#
# **用于生产环境时**：请确保第 3 章的市场微观结构 K 线数据可用。
# 先运行第 3 章的笔记本，生成成交笔数、成交量和成交额 K 线。
#
# <a id="what-this-run-reports"></a>
#
# ### 本次运行报告哪些结果
#
# 下方的评估单元格会输出三个反映运行结果的数值：自编码器完成编码再解码后的重建均方误差（MSE）、
# 与真实数据边际分布比较得到的 KS 统计量，以及 ODE 插值序列相对于真实 K 线序列的平滑度比值。
# 本次仅用小样本进行短时间训练，
# 因此这些数值用于展示架构的工作方式，
# 不能据此判断模型所能达到的质量。
#
# ---
#
# <a id="per-sample-time-integration"></a>
#
# ## 逐样本时间积分
#
# `ode_method` 用于从两种固定步长求解器中选择一种，两者都会按批次中
# 每一行各自的时间间隔推进该行的状态：
#
# - **欧拉法**：每步计算一次导数，更新式为 `h_new = h + dt * f(h)`。
# - **RK4**：每步计算四次导数，再按 `h + (dt / 6)(k1 + 2 k2 + 2 k3 + k4)` 组合。
#
# 两个漂移网络都不以时间为输入，因此每步的更新只取决于时间间隔的长度，
# 一列 `dt` 值就足以为每一行指定各自的步长。
# 下方的 `ode_evolve` 实现的就是这一操作。生成器仍使用 `torchdiffeq.odeint`，
# 因为其中整批样本确实共享同一个时间区间。该求解器对一批初始状态只接受一个时间网格，
# 因此不适用于各行时间网格不同的情况。
#
# 自适应求解器需要逐样本控制步长。GT-GAN 论文为此使用了
# `torchode`（Lienen & Günnemann, 2022），但它依赖的 `torchtyping`
# 与当前版本的 PyTorch 不兼容，因此配置单元格
# 只接受上述两种方法。
#
# **参考文献**：Lienen, M. & Günnemann, S. (2022). 《torchode：面向 PyTorch 的并行 ODE 求解器》（torchode: A Parallel ODE
# Solver for PyTorch）。https://arxiv.org/abs/2210.12375

# %%
# 中文说明
# GT-GAN — 基于神经 ODE 的不规则时间序列生成模型。
"""GT-GAN — Neural ODE-based generative model for irregular time series."""

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from IPython.display import Image, display
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchdiffeq import odeint
from tqdm import tqdm

from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# %% [markdown]
# <a id="gt-gan-architecture"></a>
#
# ## GT-GAN 架构
#
# GT-GAN 使用神经 ODE 对观测时间天然不规则的序列进行连续时间动力学建模。
# 与离散时间 RNN 不同，这里的隐藏状态连续演化，
# 可以在任意时刻查询。
# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "gtgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "gtgan_architecture.jpeg", width=800))


# 用于持久化保存模型的检查点路径
CHECKPOINT_PATH = get_output_dir(5, "gtgan") / "checkpoints" / "gtgan_model.pt"

# %% tags=["parameters"]
# 遵循论文的默认设置（Jeon et al.，NeurIPS 2022）
SEQ_LENGTH = 32
LATENT_DIM = 32
HIDDEN_DIM = 24
ODE_HIDDEN = 24
MAX_STEPS = 2000
BATCH_SIZE = 128
ODE_METHOD = "rk4"  # "euler" 或 "rk4"，两者都按每个样本各自的 dt 推进
N_BARS = 2000  # 备用合成 K 线的数量（第 3 章数据不可用时）
RETRAIN = False  # 设为 True 时，即使已有检查点也会重新训练
SEED = 42

# 本笔记本用这一重建 MSE 阈值判断自编码器是否表现良好。它用于
# 帮助解读输出的数值，并非论文报告的数值。
GOOD_RECONSTRUCTION_MSE = 0.01

# 进度条写入 stderr，而 papermill 会记录每次刷新，因此默认关闭进度条，
# 由训练循环将相同的数值输出到 stdout。设为 True 即可在交互模式下
# 查看长时间运行的训练进度。
PROGRESS_BARS = False

# %%
set_global_seeds(SEED)

# %%
# 第 3 章天然不规则 K 线数据的配置
CONFIG = {
    "bar_type": "dollar",
    "seed": SEED,
    "seq_length": SEQ_LENGTH,
    "features": ["close", "volume"],
    "latent_dim": LATENT_DIM,
    "hidden_dim": HIDDEN_DIM,
    "ode_hidden": ODE_HIDDEN,
    "max_steps": MAX_STEPS,
    "batch_size": BATCH_SIZE,
    "learning_rate": 1e-3,
    "ode_method": ODE_METHOD,
    "holdout_fraction": 0.2,
    # 架构发生变化时要提高版本号。检查点中没有其他字段能说明这些权重是用哪种架构拟合的，只要形状恰好吻合，旧权重就可能被加载。
    # 版本 2.1.0：解码器沿每条序列自身的时间戳进行积分。
    "weights_version": "2.2.0",
}

if CONFIG["ode_method"] not in {"euler", "rk4"}:
    raise ValueError(
        f"ode_method must be 'euler' or 'rk4', got {CONFIG['ode_method']!r}. An "
        "adaptive solver would pick its step sizes from one grid for the whole "
        "batch, which is what the irregular timestamps here are meant to avoid."
    )

# 显示文字：GT-GAN：步数=`{CONFIG['max_steps']}`，ODE=`{CONFIG['ode_method']}`
print(f"GT-GAN: Steps={CONFIG['max_steps']}, ODE={CONFIG['ode_method']}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用的设备：`{device}`
print(f"Using device: {device}")


# %% [markdown]
# <a id="data-chapter-3-information-theoretic-bars"></a>
#
# ## 数据：第 3 章基于信息论构建的 K 线
#
# GT-GAN 的神经 ODE 架构专为**真正不规则的时间戳**而设计。
# 第 3 章的信息 K 线就具有这一特性：
#
# | K 线类型 | 触发条件 | 到达间隔 |
# |----------|------------------|-------------------|
# | 成交笔数 K 线 | 每成交 N 笔 | 可变（由交易活动驱动） |
# | 成交量 K 线 | 每成交 V 股 | 可变（由流动性驱动） |
# | 成交额 K 线 | 每累计成交 $D | 可变（由成交金额驱动） |
#
# 这与对日收益率施加人为遮蔽有本质区别。


# %%
def generate_synthetic_irregular_bars(n_bars: int = 1000, seed: int = 42) -> pl.DataFrame:
    # 中文说明
    # 生成时间戳天然不规则的合成 K 线。
    #
    # 第 3 章的 K 线数据不可用时，将其用作备用数据。
    # 它模拟基于信息论构建的 K 线的统计特性。
    #
    # 警告：此模式仅供演示。合成 K 线的统计特性
    # 是人为设定的。用于生产环境时，请先运行第 3 章的笔记本，
    # 从市场数据生成真实的成交笔数、成交量和成交额 K 线。
    """
    Generate synthetic bars with naturally irregular timestamps.

    Used as fallback when Chapter 3 bar data is not available.
    Simulates the statistical properties of information-theoretic bars.

    WARNING: This is DEMO MODE ONLY. Synthetic bars have artificial
    statistical properties. For production use, run Chapter 3 notebooks
    first to generate real tick/volume/dollar bars from market data.
    """
    print("\n" + "=" * 70)
    # 显示文字：警告：演示模式：使用合成 K 线（第 3 章数据不可用）
    print("WARNING: DEMO MODE: Using synthetic bars (Chapter 3 data unavailable)")
    # 显示文字：结果仅供演示。用于生产环境时：
    print("    Results are illustrative only. For production:")
    # 显示文字：1. 先运行第 3 章的市场微观结构笔记本
    print("    1. Run Chapter 3 microstructure notebooks first")
    # 显示文字：2. 从真实市场数据生成成交笔数、成交量和成交额 K 线
    print("    2. Generate tick/volume/dollar bars from real market data")
    print("=" * 70 + "\n")
    rng = np.random.default_rng(seed)

    # 模拟不规则的到达间隔（与真实 K 线一样，服从对数正态分布）
    dt_mean = 60  # 相邻 K 线平均间隔 60 秒
    dt_std = 30  # 方差较大（符合成交额 K 线的实际情况）
    dt = rng.lognormal(np.log(dt_mean), np.log(1 + dt_std / dt_mean), n_bars)

    # 累加时间间隔得到时间戳
    timestamps = np.cumsum(dt)
    base_time = datetime(2024, 1, 2, 9, 30, tzinfo=UTC)  # 开盘时间
    timestamps_dt = [base_time + timedelta(seconds=int(t)) for t in timestamps]

    # 模拟 OHLCV 数据（几何布朗运动）
    returns = rng.normal(0.0001, 0.001, n_bars)  # 每根 K 线的收益率较小
    prices = 100 * np.exp(np.cumsum(returns))

    # 根据收盘价并加入噪声生成 OHLC 数据
    close = prices
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, n_bars))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, n_bars))

    # 成交量（与价格变动相关）
    volume = rng.exponential(1000, n_bars) * (1 + 10 * np.abs(returns))

    df = pl.DataFrame(
        {
            "timestamp": timestamps_dt,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume.astype(int),
        }
    )
    # 显示文字：已生成 `{len(df)}` 根不规则合成 K 线（第 3 章数据不可用）
    print(f"Generated {len(df)} synthetic irregular bars (Chapter 3 data unavailable)")
    return df


# %% [markdown]
# <a id="load-chapter-3-bar-data"></a>
#
# ### 加载第 3 章的 K 线数据
#
# 加载第 3 章市场微观结构笔记本中基于信息论生成的 K 线。
# 如果数据不可用，则改用合成 K 线。


# %%
def load_chapter3_bars(bar_type: str = "dollar") -> pl.DataFrame:
    # 中文说明
    # 从第 3 章的输出中加载基于信息论构建的 K 线。
    #
    # 参数：
    #     bar_type：取 'tick'、'volume'、'dollar' 之一
    #
    # 返回值：
    #     包含 OHLCV 各列和时间戳列的 DataFrame
    """
    Load information-theoretic bars from Chapter 3 output.

    Args:
        bar_type: One of 'tick', 'volume', 'dollar'

    Returns:
        DataFrame with OHLCV and timestamp columns
    """
    if bar_type not in ("tick", "volume", "dollar"):
        raise ValueError(f"bar_type must be one of 'tick', 'volume', 'dollar' (got {bar_type!r})")
    # 第 3 章的 Databento 笔记本将 K 线保存到 get_output_dir(3, "databento")
    bar_dir = get_output_dir(3, "databento")

    bar_path = bar_dir / f"NVDA_{bar_type}_bars.parquet"
    if not bar_path.exists():
        # 尚未运行第 3 章的笔记本时，改用合成数据
        return generate_synthetic_irregular_bars(n_bars=N_BARS)

    df = pl.read_parquet(bar_path)
    # 显示文字：已从第 3 章加载 `{len(df)}` 根 `{bar_type}` 类型的 K 线
    print(f"Loaded {len(df)} {bar_type} bars from Chapter 3")
    print(f"Columns: {df.columns}")

    return df


# %% [markdown]
# <a id="compute-inter-arrival-times"></a>
#
# ### 计算到达间隔
#
# 将 K 线时间戳归一化到 [0, 1] 范围，用于 ODE 积分。
# K 线之间长短不一的间隔正是 GT-GAN 的神经 ODE 所利用的关键信号。


# %%
def compute_inter_arrival_times(df: pl.DataFrame) -> np.ndarray:
    # 中文说明
    # 根据 K 线时间戳计算归一化的到达间隔。
    #
    # 返回 [0, 1] 范围内的时间值，用于 ODE 积分。
    """
    Compute normalized inter-arrival times from bar timestamps.

    Returns times in [0, 1] range for ODE integration.
    """
    # 获取以纳秒为单位的时间戳
    timestamps = df.select("timestamp").to_numpy().flatten()

    # 转换为数值（自时间戳起算点以来的纳秒数）
    if hasattr(timestamps[0], "value"):
        # datetime64 对象
        times_ns = np.array([t.value for t in timestamps], dtype=np.float64)
    else:
        # 已经是数值类型
        times_ns = timestamps.astype(np.float64)

    # 归一化到 [0, 1]，用于 ODE 积分
    times_norm = (times_ns - times_ns.min()) / (times_ns.max() - times_ns.min() + 1e-10)

    return times_norm.astype(np.float32)


# %% [markdown]
# <a id="create-irregular-sequences"></a>
#
# ### 创建不规则序列
#
# 在 K 线数据上滑动窗口以创建训练序列，并保留每个序列内
# 归一化后的时间戳，以体现不规则的观测间隔。


# %%
def create_irregular_sequences(
    df: pl.DataFrame, features: list[str], seq_length: int, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 创建序列及其对应的不规则时间戳。
    #
    # 参数：
    #     df：包含 K 线数据的 DataFrame
    #     features：用作特征的列名
    #     seq_length：每个序列的 K 线数量
    #     times：每根 K 线的归一化时间戳
    #
    # 返回值：
    #     sequences：形状为 (n_seq, seq_length, n_features)
    #     seq_times：形状为 (n_seq, seq_length) - 每个序列内的归一化时间
    """
    Create sequences with their associated irregular timestamps.

    Args:
        df: DataFrame with bar data
        features: Column names to use as features
        seq_length: Number of bars per sequence
        times: Normalized timestamps for each bar

    Returns:
        sequences: Shape (n_seq, seq_length, n_features)
        seq_times: Shape (n_seq, seq_length) - normalized times per sequence
    """
    # 提取特征矩阵
    data = df.select(features).to_numpy().astype(np.float32)

    n_sequences = len(data) - seq_length + 1
    n_features = len(features)

    sequences = np.zeros((n_sequences, seq_length, n_features), dtype=np.float32)
    seq_times = np.zeros((n_sequences, seq_length), dtype=np.float32)

    for i in range(n_sequences):
        sequences[i] = data[i : i + seq_length]
        # 将每个序列内的时间归一化到 [0, 1]
        t_seq = times[i : i + seq_length]
        t_norm = (t_seq - t_seq.min()) / (t_seq.max() - t_seq.min() + 1e-10)
        # 确保时间戳严格递增（遇到重复时间戳时加上一个很小的正数）
        for j in range(1, len(t_norm)):
            if t_norm[j] <= t_norm[j - 1]:
                t_norm[j] = t_norm[j - 1] + 1e-6
        seq_times[i] = t_norm

    return sequences, seq_times


# %% [markdown]
# <a id="prepare-training-data"></a>
#
# ### 准备训练数据
#
# 加载 K 线，计算到达间隔，将数据划分为训练集和留出集，
# 再创建归一化序列作为模型输入。

# %%
# 加载数据
df = load_chapter3_bars(CONFIG["bar_type"])
global_times = compute_inter_arrival_times(df)

# 计算到达间隔的统计量
dt = np.diff(global_times)
# 显示文字：到达间隔统计量（时间已归一化到 [0,1]）：
print("\nInter-arrival time statistics (normalized [0,1]):")
# 显示文字：均值：`{dt.mean():.6f}`，标准差：`{dt.std():.6f}`
print(f"  Mean: {dt.mean():.6f}, Std: {dt.std():.6f}")
# 显示文字：最小值：`{dt.min():.6f}`，最大值：`{dt.max():.6f}`
print(f"  Min: {dt.min():.6f}, Max: {dt.max():.6f}")
# 显示文字：变异系数（标准差/均值）：`{dt.std() / dt.mean():.2f}`
print(f"  CV (std/mean): {dt.std() / dt.mean():.2f}")

# 按时间顺序划分训练集和留出集
n_total = len(df)
n_holdout = int(n_total * CONFIG["holdout_fraction"])
n_train = n_total - n_holdout

df_train = df.head(n_train)
df_holdout = df.tail(n_holdout)
times_train = global_times[:n_train]
times_holdout = global_times[n_train:]

# 显示文字：训练集与留出集划分：
print("\nTrain/Holdout split:")
# 显示文字：训练集：`{n_train}` 根 K 线
print(f"  Training: {n_train} bars")
# 显示文字：留出集：`{n_holdout}` 根 K 线
print(f"  Holdout: {n_holdout} bars")

# 从训练数据创建序列
sequences, seq_times = create_irregular_sequences(
    df_train, CONFIG["features"], CONFIG["seq_length"], times_train
)
n_features = len(CONFIG["features"])

# 将特征归一化到 [0, 1]，以稳定训练
seq_min = sequences.min(axis=(0, 1), keepdims=True)
seq_max = sequences.max(axis=(0, 1), keepdims=True)
sequences_norm = (sequences - seq_min) / (seq_max - seq_min + 1e-8)

# 显示文字：已创建 `{len(sequences)}` 个训练序列
print(f"\nCreated {len(sequences)} training sequences")
# 显示文字：序列数组形状：`{sequences.shape}`
print(f"Sequence shape: {sequences.shape}")
# 显示文字：时间数组形状：`{seq_times.shape}`
print(f"Time shape: {seq_times.shape}")

# 保存归一化参数
norm_params = {"min": seq_min.squeeze(), "max": seq_max.squeeze()}

# CONFIG 指定了特征和窗口，但并未标识 K 线数据本身。如果已运行第 3 章的笔记本，
# 就使用该章生成的 K 线，否则使用备用的合成 K 线。
# 根据数据计算的摘要值可以区分这两种运行。
_data_digest = hashlib.sha256(np.ascontiguousarray(sequences))
_data_digest.update(np.ascontiguousarray(seq_times))
CONFIG["data_digest"] = _data_digest.hexdigest()[:16]


# %% [markdown]
# <a id="neural-ode-components"></a>
#
# ## 神经 ODE 组件
#
# 核心组件是一个定义导数的神经网络：
#
# $$\frac{dh}{dt} = f_\theta(h)$$
#
# 给定初始状态 $h(t_0)$，ODE 求解器向前积分，得到：
#
# $$h(t) = h(t_0) + \int_{t_0}^{t} f_\theta(h(s)) \, ds$$
#
# 这样就可以在**任意**时刻查询隐藏状态，而不局限于离散时间步。


# %% [markdown]
# <a id="odefunc-dynamics-network"></a>
#
# ### ODEFunc：动力学网络
#
# 该网络定义 `torchdiffeq` 使用的导数 $dh/dt = f_\theta(h)$。
# 它给出了决定潜在状态如何随时间连续演化的核心“物理规律”。


# %%
class ODEFunc(nn.Module):
    # 中文说明
    # 定义 ODE 动力学的神经网络：dh/dt = f(h, t)。
    #
    # 这就是潜在空间的“物理规律”，描述了状态如何随时间演化。
    """
    Neural network defining the ODE dynamics: dh/dt = f(h, t).

    This is the "physics" of our latent space - how states evolve over time.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 计算导数 dh/dt（torchdiffeq 接口）。
        """Compute derivative dh/dt (torchdiffeq interface)."""
        return self.net(h)


# %% [markdown]
# <a id="advancing-a-batch-by-its-own-inter-arrival-times"></a>
#
# ### 按各样本自身的到达间隔推进批次中的状态
#
# `torchdiffeq.odeint` 对整个批次使用同一时间网格进行积分，因此，如果一批序列的
# 观测时刻各不相同，就必须先将它们归并到同一网格，
# 才能传入求解器。这会丢失不规则时间戳原本承载的信息，
# 所以下面的推进操作为每一行单独传入一个 `dt`。两个漂移网络都忽略
# $t$，因此可以逐行指定步长：一个时间区间内的状态变化取决于
# 区间的长度，与它在时间轴上的位置无关。


# %%
def ode_evolve(func: nn.Module, h: torch.Tensor, dt: torch.Tensor, method: str) -> torch.Tensor:
    # 中文说明
    # 按各行自己的 ``dt`` 推进 ``h`` 的每一行。
    #
    # 参数：
    #     func：函数签名为 ``(t, y)`` 的漂移网络，必须忽略 ``t``
    #     h：状态，形状为 (batch, hidden_dim)
    #     dt：每一行的步长，形状为 (batch,)
    #     method："euler"（计算一次导数）或 "rk4"（计算四次导数）
    #
    # 返回值：
    #     推进一步后的状态，形状与 ``h`` 相同
    """
    Advance each row of ``h`` by its own ``dt``.

    Args:
        func: Drift network with the ``(t, y)`` signature; must ignore ``t``
        h: State, shape (batch, hidden_dim)
        dt: Step width per row, shape (batch,)
        method: "euler" (one derivative evaluation) or "rk4" (four)

    Returns:
        State after the step, same shape as ``h``
    """
    dt = dt.unsqueeze(-1)
    zero = torch.zeros((), device=h.device)

    if method == "euler":
        return h + dt * func(zero, h)

    k1 = func(zero, h)
    k2 = func(zero, h + 0.5 * dt * k1)
    k3 = func(zero, h + 0.5 * dt * k2)
    k4 = func(zero, h + dt * k3)
    return h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# %% [markdown]
# <a id="gru-ode-cell-continuous-time-gru"></a>
#
# ### GRU-ODE 单元：连续时间 GRU
#
# 该单元将离散的 GRU 更新（在观测时刻）与连续的 ODE 演化（在相邻观测之间）
# 结合起来。每个样本的隐藏状态按自身的到达间隔演化，
# 不对批次内的间隔取平均。该方法基于 De Brouwer et al. (2019)。


# %%
class GRUODECell(nn.Module):
    # 中文说明
    # GRU-ODE：逐样本处理 dt 的连续时间 GRU。
    #
    # 当观测到达时，使用 GRU 的门控机制更新隐藏状态。
    # 在两次观测之间，使用 ``ode_evolve`` 推进状态，使每个样本
    # 都按自身的到达间隔演化。
    #
    # 参考文献：De Brouwer et al. (2019)《GRU-ODE-Bayes》
    """
    GRU-ODE: A continuous-time version of GRU with per-sample dt handling.

    When an observation arrives, update the hidden state using GRU gates.
    Between observations, evolve the state using ``ode_evolve``, so each sample
    steps by its own inter-arrival time.

    Reference: De Brouwer et al. (2019) "GRU-ODE-Bayes"
    """

    def __init__(self, input_dim: int, hidden_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ode_method = ode_method

        # 用于在观测到达时更新状态的 GRU 门控机制
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # 用于连续演化的 ODE 函数
        self.ode_func = ODEFunc(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        dt_per_sample: torch.Tensor,
    ) -> torch.Tensor:
        # 中文说明
        # 处理一个时间步：ODE 演化 + GRU 更新。
        #
        # 参数：
        #     x：观测值，形状为 (batch, input_dim)
        #     h：上一隐藏状态，形状为 (batch, hidden_dim)
        #     dt_per_sample：每个样本自上一步以来经过的时间，形状为 (batch,)
        #
        # 返回值：
        #     更新后的隐藏状态
        """
        Process one timestep: ODE evolution + GRU update.

        Args:
            x: Observation, shape (batch, input_dim)
            h: Previous hidden state, shape (batch, hidden_dim)
            dt_per_sample: Time since last step for each sample, shape (batch,)

        Returns:
            Updated hidden state
        """
        # dt 为零的行保持原状态，因为这一步的状态增量中
        # 每一项都含有因子 dt。
        h = ode_evolve(self.ode_func, h, dt_per_sample, self.ode_method)

        # 在观测时刻执行 GRU 更新
        combined = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.W_z(combined))
        r = torch.sigmoid(self.W_r(combined))
        h_tilde = torch.tanh(self.W_h(torch.cat([x, r * h], dim=1)))
        h_new = (1 - z) * h + z * h_tilde

        return h_new


# %% [markdown]
# <a id="encoder-and-decoder"></a>
#
# ## 编码器与解码器


# %%
class ODEEncoder(nn.Module):
    # 中文说明
    # 使用 GRU-ODE 将不规则时间序列编码为潜在表示。
    """
    Encode irregular time series to latent representation using GRU-ODE.
    """

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.gru_ode = GRUODECell(input_dim, hidden_dim, ode_method=ode_method)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        times: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 中文说明
        # 将不规则序列编码为潜在分布。
        #
        # 参数：
        #     x：观测值，形状为 (batch, seq_len, input_dim)
        #     times：观测时刻，形状为 (batch, seq_len)
        #
        # 返回值：
        #     mu, logvar：潜在分布的参数
        """
        Encode irregular sequence to latent distribution.

        Args:
            x: Observations, shape (batch, seq_len, input_dim)
            times: Observation times, shape (batch, seq_len)

        Returns:
            mu, logvar: Latent distribution parameters
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)

        for t in range(seq_len):
            # 逐样本计算 dt（不在批次内取平均）
            if t > 0:
                dt_per_sample = times[:, t] - times[:, t - 1]
            else:
                dt_per_sample = torch.zeros(batch_size, device=device)
            # 将数值限制在非负范围内
            dt_per_sample = torch.clamp(dt_per_sample, min=0.0)
            h = self.gru_ode(x[:, t], h, dt_per_sample)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar


# %% [markdown]
# <a id="ode-decoder"></a>
#
# ### ODE 解码器
#
# 使用神经 ODE 使隐藏状态连续演化，从而在给定的查询时刻
# 将潜在表示解码为时间序列的观测值。


# %%
class ODEDecoder(nn.Module):
    # 中文说明
    # 使用神经 ODE 将潜在表示解码为时间序列。
    """
    Decode latent representation to time series using Neural ODE.
    """

    def __init__(
        self, latent_dim: int, hidden_dim: int, output_dim: int, ode_method: str = "euler"
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ode_method = ode_method

        self.fc_init = nn.Linear(latent_dim, hidden_dim)
        self.ode_func = ODEFunc(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 将潜在编码解码为给定时刻的观测值。
        #
        # 参数：
        #     z：潜在编码，形状为 (batch, latent_dim)
        #     times：查询时刻，形状为 (batch, n_times)
        #
        # 返回值：
        #     观测值，形状为 (batch, n_times, output_dim)
        """
        Decode latent code to observations at given times.

        Args:
            z: Latent code, shape (batch, latent_dim)
            times: Query times, shape (batch, n_times)

        Returns:
            Observations, shape (batch, n_times, output_dim)
        """
        h = torch.tanh(self.fc_init(z))

        # 每一行都从固定的时间原点零开始，沿自身的查询时刻积分。
        # create_irregular_sequences 将每个窗口的起点都设在零时刻。如果改以首次查询时刻为起点，
        # 中点处的解码结果就无法与观测时刻的解码结果比较。
        prev = torch.zeros_like(times[:, 0])

        states = []
        for k in range(times.shape[1]):
            dt = torch.clamp(times[:, k] - prev, min=0.0)
            h = ode_evolve(self.ode_func, h, dt, self.ode_method)
            states.append(h)
            prev = times[:, k]

        return self.fc_out(torch.stack(states, dim=1))


# %% [markdown]
# <a id="generator-and-discriminator"></a>
#
# ## 生成器与判别器
#
# GAN 的组件在潜在空间中工作。生成器通过神经 ODE
# 将噪声映射为潜在编码，而判别器使用相同的 GRU-ODE 架构
# 判断序列是真实的还是合成的。

# %% [markdown]
# <a id="ode-generator"></a>
#
# ### ODE 生成器
#
# 通过神经 ODE 让初始状态随时间演化，从而将随机噪声映射为潜在编码。
# 这条 ODE 轨迹实现了一个学习得到的非线性变换。


# %%
class ODEGenerator(nn.Module):
    # 中文说明
    # 使用神经 ODE 从噪声生成潜在轨迹。
    """Generate latent trajectories from noise using Neural ODE."""

    def __init__(self, noise_dim: int, latent_dim: int, hidden_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.noise_dim = noise_dim
        self.ode_method = ode_method

        self.fc_init = nn.Linear(noise_dim, hidden_dim)
        self.ode_func = ODEFunc(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 从噪声生成潜在编码。
        """Generate latent code from noise."""
        device = z.device

        h0 = torch.tanh(self.fc_init(z))
        t_span = torch.linspace(0, 1, 5, device=device)
        h_trajectory = odeint(self.ode_func, h0, t_span, method=self.ode_method)
        h_final = h_trajectory[-1]

        return self.fc_out(h_final)


# %% [markdown]
# <a id="ode-discriminator"></a>
#
# ### ODE 判别器
#
# 使用 GRU-ODE 按照不规则时间戳处理序列，
# 并输出真假分类结果。能利用观测时间间隔，
# 正是它与标准 GRU 判别器的区别。


# %%
class ODEDiscriminator(nn.Module):
    # 中文说明
    # 使用基于 ODE 的方法区分真实序列和合成序列。
    """Discriminate real vs fake sequences using ODE-based processing."""

    def __init__(self, input_dim: int, hidden_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru_ode = GRUODECell(input_dim, hidden_dim, ode_method=ode_method)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 判断序列是真实的还是合成的。
        """Classify sequence as real or fake."""
        batch_size, seq_len, _ = x.shape
        device = x.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)

        for t in range(seq_len):
            # 逐样本计算 dt（不在批次内取平均）
            if t > 0:
                dt_per_sample = times[:, t] - times[:, t - 1]
            else:
                dt_per_sample = torch.zeros(batch_size, device=device)
            dt_per_sample = torch.clamp(dt_per_sample, min=0.0)
            h = self.gru_ode(x[:, t], h, dt_per_sample)

        return self.fc_out(h)


# %% [markdown]
# <a id="gt-gan-model"></a>
#
# ## GT-GAN 模型


# %%
class GTGAN(nn.Module):
    # 中文说明
    # 受 GT-GAN 启发、用于处理不规则时间戳序列的模型。
    #
    # 与 TimeGAN 的主要区别在于，它显式建模观测之间长短不一的时间间隔 dt。
    """
    GT-GAN-inspired model for time series with irregular timestamps.

    Key difference from TimeGAN: explicitly models variable dt between observations.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        noise_dim: int,
        ode_method: str = "euler",
    ):
        super().__init__()

        self.encoder = ODEEncoder(input_dim, hidden_dim, latent_dim, ode_method=ode_method)
        self.decoder = ODEDecoder(latent_dim, hidden_dim, input_dim, ode_method=ode_method)
        self.generator = ODEGenerator(noise_dim, latent_dim, hidden_dim, ode_method=ode_method)
        self.discriminator = ODEDiscriminator(input_dim, hidden_dim, ode_method=ode_method)

        self.latent_dim = latent_dim
        self.noise_dim = noise_dim

    def encode(self, x: torch.Tensor, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, times)

    def decode(self, z: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        return self.decoder(z, times)

    def generate(self, batch_size: int, times: torch.Tensor, device: torch.device) -> torch.Tensor:
        noise = torch.randn(batch_size, self.noise_dim, device=device)
        z = self.generator(noise)
        return self.decode(z, times)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


# %% [markdown]
# <a id="reusing-a-checkpoint-and-when-not-to"></a>
#
# ### 何时可以复用检查点，何时应重新训练
#
# 训练的开销较大，因此，只要已有匹配的检查点，就会加载它。
# 问题在于怎样才算匹配。下方的 `CHECKPOINT_IDENTITY` 列出了所有影响权重的设置，
# 其中也包括 `data_digest`，因为 `CONFIG` 只指定了特征和窗口，
# 没有标识切分窗口所用的 K 线数据。
#
# 在读者最可能遇到的运行顺序中，数据摘要尤其重要。如果第 3 章的输出不存在，
# 本笔记本就会改用合成 K 线，因此首次运行时用备用数据训练，
# 而运行过第 3 章的笔记本后再运行时，读到的就是真实 K 线。如果没有数据摘要，
# 第二次运行就会加载用备用数据训练的权重。它还会沿用检查点中的
# 缩放参数，而上面的 `sequences_norm` 已按新的 K 线数据进行了缩放，
# 这会导致留出集比较所用的数据与训练数据采用不同的尺度。
# 如果摘要不匹配，就重新训练，这是让两者保持一致的唯一做法。


# %%
# 初始化模型
model = GTGAN(
    input_dim=n_features,
    hidden_dim=CONFIG["hidden_dim"],
    latent_dim=CONFIG["latent_dim"],
    noise_dim=CONFIG["latent_dim"],
    ode_method=CONFIG["ode_method"],
).to(device)

# 显示文字：GT-GAN 参数总数：`{sum((p.numel() for p in model.parameters())):,}`
print(f"GT-GAN parameters: {sum(p.numel() for p in model.parameters()):,}")

# 检查是否已有检查点
SKIP_TRAINING = False
_saved = (
    torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    if CHECKPOINT_PATH.exists() and not RETRAIN
    else None
)
if _saved is not None and "history" not in _saved:
    # 显示文字：`{CHECKPOINT_PATH}` 处的检查点创建于支持保存损失历史之前，现重新训练，以便在训练进度一节绘制相应图表。
    print(
        f"\nCheckpoint at {CHECKPOINT_PATH} predates loss-history saving; retraining so "
        "the training-progress section has its figure."
    )
    _saved = None

# 此处每项设置都会影响权重，因此，只要有一项取值不同，对应检查点保存的就不是本次运行的模型。
# 其中有几项是 papermill 参数。如果不做这项检查，只要形状仍然匹配，
# 使用第二组设置运行时就会加载第一组设置训练出的权重。
CHECKPOINT_IDENTITY = (
    "seq_length",
    "features",
    "latent_dim",
    "hidden_dim",
    "ode_hidden",
    "max_steps",
    "batch_size",
    "learning_rate",
    "ode_method",
    "holdout_fraction",
    "weights_version",
    "data_digest",
    "seed",
)
if _saved is not None:
    saved_config = _saved.get("config", {})
    mismatched = {
        key: (saved_config.get(key), CONFIG[key])
        for key in CHECKPOINT_IDENTITY
        if saved_config.get(key) != CONFIG[key]
    }
    if mismatched:
        # 显示文字：`{CHECKPOINT_PATH}` 处的检查点是在不同设置下训练得到的：
        print(f"\nCheckpoint at {CHECKPOINT_PATH} was fitted under different settings:")
        for key, (was, now) in mismatched.items():
            # 显示文字：`{key}`：检查点中的值为 `{was!r}`，本次运行的值为 `{now!r}`
            print(f"  {key}: checkpoint {was!r}, this run {now!r}")
        print("Retraining.")
        _saved = None
if _saved is not None:
    # 显示文字：正在从 `{CHECKPOINT_PATH}` 加载检查点
    print(f"\nLoading checkpoint from: {CHECKPOINT_PATH}")
    checkpoint = _saved
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.decoder.load_state_dict(checkpoint["decoder"])
    model.generator.load_state_dict(checkpoint["generator"])
    model.discriminator.load_state_dict(checkpoint["discriminator"])
    norm_params = {
        "min": np.array(checkpoint["scaler"]["min"]),
        "max": np.array(checkpoint["scaler"]["max"]),
    }
    training_losses = checkpoint["history"]
    # 显示文字：检查点加载成功，跳过训练
    print("Checkpoint loaded successfully - skipping training")
    SKIP_TRAINING = True
else:
    if RETRAIN:
        # 显示文字：RETRAIN=True：从头训练
        print("\nRETRAIN=True: Training from scratch")
    else:
        # 显示文字：未在 `{CHECKPOINT_PATH}` 找到检查点
        print(f"\nNo checkpoint found at: {CHECKPOINT_PATH}")
        # 显示文字：正在从头训练...
        print("Training from scratch...")


# %% [markdown]
# <a id="training-loop"></a>
#
# ## 训练循环


# %%
def train_gtgan(
    model: GTGAN,
    sequences: np.ndarray,
    times: np.ndarray,
    config: dict,
    device: torch.device,
) -> dict:
    # 中文说明
    # 在不规则时间序列上训练 GT-GAN 模型。
    #
    # 按照 Jeon et al.（NeurIPS 2022）的方法，训练按更新步数（10000 步）计，
    # 而非按完整遍历训练集的轮数计。
    """
    Train GT-GAN model on irregular time series.

    Per Jeon et al. (NeurIPS 2022): Step-based training (10000 steps)
    instead of epoch-based.
    """
    opt_ae = optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder.parameters()),
        lr=config["learning_rate"],
    )
    opt_g = optim.Adam(model.generator.parameters(), lr=config["learning_rate"])
    opt_d = optim.Adam(model.discriminator.parameters(), lr=config["learning_rate"])

    seq_tensor = torch.FloatTensor(sequences)
    time_tensor = torch.FloatTensor(times)
    dataset = TensorDataset(seq_tensor, time_tensor)
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

    losses = {"recon": [], "d_real": [], "d_fake": [], "g": []}

    # 遵循 Jeon et al. 的做法，按更新步数训练（不按遍历训练集的轮数计）
    total_steps = config.get("max_steps", 10000)

    # 显示文字：正在训练 GT-GAN，共 `{total_steps}` 步...
    print(f"\nTraining GT-GAN for {total_steps} steps...")
    # 显示文字：序列数：`{len(sequences)}`，特征数：`{sequences.shape[-1]}`
    print(f"  Sequences: {len(sequences)}, Features: {sequences.shape[-1]}")
    # 显示文字：批量大小：`{config['batch_size']}`，学习率：`{config['learning_rate']}`
    print(f"  Batch size: {config['batch_size']}, Learning rate: {config['learning_rate']}")

    # 创建可无限循环遍历各批次的迭代器
    def infinite_dataloader():
        while True:
            yield from dataloader

    data_iter = infinite_dataloader()
    pbar = tqdm(
        range(total_steps), desc=f"Training ({total_steps} steps)", disable=not PROGRESS_BARS
    )

    for step in pbar:
        batch_seq, batch_time = next(data_iter)
        batch_seq = batch_seq.to(device)
        batch_time = batch_time.to(device)
        batch_size = batch_seq.shape[0]

        # 阶段 1：自编码器
        opt_ae.zero_grad()
        mu, logvar = model.encode(batch_seq, batch_time)
        z = model.reparameterize(mu, logvar)
        recon = model.decode(z, batch_time)
        recon_loss = nn.functional.mse_loss(recon, batch_seq)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        ae_loss = recon_loss + 0.1 * kl_loss
        ae_loss.backward()
        opt_ae.step()

        # 阶段 2：判别器
        opt_d.zero_grad()
        d_real = model.discriminator(batch_seq, batch_time)
        loss_d_real = nn.functional.binary_cross_entropy_with_logits(
            d_real, torch.ones_like(d_real)
        )
        with torch.no_grad():
            fake_seq = model.generate(batch_size, batch_time, device)
        d_fake = model.discriminator(fake_seq, batch_time)
        loss_d_fake = nn.functional.binary_cross_entropy_with_logits(
            d_fake, torch.zeros_like(d_fake)
        )
        loss_d = loss_d_real + loss_d_fake
        loss_d.backward()
        opt_d.step()

        # 阶段 3：生成器
        opt_g.zero_grad()
        fake_seq = model.generate(batch_size, batch_time, device)
        d_fake = model.discriminator(fake_seq, batch_time)
        loss_g = nn.functional.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
        loss_g.backward()
        opt_g.step()

        # 记录损失
        losses["recon"].append(recon_loss.item())
        losses["d_real"].append(loss_d_real.item())
        losses["d_fake"].append(loss_d_fake.item())
        losses["g"].append(loss_g.item())

        if step % max(1, total_steps // 10) == 0:
            report = {
                "Recon": f"{recon_loss.item():.4f}",
                "D_real": f"{loss_d_real.item():.3f}",
                "G": f"{loss_g.item():.3f}",
            }
            pbar.set_postfix(report)
            # set_postfix 的输出只在进度条中显示，因此关闭进度条时，
            # 会将同样的数值写入标准输出，使其出现在渲染结果中。
            if not PROGRESS_BARS:
                fields = "  ".join(f"{k}: {v}" for k, v in report.items())
                print(f"  Step {step}/{total_steps}  {fields}", flush=True)

    # 显示文字：训练完成！
    print("Training complete!")
    return losses


# %% [markdown]
# <a id="run-training"></a>
#
# ### 运行训练
#
# 按步数训练，每隔固定步数记录一次进度。

# %%
if not SKIP_TRAINING:
    training_losses = train_gtgan(model, sequences_norm, seq_times, CONFIG, device)

    # 训练后保存检查点
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_data = {
        "encoder": model.encoder.state_dict(),
        "decoder": model.decoder.state_dict(),
        "generator": model.generator.state_dict(),
        "discriminator": model.discriminator.state_dict(),
        "scaler": {
            "min": norm_params["min"].tolist(),
            "max": norm_params["max"].tolist(),
        },
        "config": CONFIG,
        # 训练进度图使用这些损失记录绘图。如果不保存它们，下次从检查点加载模型时，
        # 训练进度一节就不会显示图形。
        "history": training_losses,
    }
    torch.save(checkpoint_data, CHECKPOINT_PATH)
    # 显示文字：检查点已保存至：`{CHECKPOINT_PATH}`
    print(f"\nCheckpoint saved to: {CHECKPOINT_PATH}")


# %% [markdown]
# <a id="training-progress"></a>
#
# ## 训练进度


# %%
if training_losses["recon"]:  # 仅在有训练损失记录时绘图
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Reconstruction Loss", "Adversarial Losses"]
    )

    fig.add_trace(
        go.Scatter(y=training_losses["recon"], mode="lines", name="Reconstruction"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(y=training_losses["d_real"], mode="lines", name="D (real)"), row=1, col=2
    )
    fig.add_trace(
        go.Scatter(y=training_losses["d_fake"], mode="lines", name="D (fake)"), row=1, col=2
    )
    fig.add_trace(go.Scatter(y=training_losses["g"], mode="lines", name="Generator"), row=1, col=2)

    # 显示文字：GT-GAN 训练进度（自然形成的不规则时间戳）
    fig.update_layout(
        title_text="GT-GAN Training Progress (Naturally Irregular Timestamps)",
        template="ml4t",
        height=400,
    )
    # 显示文字：两幅图展示 GT-GAN 的训练曲线，横轴为训练步数。左图中，重构损失在最初几百步急剧下降，随后在零附近保持平稳。右图同时展示判别器在真实序列和合成序列上的损失，以及生成器的损失。大约在训练的前半程，三条曲线反复交错出现尖峰，随后趋于同一水平，并保持平稳直至训练结束。
    show_plotly_with_alt(
        fig,
        "Two panels of GT-GAN training curves against step. The left panel shows the "
        "reconstruction loss dropping steeply over the first few hundred steps and "
        "then running flat near zero. The right panel shows the discriminator's losses "
        "on real and on fake sequences together with the generator loss; all three "
        "spike against one another in bursts through roughly the first half of training "
        "and then settle onto a common flat level that holds to the end.",
    )

# %% [markdown]
# **解读**：重构损失应稳步下降，表明自编码器学会了通过 ODE
# 瓶颈压缩并重构不规则序列。各项对抗损失（判别器对真实序列的损失、
# 判别器对合成序列的损失、生成器损失）应上下波动并大致保持平衡。
# 如果判别器占据主导地位（判别器损失接近 0），生成器就得不到有用的梯度。
# 下方会打印重构均方误差（MSE），并将其与
# `GOOD_RECONSTRUCTION_MSE` 比较。当误差低于该阈值时，自编码器已学会从潜在表示还原输入，
# GAN 组件则在进一步优化这一潜在空间。

# %% [markdown]
# <a id="generate-synthetic-irregular-sequences"></a>
#
# ## 生成不规则合成序列
#
# 训练会抽取随机数，而加载检查点不会，因此执行到这里时，
# 两条路径下的 torch 随机数生成器状态不同。这样一来，首次训练权重时与
# 日后重新加载同一组权重时，输入生成器的潜在噪声和评估流程中的随机初始值都会不同。
# 即使模型、数据和种子都相同，报告的得分也会不同。
# 这一差异已经实际测得：在此处重新设置种子之前，训练路径和加载路径
# 使用同一组权重却得出了不同的 TSTR 比率。
# 在这里重设种子，两条路径的结果才会一致。

# %%
set_global_seeds(SEED)


# %%
def generate_synthetic(
    model: GTGAN, n_samples: int, times: torch.Tensor, device: torch.device
) -> np.ndarray:
    # 中文说明
    # 在给定时间点生成合成序列。
    """Generate synthetic sequences at given time points."""
    model.eval()
    with torch.no_grad():
        synthetic = model.generate(n_samples, times, device)
    model.train()
    return synthetic.cpu().numpy()


# %% [markdown]
# <a id="choosing-the-sequences-to-evaluate-against"></a>
#
# ### 选择用于评估的对照序列
#
# 这些序列来自步长为一的滚动窗口，因此前 N 个窗口分别从连续的 N 根 K 线开始。
# 这相当于反复截取同一段行情，而非从整段行情中取出 N 个样本，
# 于是平静或剧烈波动的一周就可能代表整个时期。下文各项比较均以
# 随机抽取的 `real_eval` 为对照，并在这批样本各自的时间网格上生成
# 合成序列，使真实序列与合成序列一一配对。

# %%
N_SYNTHETIC = min(200, len(sequences_norm))
eval_rng = np.random.default_rng(SEED)
eval_idx = eval_rng.choice(len(sequences_norm), size=N_SYNTHETIC, replace=False)
real_eval = sequences_norm[eval_idx]
sample_times = torch.FloatTensor(seq_times[eval_idx]).to(device)
synthetic_sequences = generate_synthetic(model, N_SYNTHETIC, sample_times, device)

# 显示文字：已生成 `{len(synthetic_sequences)}` 条合成序列
print(f"\nGenerated {len(synthetic_sequences)} synthetic sequences")
print(f"Shape: {synthetic_sequences.shape}")


# %% [markdown]
# <a id="evaluation"></a>
#
# ## 评估
#
# <a id="fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ### 保真度：使用 PCA 和 t-SNE 进行可视化比较
#
# 我们将真实序列和合成序列都投影到 2 维空间，以评估生成器是否覆盖了
# 数据流形上与真实序列相同的区域。

# %%
fig = plot_fidelity_comparison(
    real_eval,
    synthetic_sequences,
    title="GT-GAN: Real vs Synthetic Distribution",
    n_samples=min(200, N_SYNTHETIC),
    flatten_method="flatten",  # 将不规则序列展平以便比较
)
# 显示文字：两幅散点图使用同一批展平后的序列，左图采用 PCA，右图采用 t-SNE，每幅图都叠加显示真实样本点和合成样本点。两图中，合成点都沿一条窄带分布，而真实点则散落在窄带以外。在 PCA 图中，窄带位于同一高度，水平延伸，仅覆盖第一主成分取值范围的一部分，真实点则散布在整幅图中。在 t-SNE 图中，窄带从左向右倾斜下降，真实点在窄带上方和左侧形成彼此分离的簇，在其右端上方也形成一个簇，几乎没有真实点落在窄带下方。
show_with_alt(
    fig,
    "Two scatter panels of the same flattened sequences, PCA on the left and t-SNE on "
    "the right, each overlaying real points and synthetic ones. In both panels the "
    "synthetic points lie along a narrow band while the real points fall away from it. "
    "In the PCA panel the band is horizontal, at one height and covering part of the "
    "first component's range, with the real points scattered across the whole panel. In "
    "the t-SNE panel it is a diagonal band falling from left to right, and the real "
    "points form separate clusters above and to the left of it and one cluster above "
    "its right end; almost none sit below it.",
)

# %% [markdown]
# **解读**：两个点云覆盖的区域不同。在两幅图中，合成序列都投影到一条窄带上，
# 而真实序列落在其他位置。当生成器生成的是一组彼此相似的序列时，
# 投影后就会呈现这种形态。
# 这两幅图都不能作为定量测量：二维投影可能将模型无法区分的两组数据分开，
# 也可能掩盖模型很容易发现的差异。
# 本笔记本稍后报告的判别得分对同一问题给出了定量结果。
# 紧接着的插值一节考察另一个问题：
# 在输入序列未提供观测的时刻，解码器能否返回合理的值？

# %% [markdown]
# <a id="interpolation-at-arbitrary-timestamps"></a>
#
# ### 在任意时间戳处插值
#
# GT-GAN 的一项关键能力是可以在任意时间戳处查询模型，不限于已有观测的时刻。


# %%
def evaluate_interpolation(
    model: GTGAN,
    sequences: np.ndarray,
    times: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> dict:
    # 中文说明
    # 评估模型在任意时间戳处插值的能力。
    #
    # 先对序列进行编码，再分别在以下时刻解码：
    # 1. 原始观测时刻（重构）
    # 2. 相邻观测时刻的中点（插值）
    """
    Evaluate model's ability to interpolate at arbitrary timestamps.

    We encode a sequence, then decode at:
    1. Original timestamps (reconstruction)
    2. Midpoint timestamps (interpolation)
    """
    model.eval()

    n_test = min(50, len(sequences))
    test_idx = rng.choice(len(sequences), size=n_test, replace=False)
    test_seq = torch.FloatTensor(sequences[test_idx]).to(device)
    test_time = torch.FloatTensor(times[test_idx]).to(device)

    with torch.no_grad():
        mu, logvar = model.encode(test_seq, test_time)
        z = model.reparameterize(mu, logvar)
        recon = model.decode(z, test_time)

        # 在相邻观测时刻的中点插值
        midpoint_times = (test_time[:, :-1] + test_time[:, 1:]) / 2
        interp = model.decode(z, midpoint_times)

    recon = recon.cpu().numpy()
    interp = interp.cpu().numpy()
    test_seq_np = test_seq.cpu().numpy()

    # 重构误差
    recon_mse = np.mean((recon - test_seq_np) ** 2)

    # 插值应落在相邻观测值“之间”（平滑度检查）
    interp_smoothness = np.mean(np.abs(np.diff(interp, axis=1)))
    real_smoothness = np.mean(np.abs(np.diff(test_seq_np, axis=1)))

    model.train()

    return {
        "reconstruction_mse": recon_mse,
        "interpolation_smoothness": interp_smoothness,
        "real_smoothness": real_smoothness,
        "smoothness_ratio": interp_smoothness / (real_smoothness + 1e-8),
    }


interp_results = evaluate_interpolation(model, sequences_norm, seq_times, device, eval_rng)

# 显示文字：=== 插值评估 ===
print("\n=== Interpolation Evaluation ===")
recon = interp_results["reconstruction_mse"]
# 显示文字：重构 MSE：`{recon:.6f}`
print(f"Reconstruction MSE: {recon:.6f}")
# 显示文字：`{('clears' if recon < GOOD_RECONSTRUCTION_MSE else 'above')}` GOOD_RECONSTRUCTION_MSE 阈值 `{GOOD_RECONSTRUCTION_MSE}`
print(
    f"  {'clears' if recon < GOOD_RECONSTRUCTION_MSE else 'above'} the "
    f"GOOD_RECONSTRUCTION_MSE bar of {GOOD_RECONSTRUCTION_MSE}"
)
# 显示文字：插值平滑度：`{interp_results['interpolation_smoothness']:.6f}`
print(f"Interpolation smoothness: {interp_results['interpolation_smoothness']:.6f}")
# 显示文字：真实数据平滑度：`{interp_results['real_smoothness']:.6f}`
print(f"Real data smoothness: {interp_results['real_smoothness']:.6f}")
# 显示文字：平滑度比率（插值/真实数据）：`{interp_results['smoothness_ratio']:.2f}`
print(f"Smoothness ratio (interp/real): {interp_results['smoothness_ratio']:.2f}")

# %% [markdown]
# **解读**：平滑度比率接近一，表示基于 ODE 的插值在相邻步之间的变化幅度
# 与真实数据大致相同，说明模型学到了连续动力学，而非简单地对相邻点取平均。
# 比率远低于一表示过度平滑，即 ODE 的变化不够灵活，跟不上数据的变化。
# 比率大于一则表示插值带有噪声。
# 重构 MSE 衡量输入经过编码和解码后的还原程度，
# 上方将其与判断重构质量所用的阈值一并列出。

# %% [markdown]
# <a id="statistical-comparison"></a>
#
# ## 统计特性比较


# %%
def evaluate_statistics(real: np.ndarray, synthetic: np.ndarray) -> dict:
    # 中文说明
    # 比较统计特性。
    """Compare statistical properties."""
    real_flat = real.reshape(-1, real.shape[-1])
    syn_flat = synthetic.reshape(-1, synthetic.shape[-1])

    # 对每个特征进行 KS 检验
    ks_stats = []
    for i in range(real.shape[-1]):
        ks, _ = stats.ks_2samp(real_flat[:, i], syn_flat[:, i])
        ks_stats.append(ks)

    # 相关结构（有多个特征时）
    if real.shape[-1] > 1:
        real_corr = np.corrcoef(real_flat.T)
        syn_corr = np.corrcoef(syn_flat.T)
        corr_error = np.mean(np.abs(real_corr - syn_corr))
    else:
        corr_error = 0.0

    return {
        "mean_ks": np.mean(ks_stats),
        "max_ks": np.max(ks_stats),
        "correlation_error": corr_error,
    }


stats_results = evaluate_statistics(real_eval, synthetic_sequences)

# 显示文字：=== 统计评估 ===
print("\n=== Statistical Evaluation ===")
# 显示文字：KS 统计量均值：`{stats_results['mean_ks']:.4f}`
print(f"Mean KS statistic: {stats_results['mean_ks']:.4f}")
# 显示文字：KS 统计量最大值：`{stats_results['max_ks']:.4f}`
print(f"Max KS statistic: {stats_results['max_ks']:.4f}")
# 显示文字：相关系数误差：`{stats_results['correlation_error']:.4f}`
print(f"Correlation error: {stats_results['correlation_error']:.4f}")

# %% [markdown]
# **解读**：KS 统计量衡量两个分布的差异，分布完全相同时为零，
# 完全分离时为一。用小样本训练的生成模型通常会得到中等大小的值，
# 表明两个分布部分吻合。
# 只用几百根 K 线训练时，出现较高的值并不意外。仅凭这一点不能断定模型失效，
# 它反映出一条较短的不规则序列所包含的分布结构信息很少。
# 相关系数误差衡量的是特征之间的协方差
# 得到保留的程度。

# %% [markdown]
# <a id="visualization-real-vs-synthetic-with-irregular-timestamps"></a>
#
# ## 可视化：比较不规则时间戳上的真实序列与合成序列


# %%
def plot_irregular_sequences(
    real_seq: np.ndarray,
    real_times: np.ndarray,
    synthetic_seq: np.ndarray,
    feature_idx: int = 0,
) -> go.Figure:
    # 中文说明
    # 使用各序列实际的不规则时间戳绘图。
    """Visualize sequences with their actual irregular timestamps."""
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=["Real (Irregular Timestamps)", "Synthetic (Generated)"],
        shared_xaxes=True,
    )

    fig.add_trace(
        go.Scatter(
            x=real_times,
            y=real_seq[:, feature_idx],
            mode="lines+markers",
            name="Real",
            line=dict(color=COLORS["blue"]),
            marker=dict(size=4),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=real_times,  # 使用相同的时间戳以便比较
            y=synthetic_seq[:, feature_idx],
            mode="lines+markers",
            name="Synthetic",
            line=dict(color=COLORS["copper"]),
            marker=dict(size=4),
        ),
        row=2,
        col=1,
    )

    # 两幅配对图使用相同的纵轴刻度，以便直观比较波动范围。
    real_vals = real_seq[:, feature_idx]
    synth_vals = synthetic_seq[:, feature_idx]
    y_lo = float(min(real_vals.min(), synth_vals.min()))
    y_hi = float(max(real_vals.max(), synth_vals.max()))
    pad = 0.05 * (y_hi - y_lo if y_hi > y_lo else 1.0)
    shared_range = [y_lo - pad, y_hi + pad]

    # 显示文字：GT-GAN：生成时间间隔自然变化的不规则时间序列
    fig.update_layout(
        title_text="GT-GAN: Naturally Irregular Time Series Generation",
        template="ml4t",
        height=500,
        xaxis2_title="Normalized Time",
        yaxis_title=CONFIG["features"][feature_idx],
        yaxis2_title=CONFIG["features"][feature_idx],
        yaxis=dict(range=shared_range),
        yaxis2=dict(range=shared_range),
    )
    # 横坐标为零的参考线使用模板中的藏蓝色，与真实序列同色，
    # 在绘图区内显示为一条竖线，容易被误认为是数据。
    fig.update_xaxes(zeroline=False)

    return fig


# `synthetic_sequences[i]` 是在 `eval_idx[i]` 的时间网格上生成的，
# 因此必须使用同一索引提取真实窗口及其时间戳。
sample_idx = 0
fig = plot_irregular_sequences(
    real_eval[sample_idx],
    seq_times[eval_idx[sample_idx]],
    synthetic_sequences[sample_idx],
)
# 显示文字：上下两幅图共用时间轴和纵轴刻度，均按相同的不规则观测时刻绘制，因此各观测点的标记上下一一对齐。上图展示收盘价特征的一个真实窗口，价格在窄幅区间内反复改变方向。下图展示在同一时间网格上解码得到的合成序列。曲线从首个观测时刻平滑上升至最后一个时刻，起初较陡，随后趋于平缓，全程没有出现上图那样的反转，在共用纵轴上跨越的范围也大得多。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a time axis and a vertical scale, both plotted at the "
    "same irregular observation times so their markers line up column for column. The "
    "upper panel is one real window of the close feature, a walk that reverses "
    "direction repeatedly within a narrow band. The lower panel is the synthetic "
    "sequence decoded on that same grid, a smooth curve rising from the first "
    "observation to the last, steeply at first and then flattening, with none of the "
    "reversals above it and covering far more of the shared vertical scale.",
)

# %% [markdown]
# **解读**：两幅图的观测时刻相同，因为时间网格是传给
# `generate_synthetic` 的参数，并非模型的输出。
# 因此，这幅图无法说明 GT-GAN 能否重现由信息驱动的 K 线的到达过程：
# 模型直接获得了这一过程，无须自行生成。两幅图在相同的纵轴刻度上，
# 将解码器在真实窗口各时间戳处返回的值，
# 与该窗口对应时刻的实际观测值进行比较。
#
# 在这个窗口内，两条序列在波动范围和方向变化上都有差异。真实序列始终处于窄幅区间内，
# 在观测之间反复改变方向。合成序列则一路上升，跨越了共用纵轴的大部分范围，
# 一次也没有反转。解码器输出的是 ODE 在查询点之间演化的状态，
# 只要拟合的动力学是平滑的，相应区间的输出也会平滑。
# 因此，单个窗口只能提出平滑度的问题，还不足以给出结论。
# 本笔记本前面的插值一节对此进行了定量评估：
# 先在观测时刻解码，再在相邻观测时刻的中点解码，
# 并将各自的平滑度与真实序列的平滑度并列报告。

# %% [markdown]
# <a id="evaluation-gt-gan-protocol"></a>
#
# ## 评估：GT-GAN 评估方案
#
# **参考文献**：Jeon et al. (2022)《GT-GAN：通用时间序列合成》（GT-GAN: General Purpose Time Series Synthesis）[NeurIPS 2022]
#
# GT-GAN 的评估沿用 TimeGAN 的方案，并重点考察以下方面：
# 1. **判别得分**：分类器能否区分真实序列与合成序列？
# 2. **预测得分（TSTR）**：用合成数据训练，在真实留出集上预测
# 3. **插值质量**：GT-GAN 特有的评估，衡量不规则时间戳处的重构质量
#
# GT-GAN 的主要优势是能处理自然形成的不规则数据。我们评估模型能否
# 同时保留数据的统计特性和不规则的时间间隔模式。


# %%
def gtgan_paper_evaluation(
    model: GTGAN,
    train_sequences: np.ndarray,
    train_times: np.ndarray,
    holdout_df: pl.DataFrame,
    holdout_times: np.ndarray,
    norm_params: dict,
    config: dict,
    device: torch.device,
    rng: np.random.Generator,
) -> dict:
    # 中文说明
    # 按照 Jeon et al. (2022) 的方法评估 GT-GAN。
    #
    # 评估项目：
    # 1. 判别能力：区分真实序列与合成序列的准确率
    # 2. 预测能力（TSTR）：用合成数据训练，在真实留出集上预测
    # 3. 插值能力：在不规则时间戳处重构（GT-GAN 特有）
    #
    # 返回值：
    #     包含全部评估指标的字典
    """
    Evaluation for GT-GAN following Jeon et al. (2022).

    Evaluates:
    1. Discriminative: Real/fake classification accuracy
    2. Predictive (TSTR): Train on synthetic, predict on real holdout
    3. Interpolation: Reconstruction at irregular timestamps (GT-GAN specific)

    Returns:
        Dictionary with all evaluation metrics
    """
    results = {}
    model.eval()

    # 从留出集创建用于评估的序列
    holdout_data = holdout_df.select(config["features"]).to_numpy().astype(np.float32)
    holdout_seq, holdout_seq_times = create_irregular_sequences(
        holdout_df, config["features"], config["seq_length"], holdout_times
    )

    # 使用训练集的归一化参数对留出集进行归一化
    holdout_seq_norm = (holdout_seq - norm_params["min"]) / (
        norm_params["max"] - norm_params["min"] + 1e-8
    )

    # 生成合成序列
    # 随机抽取窗口的原因与上文相同：连续的滚动窗口只覆盖一段行情，
    # 而下文每项评分中参与比较的双方都会用到这些片段。
    n_eval = min(len(holdout_seq_norm), len(train_sequences), 100)
    train_idx = rng.choice(len(train_sequences), size=n_eval, replace=False)
    holdout_idx = rng.choice(len(holdout_seq_norm), size=n_eval, replace=False)
    sample_times_tensor = torch.FloatTensor(train_times[train_idx]).to(device)

    with torch.no_grad():
        synthetic_eval = model.generate(n_eval, sample_times_tensor, device).cpu().numpy()

    # 将数据展平以供 sklearn 使用
    real_flat = train_sequences[train_idx].reshape(n_eval, -1)
    syn_flat = synthetic_eval.reshape(n_eval, -1)
    holdout_flat = holdout_seq_norm[holdout_idx].reshape(n_eval, -1)

    # --- 1. 判别得分 ---
    # 训练分类器以区分真实序列与合成序列
    X_disc = np.vstack([real_flat, syn_flat])
    y_disc = np.array([1] * len(real_flat) + [0] * len(syn_flat))

    # 打乱顺序并划分数据集
    idx = np.random.permutation(len(X_disc))
    X_disc, y_disc = X_disc[idx], y_disc[idx]
    split = int(0.8 * len(X_disc))

    clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    clf.fit(X_disc[:split], y_disc[:split])

    disc_acc = accuracy_score(y_disc[split:], clf.predict(X_disc[split:]))
    disc_auc = roc_auc_score(y_disc[split:], clf.predict_proba(X_disc[split:])[:, 1])

    results["discriminative"] = {
        "accuracy": float(disc_acc),
        "auc": float(disc_auc),
        "interpretation": "Closer to 0.5 = better (indistinguishable)",
    }

    # 显示文字：判别得分：
    print("\n  Discriminative Score:")
    # 显示文字：准确率：`{disc_acc:.3f}`（目标：~0.5）
    print(f"    Accuracy: {disc_acc:.3f} (target: ~0.5)")
    # 显示文字：AUC：`{disc_auc:.3f}`（目标：~0.5）
    print(f"    AUC: {disc_auc:.3f} (target: ~0.5)")

    # --- 2. 预测得分（TSTR）---
    # 任务：预测下一时间步的值（遵循 TimeGAN 评估方案）
    def create_prediction_data(sequences):
        X = sequences[:, :-1, :].reshape(len(sequences), -1)
        y = sequences[:, -1, 0]  # 预测最后一个时间步的第一个特征值
        return X, y

    X_real_train, y_real_train = create_prediction_data(train_sequences[train_idx])
    X_syn, y_syn = create_prediction_data(synthetic_eval)
    X_holdout, y_holdout = create_prediction_data(holdout_seq_norm[holdout_idx])

    # TRTR：用真实数据训练，在真实数据上测试（基准）
    reg_trtr = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
    reg_trtr.fit(X_real_train, y_real_train)
    pred_trtr = reg_trtr.predict(X_holdout)
    mae_trtr = np.mean(np.abs(pred_trtr - y_holdout))

    # TSTR：用合成数据训练，在真实数据上测试
    reg_tstr = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
    reg_tstr.fit(X_syn, y_syn)
    pred_tstr = reg_tstr.predict(X_holdout)
    mae_tstr = np.mean(np.abs(pred_tstr - y_holdout))

    mae_ratio = mae_tstr / (mae_trtr + 1e-8)

    results["predictive"] = {
        "mae_trtr": float(mae_trtr),
        "mae_tstr": float(mae_tstr),
        "mae_ratio": float(mae_ratio),
        "interpretation": "Ratio ~1.0 = good (synthetic preserves predictive patterns)",
    }

    # 显示文字：预测得分（TSTR）：
    print("\n  Predictive Score (TSTR):")
    # 显示文字：MAE（TRTR 基准）：`{mae_trtr:.4f}`
    print(f"    MAE (TRTR baseline): {mae_trtr:.4f}")
    print(f"    MAE (TSTR): {mae_tstr:.4f}")
    # 显示文字：比率：`{mae_ratio:.2f}`x（目标：~1.0）
    print(f"    Ratio: {mae_ratio:.2f}x (target: ~1.0)")

    # --- 3. 插值质量（GT-GAN 特有）---
    # 对真实序列编码，在原观测时刻解码，以衡量重构质量
    test_seq = torch.FloatTensor(train_sequences[train_idx]).to(device)
    test_times = torch.FloatTensor(train_times[train_idx]).to(device)

    with torch.no_grad():
        mu, logvar = model.encode(test_seq, test_times)
        z = model.reparameterize(mu, logvar)
        recon = model.decode(z, test_times)

    recon_mse = float(torch.mean((recon - test_seq) ** 2).cpu())

    # 在相邻观测时刻的中点插值（不规则数据特有）
    midpoint_times = (test_times[:, :-1] + test_times[:, 1:]) / 2
    with torch.no_grad():
        interp = model.decode(z, midpoint_times)

    # 平滑度：插值应落在相邻真实值“之间”
    interp_np = interp.cpu().numpy()
    test_np = test_seq.cpu().numpy()

    # 检查插值是否落在相邻真实值所界定的范围内（允许一定容差）
    lower = np.minimum(test_np[:, :-1], test_np[:, 1:])
    upper = np.maximum(test_np[:, :-1], test_np[:, 1:])
    bounded_fraction = np.mean((interp_np >= lower - 0.1) & (interp_np <= upper + 0.1))

    results["interpolation"] = {
        "reconstruction_mse": recon_mse,
        "bounded_fraction": float(bounded_fraction),
        "interpretation": "Higher bounded_fraction = smoother interpolation",
    }

    # 显示文字：插值质量（GT-GAN 特有）：
    print("\n  Interpolation Quality (GT-GAN specific):")
    # 显示文字：重构 MSE：`{recon_mse:.6f}`
    print(f"    Reconstruction MSE: {recon_mse:.6f}")
    # 显示文字：界内插值比例：`{bounded_fraction:.1%}`（插值落在相邻观测值所定界限内的比例）
    print(f"    Bounded fraction: {bounded_fraction:.1%} (interpolations within adjacent bounds)")

    model.train()
    return results


# %% [markdown]
# <a id="run-evaluation"></a>
#
# ### 运行评估
#
# 执行完整的 GT-GAN 评估方案，计算判别得分、
# 预测得分（TSTR），并评估插值质量。

# %%
# 运行评估
print("=" * 70)
# 显示文字：评估（GT-GAN 方案）
print("EVALUATION (GT-GAN Protocol)")
print("=" * 70)
# 显示文字：参考文献：Jeon et al. (2022), NeurIPS 2022
print("\nReference: Jeon et al. (2022), NeurIPS 2022")
# 显示文字：采用 TimeGAN 评估方案 + GT-GAN 插值指标
print("Following TimeGAN protocol + GT-GAN interpolation metrics")

paper_results = gtgan_paper_evaluation(
    model=model,
    train_sequences=sequences_norm,
    train_times=seq_times,
    holdout_df=df_holdout,
    holdout_times=times_holdout,
    norm_params=norm_params,
    config=CONFIG,
    device=device,
    rng=eval_rng,
)

# 汇总
print("\n" + "=" * 70)
print("EVALUATION SUMMARY")
print("=" * 70)
# 显示文字：| 指标                | 数值    | 目标   | 状态 |
# |-----------------------|----------|----------|--------|
# | 判别准确率    | `{paper_results['discriminative']['accuracy']:.3f}`    | ~0.50    | `{('[OK]' if abs(paper_results['discriminative']['accuracy'] - 0.5) < 0.15 else 'WARNING')}` |
# | 判别 AUC    | `{paper_results['discriminative']['auc']:.3f}`    | ~0.50    | `{('[OK]' if abs(paper_results['discriminative']['auc'] - 0.5) < 0.15 else 'WARNING')}` |
# | TSTR MAE 比率        | `{paper_results['predictive']['mae_ratio']:.2f}`x    | ~1.0x    | `{('[OK]' if 0.7 < paper_results['predictive']['mae_ratio'] < 1.5 else 'WARNING')}` |
# | 界内插值比例 | `{paper_results['interpolation']['bounded_fraction']:.1%}`   | >70%     | `{('[OK]' if paper_results['interpolation']['bounded_fraction'] > 0.7 else 'WARNING')}` |
print(f"""
| Metric                | Value    | Target   | Status |
|-----------------------|----------|----------|--------|
| Discriminative Acc    | {paper_results["discriminative"]["accuracy"]:.3f}    | ~0.50    | {"[OK]" if abs(paper_results["discriminative"]["accuracy"] - 0.5) < 0.15 else "WARNING"} |
| Discriminative AUC    | {paper_results["discriminative"]["auc"]:.3f}    | ~0.50    | {"[OK]" if abs(paper_results["discriminative"]["auc"] - 0.5) < 0.15 else "WARNING"} |
| TSTR MAE Ratio        | {paper_results["predictive"]["mae_ratio"]:.2f}x    | ~1.0x    | {"[OK]" if 0.7 < paper_results["predictive"]["mae_ratio"] < 1.5 else "WARNING"} |
| Interpolation Bounded | {paper_results["interpolation"]["bounded_fraction"]:.1%}   | >70%     | {"[OK]" if paper_results["interpolation"]["bounded_fraction"] > 0.7 else "WARNING"} |
""")

# %% [markdown]
# **解读**：这四行结果应结合起来看，不能只挑其中几行。判别准确率和 AUC
# 都达到最大值，说明分类器可以毫无差错地区分合成序列与真实序列。
# 无论合成序列保留了哪些特征，都不足以骗过专门寻找两者差异的模型。
# TSTR 比率落在评估方案允许的范围之外，说明在真实序列上预测时，
# 用合成序列训练的预测器比用真实数据训练的预测器误差更大，
# 具体倍数见上表。这两项结果回答的是不同的问题：
# 分类器能够完全区分两组数据，并不能说明合成数据保留了多少可用于预测的结构。
# 界内插值比例超过了阈值，
# 但它实际检验的范围比名称暗示的要窄。
# 计算时，先对一个真实窗口编码，再在每对相邻观测时刻的中点解码，
# 检查解码值是否落在两个相邻真实值所界定的区间内，
# 并在区间两侧各加上固定容差。该容差大于上文插值一节打印的
# 相邻观测值之间的平均差距，
# 因此判为合格的区间宽度主要来自容差，只有较小部分来自数据本身。
# 此外，解码所用的潜在表示来自对真实窗口的编码，
# 因此只有这一行指标的计算完全没有运行生成器。
# 由此可见，达标项与未达标项并不矛盾：它们考察的是不同问题。
# 舍弃未达标项而只保留达标项，就成了根据结果挑选指标。
#
# `MAX_STEPS` 设为两千步，对抗训练时间较短。训练进度图显示，
# 早在训练结束前，三项对抗损失就已经稳定在同一水平。
# 如果要把这些数值作为 GT-GAN 本身的特性来引用，而不仅是描述本次训练的结果，
# 首先应延长训练。

# %% [markdown]
# <a id="save-outputs"></a>
#
# ## 保存输出结果


# %%
output_dir = get_output_dir(5, "gtgan")
checkpoint_dir = output_dir / "checkpoints" / "gtgan" / f"nvda_{CONFIG['bar_type']}_bars"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# 保存模型检查点
checkpoint = {
    "model": model.state_dict(),
    "norm_min": norm_params["min"].tolist(),
    "norm_max": norm_params["max"].tolist(),
}
torch.save(checkpoint, checkpoint_dir / "checkpoint.pt")

# %%
# 构建训练元数据
metadata = {
    "version": "2.0",
    "generator": {
        "name": "gtgan",
        "version": CONFIG["weights_version"],
        "paper": "Jeon et al., GT-GAN: General Purpose Time Series Synthesis, NeurIPS 2022",
        "data_type": "naturally_irregular",
    },
    "training": {
        "created_at": datetime.now(UTC).isoformat(),
        "device": str(device),
        "random_seed": 42,
    },
    "data": {
        "source": "chapter3_information_bars",
        "bar_type": CONFIG["bar_type"],
        "symbol": "NVDA",
        "features": CONFIG["features"],
        "n_features": n_features,
        "seq_length": CONFIG["seq_length"],
        "n_train_bars": n_train,
        "n_holdout_bars": n_holdout,
        "n_sequences": len(sequences),
        "n_synthetic_samples": N_SYNTHETIC,
    },
    "hyperparameters": {
        "latent_dim": CONFIG["latent_dim"],
        "hidden_dim": CONFIG["hidden_dim"],
        "max_steps": CONFIG["max_steps"],  # 按照 Jeon et al. 的方法按步数训练
        "batch_size": CONFIG["batch_size"],
        "learning_rate": CONFIG["learning_rate"],
        "ode_method": CONFIG["ode_method"],
    },
}

# %%
# 添加评估指标并保存元数据
metadata["evaluation"] = {
    "reconstruction_mse": float(interp_results["reconstruction_mse"]),
    "smoothness_ratio": float(interp_results["smoothness_ratio"]),
    "mean_ks": float(stats_results["mean_ks"]),
    "correlation_error": float(stats_results["correlation_error"]),
    # 评估指标（GT-GAN 方案）
    "discriminative_accuracy": float(paper_results["discriminative"]["accuracy"]),
    "discriminative_auc": float(paper_results["discriminative"]["auc"]),
    "predictive_mae_ratio": float(paper_results["predictive"]["mae_ratio"]),
    "interpolation_bounded_fraction": float(paper_results["interpolation"]["bounded_fraction"]),
}

with open(checkpoint_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# %%
# 保存反归一化后的合成样本
samples_denorm = (
    synthetic_sequences * (norm_params["max"] - norm_params["min"]) + norm_params["min"]
)
np.save(checkpoint_dir / "samples.npy", samples_denorm.astype(np.float32))
np.save(checkpoint_dir / "sample_times.npy", seq_times[eval_idx].astype(np.float32))

# 显示文字：输出结果已保存至：`{checkpoint_dir}`/
print(f"\nSaved outputs to: {checkpoint_dir}/")
# 显示文字：- checkpoint.pt（模型权重）
print("  - checkpoint.pt (model weights)")
# 显示文字：- metadata.json（训练信息）
print("  - metadata.json (training info)")
# 显示文字：- samples.npy（`{N_SYNTHETIC}` 条合成序列）
print(f"  - samples.npy ({N_SYNTHETIC} synthetic sequences)")
# 显示文字：- sample_times.npy（不规则时间戳）
print("  - sample_times.npy (irregular timestamps)")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# **GT-GAN 处理不规则数据的特点**：
#
# 1. **自然形成的不规则性**：使用第 3 章基于信息论构建的 K 线，其时间戳的间隔
#    自然变化（并非通过人为掩蔽产生）
# 2. **连续动力学**：神经 ODE 对状态在相邻观测之间的演化进行建模
# 3. **灵活生成**：可以在任意时间戳处生成数据，不限于训练时的时间网格
# 4. **感知时间间隔的判别**：判别器会考虑观测之间不规则的时间间隔
#
# **与其他生成器的比较**：
#
# | 生成器 | 时间网格 | 最适用的场景 |
# |-----------|-----------|----------|
# | TimeGAN | 固定 | 按日或按小时规则采样的数据 |
# | Tail-GAN | 固定 | 尾部风险情景 |
# | Sig-CWGAN | 固定 | 多资产相关性 |
# | Diffusion-TS | 固定 | 高维数据 |
# | **GT-GAN** | **可变** | **自然形成的不规则数据**（按成交笔数或成交量采样的 K 线） |
#
# **应用场景**：
#
# - 采样间隔可变的高频数据（按成交笔数或成交量采样的 K 线）
# - 交易时段不同的多资产数据
# - 为使用不规则采样数据的策略生成回测情景
