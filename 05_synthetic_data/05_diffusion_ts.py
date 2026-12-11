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
# <a id="diffusion-ts-interpretable-diffusion-with-conditional-generation"></a>
#
# # Diffusion-TS：可解释的扩散模型与条件生成
#
# **第 5 章：合成数据生成**
# **对应小节**：第 5.6 节（用于金融时间序列的扩散模型）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **推荐使用 GPU**：本笔记本用 PyTorch/CUDA 训练模型。在 CPU 上也能运行，但训练可能很慢。如需 GPU 加速，可运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/05_diffusion_ts.py
# > ```
#
#
# <a id="purpose"></a>
#
# ## 本笔记本的用途
#
# 本笔记本实现 **Diffusion-TS**（Yuan 与 Qiao，ICLR 2024）。这一扩散模型将去噪预测分解为**趋势**（以多项式回归表示）和**季节成分**（以傅里叶基表示）。这种可解释结构引导模型区分缓慢漂移和周期模式。它与经典 STL 分解相似，不过这里的分解是在扩散框架内端到端学得的。
#
# 常规扩散模型预测噪声$\varepsilon$，Diffusion-TS 则直接预测$x_0$。傅里叶域损失进一步约束生成数据的频谱，使其贴近原数据；这对保留金融收益率的自相关结构尤其重要。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 实现带有**可解释趋势与季节分解**的扩散模型
# - 结合**时域损失与傅里叶域损失**训练模型
# - 使用 **DDIM** 快速采样，将生成过程从 500 个反向步骤缩短至 50 个
# - 在加噪数据上训练**市场状态分类器**，并通过**分类器引导**生成指定市场状态下的合成收益率
# - 评估无条件生成和条件生成的质量
#
# <a id="cross-references"></a>
#
# ## 相关内容
#
# - **上游输入**：ETF 标的池加载函数（`data`）
# - **下游应用**：利用指定市场状态下的合成数据进行压力测试（第 20 章）
# - **书中内容**：第 5.6 节讨论扩散与条件生成
# - **相关笔记本**：[`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)（GAN）、[`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)（GAN）
#
# ---
#
# <a id="from-gans-to-interpretable-diffusion"></a>
#
# ## 从 GAN 到可解释扩散
#
# GAN 面临训练不稳定、模式坍塌和可解释性有限的问题。扩散模型用简单的回归目标取代对抗训练，解决了前两个问题。Diffusion-TS 进一步将去噪网络的输出拆成含义明确的成分：
#
# $$\hat{x}_0 = \text{Trend}(z) + \text{Season}(z) + \text{Residual}(z)$$
#
# 其中，$z$表示扩散步骤$t$的潜在表示。趋势模块采用多项式回归，季节模块选取幅值最大的$k$个傅里叶模式，剩余部分由残差承担。由此可以通过图形观察：模型将哪些变化归为漂移，哪些归为周期波动。
#
# <a id="references"></a>
#
# ## 参考资料
#
# - **论文**：Yuan, X. & Qiao, Y.（2024）。《Diffusion-TS：用于通用时间序列生成的可解释扩散模型》（Diffusion-TS: Interpretable Diffusion for General Time Series Generation）。ICLR 2024。
# - **代码**：https://github.com/Y-debug-sys/Diffusion-TS
#
# <a id="key-adaptation-decisions"></a>
#
# ## 针对金融数据所作的调整
#
# 1. **移除 clamp(-1, 1)**：原代码针对类图像数据，将预测的$x_0$限制在 [-1, 1]。金融收益率经 StandardScaler 标准化后仍然没有固定边界，因此这里完全移除截断。
# 2. **直接预测$x_0$**：模型输出$\hat{x}_0 = \text{trend} +
#    \text{season}$，再由解析关系求得噪声，而非直接预测噪声。这与前述分解方式自然衔接。
# 3. **保留傅里叶损失**：频域正则项要求生成序列的频谱特性与原始序列相符，对于保留收益率的自相关结构十分关键。
# 4. **分类器引导**：另行在加噪序列上训练 Transformer 分类器，以便在采样时按指定市场状态生成数据。

# %%
# 中文说明
# Diffusion-TS：具有可解释分解的扩散模型与条件生成。
"""Diffusion-TS: Interpretable Diffusion with Conditional Generation."""

import json
import math
import warnings
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

# 只过滤指定类别且来自指定模块的警告，这样笔记本自身代码发出的警告仍会显示给读者。
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from hmmlearn.hmm import GaussianHMM
from IPython.display import Image, display
from scipy import stats
from scipy.stats import kurtosis as calc_kurtosis
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data import load_etfs
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_with_alt

# %% [markdown]
# <a id="diffusion-process-overview"></a>
#
# ## 扩散过程概览
#
# 扩散模型先逐步加入噪声（正向过程），再学习如何逆转这一过程（去噪）。Diffusion-TS 在去噪器中加入可解释的趋势与季节分解。

# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "diffusion_forward_reverse.jpeg").exists():
    display(Image(ASSETS_DIR / "diffusion_forward_reverse.jpeg", width=800))

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# Diffusion-TS 原论文使用 seq_length=24、6 只股票和 10,000 个训练轮次。本例针对金融应用作如下设置：
#
# | 参数 | 原论文 | 本例 | 理由 |
# |-----------|-------|------|-----------|
# | seq_length | 24 | 60 | 约 3 个月的交易历史 |
# | feature_size | 6 | 20 | 平衡资产多样性与模型复杂度 |
# | epochs | 10,000 | 10,000 | 与论文一致，使训练充分收敛 |
# | lr | 1e-5→8e-4 | 1e-5→8e-4 | 沿用原论文的学习率预热方案 |
#
# 每个样本含 20 项资产 × 60 个时间步 = 1,200 个数值（原论文为 144 个）。为了刻画更丰富的跨资产结构，我们让模型接受更长时间的训练。

# %% tags=["parameters"]
# 生产环境默认配置（Yuan 与 Qiao，ICLR 2024）
SEQ_LENGTH = 60  # 约 3 个月的交易历史（原论文使用 24 个时间步）
FEATURE_SIZE = 20  # ETF 数量（原论文使用 6 只）
N_LAYER_DEC = 4  # 解码器层数（原论文为 2 层，本例用 4 层以提高模型容量）
TIMESTEPS = 500  # 正向扩散步数
SAMPLING_TIMESTEPS = 50  # DDIM 快速采样步数
EPOCHS = 10000  # 训练轮数（原论文为 10000）
BATCH_SIZE = 64  # 训练批大小
WARMUP_STEPS = 500  # 学习率预热步数
GRADIENT_ACCUMULATE_EVERY = 2  # 梯度累积步数
CLASSIFIER_EPOCHS = 1500  # 市场状态分类器的训练轮数
SCHEDULER_PATIENCE = 500  # ReduceLROnPlateau 在降低学习率前容许指标不再改善的步数
N_SYNTHETIC = 500  # 无条件生成的合成序列数
N_COND = 100  # 每种市场状态下生成的条件样本数
SEED = 42

# %% [markdown]
# 各种状态单独设置引导参数。占少数的高波动状态反而需要比多数状态*更温和*的引导。直觉上，稀有的目标似乎更难达到，应该加大引导；但指向稀有类别的分类器梯度本已足够强，可能把每一个样本都推向极端波动，使本想生成的那种模式发生坍塌。因此对它使用较小的引导系数，同时提高温度以恢复样本多样性，并提高 eta，在每个采样步骤中保留更多噪声。

# %%
set_global_seeds(SEED)

# 配置
RETRAIN = False  # 即使已有检查点，设为 True 仍会重新训练

CONFIG = {
    # 序列与网络架构：将论文的 24×6 输入规模调整为适合本金融应用的规模
    "seq_length": SEQ_LENGTH,
    "feature_size": FEATURE_SIZE,
    "d_model": 64,
    "n_heads": 4,
    "n_layer_enc": 2,
    "n_layer_dec": N_LAYER_DEC,
    # 扩散过程
    "timesteps": TIMESTEPS,
    "sampling_timesteps": SAMPLING_TIMESTEPS,
    "eta": 0.0,  # 确定性 DDIM（eta=1 时方差的偏差反而更大）
    "beta_schedule": "cosine",
    "loss_type": "l1",
    # 训练设置：沿用论文的训练方案
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr": 1e-5,  # 论文的基础学习率base_lr，与预热阶段的目标学习率不同
    "warmup_lr": 8e-4,  # 原论文的预热目标学习率
    "warmup_steps": WARMUP_STEPS,
    "ema_decay": 0.995,
    "gradient_accumulate_every": GRADIENT_ACCUMULATE_EVERY,
    # 划分数据集
    "start_date": "2005-01-01",
    "holdout_start": "2024-01-01",
    # 用分类器引导生成指定市场状态的样本
    "classifier_epochs": CLASSIFIER_EPOCHS,
    "classifier_lr": 5e-4,
    # 逐个市场状态设定引导强度。上方正文解释了为什么少数类所用引导比多数类更温和。
    "guidance_settings": {
        0: {"scale": 0.75, "temperature": 1.0, "eta": 0.5},  # 低波动
        1: {"scale": 0.3, "temperature": 2.0, "eta": 0.7},  # 高波动：引导更温和
    },
    "n_regimes": 2,  # 区分低波动和高波动；由于类别不平衡，不采用 3 分类
}

# %%
# 输出路径与可复现设置
OUTPUT_DIR = get_output_dir(5, "diffusion_ts")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = CHECKPOINT_DIR / "diffusion_ts_model.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：当前设备：`{device}`
print(f"Using device: {device}")

# %% [markdown]
# <a id="1-data-loading-and-preparation"></a>
#
# ## 1. 加载与准备数据
#
# 加载 ETF 日收益率并生成重叠序列。以 2024-01-01 为界，按时间划分训练集与留出集，确保在“用合成数据训练、用真实数据测试”（TSTR）时不引入划分偏差。


# %%
def load_returns_data(start_date: str, n_assets: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    # 中文说明
    # 加载 ETF 的日收益率，并按时间划分数据。
    """Load daily returns for ETF assets with temporal split."""
    df = load_etfs()
    start_dt = pl.lit(start_date).str.to_date()

    returns_df = (
        df.filter(pl.col("timestamp") >= start_dt)
        .sort(["symbol", "timestamp"])
        .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
        .pivot(on="symbol", index="timestamp", values="return")
        .sort("timestamp")
        .drop_nulls()
    )

    data_cols = [c for c in returns_df.columns if c != "timestamp"][:n_assets]
    timestamps = returns_df.select("timestamp").to_numpy().flatten()
    returns = returns_df.select(data_cols).to_numpy().astype(np.float32)

    # 显示文字：已加载 `{len(data_cols)}` 项资产共 `{len(returns)}` 天的收益率
    print(f"Loaded {len(returns)} days of returns for {len(data_cols)} assets")
    # 显示文字：日期范围：`{timestamps[0]}` 至 `{timestamps[-1]}`
    print(f"Date range: {timestamps[0]} to {timestamps[-1]}")
    return returns, timestamps, data_cols


# %% [markdown]
# <a id="create-overlapping-sequences"></a>
#
# ### 创建重叠序列
#
# 面对有限的金融历史数据，滑动窗口可以尽可能多地得到训练样本。


# %%
def create_sequences(data: np.ndarray, seq_length: int) -> np.ndarray:
    # 中文说明
    # 从时间序列数据创建相互重叠的序列。
    """Create overlapping sequences from time series data."""
    n_seq = len(data) - seq_length + 1
    seqs = np.zeros((n_seq, seq_length, data.shape[1]), dtype=np.float32)
    for i in range(n_seq):
        seqs[i] = data[i : i + seq_length]
    return seqs


# %%
all_returns, all_timestamps, asset_names = load_returns_data(
    CONFIG["start_date"], CONFIG["feature_size"]
)
n_assets = all_returns.shape[1]

# 按时间划分
holdout_dt = np.datetime64(CONFIG["holdout_start"])
train_mask = all_timestamps < holdout_dt

returns = all_returns[train_mask]
holdout_returns = all_returns[~train_mask]

# 显示文字：训练集：`{len(returns):,}` 天 | 留出集：`{len(holdout_returns):,}` 天
print(f"\nTrain: {len(returns):,} days | Holdout: {len(holdout_returns):,} days")

sequences = create_sequences(returns, CONFIG["seq_length"])
holdout_sequences = create_sequences(holdout_returns, CONFIG["seq_length"])
# 显示文字：训练序列：`{sequences.shape}` | 留出序列：`{holdout_sequences.shape}`
print(f"Train sequences: {sequences.shape} | Holdout: {holdout_sequences.shape}")

# %% [markdown]
# <a id="2-utility-modules"></a>
#
# ## 2. 辅助模块
#
# 以下组件为 Transformer 架构提供支持：扩散时间步的正弦嵌入、可学习的位置编码，以及以扩散时间步为条件的自适应层归一化。


# %%
# 在本笔记本内定义的辅助函数（取自 Diffusion-TS 的model_utils）
def extract(a, t, x_shape):
    # 中文说明
    # 按 `t` 中的索引从 `a` 取值，再调整形状以便广播。
    """Gather values from `a` at indices `t`, reshape for broadcasting."""
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


# %%
class SinusoidalPosEmb(nn.Module):
    # 中文说明
    # 用于表示扩散时间步的正弦位置嵌入。
    """Sinusoidal positional embedding for diffusion timestep."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


# %% [markdown]
# <a id="adaptive-layer-normalization"></a>
#
# ### 自适应层归一化
#
# AdaLayerNorm 根据扩散时间步的嵌入计算缩放量与偏移量，再以此调节归一化后的激活值。这样每一层 Transformer 都能获知当前的噪声水平。


# %%
class AdaLayerNorm(nn.Module):
    # 中文说明
    # 通过缩放与平移，使层归一化以扩散时间步为条件。
    """Layer norm conditioned on diffusion timestep via scale+shift."""

    def __init__(self, n_embd):
        super().__init__()
        self.emb = SinusoidalPosEmb(n_embd)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(n_embd, n_embd * 2)
        self.layernorm = nn.LayerNorm(n_embd, elementwise_affine=False)

    def forward(self, x, timestep, label_emb=None):
        emb = self.emb(timestep)
        if label_emb is not None:
            emb = emb + label_emb
        emb = self.linear(self.silu(emb)).unsqueeze(1)
        scale, shift = torch.chunk(emb, 2, dim=2)
        return self.layernorm(x) * (1 + scale) + shift


# %% [markdown]
# <a id="learnable-positional-encoding-and-conv-embedding"></a>
#
# ### 可学习的位置编码与卷积嵌入
#
# LearnablePositionalEncoding 为每个时间步加上一个可学习的位置向量。Conv_MLP通过 1D 卷积把输入特征维度投影到模型维度，捕捉特征轴上的局部模式。


# %%
class LearnablePositionalEncoding(nn.Module):
    # 中文说明
    # 将学得的位置编码加到序列嵌入上。
    """Learned positional encoding added to sequence embeddings."""

    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.empty(1, max_len, d_model))
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


# %%
class Transpose(nn.Module):
    # 中文说明
    # 将转置操作封装起来，以便在 nn.Sequential 中使用。
    """Transpose wrapper for use in nn.Sequential."""

    def __init__(self, shape: tuple):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.transpose(*self.shape)


# %%
class Conv_MLP(nn.Module):
    # 中文说明
    # 1D 卷积嵌入：从特征维度映射到模型维度。
    """1D convolution embedding: features → model dimension."""

    def __init__(self, in_dim, out_dim, resid_pdrop=0.0):
        super().__init__()
        self.sequential = nn.Sequential(
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_dim, out_dim, 3, stride=1, padding=1),
            nn.Dropout(p=resid_pdrop),
        )

    def forward(self, x):
        return self.sequential(x).transpose(1, 2)


# %% [markdown]
# <a id="3-interpretable-decomposition"></a>
#
# ## 3. 可解释分解
#
# Diffusion-TS 的主要创新在于，每一层解码器都从中间表示中提取**趋势**和**季节成分**。
#
# - **TrendBlock**：用 1D 卷积学习 3 次多项式的系数，再与多项式基$[t, t^2, t^3]$相乘，得到平滑趋势。
# - **FourierLayer**：对潜在表示作离散傅里叶变换（DFT），按幅值选出前$k$个频率，再用逆 DFT 重构。这种方法能提取主要的周期模式，无须事先假定一个固定周期。
#
# 各解码层得到的趋势和季节残差逐层累积，最终形成完整的分解。


# %%
class TrendBlock(nn.Module):
    # 中文说明
    # 对潜在表示作多项式回归，得到平滑趋势。
    """Polynomial regression on latent representation → smooth trend."""

    def __init__(self, in_dim, out_dim, in_feat, out_feat, act):
        super().__init__()
        trend_poly = 3
        self.trend = nn.Sequential(
            nn.Conv1d(in_channels=in_dim, out_channels=trend_poly, kernel_size=3, padding=1),
            act,
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_feat, out_feat, 3, stride=1, padding=1),
        )
        lin_space = torch.arange(1, out_dim + 1, 1) / (out_dim + 1)
        self.poly_space = torch.stack([lin_space ** float(p + 1) for p in range(trend_poly)], dim=0)

    def forward(self, x):
        x = self.trend(x).transpose(1, 2)
        trend_vals = torch.matmul(x.transpose(1, 2), self.poly_space.to(x.device))
        return trend_vals.transpose(1, 2)


# %% [markdown]
# <a id="fourierlayer-top-k-frequency-selection"></a>
#
# ### FourierLayer：选择幅值最大的 k 个频率
#
# 这一层按幅值选取前$k$个频率，仅用相应的傅里叶系数重构信号。它相当于一个由模型学得的带通滤波器，会随数据的频谱特性而调整。


# %%
class FourierLayer(nn.Module):
    # 中文说明
    # 对幅值最大的 k 个频率作逆 DFT，提取季节成分。
    """Extract seasonal component via top-k inverse DFT."""

    def __init__(self, d_model, low_freq=1, factor=1):
        super().__init__()
        self.d_model = d_model
        self.factor = factor
        self.low_freq = low_freq

    def forward(self, x):
        # 中文说明
        # 输入张量 x 的形状：(b, t, d)
        """x: (b, t, d)"""
        b, t, d = x.shape
        x_freq = torch.fft.rfft(x, dim=1)

        if t % 2 == 0:
            x_freq = x_freq[:, self.low_freq : -1]
            f = torch.fft.rfftfreq(t)[self.low_freq : -1]
        else:
            x_freq = x_freq[:, self.low_freq :]
            f = torch.fft.rfftfreq(t)[self.low_freq :]

        x_freq, index_tuple = self.topk_freq(x_freq)
        f = repeat(f, "f -> b f d", b=x_freq.size(0), d=x_freq.size(2)).to(x_freq.device)
        f = rearrange(f[index_tuple], "b f d -> b f () d").to(x_freq.device)
        return self.extrapolate(x_freq, f, t)

    def extrapolate(self, x_freq, f, t):
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        f = torch.cat([f, -f], dim=1)
        t_range = rearrange(torch.arange(t, dtype=torch.float), "t -> () () t ()").to(x_freq.device)
        amp = rearrange(x_freq.abs(), "b f d -> b f () d")
        phase = rearrange(x_freq.angle(), "b f d -> b f () d")
        x_time = amp * torch.cos(2 * math.pi * f * t_range + phase)
        return reduce(x_time, "b f t d -> b t d", "sum")

    def topk_freq(self, x_freq):
        length = x_freq.shape[1]
        top_k = int(self.factor * math.log(max(length, 2)))
        top_k = max(top_k, 1)
        values, indices = torch.topk(x_freq.abs(), top_k, dim=1, largest=True, sorted=True)
        mesh_a, mesh_b = torch.meshgrid(
            torch.arange(x_freq.size(0)), torch.arange(x_freq.size(2)), indexing="ij"
        )
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        x_freq = x_freq[index_tuple]
        return x_freq, index_tuple


# %% [markdown]
# <a id="4-transformer-architecture"></a>
#
# ## 4. Transformer 架构
#
# 编码器－解码器 Transformer 用于处理加噪序列。**编码器**以扩散时间步为条件，根据整段序列生成上下文表示。**解码器**对编码器输出执行交叉注意力，每层分别提取趋势残差与季节残差，并将这些成分跨层累积。


# %%
class FullAttention(nn.Module):
    # 中文说明
    # 多头自注意力。
    """Multi-head self-attention."""

    def __init__(self, n_embd, n_head, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, mask=None):
        B, T, C = x.size()
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# %% [markdown]
# <a id="cross-attention"></a>
#
# ### 交叉注意力
#
# 解码器通过交叉注意力读取编码器的输出。查询来自解码器，键和值来自编码器。这样一来，解码器中的每个位置都可以从已编码的完整序列中汇集与自身相关的上下文。


# %%
class CrossAttention(nn.Module):
    # 中文说明
    # 多头交叉注意力：查询来自解码器，键和值来自编码器。
    """Multi-head cross-attention (decoder queries, encoder keys/values)."""

    def __init__(self, n_embd, condition_embd, n_head, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(condition_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(condition_embd, n_embd)
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, encoder_output, mask=None):
        B, T, C = x.size()
        B, T_E, _ = encoder_output.size()
        k = self.key(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# %% [markdown]
# <a id="encoder-and-decoder-blocks"></a>
#
# ### 编码器块与解码器块
#
# 每个编码器块依次执行自适应层归一化、自注意力和前馈网络（FFN）。每个解码器块额外对编码器输出执行交叉注意力，再将得到的表示分成两个分支：通过多项式回归提取趋势，通过傅里叶层提取季节成分。


# %%
class EncoderBlock(nn.Module):
    # 中文说明
    # 使用以扩散时间步为条件的 AdaLayerNorm 的 Transformer 编码器块。
    """Transformer encoder block with timestep-conditioned AdaLayerNorm."""

    def __init__(self, n_embd=64, n_head=4, attn_pdrop=0.0, resid_pdrop=0.0, mlp_hidden_times=4):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = FullAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            nn.GELU(),
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(self, x, timestep, mask=None):
        x = x + self.attn(self.ln1(x, timestep), mask=mask)
        x = x + self.mlp(self.ln2(x))
        return x


# %%
class Encoder(nn.Module):
    # 中文说明
    # 多个编码器块的堆叠。
    """Stack of encoder blocks."""

    def __init__(self, n_layer=2, n_embd=64, n_head=4, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [EncoderBlock(n_embd, n_head, attn_pdrop, resid_pdrop) for _ in range(n_layer)]
        )

    def forward(self, x, t):
        for block in self.blocks:
            x = block(x, t)
        return x


# %%
class DecoderBlock(nn.Module):
    # 中文说明
    # 解码器块：自注意力、交叉注意力，以及趋势和季节成分的提取。
    """Decoder block: self-attn + cross-attn + trend/season extraction."""

    def __init__(
        self,
        n_channel,
        n_feat,
        n_embd=64,
        n_head=4,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        mlp_hidden_times=4,
        condition_dim=64,
    ):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln1_1 = AdaLayerNorm(n_embd)

        self.attn1 = FullAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.attn2 = CrossAttention(n_embd, condition_dim, n_head, attn_pdrop, resid_pdrop)

        act = nn.GELU()
        self.trend = TrendBlock(n_channel, n_channel, n_embd, n_feat, act=act)
        self.seasonal = FourierLayer(d_model=n_embd)

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            nn.GELU(),
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )
        self.proj = nn.Conv1d(n_channel, n_channel * 2, 1)
        self.linear = nn.Linear(n_embd, n_feat)

    def forward(self, x, encoder_output, timestep, mask=None):
        x = x + self.attn1(self.ln1(x, timestep), mask=mask)
        x = x + self.attn2(self.ln1_1(x, timestep), encoder_output, mask=mask)
        x1, x2 = self.proj(x).chunk(2, dim=1)
        trend, season = self.trend(x1), self.seasonal(x2)
        x = x + self.mlp(self.ln2(x))
        m = torch.mean(x, dim=1, keepdim=True)
        return x - m, self.linear(m), trend, season


# %%
class Decoder(nn.Module):
    # 中文说明
    # 堆叠多个解码器块，逐层累积趋势与季节成分。
    """Stack of decoder blocks, accumulating trend and seasonal components."""

    def __init__(
        self,
        n_channel,
        n_feat,
        n_embd=64,
        n_head=4,
        n_layer=4,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        condition_dim=64,
    ):
        super().__init__()
        self.d_model = n_embd
        self.n_feat = n_feat
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    n_feat=n_feat,
                    n_channel=n_channel,
                    n_embd=n_embd,
                    n_head=n_head,
                    attn_pdrop=attn_pdrop,
                    resid_pdrop=resid_pdrop,
                    condition_dim=condition_dim,
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, x, t, enc):
        b, c, _ = x.shape
        mean = []
        season = torch.zeros((b, c, self.d_model), device=x.device)
        trend = torch.zeros((b, c, self.n_feat), device=x.device)
        for block in self.blocks:
            x, residual_mean, residual_trend, residual_season = block(x, enc, t)
            season += residual_season
            trend += residual_trend
            mean.append(residual_mean)
        mean = torch.cat(mean, dim=1)
        return x, mean, trend, season


# %% [markdown]
# <a id="full-transformer"></a>
#
# ### 完整的 Transformer
#
# Transformer 在编码器和解码器外加上输入与输出投影。前向计算返回两个张量，两者之和为$\hat{x}_0$。其中，`trend`是各解码层累积的趋势加上残差的均值；`season_error`将季节成分投影回特征空间，再加上扣除均值后的残差。这样分配残差，趋势项就保留了序列的水平，季节项则承载围绕这一水平的波动。


# %%
class DiffusionTransformer(nn.Module):
    # 中文说明
    # 带可解释趋势与季节分解的编码器－解码器 Transformer。
    """Encoder-decoder Transformer with interpretable trend+seasonal decomposition."""

    def __init__(
        self,
        n_feat,
        n_channel,
        n_layer_enc=2,
        n_layer_dec=4,
        n_embd=64,
        n_heads=4,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        mlp_hidden_times=4,
        max_len=2048,
    ):
        super().__init__()
        self.emb = Conv_MLP(n_feat, n_embd, resid_pdrop=resid_pdrop)
        self.inverse = Conv_MLP(n_embd, n_feat, resid_pdrop=resid_pdrop)

        kernel_size, padding = (1, 0) if n_feat < 32 and n_channel < 64 else (5, 2)

        self.combine_s = nn.Conv1d(
            n_embd,
            n_feat,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        self.combine_m = nn.Conv1d(
            n_layer_dec,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            padding_mode="circular",
            bias=False,
        )

        self.encoder = Encoder(n_layer_enc, n_embd, n_heads, attn_pdrop, resid_pdrop)
        self.pos_enc = LearnablePositionalEncoding(n_embd, dropout=resid_pdrop, max_len=max_len)

        self.decoder = Decoder(
            n_channel,
            n_feat,
            n_embd,
            n_heads,
            n_layer_dec,
            attn_pdrop,
            resid_pdrop,
            condition_dim=n_embd,
        )
        self.pos_dec = LearnablePositionalEncoding(n_embd, dropout=resid_pdrop, max_len=max_len)

    def forward(self, x, t, return_res=False):
        emb = self.emb(x)
        inp_enc = self.pos_enc(emb)
        enc_cond = self.encoder(inp_enc, t)

        inp_dec = self.pos_dec(emb)
        output, mean, trend, season = self.decoder(inp_dec, t, enc_cond)

        res = self.inverse(output)
        res_m = torch.mean(res, dim=1, keepdim=True)
        season_error = self.combine_s(season.transpose(1, 2)).transpose(1, 2) + res - res_m
        trend = self.combine_m(mean) + res_m + trend

        if return_res:
            return trend, self.combine_s(season.transpose(1, 2)).transpose(1, 2), res - res_m

        return trend, season_error


# %% [markdown]
# <a id="5-diffusion-process"></a>
#
# ## 5. 扩散过程
#
# `DiffusionTS`类实现完整的 DDPM 框架，直接预测$x_0$。主要操作有：
# - `q_sample`：执行正向过程，向干净数据中加入噪声
# - `model_predictions`：取得模型预测的$\hat{x}_0$及由此推导的噪声
# - `p_mean_variance`：计算后验分布$p(x_{t-1}|x_t)$，**不作截断**
# - 内部计算的训练损失：结合时域的 L1 损失与频域的傅里叶损失项
# - `fast_sample`：按 DDIM 方式加速采样
#
# **针对金融数据的重要调整**：我们从`p_mean_variance`和`model_predictions`中移除了`clamp(-1, 1)`。金融收益率经 StandardScaler 标准化后仍无固定上下界，截断会切掉分布的尾部。


# %%
def cosine_beta_schedule(timesteps, s=0.008):
    # 中文说明
    # 余弦调度方案（Nichol 与 Dhariwal，2021）。
    """Cosine schedule (Nichol & Dhariwal 2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


# %%
class DiffusionTS(nn.Module):
    # 中文说明
    # Diffusion-TS：直接预测原始序列（x_0-prediction）并采用傅里叶损失的扩散模型。
    """Diffusion-TS: x_0-prediction diffusion with Fourier loss."""

    def __init__(
        self,
        seq_length,
        feature_size,
        n_layer_enc=2,
        n_layer_dec=4,
        d_model=64,
        timesteps=500,
        sampling_timesteps=None,
        loss_type="l1",
        n_heads=4,
        mlp_hidden_times=4,
        eta=0.0,
        reg_weight=None,
    ):
        super().__init__()
        self.eta = eta
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.ff_weight = reg_weight if reg_weight is not None else math.sqrt(seq_length) / 5

        self.model = DiffusionTransformer(
            n_feat=feature_size,
            n_channel=seq_length,
            n_layer_enc=n_layer_enc,
            n_layer_dec=n_layer_dec,
            n_heads=n_heads,
            mlp_hidden_times=mlp_hidden_times,
            max_len=seq_length,
            n_embd=d_model,
        )

        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type
        self.sampling_timesteps = (
            sampling_timesteps if sampling_timesteps is not None else timesteps
        )
        self.fast_sampling = self.sampling_timesteps < timesteps

        def register(name, val):
            self.register_buffer(name, val.to(torch.float32))

        register("betas", betas)
        register("alphas_cumprod", alphas_cumprod)
        register("alphas_cumprod_prev", alphas_cumprod_prev)
        register("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        register("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        register("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        register("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        register("posterior_variance", posterior_variance)
        register("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        register(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        register(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )
        register(
            "loss_weight",
            torch.sqrt(alphas) * torch.sqrt(1.0 - alphas_cumprod) / betas / 100,
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance

    def output(self, x, t):
        # 中文说明
        # 模型前向计算：将趋势与季节成分相加，预测x_0。
        """Model forward: predict x_0 as trend + season."""
        trend, season = self.model(x, t)
        return trend + season

    def model_predictions(self, x, t):
        # 中文说明
        # 预测x_0并推导噪声。收益率没有固定边界，因此不截断。
        """Predict x_0 (NO clamp -- returns are unbounded) and derive noise."""
        x_start = self.output(x, t)
        pred_noise = self.predict_noise_from_start(x, t, x_start)
        return pred_noise, x_start

    def p_mean_variance(self, x, t):
        # 中文说明
        # 后验均值与方差，对x_start不作截断。
        """Posterior mean and variance -- NO clamp on x_start."""
        _, x_start = self.model_predictions(x, t)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_start, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance, x_start

    def p_sample(self, x, t: int, cond_fn=None, model_kwargs=None):
        # 中文说明
        # DDPM 的单个反向步骤，可选用分类器引导。
        """Single DDPM reverse step with optional classifier guidance."""
        batched_times = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x=x, t=batched_times)
        noise = torch.randn_like(x) if t > 0 else 0.0
        if cond_fn is not None:
            model_mean = self.condition_mean(
                cond_fn,
                model_mean,
                model_log_variance,
                x,
                t=batched_times,
                model_kwargs=model_kwargs,
            )
        return model_mean + (0.5 * model_log_variance).exp() * noise, x_start

    @torch.no_grad()
    def sample(self, shape):
        # 中文说明
        # 完整的 DDPM 反向采样，遍历所有时间步。
        """Full DDPM reverse sampling (all timesteps)."""
        img = torch.randn(shape, device=self.betas.device)
        for t in reversed(range(self.num_timesteps)):
            img, _ = self.p_sample(img, t)
        return img

    @torch.no_grad()
    def fast_sample(self, shape):
        # 中文说明
        # DDIM 式加速采样。
        """DDIM-style accelerated sampling."""
        batch, total_timesteps = shape[0], self.num_timesteps
        sampling_timesteps, eta = self.sampling_timesteps, self.eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:], strict=False))

        img = torch.randn(shape, device=self.betas.device)

        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=self.betas.device, dtype=torch.long)
            pred_noise, x_start = self.model_predictions(img, time_cond)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma**2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return img

    @torch.no_grad()
    def fast_sample_cond(self, shape, cond_fn=None, model_kwargs=None, eta=None):
        # 中文说明
        # 带分类器引导的 DDIM 式采样。
        """DDIM-style sampling with classifier guidance."""
        batch, total_timesteps = shape[0], self.num_timesteps
        sampling_timesteps = self.sampling_timesteps
        eta = eta if eta is not None else self.eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:], strict=False))

        img = torch.randn(shape, device=self.betas.device)

        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=self.betas.device, dtype=torch.long)
            pred_noise, x_start = self.model_predictions(img, time_cond)

            if cond_fn is not None:
                _, x_start = self.condition_score(
                    cond_fn, x_start, img, time_cond, model_kwargs=model_kwargs
                )
                pred_noise = self.predict_noise_from_start(img, time_cond, x_start)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma**2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return img

    @torch.no_grad()
    def sample_cond(self, shape, cond_fn=None, model_kwargs=None, eta=None):
        # 中文说明
        # 带分类器引导的完整 DDPM 反向采样。
        #
        # 说明：完整 DDPM 本身具有随机性，会忽略 eta 参数。
        """Full DDPM reverse sampling with classifier guidance.

        Note: eta parameter is ignored for full DDPM (inherently stochastic).
        """
        img = torch.randn(shape, device=self.betas.device)
        for t in reversed(range(self.num_timesteps)):
            img, _ = self.p_sample(img, t, cond_fn=cond_fn, model_kwargs=model_kwargs)
        return img

    def generate_mts(self, batch_size=16, model_kwargs=None, cond_fn=None, eta=None):
        # 中文说明
        # 生成多变量时间序列的入口。
        #
        # 参数：
        #     eta：控制 DDIM 采样的随机性。eta=0 时为确定性采样，eta=1 对应完整 DDPM。条件采样时，eta>0 有助于增加多样性，防止模式坍塌。
        """Entry point: generate multivariate time series.

        Args:
            eta: Stochasticity for DDIM sampling. eta=0 is deterministic, eta=1 is full DDPM.
                 For conditional sampling, eta>0 adds diversity and prevents mode collapse.
        """
        shape = (batch_size, self.seq_length, self.feature_size)
        if cond_fn is not None:
            sample_fn = self.fast_sample_cond if self.fast_sampling else self.sample_cond
            return sample_fn(shape, cond_fn=cond_fn, model_kwargs=model_kwargs, eta=eta)
        sample_fn = self.fast_sample if self.fast_sampling else self.sample
        return sample_fn(shape)

    @property
    def loss_fn(self):
        if self.loss_type == "l1":
            return F.l1_loss
        elif self.loss_type == "l2":
            return F.mse_loss
        raise ValueError(f"invalid loss type {self.loss_type}")

    def q_sample(self, x_start, t, noise=None):
        # 中文说明
        # 正向过程：向x_0加入噪声。
        """Forward process: add noise to x_0."""
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def _train_loss(self, x_start, t, target=None, noise=None):
        # 中文说明
        # 组合损失：时域使用 L1，频域使用傅里叶损失。
        """Combined time-domain (L1) + frequency-domain (Fourier) loss."""
        if noise is None:
            noise = torch.randn_like(x_start)
        if target is None:
            target = x_start

        x = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_out = self.output(x, t)

        train_loss = self.loss_fn(model_out, target, reduction="none")

        # 傅里叶损失：让频谱特性与原数据匹配
        fft1 = torch.fft.fft(model_out.transpose(1, 2), norm="forward")
        fft2 = torch.fft.fft(target.transpose(1, 2), norm="forward")
        fft1, fft2 = fft1.transpose(1, 2), fft2.transpose(1, 2)
        fourier_loss = self.loss_fn(
            torch.real(fft1), torch.real(fft2), reduction="none"
        ) + self.loss_fn(torch.imag(fft1), torch.imag(fft2), reduction="none")
        train_loss = train_loss + self.ff_weight * fourier_loss

        train_loss = reduce(train_loss, "b ... -> b (...)", "mean")
        train_loss = train_loss * extract(self.loss_weight, t, train_loss.shape)
        return train_loss.mean()

    def forward(self, x, **kwargs):
        b, c, n, device = *x.shape, x.device
        assert n == self.feature_size, f"expected {self.feature_size} features, got {n}"
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self._train_loss(x_start=x, t=t, **kwargs)

    def return_components(self, x, t: int):
        # 中文说明
        # 返回分解所得的趋势、季节和残差成分，供可视化使用。
        """Return trend, seasonal, residual decomposition for visualization."""
        b, c, n, device = *x.shape, x.device
        t_tensor = torch.tensor([t]).repeat(b).to(device)
        x_noised = self.q_sample(x, t_tensor)
        trend, season, residual = self.model(x_noised, t_tensor, return_res=True)
        return trend, season, residual, x_noised

    def condition_mean(self, cond_fn, mean, log_variance, x, t, model_kwargs=None):
        # 中文说明
        # 将均值平移 σ² · ∇_x log p(y|x)，实现分类器引导。
        """Shift mean by σ² · ∇_x log p(y|x) for classifier guidance."""
        gradient = cond_fn(x=x, t=t, **(model_kwargs or {}))
        return mean.float() + torch.exp(log_variance) * gradient.float()

    def condition_score(self, cond_fn, x_start, x, t, model_kwargs=None):
        # 中文说明
        # 基于得分函数的条件化方法（Song 等，2020）。
        """Score-based conditioning (Song et al. 2020)."""
        alpha_bar = extract(self.alphas_cumprod, t, x.shape)
        eps = self.predict_noise_from_start(x, t, x_start)
        eps = eps - (1 - alpha_bar).sqrt() * cond_fn(x=x, t=t, **(model_kwargs or {}))
        pred_xstart = (
            extract(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x.shape) * eps
        )
        model_mean, _, _ = self.q_posterior(x_start=pred_xstart, x_t=x, t=t)
        return model_mean, pred_xstart


# %% [markdown]
# <a id="6-exponential-moving-average"></a>
#
# ## 6. 指数移动平均
#
# EMA 另行维护一份模型权重，按滚动平均更新：$\theta_{\text{ema}} \leftarrow \beta \theta_{\text{ema}} + (1-\beta) \theta$。用这份 EMA 模型采样能得到更平滑、质量更高的输出。


# %%
class EMA:
    # 中文说明
    # 对模型参数计算简单的指数移动平均。
    """Simple exponential moving average of model parameters."""

    def __init__(self, model, decay=0.995, update_every=10):
        self.decay = decay
        self.update_every = update_every
        self.step = 0
        self.ema_model = deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def update(self, model):
        self.step += 1
        if self.step % self.update_every != 0:
            return
        with torch.no_grad():
            for ema_p, model_p in zip(
                self.ema_model.parameters(), model.parameters(), strict=False
            ):
                ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def to(self, device):
        self.ema_model = self.ema_model.to(device)
        return self


# %% [markdown]
# <a id="7-training"></a>
#
# ## 7. 训练
#
# 训练遵循标准扩散目标：抽取一个时间步$t$，加入噪声得到$x_t$，预测$\hat{x}_0$，并尽量减小时域与傅里叶域的组合损失。这里使用梯度裁剪、学习率预热、梯度累积和 EMA，使训练稳定收敛。

# %%
# 训练前将数据标准化
scaler = StandardScaler()
scaler.fit(returns)  # 在原始收益率上拟合标准化器，以免重叠序列重复计入观测

seq_shape = sequences.shape
sequences_flat = sequences.reshape(-1, seq_shape[-1])
sequences_norm = scaler.transform(sequences_flat).reshape(seq_shape).astype(np.float32)

# 显示文字：标准化后：均值=`{sequences_norm.mean():.4f}`，标准差=`{sequences_norm.std():.4f}`
print(f"Normalized: mean={sequences_norm.mean():.4f}, std={sequences_norm.std():.4f}")

# %%
# 初始化模型
diffusion_model = DiffusionTS(
    seq_length=CONFIG["seq_length"],
    feature_size=n_assets,
    n_layer_enc=CONFIG["n_layer_enc"],
    n_layer_dec=CONFIG["n_layer_dec"],
    d_model=CONFIG["d_model"],
    timesteps=CONFIG["timesteps"],
    sampling_timesteps=CONFIG["sampling_timesteps"],
    eta=CONFIG["eta"],
    loss_type=CONFIG["loss_type"],
    n_heads=CONFIG["n_heads"],
).to(device)

n_params = sum(p.numel() for p in diffusion_model.parameters())
# 显示文字：模型参数量：`{n_params:,}`
print(f"Model parameters: {n_params:,}")
# 显示文字：DDIM：训练时 `{CONFIG['timesteps']}` 步，采样时 `{CONFIG['sampling_timesteps']}` 步
print(f"DDIM: {CONFIG['timesteps']} training steps → {CONFIG['sampling_timesteps']} sampling steps")

# %% [markdown]
# <a id="checkpoint-loading"></a>
#
# ### 加载检查点
#
# 如果已存在训练好的模型并且设置了`RETRAIN=False`，则跳过训练，直接加载保存的权重。这样可以反复调整评估或可视化，而无须重新训练模型。

# %%
# 检查是否已有检查点
checkpoint_exists = CHECKPOINT_PATH.exists()
training_losses = []

if checkpoint_exists and not RETRAIN:
    # 显示文字：正从 `{CHECKPOINT_PATH}` 加载检查点
    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    diffusion_model.load_state_dict(checkpoint["model_state"])
    scaler = StandardScaler()
    scaler.mean_ = np.array(checkpoint["scaler_mean"])
    scaler.scale_ = np.array(checkpoint["scaler_scale"])
    training_losses = checkpoint.get("training_losses", [])
    # 显示文字：已加载模型，此前共训练 `{len(training_losses)}` 轮
    print(f"Loaded model trained for {len(training_losses)} epochs")

    # 使用已加载的权重创建 EMA 封装
    ema = EMA(diffusion_model, decay=CONFIG["ema_decay"]).to(device)
    ema.ema_model.load_state_dict(checkpoint["ema_state"])
    SKIP_TRAINING = True
else:
    if checkpoint_exists:
        # 显示文字：RETRAIN=True：忽略现有检查点
        print("RETRAIN=True: Ignoring existing checkpoint")
    else:
        # 显示文字：在 `{CHECKPOINT_PATH}` 未找到检查点
        print(f"No checkpoint found at {CHECKPOINT_PATH}")
    SKIP_TRAINING = False

# %%
# 创建张量数据和辅助工具；即使从检查点加载，可视化和分类器也需要它们
tensor_data = torch.FloatTensor(sequences_norm).to(device)
grad_accum = CONFIG["gradient_accumulate_every"]


def cycle(dl):
    # 中文说明
    # 可反复遍历数据加载器的无限迭代器。
    """Infinite iterator over a dataloader."""
    while True:
        yield from dl


# %% [markdown]
# <a id="training-or-loading-from-checkpoint"></a>
#
# ### 训练或从检查点加载

# %%
# 训练准备：优化器、调度器和数据加载器
if not SKIP_TRAINING:
    ema = EMA(diffusion_model, decay=CONFIG["ema_decay"]).to(device)

    optimizer = torch.optim.Adam(diffusion_model.parameters(), lr=CONFIG["lr"], betas=(0.9, 0.96))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=SCHEDULER_PATIENCE, min_lr=1e-5, threshold=0.1
    )

    warmup_steps = CONFIG["warmup_steps"]
    warmup_lr = CONFIG["warmup_lr"]
    base_lr = CONFIG["lr"]

    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
    data_iter = cycle(dataloader)

    # 显示文字：训练样本数：`{len(dataset):,}`
    print(f"Training samples: {len(dataset):,}")
    # 显示文字：有效批大小：`{CONFIG['batch_size'] * grad_accum}`
    print(f"Effective batch size: {CONFIG['batch_size'] * grad_accum}")

# %%
# 训练循环
if not SKIP_TRAINING:
    # 显示文字：正在训练 Diffusion-TS，共 `{CONFIG['epochs']}` 轮……
    print(f"Training Diffusion-TS for {CONFIG['epochs']} epochs...")

    training_losses = []
    for step in range(CONFIG["epochs"]):
        diffusion_model.train()
        total_loss = 0.0

        # 预热阶段的学习率
        if step < warmup_steps:
            lr = base_lr + (warmup_lr - base_lr) * step / max(warmup_steps, 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # 梯度累积
        for _ in range(grad_accum):
            (batch,) = next(data_iter)
            loss = diffusion_model(batch, target=batch)
            loss = loss / grad_accum
            loss.backward()
            total_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), 1.0)
        optimizer.step()
        if step >= warmup_steps:
            scheduler.step(total_loss)
        optimizer.zero_grad()
        ema.update(diffusion_model)
        training_losses.append(total_loss)

        if (step + 1) % 100 == 0 or step == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            # 显示文字：第 `{step + 1}`/`{CONFIG['epochs']}` 轮：损失 = `{total_loss:.6f}`，学习率 = `{current_lr:.2e}`
            print(
                f"  Epoch {step + 1}/{CONFIG['epochs']}: Loss = {total_loss:.6f}, LR = {current_lr:.2e}",
                flush=True,
            )

    # 显示文字：训练完成。最终损失：`{training_losses[-1]:.6f}`
    print(f"Training complete. Final loss: {training_losses[-1]:.6f}")

# %%
# 保存检查点
if not SKIP_TRAINING:
    checkpoint = {
        "model_state": diffusion_model.state_dict(),
        "ema_state": ema.ema_model.state_dict(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "training_losses": training_losses,
        "config": CONFIG,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    # 显示文字：检查点已保存到 `{CHECKPOINT_PATH}`
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")

# %% [markdown]
# <a id="training-progress"></a>
#
# ### 训练进展

# %%
if training_losses:
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(training_losses, linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    # 显示文字：损失（L1 + 傅里叶损失）
    ax.set_ylabel("Loss (L1 + Fourier)")
    # 显示文字：Diffusion-TS 各轮训练的损失
    ax.set_title("Diffusion-TS training loss by epoch")
    # 显示文字：横轴为训练轮次，纵轴以对数刻度显示训练损失。最初几百轮曲线陡降，随后在一个狭窄区间内来回波动，略微下移后一直维持到最后一轮。
    show_with_alt(
        fig,
        "Training loss against epoch on a logarithmic vertical axis. The curve falls "
        "very steeply over the first few hundred epochs, then flattens into a narrow "
        "noisy band that drifts down slightly and stays there to the last epoch.",
    )
else:
    # 显示文字：没有可用的训练损失记录（模型从检查点加载）
    print("No training losses available (loaded from checkpoint)")


# %% [markdown]
# <a id="8-generate-synthetic-sequences"></a>
#
# ## 8. 生成合成序列
#
# 在 EMA 模型上用 DDIM 快速采样，每次生成只需 50 步，取代原来的 500 步。样本先在标准化空间中生成，再通过逆变换还原到收益率的原始尺度。

# %%
# N_SYNTHETIC在上方参数单元格中设置

# 显示文字：正用 DDIM 生成 `{N_SYNTHETIC}` 条合成序列（`{CONFIG['sampling_timesteps']}` 个采样步骤）……
print(
    f"Generating {N_SYNTHETIC} synthetic sequences via DDIM ({CONFIG['sampling_timesteps']} steps)..."
)
synthetic_norm = ema.ema_model.generate_mts(batch_size=N_SYNTHETIC).detach().cpu().numpy()

# 诊断：在标准化空间比较方差
# 显示文字：标准化空间中的统计量（调整尺度之前）：
print("\nNormalized space (before scaling):")
# 显示文字：训练数据标准差：`{sequences_norm.std():.4f}`
print(f"  Training std:  {sequences_norm.std():.4f}")
# 显示文字：合成数据标准差：`{synthetic_norm.std():.4f}`
print(f"  Synthetic std: {synthetic_norm.std():.4f}")
variance_ratio = synthetic_norm.std() / sequences_norm.std()
# 显示文字：比值：`{variance_ratio:.2%}`
print(f"  Ratio:         {variance_ratio:.2%}")

# 方差缩放：采用趋势和季节分解的 Diffusion-TS 往往低估方差，因此要调整输出尺度，使其方差与训练数据的分布相符。原注释称scale_factor也用于下方按状态生成的条件样本；请留意，后文实际进行条件采样时另有说明，明确跳过这项缩放。
if variance_ratio < 0.9:
    VARIANCE_SCALE_FACTOR = sequences_norm.std() / synthetic_norm.std()
    synthetic_norm = synthetic_norm * VARIANCE_SCALE_FACTOR
    # 显示文字：已按 `{VARIANCE_SCALE_FACTOR:.3f}` 倍比例调整尺度以校准方差
    print(f"\nApplied variance scaling: {VARIANCE_SCALE_FACTOR:.3f}x")
    # 显示文字：调整后的标准差：`{synthetic_norm.std():.4f}`
    print(f"  Scaled std:    {synthetic_norm.std():.4f}")
else:
    VARIANCE_SCALE_FACTOR = 1.0

# 逆标准化
syn_shape = synthetic_norm.shape
synthetic_flat = synthetic_norm.reshape(-1, syn_shape[-1])
synthetic_sequences = scaler.inverse_transform(synthetic_flat).reshape(syn_shape).astype(np.float32)

# 显示文字：逆标准化之后（收益率空间）：
print("\nDenormalized (return space):")
# 显示文字：合成数据：均值=`{synthetic_sequences.mean():.6f}`，标准差=`{synthetic_sequences.std():.6f}`
print(f"  Synthetic: mean={synthetic_sequences.mean():.6f}, std={synthetic_sequences.std():.6f}")
# 显示文字：真实数据：均值=`{sequences.mean():.6f}`，标准差=`{sequences.std():.6f}`
print(f"  Real:      mean={sequences.mean():.6f}, std={sequences.std():.6f}")


# %% [markdown]
# <a id="9-unconditional-evaluation"></a>
#
# ## 9. 无条件生成的评估
#
# 从以下三个角度检验生成的数据：
#
# <a id="statistical-tests"></a>
#
# ### 统计检验
#
# - **Kolmogorov–Smirnov（KS）检验**：度量两个经验累积分布函数之间的最大距离。两分布完全一致时统计量为 0，彼此完全分离时为 1。因此，较小的值意味着边际分布拟合得较好。
#
# - **相关性误差**：计算真实数据与合成数据的跨资产相关矩阵，再对对应元素之差的绝对值取平均。这反映了模型能否学到资产之间的依赖结构，例如行业内部的相关性。
#
# - **自相关误差**：比较滞后 1 期的自相关。收益率的自相关接近零（符合弱式有效市场的特征），但波动率会聚集，表现为收益率平方具有正自相关。好的生成器应保留这些经验事实。
#
# <a id="visual-comparison"></a>
#
# ### 图形比较
#
# - **PCA/t-SNE**：将高维序列投影至 2D 平面。若生成器捕捉到了数据所在的流形，真实样本与合成样本的分布应当有所重叠。
#
# <a id="utility-tstr"></a>
#
# ### 实用性（TSTR）
#
# - **用合成数据训练、用真实数据测试**：在合成数据上训练分类器，再到真实数据上测试。较高的准确率意味着合成数据对下游机器学习任务有用，是面向实际用途的最终检验。


# %%
def evaluate_statistics(real_data: np.ndarray, synthetic_data: np.ndarray) -> dict:
    # 中文说明
    # 对比真实数据和合成数据的分布特性。
    """Compare distributional properties of real and synthetic data."""
    n_assets = real_data.shape[2]
    real_flat = real_data.reshape(-1, n_assets)
    syn_flat = synthetic_data.reshape(-1, n_assets)

    # 对每项资产分别进行 KS 检验
    ks_stats = [stats.ks_2samp(real_flat[:, i], syn_flat[:, i])[0] for i in range(n_assets)]

    # 比较相关矩阵
    real_corr = np.corrcoef(real_flat.T)
    syn_corr = np.corrcoef(syn_flat.T)
    corr_error = np.mean(np.abs(real_corr - syn_corr))

    # 对每项资产计算滞后 1 期的自相关
    def autocorr(x, lag=1):
        return np.corrcoef(x[:-lag], x[lag:])[0, 1]

    real_ac = [autocorr(real_flat[:, i]) for i in range(n_assets)]
    syn_ac = [autocorr(syn_flat[:, i]) for i in range(n_assets)]
    ac_error = np.mean(np.abs(np.array(real_ac) - np.array(syn_ac)))

    # 下面各项结果都给出跨资产平均值。还应同时保留取值范围，以便看出均值是否掩盖了个别资产拟合不佳的问题（标准 C18）。
    return {
        "n_assets": n_assets,
        "mean_ks_statistic": np.mean(ks_stats),
        "worst_ks_statistic": np.max(ks_stats),
        "best_ks_statistic": np.min(ks_stats),
        "mean_error": np.mean(np.abs(real_flat.mean(0) - syn_flat.mean(0))),
        "std_error": np.mean(np.abs(real_flat.std(0) - syn_flat.std(0))),
        "correlation_error": corr_error,
        "autocorrelation_error": ac_error,
        "worst_autocorrelation_error": np.max(np.abs(np.array(real_ac) - np.array(syn_ac))),
    }


stats_results = evaluate_statistics(sequences, synthetic_sequences)

# 显示文字：=== 统计评估 ===
print("\n=== Statistical Evaluation ===")
for key, value in stats_results.items():
    print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

# %% [markdown]
# **解读**：KS 统计量较低，表示该资产的边际分布拟合得较好。相关性误差检验生成后是否保留了跨资产依赖，自相关误差则检验是否保留了日收益率微弱的序列依赖。
#
# 每个均值都要与旁边列出的范围对照。打印出的九个数中有五个均值。其中四个是对资产取平均，分别为 KS 统计量、均值误差、标准差误差和自相关误差。相关性误差则对真实与合成相关矩阵中对应元素的绝对差取平均，所以平均的对象是资产对。另外四个数各有不同含义：`n_assets`是资产数量，KS 的两个极值和最大的自相关误差分别来自某一项资产。
#
# 这些误差都取了绝对值，小均值不可能是很大的正负误差相互抵消的结果，却可能是大量小误差冲淡了少数大误差。各项资产的 KS 极值可以帮助辨别：最大值接近均值，说明各资产的拟合较均衡；最大值远高于均值，则说明均值描绘的是模型擅长处理的资产，掩盖了它拟合不好的那个。对单项资产的最大自相关误差也应作同样解读。


# %%
fig = plot_fidelity_comparison(
    sequences,
    synthetic_sequences,
    title="Diffusion-TS: Real vs Synthetic Distribution",
    n_samples=500,
    flatten_method="flatten",  # 展平所有时间步，以便按完整序列进行比较
)
# 显示文字：两幅散点图比较真实序列和合成序列。PCA 投影中，两组点都在原点附近形成一个密集点团；沿几个方向可见离原点很远的真实离群点，少数合成离群点距离原点更近。在 t-SNE 投影中，两组点在整个区域内相互交织，没有一块区域仅由其中一组占据。
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic sequences. In the PCA projection "
    "both sets sit in one dense cluster at the origin, with scattered real outliers far "
    "from it in several directions and a few synthetic ones closer in. In the t-SNE "
    "projection the two sets are interleaved across the whole area with no region "
    "belonging to only one of them.",
)

# %% [markdown]
# **解读**：PCA/t-SNE 点云相互重叠，说明合成序列与真实数据占据特征空间中的同一区域。若出现空隙或孤立点簇，则提示生成数据可能遗漏了某些市场状态。

# %% [markdown]
# <a id="tstr-evaluation"></a>
#
# ### TSTR 评估
#
# 用**极端涨跌分类**检验下游实用性：预测下一交易日收益率的绝对值是否超过第 90 百分位数。
#
# **理解结果的前提**：这项任务的类别高度不平衡。阈值取自*训练期*绝对收益率的高分位数，因此按定义，训练窗口中只有尾部那部分观测为正类。样本外留出期若较平静，越过阈值的测试日会更少。这样一来，一个永远不预测正类的分类器也能获得很高的准确率。下面会打印相应的两项比率。解读时要查看**TSTR 比值**（合成数据训练的模型准确率除以真实数据训练的模型准确率），不能只看原始准确率。


# %%
def tstr_evaluation(train_data, holdout_data, synthetic_data):
    # 中文说明
    # 极端涨跌分类的 TSTR 检验（阈值为第 90 百分位数）。
    """TSTR on extreme-move classification (90th percentile threshold)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_fscore_support

    train_returns = train_data[:, -1, 0]
    threshold = np.percentile(np.abs(train_returns), 90)

    X_train_real = train_data[:, :-1, :].reshape(len(train_data), -1)
    y_train_real = (np.abs(train_returns) > threshold).astype(int)

    X_train_syn = synthetic_data[:, :-1, :].reshape(len(synthetic_data), -1)
    y_train_syn = (np.abs(synthetic_data[:, -1, 0]) > threshold).astype(int)

    X_test = holdout_data[:, :-1, :].reshape(len(holdout_data), -1)
    y_test = (np.abs(holdout_data[:, -1, 0]) > threshold).astype(int)

    scaler_r = StandardScaler()
    X_tr_s = scaler_r.fit_transform(X_train_real)
    X_te_r = scaler_r.transform(X_test)

    scaler_s = StandardScaler()
    X_ts_s = scaler_s.fit_transform(X_train_syn)
    X_te_s = scaler_s.transform(X_test)

    model_r = LogisticRegression(max_iter=1000)
    model_r.fit(X_tr_s, y_train_real)
    acc_real = model_r.score(X_te_r, y_test)
    y_pred_real = model_r.predict(X_te_r)
    prec_r, rec_r, f1_r, _ = precision_recall_fscore_support(
        y_test, y_pred_real, average="binary", zero_division=0
    )

    if len(np.unique(y_train_syn)) < 2:
        acc_syn = (y_test == int(y_train_syn.mean() > 0.5)).mean()
        prec_s, rec_s, f1_s = 0, 0, 0
    else:
        model_s = LogisticRegression(max_iter=1000)
        model_s.fit(X_ts_s, y_train_syn)
        acc_syn = model_s.score(X_te_s, y_test)
        y_pred_syn = model_s.predict(X_te_s)
        prec_s, rec_s, f1_s, _ = precision_recall_fscore_support(
            y_test, y_pred_syn, average="binary", zero_division=0
        )

    return {
        "accuracy_real": acc_real,
        "accuracy_synthetic": acc_syn,
        "precision_real": prec_r,
        "precision_synthetic": prec_s,
        "recall_real": rec_r,
        "recall_synthetic": rec_s,
        "f1_real": f1_r,
        "f1_synthetic": f1_s,
        "tstr_ratio": acc_syn / acc_real if acc_real > 0 else 0,
        "positive_rate": y_test.mean(),
        "baseline_accuracy": 1 - y_test.mean(),
        "n_test_samples": len(y_test),
    }


tstr_results = tstr_evaluation(sequences, holdout_sequences, synthetic_sequences)

# 显示文字：=== TSTR 评估：极端涨跌分类 ===
print("\n=== TSTR Evaluation: Extreme-Move Classification ===")
# 显示文字：任务：预测 |收益率| 是否大于第 90 百分位数
print("  Task: Predict |return| > 90th percentile")
# 显示文字：测试样本数：`{tstr_results['n_test_samples']:,}`（正类占 `{tstr_results['positive_rate']:.1%}`）
print(
    f"  Test samples: {tstr_results['n_test_samples']:,} ({tstr_results['positive_rate']:.1%} positive)"
)
# 显示文字：朴素基准：`{tstr_results['baseline_accuracy']:.1%}`（始终预测为“正常”）
print(f"  Naive baseline: {tstr_results['baseline_accuracy']:.1%} (always predict 'normal')")
print()
print(f"  {'Metric':<12} {'Real-Trained':>14} {'Synth-Trained':>14}")
print(f"  {'-' * 42}")
print(
    f"  {'Accuracy':<12} {tstr_results['accuracy_real']:>14.1%} {tstr_results['accuracy_synthetic']:>14.1%}"
)
print(
    f"  {'Precision':<12} {tstr_results['precision_real']:>14.1%} {tstr_results['precision_synthetic']:>14.1%}"
)
print(
    f"  {'Recall':<12} {tstr_results['recall_real']:>14.1%} {tstr_results['recall_synthetic']:>14.1%}"
)
print(f"  {'F1':<12} {tstr_results['f1_real']:>14.1%} {tstr_results['f1_synthetic']:>14.1%}")
print()
# 显示文字：TSTR 比值：`{tstr_results['tstr_ratio']:.3f}`
print(f"  TSTR Ratio: {tstr_results['tstr_ratio']:.3f}")

# %% [markdown]
# **解读**：TSTR 比值是两个准确率相除，能比较两个模型的相对表现，但不能单凭这个数认定其中任何一个有效。两个模型都很差时，比值同样可以和两个模型都很好时一样接近一。上面列出的两个准确率都没有达到旁边的朴素基准。若要区分偶尔能识别罕见剧烈波动的模型与始终预测负类的模型，应看精确率和召回率。正类只占测试样本的百分之几，因此准确率这一列很难体现这种区别。
#
# **交易背景**：预测极端涨跌依赖波动聚集，因此本节原本想检验合成路径是否保留了这种现象。只有两种模型在作为比值基础的指标上都超过朴素基准时，接近一的比值才能帮助回答这个问题。若两者都没有超过基准，比值对波动聚集是否存在不提供任何方向的证据。这时应看针对正类计算的精确率和召回率，它们可以区分能发现部分极端涨跌的模型与从不作出这种预测的模型，而在这样的正类占比下，准确率做不到。前文的滞后 1 期自相关也无法回答这一问题，因为它是对收益率本身计算的，没有对收益率平方计算。

# %% [markdown]
# <a id="sample-sequences-and-decomposition"></a>
#
# ### 样本序列与分解
#
# 将合成路径示例以及模型内部的趋势与季节分解画出来。在给定噪声水平下，分解图可以看出模型把哪些变化解释为缓慢漂移，哪些解释为周期模式。

# %% [markdown]
# 左侧的日收益率展示逐日变化；右侧展示累积序列，可看出日收益率图不容易显露的漂移。
#
# 画图时随机抽取窗口，避免直接使用数组最前面的几段。样本是相互重叠的滚动窗口，最前面的十个窗口在连续十天依次开始，本质上只是同一小段历史最多错开九天的十次呈现。若刚好抽到平静的两周，真实样本所在的子图就会显得比原始数据整体更平稳。

# %%
n_sample_paths = 10

# 单独使用一个随机数生成器，以免此次抽样改变笔记本其他步骤的随机状态。
path_rng = np.random.default_rng(SEED)
real_idx = path_rng.choice(len(sequences), size=n_sample_paths, replace=False)
synth_idx = path_rng.choice(len(synthetic_sequences), size=n_sample_paths, replace=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)

# 上排：真实数据
for i in real_idx:
    axes[0, 0].plot(sequences[i, :, 0], color=COLORS["blue"], alpha=0.4, linewidth=0.8)
    axes[0, 1].plot(sequences[i, :, 0].cumsum(), color=COLORS["blue"], alpha=0.4, linewidth=0.8)
# 显示文字：日收益率
axes[0, 0].set_ylabel("Daily Return")
# 显示文字：真实数据：日收益率
axes[0, 0].set_title("Real - Daily Returns")
# 显示文字：累积收益率
axes[0, 1].set_ylabel("Cumulative Return")
# 显示文字：真实数据：累积收益率
axes[0, 1].set_title("Real - Cumulative")
for ax in axes[0]:
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)

# 下排：合成数据
for i in synth_idx:
    axes[1, 0].plot(synthetic_sequences[i, :, 0], color=COLORS["copper"], alpha=0.4, linewidth=0.8)
    axes[1, 1].plot(
        synthetic_sequences[i, :, 0].cumsum(), color=COLORS["copper"], alpha=0.4, linewidth=0.8
    )
axes[1, 0].set_ylabel("Daily Return")
# 显示文字：时间步
axes[1, 0].set_xlabel("Time Step")
# 显示文字：合成数据：日收益率
axes[1, 0].set_title("Synthetic - Daily Returns")
axes[1, 1].set_ylabel("Cumulative Return")
axes[1, 1].set_xlabel("Time Step")
# 显示文字：合成数据：日收益率的累加值
axes[1, 1].set_title("Synthetic - Cumulative")
for ax in axes[1]:
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)

# 统一纵轴尺度，便于公平比较
for col in range(2):
    ymin = min(axes[0, col].get_ylim()[0], axes[1, col].get_ylim()[0])
    ymax = max(axes[0, col].get_ylim()[1], axes[1, col].get_ylim()[1])
    axes[0, col].set_ylim(ymin, ymax)
    axes[1, col].set_ylim(ymin, ymax)

# 显示文字：真实与合成样本路径对比（资产 0）
fig.suptitle("Real vs synthetic sample paths (asset 0)", fontsize=12)
# 显示文字：四个子图各叠加十条路径。同一列共用纵轴尺度，可以直接比较上下两行。左上为真实日收益率，右上为相应的累加值；下方是合成数据对应的两幅图。每个子图都在零处画出虚线。右侧显示各窗口内收益率逐步累加的数值。
show_with_alt(
    fig,
    "Four panels of ten overlaid paths each, sharing a vertical scale by column so the "
    "two rows can be compared directly: real daily returns on the top left with their "
    "cumulative sum on the top right, and the synthetic equivalents below them. Each "
    "panel has a dashed line at zero, and the right-hand panels plot the running sum "
    "of each window's returns across the window rather than the returns themselves.",
)

# %% [markdown]
# **解读**：分别从真实和合成数据中随机抽取十个窗口绘图，同一列的纵轴尺度相同。应比较两行中日收益率的分散程度，以及累加后各条路径能拉开多大距离，无须追踪某一条线。
#
# 仅凭十条路径无法对总体作出肯定或否定的判断。十个窗口的样本量很小，而且真实窗口相互重叠，包含的独立信息比十条独立曲线给人的印象少。要从整体上比较这些无条件样本，应查看上面的统计检验，即 KS 统计量与相关性误差。
#
# 后面的分状态直方图比较的是另一批数据。它绘制`regime_samples`，这些样本是在分类器引导下单独生成的，也没有使用本处的方差缩放。因此，直方图衡量的是条件生成效果，不能用于判断`synthetic_sequences`。

# %%
# 用 Matplotlib 纵向排列子图，展示趋势和季节分解
with torch.no_grad():
    sample_batch = tensor_data[:4]
    # 在适中的噪声水平（t = T/4）展示分解
    t_vis = CONFIG["timesteps"] // 4
    trend, season, residual, x_noised = ema.ema_model.return_components(sample_batch, t_vis)

asset_idx = 0
components = [
    (trend[0, :, asset_idx].cpu().numpy(), "Trend", COLORS["blue"]),
    (season[0, :, asset_idx].cpu().numpy(), "Seasonal", COLORS["amber"]),
    (residual[0, :, asset_idx].cpu().numpy(), "Residual", COLORS["copper"]),
]

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
for ax, (data, label, color) in zip(axes, components, strict=False):
    ax.plot(data, color=color, linewidth=1)
    ax.set_ylabel(label)
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)

# 显示文字：时间步
axes[-1].set_xlabel("Time Step")
# 显示文字：同一噪声水平下的趋势、季节与残差成分
fig.suptitle("Trend, seasonal and residual components at one noise level", fontsize=12)
# 显示文字：三幅子图上下排列，共用时间轴，纵轴尺度各自独立。趋势成分是一条平滑曲线，前段近乎水平，后约三分之一处逐渐下弯。季节成分在零附近快速振荡。残差也在零附近振荡，但幅度比另外两项各大一个数量级以上。
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis, each on its own vertical scale. The "
    "trend panel is one smooth curve, almost flat before bending downward in the last "
    "third. The seasonal panel oscillates rapidly around zero. The residual panel also "
    "oscillates around zero but on a scale more than an order of magnitude larger than "
    "either of the other two.",
)

# %% [markdown]
# **解读**：趋势成分承载缓慢漂移，季节成分承载周期振荡，其余无法由这两项解释的变化归入残差。这与经典 STL 的分解思路相似，但这里的分解方式是在扩散框架内端到端学得的。
#
# 解读曲线形态前，先看纵轴尺度。在当前噪声水平下，残差远大于趋势和季节成分之和；模型重构出的内容大部分没有落在这两个可解释成分上。这与选择的噪声水平有关：取样点位于整段扩散过程的四分之一处，此时仍有很多噪声，相应地，能归因到明确结构的部分较少。随着$t$增大，分解结果还会更加嘈杂。


# %% [markdown]
# <a id="10-regime-conditional-generation"></a>
#
# ## 10. 按市场状态进行条件生成
#
# 本节在条件扩散中实现**分类器引导**：
#
# 1. 对 SPY 收益率拟合高斯隐马尔可夫模型，以识别市场状态
# 2. 为加噪序列打上状态标签，并以此训练分类器
# 3. 采样时计算$\nabla_x \log p(\text{regime}|x_t)$，引导去噪轨迹朝目标市场状态移动
#
# <a id="hidden-markov-models-for-regime-detection"></a>
#
# ### 用隐马尔可夫模型识别市场状态
#
# **隐马尔可夫模型（HMM）**假定市场会在若干不可直接观测的“状态”之间切换，每种状态都有各自的收益率分布。高斯 HMM 假定每个状态有不同的均值和方差。给定已观测的收益率，维特比算法可推断最可能的状态序列。
#
# 这里使用简单的 2 状态 HMM 来为条件生成提供标签。**第 9 章（基于模型的特征提取）**将深入讨论 HMM，内容包括：
# - 用于预测波动率的多状态模型
# - 随市场状态切换的策略
# - 与马尔可夫状态切换 GARCH 的比较

# %%
# 使用训练期 SPY（第一项资产）的收益率拟合 HMM
spy_returns = returns[:, 0].reshape(-1, 1)

hmm = GaussianHMM(
    n_components=CONFIG["n_regimes"], covariance_type="full", n_iter=200, random_state=42
)
hmm.fit(spy_returns)

regime_labels = hmm.predict(spy_returns)
regime_means = hmm.means_.flatten()
regime_vols = np.sqrt(hmm.covars_.flatten())

# 按波动率给状态排序（0=低波动，1=高波动）
sort_idx = np.argsort(regime_vols)
label_map = {old: new for new, old in enumerate(sort_idx)}
regime_labels = np.array([label_map[r] for r in regime_labels])

regime_names = ["Low-Vol", "High-Vol"]  # 使用 2 种状态，以便得到较清晰的区分
# 显示文字：HMM 市场状态识别结果（SPY）：
print("\nHMM Regime Detection (SPY):")
for i in range(CONFIG["n_regimes"]):
    mask = regime_labels == i
    # 显示文字：`{regime_names[i]}`：`{mask.sum():,}` 天，均值=`{regime_means[sort_idx[i]]:.4f}`，波动率=`{regime_vols[sort_idx[i]]:.4f}`
    print(
        f"  {regime_names[i]}: {mask.sum():,} days, "
        f"mean={regime_means[sort_idx[i]]:.4f}, vol={regime_vols[sort_idx[i]]:.4f}"
    )

# %% [markdown]
# <a id="label-training-sequences-by-majority-regime"></a>
#
# ### 按窗口中占多数的市场状态标注训练序列
#
# 长度为$L$的训练序列跨越多个交易日。按原文这里介绍的方法，以窗口中所占天数最多的状态作为标签。下方实现另有说明，实际取窗口最后一天的状态，以便保留稀有状态。

# %%
seq_len = CONFIG["seq_length"]
n_seq = len(returns) - seq_len + 1

# 以窗口最后一天的市场状态为标签；与多数投票相比，这种做法更有利于保留稀有状态的标签
seq_regime_labels = np.array([regime_labels[i + seq_len - 1] for i in range(n_seq)], dtype=np.int64)

# 检查是否有样本不足的状态，必要时进行合并
MIN_SEQUENCES = 20
regime_counts = {i: (seq_regime_labels == i).sum() for i in range(CONFIG["n_regimes"])}
active_regimes = [i for i, c in regime_counts.items() if c >= MIN_SEQUENCES]

if len(active_regimes) < CONFIG["n_regimes"]:
    # 显示文字：警告：只有 `{len(active_regimes)}` 种状态的序列数 >= `{MIN_SEQUENCES}`
    print(f"\nWarning: Only {len(active_regimes)} regimes have >= {MIN_SEQUENCES} sequences")
    # 按波动率相近程度，将样本不足的状态合并到最接近的有效状态
    for i in range(CONFIG["n_regimes"]):
        if i not in active_regimes:
            # 合并到波动率最接近的有效状态
            nearest = min(
                active_regimes,
                key=lambda a: abs(regime_vols[sort_idx[a]] - regime_vols[sort_idx[i]]),
            )
            seq_regime_labels[seq_regime_labels == i] = nearest
            # 显示文字：已将 `{regime_names[i]}`（`{regime_counts[i]}` 条序列）并入 `{regime_names[nearest]}`
            print(
                f"  Merged {regime_names[i]} ({regime_counts[i]} seq) into {regime_names[nearest]}"
            )

    # 重新映射标签，使其编号连续
    unique_labels = sorted(set(seq_regime_labels))
    label_remap = {old: new for new, old in enumerate(unique_labels)}
    seq_regime_labels = np.array([label_remap[l] for l in seq_regime_labels], dtype=np.int64)
    n_active_regimes = len(unique_labels)
    active_regime_names = [regime_names[l] for l in unique_labels]
else:
    n_active_regimes = CONFIG["n_regimes"]
    active_regime_names = regime_names

# 显示文字：各状态对应的序列数（`{n_active_regimes}` 个有效状态）：
print(f"\nSequence regime distribution ({n_active_regimes} active regimes):")
for i in range(n_active_regimes):
    count = (seq_regime_labels == i).sum()
    print(f"  {active_regime_names[i]}: {count} sequences ({count / len(seq_regime_labels):.1%})")


# %% [markdown]
# <a id="regime-classifier-on-noised-data"></a>
#
# ### 用加噪数据训练状态分类器
#
# 分类器需要处理加噪序列$x_t$，因为采样时计算的是相对于部分去噪样本的梯度。如果只输入干净数据，分类器面对的将是不同的任务。我们复用 Diffusion-TS 的编码器架构，加入注意力池化输出头进行分类。


# %%
class GroupNorm32(nn.GroupNorm):
    # 中文说明
    # 将 GroupNorm 的计算转换为 float32，以提高数值稳定性。
    """GroupNorm cast to float32 for numerical stability."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(input.float()).type(input.dtype)


# %%
class QKVAttention(nn.Module):
    # 中文说明
    # 用于注意力池化的查询、键和值（QKV）注意力机制。
    """QKV attention for attention pooling."""

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        bs, width, length = qkv.shape
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)


# %%
class AttentionPool(nn.Module):
    # 中文说明
    # 注意力池化：将整个序列汇总为一个向量。
    """Attention pooling: sequence → single vector."""

    def __init__(self, embed_dim, num_heads_channels, output_dim=None):
        super().__init__()
        self.qkv_proj = nn.Conv1d(embed_dim, 3 * embed_dim, 1)
        self.c_proj = nn.Conv1d(embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_ = x.shape
        x = x.reshape(b, c, -1)
        x = torch.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


# %%
class RegimeClassifier(nn.Module):
    # 中文说明
    # 用于识别加噪时间序列状态的 Transformer 分类器。
    """Transformer classifier for noised time series sequences."""

    def __init__(
        self,
        feature_size,
        seq_length,
        num_classes=3,
        n_layer_enc=2,
        n_embd=64,
        n_heads=4,
        num_head_channels=8,
    ):
        super().__init__()
        self.emb = Conv_MLP(feature_size, n_embd)
        self.encoder = Encoder(n_layer_enc, n_embd, n_heads)
        self.pos_enc = LearnablePositionalEncoding(n_embd, max_len=seq_length)

        # 编码器输出的形状为 (B, seq, n_embd)，转置为 (B, n_embd, seq) 之后再执行 Conv1d 操作
        self.out = nn.Sequential(
            Transpose((1, 2)),
            GroupNorm32(32, n_embd),
            nn.SiLU(),
            AttentionPool(n_embd, num_head_channels, num_classes),
        )

    def forward(self, x, t):
        emb = self.emb(x)
        inp_enc = self.pos_enc(emb)
        output = self.encoder(inp_enc, t)
        return self.out(output)


# %% [markdown]
# <a id="train-the-classifier"></a>
#
# ### 训练分类器
#
# 训练时随机抽取扩散时间步，对相应的加噪序列进行分类。分类器必须在噪声很强时仍能识别各状态的特征，这样它的梯度在采样时才具有引导作用。

# %%
classifier = RegimeClassifier(
    feature_size=n_assets,
    seq_length=CONFIG["seq_length"],
    num_classes=n_active_regimes,
    n_layer_enc=CONFIG["n_layer_enc"],
    n_embd=CONFIG["d_model"],
    n_heads=CONFIG["n_heads"],
).to(device)

cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=CONFIG["classifier_lr"])

# 准备带有标签的数据集
labels_tensor = torch.LongTensor(seq_regime_labels).to(device)
cls_dataset = TensorDataset(tensor_data, labels_tensor)
cls_loader = DataLoader(cls_dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
cls_iter = cycle(cls_loader)

# 显示文字：正在训练市场状态分类器，共 `{CONFIG['classifier_epochs']}` 轮……
print(f"\nTraining regime classifier for {CONFIG['classifier_epochs']} epochs...")

for step in range(CONFIG["classifier_epochs"]):
    classifier.train()
    total_loss = 0.0

    for _ in range(grad_accum):
        batch_x, batch_y = next(cls_iter)

        # 对本批数据执行正向加噪
        t = torch.randint(
            0, diffusion_model.num_timesteps, (batch_x.shape[0],), device=device
        ).long()
        noise = torch.randn_like(batch_x)
        x_noised = diffusion_model.q_sample(batch_x, t, noise)

        logits = classifier(x_noised, t)
        loss = F.cross_entropy(logits, batch_y) / grad_accum
        loss.backward()
        total_loss += loss.item()

    cls_optimizer.step()
    cls_optimizer.zero_grad()

    if (step + 1) % 100 == 0 or step == 0:
        # 显示文字：第 `{step + 1}`/`{CONFIG['classifier_epochs']}` 轮：损失 = `{total_loss:.4f}`
        print(
            f"  Epoch {step + 1}/{CONFIG['classifier_epochs']}: Loss = {total_loss:.4f}", flush=True
        )

# 显示文字：分类器训练完成。
print("Classifier training complete.")


# %% [markdown]
# <a id="classifier-guidance-function"></a>
#
# ### 分类器引导函数
#
# `cond_fn`计算$\nabla_x \log p(y|x_t)$，即分类器对目标市场状态给出的对数概率关于加噪输入的梯度。这个梯度会引导扩散采样，使生成的序列逐渐具备分类器认定属于目标状态的特征。


# %%
def make_cond_fn(classifier, target_regime, scale=1.0, temperature=1.0):
    # 中文说明
    # 创建用于分类器引导的条件函数。
    #
    # 参数：
    #     classifier：训练好的市场状态分类器
    #     target_regime：目标状态索引
    #     scale：梯度缩放系数，数值越大，朝目标状态的引导越强
    #     temperature：softmax 温度，温度越高，分类输出的概率分布越平缓，样本越多样
    """Create a conditioning function for classifier guidance.

    Args:
        classifier: Trained regime classifier
        target_regime: Target regime index
        scale: Gradient scale - higher = stronger steering toward target regime
        temperature: Softmax temperature - higher = softer classifier, more diverse samples
    """

    def cond_fn(x, t, **kwargs):
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            logits = classifier(x_in, t)
            # 温度缩放：温度越高，概率分布越平缓，分类器的置信程度越低
            log_probs = F.log_softmax(logits / temperature, dim=-1)
            target = torch.full((x.shape[0],), target_regime, device=x.device, dtype=torch.long)
            selected = log_probs[range(len(logits)), target]
            return torch.autograd.grad(selected.sum(), x_in)[0] * scale

    return cond_fn


# %% [markdown]
# <a id="generate-regime-conditional-samples"></a>
#
# ### 生成指定市场状态下的样本
#
# 针对每种市场状态，在分类器引导下生成合成序列。随后将生成样本的波动特征与同一状态的历史数据相比较。

# %%
# N_COND在上方的参数单元格中设置

regime_samples = {}
for regime_id in range(n_active_regimes):
    # 分状态设置引导参数
    settings = CONFIG["guidance_settings"].get(
        regime_id, {"scale": 0.5, "temperature": 1.0, "eta": 0.5}
    )
    # 显示文字：正为 `{active_regime_names[regime_id]}` 状态生成 `{N_COND}` 个样本……
    print(f"\nGenerating {N_COND} samples for regime: {active_regime_names[regime_id]}...")
    # 显示文字：引导参数：系数=`{settings['scale']}`，温度=`{settings['temperature']}`，eta=`{settings['eta']}`
    print(
        f"  Guidance: scale={settings['scale']}, temp={settings['temperature']}, eta={settings['eta']}"
    )

    cond_fn = make_cond_fn(
        classifier, regime_id, scale=settings["scale"], temperature=settings["temperature"]
    )

    with torch.no_grad():
        samples = (
            ema.ema_model.generate_mts(
                batch_size=N_COND,
                cond_fn=cond_fn,
                eta=settings["eta"],
            )
            .detach()
            .cpu()
            .numpy()
        )

    # 注意：这里不要使用VARIANCE_SCALE_FACTOR。分类器引导本身已经会改变方差，对少数状态还往往会放大方差。方差缩放只适用于原始模型输出方差偏小的无条件样本。

    # 逆标准化
    samples_flat = samples.reshape(-1, n_assets)
    samples_denorm = scaler.inverse_transform(samples_flat).reshape(samples.shape)
    regime_samples[regime_id] = samples_denorm.astype(np.float32)

    vol = np.std(samples_denorm[:, :, 0])
    # 显示文字：`{active_regime_names[regime_id]}`：生成样本的波动率 = `{vol:.4f}`
    print(f"  {active_regime_names[regime_id]}: generated vol = {vol:.4f}")


# %% [markdown]
# <a id="compare-regime-conditional-statistics"></a>
#
# ### 比较各指定状态下的统计量
#
# 针对每种状态，将生成样本的波动率与平均收益率同标记为该状态的历史序列进行比较。

# %%
# 参照值：无条件生成的合成样本波动率
uncond_vol = np.std(synthetic_sequences[:, :, 0])
real_vol = np.std(sequences[:, :, 0])

# 显示文字：=== 按市场状态评估条件生成效果 ===
print("\n=== Regime-Conditional Evaluation ===")
# 显示文字：参照值：真实波动率=`{real_vol:.4f}`，无条件合成波动率=`{uncond_vol:.4f}`
print(f"Reference: Real vol={real_vol:.4f}, Unconditional synth vol={uncond_vol:.4f}")
# 显示文字：引导参数按状态分别设置，详见上文
print("Guidance settings: regime-specific (see above)")
print()
print(
    f"{'Regime':<12} {'Hist Vol':>10} {'Gen Vol':>10} {'Vol Ratio':>10} {'Hist Mean':>10} {'Gen Mean':>10}"
)
print("-" * 66)

for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    hist_seqs = sequences[mask]
    gen_seqs = regime_samples[regime_id]

    hist_vol = np.std(hist_seqs[:, :, 0])
    gen_vol = np.std(gen_seqs[:, :, 0])
    vol_ratio = gen_vol / hist_vol
    hist_mean = np.mean(hist_seqs[:, :, 0])
    gen_mean = np.mean(gen_seqs[:, :, 0])

    print(
        f"{active_regime_names[regime_id]:<12} {hist_vol:>10.4f} {gen_vol:>10.4f} {vol_ratio:>10.2f}x "
        f"{hist_mean:>10.6f} {gen_mean:>10.6f}"
    )

# %%
# 诊断各条序列的波动率分布
# 显示文字：=== 各条序列的波动率分布 ===
print("\n=== Per-Sequence Volatility Distribution ===")
print(
    f"{'Regime':<12} {'Source':<10} {'Min':>8} {'25%':>8} {'50%':>8} {'75%':>8} {'Max':>8} {'Kurtosis':>10}"
)
print("-" * 80)

for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    hist_vols = np.std(sequences[mask][:, :, 0], axis=1)
    gen_vols = np.std(regime_samples[regime_id][:, :, 0], axis=1)

    for name, vols in [("Historical", hist_vols), ("Generated", gen_vols)]:
        pcts = np.percentile(vols, [0, 25, 50, 75, 100])
        kurt = calc_kurtosis(vols)
        print(
            f"{active_regime_names[regime_id]:<12} {name:<10} {pcts[0]:>8.4f} {pcts[1]:>8.4f} "
            f"{pcts[2]:>8.4f} {pcts[3]:>8.4f} {pcts[4]:>8.4f} {kurt:>10.2f}"
        )

# %% [markdown]
# **解读**：分类器引导能让生成样本表现出不同的市场状态。理解上表时，应结合以下三个方面。
#
# 1. **方差缩放**：在标准化空间中，模型生成的序列比真实序列的方差小。这符合采用趋势与季节分解的扩散模型的特点，因为它的平滑成分很难保留高频波动。因此笔记本在生成后参照训练数据的分布重新调整方差，所需的比例已在上方打印。
#
# 2. **占多数的状态**：无条件样本已经相当接近低波动状态，所以温和的引导就能使生成的波动率靠近该状态的历史水平。
#
# 3. **占少数的状态**：把样本移入高波动状态需要更强的分类器梯度推动，而推动本身也会带来额外方差。生成结果是否过头，正是表中波动率比值所衡量的问题。
#
# **引导系数的调节**：提高系数会拉大状态之间的差异，同时也会增加方差。各状态的参数在配置单元格的`guidance_settings`中给出。少数类使用的引导刻意比多数类温和，以免生成结果全部坍塌到极端波动。

# %% [markdown]
# 将历史序列与生成序列并排展示，每一行对应一种状态。所有子图共用纵轴尺度，图中跨状态、跨数据来源的振幅差异反映的是真实的波动率差别。

# %%
sns.set_style("whitegrid")

fig, axes = plt.subplots(
    n_active_regimes,
    2,
    figsize=(10, 3 * n_active_regimes),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)
if n_active_regimes == 1:
    axes = axes.reshape(1, 2)

regime_colors = {"hist": COLORS["blue"], "gen": COLORS["copper"]}
n_paths = 10

for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    hist_seqs = sequences[mask]
    gen_seqs = regime_samples[regime_id]

    # 左侧：历史路径
    ax_hist = axes[regime_id, 0]
    for j in range(min(n_paths, len(hist_seqs))):
        ax_hist.plot(hist_seqs[j, :, 0], color=regime_colors["hist"], alpha=0.5, linewidth=0.8)
    # 显示文字：`{active_regime_names[regime_id]}`
    # 日收益率
    ax_hist.set_ylabel(f"{active_regime_names[regime_id]}\nDaily Return")
    ax_hist.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)
    sns.despine(ax=ax_hist)

    # 右侧：生成路径
    ax_gen = axes[regime_id, 1]
    for j in range(min(n_paths, len(gen_seqs))):
        ax_gen.plot(gen_seqs[j, :, 0], color=regime_colors["gen"], alpha=0.5, linewidth=0.8)
    ax_gen.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)
    sns.despine(ax=ax_gen)

# 列标题中不再列出波动率数值。后面的第二个代码单元格会绘出各市场状态下完整的波动率分布，原先的两个数值只是对这些分布的概括。
axes[0, 0].set_title("Historical")
axes[0, 1].set_title("Generated")
# 显示文字：时间步
axes[-1, 0].set_xlabel("Time Step")
axes[-1, 1].set_xlabel("Time Step")
# 显示文字：按市场状态比较历史与生成的日收益率
fig.suptitle("Historical and generated daily returns by regime", fontsize=12)
# 显示文字：四幅日收益率路径图排成两行两列，共用纵轴尺度。左列为历史路径，右列为生成路径；上排为低波动状态，下排为高波动状态。历史低波动样本的波动区间明显比历史高波动样本窄。两个生成样本子图的波动幅度都大于任一历史子图，并且越靠近时间轴右端，振幅越大。
show_with_alt(
    fig,
    "A two-by-two grid of daily return paths sharing one vertical scale: historical on "
    "the left, generated on the right, the low-volatility regime on the top row and the "
    "high-volatility regime on the bottom. The historical low-volatility panel stays in "
    "a much narrower band than the historical high-volatility one. Both generated "
    "panels swing wider than either historical panel, and they widen toward the right "
    "of the time axis.",
)

# %% [markdown]
# **解读**：两个历史子图的差异与状态标签一致，低波动样本明显比高波动样本平稳。仅凭肉眼则较难区分两个生成样本子图，而且它们的波动范围都比对应的历史子图宽。
#
# 每个子图只画了十条路径，不足以下结论。所以下一幅图比较同一批条件样本的完整波动率分布，以检验分类器引导能否产生预期的状态区分。应先查看下一幅图，再判断本图的意义。
#
# 本图还显示了一个单靠分布看不出的现象：生成路径从左到右逐渐发散，而历史路径没有相同的规律。波动率随其在窗口中的位置增大，是采样器带来的人为特征，并非该市场状态的固有性质。

# %%
# 汇集所有波动率，统一设置直方图的分箱边界
all_hist_vols = []
all_gen_vols = []
for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    all_hist_vols.extend(np.std(sequences[mask][:, :, 0], axis=1))
    all_gen_vols.extend(np.std(regime_samples[regime_id][:, :, 0], axis=1))

all_vols = np.concatenate([all_hist_vols, all_gen_vols])
bins = np.linspace(all_vols.min(), all_vols.max(), 31)

# %%
# 比较波动率分布，各市场状态共用横轴
fig, axes = plt.subplots(
    1,
    n_active_regimes,
    figsize=(5 * n_active_regimes, 4),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)
if n_active_regimes == 1:
    axes = [axes]

for regime_id, ax in enumerate(axes):
    mask = seq_regime_labels == regime_id
    hist_seqs = sequences[mask]
    gen_seqs = regime_samples[regime_id]

    hist_vols = np.std(hist_seqs[:, :, 0], axis=1)
    gen_vols = np.std(gen_seqs[:, :, 0], axis=1)

    ax.hist(
        hist_vols,
        bins=bins,
        alpha=0.6,
        label=f"Historical (μ={hist_vols.mean():.4f})",
        color=COLORS["blue"],
        density=True,
    )
    ax.hist(
        gen_vols,
        bins=bins,
        alpha=0.6,
        label=f"Generated (μ={gen_vols.mean():.4f})",
        color=COLORS["copper"],
        density=True,
    )
    # 显示文字：序列波动率（标准差）
    ax.set_xlabel("Sequence Volatility (std)")
    ax.set_title(f"{active_regime_names[regime_id]}")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)

# 显示文字：密度
axes[0].set_ylabel("Density")
# 显示文字：历史序列与生成序列的波动率分布
fig.suptitle("Sequence volatility distributions, historical and generated", fontsize=12)
# 显示文字：每个市场状态对应一幅子图，其中叠加两份按序列计算的波动率直方图，并在图例中给出各自的均值。两幅子图里，生成数据的取值范围都与历史数据相当，且分布有较大重叠。不过生成分布整体更靠右，上尾所占比例更大，均值也更高。
show_with_alt(
    fig,
    "Two overlaid histograms of per-sequence volatility, one panel per regime, with "
    "each panel's legend giving the two means. In both panels the generated "
    "distribution covers the same range as the historical one and overlaps it "
    "substantially, while sitting further right, with more weight in the upper tail "
    "and a higher mean.",
)


# %% [markdown]
# <a id="11-save-samples-model-checkpoint-saved-after-training"></a>
#
# ## 11. 保存样本（模型检查点已在训练后保存）

# %%
# 保存样本和元数据，模型检查点已在训练小节保存
samples_dir = OUTPUT_DIR / "samples"
samples_dir.mkdir(parents=True, exist_ok=True)

np.save(samples_dir / "synthetic_sequences.npy", synthetic_sequences)
np.save(samples_dir / "holdout_returns.npy", holdout_returns)
np.save(samples_dir / "train_returns.npy", returns)
np.save(samples_dir / "historical_sequences.npy", sequences)
np.save(samples_dir / "seq_regime_labels.npy", seq_regime_labels)

# 保存指定市场状态下的生成样本
for regime_id, samples in regime_samples.items():
    np.save(samples_dir / f"regime_{regime_id}_samples.npy", samples)
np.save(samples_dir / "active_regime_names.npy", np.array(active_regime_names))

# 保存评估元数据
metadata = {
    "created_at": datetime.now(UTC).isoformat(),
    "config": CONFIG,
    "n_samples": N_SYNTHETIC,
    "evaluation": {
        "mean_ks_statistic": stats_results["mean_ks_statistic"],
        "correlation_error": stats_results["correlation_error"],
        "autocorrelation_error": stats_results["autocorrelation_error"],
        "tstr_ratio": tstr_results["tstr_ratio"],
    },
}
with open(samples_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2, default=str)

# 显示文字：样本已保存到 `{samples_dir}`/
print(f"Saved samples to: {samples_dir}/")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **可解释分解**：Diffusion-TS 将去噪预测分解为趋势（多项式）、季节（傅里叶）和残差成分，便于观察生成器怎样重建序列。
#
# 2. **傅里叶损失保留频谱结构**：频域正则项促使生成序列复现原数据的自相关和周期模式，对生成逼真的金融时间序列至关重要。
#
# 3. **分类器引导使条件生成成为可能**：在加噪数据上另行训练分类器，可以把采样引向指定的低波动或高波动状态，从而用合成数据开展针对特定市场状态的压力测试。
#
# 4. **DDIM 快速采样**：将反向步数从 500 降到 50，速度约提升 10 倍，而质量损失很小，使这一生成方法在实际中可用。
#
# **局限**：
# - 分类器引导的质量依赖状态标签的准确性，而这里的 HMM 较简单。
# - 每种应用场景都需调节引导系数。
# - 高维生成（本例为 20 项资产）需要大量计算，扩大标的范围还会进一步增加成本。
#
# **下一步**：第 5.8 节将使用“保真度、实用性与隐私”框架系统评估各类合成数据生成器。
