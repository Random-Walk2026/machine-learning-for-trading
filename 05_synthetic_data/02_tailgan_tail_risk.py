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
# <a id="tail-gan-learning-to-generate-tail-risk-preserving-scenarios"></a>
#
# # Tail-GAN：学习生成保留尾部风险特征的情景
#
# **第 5 章：合成数据生成**
# **对应章节**：第 5.5 节（用于金融时间序列的 GAN）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本笔记本使用 PyTorch/CUDA 训练模型。也可以在 CPU 上运行，
# > 但训练可能非常慢。要使用 GPU 加速，请运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/02_tailgan_tail_risk.py
# > ```
#
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本笔记本实现了 **Tail-GAN**（Cont, Xu, and Zhang 2022）。这种 GAN 架构利用可微排序，在合成金融情景中保留尾部风险特征（VaR、ES）。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 理解可微排序如何使梯度能够通过分位数计算（VaR/ES）传播
# - 实现约束投影，使 $W \cdot VaR \leq ES$ 成立
# - 生成保留尾部风险结构的投资组合损益情景
# - 使用 VaR/ES 的相对误差评估生成质量
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
#
# 第 5.5 节讨论 Tail-GAN 如何通过直接针对特定风险指标来弥补 TimeGAN 的不足，而非笼统地匹配分布。
#
# <a id="prerequisites"></a>
#
# ## 前提条件
#
# 需要 ETF 数据。生成器将输出限制在 [-1, 1] 内，因此要用收益率的最大绝对值对各收益率做除法缩放，使整个尾部都落在限幅范围内，避免在边界处饱和。

# %%
# 中文说明
# Tail-GAN：生成保留尾部风险特征的情景（Cont et al., 2022）。
"""Tail-GAN: Tail-risk preserving scenario generation (Cont et al., 2022)."""

import warnings
from pathlib import Path

# 两个库会在本笔记本无法控制的导入路径上发出警告。
# 按警告类别和模块屏蔽这些警告，使笔记本自身代码发出的警告仍能显示。
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from IPython.display import Image, display
from plotly.subplots import make_subplots

from data import load_etfs
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
N_EPOCHS = 3000
BATCH_SIZE = 1000
LATENT_DIM = 1000
N_COLS = 100  # 每个情景的时间步数
N_STRATEGIES = 32  # 投资组合策略数
N_SCENARIO_MULTIPLIER = 10  # 情景数量的倍数（batch_size * 此值）
RETRAIN = False  # 设为 True 可强制重新训练，即使已有检查点
SEED = 1  # 固定随机种子以复现 §5.5 正文中的数值（VaR 22.5% / ES 21.0%）

# 生成器将输出限制在 [-1, 1] 内。将收益率的最大绝对值映射到此值，
# 留出少量余量，使生成器仍能达到极值，同时避免在限幅边界处饱和。
MAX_SCALED_RETURN = 0.95

# %%
set_global_seeds(SEED)

# 路径
CHECKPOINT_PATH = get_output_dir(5, "tailgan") / "checkpoints" / "tailgan_model.pt"

# 设备设置
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

# %% [markdown]
# <a id="tail-gan-architecture"></a>
#
# ## Tail-GAN 架构
#
# Tail-GAN 使用**可微排序**计算 VaR 和 ES，使梯度能够通过分位数估计传播。生成器学习生成满足 $W \cdot VaR \leq ES$ 的情景，从而确保尾部风险结构符合实际。

# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "tailgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "tailgan_architecture.jpeg", width=800))

print(f"Device: {device}")

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 超参数设置参照 Zhang et al. (2022)：

# %%
CONFIG = {
    # 训练
    "n_epochs": N_EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr_D": 1e-7,
    "lr_G": 1e-6,
    "b1": 0.5,  # Adam 的 beta1 参数
    "b2": 0.999,  # Adam 的 beta2 参数
    # 架构
    "latent_dim": LATENT_DIM,
    "n_rows": 5,  # 每个情景的资产数
    "n_cols": N_COLS,  # 每个情景的时间步数
    # Tail-GAN 专用参数
    "temp": 0.01,  # 神经排序的温度参数
    "alphas": [0.05],  # VaR/ES 的分位数水平
    "W": 10.0,  # 尺度参数
    "project": True,  # 投影到约束集
    # 噪声分布
    "noise_name": "normal",  # "normal" 表示正态分布，"t5" 表示 Student-t(5) 分布
    # 策略
    "n_strategies": N_STRATEGIES,  # 投资组合策略数
    "Cap": 10,  # 投资本金
}

# 由配置推导的形状
R_shape = (CONFIG["n_rows"], CONFIG["n_cols"])
# 显示文字：收益率矩阵形状：`{R_shape}`
print(f"Return matrix shape: {R_shape}")
# 显示文字：训练轮数：`{CONFIG['n_epochs']}`，批大小：`{CONFIG['batch_size']}`
print(f"Epochs: {CONFIG['n_epochs']}, Batch size: {CONFIG['batch_size']}")

# %% [markdown]
# <a id="2-data-loading"></a>
#
# ## 2. 加载数据
#
# 我们使用 ETF 收益率并构建投资组合策略，以生成损益情景。
#
# **重要**：生成器将输出限制在 [-1, 1] 内，因此，缩放后落在此范围之外的输入值绝不可能被复现。对于专门用来匹配极值的*尾部*模型，这是致命的缺陷。缩放时用收益率的最大绝对值作除数的基准，使最大幅度的收益率恰好落在限幅边界内侧。这样，生成器就能覆盖包括两端尾部在内的整个经验取值范围。此时大部分收益率都远离边界，区间两端则留给模型专门学习的尾部。


# %%
def load_etf_returns() -> tuple[np.ndarray, float]:
    # 中文说明
    # 加载 ETF 收益率，用于生成情景。
    #
    # 返回值：
    #     元组 (scaled_returns, scale_factor)，其中：
    #     - scaled_returns：缩放至 [-1, 1] 范围内的收益率
    #     - scale_factor：用于逆变换的乘数
    """Load ETF returns for scenario generation.

    Returns:
        Tuple of (scaled_returns, scale_factor) where:
        - scaled_returns: Returns scaled to fit [-1, 1] range
        - scale_factor: Multiplier used (for inverse transform)
    """
    # 使用数据加载器（可处理 Docker 路径和本地路径）
    df = load_etfs()

    # 计算收益率
    returns = (
        df.sort(["symbol", "timestamp"])
        .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
        .filter(pl.col("return").is_not_null())
    )

    # 通过透视转换为宽表
    pivot = (
        returns.pivot(values="return", index="timestamp", on="symbol")
        .drop("timestamp")
        .drop_nulls()
    )

    # 选取部分资产
    n_assets = CONFIG["n_rows"]
    data = pivot.select(pivot.columns[:n_assets]).to_numpy()

    # 将收益率的最大绝对值映射到 MAX_SCALED_RETURN，使整个经验取值范围
    # 都落在生成器的限幅区间内（见上方的 Markdown 说明）。
    scale_factor = np.abs(data).max() / MAX_SCALED_RETURN
    scaled_data = data / scale_factor

    # 显示文字：已加载收益率：`{data.shape}`（天数 x 资产数）
    print(f"Loaded returns: {data.shape} (days x assets)")
    # 显示文字：原始收益率范围：[`{data.min():.4f}`, `{data.max():.4f}`]
    print(f"Raw return range: [{data.min():.4f}, {data.max():.4f}]")
    # 显示文字：缩放因子：`{scale_factor:.4f}`
    print(f"Scale factor: {scale_factor:.4f}")
    # 显示文字：缩放后的收益率范围：[`{scaled_data.min():.4f}`, `{scaled_data.max():.4f}`]
    print(f"Scaled return range: [{scaled_data.min():.4f}, {scaled_data.max():.4f}]")

    return scaled_data, scale_factor


returns_data, SCALE_FACTOR = load_etf_returns()

# %% [markdown]
# <a id="3-scenario-and-strategy-generation"></a>
#
# ## 3. 生成情景和策略
#
# 创建收益率情景和投资组合策略，用于计算损益。


# %%
def create_scenarios(returns: np.ndarray, n_scenarios: int, seq_len: int) -> np.ndarray:
    # 中文说明
    # 使用滚动窗口从收益率序列中创建情景。
    #
    # 参数：
    #     returns: 形状为 (T, n_assets) 的日收益率
    #     n_scenarios: 要创建的情景数
    #     seq_len: 每个情景的长度
    #
    # 返回值：
    #     scenarios: 形状为 (n_scenarios, n_assets, seq_len) 的收益率情景
    """Create rolling window scenarios from returns.

    Args:
        returns: (T, n_assets) daily returns
        n_scenarios: Number of scenarios to create
        seq_len: Length of each scenario

    Returns:
        scenarios: (n_scenarios, n_assets, seq_len) return scenarios
    """
    T, n_assets = returns.shape
    max_start = T - seq_len

    # 随机选取起点
    starts = np.random.randint(0, max_start, size=n_scenarios)

    scenarios = np.zeros((n_scenarios, n_assets, seq_len))
    for i, start in enumerate(starts):
        scenarios[i] = returns[start : start + seq_len].T

    return scenarios


# %% [markdown]
# <a id="portfolio-strategy-weights"></a>
#
# ### 投资组合策略权重
#
# 我们希望保留这些随机多空投资组合的损益分布。


# %%
def create_strategies(n_strategies: int, n_assets: int) -> np.ndarray:
    # 中文说明
    # 创建随机多空投资组合策略。
    #
    # 对随机权重归一化，使其绝对值之和为 1。
    #
    # 参数：
    #     n_strategies: 投资组合策略数
    #     n_assets: 资产数
    #
    # 返回值：
    #     weights: 形状为 (n_strategies, n_assets) 的投资组合权重
    """Create random long-short portfolio strategies.

    Random weights normalized to sum to 1.

    Args:
        n_strategies: Number of portfolio strategies
        n_assets: Number of assets

    Returns:
        weights: (n_strategies, n_assets) portfolio weights
    """
    # 随机权重（空头头寸的权重可为负）
    weights = np.random.randn(n_strategies, n_assets)
    # 对每个策略的权重进行归一化
    weights = weights / np.abs(weights).sum(axis=1, keepdims=True)
    return weights


# 创建情景和策略
n_scenarios = CONFIG["batch_size"] * N_SCENARIO_MULTIPLIER
scenarios = create_scenarios(returns_data, n_scenarios, CONFIG["n_cols"])
strategies = create_strategies(CONFIG["n_strategies"], CONFIG["n_rows"])

# 显示文字：已创建 `{len(scenarios)}` 个情景，每个情景的形状为 `{scenarios[0].shape}`
print(f"Created {len(scenarios)} scenarios of shape {scenarios[0].shape}")
# 显示文字：已创建 `{len(strategies)}` 个投资组合策略
print(f"Created {len(strategies)} portfolio strategies")

# %% [markdown]
# <a id="4-neural-sort-differentiable-sorting"></a>
#
# ## 4. 神经排序（可微排序）
#
# 可微排序是使梯度能够通过 VaR/ES 计算传播的关键。


# %%
def deterministic_neural_sort(s: torch.Tensor, tau: float) -> torch.Tensor:
    # 中文说明
    # 使用神经排序实现可微排序（Cont et al., 2022）。
    #
    # 参数：
    #     s: 待排序的输入元素。形状：(batch_size, n, 1)
    #     tau: 松弛温度（越低 = 排序越接近硬排序）
    #
    # 返回值：
    #     P_hat: 软置换矩阵。形状：(batch_size, n, n)
    """Differentiable sorting via neural sort (Cont et al., 2022).

    Args:
        s: Input elements to sort. Shape: (batch_size, n, 1)
        tau: Temperature for relaxation (lower = sharper sort)

    Returns:
        P_hat: Soft permutation matrix. Shape: (batch_size, n, n)
    """
    n = s.size()[1]
    one = torch.ones((n, 1), device=s.device, dtype=s.dtype)

    # 两两元素之差的绝对值
    A_s = torch.abs(s - s.permute(0, 2, 1))

    # 对差值求和
    B = torch.matmul(A_s, torch.matmul(one, one.T))

    # 按位置缩放
    scaling = n + 1 - 2 * (torch.arange(n, device=s.device, dtype=s.dtype) + 1)
    C = torch.matmul(s, scaling.unsqueeze(0))

    # 计算置换得分
    P_max = (C - B).permute(0, 2, 1)

    # 使用 softmax 得到软置换矩阵
    P_hat = torch.nn.functional.softmax(P_max / tau, dim=-1)

    return P_hat


# %% [markdown]
# <a id="5-score-functions"></a>
#
# ## 5. 评分函数
#
# 使用评分函数施加 VaR/ES 约束。
# S_quant 函数的优化性质优于通用的 S_stats 函数。


# %%
def G1_quant(v: torch.Tensor, W: float) -> torch.Tensor:
    # 中文说明
    # 用于分位数评分的 G1 函数。
    """G1 function for quantile scoring."""
    return -W * v**2 / 2


def G2_quant(e: torch.Tensor, alpha: float) -> torch.Tensor:
    # 中文说明
    # 用于分位数评分的 G2 函数。
    """G2 function for quantile scoring."""
    return alpha * e


def G2in_quant(e: torch.Tensor, alpha: float) -> torch.Tensor:
    # 中文说明
    # 用于分位数评分的 G2 积分函数。
    """G2 integral function for quantile scoring."""
    return alpha * e**2 / 2


# %% [markdown]
# <a id="quantile-score-function"></a>
#
# ### 分位数评分函数
#
# 核心评分函数将 VaR 和 ES 约束与指示函数结合起来。由于直接针对分位数风险，这种形式比通用评分规则具有更好的优化性质。


# %%
def S_quant(
    v: torch.Tensor, e: torch.Tensor, X: torch.Tensor, alpha: float, W: float
) -> torch.Tensor:
    # 中文说明
    # 专用于分位数的评分函数（Cont et al., 2022）。
    #
    # 该评分函数对 VaR 和 ES 施加约束，
    # 其优化性质优于通用评分函数。
    #
    # 参数：
    #     v: VaR 估计值，形状为 (n_strategies,)
    #     e: ES 估计值，形状为 (n_strategies,)
    #     X: 损益样本，形状为 (n_strategies, batch_size)，由判别器的输出转置得到
    #     alpha: 分位数水平（例如，5% VaR 对应 0.05）
    #     W: 尺度参数
    #
    # 返回值：
    #     score: 标量损失值
    """Quantile-specific score function (Cont et al., 2022).

    This scoring function has constraints on VaR and ES with
    better optimization properties than the general score.

    Args:
        v: VaR estimates (n_strategies,)
        e: ES estimates (n_strategies,)
        X: PnL samples (n_strategies, batch_size) - transposed from discriminator
        alpha: Quantile level (e.g., 0.05 for 5% VaR)
        W: Scale parameter

    Returns:
        score: Scalar loss value
    """
    if alpha < 0.5:
        # 左尾（亏损）
        indicator = (v.unsqueeze(1) >= X).float()
        rt = (
            (indicator - alpha) * (G1_quant(v.unsqueeze(1), W) - G1_quant(X, W))
            + (1.0 / alpha) * G2_quant(e.unsqueeze(1), alpha) * indicator * (v.unsqueeze(1) - X)
            + G2_quant(e.unsqueeze(1), alpha) * (e.unsqueeze(1) - v.unsqueeze(1))
            - G2in_quant(e.unsqueeze(1), alpha)
        )
    else:
        # 右尾（盈利）
        alpha_inv = 1 - alpha
        indicator = (v.unsqueeze(1) <= X).float()
        rt = (
            (indicator - alpha_inv) * (G1_quant(v.unsqueeze(1), W) - G1_quant(X, W))
            + (1.0 / alpha_inv)
            * G2_quant(-e.unsqueeze(1), alpha_inv)
            * indicator
            * (X - v.unsqueeze(1))
            + G2_quant(-e.unsqueeze(1), alpha_inv) * (v.unsqueeze(1) - e.unsqueeze(1))
            - G2in_quant(-e.unsqueeze(1), alpha_inv)
        )

    return torch.mean(rt)


# %% [markdown]
# <a id="6-score-criterion-module"></a>
#
# ## 6. 评分准则模块
#
# 封装评分函数，供训练时使用。


# %%
class ScoreCriterion(nn.Module):
    # 中文说明
    # 用于尾部风险约束的评分准则。
    """Score criterion for tail risk constraints."""

    def __init__(self, alphas: list[float], W: float):
        super().__init__()
        self.alphas = alphas
        self.W = W

    def forward(self, PNL_validity: torch.Tensor, PNL: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 计算所有分位数的总分。
        #
        # 参数：
        #     PNL_validity: 形状为 (n_strategies, 2*len(alphas)) 的 VaR/ES 估计值
        #     PNL: 形状为 (batch_size, n_strategies) 的损益值
        #
        # 返回值：
        #     总分（对于真实数据，越低越好）
        """Compute score across all quantiles.

        Args:
            PNL_validity: (n_strategies, 2*len(alphas)) VaR/ES estimates
            PNL: (batch_size, n_strategies) PnL values

        Returns:
            Total score (lower is better for real data)
        """
        loss = 0.0
        for i, alpha in enumerate(self.alphas):
            v = PNL_validity[:, 2 * i]
            e = PNL_validity[:, 2 * i + 1]
            loss = loss + S_quant(v, e, PNL.T, alpha, self.W)
        return loss


# %% [markdown]
# <a id="7-pnl-computation"></a>
#
# ## 7. 损益计算
#
# 使用 Transform.py 的简化版本，根据收益率计算投资组合损益。


# %%
def compute_pnl(R: torch.Tensor, strategies: torch.Tensor, Cap: float = 10.0) -> torch.Tensor:
    # 中文说明
    # 根据收益率情景计算投资组合损益。
    #
    # 参数：
    #     R: 形状为 (batch_size, n_assets, n_cols) 的收益率情景
    #     strategies: 形状为 (n_strategies, n_assets) 的投资组合权重
    #     Cap: 投资本金
    #
    # 返回值：
    #     PNL: 形状为 (batch_size, n_strategies) 的投资组合损益
    """Compute portfolio PnL from return scenarios.

    Args:
        R: (batch_size, n_assets, n_cols) return scenarios
        strategies: (n_strategies, n_assets) portfolio weights
        Cap: Investment capital

    Returns:
        PNL: (batch_size, n_strategies) portfolio PnL
    """
    batch_size, n_assets, n_cols = R.shape

    # 将收益率转换为价格（初始价格为 1）
    ones = torch.ones(batch_size, n_assets, 1, device=R.device, dtype=R.dtype)
    prices = torch.cat([ones, R], dim=2)
    prices = torch.cumsum(prices, dim=2)

    # 计算每个策略的损益：对（权重 * price_change * Cap）求和
    # 每项资产的期末价格 - 期初价格
    price_change = prices[:, :, -1] - prices[:, :, 0]  # (batch, n_assets)

    # 投资组合损益 = 对所有资产的 权重 * price_change * Cap 求和
    # strategies: (n_strategies, n_assets)
    # price_change: (batch, n_assets)
    PNL = Cap * torch.matmul(price_change, strategies.T)  # (batch, n_strategies)

    return PNL


# %% [markdown]
# <a id="8-generator-architecture"></a>
#
# ## 8. 生成器架构
#
# 使用带批归一化的 4 层 MLP，将输出限制在 [-1, 1] 内。


# %%
class Generator(nn.Module):
    # 中文说明
    # Tail-GAN 生成器（Cont et al., 2022）。
    #
    # 架构：latent_dim -> 128 -> 256 -> 512 -> 1024 -> 输出
    # 使用 BatchNorm 和 LeakyReLU(0.2)。
    # 输出被限制在 [-1, 1] 内。
    """Tail-GAN Generator (Cont et al., 2022).

    Architecture: latent_dim -> 128 -> 256 -> 512 -> 1024 -> output
    Uses BatchNorm and LeakyReLU(0.2).
    Output is clamped to [-1, 1].
    """

    def __init__(self, latent_dim: int, output_shape: tuple[int, int]):
        super().__init__()
        self.output_shape = output_shape
        output_dim = output_shape[0] * output_shape[1]

        def block(in_feat: int, out_feat: int, normalize: bool = True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 从噪声生成收益率情景。
        #
        # 参数：
        #     z: 形状为 (batch_size, latent_dim) 的噪声
        #
        # 返回值：
        #     R: 形状为 (batch_size, n_assets, n_cols) 的收益率情景，取值限制在 [-1, 1] 内
        """Generate return scenarios from noise.

        Args:
            z: (batch_size, latent_dim) noise

        Returns:
            R: (batch_size, n_assets, n_cols) return scenarios, clamped to [-1, 1]
        """
        x = self.model(z)
        x = torch.clamp(x, min=-1, max=1)
        return x.view(x.shape[0], *self.output_shape)


# %% [markdown]
# <a id="9-discriminator-architecture"></a>
#
# ## 9. 判别器架构
#
# 以排序后的损益为输入，经过约束投影后输出 VaR/ES 估计值。


# %%
class Discriminator(nn.Module):
    # 中文说明
    # Tail-GAN 判别器（Cont et al., 2022）。
    #
    # 架构：batch_size -> 256 -> 128 -> 2*len(alphas)
    # 使用神经排序实现可微排序。
    # 将输出投影到约束集 W*v <= e。
    """Tail-GAN Discriminator (Cont et al., 2022).

    Architecture: batch_size -> 256 -> 128 -> 2*len(alphas)
    Uses neural sort for differentiable sorting.
    Projects outputs onto constraint set W*v <= e.
    """

    def __init__(
        self,
        batch_size: int,
        alphas: list[float],
        W: float,
        temp: float,
        project: bool,
        strategies: torch.Tensor,
        Cap: float,
    ):
        super().__init__()
        self.W = W
        self.alphas = alphas
        self.temp = temp
        self.do_project = project
        self.strategies = strategies
        self.Cap = Cap

        self.model = nn.Sequential(
            nn.Linear(batch_size, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 2 * len(alphas)),
        )

    def project_op(self, validity: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 投影到约束集 W*v <= e。
        """Project onto constraint set W*v <= e."""
        for i, alpha in enumerate(self.alphas):
            v = validity[:, 2 * i].clone()
            e = validity[:, 2 * i + 1].clone()
            indicator = torch.sign(torch.tensor(0.5 - alpha, device=validity.device))

            # 检查是否违反约束：W*v >= e
            violated = self.W * v >= e

            # 违反约束时投影到边界上
            v_proj = torch.where(violated, (v + self.W * e) / (1 + self.W**2), v)
            e_proj = torch.where(violated, self.W * (v + self.W * e) / (1 + self.W**2), e)

            validity[:, 2 * i] = indicator * v_proj
            validity[:, 2 * i + 1] = indicator * e_proj

        return validity

    def forward(self, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 中文说明
        # 根据收益率情景估计 VaR/ES。
        #
        # 参数：
        #     R: 形状为 (batch_size, n_assets, n_cols) 的收益率情景
        #
        # 返回值：
        #     PNL: 形状为 (batch_size, n_strategies) 的投资组合损益
        #     validity: 形状为 (n_strategies, 2*len(alphas)) 的 VaR/ES 估计值
        """Process return scenarios to VaR/ES estimates.

        Args:
            R: (batch_size, n_assets, n_cols) return scenarios

        Returns:
            PNL: (batch_size, n_strategies) portfolio PnL
            validity: (n_strategies, 2*len(alphas)) VaR/ES estimates
        """
        # 计算投资组合损益
        PNL = compute_pnl(R, self.strategies, self.Cap)

        # 转置以便按策略分别处理
        PNL_T = PNL.T  # (n_strategies, batch_size)

        # 使用神经排序实现可微排序
        PNL_s = PNL_T.unsqueeze(-1)  # (n_strategies, batch_size, 1)
        perm_matrix = deterministic_neural_sort(PNL_s, self.temp)
        PNL_sorted = torch.bmm(perm_matrix, PNL_s)  # (n_strategies, batch_size, 1)
        PNL_sorted = PNL_sorted.squeeze(-1)  # (n_strategies, batch_size)

        # 使用 MLP 预测 VaR/ES
        validity = self.model(PNL_sorted)  # (n_strategies, 2*len(alphas))

        # 投影到约束集
        if self.do_project:
            validity = self.project_op(validity)

        return PNL, validity


# %% [markdown]
# <a id="10-initialize-models"></a>
#
# ## 10. 初始化模型

# %%
# 将策略权重转换为张量
strategies_tensor = torch.tensor(strategies, dtype=torch.float32, device=device)

# 初始化模型
generator = Generator(
    latent_dim=CONFIG["latent_dim"],
    output_shape=R_shape,
).to(device)

discriminator = Discriminator(
    batch_size=CONFIG["batch_size"],
    alphas=CONFIG["alphas"],
    W=CONFIG["W"],
    temp=CONFIG["temp"],
    project=CONFIG["project"],
    strategies=strategies_tensor,
    Cap=CONFIG["Cap"],
).to(device)

criterion = ScoreCriterion(CONFIG["alphas"], CONFIG["W"])

# 优化器
optimizer_G = torch.optim.Adam(
    generator.parameters(), lr=CONFIG["lr_G"], betas=(CONFIG["b1"], CONFIG["b2"])
)
optimizer_D = torch.optim.Adam(
    discriminator.parameters(), lr=CONFIG["lr_D"], betas=(CONFIG["b1"], CONFIG["b2"])
)

# 显示文字：生成器参数量：`{sum((p.numel() for p in generator.parameters())):,}`
print(f"Generator params: {sum(p.numel() for p in generator.parameters()):,}")
# 显示文字：判别器参数量：`{sum((p.numel() for p in discriminator.parameters())):,}`
print(f"Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}")

# %%
# 检查是否已有检查点
SKIP_TRAINING = False
if CHECKPOINT_PATH.exists() and not RETRAIN:
    # 显示文字：正在从 `{CHECKPOINT_PATH}` 加载检查点
    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    SCALE_FACTOR = checkpoint["scale_factor"]
    history = checkpoint["history"]
    # 显示文字：已加载训练了 `{len(history['d_loss'])}` 轮的模型
    print(f"  Loaded model trained for {len(history['d_loss'])} epochs")
    # 显示文字：最终判别器损失：`{history['d_loss'][-1]:.6f}`，生成器损失：`{history['g_loss'][-1]:.6f}`
    print(f"  Final D loss: {history['d_loss'][-1]:.6f}, G loss: {history['g_loss'][-1]:.6f}")
    SKIP_TRAINING = True
else:
    if RETRAIN:
        # 显示文字：RETRAIN=True，从头开始训练
        print("RETRAIN=True, training from scratch")
    else:
        # 显示文字：未找到检查点，从头开始训练
        print("No checkpoint found, training from scratch")

# %% [markdown]
# <a id="11-create-dataloader"></a>
#
# ## 11. 创建 DataLoader

# %%
# 将情景转换为张量数据集
scenarios_tensor = torch.tensor(scenarios, dtype=torch.float32)
dataloader = torch.utils.data.DataLoader(
    scenarios_tensor,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    drop_last=True,  # 判别器要求批大小固定
)

# 显示文字：DataLoader：共 `{len(dataloader)}` 批，每批 `{CONFIG['batch_size']}` 个样本
print(f"DataLoader: {len(dataloader)} batches of size {CONFIG['batch_size']}")

# %% [markdown]
# <a id="12-training-loop"></a>
#
# ## 12. 训练循环


# %%
def sample_noise(batch_size: int, latent_dim: int, noise_name: str) -> torch.Tensor:
    # 中文说明
    # 为生成器采样噪声。支持高斯分布和 Student-t 分布。
    """Sample noise for generator. Supports Gaussian and Student-t."""
    if noise_name.startswith("t"):
        df = int(noise_name[1:])
        z = np.random.standard_t(df, (batch_size, latent_dim))
    else:
        z = np.random.normal(0, 1, (batch_size, latent_dim))
    return torch.tensor(z, dtype=torch.float32, device=device)


# %%
if not SKIP_TRAINING:
    # 训练记录
    history = {"d_loss": [], "g_loss": []}

    print("=" * 60)
    print("TRAINING TAIL-GAN")
    print("=" * 60)
    # 显示文字：训练轮数：`{CONFIG['n_epochs']}`，批大小：`{CONFIG['batch_size']}`
    print(f"Epochs: {CONFIG['n_epochs']}, Batch size: {CONFIG['batch_size']}")
    print(f"lr_D: {CONFIG['lr_D']}, lr_G: {CONFIG['lr_G']}, W: {CONFIG['W']}")
    print()

# %%
if not SKIP_TRAINING:
    for epoch in range(CONFIG["n_epochs"]):
        epoch_loss_D = []
        epoch_loss_G = []

        for i, R in enumerate(dataloader):
            R = R.to(device)

            # 采样噪声
            z = sample_noise(R.shape[0], CONFIG["latent_dim"], CONFIG["noise_name"])

            # 生成合成收益率
            gen_R = generator(z)

            # ---------------------
            # 训练判别器
            # ---------------------
            optimizer_D.zero_grad()

            # 真实数据得分
            PNL_real, validity_real = discriminator(R)
            real_score = criterion(validity_real, PNL_real)

            # 合成数据得分（用真实损益对合成数据的 VaR/ES 估计值评分）
            PNL_fake, validity_fake = discriminator(gen_R)
            fake_score = criterion(validity_fake, PNL_real)

            # 判别器损失：最大化 real_score - fake_score
            # （等价于最小化 fake_score - real_score）
            loss_D = real_score - fake_score

            loss_D.backward(retain_graph=True)
            optimizer_D.step()

            epoch_loss_D.append(loss_D.item())

            # ---------------------
            # 训练生成器
            # ---------------------
            optimizer_G.zero_grad()

            # 生成器的目标是让从合成数据估计的 VaR 和 ES 在真实损益上获得较好的评分
            PNL_fake, validity_fake = discriminator(gen_R)
            loss_G = criterion(validity_fake, PNL_real)

            loss_G.backward()
            optimizer_G.step()

            epoch_loss_G.append(loss_G.item())

        # 记录本轮训练的损失
        d_loss = np.mean(epoch_loss_D)
        g_loss = np.mean(epoch_loss_G)
        history["d_loss"].append(d_loss)
        history["g_loss"].append(g_loss)

        # 记录训练进度
        if epoch % 100 == 0 or epoch == CONFIG["n_epochs"] - 1:
            # 显示文字：[训练轮次 `{epoch:4d}`/`{CONFIG['n_epochs']}`] 判别器损失：`{d_loss:.6f}`，生成器损失：`{g_loss:.6f}`
            print(
                f"[Epoch {epoch:4d}/{CONFIG['n_epochs']}] D loss: {d_loss:.6f}, G loss: {g_loss:.6f}",
                flush=True,
            )

    # 显示文字：训练完成！
    print("\nTraining complete!")

# %%
if not SKIP_TRAINING:
    # 保存检查点
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "scale_factor": SCALE_FACTOR,
        "history": history,
        "config": CONFIG,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    # 显示文字：检查点已保存至 `{CHECKPOINT_PATH}`
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")
else:
    # 显示文字：跳过训练（已加载检查点）
    print("Skipping training (checkpoint loaded)")

# %% [markdown]
# <a id="13-generate-synthetic-scenarios"></a>
#
# ## 13. 生成合成情景


# %%
def generate_synthetic(
    generator: nn.Module,
    n_samples: int,
    latent_dim: int,
    noise_name: str,
) -> np.ndarray:
    # 中文说明
    # 生成合成收益率情景。
    """Generate synthetic return scenarios."""
    generator.eval()
    with torch.no_grad():
        z = sample_noise(n_samples, latent_dim, noise_name)
        synthetic = generator(z)
    return synthetic.cpu().numpy()


# 训练会改变全局随机数生成器的状态，因此要在采样前重设随机种子。
# 否则，自己训练模型的读者与加载检查点的读者会得到不同的尾部风险数值。
set_global_seeds(SEED)

n_synthetic = len(scenarios)
synthetic_scenarios = generate_synthetic(
    generator, n_synthetic, CONFIG["latent_dim"], CONFIG["noise_name"]
)

# 显示文字：已生成 `{n_synthetic}` 个合成情景
print(f"Generated {n_synthetic} synthetic scenarios")
print(f"Shape: {synthetic_scenarios.shape}")

# %% [markdown]
# <a id="14-evaluation"></a>
#
# ## 14. 评估
#
# <a id="fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ### 保真度：使用 PCA 和 t-SNE 进行可视化比较
#
# 我们将真实情景和合成情景都投影到 2 维空间，
# 以评估生成器能否覆盖真实数据在数据流形上所占的区域。

# %%
fig = plot_fidelity_comparison(
    scenarios,
    synthetic_scenarios,
    title="Tail-GAN: Real vs Synthetic Distribution",
    n_samples=1000,
    flatten_method="mean",  # 对各资产取平均值以便可视化
)
# 显示文字：两幅散点图比较了对各资产取平均值后的真实情景与合成情景。在 PCA 投影中，合成样本点在原点处形成一个小而密集的点簇，而真实样本点沿两个主成分方向都分布得更广，还有几个真实离群点远在左侧。在 t-SNE 投影中，合成样本点同样集中在中心附近，而真实样本点在其周围形成范围大得多的点云。合成点云完全位于真实点云之内，没有覆盖整个真实点云。
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic scenarios after averaging across "
    "assets. In the PCA projection the synthetic points form a small dense cluster at "
    "the origin while the real points spread much further in both components, with "
    "several real outliers far to the left. In the t-SNE projection the synthetic "
    "points again concentrate near the centre and the real points form a much wider "
    "surrounding cloud. The synthetic cloud is contained within the real one rather "
    "than covering it.",
)

# %% [markdown]
# **解读**：合成点云位于真实点云*内部*，两者并不重合。在两种投影中，生成器产生的情景都集中在中心附近，而真实情景的分布范围要广得多。因此，从这幅取平均值后的图来看，生成情景的离散程度不足，未能覆盖产生那些真实极端点的市场状态。
#
# 不过，读图时也要注意其局限：`flatten_method="mean"` 在投影之前先对每个情景中的各项资产取平均值，因此丢失了资产间的结构，也使图中各组数据的分布范围都缩小了。这张图只能粗略展示覆盖范围，无法衡量 Tail-GAN 优化的目标。下文的尾部风险指标根据投资组合损益计算，直接衡量模型的实际目标。因此，即使生成情景在这张图中显得过于集中，按损益衡量时仍可能高估尾部风险的严重程度。

# %% [markdown]
# <a id="tail-risk-metrics"></a>
#
# ### 尾部风险指标
#
# 真实情景和合成情景都使用缩放后的尺度，因此可以用相对误差进行比较。
# 为便于解读，我们也报告原始尺度下的 VaR 和 ES。


# %%
def compute_portfolio_pnl_np(
    scenarios: np.ndarray, strategies: np.ndarray, Cap: float = 10.0
) -> np.ndarray:
    # 中文说明
    # 计算投资组合损益（用于评估的 NumPy 版本）。
    """Compute portfolio PnL (numpy version for evaluation)."""
    batch_size, n_assets, n_cols = scenarios.shape

    # 将收益率转换为价格
    ones = np.ones((batch_size, n_assets, 1))
    prices = np.concatenate([ones, scenarios], axis=2)
    prices = np.cumsum(prices, axis=2)

    # 价格变动
    price_change = prices[:, :, -1] - prices[:, :, 0]

    # 投资组合损益
    PNL = Cap * np.dot(price_change, strategies.T)
    return PNL


# %% [markdown]
# 根据投资组合损益计算风险价值和预期短缺的经验估计值。


# %%
def empirical_var_es(pnl: np.ndarray, alpha: float) -> tuple[float, float]:
    # 中文说明
    # 计算 VaR 和 ES 的经验估计值。
    """Compute empirical VaR and ES."""
    var = np.percentile(pnl, alpha * 100)
    es = pnl[pnl <= var].mean() if np.any(pnl <= var) else var
    return var, es


# %%
# 分别计算真实情景和合成情景下的损益
real_pnl = compute_portfolio_pnl_np(scenarios, strategies)
synth_pnl = compute_portfolio_pnl_np(synthetic_scenarios, strategies)

alpha = CONFIG["alphas"][0]

# 各策略的指标
real_vars, real_ess = [], []
synth_vars, synth_ess = [], []

for i in range(CONFIG["n_strategies"]):
    r_var, r_es = empirical_var_es(real_pnl[:, i], alpha)
    s_var, s_es = empirical_var_es(synth_pnl[:, i], alpha)
    real_vars.append(r_var)
    real_ess.append(r_es)
    synth_vars.append(s_var)
    synth_ess.append(s_es)

# 汇总指标
real_var_mean = np.mean(real_vars)
synth_var_mean = np.mean(synth_vars)
real_es_mean = np.mean(real_ess)
synth_es_mean = np.mean(synth_ess)

var_re = abs(synth_var_mean - real_var_mean) / abs(real_var_mean) * 100
es_re = abs(synth_es_mean - real_es_mean) / abs(real_es_mean) * 100

print("=" * 60)
print(f"TAIL RISK COMPARISON (α = {alpha})")
print("=" * 60)
# 显示文字：风险价值（`{int(alpha * 100)}`% 分位数）：
print(f"\nValue at Risk ({int(alpha * 100)}% quantile):")
# 显示文字：真实均值：      `{real_var_mean:.6f}`
print(f"  Real mean:      {real_var_mean:.6f}")
# 显示文字：合成均值： `{synth_var_mean:.6f}`
print(f"  Synthetic mean: {synth_var_mean:.6f}")
# 显示文字：相对误差： `{var_re:.1f}`%
print(f"  Relative error: {var_re:.1f}%")

# 显示文字：预期短缺（低于 VaR 的损益均值）：
print("\nExpected Shortfall (mean below VaR):")
# 显示文字：真实均值：      `{real_es_mean:.6f}`
print(f"  Real mean:      {real_es_mean:.6f}")
# 显示文字：合成均值： `{synth_es_mean:.6f}`
print(f"  Synthetic mean: {synth_es_mean:.6f}")
# 显示文字：相对误差： `{es_re:.1f}`%
print(f"  Relative error: {es_re:.1f}%")

# %% [markdown]
# 上面两项误差比较的都是各策略的*平均值*，因此生成器对某个策略风险的高估可能被它对另一个策略风险的低估抵消。书中引用的就是这个汇总数值，但它不能证明任何单个策略的估计值与真实值吻合。在阅读下面的散点图之前，先单独衡量各策略的吻合程度。

# %%
real_vars_arr = np.asarray(real_vars)
synth_vars_arr = np.asarray(synth_vars)
real_ess_arr = np.asarray(real_ess)
synth_ess_arr = np.asarray(synth_ess)

var_per_strategy_re = np.abs(synth_vars_arr - real_vars_arr) / np.abs(real_vars_arr) * 100
es_per_strategy_re = np.abs(synth_ess_arr - real_ess_arr) / np.abs(real_ess_arr) * 100

print("=" * 60)
print("PER-STRATEGY AGREEMENT")
print("=" * 60)
print(f"\nStrategies: {CONFIG['n_strategies']}")
# 显示文字：VaR  相关系数（真实值与合成值）： `{np.corrcoef(real_vars_arr, synth_vars_arr)[0, 1]:.3f}`
print(
    f"\nVaR  correlation (real vs synthetic): {np.corrcoef(real_vars_arr, synth_vars_arr)[0, 1]:.3f}"
)
# 显示文字：ES   相关系数（真实值与合成值）： `{np.corrcoef(real_ess_arr, synth_ess_arr)[0, 1]:.3f}`
print(f"ES   correlation (real vs synthetic): {np.corrcoef(real_ess_arr, synth_ess_arr)[0, 1]:.3f}")
# 显示文字：VaR  各策略 |相对误差| 的中位数： `{np.median(var_per_strategy_re):.1f}`%
print(f"\nVaR  median |relative error| per strategy: {np.median(var_per_strategy_re):.1f}%")
# 显示文字：ES   各策略 |相对误差| 的中位数： `{np.median(es_per_strategy_re):.1f}`%
print(f"ES   median |relative error| per strategy: {np.median(es_per_strategy_re):.1f}%")
# 显示文字：合成 VaR 比真实 VaR 更负的策略占比： `{(synth_vars_arr < real_vars_arr).mean():.0%}`
print(
    f"\nStrategies where synthetic VaR is more negative than real: "
    f"{(synth_vars_arr < real_vars_arr).mean():.0%}"
)
# 显示文字：合成 ES 比真实 ES 更负的策略占比： `{(synth_ess_arr < real_ess_arr).mean():.0%}`
print(
    f"Strategies where synthetic ES  is more negative than real: "
    f"{(synth_ess_arr < real_ess_arr).mean():.0%}"
)

# %% [markdown]
# **解读**：上面输出的两个合成均值都比相应的真实均值更负，说明生成器捕捉到了尾部的大致形态，但高估了尾部损失的严重程度。对一个小型教学模型而言，这样的表现尚属合理，但还达不到生产应用的要求。缩放将绝对值最大的收益率映射到紧靠截断边界的内侧，使生成器能够覆盖整个经验分布的尾部，因此剩余误差确实源于分布不匹配，并非截断边界切掉了尾部。两项相对误差相近，因为预期短缺是损益低于 VaR 时的条件均值，VaR 的偏移也会带动 ES 偏移。下面的散点图可以看出，这种差距是各策略普遍存在的系统性偏差，还是由少数离群点造成的。

# %% [markdown]
# <a id="15-visualization"></a>
#
# ## 15. 可视化

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=["Discriminator Loss", "Generator Loss", "VaR Comparison", "ES Comparison"],
)

# 损失曲线
fig.add_trace(
    go.Scatter(y=history["d_loss"], name="D Loss", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(y=history["g_loss"], name="G Loss", line=dict(color=COLORS["amber"])),
    row=1,
    col=2,
)

# VaR 比较
fig.add_trace(
    go.Scatter(
        x=real_vars, y=synth_vars, mode="markers", name="VaR", marker=dict(color=COLORS["blue"])
    ),
    row=2,
    col=1,
)
var_range = [min(real_vars + synth_vars), max(real_vars + synth_vars)]
fig.add_trace(
    go.Scatter(
        x=var_range,
        y=var_range,
        mode="lines",
        name="y=x",
        line=dict(dash="dash", color=COLORS["neutral"]),
    ),
    row=2,
    col=1,
)

# ES 比较
fig.add_trace(
    go.Scatter(
        x=real_ess, y=synth_ess, mode="markers", name="ES", marker=dict(color=COLORS["copper"])
    ),
    row=2,
    col=2,
)
es_range = [min(real_ess + synth_ess), max(real_ess + synth_ess)]
fig.add_trace(
    go.Scatter(
        x=es_range,
        y=es_range,
        mode="lines",
        name="y=x",
        line=dict(dash="dash", color=COLORS["neutral"]),
    ),
    row=2,
    col=2,
)

# 显示文字：Tail-GAN 的训练与评估
fig.update_layout(
    title="Tail-GAN Training and Evaluation",
    template="ml4t",
    height=600,
    showlegend=False,
)
fig.update_xaxes(title_text="Epoch", row=1, col=1)
fig.update_xaxes(title_text="Epoch", row=1, col=2)
# 显示文字：真实 VaR
fig.update_xaxes(title_text="Real VaR", row=2, col=1)
# 显示文字：真实 ES
fig.update_xaxes(title_text="Real ES", row=2, col=2)
# 显示文字：损失
fig.update_yaxes(title_text="Loss", row=1, col=1)
fig.update_yaxes(title_text="Loss", row=1, col=2)
# 显示文字：合成 VaR
fig.update_yaxes(title_text="Synthetic VaR", row=2, col=1)
# 显示文字：合成 ES
fig.update_yaxes(title_text="Synthetic ES", row=2, col=2)

# 显示文字：图中有四个面板。左上图中，判别器损失在最初一千轮训练中剧烈振荡，随后振幅减小，最终稳定在略低于零的位置。右上图中，生成器损失在训练初期陡升，随后趋于平稳，在余下的训练轮次中几乎保持不变。左下图和右下图分别比较各策略的 VaR 和 ES，横轴为真实值，纵轴为合成值，虚线为 45 度参考线。两幅图中的点都广泛散布在参考线两侧，没有沿线聚集，说明单个策略的合成值与真实值吻合得不够好，偏高和偏低的情况都有。
show_plotly_with_alt(
    fig,
    "Four panels. Top left, discriminator loss oscillates sharply for the first "
    "thousand epochs, then damps and settles slightly below zero. Top right, "
    "generator loss spikes early, then flattens and stays nearly constant for the "
    "remaining epochs. Bottom left and bottom right plot synthetic against real VaR "
    "and ES per strategy with a dashed 45-degree reference line; in both panels the "
    "points scatter widely on both sides of the line rather than clustering along "
    "it, so individual strategies are matched loosely in both directions.",
)

# %% [markdown]
# **解读**：两项损失都早在最后一轮训练之前就进入了平台期。在对抗博弈中，平台期并不意味着其中任何一个网络已停止变化。两个网络的评分取决于彼此，因此即使损失保持平稳，权重和生成数据的分布仍可能继续变化。要确认是否如此，需要比较不同阶段的参数或检查点输出，本笔记本没有进行这项比较。
#
# 损失平台期无法说明各策略的结果是否吻合，上面逐个策略计算的指标却能回答这个问题，应重点看这些数值。各策略相对误差的中位数是汇总误差的数倍，因此单个策略的吻合程度远低于汇总数字给人的印象。模型高估风险的策略占比接近一半，这就解释了两种结果为何可以同时出现：汇总误差较小，是因为高估和低估在取平均时相互抵消，并非各策略的估计值本身都接近真实值。
#
# 一同输出的相关系数都接近零。解读时要注意，皮尔逊相关系数衡量的是这个样本中的线性关联，因此数值接近零表示，在不同策略之间，合成尾部风险并不随真实尾部风险呈线性升降。这不能证明两者之间不存在任何形式的关系；要判断这一点，还需要秩相关或依赖性指标，而本笔记本没有计算这些指标。这些证据所支持的结论只涉及吻合程度，主要依据是误差的中位数。散点图也反映了这一点：各点散布在 45 度线两侧，没有沿线排列。
#
# 这是本笔记本中最具普遍性的启示，同样适用于 Tail-GAN 以外的模型。跨多个对象计算的汇总值准确，不能证明对任何单个对象的估计也准确。如果实际用途针对单个策略，例如确定一个交易组合的头寸规模，或对一个交易台进行压力测试，就不应因为汇总误差小而放心。

# %% [markdown]
# <a id="16-results-summary"></a>
#
# ## 16. 结果汇总

# %%
print("=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
print(f"Checkpoint: {CHECKPOINT_PATH}")
# 显示文字：训练轮数： `{len(history['d_loss'])}`
print(f"Training epochs: {len(history['d_loss'])}")
# 显示文字：判别器最终损失： `{history['d_loss'][-1]:.6f}`
print(f"Final D loss: {history['d_loss'][-1]:.6f}")
# 显示文字：生成器最终损失： `{history['g_loss'][-1]:.6f}`
print(f"Final G loss: {history['g_loss'][-1]:.6f}")
# 显示文字：VaR 相对误差： `{var_re:.1f}`%
print(f"VaR relative error: {var_re:.1f}%")
# 显示文字：ES 相对误差： `{es_re:.1f}`%
print(f"ES relative error: {es_re:.1f}%")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **可微排序**：神经排序使梯度能够在 VaR/ES 的计算过程中反向传播，
#    从而可以将尾部风险指标用作训练损失的一部分
# 2. **约束投影**：将输出硬投影到 $W \cdot v \leq e$ 上，确保判别器对 VaR 和 ES 的估计
#    始终符合两者在经济意义上应满足的关系
# 3. **尾部风险保留**：以尾部风险为目标进行训练，可以使*汇总* VaR 和 ES 接近真实水平。
#    Tail-GAN 直接优化这些指标。通用的分布匹配目标则只能在匹配联合分布时顺带匹配这些指标，
#    不会优先考虑其准确性。本笔记本没有训练采用这种通用目标的基准模型，
#    因此展示的是针对性目标取得的效果，并不能说明另一种方法无效
# 4. **汇总值可能掩盖求平均时抵消的偏差**：跨策略的 VaR 和 ES 均值与真实均值的吻合程度远高于任何单个策略，
#    因为生成器对一些策略风险的高估抵消了对另一些策略风险的低估。
#    在引用汇总数字之前，先看按策略计算的真实值与合成值之间的相关系数，以及各策略误差的中位数
# 5. **缩放很重要**：生成器的输出被限制在 [-1, 1]，因此需要仔细缩放输入，
#    才能在保留尾部结构的同时避免饱和
#
# **下一步**：参见 `03_sigcwgan_signatures`，了解一种基于路径签名、
# 完全无需对抗式判别器的方法。
#
# **书中对应内容**：第 5.5 节比较了 Tail-GAN 针对特定风险指标的方法与
# 通用的分布匹配方法。
