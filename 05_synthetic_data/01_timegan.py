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
# <a id="timegan-time-series-generative-adversarial-networks"></a>
#
# # TimeGAN：时间序列生成对抗网络
#
# **Docker 镜像**：`ml4t-gpu`
#
# **书中对应章节**：第 5 章第 5.5 节（用于金融时间序列的 GAN）
#
# > **推荐使用 GPU**：本笔记本使用 PyTorch/CUDA 训练模型。也可以在 CPU 上运行，
# > 但训练可能非常慢。要使用 GPU 加速，请运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/01_timegan.py
# > ```
#
#
# 本笔记本实现了 **TimeGAN**（Yoon, Jarrett & van der Schaar, NeurIPS 2019），
# 这是一种用于生成合成金融时间序列的基础架构。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 理解 TimeGAN 的五模块架构，以及在潜在空间中训练为何重要
# - 实现三阶段训练方法（嵌入 → 监督器 → GAN 联合训练）
# - 使用保真度、效用与隐私框架评估合成数据
# - 按时间恰当划分数据，开展合成数据训练、真实数据测试（TSTR）验证
#
# <a id="why-timegan-matters"></a>
#
# ## TimeGAN 为何重要
#
# 针对标准 GAN 的局限，TimeGAN 引入了两项关键创新：
#
# 1. **逐时间步监督损失**：标准 GAN 只学习总体分布。
#    TimeGAN 对相邻时间步之间的状态转移（t → t+1）施加显式监督。
#
# 2. **通过学习得到的嵌入空间**：TimeGAN 不直接在原始数据上进行对抗训练，
#    而是学习一种潜在表示，使对抗训练在该空间中更加稳定。
#
# TimeGAN 至今仍是评估新方法时常用的比较基准。
#
# <a id="data-format"></a>
#
# ## 数据格式
#
# 我们使用六只股票（BA、CAT、DIS、GE、IBM、KO），对其**日对数收益率**建模。与单只股票的 OHLCV 数据相比，多股票面板让模型接触到更多样的波动率和趋势状态。
#
# 选择收益率而非价格水平，是评估方法的要求，并非风格偏好。这里的每个模块都以 sigmoid 函数作为输出，因此生成器只能输出 $[0, 1]$ 内的值。输入数据也使用训练期估计的最小值和最大值缩放到该区间。价格水平具有趋势，因此后续留出期的价格会超出缩放器的拟合范围。此时，在这样的留出集上计算 TSTR 得分，衡量的是取值范围发生大幅偏移后的预测效用：合成训练数据不可能大于一，而留出集的大多数目标值都大于一。因此，若用这个得分判断时序保真度，就会受到取值范围偏移的干扰。对数收益率足够平稳，留出集仍处于拟合范围内，从而消除了这一混杂因素。下面将分别用数据检验价格水平和对数收益率的这两种情况。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - **论文**：Yoon, J., Jarrett, D., & van der Schaar, M. (2019).
#   《时间序列生成对抗网络》（Time-series Generative Adversarial Networks）。NeurIPS 2019.
# - **官方代码**：https://github.com/jsyoon0823/TimeGAN

# %%
# 中文说明
# TimeGAN — 时间序列生成对抗网络。
"""TimeGAN — Time-series Generative Adversarial Networks."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from IPython.display import Image, display
from sklearn.preprocessing import MinMaxScaler
from timegan_metrics import run_timegan_evaluation
from torch.utils.data import DataLoader, TensorDataset

from data import load_us_equities
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_with_alt

# %% tags=["parameters"]
TRAIN_STEPS = 10000  # 每个训练阶段的步数（与官方代码仓库一致）
RETRAIN = False  # 设为 True 时，即使已有检查点也会重新训练
SEED = 42

# %%
set_global_seeds(SEED)

# 路径
ASSETS_DIR = get_chapter_dir(5) / "assets"
OUTPUT_DIR = get_output_dir(5, "timegan")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints" / "timegan" / "multi_stock"

# %%
# 配置（与第 2 版的基准设置一致）
#
# 数据选择依据：六只股票的面板涵盖不同的波动率和趋势状态，
# 使嵌入器接触到的特征分布比单只股票的四列 OHLCV 数据
# 更广。
TICKERS = ["BA", "CAT", "DIS", "GE", "IBM", "KO"]
SEQ_LEN = 24
HIDDEN_DIM = 24
NUM_LAYERS = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
D_GATING_THRESHOLD = 0.15  # 判别器损失低于此阈值时，跳过本次判别器更新

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用的设备：`{device}`
print(f"Using device: {device}")

# %% [markdown]
# <a id="timegan-architecture"></a>
#
# ## TimeGAN 架构
#
# TimeGAN 由五个相互连接的模块组成，它们在同一潜在空间中工作：
#
# | 模块 | 用途 | 训练阶段 |
# |--------|---------|----------------|
# | **嵌入器** | 映射：原始数据 → 潜在空间 | 阶段 1（自编码器） |
# | **恢复器** | 重构：潜在表示 → 原始数据 | 阶段 1（自编码器） |
# | **监督器** | 预测下一时间步的潜在状态 | 阶段 2（时序训练） |
# | **生成器** | 从噪声生成潜在序列 | 阶段 3（GAN 联合训练） |
# | **判别器** | 判别潜在序列的真伪 | 阶段 3（GAN 联合训练） |

# %%
if (ASSETS_DIR / "timegan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "timegan_architecture.jpeg", width=700))

# %% [markdown]
# <a id="1-load-data"></a>
#
# ## 1. 加载数据
#
# 将六只波动率和趋势状态各异的股票的价格转换为日对数收益率。返回的数组比价格面板少一行，每个收益率的时间戳取计算该收益率所用的两个日期中*较晚*的那个。


# %%
def load_price_panel(tickers: list[str], start_year: str = "2000"):
    # 中文说明
    # 以无缺失值的宽表形式返回 *tickers* 中各股票的复权收盘价。
    """Adjusted close for *tickers* as a wide, gap-free panel."""
    df_pl = load_us_equities()
    df_pl = df_pl.filter(pl.col("symbol").is_in(tickers))

    # 更新 tickers，仅保留数据中实际存在的股票代码
    available = df_pl["symbol"].unique().to_list()
    tickers = [t for t in tickers if t in available]
    if not tickers:
        raise ValueError(
            f"None of the requested tickers found in data. Available: {available[:10]}"
        )

    # 透视转换为宽表
    df = (
        df_pl.select(["timestamp", "symbol", "adj_close"])
        .pivot(on="symbol", index="timestamp", values="adj_close")
        .sort("timestamp")
        .to_pandas()
        .set_index("timestamp")
        .loc[start_year:, tickers]  # 确保列顺序与 tickers 一致
        .dropna()
    )

    return df


def load_multi_stock_data(
    tickers: list[str], start_year: str = "2000"
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 加载多只股票按复权收盘价计算的日对数收益率。
    """Load daily log returns of adjusted close for multiple stocks."""
    df = load_price_panel(tickers, start_year)
    prices = df.values.astype(np.float32)
    assert (prices > 0).all(), "adjusted close must be positive to take logs"

    # 每个收益率的日期取其所跨两天中较晚的一天，因此首个价格日期没有对应的收益率，
    # 两个数组都要去掉这一天。
    data = np.diff(np.log(prices), axis=0).astype(np.float32)
    timestamps = df.index.to_numpy()[1:]

    # 显示文字：已加载 `{len(df)}` 行价格 -> `{len(data)}` 行收益率，共 `{len(tickers)}` 只股票
    print(f"Loaded {len(df)} price rows -> {len(data)} return rows, {len(tickers)} stocks")
    # 显示文字：收益率日期范围：`{timestamps[0]}` 至 `{timestamps[-1]}`
    print(f"Return date range: {timestamps[0]} to {timestamps[-1]}")
    print(f"Stocks: {', '.join(tickers)}")

    return data, timestamps


# %% [markdown]
# <a id="why-not-price-levels"></a>
#
# ### 为什么不使用价格水平
#
# 在加载收益率之前，先量化使用价格水平会带来的问题。按相同的训练集比例划分价格面板，在训练部分拟合同样的最小-最大缩放器，用它变换留出集，再统计生成器不可能输出其取值的数据项。

# %%
_levels = load_price_panel(TICKERS).values.astype(np.float32)
_split = int(len(_levels) * 0.8)
_level_holdout = MinMaxScaler().fit(_levels[:_split]).transform(_levels[_split:])
_level_seqs = np.array(
    [_level_holdout[i : i + SEQ_LEN] for i in range(len(_level_holdout) - SEQ_LEN)]
)
_usable = ((_level_seqs >= 0) & (_level_seqs <= 1)).all(axis=(1, 2))

# 显示文字：如果用价格水平训练模型：
print("If the model were trained on price levels:")
# 显示文字：留出集缩放后的范围：[`{_level_holdout.min():.2f}`, `{_level_holdout.max():.2f}`]
print(f"  holdout scaled range: [{_level_holdout.min():.2f}, {_level_holdout.max():.2f}]")
# 显示文字：留出集中超出 [0, 1] 的数据项占比：`{((_level_holdout < 0) | (_level_holdout > 1)).mean():.1%}`
print(f"  holdout cells outside [0, 1]: {((_level_holdout < 0) | (_level_holdout > 1)).mean():.1%}")
# 显示文字：完全落在 [0, 1] 内的留出集序列数：`{_usable.sum()}`，共 `{len(_level_seqs)}` 个
print(f"  holdout sequences fully inside [0, 1]: {_usable.sum()} of {len(_level_seqs)}")

# %%
all_data, all_timestamps = load_multi_stock_data(TICKERS)
n_features = all_data.shape[1]  # 实际找到的股票数量（可能与 TICKERS 中的数量不同）
# 显示文字：形状：`{all_data.shape}`（天数 × 股票数）
print(f"Shape: {all_data.shape} (days × stocks)")

# %% [markdown]
# <a id="temporal-trainholdout-split"></a>
#
# ### 按时间划分训练集和留出集
#
# 我们按时间划分数据，以便进行无偏的 TSTR 评估。
# 生成器在训练过程中不会接触留出集数据。

# %%
# 将最后 20% 的数据用作留出集
n_train = int(len(all_data) * 0.8)
train_data = all_data[:n_train]
holdout_data = all_data[n_train:]
train_timestamps = all_timestamps[:n_train]
holdout_timestamps = all_timestamps[n_train:]

# 显示文字：训练集：  `{len(train_data):,}` 天（`{train_timestamps[0]}` 至 `{train_timestamps[-1]}`）
print(f"Training:  {len(train_data):,} days ({train_timestamps[0]} to {train_timestamps[-1]})")
# 显示文字：留出集：   `{len(holdout_data):,}` 天（`{holdout_timestamps[0]}` 至 `{holdout_timestamps[-1]}`）
print(
    f"Holdout:   {len(holdout_data):,} days ({holdout_timestamps[0]} to {holdout_timestamps[-1]})"
)

# %% [markdown]
# <a id="2-normalize-and-create-sequences"></a>
#
# ## 2. 归一化并创建序列

# %% [markdown]
# 缩放器仅在训练期数据上拟合，因此模型不会获得留出集的任何信息。这样，留出集缩放后的范围由数据本身决定，不能通过代码预设。选择收益率而非价格水平，依据的正是这个范围：每个模块都以 sigmoid 函数作为输出，因此，如果留出集中的某个值超出 $[0, 1]$，生成器就无法输出该值，在 TSTR 比较中要求它做到这一点也就不公平。

# %%
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data).astype(np.float32)
holdout_scaled = scaler.transform(holdout_data).astype(np.float32)

out_of_range = float(((holdout_scaled < 0) | (holdout_scaled > 1)).mean())
# 显示文字：训练集缩放后的范围：   [`{train_scaled.min():.4f}`, `{train_scaled.max():.4f}`]
print(f"Train scaled range:   [{train_scaled.min():.4f}, {train_scaled.max():.4f}]")
# 显示文字：留出集缩放后的范围： [`{holdout_scaled.min():.4f}`, `{holdout_scaled.max():.4f}`]
print(f"Holdout scaled range: [{holdout_scaled.min():.4f}, {holdout_scaled.max():.4f}]")
# 显示文字：留出集中超出生成器取值范围 [0, 1] 的数据项占比：`{out_of_range:.2%}`
print(f"Holdout cells outside the generator's [0, 1] range: {out_of_range:.2%}")

# 采用这种数据表示正是为了避免留出集超出范围，因此，一旦越界比例未通过检查，
# 笔记本就会停止运行，以免继续计算 TSTR 得分，
# 让人误以为该得分反映的是生成器的表现。
assert out_of_range < 0.01, (
    f"{out_of_range:.1%} of holdout cells fall outside [0, 1]; a sigmoid-bounded "
    "generator cannot reach them and the TSTR comparison would measure the scaling"
)


# %%
def create_sequences(data: np.ndarray, seq_length: int) -> np.ndarray:
    # 中文说明
    # 从时间序列数据创建相互重叠的序列。
    """Create overlapping sequences from time series data."""
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i : i + seq_length])
    return np.array(sequences, dtype=np.float32)


# %%
sequences = create_sequences(train_scaled, SEQ_LEN)
holdout_sequences = create_sequences(holdout_scaled, SEQ_LEN)

# 显示文字：已创建 `{len(sequences)}` 个训练序列，每个长度为 `{SEQ_LEN}`
print(f"Created {len(sequences)} training sequences of length {SEQ_LEN}")
# 显示文字：已创建 `{len(holdout_sequences)}` 个用于 TSTR 的留出集序列
print(f"Created {len(holdout_sequences)} holdout sequences for TSTR")

# DataLoader
dataset = TensorDataset(torch.from_numpy(sequences))
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# %% [markdown]
# <a id="3-model-components"></a>
#
# ## 3. 模型组件
#
# 我们使用 ModuleList 组织独立的 GRU 层，完全复现 TensorFlow 逐层构建模型的方式。这样可确保模型行为与官方实现一致。


# %%
class Embedder(nn.Module):
    # 中文说明
    # 将原始序列映射到潜在空间。堆叠的 GRU 层后接使用 sigmoid 激活函数的全连接层。
    """Maps raw sequences to latent space. Stacked GRU layers + Dense with sigmoid."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        # 手动堆叠 GRU 层，使其行为与 TF 完全一致
        self.gru_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.gru_layers.append(nn.GRU(in_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for gru in self.gru_layers:
            h, _ = gru(h)
        return torch.sigmoid(self.fc(h))


# %%
class Recovery(nn.Module):
    # 中文说明
    # 从潜在空间重构序列。
    """Reconstructs sequences from latent space."""

    def __init__(self, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        self.gru_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gru_layers.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h
        for gru in self.gru_layers:
            x, _ = gru(x)
        return torch.sigmoid(self.fc(x))


# %%
class Supervisor(nn.Module):
    # 中文说明
    # 预测下一时间步的潜在状态。使用 num_layers-1 层。
    """Predicts next latent step. Uses num_layers-1 layers."""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        supervisor_layers = max(1, num_layers - 1)
        self.gru_layers = nn.ModuleList()
        for _ in range(supervisor_layers):
            self.gru_layers.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = h
        for gru in self.gru_layers:
            s, _ = gru(s)
        return torch.sigmoid(self.fc(s))


# %%
class Generator(nn.Module):
    # 中文说明
    # 从噪声生成潜在序列。
    """Generates latent sequences from noise."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.gru_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.gru_layers.append(nn.GRU(in_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        e = z
        for gru in self.gru_layers:
            e, _ = gru(e)
        return torch.sigmoid(self.fc(e))


# %%
class Discriminator(nn.Module):
    # 中文说明
    # 判别潜在序列的真伪。
    """Classifies real vs fake latent sequences."""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.gru_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gru_layers.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = h
        for gru in self.gru_layers:
            y, _ = gru(y)
        return torch.sigmoid(self.fc(y))


# %% [markdown]
# <a id="4-initialize-models"></a>
#
# ## 4. 初始化模型

# %%
embedder = Embedder(n_features, HIDDEN_DIM, NUM_LAYERS).to(device)
recovery = Recovery(HIDDEN_DIM, n_features, NUM_LAYERS).to(device)
supervisor = Supervisor(HIDDEN_DIM, NUM_LAYERS).to(device)
generator = Generator(n_features, HIDDEN_DIM, NUM_LAYERS).to(device)
discriminator = Discriminator(HIDDEN_DIM, NUM_LAYERS).to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 显示文字：模型参数量：
print("Model Parameters:")
print(f"  Embedder:      {count_params(embedder):,}")
print(f"  Recovery:      {count_params(recovery):,}")
print(f"  Supervisor:    {count_params(supervisor):,}")
print(f"  Generator:     {count_params(generator):,}")
print(f"  Discriminator: {count_params(discriminator):,}")
total_params = sum(
    count_params(m) for m in [embedder, recovery, supervisor, generator, discriminator]
)
# 显示文字：总计：         `{total_params:,}`
print(f"  Total:         {total_params:,}")

# %% [markdown]
# <a id="reusing-a-checkpoint"></a>
#
# ### 复用检查点
#
# 只有训练数据和训练条件相同，加载检查点才能替代从头训练。仅凭权重无法判断模型是用什么数据拟合的，因此程序会逐项比较随权重保存的配置。如有不匹配，就重新训练，不加载检查点。若省略这项检查，基于收益率的笔记本就可能在没有任何提示的情况下加载用价格水平训练的检查点，下面的每个数值便都会反映另一个拟合目标下的模型表现。
#
# 比较必须涵盖所有会影响权重的设置，不能只核对描述数据的字段。即使输入相同，改变随机种子、批大小、学习率或判别器的门控阈值也会得到不同的模型，因此这四项也都要比较。在开始记录这些字段之前保存的检查点缺少这些值，程序会将其视为不匹配并重新训练，这样处理较为稳妥。
#
# `TICKERS` 只给出列名，不能说明列中有哪些数据，而股票数据是在本笔记本之外更新的。数据更新会改变训练行，进而改变在这些行上拟合的缩放器。这样一来，程序就会用一种归一化方式处理的数据来评估在另一种归一化方式下拟合的权重，还会用新缩放器覆盖 `scaler.pkl`。核对训练行的哈希摘要可以避免这个问题。

# %%
CHECKPOINT_PATH = CHECKPOINT_DIR / "checkpoint.pt"
SKIP_TRAINING = False

RUN_CONFIG = {
    "tickers": TICKERS,
    "representation": "log_returns",
    "train_data_digest": hashlib.sha256(np.ascontiguousarray(train_data)).hexdigest()[:16],
    "seq_len": SEQ_LEN,
    "hidden_dim": HIDDEN_DIM,
    "num_layers": NUM_LAYERS,
    "train_steps": TRAIN_STEPS,
    # 这些设置都会改变权重，因此，任何一项取值不同，检查点中的模型就不适用于本次运行。
    # SEED 是可通过 papermill 设置的参数。如果这里不记录它，
    # 换用第二个种子时就会加载第一个种子对应的权重。
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "d_gating_threshold": D_GATING_THRESHOLD,
}

if CHECKPOINT_PATH.exists() and not RETRAIN:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", {})
    mismatched = {
        key: (saved_config.get(key), value)
        for key, value in RUN_CONFIG.items()
        if saved_config.get(key) != value
    }
    if "history" not in checkpoint:
        # 显示文字：`{CHECKPOINT_PATH}` 处的检查点早于损失历史记录功能，正在重新训练，以便在训练部分绘制曲线。
        print(
            f"Checkpoint at {CHECKPOINT_PATH} predates loss-history saving; retraining so "
            "the training section has its figure."
        )
    elif mismatched:
        # 显示文字：`{CHECKPOINT_PATH}` 处的检查点与本次运行不匹配，正在重新训练。
        print(f"Checkpoint at {CHECKPOINT_PATH} does not match this run; retraining.")
        for key, (was, now) in mismatched.items():
            # 显示文字：`{key}`：检查点中的值为 `{was!r}`，本次运行需要 `{now!r}`
            print(f"  {key}: checkpoint has {was!r}, this run needs {now!r}")
    else:
        # 显示文字：正在从 `{CHECKPOINT_PATH}` 加载检查点
        print(f"Loading checkpoint from {CHECKPOINT_PATH}")
        embedder.load_state_dict(checkpoint["embedder"])
        recovery.load_state_dict(checkpoint["recovery"])
        supervisor.load_state_dict(checkpoint["supervisor"])
        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        history = checkpoint["history"]
        embedding_losses = history["embedding"]
        supervisor_losses = history["supervisor"]
        g_losses = history["generator"]
        d_losses = history["discriminator"]
        # 显示文字：已加载检查点，跳过训练
        print("Checkpoint loaded - skipping training")
        SKIP_TRAINING = True

# %% [markdown]
# <a id="three-phase-training"></a>
#
# ## 三阶段训练
#
# TimeGAN 依次执行三个训练阶段，每个阶段按训练步数迭代
# （与官方实现一致）：
#
# 1. **嵌入阶段**：将嵌入器和恢复器组成自编码器进行训练
# 2. **监督器阶段**：训练监督器预测下一时间步的潜在状态
# 3. **联合阶段**：对生成器和判别器进行对抗训练

# %%
if (ASSETS_DIR / "timegan_training.jpeg").exists():
    display(Image(ASSETS_DIR / "timegan_training.jpeg", width=800))

# %% [markdown]
# <a id="5-phase-1-embedding-training"></a>
#
# ## 5. 阶段 1：嵌入训练
#
# 将嵌入器和恢复器组成自编码器进行训练，损失函数为 $10 \cdot \sqrt{\text{MSE}}$

# %%
if not SKIP_TRAINING:
    print("\n" + "=" * 60)
    # 显示文字：阶段 1：自编码器训练
    print("PHASE 1: Autoencoder Training")
    print("=" * 60)

    opt_autoencoder = optim.Adam(
        list(embedder.parameters()) + list(recovery.parameters()),
        lr=LEARNING_RATE,
    )
    mse_loss = nn.MSELoss()

    # 用于按步数训练的无限迭代器
    def infinite_dataloader():
        while True:
            yield from dataloader

    data_iter = infinite_dataloader()
    embedding_losses = []

    for step in range(TRAIN_STEPS):
        (batch,) = next(data_iter)
        batch = batch.to(device)

        h = embedder(batch)
        x_tilde = recovery(h)

        # 损失：10 * sqrt(MSE)，与第 2 版完全一致
        embedding_loss = mse_loss(x_tilde, batch)
        e_loss = 10.0 * torch.sqrt(embedding_loss)

        opt_autoencoder.zero_grad()
        e_loss.backward()
        opt_autoencoder.step()

        if step % 1000 == 0:
            embedding_losses.append(torch.sqrt(embedding_loss).item())
            # 显示文字：第 `{step}` 步：损失 = `{embedding_losses[-1]:.6f}`
            print(f"  Step {step}: loss = {embedding_losses[-1]:.6f}", flush=True)

    # 显示文字：阶段 1 完成。最终损失：`{embedding_losses[-1]:.6f}`
    print(f"Phase 1 complete. Final loss: {embedding_losses[-1]:.6f}")

# %% [markdown]
# <a id="6-phase-2-supervisor-training"></a>
#
# ## 6. 阶段 2：监督器训练
#
# 训练监督器预测下一时间步的潜在状态，损失函数为 $\mathcal{L}_S = ||h_{t+1} - \hat{s}_t||_2$

# %%
if not SKIP_TRAINING:
    print("\n" + "=" * 60)
    # 显示文字：阶段 2：监督器训练
    print("PHASE 2: Supervisor Training")
    print("=" * 60)

    opt_supervisor = optim.Adam(supervisor.parameters(), lr=LEARNING_RATE)
    supervisor_losses = []

    for step in range(TRAIN_STEPS):
        (batch,) = next(data_iter)
        batch = batch.to(device)

        with torch.no_grad():
            h = embedder(batch)

        h_hat = supervisor(h)
        g_loss_s = mse_loss(h[:, 1:, :], h_hat[:, :-1, :])

        opt_supervisor.zero_grad()
        g_loss_s.backward()
        opt_supervisor.step()

        if step % 1000 == 0:
            supervisor_losses.append(g_loss_s.item())
            # 显示文字：第 `{step}` 步：损失 = `{g_loss_s.item():.6f}`
            print(f"  Step {step}: loss = {g_loss_s.item():.6f}", flush=True)

    # 显示文字：阶段 2 完成。最终损失：`{supervisor_losses[-1]:.6f}`
    print(f"Phase 2 complete. Final loss: {supervisor_losses[-1]:.6f}")

# %% [markdown]
# <a id="7-phase-3-joint-adversarial-training"></a>
#
# ## 7. 阶段 3：联合对抗训练
#
# 对生成器和判别器进行对抗训练，同时保留重构损失和监督损失。训练细节如下：
# - 判别器每更新一次，生成器和嵌入器各更新 2 次
# - 判别器门控：只有当判别器损失超过 `D_GATING_THRESHOLD` 时才执行更新，
#   以免已经占优的判别器压制生成器


# %%
def get_moment_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # 使真实数据与合成数据的前两阶矩相匹配。
    """Match first two moments between real and synthetic."""
    y_true_mean = y_true.mean(dim=0)
    y_pred_mean = y_pred.mean(dim=0)
    y_true_var = y_true.var(dim=0)
    y_pred_var = y_pred.var(dim=0)

    loss_mean = torch.abs(y_true_mean - y_pred_mean).mean()
    loss_var = torch.abs(torch.sqrt(y_true_var + 1e-6) - torch.sqrt(y_pred_var + 1e-6)).mean()

    return loss_mean + loss_var


# %%
if not SKIP_TRAINING:
    print("\n" + "=" * 60)
    # 显示文字：阶段 3：联合对抗训练
    print("PHASE 3: Joint Adversarial Training")
    print("=" * 60)

    opt_generator = optim.Adam(
        list(generator.parameters()) + list(supervisor.parameters()),
        lr=LEARNING_RATE,
    )
    opt_discriminator = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE)
    opt_embedder = optim.Adam(
        list(embedder.parameters()) + list(recovery.parameters()),
        lr=LEARNING_RATE,
    )

    bce_loss = nn.BCELoss()
    gamma = 1.0
    g_losses, d_losses = [], []

# %%
if not SKIP_TRAINING:
    for step in range(TRAIN_STEPS):
        # 判别器每更新一次，生成器和嵌入器各更新 2 次
        for _ in range(2):
            (batch,) = next(data_iter)
            batch = batch.to(device)
            batch_size_actual = batch.shape[0]

            z = torch.rand(batch_size_actual, SEQ_LEN, n_features, device=device)

            # 生成器更新步骤
            opt_generator.zero_grad()

            # 生成合成潜在序列
            e_hat = generator(z)
            h_hat = supervisor(e_hat)

            # 在合成数据上计算监督损失，让生成器学习时序连贯性
            # 预测目标是 e_hat[t+1]，输入是 e_hat[t]，因此将 e_hat[1:] 与 h_hat[:-1] 对齐
            g_loss_s = mse_loss(e_hat[:, 1:, :], h_hat[:, :-1, :])

            y_fake = discriminator(h_hat)
            y_fake_e = discriminator(e_hat)

            g_loss_u = bce_loss(y_fake, torch.ones_like(y_fake))
            g_loss_u_e = bce_loss(y_fake_e, torch.ones_like(y_fake_e))

            x_hat = recovery(h_hat)
            g_loss_v = get_moment_loss(batch, x_hat)

            g_loss = g_loss_u + g_loss_u_e + 100.0 * torch.sqrt(g_loss_s) + 100.0 * g_loss_v
            g_loss.backward()
            opt_generator.step()

            # 嵌入器更新步骤
            opt_embedder.zero_grad()

            h = embedder(batch)
            h_hat_sup = supervisor(h)
            # 监督损失：用 h[t] 预测 h[t+1]，因此将 h[1:] 与 h_hat_sup[:-1] 对齐
            g_loss_s = mse_loss(h[:, 1:, :], h_hat_sup[:, :-1, :])

            x_tilde = recovery(h)
            e_loss_t0 = mse_loss(x_tilde, batch)

            e_loss = 10.0 * torch.sqrt(e_loss_t0) + 0.1 * g_loss_s
            e_loss.backward()
            opt_embedder.step()

        # 判别器更新步骤（带门控）
        (batch,) = next(data_iter)
        batch = batch.to(device)
        batch_size_actual = batch.shape[0]
        z = torch.rand(batch_size_actual, SEQ_LEN, n_features, device=device)

        with torch.no_grad():
            h = embedder(batch)
            e_hat = generator(z)
            h_hat = supervisor(e_hat)

        y_real = discriminator(h)
        y_fake = discriminator(h_hat)
        y_fake_e = discriminator(e_hat)

        d_loss_real = bce_loss(y_real, torch.ones_like(y_real))
        d_loss_fake = bce_loss(y_fake, torch.zeros_like(y_fake))
        d_loss_fake_e = bce_loss(y_fake_e, torch.zeros_like(y_fake_e))

        d_loss = d_loss_real + d_loss_fake + gamma * d_loss_fake_e

        if d_loss.item() > D_GATING_THRESHOLD:
            opt_discriminator.zero_grad()
            d_loss.backward()
            opt_discriminator.step()

        if step % 1000 == 0:
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            # 显示文字：第 `{step:6,}` 步：D=`{d_loss.item():.4f}`，G=`{g_loss.item():.4f}`，g_s=`{g_loss_s.item():.4f}`，g_v=`{g_loss_v.item():.4f}`
            print(
                f"  Step {step:6,}: D={d_loss.item():.4f}, G={g_loss.item():.4f}, "
                f"g_s={g_loss_s.item():.4f}, g_v={g_loss_v.item():.4f}",
                flush=True,
            )

    # 显示文字：阶段 3 完成。最终 D=`{d_losses[-1]:.4f}`，G=`{g_losses[-1]:.4f}`
    print(f"Phase 3 complete. Final D={d_losses[-1]:.4f}, G={g_losses[-1]:.4f}")

# %% [markdown]
# <a id="8-generate-synthetic-data"></a>
#
# ## 8. 生成合成数据
#
# 训练会抽取数百万个随机数，加载检查点则不会抽取随机数，因此执行到这里时，两条路径的随机数生成器状态不同。这样一来，即使用的是同一组权重，现场训练与从检查点加载这两种运行方式在后续也会有差异，包括馈入生成器的噪声和评估套件内部的初始化。在这里重新设置随机种子，可以让两条路径生成相同的合成序列。

# %%
set_global_seeds(SEED)

# 显示文字：=== 正在生成合成数据 ===
print("\n=== Generating Synthetic Data ===")

generator.eval()
supervisor.eval()
recovery.eval()

n_synthetic = len(sequences)
generated_batches = []

with torch.no_grad():
    for i in range(0, n_synthetic, BATCH_SIZE):
        batch_size = min(BATCH_SIZE, n_synthetic - i)
        z = torch.rand(batch_size, SEQ_LEN, n_features, device=device)
        e_hat = generator(z)
        h_hat = supervisor(e_hat)
        x_hat = recovery(h_hat)
        generated_batches.append(x_hat.cpu().numpy())

synthetic = np.vstack(generated_batches)
# 显示文字：已生成 `{len(synthetic)}` 个合成序列
print(f"Generated {len(synthetic)} synthetic sequences")
# 显示文字：合成数据均值：`{synthetic.mean():.4f}`（真实数据：`{sequences.mean():.4f}`）
print(f"Synthetic mean: {synthetic.mean():.4f} (real: {sequences.mean():.4f})")
# 显示文字：合成数据标准差：  `{synthetic.std():.4f}`（真实数据：`{sequences.std():.4f}`）
print(f"Synthetic std:  {synthetic.std():.4f} (real: {sequences.std():.4f})")

# %% [markdown]
# <a id="9-evaluation"></a>
#
# ## 9. 评估
#
# 我们采用保真度、效用与隐私框架，并沿用原论文基于 LSTM 的评估方法。

# %% [markdown]
# <a id="diversity-pca-and-t-sne-projections"></a>
#
# ### 多样性：PCA 和 t-SNE 投影

# %%
fig = plot_fidelity_comparison(
    sequences, synthetic, title="Real and synthetic sequences in two projections", n_samples=1000
)
# 显示文字：两幅散点图展示同一批真实序列和合成序列。在 PCA 投影中，真实数据点在原点周围形成一大片点云，合成数据点则集中在点云中心一条短而窄的水平带内。在 t-SNE 投影中，两组点分处平面的不同区域，合成数据点在左，真实数据点在右，几乎没有交错。
show_with_alt(
    fig,
    "Two scatter panels of the same real and synthetic sequences. In the PCA "
    "projection the real points form a broad cloud around the origin while the "
    "synthetic points sit in a short horizontal sliver at its centre. In the t-SNE "
    "projection the two occupy separate regions of the plane, synthetic to the left "
    "and real to the right, with almost no interleaving.",
)

# %% [markdown]
# **读图。** 两幅图中，两组点都没有彼此重合。在 PCA 投影中，合成序列只占真实数据点云中心的一条窄带。这说明，沿着解释真实数据大部分方差的方向，合成序列的变化幅度远小于真实序列。在 t-SNE 投影中，两组点分布在不同区域。下方评估套件输出的判别准确率量化了图中呈现的差异。
#
# 将图与上方生成数据的代码单元输出的均值和标准差对照来看，合成数据的这两个统计量都接近真实数据。两种观察结果并不矛盾，笔记本末尾会说明原因：匹配汇总数据的矩只是一个较弱的要求，这两幅图展示了这一要求未能约束的差异。

# %% [markdown]
# <a id="paper-evaluation-suite-lstm-based"></a>
#
# ### 原论文的评估套件（基于 LSTM）
#
# 按照 Yoon 等人（2019）的方法运行完整评估，预测器和判别器均采用 LSTM，不使用树模型。

# %%
print("=" * 70)
print("TIMEGAN EVALUATION SUITE")
print("=" * 70)

# 按 EXPERIMENTS.md 进行评估设置：
# - hidden_dim=input_dim（使用小型分类器以避免过拟合）
# - epochs_disc=250（与基准设置一致）
eval_results = run_timegan_evaluation(
    synthetic=synthetic,
    real_train=sequences,
    real_holdout=holdout_sequences,
    hidden_dim=n_features,  # 必须与 input_dim 一致，以确保评估公平
    epochs_disc=250,  # 沿用基准实验的设置
    quick_test=(TRAIN_STEPS < 1000),
    verbose=True,
    include_yoon=True,
)

disc_accuracy = eval_results["discriminative"]["accuracy"]
tstr_ratio = eval_results["predictive"]["ratio"]

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
# 显示文字：判别准确率：`{disc_accuracy:.1%}`（目标：~50%）
print(f"Discriminative Accuracy: {disc_accuracy:.1%} (target: ~50%)")
# 显示文字：TSTR 比率：`{tstr_ratio:.3f}`（目标：~1.0）
print(f"TSTR Ratio: {tstr_ratio:.3f} (target: ~1.0)")

# %% [markdown]
# <a id="training-curves"></a>
#
# ### 训练曲线

# %%
if embedding_losses:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(embedding_losses, color=COLORS["blue"], linewidth=1.5)
    # 显示文字：阶段 1：嵌入训练
    axes[0].set_title("Phase 1: Embedding")
    axes[0].set_xlabel("Step (×1000)")
    # 显示文字：损失
    axes[0].set_ylabel("Loss")

    axes[1].plot(supervisor_losses, color=COLORS["blue"], linewidth=1.5)
    # 显示文字：阶段 2：监督器训练
    axes[1].set_title("Phase 2: Supervisor")
    axes[1].set_xlabel("Step (×1000)")

    axes[2].plot(g_losses, label="Generator", color=COLORS["blue"], linewidth=1.5)
    axes[2].plot(d_losses, label="Discriminator", color=COLORS["amber"], linewidth=1.5)
    # 显示文字：阶段 3：联合训练
    axes[2].set_title("Phase 3: Joint")
    axes[2].set_xlabel("Step (×1000)")
    axes[2].legend()

    # 显示文字：三个训练阶段的损失曲线
    fig.suptitle("Loss curves for the three training phases", fontsize=14, fontweight="semibold")
    # 显示文字：三幅图均以训练步数为横轴，单位为千步，纵轴各用各的刻度。嵌入阶段的自编码器损失在整个训练过程中下降，降速不均。监督器损失在最初一千步内迅速下降，此后趋于平稳。第三幅图同时绘出联合训练阶段的生成器和判别器损失。生成器损失在最初一千步内急剧下降，此后趋于平稳。判别器损失全程平稳，略低于生成器损失最终稳定的水平。
    show_with_alt(
        fig,
        "Three panels, each against training step in thousands and each on its own "
        "vertical scale. The embedding autoencoder loss declines unevenly across the "
        "whole run; the supervisor loss drops sharply inside the first thousand steps "
        "and is flat after that; the third panel plots the generator and discriminator "
        "losses of the joint phase together, the generator falling steeply inside the "
        "first thousand steps and then running flat, and the discriminator flat across "
        "the whole run at a level a little below where the generator settles.",
    )

# %% [markdown]
# <a id="10-save-outputs"></a>
#
# ## 10. 保存输出

# %%
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# 保存检查点
checkpoint = {
    "embedder": embedder.state_dict(),
    "recovery": recovery.state_dict(),
    "supervisor": supervisor.state_dict(),
    "generator": generator.state_dict(),
    "discriminator": discriminator.state_dict(),
    "config": RUN_CONFIG,
    # 训练部分使用这些损失记录绘图。缺少这些记录时，从检查点加载模型的运行将无法在该部分显示图形，
    # 因此应将记录与对应的权重一起保存。
    "history": {
        "embedding": embedding_losses,
        "supervisor": supervisor_losses,
        "generator": g_losses,
        "discriminator": d_losses,
    },
}
torch.save(checkpoint, CHECKPOINT_PATH)

# 保存缩放器，供反归一化时使用
joblib.dump(scaler, CHECKPOINT_DIR / "scaler.pkl")

# %%
# 保存元数据
metadata = {
    "generator": "timegan",
    "paper": "Yoon et al., NeurIPS 2019",
    "created_at": datetime.now(UTC).isoformat(),
    "data_format": "multi_stock_adj_close_log_returns",
    "tickers": TICKERS,
    "config": RUN_CONFIG,
    "evaluation": {
        "discriminative_accuracy": float(disc_accuracy),
        "tstr_ratio": float(tstr_ratio),
    },
}
with open(CHECKPOINT_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# 保存样本
np.save(CHECKPOINT_DIR / "synthetic.npy", synthetic)
np.save(CHECKPOINT_DIR / "real_train.npy", sequences)
np.save(CHECKPOINT_DIR / "real_holdout.npy", holdout_sequences)

# %% [markdown]
# <a id="persisting-the-projection-coordinates"></a>
#
# ### 保存投影坐标
#
# 本书代码仓库中用于落实第 15 条硬性规则的脚本
# `05_synthetic_data/figures/scripts/generate_figure_5_04_timegan_fidelity.py`
# 可以直接重绘出版用图，无需重新训练。脚本读取的是 `05_synthetic_data/figures/data/timegan_fidelity/` 下随仓库保存的副本，因此只有手动更新这些副本，图中才会反映这些数组的变化。
#
# 计算投影时使用的参数与 `plot_fidelity_comparison()` 内部使用的参数相同，因此笔记本中显示的图和保存的数组对应同一投影。这也包括沿用旧版全局随机数生成器的设种方式：先调用 `np.random.seed`，再调用 `np.random.choice`。这样，子样本索引遵循辅助函数使用的 MT19937 序列，而非 `np.random.default_rng` 生成的 PCG64 序列。

# %%
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

_n_viz = min(1000, len(sequences), len(synthetic))
np.random.seed(42)
_idx_real = np.random.choice(len(sequences), _n_viz, replace=False)
_idx_synth = np.random.choice(len(synthetic), _n_viz, replace=False)
_real_flat = sequences[_idx_real].mean(axis=1)
_synth_flat = synthetic[_idx_synth].mean(axis=1)

_pca = PCA(n_components=min(2, _real_flat.shape[1], _n_viz))
_pca.fit(_real_flat)
_real_pca = _pca.transform(_real_flat)
_synth_pca = _pca.transform(_synth_flat)

_combined = np.vstack([_real_flat, _synth_flat])
_tsne = TSNE(
    n_components=min(2, _real_flat.shape[1]),
    perplexity=min(40, max(2, _n_viz // 4)),
    max_iter=1000,
    random_state=42,
)
_combined_tsne = _tsne.fit_transform(_combined)
_real_tsne = _combined_tsne[:_n_viz]
_synth_tsne = _combined_tsne[_n_viz:]

np.save(CHECKPOINT_DIR / "fidelity_real_pca.npy", _real_pca)
np.save(CHECKPOINT_DIR / "fidelity_synth_pca.npy", _synth_pca)
np.save(CHECKPOINT_DIR / "fidelity_real_tsne.npy", _real_tsne)
np.save(CHECKPOINT_DIR / "fidelity_synth_tsne.npy", _synth_tsne)

# 显示文字：已保存至 `{CHECKPOINT_DIR}`/
print(f"\nSaved to {CHECKPOINT_DIR}/")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本笔记本实现了 **TimeGAN**（Yoon 等人，NeurIPS 2019）：
#
# 1. **数据**：6 只特征各异的股票（BA、CAT、DIS、GE、IBM、KO）的复权收盘价
# 2. **架构**：由五个模块组成，使用 ModuleList 组织 GRU 层（与 TF 一致）
# 3. **训练**：分三个阶段，按步数迭代（每个阶段 10,000 步）
# 4. **评估**：基于 LSTM 的判别得分和预测得分
#
# <a id="reading-the-two-scores"></a>
#
# ### 如何解读两个得分
#
# 上方代码直接输出了两项诊断指标，这里不再引用具体数值，因为两者都会随运行而变化，把数值写进正文就无法保证它与生成该值的代码保持同步。固定不变的是解读方法。
#
# 计算**判别准确率**时，先训练分类器以区分真实序列与合成序列，再报告它在留出集上的准确率。基准是随机猜测的准确率，即一半，并非零。接近一半表示分类器无法区分两类序列，更高则表示它能区分。随机猜测水平并非留出集准确率的下限，因此准确率也可能远低于一半。这不表示结果更好，而可能反映了抽样波动、分类器未能泛化，或两组数据之间出现了分布偏移。无论朝哪个方向大幅偏离基准，都应调查原因，不能只报告数值。
#
# **TSTR/TRTR 比率**的分子是用合成数据训练预测器得到的误差，分母是用真实数据训练同一预测器得到的误差，两者都在真实留出集上评估。目标值为一，意味着用合成数据代替真实数据训练不会损失预测性能。大于一则表示用合成数据训练的效果较差。
#
# 预测器的输出层是无界的线性层，因此预测值可以超出生成器的输出范围。即使留出集超出该范围，这一比率仍有意义，但其解读会受到混杂因素影响。正如加载数据前的代码单元所示，使用价格水平时，合成训练数据局限在 $[0, 1]$ 内，而留出集的大多数目标值都大于一。在这种取值范围不一致的情况下，仅凭测得的比率无法区分两个原因：究竟是生成器没有捕捉到时序结构，还是目标值已经超出合成数据覆盖的范围。使用收益率可以让留出集保持在拟合范围内，归一化部分的断言会检查这一条件。这样，该比率就只需回答一个问题。
#
# <a id="when-the-moments-agree-and-the-discriminator-does-not"></a>
#
# ### 当矩吻合时，为何判别器仍能分辨真伪
#
# 生成数据的代码单元输出了合成数据和真实数据各自的均值与标准差。在本次运行中，两组结果大致吻合到小数点后两位。然而，上方输出的判别准确率与随机猜测水平相距甚远。这两项观察并不冲突，本章评估一节的重点正是如何结合两者解读结果。
#
# 匹配汇总分布的前两阶矩只是一个较弱的要求。它无法说明序列中各个值的先后顺序、波动如何聚集，也无法说明六只股票在同一天的收益率之间有怎样的依赖关系。读取完整序列的分类器可以利用其中任何一种特征，较高的准确率表明它确实找到了可用于区分真伪的特征。单凭准确率无法判断生成器遗漏了哪些特征。准确率只是一个数值，要诊断原因，还需要结合本章与该得分一同介绍的典型事实检验和依赖关系检验。
#
# 这也是同时报告两项诊断指标的原因。比率接近一，表明在这一特定任务中，用合成数据训练的下游预测器可以迁移到真实数据上。这说明的是合成数据的效用，并不表示合成序列与真实序列无法区分。后者才是判别器检验的问题。
#
# <a id="limitations"></a>
#
# ### 局限性
#
# TimeGAN 侧重于匹配总体分布，并不专门针对尾部风险。其他方法可参见：
# - **尾部风险**：参见 [`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)
# - **路径签名**：参见 [`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)
# - **扩散模型**：参见 [`05_diffusion_ts`](05_diffusion_ts.ipynb)
