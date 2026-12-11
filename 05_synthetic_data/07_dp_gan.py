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
# <a id="chapter-5-differential-privacy-for-generative-models"></a>
#
# # 第 5 章：生成模型的差分隐私
#
# **第 5 章：合成数据生成**
# **对应小节**：第 5.8 节（应用保真度、效用与隐私框架）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本笔记本用 PyTorch/CUDA 训练模型。CPU 也可运行，但训练可能很慢。以下命令启用 GPU 加速：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/07_dp_gan.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本笔记本使用 PyTorch 官方差分隐私库 **Opacus**，演示如何在生成模型训练中应用**差分隐私（DP）**。通过训练具备形式化隐私保证的 GAN，限制有关单条记录的信息泄漏。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 理解差分隐私框架和隐私预算 ε。
# - 使用 Opacus 正确计算逐样本梯度，实现 DP-SGD 训练。
# - 观察 ε 改变时隐私与效用之间的取舍。
# - 评估隐私约束下的合成数据质量。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游数据**：ETF 股票池加载器（`data`）。
# - **书中内容**：第 5.8 节在保真度、效用与隐私（FUP）框架中讨论差分隐私。
#
# ---
#
# <a id="key-concepts"></a>
#
# ## 关键概念
#
# 1. **差分隐私**：用数学形式给出隐私保证的框架。
# 2. **DP-SGD**：逐样本裁剪梯度并加噪声，裁剪要在按批汇总之前完成。
# 3. **隐私预算（ε）**：体现隐私与效用之间的取舍。
# 4. **隐私会计器**：跟踪训练过程中累积的隐私成本。
#
# <a id="why-opacus"></a>
#
# ## 为什么使用 Opacus？
#
# 正确实现 DP-SGD 需要：
# - **逐样本梯度**：常规 PyTorch 训练流程不直接提供。
# - **正确裁剪**：先逐样本裁剪，再汇总。
# - **隐私核算**：通过矩会计等方法准确计算 ε。
#
# Opacus 负责处理上述步骤。自行实现容易出错。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Abadi 等（2016），“Deep Learning with Differential Privacy”（《具有差分隐私保证的深度学习》）。
# - [Opacus 文档](https://opacus.ai/)
# - Yousefpour 等（2021），“Opacus: User-Friendly Differential Privacy Library in PyTorch”（《Opacus：易于使用的 PyTorch 差分隐私库》）。

# %%
# 中文说明
# 生成模型的差分隐私：使用 Opacus 训练有隐私保证的 DP-GAN。
"""Differential Privacy for Generative Models — DP-GAN with Opacus privacy guarantees."""

import logging
import warnings
from datetime import date

# 按警告类别及模块限制过滤范围，使本笔记本自身代码产生的警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="opacus")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
# 钩子警告由 C 层发出，因此被归入 `sys` 而非 torch，上方的模块筛选无法匹配。产生警告的原因是 opacus 在判别器的第一层注册了反向传播钩子，而该层输入是无需梯度的数据。
warnings.filterwarnings("ignore", message="Full backward hook is firing")
# Opacus 通过自身的日志器报告它忽略的 drop_last。DPDataLoader 使用泊松采样，批量大小会变化，因而 drop_last 没有意义。
logging.getLogger("opacus").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from plotly.subplots import make_subplots
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
# DP-GAN 参数（Abadi 等，2016）。
HIDDEN_DIM = 128  # 生成器和判别器的隐藏层维数。
LATENT_DIM = 32  # 噪声向量维数。
EPOCHS = 20  # 训练轮数。
# 0 = use default list; >0 limits symbol count
MAX_SYMBOLS = 0
SEED = 42

# 进度条写入 stderr，papermill 会记录每一次重绘。训练循环每隔几轮就打印损失和已用预算，所以关闭进度条不会损失这些信息。
PROGRESS_BARS = False

# %%
set_global_seeds(SEED)

# %%
# 配置。
CONFIG = {
    # 数据。
    "start_date": "2020-01-01",
    "n_features": 6,  # 使用的特征数。
    # 模型。
    "hidden_dim": HIDDEN_DIM,
    "latent_dim": LATENT_DIM,
    # 训练。
    "epochs": EPOCHS,
    "batch_size": 64,
    "learning_rate": 1e-3,
    # 隐私参数。
    "epsilon": 10.0,  # 目标隐私预算。
    "delta": 1e-5,  # 隐私保证中的失败概率参数。
    "max_grad_norm": 1.0,  # 逐样本梯度裁剪阈值。
}

# 检查点配置。
RETRAIN = False  # 设为 True 时，即使已有检查点也会重新训练。
CHECKPOINT_PATH = get_output_dir(5, "dp_gan") / "checkpoints" / "dp_gan_model.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用设备：`{device}`
print(f"Using device: {device}")
# 显示文字：目标隐私参数：（ε=`{CONFIG['epsilon']}`，δ=`{CONFIG['delta']}`）
print(f"Target privacy: (ε={CONFIG['epsilon']}, δ={CONFIG['delta']})")

# %% [markdown]
# <a id="1-differential-privacy-background"></a>
#
# ## 1. 差分隐私背景
#
# 对于任意两个相邻数据集 $D$ 和 $D'$（仅相差一条记录）及任意输出事件 $S$，随机算法 $\mathcal{M}$ 如果满足下式，就具有 $(\varepsilon, \delta)$-差分隐私：
#
# $$P[\mathcal{M}(D) \in S] \leq e^\varepsilon \cdot P[\mathcal{M}(D') \in S] + \delta$$
#
# - **ε（epsilon）**：隐私预算。数值越小，隐私保护越强，数据效用往往越低。
# - **δ（delta）**：隐私保证中的失败概率参数，应远小于 1/n。
#
# <a id="common-ε-values"></a>
#
# ### 常见的 ε 取值
#
# | ε 范围 | 隐私水平 | 使用场景 |
# |---------|---------------|----------|
# | ε < 1 | 很强 | 高度敏感的数据，例如医疗信息或金融个人身份信息 |
# | 1 ≤ ε ≤ 10 | 中等 | 多数生产应用 |
# | ε > 10 | 弱 | 优先考虑效用的场景 |
#
# <a id="why-dp-sgd-requires-per-sample-gradients"></a>
#
# ### 为什么 DP-SGD 需要逐样本梯度
#
# 标准梯度裁剪限制的是梯度的**总和**，无法给单个样本的贡献设上界。DP-SGD **分别裁剪每个样本的梯度**，然后添加与裁剪阈值成比例的噪声。

# %% [markdown]
# <a id="2-load-real-financial-data"></a>
#
# ## 2. 载入真实金融数据

# %%
# 载入 ETF 数据。
# 显示文字：正在载入 ETF 数据……
print("Loading ETF data...")
df = load_etfs()

start_dt = date.fromisoformat(CONFIG["start_date"])

# 筛选较近时期的数据及成交量较高的 ETF。
_DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "XLF", "XLE", "XLK", "XLV"]
SYMBOLS = _DEFAULT_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else _DEFAULT_SYMBOLS

df = df.filter((pl.col("timestamp") >= start_dt) & pl.col("symbol").is_in(SYMBOLS))

# 显示文字：已载入 `{len(SYMBOLS)}` 只 ETF 的 `{len(df)}` 行数据
print(f"Loaded {len(df)} rows for {len(SYMBOLS)} ETFs")

# %% [markdown]
# <a id="3-engineer-features-for-gan-training"></a>
#
# ## 3. 为 GAN 训练构建特征

# %%
# 按证券构建特征。
features_list = []

for symbol in SYMBOLS:
    sym_df = df.filter(pl.col("symbol") == symbol).sort("timestamp")

    if len(sym_df) < 100:
        continue

    # 计算收益率与指标。
    sym_df = sym_df.with_columns(
        [
            # 收益率。
            (pl.col("close").pct_change() * 100).alias("ret_1d"),
            (pl.col("close").pct_change(5) * 100).alias("ret_5d"),
            # 波动率：收益率的 20 日滚动标准差。
            (pl.col("close").pct_change().rolling_std(20) * 100 * np.sqrt(252)).alias("volatility"),
            # 成交量比。
            (pl.col("volume") / pl.col("volume").rolling_mean(20)).alias("volume_ratio"),
            # 价格动量（已归一化）。
            (
                (pl.col("close") - pl.col("close").rolling_mean(20))
                / pl.col("close").rolling_std(20)
            ).alias("momentum_z"),
            # 最高价与最低价之差（已归一化）。
            ((pl.col("high") - pl.col("low")) / pl.col("close") * 100).alias("range_pct"),
        ]
    )

    # 删除空值并选择特征。
    feature_cols = ["ret_1d", "ret_5d", "volatility", "volume_ratio", "momentum_z", "range_pct"]
    sym_features = sym_df.select(feature_cols).drop_nulls()

    features_list.append(sym_features)

# 合并所有证券。
all_features = pl.concat(features_list)
# 显示文字：特征样本总数：`{len(all_features)}`
print(f"Total feature samples: {len(all_features)}")

# %%
# 转换为 NumPy 数组。
feature_names = all_features.columns
real_data = all_features.to_numpy().astype(np.float32)

# 处理剩余的无穷值。
real_data = np.nan_to_num(real_data, nan=0.0, posinf=3.0, neginf=-3.0)

# 为 GAN 训练做归一化。
data_mean = real_data.mean(axis=0)
data_std = real_data.std(axis=0) + 1e-8
data_normalized = (real_data - data_mean) / data_std

# 将超出上下限的离群值截断至相应边界值。
data_normalized = np.clip(data_normalized, -3, 3)

# 显示文字：特征矩阵形状：`{data_normalized.shape}`
print(f"Feature matrix shape: {data_normalized.shape}")
# 显示文字：特征：`{feature_names}`
print(f"Features: {feature_names}")

# 创建 DataLoader。
dataset = TensorDataset(torch.FloatTensor(data_normalized))
# 说明：使用固定批量大小时，Opacus 表现最佳。
train_loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)

# %% [markdown]
# <a id="4-gan-architecture-opacus-compatible"></a>
#
# ## 4. 与 Opacus 兼容的 GAN 架构
#
# Opacus 对模型结构有特定要求：
# - 不使用原位操作。
# - 用 `nn.GroupNorm` 替代 `nn.BatchNorm`（BatchNorm 不符合此处的差分隐私要求）。
# - 模型必须通过 `ModuleValidator.validate()` 校验。


# %% [markdown]
# <a id="generator"></a>
#
# ### 生成器
#
# 生成器将随机噪声映射为合成特征向量。它用 `Tanh` 产生输出，再缩放到 [-3, 3]，以匹配归一化后的真实数据范围。生成器从不直接接触真实数据，因此无需对它本身作差分隐私改造。


# %%
class Generator(nn.Module):
    # 中文说明
    # 用于表格数据的生成器网络。
    """Generator network for tabular data."""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),  # 输出范围为 [-1, 1]。
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z) * 3  # 缩放到 [-3, 3]，与归一化数据匹配。


# %% [markdown]
# <a id="discriminator-dp-compatible"></a>
#
# ### 判别器（兼容差分隐私）
#
# 判别器直接处理真实数据，必须与 DP 兼容。关键的架构约束是**用 GroupNorm 替换 BatchNorm**。BatchNorm 跨批中样本计算统计量，会透露其他样本的信息，违反逐样本隐私保证；GroupNorm 对每个样本分别进行运算。


# %%
class Discriminator(nn.Module):
    # 中文说明
    # 判别器网络。
    #
    # 说明：使用 GroupNorm 替代 BatchNorm，因为 BatchNorm 会泄漏批中其他样本的信息，不符合差分隐私要求。
    """
    Discriminator network.

    Note: We use GroupNorm instead of BatchNorm because BatchNorm
    violates differential privacy (it leaks information about other samples).
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GroupNorm(1, hidden_dim),  # 可用于差分隐私训练的归一化。
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GroupNorm(1, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# %% [markdown]
# <a id="initialize-and-validate-models"></a>
#
# ### 初始化并验证模型
#
# Opacus 提供 `ModuleValidator`，检查模型是否兼容 DP-SGD，并可自动修复常见问题，例如替换仍存在的 BatchNorm 层。

# %%
# 初始化模型。
input_dim = data_normalized.shape[1]
generator = Generator(CONFIG["latent_dim"], CONFIG["hidden_dim"], input_dim).to(device)
discriminator = Discriminator(input_dim, CONFIG["hidden_dim"]).to(device)

# 验证判别器是否兼容 Opacus。
errors = ModuleValidator.validate(discriminator, strict=False)
if errors:
    # 显示文字：Opacus 兼容性问题：
    print("Opacus compatibility issues:")
    for e in errors:
        print(f"  - {e}")
    # 自动修复。
    discriminator = ModuleValidator.fix(discriminator)
    print("Fixed automatically.")
else:
    # 显示文字：判别器兼容 Opacus
    print("Discriminator is Opacus-compatible")

discriminator = discriminator.to(device)

# %% [markdown]
# <a id="5-train-with-dp-sgd-using-opacus"></a>
#
# ## 5. 使用 Opacus 进行 DP-SGD 训练
#
# Opacus 包装模型、优化器和数据加载器，以便：
# 1. 通过 `functorch` 计算逐样本梯度。
# 2. 将每个样本的梯度分别裁剪到 `max_grad_norm`。
# 3. 加入经校准的高斯噪声。
# 4. 通过矩会计方式跟踪隐私预算。
#
# 这里通过裁剪判别器权重来满足 WGAN 目标的 Lipschitz 约束。选择它而不使用梯度惩罚，是出于隐私核算考虑：梯度惩罚要通过真实样本与生成样本间的插值求导，从而把真实记录引入 Opacus 未核算的项中。权重裁剪只作用于参数，可维持隐私核算的有效性。


# %%
def train_dp_gan(
    generator: nn.Module,
    discriminator: nn.Module,
    train_loader: DataLoader,
    epochs: int,
    target_epsilon: float,
    target_delta: float,
    max_grad_norm: float,
) -> dict:
    # 中文说明
    # 用 Opacus 和 DP-SGD 训练 GAN。
    #
    # 判别器接触真实数据，因此用差分隐私训练。为避免在生成器反向传播时触发 Opacus 钩子，使用单独的判别器副本训练生成器。
    #
    # 这是 DP-GAN 的标准做法：
    # 1. 让判别器在差分隐私下学习区分真实与合成样本。
    # 2. 将权重复制到无 DP 钩子的判别器，供生成器训练。
    # 3. 生成器通过这个副本反向传播，不产生额外隐私影响。
    """
    Train GAN with DP-SGD using Opacus.

    The discriminator is trained with differential privacy (it sees real data).
    The generator is trained using a separate discriminator copy to avoid
    triggering Opacus hooks during backprop.

    This is the standard approach for DP-GANs:
    1. Train discriminator with DP on real/fake discrimination
    2. Copy weights to a clean discriminator for generator training
    3. Generator backprops through clean copy (no privacy impact)
    """
    # 创建没有 DP 钩子的判别器副本，用于训练生成器。
    discriminator_for_g = Discriminator(input_dim, CONFIG["hidden_dim"]).to(device)

    # 优化器。
    opt_g = torch.optim.Adam(generator.parameters(), lr=CONFIG["learning_rate"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(
        discriminator.parameters(), lr=CONFIG["learning_rate"], betas=(0.5, 0.999)
    )

    # 用 Opacus 的 PrivacyEngine 包装判别器；使用 Rényi 差分隐私（RDP）会计器，改善小数据集上的数值稳定性。
    privacy_engine = PrivacyEngine(accountant="rdp")

    discriminator_private, opt_d, train_loader_private = privacy_engine.make_private_with_epsilon(
        module=discriminator,
        optimizer=opt_d,
        data_loader=train_loader,
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        epochs=epochs,
        max_grad_norm=max_grad_norm,
    )

    # 显示文字：Opacus 隐私参数：
    print("\nOpacus privacy parameters:")
    # 显示文字：噪声乘数：`{opt_d.noise_multiplier:.4f}`
    print(f"  Noise multiplier: {opt_d.noise_multiplier:.4f}")
    # 显示文字：最大梯度范数：`{max_grad_norm}`
    print(f"  Max grad norm: {max_grad_norm}")
    # 显示文字：目标：（ε=`{target_epsilon}`，δ=`{target_delta}`）
    print(f"  Target: (ε={target_epsilon}, δ={target_delta})")

    history = {"g_loss": [], "d_loss": [], "epsilon": []}

    for epoch in tqdm(range(epochs), desc="Training DP-GAN", disable=not PROGRESS_BARS):
        epoch_g_loss = []
        epoch_d_loss = []

        for batch in train_loader_private:
            real_data = batch[0].to(device)
            batch_size = real_data.shape[0]

            # === 以差分隐私训练判别器 ===
            # 生成合成数据并从计算图中分离，以免生成器获得梯度。
            z = torch.randn(batch_size, CONFIG["latent_dim"], device=device)
            with torch.no_grad():
                fake_data = generator(z)

            # 判别器预测。
            d_real = discriminator_private(real_data)
            d_fake = discriminator_private(fake_data)

            # Wasserstein 型损失，对 GAN 训练通常比二元交叉熵（BCE）稳定。
            d_loss = -torch.mean(d_real) + torch.mean(d_fake)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()  # Opacus 内部完成梯度裁剪与加噪。

            # 在更新步骤之后裁剪，使更新后的权重满足约束。
            clip_value = 0.01
            with torch.no_grad():
                for p in discriminator_private._module.parameters():
                    p.data.clamp_(-clip_value, clip_value)

            epoch_d_loss.append(d_loss.item())

            # 每个批次结束后，将判别器权重同步至无钩子的副本，确保生成器面对的是最新的判别器。
            discriminator_for_g.load_state_dict(discriminator_private._module.state_dict())

            # === 训练生成器（该步无需差分隐私更新）===
            # 使用无 DP 钩子的判别器副本。
            z = torch.randn(batch_size, CONFIG["latent_dim"], device=device)
            fake_data = generator(z)

            # 通过无钩子的判别器反向传播。
            d_fake = discriminator_for_g(fake_data)
            g_loss = -torch.mean(d_fake)  # 生成器希望 D(fake) 尽可能高。

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            epoch_g_loss.append(g_loss.item())

        # 跟踪已用隐私预算。
        epsilon_spent = privacy_engine.get_epsilon(target_delta)
        history["epsilon"].append(epsilon_spent)
        history["g_loss"].append(np.mean(epoch_g_loss))
        history["d_loss"].append(np.mean(epoch_d_loss))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            # 显示文字：第 `{epoch + 1}`/`{epochs}` 轮 | 生成器损失：`{history['g_loss'][-1]:.4f}` | 判别器损失：`{history['d_loss'][-1]:.4f}` | ε：`{epsilon_spent:.2f}`
            print(
                f"Epoch {epoch + 1}/{epochs} | G: {history['g_loss'][-1]:.4f} | "
                f"D: {history['d_loss'][-1]:.4f} | ε: {epsilon_spent:.2f}"
            )

    final_epsilon = privacy_engine.get_epsilon(target_delta)
    # 显示文字：最终隐私保证：（ε=`{final_epsilon:.2f}`，δ=`{target_delta}`）
    print(f"\nFinal privacy guarantee: (ε={final_epsilon:.2f}, δ={target_delta})")

    return history, discriminator_private


# %% [markdown]
# <a id="run-training"></a>
#
# ### 运行训练
#
# 使用已配置的隐私预算训练 DP-GAN。Opacus 自动校准噪声乘数，使指定训练轮数结束时使用的 ε 达到预算目标。

# %%
# 检查是否已有检查点。
checkpoint_exists = CHECKPOINT_PATH.exists()

if checkpoint_exists and not RETRAIN:
    # 显示文字：正从检查点载入 DP-GAN：`{CHECKPOINT_PATH}`
    print(f"\nLoading DP-GAN from checkpoint: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])
    history = checkpoint["history"]

    # 恢复归一化参数。
    data_mean = checkpoint["data_mean"]
    data_std = checkpoint["data_std"]

    # 显示文字：已载入检查点！最终 ε=`{history['epsilon'][-1]:.2f}`
    print(f"Checkpoint loaded! Final ε={history['epsilon'][-1]:.2f}")
    discriminator_trained = None  # 生成阶段不需要。
else:
    if RETRAIN and checkpoint_exists:
        # 显示文字：RETRAIN=True，即使有检查点也重新训练……
        print("\nRETRAIN=True, retraining despite existing checkpoint...")
    else:
        # 显示文字：未发现检查点，从头训练……
        print("\nNo checkpoint found, training from scratch...")

    history, discriminator_trained = train_dp_gan(
        generator=generator,
        discriminator=discriminator,
        train_loader=train_loader,
        epochs=CONFIG["epochs"],
        target_epsilon=CONFIG["epsilon"],
        target_delta=CONFIG["delta"],
        max_grad_norm=CONFIG["max_grad_norm"],
    )

    # 保存检查点。
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator": generator.state_dict(),
        "discriminator": discriminator_trained._module.state_dict(),
        "history": history,
        "data_mean": data_mean,
        "data_std": data_std,
        "config": CONFIG,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    # 显示文字：检查点已保存至 `{CHECKPOINT_PATH}`
    print(f"\nCheckpoint saved to: {CHECKPOINT_PATH}")

# %% [markdown]
# <a id="6-generate-synthetic-data"></a>
#
# ## 6. 生成合成数据


# %%
@torch.no_grad()
def generate_samples(generator: nn.Module, n_samples: int) -> np.ndarray:
    # 中文说明
    # 生成合成样本，并还原至原始特征尺度。
    """Generate synthetic samples and denormalize."""
    generator.eval()

    samples = []
    batch_size = 256

    for i in range(0, n_samples, batch_size):
        n = min(batch_size, n_samples - i)
        z = torch.randn(n, CONFIG["latent_dim"], device=device)
        batch = generator(z).cpu().numpy()
        samples.append(batch)

    synthetic_normalized = np.vstack(samples)

    # 还原归一化。
    synthetic = synthetic_normalized * data_std + data_mean

    return synthetic


# %% [markdown]
# <a id="choosing-the-rows-to-compare-against"></a>
#
# ### 选择用于比较的真实数据行
#
# `real_data` 中的行按连续交易日排列。前 N 行是一段连续历史，而非从生成器训练所覆盖的整个时期抽取的 N 个样本。下方的比较使用 `real_eval`，参数扫描使用 `sweep_eval`，二者均从全体数据中随机抽取。

# %%
eval_rng = np.random.default_rng(SEED)
N_GENERATE = min(len(real_data), 5000)
real_eval = real_data[eval_rng.choice(len(real_data), size=N_GENERATE, replace=False)]

SWEEP_EVAL_ROWS = min(1000, len(real_data))
sweep_eval = real_data[eval_rng.choice(len(real_data), size=SWEEP_EVAL_ROWS, replace=False)]

synthetic_data = generate_samples(generator, N_GENERATE)
# 显示文字：已生成 `{len(synthetic_data)}` 个具有差分隐私保证的合成样本
print(f"Generated {len(synthetic_data)} synthetic samples with DP guarantees")

# %% [markdown]
# <a id="7-fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ## 7. 保真度：通过 PCA 与 t-SNE 直观比较
#
# 将真实数据与差分隐私合成数据投影到二维（2D），判断加入隐私噪声之后，生成器能否覆盖和真实数据相同的数据流形区域。

# %%
fig = plot_fidelity_comparison(
    real_eval,
    synthetic_data,
    title="DP-GAN: real against synthetic at the spent privacy budget",
    n_samples=min(1000, N_GENERATE),
)
# 显示文字：两幅散点图比较真实行与合成行。真实样本在两图中都形成分散的点云，合成点则贴着细而边界清晰的带状区域。在 PCA 图中表现为一条狭窄的水平带，在 t-SNE 图中则为平滑连续的弧线；真实点覆盖的大部分平面都没有被合成点覆盖。
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic rows. In both, the real points "
    "form a diffuse cloud while the synthetic points lie along thin, sharply defined "
    "bands: a narrow horizontal streak in the PCA projection and smooth continuous "
    "arcs in the t-SNE projection, with very little of the area the real points fill.",
)

# %% [markdown]
# **解读**：采用差分隐私时，生成器会加入经校准的噪声，以保护单条训练记录。（译注：按本节前述训练步骤，实际由 Opacus 在判别器的梯度更新中加噪，生成器通过判别器副本进行训练。）与未采用差分隐私的 GAN 相比，这通常会使真实数据分布与合成数据分布的重合程度降低。这是有意作出的取舍：隐私保证越强（ε 越低），噪声就越多，保真度也越低。下文用定量指标衡量这一取舍。

# %% [markdown]
# <a id="8-evaluate-synthetic-data-quality"></a>
#
# ## 8. 评估合成数据质量


# %%
def evaluate_quality(real: np.ndarray, synthetic: np.ndarray) -> dict:
    # 中文说明
    # 评估合成数据的质量。
    """Evaluate synthetic data quality."""
    results = {}

    # 对每个特征分别作统计比较。
    print("\n" + "=" * 70)
    # 显示文字：真实数据与差分隐私合成数据比较
    print("REAL vs DP-SYNTHETIC COMPARISON")
    print("=" * 70)
    print(
        f"{'Feature':<15} {'Real Mean':>12} {'Synth Mean':>12} {'Real Std':>12} {'Synth Std':>12}"
    )
    print("-" * 70)

    for i, name in enumerate(feature_names):
        real_mean = real[:, i].mean()
        synth_mean = synthetic[:, i].mean()
        real_std = real[:, i].std()
        synth_std = synthetic[:, i].std()
        print(
            f"{name:<15} {real_mean:>12.4f} {synth_mean:>12.4f} {real_std:>12.4f} {synth_std:>12.4f}"
        )

    # 这里计算的是绝对差，因此较小的均值意味着许多特征都很接近，不可能是正负误差相互抵消所致。每个均值旁都列出相应的最大值，据此可以区分整体差异都小和仅少数特征差异很大这两种情况。
    mean_gaps = np.abs(real.mean(axis=0) - synthetic.mean(axis=0))
    std_gaps = np.abs(real.std(axis=0) - synthetic.std(axis=0))
    results["mean_diff"] = np.mean(mean_gaps)
    results["worst_feature_mean_diff"] = np.max(mean_gaps)
    results["std_diff"] = np.mean(std_gaps)
    results["worst_feature_std_diff"] = np.max(std_gaps)

    # 评估相关性是否保留，并处理零方差特征产生的 NaN。
    corr_real = np.corrcoef(real, rowvar=False)
    corr_synth = np.corrcoef(synthetic, rowvar=False)
    corr_real = np.nan_to_num(corr_real, nan=0.0)
    corr_synth = np.nan_to_num(corr_synth, nan=0.0)
    results["corr_diff"] = np.linalg.norm(corr_real - corr_synth, "fro") / corr_real.size

    print("-" * 70)
    # 显示文字：均值绝对差的平均数：`{results['mean_diff']:.4f}`（单个特征最大值：`{results['worst_feature_mean_diff']:.4f}`）
    print(
        f"Mean absolute difference: {results['mean_diff']:.4f}"
        f"   (worst single feature: {results['worst_feature_mean_diff']:.4f})"
    )
    # 显示文字：标准差绝对差的平均数：`{results['std_diff']:.4f}`（单个特征最大值：`{results['worst_feature_std_diff']:.4f}`）
    print(
        f"Std absolute difference: {results['std_diff']:.4f}"
        f"   (worst single feature: {results['worst_feature_std_diff']:.4f})"
    )
    # 显示文字：相关矩阵距离（Frobenius 范数）：`{results['corr_diff']:.4f}`
    print(f"Correlation distance (Frobenius): {results['corr_diff']:.4f}")

    return results


# %% [markdown]
# <a id="run-quality-evaluation"></a>
#
# ### 运行质量评估

# %%
quality = evaluate_quality(real_eval, synthetic_data)

# %% [markdown]
# <a id="9-visualize-training-and-results"></a>
#
# ## 9. 绘制训练过程与结果

# %%
# 绘制训练曲线并跟踪隐私预算。
fig = make_subplots(
    rows=1, cols=3, subplot_titles=["Generator Loss", "Discriminator Loss", "Privacy Budget (ε)"]
)

fig.add_trace(
    go.Scatter(y=history["g_loss"], mode="lines", name="G Loss", line_color=COLORS["amber"]),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(y=history["d_loss"], mode="lines", name="D Loss", line_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(y=history["epsilon"], mode="lines", name="ε spent", line_color=COLORS["copper"]),
    row=1,
    col=3,
)

fig.update_xaxes(title_text="Epoch")
# 显示文字：各训练轮次的生成器损失、判别器损失及已用隐私预算
fig.update_layout(
    title="Generator loss, discriminator loss and spent budget by epoch",
    height=350,
    showlegend=False,
    template="ml4t",
)
# 显示文字：三幅图的横轴都是训练轮次。生成器损失在整个运行中反复跨越零点，始终没有平稳下来。判别器损失在第一轮内从起始值下落，随后一直保持在零附近。已耗用的隐私预算全程上升，先陡后缓，最后一轮抵达目标值。
show_plotly_with_alt(
    fig,
    "Three panels against epoch. Generator loss swings up and down across zero for the "
    "whole run without settling. Discriminator loss drops from its starting value "
    "within the first epoch and stays flat near zero after that. The spent privacy "
    "budget climbs across the whole run, steeply at first and then more gently, "
    "reaching its target at the last epoch.",
)

# %% [markdown]
# **解读**：损失曲线展示了对抗训练与隐私噪声之间的张力。标准 GAN 的损失可能趋于稳定，但 DP-GAN 因为 Opacus 每次梯度更新都注入经校准的高斯噪声，损失波动更明显。右图中 ε 的轨迹反映预算消耗：每步训练都会花掉总预算的一部分，因此它单调增加。ε 增长越快，表示每步从真实数据中提取的信息越多。

# %%
# 分布比较。
n_features_to_plot = min(6, len(feature_names))
fig = make_subplots(
    rows=2, cols=3, subplot_titles=[feature_names[i] for i in range(n_features_to_plot)]
)

positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
for i, (row, col) in enumerate(positions[:n_features_to_plot]):
    fig.add_trace(
        go.Histogram(
            x=real_data[:, i],
            name="Real",
            opacity=0.6,
            marker_color=COLORS["blue"],
            nbinsx=30,
            legendgroup="real",
            showlegend=(i == 0),
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Histogram(
            x=synthetic_data[:, i],
            name="DP Synthetic",
            opacity=0.6,
            marker_color=COLORS["amber"],
            nbinsx=30,
            legendgroup="synthetic",
            showlegend=(i == 0),
        ),
        row=row,
        col=col,
    )

# 显示文字：在实际已用预算下，比较真实与差分隐私合成分布
fig.update_layout(
    title="Real against DP-synthetic distributions at the spent budget",
    height=500,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    barmode="overlay",
    template="ml4t",
)
# 显示文字：六幅叠加直方图各比较一个特征。每幅图中真实分布都有高而集中的峰，差分隐私合成分布则更低、更平坦；在好几个特征上，它的覆盖范围也更宽。波动率的合成分布主体偏离真实峰值，而动量特征的两条分布最为接近。
show_plotly_with_alt(
    fig,
    "Six overlaid histogram panels, one per feature. In each, the real distribution is "
    "a tall concentrated peak and the DP-synthetic distribution is much lower and "
    "flatter; on several features it also spreads over a wider range than the real "
    "one. On volatility the synthetic mass sits away from the real peak, and on "
    "momentum the two follow each other most closely.",
)

# %%
# 相关性热图。
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Real Data Correlations", "DP-Synthetic Correlations"]
)

corr_real = np.corrcoef(real_data, rowvar=False)
corr_synth = np.corrcoef(synthetic_data, rowvar=False)

fig.add_trace(
    go.Heatmap(z=corr_real, x=feature_names, y=feature_names, colorscale="RdBu", zmid=0),
    row=1,
    col=1,
)
fig.add_trace(
    go.Heatmap(z=corr_synth, x=feature_names, y=feature_names, colorscale="RdBu", zmid=0),
    row=1,
    col=2,
)

# 显示文字：真实数据和差分隐私合成数据的特征相关矩阵
fig.update_layout(
    title="Feature correlation matrices, real and DP-synthetic", height=400, template="ml4t"
)
# 显示文字：并排的相关矩阵共用从负一到正一、红到蓝的色阶。真实矩阵大多颜色较浅，非对角相关性较弱；合成矩阵则颜色饱和，几乎每个非对角单元格都到了最红或最蓝的一端。
show_plotly_with_alt(
    fig,
    "Two correlation matrices side by side on a shared red-to-blue scale from minus "
    "one to one. The real matrix is mostly pale, with weak correlations off the "
    "diagonal. The DP-synthetic matrix is saturated: nearly every off-diagonal cell is "
    "at the extreme red or extreme blue end of the scale.",
)

# %% [markdown]
# **解读**：图中是按本笔记本实际预算训练的生成器。用相同色阶读两张矩阵，可以看到真实矩阵大多较浅，因为各特征的相关性不强。合成矩阵几乎所有非对角单元格颜色都很饱和，各对特征的相关系数都落在色阶的一端。
#
# 这与真实数据的结构根本不同。相关系数接近正一或负一，意味着各特征近乎是其他特征的确定性函数。这正是生成器坍缩到低维集合的表现。上方保真度图从几何上显示同一现象：合成点沿着窄带与弧线分布，没有填满真实点占据的空间。
#
# 这里的问题不是隐私噪声淹没了细微的相关性、留下较强的相关性。在此预算和训练量下，生成器已无法产生真正分散的样本，它报告的相关性都是坍缩的产物。阅读下面的预算扫描时要记住，即使其中一个矩阵已经退化，两个相关矩阵间的汇总距离仍可维持在狭窄区间内。

# %% [markdown]
# <a id="10-privacy-utility-trade-off-analysis"></a>
#
# ## 10. 分析隐私与效用的取舍
#
# 观察不同隐私预算如何影响合成数据质量。

# %%
# 运行取舍分析。
epsilon_values = [1.0, 5.0, 10.0, 50.0]
tradeoff_results = []


def collapse_diagnostics(sample: np.ndarray, scale: np.ndarray) -> dict:
    # 中文说明
    # 用两个数区分分散的样本和发生坍缩的样本。
    #
    # 生成器坍缩至低维集合时，每个特征都近乎是其他特征的确定性函数。表现为非对角相关系数的绝对值接近一，少数奇异值承担了全部方差。仅看两个相关矩阵之间的距离，无法识别这两种表现。
    #
    # 参数：
    #     sample：以特征原单位表示的各行，形状为 (n_rows, n_features)。
    #     scale：真实数据各特征的标准差，形状为 (n_features,)。
    #
    # 方差谱受尺度影响，而这些特征的单位并不统一：年化波动率、日收益率、无量纲比值相差若干数量级。直接使用原始单位，任何样本都会由变化范围最大的特征承担几乎全部方差，无法区分是否坍缩。因此，先用同一组真实数据标准差对两组样本分别缩放。相关系数不需要这一处理。
    """Two numbers that separate a spread-out sample from a collapsed one.

    A generator that has collapsed onto a low-dimensional set makes each feature close
    to a deterministic function of the others, which shows up as off-diagonal
    correlations near one and as a handful of singular values carrying all the variance.
    Neither is visible in a distance between two correlation matrices.

    Args:
        sample: Rows in feature units, shape (n_rows, n_features)
        scale: Per-feature standard deviation of the real data, shape (n_features,)

    The variance spectrum is not scale free, and these features are not on one scale:
    an annualized volatility, a daily return and a dimensionless ratio differ by orders
    of magnitude. On raw units the widest feature would carry almost all the variance
    in any sample, collapsed or not, so both samples are divided by the same real
    standard deviations first. The correlations need no such treatment.
    """
    corr = np.corrcoef(sample, rowvar=False)
    off_diagonal = ~np.eye(corr.shape[0], dtype=bool)
    standardized = (sample - sample.mean(axis=0)) / scale
    variance = np.linalg.svd(standardized, compute_uv=False) ** 2
    share = np.cumsum(variance) / variance.sum()
    return {
        "mean_abs_offdiag_corr": float(np.abs(corr[off_diagonal]).mean()),
        "dims_for_99pct_variance": int(np.searchsorted(share, 0.99) + 1),
    }


# 若某特征在真实数据中恒定，它便没有可分配的方差；给它单位尺度，避免除以零。
real_feature_scale = np.where(sweep_eval.std(axis=0) > 0, sweep_eval.std(axis=0), 1.0)


print("\n" + "=" * 60)
print("PRIVACY-UTILITY TRADE-OFF ANALYSIS")
print("=" * 60)
_real_collapse = collapse_diagnostics(sweep_eval, real_feature_scale)
# 显示文字：真实数据参考值：非对角相关系数绝对值的均值 `{_real_collapse['mean_abs_offdiag_corr']:.3f}`，解释 99% 方差所需维数 `{_real_collapse['dims_for_99pct_variance']}`
print(
    f"Real data, for reference: mean |off-diagonal corr| "
    f"{_real_collapse['mean_abs_offdiag_corr']:.3f}, "
    f"dims for 99% of variance {_real_collapse['dims_for_99pct_variance']}"
)

for eps in epsilon_values:
    # 显示文字：--- 正在测试 ε = `{eps}` ---
    print(f"\n--- Testing ε = {eps} ---")

    # 重新初始化模型。
    gen = Generator(CONFIG["latent_dim"], CONFIG["hidden_dim"], input_dim).to(device)
    disc = Discriminator(input_dim, CONFIG["hidden_dim"]).to(device)
    disc = ModuleValidator.fix(disc).to(device)

    # 快速训练，减少训练轮数。
    _, _ = train_dp_gan(
        generator=gen,
        discriminator=disc,
        train_loader=train_loader,
        epochs=10,
        target_epsilon=eps,
        target_delta=CONFIG["delta"],
        max_grad_norm=CONFIG["max_grad_norm"],
    )

    # 评估。
    synth = generate_samples(gen, SWEEP_EVAL_ROWS)
    q = evaluate_quality(sweep_eval, synth)
    collapse = collapse_diagnostics(synth, real_feature_scale)
    tradeoff_results.append({"epsilon": eps, **q, **collapse})
    # 显示文字：非对角相关系数绝对值的均值：`{collapse['mean_abs_offdiag_corr']:.3f}`；解释 99% 方差所需维数：`{collapse['dims_for_99pct_variance']}`
    print(
        f"  mean |off-diagonal corr|: {collapse['mean_abs_offdiag_corr']:.3f}"
        f"   dims for 99% of variance: {collapse['dims_for_99pct_variance']}"
    )

# %%
results_df = pl.DataFrame(tradeoff_results)

# 将整个扫描放在同一张表中，使坍缩诊断与单一特征的最大差距能和图中绘制的距离指标并排阅读。
print(
    results_df.select(
        "epsilon",
        "mean_diff",
        "worst_feature_mean_diff",
        "corr_diff",
        "mean_abs_offdiag_corr",
        "dims_for_99pct_variance",
    )
)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Mean Difference vs Privacy", "Correlation Distance vs Privacy"],
)

fig.add_trace(
    go.Scatter(
        x=results_df["epsilon"].to_list(),
        y=results_df["mean_diff"].to_list(),
        mode="lines+markers",
        marker=dict(size=10),
        line_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=results_df["epsilon"].to_list(),
        y=results_df["corr_diff"].to_list(),
        mode="lines+markers",
        marker=dict(size=10),
        line_color=COLORS["amber"],
    ),
    row=1,
    col=2,
)

# 显示文字：隐私预算（ε）
fig.update_xaxes(
    title_text="Privacy Budget (ε)",
    type="log",
    tickvals=[1, 5, 10, 50],
    ticktext=["1", "5", "10", "50"],
)
# 显示文字：误差（越低越好）
fig.update_yaxes(title_text="Error (lower is better)")
# 显示文字：不同隐私预算下的均值差与相关矩阵距离
fig.update_layout(
    title="Mean difference and correlation distance by privacy budget",
    height=400,
    showlegend=False,
    template="ml4t",
)
# 显示文字：两幅折线图共用对数刻度的隐私预算横轴。最紧预算处均值差很高，到下一档急降，在更宽松的预算中只在较小区间内波动，没有再接近最初的高度。相关矩阵距离则在窄区间内先上升、再降至最低点、随后又上升，并不单调。
show_plotly_with_alt(
    fig,
    "Two line panels against the privacy budget on a logarithmic axis. Mean difference "
    "starts high at the tightest budget, falls sharply to the next one, and then moves "
    "up and down within a much smaller range across the looser budgets, without "
    "returning near its starting height. Correlation distance moves within a narrow "
    "range and is not monotonic: it rises, drops to its lowest point, then rises again.",
)

# %% [markdown]
# **解读**：差分隐私用一定效用换取隐私保证。预算收得越紧，每次梯度更新所加的噪声就越大，最终合成的分布越粗糙。本次扫描呈现一个突出的效应，它周围还有大量噪声。
#
# 这个明显效应发生在最紧预算：均值绝对差达到其他任一档的数倍。左图清楚展示了这一点，这是最值得保留的结论。
#
# 在较宽松的预算范围内，均值差挤在窄区间内，排序并不清楚。右图的相关矩阵距离甚至不单调，先升、降到最低、再升。具体数字见打印的表格。每档预算只短暂训练一次，小差异完全可能落在不同次训练本身的变异范围内。此次扫描无法辨认出单调曲线；若据此画出一条平滑的“质量随 ε 改善”曲线，就把噪声当成了规律。要分辨中等预算之间的差别，须在每档多次独立训练后取平均。
#
# 还要记住相关矩阵揭示的问题。这两个指标汇总的都是差值，无法判断矩阵本身是否代表真正分散的样本。因此各档预算还输出 `mean_abs_offdiag_corr` 和 `dims_for_99pct_variance`，并在上方列出真实数据的值作参照。先将两组样本都缩放到真实数据的特征尺度，维数才能反映样本的形状，而非哪个特征的计量单位数值最大。逐档与真实数据对比：若非对角相关的绝对值接近一，或真实数据分散在许多方向的方差在合成数据中只集中于少数几个方向，生成器就是坍缩了，而非仅仅噪声更大。此时相关矩阵距离曲线平坦，只说明该指标无法区分这些设置，不能证明这些设置都一样好。
#
# 在受监管的使用场景，例如分享客户交易数据时，隐私预算往往有上限，即使效用的最优点落在其他位置也必须遵守。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **隐私与效用确有取舍，最明显的代价出现在严格隐私区域。** 更紧的预算会为梯度注入更多噪声，使合成数据更加粗糙。本次扫描中，最紧预算的代价很大且清晰可见，较宽松的几档则挤在一个狭窄区间内，无法明确排序。每档只做一次短训练不足以验证单调性。可以说极紧预算的成本高；至于中等预算之间的差异，仍需每档多次训练并取平均才能辨清。
#
# 2. **必须通过 Opacus 获取逐样本梯度。** 常规 PyTorch 的做法裁剪整个*批次*的梯度，不能约束单个样本的贡献。Opacus 通过 `functorch` 计算逐样本梯度，每个样本分别裁剪到 `max_grad_norm`，再加入经校准的噪声。手工实现十分容易出错，Opacus 把这些步骤纳入自身机制。
#
# 3. **ε 衡量的是累积隐私损失。** 每一步训练都消耗部分预算，Rényi 差分隐私会计器跟踪这一过程。一旦用完 ε，若还继续训练，就得放宽原来的保证。`make_private_with_epsilon` 因此会校准噪声，使各训练轮次分摊预算。
#
# 4. **架构约束很重要。** BatchNorm 跨批次内的样本计算统计量，会透露其他样本的信息，因而不符合 DP 要求。GroupNorm 和 LayerNorm 都可用于 DP 训练。训练前可用 `ModuleValidator` 检查兼容性。
#
# **书中内容**：第 5.8 节将本例置于完整的保真度、效用与隐私框架中，将 DP-GAN 与前面没有隐私约束的生成器对照。
#
# **书中内容**：第 5 章第 5.7 节在更广的 FUP 框架下讨论差分隐私，也介绍成员推断攻击和最近邻隐私指标，用以补充 ε 的形式化保证。

# %%
# 保存差分隐私合成数据，与其他生成器的做法一致。
output_dir = get_output_dir(5, "dp_gan")
output_dir.mkdir(parents=True, exist_ok=True)

# 按特征名写入 Parquet。
synthetic_df = pl.DataFrame(synthetic_data, schema=feature_names)
output_path = output_dir / "dp_gan_samples.parquet"
synthetic_df.write_parquet(output_path)
# 显示文字：差分隐私合成数据已保存至 `{output_path}`
print(f"\nSaved DP synthetic data to {output_path}")

# 同时保存元数据。
metadata = {
    "epsilon": float(history["epsilon"][-1]),
    "delta": CONFIG["delta"],
    "n_samples": len(synthetic_data),
    "features": feature_names,
    "quality": quality,
}
# 显示文字：最终隐私保证：（ε=`{metadata['epsilon']:.2f}`，δ=`{metadata['delta']}`）
print(f"Final privacy guarantee: (ε={metadata['epsilon']:.2f}, δ={metadata['delta']})")

# 显示文字：DP-GAN 笔记本完成！
print("\nDP-GAN notebook complete!")
