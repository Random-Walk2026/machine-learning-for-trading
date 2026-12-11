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
# <a id="interpretable-forecasting-with-n-beats"></a>
#
# # 使用 N-BEATS 进行可解释预测
#
# **Docker 镜像**：`ml4t-gpu`
#
# `01_core_architectures` 最后指出了一项代价：网络逐步遍历窗口，需要为每一步付出计算成本，在那组数据上却没有换来任何收益。N-BEATS 是本章给出的第一种应对方法。它无须逐步遍历窗口。它通过堆叠的全连接块一次读入整个窗口，并限制每个块可以输出的形式，因此预测一开始就分为缓慢变化的趋势和反复出现的周期，而非一个含义不明的数值。
#
# 本笔记本从各个组件搭建这一架构，用 SPY 收盘价拟合模型，然后根据该架构的特点做两件事。第一，从拟合好的模型中分别读出趋势和周期，这正是约束各个块的好处。第二，将预测与最简单的规则——沿用今天的价格——进行比较。灵活的模型架构必须先胜过这条规则，才能证明其结构有价值。
#
# **学习目标**：
# - 构建 N-BEATS 块：用一组堆叠的全连接层输出两个向量，一个重构输入，另一个预测未来，并理解为什么从输入中减去第一个向量能让多个块协同工作。
# - 将块的输出限制为多项式或正弦波之和，将所得预测解读为趋势分量和周期分量，并分别绘图。
# - 在相同数据上拟合受约束和不受约束的两个变体，说明约束带来了什么代价和收益。
# - 将两者分别与沿用最近价格的规则比较，并测量当价格序列存在趋势时，待预测日期的价格超出训练范围有多远。
#
# **书中对应章节**：第 13 章第 13.2 节（N-BEATS 与显式分解）。
# 依据 Oreshkin et al. (2020) 的 *N-BEATS：用于可解释时间序列预测的神经基展开分析（N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting）*。
#
# **前置要求**：`01_core_architectures`；通过标准加载器 `load_etfs()` 获取 ETF 价格数据。

# %%
# 中文说明
# 使用 N-BEATS 进行可解释预测：分解趋势与季节性。
"""Interpretable Forecasting with N-BEATS - trend and seasonality decomposition."""

import os
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
HORIZON = 10
HIDDEN_SIZE = 256
N_BLOCKS = 3
N_LAYERS = 4
EPOCHS = 50
BATCH_SIZE = 32
START_DATE = "2015-01-01"

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：当前使用的设备：`{DEVICE}`
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# **可复现性。** 固定随机种子可以控制随机初始化和小批次的顺序。采用严格确定性的 PyTorch 内核并固定 cuBLAS 工作区，可以在版本锁定的环境中复现这一训练过程。换用其他版本的 PyTorch、CUDA 或硬件，结果的末几位小数仍可能变化。

# %% [markdown]
# <a id="data-preparation"></a>
#
# ## 数据准备
#
# N-BEATS 每次预测一个序列，因此本笔记本只用一个序列：跟踪标普 500 指数的交易所交易基金 SPY 的收盘价。之所以选用价格而非收益率，是因为趋势和季节性周期体现于价格水平，序列经过差分后，两者大多会消失，而趋势正是可解释配置旨在揭示的两个分量之一。
#
# 这一选择有代价，本笔记本会实际测量，而不假定代价不存在。网络权重是针对特定数值尺度的输入拟合的，因此需要对价格进行标准化：减去均值，再除以标准差，使训练窗口内的均值为零、标准差为一。平移量和缩放因子都只用训练窗口计算，因此网络所用的尺度仅取决于训练开始时可获得的数据。如果使用整个序列的统计量，网络读入的每个输入都会带有价格最终涨到多高的信息，留出集的输入也不例外。

# %%
etf_df = load_etfs()

start_dt = datetime.fromisoformat(START_DATE)

spy_data = (
    etf_df.filter((pl.col("symbol") == "SPY") & (pl.col("timestamp") >= start_dt))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

prices = spy_data["close"].to_numpy().astype(np.float32)
timestamps = spy_data["timestamp"].to_numpy()

# 分区边界固定在价格序列中的具体位置，因此下文各种回看长度都在相同的日历日期上评估。每个序列归入其目标所在的分区。
n_sequences = len(prices) - LOOKBACK - HORIZON + 1
train_target_cutoff = LOOKBACK + int(n_sequences * 0.70)
val_target_cutoff = LOOKBACK + int(n_sequences * 0.85)

# 所有训练目标都严格位于 train_target_cutoff 之前，因此标准化所能读取的最后一个观测值也止于该边界之前。
price_mean = prices[:train_target_cutoff].mean()
price_std = prices[:train_target_cutoff].std()
prices_norm = (prices - price_mean) / price_std

# 显示文字：SPY：共 `{len(prices)}` 个收盘价，从 `{timestamps[0]}` 至 `{timestamps[-1]}`
print(f"SPY: {len(prices)} closes, {timestamps[0]} to {timestamps[-1]}")
# 显示文字：依据前 `{train_target_cutoff}` 个收盘价进行标准化，最后一个收盘价的日期为 `{timestamps[train_target_cutoff - 1]}`
print(
    f"Standardized on the first {train_target_cutoff} closes, "
    f"which end {timestamps[train_target_cutoff - 1]}"
)

# %% [markdown]
# <a id="where-the-three-partitions-sit-on-the-standardized-scale"></a>
#
# ### 三个分区在标准化尺度上的位置
#
# 阅读本笔记本的任何结果之前，先看下图。图中绘出了标准化后的价格，以底纹区分三个分区，并标出了训练窗口内的最高值。
#
# 平稳序列在每个分区中都会围绕这条线上下波动。这里的序列并非如此：SPY 价格存在趋势，因此在按较早分区拟合的尺度上，后面分区的价格高于较早分区。打印出的摘要列出了各分区的取值范围。这意味着网络要依据没有训练样例可循的输入进行预测：这些值并非只是少见，而是完全超出了训练时见过的区间。当输入超出训练范围时，全连接网络会沿最后一层恰好具有的斜率外推。
#
# 这并非 N-BEATS 的缺陷，扩大网络也无法消除这个现象。对带有趋势的价格水平进行标准化时，如果整个序列共用一个平移量和一个缩放因子，就会出现这种情况。常见的处理方法有两种，本章其他地方都用到了：一是在每个窗口内单独归一化，而不做全局归一化，`03_great_debate` 中的 N-Linear 正是这样做的；二是对价格序列做差分，转为收益率，本章其他笔记本预测的都是收益率。阅读下文的误差时应记住这一点。这也是为什么我们把沿用最近价格水平的规则作为要超越的基准，而不选用需要预测价格水平的规则。

# %%
partitions = {
    "Training": (0, train_target_cutoff),
    "Validation": (train_target_cutoff, val_target_cutoff),
    "Held back": (val_target_cutoff, len(prices)),
}
train_max_z = float(prices_norm[:train_target_cutoff].max())
for name, (lo, hi) in partitions.items():
    z = prices_norm[lo:hi]
    # 显示文字：`{name:11s}` $`{prices[lo:hi].min():6.0f}`-$`{prices[lo:hi].max():6.0f}`  标准化后为 `{z.min():+5.2f}` 至 `{z.max():+5.2f}`
    print(
        f"{name:11s} ${prices[lo:hi].min():6.0f}-${prices[lo:hi].max():6.0f}  "
        f"standardized {z.min():+5.2f} to {z.max():+5.2f}"
    )
# 显示文字：在标准化尺度上，训练窗口内的价格从未超过 `{train_max_z:+.2f}`。
print(f"\nTraining window never exceeded {train_max_z:+.2f} on the standardized scale.")

# %%
fig_scale = go.Figure()
for (name, (lo, hi)), shade in zip(partitions.items(), [0.0, 0.06, 0.12], strict=True):
    fig_scale.add_vrect(
        x0=timestamps[lo],
        x1=timestamps[hi - 1],
        fillcolor=COLORS["neutral"],
        opacity=shade,
        line_width=0,
        annotation_text=name,
        annotation_position="top left",
    )
fig_scale.add_trace(
    go.Scatter(
        x=timestamps,
        y=prices_norm,
        name="SPY, standardized",
        line=dict(color=COLORS["blue"]),
    )
)
fig_scale.add_hline(
    y=train_max_z,
    line_dash="dash",
    line_color=COLORS["copper"],
    annotation_text="highest value seen in training",
    annotation_position="bottom right",
)
# 显示文字：留出集中每一天的价格都高于网络拟合时见过的最高价
# 显示文字：日期
# 显示文字：SPY 收盘价（以训练窗口标准差为单位）
fig_scale.update_layout(
    title="Every held-back day lies above anything the network was fitted on",
    xaxis_title="Date",
    yaxis_title="SPY close, training-window standard deviations",
    showlegend=False,
)
# 显示文字：折线图显示整个样本期的 SPY 收盘价，以训练窗口的标准差为单位。三个底纹区间按日期顺序标出训练段、验证段和留出段，水平虚线标出训练期间的最高值。
show_plotly_with_alt(
    fig_scale,
    "A line chart of SPY's closing price expressed in training-window standard "
    "deviations, running the length of the sample. Three shaded bands mark the "
    "training, validation and held-back stretches in date order, and a horizontal "
    "dashed line marks the highest value reached during training.",
)

# %% [markdown]
# <a id="building-the-training-examples"></a>
#
# ## 构建训练样本
#
# 每个样本将 `LOOKBACK` 天的标准化价格窗口与随后 `HORIZON` 天的价格配对。`01_core_architectures` 的目标是单日值，这里的目标则是整个预测期的价格路径。N-BEATS 一次输出 `HORIZON` 个数值，无须反复调用，因此可以用多项式或正弦波描述预测路径的形状。


# %%
def create_univariate_sequences(data, lookback, horizon):
    # 中文说明
    # 创建用于单变量预测的（输入，目标）样本对。
    """Create (input, target) pairs for univariate forecasting."""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


X, y = create_univariate_sequences(prices_norm, LOOKBACK, HORIZON)
# 显示文字：序列：X=`{X.shape}`，y=`{y.shape}`
print(f"Sequences: X={X.shape}, y={y.shape}")

target_start = np.arange(LOOKBACK, len(prices) - HORIZON + 1)
target_end = target_start + HORIZON - 1

train_mask = target_end < train_target_cutoff
val_mask = (target_start >= train_target_cutoff) & (target_end < val_target_cutoff)
test_mask = target_start >= val_target_cutoff

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

# 显示文字：训练集：`{len(X_train)}`，验证集：`{len(X_val)}`，测试集：`{len(X_test)}`
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
train_val_overlap = max(0, int(target_end[train_mask].max() - target_start[val_mask].min() + 1))
val_test_overlap = max(0, int(target_end[val_mask].max() - target_start[test_mask].min() + 1))
# 显示文字：训练集/验证集和验证集/测试集边界处重叠的目标观测数：`{train_val_overlap}`/`{val_test_overlap}`
print(
    "Target overlap at train/validation and validation/test boundaries: "
    f"{train_val_overlap}/{val_test_overlap} observations"
)


# %% [markdown]
# <a id="n-beats-block"></a>
#
# ## N-BEATS 块
#
# 每个块以一个回看窗口为输入，产生两个输出：
# - **回溯值**：对输入的重构（用于残差连接）
# - **预测值**：对未来整个预测期的预测
#
# 可解释版本使用受约束的基函数：
# - **趋势堆栈**：多项式基（次数为 2-3）
# - **季节性堆栈**：傅里叶基
#
# <a id="basis-expansion-formula"></a>
#
# ### 基展开公式
#
# 通过基展开生成预测（第 13.2 节）：
#
# $$\hat{y} = \sum_{i=1}^{|\theta_f|} \theta_{f,i} \cdot g_{f,i}$$
#
# 在下面的代码中：
# - `theta_f`（来自 `self.theta_f(h)`）= 学到的展开系数
# - `T_fore` / `S_fore` = 预先计算的基矩阵（$g_f$ 向量）
# - `torch.einsum("bp,tp->bt", theta_f, T_fore)` = 上式中的加权和
#
# 趋势分量使用 $g_f = [1, t, t^2, t^3]$（多项式），季节性分量使用 $g_f = [\sin(2\pi ft), \cos(2\pi ft)]$（傅里叶谐波）。


# %%
class NBEATSBlock(nn.Module):
    # 中文说明
    # 单个 N-BEATS 块，两个输出共享全连接层堆栈，并分别进行基投影。
    """Single N-BEATS block with shared FC stack and separate basis projections."""

    def __init__(self, lookback, horizon, hidden_size, n_layers, basis_type="generic"):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.basis_type = basis_type

        # 共享的全连接层堆栈
        layers = [nn.Linear(lookback, hidden_size), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        self.fc_stack = nn.Sequential(*layers)

        if basis_type == "trend":
            # 多项式基：系数 → 多项式求值
            self.poly_degree = 3
            self.theta_b = nn.Linear(hidden_size, self.poly_degree + 1)
            self.theta_f = nn.Linear(hidden_size, self.poly_degree + 1)
            # 预先计算时间向量
            t_back = torch.linspace(0, 1, lookback).unsqueeze(0)
            t_fore = torch.linspace(0, 1, horizon).unsqueeze(0)
            self.register_buffer(
                "T_back",
                torch.stack([t_back**i for i in range(self.poly_degree + 1)], dim=-1).squeeze(0),
            )
            self.register_buffer(
                "T_fore",
                torch.stack([t_fore**i for i in range(self.poly_degree + 1)], dim=-1).squeeze(0),
            )

        elif basis_type == "seasonality":
            # 傅里叶基：系数 → 谐波求值
            self.n_harmonics = 5
            n_coeffs = 2 * self.n_harmonics
            self.theta_b = nn.Linear(hidden_size, n_coeffs)
            self.theta_f = nn.Linear(hidden_size, n_coeffs)
            # 预先计算傅里叶基
            t_back = torch.linspace(0, 1, lookback).unsqueeze(0)
            t_fore = torch.linspace(0, 1, horizon).unsqueeze(0)
            freqs = torch.arange(1, self.n_harmonics + 1).float()
            self.register_buffer("S_back", self._fourier_basis(t_back, freqs))
            self.register_buffer("S_fore", self._fourier_basis(t_fore, freqs))

        else:  # 通用型
            self.theta_b = nn.Linear(hidden_size, lookback)
            self.theta_f = nn.Linear(hidden_size, horizon)

    @staticmethod
    def _fourier_basis(t, freqs):
        # 中文说明
        # 创建傅里叶基矩阵 [sin(2pi*f*t), cos(2pi*f*t)]。
        """Create Fourier basis matrix [sin(2pi*f*t), cos(2pi*f*t)]."""
        # t: (1, T), freqs: (H,) → 输出: (T, 2H)
        t = t.squeeze(0).unsqueeze(-1)  # (T, 1)
        angles = 2 * np.pi * t * freqs.unsqueeze(0)  # (T, H)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (T, 2H)

    def forward(self, x):
        h = self.fc_stack(x)

        if self.basis_type == "trend":
            theta_b = self.theta_b(h)  # (batch, poly_degree+1)
            theta_f = self.theta_f(h)
            backcast = torch.einsum("bp,tp->bt", theta_b, self.T_back)
            forecast = torch.einsum("bp,tp->bt", theta_f, self.T_fore)

        elif self.basis_type == "seasonality":
            theta_b = self.theta_b(h)  # (batch, 2*n_harmonics)
            theta_f = self.theta_f(h)
            backcast = torch.einsum("bh,th->bt", theta_b, self.S_back)
            forecast = torch.einsum("bh,th->bt", theta_f, self.S_fore)

        else:  # 通用型
            backcast = self.theta_b(h)
            forecast = self.theta_f(h)

        return backcast, forecast


# %% [markdown]
# <a id="n-beats-model"></a>
#
# ## N-BEATS 模型
#
# 完整模型通过**双重残差**连接堆叠多个块：每个块处理前面各块留下的残差（输入减去回溯值）。


# %%
class NBEATS(nn.Module):
    # 中文说明
    # 堆栈可配置为可解释型或通用型的 N-BEATS。
    """N-BEATS with configurable stacks (interpretable or generic)."""

    def __init__(self, lookback, horizon, hidden_size, n_blocks, n_layers, interpretable=True):
        super().__init__()
        self.blocks = nn.ModuleList()

        if interpretable:
            # 趋势堆栈 + 季节性堆栈（N-BEATS-I）
            for _ in range(n_blocks):
                self.blocks.append(NBEATSBlock(lookback, horizon, hidden_size, n_layers, "trend"))
            for _ in range(n_blocks):
                self.blocks.append(
                    NBEATSBlock(lookback, horizon, hidden_size, n_layers, "seasonality")
                )
        else:
            # 全部使用通用块（N-BEATS-G）
            for _ in range(n_blocks * 2):
                self.blocks.append(NBEATSBlock(lookback, horizon, hidden_size, n_layers, "generic"))

    def forward(self, x):
        residual = x
        forecast = torch.zeros(x.shape[0], self.blocks[0].horizon, device=x.device)

        block_forecasts = []
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast  # 双重残差：更新输入
            forecast = forecast + block_forecast  # 累加预测值
            block_forecasts.append(block_forecast)

        return forecast, block_forecasts


# %% [markdown]
# <a id="training"></a>
#
# ## 训练


# %%
def train_nbeats(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr=1e-3):
    # 中文说明
    # 使用早停机制训练 N-BEATS。
    """Train N-BEATS with early stopping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tr = torch.FloatTensor(X_train).to(DEVICE)
    y_tr = torch.FloatTensor(y_train).to(DEVICE)
    X_v = torch.FloatTensor(X_val).to(DEVICE)
    y_v = torch.FloatTensor(y_val).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    patience = 7
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr))
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            forecast, _ = model(X_tr[batch_idx])
            loss = criterion(forecast, y_tr[batch_idx])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 防止梯度爆炸
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_forecast, _ = model(X_v)
            val_loss = criterion(val_forecast, y_v).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            # 显示文字：轮次 `{epoch + 1}`/`{epochs}`：训练损失=`{epoch_loss / n_batches:.6f}`，验证损失=`{val_loss:.6f}`
            print(
                f"  Epoch {epoch + 1}/{epochs}: train={epoch_loss / n_batches:.6f}, val={val_loss:.6f}"
            )

        if patience_counter >= patience:
            # 显示文字：在第 `{epoch + 1}` 轮提前停止训练
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# %% [markdown]
# <a id="fitting-the-two-variants"></a>
#
# ## 拟合两个变体
#
# 两个变体以相同方式构建和训练，并且**每次都在构建模型前重新设置随机种子**。这行代码很容易漏掉，而保留它的理由并不直观。网络的初始权重从全局随机数流中抽取，因此，如果在前一个模型训练完毕后构建下一个模型，后者就会从前一次训练留下的随机数流位置开始取数。这样，第二个模型的初始化就取决于第一个模型在触发早停前恰好训练了多少轮。改动第一个模型的任何设置，第二个模型的起点也会随之改变。每次构建前重设种子就能切断这种依赖，使各变体的起点只取决于 `SEED`。
#
# 这不会给两个变体相同的权重，在这里也不可能做到：可解释变体的块只输出少量基展开系数，通用变体的块则输出全长向量，两者连参数数量都不同。重设种子的作用是让初始状态由种子决定，不受上一次运行的影响。

# %%
set_global_seeds(SEED)
nbeats_i = NBEATS(LOOKBACK, HORIZON, HIDDEN_SIZE, N_BLOCKS, N_LAYERS, interpretable=True).to(DEVICE)
# 显示文字：N-BEATS-I：`{sum((p.numel() for p in nbeats_i.parameters())):,}` 个参数
print(f"N-BEATS-I: {sum(p.numel() for p in nbeats_i.parameters()):,} parameters")
nbeats_i = train_nbeats(nbeats_i, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)

# %%
set_global_seeds(SEED)
nbeats_g = NBEATS(LOOKBACK, HORIZON, HIDDEN_SIZE, N_BLOCKS, N_LAYERS, interpretable=False).to(
    DEVICE
)
# 显示文字：N-BEATS-G：`{sum((p.numel() for p in nbeats_g.parameters())):,}` 个参数
print(f"N-BEATS-G: {sum(p.numel() for p in nbeats_g.parameters()):,} parameters")
nbeats_g = train_nbeats(nbeats_g, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)

# %% [markdown]
# <a id="scoring-against-the-crudest-rule-available"></a>
#
# ## 以最简单的规则为基准评估预测
#
# **持续性预测**假定明天的价格以及此后直到预测期末每一天的价格都等于今天的价格。它没有参数，只读取最后一个观测值。在价格序列上，这条规则也很难击败，因为与十年间的价格变动相比，相邻两天的价格变化很小。灵活的模型架构必须超越这个基准，才能证明其结构有价值。
#
# 这里报告两项指标。均方根误差以训练窗口的标准差为单位，这也是网络使用的单位。第二列将各模型的平均绝对误差除以持续性预测的平均绝对误差，因此持续性预测的比值为一。比值大于一，就表示模型的预测还不如直接沿用最后一个观测值。

# %%
X_test_t = torch.FloatTensor(X_test).to(DEVICE)

nbeats_i.eval()
nbeats_g.eval()

with torch.no_grad():
    pred_i, block_forecasts_i = nbeats_i(X_test_t)
    pred_g, _ = nbeats_g(X_test_t)

pred_i = pred_i.cpu().numpy()
pred_g = pred_g.cpu().numpy()

# %%
persistence_pred = np.repeat(X_test[:, -1:], HORIZON, axis=1)
persistence_mae = float(np.mean(np.abs(persistence_pred - y_test)))

comparison_df = pl.DataFrame(
    {
        "Model": ["Persistence", "N-BEATS-I", "N-BEATS-G"],
        "RMSE (z)": [
            float(np.sqrt(np.mean((pred - y_test) ** 2)))
            for pred in [persistence_pred, pred_i, pred_g]
        ],
        "MAE / persistence": [
            float(np.mean(np.abs(pred - y_test)) / persistence_mae)
            for pred in [persistence_pred, pred_i, pred_g]
        ],
    }
)

comparison_df

# %%
fig_benchmark = go.Figure(
    go.Bar(
        x=comparison_df["Model"].to_list(),
        y=comparison_df["MAE / persistence"].to_list(),
        marker_color=[COLORS["neutral"], COLORS["blue"], COLORS["amber"]],
        text=[f"{value:.2f}x" for value in comparison_df["MAE / persistence"]],
        textposition="outside",
    )
)
fig_benchmark.add_hline(
    y=1.0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="persistence",
    annotation_position="right",
)
# 显示文字：无须参数的预测给出了模型要超越的基准
# 显示文字：预测方法
# 显示文字：相对于持续性预测的平均绝对误差
fig_benchmark.update_layout(
    title="A forecast with no parameters sets the line to clear",
    xaxis_title="Forecast",
    yaxis_title="Mean absolute error relative to persistence",
    showlegend=False,
)
fig_benchmark.update_yaxes(rangemode="tozero")
# 显示文字：柱状图比较三种预测方法：持续性预测和两个 N-BEATS 变体。各柱表示相应方法的平均绝对误差是持续性预测的多少倍，比值为一处的虚线标出持续性预测本身。
show_plotly_with_alt(
    fig_benchmark,
    "A bar chart of three forecasts - persistence and the two N-BEATS variants - "
    "with each bar giving its mean absolute error as a multiple of persistence's, "
    "and a dashed line at one marking persistence itself.",
)

# %% [markdown]
# 虚线代表持续性预测。如果某个模型的柱子高于虚线，那么直接预测价格不变，效果都会更好。结合开头附近的标准化价格图来看：待预测日期的价格超出了网络拟合时见过的范围，因此网络每天都在外推。持续性预测只是沿用最近观测到的价格水平，不受该水平处于什么位置的影响。
#
# 这些结果能支持什么结论，又有哪些结论超出了它们的范围？我们不能据此断言哪种架构在一般情况下更善于预测价格，因为这里只用了一条序列、一次划分、一个预测期，而且上一节已经指出，所用的归一化方式不适合带有趋势的价格水平。能从中确立的是一条评估原则：每次比较都应纳入一个没有计算成本的基准，否则，即使误差数值看似合理，也无法判断它意味着什么。这里 N-BEATS 值得关注之处并非其准确度，而是下一节能从模型中读出什么。

# %% [markdown]
# <a id="reading-the-forecast-apart"></a>
#
# ## 分解预测结果
#
# 这正是约束基函数的目的。模型预测是所有块的预测之和，前 `N_BLOCKS` 个块只能输出多项式，其余块只能输出正弦波之和。分别对两组输出求和，就能把预测分解为一个缓慢变化的分量和一个周期性分量。两个分量都可以绘图解读，不像某层的激活值那样，只能看着数值却难知其意。
#
# 通用变体没有这种分解。它的块可以输出任意向量，加总后是预测，各部分单独看却没有特定含义。采用可解释配置所换来的正是这种区别，而非上面误差栏里的数值。
#
# 这里展示一个窗口。任意窗口都能说明这一机制。选取留出段的中点，日期就有了明确依据，不会因为图画出来好看才选某一天。

# %%
sample_idx = len(X_test) // 2
sample_date = timestamps[val_target_cutoff + sample_idx]
block_preds = [bf[sample_idx].cpu().numpy() for bf in block_forecasts_i]

# 构建时先添加趋势块，因此这里按相同顺序划分两组块。
trend_forecast = sum(block_preds[:N_BLOCKS])
seasonal_forecast = sum(block_preds[N_BLOCKS:])
# 显示文字：该窗口预测自 `{sample_date}` 起 `{HORIZON}` 天的价格
print(f"Window forecasting the {HORIZON} days from {sample_date}")

# %% [markdown]
# 将两个分量换算回美元时要注意，两者的含义不同。趋势分量包含价格水平，因此逆标准化时既要乘以缩放因子，也要加回平移量。季节性分量表示围绕该水平的偏离，已经以零为中心，只需乘以缩放因子。如果再加上训练均值，就会把几美元的波动抬到 SPY 的价格水平，使这幅子图难以解读。

# %%
trend_denorm = trend_forecast * price_std + price_mean
seasonal_denorm = seasonal_forecast * price_std  # 以零为中心
total_denorm = pred_i[sample_idx] * price_std + price_mean
actual_denorm = y_test[sample_idx] * price_std + price_mean

x_axis = list(range(1, HORIZON + 1))

fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=["Trend Component", "Seasonality Component", "Total Forecast vs Actual"],
    shared_xaxes=True,
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(x=x_axis, y=trend_denorm, name="Trend", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_axis,
        y=seasonal_denorm,
        name="Seasonality",
        line=dict(color=COLORS["amber"]),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_axis,
        y=actual_denorm,
        name="Actual",
        line=dict(color=COLORS["neutral"], width=2),
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_axis,
        y=total_denorm,
        name="N-BEATS-I",
        line=dict(color=COLORS["blue"], dash="dash"),
    ),
    row=3,
    col=1,
)

# 显示文字：N-BEATS-I 展示了预测中的趋势项和季节项
fig.update_layout(
    title="N-BEATS-I exposes the trend and seasonal terms behind its forecast",
    height=650,
)
# 显示文字：预测步
fig.update_xaxes(title_text="Forecast Step", row=3, col=1)
# 显示文字：趋势分量的贡献 ($)
fig.update_yaxes(title_text="Trend contribution ($)", row=1, col=1)
# 显示文字：季节性分量的贡献 ($)
fig.update_yaxes(title_text="Seasonal contribution ($)", row=2, col=1)
# 显示文字：SPY 价格 ($)
fig.update_yaxes(title_text="SPY price ($)", row=3, col=1)
# 显示文字：三幅子图上下排列，覆盖以天计的整个预测期。上图是各趋势块输出之和，中图是各季节性块输出之和，下图对比实际价格与模型的合计预测值。
show_plotly_with_alt(
    fig,
    "Three stacked panels over the forecast horizon in days. The top panel plots the "
    "summed trend blocks, the middle the summed seasonality blocks, and the bottom "
    "the realised prices against the model's combined forecast.",
)

# %% [markdown]
# <a id="what-the-blocks-left-behind"></a>
#
# ## 各块留下了什么
#
# 每个块在输出预测值的同时也输出回溯值。堆栈从输入中减去回溯值，再把结果交给下一个块。让一个窗口逐块通过并保留残差，就能看到这一连串减法对它产生了什么影响。
#
# 看图前需要说明关于残差的两点，因为这幅图容易引起两种误读，原因都能在上面的 `forward` 中找到。
#
# **训练时从未以重构任何内容为目标来拟合回溯值。** 损失是*预测值*的平方误差，其中没有重构项。回溯值只有通过影响后续块的输入才能获得梯度，因此训练会使它有助于改善预测，而非解释输入。残差也就不代表窗口中多项式和五个正弦波无法表示的部分。它只是这些为另一目标训练出来的回溯值恰好留下的部分。没有什么能保证残差很小，它所呈现的模式也不足以说明基函数的性质。
#
# **最后一个块的回溯输出头完全没有受到训练。** 沿计算过程往下看：减去第六个块的回溯值后，结果存入 `residual`，而最后一次迭代后的 `residual` 既不会作为结果返回，也不会再被读取。它与损失之间没有计算路径，因此在整个训练过程中，该输出头的权重始终保持随机初始值，减去的也是一个任意结果。这是仅以预测为目标堆叠多个块时固有的性质，并非此处的实现错误。因此，下图中的最后一次相减应理解为噪声，不能视为堆栈对结果的最后一次改进。

# %%
sample_input = torch.FloatTensor(X_test[sample_idx : sample_idx + 1]).to(DEVICE)
nbeats_i.eval()

with torch.no_grad():
    residual = sample_input.clone()
    backcasts = []
    for block in nbeats_i.blocks:
        backcast, _ = block(residual)
        backcasts.append(backcast.cpu().numpy().flatten())
        residual = residual - backcast

# 将输入换算回美元，残差则保留在标准化尺度上，因为残差并非价格，加上训练均值会将它移到价格尺度上。
input_denorm = X_test[sample_idx] * price_std + price_mean
residual_z = residual.cpu().numpy().flatten()

x_back = list(range(LOOKBACK))

fig_bc = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=[
        "The window the stack was given",
        "What is left after each block subtracts its backcast",
    ],
    shared_xaxes=True,
    vertical_spacing=0.12,
)
fig_bc.add_trace(
    go.Scatter(x=x_back, y=input_denorm, name="Original input", line=dict(width=2)), row=1, col=1
)
fig_bc.add_trace(
    go.Scatter(x=x_back, y=residual_z, name="Final residual", line=dict(dash="dot")), row=2, col=1
)
# 显示文字：输入窗口内的第几天
fig_bc.update_xaxes(title_text="Day of the input window", row=2, col=1)
# 显示文字：SPY 收盘价 ($)
fig_bc.update_yaxes(title_text="SPY close ($)", row=1, col=1)
# 显示文字：残差（标准化尺度）
fig_bc.update_yaxes(title_text="Leftover, standardized", row=2, col=1)
# 显示文字：一个窗口的原始输入与通过各块后留下的残差
fig_bc.update_layout(
    title="One window before the blocks, and what they left of it",
    height=500,
)
# 显示文字：两幅子图上下排列，共用表示输入窗口内位置的横轴。上图以美元为单位，绘出输入堆栈的窗口内各日的 SPY 收盘价。下图在标准化尺度上绘出依次减去各块回溯值后留下的残差。
show_plotly_with_alt(
    fig_bc,
    "Two stacked panels sharing a horizontal axis of position within the input "
    "window. The upper panel plots the window of SPY closes the stack was given, in "
    "dollars; the lower plots what remains after every block has subtracted its "
    "backcast, on a standardized scale.",
)

# %% [markdown]
# 阅读两幅子图时，只需留意各自的尺度和形状。两图纵轴不同，因此对照它们可以看出一连串减法如何改变了这个窗口，却不能量出窗口中有多少得到了模型的解释。由于最后一个回溯输出头未经训练，图中有一部分来自这个随机输出头给出的随机投影。
#
# 这幅图仍值得看，因为它有助于把握上面那幅分解图的解读限度。趋势子图展示的是模型的趋势，“趋势”的含义由多项式约束决定：它是一个块在帮助预测时*获准*表达的内容。这不能证明 SPY 的价格包含一个三次多项式趋势和一个十天周期。这里的可解释性意味着输出可分为有名称、可绘图的分量，通用块确实做不到这一点，但这并不表示市场本身就由这些分量构成。

# %% [markdown]
# <a id="how-much-history-to-give-it"></a>
#
# ## 应给模型多长的历史窗口
#
# `LOOKBACK` 和 `HORIZON` 这两项设置决定了问题的形式，关键在于两者的比值：每预测一天，模型可以看到多少天的历史。历史天数太少，多项式几乎没有足够的数据来拟合曲率；天数太多，窗口里大部分历史与预测目标无关，基函数却依然会去拟合它。
#
# 合适的比值无法单靠推理得出，因此要实际测量。这里针对四个候选值分别拟合模型，**在验证窗口上**评分，这正是留出验证窗口的用途。本节没有使用最终留出段，也不能使用：如果查看这段数据来选择比值，后续每个评估数值反映的就都是用同一批数据选出的结果。
#
# 为了让比较反映比值的影响，有两项条件保持不变。首先，所有候选值使用相同的目标日期，因为分区边界固定在价格序列中，而不是按各候选值生成的序列数分别取一定比例。其次，所有候选值的训练样本都从最长窗口最早能覆盖到的目标日期开始，因此误差差异不能归因于模型看到的样本数不同。

# %%
lookback_values = [20, 40, 60, 120]
sweep_first_target = max(lookback_values) + HORIZON - 1
sensitivity_results = []

for lb in lookback_values:
    X_s, y_s = create_univariate_sequences(prices_norm, lb, HORIZON)
    target_start_s = np.arange(lb, len(prices) - HORIZON + 1)
    target_end_s = target_start_s + HORIZON - 1
    train_mask_s = (target_start_s >= sweep_first_target) & (target_end_s < train_target_cutoff)
    val_mask_s = (target_start_s >= train_target_cutoff) & (target_end_s < val_target_cutoff)

    set_global_seeds(SEED)
    model_s = NBEATS(lb, HORIZON, HIDDEN_SIZE, N_BLOCKS, N_LAYERS, interpretable=True).to(DEVICE)
    model_s = train_nbeats(
        model_s,
        X_s[train_mask_s],
        y_s[train_mask_s],
        X_s[val_mask_s],
        y_s[val_mask_s],
        EPOCHS,
        BATCH_SIZE,
    )

    model_s.eval()
    with torch.no_grad():
        pred_s, _ = model_s(torch.FloatTensor(X_s[val_mask_s]).to(DEVICE))
    pred_s = pred_s.cpu().numpy()
    y_s_val = y_s[val_mask_s]
    persistence_s = np.repeat(X_s[val_mask_s, -1:], HORIZON, axis=1)

    rmse_s = float(np.sqrt(np.mean((pred_s - y_s_val) ** 2)))
    mae_ratio_s = float(
        np.mean(np.abs(pred_s - y_s_val)) / np.mean(np.abs(persistence_s - y_s_val))
    )
    sensitivity_results.append(
        {
            "Lookback": lb,
            "Ratio": lb / HORIZON,
            "Validation RMSE (z)": rmse_s,
            "Validation MAE / persistence": mae_ratio_s,
        }
    )
    # 显示文字：用 `{lb}` 天的历史预测 `{HORIZON}` 天（`{lb / HORIZON:.0f}` 比 1），共 `{train_mask_s.sum()}` 个训练窗口：验证集 RMSE 为 `{rmse_s:.4f}`，平均绝对误差为持续性预测的 `{mae_ratio_s:.2f}` 倍
    print(
        f"  {lb} days of history per {HORIZON}-day forecast "
        f"({lb / HORIZON:.0f} to 1), {train_mask_s.sum()} training windows: "
        f"validation RMSE {rmse_s:.4f}, {mae_ratio_s:.2f}x persistence"
    )

sensitivity_df = pl.DataFrame(sensitivity_results)

# %%
fig_sensitivity = go.Figure(
    go.Scatter(
        x=sensitivity_df["Ratio"].to_list(),
        y=sensitivity_df["Validation MAE / persistence"].to_list(),
        mode="lines+markers+text",
        line=dict(color=COLORS["blue"], width=3),
        marker=dict(size=9),
        text=[f"{value:.2f}x" for value in sensitivity_df["Validation MAE / persistence"]],
        textposition="top center",
    )
)
fig_sensitivity.add_hline(
    y=1.0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="persistence",
    annotation_position="right",
)
# 显示文字：每个预测日使用的历史天数如何影响误差
# 显示文字：每个预测日对应的历史天数
# 显示文字：相对于持续性预测的验证误差
fig_sensitivity.update_layout(
    title="How much history per forecast day changes the error",
    xaxis_title="Days of history per forecast day",
    yaxis_title="Validation error relative to persistence",
    showlegend=False,
)
# 显示文字：带有四个标记点的折线图，横轴为每个预测日所用的历史天数，纵轴为验证误差相当于持续性预测误差的倍数。比值为一处的虚线代表持续性预测。
show_plotly_with_alt(
    fig_sensitivity,
    "A line with four markers, plotting validation error as a multiple of "
    "persistence against the number of history days supplied per forecast day. A "
    "dashed line at one marks persistence.",
)

# %% [markdown]
# 曲线随比值而变，这正是要说明的：比值是一项确实会影响结果的设置，并非无关紧要的细节，不经测量就选定数值只能算猜测。这条曲线不能用来估计模型的最终表现。它比较的是各个候选方案，评分所用的窗口也是专门留作候选方案比较的，正因如此，曲线上的每个数值都会略显乐观：这里拟合了四个模型，并列出了它们的全部得分。为了估计最终表现，才需要保留最终留出段，这也是本节始终没有读取这段数据的原因。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **有了回溯输出，堆叠多个块就不只是加宽网络。** 每个块都从输入中减去自己给出的重构值，再把余量传给下一个块。
#    这样，后续各块处理的内容各不相同，不会都去重新拟合同一个窗口。
#    不过，模型只根据这一步减法对预测的影响来学习该减去什么。
#    损失函数中没有重构项，而最后一个块的回溯输出没有传给任何后续计算，
#    因此其回溯输出头的权重始终保持初始值。
#    在解读某个组件之前，先检查它通过哪条计算路径连接到损失函数。
# 2. **可解释性来自对块输出形式的约束。** 如果一个块只能输出多项式，
#    就有理由把它的输出称为趋势。如果一个块可以输出任意向量，
#    得到的预测虽然有意义，各个部分单独来看却没有明确含义。
#    施加约束是有代价的。比较这里拟合的两个变体，就能看出代价有多大。
# 3. **这些分量属于模型，并不代表市场本身。** 损失函数只评价预测，趋势图和周期图
#    展示的是在这一目标下，各块为预测作贡献时所能表达的内容。
#    这些分量各有名称，可以单独画出来，这是通用块无法提供的。
#    但不能据此断言，序列本身就是三次多项式趋势与十天周期的叠加。
# 4. **对有趋势的价格水平做标准化，会使待预测的价格落在训练范围之外。**
#    本笔记本开头的测量表明，留出集中每一天的价格都高于网络拟合时见过的最高价。
#    网络需要外推时，只能沿着最后一层恰好学到的斜率延伸。
#    可以像 `03_great_debate` 中的 N-Linear 那样，在每个窗口内做归一化，
#    也可以像本章其余部分类似，直接预测收益率。
#    在本例的设置下，测得的误差更多地反映了实验设置，而非模型架构。
# 5. **每次比较都应纳入一个无参数基准。** 沿用最后观测值的持续性预测几乎没有计算成本。
#    单看误差，很难判断预测好坏；有了这个基准，误差就能为决策提供依据。
#
# **已知局限。** 实验只使用一个序列、一种预测期长度、一次按时间顺序的数据划分和一个随机种子，
# 除逐一比较回看长度与预测期长度的比值外，未搜索其他超参数。傅里叶基固定使用预测窗口内的五个谐波，
# 因此只能表示该窗口能容纳的周期，而股票日度价格也没有明显的周期性可供识别。
# 不同比值的比较结果来自验证集。由于从四个候选值中进行了选择，结果带有乐观偏差。
#
# **下一节**：`03_great_debate` 将这类架构与仅用一个矩阵就能表示的线性基准作比较。
# 这场比较改变了该领域对预测模型的预期。
