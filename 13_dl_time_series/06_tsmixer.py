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
# <a id="tsmixer-mixing-one-axis-at-a-time"></a>
#
# # TSMixer：每次沿一个轴混合信息
#
# **Docker 镜像**：`ml4t-gpu`
#
# `04_transformers` 通过注意力让窗口中的一个位置依赖另一个位置，`05_tcn` 则通过膨胀卷积实现这一点。两者都是建立位置之间联系的机制。全连接层本来就可以联系所有输入，因此 TSMixer（Chen 等，2023）提出的问题是：应当沿哪一个轴应用全连接层？
#
# 它的回答是沿两条轴交替处理，从不在同一层内同时混合两轴。**时间混合**层在 `LOOKBACK` 天上应用一个共享线性映射，每个特征都使用同一个映射。**特征混合**层则在每个日期上单独应用一个小型多层感知机（MLP），沿特征轴混合。将两者堆叠，表示就可以依赖两个轴。所需的混合权重数为时间轴上的 $T^2$ 加特征轴上的 $2FH$，如果对展平的窗口使用单个稠密层，则需要 $(TF)^2$。下面会打印模型参数数目，可以核对此项计算。
#
# **学习目标**：
#
# - 理解张量的各轴，解释在 `Linear` 层之前调换维度，会如何改变参与组合的数值。
# - 构建两种混合层，说明各自能表示哪些关系、有哪些限制：时间映射在所有特征间共享，特征 MLP 在所有日期间共享。
# - 解释在没有循环和卷积的层堆叠中，残差连接与前置归一化如何发挥稳定作用。
# - 与同一展平窗口上的带惩罚线性映射比较，以判断这种混合结构是否带来额外收益。
#
# **书中对应内容**：第 13 章第 13.6 节，其他架构与基础模型。
#
# **前置条件**：ETF 特征（`case_studies/etfs/`）。

# %%
# 中文说明
# 构建交替进行时间混合与特征混合的 TSMixer，以预测收益。
"""Build TSMixer with alternating time and feature mixing for return prediction."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import create_sequences_multi_asset, load_dl_dataset, train_model
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
D_MODEL = 32
N_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 30
BATCH_SIZE = 128
LR = 1e-3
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
# 使用 ETF 案例流程中八个固定期限的动量特征。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = [
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "ret_42d",
    "ret_63d",
    "ret_126d",
    "ret_189d",
    "ret_252d",
]
TARGET_COL = mds.label_col

missing_features = sorted(set(FEATURE_COLS) - set(mds.feature_names))
if missing_features:
    raise ValueError(f"Missing required ETF momentum features: {missing_features}")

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
# 以交易日总数的固定比例设定分区边界，根据每个样本所对应的日期确定其分区。标签是 `LABEL_HORIZON` 个交易日的远期收益，每个边界前最后这么多个交易日的样本，其结果要用到下一分区的数据才能确定，因此予以剔除。输入窗口仍可越过边界回溯，这符合实际，因为模型在决策时可以使用全部历史观测。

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
# 显示文字：在每道边界前剔除 `{LABEL_HORIZON}` 个目标日期：验证集始于 `{train_end_date}`，测试集始于 `{val_end_date}`
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 计算横截面 IC 的辅助函数
#
# 按日期计算横截面 Spearman IC 并取平均，与 `01_core_architectures`、`04_transformers` 和 `05_tcn` 使用相同指标，所以本节的架构都以同一种逐日秩相关比较。
#
# 若某天模型对所有基金都给出相同预测，所有排名并列，没有相关性可以计算，因此该日 IC 无定义。此时库返回 `NaN`，Polars 将 `NaN` 和 null 视为不同值；仅用 `drop_nulls` 会保留前者，而单个这样的值就能使整个均值变成 `NaN`。这里两种情况都过滤掉，并在均值旁打印实际参与计算的日期数，使经常产生并列排名的模型清楚可见，避免掩藏在幸存日期的平均值中。


# %%
def cross_sectional_ic_mean(y_true, y_pred, dates, syms):
    # 中文说明
    # 仅在 IC 有定义的日期计算横截面 Spearman IC，并逐日取平均。
    #
    # 返回均值，以及有定义的日期数和全部日期数。同时过滤 null 和 NaN；Polars 的 `drop_nulls` 会保留 NaN。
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
# <a id="tsmixer-architecture"></a>
#
# ## TSMixer 架构
#
# TSMixer 交替使用两种 MLP 模块：
#
# 1. **时间混合**：将张量转置为 `(batch, features, time)`，对每个特征通道应用同一时间投影。
# 2. **特征混合**：沿特征轴应用 MLP，在每个时间步学习变量间的交互关系。
#
# 两者都使用前置归一化和残差连接。这个思路类似于视觉架构 MLP-Mixer，但针对时间序列作了调整。以下模块遵循作者提出的基本 TSMixer 实现，先做一次时间投影，再通过两层特征 MLP。
#
# 时间混合可写作：
#
# $$\mathbf{X}' = \mathbf{X} + \sigma\bigl(W_t \cdot \operatorname{Norm}(\mathbf{X})^\top\bigr)^\top$$
#
# 特征混合形式相似，但不需要转置。


# %%
class TimeMixingMLP(nn.Module):
    # 中文说明
    # 沿时间维度混合信息。
    #
    # 先将输入转置为（批大小，特征数，时间），应用共享时间投影，再转回原形状。
    """Mix information across the time dimension.

    Transposes input to (batch, features, time), applies one shared temporal
    projection, then transposes back.
    """

    def __init__(self, seq_len: int, n_features: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm((seq_len, n_features))
        self.temporal = nn.Linear(seq_len, seq_len)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)，依次表示批大小、特征数、序列长度。
        x = self.relu(self.temporal(x))
        x = x.permute(0, 2, 1)  # (batch, seq_len, features)，依次表示批大小、序列长度、特征数。
        return self.dropout(x) + residual


# %% [markdown]
# <a id="feature-mixing-mlp"></a>
#
# ### 特征混合 MLP
#
# 在每个时间步直接沿特征维度运算，无需转置即可学习不同变量的交互作用。


# %%
class FeatureMixingMLP(nn.Module):
    # 中文说明
    # 沿特征维度混合信息。
    #
    # 在每个时间步沿特征轴应用 MLP，以学习变量之间的交互关系。
    """Mix information across the feature dimension.

    Applies MLP on the feature axis at each timestep, enabling
    cross-variate interaction learning.
    """

    def __init__(self, seq_len: int, n_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm((seq_len, n_features))
        self.fc1 = nn.Linear(n_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.fc2(x))
        return x + residual


# %% [markdown]
# <a id="mixer-block"></a>
#
# ### 混合模块
#
# 将一次时间混合与一次特征混合配成一组，构成 TSMixer 的基本单元。


# %%
class MixerBlock(nn.Module):
    # 中文说明
    # TSMixer 的一个模块：先进行时间混合，再进行特征混合。
    """One block of TSMixer: time-mixing followed by feature-mixing."""

    def __init__(self, seq_len: int, n_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.time_mix = TimeMixingMLP(seq_len, n_features, dropout)
        self.feature_mix = FeatureMixingMLP(seq_len, n_features, hidden_dim, dropout)

    def forward(self, x):
        x = self.time_mix(x)
        x = self.feature_mix(x)
        return x


# %% [markdown]
# <a id="tsmixer-regressor"></a>
#
# ### TSMixer 回归模型
#
# 堆叠多个混合模块，随后应用原论文的时间预测投影，并把输出长度设为一。最后通过一个小型特征适配层，将各特征各自的预测映射为单个横截面收益标签。


# %%
class TSMixerRegressor(nn.Module):
    # 中文说明
    # TSMixer 混合块配上单步时间预测头和输出标量的特征适配层。
    """TSMixer blocks with a one-step temporal head and scalar feature adapter."""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        n_blocks: int = 2,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.blocks = nn.Sequential(
            *[MixerBlock(seq_len, n_features, hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.temporal_head = nn.Linear(seq_len, 1)
        self.feature_head = nn.Linear(n_features, 1)

    def forward(self, x):
        # x 的形状：（批大小，序列长度 seq_len，特征数 n_features）
        x = self.blocks(x)
        x = self.temporal_head(x.permute(0, 2, 1)).squeeze(-1)
        return self.feature_head(x).squeeze(-1)


# %%
set_global_seeds(SEED)
model = TSMixerRegressor(
    seq_len=LOOKBACK,
    n_features=len(FEATURE_COLS),
    n_blocks=N_LAYERS,
    hidden_dim=D_MODEL,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
# 显示文字：TSMixer 参数量：`{n_params:,}`
print(f"TSMixer parameters: {n_params:,}")
# 显示文字：架构：`{N_LAYERS}` 个混合模块，隐藏维度 hidden_dim=`{D_MODEL}`
print(f"Architecture: {N_LAYERS} mixer blocks, hidden_dim={D_MODEL}")
# 显示文字：输入：（`{LOOKBACK}` 个时间步，`{len(FEATURE_COLS)}` 个特征）
print(f"Input: ({LOOKBACK} timesteps, {len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="train-tsmixer"></a>
#
# ## 训练 TSMixer

# %%
# 显示文字：正在训练 TSMixer……
print("Training TSMixer...")
history = train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    EPOCHS,
    LR,
    BATCH_SIZE,
    DEVICE,
    weight_decay=0.01,
)

# %%
epochs_axis = list(range(1, len(history["train_loss"]) + 1))
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=epochs_axis,
        y=history["train_loss"],
        mode="lines+markers",
        name="Train",
        line_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Scatter(
        x=epochs_axis,
        y=history["val_loss"],
        mode="lines+markers",
        name="Validation",
        line_color=COLORS["amber"],
    )
)
# 显示文字：各轮次的训练与验证误差
# 显示文字：均方误差
fig.update_layout(
    title="Training and validation error per epoch",
    xaxis_title="Epoch",
    yaxis_title="Mean squared error",
    height=470,
)
# 显示文字：折线图按训练轮次绘制均方误差，分别显示训练集和验证集曲线。当验证误差达到规定的轮数仍未出现更低值时，训练停止。
show_plotly_with_alt(
    fig,
    "A line chart of mean squared error against epoch, with one line for the training "
    "set and one for the validation set. Training stops when the validation line has "
    "gone the required number of epochs without a new minimum.",
)

# %% [markdown]
# <a id="evaluate-on-test-set"></a>
#
# ## 在测试集上评估

# %%
model.eval()
with torch.no_grad():
    X_test_t = torch.FloatTensor(X_test).to(DEVICE)
    y_pred = model(X_test_t).cpu().numpy()

test_mse = np.mean((y_pred - y_test) ** 2)
mixer_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = mixer_ic["ic"]

# 显示文字：TSMixer 测试结果：
print("\nTSMixer Test Results:")
print(f"  MSE: {test_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{test_ic:.4f}`
print(f"  Spearman IC: {test_ic:.4f}", end="")
# 显示文字：（`{mixer_ic['n_total']}` 个测试日期中有 `{mixer_ic['n_defined']}` 个可计算 IC）
print(f"  (defined on {mixer_ic['n_defined']} of {mixer_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline-comparison"></a>
#
# ## 与岭回归基准比较
#
# 将三维输入展平为二维并拟合岭回归，就得到一个简单的线性基准，可以据此判断 TSMixer 学得的混合是否确实增添了价值。

# %%
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_ridge_pred = ridge.predict(X_test_scaled)

ridge_mse = np.mean((y_ridge_pred - y_test) ** 2)
ridge_ic_result = cross_sectional_ic_mean(y_test, y_ridge_pred, test_dates, test_symbols)
ridge_ic = ridge_ic_result["ic"]
zero_mse = float(np.mean(y_test**2))

# 显示文字：岭回归基准的结果：
print("\nRidge Baseline Results:")
print(f"  MSE: {ridge_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{ridge_ic:.4f}`
print(f"  Spearman IC: {ridge_ic:.4f}", end="")
# 显示文字：（`{ridge_ic_result['n_total']}` 个测试日期中有 `{ridge_ic_result['n_defined']}` 个可计算 IC）
print(f"  (defined on {ridge_ic_result['n_defined']} of {ridge_ic_result['n_total']} test dates)")

# %% [markdown]
# <a id="the-mixer-against-the-linear-baseline"></a>
#
# ## 混合模型与线性基准的比较
#
# 两幅子图分别回答两个问题。左图判断模型能否在每个日期为基金给出有价值的排序，右图判断其收益水平预测是否比预测零更接近实际。两项指标的表现可能一好一差。之所以同时报告，是因为依据预测行动时用的是排序，而拟合预测时最小化的是平方误差。
#
# 真正决定结论的是与岭回归的比较。岭回归接收相同窗口并展平为一个向量，以带惩罚的线性映射直接预测标签：共 $TF$ 个系数，没有隐层表示，也无从知道哪条轴是时间、哪条轴是特征。交替混合结构若有价值，必须在与这个基准的差异中体现出来。

# %%
model_names = ["TSMixer", "Ridge"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"TSMixer": COLORS["blue"], "Ridge": COLORS["slate"]}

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
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=1, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
# 显示文字：同一测试分区上 TSMixer 与岭回归的排序及收益水平预测表现
fig.update_layout(
    title="TSMixer and ridge on the same test split, ranked and levelled",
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
# 左图衡量横截面排序，右图检验两个拟合模型能否在预测零的基础上改善平方误差，两者回答不同问题。这个经过边界清除的单次划分用于演示架构，并不足以确立稳定的模型排名。跨数据集的前推比较见第 13.9 节。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **在 `Linear` 前如何调换维度，决定了哪些数值会被组合。** 两种混合层都使用稠密矩阵，区别仅在于矩阵沿哪条轴作用。由此可以读懂每个块能表示哪些关系。在改用另一种张量布局时，这正是首先要检查的地方。
# 2. **每种混合层都沿不参与混合的轴共享参数。** 一个时间映射服务于所有特征，一个特征 MLP 服务于所有日期。这让混合权重只有 $T^2 + 2FH$，而非在展平窗口上使用稠密层需要的 $(TF)^2$。这也是首先值得质疑的假设，因为它等于认为同一种时间模式对每个特征都重要。
# 3. **残差与前置归一化必不可少。** 没有循环和卷积时，在 60 天的轴上堆叠稠密层，并没有其他机制能够把数值尺度保持在合理范围。所以这里的每个混合层都配有残差和前置归一化。
# 4. **这里的输出头是针对任务的改动。** 原论文预测每个通道，所以 TSMixer 的时间预测头为每个特征输出一个数。本篇的标签是单个横截面收益，因此添加小型特征头，将各特征的输出映射为标量。这是本篇自己做的建模选择，读者应明确这一点。
#
# **已知局限。** 只在一个 ETF 面板上做了一次时间切分，使用单一标签期限、随机种子和模块数量。比较只针对一个基准，而一次数据切分不能对架构作普遍排名。`12_case_study_insights` 才是在多个案例中按前推验证比较这些模型族的地方。那里拟合的 TSMixer 与此处并非同一个架构：使用的是 Darts 的 `TSMixerModel`，先预测未来 21 个日收益并复合为 21 天标签，而不是将一个窗口直接映射为单个横截面收益。采用确定性 PyTorch 算法和固定的 cuBLAS 工作区，使同一软件和 GPU 上的重复执行可以复现结果；换用其他环境时，末尾小数位可能不同。
#
# **下一篇**：`07_mamba_ssm` 重新引入混合和注意力都舍弃了的循环状态，计算成本与序列长度呈线性关系。相比之下，本篇混合器的 `Linear(T, T)` 对每个特征需耗费 $T^2$，注意力本身则需要 $T^2$。
