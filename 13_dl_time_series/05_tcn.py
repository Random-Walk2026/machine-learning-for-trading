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
# <a id="temporal-convolutional-network"></a>
#
# # 时间卷积网络
#
# **Docker 镜像**：`ml4t-gpu`
#
# `01_core_architectures` 测量了逐日遍历窗口的代价，`04_transformers` 则用注意力来应对。本篇走第三条路：卷积。它像全连接网络一样能并行读取整个窗口，同时保留各天的排列顺序。
#
# 将普通卷积用于预测会遇到两个问题。第一，滤波器从每个位置向两个方向读取，因此第 $t$ 天的输出会混入 $t$ 之后的日期。第二，每层能看到的范围只有滤波器那么宽，要覆盖六十天就需要很宽的滤波器或很多层。**时间卷积网络**同时解决两者。其卷积具有*因果性*：第 $t$ 天的输出仅由截至 $t$ 的信息决定，不使用更晚的数据，因此每个位置都能合法地作为其当日预测。它还让滤波器所读取位置之间的间距逐层翻倍，这称为*膨胀*，使覆盖范围随深度按几何级数增长。
#
# **学习目标**：
#
# - 构建因果卷积，实际检查每个输出能看到哪些输入，验证类名里的“因果”是否名副其实。
# - 堆叠膨胀卷积块，使感受野（单个输出所依赖的输入范围）覆盖整个窗口，实际计算而非假定覆盖范围。
# - 解释在如此深的网络中残差连接起什么作用，以及卷积块为什么归一化权重而不是激活值。
# - 与同一窗口上的带惩罚线性映射比较，判断卷积结构究竟有没有带来收益。
#
# **书中对应内容**：第 13 章第 13.6 节，其他架构与基础模型。
#
# **前置条件**：`04_transformers`；来自 `case_studies/etfs/` 的 ETF 特征。

# %%
# 中文说明
# 构建采用膨胀因果卷积的时间卷积网络（TCN），用于预测收益。
"""Build a TCN with dilated causal convolutions for return prediction."""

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
from torch.nn.utils.parametrizations import weight_norm

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
EPOCHS = 30
LOOKBACK = 60
BATCH_SIZE = 128
N_CHANNELS = 32
KERNEL_SIZE = 3
DROPOUT = 0.1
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
# <a id="the-data"></a>
#
# ## 数据
#
# 使用与 `04_transformers` 相同的 ETF 案例面板。每只基金在每个日期有八个历史收益特征，标签为未来 21 天的收益。正因为本章的架构笔记本保持数据不变，结果才有相互参照的基础，`12_case_study_insights` 也才能汇总它们。
#
# 拟合前，先打印面板中每日覆盖的标的数量。评分指标是在每个日期当时已有的基金之间计算的，而基金会陆续发行，数量也随之改变。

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
# 以交易日总数的固定比例设定分区边界，根据每个样本所对应的日期确定其分区。标签是 `LABEL_HORIZON` 天远期收益，边界前最后这么多个交易日的样本都要用到下一分区的数据才能确定标签，因此予以剔除。输入窗口仍可越过边界回溯，这符合实际，因为模型在决策时可以使用全部历史观测。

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
# 按日期计算横截面 Spearman 秩 IC 并取平均。TCN 的评估着重于跨资产排名，而非将所有样本混合后计算点预测误差。因此，与 `01_core_architectures` 和 `04_transformers` 相同，比较时采用能够区分日期与实体的指标。
#
# 若某一天模型对各基金的预测值全部相同，所有名次都并列，便没有可以计算相关性的排序，该日的 IC 也没有定义。库在这种情况下返回 `NaN`，而 Polars 将 `NaN` 和 null 当作不同的值，单用 `drop_nulls` 会保留前者，一个这样的值就会使整个均值变为 `NaN`。这里两种都过滤，并在均值旁打印实际参与计算的日期数，让读者看出哪些模型经常预测并列，避免这一现象被幸存日期的平均值掩盖。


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
# > **说明**：固定的 60/20/20 划分是教学上的简化。预留 21 天间隔可以防止相邻分区的远期标签窗口重叠，但估计生产部署表现仍需要第 6 章介绍的扩展窗口前推验证。

# %% [markdown]
# <a id="tcn-architecture"></a>
#
# ## TCN 架构
#
# TCN 堆叠多个因果卷积块，并按指数增大膨胀因子。各块均采用：
#
# 1. **因果填充**：在两端各填充 $(k-1)d$，再剪去右侧多出的部分，等效于只在左侧填充。位置 $t$ 的输出因此只依赖截至 $t$ 的输入，同时序列长度不变。
# 2. **膨胀卷积**：膨胀因子取 1、2、4、8，使感受野呈指数增长。
# 3. **残差连接**：使更深的网络也能进行训练。
# 4. **权重归一化和按通道丢弃**：与参考 TCN 残差块保持一致，同时避免在批内样本之间混合信息。
#
# 感受野按下式增长：
#
# $$R = 1 + \sum_{i=0}^{L-1} 2 \cdot (k-1) \cdot d_i$$
#
# 其中 $k$ 是卷积核大小，$d_i = 2^i$ 是第 $i$ 层的膨胀因子，$L$ 是层数。


# %%
class CausalConv1d(nn.Module):
    # 中文说明
    # 一维卷积在时刻 t 的输出仅取决于时刻 <= t 的输入。
    #
    # ``nn.Conv1d`` 在两端都填充，因此要剪去右端多出的部分。结果等同于只在左侧填充，同时保持序列长度不变。
    """1D convolution whose output at time t depends only on inputs at times <= t.

    ``nn.Conv1d`` pads both ends, so the right-hand overhang is dropped; the result
    is identical to padding only on the left, and the sequence keeps its length.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.causal_padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=self.causal_padding,
                dilation=dilation,
            )
        )

    def forward(self, x):
        out = self.conv(x)
        # 剪去右端部分以保证因果性
        if self.causal_padding > 0:
            out = out[:, :, : -self.causal_padding]
        return out


# %% [markdown]
# <a id="tcn-block"></a>
#
# ### TCN 卷积块
#
# 每个块沿用 Bai、Kolter 和 Koltun（2018）的设计，包含两个经权重归一化的因果卷积、ReLU 激活、按通道的 dropout 和一条残差连接。必要时使用 1x1 卷积对齐通道维度。


# %%
class TCNBlock(nn.Module):
    # 中文说明
    # 含两个膨胀因果卷积的残差块。
    """Residual block with two dilated causal convolutions."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout1d(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        res = self.residual(x)
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.dropout(self.relu(self.conv2(out)))
        return self.relu(out + res)


# %% [markdown]
# <a id="full-tcn-regressor"></a>
#
# ### 完整的 TCN 回归模型
#
# 以 [1, 2, 4, 8] 的膨胀因子堆叠卷积块，再对最后的因果状态应用线性预测头。最后的状态可利用完整感受野；若把中间状态一并平均，则会混入实际历史范围较短的状态。


# %%
class TCNRegressor(nn.Module):
    # 中文说明
    # 用于回归的时间卷积网络。
    #
    # 架构：输入 → [CausalConv(d=2^i) + ReLU + Dropout] × 4
    #       → 最后一个因果状态 → 线性层 → 标量输出。
    """Temporal Convolutional Network for regression.

    Architecture: Input -> [CausalConv(d=2^i) + ReLU + Dropout] x 4
                  -> final causal state -> Linear -> scalar output.
    """

    def __init__(
        self,
        n_features: int,
        n_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.1,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ):
        super().__init__()
        blocks = []
        for i, d in enumerate(dilations):
            in_ch = n_features if i == 0 else n_channels
            blocks.append(TCNBlock(in_ch, n_channels, kernel_size, d, dropout))

        self.tcn = nn.Sequential(*blocks)
        self.fc = nn.Linear(n_channels, 1)

    def forward(self, x):
        # 输入 x：（批大小，序列长度 seq_len，特征数 n_features）→ 转置为（批大小，n_features，seq_len）
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        x = x[:, :, -1]  # 最后的因果状态：（批大小，通道数 n_channels）
        return self.fc(x).squeeze(-1)  # （批大小，）


# %%
# 计算感受野
dilations = (1, 2, 4, 8)
receptive_field = 1 + sum(2 * (KERNEL_SIZE - 1) * d for d in dilations)
# 显示文字：TCN 感受野：`{receptive_field}` 个时间步
print(f"TCN receptive field: {receptive_field} timesteps")
# 显示文字：回看窗口：`{LOOKBACK}` 个时间步
print(f"Lookback window: {LOOKBACK} timesteps")
if receptive_field >= LOOKBACK:
    # 显示文字：感受野覆盖整个回看窗口
    print("Receptive field covers the full lookback window")

# %% [markdown]
# <a id="train-the-tcn"></a>
#
# ## 训练 TCN

# %%
set_global_seeds(SEED)
model = TCNRegressor(
    n_features=len(FEATURE_COLS),
    n_channels=N_CHANNELS,
    kernel_size=KERNEL_SIZE,
    dropout=DROPOUT,
    dilations=dilations,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
# 显示文字：TCN 参数量：`{n_params:,}`
print(f"TCN parameters: {n_params:,}")
# 显示文字：架构：4 个卷积块（膨胀因子=`{list(dilations)}`），`{N_CHANNELS}` 个通道，卷积核大小=`{KERNEL_SIZE}`
print(
    f"Architecture: 4 blocks (dilations={list(dilations)}), {N_CHANNELS} channels, kernel={KERNEL_SIZE}"
)

history = train_model(model, X_train, y_train, X_val, y_val, EPOCHS, LR, BATCH_SIZE, DEVICE)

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
# 显示文字：两条曲线分别展示时间卷积网络的训练与验证均方误差随训练轮次的变化。曲线在触发早停、终止训练时结束。
show_plotly_with_alt(
    fig,
    "Two lines plotting the temporal convolutional network's training and validation "
    "mean squared error against epoch. The lines stop where early stopping halted "
    "training.",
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
tcn_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = tcn_ic["ic"]

# 显示文字：TCN 测试结果：
print("\nTCN Test Results:")
print(f"  MSE: {test_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{test_ic:.4f}`
print(f"  Spearman IC: {test_ic:.4f}", end="")
# 显示文字：（`{tcn_ic['n_total']}` 个测试日期中有 `{tcn_ic['n_defined']}` 个可计算 IC）
print(f"  (defined on {tcn_ic['n_defined']} of {tcn_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline-comparison"></a>
#
# ## 与岭回归基准比较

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
# <a id="the-convolutional-network-against-the-linear-baseline"></a>
#
# ## 卷积网络与线性基准的比较
#
# 两幅图回答两个问题。左图判断模型能否在每个日期给基金提供有用的排序，右图判断模型预测的收益水平是否比预测零更接近实际。模型可能一项更好、另一项更差。两项都报告，是因为实际按预测行动时用的是排名，而拟合模型时最小化的是平方误差。
#
# 有意义的对照是岭回归。它将同一个窗口展平为一个向量，再拟合带惩罚项的线性映射。它既不约束因果性，也没有膨胀机制，甚至不知道各列按时间先后排列。膨胀因果结构究竟值不值得采用，必须看它与这一基准之间的差异。

# %%
model_names = ["TCN", "Ridge"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"TCN": COLORS["blue"], "Ridge": COLORS["slate"]}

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
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="bottom right",
    row=1,
    col=2,
)
# 显示文字：将卷积网络与带惩罚项的线性映射比较
fig.update_layout(
    title="The convolutional network against a penalised linear map",
    height=480,
)
# 显示文字：每日 Spearman 秩 IC 的均值
fig.update_yaxes(title_text="Mean daily Spearman IC", row=1, col=1)
# 显示文字：相对于零值预测的测试 MSE
fig.update_yaxes(title_text="Test MSE relative to the zero forecast", row=1, col=2)
# 显示文字：两幅柱形图都比较时间卷积网络与岭回归基准。左图显示各自每日横截面秩相关的平均值，实线标记零值；右图展示各自测试均方误差为零值预测均方误差的多少倍，点线标记一倍。
show_plotly_with_alt(
    fig,
    "Two bar charts comparing the temporal convolutional network with the ridge "
    "baseline. The left gives each one's mean daily cross-sectional rank correlation "
    "against a line at zero; the right gives its test mean squared error as a multiple "
    "of the zero forecast's, against a dotted line at one.",
)

# %% [markdown]
# 左图衡量横截面排序，右图检验两个拟合模型能否在预测零的基础上改善平方误差，两者回答不同问题。这个经过边界清除的单次划分用于演示架构，并不足以确立稳定的模型排名。跨数据集的前推比较见第 13.9 节。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **因果性来自裁剪，而且可以验证。** `nn.Conv1d` 在两端都填充，须舍弃末尾 $(k-1)d$ 个输出，第 $t$ 天的输出才只依赖截至 $t$ 的历史信息。可以对输入求某一输出位置的导数来核实，不必相信参数名。避免预测目标进入输入，靠的是窗口设计：窗口中的每一天都在目标日期之前，预测头只读取最后一个位置。因果性所保证的是每个中间位置都能对应其自身日期的预测，而本笔记本仅使用最后一个位置。
# 2. **膨胀因子逐层翻倍，能以几何速度扩大覆盖范围。** 将膨胀因子逐层翻倍的卷积块堆叠起来，感受野会像 $2^{\text{layers}}$ 一样增长，因此只需四个块即可覆盖整个窗口。具体计算在上方直接打印，以便 `KERNEL_SIZE` 或膨胀设置更改时，结果也随之更新。
# 3. **可以完全并行化**：与 LSTM 不同，训练和推理时都可以同时处理所有时间步。
# 4. **感受野固定**：最长回看范围在设计时就由膨胀因子的安排确定；注意力机制则可以动态适应。
# 5. **参考架构的细节很重要**：权重归一化、按通道的 dropout 以及最后的因果状态，共同保留了 TCN 卷积块所期望的归纳偏置，又不混合批内统计量。
#
# **已知局限。** 这里只有一个 ETF 面板、一次时间切分、一种标签期限、一个随机种子和一种膨胀设置。感受野是为覆盖整个窗口而设计的，并未通过搜索选择。比较只针对一个基准，单次划分不能给架构作出普遍排名。`12_case_study_insights` 才是在各案例中用前推验证比较这些模型族的地方。那里拟合的 TCN 卷积块与本篇不同：每次卷积后都做批归一化，使用普通 dropout，并对整个窗口求平均，而非使用最后的因果状态（`case_studies/config/tcn/tcn.py`）。使用相同软件和 GPU 可重复得到相同的结果，换用其他环境时，末尾的小数位可能不同。
#
# **下一篇**：`06_tsmixer` 连卷积也舍弃，只用依次沿不同轴应用的全连接层来利用同样的结构。
