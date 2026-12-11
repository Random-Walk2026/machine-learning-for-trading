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
# <a id="a-selective-state-space-model-written-out-step-by-step"></a>
#
# # 逐步实现选择性状态空间模型
#
# **Docker 镜像**：`ml4t-gpu`
#
# `06_tsmixer` 用一个稠密的 $T \times T$ 映射关联窗口里的各天，`04_transformers` 用注意力让每一天与其他每一天建立联系。两者的成本都是 $T^2$，也都放弃了携带一个状态、只遍历序列一次的思路。`01_core_architectures` 测量过后一种思路的代价：每天依赖前一天来更新状态，就无法在各天之间并行计算。
#
# **状态空间模型**重新采用递推，但改变了所携带的状态。其状态大小固定，每步所需的工作量有界，因此一次扫描的总成本是 $O(T)$，LSTM 同样可以做到。*线性*更新进一步提供了可组合性：递推为仿射形式，每步的系数无需知道先前状态就能算出，因此整段递推可组成满足结合律的扫描，在序列上并行执行，而不必在循环中等上一步的输出。**Mamba**（Gu 和 Dao，2023）又加入使其具有竞争力的机制：将输入写入状态、从状态读出输出的矩阵，以及步长本身，均*根据当前步的输入*来计算。模型因而可以在处理过程中决定保留什么，而固定参数的状态空间模型（SSM）做不到这一点。
#
# **学习目标**：
#
# - 从代码中读出离散递推公式，判断哪些项在整段序列上固定，哪些项取决于当前输入。
# - 从“状态可以被要求遗忘什么”的角度，解释选择性相对于固定参数 SSM 增加的能力。
# - 指出本实现相对原论文的简化，并在代码中逐项定位。
# - 与同一窗口上的带惩罚线性映射比较，在受限的训练预算下恰当解读结果。
#
# **书中对应内容**：第 13 章第 13.6 节，其他架构与基础模型。
#
# **本实现的定位。** 这是用纯 PyTorch 编写的教学版选择性 SSM，优先让递推过程易读。它保留了 Mamba 的标志性机制：在第 $t$ 步从输入计算 $B_t$、$C_t$ 和 $\Delta_t$。与参考软件包 `mamba_ssm` 的差异有四项，均可在下文代码中找到：
#
# - 使用 Python 的 `for` 循环依次扫描时间步，而非 CUDA 内核中的并行结合扫描。$O(T)$ 的工作量级相同，但常数因子差约一百倍，这也是下文限制样本数量的原因。
# - $\Delta_t$ 在每个时间步只有一个标量，所有通道共享。`x_proj` 输出 `d_state * 2 + 1` 个值，最后一个是步长；原版 Mamba 为每个通道分别提供步长。
# - 输入的离散化近似为 $\bar B_t \approx \Delta_t B_t$，省略了完整的零阶保持表达式。
# - 未使用论文中置于 SSM 分支之前的逐通道因果卷积。
#
# 应把它当作选择性状态空间思想的示意实现，不能直接视为参考包的等价替代。
#
# **前置条件**：ETF 特征（`case_studies/etfs/`）。

# %%
# 中文说明
# 简化的选择性状态空间模型：用于收益预测的教学版 Mamba 实现。
"""Simplified Selective State Space Model - pedagogical Mamba implementation for return prediction."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from dl_sequences import create_sequences_multi_asset, load_dl_dataset, train_model
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 COLORS 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
D_MODEL = 32
D_STATE = 16
N_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 10
BATCH_SIZE = 128
LR = 1e-3
MAX_TRAIN_SAMPLES = 50_000
MAX_VAL_SAMPLES = 15_000
MAX_TEST_SAMPLES = 15_000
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
# 以交易日总数的固定比例设定分区边界，根据每个样本所对应的日期确定其分区。标签是未来 `LABEL_HORIZON` 个交易日的收益率。每个边界前最后这么多个交易日的样本，其标签都要用到下一分区的数据才能确定，因此予以剔除。输入窗口仍可越过边界回溯，这符合实际，因为模型在决策时可以使用全部历史观测。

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

# %% [markdown]
# <a id="pedagogical-subsampling"></a>
#
# ### 为方便教学进行子采样
#
# 纯 Python 的选择性扫描比生产版 CUDA 内核慢约 100 倍，为使运行时间可接受，把每个分区的样本限制在数千条序列。关键是按**完整日期**取样，而不是直接按行数截断：用 `[-MAX_SAMPLES:]` 直接切片可能从某个日期的一半开始，留下不完整的横截面，进而使该日的 Spearman IC 产生偏差。我们从最近的日期开始，保留总行数不超过上限的那些完整日期。


# %%
def _trim_by_complete_dates(X_arr, y_arr, ts_arr, sym_arr, max_samples):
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


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 计算横截面 IC 的辅助函数
#
# 采用本节统一的逐日秩相关指标，让各架构在同一尺度上比较。
#
# 某天模型若对所有基金预测相同数值，排名全部并列，便无相关性可算，该日 IC 无定义。此时库返回 `NaN`，而 Polars 将 `NaN` 和 null 视为不同值，仅用 `drop_nulls` 会留下前者，只需一个就能使整个均值变成 `NaN`。这里把两者都过滤掉，并在均值旁打印实际使用的日期数。这一点在此尤其重要，因为下面的抽样使参与平均的日期远少于本章其他示例。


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


# 显示文字：训练集：`{len(X_train):,}`，验证集：`{len(X_val):,}`，测试集：`{len(X_test):,}`
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
# 显示文字：在按完整日期抽样前，已于各边界之前剔除 `{LABEL_HORIZON}` 个目标日期：验证集始于 `{train_end_date}`，测试集始于 `{val_end_date}`
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary before complete-date subsampling: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)

# %% [markdown]
# <a id="selective-state-space---what-the-code-computes"></a>
#
# ## 选择性状态空间模型：代码实际算什么
#
# 在每个时间步 $t$，通过零阶保持将连续时间 SSM 离散化，并在隐状态 $h_t$ 上执行取决于输入的递推。在 Mamba 中，矩阵 $B_t$、$C_t$ 及步长 $\Delta_t$ 都是输入 $u_t$ 的函数，这就是**选择性**的来源；$A$ 则是通过学习得到、随时间保持不变的对角矩阵。状态更新和输出如下：
#
# $$h_t = \exp(\Delta_t A)\, h_{t-1} + (\Delta_t B_t)\, u_t$$
# $$y_t = C_t^\top h_t + D \cdot u_t$$
#
# 完整的连续时间形式与零阶保持（ZOH）的推导见第 13.6 节。本笔记本着重讨论 `selective_scan` 实现的离散递推。

# %% [markdown]
# <a id="selective-ssm-block"></a>
#
# ## 选择性 SSM 模块
#
# 分三个部分阅读这个模块：递推本身、构造函数定义的张量形状，以及带门控的前向传播。每一部分都可以单独理解。
#
# > **运行时间提示**：`selective_scan` 使用 Python 的 `for` 循环遍历 `seq_len`，比生产版 Mamba CUDA 内核慢约 100 倍。完整 ETF 数据集可能需要数分钟。这是有意的设计，因为循环能直接展示高效硬件内核所封装的递推机制。


# %% [markdown]
# <a id="selective-scan-recurrence"></a>
#
# ### 选择性扫描的递推
#
# 用纯 Python 实现离散选择性扫描：在每一步，按当前步长 `dt_t` 对 `A` 做零阶保持离散化，再更新隐状态，并经取决于输入的 `C_t` 读出输出。按照 Mamba 论文的做法，输入离散化近似采用 $\bar B_t \approx \Delta_t \cdot B_t$，而非完整的 ZOH 形式。


# %%
def selective_scan(
    log_A: torch.Tensor,
    D: torch.Tensor,
    x_branch: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    # 中文说明
    # 用纯 PyTorch 执行取决于输入的 SSM 递推。
    """Run the input-dependent SSM recurrence in pure PyTorch."""
    A = -torch.exp(log_A)
    batch, seq_len, _ = x_branch.shape
    d_inner, _ = log_A.shape
    state = torch.zeros(batch, d_inner, log_A.shape[1], device=x_branch.device)
    outputs = []
    for t in range(seq_len):
        u_t = x_branch[:, t, :]
        B_t = B[:, t, :]
        C_t = C[:, t, :]
        dt_t = dt[:, t].unsqueeze(-1)
        A_bar = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
        input_term = dt_t.unsqueeze(-1) * B_t.unsqueeze(1) * u_t.unsqueeze(-1)
        state = state * A_bar + input_term
        outputs.append(torch.einsum("bds,bs->bd", state, C_t) + u_t * D)
    return torch.stack(outputs, dim=1)


# %% [markdown]
# <a id="block-parameter-geometry"></a>
#
# ### 模块的参数形状
#
# `in_proj` 将通道数翻倍，同时承载 SSM 分支和门控分支。`x_proj` 从 SSM 分支本身生成随时间变化的 `B_t`、`C_t` 以及 `Δ_t` 的原始值。`log_A` 是可学习的对角参数，在计算指数前取负，以使递推收缩。`D` 则提供从输入到输出的直接跳跃连接。


# %%
class SelectiveSSMBlock(nn.Module):
    # 中文说明
    # Mamba 风格模块：由输入生成 B、C 和 Δ，供 `selective_scan` 使用。
    """Mamba-style block: input-dependent B/C/Δ feeding `selective_scan`."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        d_inner = d_model * expand
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.x_proj = nn.Linear(d_inner, d_state * 2 + 1)
        self.log_A = nn.Parameter(torch.randn(d_inner, d_state) * 0.5)
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x_branch, z = self.in_proj(x).chunk(2, dim=-1)
        x_ssm = self.x_proj(x_branch)
        d_state = self.log_A.shape[1]
        B, C, dt_raw = x_ssm.split([d_state, d_state, 1], dim=-1)
        dt = F.softplus(dt_raw.squeeze(-1) + 1.0)
        y = selective_scan(self.log_A, self.D, x_branch, B, C, dt)
        y = self.out_proj(y * F.silu(z))
        return self.dropout(self.norm(y + residual))


# %% [markdown]
# <a id="mamba-regressor"></a>
#
# ## Mamba 回归模型
#
# 把多个 `SelectiveSSMBlock` 层堆叠起来，前接输入投影，后接读取最后一个时间步的线性预测头。这与 LSTM 以最终隐状态形成预测的方式相近。


# %%
class MambaRegressor(nn.Module):
    # 中文说明
    # 用于回归的 Mamba/SSM：输入投影、SSM 层、线性预测头。
    """Mamba/SSM for regression: input projection, SSM layers, linear head."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 32,
        d_state: int = 16,
        n_layers: int = 2,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Linear(n_features, d_model)

        self.layers = nn.ModuleList(
            [SelectiveSSMBlock(d_model, d_state, expand, dropout) for _ in range(n_layers)]
        )

        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x 的形状：（批大小，序列长度 seq_len，特征数）
        x = self.input_proj(x)

        for layer in self.layers:
            x = layer(x)

        # 取最后一个时间步
        x = x[:, -1, :]
        return self.fc(x).squeeze(-1)


# %%
set_global_seeds(SEED)
model = MambaRegressor(
    n_features=len(FEATURE_COLS),
    d_model=D_MODEL,
    d_state=D_STATE,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
# 显示文字：MambaRegressor 的参数数量：`{n_params:,}`
print(f"MambaRegressor parameters: {n_params:,}")
# 显示文字：架构：`{N_LAYERS}` 个 SSM 层，模型维度 d_model=`{D_MODEL}`，状态维度 d_state=`{D_STATE}`
print(f"Architecture: {N_LAYERS} SSM layers, d_model={D_MODEL}, d_state={D_STATE}")
# 显示文字：输入：（`{LOOKBACK}` 个时间步，`{len(FEATURE_COLS)}` 个特征）
print(f"Input: ({LOOKBACK} timesteps, {len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="train-mamba"></a>
#
# ## 训练 Mamba

# %%
# 显示文字：正在训练 MambaRegressor……
print("Training MambaRegressor...")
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

# %% [markdown]
# <a id="training-convergence"></a>
#
# ### 训练收敛情况
#
# 这两条曲线展示的是早停容忍轮数规则所关心的变化。仅凭训练误差无法区分模型是在学习还是在记忆，因为两者看起来都在进步。当训练曲线继续下降、验证曲线却向上时，就出现了应停止训练的信号。是否在达到轮次上限之前触发了早停，要从图中实际读取。

# %%
fig = go.Figure()
for label, key, color in [
    ("Train", "train_loss", COLORS["blue"]),
    ("Validation", "val_loss", COLORS["amber"]),
]:
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(history[key]) + 1)),
            y=history[key],
            mode="lines+markers",
            name=label,
            line={"color": color},
        )
    )
# 显示文字：各轮次的训练与验证误差
# 显示文字：均方误差
fig.update_layout(
    title="Training and validation error per epoch",
    xaxis_title="Epoch",
    yaxis_title="Mean squared error",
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
    y_pred_batches = []
    for i in range(0, len(X_test), INFER_BATCH_SIZE):
        X_test_t = torch.FloatTensor(X_test[i : i + INFER_BATCH_SIZE]).to(DEVICE)
        y_pred_batches.append(model(X_test_t).cpu().numpy())
    y_pred = np.concatenate(y_pred_batches)

test_mse = np.mean((y_pred - y_test) ** 2)
mamba_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = mamba_ic["ic"]

# 显示文字：Mamba 测试结果：
print("\nMamba Test Results:")
print(f"  MSE: {test_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{test_ic:.4f}`
print(f"  Spearman IC: {test_ic:.4f}", end="")
# 显示文字：（`{mamba_ic['n_total']}` 个测试日期中有 `{mamba_ic['n_defined']}` 个可计算 IC）
print(f"  (defined on {mamba_ic['n_defined']} of {mamba_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline-comparison"></a>
#
# ## 与岭回归基准比较
#
# 把窗口展平为一个向量再拟合带惩罚的线性映射，得到选择性扫描需要超越的基准。
#
# 展平后的设计矩阵有 `LOOKBACK` × `len(FEATURE_COLS)` 列，各列是窗口相互重叠的历史收益，具有强共线性。在这个受限样本上，格拉姆矩阵的条件数约为 $8 \times 10^6$。scikit-learn 的默认求解器会构造并分解该矩阵，从而发出矩阵病态的警告，因此改为显式选择 `svd`。它无需构造正规方程就能计算出相同的岭回归估计量，两种方法的测试 MSE 在四位有效数字上相同。这样就从计算方法上避免了触发警告的原因。
#
# 还应注意，`alpha` 固定为 1，没有调优。这样可使本节各笔记本采用相同的基准，也意味着下图比较的是未经调优的线性映射和训练不足的网络，两者都未发挥其最佳水平。

# %%
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0, solver="svd")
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
# <a id="the-selective-ssm-against-the-linear-baseline"></a>
#
# ## 选择性 SSM 与线性基准的比较
#
# 两幅图回答两个问题。左图考察模型在每一天能否给基金提供有用的排序；右图考察其预测收益水平是否比预测零更接近实际。一个模型在一项上较优、另一项上较差完全可能。之所以同时报告，是因为实际据预测行动时用的是排序，而训练时最小化的是平方误差。
#
# 岭回归使用同一窗口的展平向量，以带惩罚的线性映射直接预测标签。它既没有状态或选择机制，也不知道各列是按时间顺序排列的。在下一段所述的预算内，递推的价值必须体现为相对于此基准的差异。

# %%
model_names = ["Mamba SSM", "Ridge"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"Mamba SSM": COLORS["blue"], "Ridge": COLORS["slate"]}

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
# 显示文字：同一测试分区上选择性 SSM 与岭回归的排序及收益水平预测表现
fig.update_layout(
    title="The selective SSM and ridge on the same test split, ranked and levelled",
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
# <a id="what-the-budget-lets-this-comparison-say"></a>
#
# ## 在这一预算下可以得出什么结论
#
# 两个模型看到的数据相同：子采样在拟合任何一个模型之前完成，所以岭回归与 SSM 用的是完全相同的序列。差异在于拟合方式。岭回归在既定惩罚参数下有闭式解，能完全收敛。SSM 则采用梯度下降和早停，最多训练 `EPOCHS` 轮。样本数之所以一开始就被限制在 `MAX_TRAIN_SAMPLES`，是因为纯 Python 扫描比生产内核慢几个数量级。两者均未进行超参数搜索。
#
# 因此，图中记录的是这两个模型在此预算下的实际结果。最重要的约束是抽样：两者的得分仅基于样本上限容许的最近若干完整日期，未覆盖整个测试期。各 IC 旁打印的覆盖数说明均值用了多少个日期，它只是本节其他笔记本所评估日期的一小部分。解读柱高之前应先看这些计数。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **区分有关计算成本的两个结论。** 固定大小的状态和每步有界的计算量，给出 $O(T)$ 的总工作量。循环网络本来就具有这一点，而注意力需要在每一步查看所有其他位置，失去了这一特性。线性是另一项性质，它带来的是并行能力：更新为仿射形式，各步的系数只依赖当步输入，整个遍历因而可以组合成满足结合律的扫描，不用等待前一步输出。
# 2. **“选择性”表示三个量随输入而变。** 对当前输入应用 `x_proj` 得到 $B_t$、$C_t$ 和 $\Delta_t$，而 $A$ 是为整条序列固定的可学习对角矩阵。S4 等固定参数 SSM 的四个量全部恒定，所以其状态按训练时确定的节奏衰减，输入无法改变这种节奏。
# 3. **$\Delta_t$ 控制遗忘。** 它通过 $\exp(\Delta_t A)$ 进入递推，其中 $A$ 为负，大步长会强烈衰减上一状态，小步长则将其保留。读懂这一行，就能看出模型可以学会遗忘什么。
# 4. **门控提供第二条乘法路径。** `in_proj` 被拆成 SSM 分支和门控分支，SSM 输出在进入输出投影前与 `silu(z)` 相乘。这和 LSTM 门的乘法交互形式类似，但门本身没有递推。
# 5. **比较结果既受架构影响，也受训练预算约束。** 循环实现的扫描迫使我们限制样本数并只训练少量轮次。因此图中只能说明此模型在该预算下的表现，不能据此对选择性 SSM 预测收益的普遍能力下结论。
#
# **已知局限。** 只用一个 ETF 面板、一次时间切分、一种标签期限和一个随机种子；样本量受教学版扫描速度限制。这里只有一种对照基准，而单次切分无法给架构普遍排名。`12_case_study_insights` 才是在多个案例中按前推验证比较这些模型族的地方。确定性 PyTorch 算法与固定的 cuBLAS 工作区，使同一软件和 GPU 上的重复运行可以复现；其他环境的小数末位可能不同。
#
# **下一篇**：`08_cnn_image_encoding` 不再直接使用序列，而是把每个窗口转成图像，再交给图像分类器。
