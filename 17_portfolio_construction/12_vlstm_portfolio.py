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
# <a id="vlstm-variable-selection--lstm-for-end-to-end-portfolio-learning"></a>
#
# # VLSTM：用变量选择与 LSTM 端到端学习组合配置
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本篇用 PyTorch/CUDA 训练，也能在 CPU 上运行，
# > 但训练可能较慢。如需启用 GPU，可运行以下命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 17_portfolio_construction/12_vlstm_portfolio.py
# > ```
#
# 本篇在 LSTM 编码器之前加入时间融合 Transformer（TFT）风格的变量选择模块。
#
# **学习目标**：
# - 构建 TFT 风格的门控残差网络（GRN）和变量选择网络（VSN）
# - 将 VSN 置于 LSTM 之前，组成 VLSTM 编码器
# - 通过 tanh 输出标量信号 $p_{i,t} \in (-1,1)$，并转换为设有波动率目标的多空仓位
# - 用已实现组合收益计算扣除成本的汇总夏普损失，并据以训练
# - 将 VLSTM 与普通 LSTM 基准（`11_dl_portfolio_allocation`）及启发式配置方法比较
#
# **书中对应内容**：第 17 章第 17.8 节“用深度学习构建投资组合”
#
# **先修内容**：`11_dl_portfolio_allocation`

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# VLSTM 配置器：结合 TFT 式变量选择和波动率目标。
"""VLSTM allocator with TFT-style variable selection and volatility targeting."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 0 = full ETF universe.
MAX_SYMBOLS = 0
N_EPOCHS = 200
SEQ_LEN = 63  # 回看约 3 个月，与第 11 本笔记本一致。
D_MODEL = 32  # GRN／VSN 的隐藏维数。
SEED = 42
LSTM_HIDDEN = 64
DROPOUT = 0.0  # 要用两次遍历计算准确的汇总梯度，各分块的重新计算必须具有确定性。
LR = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 32
VOL_TARGET_ANN = 0.15  # 目标年化组合波动率。
VOL_LOOKBACK = 63  # 估计各资产波动率的滚动窗口。
TURNOVER_COST_BPS = 5.0  # 损失函数内计收的单边成本（基点）。
COST_WEIGHT = 1.0  # 缩放损失函数中的换手惩罚。


# %% [markdown]
# <a id="determinism"></a>
#
# ### 确保确定性
#
# 相同代码两次运行，要得到相同权重就必须固定所有随机来源。`set_global_seeds` 覆盖 Python、NumPy 和 Torch；cuDNN 设置及下面的 cuBLAS 工作区变量则约束 GPU 内核，否则内核会参照运行速度选择算法，使不同次结果变化。出于同一原因，将 dropout 设为零：汇总损失在第二遍要重新计算每个分块，随机层会使两遍结果不一致。

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# %% [markdown]
# <a id="2-data-etf-universe"></a>
#
# ## 2. 数据：ETF 资产池
#
# 资产池与 `11_dl_portfolio_allocation` 相同，便于在同一测试期公平比较两种架构。

# %%
US_EQUITY = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY"]
INTERNATIONAL = ["EFA", "EEM", "VEA", "VWO"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "IEF"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY"]
UNIVERSE = [*US_EQUITY, *INTERNATIONAL, *FIXED_INCOME, *ALTERNATIVES, *SECTORS]

if MAX_SYMBOLS > 0:
    UNIVERSE = UNIVERSE[:MAX_SYMBOLS]

# %%
etf_data = load_etfs()
prices = (
    etf_data.filter(pl.col("symbol").is_in(UNIVERSE))
    .select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
prices = prices[[c for c in UNIVERSE if c in prices.columns]]
coverage_threshold = max(1, int(prices.shape[1] * 0.8))
prices = prices.dropna(thresh=coverage_threshold)
prices = prices.ffill()
prices = prices.dropna()
UNIVERSE = list(prices.columns)
N_ASSETS = len(UNIVERSE)

# 显示文字：价格面板：`{prices.shape[0]}` 个日期 × `{N_ASSETS}` 只资产
print(f"Price panel: {prices.shape[0]} dates × {N_ASSETS} assets")
# 显示文字：日期范围：`{prices.index[0]:%Y-%m-%d}` → `{prices.index[-1]:%Y-%m-%d}`
print(f"Date range:  {prices.index[0]:%Y-%m-%d} → {prices.index[-1]:%Y-%m-%d}")

# %% [markdown]
# <a id="3-feature-engineering-and-volatility-estimate"></a>
#
# ## 3. 特征工程与波动率估计
#
# 为与第 11 本笔记本公平比较，输入特征仍为多期限收益和 21 日已实现波动率。波动率目标层另用较长的滚动窗口估计波动率；这个估计进入仓位计算，不作为模型输入特征。

# %%
returns = prices.pct_change(fill_method=None).fillna(0.0)

HORIZONS = [1, 5, 21, 63]
features_list = [(prices / prices.shift(h) - 1.0).fillna(0.0).values for h in HORIZONS]
features_list.append(returns.rolling(21, min_periods=5).std().fillna(0.0).values)
features = np.stack(features_list, axis=-1).astype(np.float32)
N_FEATURES = features.shape[-1]

# 为仓位层估计波动率（用于波动率目标配置）。
vol_estimate_frame = returns.rolling(VOL_LOOKBACK, min_periods=21).std().ffill()
assert not vol_estimate_frame.iloc[SEQ_LEN - 1 : -1].isna().any().any()
vol_estimate = vol_estimate_frame.fillna(0.0).clip(lower=1e-4).values.astype(np.float32)

fwd_returns = returns.shift(-1).fillna(0.0).values.astype(np.float32)

# 显示文字：特征张量：`{features.shape}`（T, N, F）
print(f"Feature tensor: {features.shape} (T, N, F)")
# 显示文字：波动率估计：`{vol_estimate.shape}`
print(f"Vol estimate:   {vol_estimate.shape}")

# %% [markdown]
# <a id="4-train--validation--test-split"></a>
#
# ## 4. 训练、验证和测试切分
#
# 按时间向前以 60/20/20 切分，规则与第 11 本笔记本相同。

# %%
dates = prices.index
n_dates = len(dates)
train_end = int(n_dates * 0.6)
val_end = int(n_dates * 0.8)

# 显示文字：训练：`{dates[0]:%Y-%m-%d}` → `{dates[train_end - 1]:%Y-%m-%d}`（`{train_end}` 天）
print(f"Train: {dates[0]:%Y-%m-%d} → {dates[train_end - 1]:%Y-%m-%d} ({train_end} days)")
# 显示文字：验证：`{dates[train_end]:%Y-%m-%d}` → `{dates[val_end - 1]:%Y-%m-%d}`（`{val_end - train_end}` 天）
print(
    f"Val:   {dates[train_end]:%Y-%m-%d} → {dates[val_end - 1]:%Y-%m-%d} ({val_end - train_end} days)"
)
# 显示文字：测试决策日：`{dates[val_end]:%Y-%m-%d}` → `{dates[-2]:%Y-%m-%d}`（`{n_dates - val_end - 1}` 天）
print(
    f"Test decisions: {dates[val_end]:%Y-%m-%d} → {dates[-2]:%Y-%m-%d} "
    f"({n_dates - val_end - 1} days)"
)
# 显示文字：最后一个收益兑现日：`{dates[-1]:%Y-%m-%d}`（不是决策起点）
print(f"Last realized-return date: {dates[-1]:%Y-%m-%d} (not a decision origin)")

# %% [markdown]
# <a id="5-dataset"></a>
#
# ## 5. 数据集
#
# 每个样本提供一段特征历史，且只包含一个需评估的前瞻收益终点。验证和测试窗口可以回看切分边界前已经可用的特征，但计分用的标签必须完全位于各自的区间内。


# %%
class VLSTMDataset(Dataset):
    # 中文说明
    # 每个窗口包含一段特征历史和一个决策终点。
    """Feature-history windows with one decision endpoint each."""

    def __init__(self, features, fwd_ret, vol_est, start_idx, end_idx, seq_len):
        self.features = features
        self.fwd_ret = fwd_ret
        self.vol_est = vol_est
        self.seq_len = seq_len
        self.indices = np.arange(
            max(start_idx, seq_len - 1),
            min(end_idx, len(features) - 1),
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        sl = slice(t - self.seq_len + 1, t + 1)
        return (
            torch.from_numpy(self.features[sl]),
            torch.from_numpy(self.fwd_ret[t]),
            torch.from_numpy(self.vol_est[t]),
        )


# %% [markdown]
# 建立终点互不重叠的数据集及按时间排序的数据加载器。


# %%
train_ds = VLSTMDataset(features, fwd_returns, vol_estimate, 0, train_end, SEQ_LEN)
val_ds = VLSTMDataset(features, fwd_returns, vol_estimate, train_end, val_end, SEQ_LEN)
test_ds = VLSTMDataset(features, fwd_returns, vol_estimate, val_end, n_dates, SEQ_LEN)

# 显示文字：训练窗口数：`{len(train_ds)}`，验证：`{len(val_ds)}`，测试：`{len(test_ds)}`
print(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
assert dates[train_end - 1] < dates[train_end] <= dates[val_end - 1] < dates[val_end]
assert train_ds.indices[-1] == train_end - 1
assert val_ds.indices[0] == train_end and val_ds.indices[-1] == val_end - 1
assert test_ds.indices[0] == val_end and test_ds.indices[-1] == n_dates - 2
assert len(set(train_ds.indices) & set(val_ds.indices)) == 0
assert len(set(val_ds.indices) & set(test_ds.indices)) == 0

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# %% [markdown]
# <a id="6-gated-residual-network-grn"></a>
#
# ## 6. 门控残差网络（GRN）
#
# 这是 TFT 的基础模块（Lim 等，2021）。GRN 执行非线性变换，用门控线性单元（GLU）控制其输出，并带有残差连接和 LayerNorm：
#
# $$\eta_2 = W_2 \cdot \text{ELU}(W_1 x + b_1) + b_2, \quad \text{GRN}(x) = \text{LayerNorm}(x + \text{GLU}(\eta_2)).$$
#
# GLU 门控让网络能抑制贡献主要是噪声的特征。多数输入的预测能力很弱，这一机制在金融场景尤其重要。


# %%
class GatedResidualNetwork(nn.Module):
    # 中文说明
    # TFT 风格的门控残差网络，跳跃连接可选用投影。
    """TFT-style gated residual network with optional skip projection."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.skip = nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(output_dim, 2 * output_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        h = F.elu(self.dense1(x))
        h = self.dense2(h)
        h = self.dropout(h)
        a, b = self.gate(h).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        return self.norm(skip + gated)


# %% [markdown]
# <a id="7-variable-selection-network-vsn"></a>
#
# ## 7. 变量选择网络（VSN）
#
# 对每个“资产 × 时点”，VSN 先将各标量特征分别送入自身的 GRN，映射为 $d$ 维嵌入；再用展平后的特征向量通过 softmax 计算选择权重，返回这些嵌入的加权和。
#
# $$v_{i,t} = \text{softmax}_f \big(\text{GRN}_{\text{sel}}(x_{i,t})\big), \qquad
# h_{i,t} = \sum_f v_{i,t,f} \cdot \text{GRN}_f(x_{i,t,f}).$$
#
# 这是 VLSTM 有别于普通 LSTM 编码器的核心：模型学习在窗口的每一个时点，应该给哪些输入更多权重。


# %%
class VariableSelectionNetwork(nn.Module):
    # 中文说明
    # 用 TFT 式变量选择对各特征的 GRN 嵌入加权。
    """TFT-style variable selection over per-feature GRN embeddings."""

    def __init__(self, n_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.feature_grns = nn.ModuleList(
            [GatedResidualNetwork(1, d_model, d_model, dropout) for _ in range(n_features)]
        )
        self.selector = GatedResidualNetwork(n_features, d_model, n_features, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x：(B, T, N, F)，每项特征的输入为标量。
        sel_logits = self.selector(x)  # 形状 (B, T, N, F)
        sel_weights = torch.softmax(sel_logits, dim=-1)

        embeddings = []
        for f_idx, grn in enumerate(self.feature_grns):
            e = grn(x[..., f_idx : f_idx + 1])  # 形状 (B, T, N, d_model)
            embeddings.append(e)
        embeddings = torch.stack(embeddings, dim=-2)  # 形状 (B, T, N, F, d_model)

        gated = sel_weights.unsqueeze(-1) * embeddings
        return gated.sum(dim=-2), sel_weights


# %% [markdown]
# <a id="8-vlstm-variable-selection--shared-weight-lstm--scalar-head"></a>
#
# ## 8. VLSTM：变量选择、共享权重 LSTM 与标量输出头
#
# 所有资产都由同一个 LSTM 处理，共享参数，但各有独立状态。这是此类模型的标准做法：架构给出归纳偏置，资产身份只通过其特征序列表现。LSTM 输出最后经过一个 GRN 和线性标量输出头；`tanh` 激活将原始信号限制在 $(-1, 1)$ 内。


# %%
class VLSTM(nn.Module):
    # 中文说明
    # VSN + 各资产共用的 LSTM + 标量信号输出头。
    """VSN + per-asset shared LSTM + scalar signal head."""

    def __init__(
        self,
        n_features: int,
        d_model: int,
        lstm_hidden: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vsn = VariableSelectionNetwork(n_features, d_model, dropout)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.post_grn = GatedResidualNetwork(lstm_hidden, lstm_hidden, lstm_hidden, dropout)
        self.head = nn.Linear(lstm_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 输入张量 x 的形状：(B, T, N, F) → h_vsn：(B, T, N, d_model)
        h_vsn, sel_weights = self.vsn(x)

        b, t, n, d = h_vsn.shape
        # 将 (B*N) 条长度为 T 的序列组成批次，使每只资产独立通过同一个 LSTM。
        seq = h_vsn.permute(0, 2, 1, 3).reshape(b * n, t, d)
        out, _ = self.lstm(seq)
        out = self.post_grn(out)
        signal = torch.tanh(self.head(out)).squeeze(-1)  # 形状 (B*N, T)
        signal = signal.reshape(b, n, t).permute(0, 2, 1).contiguous()  # 形状 (B, T, N)

        return signal, sel_weights


# %%
model = VLSTM(
    n_features=N_FEATURES,
    d_model=D_MODEL,
    lstm_hidden=LSTM_HIDDEN,
    dropout=DROPOUT,
).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
# 显示文字：模型参数量：`{n_params:,}`
print(f"Model parameters: {n_params:,}")


# %% [markdown]
# <a id="9-volatility-targeted-long-short-position-layer"></a>
#
# ## 9. 设定波动率目标的多空仓位层
#
# 通过波动率目标将标量信号 $p_{i,t} \in (-1,1)$ 转换为仓位：
#
# $$w_{i,t} = \frac{\sigma^{\*}}{\sqrt{252} \cdot \hat{\sigma}_{i,t}} \cdot p_{i,t}.$$
#
# 年化目标 $\sigma^{\*}$ 除以单项资产的年化波动率估计 $\sqrt{252} \hat{\sigma}_{i,t}$。这样在信号决定多空倾向之前，先按同样的事前风险标尺缩放各资产名义敞口。组合收益为 N 只资产贡献的平均值；换手成本在计算图内扣除，模型在训练阶段就会面对交易摩擦。


# %%
def vol_scaled_positions(signal: torch.Tensor, vol_est: torch.Tensor) -> torch.Tensor:
    # 中文说明
    # 将位于 (-1, 1) 的终点信号映射为按目标波动率缩放的仓位。
    #
    # 各资产敞口乘以 1/N，使在组合层面加总的各资产贡献对应设定的目标波动率，而非该水平的 sqrt(N) 倍。
    """Map endpoint signals in (-1, 1) to volatility-targeted positions.

    Per-asset exposure is scaled by 1/N so that the book-level sum of per-asset
    contributions has the target volatility level (rather than sqrt(N) times it).
    """
    daily_vol = vol_est.clamp(min=1e-4)
    ann_vol = daily_vol * (252.0**0.5)
    n_assets = signal.shape[-1]
    return (VOL_TARGET_ANN / (ann_vol * n_assets)) * signal


# %% [markdown]
# 将信号转换为组合净收益，并显式计算换手成本。


# %%
def portfolio_returns_and_cost(
    signal: torch.Tensor,
    fwd_ret: torch.Tensor,
    vol_est: torch.Tensor,
    *,
    has_predecessor: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 中文说明
    # 每个决策窗口产生一个净收益终点，按时间连成连续序列。
    """Compute one continuous net-return endpoint per decision window."""
    w = vol_scaled_positions(signal, vol_est)
    if has_predecessor:
        current, previous = w[1:], w[:-1]
        current_returns = fwd_ret[1:]
    else:
        current = w
        previous = torch.cat([torch.zeros_like(w[:1]), w[:-1]], dim=0)
        current_returns = fwd_ret
    gross = (current * current_returns).sum(dim=-1)
    turnover = torch.abs(current - previous).sum(dim=-1)
    cost = turnover * (TURNOVER_COST_BPS / 10_000.0)
    return gross - cost * COST_WEIGHT, turnover


# %% [markdown]
# 汇总所有收益观测，计算训练用的可微夏普比率。


# %%
def pooled_sharpe(
    returns: torch.Tensor, ann_factor: float = 252.0, eps: float = 1e-6
) -> torch.Tensor:
    # 中文说明
    # 可微分的全样本汇总年化夏普比率。
    """Differentiable pooled annualized Sharpe ratio."""
    r = returns.reshape(-1)
    mu = r.mean()
    var = r.var(unbiased=False)
    return (ann_factor**0.5) * mu / torch.sqrt(var + eps)


# %% [markdown]
# <a id="10-training-loop"></a>
#
# ## 10. 训练循环

# %%
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)


# %% [markdown]
# 在每个分块边界重算前一个决策终点，使成本及其梯度在边界处连续，同时避免将整段训练计算图常驻 GPU 显存。


# %%
def prepend_predecessor(dataset, start, x_batch, r_batch, v_batch):
    # 中文说明
    # 在除第一块之外的所有按时间排列的分块前，放入前一终点。
    """Prepend the prior endpoint to every noninitial chronological chunk."""
    if start == 0:
        return x_batch, r_batch, v_batch, False
    x_prev, r_prev, v_prev = dataset[start - 1]
    return (
        torch.cat([x_prev.unsqueeze(0), x_batch]),
        torch.cat([r_prev.unsqueeze(0), r_batch]),
        torch.cat([v_prev.unsqueeze(0), v_batch]),
        True,
    )


# %% [markdown]
# 保留分块之间的时间边界，收集一条连续的终点序列。


# %%
@torch.no_grad()
def collect_endpoint_returns(loader, dataset) -> torch.Tensor:
    # 中文说明
    # 每个决策只返回一次，仅在起始时计收一次初始建仓成本。
    """Return each decision once with one initial entry cost."""
    chunks = []
    start = 0
    for x_batch, r_batch, v_batch in loader:
        x_batch, r_batch, v_batch, has_previous = prepend_predecessor(
            dataset, start, x_batch, r_batch, v_batch
        )
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)
        v_batch = v_batch.to(DEVICE)
        signal, _ = model(x_batch)
        net_r, _ = portfolio_returns_and_cost(
            signal[:, -1, :], r_batch, v_batch, has_predecessor=has_previous
        )
        chunks.append(net_r)
        start += len(net_r)
    return torch.cat(chunks)


# %% [markdown]
# 以汇总夏普比率为目标进行一轮精确梯度训练。第一遍不记录梯度，推导出目标对全体收益的梯度；第二遍分块反向传播，用该精确梯度计算模型参数的梯度。


# %%
def train_one_epoch() -> float:
    model.train()
    reference_returns = collect_endpoint_returns(train_loader, train_ds)
    reference_variable = reference_returns.detach().requires_grad_(True)
    reference_loss = -pooled_sharpe(reference_variable)
    return_gradient = torch.autograd.grad(reference_loss, reference_variable)[0].detach()

    optimizer.zero_grad(set_to_none=True)
    start = 0
    for x_batch, r_batch, v_batch in train_loader:
        x_batch, r_batch, v_batch, has_previous = prepend_predecessor(
            train_ds, start, x_batch, r_batch, v_batch
        )
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)
        v_batch = v_batch.to(DEVICE)
        signal, _ = model(x_batch)
        net_r, _ = portfolio_returns_and_cost(
            signal[:, -1, :], r_batch, v_batch, has_predecessor=has_previous
        )
        stop = start + len(net_r)
        torch.sum(net_r * return_gradient[start:stop]).backward()
        start = stop

    assert start == len(reference_returns)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(pooled_sharpe(reference_returns))


# %% [markdown]
# 在留出的数据加载器上，以禁用梯度的方式评估模型，并返回汇总夏普比率。


# %%
@torch.no_grad()
def evaluate_pooled_sharpe(loader) -> float:
    model.eval()
    dataset = loader.dataset
    return float(pooled_sharpe(collect_endpoint_returns(loader, dataset)))


# %%
train_sharpes: list[float] = []
val_sharpes: list[float] = []
best_val = -float("inf")
best_state: dict | None = None

# 显示文字：计划训练 `{N_EPOCHS}` 轮……
print(f"Training for {N_EPOCHS} epochs...")
for epoch in range(1, N_EPOCHS + 1):
    tr = train_one_epoch()
    scheduler.step()
    va = evaluate_pooled_sharpe(val_loader)
    train_sharpes.append(tr)
    val_sharpes.append(va)

    if va > best_val:
        best_val = va
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 25 == 0 or epoch == 1:
        # 显示文字：第 `{epoch:3d}` 轮 | 训练 SR：`{tr:+.3f}` | 验证 SR：`{va:+.3f}`
        print(f"Epoch {epoch:3d} | Train SR: {tr:+.3f} | Val SR: {va:+.3f}")

if best_state is None:
    raise RuntimeError("Training produced no model state to evaluate.")

# 显示文字：最佳验证夏普比率：`{best_val:.3f}`
print(f"Best validation Sharpe: {best_val:.3f}")

# %% [markdown]
# <a id="11-training-diagnostics"></a>
#
# ## 11. 训练诊断
#
# 损失直接对应经济目标，因此选择模型用验证夏普比率。训练曲线持续上升而验证夏普持平或下降，是此处典型的过拟合迹象。

# %%
fig, ax = plt.subplots(figsize=(10, 5))
# 显示文字：训练
ax.plot(train_sharpes, label="Train", color=COLORS["blue"], alpha=0.8)
# 显示文字：验证
ax.plot(val_sharpes, label="Validation", color=COLORS["amber"], alpha=0.8)
ax.legend()
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_xlabel("Epoch")
# 显示文字：汇总夏普比率
ax.set_ylabel("Pooled Sharpe")
# 显示文字：验证夏普不再提高后，训练曲线仍在上升
ax.set_title("The training curve keeps rising after validation Sharpe stops")
# 显示文字：训练与验证的汇总夏普比率随轮次变化，零处画参照线；验证曲线走平后，训练曲线继续上升。
show_with_alt(
    fig,
    "Training and validation pooled Sharpe against epoch, the training curve continuing to rise after the validation curve flattens, with a reference line at zero.",
)

# %% [markdown]
# <a id="12-out-of-sample-evaluation"></a>
#
# ## 12. 样本外评估
#
# 保持底层数据与测试窗口相同，使夏普比率的任何差别来自配置方法，而不是换了资产池或时段。

# %%
model.load_state_dict(best_state)
model.eval()


# %% [markdown]
# 不计算梯度，收集留出期的信号、收益和波动率估计。


# %%
@torch.no_grad()
def collect_test_arrays():
    sig_last, ret_last, vol_last = [], [], []
    for x_batch, r_batch, v_batch in test_loader:
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)
        v_batch = v_batch.to(DEVICE)
        signal, _ = model(x_batch)
        sig_last.append(signal[:, -1, :].cpu().numpy())
        ret_last.append(r_batch.cpu().numpy())
        vol_last.append(v_batch.cpu().numpy())
    return (
        np.concatenate(sig_last, axis=0),
        np.concatenate(ret_last, axis=0),
        np.concatenate(vol_last, axis=0),
    )


test_signal, test_fwd, test_vol = collect_test_arrays()


# %% [markdown]
# 将已学到的标量信号转为具有波动率目标的持仓权重（与 `vol_scaled_positions` 对应的 NumPy 实现）。


# %%
def positions_from_signal(signal: np.ndarray, vol_est: np.ndarray) -> np.ndarray:
    ann_vol = np.maximum(vol_est, 1e-4) * (252.0**0.5)
    n_assets = signal.shape[-1]
    return (VOL_TARGET_ANN / (ann_vol * n_assets)) * signal


# %% [markdown]
# 根据权重矩阵与前瞻收益计算扣费后的组合收益，对换手收取 `cost_bps`。


# %%
def strategy_returns(weights: np.ndarray, fwd: np.ndarray, cost_bps: float) -> np.ndarray:
    prev = np.vstack([np.zeros_like(weights[:1]), weights[:-1]])
    gross = (weights * fwd).sum(axis=1)
    turnover = np.abs(weights - prev).sum(axis=1)
    cost = turnover * (cost_bps / 10_000.0)
    return gross - cost


# %%
# VLSTM 权重。
vlstm_weights = positions_from_signal(test_signal, test_vol)
vlstm_ret = strategy_returns(vlstm_weights, test_fwd, TURNOVER_COST_BPS)

# 纯多头等权基准（权重合计为 1）。
eq_weights = np.ones_like(test_fwd) / N_ASSETS
eq_ret = strategy_returns(eq_weights, test_fwd, cost_bps=TURNOVER_COST_BPS)

# 纯多头波动率倒数加权基准。
inv_vol = 1.0 / np.maximum(test_vol, 1e-4)
iv_weights = inv_vol / inv_vol.sum(axis=1, keepdims=True)
iv_ret = strategy_returns(iv_weights, test_fwd, cost_bps=TURNOVER_COST_BPS)

# %% [markdown]
# <a id="performance-metrics"></a>
#
# ### 绩效指标


# %%
def metrics(returns: np.ndarray, name: str) -> dict:
    r = pd.Series(returns)
    mu = r.mean() * 252.0
    sigma = r.std() * (252.0**0.5)
    sharpe = mu / (sigma + 1e-8)
    cum = (1 + r).cumprod()
    dd = float((cum / cum.cummax() - 1).min())
    return {
        "Method": name,
        "Ann. Return": f"{mu:.1%}",
        "Ann. Vol": f"{sigma:.1%}",
        "Sharpe": f"{sharpe:+.2f}",
        "Max DD": f"{dd:.1%}",
    }


results = pd.DataFrame(
    [
        metrics(vlstm_ret, "VLSTM (long-short, vol-targeted)"),
        metrics(eq_ret, "Equal Weight"),
        metrics(iv_ret, "Inverse Volatility"),
    ]
)
results


# %% [markdown]
# 用统一年化口径比较留出期的净夏普比率。


# %%
def _sharpe(r):
    return float(pd.Series(r).mean() * 252.0 / (pd.Series(r).std() * (252.0**0.5) + 1e-8))


vlstm_sharpe = _sharpe(vlstm_ret)
ew_sharpe = _sharpe(eq_ret)
iv_sharpe = _sharpe(iv_ret)
# 显示文字：按损失函数中的单边 `{TURNOVER_COST_BPS:.0f}` 个基点成本，计算留出期夏普比率：
print(f"Held-out Sharpe at the {TURNOVER_COST_BPS:.0f} bp one-way cost charged in the loss:")
print(f"  VLSTM              {vlstm_sharpe:+.2f}")
# 显示文字：等权 `{ew_sharpe:+.2f}`
print(f"  Equal weight       {ew_sharpe:+.2f}")
# 显示文字：波动率倒数加权 `{iv_sharpe:+.2f}`
print(f"  Inverse volatility {iv_sharpe:+.2f}")

# %% [markdown]
# <a id="equity-curves"></a>
#
# ### 净值曲线

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for arr, label, color in [
    (vlstm_ret, "VLSTM", COLORS["blue"]),
    (eq_ret, "Equal Weight", COLORS["amber"]),
    (iv_ret, "Inverse Volatility", COLORS["positive"]),
]:
    ax.plot(np.cumprod(1 + arr), label=label, color=color)
# 显示文字：测试窗口序号
ax.set_xlabel("Test Window Index")
# 显示文字：累计收益
ax.set_ylabel("Cumulative Return")
# 显示文字：留出期的增长路径，扣除损失函数中计收的交易成本
ax.set_title("Held-out growth paths, net of the cost charged in the loss")
ax.legend()
# 显示文字：绘制 VLSTM、等权和波动率倒数加权在测试窗口中的三条累计收益曲线，均扣除损失函数中采用的成本。
show_with_alt(
    fig,
    "Three cumulative return paths over the test windows for the VLSTM, equal weight and inverse volatility, net of the cost charged in the loss.",
)

# %% [markdown]
# **交易含义**：如果按训练损失中的成本扣费后，VLSTM 未能同时胜过
# 两种启发式基准，在这个资产池与成本环境中仍无法证明额外的模型复杂度值得。

# %% [markdown]
# <a id="13-signal-and-position-diagnostics"></a>
#
# ## 13. 信号与持仓诊断
#
# 标量信号位于 $(-1, 1)$ 内，波动率目标层将其转换为带正负号的仓位。表现良好的学习型配置器应具备两项特征：（a）信号分布能充分利用 tanh 的整个取值范围，而非塌缩至零；（b）换手反映真实的市场状态变化，而非信号在中性位置附近的高频随机游走。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

signal_at_bounds = float(np.mean(np.abs(test_signal) > 0.9))
axes[0].hist(test_signal.reshape(-1), bins=50, color=COLORS["blue"], alpha=0.8)
# 显示文字：VLSTM 标量信号 $p_{i,t}$
axes[0].set_xlabel("VLSTM scalar signal $p_{i,t}$")
# 显示文字：频数
axes[0].set_ylabel("Frequency")
# 显示文字：模型信号在 tanh 取值范围内的分布
axes[0].set_title("Where the learned signal sits inside the tanh range")

mean_position_change = np.abs(np.diff(vlstm_weights, axis=0)).mean(axis=1)
axes[1].plot(
    mean_position_change,
    color=COLORS["amber"],
    alpha=0.8,
)
# 显示文字：测试窗口序号
axes[1].set_xlabel("Test Window Index")
# 显示文字：仓位绝对变化均值
axes[1].set_ylabel("Mean Abs Position Change")
# 显示文字：仓位变化大多很小，偶尔因调仓出现尖峰
axes[1].set_title("Position changes cluster low with occasional rebalancing spikes")
axes[0].legend(["Signal"], loc="upper right")
axes[1].legend(["Mean abs change"], loc="upper right")

# 显示文字：左图为 VLSTM 标量信号在 tanh 区间内的直方图，右图为各测试窗口的仓位绝对变化均值，大多较低，间或出现尖峰。
show_with_alt(
    fig,
    "Two panels: a histogram of the VLSTM's scalar signal across the tanh range on the left, and the mean absolute position change per test window on the right, low most of the time with occasional spikes.",
)

# %% [markdown]
# 先看左图。`positions_from_signal` 用信号乘以波动率倒数缩放系数，因此信号决定组合实际用了多少敞口。如果分布挤在零附近，意味着网络几乎不愿建仓，结果接近空仓。只有各资产信号相同且非零时，仓位层才可能复现波动率倒数基准。信号离零越远，敞口越大，因此应看网络利用了多大比例的取值范围，不必要求信号触及饱和值。信号约为二分之一时，仓位约为信号达到边界时的一半，两种都属于有效配置。
#
# 组合内各标的的相对大小由这两项共同决定。若信号相同，仓位与各自的波动率成反比；若波动率相同，仓位与信号成正比。
#
# 成本发生在右图所示的仓位变动上，但应注意变动究竟来自什么。仓位等于波动率倒数缩放乘以信号，两项中任何一项变动都会触发调仓。波动率是过去 `VOL_LOOKBACK` 个交易日的滚动标准差，平时可能缓慢漂移，但滚动窗口并非总是平滑：若一个大幅收益进入或离开窗口，估计值会立刻跳变，仓位随之调整。图中的尖峰可能来自网络改变判断，也可能来自波动率突变，单凭此图分不清；需要将两条序列拆开绘制。如果变动长期处在高位，无论哪一项驱动，都说明每天大量换仓，第 15 节将估算成本。

# %% [markdown]
# <a id="14-variable-selection-weights"></a>
#
# ## 14. 变量选择权重
#
# VSN 的额外成本可以换来可解释性。对测试期的选择权重取平均，可看出模型主要依赖哪些输入。

# %%
model.eval()
vsn_weights: list[np.ndarray] = []
with torch.no_grad():
    for x_batch, _, _ in test_loader:
        x_batch = x_batch.to(DEVICE)
        _, sel = model(x_batch)
        vsn_weights.append(sel[:, -1, :, :].cpu().numpy())
vsn_mean = np.concatenate(vsn_weights, axis=0).mean(axis=(0, 1))

feature_names = [f"ret_{h}d" for h in HORIZONS] + ["vol_21d"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(feature_names, vsn_mean, color=COLORS["blue"])
ax.legend(["Average VSN weight"], loc="upper right")
# 显示文字：平均 VSN 权重
ax.set_ylabel("Average VSN weight")
top_feature = int(np.argmax(vsn_mean))
# 显示文字：平均选择权重最大的是 `{feature_names[top_feature]}`，为 `{vsn_mean[top_feature]:.1%}`；均匀选择的参照为 `{1 / len(feature_names):.1%}`。
print(
    f"Largest average selection weight: {feature_names[top_feature]} at "
    f"{vsn_mean[top_feature]:.1%}, against {1 / len(feature_names):.1%} under uniform selection."
)
# 显示文字：各输入特征的平均变量选择权重
ax.set_title("Average variable-selection weight per input feature")
ax.set_ylim(0, max(vsn_mean.max() * 1.2, 1.0 / len(feature_names) * 2))
# 显示文字：五个输入特征各用一根柱表示平均选择权重，并与按特征数得到的均匀权重比较。
show_with_alt(
    fig,
    "Bars of the average variable-selection weight for each of the five input features, against a uniform reference implied by the feature count.",
)

# %% [markdown]
# **观察结果**：若 VSN 权重集中，说明模型缩小了实际使用的
# 特征集；若接近均匀，相对普通编码器，变量选择可能没起多大作用。这也可用来判断在当前资产池中引入该模块是否值得。

# %% [markdown]
# <a id="15-cost-sensitivity"></a>
#
# ## 15. 成本敏感性
#
# 训练损失已经扣除单边 5 个基点的换手成本。此处固定留出期已生成的权重，事后改变成本假设，检验各配置方法的夏普比率会以多快速度下降。

# %%
cost_grid = [0, 5, 10, 20, 50]
cost_rows = []
for cost_bps in cost_grid:
    row = {"One-way cost (bps)": cost_bps}
    for name, w, fwd in [
        ("VLSTM", vlstm_weights, test_fwd),
        ("Equal Weight", eq_weights, test_fwd),
        ("Inverse Vol", iv_weights, test_fwd),
    ]:
        r = strategy_returns(w, fwd, cost_bps=cost_bps)
        row[name] = _sharpe(r)
    cost_rows.append(row)

cost_df = pd.DataFrame(cost_rows).set_index("One-way cost (bps)")
cost_df.round(2)

# %% [markdown]
# **交易含义**：成本网格仅列出本笔记本实际计算过的成本假设所对应的结果。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 输出包括一张留出绩效表、一张成本网格，以及两项关于网络实际学到了什么的诊断。
#
# 绩效表在与 `11_dl_portfolio_allocation` 相同的资产池和测试窗口内，将 VLSTM 与等权、波动率倒数配置比较。两个原因使两本笔记本的夏普列不能直接对照：`11` 报告不扣费的毛收益，本篇则均扣除训练损失所设的单边费用，使用下方成本网格的零成本行可以消除这一差别。其次，两个波动率倒数基准的估计窗口不同，前者为 21 个交易日，本篇为 `VOL_LOOKBACK` 个交易日。因此即使成本为零，两者持有的也不是相同组合。
#
# 先看成本网格，再看绩效表。网格以相同的既有权重在五个成本水平上重算各配置方法的夏普比率，让人看清优势有多少来自配置本身、有多少取决于成本假设。如果名次在 0 与 20 个基点之间变化，只能说明某一成本水平下存在优势。
#
# 信号直方图和选择权重条形图描述网络做了什么，而非得分多高。如果信号始终徘徊于零附近、选择权重又近乎均匀，说明本篇增加的两个机制都没有被充分利用，不管夏普列显示什么。

# %% [markdown]
# <a id="16-key-takeaways"></a>
#
# ## 16. 要点回顾
#
# 1. **变量选择是架构上的创新。** VSN 通过软门控对各特征的 TFT 风格 GRN 嵌入进行加权，使 LSTM 接收去噪后的表示，而非直接接收堆叠的原始特征。
# 2. **组合层与编码器同样重要。** 本篇评估的组合层完成“标量信号 → 以波动率为目标的多空持仓权重”这一转换。
# 3. **换手成本已计入训练损失。** 模型在训练时就根据扣除成本后的收益进行优化，而非等到评估时才扣费。本篇并未检验，与仅在评估时扣费相比，将成本计入训练损失能否取得更高的实际净夏普比率。
# 4. **VLSTM 是在普通 LSTM 基础上加入变量选择的扩展。** 要与其他架构比较，需要在相同条件下分别实现并评估这些架构。
#
# **下一篇**：`13_deepm_regime_robust` 将在此基础上引入考虑市场状态的结构。
#
# **书中对应内容**：第 17.8 节将本实现与相关的组合编码器一并讨论。
