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
# <a id="deep-learning-for-portfolio-optimization"></a>
#
# # 用深度学习优化投资组合
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本篇用 PyTorch/CUDA 训练模型，也可以在 CPU 上运行，
# > 但训练可能非常慢。如需启用 GPU，可运行以下命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 17_portfolio_construction/11_dl_portfolio_allocation.py
# > ```
#
#
# 本篇依据 Zhang、Zohren 和 Roberts（2020）实现端到端组合配置：神经网络直接最大化组合夏普比率，省去先预测、再优化的中间步骤。
#
# **学习目标**：
# - 构建通过 softmax 输出资产权重的 LSTM 组合网络
# - 实现可微分的夏普比率损失函数
# - 在滚动窗口上训练，进行样本外评估
# - 与等权及波动率倒数加权基准比较
# - 评估学习得到的配置方法对成本的敏感性
#
# **书中对应内容**：第 17 章第 17.8 节“用深度学习构建投资组合”
#
# **先修内容**：`02_mean_variance_optimization`、`09_allocator_comparison`

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 用深度学习优化组合：训练通过可微目标最大化夏普比率的神经网络配置器。
"""Deep Learning for Portfolio Optimization - train a differentiable Sharpe-maximizing neural network allocator."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 生产配置默认值；在持续集成测试中由 Papermill 覆盖
MAX_SYMBOLS = 0  # 0 = all (uses full ETF universe below)
N_EPOCHS = 200
SEQ_LEN = 63  # 约回看 3 个月
HIDDEN_DIM = 64
SEED = 42

# %% [markdown]
# 对满仓组合，单边换手等于各项权重绝对变化之和的一半。若将一项持仓全部卖出并全额购入另一项，权重绝对变动之和为二，但资产只重新配置了一次。


# %%
def one_way_turnover(delta):
    return 0.5 * np.abs(delta).sum(axis=-1)


# %% [markdown]
# <a id="determinism"></a>
#
# ### 确保结果可复现
#
# 在相同数据上两次训练要得到相同权重，必须固定所有随机来源。`set_global_seeds` 覆盖 Python、NumPy 和 Torch；下方两项 cuDNN 设置和 cuBLAS 工作区变量则约束 GPU 内核。否则，内核会按运行计时选择算法，导致结果随运行变化。

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # 确定性 cuBLAS 运算所需
os.environ["PYTHONHASHSEED"] = str(SEED)

# %% [markdown]
# <a id="2-data-etf-universe"></a>
#
# ## 2. 数据：ETF 资产池
#
# 与 `09_allocator_comparison` 的 36 只 ETF 方案不同，本篇使用更适合深度学习训练的小型 ETF 子集，经过下方数据覆盖筛选后保留 29 只。缩小横截面可控制 LSTM 参数量，使单张 GPU 足以完成训练，同时仍覆盖股票、固定收益、行业轮动和另类资产。

# %%
US_EQUITY = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY"]
INTERNATIONAL = ["EFA", "EEM", "VEA", "VWO"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "IEF"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY"]
UNIVERSE = [*US_EQUITY, *INTERNATIONAL, *FIXED_INCOME, *ALTERNATIVES, *SECTORS]

if MAX_SYMBOLS > 0:
    UNIVERSE = UNIVERSE[:MAX_SYMBOLS]

N_ASSETS = len(UNIVERSE)
# 显示文字：资产池：`{N_ASSETS}` 只 ETF
print(f"Universe: {N_ASSETS} ETFs")

# %% [markdown]
# <a id="load-the-price-panel"></a>
#
# ### 载入价格面板
#
# 数据读写边界使用 Polars，随后切换至 pandas，以便执行后文的滚动特征工程及 PyTorch 张量组装。

# %%
etf_data = load_etfs()
etf_filtered = etf_data.filter(pl.col("symbol").is_in(UNIVERSE))

prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
prices = prices[[c for c in UNIVERSE if c in prices.columns]]

# 删除大多数资产尚未出现的早期日期，再向前填充小缺口
coverage_threshold = max(1, int(prices.shape[1] * 0.8))
prices = prices.dropna(thresh=coverage_threshold)
prices = prices.ffill()
prices = prices.dropna()
N_ASSETS = prices.shape[1]
UNIVERSE = list(prices.columns)

# 显示文字：价格面板：`{prices.shape[0]}` 个日期 × `{prices.shape[1]}` 只资产
print(f"Price panel: {prices.shape[0]} dates × {prices.shape[1]} assets")
# 显示文字：日期范围：`{prices.index[0]:%Y-%m-%d}` 至 `{prices.index[-1]:%Y-%m-%d}`
print(f"Date range: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")

# %% [markdown]
# **解读**：覆盖筛选使网络在一组共同可投资的
# 标的上运行，避免较晚上市的 ETF 造成虚假的权重变化。

# %% [markdown]
# <a id="3-feature-engineering"></a>
#
# ## 3. 特征工程
#
# 使用简单特征：不同期限的对数收益与滚动波动率。Zhang 和 Zohren 的重要思路是，网络能够直接从原始收益特征学习组合配置，不必先预测 alpha。

# %%
returns = prices.pct_change().fillna(0.0)

# 多期限收益（1 日、5 日、21 日、63 日）
HORIZONS = [1, 5, 21, 63]
features_list = []
for h in HORIZONS:
    feat = prices / prices.shift(h) - 1.0
    feat = feat.fillna(0.0)
    features_list.append(feat.values)

# 滚动波动率（21 日）
vol_21 = returns.rolling(21, min_periods=5).std().fillna(0.0)
features_list.append(vol_21.values)

# 堆叠为 (T, N, F)
features = np.stack(features_list, axis=-1).astype(np.float32)
N_FEATURES = features.shape[-1]

# 显示文字：特征张量：`{features.shape}`（T=`{features.shape[0]}`，N=`{features.shape[1]}`，F=`{features.shape[2]}`）
print(
    f"Feature tensor: {features.shape} (T={features.shape[0]}, N={features.shape[1]}, F={features.shape[2]})"
)

# %% [markdown]
# <a id="4-trainvalidationtest-split"></a>
#
# ## 4. 训练、验证和测试切分
#
# 按时间向前：用最初一段训练，依据验证集选择最佳轮次，最后在此前未见的末段测试。

# %%
dates = prices.index
n_dates = len(dates)

# 60% 训练，20% 验证，20% 测试
train_end = int(n_dates * 0.6)
val_end = int(n_dates * 0.8)

# 显示文字：训练：`{dates[0]:%Y-%m-%d}` 至 `{dates[train_end - 1]:%Y-%m-%d}`（`{train_end}` 天）
print(f"Train: {dates[0]:%Y-%m-%d} to {dates[train_end - 1]:%Y-%m-%d} ({train_end} days)")
# 显示文字：验证：`{dates[train_end]:%Y-%m-%d}` 至 `{dates[val_end - 1]:%Y-%m-%d}`（`{val_end - train_end}` 天）
print(
    f"Val:   {dates[train_end]:%Y-%m-%d} to {dates[val_end - 1]:%Y-%m-%d} ({val_end - train_end} days)"
)
# 显示文字：测试决策日：`{dates[val_end]:%Y-%m-%d}` 至 `{dates[-2]:%Y-%m-%d}`（`{n_dates - val_end - 1}` 天）
print(
    f"Test decision dates: {dates[val_end]:%Y-%m-%d} to {dates[-2]:%Y-%m-%d} ({n_dates - val_end - 1} days)"
)
# 显示文字：最后一个收益兑现日：`{dates[-1]:%Y-%m-%d}`（不作为决策起点）
print(f"Last realized-return date: {dates[-1]:%Y-%m-%d} (not a decision origin)")

# %% [markdown]
# **解读**：该切分严格遵守向前验证。拟合模型和选择训练轮次时，
# 测试期始终未被使用。

# %% [markdown]
# <a id="5-dataset-and-dataloader"></a>
#
# ## 5. 数据集与 DataLoader
#
# 使用长度为 `SEQ_LEN` 的滑动窗口。每个窗口提供特征和前瞻收益，用于计算损失。

# %%
fwd_returns = returns.shift(-1).fillna(0.0).values.astype(np.float32)


class PortfolioDataset(Dataset):
    # 中文说明
    # 用于组合优化的滑动窗口数据集。
    """Sliding window dataset for portfolio optimization."""

    def __init__(self, features, fwd_returns, start_idx, end_idx, seq_len):
        self.features = features
        self.fwd_returns = fwd_returns
        self.seq_len = seq_len
        # 有效起点：须有 seq_len 天历史，再加 1 天以取得前瞻收益
        self.indices = np.arange(
            max(start_idx, seq_len - 1),
            min(end_idx, len(features) - 1),
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        x = self.features[t - self.seq_len + 1 : t + 1]  # 形状 (L, N, F)
        r = self.fwd_returns[t - self.seq_len + 1 : t + 1]  # 形状 (L, N)
        return torch.from_numpy(x), torch.from_numpy(r)


train_ds = PortfolioDataset(features, fwd_returns, 0, train_end, SEQ_LEN)
val_ds = PortfolioDataset(features, fwd_returns, train_end, val_end, SEQ_LEN)
test_ds = PortfolioDataset(features, fwd_returns, val_end, n_dates, SEQ_LEN)

# 显示文字：训练窗口数：`{len(train_ds)}`，验证：`{len(val_ds)}`，测试：`{len(test_ds)}`
print(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
assert train_ds.indices[-1] == train_end - 1
assert val_ds.indices[0] == train_end and val_ds.indices[-1] == val_end - 1
assert test_ds.indices[0] == val_end and test_ds.indices[-1] == n_dates - 2
assert all(test_ds.indices < n_dates - 1)

train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False, drop_last=False)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# %% [markdown]
# <a id="6-lstm-portfolio-network"></a>
#
# ## 6. LSTM 组合网络
#
# 架构很简单：将特征送入 LSTM，再经线性输出头和 softmax 得到纯多头组合权重。softmax 保证所有权重非负、合计为 1。


# %%
class LSTMPortfolioNet(nn.Module):
    # 中文说明
    # 通过 softmax 输出纯多头组合权重的 LSTM。
    """LSTM that outputs long-only portfolio weights via softmax."""

    def __init__(self, n_features, n_assets, hidden_dim):
        super().__init__()
        self.n_assets = n_assets
        self.lstm = nn.LSTM(
            input_size=n_features * n_assets,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, n_assets)

    def forward(self, x):
        # x：(B, T, N, F) → 将资产与特征两个维度展平
        b, t, n, f = x.shape
        x_flat = x.reshape(b, t, n * f)
        h, _ = self.lstm(x_flat)
        logits = self.head(h)  # 形状 (B, T, N)
        weights = torch.softmax(logits, dim=-1)
        return weights


model = LSTMPortfolioNet(N_FEATURES, N_ASSETS, HIDDEN_DIM).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
# 显示文字：模型参数量：`{n_params:,}`
print(f"Model parameters: {n_params:,}")

# %% [markdown]
# <a id="7-differentiable-sharpe-ratio-loss"></a>
#
# ## 7. 可微分的夏普比率损失
#
# 核心做法是跳过先预测收益再优化的步骤，通过反向传播直接最大化组合夏普比率。
#
# $$\mathcal{L} = -\frac{\sqrt{252} \cdot \bar{r}_p}{\sqrt{\text{Var}(r_p) + \epsilon}}$$
#
# 其中 $r_p = \sum_i w_i \cdot r_i$ 为每一步的组合收益。


# %%
def differentiable_sharpe_loss(weights, fwd_returns, annualization=252.0, eps=1e-8):
    # 中文说明
    # 组合收益序列的负夏普比率。
    #
    # 参数
    # ---------- weights：(B, T, N) 的组合权重（每个时间步合计为 1）。fwd_returns：(B, T, N) 的资产前瞻收益。
    #
    # 返回值
    # ------- 标量损失（负夏普比率）。
    """Negative Sharpe ratio of the portfolio return series.

    Parameters
    ----------
    weights : (B, T, N) portfolio weights (sum to 1 per timestep)
    fwd_returns : (B, T, N) forward asset returns

    Returns
    -------
    Scalar loss (negative Sharpe).
    """
    # 组合收益：各资产收益的加权和
    port_returns = (weights[:, -1, :] * fwd_returns[:, -1, :]).sum(dim=-1)  # 每个决策日一条

    # 从批次中的每个窗口取出最后一次决策对应的组合前瞻收益，汇总计算。
    r = port_returns.reshape(-1)
    mu = r.mean()
    var = r.var(unbiased=False)
    sharpe = (annualization**0.5) * mu / torch.sqrt(var + eps)
    return -sharpe


# %% [markdown]
# <a id="8-training-loop"></a>
#
# ## 8. 训练循环

# %%
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

# %% [markdown]
# <a id="sharpe-utility"></a>
#
# ### 计算夏普比率的辅助函数


# %%
def annualized_sharpe(returns_tensor, annualization=252.0):
    # 中文说明
    # 计算一维收益张量的年化夏普比率。
    """Annualized Sharpe for a 1D return tensor."""
    return float((annualization**0.5) * returns_tensor.mean() / (returns_tensor.std() + 1e-8))


# %% [markdown]
# <a id="one-epoch-update"></a>
#
# ### 单轮更新


# %%
def train_one_epoch(train_loader, model, optimizer):
    # 中文说明
    # 执行一轮训练并返回年化夏普比率。
    """Run one training epoch and return annualized Sharpe."""
    model.train()
    epoch_returns = []
    for x_batch, r_batch in train_loader:
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)

        optimizer.zero_grad()
        weights = model(x_batch)
        loss = differentiable_sharpe_loss(weights, r_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            port_r = (weights[:, -1, :] * r_batch[:, -1, :]).sum(dim=-1)
            epoch_returns.append(port_r.cpu())

    all_returns = torch.cat(epoch_returns)
    return annualized_sharpe(all_returns)


# %% [markdown]
# <a id="validation-pass"></a>
#
# ### 验证过程


# %%
def evaluate_sharpe(loader, model):
    # 中文说明
    # 在验证或测试窗口计算年化夏普比率。
    """Evaluate annualized Sharpe on validation or test windows."""
    model.eval()
    eval_returns = []
    with torch.no_grad():
        for x_batch, r_batch in loader:
            x_batch = x_batch.to(DEVICE)
            r_batch = r_batch.to(DEVICE)
            weights = model(x_batch)
            port_r = (weights[:, -1, :] * r_batch[:, -1, :]).sum(dim=-1)
            eval_returns.append(port_r.cpu())
    all_returns = torch.cat(eval_returns)
    return annualized_sharpe(all_returns)


# %%
train_sharpes = []
val_sharpes = []
best_val_sharpe = -np.inf
best_state = None

# 显示文字：计划训练 `{N_EPOCHS}` 轮……
print(f"Training for {N_EPOCHS} epochs...")
for epoch in range(1, N_EPOCHS + 1):
    train_sr = train_one_epoch(train_loader, model, optimizer)
    train_sharpes.append(train_sr)
    scheduler.step()

    val_sr = evaluate_sharpe(val_loader, model)
    val_sharpes.append(val_sr)

    if val_sr > best_val_sharpe:
        best_val_sharpe = val_sr
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 25 == 0 or epoch == 1:
        # 显示文字：第 `{epoch:3d}` 轮 | 训练 SR：`{train_sr:+.3f}` | 验证 SR：`{val_sr:+.3f}`
        print(f"Epoch {epoch:3d} | Train SR: {train_sr:+.3f} | Val SR: {val_sr:+.3f}")

if best_state is None:
    raise RuntimeError("Training produced no model state to evaluate.")

# 显示文字：最佳验证夏普比率：`{best_val_sharpe:.3f}`
print(f"Best validation Sharpe: {best_val_sharpe:.3f}")

# %% [markdown]
# <a id="9-training-diagnostics"></a>
#
# ## 9. 训练诊断

# %%
fig, ax = plt.subplots(figsize=(10, 5))
# 显示文字：训练
ax.plot(train_sharpes, label="Train", color=COLORS["blue"], alpha=0.7)
# 显示文字：验证
ax.plot(val_sharpes, label="Validation", color=COLORS["amber"], alpha=0.7)
ax.legend()
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_xlabel("Epoch")
# 显示文字：夏普比率
ax.set_ylabel("Sharpe Ratio")
# 显示文字：随拟合加深，训练夏普比率超过验证夏普比率
ax.set_title("Training Sharpe rises past validation Sharpe as the fit tightens")
# 显示文字：按训练轮次绘制训练与验证的年化夏普比率，训练曲线持续上升，验证曲线较平且波动更多，零线作参照。
show_with_alt(
    fig,
    "Training and validation annualized Sharpe against epoch, the training curve rising steadily and the validation curve flatter and noisier, with a reference line at zero.",
)

# %% [markdown]
# 两条曲线的测量方式不同，解读差距前应先弄清。`train_one_epoch` 将整个训练窗口作为一个批次前向传播，先记录组合收益，再执行优化器更新。因此，每一轮图示的训练夏普使用的是*该轮更新之前*的权重，在训练窗口评分。`evaluate_sharpe` 则在该次更新完成后冻结权重，到验证窗口评分。两者既差一个窗口，也差一次参数更新，所以单凭两条曲线之间的间距无法干净地衡量泛化能力。
#
# 两条线的用处是看随轮次变化的形状。训练曲线不断上升，验证曲线却趋平或下滑，是后续迭代只在迎合训练窗口的典型信号。最终保留验证峰值所在轮次的检查点。

# %% [markdown]
# <a id="10-out-of-sample-evaluation"></a>
#
# ## 10. 样本外评估
#
# 载入最佳模型并计算测试期组合收益，再与等权和波动率倒数加权基准比较。

# %%
model.load_state_dict(best_state)
model.eval()

# %% [markdown]
# <a id="daily-return-extraction-helper"></a>
#
# ### 提取日收益的辅助函数
#
# 在相同测试窗口上评估各方法，每个滑动序列只取最后一步的收益。


# %%
def compute_portfolio_returns(loader, model_fn):
    # 中文说明
    # 从数据加载器计算组合日收益。
    """Compute daily portfolio returns from a loader."""
    all_returns = []
    with torch.no_grad():
        for x_batch, r_batch in loader:
            x_batch = x_batch.to(DEVICE)
            r_batch = r_batch.to(DEVICE)
            w = model_fn(x_batch)
            port_r = (w * r_batch).sum(dim=-1)
            # 各窗口只取最后一个时间步，避免收益重叠
            all_returns.append(port_r[:, -1].cpu().numpy())
    return np.concatenate(all_returns)


# LSTM 组合
lstm_returns = compute_portfolio_returns(test_loader, model)

# %% [markdown]
# <a id="equal-weight-baseline"></a>
#
# ### 等权基准


# %%
def equal_weight_fn(x):
    b, t, n, f = x.shape
    return torch.ones(b, t, n, device=x.device) / n


ew_returns = compute_portfolio_returns(test_loader, equal_weight_fn)

# %% [markdown]
# <a id="inverse-volatility-baseline"></a>
#
# ### 波动率倒数加权基准


# %%
def inv_vol_fn(x):
    # 使用最后一个特征通道中的滚动波动率
    vol = x[:, :, :, -1].clamp(min=1e-6)  # 形状 (B, T, N)
    inv_vol = 1.0 / vol
    return inv_vol / inv_vol.sum(dim=-1, keepdim=True)


iv_returns = compute_portfolio_returns(test_loader, inv_vol_fn)

# %% [markdown]
# <a id="performance-comparison"></a>
#
# ### 绩效比较


# %%
def compute_metrics(returns, name, ann_factor=252.0):
    # 中文说明
    # 计算组合绩效指标。
    """Compute portfolio performance metrics."""
    r = pd.Series(returns)
    mu = r.mean() * ann_factor
    vol = r.std() * np.sqrt(ann_factor)
    sharpe = mu / (vol + 1e-8)
    cum = (1 + r).cumprod()
    max_dd = float((cum / cum.cummax() - 1).min())
    return {
        "Method": name,
        "Ann. Return": f"{mu:.1%}",
        "Ann. Vol": f"{vol:.1%}",
        "Sharpe": f"{sharpe:.2f}",
        "Max DD": f"{max_dd:.1%}",
    }


results = pd.DataFrame(
    [
        compute_metrics(lstm_returns, "LSTM Portfolio"),
        compute_metrics(ew_returns, "Equal Weight"),
        compute_metrics(iv_returns, "Inverse Volatility"),
    ]
)
results

# %% [markdown]
# 应综合阅读四列，不宜仅按夏普比率排序。训练中最小化的是训练窗口的负夏普比率，评估指标与训练目标实际上是同一个量，只是取了不同日期的数据。因而训练与测试表现的差距，说明的是从训练期到新时间段的泛化情况。
#
# 最相关的对照是两种基准，因为它们所需估计的参数极少。等权没有任何东西要估计；波动率倒数法仅为每只资产估一个数：过去 21 个交易日的滚动标准差。它不估预期收益或相关性，抽样误差仅出现在相对最容易测量的输入上。学习型配置方法用同样的历史估出一整套策略，必须胜过两种基准，额外的估计才值得。表中说明它在这些日期是否做到。

# %% [markdown]
# <a id="equity-curves"></a>
#
# ### 净值曲线

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for returns_arr, label, color in [
    (lstm_returns, "LSTM Portfolio", COLORS["blue"]),
    (ew_returns, "Equal Weight", COLORS["amber"]),
    (iv_returns, "Inverse Volatility", COLORS["positive"]),
]:
    cum = np.cumprod(1 + returns_arr)
    ax.plot(cum, label=label, color=color)
# 显示文字：测试窗口序号
ax.set_xlabel("Test Window Index")
# 显示文字：累计收益
ax.set_ylabel("Cumulative Return")
# 显示文字：简单配置方法在留出测试期末领先 LSTM 组合
ax.set_title("Simple allocators finish ahead of the held-out LSTM portfolio")
ax.legend()
# 显示文字：在同一批测试窗口绘制 LSTM、等权和波动率倒数加权这三个组合的累计收益路径。
show_with_alt(
    fig,
    "Three cumulative return paths over the test windows for the LSTM portfolio, equal weight and inverse volatility.",
)

# %% [markdown]
# **交易含义**：若 LSTM 曲线只是跟随启发式基准，简单配置方法
# 的实施及监控风险较低，更值得选用。

# %% [markdown]
# <a id="11-weight-analysis"></a>
#
# ## 11. 权重分析
#
# 检查模型学到的配置：持仓有多集中，哪些资产占主导？

# %%
# 收集测试集上的权重
all_weights = []
model.eval()
with torch.no_grad():
    for x_batch, _ in test_loader:
        x_batch = x_batch.to(DEVICE)
        w = model(x_batch)
        all_weights.append(w[:, -1, :].cpu().numpy())

test_weights = np.concatenate(all_weights, axis=0)

# 平均配置
avg_weights = pd.Series(test_weights.mean(axis=0), index=UNIVERSE).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 5))
avg_weights.plot(kind="bar", ax=ax, color=COLORS["blue"])
# 显示文字：平均权重
ax.set_ylabel("Average Weight")
# 显示文字：模型学到的配置明显偏离等权
ax.set_title("The learned allocation is far from equal weight")
# 显示文字：等权（`{1 / N_ASSETS:.1%}`）
ax.axhline(
    1.0 / N_ASSETS,
    color=COLORS["positive"],
    linestyle="--",
    label=f"Equal weight ({1 / N_ASSETS:.1%})",
)
ax.legend()
# 显示文字：按从大到小排序，以柱形显示各 ETF 在测试期内的平均 LSTM 权重。虚线为等权水平。
show_with_alt(
    fig,
    "Bars of the LSTM's average test-period weight per ETF, sorted from largest to smallest, with a dashed line at the equal-weight level.",
)

# %% [markdown]
# **观察结果**：持仓持续集中于少数 ETF，表明模型学到了结构性的配置偏向，而不只是随时间变化的战术性倾斜。

# %% [markdown]
# <a id="weight-concentration-over-time"></a>
#
# ### 持仓集中度随时间的变化

# %%
# 赫芬达尔指数（集中度指标）
hhi = (test_weights**2).sum(axis=1)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hhi, label="LSTM HHI", color=COLORS["blue"], alpha=0.7)
# 显示文字：等权 HHI（`{1 / N_ASSETS:.4f}`）
ax.axhline(
    1.0 / N_ASSETS,
    color=COLORS["neutral"],
    linestyle="--",
    label=f"Equal weight HHI ({1 / N_ASSETS:.4f})",
)
# 显示文字：测试窗口序号
ax.set_xlabel("Test Window Index")
# 显示文字：赫芬达尔指数
ax.set_ylabel("Herfindahl Index")
# 显示文字：模型组合集中度始终高于等权下限
ax.set_title("Learned concentration stays above the equal-weight floor")
ax.legend()
# 显示文字：绘制 LSTM 权重的赫芬达尔指数随测试窗口的变化。虚线为等权组合的指数，整个测试期都低于实际曲线。
show_with_alt(
    fig,
    "The Herfindahl index of the LSTM's weights against test window index, with a dashed line at the equal-weight index below it throughout.",
)

# %% [markdown]
# **交易含义**：集中度较高（HHI 超过等权基准）会增大
# 个别资产引起的回撤风险，生产部署时应配合敞口约束。

# %% [markdown]
# <a id="12-realized-turnover-sanity-check"></a>
#
# ## 12. 实际换手率核对
#
# 训练目标仅为夏普损失，没有换手惩罚（见要点 3），实际换手率因而是模型训练后自然产生、未被直接控制的性质。完整的成本网格敏感性分析留到第 18 章；本篇只报告实际换手，以核实权重变化隐含的交易规模。

# %%
# 相邻测试期权重向量之间的 Σ|Δw|，按调仓日取平均
turnover = np.abs(np.diff(test_weights, axis=0)).sum(axis=1)
avg_turnover = float(one_way_turnover(np.diff(test_weights, axis=0)).mean())
# 显示文字：实际单边换手率（0.5 × 平均 Σ|Δw|）：`{avg_turnover:.4f}`
print(f"Realized one-way turnover (0.5 × mean Σ|Δw|): {avg_turnover:.4f}")
# 显示文字：实际单边换手率（折合基点）：`{avg_turnover * 10000:.1f}` 个基点
print(f"Realized one-way turnover (bps-equivalent): {avg_turnover * 10_000:.1f} bps")

# %% [markdown]
# **解读**：换手率连接表面策略优势与实际部署
# 可行性。上面分别以原始权重变化和折合基点的单边交易规模报告。第 18 章加入具体成本模型，再将该配置方法可实现的夏普与简单基准比较。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 同一个测试窗口、相同日期和相同基金，三行分别表示三种配置。LSTM 一行来自网络输出，另两种方法无须拟合；它们正是额外模型复杂度需要胜过的对照。
#
# 表格下方的两个数字补充了必要信息。集中度序列反映模型为取得这些收益与波动率，选择偏离等权多远。实际换手率则反映权重所需的交易量。训练损失和本表都未对这些交易收取成本，第 18 章才会计入；在此之前，夏普比率只是纸面结果。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **端到端优化省去了一个步骤，估计问题依然存在。** 网络从不预测收益，因此没有可能出错的收益预测。它从同一段充满噪声的历史数据中直接估计配置。在这个资产池中，这项取舍是否值得，要看它与等权和波动率倒数加权基准相比表现如何。
# 2. **这项方法的贡献在于损失函数，而非网络架构。** 单层 LSTM 配上线性输出头，是能够读取序列的最小网络。如此设计是有意的：夏普比率对权重可微，因而可以通过反向传播直接优化它，这才是方法能够奏效的原因。
# 3. **实际换手率按各资产权重变动绝对值之和的一半计算。** 成本压力测试留到第 18 章。训练 LSTM 时，损失函数没有显式考虑成本，因此模型可能产生相当高的换手率。本篇未给出可供比较的基准换手率。
# 4. **可解释性的取舍**：先预测再优化的方法可以分别诊断信号失效和配置失效，端到端方法无法分别诊断这两类失效。
#
# **后续内容**：`12_vlstm_portfolio` 在 LSTM 编码器之前加入 TFT 风格的变量选择模块。随后，`13_deepm_regime_robust` 在这一流程上加入对市场状态具有稳健性的 SoftMin 损失和宏观图先验。
#
# **书中对应内容**：第 17.8 节讨论两阶段方法与端到端方法之间的取舍。
