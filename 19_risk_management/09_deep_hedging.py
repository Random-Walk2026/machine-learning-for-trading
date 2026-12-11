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
# <a id="deep-hedging-from-rules-to-learned-risk-controls"></a>
#
# # 深度对冲：从规则到学习型风险控制
# **Docker 镜像**：`ml4t-gpu`
#
# **第 19 章：风险管理**
# **对应小节**：第 19.7 节（自适应风险控制）
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本演示深度对冲（Buehler 等，2019）。神经网络学习如何设置对冲头寸，使计入交易成本后的终端损失 CVaR 最小化。第 19.7 节用波动率目标、按市场状态设定的敞口上限和止损等规则构建自适应风险控制。本笔记本用神经网络端到端地优化一个相关的尾部风险目标，将风险度量（第 19.3 节）与学习型控制联系起来，但并未主张两种方法等价。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 模拟几何布朗运动（GBM）路径，并计算 Black-Scholes Delta 作为基于规则的基准
# - 构建输出对冲头寸的半循环神经网络
# - 使用可微的 CVaR 损失目标训练对冲模型
# - 在存在交易成本的情况下比较学习型对冲与 Delta 对冲
# - 按头寸偏离 Delta 基准的程度，考察模型何时选择不调仓
#
# <a id="prerequisites"></a>
#
# ## 预备知识
# - 熟悉期权到期支付与 Black-Scholes Delta 对冲
# - 已了解第 19.3 节介绍的 CVaR
# - 使用上文指定的固定版本 CUDA 环境
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **上游**：VaR/CVaR 度量（第 19.3 节，[`01_var_cvar`](01_var_cvar.ipynb)）
# - **本章**：自适应控制（第 19.7 节）、SHAP 诊断（[`05_trade_shap_diagnostics`](05_trade_shap_diagnostics.ipynb)）
# - **下游**：强化学习的完整介绍（第 21 章）、生产环境集成（[`10_ml4t_backtest_risk_demo`](10_ml4t_backtest_risk_demo.ipynb)）
# - **参考文献**：Buehler 等（2019），“Deep Hedging”

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 在存在交易成本的情况下，以尾部风险为目标实施深度对冲。
"""Deep hedging under transaction costs and a tail-risk objective."""

import os
import random

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from IPython.display import Markdown, display
from plotly.subplots import make_subplots
from scipy.stats import norm

import utils.style  # noqa: F401
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 正式运行的默认参数
N_PATHS = 50_000
N_STEPS = 30
S0 = 100.0
STRIKE = 100.0
MU = 0.05
SIGMA = 0.20
R = 0.0
DT = 1 / 252
COST_RATE = 0.001
CVAR_TAIL_PROBABILITY = 0.05
HIDDEN_SIZE = 32
N_EPOCHS = 100
LR = 5e-3
BATCH_SIZE = 2048
SEED = 42
SWEEP_SEED = 7_042
COST_SWEEP_EPOCHS = 10
COST_SWEEP_MAX_TRAIN_PATHS = 10_000
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
SIGNIFICANT_TRADE_THRESHOLD = 0.01

# %% [markdown]
# 正式生成发布结果时采用严格模式：CUDA 不可用就停止，同时启用 PyTorch 的严格确定性模式。锁定版本的运行器会在启动 Python 前设置进程级的 cuBLAS 与哈希参数。

# %%
if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
    raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 is required")
if os.environ.get("PYTHONHASHSEED") != str(SEED):
    raise RuntimeError(f"PYTHONHASHSEED={SEED} is required")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required; CPU fallback is disabled")
if torch.cuda.device_count() != 1:
    raise RuntimeError(f"Expected one visible CUDA device, found {torch.cuda.device_count()}")

torch.cuda.set_device(0)
torch.use_deterministic_algorithms(True, warn_only=False)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
set_global_seeds(SEED)
device = torch.device("cuda:0")

# 显示文字：GPU 设备核验（GPU_DEVICE_PROOF）：device_index=`{torch.cuda.current_device()}`，device_name=`{torch.cuda.get_device_name(0)!r}`，deterministic_algorithms=True，cpu_fallback=False
print(
    "GPU_DEVICE_PROOF "
    f"device_index={torch.cuda.current_device()} device_name={torch.cuda.get_device_name(0)!r} "
    "deterministic_algorithms=True cpu_fallback=False"
)

# %% [markdown]
# <a id="the-hedging-problem"></a>
#
# ## 对冲问题
#
# 第 19.7 节介绍了基于规则的自适应控制：波动率目标根据估计波动率调整头寸，市场状态上限在压力时期收缩敞口，止损规则则在预定阈值退出。每条规则都编码了人们对于持仓应如何随市场条件变化的判断。
#
# 深度对冲问的是：如果*直接*优化调整头寸的函数，会怎样？这里先规定目标，即尽量降低终端损失的 CVaR，再让神经网络学习从市场信息到头寸的映射。
#
# <a id="formalization"></a>
#
# ### 形式化描述
#
# 做市商卖出一份欧式看涨期权，收取权利金 $p_0$，并在离散时点 $t_0, \ldots, t_{n-1}$ 交易标的资产进行对冲。终端损益为：
#
# $$PL_T = p_0 - Z + \sum_{k=0}^{n-1} \delta_k (S_{k+1} - S_k) - C_T(\delta)$$
#
# 其中 $Z = \max(S_T - K, 0)$ 为期权到期支付，$\delta_k$ 为对冲头寸，$C_T(\delta)$ 则对初始建仓、每次调仓以及在 $S_T$ 平掉剩余标的头寸全部收费。因为看涨期权以现金结算，所以必须平掉对冲库存。在离散再平衡且存在成本的情况下，完美对冲（每条路径都满足 $PL_T = 0$）不可能实现。目标是控制终端损益分布的左尾。

# %% [markdown]
# <a id="simulate-gbm-paths"></a>
#
# ### 模拟 GBM 价格路径


# %%
def simulate_gbm_paths(s0, mu, sigma, n_paths, n_steps, dt, seed=None):
    # 中文说明
    # 模拟几何布朗运动的价格路径。
    #
    # 返回形状为 (n_paths, n_steps + 1) 的张量。
    """Simulate geometric Brownian motion price paths.

    Returns tensor of shape (n_paths, n_steps + 1).
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(size=(n_paths, n_steps)).astype(np.float32)

    drift = (mu - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    log_returns = drift + vol * z
    log_prices = np.concatenate(
        [np.zeros((n_paths, 1), dtype=np.float32), np.cumsum(log_returns, axis=1)],
        axis=1,
    )
    return torch.tensor(s0 * np.exp(log_prices), device=device)


# %%
paths = simulate_gbm_paths(S0, MU, SIGMA, N_PATHS, N_STEPS, DT, seed=SEED)
# 显示文字：已模拟 `{N_PATHS:,}` 条路径、`{N_STEPS}` 个时间步，形状为 `{tuple(paths.shape)}`
print(f"Simulated {N_PATHS:,} paths, {N_STEPS} steps: shape {tuple(paths.shape)}")

# %% [markdown]
# <a id="black-scholes-pricing-and-delta"></a>
#
# ### Black-Scholes 定价与 Delta


# %%
def bs_price_delta(spot, strike, tau, sigma, r=0.0):
    # 中文说明
    # 向量化计算 Black-Scholes 看涨期权价格与 Delta。
    #
    # 所有输入均为 numpy 数组或标量。返回的 (price, delta) 均为 numpy 数组。
    """Vectorized Black-Scholes call price and delta.

    All inputs are numpy arrays or scalars. Returns (price, delta) as numpy arrays.
    """
    spot = np.asarray(spot, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)

    eps = 1e-12
    sqrt_tau = np.sqrt(np.maximum(tau, eps))
    d1 = (np.log(np.maximum(spot, eps) / strike) + (r + 0.5 * sigma**2) * tau) / (
        sigma * sqrt_tau + eps
    )
    d2 = d1 - sigma * sqrt_tau

    price = spot * norm.cdf(d1) - strike * np.exp(-r * tau) * norm.cdf(d2)
    delta = norm.cdf(d1)

    return price.astype(np.float32), delta.astype(np.float32)


# %% [markdown]
# 对所有路径，在每个再平衡日计算 Black-Scholes Delta。

# %%
# 每一步的剩余到期时间（逐步递减）
tau_grid = np.array([(N_STEPS - k) * DT for k in range(N_STEPS)], dtype=np.float32)

# 各条路径、各时间步的 BS Delta，形状为 (n_paths, n_steps)
spot_np = paths[:, :-1].cpu().numpy()
tau_broadcast = np.broadcast_to(tau_grid, spot_np.shape)
_, bs_delta = bs_price_delta(spot_np, STRIKE, tau_broadcast, SIGMA, R)
bs_delta_t = torch.tensor(bs_delta, device=device)

# 期权权利金（t=0 时的 BS 价格）
premium_scalar, _ = bs_price_delta(S0, STRIKE, N_STEPS * DT, SIGMA, R)
premium = torch.full((N_PATHS,), float(premium_scalar), device=device)

# 显示文字：BS 权利金（t=0）：`{premium_scalar:.4f}`
print(f"BS premium (t=0): {premium_scalar:.4f}")
# 显示文字：BS Delta 范围：[`{bs_delta.min():.4f}`, `{bs_delta.max():.4f}`]
print(f"BS delta range: [{bs_delta.min():.4f}, {bs_delta.max():.4f}]")

# %% [markdown]
# <a id="visualize-sample-paths-with-delta-overlay"></a>
#
# ### 对照查看样本价格路径与 Delta

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=["Simulated underlying paths", "Black-Scholes delta"],
)

n_show = 5
path_colors = [
    COLORS["blue"],
    COLORS["copper"],
    COLORS["amber"],
    COLORS["positive"],
    COLORS["negative"],
]

# %% [markdown]
# 相同颜色将每条实线价格路径与相应的点线 Delta 路径关联起来。

# %%
for i in range(n_show):
    fig.add_trace(
        go.Scatter(
            y=paths[i].cpu().numpy(),
            mode="lines",
            name=f"Path {i + 1}",
            legendgroup=f"path-{i}",
            line=dict(color=path_colors[i]),
            opacity=0.7,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            y=bs_delta[i],
            mode="lines",
            legendgroup=f"path-{i}",
            line=dict(color=path_colors[i], dash="dot"),
            opacity=0.7,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

# %% [markdown]
# 在这幅双面板诊断图上，还分别标出行权价参考线及坐标轴的单位。

# %%
fig.add_hline(y=STRIKE, line_dash="dash", line_color=COLORS["silver_muted"], row=1, col=1)
# 显示文字：标的价格（货币单位）
fig.update_yaxes(title_text="Underlying price (currency units)", row=1, col=1)
# 显示文字：对冲比率（每份看涨期权持有的标的股数）
fig.update_yaxes(title_text="Hedge ratio (shares per call)", range=[0, 1], row=2, col=1)
# 显示文字：再平衡时间步
fig.update_xaxes(title_text="Rebalancing step", row=2, col=1)
# 显示文字：一一对应的价格路径与 Black-Scholes Delta 轨迹
fig.update_layout(
    title="Matched price and Black-Scholes delta trajectories",
    height=540,
    margin=dict(t=90, b=50),
)
# 显示文字：图中展示若干模拟价格路径，并在另一坐标轴上叠加各自的 Black-Scholes Delta。随着到期临近，若某条路径以实值结束，Delta 趋向一；若未以实值结束，Delta 则趋向零。
show_plotly_with_alt(
    fig,
    "Sample simulated price paths with the Black-Scholes delta for each overlaid on a second axis, showing delta rising toward one as a path finishes in the money and falling toward zero when it does not.",
)

# %% [markdown]
# <a id="baseline-black-scholes-delta-hedging"></a>
#
# ## 基准：Black-Scholes Delta 对冲
#
# 解析 Delta 公式来自连续交易、无摩擦且波动率恒定的模型。本例的基准策略在离散时间网格上应用该公式，并与学习型策略一样承担初始建仓、再平衡和最终清仓的费用。


# %%
def compute_hedge_pnl(positions, paths, payoff, premium, cost_rate=0.0):
    # 中文说明
    # 计算对冲策略的终端损益。
    #
    # positions：(n_paths, n_steps)，每个区间持有的标的股数。
    # paths：(n_paths, n_steps + 1)，包括终端价格。
    # payoff：(n_paths,)，期权到期现金结算支付。
    # premium：(n_paths,)，卖出期权收取的权利金。
    # cost_rate：按交易金额比例收取的成本率。
    """Compute terminal PnL for a hedging strategy.

    positions: (n_paths, n_steps), shares held over each interval
    paths: (n_paths, n_steps + 1), including the terminal price
    payoff: (n_paths,), cash-settled option payoff at maturity
    premium: (n_paths,), premium received
    cost_rate: proportional transaction cost rate
    """
    price_changes = paths[:, 1:] - paths[:, :-1]
    hedging_gains = (positions * price_changes).sum(dim=1)

    # 计入初始建仓、每次再平衡与最后清仓。
    position_changes = torch.diff(
        torch.cat(
            [
                torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype),
                positions,
                torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype),
            ],
            dim=1,
        ),
        dim=1,
    )
    costs = (cost_rate * position_changes.abs() * paths).sum(dim=1)

    return premium - payoff + hedging_gains - costs


# %%
payoff = torch.relu(paths[:, -1] - STRIKE)

# %% [markdown]
# <a id="reporting-helpers"></a>
#
# ### 辅助报告函数


# %%
def compute_cvar(pnl, tail_probability=0.05):
    # 中文说明
    # 计算损失（等于 -PnL）的样本 CVaR，即预期尾部损失（expected shortfall）。
    """Sample CVaR (expected shortfall) of losses = -PnL."""
    losses = -pnl
    k = max(int(round(tail_probability * len(losses))), 1)
    worst, _ = torch.topk(losses, k=k, largest=True)
    return float(worst.mean().item())


# %% [markdown]
# 这些汇总函数统一了不对冲、Delta 对冲以及学习型对冲三种策略的报告口径。


# %%
def pnl_stats(pnl, label=""):
    # 中文说明
    # 返回包含各项损益统计量的字典。
    """Return dict of PnL statistics."""
    return {
        "strategy": label,
        "mean": float(pnl.mean()),
        "std": float(pnl.std()),
        "cvar_95": compute_cvar(pnl, 0.05),
        "cvar_99": compute_cvar(pnl, 0.01),
        "min": float(pnl.min()),
    }


# 在最后启用测试集时，才进行策略之间的比较。

# %% [markdown]
# <a id="the-deep-hedger"></a>
#
# ## 深度对冲模型
#
# 遵循 Buehler 等（2019）的做法，将每个时间步的对冲头寸参数化为：
#
# $$\delta_k = F_k(I_k, \delta_{k-1})$$
#
# 其中 $I_k$ 为信息集，包括价内外程度、剩余到期时间、隐含波动率和对数收益率，$\delta_{k-1}$ 为上一步的头寸。每个时间步都有自己的多层感知机（MLP）$F_k$，形成*半递归*架构：头寸向后续时间步传递，但各步不共享隐藏状态；除头寸变量外，也没有其他跨时间的反向传播通道。

# %% [markdown]
# 各再平衡时间步采用相同的紧凑网络结构，每个时间步都有自己的一组权重。


# %%
def make_step_network(input_size, hidden_size):
    # 中文说明
    # 为一个时间步构造头寸决策网络。
    """Build one timestep's position network."""
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, 1),
    )


# %% [markdown]
# 模型将上一步头寸传给下一步，使交易摩擦成为决策状态的一部分。


# %%
class DeepHedger(nn.Module):
    # 中文说明
    # 用于深度对冲的半递归网络。
    """Semi-recurrent deep hedging network."""

    def __init__(self, n_steps, n_features, hidden_size=32, max_position=1.5):
        super().__init__()
        self.n_steps = n_steps
        input_size = n_features + 1
        self.nets = nn.ModuleList(
            [make_step_network(input_size, hidden_size) for _ in range(n_steps)]
        )
        self.max_position = max_position

    def forward(self, info):
        # 中文说明
        # 将市场信息映射为各区间的对冲头寸。
        """Map market information to interval hedge positions."""
        batch = info.shape[0]
        positions = []
        prev_pos = torch.zeros(batch, 1, device=info.device)
        for k in range(self.n_steps):
            x = torch.cat([info[:, k, :], prev_pos], dim=1)
            pos = self.nets[k](x)
            if self.max_position is not None:
                pos = torch.tanh(pos) * self.max_position
            positions.append(pos)
            prev_pos = pos
        return torch.cat(positions, dim=1)


# %% [markdown]
# <a id="cvar-as-differentiable-training-objective"></a>
#
# ## 将 CVaR 用作可微训练目标
#
# 在第 19.3 节，我们将 CVaR 定义为评估尾部损失的一致性风险度量。现在把它用作训练的*损失函数*。关键在于 Rockafellar-Uryasev 表示：
#
# $$\text{CVaR}_{1-q}(L) = \min_w \left[ w + \frac{1}{q} \mathbb{E}\left[(L - w)_+\right] \right]$$
#
# 其中 $L = -PL_T$，$q$ 为 `CVAR_TAIL_PROBABILITY` 所规定的尾部概率。阈值 $w$ 与对冲策略一同学习，而不必预先计算分位数。这种写法使目标可微，从而能用于训练。
#
# 这个表达式最小化的量，与验证和测试路径上报告的样本 CVaR 并不完全相同。优化过程求的是在期望意义下最优的 $w$；报告值则是实际观察到的最差结果的平均数。两者随样本扩大才会趋于一致，在任何有限样本下都不能直接互换。


# %%
class CVaRLoss(nn.Module):
    # 中文说明
    # 使用优化确定性等价（OCE）表示计算可微 CVaR 损失。
    #
    # 在使目标最小的解处，可学习阈值 w 对应一个 VaR 分位数。
    """Differentiable CVaR loss via the OCE representation.

    At a minimizing solution, the learnable threshold w corresponds to a VaR quantile.
    """

    def __init__(self, tail_probability=0.05):
        super().__init__()
        self.tail_probability = tail_probability
        self.w = nn.Parameter(torch.tensor(0.0))

    def forward(self, pnl):
        # 中文说明
        # 计算损失（等于 -pnl）的 CVaR。
        """Compute CVaR of losses = -pnl."""
        losses = -pnl
        excess = torch.relu(losses - self.w)
        return self.w + excess.mean() / self.tail_probability


# %% [markdown]
# <a id="prepare-training-data"></a>
#
# ## 准备训练数据
#
# 每一步的信息集 $I_k$ 包括：
# - **对数价内外程度**：$\log(S_k / K)$，表示相对于行权价的位置；
# - **剩余到期时间**：$\tau_k$，表示归一化后的剩余期限；
# - **隐含波动率代理变量**：在 GBM 模型中为常数 $\sigma$（真实数据会使用市场隐含波动率）；
# - **对数收益率**：$\log(S_k / S_{k-1})$，描述最近一次价格变动。


# %%
def prepare_info(paths, strike, sigma, n_steps, dt):
    # 中文说明
    # 为深度对冲模型构造信息张量。
    #
    # 返回形状为 (n_paths, n_steps, 4) 的张量。
    """Build the information tensor for the deep hedger.

    Returns tensor of shape (n_paths, n_steps, 4).
    """
    spot = paths[:, :-1]  # 形状为 (n_paths, n_steps)

    log_moneyness = torch.log(spot / strike)
    tau = (
        torch.tensor(
            [(n_steps - k) * dt for k in range(n_steps)], device=paths.device, dtype=paths.dtype
        )
        .unsqueeze(0)
        .expand(spot.shape[0], -1)
    )
    vol = torch.full_like(spot, sigma)
    log_ret = torch.zeros_like(spot)
    log_ret[:, 1:] = torch.log(paths[:, 1:-1] / paths[:, :-2])

    return torch.stack([log_moneyness, tau, vol, log_ret], dim=2).float()


# %%
info = prepare_info(paths, STRIKE, SIGMA, N_STEPS, DT)
# 显示文字：信息张量：`{tuple(info.shape)}` [log_moneyness, tau, vol, log_return]，分别表示对数价内外程度、剩余期限、波动率及对数收益率
print(f"Information tensor: {tuple(info.shape)} [log_moneyness, tau, vol, log_return]")

# %% [markdown]
# 模拟器生成彼此独立的路径，因此三个数据集的区别只在于用途。训练集用于拟合策略。验证集用于监控优化过程，并开展探索性的交易成本扫描。主策略确定后才使用测试路径，且只评估一次。
#
# 这里无须清除边界样本。清除这类样本是为了防止前瞻标签跨越时间划分边界。本例中的路径来自独立抽样，并非由同一条时间序列切分而成，因此不存在这种重叠。如果按时间切分真实数据，同样的前瞻标签就会跨越划分边界。

# %%
n_train = int(TRAIN_FRACTION * N_PATHS)
n_validation = int(VALIDATION_FRACTION * N_PATHS)
n_test = N_PATHS - n_train - n_validation
train_idx = slice(0, n_train)
validation_idx = slice(n_train, n_train + n_validation)
test_idx = slice(n_train + n_validation, N_PATHS)

info_train, info_validation, info_test = info[train_idx], info[validation_idx], info[test_idx]
paths_train, paths_validation, paths_test = paths[train_idx], paths[validation_idx], paths[test_idx]
payoff_train = payoff[train_idx]
payoff_validation, payoff_test = payoff[validation_idx], payoff[test_idx]
premium_train = premium[train_idx]
premium_validation, premium_test = premium[validation_idx], premium[test_idx]

# 显示文字：训练：`{n_train:,}` 条 | 验证：`{n_validation:,}` 条 | 测试：`{n_test:,}` 条路径
print(f"Train: {n_train:,} | Validation: {n_validation:,} | Test: {n_test:,} paths")

# %% [markdown]
# <a id="training"></a>
#
# ## 训练
#
# 每次生成发布结果均从头训练，没有缓存或检查点分支。Adam 同时更新策略和 OCE 阈值，梯度裁剪则限制极端批次的影响。

# %% [markdown]
# 重置模型及打乱样本顺序所用的全部随机状态，使成本扫描中的各组具备可比性。


# %%
def reset_torch_training_state(seed):
    # 中文说明
    # 在构造模型前重置 CPU 与 CUDA 的随机数生成器。
    """Reset CPU and CUDA generators before constructing a model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# %% [markdown]
# 每轮训练都显式使用 CUDA 随机数生成器，使路径顺序可重现。


# %%
def train_one_epoch(model, criterion, optimizer, tensors, cost_rate, generator):
    # 中文说明
    # 运行一轮打乱样本顺序的训练，返回 OCE 损失均值。
    """Run one shuffled training epoch and return mean OCE loss."""
    info_set, paths_set, payoff_set, premium_set = tensors
    model.train()
    permutation = torch.randperm(len(info_set), device=device, generator=generator)
    weighted_loss = 0.0
    observations = 0
    for start in range(0, len(info_set), BATCH_SIZE):
        idx = permutation[start : start + BATCH_SIZE]
        positions = model(info_set[idx])
        pnl = compute_hedge_pnl(
            positions, paths_set[idx], payoff_set[idx], premium_set[idx], cost_rate
        )
        loss = criterion(pnl)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        batch_size = len(idx)
        weighted_loss += loss.item() * batch_size
        observations += batch_size
    return weighted_loss / observations


# %% [markdown]
# 评估阶段报告经验样本 CVaR，不复用训练所得的 OCE 阈值。


# %%
def evaluate_hedger(model, info_set, paths_set, payoff_set, premium_set, cost_rate):
    # 中文说明
    # 在不更新模型状态的前提下返回头寸及终端损益。
    """Return positions and terminal PnL without updating model state."""
    model.eval()
    with torch.no_grad():
        positions = model(info_set)
        pnl = compute_hedge_pnl(positions, paths_set, payoff_set, premium_set, cost_rate)
    return positions, pnl


# %%
N_FEATURES = info.shape[2]
reset_torch_training_state(SEED)
main_generator = torch.Generator(device="cuda").manual_seed(SEED)
model = DeepHedger(N_STEPS, N_FEATURES, hidden_size=HIDDEN_SIZE).to(device)
criterion = CVaRLoss(tail_probability=CVAR_TAIL_PROBABILITY).to(device)
optimizer = torch.optim.Adam(list(model.parameters()) + list(criterion.parameters()), lr=LR)
training_tensors = (info_train, paths_train, payoff_train, premium_train)
train_oce_losses = []
validation_cvar_losses = []

if next(model.parameters()).device != device or info_train.device != device:
    raise RuntimeError("Model and training tensors must reside on cuda:0")
# 显示文字：PyTorch 模型设备核验（TORCH_MODEL_DEVICE_PROOF）：model=`{next(model.parameters()).device}`，data=`{info_train.device}`
print(f"TORCH_MODEL_DEVICE_PROOF model={next(model.parameters()).device} data={info_train.device}")
# 显示文字：模型参数量：`{sum((p.numel() for p in model.parameters())):,}`
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
# 显示文字：架构：`{N_STEPS}` 个多层感知机，每个的层宽为 (`{N_FEATURES}`+1) → `{HIDDEN_SIZE}` → `{HIDDEN_SIZE}` → 1
print(f"Architecture: {N_STEPS} MLPs, each ({N_FEATURES}+1) -> {HIDDEN_SIZE} -> {HIDDEN_SIZE} -> 1")

# %% [markdown]
# 验证集仅用于监控预先固定的训练安排，不用于选择训练轮次。

# %%
for epoch in range(N_EPOCHS):
    train_loss = train_one_epoch(
        model, criterion, optimizer, training_tensors, COST_RATE, main_generator
    )
    _, validation_pnl = evaluate_hedger(
        model,
        info_validation,
        paths_validation,
        payoff_validation,
        premium_validation,
        COST_RATE,
    )
    validation_cvar = compute_cvar(validation_pnl, CVAR_TAIL_PROBABILITY)
    train_oce_losses.append(train_loss)
    validation_cvar_losses.append(validation_cvar)
    if (epoch + 1) % 20 == 0 or epoch == 0:
        # 显示文字：第 `{epoch + 1:3d}`/`{N_EPOCHS}` 轮 | 训练 OCE：`{train_loss:.4f}` | 验证样本 CVaR：`{validation_cvar:.4f}`
        print(
            f"Epoch {epoch + 1:3d}/{N_EPOCHS} | Train OCE: {train_loss:.4f} | "
            f"Validation sample CVaR: {validation_cvar:.4f}"
        )

# 显示文字：主训练计算核验（MAIN_TRAINING_COMPUTE_PROOF）：epochs=`{N_EPOCHS}`，cache_used=False，device=`{device}`
print(f"MAIN_TRAINING_COMPUTE_PROOF epochs={N_EPOCHS} cache_used=False device={device}")

# %% [markdown]
# <a id="learning-curves"></a>
#
# ### 学习曲线
#
# 对数刻度便于观察整个优化过程中数值的相对变化。两条线度量的是相关但不同的量：拟合时小批次上的 OCE，以及验证集上的样本 CVaR。

# %%
all_curve_losses = np.array(train_oce_losses + validation_cvar_losses)
if np.any(all_curve_losses <= 0):
    raise RuntimeError("Learning-curve log scale requires positive tail losses")
fig = go.Figure()
fig.add_trace(
    go.Scatter(y=train_oce_losses, name="Train OCE", mode="lines", line=dict(color=COLORS["blue"]))
)
fig.add_trace(
    go.Scatter(
        y=validation_cvar_losses,
        name="Validation sample CVaR",
        mode="lines",
        line=dict(color=COLORS["copper"]),
    )
)
# 显示文字：尾部损失迅速下降，随后趋于平缓
# 显示文字：训练轮次
# 显示文字：尾部损失（损益单位，对数刻度）
fig.update_layout(
    title="Tail loss falls quickly and then flattens",
    xaxis_title="Training epoch",
    yaxis_title="Tail loss (PnL units, log scale)",
    yaxis_type="log",
    height=380,
    margin=dict(t=90, b=55),
)
# 显示文字：图中以对数刻度绘制训练与验证尾部损失随轮次的变化。训练曲线的起点比验证曲线高数倍，两者都在最初二十轮快速下降，随后几乎重合并趋平。
show_plotly_with_alt(
    fig,
    "Training and validation tail loss against epoch on a log scale. The training curve starts several times higher than the validation curve, both fall steeply over the first twenty epochs, and from there the two run together and flat.",
)

# %% [markdown]
# 统计达到显著规模的成交时，包含建仓、每次再平衡及最后清仓。


# %%
def mean_significant_trades(positions, threshold):
    # 中文说明
    # 统计每条路径在整个持仓周期内绝对规模超过指定阈值的交易笔数，再取平均。
    """Count mean lifecycle trades whose absolute size exceeds a threshold."""
    zeros = torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype)
    lifecycle = torch.cat([zeros, positions, zeros], dim=1)
    return float((torch.diff(lifecycle, dim=1).abs() > threshold).float().sum(dim=1).mean())


# %% [markdown]
# <a id="transaction-cost-sensitivity"></a>
#
# ## 对交易成本的敏感性
#
# 在相同训练路径上，为每个成本水平从头训练一个策略，再用验证路径评分。每次构造模型前都重置初始权重与小批次顺序，使两个成本水平之间的差异来自成本本身，而不是偶然处于随机序列的不同位置。这里不使用测试路径。

# %%
cost_levels = [0.0, 0.0001, 0.0005, 0.001, 0.005]
sweep_n_train = min(COST_SWEEP_MAX_TRAIN_PATHS, n_train)
sweep_training_tensors = (
    info_train[:sweep_n_train],
    paths_train[:sweep_n_train],
    payoff_train[:sweep_n_train],
    premium_train[:sweep_n_train],
)
# 显示文字：成本扫描训练：`{sweep_n_train:,}` 条路径，每个成本水平训练 `{COST_SWEEP_EPOCHS}` 轮
print(f"Cost sweep training: {sweep_n_train:,} paths, {COST_SWEEP_EPOCHS} epochs per cost")

# %% [markdown]
# 每组都返回尾部损失，以及采用相同条件的 Delta 策略交易笔数基准。


# %%
def train_cost_level(cost_rate):
    # 中文说明
    # 用匹配的随机种子训练某一成本设置，并在验证路径上评估。
    """Train one matched-seed cost treatment and evaluate it on validation paths."""
    reset_torch_training_state(SWEEP_SEED)
    generator = torch.Generator(device="cuda").manual_seed(SWEEP_SEED)
    sweep_model = DeepHedger(N_STEPS, N_FEATURES, hidden_size=HIDDEN_SIZE).to(device)
    sweep_loss = CVaRLoss(tail_probability=CVAR_TAIL_PROBABILITY).to(device)
    sweep_optimizer = torch.optim.Adam(
        list(sweep_model.parameters()) + list(sweep_loss.parameters()), lr=LR
    )
    sweep_training_args = (sweep_model, sweep_loss, sweep_optimizer, sweep_training_tensors)
    for _ in range(COST_SWEEP_EPOCHS):
        train_one_epoch(*sweep_training_args, cost_rate, generator)
    positions, deep_pnl = evaluate_hedger(
        sweep_model,
        info_validation,
        paths_validation,
        payoff_validation,
        premium_validation,
        cost_rate,
    )
    delta_pnl = compute_hedge_pnl(
        bs_delta_t[validation_idx],
        paths_validation,
        payoff_validation,
        premium_validation,
        cost_rate,
    )
    return {
        "cost": cost_rate,
        "delta_cvar": compute_cvar(delta_pnl, CVAR_TAIL_PROBABILITY),
        "deep_cvar": compute_cvar(deep_pnl, CVAR_TAIL_PROBABILITY),
        "delta_mean_trades": mean_significant_trades(
            bs_delta_t[validation_idx], SIGNIFICANT_TRADE_THRESHOLD
        ),
        "deep_mean_trades": mean_significant_trades(positions, SIGNIFICANT_TRADE_THRESHOLD),
    }


# %%
cost_results = []
for cost in cost_levels:
    # 显示文字：成本扫描模型开始（COST_SWEEP_MODEL_START）：cost=`{cost:.4f}`，seed=`{SWEEP_SEED}`
    print(f"COST_SWEEP_MODEL_START cost={cost:.4f} seed={SWEEP_SEED}")
    result = train_cost_level(cost)
    cost_results.append(result)
    # 显示文字：成本扫描单模型计算核验（COST_SWEEP_MODEL_COMPUTE_PROOF）：cost=`{cost:.4f}`，seed=`{SWEEP_SEED}`，deep_cvar=`{result['deep_cvar']:.4f}`，deep_trades=`{result['deep_mean_trades']:.2f}`
    print(
        f"COST_SWEEP_MODEL_COMPUTE_PROOF cost={cost:.4f} seed={SWEEP_SEED} "
        f"deep_cvar={result['deep_cvar']:.4f} deep_trades={result['deep_mean_trades']:.2f}"
    )
# 显示文字：成本扫描计算核验（COST_SWEEP_COMPUTE_PROOF）：models=`{len(cost_results)}`，cache_used=False
print(f"COST_SWEEP_COMPUTE_PROOF models={len(cost_results)} cache_used=False")

# %% [markdown]
# 各档以基点计的成本水平是离散实验组，图中并未拟合连续曲线。统一使用较小训练预算的扫描用于诊断模型对成本的反应，无法为已经充分收敛的策略排定优劣。

# %%
cost_labels = [f"{10_000 * row['cost']:.0f}" for row in cost_results]
deep_cvars = [row["deep_cvar"] for row in cost_results]
delta_cvars = [row["delta_cvar"] for row in cost_results]
deep_trades_by_cost = [row["deep_mean_trades"] for row in cost_results]
delta_trades_by_cost = [row["delta_mean_trades"] for row in cost_results]
fig = make_subplots(rows=1, cols=2, subplot_titles=["Validation tail loss", "Trading activity"])
fig.add_trace(
    go.Scatter(x=cost_labels, y=delta_cvars, name="Delta Hedge", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=cost_labels, y=deep_cvars, name="Deep Hedge", line=dict(color=COLORS["copper"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(x=cost_labels, y=delta_trades_by_cost, name="Delta trades", marker_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(x=cost_labels, y=deep_trades_by_cost, name="Deep trades", marker_color=COLORS["copper"]),
    row=1,
    col=2,
)
# 显示文字：交易成本（基点）
fig.update_xaxes(title_text="Transaction cost (basis points)", type="category")
# 显示文字：95% CVaR 损失（损益单位）
fig.update_yaxes(title_text="95% CVaR loss (PnL units)", row=1, col=1)
# 显示文字：每条路径全周期内的显著交易笔数
fig.update_yaxes(title_text="Significant lifecycle trades per path", row=1, col=2)
# 显示文字：匹配初始权重与批次顺序，单独观察成本设置的影响
fig.update_layout(
    title="Matched initialization and batch order isolate the cost treatment",
    barmode="group",
    height=430,
    margin=dict(t=95, b=60),
)
# 显示文字：图中比较各成本水平下从头训练的策略，成本越高，尾部损失越大；在较高成本水平上，学习型策略相对于 Delta 对冲的优势扩大。
show_plotly_with_alt(
    fig,
    "Tail loss against cost level for freshly trained policies, rising as costs rise, with the learned policy's advantage over the delta hedge widening at the higher cost levels.",
)

# %% [markdown]
# 根据计算结果生成的扫描说明，区分了两个端点之间的变化以及中间各水平是否单调变化。

# %% tags=["results"]
trade_differences = np.diff(deep_trades_by_cost)
monotone_text = "monotone" if np.all(trade_differences <= 0) else "not monotone"
# 显示文字：在这次统一随机种子的简短验证扫描中，深度策略在每条路径全周期内的显著交易笔数从 **`{deep_trades_by_cost[0]:.1f}`** 变为 **`{deep_trades_by_cost[-1]:.1f}`**，中间各成本水平上的变化为 **`{monotone_text}`**。训练预算有限，因此这是敏感性诊断，不足以证明该策略具有稳健的绩效优势。
display(
    Markdown(
        f"Across this short matched-seed validation sweep, deep-policy activity changes from "
        f"**{deep_trades_by_cost[0]:.1f}** to **{deep_trades_by_cost[-1]:.1f}** significant "
        f"lifecycle trades per path and is **{monotone_text}** across intermediate costs. "
        "The limited training budget makes this a sensitivity diagnostic, not evidence of robust "
        "performance dominance."
    )
)

# %% [markdown]
# <a id="results-the-three-way-comparison"></a>
#
# ## 结果：三种策略的比较
#
# 拟合与探索现已结束，策略已经固定。现在将它与未对冲的期权头寸及支付相同交易成本的 Black-Scholes Delta 对冲一起，在测试路径上评估一次。
#
# 这能说明三种策略在符合 Delta 对冲模型假设的路径上表现如何。对基准而言，这是尽可能公平的环境；对真实市场而言，提供的信息却很有限。几何布朗运动没有跳跃、波动率聚集或波动率水平的漂移，而这些恰好是学习型对冲最可能不同于解析公式的情形。

# %%
deep_positions, pnl_deep = evaluate_hedger(
    model, info_test, paths_test, payoff_test, premium_test, COST_RATE
)
pnl_delta_test = compute_hedge_pnl(
    bs_delta_t[test_idx], paths_test, payoff_test, premium_test, COST_RATE
)
pnl_no_hedge_test = premium_test - payoff_test
results = [
    pnl_stats(pnl_no_hedge_test, "No Hedge"),
    pnl_stats(pnl_delta_test, f"Delta Hedge (cost={COST_RATE})"),
    pnl_stats(pnl_deep, f"Deep Hedge (cost={COST_RATE})"),
]
# 显示文字：封存测试集开启核验（SEALED_TEST_OPEN_PROOF）：paths=`{n_test}`，evaluations=1，post_selection=True
print(f"SEALED_TEST_OPEN_PROOF paths={n_test} evaluations=1 post_selection=True")

# %% [markdown]
# 测试指标的确切数值从结果对象动态生成，确保再次运行后不会与计算结果脱节。

# %% tags=["results"]
result_lines = [
    "| Strategy | Mean PnL | PnL std. dev. | 95% CVaR loss |",
    "|:--|--:|--:|--:|",
]
for row in results:
    result_lines.append(
        f"| {row['strategy']} | {row['mean']:.4f} | {row['std']:.4f} | {row['cvar_95']:.4f} |"
    )
display(Markdown("\n".join(result_lines)))

# %% [markdown]
# 使用经验累积分布函数，可避免不对冲策略的大量相同结果遮蔽两种对冲策略的分布。右图放大两种对冲策略最差的十分之一结果，以观察 CVaR 差异集中的区域。

# %% [markdown]
# 对终端损益排序，得到绘制经验分布函数所需的坐标。


# %%
def empirical_cdf(values):
    # 中文说明
    # 返回排序后的观测值及其经验累积概率。
    """Return sorted observations and empirical cumulative probabilities."""
    x = np.sort(values.detach().cpu().numpy())
    return x, np.arange(1, len(x) + 1) / len(x)


# %%
distribution_series = [
    (pnl_no_hedge_test, "No Hedge", COLORS["negative"]),
    (pnl_delta_test, "Delta Hedge", COLORS["blue"]),
    (pnl_deep, "Deep Hedge", COLORS["copper"]),
]
figure_winner = min(results, key=lambda row: row["cvar_95"])["strategy"].split(" (")[0]
fig = make_subplots(rows=1, cols=2, subplot_titles=["Full distribution", "Worst-decile detail"])
for pnl_data, name, color in distribution_series:
    x, y = empirical_cdf(pnl_data)
    fig.add_trace(go.Scatter(x=x, y=y, name=name, line=dict(color=color)), row=1, col=1)
    if name != "No Hedge":
        mask = y <= 0.10
        fig.add_trace(
            go.Scatter(x=x[mask], y=y[mask], name=name, line=dict(color=color), showlegend=False),
            row=1,
            col=2,
        )

# %% [markdown]
# 竖虚线分隔盈利和亏损。点线标出计算 CVaR 目标所用的尾部范围。

# %%
for column in (1, 2):
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["silver_muted"], row=1, col=column)
fig.add_hline(y=0.05, line_dash="dot", line_color=COLORS["silver_muted"], row=1, col=2)
# 显示文字：终端损益（货币单位）
fig.update_xaxes(title_text="Terminal PnL (currency units)")
# 显示文字：累积概率
fig.update_yaxes(title_text="Cumulative probability", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="Cumulative probability", range=[0, 0.10], row=1, col=2)
# 显示文字：三种策略在分布下尾的差异最明显
fig.update_layout(
    title="The lower tail is where the three strategies differ most",
    height=420,
    margin=dict(t=95, b=60),
)
# 显示文字：图中绘制不对冲期权、Delta 对冲和深度对冲的终端损益累积分布，第二幅图放大下尾。不对冲策略的分布宽得多，两种对冲策略的差别主要集中在尾部。
show_plotly_with_alt(
    fig,
    "Cumulative distributions of terminal profit and loss for the unhedged option, the delta hedge and the deep hedge, with the lower tail magnified in a second panel. The unhedged curve is far wider; the two hedged curves separate mainly in the tail.",
)

# %% [markdown]
# 下方解读直接从测试结果生成，避免手工撰写的描述与上方数值不一致。

# %% tags=["results"]
deep_result = results[2]
delta_result = results[1]
mean_relation = "higher" if deep_result["mean"] > delta_result["mean"] else "lower"
dispersion_relation = "wider" if deep_result["std"] > delta_result["std"] else "narrower"
tail_relation = "lower" if deep_result["cvar_95"] < delta_result["cvar_95"] else "higher"
# 显示文字：在测试路径上，与 Delta 对冲相比，深度对冲的平均损益**`{mean_relation}`**，标准差**`{dispersion_relation}`**，预期尾部损失**`{tail_relation}`**。这三项可以各自变化：以降低尾部损失为目标训练的策略可以接受分布其他部位出现更多离散。若只报告其中一项，就会掩盖它所作的取舍。
display(
    Markdown(
        f"On the test paths, the deep hedge has **{mean_relation} mean PnL**, a "
        f"**{dispersion_relation} standard deviation**, and **{tail_relation} expected shortfall** "
        "than delta hedging. Those three can move independently: a policy trained to minimize the "
        "tail is free to accept more dispersion elsewhere, and reporting only one of them would "
        "hide the trade it made."
    )
)

# %% [markdown]
# <a id="conditional-inaction-diagnostic"></a>
#
# ## 检查在什么条件下不调整头寸
#
# 存在比例交易成本时，不交易可能具有经济价值。这里的 Black-Scholes Delta 只是比较基准，并不等于学习型策略在没有成本时的潜在目标头寸。按照当前持仓与该基准的距离考察调整幅度，可以描述两者的关联，但不能据此识别最优的不交易区间。

# %% [markdown]
# 将与基准的差距按固定边界分箱，使不同运行的条件汇总结果可比。


# %%
def conditional_inaction_diagnostic(positions, benchmark_delta, threshold):
    # 中文说明
    # 按头寸与 Delta 基准的距离，汇总学习到的调整幅度及不调整的频率。
    """Summarize learned adjustment and inaction conditional on a delta benchmark gap."""
    zeros = torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype)
    previous = torch.cat([zeros, positions[:, :-1]], dim=1)
    gap = (benchmark_delta - previous).abs().detach().cpu().numpy().ravel()
    adjustment = (positions - previous).abs().detach().cpu().numpy().ravel()
    edges = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.50, np.inf])
    labels = ["0-.02", ".02-.05", ".05-.10", ".10-.20", ".20-.50", ".50+"]
    bin_index = np.digitize(gap, edges[1:-1], right=False)
    rows = []
    for index, label in enumerate(labels):
        selected = adjustment[bin_index == index]
        rows.append(
            {
                "benchmark_gap": label,
                "mean_adjustment": None if len(selected) == 0 else float(selected.mean()),
                "inaction_share": None
                if len(selected) == 0
                else float((selected <= threshold).mean()),
                "observations": len(selected),
            }
        )
    return pl.DataFrame(rows)


# %%
delta_test = bs_delta_t[test_idx]
inaction_df = conditional_inaction_diagnostic(
    deep_positions, delta_test, SIGNIFICANT_TRADE_THRESHOLD
)
empty_bins = inaction_df.filter(pl.col("observations") == 0)["benchmark_gap"].to_list()
if empty_bins:
    raise RuntimeError(f"Conditional inaction diagnostic has empty bins: {empty_bins}")
deep_mean_trades = mean_significant_trades(deep_positions, SIGNIFICANT_TRADE_THRESHOLD)
delta_mean_trades = mean_significant_trades(delta_test, SIGNIFICANT_TRADE_THRESHOLD)
small_gap_inaction = inaction_df[0, "inaction_share"]
large_gap_inaction = inaction_df[-1, "inaction_share"]
if np.isclose(small_gap_inaction, large_gap_inaction):
    inaction_title = "Inaction is similar at small and large delta-benchmark gaps"
elif small_gap_inaction > large_gap_inaction:
    inaction_title = "Inaction is higher for small than large delta-benchmark gaps"
else:
    inaction_title = "Inaction is lower for small than large delta-benchmark gaps"

# %%
observation_counts = inaction_df["observations"].to_numpy().reshape(-1, 1)
fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean learned adjustment", "Inaction share"])
fig.add_trace(
    go.Bar(
        x=inaction_df["benchmark_gap"],
        y=inaction_df["mean_adjustment"],
        customdata=observation_counts,
        hovertemplate="Gap %{x}<br>Adjustment %{y:.3f}<br>n=%{customdata[0]}<extra></extra>",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)
_ = fig.add_trace(
    go.Bar(
        x=inaction_df["benchmark_gap"],
        y=inaction_df["inaction_share"],
        customdata=observation_counts,
        hovertemplate="Gap %{x}<br>Inaction %{y:.1%}<br>n=%{customdata[0]}<extra></extra>",
        marker_color=COLORS["copper"],
    ),
    row=1,
    col=2,
)

# %% [markdown]
# 比例轴与标题披露所用阈值，并给出两端分组的比较。

# %%
# 显示文字：交易前相对 Delta 基准的绝对差距
fig.update_xaxes(title_text="Absolute pre-trade gap from delta benchmark")
# 显示文字：调整幅度（每份看涨期权对应的股数）
fig.update_yaxes(title_text="Adjustment (shares per call)", row=1, col=1)
# 显示文字：调整幅度 <= `{SIGNIFICANT_TRADE_THRESHOLD:.2f}` 的比例
fig.update_yaxes(
    title_text=f"Share with adjustment <= {SIGNIFICANT_TRADE_THRESHOLD:.2f}",
    tickformat=".0%",
    range=[0, 1],
    row=1,
    col=2,
)
fig.update_layout(
    title=inaction_title,
    height=410,
    showlegend=False,
    margin=dict(t=95, b=60),
)
# 显示文字：图中按与 Delta 基准的距离分组，展示未发生显著头寸变动的时间步比例。当策略持仓接近基准时，不调整的比例最高；距离变大时，这一比例下降。
show_plotly_with_alt(
    fig,
    "Share of steps with no significant position change, bucketed by distance from the delta benchmark. Inaction is highest when the policy sits close to the benchmark and falls as the gap widens.",
)

# %% [markdown]
# 下面报告由数据计算的关联、各组样本量，以及这一结果不能识别什么。

# %% tags=["results"]
# 显示文字：以所披露的 **`{SIGNIFICANT_TRADE_THRESHOLD:.2f}` 股阈值**衡量，差距最小组的不调整比例为 **`{small_gap_inaction:.1%}`**（n=`{inaction_df[0, 'observations']:,}`），差距最大组为 **`{large_gap_inaction:.1%}`**（n=`{inaction_df[-1, 'observations']:,}`）。这种条件关联不足以识别一个不交易区间。整个持仓周期内，深度策略和 Delta 策略每条路径的显著交易笔数分别平均为 **`{deep_mean_trades:.1f}`** 和 **`{delta_mean_trades:.1f}`**。
display(
    Markdown(
        f"At the disclosed **{SIGNIFICANT_TRADE_THRESHOLD:.2f}-share threshold**, inaction is "
        f"**{small_gap_inaction:.1%}** in the narrowest gap bucket "
        f"(n={inaction_df[0, 'observations']:,}) and **{large_gap_inaction:.1%}** in the widest "
        f"(n={inaction_df[-1, 'observations']:,}). This conditional association does not "
        "identify a no-transaction region. Across the full lifecycle, the deep and delta policies "
        f"average **{deep_mean_trades:.1f}** and **{delta_mean_trades:.1f}** significant trades."
    )
)

# %% [markdown]
# <a id="deployment-notes"></a>
#
# ### 部署说明
#
# 这套策略距离实际部署还有两方面差距。首先，训练路径来自基准评估所用的同一模型，因此这里没有检验策略如何应对真实价格具有、而模型未能体现的特征，例如价格跳跃、波动率聚集，以及恰在需要调整对冲时扩大的买卖价差。其次，对于训练中未见过的状态，学习型策略的表现没有保证。即使输入与所有训练样本都不同，网络仍会给出一个头寸。除非网络外部另有约束，否则该头寸不受限制。
#
# 因此，生产系统应记录每次输入及其对应的输出头寸，使用时间严格晚于全部拟合数据的市场数据进行验证。只有满足预先说明的触发条件时才重新拟合，不能仅因到了预定日期就重训。系统还应对策略强制执行敞口、止损和每日损失限额，无论网络给出什么头寸，这些限额都必须生效。第 19.8 节介绍这一框架。

# %%
# 显示文字：路径数：`{N_PATHS:,}` | 时间步数：`{N_STEPS}` | 成本率：`{COST_RATE}`
print(f"Paths: {N_PATHS:,} | Steps: {N_STEPS} | Cost rate: {COST_RATE}")
# 显示文字：训练轮数：`{N_EPOCHS}` | 模型参数量：`{sum((p.numel() for p in model.parameters())):,}`
print(f"Training epochs: {N_EPOCHS} | Model params: {sum(p.numel() for p in model.parameters()):,}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **用风险度量训练网络，前提是该度量可微。** 按通常的计算方法，CVaR 是最差的一组结果的均值，需要先求分位数，无法直接提供训练所需的梯度。优化确定性等价形式用一个由优化器求解的阈值替代分位数，从而把同一个风险量写成可优化的目标。整个笔记本的方法都依赖这一步改写。
#
# 2. **报告经验风险度量，切勿用训练目标值代替它。** 训练时最小化的是通过可学习阈值计算的期望，值得报告的则是实际观测到的最差结果的均值。两者只在极限下趋于一致，把前者当作后者报告会夸大实际成效。
#
# 3. **计入整个生命周期的成本，包括最终平仓。** 如果对冲策略到期平仓无需付费，它就会因留有头寸而获益。若基准策略照常平仓并承担成本，这种比较便会无形中偏袒前者。
#
# 4. **训练与基准评估使用同一路径生成模型时，比较所能提供的信息最有限。** 这些路径来自推导 Delta 对冲所用的模型，给了基准策略最公平的比较条件。最可能使学习型策略表现不同的情形，包括价格跳跃、波动率聚集以及必须调整对冲时扩大的买卖价差，都已被模型的构造排除。
#
# 5. **结合均值、离散程度和尾部损失解读结果。** 以最小化尾部损失为目标训练的策略，可能为此接受分布其他部分更大的方差。这正是训练目标要求它作出的取舍，单独报告三项中的任何一项都会掩盖这种取舍。
#
# 6. **对于自发出现的行为，在识别出其机制之前，观测结果只能说明关联。** 当策略头寸接近 Delta 基准时，交易较少，这与理论预测的不交易区间相似。但仅凭相似性无法认定它就是理论上的不交易区间，这里的实验也无法区分这两种解释。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 所有路径都由几何布朗运动模拟生成。真实收益具有更厚的尾部，还会出现波动率聚集和跳跃，策略在训练时从未见过这些特征。
# - 交易成本按固定比例收取。现实中的成本随交易规模和波动率上升，而这也恰是对冲交易最多的时候。因此，在成本最应发挥约束作用的情形下，模型给出的约束反而最宽松。
# - 本例只涉及一种期权、一个行权价、一个到期日和一个波动率。这里的结果无法说明其中任何一项改变时策略会如何表现。
# - 比较各档成本时使用的训练轮数和路径数都较少，因此所得数值只能提示变化方向，不能与主策略的数值直接比较。
# - 比较基于一次测试抽样。尽管样本很大，它仍只是从同一个生成模型中抽取的一个样本。
#
# **下一步**：第 21 章介绍本笔记本借鉴的策略优化方法，包括如何探索不同动作，以及如何将回报归因于各步决策。本例一次性评价整条路径的目标无需这两种机制。
#
# **对应书中内容与文献**：第 19 章第 19.7 节；Buehler, H., Gonon, L., Teichmann, J., and Wood, B., “Deep Hedging”, *Quantitative Finance* 19(8), 1271-1291。
