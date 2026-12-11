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
# <a id="continuous-and-time-series-causal-discovery"></a>
#
# # 用连续优化与时间序列方法发现因果结构
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t`
#
# **对应章节**：第 15 章第 15.6 节（从观测数据发现因果结构）。
#
# 本笔记本使用包含七只 ETF 的同一面板，比较连续优化的 DAG 学习与时间序列结构发现方法，重点考察所得图结构对假设的依赖有多强。
#
# **为什么要比较不同的发现方法？**
#
# PC、FCI 和 PCMCI 等基于约束的方法检验条件独立性，并依据各自的假设恢复图结构或其等价类。它们有以下局限：
# 1. **组合爆炸**：检验所有可能的边开销很大。
# 2. **决策离散**：无法用梯度优化直接求解。
# 3. **可扩展性有限**：变量较多时难以应付。
#
# 本例比较：
# - **NOTEARS**：学习同期线性 DAG。
# - **VAR-LiNGAM**：学习滞后和即时线性结构。
# - **PCMCI**：通过多变量条件独立性检验发现结构。
# - **Granger 检验**：成对筛选具有预测关系的变量。
#
# **学习目标**：
# - LO1：理解 NOTEARS 如何将 DAG 学习表述为优化问题。
# - LO2：对金融时间序列应用同期与滞后结构发现方法。
# - LO3：通过适当的多重检验校正，比较基于评分和基于约束的方法。
# - LO4：通过自助重采样评估边的稳定性。
#
# **前置条件**：基于约束的发现方法见 [`07_tigramite_time_series`](07_tigramite_time_series.ipynb)；ETF 的 OHLCV 数据来自第 2 章流水线。

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 准备工作与配置

# %%
# 中文说明
# 比较连续优化的 DAG 学习与时间序列因果发现方法。
"""Compare continuous DAG learning with time-series causal discovery."""

import io
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from causallearn.search.FCMBased.lingam import VARLiNGAM
from IPython.display import display
from scipy import linalg, optimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
N_SAMPLES = 2000
MAX_LAG = 3
N_BOOTSTRAP = 100
SEED = 42
BLOCK_SIZE = 20
SYNTHETIC_SAMPLE_SIZE = 0
RETURN_SAMPLE_LIMIT = 0
NOTEARS_LAMBDA1 = 0.05
NOTEARS_MAX_ITER = 100
BOOTSTRAP_MAX_ITER = 30
GRANGER_MAX_LAG = 5
START_DATE = "2015-01-01"
END_DATE = "2024-06-01"

# %%

set_global_seeds(SEED)

# 显示文字：连续优化与时间序列因果发现
print("Continuous and Time-Series Causal Discovery")
# 显示文字：自助重采样迭代次数：`{N_BOOTSTRAP}`
print(f"Bootstrap iterations: {N_BOOTSTRAP}")

# %% [markdown]
# <a id="2-the-notears-algorithm"></a>
#
# ## 2. NOTEARS 算法
#
# 下方 NOTEARS 由本笔记本自行实现。其余方法均通过库导入：VAR-LiNGAM 来自 `causal-learn`，PCMCI 及其偏相关检验来自 `tigramite`，Granger 检验来自 `statsmodels`。读者可能预期 `causal-learn` 包含 NOTEARS，然而该库并未提供，所以要自行编写连续优化基准。这也适合教学：增广拉格朗日循环足够短，便于直接阅读，其中的无环约束正是整个方法的核心。
#
# **NOTEARS**（Zheng 等，2018）将 DAG 学习重新表述为：
#
# $$\min_W \frac{1}{2n} \|X - XW\|_F^2 + \lambda \|W\|_1$$
# $$\text{subject to } h(W) = \text{tr}(e^{W \circ W}) - d = 0$$
#
# 其中：
# - $W$ 是加权邻接矩阵（W[i,j] 对应边 i→j）。
# - $h(W) = 0$ 是**无环约束**（利用矩阵指数的迹）。
# - $\ell_1$ 惩罚项使解稀疏。
#
# 关键在于，$h(W) = 0$ 成立当且仅当 $W$ 表示一个 DAG。这样就把组合问题转化成了连续可微的问题。


# %%
def _notears_objectives(X, n, d):
    # 中文说明
    # 构建 NOTEARS 的最小二乘损失与无环约束。
    #
    # 两者都返回（函数值，梯度），从而能将增广拉格朗日子问题交给光滑优化器求解（Zheng 等，2018）。
    """Build the NOTEARS least-squares loss and acyclicity constraint.

    Each returns ``(value, gradient)`` so the augmented-Lagrangian subproblem
    can be handed to a smooth optimizer (Zheng et al., 2018).
    """

    def loss(W):
        R = X - X @ W
        value = 0.5 / n * np.sum(R**2)
        grad = -1.0 / n * X.T @ R
        return value, grad

    def h(W):
        # h(W) = tr(exp(W∘W)) - d，当且仅当 W 表示 DAG 时为零。
        E = linalg.expm(W * W)
        value = np.trace(E) - d
        grad = E.T * W * 2
        return value, grad

    return loss, h


# %% [markdown]
# 每一步增广拉格朗日迭代都针对邻接矩阵的正、负部分，求解一个带边界的光滑优化问题。


# %%
def _solve_notears_subproblem(w_est, d, loss, h, rho, alpha, lambda1):
    # 中文说明
    # 求解一个 NOTEARS 增广拉格朗日子问题。
    """Solve one NOTEARS augmented-Lagrangian subproblem."""

    def adjacency(w):
        return (w[: d * d] - w[d * d :]).reshape(d, d)

    def objective(w):
        W = adjacency(w)
        loss_val, g_loss = loss(W)
        h_cur, g_h = h(W)
        value = loss_val + 0.5 * rho * h_cur**2 + alpha * h_cur + lambda1 * w.sum()
        g_smooth = g_loss + (rho * h_cur + alpha) * g_h
        gradient = np.concatenate((g_smooth + lambda1, -g_smooth + lambda1), axis=None)
        return value, gradient

    bounds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    solution = optimize.minimize(objective, w_est, method="L-BFGS-B", jac=True, bounds=bounds)
    W_new = adjacency(solution.x)
    return solution.x, W_new, h(W_new)[0]


# %% [markdown]
# 外层循环逐步提高对环的惩罚，直到图满足光滑的 DAG 约束，随后按阈值剔除小系数，得到便于解读的稀疏图。


# %%
def notears_linear(
    X: np.ndarray,
    lambda1: float = 0.1,
    max_iter: int = 100,
    h_tol: float = 1e-8,
    rho_max: float = 1e16,
    w_threshold: float = 0.3,
) -> np.ndarray:
    # 中文说明
    # 用增广拉格朗日法进行 NOTEARS 线性 DAG 学习（Zheng 等，2018）。
    #
    # 在光滑无环约束 h(W) = 0 下最小化带 L1 惩罚的最小二乘目标。各子问题将权重分解为正、负部分 (W+, W-)，使 L1 项在新表示下可微，再以 L-BFGS-B 求解；随后逐步提高 rho，直到满足约束。
    """NOTEARS linear DAG learning via the augmented Lagrangian (Zheng et al., 2018).

    The L1-penalized least-squares objective is minimized under the smooth
    acyclicity constraint ``h(W) = 0``. Each subproblem is solved with L-BFGS-B
    over the ``(W+, W-)`` positive-part split that makes the L1 term
    differentiable, then ``rho`` is escalated until the constraint is met.
    """
    n, d = X.shape
    loss, h = _notears_objectives(X, n, d)
    rho, alpha, h_val = 1.0, 0.0, np.inf
    w_est = np.zeros(2 * d * d)
    W_est = np.zeros((d, d))

    for _ in range(max_iter):
        while rho < rho_max:
            w_new, W_new, h_new = _solve_notears_subproblem(w_est, d, loss, h, rho, alpha, lambda1)
            if h_new > 0.25 * h_val:
                rho *= 10
            else:
                break
        w_est, W_est, h_val = w_new, W_new, h_new
        alpha += rho * h_val
        if h_val <= h_tol or rho >= rho_max:
            break

    W_est[np.abs(W_est) < w_threshold] = 0
    return W_est


# %% [markdown]
# <a id="3-var-lingam-combining-var-with-non-gaussianity"></a>
#
# ## 3. VAR-LiNGAM：结合向量自回归与非高斯性
#
# **VAR-LiNGAM** 将线性非高斯无环模型扩展到时间序列：
# 1. 拟合 VAR 模型，捕捉滞后关系。
# 2. 对残差应用独立成分分析（ICA），识别即时因果排序。
# 3. 与高斯方法不同，利用非高斯性进行识别。
#
# 先显式拟合岭回归 VAR 作为筛查，以展示滞后回归这一步；随后使用 `causal-learn` 的完整 VAR-LiNGAM 实现发现结构。

# %% [markdown]
# <a id="explicit-var-screen"></a>
#
# ### 显式 VAR 筛查
#
# 一阶滞后的岭回归 VAR 有意作为一个简单参照。它估计用于预测的滞后系数，不声称解决 LiNGAM 的 ICA 排列与尺度识别问题。


# %%
def ridge_var_screen(
    X: np.ndarray,
    threshold: float = 0.1,
) -> np.ndarray:
    # 中文说明
    # 估计一阶滞后的岭回归 VAR 系数矩阵，供后续比较。
    """Estimate a one-lag ridge VAR coefficient matrix for comparison."""
    _, d = X.shape
    Y = X[1:]
    X_lagged = X[:-1]

    B_lag = np.zeros((d, d))
    for j in range(d):
        model = Ridge(alpha=1.0)
        model.fit(X_lagged, Y[:, j])
        B_lag[j, :] = model.coef_

    B_lag[np.abs(B_lag) < threshold] = 0
    return B_lag


# %% [markdown]
# <a id="library-implementation-causal-learn"></a>
#
# ### 使用 causal-learn 的库实现
#
# `causal-learn` 提供可用于生产的 `VARLiNGAM` 实现：先拟合所要求的一阶滞后 VAR，再对新息应用 DirectLiNGAM 得到即时排序，还可按需剪枝，三行代码即可完成。


# %%
def var_lingam_library(
    X: np.ndarray,
    lags: int = 1,
    threshold: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 通过 causal-learn 运行 VAR-LiNGAM：完整的 VAR 拟合加针对残差的 DirectLiNGAM。
    """VAR-LiNGAM via causal-learn: proper VAR + DirectLiNGAM on residuals."""
    model = VARLiNGAM(lags=lags, criterion=None, prune=True, random_state=SEED)
    model.fit(X)

    B0 = model.adjacency_matrices_[0].copy()
    B_lag = model.adjacency_matrices_[1].copy()

    B0[np.abs(B0) < threshold] = 0
    B_lag[np.abs(B_lag) < threshold] = 0
    return B0, B_lag


# %% [markdown]
# <a id="4-block-bootstrap-for-stability-analysis"></a>
#
# ## 4. 用分块自助法评估稳定性
#
# 连续优化所得的 DAG 对噪声敏感。使用保留自相关的分块自助重采样，通过统计各条边出现的频率评估稳定性。


# %%
def block_bootstrap_indices(n: int, block_size: int = 20) -> np.ndarray:
    # 中文说明
    # 生成保留时间依赖性的分块自助样本索引。
    #
    # 参数：
    #     n：时间序列长度。
    #     block_size：各连续区块的大小。
    #
    # 返回：
    #     自助重采样后的索引。
    """
    Generate block bootstrap indices preserving temporal dependence.

    Args:
        n: Length of time series
        block_size: Size of contiguous blocks

    Returns:
        Bootstrapped indices
    """
    n_blocks = n // block_size + 1
    # 有放回地抽取区块
    block_starts = np.random.randint(0, n - block_size + 1, size=n_blocks)
    # 拼接区块
    indices = np.concatenate([np.arange(start, start + block_size) for start in block_starts])
    return indices[:n]  # 截取至原始长度


# %% [markdown]
# 将加权邻接矩阵转换为边集合，用于评估与稳定性计数。


# %%
def extract_edges(W: np.ndarray, labels: list, threshold: float = 0.0) -> set:
    # 中文说明
    # 从邻接矩阵提取边，返回元组集合。
    """Extract edges from adjacency matrix as set of tuples."""
    edges = set()
    for i in range(len(labels)):
        for j in range(len(labels)):
            if abs(W[i, j]) > threshold:
                edges.add((labels[i], labels[j]))
    return edges


# %% [markdown]
# <a id="5-synthetic-validation-with-known-ground-truth"></a>
#
# ## 5. 用真实结构已知的合成数据验证
#
# 应用到真实数据之前，先在因果结构已知的合成数据上验证方法，衡量精确率与灵敏度。

# %% [markdown]
# 生成器采用 NOTEARS 针对的线性结构方程模型（Zheng 等，2018）：每个变量在单位尺度下带有等方差噪声，沿已知 DAG X0 -> X1 -> X2、X0 -> X2、X2 -> X3 -> X4 累积上游系数的影响。下游变量继承父节点的方差，因此方差排序与因果排序一致，仅凭观测数据便可识别方向。

# %%
print("\n=== SYNTHETIC VALIDATION ===\n")

n_synthetic = SYNTHETIC_SAMPLE_SIZE if SYNTHETIC_SAMPLE_SIZE > 0 else N_SAMPLES
TRUE_EDGES = {(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)}

np.random.seed(SEED)
X_syn = np.zeros((n_synthetic, 5))
X_syn[:, 0] = np.random.randn(n_synthetic)
X_syn[:, 1] = 0.8 * X_syn[:, 0] + np.random.randn(n_synthetic)
X_syn[:, 2] = 0.7 * X_syn[:, 0] + 0.8 * X_syn[:, 1] + np.random.randn(n_synthetic)
X_syn[:, 3] = 0.9 * X_syn[:, 2] + np.random.randn(n_synthetic)
X_syn[:, 4] = 0.8 * X_syn[:, 3] + np.random.randn(n_synthetic)

# %%
# 运行 NOTEARS，对照已知真值计算精确率与灵敏度
W_syn = notears_linear(X_syn, lambda1=0.05, max_iter=50)
discovered_edges = extract_edges(W_syn, list(range(5)))

tp = len(discovered_edges & TRUE_EDGES)
fp = len(discovered_edges - TRUE_EDGES)
fn = len(TRUE_EDGES - discovered_edges)
precision = tp / max(len(discovered_edges), 1)
sensitivity = tp / len(TRUE_EDGES)
f1_score = 2 * precision * sensitivity / max(precision + sensitivity, 1e-6)

print(f"  Discovered: {discovered_edges}")
print(f"  TP={tp}, FP={fp}, FN={fn}")
# 显示文字：精确率：`{precision:.1%}`，灵敏度：`{sensitivity:.1%}`，F1：`{f1_score:.2f}`
print(f"  Precision: {precision:.1%}, Sensitivity: {sensitivity:.1%}, F1: {f1_score:.2f}")

SYNTHETIC_RESULTS = {"precision": precision, "sensitivity": sensitivity, "f1": f1_score}

# %% [markdown]
# <a id="6-load-financial-time-series-data"></a>
#
# ## 6. 加载金融时间序列数据
#
# 用多资产 ETF 收益数据发现因果结构。

# %%
print("\n=== LOADING DATA ===\n")

# 配置
ASSETS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "EEM", "XLF"]

# 加载 ETF 数据
etf_data = load_etfs()

# 按资产和日期范围筛选
start_dt = datetime.fromisoformat(START_DATE)
end_dt = datetime.fromisoformat(END_DATE)

etf_data = etf_data.filter(
    (pl.col("symbol").is_in(ASSETS))
    & (pl.col("timestamp") >= start_dt)
    & (pl.col("timestamp") <= end_dt)
)


# %%
# 透视成宽表
prices = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
)

# 保留常规表格变换在 Polars 中完成，只在后面的估计器接口和显示环节转换为 NumPy 或 pandas。
ASSETS = [asset for asset in ASSETS if asset in prices.columns]
returns = prices.select(
    "timestamp",
    *[(pl.col(asset) / pl.col(asset).shift(1) - 1).alias(asset) for asset in ASSETS],
).drop_nulls()

if RETURN_SAMPLE_LIMIT > 0:
    returns = returns.tail(RETURN_SAMPLE_LIMIT)

# 显示文字：资产：`{ASSETS}`
print(f"Assets: {ASSETS}")
sample_start = datetime.fromisoformat(str(returns["timestamp"].min()))
sample_end = datetime.fromisoformat(str(returns["timestamp"].max()))
# 显示文字：样本期间：`{sample_start}` 至 `{sample_end}`
print(f"Sample period: {sample_start} to {sample_end}")
# 显示文字：观测数：`{len(returns)}`
print(f"Observations: {len(returns)}")

# 保留原始收益，使每个自助样本都可以重新拟合自己的缩放器。下方的全样本变换仅用于描述整个时期的估计。
X_raw = returns.select(ASSETS).to_numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# 显示文字：数据形状：`{X.shape}`
print(f"\nData shape: {X.shape}")

# %% [markdown]
# <a id="7-apply-notears-with-bootstrap-stability"></a>
#
# ## 7. 运行 NOTEARS 并检验自助重采样稳定性

# %%
print("\n=== NOTEARS CAUSAL DISCOVERY WITH STABILITY ===\n")

# 在完整数据上运行 NOTEARS
lambda1 = NOTEARS_LAMBDA1
W_notears = notears_linear(X, lambda1=lambda1, max_iter=NOTEARS_MAX_ITER)

# 创建邻接矩阵数据框
adj_df = pd.DataFrame(W_notears, index=ASSETS, columns=ASSETS)

# 显示文字：发现的邻接矩阵（NOTEARS）：
print("Discovered Adjacency Matrix (NOTEARS):")
display(adj_df.round(3))

# 统计全样本边数
full_sample_edges = extract_edges(W_notears, ASSETS)
n_edges = len(full_sample_edges)
# 显示文字：发现的边总数：`{n_edges}`
print(f"\nTotal edges discovered: {n_edges}")

# 自助重采样稳定性分析
# 显示文字：自助重采样稳定性（`{N_BOOTSTRAP}` 次迭代）……
print(f"\nBootstrap stability ({N_BOOTSTRAP} iterations)...")
edge_counts = defaultdict(int)
progress_step = max(N_BOOTSTRAP // 10, 1)
for b in range(N_BOOTSTRAP):
    boot_indices = block_bootstrap_indices(len(X), BLOCK_SIZE)
    X_boot = StandardScaler().fit_transform(X_raw[boot_indices])
    W_boot = notears_linear(X_boot, lambda1=lambda1, max_iter=BOOTSTRAP_MAX_ITER)
    for i, source in enumerate(ASSETS):
        for j, target in enumerate(ASSETS):
            if abs(W_boot[i, j]) > 0:
                edge_counts[(source, target)] += 1
    if (b + 1) % progress_step == 0 or b + 1 == N_BOOTSTRAP:
        # 显示文字：已完成 `{b + 1}`／`{N_BOOTSTRAP}` 次自助样本拟合
        print(f"  completed {b + 1}/{N_BOOTSTRAP} bootstrap fits")

# %%
# 报告各边稳定性
bootstrap_edges = []
for edge, count in sorted(edge_counts.items(), key=lambda x: -x[1]):
    freq = count / N_BOOTSTRAP
    if freq >= 0.3:
        in_full_sample = edge in full_sample_edges
        print(
            f"  {edge[0]} → {edge[1]}: {freq:.0%} "
            f"({'CONSENSUS' if freq >= 0.5 else 'sample-sensitive'}, "
            f"{'full graph' if in_full_sample else 'bootstrap only'})"
        )
        bootstrap_edges.append(
            {
                "Source": edge[0],
                "Target": edge[1],
                "Frequency": freq,
                "Consensus": freq >= 0.5,
                "In_Full_Sample": in_full_sample,
            }
        )

n_consensus = sum(1 for e in bootstrap_edges if e["Consensus"])
n_confirmed = sum(1 for e in bootstrap_edges if e["Consensus"] and e["In_Full_Sample"])
# 显示文字：在自助重采样中获得共识的边（>=50%）：`{n_consensus}`
print(f"\nBootstrap-consensus edges (>=50%): {n_consensus}")
# 显示文字：由自助重采样确认的全样本边：`{n_confirmed}`／`{n_edges}`
print(f"Full-sample edges confirmed by bootstrap: {n_confirmed} / {n_edges}")

# %% [markdown]
# <a id="8-apply-var-lingam-for-time-series-structure"></a>
#
# ## 8. 用 VAR-LiNGAM 识别时间序列结构
#
# 在同一份数据上比较显式岭回归 VAR 筛查和 `causal-learn` 的结构估计。只有库实现使用了 DirectLiNGAM，因此重合的边说明预测性筛查和结构模型的结果在这些关系上一致。

# %%
print("\n=== RIDGE-VAR LAGGED SCREEN ===\n")

B_lag_screen = ridge_var_screen(X, threshold=0.1)

# 显示文字：滞后预测系数（B1，滞后 1 期）：
print("Lagged Predictive Coefficients (B1, lag-1):")
display(pd.DataFrame(B_lag_screen, index=ASSETS, columns=ASSETS).round(3))

# %%
# 显示文字：=== VAR-LiNGAM：CAUSAL-LEARN 库实现 ===
print("\n=== VAR-LiNGAM: CAUSAL-LEARN LIBRARY ===\n")

B0, B_lag = var_lingam_library(X, lags=1, threshold=0.1)

inst_df = pd.DataFrame(B0, index=ASSETS, columns=ASSETS)
lag_df = pd.DataFrame(B_lag, index=ASSETS, columns=ASSETS)

# 显示文字：即时效应（B0）：
print("Instantaneous Effects (B0):")
display(inst_df.round(3))
# 显示文字：滞后效应（B1，滞后 1 期）：
print("\nLagged Effects (B1, lag-1):")
display(lag_df.round(3))

# %% [markdown]
# 比较不同实现给出的边是否一致。

# %%
screen_lag_edges = set()
for i in range(len(ASSETS)):
    for j in range(len(ASSETS)):
        if abs(B_lag_screen[j, i]) > 0:
            screen_lag_edges.add((ASSETS[i], ASSETS[j]))

library_lag_edges = set()
for i in range(len(ASSETS)):
    for j in range(len(ASSETS)):
        if abs(B_lag[j, i]) > 0:
            library_lag_edges.add((ASSETS[i], ASSETS[j]))

shared = screen_lag_edges & library_lag_edges
# 显示文字：仅岭回归筛查发现的边：`{len(screen_lag_edges - library_lag_edges)}`
print(f"Ridge-screen-only edges: {len(screen_lag_edges - library_lag_edges)}")
# 显示文字：仅 VAR-LiNGAM 发现的边：`{len(library_lag_edges - screen_lag_edges)}`
print(f"VAR-LiNGAM-only edges: {len(library_lag_edges - screen_lag_edges)}")
# 显示文字：双方都发现的边：`{len(shared)}`
print(f"Shared edges: {len(shared)}")

# %%
# 识别滞后因果候选边（来自库实现）
lag_edges = []
for i, source in enumerate(ASSETS):
    for j, target in enumerate(ASSETS):
        if abs(B_lag[j, i]) > 0:  # B_lag[j,i] 表示 t-1 时刻的 i → t 时刻的 j
            lag_edges.append(
                {
                    "Source": f"{source}(t-1)",
                    "Target": f"{target}(t)",
                    "Weight": B_lag[j, i],
                }
            )

if lag_edges:
    lag_edges_df = pd.DataFrame(lag_edges).sort_values("Weight", key=abs, ascending=False)
    # 显示文字：发现的滞后因果候选边（causal-learn VARLiNGAM）：
    print("\nDiscovered Lagged Causal Edges (causal-learn VARLiNGAM):")
    display(lag_edges_df.head(10))

# %% [markdown]
# <a id="9-pcmci-on-the-same-universe"></a>
#
# ## 9. 在相同资产范围上运行 PCMCI
#
# `07_tigramite_time_series` 在 4 项资产（SPY、IEF、GLD、VIX）上运行 PCMCI。为公平比较，这里改在上文 NOTEARS、VAR-LiNGAM 和 Granger 使用的同一个 7 资产面板上运行。

# %%
print("\n=== PCMCI ON 7-ASSET PANEL ===\n")

dataframe = pp.DataFrame(X, var_names=ASSETS)
parcorr = ParCorr(significance="analytic")
pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr)
pcmci_results = pcmci.run_pcmci(tau_max=MAX_LAG, pc_alpha=0.05)

# 对所有“源变量、目标变量、滞后阶数”假设统一校正。7 × 7 × 3 的检验族共有 147 项检验，其中包括各序列自身的滞后值。
p_matrix = pcmci_results["p_matrix"]
val_matrix = pcmci_results["val_matrix"]
n_vars = len(ASSETS)
total_possible = n_vars * n_vars * MAX_LAG
lagged_p = p_matrix[:, :, 1 : MAX_LAG + 1]
_, pcmci_q_flat, _, _ = multipletests(lagged_p.reshape(-1), alpha=0.05, method="fdr_bh")
pcmci_q_matrix = pcmci_q_flat.reshape(lagged_p.shape)

# %% [markdown]
# 仅保留经 FDR 校正后显著的滞后连接，再汇总其条件关联的强度。它们仍是候选连接，尚不能解释为已经识别的因果效应。

# %%
pcmci_sig_links = 0
pcmci_link_details = []
effect_sizes = []

for i, source in enumerate(ASSETS):
    for j, target in enumerate(ASSETS):
        for tau in range(1, MAX_LAG + 1):
            q_value = pcmci_q_matrix[i, j, tau - 1]
            if q_value < 0.05:
                pcmci_sig_links += 1
                effect_sizes.append(abs(val_matrix[i, j, tau]))
                pcmci_link_details.append(
                    f"  {source}(t-{tau}) → {target}: "
                    f"val={val_matrix[i, j, tau]:.3f}, q={q_value:.4f}"
                )

# %% [markdown]
# 比较校正前后的发现数，并报告通过校正的连接的效应大小。

# %%
pcmci_raw_links = int((lagged_p < 0.05).sum())
# 显示文字：5% 水平下未经校正即显著的滞后连接：`{pcmci_raw_links}`／`{total_possible}`
print(f"Raw significant lagged links at 5%: {pcmci_raw_links}/{total_possible}")
# 显示文字：5% 水平下经 FDR 校正仍显著的滞后连接：`{pcmci_sig_links}`／`{total_possible}`
print(f"FDR-significant lagged links at 5%: {pcmci_sig_links}/{total_possible}")
for detail in sorted(pcmci_link_details):
    print(detail)

if effect_sizes:
    effect_sizes = np.array(effect_sizes)
    # 显示文字：效应大小（偏相关绝对值）：最小值=`{effect_sizes.min():.3f}`，中位数=`{np.median(effect_sizes):.3f}`，最大值=`{effect_sizes.max():.3f}`
    print(
        f"\nEffect sizes (|partial corr|): min={effect_sizes.min():.3f}, "
        f"median={np.median(effect_sizes):.3f}, max={effect_sizes.max():.3f}"
    )
    # 显示文字：|val| > 0.10 的连接数：`{(effect_sizes > 0.1).sum()}`
    print(f"Links with |val| > 0.10: {(effect_sizes > 0.10).sum()}")

# %% [markdown]
# <a id="10-compare-with-granger-causality-fdr-corrected"></a>
#
# ## 10. 与 Granger 因果检验比较（FDR 校正后）
#
# **多重检验校正**：
# - 7 项资产产生 42 个有向变量对（$i \rightarrow j$，其中 $i \neq j$）。
# - 对每一对做一次联合检验，检验截至第 5 阶滞后的全部系数。
# - 在全部 42 项变量对检验上用 Benjamini–Hochberg 校正控制 FDR。

# %%
# 逐对进行 Granger 因果检验
print("\n=== GRANGER CAUSALITY WITH FDR CORRECTION ===\n")

all_granger_tests = []
max_lag_granger = GRANGER_MAX_LAG
n_pairs = len(ASSETS) * (len(ASSETS) - 1)

for i, source in enumerate(ASSETS):
    for j, target in enumerate(ASSETS):
        if i != j:
            data = returns.select([target, source]).to_numpy()
            with redirect_stdout(io.StringIO()):
                result = grangercausalitytests(data, maxlag=max_lag_granger)
            joint_p = result[max_lag_granger][0]["ssr_ftest"][1]
            all_granger_tests.append(
                {
                    "Source": source,
                    "Target": target,
                    "P_value_raw": joint_p,
                }
            )

# 显示文字：已完成 `{len(all_granger_tests)}` 项变量对 Granger 检验
print(f"Computed {len(all_granger_tests)} pairwise Granger tests")
assert len(all_granger_tests) == n_pairs

# %%
# 应用 FDR 校正（Benjamini–Hochberg）
granger_edges = []
if all_granger_tests:
    granger_df = pd.DataFrame(all_granger_tests)
    rejected, p_corrected, _, _ = multipletests(
        granger_df["P_value_raw"].values, method="fdr_bh", alpha=0.05
    )
    granger_df["P_value_FDR"] = p_corrected
    granger_df["Significant_FDR"] = rejected

    n_raw = sum(granger_df["P_value_raw"] < 0.05)
    n_fdr = sum(rejected)
    # 显示文字：未经校正显著：`{n_raw}`，FDR 校正后显著：`{n_fdr}`
    print(f"  Uncorrected significant: {n_raw}, FDR-corrected: {n_fdr}")

    significant_edges = granger_df[granger_df["Significant_FDR"]].sort_values("P_value_FDR")
    if len(significant_edges) > 0:
        # 显示文字：FDR 校正后显著的 Granger 边：
        print("\nFDR-Significant Granger Edges:")
        display(significant_edges[["Source", "Target", "P_value_raw", "P_value_FDR"]])
        granger_edges = significant_edges.to_dict("records")
    else:
        # 显示文字：没有边通过 FDR 校正。
        print("\nNo edges survive FDR correction.")

# %% [markdown]
# <a id="11-method-summary-and-comparison"></a>
#
# ## 11. 方法汇总与比较

# %%
print("\n=== METHOD SUMMARY ===\n")

methods_summary = {
    "Method": ["NOTEARS", "VAR-LiNGAM", "Granger (FDR)", "PCMCI"],
    "Type": ["Continuous DAG", "ICA-based", "Predictive test", "Constraint-based"],
    "Edges_Found": [
        n_edges,
        int(np.sum(np.abs(B_lag) > 0)),
        len(granger_edges) if "granger_edges" in dir() else "N/A",
        pcmci_sig_links,
    ],
    "Key_Assumption": [
        "Linear equal-error SEM, acyclicity",
        "Linear non-Gaussian SEM, no latent confounding",
        "Stationarity, correctly specified lag order",
        "Stationarity, causal sufficiency, faithfulness",
    ],
    "Strengths": [
        "Differentiable, scalable",
        "ICA identification",
        "Simple, well-understood",
        "Rigorous CI tests",
    ],
}

summary_df = pd.DataFrame(methods_summary)
display(summary_df)

# %% [markdown]
# 这些计数无法直接互换：NOTEARS 报告同期边，VAR-LiNGAM 报告滞后结构边，Granger 报告有向变量对，PCMCI 报告“源变量、目标变量、滞后阶数”连接。尽管如此，数量差异仍能说明结论如何依赖估计目标与识别假设。

# %%
fig_counts = go.Figure(
    go.Bar(
        x=summary_df["Method"],
        y=summary_df["Edges_Found"],
        marker_color=[COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]],
        text=summary_df["Edges_Found"],
        textposition="outside",
        hovertemplate="%{x}: %{y}<extra></extra>",
    )
)
# 显示文字：发现方法
# 显示文字：入选的边、变量对或滞后连接（数量）
fig_counts.update_layout(
    title=dict(
        text="Edges selected by each discovery method",
        x=0.02,
        xanchor="left",
    ),
    xaxis_title="Discovery method",
    yaxis_title="Selected edges, pairs, or lagged links (count)",
    showlegend=False,
)
fig_counts.update_yaxes(rangemode="tozero")
# 显示文字：每种方法一根柱，分别为 NOTEARS、VAR-LiNGAM、Granger 和 PCMCI，显示所选边、有向变量对或滞后连接的数量，柱顶标有计数。四个数字统计的对象不同，不能相互替代。
show_plotly_with_alt(
    fig_counts,
    "Bar chart with one bar per discovery method - NOTEARS, VAR-LiNGAM, Granger and PCMCI - "
    "showing how many edges, directed pairs or lagged links each selected, with the count "
    "printed above each bar. The four quantities are counts of different objects and are not "
    "interchangeable.",
)

# %% [markdown]
# <a id="12-visualize-discovered-causal-graph"></a>
#
# ## 12. 绘制发现的候选因果图


# %%
def _add_directed_edge(fig, x0, y0, x1, y1, mid_x, mid_y, color, width, hover):
    # 中文说明
    # 用弧线和箭头标注画出一条有向边。
    """Render one directed edge with a curved segment and arrow annotation."""
    dx, dy = x1 - x0, y1 - y0
    distance = np.hypot(dx, dy)
    node_padding = 0.14
    start_x = x0 + node_padding * dx / distance
    start_y = y0 + node_padding * dy / distance
    end_x = x1 - node_padding * dx / distance
    end_y = y1 - node_padding * dy / distance
    fig.add_trace(
        go.Scatter(
            x=[start_x, mid_x, end_x],
            y=[start_y, mid_y, end_y],
            mode="lines",
            line=dict(color=color, width=width),
            hoverinfo="text",
            hovertext=hover,
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=end_x,
        y=end_y,
        ax=mid_x,
        ay=mid_y,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.0,
        arrowwidth=width,
        arrowcolor=color,
    )


# %% [markdown]
# 遍历邻接矩阵元素，只绘制非零有向边。


# %%
def _add_graph_edges(fig, W, labels, x_nodes, y_nodes, stability=None):
    # 中文说明
    # 添加有向边，可按稳定性着色。
    """Add directed edges with optional stability coloring."""
    for i in range(len(labels)):
        for j in range(len(labels)):
            if abs(W[i, j]) <= 0:
                continue
            weight = W[i, j]
            edge_key = (labels[i], labels[j])
            has_stability = stability and edge_key in stability
            if has_stability:
                stability_value = stability[edge_key]
                color = COLORS["positive"] if stability_value >= 0.5 else COLORS["amber"]
            else:
                stability_value = None
                color = COLORS["positive"] if weight > 0 else COLORS["negative"]
            width = min(max(abs(weight) * 3, 1.5), 4)
            mid_x = (x_nodes[i] + x_nodes[j]) / 2 + 0.1 * (y_nodes[j] - y_nodes[i])
            mid_y = (y_nodes[i] + y_nodes[j]) / 2 - 0.1 * (x_nodes[j] - x_nodes[i])
            hover = f"{labels[i]} → {labels[j]}: {weight:.3f}"
            if stability_value is not None:
                hover += f" ({stability_value:.0%})"
            _add_directed_edge(
                fig,
                x_nodes[i],
                y_nodes[i],
                x_nodes[j],
                y_nodes[j],
                mid_x,
                mid_y,
                color,
                width,
                hover,
            )


# %% [markdown]
# 根据发现的加权邻接矩阵构建环形网络视图。


# %%
def create_causal_graph_viz(
    W: np.ndarray,
    labels: list,
    title: str,
    stability: dict = None,
) -> go.Figure:
    # 中文说明
    # 将因果图绘制为环形网络。
    """Create circular network visualization of a causal graph."""
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    x_nodes, y_nodes = np.cos(angles), np.sin(angles)

    fig = go.Figure()
    _add_graph_edges(fig, W, labels, x_nodes, y_nodes, stability)

    fig.add_trace(
        go.Scatter(
            x=x_nodes,
            y=y_nodes,
            mode="markers+text",
            marker=dict(size=40, color=COLORS["blue"]),
            text=labels,
            textposition="middle center",
            textfont=dict(size=10, color=COLORS["silver"]),
            hoverinfo="text",
            hovertext=labels,
            showlegend=False,
        )
    )
    # 边的稳定性或符号只通过颜色编码，因此必须在图中注明；若没有图例，两种颜色的箭头对读者并无明确含义。
    key = (
        [("Recovered in most resamples", "positive"), ("Recovered in few", "amber")]
        if stability
        else [("Positive weight", "positive"), ("Negative weight", "negative")]
    )
    for name, color in key:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=COLORS[color], width=3),
                name=name,
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="left", x=0),
        height=520,
        width=720,
        margin=dict(l=40, r=40, t=80, b=60),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


# %% [markdown]
# 第一张网络图显示 NOTEARS 的同期边，悬停标签给出自助重采样频率。第二张显示结构 VAR-LiNGAM 保留的滞后边。

# %%
edge_stability_dict = {edge: edge_counts.get(edge, 0) / N_BOOTSTRAP for edge in full_sample_edges}

fig1 = create_causal_graph_viz(
    W_notears,
    ASSETS,
    "Contemporaneous edges NOTEARS retains, coloured by bootstrap frequency",
    stability=edge_stability_dict,
)
# 显示文字：网络图沿椭圆排列各资产，每项资产是一个带标签的圆点。全样本 NOTEARS 拟合保留的每条同期边对应一支箭头，粗细表示边权重；颜色区分是否在多数分块自助样本中重新发现，图下图例说明对应关系。悬停可读到每条边的权重与自助重采样频率。若某资产没有保留的边，它仍显示在椭圆上，但不与其他资产相连。
show_plotly_with_alt(
    fig1,
    "Network diagram with the assets placed around an ellipse, one labelled disc each, and "
    "an arrow for every contemporaneous edge the NOTEARS fit retains on the full sample. "
    "Arrow thickness follows the edge weight and arrow colour separates edges recovered in "
    "most block-bootstrap resamples from the rest, as the legend below the plot states. Each "
    "arrow's hover label carries its weight and its bootstrap frequency, and an asset the "
    "fit gives no retained edge sits on the ellipse unconnected.",
)

# causal-learn 的 VAR-LiNGAM 拟合得到的滞后效应
n_var_lagged = int(np.sum(np.abs(B_lag) > 0))
fig2 = create_causal_graph_viz(
    B_lag.T,
    ASSETS,
    "Lagged edges VAR-LiNGAM retains after pruning",
)
# 显示文字：网络图沿用相同资产及位置，剪枝后的 VAR-LiNGAM 每保留一条滞后边，就画一支箭头。箭头颜色区分正、负系数，图下图例说明对应关系；粗细表示系数大小，悬停标签显示数值。剪枝后没有滞后边的资产仍留在椭圆上，呈孤立节点。
show_plotly_with_alt(
    fig2,
    "Network diagram with the same assets in the same positions, and an arrow for every "
    "lagged edge the pruned VAR-LiNGAM fit retains. Arrow colour separates positive from "
    "negative coefficients, as the legend below the plot states, thickness follows the "
    "coefficient's size, and the hover label carries its value. An asset the pruned fit "
    "leaves with no lagged edge sits on the ellipse unconnected.",
)

# %% [markdown]
# <a id="13-interpretation-hypotheses-for-further-investigation"></a>
#
# ## 13. 解读：有待进一步调查的假设
#
# **请特别注意**：发现的边是**待检验的假设**，尚未证明因果关系。
#
# <a id="validation-steps-before-any-trading-use"></a>
#
# ### 用于交易前的验证步骤
#
# 1. **样本外检验**：按时间划分数据，在训练集发现结构，在测试集验证。
# 2. **自助重采样稳定性**：仅考虑在多数自助样本中都能重现的边。
# 3. **多方法共识**：考察 NOTEARS、VAR-LiNGAM 与 Granger 都能确认的边。
# 4. **经济依据**：这一关系在经济上说得通吗？
# 5. **DML／BSTS 验证**：使用适当的因果推断方法估计效应幅度。
#
# <a id="why-edges-may-be-spurious"></a>
#
# ### 边可能是虚假的原因
#
# - **遗漏混杂因素**：共同宏观因子驱动两种资产。
# - **非平稳性**：市场状态变化使边权重恒定的假设失效。
# - **样本依赖**：结果对所选时期敏感。
# - **超参数敏感性**：不同的 λ 会产生不同的图。

# %%
print("\n=== INTERPRETATION: HYPOTHESES FOR INVESTIGATION ===\n")

# 找出最稳健的关系
# 显示文字：最稳健的发现：
print("Most Robust Findings:")

# 仅报告既出现在全样本图中、又在至少一半自助样本中重现的边。
robust_edges = []
for e in bootstrap_edges:
    if e["Consensus"] and e["In_Full_Sample"]:
        source, target = e["Source"], e["Target"]
        i, j = ASSETS.index(source), ASSETS.index(target)
        weight = W_notears[i, j]
        robust_edges.append(
            {
                "Edge": f"{source} → {target}",
                "Weight": weight,
                "Bootstrap_Freq": e["Frequency"],
            }
        )

if robust_edges:
    robust_df = pd.DataFrame(robust_edges).sort_values("Bootstrap_Freq", ascending=False)
    display(robust_df)
else:
    # 显示文字：没有边达到稳定性阈值（自助重采样频率 ≥50%）。
    print("No edges meet stability threshold (≥50% bootstrap frequency).")
    # 显示文字：这提示结果对样本高度敏感，应谨慎解读。
    print("This suggests high sensitivity to sample - proceed with caution.")


# %% [markdown]
# <a id="14-key-takeaways"></a>
#
# ## 14. 要点回顾
#
# - **方法改变了筛选对象。** NOTEARS 估计同期结构，时间序列方法则选择滞后连接或具有预测性的变量对。
# - **多重性校正显著减少图中的连接。** 对全部 PCMCI“源、目标、滞后”假设以及各固定阶数的 Granger 变量对检验分别进行 FDR 校正。
# - **单看自助重采样频率还不够。** 要报告一条稳健的 NOTEARS 边，它必须同时出现在全样本图中，并出现在至少一半重新拟合的自助样本图中。
# - **每条发现的边都仍是假设。** 潜在混杂、非平稳性、阈值敏感性，以及完全缺少样本外检验，都妨碍将这些发现直接用于交易解释。
#
# 接下来，用 `09_adia_causal_benchmark` 考察拥有大量带标签的合成图时，监督式结构发现能学到什么。另请参阅第 15 章第 15.6 节。
