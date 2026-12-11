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
# <a id="chapter-5-classical-simulation-methods"></a>
#
# # 第 5 章：经典模拟方法
#
# **Docker 镜像**：`ml4t`
#
# **目的**：实现并比较生成合成金融数据的经典蒙特卡洛方法，为后续通过学习得到的生成模型打下基础。
#
# 本笔记本介绍如何用成熟的蒙特卡洛方法生成合成金融数据，重点是这些方法的**工作原理**。我们先讲解数学基础和具体实现，再演示如何在生产环境中直接调用现成的库。
#
# <a id="why-simulate"></a>
#
# ## 为什么要模拟？
#
# 市场走势有无穷多种可能，历史市场数据只记录了其中的**一条路径**。模拟可以生成其他可能的情景，用于：
#
# 1. **风险管理**：计算风险价值（VaR）、进行压力测试、评估尾部风险
# 2. **回测**：在历史经验之外的情景中验证策略
# 3. **数据增强**：扩大用于训练机器学习模型的数据集
# 4. **隐私保护**：在不暴露专有信号的情况下共享合成数据
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# 1. 从零开始**实现**每种经典随机模型
# 2. **解释**各模型的假设和局限
# 3. 根据应用场景**选择**合适的模型
# 4. 在生产环境中**使用**库提供的实现
#
# **对应书中内容**：第 5 章第 5.3 节（经典模拟基准）
#
# **前置要求**：掌握概率论和随机过程的基础知识，熟悉 NumPy 数组操作。需要用到第 2 章的 ETF 数据（`load_etfs()`）。
#
# <a id="notebook-structure"></a>
#
# ## 笔记本结构
#
# 1. **第 1 部分**：连续时间价格模型（GBM、跳跃扩散、OU、Heston）
# 2. **第 2 部分**：离散时间波动率模型（GARCH 及其校准）
# 3. **第 3 部分**：自助法（独立同分布自助法、分块自助法、平稳自助法）
# 4. **第 4 部分**：模型比较
#
# <a id="statistical-note"></a>
#
# ## 统计说明
#
# 为与连续时间随机微分方程（SDE）保持一致，全文均使用**对数收益率**：
# - 对数收益率：$r_t = \ln(S_t / S_{t-1})$
# - 峰度均采用 **Fisher 峰度（超额峰度）**：高斯分布的超额峰度 = 0
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Glasserman, P. (2003).《金融工程中的蒙特卡洛方法》（Monte Carlo Methods in Financial Engineering）
# - Politis, D. & Romano, J. (1994).《平稳自助法》（The Stationary Bootstrap）
# - Cont, R. (2001).《资产收益率的经验性质：典型事实》（Empirical Properties of Asset Returns: Stylized Facts）
# - Heston, S. (1993).《随机波动率下期权定价的闭式解》（A Closed-Form Solution for Options with Stochastic Volatility）

# %%
# 中文说明
# 经典模拟方法 - 随机模型的教学实现。
"""Classical Simulation Methods - Educational implementation of stochastic models."""

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import seaborn as sns
from arch import arch_model
from arch.bootstrap import IIDBootstrap, MovingBlockBootstrap, StationaryBootstrap
from ml4t.data.providers import SyntheticProvider
from plotly.subplots import make_subplots
from scipy.stats import kurtosis, norm, skew
from statsmodels.tsa.stattools import acf

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
N_PATHS = 200
N_BOOTSTRAP_REPLICATES = 200

# %% [markdown]
# 下文所有随机数生成器均由 `SEED` 派生，因此修改这个参数会影响笔记本中的每次模拟，而不只是那些恰好读取了全局变量的模拟。`STREAMS` 为每种用途指定一个独立的随机数流，`stream()` 返回对应的生成器。

# %%
set_global_seeds(SEED)

STREAMS = (
    "gbm",
    "jump_diffusion",
    "mean_reversion",
    "heston",
    "garch",
    "model_paths",
    "iid_bootstrap",
    "block_bootstrap",
    "stationary_bootstrap",
    "bootstrap_replicates",
)
_SEED_SEQUENCES = dict(zip(STREAMS, np.random.SeedSequence(SEED).spawn(len(STREAMS)), strict=True))


def stream(name: str) -> np.random.Generator:
    # 中文说明
    # 返回专供 *name* 使用的独立随机数生成器。
    """Return the independent generator reserved for *name*."""
    return np.random.default_rng(_SEED_SEQUENCES[name])


# %% [markdown]
# ---
# <a id="part-1-continuous-time-price-models"></a>
#
# # 第 1 部分：连续时间价格模型
#
# 这些模型用随机微分方程（SDE）描述价格动态。
# 各模型刻画的市场现象有所不同：
#
# | 模型 | 主要特征 | 最适用的场景 |
# |-------|-------------|----------|
# | **GBM** | 价格服从对数正态分布，波动率恒定 | 期权定价、基准模型 |
# | **跳跃扩散** | 偶尔出现极端价格变动 | 暴跌情景、尾部风险 |
# | **均值回归** | 价格向均衡水平回归 | 价差、大宗商品、利率 |
# | **Heston** | 随机波动率 | 波动率曲面、杠杆效应 |
#
# 我们从零开始实现每个模型，使用局部随机数生成器以确保结果可复现，然后演示等效的库调用。

# %% [markdown]
# <a id="geometric-brownian-motion"></a>
#
# ## 几何布朗运动
#
# 几何布朗运动是量化金融的基础。价格 $S$ 遵循以下随机微分方程：
#
# $$dS = \mu S \, dt + \sigma S \, dW$$
#
# 其中：
# - $\mu$ = 漂移率（预期年收益率）
# - $\sigma$ = 波动率（年化）
# - $dW$ = 维纳过程（布朗运动）的增量
#
# <a id="key-properties"></a>
#
# ### 主要性质
#
# - **对数收益率服从高斯分布**：$\ln(S_{t+1}/S_t) \sim N((\mu - \sigma^2/2)\Delta t, \sigma^2 \Delta t)$
# - **价格服从对数正态分布**：价格始终为正，不会跌至零以下
# - **无记忆性**：未来收益率与过去的收益率独立（无自相关）
# - **波动率恒定**：每天的波动率都相同（不符合现实）
#
# <a id="discretization-euler-maruyama"></a>
#
# ### 离散化（Euler-Maruyama 法）
#
# $$S_{t+\Delta t} = S_t \exp\left((\mu - \frac{\sigma^2}{2}) \Delta t + \sigma \sqrt{\Delta t} \, Z\right)$$
#
# 其中 $Z \sim N(0,1)$。


# %%
def simulate_gbm(
    n_steps: int,
    mu: float,
    sigma: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 生成几何布朗运动的价格路径。
    #
    # 参数
    # ----------
    # n_steps : int
    #     时间步数
    # mu : float
    #     年漂移率（预期收益率）
    # sigma : float
    #     年波动率
    # S0 : float
    #     初始价格
    # dt : float
    #     时间步长（日频为 1/252）
    # rng : np.random.Generator, 可选
    #     用于复现结果的随机数生成器
    #
    # 返回值
    # -------
    # np.ndarray
    #     长度为 n_steps + 1 的价格路径
    """
    Generate Geometric Brownian Motion price path.

    Parameters
    ----------
    n_steps : int
        Number of time steps
    mu : float
        Annual drift (expected return)
    sigma : float
        Annual volatility
    S0 : float
        Initial price
    dt : float
        Time step (1/252 for daily)
    rng : np.random.Generator, optional
        Random number generator for reproducibility

    Returns
    -------
    np.ndarray
        Price path of length n_steps + 1
    """
    if rng is None:
        rng = np.random.default_rng()

    # 从标准正态分布中抽样
    Z = rng.standard_normal(n_steps)

    # 每个时间步的对数收益率
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    # 累加得到对数价格，再取指数
    log_prices = np.cumsum(log_returns)
    prices = S0 * np.exp(log_prices)

    # 在序列开头插入初始价格
    return np.insert(prices, 0, S0)


# %% [markdown]
# <a id="gbm-simulation"></a>
#
# ### GBM 模拟
#
# 生成两年的日频数据（504 个交易日），并检查收益率分布。超额峰度应接近零：根据 GBM 的模型设定，对数收益率服从高斯分布，任何偏离都来自单条路径的抽样噪声。

# %%
GBM_MU, GBM_SIGMA = 0.08, 0.20
N_STEPS = 504

gbm_prices = simulate_gbm(n_steps=N_STEPS, mu=GBM_MU, sigma=GBM_SIGMA, rng=stream("gbm"))
gbm_returns = np.diff(np.log(gbm_prices))

# 显示文字：GBM 模拟：`{len(gbm_prices)}` 个价格观测值
print(f"GBM simulation: {len(gbm_prices)} prices")
# 显示文字：年化收益率：`{gbm_returns.mean() * 252:.2%}`
print(f"Annualized return: {gbm_returns.mean() * 252:.2%}")
# 显示文字：年化波动率：`{gbm_returns.std() * np.sqrt(252):.2%}`
print(f"Annualized volatility: {gbm_returns.std() * np.sqrt(252):.2%}")
# 显示文字：偏度：`{skew(gbm_returns):.4f}`（高斯分布：0）
print(f"Skewness: {skew(gbm_returns):.4f} (Gaussian: 0)")
# 显示文字：超额峰度：`{kurtosis(gbm_returns, fisher=True, bias=False):.4f}`（高斯分布：0）
print(f"Excess kurtosis: {kurtosis(gbm_returns, fisher=True, bias=False):.4f} (Gaussian: 0)")

# %% [markdown]
# <a id="library-usage-gbm"></a>
#
# ### 库的用法：GBM
#
# `SyntheticProvider` 由 `ml4t-data` 包提供，通过 OHLCV 接口生成相同的随机过程。它使用自己的随机数生成器抽样，因此生成的路径不会与自行实现的路径逐步吻合；两者应当一致的是抽样所依据的分布。GBM 是该接口唯一开放全部参数（`annual_return`、`annual_volatility`）的模型，因此只有在这种情况下，两种实现模拟的是同一过程，可以比较各自的样本矩。

# %%
provider = SyntheticProvider(
    model="gbm", annual_return=GBM_MU, annual_volatility=GBM_SIGMA, seed=SEED
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_gbm_returns = np.diff(np.log(df["close"].to_numpy()))

# 显示文字：SyntheticProvider GBM：`{len(df)}` 根 K 线
print(f"SyntheticProvider GBM: {len(df)} bars")
# 显示文字：已实现年化波动率：`{provider_gbm_returns.std() * np.sqrt(252):.3f}`
print(f"  realized annual volatility: {provider_gbm_returns.std() * np.sqrt(252):.3f}")
# 显示文字：自行实现，相同参数：`{gbm_returns.std() * np.sqrt(252):.3f}`
print(f"  from-scratch, same parameters: {gbm_returns.std() * np.sqrt(252):.3f}")
print(f"  requested: {GBM_SIGMA:.3f}")

# %% [markdown]
# <a id="gbm-limitations"></a>
#
# ### GBM 的局限
#
# GBM 假设收益率**独立同分布且服从高斯分布**，这与金融收益率中观察到的以下“典型事实”相矛盾：
#
# 1. **肥尾**：实际收益率的超额峰度为正（极端值比高斯分布更常见）
# 2. **波动率聚集**：高波动日之后往往又是高波动日
# 3. **杠杆效应**：负收益率往往会提高未来的波动率
#
# 尽管有这些局限，GBM 因便于解析求解，仍是期权定价（Black-Scholes）的主力模型。

# %% [markdown]
# <a id="jump-diffusion-merton"></a>
#
# ## 跳跃扩散（Merton）
#
# 通过复合泊松过程，在 GBM 中加入偶发的极端价格变动：
#
# $$dS = \mu S \, dt + \sigma S \, dW + S(e^Y - 1) \, dN$$
#
# 其中：
# - $dN$ = 强度为 $\lambda$ 的泊松过程（强度以每年跳跃次数计）
# - $Y \sim N(\mu_J, \sigma_J^2)$ = 对数跳幅
#
# <a id="drift-compensator"></a>
#
# ### 漂移补偿项
#
# 为确保 $\mu$ 表示包含跳跃在内的*总*预期收益率，我们从漂移中减去跳跃的预期贡献：
#
# $$k = \mathbb{E}[e^Y - 1] = \exp(\mu_J + \tfrac{1}{2}\sigma_J^2) - 1$$
#
# <a id="discretization"></a>
#
# ### 离散化
#
# $$S_{t+\Delta t} = S_t \exp\left((\mu - \lambda k - \frac{\sigma^2}{2}) \Delta t
#   + \sigma \sqrt{\Delta t} Z + \sum_{i=1}^{N_t} Y_i\right)$$
#
# 其中 $N_t \sim \text{Poisson}(\lambda \Delta t)$。


# %%
def simulate_jump_diffusion(
    n_steps: int,
    mu: float,
    sigma: float,
    lambda_: float,
    mu_jump: float,
    sigma_jump: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 生成经过漂移补偿的 Merton 跳跃扩散价格路径。
    #
    # 参数
    # ----------
    # n_steps : int
    #     时间步数
    # mu : float
    #     年总漂移率（含跳跃的贡献）
    # sigma : float
    #     年波动率（扩散部分）
    # lambda_ : float
    #     跳跃强度（每年的预期跳跃次数）
    # mu_jump : float
    #     对数跳幅 Y ~ N(mu_jump, sigma_jump^2) 的均值
    # sigma_jump : float
    #     对数跳幅的标准差
    # S0 : float
    #     初始价格
    # dt : float
    #     时间步长
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # np.ndarray
    #     长度为 n_steps + 1 的价格路径
    """
    Generate Merton jump-diffusion price path with compensated drift.

    Parameters
    ----------
    n_steps : int
        Number of time steps
    mu : float
        Total annual drift (including jump contribution)
    sigma : float
        Annual volatility (diffusion part)
    lambda_ : float
        Jump intensity (expected jumps per year)
    mu_jump : float
        Mean of log jump size Y ~ N(mu_jump, sigma_jump^2)
    sigma_jump : float
        Std of log jump size
    S0 : float
        Initial price
    dt : float
        Time step
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    np.ndarray
        Price path of length n_steps + 1
    """
    if rng is None:
        rng = np.random.default_rng()

    # 跳跃补偿项：使用 E[e^Y - 1]，使 mu 仍表示总预期收益率
    k = np.exp(mu_jump + 0.5 * sigma_jump**2) - 1

    # 漂移经过补偿的扩散分量
    Z = rng.standard_normal(n_steps)
    drift_compensated = mu - lambda_ * k - 0.5 * sigma**2
    diffusion = drift_compensated * dt + sigma * np.sqrt(dt) * Z

    # 跳跃分量：复合泊松过程
    N_jumps = rng.poisson(lambda_ * dt, n_steps)
    jump_component = np.zeros(n_steps)

    # 向量化处理：对发生跳跃的时间步，抽取各次跳跃的对数跳幅并求和
    steps_with_jumps = np.where(N_jumps > 0)[0]
    for t in steps_with_jumps:
        jump_sizes = rng.normal(mu_jump, sigma_jump, N_jumps[t])
        jump_component[t] = np.sum(jump_sizes)

    # 合并各分量并构建价格路径
    log_returns = diffusion + jump_component
    log_prices = np.cumsum(log_returns)
    prices = S0 * np.exp(log_prices)

    return np.insert(prices, 0, S0)


# %% [markdown]
# <a id="jump-diffusion-simulation"></a>
#
# ### 跳跃扩散模拟
#
# 模拟时将对数跳幅的均值设为负数，使跳跃分布整体向下偏移，但仍允许双向跳跃：由于对数跳幅服从高斯分布，仍有少数跳跃向上。代码单元会直接输出这一比例，无需读者自行推断。补偿项由模拟所用的同一组参数计算，无需重新输入，因此修改任一参数后，输出的诊断信息仍与当前模型一致。

# %%
JD_MU, JD_SIGMA = 0.08, 0.15
JD_LAMBDA, JD_MU_JUMP, JD_SIGMA_JUMP = 5.0, -0.03, 0.04

jd_prices = simulate_jump_diffusion(
    n_steps=N_STEPS,
    mu=JD_MU,
    sigma=JD_SIGMA,
    lambda_=JD_LAMBDA,
    mu_jump=JD_MU_JUMP,
    sigma_jump=JD_SIGMA_JUMP,
    rng=stream("jump_diffusion"),
)
jd_returns = np.diff(np.log(jd_prices))

k = np.exp(JD_MU_JUMP + 0.5 * JD_SIGMA_JUMP**2) - 1
# 显示文字：跳跃扩散模拟：`{len(jd_prices)}` 个价格观测值
print(f"Jump-Diffusion simulation: {len(jd_prices)} prices")
upward_jump_share = norm.sf(0, loc=JD_MU_JUMP, scale=JD_SIGMA_JUMP)
# 显示文字：平均跳幅：`{k:.2%}`（中位数 `{np.exp(JD_MU_JUMP) - 1:.2%}`）
print(f"Mean jump size: {k:.2%} (median {np.exp(JD_MU_JUMP) - 1:.2%})")
# 显示文字：向上跳跃占比：`{upward_jump_share:.1%}`；跳跃强度为每年 `{JD_LAMBDA:.0f}` 次
print(f"Upward jumps: {upward_jump_share:.1%}; intensity {JD_LAMBDA:.0f} per year")
# 显示文字：跳跃补偿项 k：`{k:.4f}`（从漂移中扣除）
print(f"Jump compensator k: {k:.4f} (subtracted from drift)")
# 显示文字：年化收益率：`{jd_returns.mean() * 252:.2%}`
print(f"Annualized return: {jd_returns.mean() * 252:.2%}")
# 显示文字：年化波动率：`{jd_returns.std() * np.sqrt(252):.2%}`
print(f"Annualized volatility: {jd_returns.std() * np.sqrt(252):.2%}")
print(f"Skewness: {skew(jd_returns):.4f}")
# 显示文字：超额峰度：`{kurtosis(jd_returns, fisher=True, bias=False):.4f}`（因跳跃而 > 0）
print(f"Excess kurtosis: {kurtosis(jd_returns, fisher=True, bias=False):.4f} (> 0 from jumps)")

# %% [markdown]
# <a id="library-usage-jump-diffusion"></a>
#
# ### 库的用法：跳跃扩散
#
# 数据提供器的 `gbm_jump` 模型**并非**上面的模型。它只开放 `annual_return` 和 `annual_volatility` 两个参数。跳跃强度在内部固定为每年五次，跳幅的**均值为零**。对称跳跃会产生肥尾，但不产生偏度；上面整体向下偏移的跳跃则会同时产生肥尾和偏度。输出的偏度显示了这一区别，因此，如果研究重点是不对称性，就有理由自行实现跳跃过程。

# %%
provider = SyntheticProvider(
    model="gbm_jump", annual_return=JD_MU, annual_volatility=JD_SIGMA, seed=SEED
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_jd_returns = np.diff(np.log(df["close"].to_numpy()))

# 显示文字：SyntheticProvider gbm_jump：`{len(df)}` 根 K 线
print(f"SyntheticProvider gbm_jump: {len(df)} bars")
# 显示文字：偏度，数据提供器（跳幅均值为零）：  `{skew(provider_jd_returns):+.3f}`
print(f"  skewness, provider (zero-mean jumps):  {skew(provider_jd_returns):+.3f}")
# 显示文字：偏度，自行实现（跳幅均值为负）：`{skew(jd_returns):+.3f}`
print(f"  skewness, from scratch (negative mean): {skew(jd_returns):+.3f}")

# %% [markdown]
# <a id="mean-reversion-ornstein-uhlenbeck"></a>
#
# ## 均值回归（Ornstein-Uhlenbeck）
#
# 价格趋向长期均衡水平 $\theta$：
#
# $$d(\log S) = \kappa(\theta - \log S) \, dt + \sigma \, dW$$
#
# 其中：
# - $\kappa$ = 均值回归速度
# - $\theta$ = 长期均值（对数价格水平）
# - 半衰期：$t_{1/2} = \ln(2) / \kappa$
#
# <a id="key-properties"></a>
#
# ### 主要性质
#
# - **平稳性**：价格围绕均衡水平波动
# - **无趋势**：无法刻画牛市或熊市
# - **负自相关**：今天的价格变动在次日会有部分反转
#
# <a id="discretization-options"></a>
#
# ### 离散化方法
#
# **Euler-Maruyama 法**（近似）：
# $$X_{t+\Delta t} = X_t + \kappa(\theta - X_t)\Delta t + \sigma\sqrt{\Delta t} Z$$
#
# **精确转移**（OU 过程的闭式解）：
# $$X_{t+\Delta t} = \theta + (X_t - \theta)e^{-\kappa\Delta t}
#   + \sigma\sqrt{\frac{1 - e^{-2\kappa\Delta t}}{2\kappa}} Z$$
#
# 我们实现这两种方法，以比较离散化误差。


# %%
def simulate_mean_reversion_euler(
    n_steps: int,
    kappa: float,
    theta: float,
    sigma: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 使用 Euler-Maruyama 离散化方法生成 OU 过程。
    #
    # 参数
    # ----------
    # n_steps : int
    #     时间步数
    # kappa : float
    #     均值回归速度（年化）
    # theta : float
    #     长期均值（对数价格水平）
    # sigma : float
    #     波动率（年化）
    # S0 : float
    #     初始价格
    # dt : float
    #     时间步长
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # np.ndarray
    #     长度为 n_steps + 1 的价格路径
    """
    Generate OU process using Euler-Maruyama discretization.

    Parameters
    ----------
    n_steps : int
        Number of time steps
    kappa : float
        Mean reversion speed (annualized)
    theta : float
        Long-term mean (log-price level)
    sigma : float
        Volatility (annualized)
    S0 : float
        Initial price
    dt : float
        Time step
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    np.ndarray
        Price path of length n_steps + 1
    """
    if rng is None:
        rng = np.random.default_rng()

    log_prices = np.zeros(n_steps + 1)
    log_prices[0] = np.log(S0)

    Z = rng.standard_normal(n_steps)

    for t in range(n_steps):
        log_prices[t + 1] = (
            log_prices[t] + kappa * (theta - log_prices[t]) * dt + sigma * np.sqrt(dt) * Z[t]
        )

    return np.exp(log_prices)


# %% [markdown]
# <a id="exact-transition-density"></a>
#
# ### 精确转移密度
#
# OU 过程的转移密度有闭式表达式，用它模拟可以完全消除离散化误差。我们实现两种方法以比较精度。


# %%
def simulate_mean_reversion_exact(
    n_steps: int,
    kappa: float,
    theta: float,
    sigma: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 使用精确转移密度生成 OU 过程。
    #
    # 精确解完全消除了离散化误差。
    """
    Generate OU process using exact transition density.

    The exact solution eliminates discretization error entirely.
    """
    if rng is None:
        rng = np.random.default_rng()

    log_prices = np.zeros(n_steps + 1)
    log_prices[0] = np.log(S0)

    # 预先计算常数
    exp_neg_kappa_dt = np.exp(-kappa * dt)
    std_dev = sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))

    Z = rng.standard_normal(n_steps)

    for t in range(n_steps):
        log_prices[t + 1] = theta + (log_prices[t] - theta) * exp_neg_kappa_dt + std_dev * Z[t]

    return np.exp(log_prices)


# %% [markdown]
# <a id="mean-reversion-simulation"></a>
#
# ### 均值回归模拟
#
# 半衰期直接由回归速度算出，无需另行输入，因此会随该参数的变化而更新。接下来，让 Euler 法和精确法使用**同一**串随机冲击：两者按相同顺序在每个时间步取一个标准正态随机数，因此两条路径之间的差异完全来自离散化误差，其差值恰好可以衡量这一误差。

# %%
MR_KAPPA, MR_SIGMA = 2.0, 0.15
MR_EQUILIBRIUM = 100.0

mr_prices = simulate_mean_reversion_exact(
    n_steps=N_STEPS,
    kappa=MR_KAPPA,
    theta=np.log(MR_EQUILIBRIUM),
    sigma=MR_SIGMA,
    rng=stream("mean_reversion"),
)
mr_returns = np.diff(np.log(mr_prices))

half_life_days = np.log(2) / MR_KAPPA * 252
# 显示文字：均值回归模拟（精确法）：`{len(mr_prices)}` 个价格观测值
print(f"Mean-Reversion (exact) simulation: {len(mr_prices)} prices")
# 显示文字：半衰期：`{half_life_days:.0f}` 个交易日
print(f"Half-life: {half_life_days:.0f} trading days")
# 显示文字：期末价格：`{mr_prices[-1]:.2f}`（均衡价格：`{MR_EQUILIBRIUM:.0f}`）
print(f"Final price: {mr_prices[-1]:.2f} (equilibrium: {MR_EQUILIBRIUM:.0f})")
# 显示文字：收益率的 1 阶自相关系数：`{np.corrcoef(mr_returns[:-1], mr_returns[1:])[0, 1]:.4f}`
print(f"Return autocorr(1): {np.corrcoef(mr_returns[:-1], mr_returns[1:])[0, 1]:.4f}")

mr_euler = simulate_mean_reversion_euler(
    n_steps=N_STEPS,
    kappa=MR_KAPPA,
    theta=np.log(MR_EQUILIBRIUM),
    sigma=MR_SIGMA,
    rng=stream("mean_reversion"),
)
max_diff = np.max(np.abs(mr_prices - mr_euler))
# 显示文字：相同冲击下，Euler 法与精确法的最大价格差：`{max_diff:.4f}`
print(f"Euler vs exact, same shocks, max price difference: {max_diff:.4f}")

# %% [markdown]
# <a id="library-usage-mean-reversion"></a>
#
# ### 库的用法：均值回归
#
# 数据提供器的 `mean_revert` 模型使对数价格向 `log(base_price)` 回归，因此可以设定均衡水平。下面的调用将均衡价格设为 `MR_EQUILIBRIUM`，与自行实现的路径一致。无法设定的是回归速度：其值由库在内部固定，恰巧等于上面 `MR_KAPPA` 的取值，因此两条路径在这里的吻合是巧合，并非模型设计所保证的结果。对价差或利率建模时，回归速度通常正是要拟合的参数，因此自行实现的模型仍有用处。

# %%
provider = SyntheticProvider(
    model="mean_revert", annual_volatility=MR_SIGMA, base_price=MR_EQUILIBRIUM, seed=SEED
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_mr_close = df["close"].to_numpy()

# 显示文字：SyntheticProvider mean_revert：`{len(df)}` 根 K 线
print(f"SyntheticProvider mean_revert: {len(df)} bars")
# 显示文字：平均价格：`{provider_mr_close.mean():.2f}`（均衡价格 `{MR_EQUILIBRIUM:.0f}`）
print(f"  mean price: {provider_mr_close.mean():.2f} (equilibrium {MR_EQUILIBRIUM:.0f})")
# 显示文字：自行实现所得的平均价格：`{mr_prices.mean():.2f}`
print(f"  from-scratch mean price: {mr_prices.mean():.2f}")

# %% [markdown]
# <a id="heston-stochastic-volatility"></a>
#
# ## Heston 模型（随机波动率）
#
# 波动率本身也是随机的，其变化由单独的均值回归过程描述：
#
# $$dS = \mu S \, dt + \sqrt{v} S \, dW_S$$
# $$dv = \kappa(\theta - v) \, dt + \xi \sqrt{v} \, dW_v$$
# $$\text{Corr}(dW_S, dW_v) = \rho$$
#
# 其中：
# - $v$ = 瞬时方差
# - $\kappa$ = 方差的均值回归速度
# - $\theta$ = 长期方差
# - $\xi$ = 波动率的波动率（“vol of vol”）
# - $\rho$ = 价格冲击与方差冲击之间的相关系数（杠杆效应）
#
# <a id="key-properties"></a>
#
# ### 主要性质
#
# - **随机波动率**：波动率的变化不可预测
# - **杠杆效应**：$\rho < 0$ 意味着价格下跌会提高波动率
# - **肥尾**：源于波动率的随机性
# - **波动率聚集**：源于方差的均值回归
# - **Feller 条件**：$2\kappa\theta > \xi^2$ 可防止方差触及零
#
# <a id="discretization-full-truncation-euler"></a>
#
# ### 离散化：全截断 Euler 法
#
# 为处理可能出现的负方差，我们使用**全截断**：在漂移项和扩散项中统一使用 $\max(v, 0)$。


# %%
def simulate_heston(
    n_steps: int,
    mu: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 使用全截断 Euler 法生成 Heston 随机波动率模型的路径。
    #
    # 全截断法先用 max(v, 0) 处理当前方差，再计算漂移项和扩散项，确保两项使用一致的方差值。
    #
    # 参数
    # ----------
    # n_steps : int
    #     时间步数
    # mu : float
    #     漂移率
    # v0 : float
    #     初始方差
    # kappa : float
    #     方差的均值回归速度
    # theta : float
    #     长期方差
    # xi : float
    #     方差的波动率（vol of vol）
    # rho : float
    #     价格冲击与方差冲击之间的相关系数
    # S0 : float
    #     初始价格
    # dt : float
    #     时间步长
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # tuple[np.ndarray, np.ndarray]
    #     价格路径和方差路径
    #
    # 说明
    # ----
    # 在生产环境中，可考虑使用 Andersen 的 QE 格式，该格式在边界附近精度更高。
    """
    Generate Heston stochastic volatility path using full truncation Euler.

    Full truncation applies max(v, 0) to the current variance before
    computing both drift and diffusion terms, ensuring consistency.

    Parameters
    ----------
    n_steps : int
        Number of time steps
    mu : float
        Drift
    v0 : float
        Initial variance
    kappa : float
        Variance mean-reversion speed
    theta : float
        Long-term variance
    xi : float
        Volatility of variance (vol of vol)
    rho : float
        Correlation between price and variance shocks
    S0 : float
        Initial price
    dt : float
        Time step
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Price path and variance path

    Note
    ----
    For production use, consider Andersen's QE scheme which has better
    accuracy near the boundary.
    """
    if rng is None:
        rng = np.random.default_rng()

    prices = np.zeros(n_steps + 1)
    variance = np.zeros(n_steps + 1)
    prices[0] = S0
    variance[0] = v0

    sqrt_dt = np.sqrt(dt)

    for t in range(n_steps):
        # 全截断：先将方差限制在下界以上（含下界），再计算各项
        v_t = max(variance[t], 0)
        sqrt_v_t = np.sqrt(v_t)

        # 相互关联的布朗运动
        Z1 = rng.standard_normal()
        Z2 = rng.standard_normal()
        W_v = Z1
        W_S = rho * Z1 + np.sqrt(1 - rho**2) * Z2

        # 更新方差（全截断 Euler 法）
        variance[t + 1] = v_t + kappa * (theta - v_t) * dt + xi * sqrt_v_t * sqrt_dt * W_v
        # 对结果施加下界，以供下一次迭代使用
        variance[t + 1] = max(variance[t + 1], 0)

        # 更新价格
        prices[t + 1] = prices[t] * np.exp((mu - 0.5 * v_t) * dt + sqrt_v_t * sqrt_dt * W_S)

    return prices, variance


# %% [markdown]
# <a id="heston-simulation"></a>
#
# ### Heston 模拟
#
# 方差从长期水平开始，因此长期波动率等于 `HESTON_THETA` 的平方根。
#
# Feller 条件 $2\kappa\theta > \xi^2$ 决定方差能否触及零。低于该条件的阈值时，方差有正概率触及零，但零不是吸收态：漂移项 $\kappa(\theta - v)$ 在方差为零时为正，会推动方差回升。这是同一模型的另一种有效参数情形，许多拟合得到的 Heston 参数都属于这种情形。这里的参数满足该条件，所以连续时间过程中的方差始终严格为正。断言读取的就是模拟使用的那些具名参数，因此，如果修改后的参数落入另一种情形，断言就会在此处失败，以免图中展示的情形悄然改变。
#
# 满足该条件只说明连续时间过程的性质，并不保证离散化结果也具有这一性质。无论参数如何设置，一步 Euler 更新都有可能给出负方差，因此无论是否满足该条件，`simulate_heston` 都会在零处截断。

# %%
HESTON_MU = 0.05
HESTON_KAPPA, HESTON_THETA, HESTON_XI, HESTON_RHO = 5.0, 0.04, 0.3, -0.7

feller_lhs = 2 * HESTON_KAPPA * HESTON_THETA
feller_rhs = HESTON_XI**2
assert feller_lhs > feller_rhs, (
    f"Feller condition violated: 2*kappa*theta={feller_lhs:.3f} <= xi^2={feller_rhs:.3f}"
)

heston_prices, heston_var = simulate_heston(
    n_steps=N_STEPS,
    mu=HESTON_MU,
    v0=HESTON_THETA,
    kappa=HESTON_KAPPA,
    theta=HESTON_THETA,
    xi=HESTON_XI,
    rho=HESTON_RHO,
    rng=stream("heston"),
)
heston_returns = np.diff(np.log(heston_prices))

# 显示文字：Heston 模拟：`{len(heston_prices)}` 个价格观测值
print(f"Heston simulation: {len(heston_prices)} prices")
# 显示文字：长期波动率：`{np.sqrt(HESTON_THETA):.1%}`
print(f"Long-run volatility: {np.sqrt(HESTON_THETA):.1%}")
# 显示文字：Feller 条件：2*kappa*theta = `{feller_lhs:.2f}` > xi^2 = `{feller_rhs:.2f}`
print(f"Feller: 2*kappa*theta = {feller_lhs:.2f} > xi^2 = {feller_rhs:.2f}")
# 显示文字：已实现波动率范围：`{np.sqrt(heston_var).min():.1%}` 至 `{np.sqrt(heston_var).max():.1%}`
print(f"Realized vol range: {np.sqrt(heston_var).min():.1%} to {np.sqrt(heston_var).max():.1%}")
assert heston_var.min() >= 0, "full truncation should keep variance non-negative"
# 显示文字：超额峰度：`{kurtosis(heston_returns, fisher=True, bias=False):.4f}`
print(f"Excess kurtosis: {kurtosis(heston_returns, fisher=True, bias=False):.4f}")

# %% [markdown]
# <a id="library-usage-heston"></a>
#
# ### 库的用法：Heston
#
# 除初始方差外，数据提供器开放了 Heston 模型的全部参数。与上面的设定一样，它始终以长期水平方差 `heston_theta` 作为初始方差。传入全部四个参数后，数据提供器模拟的就是同一随机过程，因此两条路径的已实现波动率应在抽样噪声范围内一致。如果沿用 `heston_kappa` 的默认值，实际模拟的就会是另一种回归速度更慢的方差过程，而这一变化不会得到提示。

# %%
provider = SyntheticProvider(
    model="heston",
    annual_return=HESTON_MU,
    heston_kappa=HESTON_KAPPA,
    heston_theta=HESTON_THETA,
    heston_xi=HESTON_XI,
    heston_rho=HESTON_RHO,
    seed=SEED,
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_heston_returns = np.diff(np.log(df["close"].to_numpy()))

# 显示文字：SyntheticProvider heston：`{len(df)}` 根 K 线
print(f"SyntheticProvider heston: {len(df)} bars")
# 显示文字：已实现年化波动率：`{provider_heston_returns.std() * np.sqrt(252):.3f}`
print(f"  realized annual volatility: {provider_heston_returns.std() * np.sqrt(252):.3f}")
# 显示文字：自行实现，相同参数：`{heston_returns.std() * np.sqrt(252):.3f}`
print(f"  from-scratch, same parameters: {heston_returns.std() * np.sqrt(252):.3f}")
# 显示文字：长期波动率水平 sqrt(theta)：`{np.sqrt(HESTON_THETA):.3f}`
print(f"  long-run level sqrt(theta): {np.sqrt(HESTON_THETA):.3f}")

# %% [markdown]
# ---
# <a id="part-2-discrete-time-volatility-model-garch"></a>
#
# # 第 2 部分：离散时间波动率模型（GARCH）
#
# 与上面的连续时间随机微分方程不同，GARCH 是描述条件方差的**离散时间模型**。它刻画收益率的波动率如何随过去的冲击而演变。
#
# ## GARCH(1,1)
#
# $$r_t = \mu + \sigma_t \varepsilon_t, \quad \varepsilon_t \sim N(0,1)$$
# $$\sigma^2_t = \omega + \alpha (r_{t-1} - \mu)^2 + \beta \sigma^2_{t-1}$$
#
# 其中：
# - $\mu$ = 无条件平均收益率（漂移）
# - $\omega$ = 基础方差（截距项）
# - $\alpha$ = 对近期冲击的反应（消息影响）
# - $\beta$ = 过去方差的持续性（记忆）
# - 平稳性要求满足 $\alpha + \beta < 1$
#
# <a id="key-properties"></a>
#
# ### 主要性质
#
# - **波动率聚集**：$\beta > 0$ 表示波动率具有持续性
# - **肥尾**：源于波动率随时间变化
# - **波动率均值回归**：无条件方差 = $\omega / (1 - \alpha - \beta)$
# - **杠杆效应**：需使用非对称扩展模型（GJR-GARCH、EGARCH）
#
# <a id="garch-vs-heston"></a>
#
# ### GARCH 与 Heston 的比较
#
# | 比较维度 | GARCH | Heston |
# |--------|-------|--------|
# | 时间 | 离散 | 连续 |
# | 杠杆效应 | 需要扩展模型 | 模型内置（$\rho$） |
# | 校准 | 根据数据进行极大似然估计 | 根据期权曲面校准 |
# | 解析求解 | 适用范围有限 | 有半闭式解 |
#
# <a id="calibration-fitting-garch-to-data"></a>
#
# ## 校准：用数据拟合 GARCH
#
# 对于前面的随机微分方程，我们自行**选定**参数（漂移率、波动率）；对于 GARCH，通常用极大似然估计对历史数据进行**拟合**。

# %%
# 加载 SPY 收益率以校准 GARCH 模型
etf_data = load_etfs()
spy_close = (
    etf_data.filter(pl.col("symbol") == "SPY")
    .sort("timestamp")
    .select("close")
    .to_series()
    .to_numpy()
)

# 以百分比计算对数收益率（遵循 arch 库的约定，与使用 exp(cumsum) 重建价格的方法一致）
spy_log_returns_pct = np.diff(np.log(spy_close)) * 100

# 显示文字：SPY 对数收益率：`{len(spy_log_returns_pct)}` 个观测值
print(f"SPY log-returns: {len(spy_log_returns_pct)} observations")
# 显示文字：日均值：`{spy_log_returns_pct.mean():.4f}`%
print(f"Mean: {spy_log_returns_pct.mean():.4f}% daily")
print(f"Std: {spy_log_returns_pct.std():.4f}%")

# %% [markdown]
# <a id="fit-garch11-to-spy"></a>
#
# ### 用 SPY 收益率拟合 GARCH(1,1)

# %%
# 拟合 GARCH(1,1) 模型
am = arch_model(spy_log_returns_pct, mean="Constant", vol="GARCH", p=1, q=1)
res = am.fit(disp="off")

# 提取校准后的参数
mu_fit = res.params["mu"]
omega_fit = res.params["omega"]
alpha_fit = res.params["alpha[1]"]
beta_fit = res.params["beta[1]"]

# 显示文字：校准后的 GARCH(1,1) 参数：
print("Calibrated GARCH(1,1) parameters:")
# 显示文字：mu（日均收益率）：     `{mu_fit:.6f}`%
print(f"  mu (mean):     {mu_fit:.6f}% daily")
print(f"  omega:         {omega_fit:.6f}")
# 显示文字：alpha（消息影响）：  `{alpha_fit:.4f}`
print(f"  alpha (news):  {alpha_fit:.4f}")
# 显示文字：beta（记忆）： `{beta_fit:.4f}`
print(f"  beta (memory): {beta_fit:.4f}")
print(f"  persistence:   {alpha_fit + beta_fit:.4f}")
# 显示文字：无条件日波动率：`{np.sqrt(omega_fit / (1 - alpha_fit - beta_fit)):.4f}`%
print(f"  unconditional vol: {np.sqrt(omega_fit / (1 - alpha_fit - beta_fit)):.4f}% daily")

# %% [markdown]
# <a id="simulate-from-calibrated-parameters"></a>
#
# ### 使用校准后的参数进行模拟
#
# 现在可以使用拟合得到的参数模拟新的路径。


# %%
def simulate_garch(
    n_steps: int,
    mu: float,
    omega: float,
    alpha: float,
    beta: float,
    sigma0: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 生成包含均值项的 GARCH(1,1) 收益率序列。
    #
    # 参数
    # ----------
    # n_steps : int
    #     时间步数
    # mu : float
    #     平均收益率（与 omega 的单位相同）
    # omega : float
    #     基础方差（截距项）
    # alpha : float
    #     冲击系数（消息影响）
    # beta : float
    #     持续性系数
    # sigma0 : float, 可选
    #     初始波动率。若为 None，则使用无条件波动率。
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # tuple[np.ndarray, np.ndarray]
    #     收益率路径和波动率路径
    """
    Generate GARCH(1,1) return series with mean.

    Parameters
    ----------
    n_steps : int
        Number of time steps
    mu : float
        Mean return (same units as omega)
    omega : float
        Base variance (intercept)
    alpha : float
        Shock coefficient (news impact)
    beta : float
        Persistence coefficient
    sigma0 : float, optional
        Initial volatility. If None, use unconditional volatility.
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Returns and volatility paths
    """
    if rng is None:
        rng = np.random.default_rng()

    # 无条件方差
    uncond_var = omega / (1 - alpha - beta)
    if sigma0 is None:
        sigma0 = np.sqrt(uncond_var)

    returns = np.zeros(n_steps)
    sigma = np.zeros(n_steps)
    sigma[0] = sigma0

    for t in range(n_steps):
        # 生成包含均值项的收益率
        eps = rng.standard_normal()
        returns[t] = mu + sigma[t] * eps

        # 更新下一期的波动率
        if t < n_steps - 1:
            shock = returns[t] - mu  # 收益率与均值之差
            sigma[t + 1] = np.sqrt(omega + alpha * shock**2 + beta * sigma[t] ** 2)

    return returns, sigma


# %% [markdown]
# <a id="garch-simulation-from-calibrated-parameters"></a>
#
# ### 使用校准后的参数进行 GARCH 模拟
#
# 使用 SPY 数据拟合得到的参数生成一条合成路径，并将该路径的样本矩与相应的校准值比较。

# %%
garch_log_returns_pct, garch_vol = simulate_garch(
    n_steps=N_STEPS,
    mu=mu_fit,
    omega=omega_fit,
    alpha=alpha_fit,
    beta=beta_fit,
    rng=stream("garch"),
)

garch_log_returns = garch_log_returns_pct / 100
garch_prices = 100 * np.exp(np.cumsum(np.insert(garch_log_returns, 0, 0)))

# 显示文字：GARCH 模拟（用 SPY 数据校准）：`{len(garch_prices)}` 个价格观测值
print(f"GARCH simulation (calibrated to SPY): {len(garch_prices)} prices")
# 显示文字：模拟年收益率：`{garch_log_returns.mean() * 252:.2%}`
print(f"Simulated annual return: {garch_log_returns.mean() * 252:.2%}")
# 显示文字：模拟年波动率：`{garch_log_returns.std() * np.sqrt(252):.1%}`
print(f"Simulated annual vol: {garch_log_returns.std() * np.sqrt(252):.1%}")
# 显示文字：超额峰度：`{kurtosis(garch_log_returns, fisher=True, bias=False):.4f}`
print(f"Excess kurtosis: {kurtosis(garch_log_returns, fisher=True, bias=False):.4f}")

# %% [markdown]
# <a id="library-usage-garch"></a>
#
# ### 库的用法：GARCH
#
# 数据提供器使用 `garch_alpha` 和 `garch_beta` 两个参数，但**不使用**传入的 omega。它根据 `annual_volatility` 和指定的频率推导 omega；如果传入 `garch_omega` 参数，接口会接受该参数，但会忽略它并发出警告。因此，传入拟合得到的 omega 不起作用，生成的序列只有波动持续性按 SPY 数据做了校准，波动率水平则没有。
#
# 要沿用完整的校准结果，应将拟合得到的无条件方差换算为年化波动率，再传入该波动率。由于 `arch` 使用以百分比表示的收益率进行拟合，换算时需先将波动率除以 100，再进行年化。

# %%
uncond_var_pct = omega_fit / (1 - alpha_fit - beta_fit)
fitted_annual_vol = np.sqrt(uncond_var_pct) / 100 * np.sqrt(252)

provider = SyntheticProvider(
    model="garch",
    annual_volatility=fitted_annual_vol,
    garch_alpha=alpha_fit,
    garch_beta=beta_fit,
    seed=SEED,
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_garch_returns = np.diff(np.log(df["close"].to_numpy()))

# 显示文字：SyntheticProvider garch：`{len(df)}` 根 K 线
print(f"SyntheticProvider garch: {len(df)} bars")
# 显示文字：拟合得到的无条件年化波动率：`{fitted_annual_vol:.3f}`
print(f"  fitted unconditional annual volatility: {fitted_annual_vol:.3f}")
# 显示文字：已实现波动率，数据提供器：    `{provider_garch_returns.std() * np.sqrt(252):.3f}`
print(f"  realized, provider:    {provider_garch_returns.std() * np.sqrt(252):.3f}")
# 显示文字：已实现波动率，自行实现： `{garch_log_returns.std() * np.sqrt(252):.3f}`
print(f"  realized, from scratch: {garch_log_returns.std() * np.sqrt(252):.3f}")

# %% [markdown]
# ---
# <a id="visualize-all-parametric-models"></a>
#
# ## 绘制所有参数模型的模拟路径

# %%
# 汇总所有模拟结果
all_models = {
    "GBM": gbm_prices,
    "Jump-Diffusion": jd_prices,
    "Mean-Reversion": mr_prices,
    "Heston": heston_prices,
    "GARCH": garch_prices,
}

# %%
# 绘制对比图
fig = make_subplots(
    rows=2,
    cols=3,
    subplot_titles=list(all_models.keys()) + ["Combined (Normalized)"],
    vertical_spacing=0.12,
)

colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"], COLORS["positive"]]

# 各模型的单独图（不设图例，由子图标题标明模型）
for idx, (name, prices) in enumerate(all_models.items()):
    row, col = (idx // 3) + 1, (idx % 3) + 1
    fig.add_trace(
        go.Scatter(
            y=prices, mode="lines", name=name, line=dict(color=colors[idx]), showlegend=False
        ),
        row=row,
        col=col,
    )

# 叠加归一化后的路径（附图例以便比较）
for idx, (name, prices) in enumerate(all_models.items()):
    normalized = 100 * prices / prices[0]
    fig.add_trace(
        go.Scatter(y=normalized, mode="lines", name=name, line=dict(color=colors[idx])),
        row=2,
        col=3,
    )

# 显示文字：各模型的一条模拟路径及五条路径的叠加图
fig.update_layout(
    title_text="One simulated path per model, and the five overlaid",
    height=600,
    width=950,
)
# 显示文字：图中共有六幅子图：前五幅分别展示 GBM、跳跃扩散、均值回归、Heston 和 GARCH 的一条模拟价格路径，第六幅将五条路径的起始价格统一换算为 100 后叠加展示。
show_plotly_with_alt(
    fig,
    "Six panels: one simulated price path for each of GBM, jump-diffusion, "
    "mean-reversion, Heston and GARCH, and a sixth panel overlaying all five "
    "rebased to 100 at the start.",
)

# %% [markdown]
# <a id="normalized-price-paths-grayscale-compatible"></a>
#
# ### 归一化价格路径（适合灰度打印）
#
# 下面用 matplotlib 绘制与上方 plotly 子图相对应的图，采用不同线型，使各条路径在灰度打印时仍易于区分。

# %%
# 适合灰度显示的线条样式：不同深浅的灰色 + 不同线型
LINE_STYLES = [
    {"linestyle": "-", "linewidth": 1.8, "color": "black"},  # GBM：黑色实线
    {"linestyle": "--", "linewidth": 1.8, "color": "#404040"},  # 跳跃扩散：深灰色虚线
    {
        "linestyle": "-.",
        "linewidth": 1.8,
        "color": "#606060",
    },  # 均值回归：中灰色点划线
    {"linestyle": ":", "linewidth": 2.2, "color": "#202020"},  # Heston：近黑色点线（较粗）
    {
        "linestyle": (0, (5, 2, 1, 2)),
        "linewidth": 1.8,
        "color": "#808080",
    },  # GARCH：灰色长点划线
]

# 在同一代码单元中完成绘图和样式设置，避免内嵌绘图后端提前输出尚未绘制完成的图。
fig, ax = plt.subplots(figsize=(12, 4.5))

# 将每个模型的起始价格归一化为 100，再绘制路径
for idx, (name, prices) in enumerate(all_models.items()):
    normalized = 100 * prices / prices[0]
    ax.plot(normalized, label=name, **LINE_STYLES[idx])

# 设置图表样式
# 显示文字：交易日
ax.set_xlabel("Trading Days")
# 显示文字：归一化价格（初值 = 100）
ax.set_ylabel("Normalized Price (Start = 100)")
# 显示文字：经典模拟模型：归一化价格路径
ax.set_title("Classical Simulation Models: Normalized Price Paths")

# 将图例置于绘图区外，避免重叠
ax.legend(
    loc="upper left",
    bbox_to_anchor=(0.01, 0.99),
    frameon=True,
    fancybox=False,
    edgecolor="lightgray",
    fontsize=9,
)

# 在 100 处添加水平参考线
ax.axhline(y=100, color="gray", linewidth=0.5, linestyle="-", alpha=0.4)

# 移除上、右边框（seaborn 风格）
sns.despine(ax=ax)

# 显示文字：五条模拟价格路径均以 100 为起点，采用不同线型，以便在灰度图中也能区分。起始水平 100 处有一条参考线。
show_with_alt(
    fig,
    "Five simulated price paths rebased to 100, drawn in distinct line styles "
    "so they stay separable in grayscale, with a reference line at the starting "
    "level of 100.",
)

# %% [markdown]
# 这五条路径分别是五个模型各自的一次随机实现。仅凭这张图，无法区分哪些特征来自模型本身，哪些来自这次抽样。
# 即使是图中最容易被当作模型固有特征的两点，也不例外。
# 跳跃扩散子图并未显示出不连续性：序列按日采样，图上每一步的两个观测点本就有间隔，
# 而 GBM 的高斯对数价格增量本身也会偶尔产生幅度较大的单日涨跌。
# 均值回归子图也没有显示出价格波动的固定区间，因为这里的对数价格 OU 过程具有无界的高斯新息，
# 只有漂移项会把对数价格拉回均衡水平。
# 这些模型的真正区别在于，跳跃扩散过程在连续时间中存在不连续点，而均值回归过程具有拉回均衡水平的漂移项。
# 这两点在图中都看不出来。哪条路径看起来最平稳，哪条路径出现了最深的回撤，都取决于这次抽样。
# 下一节将通过多次抽样来衡量模型的性质。

# %% [markdown]
# <a id="model-statistics-comparison"></a>
#
# ## 模型统计量比较
#
# 每个模型都模拟 `N_PATHS` 次，这样比较反映的是**模型**的性质，而非单条路径的表现。
# 对于长度为 `N_STEPS` 的高斯序列，样本超额峰度的标准误为 $\sqrt{24/T}$。在这一长度下，
# 相对于其中几个模型之间的差距，这个标准误相当大，因此每个模型只取一条路径来排序，结果主要反映的是噪声。
# 下面的代码单元会同时输出这个标准误和 GBM 超额峰度的实测波动范围。
#
# 各模型模拟时采用的波动率也**不**相同：`GBM_SIGMA` 和 $\sqrt{\texttt{HESTON\_THETA}}$ 设定的是一个水平，
# `MR_SIGMA` 和 `JD_SIGMA` 设定的是另一个水平，而 GARCH 的波动率水平取决于对 SPY 的拟合结果。
# 因此，波动率一列反映的是输入设定，不能视为比较所得的发现。出于同样的原因，各行的回撤深度也不可直接比较。
# 超额峰度和偏度这两列才反映模型的性质，因为没有哪个参数直接设定这两个统计量。


# %%
def compute_model_stats(prices: np.ndarray, name: str) -> dict:
    # 中文说明
    # 用对数收益率计算价格路径的主要统计量。
    """Compute key statistics for a price path using log-returns."""
    log_returns = np.diff(np.log(prices))
    return {
        "model": name,
        "annual_return": log_returns.mean() * 252,
        "annual_volatility": log_returns.std() * np.sqrt(252),
        "skewness": skew(log_returns),
        "excess_kurtosis": kurtosis(log_returns, fisher=True, bias=False),
        "max_drawdown": np.min(prices / np.maximum.accumulate(prices) - 1),
    }


# %% [markdown]
# <a id="simulating-a-population-of-paths"></a>
#
# ### 模拟一组价格路径
#
# `simulate_path_population` 将每个生成器重新运行 `N_PATHS` 次，使用由 `model_paths` 种子派生的独立子随机流，
# 因此生成的路径彼此独立，也与上图中的示例路径独立。


# %%
def simulate_path_population(n_paths: int) -> dict[str, list[np.ndarray]]:
    # 中文说明
    # 为每个参数模型模拟 *n_paths* 条相互独立的价格路径。
    """Simulate *n_paths* independent price paths for each parametric model."""
    seeds = _SEED_SEQUENCES["model_paths"].spawn(5)
    draw = {
        name: [np.random.default_rng(c) for c in seq.spawn(n_paths)]
        for name, seq in zip(all_models, seeds, strict=True)
    }

    populations: dict[str, list[np.ndarray]] = {}
    populations["GBM"] = [
        simulate_gbm(n_steps=N_STEPS, mu=GBM_MU, sigma=GBM_SIGMA, rng=r) for r in draw["GBM"]
    ]
    populations["Jump-Diffusion"] = [
        simulate_jump_diffusion(
            n_steps=N_STEPS,
            mu=JD_MU,
            sigma=JD_SIGMA,
            lambda_=JD_LAMBDA,
            mu_jump=JD_MU_JUMP,
            sigma_jump=JD_SIGMA_JUMP,
            rng=r,
        )
        for r in draw["Jump-Diffusion"]
    ]
    populations["Mean-Reversion"] = [
        simulate_mean_reversion_exact(
            n_steps=N_STEPS,
            kappa=MR_KAPPA,
            theta=np.log(MR_EQUILIBRIUM),
            sigma=MR_SIGMA,
            rng=r,
        )
        for r in draw["Mean-Reversion"]
    ]
    populations["Heston"] = [
        simulate_heston(
            n_steps=N_STEPS,
            mu=HESTON_MU,
            v0=HESTON_THETA,
            kappa=HESTON_KAPPA,
            theta=HESTON_THETA,
            xi=HESTON_XI,
            rho=HESTON_RHO,
            rng=r,
        )[0]
        for r in draw["Heston"]
    ]
    populations["GARCH"] = [
        100
        * np.exp(
            np.cumsum(
                np.insert(
                    simulate_garch(
                        n_steps=N_STEPS,
                        mu=mu_fit,
                        omega=omega_fit,
                        alpha=alpha_fit,
                        beta=beta_fit,
                        rng=r,
                    )[0]
                    / 100,
                    0,
                    0,
                )
            )
        )
        for r in draw["GARCH"]
    ]
    return populations


path_populations = simulate_path_population(N_PATHS)
assert all(len(v) == N_PATHS for v in path_populations.values())

stats_df = pl.DataFrame(
    [compute_model_stats(path, name) for name, paths in path_populations.items() for path in paths]
)


def summarize(column: str) -> pl.DataFrame:
    # 中文说明
    # 按模型计算 *column* 列的中位数和第 5-95 百分位数区间。
    """Median and 5th-95th percentile range of *column* by model."""
    return stats_df.group_by("model", maintain_order=True).agg(
        pl.col(column).median().alias("median"),
        pl.col(column).quantile(0.05).alias("p05"),
        pl.col(column).quantile(0.95).alias("p95"),
    )


# 显示文字：T=`{N_STEPS}` 时高斯样本超额峰度的标准误：`{np.sqrt(24 / N_STEPS):.3f}`
print(f"Gaussian excess-kurtosis standard error at T={N_STEPS}: {np.sqrt(24 / N_STEPS):.3f}")
# 显示文字：各模型设定的波动率（年化）：
print("Volatility each model was parameterized at (annualized):")
# 显示文字：GBM `{GBM_SIGMA:.2f}`，Heston `{np.sqrt(HESTON_THETA):.2f}`，均值回归 `{MR_SIGMA:.2f}`，跳跃扩散模型的扩散部分 `{JD_SIGMA:.2f}`
print(
    f"  GBM {GBM_SIGMA:.2f}, Heston {np.sqrt(HESTON_THETA):.2f}, "
    f"mean-reversion {MR_SIGMA:.2f}, jump-diffusion diffusion part {JD_SIGMA:.2f}"
)

# 显示文字：各模型 `{N_PATHS}` 条路径的超额峰度：
print(f"\nExcess kurtosis across {N_PATHS} paths per model:")
print(summarize("excess_kurtosis"))
# 显示文字：各模型 `{N_PATHS}` 条路径的偏度：
print(f"\nSkewness across {N_PATHS} paths per model:")
print(summarize("skewness"))

# %%
# 收益率分布比较
fig = go.Figure()

for idx, (name, prices) in enumerate(all_models.items()):
    log_returns = np.diff(np.log(prices))
    fig.add_trace(
        go.Histogram(
            x=log_returns,
            name=name,
            opacity=0.6,
            nbinsx=50,
            histnorm="probability density",
            marker_color=colors[idx],
        )
    )

# 显示文字：五条模拟路径的日对数收益率密度
# 显示文字：日对数收益率
# 显示文字：概率密度
fig.update_layout(
    title="Daily log-return densities from the five simulated paths",
    xaxis_title="Daily Log-Return",
    yaxis_title="Density",
    barmode="overlay",
)
# 显示文字：五条模拟路径的日对数收益率密度直方图叠加在一起。各分布的主体大致重合，跳跃扩散序列的负向尾部延伸得最远。
show_plotly_with_alt(
    fig,
    "Overlaid density histograms of daily log-returns from the five simulated "
    "paths; the bodies largely coincide while the jump-diffusion series extends "
    "furthest into the negative tail.",
)

# %% [markdown]
# <a id="which-models-separate"></a>
#
# ### 哪些模型的超额峰度能与 GBM 区分开来
#
# 不要只按中位数排序，而要把每个模型的超额峰度与 GBM 的超额峰度进行比较。
# 这里以 GBM 作为零假设下的基准：其对数收益率按模型构造服从高斯分布，因此 `N_PATHS` 条路径上超额峰度的波动
# 反映了该统计量在这一路径长度下的抽样噪声。只有当模型自身的波动范围与这一基准范围明显分开时，才能将其区分出来。

# %%
kurt_by_model = {
    name: stats_df.filter(pl.col("model") == name)["excess_kurtosis"].to_numpy()
    for name in path_populations
}
gbm_p95 = np.percentile(kurt_by_model["GBM"], 95)

# 显示文字：GBM 的 `{N_PATHS}` 条路径上超额峰度的第 5-95 百分位数区间：
print(f"GBM excess kurtosis, 5th-95th percentile over {N_PATHS} paths: ")
print(f"  [{np.percentile(kurt_by_model['GBM'], 5):.3f}, {gbm_p95:.3f}]")
# 显示文字：超额峰度高于 GBM 第 95 百分位数的路径占比：
print("\nShare of paths above the GBM 95th percentile:")
for name, values in kurt_by_model.items():
    share = float((values > gbm_p95).mean())
    # 显示文字：`{name:15s}` 中位数 `{np.median(values):7.3f}`   高于 GBM 第 95 百分位数的占比：`{share:6.1%}`
    print(f"  {name:15s} median {np.median(values):7.3f}   above GBM p95: {share:6.1%}")


def dominance(a: str, b: str) -> float:
    # 中文说明
    # 在所有 (a, b) 路径对中，*a* 的超额峰度较高的比例。
    """Share of (a, b) path pairs in which *a* has the higher excess kurtosis."""
    return float((kurt_by_model[a][:, None] > kurt_by_model[b][None, :]).mean())


# 显示文字：两两比较的胜出概率，P(行模型路径的超额峰度高于列模型路径)：
print("\nPairwise dominance, P(row path exceeds column path):")
fat_tailed = ["Jump-Diffusion", "GARCH", "Heston"]
for a in fat_tailed:
    row = "  ".join(f"{dominance(a, b):.2f}" if a != b else "  - " for b in fat_tailed)
    print(f"  {a:15s} {row}")

# %% [markdown]
# <a id="volatility-clustering-in-the-same-populations"></a>
#
# ### 同一批模拟路径的波动率聚集
#
# 厚尾和波动率聚集是两种不同的性质，目前只衡量了前者。
# 我们采用与自助法一节相同的指标来衡量聚集程度：将收益率平方在前 `n_lags` 个滞后阶数上的自相关系数相加，
# 再与 GBM 比较。GBM 的收益率按模型构造相互独立，因此该指标在 GBM 路径上的波动范围可作为零假设下的基准。

# %%
CLUSTER_LAGS = 20


def clustering_statistic(prices: np.ndarray) -> float:
    # 中文说明
    # 对数收益率平方在前几个滞后阶数上的自相关系数之和。
    """Summed autocorrelation of squared log-returns over the first lags."""
    return float(acf(np.diff(np.log(prices)) ** 2, nlags=CLUSTER_LAGS, fft=True)[1:].sum())


clustering = {
    name: np.array([clustering_statistic(path) for path in paths])
    for name, paths in path_populations.items()
}
clustering_gbm_p95 = np.percentile(clustering["GBM"], 95)

# 衡量 SPY 时必须采用相同的窗口长度。该统计量是 20 个自相关系数估计值之和，
# 每个估计值都有偏差和噪声，其大小与 1/T 成正比，因此用 5030 个收益率观测值计算的结果
# 不能与长度为 N_STEPS 的模拟路径所得结果直接比较。
spy_windows = np.array(
    [
        clustering_statistic(spy_close[i : i + N_STEPS + 1])
        for i in range(0, len(spy_close) - N_STEPS, N_STEPS)
    ]
)
spy_clustering_median = float(np.median(spy_windows))

# 显示文字：收益率平方在滞后 1-`{CLUSTER_LAGS}` 阶的自相关系数之和，每个模型 `{N_PATHS}` 条路径
print(f"Summed ACF of squared returns over lags 1-{CLUSTER_LAGS}, {N_PATHS} paths per model")
# 显示文字：SPY 全部历史数据（`{len(spy_close) - 1}` 个收益率观测值）：`{clustering_statistic(spy_close):.2f}`
print(f"SPY, whole history ({len(spy_close) - 1} returns): {clustering_statistic(spy_close):.2f}")
# 显示文字：SPY，`{len(spy_windows)}` 个互不重叠的 `{N_STEPS}` 日窗口：中位数 `{spy_clustering_median:.2f}`，范围从 `{spy_windows.min():.2f}` 到 `{spy_windows.max():.2f}`
print(
    f"SPY, {len(spy_windows)} non-overlapping {N_STEPS}-day windows: "
    f"median {spy_clustering_median:.2f}, "
    f"range {spy_windows.min():.2f} to {spy_windows.max():.2f}\n"
)
for name, values in clustering.items():
    above_null = float((values > clustering_gbm_p95).mean())
    above_spy = float((values > spy_clustering_median).mean())
    # 显示文字：`{name:15s}` 中位数 `{np.median(values):6.3f}`   高于 GBM 第 95 百分位数的占比：`{above_null:6.1%}`   高于 SPY 中位数的占比：`{above_spy:6.1%}`
    print(
        f"  {name:15s} median {np.median(values):6.3f}   "
        f"above GBM p95: {above_null:6.1%}   above SPY median: {above_spy:6.1%}"
    )

# %% [markdown]
# **比较结果。** 有三个模型产生了超额峰度，所有两两比较都得出了相同的排序：跳跃扩散高于 GARCH，GARCH 高于 Heston。
# 跳跃扩散与基准的区别最明显，几乎每条路径的超额峰度都超过了 GBM 的第 95 百分位数，这正是显式引入跳跃项的作用。
# 在接近四分之三的路径对中，GARCH 的超额峰度高于 Heston。因此，尽管两者的取值范围重叠，各取一条路径也看不出这个次序，
# 但从多条路径来看，这个次序确实存在。
#
# 从峰度来看，均值回归与 GBM 无法区分：其峰度超过 GBM 第 95 百分位数的比例，与纯粹随机情况下的预期比例大致相同。
# 其价格波动范围明显较窄，是因为设定的波动率较低，而且价格受到向均衡水平回归的作用力。这两点都不属于尾部性质。
#
# 按波动率聚集程度比较，模型分组有所不同，界限也更清楚。GBM、均值回归和跳跃扩散的超出比例都与 GBM 零假设下的基准比例相当。
# 跳跃彼此独立地发生，因此加入跳跃会使尾部变厚，却不会让一个高波动日对次日的波动有预测力。
# Heston 和 GARCH 在绝大多数路径上都超过了零假设下的基准，这分别体现了均值回归方差过程和方差递推的作用。
# GARCH 的每条路径都超过基准，其聚集指标的中位数约为 Heston 的三倍。
#
# 与 SPY 比较时，双方必须使用相同的窗口长度。该统计量是二十个自相关系数估计值之和，每个估计值的偏差和方差都取决于样本长度。
# 因此，用 SPY 的全部历史数据计算的值和用长度为 `N_STEPS` 的模拟路径计算的值，衡量的并非同一个量。
# 等长窗口使两者具有可比性，但不会提高任何一方的估计质量。
#
# 按这种方式衡量，GARCH 聚集指标的分布中心略**高于** SPY 的中位数，并未低于它，而 Heston 的分布中心则在其下方。
# 要判断这个排序是否稳定，先看看 SPY 的九个窗口：它们的观测值覆盖了各模型取值范围的大部分，
# 而且各窗口所处的市场波动状态和抽样噪声都有差异。因此，无论是窗口之间的差异，还是与全历史数据计算值之间的差距，
# 本笔记本都未能将其归结为某个单一原因。
#
# 可见，按这两种性质对模型排序，结果并不相同。跳跃扩散的尾部最厚，完全没有波动率聚集。GARCH 的波动率聚集最强，尾部厚度居第二。
# Heston 兼具这两种性质，但两者都弱于 GARCH。
#
# 在风险分析中，GBM 和均值回归赋予尾部的概率均不超过高斯分布，因此用它们计算的 VaR 和 ES 会因模型本身的构造而低估尾部损失。
# 其余三个模型之间的差距足以影响实际结果：跳跃模型的超额峰度中位数比另外两个模型高一个数量级。因此，选用哪个模型所造成的差别远非舍入误差。

# %% [markdown]
# ---
# <a id="part-3-bootstrap-methods"></a>
#
# # 第 3 部分：自助法
#
# 自助法直接对历史数据重采样，无需假定参数模型。
# 这类方法精确保留了**经验分布**，包括其厚尾特征。
#
# | 方法 | 块长度 | 是否保留自相关性 | 最适用的场景 |
# |--------|-----------|--------------------------|----------|
# | **IID 自助法** | 1 | 否 | 独立同分布假设适用 |
# | **分块自助法** | 固定 | 是（块内） | 时间序列 |
# | **平稳自助法** | 随机 | 是（更平滑） | 金融收益率 |
#
# <a id="key-trade-off"></a>
#
# ### 主要权衡
#
# - **参数模型**：可以生成*超出*历史范围的情景
# - **自助法**：*精确*保留经验分布，但受已观测极值的限制
#
# <a id="consistency-note"></a>
#
# ### 与前文保持一致
#
# 我们对**对数收益率**进行自助重采样，以便与上述参数模型保持一致。

# %% [markdown]
# <a id="load-real-data-for-bootstrap"></a>
#
# ## 加载用于自助重采样的真实数据

# %%
# 计算对数收益率（与参数模型保持一致）
spy_log_returns = np.diff(np.log(spy_close))

# 显示文字：SPY 对数收益率：`{len(spy_log_returns)}` 个观测值
print(f"SPY log-returns: {len(spy_log_returns)} observations")
# 显示文字：均值：`{spy_log_returns.mean():.6f}`
print(f"Mean: {spy_log_returns.mean():.6f}")
print(f"Std: {spy_log_returns.std():.4f}")
print(f"Skewness: {skew(spy_log_returns):.4f}")
# 显示文字：超额峰度：`{kurtosis(spy_log_returns, fisher=True, bias=False):.4f}`（Fisher 定义，高斯分布=0）
print(
    f"Excess kurtosis: {kurtosis(spy_log_returns, fisher=True, bias=False):.4f} (Fisher, Gaussian=0)"
)

# %% [markdown]
# <a id="iid-bootstrap"></a>
#
# ## IID 自助法
#
# 最简单的重采样方法是逐个**有放回地**抽取收益率观测值。
#
# <a id="algorithm"></a>
#
# ### 算法
#
# ```
# For each bootstrap sample of length T:
#     For t = 1 to T:
#         Draw index i uniformly from {1, ..., N}
#         Set r*_t = r_i  (original return i)
#     Return r* = (r*_1, ..., r*_T)
# ```
#
# <!-- ml4t-zh-fence:b1f64a59309df33a -->
# **围栏内容（中文对照）**
#
# ```text
# 对每个长度为 T 的自助抽样样本：
#     令 t 从 1 取到 T：
#         从 {1, ..., N} 中等概率抽取索引 i
#         令 r*_t = r_i   （原始序列的第 i 个收益率）
#     返回 r* = (r*_1, ..., r*_T)
# ```
# <!-- /ml4t-zh-fence -->
#
# <a id="properties"></a>
#
# ### 性质
#
# - **保留边际分布**：直方图与原始数据相同
# - **破坏自相关性**：每次抽取都相互独立
# - **快速简便**：无需调参


# %%
def iid_bootstrap(
    data: np.ndarray,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 生成 IID 自助样本。
    #
    # 参数
    # ----------
    # data : np.ndarray
    #     原始数据
    # n_samples : int
    #     自助样本长度
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # np.ndarray
    #     自助样本
    """
    Generate IID bootstrap sample.

    Parameters
    ----------
    data : np.ndarray
        Original data
    n_samples : int
        Length of bootstrap sample
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    np.ndarray
        Bootstrap sample
    """
    if rng is None:
        rng = np.random.default_rng()
    indices = rng.choice(len(data), size=n_samples, replace=True)
    return data[indices]


# %% [markdown]
# 抽取一个与原始序列等长的 IID 自助样本，
# 并比较两者的各阶矩。

# %%
iid_sample = iid_bootstrap(spy_log_returns, len(spy_log_returns), rng=stream("iid_bootstrap"))

# 显示文字：IID 自助样本与原始序列的比较（对数收益率）：
print("IID Bootstrap vs Original (log-returns):")
# 显示文字：均值：`{iid_sample.mean():.6f}` 与 `{spy_log_returns.mean():.6f}`
print(f"  Mean: {iid_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
# 显示文字：标准差：`{iid_sample.std():.4f}` 与 `{spy_log_returns.std():.4f}`
print(f"  Std: {iid_sample.std():.4f} vs {spy_log_returns.std():.4f}")
# 显示文字：偏度：`{skew(iid_sample):.4f}` 与 `{skew(spy_log_returns):.4f}`
print(f"  Skew: {skew(iid_sample):.4f} vs {skew(spy_log_returns):.4f}")

# %% [markdown]
# <a id="library-usage-iid-bootstrap"></a>
#
# ### 库的用法：IID 自助法

# %%
bs = IIDBootstrap(spy_log_returns, seed=SEED)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
# 显示文字：arch IIDBootstrap（100 个样本）：各样本均值的平均值 = `{np.mean(means):.6f}`
print(f"arch IIDBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# <a id="block-bootstrap"></a>
#
# ## 分块自助法
#
# 对固定长度的**连续数据块**进行重采样，以保留局部依赖性。
#
# <a id="algorithm-moving-block-bootstrap"></a>
#
# ### 算法（移动块自助法）
#
# ```
# Choose block length b
# For each bootstrap sample of length T:
#     While sample length < T:
#         Draw start index i uniformly from {1, ..., N-b+1}
#         Append block (r_i, r_{i+1}, ..., r_{i+b-1})
#     Trim to length T
# ```
#
# <!-- ml4t-zh-fence:c207f1628c54ffca -->
# **围栏内容（中文对照）**
#
# ```text
# 选择区块长度 b
# 对每个长度为 T 的自助抽样样本：
#     只要样本长度 < T：
#         从 {1, ..., N-b+1} 中等概率抽取起始索引 i
#         追加区块 (r_i, r_{i+1}, ..., r_{i+b-1})
#     将样本截取到长度 T
# ```
# <!-- /ml4t-zh-fence -->
#
# <a id="block-length-selection"></a>
#
# ### 块长度的选择
#
# - 经验法则：$b \approx T^{1/3}$
# - 金融数据：常取约 22 天（一个月）
# - 最优选择：根据样本外统计量进行交叉验证


# %%
def block_bootstrap(
    data: np.ndarray,
    block_size: int,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 生成移动块自助样本。
    #
    # 参数
    # ----------
    # data : np.ndarray
    #     原始数据
    # block_size : int
    #     固定块长度
    # n_samples : int
    #     自助样本长度
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # np.ndarray
    #     自助样本
    """
    Generate moving block bootstrap sample.

    Parameters
    ----------
    data : np.ndarray
        Original data
    block_size : int
        Fixed block length
    n_samples : int
        Length of bootstrap sample
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    np.ndarray
        Bootstrap sample
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(data)
    result = []

    while len(result) < n_samples:
        start = rng.integers(0, n - block_size + 1)
        block = data[start : start + block_size]
        result.extend(block)

    return np.array(result[:n_samples])


# %% [markdown]
# 每块取 22 天，约相当于一个月的交易日数。

# %%
block_size = 22
block_sample = block_bootstrap(
    spy_log_returns, block_size, len(spy_log_returns), rng=stream("block_bootstrap")
)

# 显示文字：分块自助样本（block_size=`{block_size}`）与原始序列的比较：
print(f"Block Bootstrap (block_size={block_size}) vs Original:")
# 显示文字：均值：`{block_sample.mean():.6f}` 与 `{spy_log_returns.mean():.6f}`
print(f"  Mean: {block_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
# 显示文字：标准差：`{block_sample.std():.4f}` 与 `{spy_log_returns.std():.4f}`
print(f"  Std: {block_sample.std():.4f} vs {spy_log_returns.std():.4f}")

# %% [markdown]
# <a id="library-usage-block-bootstrap"></a>
#
# ### 库的用法：分块自助法

# %%
bs = MovingBlockBootstrap(block_size, spy_log_returns, seed=SEED)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
# 显示文字：arch MovingBlockBootstrap（100 个样本）：各样本均值的平均值 = `{np.mean(means):.6f}`
print(f"arch MovingBlockBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# <a id="stationary-bootstrap"></a>
#
# ## 平稳自助法
#
# 从几何分布抽取**随机块长度**，从而消除人为设定的块边界。
#
# <a id="algorithm-politis--romano-1994"></a>
#
# ### 算法（Politis & Romano 1994）
#
# ```
# Choose expected block length b
# For each bootstrap sample of length T:
#     Set t = 0
#     While t < T:
#         Draw start index i uniformly from {1, ..., N}
#         Draw block length L from Geometric(1/b)
#         Append (r_i, r_{i+1}, ..., r_{i+L-1}) with wrap-around
#         t = t + L
#     Trim to length T
# ```
#
# <!-- ml4t-zh-fence:288d176d3c5052e1 -->
# **围栏内容（中文对照）**
#
# ```text
# 选择区块长度的期望值 b
# 对每个长度为 T 的自助抽样样本：
#     令 t = 0
#     只要 t < T：
#         从 {1, ..., N} 中等概率抽取起始索引 i
#         从几何分布 Geometric(1/b) 中抽取区块长度 L
#         依次追加 (r_i, r_{i+1}, ..., r_{i+L-1})，越过序列末端时回绕到起点
#         t = t + L
#     将样本截取到长度 T
# ```
# <!-- /ml4t-zh-fence -->
#
# <a id="why-stationary"></a>
#
# ### 为什么称为“平稳”？
#
# 采用随机块长度后，自助分布是**平稳的**：
# 样本中每个位置的边际分布都相同。


# %%
def stationary_bootstrap(
    data: np.ndarray,
    expected_block_size: float,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    # 中文说明
    # 生成平稳自助样本。
    #
    # 参数
    # ----------
    # data : np.ndarray
    #     原始数据
    # expected_block_size : float
    #     期望块长度（几何分布参数）
    # n_samples : int
    #     自助样本长度
    # rng : np.random.Generator, 可选
    #     随机数生成器
    #
    # 返回值
    # -------
    # np.ndarray
    #     自助样本
    """
    Generate stationary bootstrap sample.

    Parameters
    ----------
    data : np.ndarray
        Original data
    expected_block_size : float
        Expected block length (geometric distribution parameter)
    n_samples : int
        Length of bootstrap sample
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    np.ndarray
        Bootstrap sample
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(data)
    p = 1.0 / expected_block_size  # 结束当前块的概率
    result = []

    while len(result) < n_samples:
        pos = rng.integers(0, n)

        while len(result) < n_samples:
            result.append(data[pos])
            pos = (pos + 1) % n  # 到达末尾后绕回开头

            if rng.random() < p:
                break

    return np.array(result[:n_samples])


# %% [markdown]
# 令期望块长度与固定块长度相同，这样两种分块方法的唯一区别
# 就是块长度固定还是随机。

# %%
stat_sample = stationary_bootstrap(
    spy_log_returns, block_size, len(spy_log_returns), rng=stream("stationary_bootstrap")
)

# 显示文字：平稳自助样本（期望块长度=`{block_size}`）与原始序列的比较：
print(f"Stationary Bootstrap (expected block={block_size}) vs Original:")
# 显示文字：均值：`{stat_sample.mean():.6f}` 与 `{spy_log_returns.mean():.6f}`
print(f"  Mean: {stat_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
# 显示文字：标准差：`{stat_sample.std():.4f}` 与 `{spy_log_returns.std():.4f}`
print(f"  Std: {stat_sample.std():.4f} vs {spy_log_returns.std():.4f}")

# %% [markdown]
# <a id="library-usage-stationary-bootstrap"></a>
#
# ### 库的用法：平稳自助法

# %%
bs = StationaryBootstrap(block_size, spy_log_returns, seed=SEED)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
# 显示文字：arch StationaryBootstrap（100 个样本）：各样本均值的平均值 = `{np.mean(means):.6f}`
print(f"arch StationaryBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# <a id="bootstrap-method-comparison"></a>
#
# ## 自助法比较

# %%
# 汇集自助样本
bootstrap_samples = {
    "Original": spy_log_returns,
    "IID": iid_sample,
    "Block": block_sample,
    "Stationary": stat_sample,
}

# 比较各阶矩
bootstrap_stats = []
for name, sample in bootstrap_samples.items():
    bootstrap_stats.append(
        {
            "method": name,
            "mean": sample.mean(),
            "std": sample.std(),
            "skew": skew(sample),
            "excess_kurtosis": kurtosis(sample, fisher=True, bias=False),
        }
    )

pl.DataFrame(bootstrap_stats)

# %% [markdown]
# <a id="autocorrelation-preservation"></a>
#
# ## 自相关性的保留
#
# 各种自助法的主要区别在于如何处理**时间依赖性**。
# 我们用**收益率平方**的自相关性来衡量这种依赖性，这是波动率聚集的标志。

# %%
# 计算收益率平方的自相关函数
n_lags = 20
fig = go.Figure()

bootstrap_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"]]

for idx, (name, sample) in enumerate(bootstrap_samples.items()):
    squared = sample**2
    acf_values = acf(squared, nlags=n_lags, fft=True)
    fig.add_trace(
        go.Scatter(
            x=list(range(n_lags + 1)),
            y=acf_values,
            mode="lines+markers",
            name=name,
            line=dict(color=bootstrap_colors[idx]),
        )
    )

# 显示文字：SPY 与三个自助样本的收益率平方自相关性
# 显示文字：滞后（天）
fig.update_layout(
    title="Squared-return autocorrelation, SPY and three bootstrap resamples",
    xaxis_title="Lag (days)",
    yaxis_title="Autocorrelation",
)
# 显示文字：图中给出了 SPY 原始序列和三个自助样本的收益率平方自相关系数随滞后阶数的变化。根据定义，滞后为零时四条曲线的值均为一。此后，IID 自助样本的自相关系数降至零，而分块自助样本和平稳自助样本的自相关系数仍接近原始序列。
show_plotly_with_alt(
    fig,
    "Autocorrelation of squared returns against lag for the original SPY series "
    "and three bootstrap resamples; all four start at one by definition at lag "
    "zero, after which the IID resample drops to zero while the block and "
    "stationary resamples stay close to the original.",
)

# %% [markdown]
# <a id="how-much-dependence-each-method-retains"></a>
#
# ### 各方法保留了多少依赖性
#
# 上面的自相关函数曲线各自只对应一次重采样。如果两种方法的唯一区别是块长度固定还是随机，仅凭一次重采样就无法判断孰优孰劣。
# 对每个重采样样本，将收益率平方在前 `n_lags` 个滞后阶数上的自相关系数相加，再除以原始序列中相应的总和。
# 每种方法重复 `N_BOOTSTRAP_REPLICATES` 次。比值为一，表示重采样样本的波动率聚集程度与 SPY 相同；比值为零，表示完全没有保留波动率聚集。

# %%
original_dependence = acf(spy_log_returns**2, nlags=n_lags, fft=True)[1:].sum()

resamplers = {
    "IID": lambda rng: iid_bootstrap(spy_log_returns, len(spy_log_returns), rng=rng),
    "Block": lambda rng: block_bootstrap(
        spy_log_returns, block_size, len(spy_log_returns), rng=rng
    ),
    "Stationary": lambda rng: stationary_bootstrap(
        spy_log_returns, block_size, len(spy_log_returns), rng=rng
    ),
}

method_seeds = dict(
    zip(resamplers, _SEED_SEQUENCES["bootstrap_replicates"].spawn(len(resamplers)), strict=True)
)

retention = {}
for method, resample in resamplers.items():
    generators = [
        np.random.default_rng(child) for child in method_seeds[method].spawn(N_BOOTSTRAP_REPLICATES)
    ]
    retention[method] = np.array(
        [
            acf(resample(rng) ** 2, nlags=n_lags, fft=True)[1:].sum() / original_dependence
            for rng in generators
        ]
    )

# 显示文字：依赖性保留比例，每种方法重复 `{N_BOOTSTRAP_REPLICATES}` 次
print(f"Dependence retained, {N_BOOTSTRAP_REPLICATES} replicates per method")
# 显示文字：（收益率平方在滞后 1-`{n_lags}` 阶的自相关系数之和，占 SPY 相应总和的比例）
print(f"(sum of ACF of squared returns over lags 1-{n_lags}, as a share of SPY's)")
for method, values in retention.items():
    # 显示文字：`{method:11s}` 中位数 `{np.median(values):6.3f}`  [`{np.percentile(values, 5):6.3f}`, `{np.percentile(values, 95):6.3f}`]
    print(
        f"  {method:11s} median {np.median(values):6.3f}  "
        f"[{np.percentile(values, 5):6.3f}, {np.percentile(values, 95):6.3f}]"
    )

stationary_beats_block = float(
    (retention["Stationary"][:, None] > retention["Block"][None, :]).mean()
)
# 显示文字：P(平稳自助样本保留的依赖性多于分块自助样本) = `{stationary_beats_block:.2f}`
print(
    f"\nP(a stationary replicate retains more than a block replicate) = "
    f"{stationary_beats_block:.2f}"
)

# %% [markdown]
# <a id="bootstrap-key-takeaways"></a>
#
# ### 自助法要点
#
# 1. **IID 自助法**再现了边际分布，直方图和厚尾特征都与原始数据相同，
#    但几乎没有保留任何波动率聚集。这正是每次只重采样一个观测值的结果。
# 2. **分块自助法和平稳自助法**在块长度取 22 天时，都保留了 SPY 收益率平方约三分之二的依赖性。
#    两者都无法完全恢复这种依赖性：无论块有多长，跨越块边界的依赖性都会被破坏，
#    而加长块以保留更多依赖性，又会减少可供重采样的不同数据块的数量。
# 3. **随机块长度有一定帮助，但改善幅度有限。** 在大多数成对比较中，平稳自助样本比移动块自助样本保留了更多依赖性，
#    但两种方法的保留比例分布高度重叠。因此，这一优势要经过多次重采样才能看出来，单次重采样不足以证实。
#
# 对于具有波动率聚集特征的金融收益率，两种分块方法都可作为合理的默认选择，
# 选哪一种不如选择多长的块重要。

# %% [markdown]
# ---
# <a id="part-4-model-comparison-summary"></a>
#
# # 第 4 部分：模型比较小结
#
# <a id="what-each-method-captures"></a>
#
# ## 各种方法能刻画哪些性质
#
# 厚尾和波动率聚集是两种不同的性质，上文对其分别进行了度量：对参数模型，考察 `N_PATHS` 条路径上的超额峰度；
# 对重采样方法，考察 `N_BOOTSTRAP_REPLICATES` 次重采样所保留的收益率平方自相关性。
# “超出历史范围”指该方法能否生成比所有输入值都大的值。
#
# | 方法 | 超额峰度是否高于高斯分布 | 波动率聚集 | 超出历史范围 |
# |--------|-------------------------------|-----------------------|----------------|
# | GBM | 否，由模型构造决定 | 无，本行是比较这两项性质时零假设下的基准 | 是 |
# | 跳跃扩散 | 是，本次测得的尾部最厚 | 无，各次跳跃独立发生 | 是 |
# | 均值回归 | 否 | 无，其依赖性表现为收益率的负自相关，而非收益率平方的自相关 | 是 |
# | Heston | 是，低于 GARCH | 有，大多数路径都呈现聚集，源于方差的均值回归 | 是 |
# | GARCH | 是，高于 Heston | 有，每条路径都呈现聚集，且本次测得的聚集程度最强 | 是 |
# | IID 自助法 | 继承样本的超额峰度 | 未保留 | 否 |
# | 分块自助法 | 继承样本的超额峰度 | 保留约三分之二 | 否 |
# | 平稳自助法 | 继承样本的超额峰度 | 保留约三分之二，略多于固定块长度的方法 | 否 |
#
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **参数模型**可以生成超出历史样本取值范围的值，因此可用于模拟压力情景，
#    但模型表现出的每一种性质都源于事先的选择或数据拟合。
# 2. **自助法**无需对分布作任何假设，就能再现经验边际分布，包括其厚尾特征，
#    但无法生成高于历史观测最大值的收益率。
# 3. **Heston 和 GARCH 能刻画这两种典型事实，跳跃模型只能刻画其中一种。** 以 GBM 作为零假设下的基准，
#    跳跃扩散模型的尾部最厚，却完全没有波动率聚集。Heston 和 GARCH 在这两项性质上都超过基准，且 GARCH 在两项上都表现得更强。
#    就聚集程度而言，在等长窗口内与 SPY 比较，GARCH 的聚集程度并不低于实测水平，其中位数甚至高于 SPY 的中位数。
#    吻合一个统计量并不等于吻合整个序列，这正是本章后续内容要建立验证流程的原因。
# 4. **漂移补偿**（跳跃扩散）和**全截断**（Heston）这两个实现细节都会改变实际模拟的过程，并非代码风格上的选择。
#    缺少补偿项，实际模拟的漂移就会偏离设定值；缺少截断，方差的递推结果就可能为负。
# 5. **用最大似然法拟合 GARCH**，就是用两个估计值取代两个自行设定的数值。这不等于说生成的路径就更逼真：
#    持久性由数据估计，而波动率水平仍须显式传入，上面对库实现的比较就说明了这一点。
#
# **下一步**：请参阅 [`01_timegan`](01_timegan.ipynb)，了解第一个通过学习得到的生成模型。
# 它利用对抗训练来刻画经典模型未能捕捉的时间动态特征。
#
# **教材**：第 5 章第 5.4 节介绍生成模型的分类，并解释为什么通过学习得到的模型是对经典模拟的补充，而非替代。
