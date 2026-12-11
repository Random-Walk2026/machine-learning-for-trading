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
# <a id="almgren-chriss-optimal-execution"></a>
#
# # Almgren–Chriss 最优执行
#
# **Docker 镜像**：`ml4t`
#
# 上一本笔记本预先固定执行计划，按成交均价接近当日市场均价的程度评分。这里问另一个问题：交易越快，市场冲击越大；交易越慢，仓位暴露在市场中的时间越长。怎样安排执行才能权衡两者？交易者又怎样表达自己更担心哪种代价？
#
# **实施差额**让这个问题有了明确定义。它以**到达价格**，即作出交易决定时的价格，衡量执行结果。按这个基准，若价格下跌时仍有未卖出的仓位，就会造成切实的损失，所以慢速交易本身带有风险。
#
# Almgren 与 Chriss（2001）给出了这个问题的闭式解。本笔记本实现该解，找出不会被其他计划支配的一组计划，并在众多价格路径下模拟每种计划会付出多少成本。
#
# **学习目标**
# - 说明执行计划所权衡的两项代价，以及哪一项会随执行提速而上升。
# - 根据对时机风险的厌恶程度计算 Almgren–Chriss 轨迹，用直观的清仓半衰期解释计划。
# - 绘制有效前沿，说明沿前沿移动获得了什么、付出了什么。
# - 区分执行成本中可由计划控制和无法由计划控制的部分。
# - 在配对的模拟价格路径上比较计划，使差异不受独立抽样的噪声干扰。
# - 阅读交易成本报告，指出哪些行来自测量、哪些行是假设。
#
# **对应章节：** 第 18 章第 18.6 节。
#
# **前置知识：** 基准执行计划见 [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb)；对于冲击输入的实证解释，见 [`03_market_impact_calibration`](03_market_impact_calibration.ipynb)。

# %% [markdown]
# <a id="the-optimal-execution-problem"></a>
#
# ## 最优执行问题
#
# 出售仓位时存在两个方向相反的代价：
#
# 1. **市场冲击。** 每卖出一股都会把价格稍微压低，在更短时间施加更强抛压会把价格压得更低。一次卖出全部仓位的冲击最大。
# 2. **时机风险。** 尚未卖出的仓位仍承受下一刻的市场波动。如果分一周卖完，就要让逐渐缩小的剩余仓位承受一周的价格不确定性。
#
# 加速交易会降低第二项、提高第一项。没有一个计划可以将两者同时降至最低，所以也没有唯一正确答案。可行的是找出这样一组计划：要降低其中一项代价，就必须多付出另一项，然后再决定自己取其中哪一个位置。

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %%
# 中文说明
# Almgren–Chriss 最优执行：有效前沿、最优轨迹与交易成本分析（TCA）。
"""Almgren-Chriss Optimal Execution - Efficient frontier, optimal trajectories, and TCA."""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
N_RISK_AVERSIONS = 100
SEED = 42
N_SIMULATIONS = 1000
TRAJECTORY_RISK_AVERSIONS = [0.0, 1e-8, 1e-7, 1e-6, 1e-5]
FRONTIER_LOG10_RANGE = (-9, -5)
SIMULATION_RISK_AVERSIONS = [0.0, 1e-7, 1e-6]
REPORT_START = datetime(2021, 10, 1, 9, 30)
REPORT_INTERVAL_MINUTES = 15

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各设置的作用如下：
#
# - `TRAJECTORY_RISK_AVERSIONS` 指定要把哪些 $\lambda$ 值对应的计划画在一起；`FRONTIER_LOG10_RANGE` 为生成前沿的参数扫描指定边界。$\lambda$ 没有天然的统一尺度：它把单位为“美元平方”的方差换成美元，大小因此取决于仓位和价格。这里选择的范围能让本仓位的计划出现可见变化；每条曲线再用清仓半衰期标注，这个时长不依赖上述单位。
# - `N_RISK_AVERSIONS` 决定对前沿采样有多细，仅影响图形的平滑程度。
# - `N_SIMULATIONS` 是每种计划模拟的价格路径数，必须为偶数，因为路径成对镜像抽样，使价格冲击项的平均值恰为零，模拟均值便能精确落在解析期望成本上，而非仅大致接近。
# - `SIMULATION_RISK_AVERSIONS` 指定进入模拟的三个执行计划。

# %% [markdown]
# <a id="part-1-model-setup"></a>
#
# ## 第一部分：模型设定
#
# <a id="price-dynamics"></a>
#
# ### 价格动态
#
# 对卖出计划，扣除瞬时成交让价前的价格演化为：
# $$S_k = S_{k-1} - \gamma n_k + \sigma_P \tau^{1/2} \xi_k$$
#
# 其中：
# - $S_k$ = 第 $k$ 期之后的价格。
# - $\sigma_P = S_0\sigma/\sqrt{252}$ = 用美元表示的日价格波动率。
# - $\tau$ = 时间步长。
# - $\xi_k \sim N(0,1)$ = 随机冲击。
# - $\gamma n_k$ = 卖出 $n_k$ 股造成的永久价格冲击。
#
# <a id="impact-functions"></a>
#
# ### 冲击函数
#
# **永久冲击**（信息）：
# $$g(n) = \gamma n$$
#
# **暂时冲击**（流动性）：
# $$h(n) = \epsilon \, \text{sign}(n) + \eta \frac{n}{\tau}$$
#
# 两者的区别在于订单停止后会发生什么。**永久冲击**持续存在：市场获知有人卖出后，重新判断资产价值，后续成交均在较低的价格水平进行。**暂时冲击**是为了立即获得流动性额外付出的让价，压力解除后会衰减，因此只向造成它的那笔子单计费。
#
# 模拟卖价扣除完整的半价差与暂时冲击，再扣除子单自身永久冲击的一半。取一半是标准惯例：子单成交的同时也在逐步将价格压低，因此平均按自己引起的价格变动的中点成交。采用这个约定后，没有随机冲击的运行也能与第二部分的期望成本公式精确对账。


# %%
@dataclass
class AlmgrenChrissParams:
    # 中文说明
    # Almgren–Chriss 模型参数。
    """Parameters for Almgren-Chriss model."""

    X: int = 100_000  # 待卖出的股数
    T: float = 1.0  # 执行期限，按天计
    N: int = 10  # 交易区间数
    S0: float = 100.0  # 到达价格（美元）
    sigma: float = 0.30  # 年化收益波动率
    gamma: float = 25.0  # 订单占 ADV 的 100% 时的永久冲击（基点）
    eta: float = 160.0  # 订单占区间成交量的 100% 时的暂时冲击（基点）
    epsilon: float = 1.0  # 半价差（基点）
    ADV: float = 1_000_000  # 平均日成交股数

    def __post_init__(self) -> None:
        # 中文说明
        # 校验输入，将冲击系数换算到价格单位。
        """Validate inputs and convert impact coefficients to price units."""
        positive = {"X": self.X, "T": self.T, "N": self.N, "S0": self.S0, "ADV": self.ADV}
        if any(value <= 0 for value in positive.values()):
            raise ValueError("Position, horizon, periods, price, and ADV must be positive")
        if self.eta <= 0:
            raise ValueError("Temporary-impact coefficient eta must be positive")
        if any(value < 0 for value in (self.sigma, self.gamma, self.epsilon)):
            raise ValueError("Volatility and remaining cost inputs must be nonnegative")
        self.gamma_price = self.gamma * self.S0 / (self.ADV * 10_000)
        self.eta_price = self.eta * self.S0 / (self.ADV * 10_000)
        self.epsilon_price = self.epsilon * self.S0 / 10_000

    @property
    def tau(self) -> float:
        # 中文说明
        # 时间步长。
        """Time step."""
        return self.T / self.N

    @property
    def sigma_daily(self) -> float:
        # 中文说明
        # 日收益波动率。
        """Daily return volatility."""
        return self.sigma / np.sqrt(252)

    @property
    def sigma_price_daily(self) -> float:
        # 中文说明
        # 每股日价格波动率（美元）。
        """Daily price volatility in USD per share."""
        return self.S0 * self.sigma_daily


# %%
params = AlmgrenChrissParams(
    X=100_000,
    T=5.0,
    N=50,
    S0=100.0,
    sigma=0.30,
    gamma=25.0,
    eta=160.0,
    epsilon=1.0,
    ADV=1_000_000,
)

interval_volume = params.ADV * params.tau
twap_slice = params.X / params.N
# 显示文字：在 `{params.T:g}` 天内分 `{params.N}` 笔卖出 `{params.X:,}` 股，总值 `{params.X * params.S0 / 1000000.0:.1f}` 百万美元
# 这占整个执行期成交量的 `{params.X / (params.ADV * params.T):.1%}`；若等量执行，每笔 `{twap_slice:,.0f}` 股，占每个区间 `{interval_volume:,.0f}` 股成交量的 `{twap_slice / interval_volume:.1%}`
# 价格每日波动 `{params.sigma_daily:.2%}`，合每股 `{params.sigma_price_daily:.2f}` 美元，未售仓位承受的正是这一波动
# 卖出相当于一整天成交量的股份，会永久改变价格 `{params.gamma:g}` 个基点；等于整个区间成交量的一笔子单，暂时冲击成本为 `{params.eta:g}` 个基点
# 无论采用哪种计划，跨越价差的成本均为 `{params.epsilon:g}` 个基点
print(
    f"Selling {params.X:,} shares worth ${params.X * params.S0 / 1e6:.1f}M over {params.T:g} days "
    f"in {params.N} slices\n"
    f"That is {params.X / (params.ADV * params.T):.1%} of the volume traded over the horizon; an "
    f"even slice of {twap_slice:,.0f} shares is {twap_slice / interval_volume:.1%} of the "
    f"{interval_volume:,.0f} shares an interval trades\n"
    f"Price moves {params.sigma_daily:.2%} a day, ${params.sigma_price_daily:.2f} per share, "
    f"which is what an unsold position is exposed to\n"
    f"Selling a full day's volume would move the price {params.gamma:g} bps permanently; a slice "
    f"equal to an interval's entire volume would cost {params.eta:g} bps in temporary impact\n"
    f"Crossing the spread costs {params.epsilon:g} bps, whatever the schedule"
)

# %% [markdown]
# **这些系数从何而来？** 波动率与价差的量级参考本书自身的测量：`02_spread_estimation` 在纳斯达克 100 证券上观察到的报价价差中位数接近两个基点，主动跨价成交要付出其中的一半。暂时冲击系数的设定方式，是使本模型在此处交易的参与率上与 `03_market_impact_calibration` 的平方根模型计入相同的冲击；永久系数则使持续冲击约占总量四分之一。它们是在合理量级上给定的数值，并非以执行记录估得；真正的校准需要那些记录。

# %% [markdown]
# <a id="part-2-execution-cost-and-risk"></a>
#
# ## 第二部分：执行成本与风险
#
# <a id="expected-cost-implementation-shortfall"></a>
#
# ### 期望成本（实施差额）
#
# $$E[C] = \frac{1}{2} \gamma X^2 + \epsilon X + \eta \sum_{k=1}^{N} \frac{n_k^2}{\tau}$$
#
# 其中 $n_k$ 是第 $k$ 期交易的股数。
#
# <a id="execution-risk-variance"></a>
#
# ### 执行风险（方差）
#
# $$V[C] = \sigma_P^2 \sum_{k=1}^{N} \tau \, x_k^2$$
#
# 其中 $x_k$ 是本期交易完成后仍承受下一次价格冲击的仓位。


# %%
def compute_trajectory_from_list(trade_list: np.ndarray, X: int) -> np.ndarray:
    # 中文说明
    # 将交易数量列表转换为持仓轨迹。
    """Convert trade list to position trajectory."""
    trade_list = np.asarray(trade_list, dtype=float)
    if trade_list.ndim != 1 or not np.isfinite(trade_list).all():
        raise ValueError("trade_list must be a finite one-dimensional array")
    if (trade_list < 0).any() or not np.isclose(trade_list.sum(), X):
        raise ValueError("A liquidation schedule must be nonnegative and sum to X")
    trajectory = np.zeros(len(trade_list) + 1)
    trajectory[0] = X
    for k, n in enumerate(trade_list):
        trajectory[k + 1] = trajectory[k] - n
    return trajectory


# %% [markdown]
# <a id="expected-cost-functional"></a>
#
# #### 期望成本泛函


# %%
def expected_cost(
    trade_list: np.ndarray,
    params: AlmgrenChrissParams,
) -> float:
    # 中文说明
    # 计算期望成本（实施差额）。
    """Compute expected cost (implementation shortfall)."""
    trade_list = np.asarray(trade_list, dtype=float)
    compute_trajectory_from_list(trade_list, params.X)
    X = params.X
    tau = params.tau
    gamma = params.gamma_price
    eta = params.eta_price
    epsilon = params.epsilon_price

    perm_cost = 0.5 * gamma * X**2
    fixed_cost = epsilon * abs(X)
    temp_cost = eta * np.sum(trade_list**2) / tau

    return perm_cost + fixed_cost + temp_cost


# %% [markdown]
# <a id="execution-variance-functional"></a>
#
# #### 执行方差泛函


# %%
def execution_variance(
    trade_list: np.ndarray,
    params: AlmgrenChrissParams,
) -> float:
    # 中文说明
    # 计算执行方差（时机风险）。
    """Compute execution variance (timing risk)."""
    trajectory = compute_trajectory_from_list(trade_list, params.X)
    sigma = params.sigma_price_daily
    tau = params.tau

    # 每期先交易、后发生冲击，因此冲击作用于交易后剩余的持仓。
    return sigma**2 * tau * np.sum(trajectory[1:] ** 2)


# %% [markdown]
# <a id="execution-standard-deviation-helper"></a>
#
# #### 执行标准差辅助函数


# %%
def execution_std(trade_list: np.ndarray, params: AlmgrenChrissParams) -> float:
    # 中文说明
    # 计算执行标准差。
    """Compute execution standard deviation."""
    return np.sqrt(execution_variance(trade_list, params))


# %%
twap_trades = np.full(params.N, params.X / params.N)

aggressive_trades = np.zeros(params.N)
aggressive_trades[0] = params.X  # 第一期一次卖完

gradual_trades = np.zeros(params.N)
gradual_trades[:5] = params.X / 5  # 在前 5 期卖完

strategies = {
    "TWAP": twap_trades,
    "Aggressive": aggressive_trades,
    "Front-loaded": gradual_trades,
}

notional = params.X * params.S0
strategy_comparison = pl.DataFrame(
    [
        {
            "strategy": name,
            "spread_bps": params.epsilon_price * params.X / notional * 10_000,
            "permanent_bps": 0.5 * params.gamma_price * params.X**2 / notional * 10_000,
            "temporary_bps": params.eta_price * np.sum(trades**2) / params.tau / notional * 10_000,
            "total_cost_bps": expected_cost(trades, params) / notional * 10_000,
            "risk_bps": execution_std(trades, params) / notional * 10_000,
        }
        for name, trades in strategies.items()
    ]
)
strategy_comparison

# %% [markdown]
# **读表**：三列成本中，只有一列响应执行计划。无论如何卖出，每股都要付价差；清空整个仓位造成的永久冲击相同，无论花一小时还是一周。因此这两列从表头到表尾都不变。暂时冲击由计划自身造成，正是优化的对象；风险列则表明付出这项成本换来了什么。
#
# 一次卖完没有任何时机风险，因为不再留下暴露的仓位，但代价是最高的暂时冲击。等速卖出在两个方面恰好相反。这两种都不能作为普遍最优解；它们是下一节将描绘的空间的两个端点。

# %% [markdown]
# <a id="part-3-optimal-trajectory"></a>
#
# ## 第三部分：最优轨迹
#
# <a id="mean-variance-optimization"></a>
#
# ### 均值－方差优化
#
# 交易者最小化：
# $$\min_{n_1, ..., n_N} E[C] + \lambda V[C]$$
#
# 其中 $\lambda$ 是风险厌恶参数。
#
# <a id="exact-finite-period-solution"></a>
#
# ### 有限期数的精确解
#
# 对于本例使用的离散目标，定义：
# $$\theta = \frac{\lambda \sigma_P^2 \tau^2}{\eta}, \qquad
# \alpha = \operatorname{arccosh}\left(1 + \frac{\theta}{2}\right)
# = 2\operatorname{asinh}\left(\frac{\sqrt{\theta}}{2}\right).$$
#
# 跨越 $N$ 期的精确库存路径为：
# $$x_k = X \frac{\sinh\left(\alpha(N-k)\right)}{\sinh(\alpha N)}.$$
#
# 常见的连续时间参数是小步长近似 $\kappa = \alpha/\tau \approx \sqrt{\lambda\sigma_P^2/\eta}$。若 $\theta$ 并不小，直接使用近似量可能给出不正确的最优解。$\lambda$ 的数值尺度仍取决于 $\sigma_P$ 和 $\eta$ 的美元单位，因此这里报告参数扫描，而不把某个数值当成普适校准。


# %%
def optimal_trajectory(
    params: AlmgrenChrissParams,
    risk_aversion: float,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 计算有限期数的精确 Almgren–Chriss 轨迹。
    #
    # 参数
    # ----------
    # params：AlmgrenChrissParams
    # risk_aversion：float
    #     风险厌恶参数 λ（数值越高，卖出越急）。
    #
    # 返回
    # -------
    # times：数组
    #     各时间点。
    # trajectory：数组
    #     每个时点的最优剩余仓位。
    """
    Compute the exact finite-period Almgren-Chriss trajectory.

    Parameters
    ----------
    params : AlmgrenChrissParams
    risk_aversion : float
        Risk aversion parameter λ (higher = more aggressive)

    Returns
    -------
    times : array
        Time points
    trajectory : array
        Optimal position at each time
    """
    X = params.X
    T = params.T
    N = params.N
    tau = params.tau
    sigma = params.sigma_price_daily
    eta = params.eta_price

    if risk_aversion < 0:
        raise ValueError("risk_aversion must be nonnegative")
    times = np.linspace(0, T, N + 1)
    theta = risk_aversion * sigma**2 * tau**2 / eta
    if theta == 0:
        trajectory = X * (1 - times / T)
    else:
        alpha = 2 * np.arcsinh(np.sqrt(theta) / 2)
        periods_remaining = np.arange(N, -1, -1, dtype=float)
        scaled_remaining = alpha * periods_remaining
        scaled_horizon = alpha * N
        numerator = np.exp(scaled_remaining - scaled_horizon) * -np.expm1(-2 * scaled_remaining)
        denominator = -np.expm1(-2 * scaled_horizon)
        trajectory = X * numerator / denominator
    trajectory[-1] = 0.0

    return times, trajectory


# %% [markdown]
# <a id="convert-trajectory-to-trade-list"></a>
#
# #### 将持仓轨迹转换为交易列表


# %%
def trajectory_to_trades(trajectory: np.ndarray) -> np.ndarray:
    # 中文说明
    # 将持仓轨迹转换为各期交易量。
    """Convert position trajectory to trade list."""
    return -np.diff(trajectory)


# %% [markdown]
# <a id="reading-a-schedule-as-a-half-life"></a>
#
# ### 用清仓半衰期解读执行计划
#
# $\lambda$ 很难直接解释，因此下文还以**清仓半衰期**标注各个计划，即卖出一半仓位所需的时间。等量计划的半衰期精确等于总期限的一半，而急迫计划会较早卖出一半。在不同价格和持仓规模之间，这个时长比 $\lambda$ 更可比。


# %%
def liquidation_half_life(times: np.ndarray, trajectory: np.ndarray) -> float:
    # 中文说明
    # 剩余仓位首次降至初始规模一半所经过的时间。
    """Elapsed time at which the remaining position first falls to half its starting size."""
    remaining = trajectory / trajectory[0]
    return float(np.interp(0.5, remaining[::-1], times[::-1]))


# %%
fig = go.Figure()
trajectory_styles = [
    dict(color=COLORS["neutral"], dash="dash", width=1.5),
    dict(color=COLORS["silver"], dash="dot", width=1.5),
    dict(color=COLORS["slate"], dash="dashdot", width=1.5),
    dict(color=COLORS["amber"], dash="solid", width=2),
    dict(color=COLORS["blue"], dash="solid", width=3),
]

for line_style, lambda_ in zip(trajectory_styles, TRAJECTORY_RISK_AVERSIONS):
    times, traj = optimal_trajectory(params, lambda_)
    half_life = liquidation_half_life(times, traj)
    label = f"λ = {lambda_:.0e}" if lambda_ else "λ = 0 (even schedule)"
    _ = fig.add_scatter(
        x=times,
        y=traj / params.X,
        mode="lines",
        name=f"{label}, half sold by day {half_life:.2f}",
        line=line_style,
    )

# 显示文字：不同风险厌恶程度下，剩余仓位随执行时间的变化
# 显示文字：已用执行时间（天）
# 显示文字：剩余仓位
fig.update_layout(
    title="Remaining position over the execution horizon, by risk aversion",
    xaxis_title="Elapsed execution time (days)",
    yaxis_title="Remaining position",
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1],
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
# 显示文字：五条曲线都从满仓开始，到期末降至零。风险厌恶为零时是一条对角直线；厌恶程度越高，曲线越往直线下方弯，起点后迅速下降，随后贴近图底部延伸，表示前段时间已经卖出大部分仓位。图例列出每条曲线的半衰期。
show_plotly_with_alt(
    fig,
    "Five curves of remaining position against elapsed time, all starting fully invested and "
    "ending at zero. The zero-aversion curve is a straight diagonal; each higher aversion bows "
    "further below it, dropping away from the start and then running along the bottom of the "
    "plot, so most of the position is gone in the first part of the horizon. The legend gives "
    "each curve's half-life.",
)

# %% [markdown]
# **读图**：直的对角线是各期卖出同样股数的等量计划，不对风险赋予额外权重。其下各条曲线早期卖得更快，因此在余下期限维持较小仓位，这正是降低方差项所计敞口的方式。图例以天为单位给出半衰期，直观展示提速多少，无须关注 $\lambda$ 采取什么单位。

# %% [markdown]
# <a id="part-4-efficient-frontier-of-execution"></a>
#
# ## 第四部分：执行的有效前沿
#
# 在一段范围内扫描 $\lambda$，可找出模型中值得考虑的每一种计划。把各计划的期望成本对风险作图，得到**有效前沿**：其中任意计划都找不到另一个同时更便宜且风险更低的计划。曲线左下方的点无法达到，右上方的点则会被前沿上的某个点支配。
#
# 这条曲线将选择具体化。沿曲线移动，并不是寻找唯一最优点，因为每个点对某种偏好的交易者都是最优的。要决定的是，为减少一个基点的不确定性，值得额外付出多少个基点的期望成本。


# %%
def compute_efficient_frontier(
    params: AlmgrenChrissParams,
    n_points: int = 50,
) -> pl.DataFrame:
    # 中文说明
    # 计算执行策略的有效前沿。
    """Compute the efficient frontier of execution strategies."""
    lambdas = np.logspace(*FRONTIER_LOG10_RANGE, n_points)

    results = []
    for lambda_ in lambdas:
        _, traj = optimal_trajectory(params, lambda_)
        trades = trajectory_to_trades(traj)

        cost = expected_cost(trades, params)
        risk = execution_std(trades, params)

        results.append(
            {
                "lambda": lambda_,
                "expected_cost": cost,
                "cost_bps": cost / (params.X * params.S0) * 10000,
                "risk_std": risk,
                "risk_bps": risk / (params.X * params.S0) * 10000,
            }
        )

    return pl.DataFrame(results)


# %%
frontier = compute_efficient_frontier(params, n_points=N_RISK_AVERSIONS)

strategies_to_mark = [
    (1e-8, "Patient (λ=1e-8)"),
    (1e-7, "Balanced (λ=1e-7)"),
    (1e-6, "Urgent (λ=1e-6)"),
]

# %%
fig = go.Figure()
frontier_for_plot = frontier.sort("risk_bps")
_ = fig.add_scatter(
    x=frontier_for_plot["risk_bps"].to_list(),
    y=frontier_for_plot["cost_bps"].to_list(),
    mode="lines",
    name="Efficient Frontier",
    line=dict(color=COLORS["blue"], width=3),
)
for color, (lambda_, name) in zip(ml4t_palette(3, categorical=True), strategies_to_mark):
    row = (
        frontier.with_columns(distance=(pl.col("lambda").log10() - np.log10(lambda_)).abs())
        .sort("distance")
        .row(0, named=True)
    )
    _ = fig.add_scatter(
        x=[row["risk_bps"]],
        y=[row["cost_bps"]],
        mode="markers",
        marker=dict(size=11, symbol="star", color=color),
        name=name,
    )
# 显示文字：实施差额的期望值与标准差
# 显示文字：实施差额标准差（基点）
# 显示文字：期望实施差额（基点）
fig.update_layout(
    title="Expected implementation shortfall against its standard deviation",
    xaxis_title="Implementation-shortfall standard deviation (bps)",
    yaxis_title="Expected implementation shortfall (bps)",
    height=500,
)
# 显示文字：有效前沿是一条从左向右下降的凸曲线：左上为期望成本高、风险低，右下为成本低、风险高。沿线三颗星标出耐心、平衡和急迫计划。靠近急迫端时曲线较陡，靠近耐心端时几乎水平。
show_plotly_with_alt(
    fig,
    "The efficient frontier as a convex curve falling from left to right: high expected cost with "
    "low risk at the upper left, low cost with high risk at the lower right. Three starred points "
    "mark the patient, balanced and urgent schedules along it. The curve is steep at the urgent "
    "end and nearly flat at the patient end.",
)

# %%
cheapest = frontier.sort("cost_bps").row(0, named=True)
safest = frontier.sort("risk_bps").row(0, named=True)
# 显示文字：前沿上最便宜的计划：期望成本 `{cheapest['cost_bps']:.2f}` 个基点，风险 `{cheapest['risk_bps']:.1f}` 个基点
# 风险最低的计划：期望成本 `{safest['cost_bps']:.2f}` 个基点，风险 `{safest['risk_bps']:.1f}` 个基点
# 将风险降到该水平需增加 `{safest['cost_bps'] - cheapest['cost_bps']:.2f}` 个基点的期望成本；沿整条前沿平均，每减少一个基点的风险，成本增加 `{(safest['cost_bps'] - cheapest['cost_bps']) / (cheapest['risk_bps'] - safest['risk_bps']):.3f}` 个基点
print(
    f"Cheapest schedule on the frontier: {cheapest['cost_bps']:.2f} bps expected cost, "
    f"{cheapest['risk_bps']:.1f} bps risk\n"
    f"Least risky schedule:              {safest['cost_bps']:.2f} bps expected cost, "
    f"{safest['risk_bps']:.1f} bps risk\n"
    f"Buying that reduction in risk costs "
    f"{safest['cost_bps'] - cheapest['cost_bps']:.2f} bps of expected cost, or "
    f"{(safest['cost_bps'] - cheapest['cost_bps']) / (cheapest['risk_bps'] - safest['risk_bps']):.3f}"
    " bps of cost per basis point of risk removed, averaged across the frontier"
)

# %% [markdown]
# **读前沿**：曲线明显不是直线。靠近耐心端时几乎平坦，略微快于等量计划就能以很小的代价换来相当大的风险下降。靠近急迫端时曲线陡峭，再降低一点风险所花的成本可能是前一次的好几倍。若交易者对紧迫度没有强烈偏好，却始终留在最平的端点，就放弃了前沿上成本低廉的那一段风险改善。

# %% [markdown]
# <a id="part-5-what-each-schedule-would-actually-have-paid"></a>
#
# ## 第五部分：各执行计划实际会付出多少成本？
#
# 有效前沿给出期望成本和标准差。单凭这两个数看不出结果分布的形状，而交易者关心的是分布的不利尾部，而非二阶矩。
#
# 因此，每种计划都在一千条模拟价格路径上执行。各计划共用这些路径：在第 37 次模拟中，计划 A 和计划 B 面对完全相同的冲击序列，因此两者的结果若有差异，只能来自执行计划本身。路径还按镜像配对：每条路径都再运行一次，并将每个冲击的符号反转。这样一来，冲击的平均值恰好为零，每种计划的模拟均值都精确等于其解析期望成本，而不只是接近该值。


# %%
def simulate_single_execution(
    params: AlmgrenChrissParams,
    trade_list: np.ndarray,
    shocks: np.ndarray,
) -> dict:
    # 中文说明
    # 在 Almgren–Chriss 价格动态下模拟一条执行路径。
    #
    # `shocks` 是预先生成的标准正态抽样数组，每期一个。这样不同策略在相同模拟编号下可用*同一条*价格路径评估。此配对蒙特卡洛设计排除了因使用不同随机路径给策略比较带来的噪声。
    """Simulate one execution path under Almgren-Chriss price dynamics.

    `shocks` is a pre-generated array of standard-normal draws (one per period)
    so that different strategies can be evaluated against the *same* price path
    for a given simulation index - a paired Monte Carlo design that removes
    sampling noise from the strategy comparison.
    """
    trade_list = np.asarray(trade_list, dtype=float)
    shocks = np.asarray(shocks, dtype=float)
    compute_trajectory_from_list(trade_list, params.X)
    if shocks.shape != trade_list.shape or not np.isfinite(shocks).all():
        raise ValueError("shocks must be finite with one value per trade")
    tau = params.tau
    sigma = params.sigma_price_daily
    gamma = params.gamma_price
    eta = params.eta_price
    epsilon = params.epsilon_price
    price = params.S0
    total_proceeds = 0.0
    prices = [price]

    for k, n_k in enumerate(trade_list):
        exec_price = price - 0.5 * gamma * n_k - epsilon - eta * n_k / tau
        total_proceeds += exec_price * n_k
        price = price - gamma * n_k
        price = price + sigma * np.sqrt(tau) * shocks[k]
        prices.append(price)

    avg_exec_price = total_proceeds / params.X
    is_dollar = params.S0 * params.X - total_proceeds
    is_bps = is_dollar / (params.S0 * params.X) * 10000
    return {
        "avg_exec_price": avg_exec_price,
        "final_price": prices[-1],
        "is_dollar": is_dollar,
        "is_bps": is_bps,
        "total_proceeds": total_proceeds,
    }


# %% [markdown]
# <a id="monte-carlo-wrapper-for-execution-paths"></a>
#
# ### 执行路径的蒙特卡洛封装


# %%
def simulate_execution(
    params: AlmgrenChrissParams,
    trade_list: np.ndarray,
    n_simulations: int = 1000,
    seed: int = SEED,
) -> pl.DataFrame:
    # 中文说明
    # 在价格动态下模拟执行。
    #
    # 不同策略在相同模拟编号下共用路径。连续的编号从 np.random.default_rng(seed + sim // 2) 生成符号相反的对偶冲击。运行次数为偶数时，各策略均以自己的解析期望成本为中心。
    #
    # 返回
    # -------
    # 包含模拟结果的 DataFrame。
    """
    Simulate execution with price dynamics.

    Simulation indices share paths across strategies. Consecutive indices use
    antithetic shocks from ``np.random.default_rng(seed + sim // 2)`` so an even
    run count centers each strategy on its analytical expected cost.

    Returns
    -------
    DataFrame with simulation results
    """
    if n_simulations <= 0 or n_simulations % 2:
        raise ValueError("n_simulations must be a positive even integer")
    results = []

    for sim in range(n_simulations):
        pair_index = sim // 2
        rng = np.random.default_rng(seed + pair_index)
        shocks = rng.standard_normal(len(trade_list))
        if sim % 2:
            shocks = -shocks
        result = simulate_single_execution(params, trade_list, shocks)
        result["simulation"] = sim
        results.append(result)

    return pl.DataFrame(results)


# %%
simulation_results = {}

simulation_labels = [
    "Even schedule (λ=0)",
    "Balanced (λ=1e-7)",
    "Urgent (λ=1e-6)",
]
for name, risk_aversion in zip(simulation_labels, SIMULATION_RISK_AVERSIONS):
    _, traj = optimal_trajectory(params, risk_aversion)
    trades = trajectory_to_trades(traj)
    sim_df = simulate_execution(params, trades, n_simulations=N_SIMULATIONS)
    simulation_results[name] = sim_df

# %% [markdown]
# <a id="tca-summary-statistics"></a>
#
# #### 交易成本分析（TCA）汇总统计

# %%
tca_summary = pl.DataFrame(
    [
        {
            "strategy": name,
            "is_mean_bps": df["is_bps"].mean(),
            "is_std_bps": df["is_bps"].std(),
            "is_p5_bps": df["is_bps"].quantile(0.05),
            "is_p95_bps": df["is_bps"].quantile(0.95),
        }
        for name, df in simulation_results.items()
    ]
)
tca_summary

# %% [markdown]
# **读表**：模拟所得的均值复现了解析期望成本。两个分位数界定了一个单看均值看不出的区间，十次模拟执行中有九次的结果落在其中。实施差额为负，表示卖出成交均价优于到达价格。按原文的说法，只要市场在仓位尚未卖完时向有利方向变动，就会出现这种结果。〔译注：严格来说，有利变动带来的收益须足以抵消价差和市场冲击等执行成本，实施差额才会为负。〕因此，较宽的分布既包含好结果，也包含坏结果，两者都源于同样的离散程度。

# %%
fig = go.Figure()
distribution_colors = ml4t_palette(len(simulation_results), categorical=True)
for color, (name, df) in zip(distribution_colors, simulation_results.items()):
    shortfall = np.sort(df["is_bps"].to_numpy())
    cumulative_probability = np.arange(1, len(shortfall) + 1) / len(shortfall)
    _ = fig.add_scatter(
        x=shortfall,
        y=cumulative_probability,
        mode="lines",
        name=name,
        line=dict(color=color, width=2),
    )
risk_neutral_row = tca_summary.row(0, named=True)
risk_averse_row = tca_summary.row(-1, named=True)
dispersion_reduction = risk_neutral_row["is_std_bps"] - risk_averse_row["is_std_bps"]
mean_cost_increase = risk_averse_row["is_mean_bps"] - risk_neutral_row["is_mean_bps"]
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"], line_width=1)
# 显示文字：不同执行计划的实施差额累积分布
# 显示文字：实施差额（基点；正值表示较差）
# 显示文字：累积概率
fig.update_layout(
    title="Cumulative distribution of implementation shortfall, by schedule",
    xaxis_title="Implementation shortfall (bps; positive is worse)",
    yaxis_title="Cumulative probability",
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1],
    height=500,
)
# 显示文字：三条实施差额的累积分布曲线。等量计划的曲线最平缓，横跨范围最宽；急迫计划的曲线更陡、更窄，中心位置比其余两条稍靠右。
show_plotly_with_alt(
    fig,
    "Three cumulative distribution curves of implementation shortfall. The even schedule's curve "
    "is the shallowest and spans the widest range; the urgent schedule's is much steeper and "
    "narrower, and sits slightly to the right of the others at its centre.",
)

# %% tags=["results"]
# 显示文字：**读曲线：** 将等量计划改为急迫计划，实施差额的标准差从 **`{risk_neutral_row['is_std_bps']:.0f}`** 降至 **`{risk_averse_row['is_std_bps']:.0f}`**，减少 **`{dispersion_reduction:.0f}` 个基点**，同时平均成本增加 **`{mean_cost_increase:.2f}` 个基点**。更陡的曲线对应更窄的分布，几乎全部概率集中在一个较小区间；等量计划在两侧延伸的范围均宽出数倍。
display(
    Markdown(
        f"**Reading the curves:** Moving from the even schedule to the urgent one cuts the "
        f"standard deviation of the shortfall by **{dispersion_reduction:.0f} bps**, from "
        f"**{risk_neutral_row['is_std_bps']:.0f}** to **{risk_averse_row['is_std_bps']:.0f}**, and "
        f"raises the mean cost by **{mean_cost_increase:.2f} bps**. The steeper curve is the "
        "narrower distribution: nearly all of its probability is packed into a small range, while "
        "the even schedule's spreads across a range several times as wide in both directions."
    )
)

# %% [markdown]
# <a id="part-6-what-the-linear-impact-assumption-costs"></a>
#
# ## 第六部分：假设线性冲击的代价
#
# 第三部分能得到闭式解，是因为假设暂时冲击与交易速率呈线性关系。这使建模方便，而 `03_market_impact_calibration` 指出了平方根形状可能更接近实际。本节用两种模型为同一计划计价，衡量这项假设会造成多少差异。
#
# 比较之前，必须先把两个模型放在同一尺度上。幂指数与系数不能彼此独立地解释：将为一个指数拟合的系数直接换用到另一个指数，会同时改变成本水平与曲线形状，所得差异无法判断哪种形状更准确。因此让两者在明确的参考参与率下给出相同成本，剩下的差别才只与形状有关。
#
# 还有三种值得了解、但本例未实现的扩展：日内流动性变化，因此等量计划并不意味着等参与率；波动率随市场状态变化；交易信号随时间衰减，因此即使不考虑风险厌恶也可能有理由加快交易。


# %% [markdown]
# <a id="non-linear-impact-extension"></a>
#
# #### 非线性冲击扩展


# %%
@dataclass
class ExtendedParams(AlmgrenChrissParams):
    # 中文说明
    # 扩展参数以支持非线性冲击。
    """Extended parameters with non-linear impact."""

    impact_exponent: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 < self.impact_exponent <= 1:
            raise ValueError("impact_exponent must lie in (0, 1]")


# %% [markdown]
# <a id="non-linear-cost-functional"></a>
#
# #### 非线性成本泛函


# %%
def expected_cost_nonlinear(
    trade_list: np.ndarray,
    params: ExtendedParams,
    reference_participation: float,
) -> float:
    # 中文说明
    # 计算幂律暂时冲击与线性模型对齐后的期望成本。
    #
    # 重新缩放系数，使两种模型在 `reference_participation` 处承担同样的每股让价，从而仅留下幂指数的差异。
    """Expected cost with a power-law temporary impact matched to the linear model.

    The coefficient is rescaled so both models charge the same per-share concession at
    `reference_participation`, leaving the exponent as the only difference between them.
    """
    trade_list = np.asarray(trade_list, dtype=float)
    compute_trajectory_from_list(trade_list, params.X)
    if not 0 < reference_participation <= 1:
        raise ValueError("reference_participation must lie in (0, 1]")
    X = params.X
    tau = params.tau
    gamma = params.gamma_price
    epsilon = params.epsilon_price
    alpha = params.impact_exponent

    perm_cost = 0.5 * gamma * X**2
    fixed_cost = epsilon * abs(X)
    interval_market_volume = params.ADV * tau
    participation = trade_list / interval_market_volume
    # 令 p 等于参考参与率时，线性模型收取 eta * p，幂律模型收取 eta_matched * p**alpha。
    eta_matched = params.eta * reference_participation ** (1 - alpha)
    temp_cost = params.S0 / 10_000 * eta_matched * np.sum(trade_list * participation**alpha)

    return perm_cost + fixed_cost + temp_cost


# %%
extended_params = ExtendedParams(
    X=100_000,
    T=5.0,
    N=50,
    S0=100.0,
    sigma=0.30,
    gamma=25.0,
    eta=160.0,
    epsilon=1.0,
    ADV=1_000_000,
    impact_exponent=0.5,
)

twap_trades = np.full(extended_params.N, extended_params.X / extended_params.N)
reference_participation = twap_slice / interval_volume

# 显示文字：两种模型在 `{reference_participation:.1%}` 的参与率对齐，这正是等量计划的交易参与率
print(
    f"Both models matched at {reference_participation:.1%} participation, the rate an even "
    f"schedule trades at\n"
)
print(f"{'schedule':<14}{'participation':>14}{'linear':>12}{'square root':>14}{'ratio':>9}")
for name, trades in strategies.items():
    linear_cost = expected_cost(trades, params)
    nonlinear_cost = expected_cost_nonlinear(trades, extended_params, reference_participation)
    peak = trades.max() / interval_volume
    print(
        f"{name:<14}{peak:>13.0%} {linear_cost:>11,.0f} {nonlinear_cost:>13,.0f} "
        f"{nonlinear_cost / linear_cost:>8.2f}"
    )

# %% [markdown]
# **解读比较**：两个模型在等量计划自身的参与率处对齐，对该计划的估价因而几乎完全相同。余下的固定部分来自价差与永久冲击，均不受幂指数影响。离开参考点后，两者按照平方根关系所预示的方向分离：若将订单集中到数量较少、规模较大的子单上，参与率大幅提高，平方根模型的成本低于线性模型，因为每股让价的增速低于参与率的增速。
#
# 实际含义与初看数字时的直觉相反。线性模型会高估快速交易的成本，因此按它优化的交易者，在前段安排的交易会少于恰当水平。幂指数并非成本估计中的小细节，它会改变执行计划本身。

# %% [markdown]
# <a id="part-7-reading-a-transaction-cost-report"></a>
#
# ## 第七部分：阅读交易成本报告
#
# **交易成本分析**是交易台事后对已成交订单与各项基准进行比较。三种基准回答三个不同问题：
#
# - **到达价格**：从作出决策的时刻起，为执行这项决定承担了多少成本？这是实施差额，执行期间市场变动的代价也计入计划。
# - **全天成交量加权均价**：成交相对于当天按市场成交量平均参与而言是好是坏？它没有回答当日是否适宜交易。
# - **收盘价**：如果等到最后才交易，这笔仓位会以什么价格成交？
#
# 下方报告来自一条模拟价格路径上的平衡计划，所有成交记录均由上述模型生成，并非手动输入。


# %%
def generate_tca_report(
    executed_trades: pl.DataFrame,
    benchmark_prices: dict,
    params: AlmgrenChrissParams,
) -> dict:
    # 中文说明
    # 将一组成交分别与到达价、VWAP 和收盘价基准比较。
    """Score a set of fills against arrival, VWAP and closing benchmarks."""
    required = {"timestamp", "shares", "exec_price"}
    if not required.issubset(executed_trades.columns):
        raise ValueError(f"executed_trades must contain {sorted(required)}")
    if (executed_trades["shares"] <= 0).any() or (executed_trades["exec_price"] <= 0).any():
        raise ValueError("shares and execution prices must be positive")
    total_shares = executed_trades["shares"].sum()
    total_value = (executed_trades["shares"] * executed_trades["exec_price"]).sum()
    avg_price = total_value / total_shares

    arrival = benchmark_prices["arrival"]
    vwap = benchmark_prices["vwap"]
    close = benchmark_prices["close"]
    if min(arrival, vwap, close) <= 0:
        raise ValueError("benchmark prices must be positive")

    return {
        "total_shares": total_shares,
        "total_value": total_value,
        "avg_exec_price": avg_price,
        "vs_arrival_bps": (arrival - avg_price) / arrival * 10000,
        "vs_vwap_bps": (vwap - avg_price) / vwap * 10000,
        "vs_close_bps": (close - avg_price) / close * 10000,
        "assumed_half_spread_bps": params.epsilon,
    }


# %% [markdown]
# <a id="produce-one-execution-to-report-on"></a>
#
# ### 生成一次可供报告的模拟执行
#
# 将平衡计划放到一条模拟价格路径上执行，记录每笔实际模拟成交的价格。同一路径上市场自身的成交量加权均价是自然的 VWAP 基准，最后一个价格则是收盘价。


# %%
def executed_fills(
    params: AlmgrenChrissParams,
    trade_list: np.ndarray,
    shocks: np.ndarray,
) -> tuple[pl.DataFrame, dict]:
    # 中文说明
    # 返回一次模拟执行产生的各笔成交及其对应的评估基准。
    """Return the fills one simulated execution produced, and the benchmarks to score them on."""
    tau, sigma = params.tau, params.sigma_price_daily
    gamma, eta, epsilon = params.gamma_price, params.eta_price, params.epsilon_price
    price = params.S0
    fills, unaffected = [], []
    for k, n_k in enumerate(trade_list):
        exec_price = price - 0.5 * gamma * n_k - epsilon - eta * n_k / tau
        fills.append(
            {
                "timestamp": REPORT_START + timedelta(minutes=REPORT_INTERVAL_MINUTES * k),
                "shares": float(n_k),
                "exec_price": exec_price,
            }
        )
        unaffected.append(price)
        price = price - gamma * n_k + sigma * np.sqrt(tau) * shocks[k]
    prices = np.asarray(unaffected)
    return pl.DataFrame(fills), {
        "arrival": params.S0,
        # 本模型设定每个区间的市场成交量相同，因此整个期限的成交量加权均价就是各区间价格的简单平均。
        "vwap": float(prices.mean()),
        "close": float(price),
    }


# %%
_, balanced_traj = optimal_trajectory(params, SIMULATION_RISK_AVERSIONS[1])
balanced_trades = trajectory_to_trades(balanced_traj)
report_shocks = np.random.default_rng(SEED).standard_normal(len(balanced_trades))
example_trades, benchmarks = executed_fills(params, balanced_trades, report_shocks)
tca = generate_tca_report(example_trades, benchmarks, params)

# %%
tca_report = pl.DataFrame(
    [
        {"metric": "Shares executed", "value": f"{tca['total_shares']:,.0f}", "kind": "measured"},
        {"metric": "Proceeds ($)", "value": f"{tca['total_value']:,.0f}", "kind": "measured"},
        {
            "metric": "Average fill price ($)",
            "value": f"{tca['avg_exec_price']:.4f}",
            "kind": "measured",
        },
        {
            "metric": "vs arrival price (bps)",
            "value": f"{tca['vs_arrival_bps']:+.1f}",
            "kind": "measured",
        },
        {
            "metric": "vs market VWAP (bps)",
            "value": f"{tca['vs_vwap_bps']:+.1f}",
            "kind": "measured",
        },
        {
            "metric": "vs closing price (bps)",
            "value": f"{tca['vs_close_bps']:+.1f}",
            "kind": "measured",
        },
        {
            "metric": "Half-spread charged (bps)",
            "value": f"{tca['assumed_half_spread_bps']:.1f}",
            "kind": "assumed",
        },
    ]
)
tca_report

# %% [markdown]
# **读报告**：要留意 `kind` 列。前六行是根据模拟中发生的成交与观察到的价格进行的运算，最后一行则是人为选择的输入；它之所以出现在报告中，是因为每笔成交都扣除了这一项。
#
# 与收盘价比较的一行最需谨慎。价格在这一期限内自身就可随机波动数百个基点，任何单一路径上的该行结果主要反映随机游走碰巧在哪里结束，几乎不能说明执行优劣。大量执行取平均后才有信息，单次结果近乎没有意义；这正是第五部分模拟一千次的原因。
#
# 报告无法直接把实施差额拆成冲击和时机两项。要完成这种分解，必须知道订单从未发送时价格会怎么走，而这个价格无处可查，是反事实。若一份报告分别列出冲击和时机成本，那其实是某种模型的判断，应注明所用模型。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **将可由执行计划控制的成本与固定部分分开。** 每股都付价差，平仓的永久冲击也与执行用时无关。在此模型中仅有暂时冲击响应执行计划，是可优化的成本。如果只报告主要由固定成本构成的总额，就会掩盖真正的改善空间。
#
# 2. **把紧迫度写成计划。** 模型将时机风险厌恶转换为具体轨迹，用半衰期表述后，即使仓位不同也可比较。“这单要积极一点”并不是可审计的指令。
#
# 3. **前沿是弯曲的，所在位置比单纯处于前沿更重要。** 耐心端可以用很小的代价大幅降风险；急迫端每一份额外的风险改善可能要比上一份多花好几倍。两端各自适合不同偏好，低成本的改善空间只在其中一端。
#
# 4. **使用共同价格路径比较计划。** 让各计划分别使用自己的随机抽样，会使差异混入抽样噪声。各计划共用相同冲击，并使用镜像配对，可去除这种干扰，使模拟均值精确复现解析期望。
#
# 5. **用可以同测量值核对的单位报告冲击系数。** 将暂时冲击表示为占用区间成交量全部份额时的基点数，可同 `03_market_impact_calibration` 中讨论的平方根系数比较。只写未经换算的价格系数，则连差了三个数量级的数值也可能看起来合理。
#
# 6. **成本报告可衡量相对基准的滑点，归因需要模型。** 把实施差额拆成冲击与时机成本，需要知道假如从未发单时本应出现的价格。这是反事实，因此任何分解都是模型输出，都应如实标注。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 冲击系数是给定值，并未使用执行记录拟合。所选量级参考本章自身的测量，决定了这里各项结果的形状，而水平值仍取决于这个选择。
# - 假设暂时冲击与交易速率呈线性，才有这里的闭式解，但 `03_market_impact_calibration` 认为实际曲线未必如此。第六部分用平方根指数给同一计划重新计价，展示差异有多大，并未按新形状再次优化。平方根冲击下的最优计划并不是这里展示的计划。
# - 整个期限内波动率、流动性和冲击系数均固定。真实日内流动性遵循 `03_market_impact_calibration` 所示的量形，因此等股数计划并不意味着等参与率。
# - 价格过程无漂移、无序列相关，因此模型没有值得据以交易的方向观点。衰减信号原本可以提供风险厌恶以外的紧迫理由，但本例没有这种信号。
# - 模拟按模型价格成交每一笔子单，没有未成交，也没有其他参与者过来与该单交叉成交的情形。
#
# **下一步**：`08_ml_dynamic_execution` 允许计划随市场条件到来作出响应，不必预先锁定整条轨迹。
#
# **教材**：第 18 章第 18.6 节。
