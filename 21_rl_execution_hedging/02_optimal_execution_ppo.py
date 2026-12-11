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
# <a id="optimal-execution-with-ppo"></a>
#
# # 用 PPO 优化交易执行
#
# **第 21 章：用强化学习执行交易与对冲风险**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 交易员必须在固定步数内卖出固定数量的资产。一次卖完会推动价格朝订单不利的方向移动；分散卖出则使未售余量暴露于之后的价格变化。执行算法的任务，就是设计一套调和这两种风险的安排。本笔记本训练 PPO 智能体，让它逐步决定出售进度，再在同一批模拟市场路径上，与两种固定执行计划作比较。
#
# 为了让读者有据可依地解读，两种基准都在逐字节相同的价格路径上运行。解析基准获得了一项明确披露的信息优势。诊断既报告每种执行计划的成本，也说明它选择在哪一段时间集中交易。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 用相对于订单到达时名义金额的基点数衡量执行计划的实施差额（implementation shortfall），并指出价差、冲击和等待分别如何影响成本。
# - 根据风险厌恶参数与市场统计量构造离散 Almgren–Chriss 执行计划，解释为什么它需要实盘交易员无法提前获知的统计量。
# - 在连续的交易速度动作上训练 PPO，并在相互配对的回合中与固定计划比较，以免将两种策略的差异混同于两条市场路径的差异。
# - 辨认一项计划将交易集中在哪个阶段，解释为什么依靠临近到期才交易取得的较低平均成本，是对届时流动性的押注，不能直接视作节省。
# - 区分模拟器中根据市场数据估计的部分和假设的部分，并说明各自支持哪些结论。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 21.4 节，*应用一：最优交易执行*。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - 第 18 章交易成本，理解实施差额与市场冲击。
# - `rl_calibration.CryptoMarketCalibrator` 使用通过 `data.load_crypto_perps` 读取的 `BTCUSDT` 小时行情，为模拟器拟合波动率、价差和流动性参数。
# - `rl_environments.ExecutionEnv` 是供三种策略共同运行的 Gymnasium 环境。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 用 PPO 优化交易执行：将学到的平仓计划与 TWAP 和 Almgren–Chriss 比较。
"""Optimal execution with PPO - a learned liquidation schedule against TWAP and Almgren-Chriss."""

import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# 每次构建环境，这些依赖都会重复发出弃用提示，与本次运行无关。收敛、溢出和无效值警告仍会显示，因为它们指出可能影响结果的情况。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="stable_baselines3")
warnings.filterwarnings("ignore", category=UserWarning, module="stable_baselines3")

from rl_calibration import CryptoMarketCalibrator
from rl_environments import ExecutionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CALIBRATION_SYMBOL = "BTCUSDT"  # 用于拟合模拟器市场参数的标的
TOTAL_SHARES = 10_000  # 每种策略都必须卖完的母单数量
EXECUTION_HORIZON = 60  # 可用于完成订单的步数
TOTAL_TIMESTEPS = 100_000  # PPO 在训练中可使用的环境步数
EVAL_EPISODES = 20  # 用于评估每种策略的市场路径数
EVAL_SEED_BASE = 1000  # 第一个评估种子，其余种子取后续连续整数
RISK_AVERSION = 1e-4  # 单位价格方差下持有未售头寸的惩罚权重
SCHEDULE_PENALTY = 5e-5  # 偏离匀速参考计划的惩罚权重
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 这些设置决定什么
#
# `RISK_AVERSION` 和 `SCHEDULE_PENALTY` 共同塑造学到的策略，两者作用方向相反。风险厌恶项惩罚仍然持有的待售头寸；提高这一权重，会让智能体更早出售，接受更大的冲击。偏离进度的惩罚则对脱离匀速路径收费，提高它会让智能体无论面对何种市场状况都更靠近 TWAP。两者都是逐步计入奖励的项，在 `ExecutionEnv` 中默认都为零；下面的取值由本笔记本选定。

# %%
display(
    Markdown(f"""
- **Parent order**: {TOTAL_SHARES:,} shares, to be fully liquidated within
  {EXECUTION_HORIZON} steps. The final step sells whatever is left, so no strategy
  can finish holding inventory.
- **Learning budget**: {TOTAL_TIMESTEPS:,} environment steps, about
  {TOTAL_TIMESTEPS / EXECUTION_HORIZON:,.0f} complete liquidations of experience.
- **Evaluation**: {EVAL_EPISODES} episodes on seeds {EVAL_SEED_BASE} to
  {EVAL_SEED_BASE + EVAL_EPISODES - 1}. Every strategy is run on every seed, so the
  comparison is paired path by path.
- **Reward weights**: inventory risk at {RISK_AVERSION:.0e} and schedule deviation at
  {SCHEDULE_PENALTY:.0e}, both applied to a reward otherwise equal to the negative
  shortfall of the step.
""")
)

# %% [markdown]
# <a id="1-what-the-simulator-was-fitted-to-and-what-it-assumes"></a>
#
# ## 1. 模拟器拟合了什么，又假设了什么？
#
# 智能体需要一个会对自身交易作出反应的市场，已记录的价格序列做不到。因此模拟器生成市场路径，再由 `CryptoMarketCalibrator` 使用永续期货小时行情设定参数，使这些路径有据可依。
#
# 并非每项参数都经过估计，这一区别决定读者能用结果支持哪些结论。两项直接拟合，两项是有局限的代理量，还有两项是校准程序最后采用的假设值。

# %%
calibrator = CryptoMarketCalibrator(CALIBRATION_SYMBOL)
source_bars = calibrator.load_data()
cal_params = calibrator.get_execution_env_params()

# %% [markdown]
# <a id="the-parameters-the-environment-receives"></a>
#
# ### 环境实际收到的参数

# %%
calibration_summary = pl.DataFrame(
    [
        {
            "parameter": "garch_alpha",
            "value": cal_params.garch.alpha,
            "source": "fitted: GARCH(1,1) on hourly log returns",
        },
        {
            "parameter": "garch_beta",
            "value": cal_params.garch.beta,
            "source": "fitted: GARCH(1,1) on hourly log returns",
        },
        {
            "parameter": "garch_uncond_vol",
            "value": cal_params.garch.unconditional_vol,
            "source": "fitted: sample standard deviation of hourly returns",
        },
        {
            "parameter": "p_stay_normal",
            "value": cal_params.regimes.transition_matrix[0, 0],
            "source": "fitted: transitions of a rolling-volatility quartile split",
        },
        {
            "parameter": "p_stay_stressed",
            "value": cal_params.regimes.transition_matrix[1, 1],
            "source": "fitted: transitions of a rolling-volatility quartile split",
        },
        {
            "parameter": "spread_normal",
            "value": cal_params.spread_normal,
            "source": "proxy: median hourly high-low range, not a quoted spread",
        },
        {
            "parameter": "spread_stressed",
            "value": cal_params.spread_stressed,
            "source": "proxy: median hourly high-low range, not a quoted spread",
        },
        {
            "parameter": "depth_normal",
            "value": cal_params.depth_normal,
            "source": "proxy: median hourly traded volume, not resting depth",
        },
        {
            "parameter": "depth_stressed",
            "value": cal_params.depth_stressed,
            "source": "proxy: median hourly traded volume, not resting depth",
        },
        {
            "parameter": "permanent_impact",
            "value": cal_params.permanent_impact,
            "source": "assumed: Amihud estimate falls below the floor, so the floor is used",
        },
        {
            "parameter": "temporary_impact",
            "value": cal_params.temporary_impact,
            "source": "assumed: fixed fraction of the permanent coefficient",
        },
    ]
)
calibration_summary

# %% [markdown]
# <a id="three-things-to-notice-before-reading-any-result"></a>
#
# ### 阅读结果前应留意的三件事
#
# **价差代理给出的是上界。**小时行情不含报价，因此 `estimate_spread_depth` 用小时最高与最低价之差的中位数代替买卖价差。对于比特币永续期货这种流动性很强的市场，一小时内的价格极差远宽于实际报价价差，所以本例中每种策略承担的交易成本都远高于同样规模的真实交易。下文的每项比较都以该价差过程为条件：价差逐步变化，也随市场状态变化，而三项计划在不同时点交易不同数量，因此其成交量加权的价差成本各不相同。换成另一种价差过程，排序也可能改变。
#
# **“深度”实际上是成交量。**同一个函数用小时成交量中位数代替订单簿上的挂单数量。这解释了为何压力状态的“深度”反而高于正常状态：市场承压时，成交量往往上升，但订单簿上的挂单深度会下降。于是这个模拟器将承压市场刻画为价差更宽、深度更大，而非价差更宽、深度更浅；承压时参与率上限实际允许的成交数量也更宽松。
#
# **冲击系数属于假设。**`estimate_impact` 先计算 Amihud 非流动性比率，即每成交一美元对应的平均绝对收益，再将其换算为冲击系数，并把数值限制在指定区间。对于流动性如此强的市场，换算结果远低于区间下限，所以交给环境的实际上就是这个下限值。下文冲击模型中的数值没有经过实际冲击测量。

# %% [markdown]
# <a id="what-the-calibration-read"></a>
#
# ### 校准读取了哪些数据

# %%
# 显示文字：``{CALIBRATION_SYMBOL}`` 小时行情：从 `{source_bars['timestamp'].min():%Y-%m-%d}` 至 `{source_bars['timestamp'].max():%Y-%m-%d}`，共 **`{source_bars.height:,}`** 个观测值。以 24 小时滚动波动率划分市场状态，最高四分位组归入压力状态，其余归入正常状态。
display(
    Markdown(f"""
`{CALIBRATION_SYMBOL}` hourly bars: **{source_bars.height:,}** observations from
{source_bars["timestamp"].min():%Y-%m-%d} to {source_bars["timestamp"].max():%Y-%m-%d}.
The regime split assigns the highest quartile of 24-hour rolling volatility to the
stressed state and the rest to the normal state.
""")
)

# %% [markdown]
# <a id="2-the-execution-problem"></a>
#
# ## 2. 执行问题
#
# **实施差额**用作出交易决策时屏幕上的价格作为参照，衡量实际执行的成本。这个参考价称为**到达价**。设到达价为 $P_0$，订单中的第 $i$ 股以 $P_i$ 成交，则卖单的实施差额为
#
# $$\text{IS} = \sum_i (P_0 - P_i)$$
#
# 为使不同规模的订单可比，本文将其报告为到达时名义金额 $P_0 Q$ 的**基点数**（一个基点为百分之一个百分点）。
#
# 三种因素会让卖单的 $P_i$ 低于 $P_0$。**价差**：卖方向买价成交，每股付出半个报价价差。**暂时性冲击**：一步内向订单簿卖出大量资产，会一路吃掉较高的买价，效应大小随**参与率**增加，即随订单消耗的可用流动性份额增加。**永久性冲击**：市场将订单流视为信息，价格无法充分恢复，因此每卖出一股，后续卖出的股票价格都会更低。
#
# 与这三种因素相对，等待也有代价。尚未卖出的头寸会暴露于市场价格自身的变动，奖励中的风险厌恶项正是针对这种敞口计收成本。

# %% [markdown]
# <a id="the-environment"></a>
#
# ### 执行环境
#
# `ExecutionEnv` 是一个处理单次清仓任务的 Gymnasium 环境。其观测由六个数值组成：母单尚未卖出的比例、执行时间剩余比例、当前价差、深度、波动率以及市场状态。动作是落在 $[0, 1]$ 内的一个数，用于设定本步速度：零表示按匀速参考值的一半交易，一表示按其一点五倍交易。同时，每步交易量不得超过可用深度的固定比例。
#
# 使用速度乘数而非直接指定数量，可防止某个策略一步内抛售整笔订单。否则各策略实际上解决的是两个截然不同的问题。唯一例外是最后一步，它会卖出全部余量，无视参与率上限。整笔订单必须完成，因此推迟卖出的策略会在最后一步为推迟付费。这使延后执行的代价可测，而不是免费等待。第 7 节会具体衡量它。

# %% [markdown]
# <a id="one-market-path-the-agent-has-to-trade"></a>
#
# ### 智能体需要交易的一条市场路径
#
# 在运行任何策略前，先看单个回合的样貌：图中给出出售订单所面对的中间价及每一步的可用流动性，阴影表示市场承压的步骤。

# %%
sample_env = ExecutionEnv(
    total_shares=TOTAL_SHARES,
    horizon=EXECUTION_HORIZON,
    cal_params=cal_params,
    seed=EVAL_SEED_BASE,
)
sample_env.reset(seed=EVAL_SEED_BASE)
sample_path = pl.DataFrame(
    [
        {
            "step": t,
            "mid_price": s.mid_price,
            "spread_bps": s.spread * 10_000,
            "depth": s.depth,
            "regime": s.regime,
        }
        for t, s in enumerate(sample_env.market_path)
    ]
)

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Mid price", "Available depth and half-spread"],
    specs=[[{}], [{"secondary_y": True}]],
    vertical_spacing=0.12,
)
fig.add_trace(
    go.Scatter(
        x=sample_path["step"],
        y=sample_path["mid_price"],
        name="Mid price",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=sample_path["step"],
        y=sample_path["depth"],
        name="Depth",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=sample_path["step"],
        y=sample_path["spread_bps"] / 2,
        name="Half-spread (bps)",
        line=dict(color=COLORS["copper"], width=2, dash="dash"),
    ),
    row=2,
    col=1,
    secondary_y=True,
)

# 先添加数据轨迹，再把矩形绘制在轨迹下方。Plotly 默认启用 `exclude_empty_subplots=True`，若在尚无轨迹的分图中添加形状，形状会被舍弃，导致图标题所说的阴影悄然消失。
for stressed_step in sample_path.filter(pl.col("regime") == 1)["step"]:
    for panel in (1, 2):
        fig.add_vrect(
            x0=stressed_step - 0.5,
            x1=stressed_step + 0.5,
            fillcolor=COLORS["amber"],
            opacity=0.15,
            line_width=0,
            layer="below",
            row=panel,
            col=1,
        )
# 显示文字：价格
fig.update_yaxes(title_text="Price", row=1, col=1)
# 显示文字：深度（股）
fig.update_yaxes(title_text="Depth (shares)", row=2, col=1)
# 显示文字：半价差（基点）
fig.update_yaxes(title_text="Half-spread (bps)", row=2, col=1, secondary_y=True)
fig.update_xaxes(title_text="Step", row=2, col=1)
# 显示文字：模拟市场的一个回合，阴影标记压力时段
fig.update_layout(
    title="One episode of the simulated market, stressed steps shaded",
    height=600,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：两张纵向排列的图覆盖同一个六十步回合，以阴影标出压力时段。上图为中间价，下图为可用深度，并在第二坐标轴上以虚线叠加半价差。
show_plotly_with_alt(
    fig,
    "Two stacked panels over one sixty-step episode, with the stressed steps shaded: the mid price on top, and below it the available depth against a dashed half-spread on a second axis.",
)

# %% [markdown]
# <a id="3-two-fixed-schedules-to-compare-against"></a>
#
# ## 3. 用作对照的两种固定执行计划
#
# 有了参照，学到的策略才容易解读。下面两种基准涵盖两种极端的信息条件：TWAP 无须了解市场，而这里的 Almgren–Chriss 计划知道的比实盘交易员还多。

# %% [markdown]
# ### TWAP
#
# **TWAP**（时间加权平均价格）在每一步卖出相同数量。当不知道流动性和波动率会如何变化时，在给定执行期限内，这种计划使冲击最小。几乎所有执行交易台都将它作为报告基准。


# %%
def summarize_execution(env: ExecutionEnv) -> dict:
    # 中文说明
    # 计算完整回合的实施差额，分别以美元和到达时名义金额的基点数表示。
    """Shortfall of a completed episode, in dollars and in basis points of arrival notional."""
    return {
        "total_shortfall": env.total_cost,
        "shortfall_bps": env.total_cost / (env.arrival_price * env.total_shares) * 10_000,
        "history": env.execution_history,
    }


def twap_execution(env: ExecutionEnv, reset_seed: int | None = None) -> dict:
    # 中文说明
    # 每一步卖出相同数量。
    """Sell an equal quantity at every step."""
    env.reset(seed=reset_seed)
    shares_per_step = env.total_shares / env.horizon
    done = False

    while not done:
        if env.step_idx == env.horizon - 1:
            target_shares = env.remaining_shares
        else:
            target_shares = min(int(np.ceil(shares_per_step)), env.remaining_shares)
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(target_shares))
        done = terminated or truncated

    return summarize_execution(env)


# %% [markdown]
# <a id="the-almgren-chriss-schedule"></a>
#
# ### Almgren–Chriss 执行计划
#
# Almgren 和 Chriss 推导的执行计划使两项之和最小：预期冲击成本，以及用风险厌恶程度加权的实施差额方差。在线性冲击下，解是一条静态路径，剩余头寸按照双曲正弦函数衰减：
#
# $$q_t = Q \, \frac{\sinh\!\big(\kappa (T - t)\big)}{\sinh(\kappa T)},
# \qquad \kappa^2 = \frac{\lambda \sigma^2}{\eta}$$
#
# 其中 $Q$ 是订单数量，$T$ 是执行期限，$\lambda$ 是风险厌恶参数，$\sigma$ 是价格波动率，$\eta$ 是暂时性冲击系数。提高 $\lambda$ 或 $\sigma$ 会提高 $\kappa$，使更多交易提前执行；当 $\kappa \to 0$ 时，执行进度逐渐变平，趋近 TWAP。
#
# **这一基准享有事后全知的信息优势。**计算 $\kappa$ 需要 $\sigma$ 和 $\eta$，下面的实现用**整个回合**的平均波动率与深度来确定它们，交易员在开始时无法获知这些数据。TWAP 和 PPO 都得不到这些信息。因此，它提供的参照是：一份信息完全的静态计划能做到什么程度。不能据此断言某项在线决策策略优于这样的对手。


# %%
def discrete_almgren_chriss_schedule(
    total_shares: int,
    horizon: int,
    sigma_price: float,
    eta: float,
    gamma: float,
    risk_aversion: float,
) -> np.ndarray:
    # 中文说明
    # 计算离散 Almgren–Chriss 路径中每一步应卖出的股数。
    """Per-step share quantities of the discrete Almgren-Chriss trajectory."""
    if horizon <= 0:
        return np.array([], dtype=int)

    effective_eta = max(eta - 0.5 * gamma, 1e-8)
    kappa_sq = max(risk_aversion, 0.0) * sigma_price**2 / effective_eta

    if kappa_sq < 1e-10:
        remaining_path = np.linspace(total_shares, 0.0, horizon + 1)
    else:
        kappa = np.arccosh(1.0 + 0.5 * kappa_sq)
        if not np.isfinite(kappa) or abs(np.sinh(kappa * horizon)) < 1e-10:
            remaining_path = np.linspace(total_shares, 0.0, horizon + 1)
        else:
            time_grid = np.arange(horizon + 1)
            remaining_path = (
                total_shares * np.sinh(kappa * (horizon - time_grid)) / np.sinh(kappa * horizon)
            )

    # 先取整到整股，再将舍入后的余量分给小数部分最大的那些时间步，保证全程交易数量之和仍等于母单数量。
    float_trades = np.maximum(remaining_path[:-1] - remaining_path[1:], 0.0)
    trades = np.floor(float_trades).astype(int)
    remainder = total_shares - int(trades.sum())
    if remainder > 0:
        order = np.argsort(-(float_trades - trades))
        trades[order[:remainder]] += 1

    return trades


# %%
def almgren_chriss_execution(env: ExecutionEnv, reset_seed: int | None = None) -> dict:
    # 中文说明
    # 执行用整个回合的统计量预先计算的静态 Almgren–Chriss 计划。
    """Follow the static Almgren-Chriss schedule computed from whole-episode statistics."""
    env.reset(seed=reset_seed)

    sigma_price = env.arrival_price * np.mean([state.volatility for state in env.market_path])
    avg_depth = np.mean([state.depth for state in env.market_path])
    eta = env.arrival_price * env.temporary_impact / max(avg_depth, 1.0)
    gamma = env.arrival_price * env.permanent_impact / max(env.total_shares, 1)
    schedule = discrete_almgren_chriss_schedule(
        total_shares=env.total_shares,
        horizon=env.horizon,
        sigma_price=sigma_price,
        eta=eta,
        gamma=gamma,
        risk_aversion=env.risk_aversion,
    )

    done = False
    while not done:
        if env.step_idx == env.horizon - 1:
            planned_shares = env.remaining_shares
        else:
            planned_shares = min(
                int(schedule[min(env.step_idx, len(schedule) - 1)]), env.remaining_shares
            )
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(planned_shares))
        done = terminated or truncated

    return summarize_execution(env)


# %% [markdown]
# <a id="4-train-the-ppo-agent"></a>
#
# ## 4. 训练 PPO 智能体
#
# PPO 对交易速度动作维护一个显式策略，用策略梯度改进它，同时裁剪那些会让动作分布偏离采样时策略过远的更新。熵奖励 `ent_coef` 避免策略过早收缩到单一速度，这在本环境中是常见的失败方式：如果智能体很快发现 TWAP，就没有多少动力去探索偏离它的路径。


# %%
def make_env(seed: int):
    # 中文说明
    # 工厂函数返回经校准的执行环境，奖励权重采用本笔记本的设置。
    """Factory returning a calibrated execution environment with this notebook's reward weights."""

    def _init():
        return ExecutionEnv(
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            cal_params=cal_params,
            risk_aversion=RISK_AVERSION,
            schedule_penalty=SCHEDULE_PENALTY,
            seed=seed,
        )

    return _init


# 策略使用小型多层感知机。对这种规模的网络，将一批数据搬到 GPU 所需的开销高于运算本身，因此 CPU 更快。
model = PPO(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=3e-4,
    n_steps=512,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.01,
    device="cpu",
    seed=SEED,
    verbose=0,
)

# %%
# 显示文字：正在训练 PPO，共 `{TOTAL_TIMESTEPS:,}` 步……
print(f"Training PPO for {TOTAL_TIMESTEPS:,} steps...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
# 显示文字：训练完成
print("Training complete")


# %%
def ppo_execution(env: ExecutionEnv, reset_seed: int | None = None) -> dict:
    # 中文说明
    # 使用训练好的 PPO 策略执行，根据自身观测选择贪心动作。
    """Execute with the trained PPO policy, acting greedily on its own observation."""
    obs, _ = env.reset(seed=reset_seed)
    done = False

    while not done:
        action, _ = model.predict(obs.reshape(1, -1), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action[0])
        done = terminated or truncated

    return summarize_execution(env)


# %% [markdown]
# <a id="5-evaluate-the-three-strategies-on-the-same-paths"></a>
#
# ## 5. 在同一批路径上评估三种策略
#
# 让每种策略在同一份回合种子列表上运行，并为每次运行新建环境，确保之前的状态不会传递下来。由于种子确定了整条市场路径，同一种子上两种策略之间的差异就来自执行计划，不是因为它们碰巧遇到了不同的市场。


# %%
def episode_diagnostics(env: ExecutionEnv, result: dict) -> dict:
    # 中文说明
    # 计算一个回合的成本，以及执行计划将交易量安排在期限内的哪些时点。
    """Cost of one episode, plus where in the horizon the schedule put its volume."""
    history = result["history"]
    final_quarter_cutoff = max(env.horizon - env.horizon // 4, 0)
    final_quarter_volume = sum(
        float(h["shares_sold"]) for h in history if int(h["step"]) >= final_quarter_cutoff
    )
    return {
        "shortfall_bps": result["shortfall_bps"],
        "last_step_share": float(history[-1]["shares_sold"]) / env.total_shares,
        "final_quarter_share": final_quarter_volume / env.total_shares,
        "history": history,
    }


def evaluate_strategy(strategy_name: str, strategy_fn) -> tuple[dict, list[dict]]:
    # 中文说明
    # 让一种策略遍历全部评估种子，收集逐回合诊断指标。
    """Run one strategy over every evaluation seed and collect its per-episode diagnostics."""
    diagnostics, all_paths = [], []
    for i in range(EVAL_EPISODES):
        episode_seed = EVAL_SEED_BASE + i
        env = ExecutionEnv(
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            cal_params=cal_params,
            risk_aversion=RISK_AVERSION,
            schedule_penalty=SCHEDULE_PENALTY,
            seed=episode_seed,
        )
        diag = episode_diagnostics(env, strategy_fn(env, reset_seed=episode_seed))
        diagnostics.append(diag)
        for h in diag["history"]:
            all_paths.append(
                {"strategy": strategy_name, "episode_id": i, "episode_seed": episode_seed, **h}
            )

    shortfalls = np.array([d["shortfall_bps"] for d in diagnostics])
    summary = {
        "shortfall_bps": shortfalls,
        "mean_bps": float(shortfalls.mean()),
        "std_bps": float(shortfalls.std()),
        "min_bps": float(shortfalls.min()),
        "max_bps": float(shortfalls.max()),
        "last_step_share_pct": 100 * float(np.mean([d["last_step_share"] for d in diagnostics])),
        "final_quarter_share_pct": 100
        * float(np.mean([d["final_quarter_share"] for d in diagnostics])),
    }
    return summary, all_paths


# %%
STRATEGIES = {
    "TWAP": twap_execution,
    "Almgren-Chriss": almgren_chriss_execution,
    "PPO": ppo_execution,
}
COLOR_BY_STRATEGY = {
    "TWAP": COLORS["blue"],
    "Almgren-Chriss": COLORS["amber"],
    "PPO": COLORS["copper"],
}

results, evaluation_paths = {}, []
for name, fn in STRATEGIES.items():
    results[name], strategy_paths = evaluate_strategy(name, fn)
    evaluation_paths.extend(strategy_paths)
    # 显示文字：`{name:16s}`：在 `{EVAL_EPISODES}` 个回合中，平均 `{results[name]['mean_bps']:7.2f}` 个基点，标准差 `{results[name]['std_bps']:6.2f}` 个基点
    print(
        f"{name:16s}: {results[name]['mean_bps']:7.2f} bps mean, "
        f"{results[name]['std_bps']:6.2f} bps std across {EVAL_EPISODES} episodes"
    )

# %% [markdown]
# <a id="6-the-schedules-side-by-side"></a>
#
# ## 6. 并列比较执行计划
#
# 按时间步对各评估回合取平均，就能看到每种计划的形状。上图阴影带表示逐回合执行速度的第十至第九十百分位。这正好区分会响应状态的策略与静态策略：固定执行计划无论市场如何变化，每步都安排相同的对应数量，因此按构造，其带宽就很窄。

# %%
evaluation_df = pl.DataFrame(evaluation_paths).with_columns(
    pl.col("shortfall").cum_sum().over(["strategy", "episode_id"]).alias("cum_shortfall")
)
trajectory_stats = (
    evaluation_df.group_by(["strategy", "step"])
    .agg(
        pl.col("shares_sold").mean().alias("mean_shares_sold"),
        pl.col("remaining").mean().alias("mean_remaining"),
        pl.col("cum_shortfall").mean().alias("mean_cum_shortfall"),
        pl.col("shares_sold").quantile(0.1).alias("p10_shares_sold"),
        pl.col("shares_sold").quantile(0.9).alias("p90_shares_sold"),
    )
    .sort(["strategy", "step"])
)


# %%
def add_execution_rate_band(fig, strategy_df: pl.DataFrame, name: str, color: str) -> None:
    # 中文说明
    # 为某一策略的执行速度绘制第十至第九十百分位的阴影带。
    """Shade the tenth-to-ninetieth-percentile execution rate for one strategy."""
    steps = strategy_df["step"].to_list()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["p90_shares_sold"].to_list(),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            legendgroup=name,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["p10_shares_sold"].to_list(),
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=color,
            opacity=0.12,
            showlegend=False,
            hoverinfo="skip",
            legendgroup=name,
        ),
        row=1,
        col=1,
    )


# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Execution rate (shares per step)",
        "Remaining inventory",
        "Cumulative implementation shortfall",
    ],
    vertical_spacing=0.10,
)
for name, color in COLOR_BY_STRATEGY.items():
    strategy_df = trajectory_stats.filter(pl.col("strategy") == name).sort("step")
    steps = strategy_df["step"].to_list()
    add_execution_rate_band(fig, strategy_df, name, color)
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["mean_shares_sold"].to_list(),
            name=name,
            line=dict(color=color, width=2),
            legendgroup=name,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["mean_remaining"].to_list(),
            name=name,
            line=dict(color=color, width=2),
            legendgroup=name,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["mean_cum_shortfall"].to_list(),
            name=name,
            line=dict(color=color, width=2),
            legendgroup=name,
            showlegend=False,
        ),
        row=3,
        col=1,
    )

# 显示文字：每步卖出股数
fig.update_yaxes(title_text="Shares per step", row=1, col=1)
# 显示文字：尚未卖出的股数
fig.update_yaxes(title_text="Shares unsold", row=2, col=1)
fig.update_yaxes(title_text="Shortfall ($)", row=3, col=1)
fig.update_xaxes(title_text="Step", row=3, col=1)
fig.update_layout(
    title=(
        "Execution rate, remaining inventory and cost, averaged over episodes"
        "<br><sup>Lines are means over the evaluation episodes; the band on the top panel is the "
        "tenth to ninetieth percentile of the execution rate</sup>"
    ),
    height=760,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：三幅图纵向排列，均按评估回合取平均，每种策略一条曲线。自上而下分别为带有第十至第九十百分位阴影的每步执行股数、尚未卖出的股数，以及以美元计的累计实施差额。
show_plotly_with_alt(
    fig,
    "Three stacked panels averaged over the evaluation episodes, one line per strategy: shares executed per step with a shaded tenth-to-ninetieth-percentile band, shares still unsold, and cumulative implementation shortfall in dollars.",
)

# %% [markdown]
# <a id="7-cost-and-where-in-the-horizon-it-was-incurred"></a>
#
# ## 7. 成本有多少，又在什么时点发生？
#
# 下方两幅图是得出结论的依据。第一幅展示逐回合成本的分布，用于判断两个平均值之间的差异是否值得解读。第二幅展示各执行计划把交易量放在什么时点，用于判断较低平均成本是执行本身带来的，还是将风险递延到期限末尾所换来的。

# %%
fig = go.Figure()
for name, color in COLOR_BY_STRATEGY.items():
    fig.add_trace(
        go.Box(
            y=results[name]["shortfall_bps"],
            name=name,
            marker=dict(color=color),
            boxpoints="all",
            jitter=0.4,
            pointpos=0,
        )
    )
# 显示文字：逐回合实施差额，每个点代表一个评估回合
# 显示文字：实施差额（占到达时名义金额的基点数）
# 显示文字：策略
fig.update_layout(
    title="Per-episode implementation shortfall, one point per evaluation episode",
    yaxis_title="Implementation shortfall (bps of arrival notional)",
    xaxis_title="Strategy",
    showlegend=False,
    height=460,
)
# 显示文字：每个策略对应一个箱线图，展示以基点计的逐回合实施差额；每个回合的数值以单独的点绘在箱体旁。
show_plotly_with_alt(
    fig,
    "A box per strategy over the per-episode implementation shortfall in basis points, with every episode drawn as a point beside its box.",
)

# %% [markdown]
# <a id="where-the-volume-sits"></a>
#
# ### 成交量集中在哪里？
#
# 将头寸留到末尾的计划必须接受届时订单簿给出的价格，且最后一步不受参与率上限保护。用两个比例衡量这种敞口：最后四分之一执行期卖出的母单份额，以及仅最后一步卖出的份额。作为比较基准，匀速计划在最后四分之一执行期卖出四分之一的母单，在最后一步卖出六十分之一。

# %%
fig = go.Figure()
for label, key in [
    (f"Final quarter (last {EXECUTION_HORIZON // 4} steps)", "final_quarter_share_pct"),
    ("Last step alone", "last_step_share_pct"),
]:
    fig.add_trace(
        go.Bar(
            x=list(STRATEGIES),
            y=[results[name][key] for name in STRATEGIES],
            name=label,
        )
    )
fig.add_hline(
    y=25.0,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="even pace, final quarter",
)
# 显示文字：各策略在执行期后段卖出的母单份额
# 显示文字：策略
# 显示文字：占母单的比例（%）
fig.update_layout(
    title="Share of the order traded late in the horizon, by strategy",
    xaxis_title="Strategy",
    yaxis_title="Share of the parent order (%)",
    barmode="group",
    height=440,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：各策略的分组柱给出最后四分之一执行期和仅最后一步的交易量分别占母单的比例。点状参考线标出匀速执行在最后四分之一期间的四分之一份额。
show_plotly_with_alt(
    fig,
    "Grouped bars per strategy giving the share of the parent order traded in the final quarter of the horizon and on the last step alone, against a dotted line at the even-pace share of a quarter.",
)

# %% [markdown]
# <a id="8-summary"></a>
#
# ## 8. 小结

# %%
pl.DataFrame(
    [
        {
            "Strategy": name,
            "Mean IS (bps)": round(r["mean_bps"], 2),
            "Std (bps)": round(r["std_bps"], 2),
            "Min (bps)": round(r["min_bps"], 2),
            "Max (bps)": round(r["max_bps"], 2),
            "Final quarter (%)": round(r["final_quarter_share_pct"], 1),
            "Last step (%)": round(r["last_step_share_pct"], 1),
        }
        for name, r in results.items()
    ]
)

# %% [markdown]
# <a id="9-key-takeaways"></a>
#
# ## 9. 要点回顾

# %%
even_final_quarter = 100 * (EXECUTION_HORIZON // 4) / EXECUTION_HORIZON
lowest_mean = min(results, key=lambda name: results[name]["mean_bps"])
REFERENCE_STRATEGY = "TWAP"
shortfall_by_strategy = {name: r["shortfall_bps"] for name, r in results.items()}


def comparison_row(reference: str, other: str, values: dict, unit: str) -> str:
    # 中文说明
    # 每行比较两个策略组，并列给出配对与非配对标准误。
    #
    # 配对使差值方差改变负二倍协方差，因此仅在两组同向变化时缩窄区间。将两种标准误与相关系数一并给出，让读者自行判断当前属于哪种情况。
    """One line comparing two arms, with the paired and unpaired standard errors side by side.

    Pairing changes the variance of a difference by minus twice the covariance, so it narrows
    the interval only when the two arms move together. Reporting both, with the correlation,
    lets the reader see which of the two applies rather than take it on trust.
    """
    a, b = values[reference], values[other]
    difference = a - b
    n = difference.size
    paired_se = float(difference.std(ddof=1) / np.sqrt(n))
    unpaired_se = float(np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n))
    correlation = float(np.corrcoef(a, b)[0, 1])
    return (
        f"- **{other}** minus **{reference}**: {-difference.mean():+.2f} {unit} per episode. "
        f"Paired standard error {paired_se:.2f}, treating the arms as independent "
        f"{unpaired_se:.2f}; the two series correlate {correlation:+.2f}."
    )


paired_lines = "\n".join(
    comparison_row(REFERENCE_STRATEGY, name, shortfall_by_strategy, "bps")
    for name in STRATEGIES
    if name != REFERENCE_STRATEGY
)
profile_lines = "\n".join(
    f"- **{name}**: {results[name]['mean_bps']:.1f} bps mean shortfall, standard deviation "
    f"{results[name]['std_bps']:.1f} bps, {results[name]['final_quarter_share_pct']:.1f}% of the "
    f"order in the final quarter and {results[name]['last_step_share_pct']:.1f}% on the last step."
    for name in STRATEGIES
)

display(
    Markdown(f"""
{profile_lines}

**Size the difference, and say which standard error you sized it with.** Every strategy
traded the same market paths, so the difference to the fixed schedule can be taken episode by
episode:

{paired_lines}

Size each difference with its paired standard error: the episodes are matched, so that figure
already carries the covariance between the two arms. The independent-samples figure beside it
shows what the matching bought, which is not guaranteed to be positive - matching narrows the
interval when the arms move together and widens it when they move apart.
**{lowest_mean}** records the lowest mean over {EVAL_EPISODES} episodes, which on this evidence
is not an ordering to carry out of the notebook.

**A schedule's cost and its shape are separate facts.** An even schedule puts
{even_final_quarter:.0f}% of the order in the final quarter. A strategy that puts substantially
more there has moved cost out of the part of the horizon where it could choose its moment and
into the step where it has no choice at all, and the average shortfall alone will not show you
that it did.

**The information a benchmark has is part of the benchmark.** The Almgren-Chriss schedule here
reads the average volatility and depth of the whole episode before its first trade. Any
comparison against it is a comparison against a plan that knew the future, which is worth making
and is not a statement about which method a desk should run.

### Known limitations

- The trading cost is driven by a spread proxy taken from the hourly high-low range, and by
  impact coefficients that are the calibration's clamp rather than an estimate. The absolute
  cost figures are therefore not a forecast of what this order would cost; only the comparison
  between schedules facing the same costs is meaningful.
- Fills are assumed at the modelled price with no queue, no rejection and no latency. There is
  no other participant reacting to the order, so the impact model is the only feedback the market
  has.
- One PPO training run is one draw from a wide distribution over seeds. Distinguishing the
  method from the seed would need repeated training runs.
- The regime process makes stressed steps deeper as well as more volatile, because the depth
  parameter is fitted to traded volume. A simulator built to stress-test execution would need a
  liquidity series that thins when volatility rises.

**Next**: `03_market_making_ppo` moves from liquidating a known order to quoting both sides,
where the agent chooses its inventory instead of being handed it.
""")
)
