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
# <a id="market-making-with-ppo"></a>
#
# # 用 PPO 做市
#
# **第 21 章：用强化学习执行交易与对冲风险**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 做市商同时报出愿意买入和卖出的价格，当两边都成交时赚取价差。难点在于买卖两边很少均衡成交：连续出现买方会让做市商累积空头库存，连续出现卖方则让它累积多头库存。形成的头寸要承受下一次价格变动。因此每次报价都要在预期价差收入与可能累积的库存之间权衡。
#
# 本笔记本训练 PPO 智能体完成这一取舍，在每一步决定报价中心应偏离中间价多远，以及买卖价差应设多宽。对照组是三种固定规则，它们已经包含教科书中的库存调节机制。环境给智能体和固定规则的每个报价都施加了同样的调节，因此比较针对一个具体且可以回答的问题：在预先编好的库存响应之上，学到的报价偏移，以及可在回合中变化的价差宽度，还能带来什么？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 编写做市环境，使报价离中间价越远、成交概率越低，并解释这一假设如何在报价价差与成交率之间形成取舍。
# - 根据库存头寸和波动率估计计算保留价格，说明它将做市商的报价推向哪个方向，以及为什么。
# - 在报价偏移和价差宽度组成的网格上训练离散动作 PPO，对观测与奖励进行归一化，并解释为何这样做能保护优化过程。
# - 在配对回合中比较学到的策略和固定规则，以标准误为尺度衡量差距，解释为什么将同样两种策略视为非配对样本会算出错误的标准误。
# - 根据报价偏移与提交报价时所持库存的关系图，解读策略如何随库存调整。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 21.5 节，*应用二：做市*。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - 第 18 章交易成本，理解价差是获取即时成交所付的成本。
# - `market_making_env` 包含交易环境、生成买卖报价的计算规则和成交模型。
# - `rl_calibration.CryptoMarketCalibrator` 使用 `BTCUSDT` 小时行情拟合 GARCH(1,1) 波动率过程。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 用 PPO 做市：比较学到的报价策略与按保留价格报价的规则。
"""Market making with PPO - a learned quoting policy against reservation-price rules."""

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

from market_making_env import MarketMakingDynamics, MarketMakingEnv
from rl_calibration import CryptoMarketCalibrator
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CALIBRATION_SYMBOL = "BTCUSDT"  # 用于拟合波动率过程的标的
EPISODE_LENGTH = 500  # 每个回合内报价的步数
TOTAL_TIMESTEPS = 300_000  # PPO 在训练中可使用的环境步数
EVAL_EPISODES = 240  # 为各策略评分所用的回合数
INVENTORY_LIMIT = 100  # 当库存达到该头寸水平时，停止在会继续扩大库存的一侧报价
LAMBDA_INVENTORY = 0.001  # 归一化库存平方惩罚项的权重
LEARNING_RATE = 3e-4
EVAL_SEED_BASE = 1000  # 第一个评估种子，其余种子取后续连续整数
VIZ_SEED = 999  # 行为图中绘制的单个回合
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-quoting-grid"></a>
#
# ### 报价网格
#
# 智能体从九种组合中选择动作，即三档**报价偏移**与三档**价差乘数**。偏移将买卖报价的中心从保留价格移开。负偏移使两个报价一起下移，买价更难成交、卖价更容易成交，因此有助于减持多头库存。价差乘数则围绕该中心扩大或缩小两边报价的间距，在成交率和每笔成交收入之间作出取舍。

# %%
SKEW_LEVELS = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
SPREAD_MULTIPLIERS = np.array([0.8, 1.0, 1.25], dtype=np.float32)
RL_LABEL = "PPO"

display(
    Markdown(f"""
- **Episode**: {EPISODE_LENGTH} quoting steps. Whatever inventory is left at the end is
  liquidated at a half-spread cost, so a strategy cannot hide a position by holding it.
- **Inventory limit**: {INVENTORY_LIMIT} units. Beyond it the side of the book that would grow
  the position stops quoting, which caps the risk but also caps the income.
- **Inventory penalty**: {LAMBDA_INVENTORY} per unit of squared normalised inventory, charged
  every step. At the limit that is {LAMBDA_INVENTORY} of the price per step; at half the limit
  it is a quarter of that.
- **Skew levels**: {", ".join(f"{value:g}" for value in SKEW_LEVELS)}, in units of a quarter of
  one standard deviation of the price.
- **Spread multipliers**: {", ".join(f"{value:g}" for value in SPREAD_MULTIPLIERS)}, applied to
  a half-spread that already widens with volatility.
- **Learning budget**: {TOTAL_TIMESTEPS:,} steps, about
  {TOTAL_TIMESTEPS / EPISODE_LENGTH:,.0f} episodes.
- **Evaluation**: {EVAL_EPISODES} episodes on seeds {EVAL_SEED_BASE} to
  {EVAL_SEED_BASE + EVAL_EPISODES - 1}, run by every strategy.
""")
)

# %% [markdown]
# <a id="1-the-volatility-process"></a>
#
# ## 1. 波动率过程
#
# 做市商沿模拟价格路径报价，因为它自身的成交需要随其报价位置改变，不能只回放一条历史路径。路径的波动率遵循在永续期货小时收益上拟合系数的 **GARCH(1,1)** 过程，使模拟市场保留真实市场的波动聚集：一次大幅变动会提高下一次变动的方差，而方差缓慢衰减。
#
# $$\sigma_t^2 = \omega + \alpha \, \varepsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2$$
#
# 这里波动率有两种不同作用。首先，它决定价格可能对已累积头寸造成多大不利变动。其次，它直接参与报价计算：半价差随波动率升高而扩大，使做市商恰好能在即时成交更有价值时为此收取更高的价格。

# %%
calibrator = CryptoMarketCalibrator(CALIBRATION_SYMBOL)
source_bars = calibrator.load_data()
garch = calibrator.fit_garch()

if not all(np.isfinite([garch.alpha, garch.beta, garch.omega, garch.unconditional_vol])):
    raise ValueError("Calibrated GARCH parameters contain NaN or Inf")

MM_DYNAMICS = MarketMakingDynamics(
    garch_omega=garch.omega,
    garch_alpha=garch.alpha,
    garch_beta=garch.beta,
    unconditional_vol=garch.unconditional_vol,
    skew_levels=tuple(float(value) for value in SKEW_LEVELS),
    spread_multipliers=tuple(float(value) for value in SPREAD_MULTIPLIERS),
)

# %%
# 显示文字：使用 **`{source_bars.height:,}`** 条 ``{CALIBRATION_SYMBOL}`` 小时行情拟合，日期为 `{source_bars['timestamp'].min():%Y-%m-%d}` 至 `{source_bars['timestamp'].max():%Y-%m-%d}`。
#
# | 系数 | 数值 | 决定的特征 |
# |---|---|---|
# | $\alpha$ | `{garch.alpha:.4f}` | 方差对上一次收益的反应强度 |
# | $\beta$ | `{garch.beta:.4f}` | 上一步方差延续到本步的比例 |
# | $\omega$ | `{garch.omega:.2e}` | 决定长期方差的常数 |
# | 无条件波动率 | `{garch.unconditional_vol:.4f}` | 每一步的标准差 |
display(
    Markdown(f"""
Fitted on **{source_bars.height:,}** hourly `{CALIBRATION_SYMBOL}` bars,
{source_bars["timestamp"].min():%Y-%m-%d} to {source_bars["timestamp"].max():%Y-%m-%d}.

| Coefficient | Value | What it controls |
|---|---|---|
| $\\alpha$ | {garch.alpha:.4f} | reaction of the variance to the last return |
| $\\beta$ | {garch.beta:.4f} | share of the previous variance carried forward |
| $\\omega$ | {garch.omega:.2e} | constant fixing the long-run variance |
| unconditional volatility | {garch.unconditional_vol:.4f} | per-step standard deviation |
""")
)

# %% [markdown]
# <a id="2-the-market-making-environment"></a>
#
# ## 2. 做市环境
#
# <a id="what-the-maker-sees-and-does"></a>
#
# ### 做市商能看到什么，又能做什么？
#
# 观测含六个数值：库存占上限的比例、上一步价格变动、当前波动率、**订单流失衡**、回合剩余时间比例，以及做市商自身当前报价的价差宽度。订单流失衡是取值于 $[-1, 1]$ 的均值回归序列，用来代替不断抵达的订单所产生的压力。它会小幅推动价格，并提高订单流正在击中的一侧的成交概率。
#
# <a id="the-reservation-price"></a>
#
# ### 保留价格
#
# 持有多头库存的做市商希望减少向别人买入、增加向别人卖出。表达这种意愿的标准方式是**保留价格**，即将中间价朝与库存相反的方向移动：
#
# $$p^r_t = p_t \left(1 - \frac{q_t}{q_{\max}} \, \sigma_t \right)$$
#
# 其中 $q_t$ 表示库存，$q_{\max}$ 表示库存上限。持有多头时，买卖报价都会下移，于是卖价更接近市场、更快成交，买价离市场更远、更晚成交。本笔记本的三种固定基准均围绕这一价格对称报价，分别采用三种宽度。它们与智能体的区别在于自身不再追加偏移。
#
# <a id="how-a-quote-fills"></a>
#
# ### 报价怎样成交？
#
# 与中间价相距 $d$ 的限价单，在某一步成交的概率为
#
# $$P(\text{fill}) = 1 - \exp\!\left(-\lambda \, e^{-\kappa d / s} \, m\right)$$
#
# 其中 $s$ 是基础价差，$\lambda$ 是订单到达率，$\kappa$ 是对距离的敏感度，$m$ 是失衡因子，在订单流击中的一侧大于一。这便构成整个取舍：报价收窄，成交更多、每笔赚得更少；报价放宽则相反。**逆向选择**经由乘数 $m$ 进入模型：做市商更有可能在成交后市场便会向该头寸不利方向移动的一侧成交。
#
# <a id="the-reward"></a>
#
# ### 奖励
#
# $$r_t = \Delta W_t - \lambda_q \left(\frac{q_t}{q_{\max}}\right)^2 p_{t+1}$$
#
# 其中 $W_t$ 是**按市价计量的财富**，即现金加上按下一步价格计值的库存。只要持有头寸就要支付惩罚，从而防止策略把不断累积的库存当成免费的期权。回合结束时，剩余库存按半价差成本平仓，这笔成本计入最后一步奖励。

# %% [markdown]
# <a id="one-episode-of-the-market-the-maker-quotes-into"></a>
#
# ### 做市商报价时所面对的一段市场行情
#
# 运行策略之前，先看由单个种子生成的路径：中间价、使报价宽度变化的条件波动率，以及影响哪一侧更易成交的订单流失衡。

# %%
sample_env = MarketMakingEnv(
    episode_length=EPISODE_LENGTH,
    inventory_limit=INVENTORY_LIMIT,
    lambda_inventory=LAMBDA_INVENTORY,
    dynamics=MM_DYNAMICS,
    seed=VIZ_SEED,
)
sample_env.reset(seed=VIZ_SEED)

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Mid price", "Conditional volatility", "Order imbalance"],
    vertical_spacing=0.08,
)
steps = list(range(EPISODE_LENGTH))
fig.add_trace(
    go.Scatter(
        x=steps,
        y=sample_env.prices[:EPISODE_LENGTH],
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=steps,
        y=sample_env.volatilities * 100,
        line=dict(color=COLORS["copper"], width=2),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=steps,
        y=sample_env.imbalances,
        line=dict(color=COLORS["amber"], width=2),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=3, col=1)
# 显示文字：价格
fig.update_yaxes(title_text="Price", row=1, col=1)
# 显示文字：波动率（%）
fig.update_yaxes(title_text="Volatility (%)", row=2, col=1)
fig.update_yaxes(title_text="Imbalance", row=3, col=1)
fig.update_xaxes(title_text="Step", row=3, col=1)
# 显示文字：一个模拟回合：价格、波动率与订单流失衡
fig.update_layout(
    title="One simulated episode: price, volatility and order imbalance",
    height=700,
)
# 显示文字：三张纵向排列的图覆盖一个 500 步回合，分别展示模拟中间价、驱动它的条件波动率，以及在零附近振荡并均值回归的订单流失衡。
show_plotly_with_alt(
    fig,
    "Three stacked panels over one 500-step episode: the simulated mid price, the conditional volatility driving it, and the mean-reverting order imbalance oscillating around zero.",
)

# %% [markdown]
# <a id="3-train-the-ppo-agent"></a>
#
# ## 3. 训练 PPO 智能体
#
# <a id="why-the-observations-and-rewards-are-normalised"></a>
#
# ### 为什么要归一化观测和奖励？
#
# 六个观测分量的尺度差异很大，逐步奖励也容易被少数几次库存价值的大幅变动主导。两者都会给策略梯度优化器造成困难：未经归一化的观测会使第一层在不同输入上的梯度极不均匀，厚尾奖励则会使优势估计剧烈跳动。`VecNormalize` 为两者维护动态均值和方差，并裁剪标准化后的数值，使策略看到较平稳的输入分布。这些动态统计量是已训练策略的组成部分；评估时若不用它们，送入网络的输入就来自它从未见过的分布。


# %%
def make_env(seed: int):
    # 中文说明
    # 工厂函数按本笔记本的设置返回一个做市环境。
    """Factory returning a market-making environment with this notebook's settings."""

    def _init():
        return MarketMakingEnv(
            episode_length=EPISODE_LENGTH,
            inventory_limit=INVENTORY_LIMIT,
            lambda_inventory=LAMBDA_INVENTORY,
            dynamics=MM_DYNAMICS,
            seed=seed,
        )

    return _init


train_env = VecNormalize(
    DummyVecEnv([make_env(seed=SEED)]),
    norm_obs=True,
    norm_reward=True,
    clip_obs=10.0,
    clip_reward=10.0,
    gamma=0.99,
)

# %% [markdown]
# <a id="the-policy"></a>
#
# ### 策略结构
#
# 行动者与评论者各使用一个两层网络，每层 64 个隐藏单元，对于六维观测和九种动作已经十分充足。熵奖励用于避免策略在尝试其他动作之前就锁定其中一个。本环境中，早期最诱人的选择是最宽价差，它几乎没有风险，也几乎没有收入。

# %%
model = PPO(
    "MlpPolicy",
    train_env,
    learning_rate=LEARNING_RATE,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    seed=SEED,
    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), ortho_init=True),
    device="cpu",  # 使用 SB3 时，两层、每层 64 单元的多层感知机在 CPU 上快于 GPU
    verbose=0,
)

# %%
# 显示文字：正在训练 PPO，共 `{TOTAL_TIMESTEPS:,}` 步……
print(f"Training PPO for {TOTAL_TIMESTEPS:,} steps...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
# 显示文字：训练完成
print("Training complete")

# %% [markdown]
# <a id="4-evaluate-against-the-reservation-price-rules"></a>
#
# ## 4. 与保留价格报价规则比较
#
# 三个基准分别以三种可选宽度围绕保留价格对称报价，已经实现了对库存的响应。因此，它们与智能体之间的差距反映智能体在此之上增加了什么：依据每一步观测选择的偏移，以及一个回合内可以发生变化的价差宽度。
#
# 每个回合中所有策略使用同一随机种子。由此四组面对完全相同的价格路径、波动率和订单流失衡序列，可作配对比较。种子直接传给回合运行函数，无须预先设置在环境中，保证配对由本次调用本身决定，不依赖各次重置的发生顺序。


# %%
def encode_action(skew_idx: int, spread_idx: int) -> int:
    # 中文说明
    # 将（偏移、价差）索引组合映射为环境的离散动作索引。
    """Map a (skew, spread) index pair to the environment's discrete action index."""
    return skew_idx * len(SPREAD_MULTIPLIERS) + spread_idx


def run_episode(
    env_instance: MarketMakingEnv,
    seed: int,
    model: PPO | None = None,
    fixed_action: int | None = None,
    vec_normalize: VecNormalize | None = None,
) -> dict:
    # 中文说明
    # 按给定种子运行一个回合，由已训练策略或固定动作驱动。
    """Run one seeded episode, driven either by the trained policy or by a fixed action."""
    obs, _ = env_instance.reset(seed=seed)
    done = False

    while not done:
        if model is not None:
            observation = np.array([obs])
            if vec_normalize is not None:
                observation = vec_normalize.normalize_obs(observation)
            action, _ = model.predict(observation, deterministic=True)
            action = action[0]
        else:
            action = fixed_action

        obs, _, terminated, truncated, info = env_instance.step(action)
        done = terminated or truncated

    return {
        "final_wealth": float(info["wealth"]),
        "terminal_inventory": int(info["terminal_inventory"]),
        "n_trades": env_instance.n_trades,
        "history": env_instance.history,
    }


# %% [markdown]
# 评估前冻结归一化统计量，使每个回合都采用策略训练时的同一输入分布。与此同时关闭奖励归一化，因为报告财富时需要保留环境原有的计量单位。

# %%
train_env.training = False
train_env.norm_reward = False

BASELINE_ACTIONS = {
    "Reservation + Tight Spread": encode_action(skew_idx=1, spread_idx=0),
    "Reservation + Base Spread": encode_action(skew_idx=1, spread_idx=1),
    "Reservation + Wide Spread": encode_action(skew_idx=1, spread_idx=2),
}
REFERENCE_BASELINE = "Reservation + Base Spread"

results = {RL_LABEL: []} | {name: [] for name in BASELINE_ACTIONS}

for i in range(EVAL_EPISODES):
    episode_seed = EVAL_SEED_BASE + i
    test_env = MarketMakingEnv(
        episode_length=EPISODE_LENGTH,
        inventory_limit=INVENTORY_LIMIT,
        lambda_inventory=LAMBDA_INVENTORY,
        dynamics=MM_DYNAMICS,
        seed=episode_seed,
    )
    results[RL_LABEL].append(
        run_episode(test_env, seed=episode_seed, model=model, vec_normalize=train_env)
    )
    for name, action in BASELINE_ACTIONS.items():
        results[name].append(run_episode(test_env, seed=episode_seed, fixed_action=action))

# 显示文字：在 `{EVAL_EPISODES}` 个配对回合上评估了 `{len(results)}` 种策略
print(f"Evaluated {len(results)} strategies over {EVAL_EPISODES} paired episodes")

# %% [markdown]
# <a id="5-how-each-strategy-reached-its-result"></a>
#
# ## 5. 各策略如何走到最终结果？
#
# 期末库存和交易笔数描述的是过程，而非最终结果，因此仍用表格列出。财富本身的比较见下图。

# %%
summary_records = [
    {
        "strategy": name,
        "mean_final_wealth": float(np.mean([r["final_wealth"] for r in runs])),
        "std_final_wealth": float(np.std([r["final_wealth"] for r in runs])),
        "avg_abs_terminal_inventory": float(np.mean([abs(r["terminal_inventory"]) for r in runs])),
        "avg_trades": float(np.mean([r["n_trades"] for r in runs])),
    }
    for name, runs in results.items()
]

pl.DataFrame(
    [
        {
            "Strategy": row["strategy"],
            "Avg |terminal inventory|": round(row["avg_abs_terminal_inventory"], 1),
            "Avg trades per episode": round(row["avg_trades"]),
        }
        for row in summary_records
    ]
)

# %% [markdown]
# <a id="sizing-the-comparison"></a>
#
# ### 衡量比较结果有多大
#
# 平均回合财富含有明显噪声，因此应在旁边列出标准误，并按标准误的倍数衡量策略差距。若没有这一参照，本可能只是随机波动的结果也容易被误读为排名。
#
# 同一回合中，各策略面对相同的价格路径，因此样本配对，应先计算逐回合差距，再求均值。若把两个均值当作独立样本，标准误就会算错，因为两组共同经历的路径因素会在差值中抵消。
#
# 参照基准事前确定。如果先挑出本次运行中表现最好的基准再与之检验，所得区间便混入选择效应。因此这里给出相对于全部三个基准的配对差距，让读者看到结果范围，而非只看到选中的一个数值。


# %%
def paired_gap(baseline_name: str) -> tuple[float, float, float]:
    # 中文说明
    # 计算相对于某一基准的逐回合平均财富差、其标准误，以及两组之间的相关系数。
    """Mean per-episode wealth gap to one baseline, its standard error, and the arm correlation."""
    learned = np.array([run["final_wealth"] for run in results[RL_LABEL]])
    baseline = np.array([run["final_wealth"] for run in results[baseline_name]])
    differences = learned - baseline
    standard_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
    return (
        float(differences.mean()),
        standard_error,
        float(np.corrcoef(learned, baseline)[0, 1]),
    )


RESOLUTION_SIGMA = 3.0  # 差距至少达到多少个标准误，才据此判定先后

ppo_summary = next(row for row in summary_records if row["strategy"] == RL_LABEL)
baseline_summary = [row for row in summary_records if row["strategy"] != RL_LABEL]
all_gaps = {name: paired_gap(name) for name in BASELINE_ACTIONS}
gap, gap_se, gap_corr = all_gaps[REFERENCE_BASELINE]
gap_sigma = abs(gap) / gap_se
direction = "above" if gap > 0 else "below"

# %% [markdown]
# <a id="the-comparison-as-a-figure"></a>
#
# ### 以图形展示比较结果
#
# 左图展示每种策略的完整回合财富分布，让读者能结合均值看到离散程度。右图展示相对于各基准的配对差距，上下各一个标准误，说明评估噪声的尺度。读图时应让标记与这一尺度比较，不能只看它在零线的哪一侧：前文预设差距达到三个标准误才足以区分高低；在本例回合数下，一个或两个标准误的差距尚不能判定排序。


# %%
def plot_wealth_comparison(results: dict, all_gaps: dict) -> go.Figure:
    # 中文说明
    # 并列展示各回合财富的分布，以及相对于各基准的配对差距。
    """Episode-wealth distributions beside the paired gap to each baseline."""

    def short(name: str) -> str:
        return name.replace("Reservation + ", "").replace(" Spread", "")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Episode wealth by strategy", "Paired gap to each baseline"),
        horizontal_spacing=0.12,
    )
    for name, runs in results.items():
        focal = name == RL_LABEL
        fig.add_trace(
            go.Box(
                y=[run["final_wealth"] for run in runs],
                name=short(name),
                boxmean=True,
                fillcolor=COLORS["blue"] if focal else COLORS["silver_muted"],
                line=dict(color=COLORS["blue"] if focal else COLORS["neutral"], width=1),
                marker=dict(color=COLORS["neutral"], size=3),
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    names = list(all_gaps)
    fig.add_trace(
        go.Scatter(
            x=[short(name) for name in names],
            y=[all_gaps[name][0] for name in names],
            error_y=dict(
                type="data",
                array=[all_gaps[name][1] for name in names],
                color=COLORS["copper"],
                thickness=2,
                width=8,
            ),
            mode="markers",
            marker=dict(color=COLORS["copper"], size=10),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dash"), row=1, col=2)
    # 无论差距朝哪个方向，都要让零线处于分图范围内。
    low = min([0.0] + [all_gaps[name][0] - all_gaps[name][1] for name in names])
    high = max([0.0] + [all_gaps[name][0] + all_gaps[name][1] for name in names])
    pad = 0.15 * (high - low)
    # 显示文字：清仓后财富（美元）
    fig.update_yaxes(title_text="Liquidated wealth (USD)", row=1, col=1)
    # 显示文字：学习策略减基准（美元）
    fig.update_yaxes(
        title_text="Learned minus baseline (USD)", range=[low - pad, high + pad], row=1, col=2
    )
    # 显示文字：策略
    fig.update_xaxes(title_text="Strategy", row=1, col=1)
    # 显示文字：基准规则
    fig.update_xaxes(title_text="Baseline rule", row=1, col=2)
    fig.update_layout(
        title=(
            "Episode wealth and the paired gap to each fixed rule"
            "<br><sup>Box: median and quartiles over evaluation episodes, dashed line at the "
            "mean. Right: paired gap with one standard error</sup>"
        ),
        height=440,
    )
    return fig


# %%
# 显示文字：左图为每种策略的箱线图，展示各评估回合清仓后的财富，学习策略的填充色深于三种固定规则。右图以点标出学习策略相对每种固定规则的平均配对财富差，两侧各绘一个标准误，虚线表示零。
show_plotly_with_alt(
    plot_wealth_comparison(results, all_gaps),
    "Two panels. Left: a box per strategy over the liquidated wealth of each evaluation episode, the learned policy filled darker than the three fixed rules. Right: the mean paired wealth gap to each fixed rule as a marker with one standard error either side, against a dashed line at zero.",
)

# %%
gap_range = "; ".join(
    f"{name} {value:+.1f} USD ({value / standard_error:+.1f} SE)"
    for name, (value, standard_error, _) in all_gaps.items()
)
resolution = (
    "outside evaluation noise at the threshold set above"
    if gap_sigma >= RESOLUTION_SIGMA
    else "inside evaluation noise, so the ordering is not resolved at this episode count"
)
display(
    Markdown(f"""
Over {EVAL_EPISODES} evaluation episodes the learned policy earns mean liquidated wealth of
{ppo_summary["mean_final_wealth"]:.1f} USD, against
{min(row["mean_final_wealth"] for row in baseline_summary):.1f} to
{max(row["mean_final_wealth"] for row in baseline_summary):.1f} USD for the reservation-price
rules. Its wealth standard deviation is {ppo_summary["std_final_wealth"]:.1f} USD, against
{min(row["std_final_wealth"] for row in baseline_summary):.1f} to
{max(row["std_final_wealth"] for row in baseline_summary):.1f} USD for the rules.

Against the prespecified reference rule ("{REFERENCE_BASELINE}") the learned policy sits
{abs(gap):.1f} USD {direction} it, a paired gap of {gap_sigma:.1f} standard errors -
{resolution}. Episode wealth correlates {gap_corr:.2f} across the two arms, which is what makes
the pairing worth doing. The paired gap to each rule is: {gap_range}.

The sign of that gap is a property of this trained policy at seed {SEED}, not of PPO in general.
""")
)

# %% [markdown]
# <a id="6-what-the-learned-policy-does"></a>
#
# ## 6. 学到的策略实际做了什么？
#
# 用已训练的策略运行一个回合，将累积库存、报价偏移及其产生的财富绘在同一时间轴上。

# %%
viz_env = MarketMakingEnv(
    episode_length=EPISODE_LENGTH,
    inventory_limit=INVENTORY_LIMIT,
    lambda_inventory=LAMBDA_INVENTORY,
    dynamics=MM_DYNAMICS,
    seed=VIZ_SEED,
)
viz_history = run_episode(viz_env, seed=VIZ_SEED, model=model, vec_normalize=train_env)["history"]

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Inventory", "Quote centre offset from mid", "Marked wealth"],
    vertical_spacing=0.08,
)
viz_steps = [h["step"] for h in viz_history]
fig.add_trace(
    go.Scatter(
        x=viz_steps,
        y=[h["inventory"] for h in viz_history],
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=viz_steps,
        y=[h["quote_offset_bps"] for h in viz_history],
        line=dict(color=COLORS["amber"], width=2),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=viz_steps,
        y=[h["wealth"] for h in viz_history],
        line=dict(color=COLORS["copper"], width=2),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=1, col=1)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=2, col=1)
# 显示文字：持有单位数
fig.update_yaxes(title_text="Units held", row=1, col=1)
# 显示文字：偏移（基点）
fig.update_yaxes(title_text="Offset (bps)", row=2, col=1)
# 显示文字：财富（美元）
fig.update_yaxes(title_text="Wealth (USD)", row=3, col=1)
fig.update_xaxes(title_text="Step", row=3, col=1)
# 显示文字：一个回合的库存、报价偏移与财富
fig.update_layout(
    title="Inventory, quote offset and wealth over one episode",
    height=720,
)
# 显示文字：三张纵向排列的图展示学习策略在同一个回合中的库存单位数、报价中心相对于中间价的基点偏移，以及按市价计量的财富。
show_plotly_with_alt(
    fig,
    "Three stacked panels over one episode under the learned policy: units of inventory held, the quote centre's offset from the mid in basis points, and marked wealth.",
)

# %% [markdown]
# <a id="7-which-part-of-the-inventory-response-is-the-policys"></a>
#
# ## 7. 库存响应中的哪一部分由策略决定？
#
# 无论智能体还是三种固定规则，`compute_quotes` 都将每次报价围绕保留价格布置。因此，报价中心沿与库存相反的方向移动，是环境执行保留价格公式的结果，不能证明策略学到了什么。智能体自身的贡献，是在此之上增加的偏移：
#
# $$\text{quote centre} - \text{reservation price}
#   = a_{\text{skew}} \cdot \tfrac{1}{4}\, \sigma_t \, p_t$$
#
# 只要选择中间档偏移，这一项就是零。下面同时绘制两者：市场看到的总偏移，以及单独的策略偏移分量。在固定规则下，后一条应始终平坦地等于零。
#
# 两者都应与**提交报价时**持有的库存对照，不能使用同一行数据中的成交后头寸。后者等于报价时库存再加上该报价后续的成交，若将它用作横轴，就等于把部分答案预先写入横轴。

# %%
policy_df = pl.DataFrame(
    [
        {
            "inventory": h["quote_inventory"],
            "quote_offset_bps": h["quote_offset_bps"],
            # 用相同单位表示智能体所选的偏移，即报价中心与环境给出的保留价格之差。
            "skew_bps": (h["quote_center"] - h["reservation_price"])
            / max(h["mid_price"], 1e-6)
            * 10_000,
        }
        for run in results[RL_LABEL]
        for h in run["history"]
    ]
)

inv_min = int(policy_df["inventory"].min())
inv_max = int(policy_df["inventory"].max())
bin_edges = (
    np.array([inv_min - 1, inv_max + 1], dtype=float)
    if inv_min == inv_max
    else np.linspace(inv_min, inv_max, 9)
)
bin_ids = np.digitize(policy_df["inventory"].to_numpy(), bin_edges[1:-1], right=False)

# 库存以整单位计，每个分箱的范围是 [edge, next_edge)，因此标签应列出实际落入该箱的整数。
n_bins = len(bin_edges) - 1
bin_labels = [
    f"{max(int(np.ceil(bin_edges[i])), inv_min)} to "
    f"{inv_max if i == n_bins - 1 else int(np.ceil(bin_edges[i + 1])) - 1}"
    for i in range(n_bins)
]

offsets = policy_df["quote_offset_bps"].to_numpy()
skews = policy_df["skew_bps"].to_numpy()
grouped_df = pl.DataFrame(
    [
        {
            "inv_bin": label,
            "quote_offset_bps": float(offsets[bin_ids == idx].mean()),
            "skew_bps": float(skews[bin_ids == idx].mean()),
        }
        for idx, label in enumerate(bin_labels)
        if np.any(bin_ids == idx)
    ]
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=grouped_df["inv_bin"].to_list(),
        y=grouped_df["quote_offset_bps"].to_list(),
        name="Total offset from the mid",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=grouped_df["inv_bin"].to_list(),
        y=grouped_df["skew_bps"].to_list(),
        name="Skew the agent added",
        marker_color=COLORS["amber"],
    )
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
# 显示文字：库存分组（单位数）
# 显示文字：平均报价中心偏移（基点）
fig.update_layout(
    barmode="group",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    title=(
        "Quote offset by inventory, split into the reservation shift and the skew"
        "<br><sup>Pooled across evaluation episodes. The environment centres every quote on "
        "the reservation price; only the second series is the agent's choice</sup>"
    ),
    xaxis_title="Inventory bucket (units)",
    yaxis_title="Average quote centre offset (bps)",
    height=420,
)
# 显示文字：将全部评估回合合并后，按库存分组绘制柱状图。第一组柱表示持有该数量库存时所提交报价的中心相对中间价的总偏移，单位为基点。第二组柱表示智能体在环境给定的保留价格基础上额外施加的偏移。点状参考线表示零。
show_plotly_with_alt(
    fig,
    "Grouped bars per inventory bucket, pooled over the evaluation episodes. The first series is the total quote-centre offset from the mid in basis points for quotes posted while holding that inventory; the second is the skew the agent added on top of the environment's reservation price. A dotted line marks zero.",
)

# %% [markdown]
# <a id="8-key-takeaways"></a>
#
# ## 8. 要点回顾

# %%
same_sign = sum(1 for value, _, _ in all_gaps.values() if (value > 0) == (gap > 0))
agreement = (
    f"all {len(all_gaps)}" if same_sign == len(all_gaps) else f"{same_sign} of the {len(all_gaps)}"
)
display(
    Markdown(f"""
**Separate what the environment does from what the policy chose.** Every quote in this
simulator, the agent's and the rules', is centred on the reservation price, so a quote centre
that moves against inventory is the environment's arithmetic rather than a learned response.
The second series in section 7 is the part the agent chose: a fixed rule would leave it at
zero at every inventory level, so read it for how far the learned policy departs from one and
whether that departure varies with the position it is holding. The learned policy averages
{ppo_summary["avg_trades"]:.0f} trades an episode against
{min(row["avg_trades"] for row in baseline_summary):.0f} to
{max(row["avg_trades"] for row in baseline_summary):.0f} for the fixed rules, so it is quoting
at a different point on the fill-rate curve rather than simply quoting less.

**Reproducing a mechanism is not the same as improving on the rule that encodes it.** On mean
liquidated wealth the learned policy sits {gap_sigma:.1f} standard errors {direction} the
reference rule over {EVAL_EPISODES} paired episodes, and {direction} {agreement} of the rules.
The threshold this notebook fixed in advance is {RESOLUTION_SIGMA:.0f} standard errors, and it
was fixed in advance for a reason: with three baselines available, reading the ordering off
whichever comparison came out largest would be a selection artefact.

**Pair what you can pair, then check that pairing helped.** Every strategy here trades the
same price path in the same episode, so the difference can be taken per episode. That narrows
the standard error only when the two arms move together: the correlation between the learned
policy and the reference rule is reported above with the gap, and it is what decides whether
the paired interval is tighter than an unpaired one or wider.

### Known limitations

- The fill model has no queue, no order size and no cancellation. A quote either fills one unit
  or does not, with a probability that depends only on its distance from the mid and the
  imbalance, so nothing here captures queue position, which is most of the difficulty in real
  market making.
- Adverse selection is present but crude. The order imbalance both raises the fill
  probability on one side and pushes the next return in the same direction, so the maker is
  systematically filled just before a move against the position it has taken. What is missing
  is any informed participant: the imbalance is an exogenous mean-reverting series that knows
  nothing, so no counterparty here trades because it has worked something out.
- One PPO training run at one seed is one draw from a wide distribution. The sign of the gap
  above is a property of this run.
- The price process has no reaction to the maker's own quotes, so the maker is a price taker in
  a market it is nominally making.

**Next**: `04_crypto_execution_rl` returns to execution, on recorded perpetual-futures bars
rather than a simulated path.
""")
)
