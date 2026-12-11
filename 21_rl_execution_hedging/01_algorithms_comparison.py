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
# <a id="rl-algorithm-comparison-dqn-ppo-and-a2c-on-one-trading-environment"></a>
#
# # 强化学习算法比较：在同一交易环境中运行 DQN、PPO 和 A2C
#
# **第 21 章：用强化学习执行交易与对冲风险**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 三种强化学习算法在相同的交易环境中接受训练，与环境交互的步数预算一致，最后在同一批回合上评估。并列运行的目的不是给算法排座次，而是说明单看平均奖励几乎无法判断策略实际在做什么。再观察策略选择了哪些仓位、多久换一次仓，就能区分那些单凭奖励数值无法区分的策略。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 对加密货币小时收益拟合 GARCH(1,1) 波动率模型，用其系数模拟一条保留原始数据波动聚集特征的收益序列。
# - 编写 Gymnasium 交易环境，按上一步选定的仓位发放本步奖励，确保智能体无法利用决策时已看到的收益获利。
# - 用 Stable-Baselines3 在相同输入上训练一个基于价值的智能体（DQN）和两个行动者–评论者智能体（PPO、A2C），再利用固定的回合种子列表评估，使三者面对同一批价格路径。
# - 根据所选仓位的分布解读策略行为，并解释为何平均奖励无法区分持续交易与持仓不动。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 21.3 节，*核心算法：从 DQN 到行动者–评论者*。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - 仓库环境中已包含 `stable-baselines3` 与 `gymnasium`。
# - 通过 `data.load_crypto_perps` 读取 `BTCUSDT` 的小时级永续期货行情，用于第 1 节的 GARCH 校准。交易环境本身是模拟的，只有波动率模型使用市场数据估计。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 强化学习算法比较：DQN、PPO 和 A2C 共用一个经 GARCH 校准的交易环境。
"""RL algorithm comparison - DQN, PPO and A2C on one GARCH-calibrated trading environment."""

import warnings

import gymnasium as gym
import numpy as np
import plotly.graph_objects as go
import polars as pl
from gymnasium import spaces
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# 每次构建环境，这两个依赖都会重复发出弃用提示，与本次运行无关。收敛、溢出和无效值警告仍会显示，因为它们指出可能影响结果的情况。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="stable_baselines3")
warnings.filterwarnings("ignore", category=UserWarning, module="stable_baselines3")

from rl_calibration import CryptoMarketCalibrator
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CALIBRATION_SYMBOL = "BTCUSDT"  # 用于拟合 GARCH 模型的永续期货标的
STEPS_PER_EPISODE = 252  # 每步一小时，因此每个回合约覆盖 10.5 天的交易
TOTAL_TIMESTEPS = 50_000  # 各算法在训练中允许与环境交互的步数
TRADING_COST_BPS = 10  # 每变动一个单位仓位的成本，单位为基点
EVAL_EPISODES = 10  # 用于给每个训练完成的策略评分的回合数
VOL_WINDOW = 20  # 观测中估计波动率所用的步数
MOM_WINDOW = 5  # 观测中为计算动量而累加收益的步数
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 这些设置决定什么
#
# 其中两个设置影响最大。`TOTAL_TIMESTEPS` 规定每种算法在冻结并接受评分前可使用的环境步数。三种算法的步数预算相同，因此它们学到的行为若有差异，可以归因于学习方式的差异，而非练习机会的多少。仓位每变动一个单位，就收取一份 `TRADING_COST_BPS` 所规定的费用，因此维持仓位也可以是合理策略。原文称，每一步都在多头与空头之间翻仓的智能体，其付费频率是维持仓位者的两倍。〔译注：此处的“两倍”应指单次翻仓的仓位变动量。从 +1 变到 −1 或从 −1 变到 +1，均按两个单位收取成本；维持原仓位时变动量为零，不产生调仓费用，因此两者的付费频率并非两倍关系。〕

# %%
display(
    Markdown(f"""
- **Episode length**: {STEPS_PER_EPISODE} steps of one hour each, about
  {STEPS_PER_EPISODE / 24:.0f} days of continuous trading.
- **Learning budget**: {TOTAL_TIMESTEPS:,} environment steps per algorithm, or roughly
  {TOTAL_TIMESTEPS / STEPS_PER_EPISODE:.0f} episodes of experience.
- **Trading cost**: {TRADING_COST_BPS} basis points per unit of position change, charged on
  the size of the change, so a flip from short to long costs twice a move from flat to long.
- **Evaluation**: {EVAL_EPISODES} episodes, drawn from seeds none of the three saw while
  learning, and identical across all three.
- **Observation windows**: volatility over {VOL_WINDOW} steps, momentum summed over
  {MOM_WINDOW} steps.
""")
)

# %% [markdown]
# <a id="1-the-market-the-agents-trade"></a>
#
# ## 1. 智能体交易的市场
#
# 智能体与模拟器交互。它的动作需要能改变之后看到的状态，而固定不变的历史价格序列本身不会作出响应。模拟器也不应凭空创造出统计特征与任何真实市场都不相符的市场，因此收益过程采用在真实数据上估计的 **GARCH(1,1)** 模型。
#
# GARCH(1,1) 用收益序列近期的历史来描述方差：
#
# $$\sigma_t^2 = \omega + \alpha \, r_{t-1}^2 + \beta \, \sigma_{t-1}^2$$
#
# 每一步的方差由常数 $\omega$、对上一步收益大小的反应项（系数 $\alpha$），以及将上一步方差传递下来的持续项（系数 $\beta$）构成。当 $\alpha$ 与 $\beta$ 的和接近一时，一次较大的收益变动会推高方差，方差随后缓慢衰减，因此较大的价格变动常会接连出现。这一性质称为**波动聚集**，是投机性价格序列最稳健的统计规律：平静时段之后多为平静时段，剧烈波动时段之后往往仍剧烈波动，尽管下一次价格变动的方向依然难以预测。

# %% [markdown]
# <a id="fit-the-volatility-model"></a>
#
# ### 拟合波动率模型
#
# `CryptoMarketCalibrator` 读取小时行情，按收盘价计算对数收益，再用 `arch` 包拟合 GARCH(1,1)。随后，它另外施加一项原始拟合不包含的约束：若估计的 $\alpha + \beta$ 达到或超过设定的平稳性上限，就等比例缩小这两个系数，使其和恰好落在上限。若估计的持续性达到或超过一，方差过程就没有长期水平，模拟路径的波动尺度可能任意漂移，而不会回归到数据所显示的波动水平。下表列出约束后的持续性，可据此判断上限是否实际起作用。

# %%
calibrator = CryptoMarketCalibrator(CALIBRATION_SYMBOL)
btc_bars = calibrator.load_data()
btc_returns = calibrator.compute_returns()
garch = calibrator.fit_garch()

GARCH_OMEGA, GARCH_ALPHA, GARCH_BETA = garch.omega, garch.alpha, garch.beta
UNCOND_VOL = garch.unconditional_vol

# %% [markdown]
# <a id="what-the-calibration-read-and-what-came-out"></a>
#
# ### 校准读取的数据与得到的结果

# %%
display(
    Markdown(f"""
`{CALIBRATION_SYMBOL}` hourly bars: **{btc_bars.height:,}** observations from
{btc_bars["timestamp"].min():%Y-%m-%d} to {btc_bars["timestamp"].max():%Y-%m-%d},
giving {len(btc_returns):,} log returns.

| GARCH(1,1) coefficient | Value | What it controls |
|---|---|---|
| $\\alpha$ | {GARCH_ALPHA:.4f} | how strongly the variance reacts to the last return |
| $\\beta$ | {GARCH_BETA:.4f} | how much of the previous variance is carried forward |
| $\\alpha + \\beta$ | {GARCH_ALPHA + GARCH_BETA:.4f} | persistence: how slowly a volatility shock decays |
| $\\omega$ | {GARCH_OMEGA:.2e} | the constant that fixes the long-run variance |

The unconditional hourly volatility implied by these coefficients is
{UNCOND_VOL:.4f}, or {UNCOND_VOL * 100:.2f}% per hour.
""")
)

# %% [markdown]
# <a id="simulate-a-return-path"></a>
#
# ### 模拟收益路径
#
# 逐步推进方差递推式，并在每一步从正态分布中抽样，即可生成一条路径。路径从长期方差出发，因而无需预热便能得到合适的方差水平；只有波动聚集的形态需要逐步形成。


# %%
def garch_return_path(n_steps: int, rng: np.random.Generator) -> np.ndarray:
    # 中文说明
    # 根据校准后的 GARCH(1,1) 系数模拟一条收益路径。
    """Simulate one return path from the calibrated GARCH(1,1) coefficients."""
    returns = np.zeros(n_steps)
    variance = UNCOND_VOL**2
    for t in range(n_steps):
        returns[t] = rng.normal(0, np.sqrt(variance))
        variance = GARCH_OMEGA + GARCH_ALPHA * returns[t] ** 2 + GARCH_BETA * variance
        variance = max(variance, 1e-8)
    return returns


# %% [markdown]
# <a id="does-the-simulator-keep-the-clustering"></a>
#
# ### 模拟器是否保留了波动聚集？
#
# 波动聚集体现为*收益平方*的自相关：若一次变动的幅度能预示下一次变动的幅度，则即使 $r_t$ 与 $r_{t-k}$ 互不相关，$r_t^2$ 与 $r_{t-k}^2$ 仍然相关。下图对照原始市场数据与一条等长的模拟路径。左图展示样本期间市场数据的实际小时波动率，让读者看到“聚集”在时间序列中的样貌；右图则分别用市场数据和模拟数据对其加以测量。


# %%
def squared_return_acf(returns: np.ndarray, max_lag: int) -> np.ndarray:
    # 中文说明
    # 计算收益平方在滞后 1 至最大滞后阶数时的自相关。
    """Autocorrelation of squared returns at lags 1..max_lag."""
    squared = returns**2 - np.mean(returns**2)
    denom = np.dot(squared, squared)
    return np.array([np.dot(squared[k:], squared[:-k]) / denom for k in range(1, max_lag + 1)])


MAX_LAG = 48
sim_returns = garch_return_path(len(btc_returns), np.random.default_rng(SEED))

realised_vol = (
    pl.DataFrame({"timestamp": btc_bars["timestamp"][1:], "ret": btc_returns})
    .with_columns(pl.col("ret").rolling_std(window_size=24).alias("vol"))
    .drop_nulls()
)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        f"Realised {CALIBRATION_SYMBOL} volatility (24-hour rolling)",
        "Autocorrelation of squared returns",
    ],
)
fig.add_trace(
    go.Scatter(
        x=realised_vol["timestamp"],
        y=realised_vol["vol"] * 100,
        line=dict(color=COLORS["blue"], width=1),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=list(range(1, MAX_LAG + 1)),
        y=squared_return_acf(btc_returns, MAX_LAG),
        name=f"{CALIBRATION_SYMBOL} hourly",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=list(range(1, MAX_LAG + 1)),
        y=squared_return_acf(sim_returns, MAX_LAG),
        name="GARCH simulator",
        line=dict(color=COLORS["amber"], width=2, dash="dash"),
    ),
    row=1,
    col=2,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=1, col=2)
# 显示文字：小时波动率（%）
fig.update_yaxes(title_text="Hourly volatility (%)", row=1, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_yaxes(title_text="Autocorrelation", row=1, col=2)
# 显示文字：滞后（小时）
fig.update_xaxes(title_text="Lag (hours)", row=1, col=2)
# 显示文字：市场数据中的波动呈聚集状态，模拟器保留了这一特征
fig.update_layout(
    title="Volatility clusters in the market data, and the simulator keeps it",
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：两幅图。左图为样本内 BTCUSDT 小时收益的 24 小时滚动标准差，可见持续较长的平静期被一簇簇高波动打断。右图比较市场数据与一条模拟 GARCH 路径的收益平方，在滞后 1 至 48 小时的整个范围内，两者的自相关都明显高于零。
show_plotly_with_alt(
    fig,
    "Two panels. Left: a 24-hour rolling standard deviation of hourly BTCUSDT returns over the sample, showing long quiet stretches broken by clusters of high volatility. Right: the autocorrelation of squared returns at lags of one to forty-eight hours for the market data and for one simulated GARCH path, both staying well above zero across the whole range.",
)

# %% [markdown]
# 两组序列的收益平方在滞后数十小时时仍呈正自相关，这正是智能体的交易环境需要具备的特征。这也是模拟器唯一保留的这类市场特征：给定当前方差，下一步收益仍围绕零抽样，因此无论波动状态如何，期望收益都是零。再加上非负交易成本，这个环境中没有策略能取得正的期望奖励。某个策略评估结束时若奖励为正，只是抽样变异所致。波动状态真正能改变的是策略承担的敞口大小，以及调整敞口所付的成本，无法决定收益的正负方向。

# %% [markdown]
# <a id="2-the-trading-environment"></a>
#
# ## 2. 交易环境
#
# 环境是 Gymnasium 的 `Env`，具有三个离散动作，即做空（-1）、空仓（0）和做多（+1），以及一个五维观测向量。其中两项设计尤为重要。
#
# **奖励按此前已持有的仓位计算。**在第 $t$ 步，智能体看到刚实现的收益 $r_t$。它得到的奖励为 $p_{t-1} r_t$，即*上一步*选择的仓位所赚取的收益，再减去调仓成本。当前选定的动作从 $t+1$ 开始生效。如果没有这个顺序，智能体就可以针对已经观测到的收益下单，这种前视偏差会使交易模拟失去意义。
#
# **将各观测量调整到可比的数量级。**小时收益率通常远小于一个百分点。相较于小三个数量级的输入，默认权重初始化的神经网络更容易处理数量级接近一的输入。因此波动率和动量特征在进入观测向量前乘以十，这不会改变它们所含的信息。

# %% [markdown]
# <a id="the-observation"></a>
#
# ### 观测向量


# %%
def build_observation(returns: np.ndarray, idx: int, position: int) -> np.ndarray:
    # 中文说明
    # 构建第 `idx` 步的五维观测，不使用 `idx` 之后的任何收益。
    """Build the five-element observation for step `idx`, using no return after `idx`."""
    ret = returns[idx]
    ret_lag = returns[idx - 1] if idx > 0 else 0.0
    vol = np.std(returns[max(0, idx + 1 - VOL_WINDOW) : idx + 1])
    mom = np.sum(returns[max(0, idx + 1 - MOM_WINDOW) : idx + 1])
    return np.array([ret, ret_lag, vol * 10, mom * 10, position], dtype=np.float32)


# %% [markdown]
# 五个分量分别为当前收益、前一步收益、最近 `VOL_WINDOW` 个收益的标准差、最近 `MOM_WINDOW` 个收益的总和，以及当前持仓。所有时间窗口均止于 `idx`，因此不会有当前步骤之后的信息进入观测。

# %% [markdown]
# <a id="the-environment"></a>
#
# ### 构建环境


# %%
class SimpleTradingEnv(gym.Env):
    # 中文说明
    # 在模拟 GARCH 收益路径上运行的三动作交易环境。
    """Three-action trading environment over a simulated GARCH return path."""

    def __init__(
        self,
        n_steps: int = STEPS_PER_EPISODE,
        trading_cost_bps: float = TRADING_COST_BPS,
        seed: int | None = None,
    ):
        super().__init__()
        self.n_steps, self.trading_cost = n_steps, trading_cost_bps / 10_000
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.returns = garch_return_path(self.n_steps, self.rng)
        self.step_idx, self.position, self.nav = 1, 0, 1.0
        return build_observation(self.returns, self.step_idx, self.position), {}

    def step(self, action: int):
        reward_position = self.position  # 这是上一步选定、因而可以赚取 r_t 的仓位
        new_position = action - 1
        trade = abs(new_position - reward_position)
        strategy_return = reward_position * self.returns[self.step_idx] - trade * self.trading_cost

        self.position = new_position
        self.nav *= 1 + strategy_return
        self.step_idx += 1

        terminated = self.step_idx >= self.n_steps - 1
        info = dict(
            nav=self.nav,
            reward_position=reward_position,
            next_position=new_position,
            strategy_return=strategy_return,
            trade=trade,
        )
        obs = build_observation(self.returns, self.step_idx, self.position)
        return obs, strategy_return * 100, terminated, False, info


# %% [markdown]
# 奖励使用以百分数而非小数表示的单步收益。奖励的尺度会改变每一步梯度更新的实际幅度，而未经缩放的小时收益很小，在这里设定的训练预算内，使用 Stable-Baselines3 默认学习率几乎不会取得进展。

# %% [markdown]
# <a id="3-train-the-three-algorithms"></a>
#
# ## 3. 训练三种算法
#
# 三种算法的区别在于学习信号的来源。
#
# **DQN** 是*基于价值*的*离策略*方法。它学习动作价值函数 $Q(s, a)$，也就是在状态 $s$ 下采取动作 $a$、随后按贪心方式行动时的期望折现奖励，并选择估值最高的动作。由于可以从过去任意一次状态转移更新 $Q$，DQN 会将经验存入回放缓冲区反复使用。这体现了*离策略*学习，也使它每取得一定进展所需的新环境交互较少。
#
# **PPO** 是*同策略*的*行动者–评论者*方法。它明确维护一个策略，直接通过策略梯度更新，并用学到的价值函数降低梯度估计的方差。同策略意味着每一批经验都由当前策略采集，用完后舍弃。PPO 的特色是裁剪目标：如果某次更新相对采集数据时的策略，会让动作概率的变化超过 `clip_range`，目标中的这部分更新就会受到裁剪，从而维持稳定。
#
# **A2C** 同样采用行动者–评论者思路，但没有裁剪，并根据很短的采样轨迹进行更新。它的开销较低，稳定性也相对较差。选择它参与比较，是因为这里的动作空间离散，而通常用作行动者–评论者参照的 SAC 要求连续动作。
#
# 三者使用相同环境、随机种子和交互预算。每种算法都获得独立的环境实例，避免某个算法的训练推进下一个算法起步时的随机状态。


# %%
def make_env(seed: int):
    # 中文说明
    # 工厂函数返回一个新环境并设置种子，以生成可复现的路径。
    """Factory returning a fresh environment seeded for reproducible paths."""

    def _init():
        return SimpleTradingEnv(
            n_steps=STEPS_PER_EPISODE, trading_cost_bps=TRADING_COST_BPS, seed=seed
        )

    return _init


# 这里的多层感知机策略仅有数千个参数。网络如此小时，将一批数据送到 GPU 的开销高于算术计算本身，因此 CPU 更快。
model_dqn = DQN(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=1e-4,
    buffer_size=10_000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    device="cpu",
    seed=SEED,
    verbose=0,
)
model_ppo = PPO(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    device="cpu",
    seed=SEED,
    verbose=0,
)
model_a2c = A2C(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=7e-4,
    n_steps=5,
    gamma=0.99,
    device="cpu",
    seed=SEED,
    verbose=0,
)

# %%
models = {"DQN": model_dqn, "PPO": model_ppo, "A2C": model_a2c}
for name, model in models.items():
    # 显示文字：正在训练 `{name}`，共 `{TOTAL_TIMESTEPS:,}` 步……
    print(f"Training {name} for {TOTAL_TIMESTEPS:,} steps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
# 显示文字：训练完成
print("Training complete")

# %% [markdown]
# <a id="4-evaluate-on-held-out-episodes"></a>
#
# ## 4. 在留出回合上评估
#
# 在同一份明确指定的回合种子列表上为每个策略评分，这样三者面对逐字节完全相同的价格路径，可以成对比较。每个种子都新建 `DummyVecEnv`，避免前一个策略的评估使后一个策略的初始随机状态前移。

# %%
eval_seeds = list(range(123, 123 + EVAL_EPISODES))
episode_rewards = {}

for name, model in models.items():
    rewards = []
    for seed in eval_seeds:
        eval_env = DummyVecEnv([make_env(seed=seed)])
        mean_reward, _ = evaluate_policy(model, eval_env, n_eval_episodes=1, deterministic=True)
        rewards.append(float(mean_reward))
    episode_rewards[name] = np.array(rewards)
    # 显示文字：`{name}`：在 `{EVAL_EPISODES}` 个回合中奖励均值为 `{np.mean(rewards):+.2f}`，标准差为 `{np.std(rewards):.2f}`
    print(
        f"{name}: {np.mean(rewards):+.2f} mean, {np.std(rewards):.2f} std over {EVAL_EPISODES} episodes"
    )

# %% [markdown]
# <a id="reward-against-episode-to-episode-spread"></a>
#
# ### 对照回合间离散程度解读奖励
#
# 柱高是刚刚输出的平均值，误差线表示十个回合奖励的一个标准差。是否值得解读两根柱之间的差异，需要对照回合间的离散程度。

# %%
fig = go.Figure(
    go.Bar(
        x=list(episode_rewards),
        y=[float(np.mean(r)) for r in episode_rewards.values()],
        error_y=dict(
            type="data",
            array=[float(np.std(r)) for r in episode_rewards.values()],
            color=COLORS["neutral"],
        ),
        marker=dict(color=COLORS["blue"]),
    )
)
# 显示文字：留出回合的平均奖励，误差线为一个标准差
# 显示文字：回合奖励
fig.update_layout(
    title="Mean reward across held-out episodes, with one standard deviation",
    xaxis_title="Algorithm",
    yaxis_title="Episode reward",
    height=400,
)
# 显示文字：每根柱表示一种算法在留出评估回合中的平均奖励，误差线表示各回合奖励的一个标准差。与柱高之间的差别相比，误差线较长。
show_plotly_with_alt(
    fig,
    "A bar per algorithm giving its mean reward over the held-out evaluation episodes, with a whisker of one standard deviation of the per-episode rewards. The whiskers are long relative to the differences between the bar heights.",
)

# %% [markdown]
# <a id="5-what-the-policies-actually-do"></a>
#
# ## 5. 策略实际在做什么？
#
# 平均奖励只为每个策略提供一个数字。为了观察这个数值背后的行为，让各策略在同一个回合上再运行一次，记录完整轨迹：在每一步赚取收益的仓位、为下一步选择的仓位、奖励，以及资产净值（**NAV**，即一个单位初始资本按逐步收益复利累积后的价值）。


# %%
def run_episode(model, env) -> dict:
    # 中文说明
    # 运行一个采用确定性决策的回合并收集完整轨迹。
    """Run one deterministic episode and collect the full trajectory."""
    obs, done = env.reset(), False
    reward_positions, chosen_positions, rewards, navs, total_trades = [], [], [], [1.0], 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        reward_positions.append(info[0]["reward_position"])
        chosen_positions.append(info[0]["next_position"])
        rewards.append(float(reward[0]))
        navs.append(info[0]["nav"])
        total_trades += info[0]["trade"]

    return {
        "reward_positions": np.array(reward_positions),
        "chosen_positions": np.array(chosen_positions),
        "rewards": np.array(rewards),
        "navs": np.array(navs),
        "final_nav": navs[-1],
        "total_reward": float(np.sum(rewards)),
        "total_trades": int(total_trades),
    }


DIAGNOSTIC_SEED = 456
trajectories = {
    name: run_episode(model, DummyVecEnv([make_env(seed=DIAGNOSTIC_SEED)]))
    for name, model in models.items()
}

# %% [markdown]
# <a id="the-trajectories-side-by-side"></a>
#
# ### 并排比较轨迹
#
# 三幅图来自同一个回合，收益序列完全相同，因此线条间的差异都来自策略本身。

# %%
styles = {
    "DQN": {"color": COLORS["blue"], "dash": "solid", "pattern": "/"},
    "PPO": {"color": COLORS["amber"], "dash": "dash", "pattern": "x"},
    "A2C": {"color": COLORS["neutral"], "dash": "dot", "pattern": "."},
}

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Net asset value", "Position earning the step return", "Cumulative reward"],
    vertical_spacing=0.08,
)
for name, traj in trajectories.items():
    style = dict(color=styles[name]["color"], dash=styles[name]["dash"], width=2)
    fig.add_trace(
        go.Scatter(y=traj["navs"], name=name, line=style, legendgroup=name),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(y=traj["reward_positions"], line=style, legendgroup=name, showlegend=False),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(y=np.cumsum(traj["rewards"]), line=style, legendgroup=name, showlegend=False),
        row=3,
        col=1,
    )

fig.add_hline(y=1.0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=1, col=1)
# 显示文字：净值（起点 = 1.0）
fig.update_yaxes(title_text="NAV (start = 1.0)", row=1, col=1)
# 显示文字：仓位
fig.update_yaxes(title_text="Position", tickvals=[-1, 0, 1], row=2, col=1)
# 显示文字：累计奖励
fig.update_yaxes(title_text="Cumulative reward", row=3, col=1)
# 显示文字：时间步（小时）
fig.update_xaxes(title_text="Step (hours)", row=3, col=1)
# 显示文字：同一回合的净值、仓位与累计奖励
fig.update_layout(
    title="NAV, position and cumulative reward on one shared episode",
    height=800,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：三张纵向排列的图共用时间步横轴，每种算法在同一回合对应一条线。依次展示从一开始的资产净值、在每一步赚取收益的仓位（从负一到正一），以及累计奖励。
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a step axis, one line per algorithm on the same episode: net asset value starting at one, the position earning each step's return between minus one and plus one, and cumulative reward.",
)

# %% [markdown]
# <a id="the-distribution-of-chosen-positions"></a>
#
# ### 所选仓位的分布
#
# 当两个策略的线重合时，上面的中图难以辨读。统计各策略停留在每种仓位上的步数，既能传达同样的信息，也不会因重叠而难以区分。这正是判断一个策略在积极交易，还是已经固定持有一种仓位后停止交易的诊断指标。

# %%
fig = go.Figure()
for name, traj in trajectories.items():
    chosen = traj["chosen_positions"]
    fig.add_trace(
        go.Bar(
            x=["Short (-1)", "Flat (0)", "Long (+1)"],
            y=[int(np.sum(chosen == v)) for v in (-1, 0, 1)],
            name=name,
            marker=dict(
                color=styles[name]["color"],
                pattern=dict(shape=styles[name]["pattern"]),
                line=dict(color=COLORS["neutral"], width=0.5),
            ),
        )
    )
# 显示文字：同一回合中各算法停留在每种仓位上的步数
# 显示文字：选定仓位
fig.update_layout(
    title="Steps spent in each position over one episode, by algorithm",
    xaxis_title="Chosen position",
    yaxis_title="Steps",
    barmode="group",
    height=400,
)
# 显示文字：分组柱统计各算法在同一回合中持有空头、空仓和多头的步数。
show_plotly_with_alt(
    fig,
    "Grouped bars counting how many steps of one episode each algorithm spent short, flat and long.",
)

# %% [markdown]
# <a id="trajectory-summary"></a>
#
# ### 轨迹汇总
#
# `Turnover` 统计一个回合内的仓位变动单位数：始终不动的策略计零，每一步都在多头和空头之间反转的策略则计为回合长度的两倍。

# %%
pl.DataFrame(
    [
        {
            "Algorithm": name,
            "Final NAV": round(traj["final_nav"], 4),
            "Total reward": round(traj["total_reward"], 2),
            "Distinct positions used": int(np.unique(traj["chosen_positions"]).size),
            "Turnover": traj["total_trades"],
        }
        for name, traj in trajectories.items()
    ]
)

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 要点回顾
#
# 三种算法在同一批种子上评分，因此每两组奖励序列都能按回合匹配，在回合内部取差。用这种差值计算的配对标准误才是衡量差异的正确参照，因为它考虑了两组结果之间的协方差，不论其符号如何。配对*并不保证*区间更窄：配对使差值方差改变 $-2\,\mathrm{cov}(a, b)$，两组同向运动时有益，反向运动时反而使方差变大；而在同一条价格路径上持有相反仓位的策略，表现恰好反向。因此还会同时列出将两样本视为独立时的标准误，用来说明配对使结果改变了多少，不用于作推断。

# %%
switch_counts = {
    name: int(np.count_nonzero(np.diff(traj["chosen_positions"])))
    for name, traj in trajectories.items()
}
distinct_positions = {
    name: int(np.unique(traj["chosen_positions"]).size) for name, traj in trajectories.items()
}
highest_mean = max(episode_rewards, key=lambda name: episode_rewards[name].mean())


def comparison_row(reference: str, other: str) -> str:
    # 中文说明
    # 每行比较两个策略组，并列列出配对标准误和非配对标准误。
    """One line comparing two arms, with the paired and unpaired standard errors side by side."""
    a, b = episode_rewards[reference], episode_rewards[other]
    difference = a - b
    n = difference.size
    paired_se = float(difference.std(ddof=1) / np.sqrt(n))
    unpaired_se = float(np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n))
    correlation = float(np.corrcoef(a, b)[0, 1])
    return (
        f"- **{reference}** minus **{other}**: {difference.mean():+.2f} per episode. "
        f"Paired standard error {paired_se:.2f}, treating the arms as independent {unpaired_se:.2f}; "
        f"the two reward series correlate {correlation:+.2f}."
    )


paired_lines = "\n".join(
    comparison_row(highest_mean, name) for name in episode_rewards if name != highest_mean
)
behaviour_lines = "\n".join(
    f"- **{name}** used {distinct_positions[name]} of the three positions and changed position "
    f"{switch_counts[name]} times over the diagnostic episode."
    for name in models
)

display(
    Markdown(f"""
**Size a difference before reading it.** **{highest_mean}** reaches the highest mean reward
over the {EVAL_EPISODES} held-out episodes. Every algorithm was scored on the same seeds, so
the difference to each of the others can be taken episode by episode:

{paired_lines}

The paired standard error is the one to size each difference with: the episodes are matched,
so it already accounts for the covariance between the arms whichever way that covariance
points. The independent-samples figure is beside it to show what the matching did. Where the
correlation is negative - two policies sitting on opposite sides of the same price path -
matching widens the interval rather than narrowing it, which is a fact about these policies
worth seeing rather than a reason to use the other number. None of these means is a claim
about which algorithm learned a better policy. What the mean reward cannot tell you at all is
what each policy does:

{behaviour_lines}

**The diagnostic that separates them is the position distribution.** A policy that settles
on one position has stopped responding to its observation, and it will keep collecting a
respectable average reward for as long as that position happens to suit the market. Plotting
which actions a policy actually takes is the cheapest check that catches it, and it applies
to any RL agent whose action space is small enough to enumerate.

**Match the algorithm to the action space before anything else.** DQN needs discrete
actions because it maximises over them; the actor-critic methods do not, which is why the
execution and hedging notebooks that follow use PPO on continuous action spaces.

### Known limitations

- The simulator has no predictable drift, so there is no policy that could earn a
  consistent directional profit. What is being compared is how the three algorithms behave
  in a market that offers no edge, not how well they find one.
- A single seed per algorithm is one draw from a training distribution that is known to be
  wide for all three methods. Distinguishing the algorithms rather than the seeds would need
  repeated training runs, which is beyond this notebook's budget.
- Fills are assumed at the simulated return with a fixed linear cost, so there is no
  market impact, no partial fill and no latency. Section 21.8 and
  `07_backtest_with_impact` take up what changes when those assumptions are dropped.

**Next**: `02_optimal_execution_ppo` applies PPO to a continuous action space, where the
agent chooses how much of a parent order to trade at each step.
""")
)
