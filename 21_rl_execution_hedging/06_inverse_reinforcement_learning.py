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
# <a id="inverse-reinforcement-learning-for-execution"></a>
#
# # 用于交易执行的逆向强化学习
#
# **第 21 章：用于交易执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 此前的每本笔记本都给定一个目标，要求找出策略。这次反过来问：给定一份交易员的操作记录，什么样的目标能让这些操作显得合理？
#
# 这个问题值得研究，因为实际中往往只有成交记录。交易台可以看到自己或对手方的历史成交，却未必知道背后的执行计划要实现什么目标。这里用同一批示范比较两类方法。**行为克隆**跳过目标问题，直接拟合动作，得到一个策略，却无法解释专家为何这样行动。**逆向强化学习**拟合奖励函数，用它解释示范行为，并由此导出策略。原则上，这个策略可以迁移到原执行计划不再适用的市场。
#
# 示范来自目标已知的 TWAP 规则，因此可以对照已知目标检验推断出的奖励。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 按完整回合划分示范数据，确保同一回合的所有状态都在训练集或都在留出集。用训练集中的状态–动作对拟合行为克隆模型，并解释克隆策略开始自行与环境交互后，误差为何会增大。
# - 写出以执行特征为变量的线性奖励函数，在固定的候选轨迹集合上用最大熵方法拟合它，并写出使拟合目标成为似然函数的配分函数。
# - 通过匹配专家示范与当前策略推演所得的特征期望，拟合同一个奖励函数，并说明两种拟合方法中，哪一种的更新是在优化明确的目标函数，哪一种没有这样的目标函数。
# - 正确解读推断出的奖励权重：在无法唯一确定奖励函数的参数化方式下，这些权重描述的是哪些特征随示范行为共同变化。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 21.7 节，*逆向强化学习：从观测到的行为中学习*。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - `02_optimal_execution_ppo` 介绍实施差额、TWAP，以及用于控制执行速度的动作。本笔记本也用这种动作记录示范。
# - `rl_environments.ExecutionEnv` 和 `rl_calibration.CryptoMarketCalibrator`。

# %%
# 中文说明
# 用逆向强化学习研究执行：从交易示范中推断奖励。
"""Inverse reinforcement learning for execution - infer a reward from demonstrated trades."""

import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

# 每次构建环境，这些依赖都会重复发出弃用提示，与本次运行无关。收敛、溢出和无效值警告仍会显示，因为它们指出可能影响结果的情况。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="sklearn")

from rl_calibration import CryptoMarketCalibrator
from rl_environments import ExecutionEnv

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
TOTAL_SHARES = 5_000  # 专家要通过这笔母单卖出的总量
EXECUTION_HORIZON = 30  # 用于完成订单的步数
N_EXPERT_TRAJECTORIES = 200  # 从专家规则记录的示范条数
TRAIN_FRACTION = 0.8  # 用于拟合的示范比例，其余留出
BC_EPOCHS = 500  # 神经网络行为克隆优化器的训练轮数
IRL_ITERATIONS = 100  # 对最大熵似然执行梯度上升的步数
N_CANDIDATE_TRAJECTORIES = 400  # 配分函数求和所用的固定集合中，候选轨迹的数量
MAXENT_L2 = 0.05  # 对奖励权重施加的岭惩罚
FEATURE_MATCH_ITERATIONS = 50  # 特征期望匹配基准的迭代次数
N_FEATURE_MATCH_TRAJECTORIES = 50  # 该基准每轮迭代新推演的轨迹数
N_EVALUATION_EPISODES = 200  # 为每种策略评估评分的回合数
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 这些设置决定什么
#
# `N_CANDIDATE_TRAJECTORIES` 决定最大熵拟合的结果可以怎样解读。精确的最大熵逆向强化学习对环境允许的全部轨迹归一化，而连续动作空间中的可行轨迹不可数。本实现用固定的候选轨迹集合代替这一求和，因此所最大化的是该集合上的似然。集合越广，近似可能越好，但计算代价也越高。各次迭代之间保持集合不变，使优化器进行梯度上升时目标不会随之移动。

# %%
display(
    Markdown(f"""
- **Demonstrations**: {N_EXPERT_TRAJECTORIES} episodes of the expert rule liquidating
  {TOTAL_SHARES:,} shares over {EXECUTION_HORIZON} steps.
- **Split**: the first {TRAIN_FRACTION:.0%} of episodes fit both the clone and the reward;
  the rest are held back. Episodes are split whole, so no two states from one episode
  land on opposite sides of the boundary.
- **Maximum-entropy bank**: {N_CANDIDATE_TRAJECTORIES} proposal trajectories plus the
  training demonstrations, fixed before fitting starts.
- **Feature-expectation baseline**: {FEATURE_MATCH_ITERATIONS} iterations of
  {N_FEATURE_MATCH_TRAJECTORIES} fresh rollouts each, redrawn under the current weights.
- **Evaluation**: {N_EVALUATION_EPISODES} episodes, the same seeds for every policy.
""")
)


# %% [markdown]
# <a id="1-the-demonstrations"></a>
#
# ## 1. 示范数据
#
# 专家策略是 **TWAP**，每一步卖出相同数量。选择它作为示范者有两个原因：它是确定性的，因此示范中没有会被误认为行为规律的策略噪声；它的目标也已知，因此可以检验推断出的奖励。
#
# 有必要准确说明 TWAP 优化的目标，因为这正是推断要恢复的对象。在 Almgren–Chriss 分解中，执行计划需要权衡冲击成本与择时风险。交易越快，越会推动价格朝不利于订单的方向移动；交易越慢，尚未卖出的部分就会越久地暴露于后续价格变动。TWAP 位于这一权衡中风险中性的一端。它将订单均匀分摊到各步，使每步的参与量和相应的市场冲击在给定执行期限内尽可能小，并承担由此产生的全部择时风险。它不根据价差、深度或波动率调整交易，尽管这些变量都会在环境中变化，也都会出现在观测中。
#
# 正因如此，这些示范可以用来检验推断结果。如果根据这些路径推断出的奖励给深度或波动率赋予了非零权重，这一权重反映的只是与示范行为的相关性，不能解释为专家的偏好。

# %%
# 用真实数据校准环境
# 显示文字：正在使用真实加密资产数据校准模拟环境……
print("Calibrating simulation from real crypto data...")
calibrator = CryptoMarketCalibrator("BTCUSDT")
cal_params = calibrator.get_execution_env_params()

# 创建环境
INITIAL_PRICE = 100.0

env = ExecutionEnv(
    total_shares=TOTAL_SHARES,
    horizon=EXECUTION_HORIZON,
    initial_price=INITIAL_PRICE,
    cal_params=cal_params,
)


# %% [markdown]
# <a id="expert-policy-twap"></a>
#
# ### 专家策略（TWAP）
#
# “专家”在每一步以计划中等量的一份为目标。环境把动作表示为归一化的速度控制量，因此策略通过环境接口换算目标股数，而不会直接把动作当作剩余头寸的比例。


# %%
def twap_policy(obs: np.ndarray, env: ExecutionEnv) -> float:
    # 中文说明
    # 返回环境中 TWAP 子单对应的归一化速度动作。
    """Return the normalized pace action for the environment's TWAP slice."""
    if obs[0] <= 0:
        return 0.0
    target_shares = env.reference_trade_size()
    return float(env.target_shares_to_action(target_shares)[0])


# %% [markdown]
# <a id="collect-expert-demonstrations"></a>
#
# ### 收集专家示范
#
# 让 TWAP 专家运行多个回合，收集状态–动作对，既供行为克隆训练，也供逆向强化学习使用。


# %%
def collect_expert_trajectories(
    env: ExecutionEnv,
    policy_fn,
    n_trajectories: int,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)

    states = []
    actions = []
    trajectories = []

    for _ in range(n_trajectories):
        obs, _ = env.reset(seed=int(rng.integers(0, 10000)))
        done = False
        traj_states = []
        traj_actions = []

        while not done:
            action = policy_fn(obs, env)
            traj_states.append(obs.copy())
            traj_actions.append(action)

            obs, _, terminated, truncated, _ = env.step(np.array([action]))
            done = terminated or truncated

        states.extend(traj_states)
        actions.extend(traj_actions)
        trajectories.append(
            {
                "states": np.array(traj_states),
                "actions": np.array(traj_actions),
                "total_shortfall": env.total_cost,
                # 到达价是该回合自身路径上的第一个价格，与 `initial_price` 相差一期收益，每个回合都不同，因此各回合的实施差额用自身到达价归一化。
                "arrival_notional": env.arrival_price * env.total_shares,
            }
        )

    return {
        "states": np.array(states),
        "actions": np.array(actions),
        "trajectories": trajectories,
    }


# %%
# 显示文字：正在收集 `{N_EXPERT_TRAJECTORIES}` 条专家轨迹……
print(f"Collecting {N_EXPERT_TRAJECTORIES} expert trajectories...")
expert_data = collect_expert_trajectories(env, twap_policy, n_trajectories=N_EXPERT_TRAJECTORIES)
expert_shortfalls_bps = np.array(
    [t["total_shortfall"] / t["arrival_notional"] * 10_000 for t in expert_data["trajectories"]]
)
expert_mean_bps = float(expert_shortfalls_bps.mean())
expert_std_bps = float(expert_shortfalls_bps.std())

display(
    Markdown(f"""
{N_EXPERT_TRAJECTORIES} episodes give **{len(expert_data["states"]):,}** state-action pairs, each
state a {expert_data["states"].shape[1]}-element observation. The recorded actions span
{expert_data["actions"].min():.3f} to {expert_data["actions"].max():.3f} on the environment's
pacing scale, and they take only two values. The expert asks for exactly the reference quantity,
`remaining / remaining steps`, so the pace multiplier is one and the action that encodes it is
the midpoint of the range at every step. On the last step the conversion returns its maximum,
because the horizon step sells whatever is left whatever the action says.

The expert's own cost over these episodes averages {expert_mean_bps:.1f} basis points of arrival
notional, with a standard deviation of {expert_std_bps:.1f} basis points.
""")
)

# %% [markdown]
# <a id="what-the-demonstrations-look-like"></a>
#
# ### 示范是什么样的？
#
# 下文两种方法都以专家的执行速度动作为拟合依据，因此先观察动作本身。左图是每一步的平均动作，右图是各回合成本的分布。
#
# 左图画出了推断问题较难的一面。除了最后一步由转换函数返回最大值，专家在每一步都采用参考速度。因此示范只有两个不同动作，没有任何可由状态变量解释的变化。各示范中变化的是采取同一动作时所处的市场。由这种数据推断奖励时，几乎没有信息区分不同特征的作用；在这种条件下，不可识别性不再只是一句局限说明，而成为结果本身。

# %%
expert_action_matrix = np.vstack([traj["actions"] for traj in expert_data["trajectories"]])
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Expert pacing action by step", "Expert cost per episode"),
    horizontal_spacing=0.14,
)
fig.add_trace(
    go.Scatter(
        x=list(range(expert_action_matrix.shape[1])),
        y=expert_action_matrix.mean(axis=0),
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_hline(
    y=0.5,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="even-pace reference",
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=expert_shortfalls_bps,
        marker_color=COLORS["amber"],
        showlegend=False,
    ),
    row=1,
    col=2,
)
# 显示文字：执行速度动作
fig.update_yaxes(title_text="Pacing action", row=1, col=1)
fig.update_xaxes(title_text="Step", row=1, col=1)
fig.update_yaxes(title_text="Episodes", row=1, col=2)
# 显示文字：实施差额（基点）
fig.update_xaxes(title_text="Implementation shortfall (bps)", row=1, col=2)
# 显示文字：两种方法共同用于拟合的示范数据
fig.update_layout(
    title="The demonstrations both methods are fitted to",
    height=400,
)
# 显示文字：两张图描述专家示范。左图展示每步平均速度动作，始终处于匀速参考水平，直至最后一步转换函数返回最大值。右图用直方图展示各示范回合的实施差额。
show_plotly_with_alt(
    fig,
    "Two panels describing the expert demonstrations. Left: the mean pacing action at each step, flat at the even-pace reference until the final step, where the conversion returns its maximum. Right: a histogram of the implementation shortfall each demonstration episode produced.",
)

# %% [markdown]
# <a id="2-behaviour-cloning"></a>
#
# ## 2. 行为克隆
#
# **行为克隆**通过模仿而非推断实现学习：将每个记录的状态作为输入、当时的动作作为目标，拟合回归模型。它不需要环境、奖励或轨迹推演，因此适合作为首先尝试的方法，更复杂的推断方法也应以它为基准证明额外环节的价值。
#
# 这样的做法自然有两个局限。第一，它不产生奖励，因此只能说明专家做了什么，无法解释为何这样做，也无法迁移到同一目标需要不同动作的市场。第二，它在专家访问过的状态上训练，真正运行时却需要在自身误差带来的状态中行动。这种不匹配称为**分布偏移**，表现为克隆对留出示范拟合得很好，一旦自己驱动环境，表现就变差。第 5 节将考察这两方面。
#
# 这里拟合两种克隆，即岭回归与小型神经网络。两者之间的差距可用来观察专家从状态到动作的映射在多大程度上是线性的。

# %% [markdown]
# <a id="splitting-the-demonstrations"></a>
#
# ### 划分示范数据
#
# 按整个回合划分，不按单条状态–动作对划分。同一回合的相邻状态在库存和时间上都只差一步；若按单条记录拆分，留出集中就会包含训练行的近似副本，相当于在见过答案的数据上报告拟合效果。

# %%
trajectory_split = int(TRAIN_FRACTION * len(expert_data["trajectories"]))
train_trajectories = expert_data["trajectories"][:trajectory_split]
test_trajectories = expert_data["trajectories"][trajectory_split:]
X_train = np.concatenate([traj["states"] for traj in train_trajectories])
y_train = np.concatenate([traj["actions"] for traj in train_trajectories])
X_test = np.concatenate([traj["states"] for traj in test_trajectories])
y_test = np.concatenate([traj["actions"] for traj in test_trajectories])

# 显示文字：训练样本数：`{len(X_train)}`
print(f"Training samples: {len(X_train)}")
# 显示文字：测试样本数：`{len(X_test)}`
print(f"Test samples: {len(X_test)}")

# %%
# 训练行为克隆模型（简单线性模型与神经网络）
# 显示文字：正在训练行为克隆模型……
print("\nTraining behavior cloning models...")

# 简单线性模型
bc_linear = Ridge(alpha=0.1)
bc_linear.fit(X_train, y_train)

# 神经网络
bc_nn = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    max_iter=BC_EPOCHS,
    random_state=SEED,
    early_stopping=True,
    validation_fraction=0.1,
)
bc_nn.fit(X_train, y_train)

# 评估模型
linear_train_mse = np.mean((bc_linear.predict(X_train) - y_train) ** 2)
linear_test_mse = np.mean((bc_linear.predict(X_test) - y_test) ** 2)
nn_train_mse = np.mean((bc_nn.predict(X_train) - y_train) ** 2)
nn_test_mse = np.mean((bc_nn.predict(X_test) - y_test) ** 2)

# 显示文字：行为克隆结果：
print("\nBehavior Cloning Results:")
# 显示文字：线性模型：训练均方误差 `{linear_train_mse:.6f}`，测试均方误差 `{linear_test_mse:.6f}`
print(f"  Linear - Train MSE: {linear_train_mse:.6f}, Test MSE: {linear_test_mse:.6f}")
# 显示文字：神经网络：训练均方误差 `{nn_train_mse:.6f}`，测试均方误差 `{nn_test_mse:.6f}`
print(f"  NN     - Train MSE: {nn_train_mse:.6f}, Test MSE: {nn_test_mse:.6f}")


# %% [markdown]
# <a id="running-the-clones-in-the-environment"></a>
#
# ### 让克隆策略自己驱动环境
#
# 真正关心的并非留出示范上的拟合误差，而是当动作由克隆自行选择时会发生什么。第一次出现小误差之后，它就可能进入示范未覆盖的状态。本笔记本所有策略都在同一份回合种子列表上运行，因此每个种子为所有策略生成相同市场路径，可以逐回合求差。


# %%
def evaluate_policy(action_fn, env, episode_seeds: list[int]) -> dict:
    # 中文说明
    # 在固定的一组共同回合种子上评估一个动作函数。
    """Evaluate an action function on a fixed list of common episode seeds."""
    shortfalls_bps = []
    action_histories = []

    for episode_seed in episode_seeds:
        obs, _ = env.reset(seed=episode_seed)
        done = False
        actions = []

        while not done:
            action = float(np.clip(action_fn(obs), 0, 1))
            actions.append(action)
            obs, _, terminated, truncated, _ = env.step(np.array([action]))
            done = terminated or truncated

        shortfalls_bps.append(env.total_cost / (env.arrival_price * env.total_shares) * 10_000)
        action_histories.append(actions)

    return {"shortfalls_bps": np.array(shortfalls_bps), "action_histories": action_histories}


# 评估行为克隆策略
# 显示文字：正在评估行为克隆策略……
print("\nEvaluating behavior cloning policies...")
evaluation_seeds = list(range(20_000, 20_000 + N_EVALUATION_EPISODES))
expert_results = evaluate_policy(lambda obs: twap_policy(obs, env), env, evaluation_seeds)
bc_linear_results = evaluate_policy(
    lambda obs: bc_linear.predict(obs.reshape(1, -1))[0], env, evaluation_seeds
)
bc_nn_results = evaluate_policy(
    lambda obs: bc_nn.predict(obs.reshape(1, -1))[0], env, evaluation_seeds
)


def shortfall_bps(result: dict) -> np.ndarray:
    # 中文说明
    # 计算逐回合实施差额，以该回合到达时名义金额的基点数表示。
    """Per-episode implementation shortfall, in basis points of that episode's arrival notional."""
    return result["shortfalls_bps"]


# 显示文字：评估种子上的平均实施差额，以到达时名义金额的基点数表示：
print("Mean shortfall over the evaluation seeds, in basis points of arrival notional:")
for label, result in [
    ("Expert (TWAP)", expert_results),
    ("BC linear", bc_linear_results),
    ("BC neural net", bc_nn_results),
]:
    print(f"  {label:16s}: {shortfall_bps(result).mean():+7.1f}")

# %% [markdown]
# <a id="3-inferring-a-reward"></a>
#
# ## 3. 推断奖励
#
# 下文两种推断方法都假设奖励是由状态和动作构成的一组固定特征的线性函数：
#
# $$R(s, a) = \mathbf{w}^\top \boldsymbol{\phi}(s, a)$$
#
# 于是，一条轨迹的总奖励为 $\mathbf{w}^\top \Phi(\tau)$，其中 $\Phi(\tau)$ 是对该轨迹各时间步的特征向量求和。问题是如何选取 $\mathbf{w}$，使这些示范看起来像是奖励最大化者会产生的行为。
#
# <a id="maximum-entropy"></a>
#
# ### 最大熵
#
# **最大熵**方法要求在轨迹分布中让示范具有较高概率，同时对其他方面尽可能少加假设。在特征计数与专家相匹配的约束下，使熵最大的分布是奖励的指数函数：
#
# $$P(\tau \mid \mathbf{w}) =
# \frac{\exp\!\big(\mathbf{w}^\top \Phi(\tau)\big)}{Z(\mathbf{w})},
# \qquad Z(\mathbf{w}) = \sum_{\tau' \in \mathcal{T}}
# \exp\!\big(\mathbf{w}^\top \Phi(\tau')\big)$$
#
# 其对数似然的梯度容易解读：专家的平均特征计数，减去当前分布下的期望特征计数。权重沿使专家轨迹相对于 $\mathcal{T}$ 内其他轨迹更可能出现的方向变化。
#
# 难点全在 $Z(\mathbf{w})$。它对环境允许的全部轨迹求和，而连续动作空间中这些轨迹不可数。这里用固定的轨迹集合代替 $\mathcal{T}$，在拟合开始前构造一次，此后不再重建。这样似然是权重的固定函数，梯度上升所攀爬的曲面不会移动。
#
# <a id="reading-the-weights"></a>
#
# ### 解读权重
#
# 正权重表示特征越大，专家轨迹得到的分数越高；负权重表示相反关系。这一解读不能推出两件事：除非各特征的尺度相同，否则不能跨特征直接比较权重；较大权重只说明该特征与示范行为相关，不代表示范者真的偏好它。第 6 节将再次说明为什么这一区别在这里至关重要。


# %%
def extract_features(state: np.ndarray, action: float) -> np.ndarray:
    # 中文说明
    # 提取用于奖励线性参数化的特征。
    #
    # 为刻画执行问题而设计的特征：
    # - inventory_remaining：惩罚持有未售头寸
    # - time_pressure：期限临近时的紧迫程度
    # - spread_cost：按当前价差交易的成本
    # - depth_quality：在流动性充足时交易的好处
    # - action_pace：相对于参考计划的归一化执行速度
    # - action_inventory_interaction：库存较多时加大成交量
    #
    # 状态：[inventory_ratio, time_ratio, spread, depth, volatility, regime]
    """
    Extract features for linear reward parameterization.

    Features designed to capture execution concerns:
    - inventory_remaining: penalize holding inventory
    - time_pressure: urgency near deadline
    - spread_cost: cost of trading at current spread
    - depth_quality: benefit of trading when liquidity is high
    - action_pace: normalized pace around the reference schedule
    - action_inventory_interaction: trade more when inventory is high

    State: [inventory_ratio, time_ratio, spread, depth, volatility, regime]
    """
    inventory = state[0]
    time_remaining = state[1]
    spread = state[2]
    depth = state[3]
    volatility = state[4]
    regime = state[5]

    # 越接近截止时点，时间压力越大
    time_pressure = 1.0 - time_remaining

    return np.array(
        [
            # 核心执行特征
            inventory,  # 0：剩余库存（希望减少）
            time_pressure * inventory,  # 1：紧迫度与库存的交互项
            spread * action,  # 2：交易的价差成本
            depth * action,  # 3：在深度充足的市场中交易的好处
            action,  # 4：相对于参考执行计划的归一化速度
            # 风险特征
            volatility * inventory,  # 5：波动率敞口
            regime * inventory,  # 6：压力市场状态风险
            # 交互项
            action * inventory,  # 7：库存较多时增加成交量
        ]
    )


# %% [markdown]
# <a id="feature-expectations"></a>
#
# ### 特征期望
#
# 计算所有专家轨迹的特征经验均值，作为容易解读的基准。下文的最大熵拟合使用整条轨迹的累积特征计数，因为似然定义在完整路径上。


# %%
def compute_feature_expectations(trajectories: list, extract_fn) -> np.ndarray:
    # 中文说明
    # 根据轨迹计算经验特征期望。
    """Compute empirical feature expectations from trajectories."""
    feature_sums = None
    n_samples = 0

    for traj in trajectories:
        states = traj["states"]
        actions = traj["actions"]

        for state, action in zip(states, actions, strict=False):
            features = extract_fn(state, action)
            if feature_sums is None:
                feature_sums = np.zeros_like(features)
            feature_sums += features
            n_samples += 1

    return feature_sums / n_samples


# 计算专家特征期望
expert_features = compute_feature_expectations(expert_data["trajectories"], extract_features)
# 显示文字：专家特征期望：
print("Expert Feature Expectations:")
feature_names = [
    "inventory",
    "time_pressure*inv",
    "spread*action",
    "depth*action",
    "action",
    "vol*inventory",
    "regime*inventory",
    "action*inventory",
]
for name, val in zip(feature_names, expert_features, strict=False):
    print(f"  {name:20s}: {val:.4f}")


# %% [markdown]
# <a id="fixed-trajectory-support"></a>
#
# ### 固定轨迹支持集
#
# 精确最大熵逆向强化学习需对每条可行轨迹求和，在这个连续环境中不可直接计算。因此教学实现先构造一个固定的候选集合，包含专家路径以及根据种子生成的五类候选：带噪声的 TWAP、提前集中执行、后段集中执行、对流动性敏感的执行，以及随机执行。固定支持集是关键，这使采样近似的配分函数与似然具有确定性。


# %%
def proposal_action(obs: np.ndarray, env: ExecutionEnv, kind: int, rng) -> float:
    # 中文说明
    # 从五种与权重无关的候选策略之一抽取一个动作。
    """Draw an action from one of five weight-independent proposal policies."""
    twap = twap_policy(obs, env)
    if kind == 0:
        action = twap + 0.08 * rng.standard_normal()
    elif kind == 1:
        action = 0.8 + 0.06 * rng.standard_normal()
    elif kind == 2:
        action = (0.2 if obs[1] > 0.4 else 0.8) + 0.06 * rng.standard_normal()
    elif kind == 3:
        action = 0.25 + 0.5 * np.clip(obs[3], 0.0, 1.0)
    else:
        action = rng.beta(2.0, 2.0)
    return float(np.clip(action, 0.0, 1.0))


# %%
def sample_candidate_trajectory(env: ExecutionEnv, rng) -> dict:
    # 中文说明
    # 从随机选取的候选策略推演一条轨迹。
    """Roll out one trajectory from a randomly chosen proposal policy."""
    kind = int(rng.integers(0, 5))
    obs, _ = env.reset(seed=int(rng.integers(0, 10000)))
    done = False
    traj_states, traj_actions = [], []
    while not done:
        action = proposal_action(obs, env, kind, rng)
        traj_states.append(obs.copy())
        traj_actions.append(action)
        obs, _, terminated, truncated, _ = env.step(np.array([action]))
        done = terminated or truncated
    return {"states": np.array(traj_states), "actions": np.array(traj_actions)}


# %% [markdown]
# 下方每一行是一条完整轨迹的累积特征向量 $\Phi(\tau)$。候选集合仅生成一次，与正在估计的奖励权重一直无关。


# %%
def trajectory_feature_counts(trajectories: list, extract_features_fn) -> np.ndarray:
    # 中文说明
    # 为每条轨迹返回一个累积特征计数向量。
    """Return one cumulative feature-count vector per trajectory."""
    return np.vstack(
        [
            np.sum(
                [
                    extract_features_fn(state, action)
                    for state, action in zip(traj["states"], traj["actions"], strict=False)
                ],
                axis=0,
            )
            for traj in trajectories
        ]
    )


# %% [markdown]
# 候选轨迹用于扩充训练示范，同时保留原有专家轨迹。这样，配分函数的近似支持集既覆盖专家行为附近，也覆盖刻意构造的不同执行计划。


# %%
def build_candidate_bank(
    expert_trajectories: list,
    env: ExecutionEnv,
    n_candidates: int,
    seed: int,
) -> list:
    # 中文说明
    # 将专家路径与一组固定的候选轨迹合并。
    """Combine expert paths with a fixed bank of proposal trajectories."""
    rng = np.random.default_rng(seed)
    proposals = [sample_candidate_trajectory(env, rng) for _ in range(n_candidates)]
    return [*expert_trajectories, *proposals]


# %% [markdown]
# <a id="maxent-likelihood-optimization"></a>
#
# ### 最大熵似然优化
#
# 在固定支持集上，配分函数的对数可以用常规、数值稳定的 log-sum-exp 计算。因此梯度上升确实是在优化轨迹似然，不是把带噪声的贪心特征匹配循环换一个名字。


# %%
def maxent_distribution(
    candidate_features: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    # 中文说明
    # 返回数值稳定的最大熵轨迹概率与对数配分函数值。
    """Return stable MaxEnt probabilities and the log-partition value."""
    logits = candidate_features @ weights
    max_logit = logits.max()
    exponentials = np.exp(logits - max_logit)
    return exponentials / exponentials.sum(), float(max_logit + np.log(exponentials.sum()))


# %% [markdown]
# 对每个轨迹级特征进行标准化可改善数值条件，不会改变固定的候选支持集，也不改变所优化的似然。


# %%
def prepare_maxent_problem(
    expert_trajectories: list,
    candidate_trajectories: list,
    extract_features_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 对轨迹特征计数进行标准化，供最大熵优化使用。
    """Standardize trajectory feature counts for MaxEnt optimization."""
    expert_counts = trajectory_feature_counts(expert_trajectories, extract_features_fn)
    candidate_counts = trajectory_feature_counts(candidate_trajectories, extract_features_fn)
    candidate_std = candidate_counts.std(axis=0)
    feature_scale = np.where(candidate_std > 1e-8, candidate_std, 1.0)
    expert_target = (expert_counts / feature_scale).mean(axis=0)
    return expert_counts, candidate_counts / feature_scale, expert_target, feature_scale


# %% [markdown]
# 正则化目标综合了专家奖励、对数配分函数项，以及优化阶段明确列出的 L2 惩罚。


# %%
def regularized_log_likelihood(
    expert_target: np.ndarray,
    candidate_features: np.ndarray,
    weights: np.ndarray,
    l2_penalty: float,
) -> float:
    # 中文说明
    # 计算基于抽样的平均最大熵目标值。
    """Evaluate the mean sampled MaxEnt objective."""
    _, log_partition = maxent_distribution(candidate_features, weights)
    likelihood = expert_target @ weights - log_partition
    return float(likelihood - 0.5 * l2_penalty * np.dot(weights, weights))


# %% [markdown]
# 优化器先标准化特征计数以改善数值条件，再使用有限支持集上精确的似然梯度更新，最后将系数还原到原特征单位，以便解读。


# %%
def maxent_irl(
    expert_trajectories: list,
    candidate_trajectories: list,
    extract_features_fn,
    n_iterations: int = 100,
    learning_rate: float = 0.05,
    l2_penalty: float = 0.05,
) -> dict:
    # 中文说明
    # 在固定的采样轨迹支持集上拟合线性最大熵奖励。
    """Fit a linear MaxEnt reward on a fixed sampled trajectory support."""
    problem = prepare_maxent_problem(
        expert_trajectories, candidate_trajectories, extract_features_fn
    )
    expert_counts, candidate_scaled, expert_target, feature_scale = problem
    scaled_weights = np.zeros(expert_target.shape[0])
    history = {"weights": [scaled_weights.copy()], "gradient_norm": [], "log_likelihood": []}

    # 显示文字：正在 `{len(candidate_trajectories)}` 条固定轨迹上运行采样最大熵逆向强化学习……
    print(f"Running sampled MaxEnt IRL on {len(candidate_trajectories)} fixed trajectories...")
    for iteration in range(n_iterations):
        probabilities, _ = maxent_distribution(candidate_scaled, scaled_weights)
        model_expectation = probabilities @ candidate_scaled
        gradient = expert_target - model_expectation - l2_penalty * scaled_weights
        step = learning_rate / np.sqrt(1.0 + iteration / 10.0)
        scaled_weights = scaled_weights + step * gradient

        mean_log_likelihood = regularized_log_likelihood(
            expert_target, candidate_scaled, scaled_weights, l2_penalty
        )
        history["weights"].append(scaled_weights.copy())
        history["gradient_norm"].append(np.linalg.norm(gradient))
        history["log_likelihood"].append(float(mean_log_likelihood))
        if (iteration + 1) % 10 == 0 or iteration == 0:
            # 显示文字：第 `{iteration + 1:3d}` 次迭代：对数似然 = `{mean_log_likelihood:.4f}`
            print(f"  Iteration {iteration + 1:3d}: log likelihood = {mean_log_likelihood:.4f}")

    return {
        "weights": scaled_weights / feature_scale,
        "history": history,
        "expert_features": expert_counts.mean(axis=0),
        "candidate_count": len(candidate_trajectories),
        "feature_scale": feature_scale,
    }


# %%
# 仅使用训练轨迹以及固定的候选集合拟合奖励权重。
candidate_trajectories = build_candidate_bank(
    expert_trajectories=train_trajectories,
    env=env,
    n_candidates=N_CANDIDATE_TRAJECTORIES,
    seed=SEED + 10_000,
)
irl_result = maxent_irl(
    expert_trajectories=train_trajectories,
    candidate_trajectories=candidate_trajectories,
    extract_features_fn=extract_features,
    n_iterations=IRL_ITERATIONS,
    learning_rate=0.05,
    l2_penalty=MAXENT_L2,
)

# %% [markdown]
# <a id="feature-expectation-matching-baseline"></a>
#
# ### 特征期望匹配基准
#
# 对照方法采用同样的更新方向 $\mu_E-\mu_{\pi_k}$，但是策略期望通过当前权重下新生成的带噪声贪心轨迹来估计。它既没有配分函数，也没有轨迹似然目标，因此属于特征期望匹配，不能称为最大熵逆向强化学习。


# %%
def best_greedy_action(obs: np.ndarray, weights: np.ndarray, extract_features_fn) -> float:
    # 中文说明
    # 在 [0.01, 1.0] 内使当前线性奖励最大的动作。
    """Action in [0.01, 1.0] that maximizes the current linear reward."""
    action_grid = np.linspace(0.01, 1.0, 20)
    rewards = [np.dot(weights, extract_features_fn(obs, action)) for action in action_grid]
    return float(action_grid[int(np.argmax(rewards))])


# %% [markdown]
# 新推演的轨迹依赖于当前奖励权重，正是这一点使迭代策略匹配与上面的固定最大熵支持集区别开来。


# %%
def sample_feature_matching_trajectory(
    env: ExecutionEnv,
    weights: np.ndarray,
    extract_features_fn,
    rng,
) -> dict:
    # 中文说明
    # 按带噪声的贪心策略推演一个回合。
    """Roll out one episode under a noisy greedy policy."""
    obs, _ = env.reset(seed=int(rng.integers(0, 10000)))
    done = False
    traj_states, traj_actions = [], []
    while not done:
        greedy = best_greedy_action(obs, weights, extract_features_fn)
        action = float(np.clip(greedy + 0.1 * rng.standard_normal(), 0.01, 1.0))
        traj_states.append(obs.copy())
        traj_actions.append(action)
        obs, _, terminated, truncated, _ = env.step(np.array([action]))
        done = terminated or truncated
    return {"states": np.array(traj_states), "actions": np.array(traj_actions)}


# %%
def feature_expectation_irl(
    expert_trajectories: list,
    env: ExecutionEnv,
    extract_features_fn,
    n_iterations: int = 50,
    learning_rate: float = 0.2,
    n_sample_trajectories: int = 50,
    seed: int = 42,
) -> dict:
    # 中文说明
    # 使用带噪声的贪心策略轨迹，匹配专家特征期望。
    """Match expert feature expectations with noisy-greedy policy rollouts."""
    rng = np.random.default_rng(seed)
    expert_features = compute_feature_expectations(expert_trajectories, extract_features_fn)
    weights = np.zeros(len(expert_features))
    history = {"weights": [weights.copy()], "gradient_norm": []}

    # 显示文字：正在运行特征期望匹配……
    print("Running feature-expectation matching...")
    for iteration in range(n_iterations):
        sampled = [
            sample_feature_matching_trajectory(env, weights, extract_features_fn, rng)
            for _ in range(n_sample_trajectories)
        ]
        policy_features = compute_feature_expectations(sampled, extract_features_fn)
        gradient = expert_features - policy_features
        weights = weights + learning_rate * gradient
        history["weights"].append(weights.copy())
        history["gradient_norm"].append(float(np.linalg.norm(gradient)))
        if (iteration + 1) % 10 == 0 or iteration == 0:
            # 显示文字：第 `{iteration + 1:3d}` 次迭代：特征差距 = `{history['gradient_norm'][-1]:.4f}`
            print(
                f"  Iteration {iteration + 1:3d}: "
                f"feature mismatch = {history['gradient_norm'][-1]:.4f}"
            )

    return {"weights": weights, "history": history, "expert_features": expert_features}


# %%
feature_match_result = feature_expectation_irl(
    expert_trajectories=train_trajectories,
    env=env,
    extract_features_fn=extract_features,
    n_iterations=FEATURE_MATCH_ITERATIONS,
    learning_rate=0.2,
    n_sample_trajectories=N_FEATURE_MATCH_TRAJECTORIES,
    seed=SEED + 20_000,
)

# %% [markdown]
# <a id="4-the-two-inferred-rewards"></a>
#
# ## 4. 两种方法推断出的奖励
#
# 两种方法采用同样的线性特征和训练示范。但目标不同，恢复的系数不必相同，尤其是在特征之间的相关性使奖励无法唯一识别时。

# %%
maxent_weights = irl_result["weights"]
feature_match_weights = feature_match_result["weights"]
maxent_sorted = sorted(
    zip(feature_names, maxent_weights, strict=False), key=lambda x: abs(x[1]), reverse=True
)
feature_match_sorted = sorted(
    zip(feature_names, feature_match_weights, strict=False),
    key=lambda x: abs(x[1]),
    reverse=True,
)
weights_table = pl.DataFrame(
    {
        "feature": feature_names,
        "sampled_maxent": [round(float(weight), 4) for weight in maxent_weights],
        "feature_matching": [round(float(weight), 4) for weight in feature_match_weights],
    }
)
weights_table

# %% [markdown]
# 这些权重用于说明问题，**无法唯一识别**交易者偏好的结构参数。最大熵提高有限候选集合内示范的似然，特征匹配则试图缩小基于推演的矩差。任一种方法中的大系数都表示与专家行为关联，不一定意味着确定性的 TWAP 规则实际使用了该特征。

# %%
# 绘制奖励权重的演变
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Sampled MaxEnt Log Likelihood", "Reward Weights by Method"),
)

# 似然曲线
fig.add_trace(
    go.Scatter(
        y=irl_result["history"]["log_likelihood"],
        mode="lines",
        name="Mean Log Likelihood",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)

_ = fig.add_trace(
    go.Bar(
        x=feature_names,
        y=maxent_weights,
        marker_color=COLORS["blue"],
        name="Sampled MaxEnt",
    ),
    row=1,
    col=2,
)
_ = fig.add_trace(
    go.Bar(
        x=feature_names,
        y=feature_match_weights,
        marker_color=COLORS["amber"],
        name="Feature Matching",
    ),
    row=1,
    col=2,
)

# %%
# 显示文字：最大熵似然与各方法返回的权重
fig.update_layout(
    title="Maximum-entropy likelihood, and the weights each method returned",
    showlegend=True,
    height=400,
    barmode="overlay",
    margin=dict(b=120),
)
fig.update_xaxes(title_text="Iteration", row=1, col=1)
fig.update_xaxes(title_text="Feature", tickangle=35, row=1, col=2)
# 显示文字：平均对数似然
fig.update_yaxes(title_text="Mean Log Likelihood", row=1, col=1)
# 显示文字：权重
fig.update_yaxes(title_text="Weight", row=1, col=2)

# 显示文字：左图展示最大熵对数似然随迭代次数的变化。右图叠加柱形，分别给出两种方法对八个奖励特征推断的权重。
show_plotly_with_alt(
    fig,
    "Two panels. Left: the maximum-entropy log likelihood against iteration number. Right: overlaid bars giving each method's inferred weight on each of the eight reward features.",
)

# %% [markdown]
# <a id="5-what-the-inferred-rewards-imply-as-policies"></a>
#
# ## 5. 推断奖励对应哪些策略？
#
# 为了避免再求解完整的动态规划，最大熵方法采用单步玻尔兹曼诊断策略；特征匹配则使用其带噪声的贪心策略，并在评估时关闭噪声。这些映射只用于诊断，不能声称任一程序恢复了精确的软最优策略。


# %%
def reward_from_weights(state: np.ndarray, action: float, weights: np.ndarray) -> float:
    # 中文说明
    # 使用学到的权重计算奖励。
    """Compute reward using learned weights."""
    features = extract_features(state, action)
    return np.dot(weights, features)


# %% [markdown]
# <a id="irl-derived-policy-evaluation"></a>
#
# ### 评估由逆向强化学习奖励导出的策略
#
# 将两种推断奖励分别映射为动作，在相同的评估种子上，与专家及行为克隆策略进行比较。

# %% [markdown]
# 最大熵拟合得到的是奖励而非策略：它定义的是完整轨迹上的分布。要据此得到某个状态的动作，应求解奖励所定义的控制问题。下方的诊断单独使用一种开销较小的办法：在当前状态下用推断奖励为一组网格动作打分，按这里另行选择的温度（并非从拟合中继承）进行 softmax，再取动作期望。温度较低，选择集中于得分最高的动作；温度较高，选择更为分散。下文展示的是奖励在每个单步局部偏好什么。


# %%
def inferred_boltzmann_action(
    obs: np.ndarray,
    weights: np.ndarray,
    temperature: float = 0.2,
) -> float:
    # 中文说明
    # 返回局部玻尔兹曼分布下的动作期望。
    """Return the expected action under a local Boltzmann distribution."""
    action_grid = np.linspace(0.01, 1.0, 20)
    scores = np.array([reward_from_weights(obs, action, weights) for action in action_grid])
    shifted = (scores - scores.max()) / temperature
    probabilities = np.exp(shifted) / np.exp(shifted).sum()
    return float(probabilities @ action_grid)


# %%
def evaluate_reward_policy(
    weights: np.ndarray,
    action_fn,
    env: ExecutionEnv,
    episode_seeds: list[int],
) -> dict:
    # 中文说明
    # 在所有共同评估种子上运行一种由奖励导出的策略。
    """Run one reward-derived policy over the common evaluation seeds."""
    return evaluate_policy(lambda obs: action_fn(obs, weights), env, episode_seeds)


# %%
# 评估两种由奖励导出的策略。
maxent_policy_results = evaluate_reward_policy(
    maxent_weights,
    inferred_boltzmann_action,
    env,
    evaluation_seeds,
)
feature_match_policy_results = evaluate_reward_policy(
    feature_match_weights,
    lambda obs, weights: best_greedy_action(obs, weights, extract_features),
    env,
    evaluation_seeds,
)

shortfall_by_policy = {
    "Expert (TWAP)": expert_results,
    "BC linear": bc_linear_results,
    "BC neural net": bc_nn_results,
    "MaxEnt-derived": maxent_policy_results,
    "Feature-match-derived": feature_match_policy_results,
}
pl.DataFrame(
    [
        {
            "Policy": name,
            "Mean shortfall (bps)": round(float(shortfall_bps(result).mean()), 2),
            "Std across episodes (bps)": round(float(shortfall_bps(result).std()), 2),
            "Paired gap to expert (bps)": round(
                float((shortfall_bps(result) - shortfall_bps(expert_results)).mean()), 2
            ),
        }
        for name, result in shortfall_by_policy.items()
    ]
)

# %% [markdown]
# <a id="the-actions-each-reward-implies"></a>
#
# ### 各奖励偏好的动作
#
# 使用分组柱而非叠加柱，因为专家的动作分布高度集中。如果叠加，只要两种推断策略与专家有重合，就会被专家的柱子遮住。

# %%
maxent_actions = np.concatenate(maxent_policy_results["action_histories"])
feature_match_actions = np.concatenate(feature_match_policy_results["action_histories"])
expert_actions = np.concatenate(expert_results["action_histories"])
bin_edges = np.linspace(0.0, 1.0, 21)

# %%
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=expert_actions,
        name="Expert (TWAP)",
        marker_color=COLORS["blue"],
        xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_edges[1] - bin_edges[0]),
        histnorm="probability density",
    )
)
fig.add_trace(
    go.Histogram(
        x=maxent_actions,
        name="MaxEnt-derived",
        marker_color=COLORS["amber"],
        xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_edges[1] - bin_edges[0]),
        histnorm="probability density",
    )
)
fig.add_trace(
    go.Histogram(
        x=feature_match_actions,
        name="Feature-match-derived",
        marker_color=COLORS["slate"],
        xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_edges[1] - bin_edges[0]),
        histnorm="probability density",
    )
)

# 显示文字：专家与两种推断奖励策略各自采用的速度动作
# 显示文字：归一化速度动作（0.5 = 参考计划）
# 显示文字：概率密度
fig.update_layout(
    title="Pacing actions taken by the expert and by each inferred reward",
    xaxis_title="Normalized pace action (0.5 = reference schedule)",
    yaxis_title="Probability density",
    barmode="group",
    height=400,
)
fig.update_xaxes(range=[0.0, 1.0])

# 显示文字：将专家和两种奖励导出策略所选的速度动作绘为分组的归一化直方图，速度动作范围为零至一。
show_plotly_with_alt(
    fig,
    "Grouped, normalised histograms of the pacing actions taken by the expert and by each of the two reward-derived policies, over the pace range from zero to one.",
)

# %% [markdown]
# <a id="cost-of-every-policy-on-the-same-episodes"></a>
#
# ### 所有策略在相同回合中的成本
#
# 上表给出各策略成本的均值与离散度，下图展示完整分布，供判断两个均值究竟相距多远。

# %%
fig = go.Figure()
for name, result in shortfall_by_policy.items():
    fig.add_trace(
        go.Box(
            y=shortfall_bps(result),
            name=name,
            boxmean=True,
            marker_color=COLORS["blue"] if name == "Expert (TWAP)" else COLORS["neutral"],
            showlegend=False,
        )
    )
# 显示文字：逐回合实施差额，全部策略使用相同种子
# 显示文字：实施差额（占到达时名义金额的基点数）
fig.update_layout(
    title="Implementation shortfall per episode, all policies on the same seeds",
    xaxis_title="Policy",
    yaxis_title="Implementation shortfall (bps of arrival notional)",
    height=440,
)
# 显示文字：每种策略一个箱线图，展示以基点计的逐回合实施差额，专家策略颜色深于四种拟合策略。
show_plotly_with_alt(
    fig,
    "A box per policy over the per-episode implementation shortfall in basis points, the expert drawn darker than the four fitted policies.",
)

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 要点回顾
#
# <a id="the-three-methods-side-by-side"></a>
#
# ### 三种方法并列比较
#
# | | 行为克隆 | 特征匹配 | 采样最大熵 |
# |---|---|---|---|
# | **拟合对象** | 策略 $\pi(a \mid s)$ | 奖励 $R(s,a)$ | 奖励 $R(s,a)$ |
# | **拟合方式** | 监督回归 | 匹配推演轨迹的特征均值 | 最大化轨迹似然 |
# | **归一化** | 无 | 无 | 在固定轨迹集合上计算配分函数 |
# | **回答的问题** | 专家做了什么 | 专家动作与哪些特征共同变化 | 专家动作与哪些特征共同变化 |
# | **可能的失败方式** | 策略自行与环境交互后，误差逐步累积 | 迭代可能循环，没有一个目标函数在迭代中被最小化 | 仅以候选集合近似支持集，且奖励不可唯一识别 |
#
# 值得关注的是中间的特征匹配列。特征匹配按专家轨迹与推演轨迹的特征均值之差更新权重。这个差看似梯度，却没有任何标量目标以它为梯度。因此，迭代可能循环，本例则在迭代预算用尽时停止。最大熵拟合引入配分函数，正是这一步使同样的更新方向成为似然的梯度。代价是该似然只定义在配分函数求和所用的轨迹集合上，并未覆盖环境允许的全部轨迹。

# %% [markdown]
# 比较各策略与专家时，使用逐回合实施差额之差，而不取两个均值之比。这里的平均实施差额很大程度上取决于价格碰巧朝哪个方向变化，因此均值可能很小、标准误却较大，而且可能落在零的任一侧。用它作分母时，比值会随分母噪声波动，难以反映策略差异。
#
# 差值在同一回合内计算，使两种策略面对的市场冲击相匹配。但这并未从结果中完全剔除价格：各策略在不同步骤出售的数量不同，因此差距仍含有按数量差异加权的价格变动，环境中的永久性冲击也取决于各策略实际交易了多少。配对结果衡量的是同一市场上不同执行计划的差距，包含择时与冲击。


# %%
def gap_to_expert(name: str, result: dict) -> str:
    # 中文说明
    # 每行将一种策略与专家比较，按评估种子配对。
    """One line comparing a policy with the expert, paired by evaluation seed."""
    difference = shortfall_bps(result) - shortfall_bps(expert_results)
    standard_error = float(difference.std(ddof=1) / np.sqrt(difference.size))
    return (
        f"- **{name}**: {difference.mean():+.2f} bps per episode against the expert, where a "
        f"positive number is the more expensive policy. Standard error {standard_error:.2f}, so "
        f"a gap of {abs(difference.mean()) / standard_error:.1f} standard errors."
    )


gap_lines = "\n".join(
    gap_to_expert(name, result)
    for name, result in [
        ("BC linear", bc_linear_results),
        ("BC neural net", bc_nn_results),
        ("MaxEnt-derived", maxent_policy_results),
        ("Feature-match-derived", feature_match_policy_results),
    ]
)
maxent_top_feature, maxent_top_weight = maxent_sorted[0]
feature_top_feature, feature_top_weight = feature_match_sorted[0]
display(
    Markdown(f"""
**Every fitted policy lands within a couple of standard errors of the expert on cost.** Against
it, on {N_EVALUATION_EPISODES} paired episodes:

{gap_lines}

That is a comparison of costs and nothing more. In particular it does not show that the clones
stayed inside the states the demonstrations covered. A clone that predicts a slightly different
pace trades a slightly different quantity, which moves the inventory its next observation
reports, so it can leave the demonstrated distribution however small the cost gap turns out to
be; showing that it did not would take a measurement of state coverage, and this notebook does
not make one. What can be said about the demonstrator is that it is nearly constant - the
reference pace at every step, the conversion's maximum on the last - which leaves a clone
little to get wrong and these columns little to separate.

**An inferred reward is a statement about covariance, not about preference.** The
maximum-entropy fit puts its largest coefficient on **{maxent_top_feature}**
({maxent_top_weight:+.3f}) and feature matching on **{feature_top_feature}**
({feature_top_weight:+.3f}), from the same demonstrations, under the same features, describing
the same behaviour. Two objectives disagreeing about which feature carries the explanation is
the normal case for a linear reward over correlated features, and it is what
non-identifiability looks like in practice. The test worth applying to any such weight is
whether the demonstrator could have read the feature at all: TWAP reads neither the depth nor
the volatility the observation reports, so a large weight on either would have been a
correlate rather than a preference.

**Check what an optimiser is descending before reading its stopping point.** The
maximum-entropy log likelihood moves from {irl_result["history"]["log_likelihood"][0]:.3f} to
{irl_result["history"]["log_likelihood"][-1]:.3f} over its iterations, which is a number that
means something because there is an objective. Feature matching ends with a residual moment gap
of {feature_match_result["history"]["gradient_norm"][-1]:.3f}, which is not a value it was
minimising, and a smaller one would not have meant a better fit.

**Matching a cost is not recovering a policy.** Both reward-derived policies sit close to the
expert on cost, which here is a low bar: an episode's shortfall is mostly what the price did
over it, and any schedule that trades steadily pays a similar amount. Whether either recovered
the expert's *behaviour* is the action-distribution figure in section 5, not the cost column,
and the two rewards behind those policies disagree about which feature explains the
demonstrations at all.

### Known limitations

- Exact maximum-entropy inference normalises over every trajectory the environment admits. This
  implementation normalises over {N_CANDIDATE_TRAJECTORIES} proposals plus the training
  demonstrations, so the likelihood is over that bank. Widening the bank changes the estimate.
- The reward is linear in eight hand-chosen features. A reward the expert actually optimises but
  that is not in that span cannot be recovered, and several of the eight are strongly correlated
  along the expert's own paths, so the coefficients are not separately identified.
- The diagnostic policies are one-step mappings from the inferred reward, not solutions of the
  control problem it defines. They say what the reward prefers locally, not what an agent
  trained on it would do.
- One demonstrator, one environment, one seed. The comparison between the two inference
  procedures is an illustration of how they differ, not a measurement of which recovers more.
- Absolute shortfall over these episodes is dominated by the realised price path rather than by
  the schedule. Only the paired differences above are informative about the policies; the level
  is not.

**Next**: `07_backtest_with_impact` leaves inference aside and asks what market impact does to a
strategy's reported performance when the backtest stops assuming fills are free.
""")
)
