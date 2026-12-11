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
# <a id="reinforcement-learning-for-crypto-execution"></a>
#
# # 用强化学习执行加密资产交易
#
# **第 21 章：用强化学习执行交易与对冲风险**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 前面的执行笔记本在模拟器中训练智能体。这次把模拟价格路径换成某永续期货交易场所记录的小时行情，结果所支持的结论也随之改变。价格是真实的，因此智能体面对的是历史上真正出现过的波动和流动性。但订单成交仍由模型产生，无法用来证明某笔真实订单原本需要支付多少费用。
#
# 历史数据提供了一组原本需要在模拟器中人为构造的状态变量：永续期货与现货的基差、距离下次资金费结算的小时数，以及上一个小时实际发生的成交量。策略可以根据三者作出决策，文末将通过诊断检视它是否确实这样做。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 构建小时级执行面板，确保决策用到的行情特征只取自决策时已经结束的行情柱，并指出哪一列若不加滞后就会引入信息泄漏。
# - 解释永续期货相对现货的溢价指数和每八小时一次的资金费结算，并说明二者为何都可能改变卖方期望的交易时机。
# - 按日期拆分价格历史，使训练回合与报告回合不可能重叠，并实际核查拆分边界。
# - 在相同的时间窗口内，使用配对差值及其标准误比较学习策略、固定执行计划和基于规则的计划。
# - 正确解读强制清仓发生率，说明它统计了什么、遗漏了什么，以及应同时查看哪一列。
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
# - `02_optimal_execution_ppo` 涵盖实施差额、控制交易速度的动作和 Almgren–Chriss 基准。
# - 永续期货小时行情和溢价指数，分别通过 `data.load_crypto_perps` 与 `data.load_crypto_premium` 读取。
# - `crypto_execution_env.CryptoExecutionEnv` 是回放这些行情的环境。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
# 中文说明
# 用强化学习执行加密资产交易：在历史永续期货行情上学习逐小时执行计划。
"""RL for crypto execution - a learned hourly schedule on recorded perpetual-futures bars."""

import warnings
from datetime import UTC, datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# 每次构建环境，这些依赖都会重复发出弃用提示，与本次运行无关。收敛、溢出和无效值警告仍会显示，因为它们指出可能影响结果的情况。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="stable_baselines3")
warnings.filterwarnings("ignore", category=UserWarning, module="stable_baselines3")

from crypto_execution_env import CryptoExecutionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from data import load_crypto_perps, load_crypto_premium
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SYMBOL = "BTCUSDT"  # 订单实际交易的唯一合约品种
START_DATE = "2022-01-01"
END_DATE = "2024-12-01"
EVAL_START_DATE = "2024-01-01"  # 所有报告回合均从此日期起或之后开始
TOTAL_SHARES = 100.0  # 母单规模，单位为合约张数
EXECUTION_HORIZON = 24  # 用于完成订单的逐小时步数
TOTAL_TIMESTEPS = 200_000  # PPO 在训练中可使用的环境步数
EVAL_EPISODES = 200  # 用于给每种策略评分的 24 小时窗口数
EVAL_SEED_BASE = 1000  # 第一个评估种子，其余种子取后续连续整数
RISK_AVERSION = 1e-4  # 单位价格方差下持有未售头寸的惩罚权重
SCHEDULE_PENALTY = 5e-4  # 偏离匀速参考计划的惩罚权重
FUNDING_INTERVAL_HOURS = 8  # 该交易场所的资金费结算周期
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 这些设置决定什么
#
# 订单规模与执行期限共同决定执行难度。把一百张合约分散在二十四小时中，平均约每小时四张，而每小时的市场成交量可达数千张，因此只有在流动性格外薄弱的小时，环境的参与率上限才会约束执行。这是刻意选择的情景，让练习聚焦于*何时*交易，而非订单能否全部容纳。后一个问题由 `07_backtest_with_impact` 讨论。

# %%
display(
    Markdown(f"""
- **Order**: {TOTAL_SHARES:,.0f} contracts of `{SYMBOL}`, over {EXECUTION_HORIZON} hourly steps,
  or about {TOTAL_SHARES / EXECUTION_HORIZON:.1f} contracts an hour at an even pace.
- **History**: {START_DATE} to {END_DATE}. Episodes used for learning start before
  {EVAL_START_DATE}; every reported episode starts on or after it.
- **Learning budget**: {TOTAL_TIMESTEPS:,} environment steps, about
  {TOTAL_TIMESTEPS / EXECUTION_HORIZON:,.0f} complete executions of experience.
- **Evaluation**: {EVAL_EPISODES} windows on seeds {EVAL_SEED_BASE} to
  {EVAL_SEED_BASE + EVAL_EPISODES - 1}. A seed fixes the window, and every strategy is run
  on every seed, so the comparison is paired window by window.
- **Reward weights**: inventory risk at {RISK_AVERSION:.0e} and schedule deviation at
  {SCHEDULE_PENALTY:.0e}, on a reward otherwise equal to the negative shortfall in basis
  points.
""")
)

# %% [markdown]
# <a id="1-two-things-a-perpetual-futures-market-has-that-an-equity-market-does-not"></a>
#
# ## 1. 永续期货市场区别于股票市场的两个特征
#
# **永续期货**没有到期日，没有到期机制迫使其价格向现货价格收敛。为使两者保持贴近，交易场所安排多空双方定期进行一笔称为**资金费**的现金支付。本例中的交易场所每八小时结算一次，结算时刻为 UTC 00:00、08:00 和 16:00。
#
# **溢价指数**是交易场所衡量永续期货成交价偏离现货价格程度的指标，偏离幅度用价格的比例表示。资金费根据该指数计算。溢价为正表示永续期货相对现货偏贵，多头向空头支付资金费。交易员此时卖出，面对的是一个持有多头头寸需要付费的市场。
#
# 这两个因素都会影响执行计划。卖方可能更愿意在溢价较高时交易。临近资金费结算时，市场参与者会调整头寸，订单流往往集中在这段时间，从而改变这些时段可用的流动性。两者都不是价格方向信号，本笔记本也没有作此声称。它们是策略决策时可以参考的状态变量。

# %% [markdown]
# <a id="2-build-the-execution-panel"></a>
#
# ## 2. 构建执行面板
#
# 小时行情与溢价指数的时钟不同：行情每小时一根，溢价指数每八小时发布一次。合并时，将最近已经公布的溢价值向前填充到各个小时，这符合当时交易员能够获得的信息。

# %%
ohlcv = load_crypto_perps(
    frequency="1h", symbols=[SYMBOL], start_date=START_DATE, end_date=END_DATE
).sort("timestamp")
premium = load_crypto_premium(symbols=[SYMBOL], start_date=START_DATE, end_date=END_DATE).sort(
    "timestamp"
)

# 显示文字：`{SYMBOL}`：`{ohlcv.height:,}` 根小时行情柱，`{premium.height:,}` 个溢价指数观测
print(f"{SYMBOL}: {ohlcv.height:,} hourly bars, {premium.height:,} premium-index observations")

# %%
panel = ohlcv.join_asof(
    premium.select("timestamp", "symbol", "premium_index_close"),
    on="timestamp",
    by="symbol",
    strategy="backward",
    check_sortedness=False,
)

# %% [markdown]
# <a id="every-feature-is-lagged-to-what-a-decision-could-have-known"></a>
#
# ### 将各项特征滞后至决策时实际可知的时点
#
# 在第 $t$ 个小时开始时作出的决策可以使用该小时开盘价，因为此时正按附近的价格交易；也可以使用日历信息，因为看时钟无须行情数据。其余输入均须取自当时已结束的行情柱。因此收益率、滚动波动率、成交量和溢价指数在进入面板前都滞后一小时。
#
# 这四列中，成交量最为关键。环境以成交量为参照计算市场冲击，而所用的是前一小时的成交量，因为这是交易员在新一小时开始决策时所见的最新完整数值。依据这一列选择执行时点，用的是已经发生的流动性，这才是交易员当时真正能作出的选择。

# %%
panel = (
    panel.with_columns(
        pl.col("close").pct_change().shift(1).alias("return_1h"),
        pl.col("close").pct_change().rolling_std(24).shift(1).alias("volatility_24h"),
        pl.col("volume").shift(1).alias("observed_volume"),
        pl.col("volume").rolling_mean(24).shift(1).alias("avg_volume_24h"),
        pl.col("premium_index_close").shift(1),
        pl.col("timestamp").dt.hour().alias("hour"),
        (
            (FUNDING_INTERVAL_HOURS - (pl.col("timestamp").dt.hour() % FUNDING_INTERVAL_HOURS))
            % FUNDING_INTERVAL_HOURS
        ).alias("hours_to_funding"),
    )
    .drop_nulls()
    .sort("timestamp")
)

# %% [markdown]
# <a id="split-by-date-then-check-the-split"></a>
#
# ### 按日期拆分，再检验边界
#
# 从 `EVAL_START_DATE` 之前的行情中抽取训练回合，从该日及以后的行情中抽取报告回合。下方断言实际核查这一点；只用文字宣称已拆分，不能证明拆分确已正确执行。

# %%
eval_start_ts = pl.lit(datetime.fromisoformat(EVAL_START_DATE).replace(tzinfo=UTC)).cast(
    panel["timestamp"].dtype
)
train_data = panel.filter(pl.col("timestamp") < eval_start_ts)
evaluation_data = panel.filter(pl.col("timestamp") >= eval_start_ts)
assert train_data["timestamp"].max() < evaluation_data["timestamp"].min()

# 显示文字：面板共 **`{panel.height:,}`** 行小时数据，覆盖 `{panel['timestamp'].min():%Y-%m-%d}` 至 `{panel['timestamp'].max():%Y-%m-%d}`。
#
# - 训练集行情柱 **`{train_data.height:,}`** 根，截止于 `{train_data['timestamp'].max():%Y-%m-%d %H:%M}`。
# - 评估集行情柱 **`{evaluation_data.height:,}`** 根，起始于 `{evaluation_data['timestamp'].min():%Y-%m-%d %H:%M}`。每个回合从中抽取一个 `{EXECUTION_HORIZON}` 小时窗口，因此共有 `{evaluation_data.height - EXECUTION_HORIZON + 1:,}` 个不同窗口可选。
display(
    Markdown(f"""
Panel: **{panel.height:,}** hourly rows, {panel["timestamp"].min():%Y-%m-%d} to
{panel["timestamp"].max():%Y-%m-%d}.

- Training bars: **{train_data.height:,}**, ending {train_data["timestamp"].max():%Y-%m-%d %H:%M}.
- Evaluation bars: **{evaluation_data.height:,}**, starting
  {evaluation_data["timestamp"].min():%Y-%m-%d %H:%M}. An episode is a
  {EXECUTION_HORIZON}-hour window drawn from these, so there are
  {evaluation_data.height - EXECUTION_HORIZON + 1:,} distinct windows to draw from.
""")
)

# %% [markdown]
# <a id="the-history-the-agent-trades-in"></a>
#
# ### 智能体交易时面对的历史
#
# 下图给出整个面板的价格、溢价指数和小时成交量，并标出训练行情与评估行情的分界线。评估年份并非样本中特别平静的一段，解读该年份的任何结果之前，都值得先确认这一点。

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Open price", "Premium index (basis points)", "Hourly volume"],
    vertical_spacing=0.08,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["open"],
        line=dict(color=COLORS["blue"], width=1),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["premium_index_close"] * 10_000,
        line=dict(color=COLORS["copper"], width=1),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["observed_volume"],
        line=dict(color=COLORS["amber"], width=1),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=2, col=1)
for row in (1, 2, 3):
    fig.add_vline(
        x=evaluation_data["timestamp"].min(),
        line=dict(color=COLORS["neutral"], width=1.5, dash="dash"),
        row=row,
        col=1,
    )
# 显示文字：价格（USDT）
fig.update_yaxes(title_text="Price (USDT)", row=1, col=1)
# 显示文字：溢价（基点）
fig.update_yaxes(title_text="Premium (bps)", row=2, col=1)
fig.update_yaxes(title_text="Contracts", row=3, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=3, col=1)
fig.update_layout(
    title=(
        f"{SYMBOL} hourly bars over the panel"
        "<br><sup>Dashed line: the boundary between the training bars and the evaluation "
        "bars</sup>"
    ),
    height=760,
)
# 显示文字：三张纵向排列的图覆盖完整小时面板，垂直虚线标出训练与评估行情的边界。图中依次展示开盘价、围绕零点状线变化的溢价指数（基点）以及小时成交量。
show_plotly_with_alt(
    fig,
    "Three stacked panels over the whole hourly panel, with a dashed vertical line at the boundary between the training bars and the evaluation bars: the open price, the premium index in basis points around a dotted zero line, and hourly traded volume.",
)

# %% [markdown]
# <a id="3-the-environment"></a>
#
# ## 3. 执行环境
#
# `CryptoExecutionEnv` 回放面板中的一个窗口。`reset` 通过自身的随机数生成器抽取起始小时，因此种子能确定窗口；同一种子下的所有策略都交易同样的二十四小时。
#
# 观测由七个数值组成：
#
# | 特征 | 含义 |
# |---|---|
# | `inventory_ratio` | 母单尚未卖出的比例 |
# | `time_ratio` | 执行时间剩余比例 |
# | `volatility` | 截至前一根行情柱，收益率的 24 小时滚动波动率 |
# | `premium_index` | 最近发布的永续期货相对现货的溢价 |
# | `volume_ratio` | 前一小时成交量与其 24 小时均值之比 |
# | `hour_of_day` | UTC 小时 |
# | `hours_to_funding` | 距离下一次资金费结算的小时数 |
#
# 动作是 $[0, 1]$ 内的一个数值，将匀速参考数量调整为其一半至一点五倍之间，同时不超过前一小时成交量的十分之一。冲击是参与率的平方根项与线性项之和，因此在同一小时增加交易的边际成本会上升，但不会无限上升。
#
# <a id="what-happens-when-a-policy-runs-out-of-horizon"></a>
#
# ### 策略用尽执行时间会怎样？
#
# 最后一个小时的策略自主成交仍受参与率上限约束。届时未卖出的部分会在同一根行情柱上另外强制平仓，按强制平仓和策略自主成交的合计参与率计算冲击，因而将一笔交易拆成这两部分的总成本与一次卖出相同。每个出现这种情况的回合均记为一次**强制清仓**。

# %% [markdown]
# <a id="4-two-schedules-to-compare-against"></a>
#
# ## 4. 用作对照的两种计划
#
# **TWAP** 每小时卖出同样数量，不对市场状态作调整。**考虑资金费的规则**从同一匀速进度出发，当溢价较高或距结算不超过两小时时加速，相当于将希望智能体学到的行为直接写成规则。两个基准使比较含义明确：与 TWAP 的差距衡量参考状态调整策略有何价值，与手工规则的差距衡量通过学习得出调整方式相对直接编写规则又能带来多少价值。


# %%
def summarize_execution(env: CryptoExecutionEnv) -> dict:
    # 中文说明
    # 返回单个完整回合的实施差额（基点）与执行历史。
    """Shortfall of a completed episode in basis points, plus its execution history."""
    return {
        "shortfall_bps": env.total_cost / (env.arrival_price * env.total_shares) * 10_000,
        "forced_liquidation": any(h["forced_liquidation"] for h in env.execution_history),
        "history": env.execution_history,
    }


def twap_execution(env: CryptoExecutionEnv, reset_seed: int) -> dict:
    # 中文说明
    # 每小时卖出相同数量。
    """Sell an equal quantity every hour."""
    env.reset(seed=reset_seed)
    done = False
    while not done:
        target = (
            env.remaining_shares
            if env.step_idx == env.horizon - 1
            else env.total_shares / env.horizon
        )
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(target))
        done = terminated or truncated
    return summarize_execution(env)


# %%
PREMIUM_SCALE = 0.001  # 交易速度调整达到饱和时的溢价水平
FUNDING_WINDOW_HOURS = 2  # 剩余小时数不超过此值即为“临近资金费结算”
FUNDING_SPEEDUP = 1.25  # 进入该窗口后采用的交易速度乘数


def funding_aware_execution(env: CryptoExecutionEnv, reset_seed: int) -> dict:
    # 中文说明
    # 溢价较高时或临近资金费结算时加快卖出。
    """Sell faster into a rich premium and near a funding settlement."""
    env.reset(seed=reset_seed)
    done = False
    while not done:
        if env.step_idx == env.horizon - 1:
            target = env.remaining_shares
        else:
            market = env.market_state()
            base_rate = env.remaining_shares / max(env.horizon - env.step_idx, 1)
            premium_signal = np.clip(market.premium_index / PREMIUM_SCALE, -1.0, 1.0)
            speedup = FUNDING_SPEEDUP if market.hours_to_funding <= FUNDING_WINDOW_HOURS else 1.0
            target = min(
                base_rate * np.clip(1.0 + 0.5 * premium_signal, 0.5, 1.5) * speedup,
                env.remaining_shares,
            )
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(target))
        done = terminated or truncated
    return summarize_execution(env)


# %% [markdown]
# <a id="5-train-the-ppo-agent"></a>
#
# ## 5. 训练 PPO 智能体
#
# 智能体仅在训练行情上学习。每个回合都从训练行情中随机抽取一个二十四小时窗口，因此在二十万个环境步中会经历大约八千个不同窗口。


# %%
def make_env(seed: int):
    # 中文说明
    # 工厂函数返回在训练行情上运行的执行环境。
    """Factory returning an execution environment over the training bars."""

    def _init():
        return CryptoExecutionEnv(
            market_data=train_data,
            symbol=SYMBOL,
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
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
    n_steps=1024,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.01,
    seed=SEED,
    verbose=0,
    device="cpu",
)

# %%
# 显示文字：正在 `{train_data.height:,}` 根小时行情柱上训练 PPO，共 `{TOTAL_TIMESTEPS:,}` 步……
print(f"Training PPO for {TOTAL_TIMESTEPS:,} steps on {train_data.height:,} hourly bars...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
# 显示文字：训练完成
print("Training complete")


# %%
def ppo_execution(env: CryptoExecutionEnv, reset_seed: int) -> dict:
    # 中文说明
    # 使用已训练策略执行，根据自身观测选择贪心动作。
    """Execute with the trained policy, acting greedily on its own observation."""
    obs, _ = env.reset(seed=reset_seed)
    done = False
    while not done:
        action, _ = model.predict(obs.reshape(1, -1), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(float(np.asarray(action).reshape(-1)[0]))
        done = terminated or truncated
    return summarize_execution(env)


# %% [markdown]
# <a id="6-evaluate-on-the-held-out-year"></a>
#
# ## 6. 在留出年份上评估
#
# 所有策略都在评估行情上使用同一份种子列表，各自新建环境，避免之前的状态传递下来。种子确定二十四小时窗口，因此可以配对比较：同一种子下两种策略的差异来自执行计划，不是因为它们碰巧分到了不同的交易时段。


# %%
def episode_diagnostics(env: CryptoExecutionEnv, result: dict) -> dict:
    # 中文说明
    # 计算每个回合的成本，以及执行期内成交量集中在哪些时点。
    """Cost of one episode, plus where in the horizon its volume sat."""
    history = result["history"]
    quarter_cutoff = max(env.horizon - env.horizon // 4, 0)
    return {
        "shortfall_bps": result["shortfall_bps"],
        "forced_liquidation": result["forced_liquidation"],
        # `shares_sold` 是该行情柱全部卖出的数量，`forced_shares` 则是其中非自愿执行的部分。
        "last_hour_share": float(history[-1]["shares_sold"]) / env.total_shares,
        "forced_share": sum(float(h["forced_shares"]) for h in history) / env.total_shares,
        "final_quarter_share": sum(
            float(h["shares_sold"]) for h in history if int(h["step"]) >= quarter_cutoff
        )
        / env.total_shares,
        "history": history,
    }


def evaluate_strategy(strategy_name: str, strategy_fn) -> tuple[dict, list[dict]]:
    # 中文说明
    # 让一种策略遍历全部评估种子，收集逐回合诊断指标。
    """Run one strategy over every evaluation seed and collect its per-episode diagnostics."""
    diagnostics, all_paths = [], []
    for i in range(EVAL_EPISODES):
        episode_seed = EVAL_SEED_BASE + i
        env = CryptoExecutionEnv(
            market_data=evaluation_data,
            symbol=SYMBOL,
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            risk_aversion=RISK_AVERSION,
            schedule_penalty=SCHEDULE_PENALTY,
            seed=episode_seed,
        )
        diag = episode_diagnostics(env, strategy_fn(env, reset_seed=episode_seed))
        diagnostics.append(diag)
        all_paths.extend(
            {"strategy": strategy_name, "episode_id": i, "episode_seed": episode_seed, **row}
            for row in diag["history"]
        )

    shortfalls = np.array([d["shortfall_bps"] for d in diagnostics])
    summary = {
        "shortfall_bps": shortfalls,
        "mean_bps": float(shortfalls.mean()),
        "std_bps": float(shortfalls.std()),
        "min_bps": float(shortfalls.min()),
        "max_bps": float(shortfalls.max()),
        "forced_liq_rate": 100 * float(np.mean([d["forced_liquidation"] for d in diagnostics])),
        "last_hour_share_pct": 100 * float(np.mean([d["last_hour_share"] for d in diagnostics])),
        "forced_share_pct": 100 * float(np.mean([d["forced_share"] for d in diagnostics])),
        "final_quarter_share_pct": 100
        * float(np.mean([d["final_quarter_share"] for d in diagnostics])),
    }
    return summary, all_paths


# %%
STRATEGIES = {
    "TWAP": twap_execution,
    "Funding-aware": funding_aware_execution,
    "PPO": ppo_execution,
}
COLOR_BY_STRATEGY = {
    "TWAP": COLORS["blue"],
    "Funding-aware": COLORS["amber"],
    "PPO": COLORS["copper"],
}
REFERENCE_STRATEGY = "TWAP"

results, evaluation_paths = {}, []
for name, fn in STRATEGIES.items():
    results[name], strategy_paths = evaluate_strategy(name, fn)
    evaluation_paths.extend(strategy_paths)
    # 显示文字：`{name:15s}`：平均 `{results[name]['mean_bps']:7.2f}` 个基点，标准差 `{results[name]['std_bps']:6.2f}` 个基点，`{results[name]['forced_liq_rate']:5.1f}`% 的回合出现强制清仓
    print(
        f"{name:15s}: {results[name]['mean_bps']:7.2f} bps mean, "
        f"{results[name]['std_bps']:6.2f} bps std, "
        f"forced liquidation in {results[name]['forced_liq_rate']:5.1f}% of episodes"
    )

# %% [markdown]
# <a id="cost-and-how-much-of-the-difference-the-windows-explain"></a>
#
# ### 成本，以及交易窗口能解释多少差异
#
# 在真实价格路径上，实施差额主要取决于窗口内的价格走势。对同一个窗口，三种策略经历的价格走势相同。箱线图展示了各窗口的实施差额有多分散，旁边的配对差值则通过在同一窗口内比较策略，消除了窗口价格走势带来的共同成分。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Per-episode shortfall", f"Paired difference to {REFERENCE_STRATEGY}"),
    horizontal_spacing=0.14,
)
for name, color in COLOR_BY_STRATEGY.items():
    fig.add_trace(
        go.Box(
            y=results[name]["shortfall_bps"],
            name=name,
            marker=dict(color=color),
            boxmean=True,
            showlegend=False,
        ),
        row=1,
        col=1,
    )

paired = {
    name: results[name]["shortfall_bps"] - results[REFERENCE_STRATEGY]["shortfall_bps"]
    for name in STRATEGIES
    if name != REFERENCE_STRATEGY
}
fig.add_trace(
    go.Scatter(
        x=list(paired),
        y=[float(d.mean()) for d in paired.values()],
        error_y=dict(
            type="data",
            array=[float(d.std(ddof=1) / np.sqrt(d.size)) for d in paired.values()],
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
# 显示文字：实施差额（占到达时名义金额的基点数）
fig.update_yaxes(title_text="Shortfall (bps of arrival notional)", row=1, col=1)
# 显示文字：策略减 `{REFERENCE_STRATEGY}`（基点）
fig.update_yaxes(title_text=f"Strategy minus {REFERENCE_STRATEGY} (bps)", row=1, col=2)
# 显示文字：策略
fig.update_xaxes(title_text="Strategy", row=1, col=1)
fig.update_layout(
    title=(
        "Shortfall per episode, and the paired difference to the fixed schedule"
        "<br><sup>Right: mean per-episode difference with one standard error; negative is "
        "cheaper than the reference</sup>"
    ),
    height=460,
)
# 显示文字：左图对每种策略分别绘制箱线图，显示以基点计的逐回合实施差额。右图以标记显示另外两种策略相对于固定计划的平均配对差距，两侧各为一个标准误，虚线标出零。
show_plotly_with_alt(
    fig,
    "Two panels. Left: a box per strategy over the per-episode implementation shortfall in basis points. Right: the mean paired difference to the fixed schedule for the other two strategies, as markers with one standard error either side, against a dashed line at zero.",
)

# %% [markdown]
# <a id="7-the-shape-of-each-schedule"></a>
#
# ## 7. 各执行计划的形状
#
# 在评估回合之间按小时取平均，可以看出各策略如何控制速度。溢价分图只画一条线：既然种子相同，每种策略的溢价路径就完全一致，重复画三次也不会提供额外信息。

# %%
evaluation_df = pl.DataFrame(evaluation_paths).with_columns(
    pl.col("shortfall").cum_sum().over(["strategy", "episode_id"]).alias("cum_shortfall"),
    (pl.col("premium_index") * 10_000).alias("premium_bps"),
)
trajectory_stats = (
    evaluation_df.group_by("strategy", "step")
    .agg(
        pl.col("shares_sold").mean().alias("mean_shares_sold"),
        pl.col("remaining").mean().alias("mean_remaining"),
        pl.col("cum_shortfall").mean().alias("mean_cum_shortfall"),
        pl.col("premium_bps").mean().alias("mean_premium_bps"),
    )
    .sort("strategy", "step")
)

# %%
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Execution rate (contracts per hour)",
        "Remaining inventory",
        "Average premium index over the episode windows",
        "Cumulative implementation shortfall",
    ],
    vertical_spacing=0.07,
)
for name, color in COLOR_BY_STRATEGY.items():
    strategy_df = trajectory_stats.filter(pl.col("strategy") == name).sort("step")
    steps = strategy_df["step"].to_list()
    for row, column in ((1, "mean_shares_sold"), (2, "mean_remaining"), (4, "mean_cum_shortfall")):
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=strategy_df[column].to_list(),
                name=name,
                line=dict(color=color, width=2),
                legendgroup=name,
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )

reference_df = trajectory_stats.filter(pl.col("strategy") == REFERENCE_STRATEGY).sort("step")
fig.add_trace(
    go.Scatter(
        x=reference_df["step"].to_list(),
        y=reference_df["mean_premium_bps"].to_list(),
        line=dict(color=COLORS["neutral"], width=2, dash="dot"),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.update_yaxes(title_text="Contracts", row=1, col=1)
# 显示文字：尚未卖出的合约张数
fig.update_yaxes(title_text="Contracts unsold", row=2, col=1)
# 显示文字：溢价（基点）
fig.update_yaxes(title_text="Premium (bps)", row=3, col=1)
# 显示文字：实施差额（USDT）
fig.update_yaxes(title_text="Shortfall (USDT)", row=4, col=1)
# 显示文字：执行窗口内的小时序号
fig.update_xaxes(title_text="Hour of the execution window", row=4, col=1)
# 显示文字：各回合平均的执行速度、剩余头寸、溢价和成本
fig.update_layout(
    title="Execution rate, inventory, premium and cost, averaged over episodes",
    height=900,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：四张纵向排列的分图按照执行窗口中的小时序号显示评估回合的平均值。前两幅为每小时成交的合约数和未售合约数，每个策略一条线；第三幅以一条点线表示相同窗口的平均溢价指数；最后一幅展示各策略的累计实施差额。
show_plotly_with_alt(
    fig,
    "Four stacked panels averaged over the evaluation episodes and shown by hour of the execution window: contracts executed per hour and contracts still unsold, one line per strategy; the average premium index over the same windows on a single dotted line; and cumulative implementation shortfall per strategy.",
)

# %% [markdown]
# <a id="8-forced-liquidation-and-how-to-read-it"></a>
#
# ## 8. 强制清仓及其解读
#
# 如果策略进入最后一个小时时持有的数量超过它在该小时自主卖出的数量，就会触发强制清仓标志。原因可能是此前卖得太慢，也可能是执行计划和参与率上限约束了卖出量。环境在同一根行情柱上平掉剩余头寸，并按自主卖出和强制平仓的合计参与率计算两部分的冲击成本。
#
# 强制清仓率衡量的是*以非自愿交易结束的回合所占的比例*。单凭这个比例，无法判断策略是否将交易集中在执行期后段，也无法知道强制平仓了多少。解读时要对照成交量各列。某个策略在后段卖出的母单份额可以比 TWAP 更低，却仍有余量未能在最后一根行情柱上自主卖完。这与把交易推迟到后段是两种不同的节奏问题。

# %%
fig = go.Figure()
for label, key in [
    ("Episodes ending in a forced trade", "forced_liq_rate"),
    ("Volume unwound involuntarily", "forced_share_pct"),
    (f"Volume in the final {EXECUTION_HORIZON // 4} hours", "final_quarter_share_pct"),
]:
    fig.add_trace(
        go.Bar(x=list(STRATEGIES), y=[results[name][key] for name in STRATEGIES], name=label)
    )
fig.add_hline(
    y=25.0,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="even pace, final quarter",
)
# 显示文字：并列展示强制清仓发生率与实际涉及的成交量
# 显示文字：策略
# 显示文字：百分比（以回合数或母单数量为分母）
fig.update_layout(
    title="Forced-liquidation rate beside the volume it actually involved",
    xaxis_title="Strategy",
    yaxis_title="Per cent (of episodes, or of the order)",
    barmode="group",
    height=460,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：各策略的分组柱分别表示，以强制交易结束的回合比例、非自愿平仓数量占母单的比例，以及最后四分之一执行期交易的母单份额。点状参考线表示匀速执行在最后四分之一期间的四分之一份额。
show_plotly_with_alt(
    fig,
    "Grouped bars per strategy giving the percentage of episodes that ended with a forced trade, the percentage of the order unwound involuntarily, and the percentage traded in the final quarter of the horizon, against a dotted line at the even-pace share of a quarter.",
)

# %% [markdown]
# <a id="9-does-the-agent-condition-on-what-it-was-given"></a>
#
# ## 9. 智能体是否依据提供给它的特征调整行动？
#
# 状态中包含溢价指数与距下次结算的小时数。汇集所有评估回合的全部时间步，再按这两个变量分组，就能观察策略在各组的交易速度。这里能解读的仅是关联：执行速度还取决于剩余头寸、剩余时间和参与率上限，而按溢价状态分组的小时在这些方面也可能不同。因此，即使策略根本没有读取溢价，柱高也可能有差别。

# %%
PREMIUM_BAND_BPS = 5.0  # 划分高溢价、中性和低溢价状态的边界

ppo_steps = evaluation_df.filter(pl.col("strategy") == "PPO").with_columns(
    pl.when(pl.col("premium_bps") > PREMIUM_BAND_BPS)
    .then(pl.lit(f"Rich (> {PREMIUM_BAND_BPS:.0f} bps)"))
    .when(pl.col("premium_bps") < -PREMIUM_BAND_BPS)
    .then(pl.lit(f"Cheap (< -{PREMIUM_BAND_BPS:.0f} bps)"))
    .otherwise(pl.lit("Neutral"))
    .alias("premium_state"),
    pl.when(pl.col("hours_to_funding") <= FUNDING_WINDOW_HOURS)
    .then(pl.lit(f"Within {FUNDING_WINDOW_HOURS} hours"))
    .otherwise(pl.lit(f"More than {FUNDING_WINDOW_HOURS} hours"))
    .alias("funding_state"),
)

premium_rates = (
    ppo_steps.group_by("premium_state")
    .agg(pl.col("shares_sold").mean().alias("rate"), pl.len().alias("n"))
    .sort("premium_state")
)
funding_rates = (
    ppo_steps.group_by("funding_state")
    .agg(pl.col("shares_sold").mean().alias("rate"), pl.len().alias("n"))
    .sort("funding_state")
)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("By premium state", "By funding proximity"),
    horizontal_spacing=0.16,
)
fig.add_trace(
    go.Bar(
        x=premium_rates["premium_state"].to_list(),
        y=premium_rates["rate"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"n={n:,}" for n in premium_rates["n"]],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=funding_rates["funding_state"].to_list(),
        y=funding_rates["rate"].to_list(),
        marker_color=COLORS["amber"],
        text=[f"n={n:,}" for n in funding_rates["n"]],
        textposition="outside",
    ),
    row=1,
    col=2,
)
# 显示文字：每小时平均合约张数
fig.update_yaxes(title_text="Average contracts per hour", rangemode="tozero", row=1, col=1)
fig.update_yaxes(title_text="Average contracts per hour", rangemode="tozero", row=1, col=2)
# 显示文字：按溢价状态与距离资金费结算的时间分组观察学习策略的执行速度
fig.update_layout(
    title="Learned execution rate grouped by premium state and funding proximity",
    height=440,
    showlegend=False,
)
# 显示文字：两张柱状图展示学习策略以每小时合约张数计的平均执行速度。左图按溢价状态分组，右图按离资金费结算的远近分组，每根柱均标出汇总了多少个时间步。
show_plotly_with_alt(
    fig,
    "Two bar panels of the learned policy's average execution rate in contracts per hour, the left grouped by premium state and the right by proximity to a funding settlement, each bar labelled with the number of pooled steps behind it.",
)

# %% [markdown]
# <a id="10-summary"></a>
#
# ## 10. 小结

# %%
pl.DataFrame(
    [
        {
            "Strategy": name,
            "Mean IS (bps)": round(r["mean_bps"], 2),
            "Std (bps)": round(r["std_bps"], 2),
            "Min (bps)": round(r["min_bps"], 2),
            "Max (bps)": round(r["max_bps"], 2),
            "Forced liq (%)": round(r["forced_liq_rate"], 1),
            "Last hour (%)": round(r["last_hour_share_pct"], 1),
        }
        for name, r in results.items()
    ]
)

# %% [markdown]
# <a id="11-key-takeaways"></a>
#
# ## 11. 要点回顾

# %%


def comparison_row(reference: str, other: str) -> str:
    # 中文说明
    # 每行比较两个策略组，并列给出配对与非配对标准误。
    #
    # 配对使差值方差改变负二倍协方差，因此仅在两组同向变化时缩窄区间。将两种标准误与相关系数一并给出，让读者自行判断当前属于哪种情况。
    """One line comparing two arms, with the paired and unpaired standard errors side by side.

    Pairing changes the variance of a difference by minus twice the covariance, so it narrows
    the interval only when the two arms move together. Reporting both, with the correlation,
    lets the reader see which of the two applies rather than take it on trust.
    """
    a = results[other]["shortfall_bps"]
    b = results[reference]["shortfall_bps"]
    difference = a - b
    n = difference.size
    paired_se = float(difference.std(ddof=1) / np.sqrt(n))
    unpaired_se = float(np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n))
    correlation = float(np.corrcoef(a, b)[0, 1])
    return (
        f"- **{other}** minus **{reference}**: {difference.mean():+.2f} bps per episode. "
        f"Paired standard error {paired_se:.2f}, treating the arms as independent "
        f"{unpaired_se:.2f}; the two series correlate {correlation:+.2f}."
    )


paired_lines = "\n".join(comparison_row(REFERENCE_STRATEGY, name) for name in paired)
profile_lines = "\n".join(
    f"- **{name}**: {results[name]['mean_bps']:.1f} bps mean shortfall, "
    f"{results[name]['final_quarter_share_pct']:.1f}% of the order in the final quarter, "
    f"forced liquidation in {results[name]['forced_liq_rate']:.1f}% of episodes involving "
    f"{results[name]['forced_share_pct']:.1f}% of the order."
    for name in STRATEGIES
)
premium_line = ", ".join(
    f"{row['premium_state']} {row['rate']:.2f}" for row in premium_rates.iter_rows(named=True)
)
funding_line = ", ".join(
    f"{row['funding_state']} {row['rate']:.2f}" for row in funding_rates.iter_rows(named=True)
)

display(
    Markdown(f"""
{profile_lines}

**Match the windows, and say what matching does and does not remove.** Running every strategy
on the same seeds means the difference between two of them is not a difference between the
hours they were given. It is not a difference net of the price either: the schedules sell
different quantities in different hours, so the difference still contains price movement
weighted by those quantity differences, along with the modelled impact. What the paired
difference measures is one schedule against another on matched windows, timing included.

{paired_lines}

Size each difference with its paired standard error, which carries the covariance between the
arms whichever way it points. The independent-samples figure beside it shows how much the
matching changed the precision.

**The grouped rates are associations, and only associations.** In contracts per hour: by
premium state, {premium_line}; by funding proximity, {funding_line}. A difference between the
groups does not show the policy reading either feature. `shares_sold` is also driven by how
much inventory is left, how much of the horizon remains, the participation cap and any forced
remainder, and all four can differ across these groups in a policy that ignores the premium and
the funding clock entirely - the premium is persistent, so hours grouped by it are not
otherwise alike. Establishing that a feature is used takes a sensitivity check that varies it
while holding the rest of the state fixed, or a policy retrained without it.

**A forced-liquidation rate and a forced volume are different measurements.** A policy can
end most of its episodes with an involuntary trade while unwinding a very small part of the
order that way, which is a pacing habit rather than a failure to execute. Reporting the rate
alone would make the two indistinguishable.

### Known limitations

- The prices are recorded but the fills are not. Every execution here happens at the modelled
  impact price against the previous hour's volume, with no queue, no partial fill, no
  rejection and no other participant reacting to the order.
- Episodes are drawn at random from the evaluation bars and overlap heavily, so the
  {EVAL_EPISODES} windows are not {EVAL_EPISODES} independent observations. The standard
  errors above understate the true uncertainty by an amount this notebook does not estimate.
- The premium index and the funding clock are state, not signals. Nothing here establishes
  that either predicts the price or the cost of trading; the conditional rates in section 9
  describe the policy, not the market.
- One training run at one seed. The sign of the paired differences is a property of this run.

**Next**: `05_deep_hedging_pfhedge` moves from executing a decided trade to choosing a hedge,
where the action is continuous and the objective is a tail-risk measure rather than a mean.
""")
)
