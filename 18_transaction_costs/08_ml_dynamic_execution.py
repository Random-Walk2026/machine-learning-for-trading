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
# <a id="reinforcement-learning-for-trade-execution"></a>
#
# # 将强化学习用于交易执行
#
# **Docker 镜像**：`ml4t`
#
# TWAP、VWAP 等静态执行计划在交易时段开始前就确定了路径，此时尚不清楚当日获得流动性会比较便宜还是昂贵。本笔记本跟随 Nevmyvaka、Feng 和 Kearns（2006）的思路，将交易执行表述为一个**序贯控制问题**，通过表格型 Q 学习得到自适应策略。智能体在每个区间根据剩余待成交头寸、距离收盘的时间，以及最近一个已结束区间的流动性状况，决定交易应当多积极。
#
# 评分体现了 Almgren 和 Chriss 强调的取舍：尽量降低**执行成本**（半买卖价差加市场冲击）**与风险敞口惩罚之和**。惩罚针对在波动区间内持有的待成交头寸。这里采用以基点计的线性教学近似，与 Almgren–Chriss 均值–方差目标中的二次方差项有所区别。交易快要支付冲击成本，交易慢则要承受敞口风险。自适应策略可利用已经观测到的流动性和波动率向其中任一方向调整，静态计划做不到这一点。
#
# 整个示例都使用 **AlgoSeek 真实的纳斯达克 100 成分股分钟行情**，包括真实的区间成交量、成交量加权价格、报价价差和区间内波动率。平方根冲击项将预设的情景系数应用于这些真实成交量（见 `03_market_impact_calibration`）。这个系数并非本笔记本拟合得到的估计值。
#
# **学习目标**
#
# - 将交易执行表述为有限时域马尔可夫决策过程。
# - 只用流动性方面的信息构造状态，排除方向和价格特征，使策略专注于执行，不转而利用预测收益做择时。
# - 在真实交易时段上训练表格型 Q 学习策略，并在留出时段中与 TWAP、VWAP 比较。
# - 阅读学到的策略，观察决策如何随价差、波动率和时间而变。
#
# **书中位置：**第 18 章第 18.5 节（用执行算法实施控制）。
#
# **预备知识：**静态基准见 [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb)，成本与风险目标见 [`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb)，真实流动性下的参与率约束机制见 [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb)。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
# 中文说明
# 将强化学习用于交易执行：在纳斯达克 100 成分股的真实流动性数据上进行表格型 Q 学习。
"""Reinforcement Learning for Trade Execution - tabular Q-learning on real NASDAQ-100 liquidity."""

from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

import utils  # noqa: F401
from data import load_nasdaq100_bars
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 使用 AlgoSeek 纳斯达克 100 成分股的真实分钟行情定义执行环境。在单个交易时段内，以十五分钟为间隔执行母单。用较早的交易时段训练策略，再用较晚的时段评估。

# %% tags=["parameters"]
PRIMARY_SYMBOL = "AAPL"
TAQ_START_DATE = "2021-10-01"
TAQ_END_DATE = "2021-12-31"
INTERVAL_MINUTES = 15  # 09:30–16:00，每个交易时段 26 个区间
ORDER_PCT_ADV = 0.10  # 母单目标数量占实测日均成交量的比例
IMPACT_COEF_BPS = 10.0  # 平方根冲击模型的固定情景系数
EXPOSURE_WEIGHT = 0.25  # 每单位归一化头寸与波动率敞口的惩罚，单位为基点
MAX_PARTICIPATION = 0.25  # 对区间实际参与率施加硬上限
SHORTFALL_PENALTY_BPS = 100.0  # 未成交比例每增加一个单位，对应的固定期末惩罚
TRAIN_FRACTION = 0.6  # 较早的交易时段用于训练策略，较晚的时段留作检验
INV_BINS = 10  # 剩余头寸状态的分箱
N_EPOCHS = 800  # Q 学习遍历训练时段的轮数
ALPHA = 0.30  # 学习率
EPSILON_START = 0.5  # 探索率（线性衰减至 0）
SEED = 42

# %% [markdown]
# 动作是对 VWAP 基准子单数量施加的乘数。基准子单按成交量比例分配交易量，采用中性乘数便精确复现 VWAP。因此 VWAP 本身就在策略的可选范围内，智能体要超越它，必须利用当时可观测的状态，即第 18.5 节讨论的、根据滞后市场状态调整的函数 f(spread, volatility)。

# %%
set_global_seeds(SEED)
ACTIONS = np.array([0.5, 0.75, 1.0, 1.3, 1.6])

# %% [markdown]
# <a id="2-execution-as-a-sequential-control-problem"></a>
#
# ## 2. 将交易执行视为序贯控制问题
#
# 交易台必须在收盘前完成 $Q$ 股交易。在 $H$ 个决策时点中的每一个，都要决定释放多少*剩余*待成交头寸。开盘时使用仅依据训练数据确定的参考状态；之后的决策只观察刚结束的区间，绝不观察即将交易的区间。整个交易时段构成一个有限时域马尔可夫决策过程：
#
# - **状态** $s_t = (\text{time remaining}, \text{inventory remaining}, \text{spread}_{t-1}\text{ regime}, \text{volatility}_{t-1}\text{ regime})$，分别表示剩余时间、剩余头寸、上一区间价差状态和上一区间波动率状态。
# - **动作** $a_t \in \mathcal{A}$ 是 VWAP 基准子单的乘数，从参数单元的 `ACTIONS` 阶梯中选取。中性档位恰好以 VWAP 基准速度在本区间交易。
# - **奖励** $r_t = -\big[\,c_t\,(q_t/Q) + \lambda\,(\bar I_t/Q)\,\sigma_t\,\big]$ 将成交执行成本与线性敞口惩罚之和取负。后者作用于区间持续期间持有的平均头寸 $\bar I_t$。
# - **流动性规则**：实际成交数量不能超过区间成交量的 `MAX_PARTICIPATION` 比例。
# - **终止规则**：收盘后仍未成交的头寸需要支付明确的未完成惩罚。
#
# 评分将每个交易台都要权衡的两项成本结合起来：交易越快，市场冲击越大；交易越慢，待成交头寸在波动区间内持有越久，风险敞口越大。这一设计受到 Almgren–Chriss 成本与风险取舍的启发，但并未复现该模型的二次方差目标。期末未完成惩罚防止评分将收盘时无法实现的成交当成已经完成。
#
# 重要的是，状态中**没有价格或收益率特征**。这样才能保持纯粹的执行问题：策略只能学会安排交易，以利用获取流动性便宜、风险较低的区间，无法预测方向性漂移来择时。这正是本笔记本早期梯度提升版本欠缺的约束。
#
# Nevmyvaka、Feng 和 Kearns（2006）提出的正是这种强化学习表述，并表明根据实时市场状态决策，有可能改善 VWAP 一类静态执行安排。

# %% [markdown]
# <a id="3-real-intraday-microstructure"></a>
#
# ## 3. 真实的日内市场微观结构
#
# 加载 AlgoSeek 的纳斯达克 100 成分股分钟行情，聚合至常规交易时段的 15 分钟网格。每个区间包含实际成交量、成交量加权成交价、成交量加权的相对报价价差，以及区间内已实现波动率（分钟收益率的标准差）。


# %%
def load_intraday_panel(
    symbol: str,
    start_date: str,
    end_date: str,
    interval_minutes: int,
) -> pl.DataFrame:
    # 中文说明
    # 将真实分钟行情聚合至日内执行网格。
    #
    # 按 (date, bucket) 返回区间成交量、成交量加权成交价、成交量加权相对报价价差（基点）以及区间内已实现波动率（基点），仅使用 09:30–16:00 时段。
    """Aggregate real minute bars onto an intraday execution grid.

    Returns per (date, bucket): interval volume, volume-weighted trade price,
    volume-weighted relative quoted spread (bps), and intra-interval realized
    volatility (bps), restricted to 09:30-16:00.
    """
    session_start = 9 * 60 + 30
    session_end = 16 * 60
    return (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .filter(pl.col("symbol") == symbol)
        .select("timestamp", "volume", "last_trade_price", "close_bid_price", "close_ask_price")
        .filter(
            pl.col("last_trade_price").is_not_null()
            & (pl.col("volume") > 0)
            & (pl.col("close_bid_price") > 0)
            & (pl.col("close_ask_price") >= pl.col("close_bid_price"))
        )
        .with_columns(
            date=pl.col("timestamp").dt.date(),
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32),
            rel_spread_bps=(
                (pl.col("close_ask_price") - pl.col("close_bid_price"))
                / ((pl.col("close_ask_price") + pl.col("close_bid_price")) / 2)
                * 1e4
            ),
        )
        .filter(
            (pl.col("minute_of_day") >= session_start) & (pl.col("minute_of_day") < session_end)
        )
        .with_columns(
            bucket=((pl.col("minute_of_day") - session_start) // interval_minutes).cast(pl.Int32)
        )
        .sort("date", "bucket", "timestamp")
        .group_by("date", "bucket")
        .agg(
            volume=pl.col("volume").sum(),
            price=(pl.col("last_trade_price") * pl.col("volume")).sum() / pl.col("volume").sum(),
            spread_bps=(pl.col("rel_spread_bps") * pl.col("volume")).sum() / pl.col("volume").sum(),
            vol_bps=(pl.col("last_trade_price").pct_change().std() * 1e4),
        )
        .sort("date", "bucket")
        .collect()
    )


# %%
N_BUCKETS = (16 * 60 - (9 * 60 + 30)) // INTERVAL_MINUTES
panel = load_intraday_panel(PRIMARY_SYMBOL, TAQ_START_DATE, TAQ_END_DATE, INTERVAL_MINUTES)
# 显示文字：`{PRIMARY_SYMBOL}`：共 `{panel.height:,}` 行区间数据，覆盖 `{panel['date'].n_unique()}` 个交易时段（每时段 `{N_BUCKETS}` 个区间）
print(
    f"{PRIMARY_SYMBOL}: {panel.height:,} interval rows across "
    f"{panel['date'].n_unique()} sessions ({N_BUCKETS} intervals/session)"
)


# %% [markdown]
# <a id="assemble-per-session-arrays"></a>
#
# ### 为每个交易时段构造数组
#
# 仅保留所有区间均有数据的交易时段，这样每个时段都会产生长度为 `N_BUCKETS`、彼此对齐的价格、成交量、价差和波动率数组。


# %%
def session_arrays(panel: pl.DataFrame, n_buckets: int) -> dict:
    # 中文说明
    # 对区间覆盖完整的交易时段，返回 {date: {price, volume, spread_bps, vol_bps}}。
    """Return {date: {price, volume, spread_bps, vol_bps}} for fully covered sessions."""
    out = {}
    for d in panel["date"].unique().to_list():
        g = panel.filter(pl.col("date") == d).sort("bucket")
        if g.height == n_buckets and g["vol_bps"].null_count() == 0:
            out[d] = {
                "price": g["price"].to_numpy(),
                "volume": g["volume"].to_numpy(),
                "spread_bps": g["spread_bps"].to_numpy(),
                "vol_bps": g["vol_bps"].to_numpy(),
            }
    return out


# %%
sessions = session_arrays(panel, N_BUCKETS)
all_days = sorted(sessions)
split_idx = int(len(all_days) * TRAIN_FRACTION)
train_days = all_days[:split_idx]
test_days = all_days[split_idx:]

# 仅用训练时段计算日均成交量，确保决定各策略评估所用母单规模时看不到留出期成交量。
train_day_set = set(train_days)
adv = float(
    panel.filter(pl.col("date").is_in(list(train_day_set)))
    .group_by("date")
    .agg(dv=pl.col("volume").sum())["dv"]
    .mean()
)
order_shares = int(round(ORDER_PCT_ADV * adv))
# 显示文字：区间覆盖完整的交易时段：`{len(all_days)}` 个（训练 `{len(train_days)}`，测试 `{len(test_days)}`）
print(f"Full-coverage sessions: {len(all_days)} ({len(train_days)} train, {len(test_days)} test)")
# 显示文字：实测日均成交量：`{adv:,.0f}` 股
print(f"Measured ADV: {adv:,.0f} shares")
# 显示文字：母单目标数量：`{order_shares:,}` 股（占日均成交量的 `{ORDER_PCT_ADV:.0%}`）
print(f"Parent order target: {order_shares:,} shares ({ORDER_PCT_ADV:.0%} of ADV)")

# %% [markdown]
# **观察结果**：母单规模占训练窗口内日成交量的比例见上方输出，且要求在单个交易时段中执行。若采用匀速路径，则每个区间的目标成交数量约占平均区间成交量的同一比例。实际成交仍受参与率上限约束。

# %%
# 绘制策略将据以作出不同决策的真实微观结构状态。
mean_volume = np.vstack([sessions[d]["volume"] for d in train_days]).mean(axis=0)
mean_spread = np.vstack([sessions[d]["spread_bps"] for d in train_days]).mean(axis=0)
mean_vol = np.vstack([sessions[d]["vol_bps"] for d in train_days]).mean(axis=0)
bucket_idx = np.arange(N_BUCKETS)

# 由训练期成交量分布得出 VWAP 基准子单（每个区间的股数）。强化学习动作用乘数调大或调小子单数量；如果各区间的乘数都是 1.0，就得到 VWAP。
volume_profile = mean_volume / mean_volume.sum()
base_slice = order_shares * volume_profile

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[
        "Mean Volume",
        "Mean Spread (bps)",
        "Mean Realized Vol (bps)",
    ],
)
fig.add_bar(x=bucket_idx, y=mean_volume, marker_color=COLORS["blue"], row=1, col=1)
fig.add_scatter(
    x=bucket_idx,
    y=mean_spread,
    mode="lines+markers",
    line_color=COLORS["copper"],
    row=1,
    col=2,
)
fig.add_scatter(
    x=bucket_idx,
    y=mean_vol,
    mode="lines+markers",
    line_color=COLORS["amber"],
    row=1,
    col=3,
)
# 显示文字：区间（每段 `{INTERVAL_MINUTES}` 分钟，0 = 09:30）
fig.update_xaxes(title_text=f"Interval ({INTERVAL_MINUTES}-min, 0 = 09:30)")
fig.update_yaxes(title_text="Shares", row=1, col=1)
# 显示文字：各日内区间的平均成交量、价差与已实现波动率
fig.update_layout(
    title="Mean volume, spread and realized volatility by intraday interval",
    height=380,
    showlegend=False,
)
# 显示文字：三张图采用相同的日内区间网格。平均成交量柱呈 U 形：首个区间最高，盘中回落，临近收盘重新上升。平均价差与平均已实现波动率都从首个区间起迅速下降，盘中处于低位且较为平坦，最后一个区间小幅回升。
show_plotly_with_alt(
    fig,
    "Three panels over the intraday interval grid. Mean volume is a U-shaped bar series, "
    "tallest in the first interval, falling through the middle of the session and rising again "
    "into the close. Mean spread and mean realized volatility both fall steeply away from the "
    "first interval, stay flat and low across the middle of the session, and tick up in the "
    "final interval.",
)

# %% [markdown]
# **观察结果**：三方面的市场状态指向不同的选择。成交量呈 U 形，开盘和收盘最集中；相对价差和已实现波动率也都在开盘时最高。因此，开盘既有最深的流动性（冲击低），也有最宽的价差和最高的波动率。此时执行，冲击成本便宜却要承受较宽价差；*等待*则让剩余头寸继续暴露于开盘波动。策略无法提前知道开盘区间结束后的状态，只能从下一个区间开始根据这一观测调整决策。

# %% [markdown]
# <a id="4-an-execution-plus-exposure-score-on-real-data"></a>
#
# ## 4. 用真实数据计算执行与敞口评分
#
# 每笔成交支付报价价差的一半，以及按区间**真实**成交量计算的平方根市场冲击：
#
# $$c_t = \tfrac{1}{2}\,\text{spread}_t + \kappa\sqrt{\frac{q_t}{V_t}}\ \text{(bps)}$$
#
# 持有待成交头寸也有成本。由于订单在区间 $t$ 内逐步成交，成交前后头寸的平均值 $\bar I_t$ 会暴露于该区间的已实现波动率 $\sigma_t$。线性敞口近似项贡献 $\lambda\,(\bar I_t/Q)\,\sigma_t$。在最后一次受上限约束的成交后，尚余的头寸 $I_H$ 产生固定比例的未完成惩罚 $\eta I_H/Q$。教学示例的总评分为
#
# $$\text{Score} = \underbrace{\sum_t c_t\,\frac{q_t}{Q}}_{\text{execution cost}}
# \;+\; \underbrace{\lambda\sum_t \frac{\bar I_t}{Q}\,\sigma_t}_{\text{exposure proxy}}
# \;+\; \underbrace{\eta\frac{I_H}{Q}}_{\text{terminal shortfall}}\quad\text{(bps)}.$$
#
# 此处刻意采用便于解读、以基点计的近似指标，与 Almgren–Chriss 均值–方差模型中的二次头寸方差项不同。


# %%
def interval_cost_bps(spread_bps: float, volume: float, shares: float) -> float:
    # 中文说明
    # 每笔成交的执行成本（基点）：半买卖价差加平方根冲击。
    """Execution cost (bps) for a fill: half-spread plus square-root impact."""
    participation = np.sqrt(max(shares, 0.0) / max(volume, 1.0))
    return spread_bps / 2.0 + IMPACT_COEF_BPS * participation


def capped_fill(requested: float, remaining: float, interval_volume: float) -> float:
    # 中文说明
    # 在剩余头寸和参与率上限约束下，执行非负的下单请求。
    """Realize a nonnegative request subject to inventory and participation limits."""
    capacity = MAX_PARTICIPATION * max(interval_volume, 0.0)
    return float(min(max(requested, 0.0), remaining, capacity))


def schedule_components(shares: np.ndarray, sess: dict) -> tuple[float, float, float]:
    # 中文说明
    # 返回执行、敞口与期末未完成成本，单位均为基点。
    """Return execution, exposure, and terminal-shortfall costs in bps."""
    shares = shares.astype(float)
    if np.any(shares < 0) or np.any(np.cumsum(shares) > order_shares + 1e-8):
        raise ValueError("realized fills must be nonnegative and cannot exceed the parent order")
    exec_cost = 0.0
    exposure_cost = 0.0
    remaining = float(order_shares)
    for q, spread, volume_t, sig in zip(
        shares, sess["spread_bps"], sess["volume"], sess["vol_bps"]
    ):
        remaining_after = remaining - q
        average_inventory = 0.5 * (remaining + remaining_after)
        exposure_cost += EXPOSURE_WEIGHT * (average_inventory / order_shares) * sig
        if q > 0:
            exec_cost += interval_cost_bps(spread, volume_t, q) * (q / order_shares)
        remaining = remaining_after
    shortfall_cost = SHORTFALL_PENALTY_BPS * (remaining / order_shares)
    return exec_cost, exposure_cost, shortfall_cost


def schedule_score_bps(shares: np.ndarray, sess: dict) -> float:
    # 中文说明
    # 执行、敞口与期末未完成三项合计评分，单位为基点。
    """Execution, exposure, and terminal-shortfall score in bps."""
    exec_cost, exposure_cost, shortfall_cost = schedule_components(shares, sess)
    return exec_cost + exposure_cost + shortfall_cost


# %% [markdown]
# <a id="5-state-discretization"></a>
#
# ## 5. 状态离散化
#
# 把连续状态映射到较小的网格，使一张 Q 表能够覆盖。价差和波动率的状态分箱只依据**训练**时段的分位数。开盘使用训练期中位数；在 `t > 0` 时，使用 `t - 1` 区间结束后得到的聚合量。


# %%
training_spreads = np.concatenate([sessions[d]["spread_bps"] for d in train_days])
training_volatility = np.concatenate([sessions[d]["vol_bps"] for d in train_days])
spread_terciles = np.quantile(training_spreads, [1 / 3, 2 / 3])
vol_median = float(np.median(training_volatility))
initial_spread_bps = float(np.median(training_spreads))
initial_vol_bps = vol_median


def observable_regime(sess: dict, t: int) -> tuple[float, float]:
    # 中文说明
    # 区间 ``t`` 开始前已知的状态；开盘先验仅来自训练数据。
    """Regime known before interval ``t`` starts, with a training-only open prior."""
    if t == 0:
        return initial_spread_bps, initial_vol_bps
    return float(sess["spread_bps"][t - 1]), float(sess["vol_bps"][t - 1])


def encode_state(t: int, remaining: float, spread_bps: float, vol_bps: float) -> tuple:
    # 中文说明
    # 将（时间、头寸、价差、波动率）映射为离散 Q 表的键。
    """Map (time, inventory, spread, volatility) to a discrete Q-table key."""
    inv_frac = min(remaining / order_shares, 0.999) if order_shares > 0 else 0.0
    inv_bin = int(inv_frac * INV_BINS)
    spread_bin = int(np.digitize(spread_bps, spread_terciles))  # 0,1,2
    vol_bin = int(vol_bps >= vol_median)  # 0 表示平静，1 表示波动剧烈
    return (t, inv_bin, spread_bin, vol_bin)


# %% [markdown]
# <a id="6-tabular-q-learning"></a>
#
# ## 6. 表格型 Q 学习
#
# 我们在训练时段上运行有限时域 Q 学习，不进行折现。每个区间开始前，智能体只利用已结束区间的信息，按 $\epsilon$-贪心规则选择动作，即为 VWAP 基准子单数量选取一个乘数。智能体在实际交易区间内逐步执行该请求，观测实际成本和敞口，然后更新 $Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \max_{a'} Q(s',a') - Q(s,a)\,]$。每笔请求都随市场成交量的到来逐步释放，其成交股数最多为该区间实际市场成交量乘以参与率上限。最后一个区间请求执行全部剩余数量，仍受同一参与率上限约束。期末尚未成交的数量按明确规定的未完成惩罚计罚。


# %%
def run_episode(sess: dict, q_table: dict, epsilon: float, learn: bool) -> tuple[np.ndarray, float]:
    # 中文说明
    # 按策略向前模拟一个交易时段，可选择同步更新 Q 值。
    #
    # 返回各区间实际成交量以及执行评分（基点）。在 ``learn=False`` 且 ``epsilon=0`` 时，以贪心方式评估当前策略。
    """Roll one session forward under the policy; optionally apply Q-updates.

    Returns the realized per-interval fills and execution score (bps). With
    ``learn=False`` and ``epsilon=0`` this is the greedy
    evaluation of the current policy.
    """
    remaining = float(order_shares)
    shares = np.zeros(N_BUCKETS)

    for t in range(N_BUCKETS):
        observed_spread, observed_vol = observable_regime(sess, t)
        state = encode_state(t, remaining, observed_spread, observed_vol)
        if t == N_BUCKETS - 1:
            action_idx = len(ACTIONS) - 1  # 请求执行剩余数量，仍受同一上限约束
        elif learn and np.random.random() < epsilon:
            action_idx = np.random.randint(len(ACTIONS))
        else:
            action_idx = int(np.argmax(q_table[state]))

        multiplier = ACTIONS[action_idx]
        requested = (
            remaining
            if t == N_BUCKETS - 1
            else float(min(remaining, round(multiplier * base_slice[t])))
        )
        qty = capped_fill(requested, remaining, sess["volume"][t])
        shares[t] = qty

        # 请求在区间 t 内逐步成交。在区间持续期间，成交前后头寸的平均值承受风险；该区间的实际输入只进入动作完成后才观测到的奖励。
        remaining_after = remaining - qty
        average_inventory = 0.5 * (remaining + remaining_after)
        exposure_cost = EXPOSURE_WEIGHT * (average_inventory / order_shares) * sess["vol_bps"][t]
        exec_cost = (
            interval_cost_bps(sess["spread_bps"][t], sess["volume"][t], qty) * (qty / order_shares)
            if qty > 0
            else 0.0
        )
        shortfall_cost = (
            SHORTFALL_PENALTY_BPS * (remaining_after / order_shares) if t == N_BUCKETS - 1 else 0.0
        )
        reward = -(exec_cost + exposure_cost + shortfall_cost)

        remaining = remaining_after

        if learn:
            if t < N_BUCKETS - 1:
                next_state = encode_state(
                    t + 1, remaining, sess["spread_bps"][t], sess["vol_bps"][t]
                )
                if t + 1 == N_BUCKETS - 1:
                    # 当下一状态对应最后一个交易区间时，用最后一个动作槽的 Q 值作自举估计。若对所有动作取最大值，那些从未被访问的虚设动作会以默认值 0 掩盖期末未完成成本，使这项成本无法反映在当前状态的动作价值中。
                    target = reward + q_table[next_state][len(ACTIONS) - 1]
                else:
                    target = reward + np.max(q_table[next_state])
            else:
                target = reward
            q_table[state][action_idx] += ALPHA * (target - q_table[state][action_idx])

    return shares, schedule_score_bps(shares, sess)


# %% [markdown]
# <a id="train-the-policy"></a>
#
# ### 训练策略


# %%
def train_q_policy(train_days: list, sessions: dict) -> dict:
    # 中文说明
    # 在训练时段进行 Q 学习并线性降低探索率。
    """Q-learning over training sessions with linearly decayed exploration."""
    q_table = defaultdict(lambda: np.zeros(len(ACTIONS)))
    order = list(train_days)
    for epoch in range(N_EPOCHS):
        epsilon = EPSILON_START * (1 - epoch / N_EPOCHS)
        np.random.shuffle(order)
        for d in order:
            run_episode(sessions[d], q_table, epsilon, learn=True)
    return q_table


# %%
# 显示文字：正在训练 Q 学习执行策略……
print("Training Q-learning execution policy...")
q_table = train_q_policy(train_days, sessions)
# 显示文字：策略训练完毕：在 `{N_EPOCHS}` 轮训练中访问了 `{len(q_table):,}` 个状态
print(f"Policy trained: {len(q_table):,} visited states over {N_EPOCHS} epochs")

# %% [markdown]
# **观察结果**：Q 表覆盖数百个离散状态，规模小到足以在第 9 节直接阅读。这正是表格型策略的好处：学到的规则可以逐项检查，不会隐藏在函数近似器中。

# %% [markdown]
# <a id="7-static-baselines"></a>
#
# ## 7. 静态基准
#
# TWAP 在每个区间执行母单的相同比例。VWAP 按**训练窗口内**各区间成交量占总成交量的比例分配股数，因此对测试时段的预测严格属于样本外预测。


# %%
def shares_from_weights(weights: np.ndarray, total: int) -> np.ndarray:
    # 中文说明
    # 按照权重将整数股分配到各个区间。
    """Allocate integer shares across intervals in proportion to weights."""
    raw = total * (weights / weights.sum())
    shares = np.floor(raw).astype(int)
    remainder = total - int(shares.sum())
    if remainder > 0:
        top = np.argsort(raw - shares)[-remainder:]
        shares[top] += 1
    return shares


twap_shares = shares_from_weights(np.ones(N_BUCKETS), order_shares)
vwap_shares = shares_from_weights(mean_volume, order_shares)


# %% [markdown]
# 静态计划定义一条目标累计进度路径。如果参与率上限妨碍按目标成交，就将漏掉的数量递延。收盘时请求执行全部余量，但上限仍然有效，任何剩余部分均明确记为未完成。


# %%
def execute_static_schedule(target_shares: np.ndarray, sess: dict) -> np.ndarray:
    # 中文说明
    # 沿目标路径执行，因上限未成交的数量递延至后续区间。
    """Follow a target trajectory while carrying capped fills forward."""
    if not np.isclose(target_shares.sum(), order_shares):
        raise ValueError("target schedule must conserve the parent order")
    fills = np.zeros(N_BUCKETS)
    cumulative_target = 0.0
    filled = 0.0
    for t in range(N_BUCKETS):
        remaining = order_shares - filled
        cumulative_target += target_shares[t]
        requested = remaining if t == N_BUCKETS - 1 else max(cumulative_target - filled, 0.0)
        fills[t] = capped_fill(requested, remaining, sess["volume"][t])
        filled += fills[t]
    return fills


# %% [markdown]
# <a id="8-evaluation-on-held-out-sessions"></a>
#
# ## 8. 留出交易时段的评估
#
# 在测试时段运行三种策略，比较执行成本、敞口和未完成惩罚组成的评分。Q 策略按贪心规则行动，基准则采用各自固定的目标路径。三者遵守同一成交上限，将未达到目标的数量递延，且承担同样的期末未完成惩罚。因此差异反映的是各自选择何时获取流动性。


# %%
def participation_diagnostics(shares: np.ndarray, sess: dict) -> tuple[float, float, float]:
    # 中文说明
    # 最高参与率、期末参与率和期末股数。
    """Maximum participation, terminal participation, and terminal shares."""
    participation = np.divide(shares, sess["volume"])
    return float(participation.max()), float(participation[-1]), float(shares[-1])


def evaluate(test_days: list, sessions: dict, q_table: dict) -> pl.DataFrame:
    # 中文说明
    # 留出期各交易时段、各策略的评分分项与参与率。
    """Score components and participation per held-out session and policy."""
    rows = []
    for d in test_days:
        sess = sessions[d]
        rl_shares, _ = run_episode(sess, q_table, epsilon=0.0, learn=False)
        realized = {
            "RL": rl_shares,
            "TWAP": execute_static_schedule(twap_shares, sess),
            "VWAP": execute_static_schedule(vwap_shares, sess),
        }
        for name, sh in realized.items():
            exec_cost, exposure_cost, shortfall_cost = schedule_components(sh, sess)
            max_participation, terminal_participation, terminal_shares = participation_diagnostics(
                sh, sess
            )
            rows.append(
                {
                    "session": d,
                    "strategy": name,
                    "exec_cost_bps": exec_cost,
                    "exposure_cost_bps": exposure_cost,
                    "shortfall_cost_bps": shortfall_cost,
                    "score_bps": exec_cost + exposure_cost + shortfall_cost,
                    "max_participation": max_participation,
                    "terminal_participation": terminal_participation,
                    "terminal_shares": terminal_shares,
                    "shortfall_shares": order_shares - sh.sum(),
                    "shortfall_fraction": (order_shares - sh.sum()) / order_shares,
                }
            )
    return pl.DataFrame(rows)


# %%
eval_df = evaluate(test_days, sessions, q_table)

summary = (
    eval_df.group_by("strategy")
    .agg(
        mean_exec_cost=pl.col("exec_cost_bps").mean(),
        mean_exposure_cost=pl.col("exposure_cost_bps").mean(),
        mean_shortfall_cost=pl.col("shortfall_cost_bps").mean(),
        mean_score=pl.col("score_bps").mean(),
        median_score=pl.col("score_bps").median(),
        worst_participation=pl.col("max_participation").max(),
        worst_terminal_participation=pl.col("terminal_participation").max(),
        worst_shortfall_fraction=pl.col("shortfall_fraction").max(),
    )
    .sort("mean_score")
)
# 显示文字：留出期评估：`{eval_df['session'].n_unique()}` 个交易时段（`{PRIMARY_SYMBOL}`）
print(f"Held-out evaluation: {eval_df['session'].n_unique()} sessions ({PRIMARY_SYMBOL})")

# %%
paired_scores = eval_df.pivot(on="strategy", index="session", values="score_bps").sort("session")
n_test_sessions = paired_scores.height
rl_wins_vwap = paired_scores.filter(pl.col("RL") < pl.col("VWAP")).height
rl_wins_twap = paired_scores.filter(pl.col("RL") < pl.col("TWAP")).height
rl_minus_vwap = paired_scores["RL"] - paired_scores["VWAP"]
rl_minus_twap = paired_scores["RL"] - paired_scores["TWAP"]
vwap_median = rl_minus_vwap.median()
vwap_q25, vwap_q75 = rl_minus_vwap.quantile(0.25), rl_minus_vwap.quantile(0.75)
twap_median = rl_minus_twap.median()
twap_q25, twap_q75 = rl_minus_twap.quantile(0.25), rl_minus_twap.quantile(0.75)
summary_by_strategy = {row["strategy"]: row for row in summary.to_dicts()}

# 显示文字：**留出期结果**：执行成本、敞口和未完成惩罚的平均合计评分，RL 为 `{summary_by_strategy['RL']['mean_score']:.2f}` 个基点，VWAP 为 `{summary_by_strategy['VWAP']['mean_score']:.2f}`，TWAP 为 `{summary_by_strategy['TWAP']['mean_score']:.2f}`。对同一交易时段配对比较，RL 在 `{rl_wins_vwap}`/`{n_test_sessions}` 个时段中低于 VWAP，在 `{rl_wins_twap}`/`{n_test_sessions}` 个时段中低于 TWAP。RL 减 VWAP 的差值中位数为 `{vwap_median:+.2f}` 个基点（四分位区间 `{vwap_q25:+.2f}` 至 `{vwap_q75:+.2f}`）；相对 TWAP 的差值中位数为 `{twap_median:+.2f}` 个基点（四分位区间 `{twap_q25:+.2f}` 至 `{twap_q75:+.2f}`）。这些统计仅描述这段历史留出样本，不能保证实盘表现。
display(
    Markdown(
        f"**Held-out finding**: Mean execution, exposure, and shortfall score is "
        f"{summary_by_strategy['RL']['mean_score']:.2f} bps for RL, "
        f"{summary_by_strategy['VWAP']['mean_score']:.2f} for VWAP, and "
        f"{summary_by_strategy['TWAP']['mean_score']:.2f} for TWAP. "
        f"On paired sessions, RL is lower than VWAP in {rl_wins_vwap}/{n_test_sessions} "
        f"and lower than TWAP in {rl_wins_twap}/{n_test_sessions}. The median RL-minus-VWAP "
        f"difference is {vwap_median:+.2f} bps "
        f"(IQR {vwap_q25:+.2f} to {vwap_q75:+.2f}); "
        f"against TWAP it is {twap_median:+.2f} bps "
        f"(IQR {twap_q25:+.2f} to {twap_q75:+.2f}). "
        f"These summaries describe this historical holdout; they are not a deployment guarantee."
    )
)

# %%
worst_participation = float(eval_df["max_participation"].max())
worst_terminal_participation = float(eval_df["terminal_participation"].max())
worst_shortfall_fraction = float(eval_df["shortfall_fraction"].max())
if worst_participation > MAX_PARTICIPATION + 1e-12:
    raise ValueError("a modeled fill exceeds the hard participation cap")
# 显示文字：**期末流动性核查**：实测参与率最高为 `{worst_participation:.1%}`，最后一个区间的最高值为 `{worst_terminal_participation:.1%}`，因此每笔成交都符合 `{MAX_PARTICIPATION:.0%}` 的硬上限。收盘时最大的未成交余量占母单的 `{worst_shortfall_fraction:.1%}`，每单位未完成比例按 `{SHORTFALL_PENALTY_BPS:.0f}` 个基点计罚。
display(
    Markdown(
        f"**Terminal-liquidity audit**: The largest realized participation is "
        f"{worst_participation:.1%}, including {worst_terminal_participation:.1%} in the "
        f"final interval, so every fill respects the {MAX_PARTICIPATION:.0%} hard cap. "
        f"The largest unfilled close residual is {worst_shortfall_fraction:.1%} of the parent "
        f"order and is charged at {SHORTFALL_PENALTY_BPS:.0f} bps per unit shortfall fraction."
    )
)

# %%
# 按策略展示总评分的分布。
fig = go.Figure()
colors = {"RL": COLORS["amber"], "TWAP": COLORS["blue"], "VWAP": COLORS["copper"]}
for strat in ["RL", "TWAP", "VWAP"]:
    vals = eval_df.filter(pl.col("strategy") == strat)["score_bps"].to_list()
    fig.add_box(y=vals, name=strat, marker_color=colors[strat], boxmean=True)
# 显示文字：各策略在留出期的执行评分
# 显示文字：执行、敞口与未完成惩罚合计评分（基点）
fig.update_layout(
    title="Held-out execution score by policy",
    xaxis_title="Policy",
    yaxis_title="Execution, exposure, and shortfall score (bps)",
    height=450,
)
# 显示文字：三张箱线图分别展示各策略在留出期逐交易时段的执行评分，箱内虚线标出均值。强化学习策略的箱体最低、最窄，TWAP 最高、最宽，VWAP 居中。每种策略都有一个远高于上须的高端离群点。
show_plotly_with_alt(
    fig,
    "Three box plots of the per-session held-out execution score, one per policy, with a dashed "
    "mean line inside each box. The reinforcement-learning box sits lowest and is the narrowest; "
    "the TWAP box sits highest and is the widest; VWAP falls between them. Each policy has one "
    "high outlier well above its whisker.",
)

# %% [markdown]
# 边际分布展示各策略结果的离散程度，而上方配对计数直接回答同一交易时段内两种策略孰高孰低。比较结果仍仅是对这段按时间顺序留出的样本的描述。

# %% [markdown]
# <a id="cost-vs-exposure-decomposition"></a>
#
# ### 分解执行成本与敞口成本

# %%
# 展示各策略的评分如何分摊在执行成本和敞口成本上。
fig = go.Figure()
strategies = summary["strategy"].to_list()
exec_means = [eval_df.filter(pl.col("strategy") == s)["exec_cost_bps"].mean() for s in strategies]
exposure_means = [
    eval_df.filter(pl.col("strategy") == s)["exposure_cost_bps"].mean() for s in strategies
]
shortfall_means = [
    eval_df.filter(pl.col("strategy") == s)["shortfall_cost_bps"].mean() for s in strategies
]
fig.add_bar(x=strategies, y=exec_means, name="Execution cost", marker_color=COLORS["blue"])
fig.add_bar(x=strategies, y=exposure_means, name="Exposure proxy", marker_color=COLORS["amber"])
fig.add_bar(
    x=strategies, y=shortfall_means, name="Shortfall penalty", marker_color=COLORS["copper"]
)
# 显示文字：各策略的平均执行评分及其三个组成部分
# 显示文字：平均成本（基点）
fig.update_layout(
    title="Mean execution score by policy, split into its three components",
    xaxis_title="Policy",
    yaxis_title="Mean cost (bps)",
    barmode="stack",
    height=400,
)
# 显示文字：堆叠柱展示各策略的平均成本，分为执行成本、敞口近似项与未完成惩罚。每根柱中，敞口项都远高于其余分项，也是策略间差异的主要来源。底部的执行成本在三种策略间几乎相同，未完成惩罚则均在顶部形成一小薄层。
show_plotly_with_alt(
    fig,
    "Stacked bars of mean cost per policy, split into execution cost, exposure proxy and "
    "shortfall penalty. The exposure proxy is by far the tallest segment in every bar and is "
    "what separates the policies; the execution-cost base is nearly identical across all three, "
    "and the shortfall penalty is a thin cap on each.",
)

# %%
# 显示文字：**分项结果**：RL 的平均执行成本为 `{summary_by_strategy['RL']['mean_exec_cost']:.2f}` 个基点，敞口成本为 `{summary_by_strategy['RL']['mean_exposure_cost']:.2f}` 个基点，另有 `{summary_by_strategy['RL']['mean_shortfall_cost']:.2f}` 个基点的未完成惩罚。VWAP 对应三项平均为 `{summary_by_strategy['VWAP']['mean_exec_cost']:.2f}`、`{summary_by_strategy['VWAP']['mean_exposure_cost']:.2f}` 和 `{summary_by_strategy['VWAP']['mean_shortfall_cost']:.2f}` 个基点。
display(
    Markdown(
        f"**Decomposition**: RL averages "
        f"{summary_by_strategy['RL']['mean_exec_cost']:.2f} bps of execution cost and "
        f"{summary_by_strategy['RL']['mean_exposure_cost']:.2f} bps of exposure, "
        f"plus {summary_by_strategy['RL']['mean_shortfall_cost']:.2f} bps of shortfall penalty. "
        f"VWAP averages {summary_by_strategy['VWAP']['mean_exec_cost']:.2f}, "
        f"{summary_by_strategy['VWAP']['mean_exposure_cost']:.2f}, and "
        f"{summary_by_strategy['VWAP']['mean_shortfall_cost']:.2f} bps, respectively."
    )
)

# %% [markdown]
# <a id="9-reading-the-learned-policy"></a>
#
# ## 9. 解读学到的策略
#
# 采用表格型 Q 表后，可以固定时间、剩余头寸和价差状态，比较平静与剧烈波动时作出的决策。这种状态匹配诊断避免把不同时点或不同头寸分布的差异归因于波动率。乘数高于中性档表示交易快于 VWAP 基准子单，低于中性档则表示放慢交易。


# %%
def matched_volatility_policy(q_table: dict) -> pl.DataFrame:
    # 中文说明
    # 在时间、头寸和价差匹配的状态下，分别取平静与剧烈波动情景的贪心动作。
    """Greedy calm/volatile actions for matched time, inventory, and spread states."""
    spread_labels = {0: "tight", 1: "medium", 2: "wide"}
    rows = []
    for (t, inv_bin, spread_bin, vol_bin), calm_q in q_table.items():
        volatile_key = (t, inv_bin, spread_bin, 1)
        if vol_bin != 0 or t == N_BUCKETS - 1 or volatile_key not in q_table:
            continue
        volatile_q = q_table[volatile_key]
        if not np.any(calm_q != 0) or not np.any(volatile_q != 0):
            continue
        calm_multiplier = float(ACTIONS[int(np.argmax(calm_q))])
        volatile_multiplier = float(ACTIONS[int(np.argmax(volatile_q))])
        rows.append(
            {
                "time": t,
                "inventory_bin": inv_bin,
                "spread_regime": spread_labels[spread_bin],
                "calm_multiplier": calm_multiplier,
                "volatile_multiplier": volatile_multiplier,
                "volatile_minus_calm": volatile_multiplier - calm_multiplier,
            }
        )
    if not rows:
        raise ValueError("no matched calm/volatile policy states were learned")
    return pl.DataFrame(rows)


# %%
matched_policy = matched_volatility_policy(q_table)
matched_policy_summary = (
    matched_policy.group_by("spread_regime")
    .agg(
        matched_states=pl.len(),
        calm_multiplier=pl.col("calm_multiplier").mean(),
        volatile_multiplier=pl.col("volatile_multiplier").mean(),
        volatile_minus_calm=pl.col("volatile_minus_calm").mean(),
        volatile_faster_share=(pl.col("volatile_minus_calm") > 0).mean(),
    )
    .sort("spread_regime")
)
matched_policy_summary.with_columns(pl.col(pl.Float64).round(3))

# %%
matched_state_count = matched_policy.height
mean_matched_difference = float(matched_policy["volatile_minus_calm"].mean())
volatile_faster_count = matched_policy.filter(pl.col("volatile_minus_calm") > 0).height
# 显示文字：**匹配状态诊断**：在时间、头寸和价差都相同的 `{matched_state_count}` 对已学习状态中，剧烈波动状态相对平静状态的乘数差平均为 `{mean_matched_difference:+.3f}`，其中 `{volatile_faster_count}`/`{matched_state_count}` 对的剧烈波动乘数更高。这样可单独测量策略表如何根据滞后波动率调整，而不会混入状态构成的影响。
display(
    Markdown(
        f"**Matched-state diagnostic**: Across {matched_state_count} learned state pairs that "
        f"hold time, inventory, and spread fixed, the volatile-state multiplier averages "
        f"{mean_matched_difference:+.3f} relative to the calm state and is higher in "
        f"{volatile_faster_count}/{matched_state_count} pairs. This measures the policy table's "
        f"lagged-volatility conditioning without conflating it with state composition."
    )
)

# %% [markdown]
# <a id="10-summary"></a>
#
# ## 10. 小结
#
# - **交易执行是控制问题，而非预测问题。**将其表述为有限时域马尔可夫决策过程，可以明确执行决策所依据的因素：剩余时间、剩余待成交数量，以及立即交易与继续持有头寸之间的成本权衡。
# - **只使用流动性状态，可以让策略专注于执行。**由于没有价格或收益率特征，智能体无法转而进行方向择时，只能学习依据先前已结束区间的流动性和波动率状态安排交易。本笔记本早期的梯度提升版本缺少这项约束。
# - **执行环境采用真实市场数据。**成交量、价格、价差和波动率均来自 AlgoSeek 分钟行情。应用于这些输入的平方根市场冲击系数和线性敞口权重都是明确设定的情景参数。参与率硬上限防止模拟在期末凭空引入流动性。剩余待成交数量会明确列出并计罚，不会被悄悄强制计为已成交。
#
# **下一步**：[`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb) 推导成本与方差权衡下最优执行路径的解析解；[`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb) 讨论流动性硬约束。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **将执行视为序贯控制。**在收盘前完成 $Q$ 股交易可写成有限时域马尔可夫决策过程，状态包含剩余时间、剩余头寸以及刚结束区间的流动性状况。表格型 Q 学习在离散化的网格上求解，并给出一套完全可以逐项检查的策略。
# 2. **有意将状态限制为流动性信息。**状态刻意排除价格和收益率特征，使策略优化执行成本和待成交头寸敞口，不会偏向预测价格漂移。否则，就需要通过特征重要性审查来监控策略是否犯了这种错误。
# 3. **可以检验策略是否确实根据滞后状态调整。**匹配状态表单独呈现学到的动作如何随最近已结束区间的波动率状态而变；留出期的配对计数则说明策略有多少次评分低于各基准。两者都是针对本样本的描述性结果，不构成实盘部署保证。
