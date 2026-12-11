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
# <a id="vwap-and-twap-execution-algorithms"></a>
#
# # VWAP 与 TWAP 执行算法
#
# **Docker 镜像**：`ml4t`
#
# 过大而不宜一次发出的订单会被拆成**子订单**，分散到整个交易时段执行。规定各时间段发送多少股的规则称为**执行计划**。衡量其他执行方法时，通常以两种基本计划作参照：
#
# - **TWAP**，时间加权平均价格执行法，每个时间段发送相同股数，不需要任何预测。
# - **VWAP**，成交量加权平均价格执行法，按各时间段预计占市场成交量的比例发送股份，需要预测当天成交量的日内分布。
#
# 两者也都可以充当**基准**。例如，可以比较交易台的平均成交价与当日实际成交量加权均价有多接近。本笔记本构建两种计划，用实际分钟线估计 VWAP 所需的成交量预测，再在未参与估计的真实纳斯达克 100 交易日上运行两者，比较各自对基准的跟踪程度。
#
# **学习目标**
# - 根据订单规模与交易时段构建 TWAP 计划，根据成交量预测构建 VWAP 计划。
# - 用一段窗口的分钟线估计日内成交量分布，应用到另一段窗口，以检验预测而非只展示拟合效果。
# - 模拟计划在真实交易日的成交价格，并依据各区间实际可用成交量计算冲击。
# - 比较多个交易时段中各计划相对基准的滑点分布，区分系统性偏差与离散程度，避免仅凭一个交易日判断。
#
# **对应章节：** 第 18 章第 18.5 节。
#
# **前置知识：** 冲击假设见 [`03_market_impact_calibration`](03_market_impact_calibration.ipynb)。从基准调度算法过渡到显式成本与风险优化的内容见 [`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb)。

# %% [markdown]
# <a id="why-twap-and-vwap"></a>
#
# ## 为什么使用 TWAP 和 VWAP？
#
# 两者都用于解决上一本笔记本量化的问题：订单占某一区间成交量的比例越大，市场冲击就越大，因此将同一笔订单分散到整个交易时段执行，比一次性发出成本更低。两种方法都不预测价格走向。执行计划在开始交易前确定，因此事后可以核查交易台是否按计划执行，也可以用该计划作为评价其他执行方式的基准。
#
# 两者采用的假设不同：
#
# | 执行计划 | 假设 | 失效情形 |
# |---|---|---|
# | TWAP | 各区间同样适合交易 | 流动性在日内变化，等股数的子单在清淡区间占成交量的比例更高 |
# | VWAP | 当天的日内成交量分布与近期平均分布相似 | 当天出现异常情况，例如突发消息、指数相关事件或意外停牌 |

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %%
# 中文说明
# VWAP 与 TWAP 执行：在真实纳斯达克 100 交易日上实现并评估算法。
"""VWAP and TWAP Execution - Algorithm implementation and evaluation on real NASDAQ-100 sessions."""

from datetime import date, datetime, time, timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_bars
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
EXEC_SYMBOL = "AAPL"
TAQ_START_DATE = "2021-10-01"
TAQ_END_DATE = "2021-12-31"
PROFILE_END_DATE = "2021-11-15"
INTERVAL_MINUTES = 15
ORDER_SHARES = 100_000
IMPACT_BPS = 5.0
SEED = 42

# %%
set_global_seeds(SEED)

SESSION_OPEN_HOUR, SESSION_OPEN_MINUTE = 9, 30
SESSION_CLOSE_HOUR = 16

# %% [markdown]
# 各项设置的作用如下：
#
# - `EXEC_SYMBOL` 是两种计划共同交易的股票。采用一只流动性好的标的，便于观察成交量分布与逐日比较；代码也可接受一组证券代码。
# - `TAQ_START_DATE` 与 `TAQ_END_DATE` 限定读入的分钟线日期，`PROFILE_END_DATE` 则确定分界。该日及之前的时段用于估计成交量分布；之后的时段用于运行两种计划。采用固定日历日期划分，因此扩展数据时不会悄然移动已有结果的估计窗口。
# - `INTERVAL_MINUTES` 指定多久发送一笔子单。每十五分钟一次，可将 09:30–16:00 分为 26 个区间。更细的网格能更紧密地跟踪量形，子单更多且更小；较粗的网格更易监督，但与量形的匹配较差。
# - `ORDER_SHARES` 为母单股数。它通过占可用成交量的比例影响成本，冲击模型以这一比例计费。
# - `IMPACT_BPS` 用于缩放模拟中的平方根冲击，表示子单等于某一区间全部成交量时的基点成本。它是给定假设，并非从执行记录校准，调整它会同时改变两种计划的成本。

# %% [markdown]
# <a id="part-1-twap-algorithm"></a>
#
# ## 第一部分：TWAP 算法
#
# **TWAP** 将订单均匀分配到各时间段：
#
# $$\text{Trade Size}_t = \frac{\text{Total Order}}{\text{Number of Intervals}}$$
#
# 仅需输入订单规模与区间数，因此没有需要预测、也可能预测错误的参数。代价是：一个仅占全天成交量百分之二的区间，会与占百分之八的区间收到同样多的股份。按平方根模型，前一笔子单每股冲击是后一笔的两倍。


# %%
def build_time_grid(
    start_time: datetime,
    end_time: datetime,
    interval_minutes: int,
) -> list[datetime]:
    # 中文说明
    # 创建 TWAP 与 VWAP 共用的执行时钟。
    #
    # 每个时间戳都是*决策时点*，即安排发送子单的时刻，并非已经结束区间的边界。该子单的量归入从该决策时点开始的区间。
    """Create the execution clock used by both TWAP and VWAP.

    Each returned timestamp is a *decision time* - the instant a slice is
    scheduled - not the boundary of a closed time interval. Slice volume is
    attributed to the interval beginning at that decision time.
    """
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    if end_time <= start_time:
        raise ValueError("end_time must be later than start_time")
    current = start_time
    times = []
    while current < end_time:
        times.append(current)
        current += timedelta(minutes=interval_minutes)
    return times


# %% [markdown]
# <a id="build-the-twap-share-schedule"></a>
#
# ### 构建 TWAP 股数计划


# %%
def build_twap_schedule(
    total_shares: int,
    start_time: datetime,
    end_time: datetime,
    interval_minutes: int,
) -> pl.DataFrame:
    # 中文说明
    # 在可执行的时间区间之间平均分配股数。
    """Allocate shares evenly across the available execution intervals."""
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    times = build_time_grid(start_time, end_time, interval_minutes)
    n_intervals = len(times)
    shares_per_interval = total_shares // n_intervals
    remainder = total_shares % n_intervals

    schedule = []
    cumulative = 0
    for i, ts in enumerate(times):
        shares = shares_per_interval + (1 if i < remainder else 0)
        cumulative += shares
        schedule.append(
            {
                "timestamp": ts,
                "shares": shares,
                "cumulative": cumulative,
                "pct_complete": cumulative / total_shares,
            }
        )

    return pl.DataFrame(schedule)


# %% [markdown]
# <a id="target-lookup-helper"></a>
#
# ### 查找目标量的辅助函数


# %%
def latest_cumulative_target(schedule: pl.DataFrame, current_time: datetime) -> int:
    # 中文说明
    # 返回计划中截至当前最近的累计目标。
    """Return the most recent cumulative target in the schedule."""
    mask = schedule["timestamp"].to_numpy() <= current_time
    if not mask.any():
        return 0
    latest_index = int(np.flatnonzero(mask)[-1])
    return int(schedule["cumulative"].item(latest_index))


# %% [markdown]
# <a id="twap-summary-helper"></a>
#
# ### TWAP 汇总辅助函数


# %%
def summarize_twap(algo) -> dict:
    # 中文说明
    # 生成简明的 TWAP 计划汇总。
    """Create a compact TWAP schedule summary."""
    return {
        "algorithm": "TWAP",
        "total_shares": algo.total_shares,
        "n_intervals": len(algo.schedule),
        "interval_minutes": algo.interval_minutes,
        "shares_per_interval": algo.total_shares // len(algo.schedule),
    }


# %% [markdown]
# <a id="twap-class-definition"></a>
#
# ### TWAP 类定义


# %%
class TWAPAlgorithm:
    # 中文说明
    # 时间加权平均价格执行算法。
    """Time-Weighted Average Price execution algorithm."""

    def __init__(
        self, total_shares: int, start_time: datetime, end_time: datetime, interval_minutes: int = 5
    ):
        self.total_shares = total_shares
        self.start_time = start_time
        self.end_time = end_time
        self.interval_minutes = interval_minutes
        self.schedule = build_twap_schedule(
            total_shares=self.total_shares,
            start_time=self.start_time,
            end_time=self.end_time,
            interval_minutes=self.interval_minutes,
        )

    def get_target_at_time(self, current_time: datetime) -> int:
        return latest_cumulative_target(self.schedule, current_time)

    def summary(self) -> dict:
        return summarize_twap(self)


# %% [markdown]
# <a id="the-session-clock"></a>
#
# ### 交易时段的时钟
#
# 下方每个计划和每幅图都使用相同的 09:30–16:00 网格。辅助函数为指定交易日构建网格，因此展示当日执行过程时，横轴带有实际日期，而非占位日期。


# %%
def session_grid(day: date) -> tuple[datetime, datetime]:
    # 中文说明
    # 返回某一天正常交易时段的开盘及收盘时间。
    """Return the regular-session open and close for one date."""
    return (
        datetime.combine(day, time(SESSION_OPEN_HOUR, SESSION_OPEN_MINUTE)),
        datetime.combine(day, time(SESSION_CLOSE_HOUR, 0)),
    )


# %%
start, end = session_grid(date.fromisoformat(TAQ_START_DATE))

twap = TWAPAlgorithm(
    total_shares=100_000,
    start_time=start,
    end_time=end,
    interval_minutes=15,
)

# 显示文字：TWAP 计划汇总：
print("TWAP Schedule Summary:")
for k, v in twap.summary().items():
    print(f"  {k}: {v}")

if twap.schedule["shares"].sum() != twap.total_shares:
    raise ValueError("The TWAP schedule must allocate exactly the parent order")

# %% [markdown]
# **读表**：整个计划可由四个数字描述，没有一个需要从市场估计。这正是 TWAP 的特点：没有哪个输入会因预测失准而出错。

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Shares sent per interval", "Order completed"],
    vertical_spacing=0.12,
)
times = twap.schedule["timestamp"].to_list()

_ = fig.add_bar(
    x=times,
    y=twap.schedule["shares"].to_list(),
    marker_color=COLORS["blue"],
    row=1,
    col=1,
)
_ = fig.add_scatter(
    x=times,
    y=twap.schedule["pct_complete"].to_list(),
    mode="lines",
    line=dict(color=COLORS["amber"], width=2),
    row=2,
    col=1,
)
# 显示文字：每个 `{twap.interval_minutes}` 分钟区间的股数
fig.update_yaxes(title_text=f"Shares per {twap.interval_minutes}-minute interval", row=1, col=1)
# 显示文字：订单完成比例
fig.update_yaxes(title_text="Order completed", tickformat=".0%", range=[0, 1], row=2, col=1)
# 显示文字：执行时间（美东时间）
fig.update_xaxes(title_text="Execution time (ET)", tickformat="%H:%M", row=2, col=1)
# 显示文字：TWAP 在每个区间发送相同股数
fig.update_layout(
    title="TWAP sends the same number of shares every interval",
    height=520,
    showlegend=False,
)
# 显示文字：上图中，整个交易时段各区间的柱形等高。下图则为对应的完成曲线，从零到全部成交呈一直线。
show_plotly_with_alt(
    fig,
    "Upper panel: bars of equal height across every interval of the session. Lower panel: the "
    "resulting completion curve, a straight line from zero to fully filled.",
)

# %% [markdown]
# **发现**：上图等高的柱，在下图形成一条直线。计划在交易时段开始前就已完全确定，无须市场输入，因此即使成交量预测很差也不受影响；随之而来的是，在清淡时段也必定以和繁忙时段相同的速度交易。

# %% [markdown]
# <a id="part-2-vwap-algorithm"></a>
#
# ## 第二部分：VWAP 算法
#
# **VWAP** 跟随市场成交量的日内分布：
#
# $$\text{Trade Size}_t = \text{Total Order} \times \frac{\text{Expected Volume}_t}{\text{Total Expected Volume}}$$
#
# 按预计成交量比例发送股份，能够使日内参与率大致恒定。在固定执行期限内完成给定订单时，按平方根模型这能使总冲击最小。由于 VWAP 基准本身就是按成交量加权的平均价格，这样安排也自然有助于跟踪该基准。
#
# 代价是计划的效果取决于预测质量。可预测性也有双重作用：它使过程可控，却也使其他参与者有机会预判大额 VWAP 订单，并抢先交易。

# %% [markdown]
# <a id="intraday-volume-patterns-from-real-minute-bars"></a>
#
# ### 用实际分钟线衡量日内成交量模式
#
# 美国股市反复呈现 **U 形**成交量分布：开盘活跃，午间清淡，临近收盘再度放量。这里不直接假定 U 形，而是用 AlgoSeek 的纳斯达克 100 分钟线测量它，再将实测分布作为 VWAP 的量形预测。仅使用正常交易时段（09:30–16:00），并将分钟线汇总到执行网格上。


# %%
def load_intraday_panel(
    symbols: list[str],
    start_date: str,
    end_date: str,
    interval_minutes: int,
) -> pl.DataFrame:
    # 中文说明
    # 按证券代码、交易日与执行网格的区间汇总分钟线。
    """Aggregate minute bars by symbol, session, and execution-grid bucket."""
    session_start = SESSION_OPEN_HOUR * 60 + SESSION_OPEN_MINUTE
    session_end = SESSION_CLOSE_HOUR * 60
    panel = (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .filter(pl.col("symbol").is_in(symbols))
        .select("timestamp", "symbol", "volume", "last_trade_price")
        .filter(pl.col("last_trade_price").is_not_null() & (pl.col("volume") > 0))
        .with_columns(
            session_date=pl.col("timestamp").dt.date(),
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32),
        )
        .filter(
            (pl.col("minute_of_day") >= session_start) & (pl.col("minute_of_day") < session_end)
        )
        .with_columns(
            bucket=((pl.col("minute_of_day") - session_start) // interval_minutes).cast(pl.Int32)
        )
        .group_by("symbol", "session_date", "bucket")
        .agg(
            volume=pl.col("volume").sum(),
            price=(pl.col("last_trade_price") * pl.col("volume")).sum() / pl.col("volume").sum(),
        )
        .sort("symbol", "session_date", "bucket")
        .collect()
    )
    return panel


# %%
N_BUCKETS = (
    SESSION_CLOSE_HOUR * 60 - (SESSION_OPEN_HOUR * 60 + SESSION_OPEN_MINUTE)
) // INTERVAL_MINUTES
panel = load_intraday_panel([EXEC_SYMBOL], TAQ_START_DATE, TAQ_END_DATE, INTERVAL_MINUTES)
# 显示文字：已加载 `{panel.height:,}` 条区间记录，覆盖 `{panel['symbol'].n_unique()}` 只证券及 `{panel['session_date'].n_unique()}` 个交易日（每日 `{N_BUCKETS}` 个区间）
print(
    f"Loaded {panel.height:,} interval rows for {panel['symbol'].n_unique()} symbols "
    f"across {panel['session_date'].n_unique()} sessions ({N_BUCKETS} intervals per session)"
)


# %% [markdown]
# <a id="extract-per-day-price-and-volume-paths"></a>
#
# ### 提取每日价格与成交量轨迹
#
# 仅保留区间覆盖完整的交易日，让每天的价格和成交量数组对齐且长度均为 `N_BUCKETS`。


# %%
def day_paths(panel: pl.DataFrame, symbol: str, n_buckets: int) -> dict:
    # 中文说明
    # 对完整交易日，返回 {session_date: (price_path, volume_path)}。
    """Return {session_date: (price_path, volume_path)} for complete sessions."""
    sym = panel.filter(pl.col("symbol") == symbol).sort("session_date", "bucket")
    out = {}
    for d in sym["session_date"].unique().to_list():
        g = sym.filter(pl.col("session_date") == d)
        if g.height == n_buckets:
            out[d] = (g["price"].to_numpy(), g["volume"].to_numpy())
    return out


# %% [markdown]
# <a id="split-the-sessions-before-estimating-anything"></a>
#
# ### 在开始估计前先划分交易日
#
# 按设置中声明的日历日期划分。该日及此前所有交易日用于估计成交量分布，此后所有交易日用于运行两种计划。按固定日期划分，而非按样本比例划分，意味着今后添加数据只会延长测试窗口，不会在既有结果背后悄悄挪动估计窗口。

# %%
profile_symbol = EXEC_SYMBOL
paths_by_day = day_paths(panel, profile_symbol, N_BUCKETS)
all_days = sorted(paths_by_day)
profile_end_date = datetime.fromisoformat(PROFILE_END_DATE).date()
estimation_days = [day for day in all_days if day <= profile_end_date]
execution_days = [day for day in all_days if day > profile_end_date]
if not estimation_days or not execution_days:
    raise ValueError("The fixed profile boundary must leave estimation and execution sessions")

volume_matrix = np.vstack([paths_by_day[d][1] / paths_by_day[d][1].sum() for d in estimation_days])
base_curve = volume_matrix.mean(axis=0)
base_curve = base_curve / base_curve.sum()
# 显示文字：`{profile_symbol}`：`{len(estimation_days)}` 个交易日用于估计，`{len(execution_days)}` 个用于执行
print(
    f"{profile_symbol}: {len(estimation_days)} estimation sessions, "
    f"{len(execution_days)} execution sessions"
)

# %%
# 将测得的平均量形与各日实际实现的分布画在一起。
fig = go.Figure()
profile_start, profile_end = session_grid(estimation_days[0])
bucket_times = build_time_grid(profile_start, profile_end, INTERVAL_MINUTES)
for d in estimation_days:
    daily = paths_by_day[d][1] / paths_by_day[d][1].sum()
    _ = fig.add_scatter(
        x=bucket_times,
        y=daily * 100,
        mode="lines",
        line=dict(width=1, color=COLORS["silver"]),
        opacity=0.4,
        showlegend=False,
    )
_ = fig.add_scatter(
    x=bucket_times,
    y=base_curve * 100,
    mode="lines",
    name="Mean Volume %",
    line=dict(color=COLORS["blue"], width=3),
)
# 显示文字：`{profile_symbol}` 的成交量集中于开盘和收盘附近
# 显示文字：执行时间（美东时间）
# 显示文字：每个 `{INTERVAL_MINUTES}` 分钟区间占日成交量的比例（%）
fig.update_layout(
    title=f"{profile_symbol} volume concentrates around the open and close",
    xaxis_title="Execution time (ET)",
    yaxis_title=f"Share of daily volume per {INTERVAL_MINUTES}-minute interval (%)",
    height=450,
)
fig.update_xaxes(tickformat="%H:%M")
# 显示文字：每条浅色线对应一个估计期交易日，显示各区间的成交量占比；粗线叠加显示均值。平均曲线呈 U 形：开盘最高，之后降至午间低谷，临近收盘再度上升。各日相对均值的分散很大，尤其在开盘时。
show_plotly_with_alt(
    fig,
    "One faint line per estimation session showing that day's share of volume by interval, with "
    "the average across them drawn heavy on top. The average traces a U: highest at the open, "
    "falling to a midday floor, rising into the close. The individual days scatter widely around "
    "it, most so at the open.",
)

# %%
open_slice = base_curve[: max(1, N_BUCKETS // 6)]
midday_slice = base_curve[N_BUCKETS // 3 : 2 * N_BUCKETS // 3]
close_slice = base_curve[-max(1, N_BUCKETS // 6) :]
even_share = 1 / N_BUCKETS
for label, part in (
    ("Opening hour", open_slice),
    ("Midday", midday_slice),
    ("Closing hour", close_slice),
):
    # 显示文字：`{label:<13}`：`{len(part):>2}` 个区间合计占全天成交量的 `{part.sum():>5.1%}`，这些区间的平均成交量占比是全天均匀成交时单个区间占比的 `{part.mean() / even_share:>4.1f}` 倍
    print(
        f"{label:<13} {len(part):>2} intervals, {part.sum():>5.1%} of the day's volume, "
        f"{part.mean() / even_share:>4.1f}x an evenly traded interval"
    )

# %% [markdown]
# **发现**：实测量形显示，成交量在开、收盘附近集中，午间减少，因此 U 形来自观测，而非预设。各日浅色线在均值周围的分散程度，则是 VWAP 交易台实际面对的逐日预测不确定性。它比平滑的参数曲线所暗示的更宽，这也正是现实中 VWAP 跟踪不可能完美的原因。


# %% [markdown]
# <a id="volume-curve-alignment-helper"></a>
#
# ### 对齐成交量曲线的辅助函数
#
# 将任意输入的成交量曲线重采样到执行网格，使 VWAP 计划能够使用任意粒度的预测。


# %%
def normalize_volume_curve(volume_curve: np.ndarray, n_intervals: int) -> np.ndarray:
    # 中文说明
    # 将任意输入曲线匹配到目标执行网格。
    """Match any input curve to the target execution grid."""
    curve = np.asarray(volume_curve, dtype=float)
    if curve.ndim != 1 or curve.size == 0:
        raise ValueError("volume_curve must be a non-empty one-dimensional array")
    if not np.isfinite(curve).all() or (curve < 0).any() or curve.sum() <= 0:
        raise ValueError("volume_curve must contain finite nonnegative values with positive sum")
    curve = curve / curve.sum()
    if len(curve) == n_intervals:
        return curve

    aligned_curve = np.interp(
        np.linspace(0, 1, n_intervals),
        np.linspace(0, 1, len(curve)),
        curve,
    )
    return aligned_curve / aligned_curve.sum()


# %% [markdown]
# <a id="convert-a-volume-curve-into-an-execution-schedule"></a>
#
# ### 将成交量曲线转换为执行计划


# %%
def build_vwap_schedule(
    total_shares: int,
    start_time: datetime,
    end_time: datetime,
    interval_minutes: int,
    volume_curve: np.ndarray,
) -> pl.DataFrame:
    # 中文说明
    # 按预计的日内成交量分布分配股份。
    """Allocate shares in proportion to the expected intraday volume profile."""
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    times = build_time_grid(start_time, end_time, interval_minutes)
    n_intervals = len(times)
    weights = normalize_volume_curve(volume_curve, n_intervals)
    shares_float = total_shares * weights
    shares_int = np.floor(shares_float).astype(int)

    remainder = total_shares - shares_int.sum()
    if remainder > 0:
        fractions = shares_float - shares_int
        top_idx = np.argsort(fractions)[-int(remainder) :]
        shares_int[top_idx] += 1

    cumulative = np.cumsum(shares_int)
    return pl.DataFrame(
        {
            "timestamp": times,
            "shares": shares_int,
            "volume_weight": weights,
            "cumulative": cumulative,
            "pct_complete": cumulative / total_shares,
        }
    )


# %% [markdown]
# <a id="vwap-summary-helper"></a>
#
# ### VWAP 汇总辅助函数


# %%
def summarize_vwap(algo) -> dict:
    # 中文说明
    # 生成简明的 VWAP 计划汇总。
    """Create a compact VWAP schedule summary."""
    return {
        "algorithm": "VWAP",
        "total_shares": algo.total_shares,
        "n_intervals": len(algo.schedule),
        "interval_minutes": algo.interval_minutes,
        "max_shares_interval": algo.schedule["shares"].max(),
        "min_shares_interval": algo.schedule["shares"].min(),
    }


# %% [markdown]
# <a id="vwap-class-definition"></a>
#
# ### VWAP 类定义


# %%
class VWAPAlgorithm:
    # 中文说明
    # 成交量加权平均价格执行算法。
    """Volume-Weighted Average Price execution algorithm."""

    def __init__(
        self,
        total_shares: int,
        start_time: datetime,
        end_time: datetime,
        volume_curve: np.ndarray | None = None,
        interval_minutes: int = 5,
    ):
        self.total_shares = total_shares
        self.start_time = start_time
        self.end_time = end_time
        self.interval_minutes = interval_minutes
        if volume_curve is None:
            raise ValueError("VWAP requires a measured volume_curve (the empirical profile).")
        self.schedule = build_vwap_schedule(
            total_shares=self.total_shares,
            start_time=self.start_time,
            end_time=self.end_time,
            interval_minutes=self.interval_minutes,
            volume_curve=volume_curve,
        )
        self.volume_curve = self.schedule["volume_weight"].to_numpy()

    def get_target_at_time(self, current_time: datetime) -> int:
        return latest_cumulative_target(self.schedule, current_time)

    def summary(self) -> dict:
        return summarize_vwap(self)


# %%
# 使用实测日内量形驱动的 VWAP 计划示例
vwap = VWAPAlgorithm(
    total_shares=ORDER_SHARES,
    start_time=start,
    end_time=end,
    volume_curve=base_curve,
    interval_minutes=15,
)

# 显示文字：VWAP 计划汇总：
print("VWAP Schedule Summary:")
for k, v in vwap.summary().items():
    print(f"  {k}: {v}")

if vwap.schedule["shares"].sum() != vwap.total_shares:
    raise ValueError("The VWAP schedule must allocate exactly the parent order")

# %% [markdown]
# **读表**：股数最多与最少的区间之间的差距，就是 U 形曲线换算为股数后的结果。每个区间的股数都来自预测，因此预测中的任何误差也会传递到计划中。

# %%
# 比较 TWAP 与 VWAP 的执行计划
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Shares per Interval", "Cumulative Execution"],
    vertical_spacing=0.1,
)

# TWAP 作为中性基准。
twap_times = twap.schedule["timestamp"].to_list()
_ = fig.add_bar(
    x=twap_times,
    y=twap.schedule["shares"].to_list(),
    name="TWAP",
    marker_color=COLORS["neutral"],
    row=1,
    col=1,
)
_ = fig.add_scatter(
    x=twap_times,
    y=twap.schedule["pct_complete"].to_list(),
    mode="lines",
    name="TWAP Cumulative",
    line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    row=2,
    col=1,
)

# %% [markdown]
# <a id="add-vwap-schedule-overlay"></a>
#
# #### 叠加 VWAP 计划

# %%
# VWAP 是这里重点考察的计划。
vwap_times = vwap.schedule["timestamp"].to_list()
_ = fig.add_bar(
    x=vwap_times,
    y=vwap.schedule["shares"].to_list(),
    name="VWAP",
    marker_color=COLORS["blue"],
    row=1,
    col=1,
)
_ = fig.add_scatter(
    x=vwap_times,
    y=vwap.schedule["pct_complete"].to_list(),
    mode="lines",
    name="VWAP Cumulative",
    line=dict(color=COLORS["blue"], width=2),
    row=2,
    col=1,
)

fig.update_yaxes(tickformat=".0%", row=2, col=1)
# 显示文字：每个 `{INTERVAL_MINUTES}` 分钟区间的股数
fig.update_yaxes(title_text=f"Shares per {INTERVAL_MINUTES}-minute interval", row=1, col=1)
# 显示文字：订单完成比例
fig.update_yaxes(title_text="Order completed", row=2, col=1)
# 显示文字：执行时间（美东时间）
fig.update_xaxes(title_text="Execution time (ET)", tickformat="%H:%M", row=2, col=1)
# 显示文字：VWAP 将 `{profile_symbol}` 的更多股份移至流动性较好的开盘及收盘时段
fig.update_layout(
    title=f"VWAP shifts {profile_symbol} shares toward the liquid open and close",
    height=600,
    barmode="group",
)
# 显示文字：上图按区间画出成对柱形：TWAP 各处相等，VWAP 在开、收盘较高，午间较低。下图为累计完成曲线，TWAP 呈直线，VWAP 在两端较陡、中间较平。
show_plotly_with_alt(
    fig,
    "Upper panel: paired bars per interval, TWAP flat and VWAP taller at the open and close and "
    "shorter through midday. Lower panel: their completion curves, TWAP a straight line and VWAP "
    "steeper at both ends and flatter in the middle.",
)

# %% [markdown]
# **发现**：VWAP 在午间成交低谷减少执行股数，将更多风险移到开、收盘区间。相较于 TWAP，它接受成交量预测风险，以降低市场清淡时自身订单预期占用的流动性。

# %% [markdown]
# <a id="part-3-executing-against-a-real-trading-day"></a>
#
# ## 第三部分：在真实交易日执行
#
# 现在用真实纳斯达克 100 交易日的区间价格和成交量模拟 TWAP 与 VWAP，并将实际模拟成交均价与该日的市场 VWAP 比较。


# %%
def shares_from_profile(profile: np.ndarray, total_shares: int) -> np.ndarray:
    # 中文说明
    # 按给定分布在各区间分配整数股。
    """Allocate integer shares across intervals in proportion to a profile."""
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    weights = normalize_volume_curve(profile, len(profile))
    raw = total_shares * weights
    shares = np.floor(raw).astype(int)
    remainder = total_shares - int(shares.sum())
    if remainder > 0:
        top_idx = np.argsort(raw - shares)[-remainder:]
        shares[top_idx] += 1
    return shares


# %% [markdown]
# <a id="execute-a-schedule-against-real-interval-prices-and-volumes"></a>
#
# ### 根据真实的区间价格与成交量执行计划
#
# 在平方根规律下，参与率的分母使用区间**实际市场成交量**：同样的子单，在大成交量区间支付的冲击低于午间低谷。这是 VWAP 旨在利用的参与率优势。


# %%
def execute_day(
    shares: np.ndarray,
    price_path: np.ndarray,
    volume_path: np.ndarray,
    impact_bps: float,
) -> tuple[float, np.ndarray]:
    # 中文说明
    # 针对给定的股数计划，返回（实际模拟成交 VWAP，各区间执行价格）。
    """Return (realized VWAP, per-interval execution price) for a share schedule."""
    if not (len(shares) == len(price_path) == len(volume_path)):
        raise ValueError("shares, price_path, and volume_path must have equal length")
    if shares.sum() <= 0 or (shares < 0).any():
        raise ValueError("shares must be nonnegative with a positive total")
    if not np.isfinite(price_path).all() or not np.isfinite(volume_path).all():
        raise ValueError("price and volume paths must be finite")
    if (price_path <= 0).any() or (volume_path < 0).any():
        raise ValueError("prices must be positive and volumes nonnegative")
    interval_volume = np.maximum(volume_path.astype(float), 1.0)
    participation = np.maximum(shares, 0) / interval_volume
    impact_fraction = impact_bps / 10_000 * np.sqrt(participation)
    exec_price = price_path * (1 + impact_fraction)
    realized_vwap = float((exec_price * shares).sum() / shares.sum())
    return realized_vwap, exec_price


# %% [markdown]
# <a id="market-vwap-benchmark"></a>
#
# ### 市场 VWAP 基准
#
# 基准按各区间实际成交量占比加权其观测价格。在预定计划执行后才使用这一基准。


# %%
def market_vwap_of(price_path: np.ndarray, volume_path: np.ndarray) -> float:
    # 中文说明
    # 交易时段内实际成交的成交量加权平均价格。
    """Volume-weighted average price actually traded over the session."""
    if len(price_path) != len(volume_path) or len(price_path) == 0:
        raise ValueError("price_path and volume_path must have equal positive length")
    if not np.isfinite(price_path).all() or not np.isfinite(volume_path).all():
        raise ValueError("price and volume paths must be finite")
    if (price_path <= 0).any() or (volume_path < 0).any() or volume_path.sum() <= 0:
        raise ValueError("prices must be positive and volumes nonnegative with positive total")
    return float((price_path * volume_path).sum() / volume_path.sum())


# %%
# 在执行网格上构建两种计划，并在一个真实交易日运行。
twap_shares = shares_from_profile(np.ones(N_BUCKETS), ORDER_SHARES)
vwap_shares = shares_from_profile(base_curve, ORDER_SHARES)

demo_day = execution_days[0]
demo_price, demo_volume = paths_by_day[demo_day]
demo_start, demo_end = session_grid(demo_day)
demo_times = build_time_grid(demo_start, demo_end, INTERVAL_MINUTES)

market_vwap = market_vwap_of(demo_price, demo_volume)
twap_realized, twap_exec_price = execute_day(twap_shares, demo_price, demo_volume, IMPACT_BPS)
vwap_realized, vwap_exec_price = execute_day(vwap_shares, demo_price, demo_volume, IMPACT_BPS)

twap_vs_benchmark = (twap_realized / market_vwap - 1) * 10000
vwap_vs_benchmark = (vwap_realized / market_vwap - 1) * 10000

print(f"Session: {demo_day} ({profile_symbol})")
print("=" * 50)
# 显示文字：市场 VWAP：`{market_vwap:.4f}` 美元
print(f"Market VWAP:    ${market_vwap:.4f}")
# 显示文字：TWAP 模拟成交均价：`{twap_realized:.4f}` 美元（相对于市场 VWAP 为 `{twap_vs_benchmark:+.1f}` 个基点）
print(f"TWAP Realized:  ${twap_realized:.4f} ({twap_vs_benchmark:+.1f} bps vs VWAP)")
# 显示文字：VWAP 模拟成交均价：`{vwap_realized:.4f}` 美元（相对于市场 VWAP 为 `{vwap_vs_benchmark:+.1f}` 个基点）
print(f"VWAP Realized:  ${vwap_realized:.4f} ({vwap_vs_benchmark:+.1f} bps vs VWAP)")

# %% [markdown]
# **解读比较**：两种计划在同一天交易相同股数，因此差异完全来自各自选择的交易时点。符号表明最终均价在当日均价哪一侧，幅度表明差了多少。但只考察一个交易日，两者中任何一个都可能碰巧更接近基准，所以第四部分会运行全部留出交易日。

# %%
# 将真实交易日上的执行过程可视化
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price Path & Executions", "Cumulative Fill"],
    vertical_spacing=0.1,
)

_ = fig.add_scatter(
    x=demo_times,
    y=demo_price,
    mode="lines",
    name="Market Price",
    line=dict(color=COLORS["neutral"], width=1),
    row=1,
    col=1,
)

# %% [markdown]
# <a id="realized-benchmark-comparison"></a>
#
# #### 比较实际模拟成交与基准

# %%
for name, value, color, dash in (
    ("Market VWAP", market_vwap, COLORS["amber"], "dash"),
    (f"TWAP realized ({twap_vs_benchmark:+.1f} bps)", twap_realized, COLORS["neutral"], "dot"),
    (f"VWAP realized ({vwap_vs_benchmark:+.1f} bps)", vwap_realized, COLORS["blue"], "dash"),
):
    fig.add_scatter(
        x=[demo_times[0], demo_times[-1]],
        y=[value, value],
        mode="lines",
        name=name,
        line=dict(color=color, width=2, dash=dash),
        row=1,
        col=1,
    )

# %% [markdown]
# <a id="cumulative-fill-comparison"></a>
#
# #### 比较累计成交


# %%
_ = fig.add_scatter(
    x=demo_times,
    y=np.cumsum(twap_shares) / ORDER_SHARES,
    mode="lines",
    name="TWAP Fill",
    line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    row=2,
    col=1,
)
_ = fig.add_scatter(
    x=demo_times,
    y=np.cumsum(vwap_shares) / ORDER_SHARES,
    mode="lines",
    name="VWAP Fill",
    line=dict(color=COLORS["blue"], width=2),
    row=2,
    col=1,
)
# 显示文字：执行时间（美东时间）
fig.update_xaxes(title_text="Execution time (ET)", tickformat="%H:%M", row=2, col=1)
# 显示文字：执行价格（美元）
fig.update_yaxes(title_text="Execution price (USD)", tickprefix="$", row=1, col=1)
# 显示文字：订单完成比例
fig.update_yaxes(title_text="Order completed", tickformat=".0%", row=2, col=1)
# 显示文字：两种计划在同一个留出交易日的执行：`{demo_day}`
fig.update_layout(
    title=f"Both schedules against one held-out session, {demo_day}",
    height=600,
)
# 显示文字：上图展示当日价格路径，三条水平线分别标示市场 VWAP 及两种计划的模拟成交均价。下图展示累计成交随时间的变化。相对于 TWAP 的直线，VWAP 在开、收盘较陡，午间较平。
show_plotly_with_alt(
    fig,
    "Upper panel: the session's price path with three horizontal lines marking the market VWAP "
    "and each schedule's realized average price. Lower panel: cumulative fill against time, with "
    "the VWAP curve steeper at the open and close and flatter through midday than the straight "
    "TWAP line.",
)

# %% [markdown]
# **读图**：下图展示了各计划选择在什么时点承担执行敞口。VWAP 更集中在早盘与尾盘完成订单，因此午间承担的仓位较少，更多成交发生在市场成交量对基准影响最大的时段。

# %% [markdown]
# <a id="part-4-cross-session-distribution"></a>
#
# ## 第四部分：跨交易日的分布
#
# 一个交易日可能单凭运气就偏向任一种计划。因此在全部留出交易日运行两种计划，比较相对于每日市场 VWAP 的滑点*分布*。驱动 VWAP 的量形在更早的窗口估计，所以这是对预测的样本外检验。


# %%
def run_across_days(
    days: list,
    paths: dict,
    twap_shares: np.ndarray,
    vwap_shares: np.ndarray,
    impact_bps: float,
) -> pl.DataFrame:
    # 中文说明
    # 在每个真实交易日执行两种计划，收集相对于市场 VWAP 的滑点。
    """Execute both schedules on each real session and collect slippage vs VWAP."""
    rows = []
    for d in days:
        price_path, volume_path = paths[d]
        mkt = market_vwap_of(price_path, volume_path)
        twap_realized, _ = execute_day(twap_shares, price_path, volume_path, impact_bps)
        vwap_realized, _ = execute_day(vwap_shares, price_path, volume_path, impact_bps)
        rows.append(
            {
                "session_date": d,
                "twap_vs_market_bps": (twap_realized / mkt - 1) * 10000,
                "vwap_vs_market_bps": (vwap_realized / mkt - 1) * 10000,
            }
        )
    return pl.DataFrame(rows)


# %%
session_results = run_across_days(
    execution_days,
    paths_by_day,
    twap_shares,
    vwap_shares,
    IMPACT_BPS,
)

# %% [markdown]
# 四项指标回答的问题不同，结论也可能不一致。带符号均值表示计划是否系统性地高于或低于基准成交。标准差、平均绝对误差以及最差单日结果衡量的是偏离多远，而不问方向。一项计划可能在正、负两个方向都偏离很大，但程度相似，因此平均值仍接近零。

# %% [markdown]
# <a id="benchmark-tracking-metrics"></a>
#
# ### 基准跟踪指标
#
# 计划的带符号偏差可以看似有利，同时却经常大幅偏离基准。因此，将偏差与基于距离的跟踪误差分开报告。


# %%
def summarize_tracking(results: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 分别汇总各计划相对市场 VWAP 的有符号偏差与距离。
    """Summarize signed bias and distance from market VWAP for each schedule."""
    rows = []
    for algorithm in ("TWAP", "VWAP"):
        values = results[f"{algorithm.lower()}_vs_market_bps"].to_numpy()
        rows.append(
            {
                "algorithm": algorithm,
                "mean_bias_bps": values.mean(),
                "tracking_std_bps": values.std(ddof=1),
                "mae_bps": np.abs(values).mean(),
                "rmse_bps": np.sqrt(np.mean(values**2)),
                "worst_abs_bps": np.abs(values).max(),
            }
        )
    return pl.DataFrame(rows)


# %%
tracking_summary = summarize_tracking(session_results)
# 显示文字：留出期跟踪汇总：`{session_results.height}` 个 `{profile_symbol}` 交易日
print(f"Held-out tracking summary: {session_results.height} {profile_symbol} sessions")
tracking_summary

# %%
# 将结果可视化
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=["TWAP", "VWAP"],
)

all_slippage = np.concatenate(
    [
        session_results["twap_vs_market_bps"].to_numpy(),
        session_results["vwap_vs_market_bps"].to_numpy(),
    ]
)
hist_start = float(np.floor(all_slippage.min() / 5) * 5)
hist_end = float(np.ceil(all_slippage.max() / 5) * 5)
bin_size = max(5.0, (hist_end - hist_start) / 12)

_ = fig.add_histogram(
    x=session_results["twap_vs_market_bps"].to_list(),
    xbins=dict(start=hist_start, end=hist_end, size=bin_size),
    name="TWAP",
    marker_color=COLORS["neutral"],
    row=1,
    col=1,
)

_ = fig.add_histogram(
    x=session_results["vwap_vs_market_bps"].to_list(),
    xbins=dict(start=hist_start, end=hist_end, size=bin_size),
    name="VWAP",
    marker_color=COLORS["blue"],
    row=1,
    col=2,
)

# %% [markdown]
# <a id="shared-benchmark-and-bias-markers"></a>
#
# #### 共用的基准线与偏差标记

# %%
# 零代表完全跟踪基准，各色虚线表示带符号的平均偏差。
twap_mean = session_results["twap_vs_market_bps"].mean()
vwap_mean = session_results["vwap_vs_market_bps"].mean()
for column in (1, 2):
    fig.add_vline(x=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=column)

fig.add_vline(x=twap_mean, line_dash="dash", line_color=COLORS["slate"], row=1, col=1)
fig.add_vline(x=vwap_mean, line_dash="dash", line_color=COLORS["blue"], row=1, col=2)

# 显示文字：相对市场 VWAP 的滑点（基点）
fig.update_xaxes(title_text="Slippage vs market VWAP (bps)", range=[hist_start, hist_end])
# 显示文字：留出期交易日数
fig.update_yaxes(title_text="Held-out sessions", row=1, col=1)
# 显示文字：留出期相对基准的滑点，每个交易日一个观测
fig.update_layout(
    title="Held-out benchmark slippage, one session per observation",
    height=400,
    showlegend=False,
)
# 显示文字：两幅直方图共用坐标轴，分别展示 TWAP（左）和 VWAP（右）相对市场 VWAP 的滑点。两者的中心都接近零；VWAP 的分布明显更窄，两个方向的尾部也更短。
show_plotly_with_alt(
    fig,
    "Two histograms of slippage against market VWAP on a shared axis, TWAP on the left and VWAP "
    "on the right. Both centre near zero; the VWAP distribution is visibly narrower and its tails "
    "reach less far in both directions.",
)

# %% [markdown]
# **读直方图**：两图使用相同坐标轴，因此宽度可直接比较。点线代表与基准完全一致，虚线表示各计划自身的均值。两种分布的主要区别是宽度而非中心；分布较窄说明成交价格相对基准更可预测，不能据此称成交价更便宜。

# %% [markdown]
# <a id="part-5-choosing-between-them-and-what-comes-after"></a>
#
# ## 第五部分：如何选择，以及后续的扩展
#
# 选择取决于一个问题：有没有值得采用的成交量预测？流动性好的股票若有稳定的日内模式，VWAP 就有参考依据。反之，交易稀少的标的、预定有重大事件的日子，或量形随消息改变的市场，都未必能提供这种条件，此时 TWAP 不依赖预测的特点就会成为优势。
#
# 下面三种变体分别放宽一项假设：
#
# - **自适应 VWAP** 随交易日推进重新估计剩余时段的量形，无须始终依赖开盘前预测。`08_ml_dynamic_execution` 将实现一个例子。
# - **成交量参与率算法**放弃固定日程，始终按实际发生的成交量交易固定比例。参与率可精确控制，完成时间则无法预定，清淡日里订单可能无法做完。
# - **实施差额**改变的是基准。它以作出交易决策时的价格来衡量执行，而非以全天均价衡量；因此慢慢交易本身成为一种风险。订单执行期间价格朝不利方向变动，在决策价基准之下是成本，但在这里的日均价基准下不可见。`05_almgren_chriss_optimal_execution` 所优化的正是这种权衡。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **按可用流动性的比例分配订单，而非按时间比例分配。** 市场冲击与 $\sqrt{\text{shares}/\text{interval volume}}$ 成正比，因此同样规模的子单在清淡时段的每股冲击成本高于活跃时段。按日内成交量分布安排交易，可使这一比率在各时段大致保持不变。
#
# 2. **用一个时间窗口估计成交量分布，在另一个窗口检验预测。** 如果用拟合所用的同一批交易日评估成交量分布，结果总会显得很好。以固定日期划分估计期和检验期，才能用本笔记本的比较结果检验预测表现，而不只是描述拟合结果。
#
# 3. **根据多个交易日的结果分布评估执行计划，不能只看一天。** 在任何单个交易日，两种计划都有可能碰巧占优。应报告跨交易日的离散程度，并将平均偏差与离散程度分开解读。一项计划即使平均而言接近基准，在基准两侧的偏离也可能都很大。
#
# 4. **相对基准的偏差分布更窄，不代表成交价更优。** 两种计划都以当日市场成交量加权均价为基准，因此跟踪得越紧，说明成交价越能稳定地接近当日市场均价。如果改用决策时的价格作为基准，缓慢执行本身就构成风险。
#
# 5. **可预测性使执行计划既可受监督，也可能被利用。** 交易台能否遵循 VWAP 计划之所以可以核查，也正是其他市场参与者能够预判大额 VWAP 订单执行节奏的原因。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只考察了一只证券、一个季度和一种订单规模。对于流动性较差的标的，日内成交量分布的噪声会更大，相同规模订单的参与率也会更高。
# - 冲击系数是直接设定的，未经过校准。两种计划使用相同的系数，因此该设定影响比较中的成本水平，不改变比较结果的方向。
# - 冲击按各区间的实际市场成交量计算，并假定其中已包含模拟订单自身的成交股数。在真实市场中，这种规模的订单会改变用来衡量其冲击的市场成交量。
# - 模拟假定每笔子单都按所在区间的成交量加权均价成交。实际执行时，成交价取决于每一笔撮合，子单也可能无法成交。
# - 在整个估计窗口内，对各交易日相应时段的成交量占比取平均，得到一条日内成交量分布曲线。该曲线未针对星期几、指数相关事件或到期日作调整。
#
# **下一步**：`05_almgren_chriss_optimal_execution` 推导在执行成本与时机风险之间取得最优权衡的计划，其目标不同于跟踪基准。`08_ml_dynamic_execution` 则随交易日推进重新估计成交量预测。
