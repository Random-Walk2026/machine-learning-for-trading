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
# <a id="ml4t-library-volume-participation-limits"></a>
#
# # ML4T 库：成交量参与率上限
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本演示如何使用 ml4t.backtest.execution 中的 **VolumeParticipationLimit** 模拟机构订单的实际执行约束：
#
# 1. **成交量参与率的概念**：机构为何要限制自身交易对市场的影响。
# 2. **VolumeParticipationLimit 接口**：参数及其行为。
# 3. **跨多根行情柱部分成交**：大额订单如何自动拆分。
# 4. **参与率比较**：保守、标准与激进三种上限。
# 5. **实际情景**：在成交量约束下执行大额订单。
# 6. **与冲击模型结合**：完整模拟订单执行过程。
#
# **核心认识**：机构大单若要瞬间全部成交，就必然会推动市场价格。成交量参与率上限使订单根据可用流动性分散到多根行情柱上成交，从而体现实际的执行约束。
#
# **学习目标**
#
# - 解释交易台为何将每根行情柱内的成交数量限制为该柱可用成交量的一定比例。
# - 解读 ML4T 执行经纪模块返回的 `ExecutionResult` 字段。
# - 在不同参与率上限下，模拟订单跨行情柱、跨交易日部分成交的过程。
# - 将数量限制与计入市场冲击的成交定价结合起来。
#
# **书中位置：**第 18 章第 18.5 节（用执行算法实施控制）。
#
# **预备知识：**冲击模型接口见 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb)，按基准安排执行进度的逻辑见 [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb)。

# %% [markdown]
# <a id="imports--setup"></a>
#
# ## 导入与设置

# %%
# 中文说明
# ML4T 成交量参与率：根据纳斯达克 100 成分股的真实流动性施加执行约束。
"""ML4T Volume Participation - Realistic execution constraints on real NASDAQ-100 liquidity."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest.execution import (
    SquareRootImpact,
    VolumeParticipationLimit,
)
from plotly.subplots import make_subplots

from data import load_nasdaq100_bars
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 用 AlgoSeek 纳斯达克 100 成分股的分钟行情构造真实的日内区间序列，每个区间包含成交量和价格，再沿序列执行一笔母单。参与率上限作用于每个区间的*实际*成交量，因此完成时间和实现的成交价格完全由真实流动性决定。整本笔记本没有使用人工合成的成交量曲线。

# %% tags=["parameters"]
EXEC_SYMBOLS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META"]  # 流动性较好的纳斯达克 100 成分股
PRIMARY_SYMBOL = "AAPL"  # 沿该标的的真实交易时段逐步执行订单
TAQ_START_DATE = "2021-10-01"
TAQ_END_DATE = "2021-12-31"
INTERVAL_MINUTES = 15  # 执行时间网格；09:30–16:00，每个交易时段有 26 个区间
CALIBRATION_SESSIONS = 20  # 开始执行前，用于估计日均成交量的完整交易时段
ORDER_PCT_ADV = 0.5  # 母单规模占实测日均成交量的比例
PARTICIPATION_RATES = [0.05, 0.10, 0.25]
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="part-1-why-volume-participation-limits"></a>
#
# ## 第 1 部分：为什么要限制成交量参与率？
#
# 机构交易员面临一项根本约束：**当成交量占市场的比例超过一定程度，你的交易就会推动价格朝不利方向变动。**
#
# <a id="the-problem"></a>
#
# ### 问题所在
#
# 冲击大小取决于订单占当日市场成交量的比例。订单若只占日成交量的低个位数百分比，市场可以消化，几乎看不到痕迹。接近十分之一时，随着交易台逐步执行订单，价格会朝不利方向移动。订单若接近全天成交量的一半，就不可能以接近订单到达时的价格全部成交。
#
# <a id="industry-practice"></a>
#
# ### 行业惯例
#
# 机构交易台常将参与率限制在百分之十几到几十的较低或中等区间，具体选择取决于速度与冲击之间的权衡。隐蔽执行采用较低上限，尽量减少对市场的影响，接受较长的执行时间。标准上限在两者之间取平衡。激进上限可以快速完成订单，但要付出代价，通常只用于流动性很强的标的或紧急情形。本文比较的三种上限均在参数单元中设置，并在下方各图中标出。

# %%
# 演示 VolumeParticipationLimit 接口
limit = VolumeParticipationLimit(max_participation=0.10)

# 显示文字：VolumeParticipationLimit 的配置
print("VolumeParticipationLimit Configuration")
print("=" * 50)
# 显示文字：最高参与率：`{limit.max_participation:.0%}`
print(f"Max Participation Rate: {limit.max_participation:.0%}")
# 显示文字：最低成交量门槛：`{limit.min_volume:,.0f}`
print(f"Min Volume Threshold:   {limit.min_volume:,.0f}")

# 计算示例
order_qty = 50_000  # 股
bar_volume = 100_000  # 股
price = 150.0

result = limit.calculate(order_qty, bar_volume, price)

# 显示文字：示例：订单 `{order_qty:,}` 股，行情柱成交量 `{bar_volume:,}` 股
print(f"\nExample: {order_qty:,} share order, {bar_volume:,} bar volume")
# 显示文字：最多可成交（10%）：`{bar_volume * 0.1:,.0f}` 股
print(f"  Max fillable (10%):  {bar_volume * 0.10:,.0f} shares")
# 显示文字：可成交数量：`{result.fillable_quantity:,.0f}` 股
print(f"  Fillable quantity:   {result.fillable_quantity:,.0f} shares")
# 显示文字：剩余数量：`{result.remaining_quantity:,.0f}` 股
print(f"  Remaining quantity:  {result.remaining_quantity:,.0f} shares")
# 显示文字：参与率：`{result.participation_rate:.1%}`
print(f"  Participation rate:  {result.participation_rate:.1%}")
# 显示文字：是否部分成交：`{result.is_partial}`
print(f"  Is partial fill:     {result.is_partial}")

# %%
# 显示文字：**观察结果**：一笔 `{order_qty:,.0f}` 股的母单遇到成交量为 `{bar_volume:,.0f}` 股的行情柱时，在 `{limit.max_participation:.0%}` 的参与率上限下只能执行 `{result.fillable_quantity:,.0f}` 股。
display(
    Markdown(
        f"**Finding**: A {order_qty:,.0f}-share parent order facing a "
        f"{bar_volume:,.0f}-share bar releases only "
        f"{result.fillable_quantity:,.0f} shares under a "
        f"{limit.max_participation:.0%} participation cap."
    )
)

# %% [markdown]
# <a id="part-2-the-executionresult-object"></a>
#
# ## 第 2 部分：ExecutionResult 对象
#
# VolumeParticipationLimit 计算可成交数量后，会返回一个 `ExecutionResult`，其中包含完整的执行明细：
#
# ```python
# @dataclass
# class ExecutionResult:
#     fillable_quantity: float    # Shares that can fill this bar
#     remaining_quantity: float   # Shares queued for next bar
#     adjusted_price: float       # Price (may include impact)
#     impact_cost: float          # Market impact cost
#     participation_rate: float   # Actual % of volume used
# ```
#
# <!-- ml4t-zh-fence:2a69e8f0147f9ce8 -->
# **代码注释（中文对照）**
#
# - 第 3 行：当前行情柱可成交的股数
# - 第 4 行：排队递延至下一根行情柱的股数
# - 第 5 行：价格（可能包含冲击）
# - 第 6 行：市场冲击成本
# - 第 7 行：实际占用的市场成交量百分比
# <!-- /ml4t-zh-fence -->

# %%
# 演示在 10% 参与率上限下的不同执行情景。
limit = VolumeParticipationLimit(max_participation=0.10)
price = 100.0

scenarios = [
    ("Small order (within limit)", 5_000, 100_000),
    ("Medium order (at limit)", 10_000, 100_000),
    ("Large order (exceeds limit)", 50_000, 100_000),
    ("Very large order (5x limit)", 100_000, 100_000),
    ("Low volume bar", 10_000, 10_000),
    ("No volume data", 10_000, None),
]

scenario_rows = []
for name, order_qty, volume in scenarios:
    result = limit.calculate(order_qty, volume, price)
    scenario_rows.append(
        {
            "scenario": name,
            "order_qty": order_qty,
            "bar_volume": volume,
            "fill_qty": result.fillable_quantity,
            "remaining_qty": result.remaining_quantity,
            "participation_rate": result.participation_rate if volume else None,
        }
    )

scenarios_df = pl.DataFrame(scenario_rows)
scenarios_df

# %% [markdown]
# **观察结果**：`ExecutionResult` 将限制规则转化成可供跟踪的执行状态。当眼前的流动性无法安全消化订单时，剩余数量就是经纪模块需要排入下一根行情柱的数量。

# %% [markdown]
# <a id="part-3-real-intraday-liquidity"></a>
#
# ## 第 3 部分：真实日内流动性
#
# 参与率上限要对照*真实的*流动性才有意义。这里读取 AlgoSeek 的纳斯达克 100 成分股分钟行情，聚合到 15 分钟的执行网格，再为一只流动性较好的股票构造连续的区间序列。每个区间都带有实际成交量和成交量加权价格。母单沿这一真实序列逐个区间执行。


# %%
def load_intraday_panel(
    symbols: list[str],
    start_date: str,
    end_date: str,
    interval_minutes: int,
) -> pl.DataFrame:
    # 中文说明
    # 将常规交易时段的分钟行情聚合为日内执行网格。
    """Aggregate regular-session minute bars onto an intraday execution grid."""
    session_start = 9 * 60 + 30  # 将 09:30 表示为从当天零时起的分钟数
    session_end = 16 * 60  # 16:00
    return (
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
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32)
        )
        .filter(
            (pl.col("minute_of_day") >= session_start) & (pl.col("minute_of_day") < session_end)
        )
        .with_columns(timestamp=pl.col("timestamp").dt.truncate(f"{interval_minutes}m"))
        .group_by("symbol", "timestamp")
        .agg(
            volume=pl.col("volume").sum(),
            price=(pl.col("last_trade_price") * pl.col("volume")).sum() / pl.col("volume").sum(),
        )
        .with_columns(session=pl.col("timestamp").dt.date())
        .sort("symbol", "timestamp")
        .collect()
    )


# %%
panel = load_intraday_panel(EXEC_SYMBOLS, TAQ_START_DATE, TAQ_END_DATE, INTERVAL_MINUTES)

# 使用已结束的交易时段校准，严格在校准期之后开始执行。
seq = panel.filter(pl.col("symbol") == PRIMARY_SYMBOL).sort("timestamp")
sessions = seq["session"].unique(maintain_order=True).to_list()
calibration_sessions = sessions[:CALIBRATION_SESSIONS]
execution_sessions = sessions[CALIBRATION_SESSIONS:]
calibration = seq.filter(pl.col("session").is_in(calibration_sessions))
execution = seq.filter(pl.col("session").is_in(execution_sessions))

adv = float(calibration.group_by("session").agg(dv=pl.col("volume").sum())["dv"].mean())
order_shares = int(round(ORDER_PCT_ADV * adv))

# 显示文字：主要标的：`{PRIMARY_SYMBOL}`
print(f"Primary symbol: {PRIMARY_SYMBOL}")
# 显示文字：校准期：截至 `{calibration_sessions[-1]}` 的 `{len(calibration_sessions)}` 个完整交易时段
print(
    f"Calibration:    {len(calibration_sessions)} completed sessions through "
    f"{calibration_sessions[-1]}"
)
# 显示文字：执行期：从 `{execution_sessions[0]}` 开始，共 `{execution.height:,}` 个区间
print(f"Execution:      {execution.height:,} intervals from {execution_sessions[0]}")
# 显示文字：校准期日均成交量：`{adv:>14,.0f}` 股
print(f"Calibration ADV:{adv:>14,.0f} shares")
# 显示文字：母单：`{order_shares:,}` 股（占日均成交量的 `{ORDER_PCT_ADV:.0%}`）
print(f"Parent order:   {order_shares:,} shares ({ORDER_PCT_ADV:.0%} of ADV)")

# %% [markdown]
# **观察结果**：母单被设为标的实测日均成交量的固定比例，相对于单个交易时段的流动性确实足够大。这时参与率上限才会真正成为约束；小订单在一个区间内即可全部成交，检验不到这一限制。

# %% [markdown]
# <a id="walk-the-parent-order-against-real-intervals"></a>
#
# ### 沿真实交易区间逐步执行母单
#
# 按成交量参与的订单会随着市场逐笔成交而行动。每次市场上有新成交后，子单累计成交量不得超过 `cap × cumulative market
# volume`。把这一连续、可实现的交易过程按 15 分钟聚合，区间结束时的成交量恰好为 `cap × realized interval volume`。因为子单在整个区间内按比例参与成交，其成交价格就是区间 VWAP。模拟在区间开始时并不知道该根行情柱最终的成交量。各次运行之间只改变参与率上限。

# %% [markdown]
# 一个简短的数据框辅助函数计算累计成交股数、成本和完成进度。将这些记账工作单独处理，使笔记本单元中的事件循环保持清晰。


# %%
def execution_frame(rows: list[dict], order_shares: int) -> pl.DataFrame:
    # 中文说明
    # 将成交记录转换为累计执行路径。
    """Convert fill records to a cumulative execution path."""
    df = pl.DataFrame(rows)
    if df.height == 0:
        return df
    return df.with_columns(
        cumulative_shares=pl.col("fill_qty").cum_sum(),
        cumulative_cost=(pl.col("fill_qty") * pl.col("price")).cum_sum(),
    ).with_columns(pct_complete=pl.col("cumulative_shares") / order_shares * 100)


# %% [markdown]
# 逐区间推进时，每个区间都应用库中的限制器，保留事件时间戳，并将未成交的剩余头寸排入下一个实际观测到的区间。


# %%
def participation_walk(
    intervals: pl.DataFrame,
    order_shares: int,
    max_participation: float,
    min_volume: float = 0.0,
) -> pl.DataFrame:
    # 中文说明
    # 沿真实的（成交量、价格）区间序列执行一笔母单。
    """Release a parent order against a real (volume, price) interval sequence."""
    limit = VolumeParticipationLimit(max_participation=max_participation, min_volume=min_volume)
    remaining = order_shares
    rows: list[dict] = []
    sessions = intervals["session"].unique(maintain_order=True).to_list()
    session_index = {session: i for i, session in enumerate(sessions)}
    for i, row in enumerate(intervals.iter_rows(named=True)):
        if remaining <= 0:
            break
        result = limit.calculate(remaining, float(row["volume"]), float(row["price"]))
        if result.fillable_quantity <= 0:
            continue
        rows.append(
            {
                "bar": len(rows),
                "interval": i,
                "session_number": session_index[row["session"]],
                "timestamp": row["timestamp"],
                "bar_volume": float(row["volume"]),
                "price": float(row["price"]),
                "fill_qty": result.fillable_quantity,
                "remaining": result.remaining_quantity,
                "participation": result.participation_rate,
            }
        )
        remaining = result.remaining_quantity
    if remaining > 0:
        # 显示文字：警告：母单尚未完全成交。经过 `{len(rows)}` 个区间后，`{order_shares:,}` 股中仍有 `{remaining:,}` 股未成交（订单完成前数据窗口已用尽）。
        print(
            f"WARNING: parent order not fully filled - {remaining:,} of "
            f"{order_shares:,} shares remain after {len(rows)} intervals "
            f"(data window exhausted before completion)"
        )
    return execution_frame(rows, order_shares)


# %%
# 对同一组真实区间，分别按每种参与率上限逐步模拟执行。
results = {rate: participation_walk(execution, order_shares, rate) for rate in PARTICIPATION_RATES}

# 显示文字：参与率比较
print("Participation Rate Comparison")
# 显示文字：订单：`{order_shares:,}` 股（`{PRIMARY_SYMBOL}`，占日均成交量的 `{ORDER_PCT_ADV:.0%}`）
print(f"Order: {order_shares:,} shares ({PRIMARY_SYMBOL}, {ORDER_PCT_ADV:.0%} of ADV)")
print("=" * 70)
for rate, df in results.items():
    # 显示文字：上限 `{rate:>5.0%}`：用 `{df.height:>3}` 个区间、`{df['session_number'].max() + 1:>2}` 个交易时段完成，平均参与率 `{df['participation'].mean():.1%}`
    print(
        f"{rate:>5.0%} limit: {df.height:>3} intervals to complete, "
        f"{df['session_number'].max() + 1:>2} sessions, "
        f"avg participation: {df['participation'].mean():.1%}"
    )

comparison_df = pl.DataFrame(
    [
        {
            "participation_limit": rate,
            "intervals_to_complete": df.height,
            "sessions_to_complete": df["session_number"].max() + 1,
            "avg_participation": df["participation"].mean(),
            "vwap": df["cumulative_cost"][-1] / df["cumulative_shares"][-1],
        }
        for rate, df in results.items()
    ]
)

# %% [markdown]
# **观察结果**：面对相同的真实流动性，唯一改变的是参与率上限，因此完成订单所需的区间数、交易时段数之差，直接来自对市场成交份额的不同约束。上限越严，同一笔母单就要跨越越多的真实区间和交易时段。

# %% [markdown]
# <a id="plot-completion-paths-by-participation-limit"></a>
#
# ### 绘制各参与率上限下的完成进度

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=["5% Participation", "10% Participation", "25% Participation"],
)

colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

for i, (rate, df) in enumerate(results.items()):
    if df.height == 0:
        continue
    fig.add_scatter(
        x=df["bar"].to_list(),
        y=df["pct_complete"].to_list(),
        mode="lines+markers",
        name=f"{rate:.0%}",
        line=dict(color=colors[i], width=2),
        marker=dict(size=5),
        row=1,
        col=i + 1,
    )
    fig.add_hline(
        y=100,
        line_dash="dash",
        line_color=COLORS["neutral"],
        row=1,
        col=i + 1,
    )

# 显示文字：已执行的区间数
fig.update_xaxes(title_text="Executed interval (count)")
# 显示文字：母单已成交比例（%）
fig.update_yaxes(title_text="Parent order filled (%)", range=[0, 105])
# 显示文字：母单累计成交比例随已执行区间数的变化，每个分图对应一个上限
fig.update_layout(
    title="Cumulative parent-order fill by executed interval, one panel per cap",
    height=400,
    showlegend=False,
)
# 显示文字：三张并列的折线图展示母单累计成交比例如何随已执行区间数变化，每张对应一个参与率上限。所有曲线都从原点上升至顶部表示全部完成的虚线。从左到右，上限逐渐放宽，各图所需的横轴范围缩短了约一个数量级。
show_plotly_with_alt(
    fig,
    "Three side-by-side line charts of cumulative parent-order fill against executed interval, "
    "one panel per participation cap. Every curve climbs from the origin to the dashed "
    "completion line at the top, and the horizontal extent each panel needs shrinks by roughly "
    "an order of magnitude as the cap loosens from left to right.",
)

# %%
summary = {row["participation_limit"]: row for row in comparison_df.iter_rows(named=True)}
clearing = ", ".join(
    f"{row['intervals_to_complete']} intervals ({row['sessions_to_complete']} sessions) "
    f"at a {row['participation_limit']:.0%} cap"
    for row in comparison_df.iter_rows(named=True)
)
# 显示文字：**观察结果**：规模校准为日均成交量一半的订单，其完成情况为 `{clearing}`。较快的执行安排会占用每个区间更多的流动性，因此每笔成交承担的市场冲击风险更高。
display(
    Markdown(
        f"**Finding**: The calibrated half-ADV order clears in {clearing}. "
        "The faster schedule consumes more of each interval's liquidity and "
        "therefore accepts more market-impact risk per fill."
    )
)

# %% [markdown]
# <a id="part-4-large-order-execution-timeline"></a>
#
# ## 第 4 部分：大额订单的执行时间线
#
# 沿同一段真实行情逐步执行，可以得到组合经理实际需要权衡的结果：完成订单所需的区间数和交易时段数、以真实价格计算的实现 VWAP，以及每个区间实际占用的市场成交份额。

# %%
# 汇总各个上限在真实行情中的执行结果。
for rate, df in results.items():
    if df.height == 0:
        continue
    vwap = df["cumulative_cost"][-1] / df["cumulative_shares"][-1]
    # 显示文字：参与率上限 `{rate:.0%}`：
    print(f"\n{rate:.0%} Participation Limit:")
    # 显示文字：完成所需区间数：`{df.height}`
    print(f"  Intervals to complete:  {df.height}")
    # 显示文字：完成所需交易时段数：`{df['session_number'].max() + 1}`
    print(f"  Sessions to complete:   {df['session_number'].max() + 1}")
    # 显示文字：实现 VWAP：`{vwap:.4f}` 美元
    print(f"  Realized VWAP:          ${vwap:.4f}")
    # 显示文字：平均参与率：`{df['participation'].mean():.1%}`
    print(f"  Avg participation:      {df['participation'].mean():.1%}")

# %%
realized = ", ".join(
    f"${row['vwap']:.2f} at a {row['participation_limit']:.0%} cap"
    for row in comparison_df.iter_rows(named=True)
)
# 显示文字：**观察结果**：各上限对应的实现 VWAP 不同（`{realized}`），因为这些执行安排覆盖了不同的市场价格窗口。此类时机或价格漂移风险，与各区间内测量的成交参与份额有所区别。
display(
    Markdown(
        f"**Finding**: Realized VWAP differs across caps ({realized}) because the schedules "
        "span different market-price windows. This timing or drift risk is distinct "
        "from the participation footprint measured within each interval."
    )
)

# %% [markdown]
# <a id="visualize-execution-timeline"></a>
#
# ### 绘制执行时间线

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Cumulative Fill (%)",
        "Fill Size per Interval",
        "Execution Price Path",
        "Participation Rate",
    ],
    vertical_spacing=0.12,
    horizontal_spacing=0.1,
)

colors = {0.05: COLORS["blue"], 0.10: COLORS["amber"], 0.25: COLORS["copper"]}

# %% [markdown]
# <a id="trace-helper-for-the-four-panel-diagnostic"></a>
#
# ### 四幅诊断图共用的绘图辅助函数


# %%
def add_execution_traces(fig, df: pl.DataFrame, rate: float, color: str) -> None:
    name = f"{rate:.0%}"
    bars = df["bar"].to_list()
    marker = dict(color=color, size=4, opacity=0.6)
    panels = [
        (df["pct_complete"].to_list(), "lines", dict(color=color, width=2), 1, 1, True),
        (df["fill_qty"].to_list(), "markers", marker, 1, 2, False),
        (df["price"].to_list(), "lines", dict(color=color, width=1), 2, 1, False),
        ([p * 100 for p in df["participation"].to_list()], "markers", marker, 2, 2, False),
    ]
    for values, mode, style, row, col, showlegend in panels:
        fig.add_scatter(
            x=bars,
            y=values,
            mode=mode,
            name=name,
            row=row,
            col=col,
            showlegend=showlegend,
            line=style if mode == "lines" else None,
            marker=style if mode == "markers" else None,
        )


# %%
for rate, df in results.items():
    if df.height == 0:
        continue
    add_execution_traces(fig, df, rate, colors[rate])

# %%
# 完成执行诊断图的设置
fig.add_hline(y=100, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

fig.update_xaxes(title_text="Interval", row=2, col=1)
fig.update_xaxes(title_text="Interval", row=2, col=2)
fig.update_yaxes(title_text="% Complete", row=1, col=1)
fig.update_yaxes(title_text="Shares", row=1, col=2)
# 显示文字：价格（美元）
fig.update_yaxes(title_text="Price ($)", row=2, col=1)
fig.update_yaxes(title_text="Participation (%)", row=2, col=2)

# 显示文字：各区间的成交进度、成交数量、执行价格与参与率
fig.update_layout(
    title="Fill, fill size, execution price and participation, by interval",
    height=600,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
# 显示文字：四幅图比较三种参与率上限。累计成交图中，最宽松的上限经过短暂的集中执行即到达完成虚线，最严格的上限则近似线性地缓慢爬升，使用的区间数多出数倍。区间成交量图中，最宽松上限的初期成交量很大，随后迅速下降；最严格上限的成交量在整个执行期均较小且均匀。执行价路径在窄幅区间内游走，没有明显趋势。参与率图中，各种安排都在自己的上限位置形成水平直线，只有零星点低于上限。
show_plotly_with_alt(
    fig,
    "Four panels comparing the three participation caps. Cumulative fill: the loosest cap "
    "reaches the dashed completion line in a short burst while the tightest one climbs almost "
    "linearly over several times as many intervals. Fill size per interval: the loosest cap "
    "takes large fills early that decay quickly, while the tightest cap's fills stay small and "
    "even across the whole horizon. Execution price path: the traded price wanders inside a "
    "narrow band with no trend. Participation rate: each schedule holds a flat horizontal line "
    "at its own cap, with only isolated points below it.",
)

# %% [markdown]
# **观察结果**：时间线直观呈现了取舍。保守的上限让订单跨越更多实际区间和交易时段，激进的上限则让每个区间的成交量更大，从而在流动性薄弱时提高发生不利冲击的可能性。

# %% [markdown]
# <a id="part-5-combining-with-market-impact-models"></a>
#
# ## 第 5 部分：与市场冲击模型结合
#
# 为了更完整地模拟真实执行，应结合以下两项：
#
# 1. **VolumeParticipationLimit** 控制每根行情柱上*多少数量*可以成交。
# 2. **MarketImpactModel** 根据参与率调整*成交价格*。
#
# 经纪模块依次应用二者。

# %% [markdown]
# <a id="combined-volume-limit-and-impact-pricing-example"></a>
#
# ### 组合使用成交量限制与冲击定价

# %%
# 演示如何结合成交量限制与市场冲击
volume_limit = VolumeParticipationLimit(max_participation=0.10)
impact_model = SquareRootImpact(coefficient=0.5, volatility=0.02)

# 情景设置
order_qty = 50_000
bar_volume = 100_000
price = 100.0
is_buy = True

# 第 1 步：应用成交量限制
exec_result = volume_limit.calculate(order_qty, bar_volume, price)
fill_qty = exec_result.fillable_quantity

# 第 2 步：应用市场冲击
impact = impact_model.calculate(fill_qty, price, bar_volume, is_buy)
fill_price = price + impact

# %%
# 显示文字：组合执行模型
print("Combined Execution Model")
print("=" * 60)
# 显示文字：1. 成交量参与率上限（10%）：
print("\n1. Volume Participation Limit (10%):")
# 显示文字：下单数量：`{order_qty:,}` 股
print(f"   Order quantity:     {order_qty:,} shares")
# 显示文字：行情柱成交量：`{bar_volume:,}` 股
print(f"   Bar volume:         {bar_volume:,} shares")
# 显示文字：最多可成交：`{bar_volume * 0.1:,.0f}` 股
print(f"   Max fillable:       {bar_volume * 0.10:,.0f} shares")
# 显示文字：实际成交：`{fill_qty:,.0f}` 股
print(f"   Actual fill:        {fill_qty:,.0f} shares")
# 显示文字：剩余数量：`{exec_result.remaining_quantity:,.0f}` 股
print(f"   Remaining:          {exec_result.remaining_quantity:,.0f} shares")

# 显示文字：2. 市场冲击（平方根模型）：
print("\n2. Market Impact (Square Root):")
# 显示文字：成交数量：`{fill_qty:,.0f}` 股
print(f"   Fill quantity:      {fill_qty:,.0f} shares")
# 显示文字：基础价格：`{price:.4f}` 美元
print(f"   Base price:         ${price:.4f}")
# 显示文字：价格冲击：`{impact:.4f}` 美元（`{impact / price * 10000:.1f}` 个基点）
print(f"   Price impact:       ${impact:.4f} ({impact / price * 10000:.1f} bps)")
# 显示文字：成交价：`{fill_price:.4f}` 美元
print(f"   Fill price:         ${fill_price:.4f}")

# 显示文字：3. 执行总成本：
print("\n3. Total Execution Cost:")
notional = fill_qty * price
impact_cost = fill_qty * impact
print(f"   Notional:           ${notional:,.2f}")
# 显示文字：冲击成本：`{impact_cost:,.2f}` 美元
print(f"   Impact cost:        ${impact_cost:,.2f}")
# 显示文字：总成本：`{notional + impact_cost:,.2f}` 美元
print(f"   Total cost:         ${notional + impact_cost:,.2f}")

# %% [markdown]
# **观察结果**：成交量限制与市场冲击分别回答两个问题。限制器决定现在可以交易多少头寸，冲击模型决定获准成交的这部分数量需要承受多少价格让步。

# %% [markdown]
# <a id="part-6-minimum-volume-gate"></a>
#
# ## 第 6 部分：最低成交量门槛
#
# `VolumeParticipationLimit` 还接受一个 `min_volume` 下限。只要某根行情柱的实际成交量低于该值，就完全禁止在该柱上执行。下方单元同时设置两个参数，并列出哪些行情柱被下限拦截。
#
# **适用情形：**
#
# - 避开午间等流动性不足的时段。
# - 防止对停牌或交投清淡的股票执行订单。
# - 用成交量门槛实施风险管理。

# %% [markdown]
# <a id="minimum-volume-gate-demonstration"></a>
#
# ### 演示最低成交量门槛

# %%
# 并排比较两种参与率限制设置，展示 min_volume 门槛的作用。
limit_no_gate = VolumeParticipationLimit(max_participation=0.10, min_volume=0)
limit_with_gate = VolumeParticipationLimit(max_participation=0.10, min_volume=5000)

order_qty = 10_000
price = 100.0

volume_levels = [1000, 3000, 5000, 10000, 50000]

gate_rows = []
for vol in volume_levels:
    result_no_gate = limit_no_gate.calculate(order_qty, vol, price)
    result_with_gate = limit_with_gate.calculate(order_qty, vol, price)
    gate_rows.append(
        {
            "bar_volume": vol,
            "no_gate_fill": result_no_gate.fillable_quantity,
            "gate_5k_fill": result_with_gate.fillable_quantity,
            "blocked_by_gate": result_with_gate.fillable_quantity == 0 and vol < 5000,
        }
    )

gate_df = pl.DataFrame(gate_rows)

# %% [markdown]
# 分组柱状图单独呈现了门槛带来的跳变：低于阈值时，可成交数量骤降至零。一旦成交量回升，两种政策给出同样的结果。

# %%
fig = go.Figure()
fig.add_bar(
    x=[f"{volume:,}" for volume in gate_df["bar_volume"]],
    y=gate_df["no_gate_fill"].to_list(),
    name="No minimum-volume gate",
    marker_color=COLORS["amber"],
)
fig.add_bar(
    x=[f"{volume:,}" for volume in gate_df["bar_volume"]],
    y=gate_df["gate_5k_fill"].to_list(),
    name="5,000-share minimum",
    marker_color=COLORS["blue"],
)
# 显示文字：有无最低成交量门槛时，允许成交的数量如何随行情柱实际成交量变化
# 显示文字：行情柱实际成交量（股）
# 显示文字：允许成交的数量（股）
fig.update_layout(
    title="Permitted fill by realized bar volume, with and without a floor",
    barmode="group",
    xaxis_title="Realized bar volume (shares)",
    xaxis_type="category",
    yaxis_title="Permitted fill (shares)",
)
# 显示文字：分组柱状图的横轴为行情柱实际成交量，纵轴为允许成交的数量。每个成交量水平分别展示不设门槛和设最低成交量门槛的两根柱。在成交最清淡的两根行情柱上，只有不设门槛的规则允许成交。达到门槛后，两种规则允许的成交数量相同，且都会随行情柱成交量成比例增长，因此成交量最大的行情柱对应最高的一对柱。
show_plotly_with_alt(
    fig,
    "Grouped bar chart of permitted fill against realized bar volume, with one bar for the "
    "ungated rule and one for the minimum-volume rule at each volume. On the two thinnest bars "
    "only the ungated rule fills at all; from the threshold volume upward the two rules permit "
    "the same fill, and that fill keeps growing in proportion to bar volume, so the tallest pair "
    "is at the deepest bar.",
)

# %% [markdown]
# **观察结果**：最低成交量门槛是交易执行的第二层约束。有些行情柱的成交量太低，即使按很低的参与率交易也有风险。门槛会阻止算法在这些行情柱上机械地执行订单。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="volumeparticipationlimit-key-points"></a>
#
# ### VolumeParticipationLimit 要点
#
# 1. **目的**：将成交量限制为市场成交量的一定百分比，使模拟执行更真实。
# 2. **部分成交**：大额订单自动拆分到多根行情柱上。
# 3. **经纪模块集成**：经纪模块在内部跟踪每笔母单的剩余数量，并在后续行情柱中逐步释放。
#
# <a id="parameter-guidelines"></a>
#
# ### 参数说明
#
# `max_participation` 调节执行速度与冲击之间的权衡。隐蔽设置尽量减少市场足迹，接受最长的执行时间。标准设置是机构常用的默认选择。激进设置适合在流动性好的标的上执行紧急订单。上文比较的三种设置见参数单元，各图也均有标注。`min_volume` 单独发挥作用，流动性不足时直接拦截执行，不会继续缩小订单尝试交易。
#
# <a id="combining-with-impact-models"></a>
#
# ### 与冲击模型结合
#
# 为完整模拟执行，可结合：
#
# 1. **VolumeParticipationLimit** 控制每根行情柱可成交的数量。
# 2. **SquareRootImpact** 根据参与率调整成交价。
#
# **下一步**：如何选择市场冲击模型见 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb)，自适应执行策略见 [`08_ml_dynamic_execution`](08_ml_dynamic_execution.ipynb)。

# %%
comparison_df

# %% [markdown]
# **观察结果**：参与率上限控制速度和冲击的取舍；在不值得承担这种取舍的行情柱上，最低成交量门槛会直接阻止成交。将两者结合，就能把基准执行进度转化为会随流动性变化的执行策略。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **参与率上限将控制市场足迹的纪律落实为规则。**无论母单多么紧急，每笔子单的成交都受累计市场成交量固定比例的约束，由此将目标进度转化为一系列可以实际执行的子单。
# 2. **部分成交量可以跨行情柱相加。**`ExecutionResult` 返回当前行情柱的 `fillable_quantity` 以及交给经纪模块排队的 `remaining_quantity`。只有订单完成时，累计成交量才等于母单数量；否则，余量还需要由后续行情柱消化。
# 3. **完成时间与参与率上限大致成反比。**在 AAPL 的真实流动性下，同一笔规模校准为日均成交量一半的订单，上限越高，完成所需的区间数和交易时段数越少。提速程度与上限大致成正比，每个区间占用的成交份额也是如此。冲击随份额增加而上升，因此提高上限的真正代价是更大的冲击风险，而非基准成交价一定更差。
# 4. **最低成交量门槛提供第二层控制。**只设上限仍允许在交投清淡的行情柱上成交，而此时即使较小的参与份额也可能有危险。`min_volume` 会彻底阻止成交，直到流动性恢复，这适用于午间交投清淡或市场停牌的情况。
# 5. **成交量限制与冲击模型回答不同问题。**限制器决定现在*交易多少*，冲击模型决定获准成交的子单需要*在价格上让步多少*。生产环境中按顺序使用二者。
