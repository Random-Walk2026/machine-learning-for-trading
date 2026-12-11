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
# <a id="event-studies"></a>
#
# # 事件研究
#
# **第 8 章：特征工程**
# **对应小节**：8.6，组合特征与控制搜索范围
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 事件研究衡量特定事件（信号触发、宏观公告、财报发布）前后的异常收益，以评估这些事件是否具有预测力。这是验证交易信号的重要方法。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解事件研究方法（MacKinlay，1997）。
# 2. 正确计算异常收益。
# 3. 计算累计平均异常收益（CAAR），并给出合适的置信带。
# 4. 用事件研究验证信号。
# 5. 识别常见陷阱，包括事件聚集和窗口重叠。
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# **事件研究流程**：
#
# 1. 定义事件（信号触发、公告发布）。
# 2. 在估计窗口估算“正常”收益。
# 3. 在事件窗口计算异常收益。
# 4. 跨事件汇总，计算 CAAR。
# 5. 检验统计显著性。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - MacKinlay, A.C. (1997). “Event Studies in Economics and Finance”（《经济学与金融学中的事件研究》）。
# - Boehmer 等（1991）。事件引起的方差变化及其调整。
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**。

# %%
# 中文说明
# 事件研究：观察信号触发和宏观公告前后的异常收益。
"""Event Studies: abnormal returns around signal triggers and macro announcements."""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy import stats

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
# 置信带、柱形图的显著性着色及显著性判断都采用同一双侧正态临界值。在这里定义一次，读者更改它时，三处会一同更新。
Z_CRIT = 1.96
SEED = 42

# %% [markdown]
# 在下一单元推导 `CONF_LEVEL`，而不把它放在上方参数单元的 `Z_CRIT` 旁边，这个顺序很重要。Papermill 会把覆盖参数的值作为新单元插入带标签的单元*之后*。在带标签的单元内计算，使用的仍是默认值。如果在那里推导置信水平，即使覆盖临界值、悄然改变置信带的位置，各置信带的标签也会一直显示原值。

# %%
CONF_LEVEL = 2 * stats.norm.cdf(Z_CRIT) - 1
# 显示文字：置信带和显著性着色采用 z = `{Z_CRIT}`，对应 `{CONF_LEVEL:.1%}` 的置信水平
print(f"confidence bands and significance shading use z = {Z_CRIT}, a {CONF_LEVEL:.1%} level")

set_global_seeds(SEED)

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 载入数据
#
# 这里用 ETF 数据演示事件研究。作为验证示例，我们以动量突破（一种交易信号）触发事件。

# %%
from data import load_etfs

etfs = load_etfs()


# 为事件研究选择流动性好的 ETF
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]

# 筛选
etf_filtered = (
    etfs.filter(pl.col("symbol").is_in(SYMBOLS))
    .filter(
        (pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d"))
        & (pl.col("timestamp") < datetime.strptime(END_DATE, "%Y-%m-%d"))
    )
    .sort(["symbol", "timestamp"])
)

# 显示文字：ETF 数据：`{len(etf_filtered):,}` 行
print(f"ETF data: {len(etf_filtered):,} rows")
print(f"Symbols: {etf_filtered['symbol'].n_unique()}")
# 显示文字：日期范围：`{etf_filtered['timestamp'].min()}` 至 `{etf_filtered['timestamp'].max()}`
print(f"Date range: {etf_filtered['timestamp'].min()} to {etf_filtered['timestamp'].max()}")

# %%
# 计算每日收益
returns_df = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
    .drop_nulls()
)

# 显示文字：收益：`{len(returns_df):,}` 个观测值
print(f"Returns: {len(returns_df):,} observations")

# 基准：以 SPY 代表市场
benchmark_returns = (
    returns_df.filter(pl.col("symbol") == "SPY")
    .select(["timestamp", "return"])
    .rename({"return": "benchmark_return"})
)

# 显示文字：基准：`{len(benchmark_returns):,}` 天
print(f"Benchmark: {len(benchmark_returns):,} days")

# %% [markdown]
# <a id="generate-events"></a>
#
# ## 生成事件
#
# 这里以**动量突破**（价格创 20 日新高）生成事件。实际研究中的事件还可以包括：
#
# - 交易信号触发
# - 财报发布
# - 联邦公开市场委员会（FOMC）会议
# - 指数调整成分或权重


# %%
def generate_momentum_breakout_events(
    prices: pl.DataFrame,
    lookback: int = 20,
    min_gap_days: int = 21,
) -> pl.DataFrame:
    # 中文说明
    # 当价格创 N 日新高时生成事件。
    #
    # 参数
    # ----------
    # prices：含 timestamp、symbol、close 的 DataFrame
    # lookback：寻找价格高点时回看的天数
    # min_gap_days：事件之间的最短间隔（用于避免事件聚集）
    #
    # 返回值
    # -------
    # 含 timestamp、symbol、event_type 的 DataFrame
    """
    Generate events when price makes a new N-day high.

    Parameters
    ----------
    prices : DataFrame with timestamp, symbol, close
    lookback : Days to look back for high
    min_gap_days : Minimum gap between events (avoid clustering)

    Returns
    -------
    DataFrame with timestamp, symbol, event_type
    """
    events = []

    for symbol in prices["symbol"].unique().to_list():
        if symbol == "SPY":  # 跳过基准
            continue

        symbol_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
        close_prices = symbol_data["close"].to_numpy()
        timestamps = symbol_data["timestamp"].to_list()

        last_event_idx = -min_gap_days - 1

        for i in range(lookback, len(close_prices) - 30):  # 为事件窗口留出足够的天数
            # 检查是否创出新高
            if close_prices[i] >= max(close_prices[i - lookback : i]):
                # 检查最短间隔
                if i - last_event_idx >= min_gap_days:
                    events.append(
                        {
                            "timestamp": timestamps[i],
                            "symbol": symbol,
                            "event_type": "momentum_breakout",
                        }
                    )
                    last_event_idx = i

    return pl.DataFrame(events)


# %%
# 生成事件
events_df = generate_momentum_breakout_events(
    etf_filtered.select(["timestamp", "symbol", "close"]),
    lookback=20,
    min_gap_days=30,  # 同一标的的事件至少间隔 30 天
)

# 显示文字：已生成 `{len(events_df)}` 个事件
print(f"Generated {len(events_df)} events")
# 显示文字：各标的的事件数：
print("\nEvents by symbol:")
events_df.group_by("symbol").len().sort("symbol")

# %% [markdown]
# <a id="event-study-manual-implementation"></a>
#
# ## 手动实现事件研究
#
# 将所有标的和基准对齐到同一个日期索引（宽格式收益表）。以事件所在行作为起点，用整数偏移量定位事件窗口，避免按日期标签查找时匹配到重复日期。
#
# 手动实现展示了四个步骤：
#
# 1. 为每个事件取出估计窗口和事件窗口。
# 2. 在估计窗口内估计市场模型（CAPM）。
# 3. 在事件窗口内计算异常收益。
# 4. 汇总各事件的结果。


# %% [markdown]
# <a id="3a-market-model-estimation"></a>
#
# ### 3a. 估计市场模型
#
# 对于每个事件，在事件前的估计窗口内估计 CAPM 参数（$\alpha$、$\beta$），从而建立“正常收益”的基准。


# %%
def _estimate_market_model(
    returns_wide: pl.DataFrame,
    event_idx: int,
    symbol: str,
    estimation_window: tuple[int, int],
    min_estimation_obs: int,
) -> tuple[float, float] | None:
    # 中文说明
    # 在估计窗口内估算市场模型的 alpha 和 beta。
    """Estimate market model alpha and beta from estimation window."""
    est_start = event_idx + estimation_window[0]
    est_end = event_idx + estimation_window[1]

    if est_start < 0:
        return None

    est_slice = returns_wide.slice(est_start, est_end - est_start + 1)
    asset_est = est_slice[symbol].to_numpy()
    bench_est = est_slice["benchmark_return"].to_numpy()

    valid = np.isfinite(asset_est) & np.isfinite(bench_est)
    if np.sum(valid) < min_estimation_obs:
        return None

    try:
        slope, intercept, _, _, _ = stats.linregress(bench_est[valid], asset_est[valid])
        return intercept, slope  # 截距 alpha，市场敏感度 beta
    except Exception:
        return None


# %% [markdown]
# <a id="3b-abnormal-return-computation"></a>
#
# ### 3b. 计算异常收益
#
# 给定估计的 $\alpha$ 和 $\beta$，按下式计算事件窗口内的异常收益：$AR_t = R_{actual} - (\alpha + \beta \cdot R_{market})$。


# %%
def _compute_abnormal_returns(
    returns_wide: pl.DataFrame,
    event_idx: int,
    event_date,
    symbol: str,
    alpha: float,
    beta: float,
    event_window: tuple[int, int],
) -> tuple[list[dict], dict | None]:
    # 中文说明
    # 计算事件窗口内的异常收益。
    """Compute abnormal returns in the event window."""
    evt_start = event_idx + event_window[0]
    evt_end = event_idx + event_window[1]

    if evt_end >= len(returns_wide):
        return [], None

    evt_slice = returns_wide.slice(evt_start, evt_end - evt_start + 1)
    asset_evt = evt_slice[symbol].to_numpy()
    bench_evt = evt_slice["benchmark_return"].to_numpy()
    evt_dates = evt_slice["timestamp"].to_list()

    ars = []
    car = 0.0
    for i, (date, r_actual, r_market) in enumerate(
        zip(evt_dates, asset_evt, bench_evt, strict=False)
    ):
        if not (np.isfinite(r_actual) and np.isfinite(r_market)):
            continue
        r_expected = alpha + beta * r_market
        ar = r_actual - r_expected
        car += ar
        day_relative = event_window[0] + i
        ars.append(
            {
                "event_date": event_date,
                "symbol": symbol,
                "day": day_relative,
                "ar": ar,
                "car_to_day": car,
            }
        )

    event_car = {
        "event_date": event_date,
        "symbol": symbol,
        "car": car,
        "alpha": alpha,
        "beta": beta,
    }
    return ars, event_car


# %% [markdown]
# <a id="3c-aggregation-aar-and-caar"></a>
#
# ### 3c. 汇总 AAR 和 CAAR
#
# 对不同事件在同一相对交易日的异常收益取平均，得到该日的平均异常收益（AAR）。再累加得到 CAAR，并用正确的标准误衡量不确定性：
#
# $$\text{SE}(\text{CAAR}_t) = \sqrt{\sum_{s=1}^{t} \frac{\sigma_s^2}{n_s}}$$


# %%
def _aggregate_to_caar(
    all_ars: list[dict],
    event_cars: list[dict],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 将异常收益汇总为 AAR 和 CAAR。
    """Aggregate abnormal returns to AAR and CAAR."""
    ar_df = pl.DataFrame(all_ars) if all_ars else pl.DataFrame()
    car_df = pl.DataFrame(event_cars) if event_cars else pl.DataFrame()

    if len(ar_df) > 0:
        daily_aar = (
            ar_df.group_by("day")
            .agg(
                [
                    pl.col("ar").mean().alias("aar"),
                    pl.col("ar").std().alias("std"),
                    pl.len().alias("n"),
                ]
            )
            .sort("day")
            .with_columns((pl.col("std") / pl.col("n").sqrt()).alias("se"))
        )
        # CAAR 及其标准误
        daily_aar = daily_aar.with_columns(pl.col("aar").cum_sum().alias("caar"))
        daily_aar = daily_aar.with_columns(
            (pl.col("std").pow(2) / pl.col("n")).cum_sum().sqrt().alias("caar_se")
        )
        daily_aar = daily_aar.with_columns(
            [
                (pl.col("aar") / pl.col("se")).alias("t_stat"),
                (pl.col("caar") / pl.col("caar_se")).alias("caar_t_stat"),
            ]
        )
    else:
        daily_aar = pl.DataFrame()

    return ar_df, car_df, daily_aar


# %% [markdown]
# <a id="3d-event-study-wrapper"></a>
#
# ### 3d. 事件研究封装函数
#
# 封装函数协调以上三个阶段：估计市场模型、计算异常收益，再汇总得到 CAAR。


# %%
def compute_event_study(
    returns_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    events_df: pl.DataFrame,
    estimation_window: tuple[int, int] = (-60, -6),
    event_window: tuple[int, int] = (-5, 10),
    min_estimation_obs: int = 30,
) -> dict:
    # 中文说明
    # 使用上文的三阶段流程进行事件研究。
    #
    # 参数
    # ----------
    # returns_df：长格式收益表（timestamp、symbol、return）
    # benchmark_df：基准收益表（timestamp、benchmark_return）
    # events_df：事件表（timestamp、symbol）
    # estimation_window：估计窗口相对事件日的起止天数 (start, end)
    # event_window：事件窗口相对事件日的起止天数 (start, end)
    # min_estimation_obs：估计窗口所需的最少观测数
    #
    # 返回值
    # -------
    # 字典，包含：
    #     - abnormal_returns：各事件相对交易日的异常收益（AR）DataFrame
    #     - event_cars：各事件的累计异常收益（CAR）DataFrame
    #     - daily_aar：各相对交易日的平均异常收益（AAR）DataFrame
    """
    Compute event study using the three-stage pipeline above.

    Parameters
    ----------
    returns_df : Long-format returns (timestamp, symbol, return)
    benchmark_df : Benchmark returns (timestamp, benchmark_return)
    events_df : Events (timestamp, symbol)
    estimation_window : (start, end) days relative to event
    event_window : (start, end) days relative to event
    min_estimation_obs : Minimum observations in estimation window

    Returns
    -------
    Dict with:
        - abnormal_returns: DataFrame of AR by event-day
        - event_cars: DataFrame of CAR by event
        - daily_aar: DataFrame of AAR by relative day
    """
    # 构建收益宽表以便快速查询
    returns_wide = returns_df.pivot(on="symbol", index="timestamp", values="return").sort(
        "timestamp"
    )
    returns_wide = returns_wide.join(benchmark_df, on="timestamp", how="inner")

    dates = returns_wide["timestamp"].to_list()
    date_to_idx = {d: i for i, d in enumerate(dates)}
    symbols = [c for c in returns_wide.columns if c not in ["timestamp", "benchmark_return"]]

    all_ars = []
    event_cars = []

    for row in events_df.iter_rows(named=True):
        event_date = row["timestamp"]
        symbol = row["symbol"]
        if symbol not in symbols or event_date not in date_to_idx:
            continue
        event_idx = date_to_idx[event_date]

        # 检查事件窗口的上界
        if event_idx + event_window[1] >= len(dates):
            continue

        # 第 1 阶段：估计市场模型
        model = _estimate_market_model(
            returns_wide, event_idx, symbol, estimation_window, min_estimation_obs
        )
        if model is None:
            continue
        alpha, beta = model

        # 第 2 阶段：计算异常收益
        ars, event_car = _compute_abnormal_returns(
            returns_wide, event_idx, event_date, symbol, alpha, beta, event_window
        )
        all_ars.extend(ars)
        if event_car:
            event_cars.append(event_car)

    # 第 3 阶段：汇总
    ar_df, car_df, daily_aar = _aggregate_to_caar(all_ars, event_cars)

    return {
        "abnormal_returns": ar_df,
        "event_cars": car_df,
        "daily_aar": daily_aar,
        "n_events": len(car_df),
    }


# %%
# 运行事件研究
result = compute_event_study(
    returns_df.select(["timestamp", "symbol", "return"]),
    benchmark_returns,
    events_df,
    estimation_window=(-60, -6),
    event_window=(-5, 10),
)

# 显示文字：已处理 `{result['n_events']}` 个事件
print(f"Processed {result['n_events']} events")

if len(result["event_cars"]) > 0:
    # 显示文字：CAR 汇总：
    print("\nCAR Summary:")
    cars = result["event_cars"]["car"].to_numpy()
    # 显示文字：CAR 均值：`{np.mean(cars) * 100:.2f}`%
    print(f"  Mean CAR: {np.mean(cars) * 100:.2f}%")
    # 显示文字：CAR 中位数：`{np.median(cars) * 100:.2f}`%
    print(f"  Median CAR: {np.median(cars) * 100:.2f}%")
    # 显示文字：CAR 标准差：`{np.std(cars) * 100:.2f}`%
    print(f"  Std CAR: {np.std(cars) * 100:.2f}%")

# %% [markdown]
# <a id="visualize-caar-with-confidence-bands"></a>
#
# ## 绘制 CAAR 及其置信带
#
# CAAR 的方差是各日 AAR 方差的**累加值**，而非通过滚动窗口计算得到。异常收益逐日累加，相应的方差也逐日相加：
#
# $$\text{Var}(\text{CAAR}_t) = \sum_{s=1}^{t} \text{Var}(\text{AAR}_s)$$
#
# $$\text{SE}(\text{CAAR}_t) = \sqrt{\sum_{s=1}^{t} \frac{\sigma_s^2}{n_s}}$$

# %%
if len(result["daily_aar"]) > 0:
    daily_aar = result["daily_aar"]

    fig = go.Figure()

    days = daily_aar["day"].to_list()
    caar = daily_aar["caar"].to_numpy() * 100  # 换算为百分比
    caar_se = daily_aar["caar_se"].to_numpy() * 100

    # 按 CONF_LEVEL 构造置信带。Var(CAAR_t) 为每日 AAR 方差的累计和
    upper = caar + Z_CRIT * caar_se
    lower = caar - Z_CRIT * caar_se

    fig.add_trace(
        go.Scatter(
            x=days + days[::-1],
            y=np.concatenate([upper, lower[::-1]]).tolist(),
            fill="toself",
            fillcolor="rgba(10, 22, 40, 0.15)",  # COLORS["blue"] 的不透明度设为 15%
            line=dict(width=0),
            name=f"{CONF_LEVEL:.0%} CI",
        )
    )

    # 将 CAAR 曲线绘制在置信带上方
    fig.add_trace(
        go.Scatter(
            x=days,
            y=caar,
            mode="lines+markers",
            name="CAAR",
            line=dict(color=COLORS["blue"], width=2),
        )
    )

    # 标出事件日和零值参照线
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text="Event day",
        annotation_position="top left",
    )
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])

    # 显示文字：事件前后的累计平均异常收益，含 `{CONF_LEVEL:.0%}` 置信带
    # 显示文字：相对事件日的交易日数
    # 显示文字：累计平均异常收益（%）
    fig.update_layout(
        title=f"Cumulative average abnormal return around the event, {CONF_LEVEL:.0%} band",
        xaxis_title="Trading days relative to event",
        yaxis_title="Cumulative average abnormal return (%)",
        height=500,
    )

    # 显示文字：折线图以百分比表示累计平均异常收益，横轴为相对于事件日的交易日数，从事件前五天到事件后十天。灰色带表示置信区间，标有“事件日”的琥珀色竖线标出第零天。曲线从事件前五天的零值开始，在事件前几天持续上升，从前一天到事件当天上升最陡，并在事件日达到最高点。随后曲线在窗口剩余时间内持平至略有回落，结束时略低于峰值。置信带在事件前较窄，事件后持续扩大，最右侧的下边缘接近零，但未触及零。
    show_plotly_with_alt(
        fig,
        (
            "A line chart of cumulative average abnormal return, in percent, against trading "
            "days relative to the event, running from five days before to ten days after. A "
            "grey band marks the confidence interval and an amber "
            "vertical line labelled Event day marks day zero. The line starts at zero five "
            "days before, climbs steadily through the pre-event days, and rises most "
            "steeply between the day before and the event day itself, where it reaches its "
            "highest level. After the event it is flat to slightly declining for the rest "
            "of the window, ending a little below its peak. The confidence band is narrow "
            "before the event and widens steadily after it, with its lower edge "
            "coming closer to zero at the right without reaching it."
        ),
    )

# %% [markdown]
# 解读结果前，有必要把这条曲线的两个特征分开来看。
#
# 事件前的上升不能作为预测力的证据。事件*按定义*就是动量突破，因此价格在之前几天上涨本就是事件筛选的条件。图中累计异常收益从第负五天上升到第零天，体现的正是这一定义。应着重看的是第零天之后，因为信号触发时，只有这部分未来走势尚不可知。
#
# 第零天之后，曲线持平至略有下滑，置信带却逐日变宽。由于每多一天都会向累计和中加入方差，这种变宽由计算方式决定，也说明必须事先固定 CAAR 窗口。如果让窗口不断延长，直到置信带排除零值，这就成了搜索。这样挑选置信带，自然更容易得到想要的结果。
#
# <a id="daily-abnormal-returns"></a>
#
# ### 每日异常收益
#
# 把 CAAR 分解成每日的贡献，可以看清异常收益究竟是*哪几天*产生的。t 统计量超过 `Z_CRIT` 的柱条用主色标出，其余柱条用浅色。无论事件日是否显著，其柱条都会突出显示。

# %%
if len(result["daily_aar"]) > 0:
    daily_aar = result["daily_aar"]

    days = daily_aar["day"].to_list()
    aar_pct = (daily_aar["aar"] * 100).to_list()
    t_stats = daily_aar["t_stat"].to_list()

    # 按显著性着色，突出显示事件日
    bar_colors = [
        COLORS["amber"]
        if d == 0
        else (COLORS["blue"] if abs(t) > Z_CRIT else COLORS["silver_muted"])
        for d, t in zip(days, t_stats, strict=True)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=days, y=aar_pct, marker_color=bar_colors, name="AAR"))
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["amber"])

    # 显示文字：每日平均异常收益，按显著性着色
    # 显示文字：相对事件日的交易日数
    # 显示文字：平均异常收益（%）
    fig.update_layout(
        title="Average abnormal return by day, shaded by significance",
        xaxis_title="Trading days relative to event",
        yaxis_title="Average abnormal return (%)",
        height=400,
    )

    # 显示文字：柱形图展示从事件前五个交易日到后十个交易日的平均异常收益（百分比），虚线标出零值。按显著性着色，t 统计量超过临界值的柱条为深色，其余为浅灰色，事件日为琥珀色。第零天的琥珀色柱远高于其他柱条，是其他任意柱条的数倍。事件前三天和前一天的两根柱条也为深色、取值为正，说明它们同样超过阈值。其余柱条都很短、颜色很浅，分布在零线两侧。事件后各日为负的次数略多于为正的次数。
    show_plotly_with_alt(
        fig,
        (
            "A bar chart of average abnormal return in percent by trading day relative to the "
            "event, from five days before to ten days after, against a dashed zero line. "
            "Bars are shaded by significance: those whose t-statistic clears the critical "
            "value are dark, the rest are pale grey, and the event-day bar is amber. The "
            "amber bar at day zero is by far the tallest, several times the height of any "
            "other. Two pre-event bars, three days and one day before, are dark and "
            "positive, so they clear the threshold too. The remaining bars are small and "
            "pale, scattered on both sides of zero, with the post-event days slightly more "
            "often negative than positive."
        ),
    )

# %% [markdown]
# <a id="4b-library-alternative-eventstudyanalysis"></a>
#
# ## 4b. 使用库中的 EventStudyAnalysis 实现
#
# 上面的手动实现展示了 MacKinlay（1997）的基本计算方法。`ml4t-diagnostic` 库还提供稳健方差调整（BMP 检验，Boehmer 等，1991）和非参数检验（Corrado 秩检验）。

# %%
from ml4t.diagnostic.config import EventConfig
from ml4t.diagnostic.config.event_config import WindowSettings
from ml4t.diagnostic.evaluation import EventStudyAnalysis

# 按库所需的格式准备数据
# 收益数据：date、asset、return
lib_returns = returns_df.select(
    pl.col("timestamp").alias("date"),
    pl.col("symbol").alias("asset"),
    pl.col("return"),
)

# 基准数据：date、return
lib_benchmark = benchmark_returns.rename({"timestamp": "date", "benchmark_return": "return"})

# 事件数据：date、asset
lib_events = events_df.select(
    pl.col("timestamp").alias("date"),
    pl.col("symbol").alias("asset"),
)

# 配置事件研究
config = EventConfig(
    window=WindowSettings(
        estimation_start=-60,
        estimation_end=-6,
        event_start=-5,
        event_end=10,
    ),
    model="market_model",
    min_estimation_obs=30,
)

# 用库运行事件研究
lib_analysis = EventStudyAnalysis(
    returns=lib_returns,
    events=lib_events,
    benchmark=lib_benchmark,
    config=config,
)
# 库会在剔除无法拟合的事件时发出警告。这是本次分析需要报告的事实，因此捕获警告，并将它们列入输出。读者需要知道下面的统计数字究竟以多少个事件为依据。
with warnings.catch_warnings(record=True) as _caught:
    warnings.simplefilter("always")
    lib_result = lib_analysis.run()

_skips = [str(w.message) for w in _caught if "Skipped" in str(w.message)]
# 显示文字：提供的事件数：`{len(lib_events)}`
print(f"events supplied: {len(lib_events)}")
for _msg in _skips:
    print(f"  {_msg}")
if not _skips:
    # 显示文字：没有跳过任何事件
    print("  none skipped")

# %%
# 比较结果
# 显示文字：=== 库中 EventStudyAnalysis 的结果 ===
print("=== Library EventStudyAnalysis Results ===\n")
print(lib_result.summary())

# 库默认使用 Boehmer 等（1991）的 BMP 检验，它对事件引发的方差变化具有稳健性。上方手动实现的 t 检验则假定方差恒定。
# 显示文字：=== 稳健显著性检验（库实现） ===
print("\n=== Robust significance test (library) ===")
# 显示文字：检验方法：`{lib_result.test_name}`
print(f"Test: {lib_result.test_name}")
# 显示文字：检验统计量：`{lib_result.test_statistic:.2f}`
print(f"Test statistic: {lib_result.test_statistic:.2f}")
print(f"P-value: {lib_result.p_value:.4f}")
# 显示文字：在 5% 水平上显著：`{('Yes' if lib_result.p_value < 0.05 else 'No')}`
print(f"Significant at 5%: {'Yes' if lib_result.p_value < 0.05 else 'No'}")

# %% [markdown]
# 手动实现展示了市场模型（$R_i = \alpha + \beta R_m$）和 CAAR 的计算方法。库提供的扩展功能如下。
#
# | 功能 | 手动实现 | 库 |
# |---------|--------|---------|
# | 市场模型 | 有 | 有 |
# | 均值调整模型 | 无 | 有 |
# | BMP 检验（稳健方差） | 无 | 有 |
# | Corrado 秩检验 | 无 | 有 |
# | 处理事件聚集 | 无 | 有 |

# %% [markdown]
# <a id="car-distribution"></a>
#
# ## CAR 的分布
#
# 查看各个事件的 CAR 分布，就能判断汇总结果来自许多较小的效应，还是仅由少数几个较大的效应推动。

# %%
if len(result["event_cars"]) > 0:
    cars = result["event_cars"]["car"].to_numpy() * 100

    # 绘制两个分布，下方正文解释为什么要这样区分。
    _post = (
        result["abnormal_returns"]
        .filter(pl.col("day") > 0)
        .group_by(["event_date", "symbol"])
        .agg((pl.col("ar").sum() * 100).alias("car_post"))
    )
    post_cars = _post["car_post"].to_numpy()

    for _label, _v in (
        ("full window, days -5 to +10", cars),
        ("post-event only, days +1 to +10", post_cars),
    ):
        # 显示文字：`{_label}`，共 `{len(_v)}` 个事件：
        print(f"{_label}, across {len(_v)} events:")
        # 显示文字：均值 `{_v.mean():+.2f}`%，中位数 `{np.median(_v):+.2f}`%
        print(f"  mean {_v.mean():+.2f}%   median {np.median(_v):+.2f}%", end="")
        # 显示文字：偏度 `{float(stats.skew(_v)):+.2f}`，CAR 为正的事件占比 `{float((_v > 0).mean()):.1%}`
        print(
            f"   skewness {float(stats.skew(_v)):+.2f}   share positive {float((_v > 0).mean()):.1%}"
        )

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=cars,
            nbinsx=25,
            marker_color=COLORS["blue"],
            name="CAR distribution",
        )
    )

    # 标出零值和均值，以琥珀色突出均值
    fig.add_vline(
        x=0,
        line_dash="dot",
        line_color=COLORS["neutral"],
        annotation_text="Zero",
        annotation_position="top left",
    )
    fig.add_vline(
        x=float(np.mean(cars)),
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text=f"Mean: {np.mean(cars):.2f}%",
        annotation_position="top right",
    )

    # 显示文字：各事件的累计异常收益，标出零值和均值
    # 显示文字：事件窗口内的累计异常收益（%）
    # 显示文字：事件数
    fig.update_layout(
        title="Cumulative abnormal return per event, with zero and mean marked",
        xaxis_title="Cumulative abnormal return over event window (%)",
        yaxis_title="Number of events",
        height=400,
    )

    # 显示文字：直方图按百分比展示每个事件的累计异常收益，纵轴为事件数。分布主体约在负百分之五至正百分之十之间。零值右侧有一根很高的柱，两侧的数量大致对称地递减，两个尾部深处都散落着少量孤立的事件。分布中心附近有两条竖直虚线，分别标出零值和均值，均值线略在零值线右侧。相对于整个分布的宽度，两条线之间的距离很小。
    show_plotly_with_alt(
        fig,
        (
            "A histogram of cumulative abnormal return per event, in percent, with the count "
            "of events on the vertical axis. The bulk of the distribution sits between "
            "about minus five and plus ten percent, with a tall bar just above zero and a "
            "roughly symmetric fall-off on both sides; a few isolated events sit far out "
            "in each tail. Two vertical dashed lines cross the distribution near its "
            "centre, one labelled Zero and one labelled with the mean, the mean line "
            "sitting a little to the right of zero. The gap between them is small relative "
            "to the width of the distribution."
        ),
    )

    # 统计检验：平均 CAR = 0
    t_stat, p_value = stats.ttest_1samp(cars, 0)

    # 显示文字：统计检验（原假设 H0：平均 CAR = 0）：
    print("\nStatistical Test (H0: Mean CAR = 0):")
    # 显示文字：CAR 均值：`{np.mean(cars):.2f}`%
    print(f"  Mean CAR: {np.mean(cars):.2f}%")
    # 显示文字：CAR 中位数：`{np.median(cars):.2f}`%
    print(f"  Median CAR: {np.median(cars):.2f}%")
    print(f"  T-statistic: {t_stat:.2f}")
    print(f"  P-value: {p_value:.4f}")
    # 显示文字：在 5% 水平上显著：`{('Yes' if p_value < 0.05 else 'No')}`
    print(f"  Significant at 5%: {'Yes' if p_value < 0.05 else 'No'}")

# %% [markdown]
# **解读**：图上方列出了两行统计量，直方图展示的是第一行对应的分布。
#
# 对于每一行，都应比较 CAR 的均值和中位数，同时查看偏度以及 CAR 为正的事件占比。这些指标合起来能说明，汇总结果能否代表典型事件，还是主要由少数几个 CAR 很大的事件拉动。如果均值与中位数接近、偏度接近零，且 CAR 为正的事件明显超过半数，就说明这种效应广泛存在于样本中。如果中位数接近零而均值远高于中位数，就说明汇总效应主要来自少数事件。两种情况下，t 统计量都可能显著，但只有前一种汇总结果适合作为确定仓位大小的依据。
#
# 比较两行时，要看两个分布各自能回答什么问题。在本样本中，两行结果的符号相反。完整窗口涵盖事件日之前第 5 天到之后第 10 天。事件前的这几天有特殊意义：筛选事件所依据的，恰好就是这段时间内的价格上涨，因此样本筛选在一定程度上取决于第一行所衡量的量。这并不保证异常收益为正，因为计算异常收益时要扣除市场模型拟合的收益，股价上涨时残差仍可能下降。即使事件前有收益，事件后的大幅亏损也可能超过此前的涨幅。这种筛选会使完整窗口的统计结果向上偏，而本研究无法单独估算偏差的大小。仅凭这一点，第一行就无法用作判断突破后走势的证据。第二行剔除了这些天，只保留信号触发时尚不可知的部分。
#
# 在本样本中，窗口的选择决定了累计异常收益汇总结果的正负。前面的 CAAR 曲线也体现出这一点：大部分涨幅出现在第 0 天左侧。拆分窗口可以将事件筛选带来的表现与研究发现区分开来。凡是依据信号而非公告来选择事件的事件研究，都应先做这一步。
#
# 仅凭少数几只 ETF 的一百来次突破，无法得出定论。单个窗口的一个数字也不足以支持任一方向的决策。这组比较说明了应当怎样报告结果：每次都单独列出事件后窗口的结果，让读者同时看到完整窗口和事件后窗口的数据。

# %% [markdown]
# <a id="event-study-heatmap"></a>
#
# ## 事件研究热力图
#
# 展示不同事件、不同相对交易日的异常收益，以识别其中的模式。

# %%
if len(result["abnormal_returns"]) > 0:
    ar_df = result["abnormal_returns"]

    # 生成唯一事件标识（同一日期、同一标的也可能有多个事件）
    ar_df = ar_df.with_columns(
        (pl.col("event_date").dt.strftime("%Y-%m-%d") + "_" + pl.col("symbol")).alias("event_id")
    )

    # 将表透视为宽格式（事件 × 天）
    ar_pivot = ar_df.pivot(on="day", index="event_id", values="ar").sort("event_id")

    # 转换为 NumPy 数组以绘制热力图
    day_cols = sorted([c for c in ar_pivot.columns if c != "event_id"], key=lambda x: int(x))
    ar_matrix = ar_pivot.select(day_cols).to_numpy() * 100

    # 为便于阅读，最多展示 30 个事件
    if len(ar_matrix) > 30:
        ar_matrix = ar_matrix[:30]
        event_ids = ar_pivot["event_id"].to_list()[:30]
    else:
        event_ids = ar_pivot["event_id"].to_list()

    # 使用以零为中心的 ML4T 发散色阶（红色表示负异常收益，绿色表示正异常收益）
    diverging_scale = [
        [0.0, COLORS["negative"]],
        [0.5, COLORS["silver_muted"]],
        [1.0, COLORS["positive"]],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=ar_matrix,
            x=day_cols,
            y=event_ids,
            colorscale=diverging_scale,
            zmid=0,
            colorbar=dict(title="AR (%)"),
        )
    )

    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["amber"], line_width=2)

    # 显示文字：各事件在不同交易日的异常收益，每行代表一个事件
    # 显示文字：相对事件日的交易日数
    # 显示文字：事件（日期 + 交易代码）
    fig.update_layout(
        title="Abnormal return by event and day, one row per event",
        xaxis_title="Trading days relative to event",
        yaxis_title="Event (date + symbol)",
        height=600,
    )

    # 显示文字：热力图的每一行代表一个事件，左侧标出日期和交易代码，横轴为相对事件日的交易日数，从前五天到后十天。单元格按异常收益使用发散色阶，绿色为正、红色为负，右侧有色条。琥珀色竖虚线标出事件日。图中大多数格子的颜色较浅，包括事件日这一列，其中只有一两行呈深绿色。正负两个方向颜色最深、数值幅度最大的格子都散布在事件前后各日，并未集中在第零天。
    show_plotly_with_alt(
        fig,
        (
            "A heatmap with one row per event, labelled by date and ticker down the left "
            "edge, and trading days relative to the event across the bottom from five "
            "before to ten after. Cells are shaded by abnormal return on a diverging "
            "scale, green for positive and red for negative, with a colour bar at the "
            "right. A dashed amber vertical line marks the event day. Most of the grid is "
            "pale, including the event-day column, where only one or two rows show a "
            "strong green; the largest individual cells, in both directions, are scattered "
            "through the pre- and post-event days rather than concentrated at day zero."
        ),
    )

# %% [markdown]
# <a id="caveats-and-best-practices"></a>
#
# ## 注意事项与实务做法
#
# <a id="event-clustering"></a>
#
# ### 事件聚集
#
# 当多个事件发生于同一天（例如影响整个行业的公告），横截面相关性会抬高 t 统计量。可采取以下方法：
#
# - 使用投资组合层面的收益。
# - 针对聚集效应调整标准误。
# - 每日汇总成一个“事件”。
#
# <a id="overlapping-windows"></a>
#
# ### 窗口重叠
#
# 如果事件相距很近，估计窗口和事件窗口可能重叠，污染对“正常收益”的估计。可采取以下方法：
#
# - 规定事件之间的最短间隔（本例采用 30 天）。
# - 缩短估计窗口。
# - 采用日历时间投资组合法。
#
# <a id="confounding-events"></a>
#
# ### 混杂事件
#
# 窗口内还有其他事件（财报、宏观新闻）时，结果可能受到混杂影响。可采取以下方法：
#
# - 排查可能造成混杂的事件。
# - 使用匹配的对照样本。
# - 分析子样本。

# %% [markdown]
# <a id="using-event-studies-for-signal-validation"></a>
#
# ## 用事件研究验证信号
#
# 事件研究通过检验交易信号所触发的“事件”是否带来异常收益，验证该信号。


# %%
def validate_signal_with_event_study(
    returns_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    signal_df: pl.DataFrame,
    signal_column: str = "signal",
    threshold: float = 2.0,
    event_window: tuple[int, int] = (-5, 10),
) -> dict:
    # 中文说明
    # 使用事件研究方法验证交易信号。
    #
    # 参数
    # ----------
    # returns_df：长格式收益表
    # benchmark_df：基准收益
    # signal_df：信号值（timestamp、symbol、signal）
    # signal_column：信号所在的列名
    # threshold：触发事件的 Z 分数阈值
    # event_window：要分析的事件前后天数
    #
    # 返回值
    # -------
    # 包含多头及空头事件研究结果的字典
    """
    Validate a trading signal using event study methodology.

    Parameters
    ----------
    returns_df : Long-format returns
    benchmark_df : Benchmark returns
    signal_df : Signal values (timestamp, symbol, signal)
    signal_column : Column name for signal
    threshold : Z-score threshold for event trigger
    event_window : Days around event to analyze

    Returns
    -------
    Dict with long and short event study results
    """
    # 在横截面上将信号标准化为 Z 分数
    signal_zscored = signal_df.with_columns(
        (
            (pl.col(signal_column) - pl.col(signal_column).mean().over("timestamp"))
            / pl.col(signal_column).std().over("timestamp")
        ).alias("zscore")
    )

    # 根据极端信号值生成事件
    long_events = (
        signal_zscored.filter(pl.col("zscore") > threshold)
        .select(["timestamp", "symbol"])
        .with_columns(pl.lit("long_signal").alias("event_type"))
    )

    short_events = (
        signal_zscored.filter(pl.col("zscore") < -threshold)
        .select(["timestamp", "symbol"])
        .with_columns(pl.lit("short_signal").alias("event_type"))
    )

    # 显示文字：多头信号事件数：`{len(long_events)}`
    print(f"Long signal events: {len(long_events)}")
    # 显示文字：空头信号事件数：`{len(short_events)}`
    print(f"Short signal events: {len(short_events)}")

    results = {}

    if len(long_events) > 10:
        results["long"] = compute_event_study(
            returns_df, benchmark_df, long_events, event_window=event_window
        )

    if len(short_events) > 10:
        results["short"] = compute_event_study(
            returns_df, benchmark_df, short_events, event_window=event_window
        )

    return results


# %% [markdown]
# 完整示例：把动量信号的每次触发视作一个事件，检验随后是否出现异常收益，由此验证该信号。

# %%
prices_wide = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
)

symbols = [c for c in prices_wide.columns if c != "timestamp"]

# 21 天动量
momentum = prices_wide.select(
    pl.col("timestamp"), *[(pl.col(s) / pl.col(s).shift(21) - 1).alias(s) for s in symbols]
)

# 将宽表转换为长格式
momentum_long = (
    momentum.unpivot(index="timestamp", variable_name="symbol", value_name="momentum")
    .drop_nulls()
    .filter(pl.col("momentum").is_finite())
)

# 显示文字：动量信号：`{len(momentum_long):,}` 个观测值
print(f"Momentum signal: {len(momentum_long):,} observations")

# %%
# 验证动量信号
validation = validate_signal_with_event_study(
    returns_df.select(["timestamp", "symbol", "return"]),
    benchmark_returns,
    momentum_long,
    signal_column="momentum",
    threshold=1.5,
)

if "long" in validation and len(validation["long"]["daily_aar"]) > 0:
    # 显示文字：多头信号验证：
    print("\nLong Signal Validation:")
    aar_long = validation["long"]["daily_aar"]
    final_caar = aar_long["caar"].to_numpy()[-1] * 100
    final_t = aar_long["caar_t_stat"].to_numpy()[-1]
    # 显示文字：期末 CAAR：`{final_caar:.2f}`%
    print(f"  Final CAAR: {final_caar:.2f}%")
    # 显示文字：CAAR 的 t 统计量：`{final_t:.2f}`
    print(f"  CAAR t-stat: {final_t:.2f}")
    print(f"  Significant: {'Yes' if abs(final_t) > Z_CRIT else 'No'}")

if "short" in validation and len(validation["short"]["daily_aar"]) > 0:
    # 显示文字：空头信号验证：
    print("\nShort Signal Validation:")
    aar_short = validation["short"]["daily_aar"]
    final_caar = aar_short["caar"].to_numpy()[-1] * 100
    final_t = aar_short["caar_t_stat"].to_numpy()[-1]
    print(f"  Final CAAR: {final_caar:.2f}%")
    print(f"  CAAR t-stat: {final_t:.2f}")
    print(f"  Significant: {'Yes' if abs(final_t) > Z_CRIT else 'No'}")

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="methodology"></a>
#
# ### 研究方法
#
# - **估计窗口**：事件前的 60 天，留出 5 天间隔。
# - **事件窗口**：事件前 5 天至事件后 10 天。
# - **模型**：市场模型（$R_i = \alpha + \beta \cdot R_{market}$）。
#
# <a id="key-formulas"></a>
#
# ### 关键公式
#
# | 指标 | 公式 |
# |--------|---------|
# | 异常收益 | $AR = R_{actual} - (\alpha + \beta \cdot R_{market})$ |
# | CAR | 事件窗口内异常收益（AR）的累计和 |
# | CAAR | 跨事件的平均 CAR |
# | CAAR 标准误 | $\sqrt{\sum_{s=1}^{t} \sigma_s^2 / n_s}$ |
#
# <a id="interpretation-guide"></a>
#
# ### 解读指引
#
# | 形态 | 含义 | 对交易的启示 |
# |---------|---------|---------------------|
# | 事件前漂移 | 信息泄露 | 事件后的超额收益有限 |
# | 事件日跳变 | 消息在公告时集中释放 | 事件发生的具体时点很重要 |
# | 事件后漂移 | 市场反应不足 | 事件后存在动量 |
# | 反转 | 市场反应过度 | 均值回归 |
#
# <a id="caveats"></a>
#
# ### 注意事项
#
# - 事件聚集会抬高 t 统计量。
# - 窗口重叠会污染估计。
# - 需要排查混杂事件。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **对齐很重要**：在唯一的共享日期索引上，按整数偏移量定位事件窗口，避免日期重复或缺失造成窗口错位。
#
# 2. **CAAR 的方差需要累加**：$\text{SE}(\text{CAAR}_t) = \sqrt{\sum_s
#    \sigma_s^2 / n_s}$。每日方差逐项相加，无须使用滚动公式传播。
#
# 3. **用事件研究验证信号**：如果信号有预测力，信号触发的“事件”之后应当产生显著异常收益。
#
# 4. **留意事件聚集**：同一天发生的多个事件会破坏 t 检验赖以成立的独立性假设。
#
# 5. **设定最短间隔以防重叠**：同一标的的事件至少间隔 20–30 天，使估计窗口免受事件影响。
#
# <a id="next-notebook"></a>
#
# ### 下一篇笔记本
#
# - `case_study_feature_summary`：汇总各案例研究中的特征。
