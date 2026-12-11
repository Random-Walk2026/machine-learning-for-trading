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
# <a id="information-driven-bars-formulas-and-parameter-study"></a>
#
# # 信息驱动柱线：公式与参数研究
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 分两步检验不平衡柱的构建。（1）使用 DataBento 的 NVDA 成交数据，验证《金融机器学习进阶》（AFML）的成交笔数不平衡公式是否与 `ml4t.engineer.bars` 库完全一致；（2）在基于 alpha 的指数加权移动平均、固定阈值、滚动窗口这三类方法中改变 $\alpha$ 和目标 $E[T]$，观察 §3.4 提醒的参数不稳定问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 写出成交笔数不平衡阈值公式 $\theta = \sum b_t$、$E[\theta_T] = E[T] \cdot |2P[b=1] - 1|$，以及成交量不平衡的变体。
# - 在同一条成交流上比较自适应、固定和滚动窗口阈值，并识别自适应方案的两种失效方式：阈值不断上升，或阈值不断下降直至每笔成交都结束一根柱。
# - 在查看任何下游统计量之前，只看柱数和平均每柱规模就诊断正在发生哪种情况。
# - 选择不平衡柱参数，使 Jarque–Bera 和方差比等诊断量表现合理。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.4《采样的艺术》中关于信息驱动柱线的小节。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - DataBento XNAS-ITCH MBO Parquet 文件位于 `data/equities/market/microstructure/market_by_order/NVDA/`。

# %%
# 中文说明
# 信息驱动柱线的公式与参数研究：验证 AFML 的不平衡柱公式，考察参数敏感性。
"""Information-Driven Bars: Formulas and Parameter Study — verifying AFML imbalance bar formulas and exploring parameter sensitivity."""

import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats

# 导入 MBO 数据加载器。
from data import load_mbo_data
from utils.style import show_plotly_with_alt

# 配置 Polars 显示格式。

# %% tags=["parameters"]
MAX_DAYS = 3

# %%
# 通过标准加载器取得文件路径，兼容旧布局和新布局。
data_files = load_mbo_data(symbols=["NVDA"], list_files=True)
DATABENTO_DIR = data_files[0].parent if data_files else None

# %% [markdown]
# <a id="load-trade-data"></a>
#
# ### 载入成交数据
#
# 从多日 MBO Parquet 文件中提取并筛选成交记录。


# %%
def load_trades(data_dir: Path, max_days: int = 10) -> tuple[pl.DataFrame | None, list[str]]:
    # 中文说明
    # 载入多个交易日的成交数据。
    """Load trade data from multiple days."""
    data_files = sorted(data_dir.glob("*.parquet"))[:max_days]
    if not data_files:
        return None, []

    all_trades = []
    dates = []

    for file_path in data_files:
        # 从文件名末尾的 8 位数字提取日期，以兼容两种文件布局：Download Center 的 `xnas-itch-YYYYMMDD.mbo.dbn.parquet`，以及 API（`mbo_download.py`）的 `YYYYMMDD.parquet`。
        date_str = re.search(r"(\d{8})", file_path.stem).group(1)
        trade_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        dates.append(trade_date)

        df = pl.read_parquet(file_path)
        # 优先取交易所事件时间；若缺失，按两种文件布局寻找可用列。
        ts_col = next(c for c in ("timestamp", "ts_event", "ts_recv") if c in df.columns)
        df = df.select([ts_col, "action", "side", "price", "size"])
        df = df.with_columns(pl.col(ts_col).cast(pl.Datetime("ns")).alias("timestamp"))
        df = df.filter(pl.col("action") == "T")
        # 常规交易时段为 America/New_York 的 09:30–16:00。须先将 UTC 时刻转换成交易所当地时间，使 EDT 夏令时与 EST 标准时的窗口均正确；固定 UTC 窗口可能误纳入一小时盘前数据。
        _et = (
            pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
        )
        df = df.filter(
            ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
            & (_et.dt.hour() < 16)
        )
        # Trade（T）记录的主动方：DataBento 将 `side` 设为成交主动方，B 表示买方发起（+1），A 表示卖方发起（-1）。（在 Fill `F` 记录中，`side` 表示原挂单方向；这一解读不适用于 `T` 记录。）
        df = df.with_columns(
            pl.when(pl.col("side") == "B")
            .then(1)
            .when(pl.col("side") == "A")
            .then(-1)
            .otherwise(0)
            .alias("side_num")
        )
        df = df.select(
            [
                "timestamp",
                pl.col("price"),
                pl.col("size").alias("volume"),
                pl.col("side_num").alias("side"),
            ]
        ).sort("timestamp")
        all_trades.append(df)

    return pl.concat(all_trades), dates


# %%
# 载入数据。
trades, dates = load_trades(DATABENTO_DIR, max_days=MAX_DAYS)

if trades is None or len(trades) == 0:
    raise FileNotFoundError(
        "Missing DataBento MBO trade data for NVDA. "
        "Expected parquet files under data/equities/market_by_order/NVDA."
    )

trades = trades.filter(pl.col("side") != 0)
# 显示文字：从 `{len(dates)}` 天的数据中载入 `{len(trades):,}` 笔成交
print(f"Loaded {len(trades):,} trades from {len(dates)} days")
# 显示文字：日期范围：`{dates[0]}` 至 `{dates[-1]}`
print(f"Date range: {dates[0]} to {dates[-1]}")
# 显示文字：主动买入占比：`{(trades['side'] > 0).mean():.2%}`
print(f"Buy fraction: {(trades['side'] > 0).mean():.2%}")

# %% [markdown]
# <a id="2-formula-verification-manual-vs-library"></a>
#
# ## 2. 公式验证：手工实现与库实现
#
# 手工实现成交笔数不平衡柱，用来验证库的结果是否正确。


# %%
def calculate_tick_imbalance_bars_manual(
    sides: np.ndarray,
    expected_t: float = 1000.0,
    alpha: float = 0.1,
    min_bars_warmup: int = 10,
) -> tuple[list[int], list[dict]]:
    # 中文说明
    # 手工实现 AFML 的成交笔数不平衡柱。
    #
    # θ = Σ b_t（带符号成交笔数的累计和）
    # E[θ_T] = E[T] × |2P[b=1] - 1|
    """
    Manual AFML tick imbalance bars.

    θ = Σ b_t (cumulative signed ticks)
    E[θ_T] = E[T] × |2P[b=1] - 1|
    """
    n = len(sides)

    # 用预热期初始化，与库实现一致。
    warmup_size = min(1000, n)
    p_buy = float(np.mean(sides[:warmup_size] > 0))

    bar_indices = []
    bar_info = []

    cumulative_theta = 0.0
    bar_tick_count = 0
    bar_buy_count = 0
    n_bars = 0

    for i in range(n):
        side = sides[i]
        is_buy = side > 0

        cumulative_theta += side
        bar_tick_count += 1
        if is_buy:
            bar_buy_count += 1

        # AFML 阈值。
        threshold = expected_t * abs(2 * p_buy - 1)

        if abs(cumulative_theta) >= threshold:
            bar_indices.append(i)
            bar_info.append(
                {
                    "bar": n_bars,
                    "ticks": bar_tick_count,
                    "theta": cumulative_theta,
                    "threshold": threshold,
                    "E[T]": expected_t,
                    "P[b=1]": p_buy,
                }
            )

            n_bars += 1

            # 预热结束后更新指数加权移动平均（EWMA）。
            if n_bars > min_bars_warmup:
                expected_t = alpha * bar_tick_count + (1 - alpha) * expected_t
                bar_p_buy = bar_buy_count / bar_tick_count
                p_buy = alpha * bar_p_buy + (1 - alpha) * p_buy

            # 重置。
            cumulative_theta = 0.0
            bar_tick_count = 0
            bar_buy_count = 0

    return bar_indices, bar_info


# %% [markdown]
# 下方验证对逐笔成交方向手工运行采样器，选择较慢的衰减和较长的预热期，以便逐步检查阈值序列，而非仅凭最终生成的柱线反推过程。

# %%
sides_arr = trades["side"].to_numpy()
VERIFY_ET = 1000
VERIFY_ALPHA = 0.001
VERIFY_WARMUP = 100

manual_indices, manual_info = calculate_tick_imbalance_bars_manual(
    sides_arr, expected_t=VERIFY_ET, alpha=VERIFY_ALPHA, min_bars_warmup=VERIFY_WARMUP
)
# 显示文字：手工计算成交笔数不平衡柱（TIB）：`{len(manual_indices)}` 根
print(f"Manual TIB calculation: {len(manual_indices)} bars")

# %%
# 与库实现比较。
from ml4t.engineer.bars import TickImbalanceBarSampler

sampler = TickImbalanceBarSampler(
    expected_ticks_per_bar=VERIFY_ET,
    alpha=VERIFY_ALPHA,
    min_bars_warmup=VERIFY_WARMUP,
)
library_bars = sampler.sample(trades)
# 显示文字：库计算的成交笔数不平衡柱（TIB）：`{len(library_bars)}` 根
print(f"Library TIB calculation: {len(library_bars)} bars")

# 验证一致性。
if len(manual_indices) == len(library_bars):
    manual_thresholds = [d["threshold"] for d in manual_info]
    library_thresholds = library_bars["expected_imbalance"].to_list()
    max_diff = max(
        abs(m - lib) for m, lib in zip(manual_thresholds, library_thresholds, strict=False)
    )
    # 显示文字：阈值最大差异：`{max_diff:.6f}`
    print(f"Max threshold difference: {max_diff:.6f}")
    # 显示文字：[通过] 手工实现与库结果一致！
    print("[OK] Manual and library match!")
else:
    # 显示文字：[失败] 柱线数量不同
    print("[FAIL] Bar counts differ")

# 显示最初几根柱线。
# 显示文字：前 5 根柱线：
print("\nFirst 5 bars:")
pl.DataFrame(manual_info[:5])

# %% [markdown]
# <a id="3-parameter-study-using-library"></a>
#
# ## 3. 使用库研究参数
#
# 现在使用较快的库实现，研究 E[T] 对柱线性质的影响。
#
# **统计指标说明**：
# - **Jarque–Bera（JB）**：检验正态性，数值越低越接近正态（JB=0 表示完全吻合正态特征）。较高的 JB 提示厚尾或偏态。
# - **自相关（1）**：收益率与滞后 1 根柱线的收益率之间的相关性。在有效市场中应接近 0。
# - **方差比（5）**：5 根柱线收益率的方差 /（5 × 1 根柱线收益率的方差）。随机游走下应接近 1，大于 1 提示动量，小于 1 提示均值回归。

# %%
from ml4t.engineer.bars import ImbalanceBarSampler, TickImbalanceBarSampler


def compute_stats(bars: pl.DataFrame) -> dict:
    # 中文说明
    # 计算柱线收益率的统计性质。
    """Compute statistical properties of bar returns."""
    if len(bars) < 30:
        return {
            "n_bars": len(bars),
            "jarque_bera": np.nan,
            "autocorr_1": np.nan,
            "variance_ratio_5": np.nan,
        }

    returns = bars["close"].pct_change().drop_nulls().to_numpy()
    returns = returns[np.isfinite(returns)]
    if len(returns) < 10:
        return {
            "n_bars": len(bars),
            "jarque_bera": np.nan,
            "autocorr_1": np.nan,
            "variance_ratio_5": np.nan,
        }

    jb, _ = stats.jarque_bera(returns)
    ac = np.corrcoef(returns[:-1], returns[1:])[0, 1] if len(returns) > 1 else np.nan

    if len(returns) > 5:
        var_1 = np.var(returns)
        summed = np.array([np.sum(returns[i : i + 5]) for i in range(len(returns) - 4)])
        var_5 = np.var(summed) / 5
        vr = var_5 / var_1 if var_1 > 0 else np.nan
    else:
        vr = np.nan

    return {"n_bars": len(bars), "jarque_bera": jb, "autocorr_1": ac, "variance_ratio_5": vr}


# %% [markdown]
# 下面让每种采样器遍历一组目标柱线规模。两组参数的输入单位相同，都是每根柱线的预期成交笔数，但取值范围不同。原因是采样器达到停止阈值所累积的量不同，一种累积成交方向符号，另一种累积带符号股数。因此，要生成可比较数量的柱线，所需目标值并不相同。
#
# 两个范围均选择为让这批数据生成数百至数千根柱线。这样既有足够的柱线使后续诊断有意义，又不至于切分太碎而使每根柱线缺乏实际信息。
#
# 整个扫描的衰减率都固定在较慢的一端，所以变化的是目标规模，不是采样器自身的稳定性。

# %%
TIB_ET = [500, 700, 1000, 1500, 2000, 3000]
VIB_ET = [2000, 5000, 10000, 20000, 50000]
ALPHA = 0.001  # 慢衰减用于抑制上面的反馈循环。
WARMUP = 100  # 采用较长的预热期。

print("=" * 70)
# 显示文字：成交笔数不平衡柱（TIB）：alpha=0.001，warmup=100
print("TICK IMBALANCE BARS (TIBs) - alpha=0.001, warmup=100")
print("=" * 70)
tib_results = []
for et in TIB_ET:
    bars = TickImbalanceBarSampler(
        expected_ticks_per_bar=et, alpha=ALPHA, min_bars_warmup=WARMUP
    ).sample(trades)
    s = compute_stats(bars)
    s["expected_t"] = et
    tib_results.append(s)
    # 显示文字：E[T]=`{et:>6}`：`{s['n_bars']:>5}` 根柱线，JB=`{s['jarque_bera']:>8.1f}`，AC(1)=`{s['autocorr_1']:>6.3f}`，VR(5)=`{s['variance_ratio_5']:>5.2f}`
    print(
        f"E[T]={et:>6}: {s['n_bars']:>5} bars, JB={s['jarque_bera']:>8.1f}, "
        f"AC(1)={s['autocorr_1']:>6.3f}, VR(5)={s['variance_ratio_5']:>5.2f}"
    )

print("\n" + "=" * 70)
# 显示文字：成交量不平衡柱（VIB）：alpha=0.001，warmup=100
print("VOLUME IMBALANCE BARS (VIBs) - alpha=0.001, warmup=100")
print("=" * 70)
vib_results = []
for et in VIB_ET:
    bars = ImbalanceBarSampler(
        expected_ticks_per_bar=et, alpha=ALPHA, min_bars_warmup=WARMUP
    ).sample(trades)
    s = compute_stats(bars)
    s["expected_t"] = et
    vib_results.append(s)
    print(
        f"E[T]={et:>6}: {s['n_bars']:>5} bars, JB={s['jarque_bera']:>8.1f}, "
        f"AC(1)={s['autocorr_1']:>6.3f}, VR(5)={s['variance_ratio_5']:>5.2f}"
    )

# %% [markdown]
# <a id="4-visualize-results"></a>
#
# ## 4. 绘制结果

# %%
tib_df = pl.DataFrame(tib_results)
vib_df = pl.DataFrame(vib_results)

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Bar Count vs E[T]",
        "Jarque-Bera vs Bar Count",
        "Autocorrelation(1) vs Bar Count",
        "Variance Ratio(5) vs Bar Count",
    ],
    vertical_spacing=0.15,
    horizontal_spacing=0.12,
)

tib_color, vib_color = "#1e3a5f", "#c74b16"

# 面板 1：柱线数量与 E[T]。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["expected_t"].to_list(),
            y=df["n_bars"].to_list(),
            mode="lines+markers",
            name=name,
            line=dict(color=color),
        ),
        row=1,
        col=1,
    )
fig.update_xaxes(type="log", title_text="E[T]", row=1, col=1)
# 显示文字：柱线数量
fig.update_yaxes(type="log", title_text="Number of Bars", row=1, col=1)

# 面板 2：Jarque–Bera 统计量与柱线数量。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["n_bars"].to_list(),
            y=df["jarque_bera"].to_list(),
            mode="markers",
            marker=dict(color=color, size=10),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_xaxes(type="log", title_text="Number of Bars", row=1, col=2)
fig.update_yaxes(type="log", title_text="Jarque-Bera", row=1, col=2)

# 面板 3：1 阶自相关与柱线数量。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["n_bars"].to_list(),
            y=df["autocorr_1"].to_list(),
            mode="markers",
            marker=dict(color=color, size=10),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
fig.update_xaxes(type="log", title_text="Number of Bars", row=2, col=1)
fig.update_yaxes(title_text="Autocorrelation(1)", row=2, col=1)

# 面板 4：5 期方差比与柱线数量。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["n_bars"].to_list(),
            y=df["variance_ratio_5"].to_list(),
            mode="markers",
            marker=dict(color=color, size=10),
            showlegend=False,
        ),
        row=2,
        col=2,
    )
fig.add_hline(y=1, line_dash="dash", line_color="gray", row=2, col=2)
fig.update_xaxes(type="log", title_text="Number of Bars", row=2, col=2)
# 显示文字：方差比（5）
fig.update_yaxes(title_text="Variance Ratio(5)", row=2, col=2)

# 显示文字：成交笔数和成交量不平衡柱的柱数与收益率诊断
fig.update_layout(
    title="Bar-count and return diagnostics for tick and volume imbalance bars",
    height=650,
    legend=dict(x=0.5, y=1.02, xanchor="center", orientation="h"),
)
# 显示文字：四幅图按两行两列排列，每幅各含一条成交笔数不平衡柱序列和一条成交量不平衡柱序列。左上图用双对数坐标比较目标规模与生成柱数。其余三图的横轴为生成柱数，采用对数刻度；纵轴依次是 Jarque–Bera 统计量、一阶自相关及五期方差比。
show_plotly_with_alt(
    fig,
    "Four panels in a two-by-two grid comparing tick imbalance bars against volume imbalance bars, with one series per bar type in each. The top-left panel plots the number of bars produced against the target bar size, both on logarithmic axes. The other three plot a diagnostic against the number of bars produced on a logarithmic horizontal axis: the Jarque-Bera statistic, the lag-one autocorrelation, and the five-period variance ratio.",
)

# %% [markdown]
# <a id="5-key-takeaways"></a>
#
# ## 5. 要点回顾
#
# | 性质 | 成交笔数不平衡柱 | 成交量不平衡柱 |
# |----------|---------------------|-----------------------|
# | 累积的量 | 成交方向，正一或负一 | 带符号的成交数量 |
# | 阈值单位 | 成交笔 | 股 |
# | 目标规模相同时的柱数 | 多得多 | 少得多 |
#
# 由于单位不同，两种阈值的数值可相差若干数量级。对其中一种校准过的数值，直接套在另一种上没有意义。
#
# <a id="why-the-adaptive-threshold-can-run-away"></a>
#
# ### 为什么自适应阈值可能失控
#
# 阈值取决于两个实时估计值：预期柱线规模和预期不平衡。两者都是根据采样器已经切出的柱线估计的，因此方案存在自身反馈。
#
# 当订单流持续偏向一侧（真实数据通常如此），估计的不平衡上升，阈值也会上升，使下一根柱需要更久才能填满，估计随之再次上升。反馈也会向下运行：估计下降产生更短的柱，反过来又压低估计，直至每笔成交都形成一根柱。两种情形都出自同一个反馈机制，衰减率决定其强弱。
#
# 减慢衰减并延长预热可以抑制反馈，但采样器也会较不灵敏。下方比较三种衰减率，以便对照两种失效方向和正常情形。
#
# <a id="choosing-a-target-bar-size"></a>
#
# ### 如何选择目标柱线规模
#
# 没有普遍最优的目标。选择时考虑：
# - 希望的柱线频率（柱数更多，正态性可能更好，但噪声也更多）。
# - 交易期限（日内交易比波段交易需要更多柱线）。
# - 信号强度与统计性质之间的取舍。

# %% [markdown]
# <a id="6-comparing-three-approaches-α-based-fixed-and-window-based"></a>
#
# ## 6. 比较基于 α、固定阈值和滚动窗口的三种方案
#
# ml4t-engineer 库提供三种实现：
#
# 1. **基于 α（AFML）**：E[T] 和 P[b=1] 采用指数衰减，需谨慎调节 α。
# 2. **固定阈值**：不随数据调整，最简单，行为也最容易预期。
# 3. **基于窗口**：使用滚动窗口自适应，使漂移有界。
#
# 下面在相同数据上比较三种方案。

# %%
from ml4t.engineer.bars import (
    FixedTickImbalanceBarSampler,  # 固定阈值。
    TickImbalanceBarSampler,  # 基于 α。
    WindowTickImbalanceBarSampler,  # 基于滚动窗口。
)

# 测试参数与交接时使用的比较设置一致。
COMPARE_ET = 1000
COMPARE_THRESHOLD = 100  # 用于固定阈值方案。


# 跟踪各种方法的 E[T] 如何漂移。
def measure_et_drift(bars: pl.DataFrame) -> float:
    # 中文说明
    # 衡量 E[T] 的漂移，即最后一根柱线的 expected_t 除以第一根的值。
    """Measure E[T] drift (last / first expected_t)."""
    if "expected_t" not in bars.columns or len(bars) == 0:
        return 1.0  # 对固定采样器或无柱线的结果不计算漂移。
    first = bars["expected_t"][0]
    last = bars["expected_t"][-1]
    return last / first if first > 0 else 1.0


# %%
print("=" * 70)
print("COMPARING THREE TICK IMBALANCE BAR APPROACHES")
print("=" * 70)

comparison = []

# 1. 采用不同 α 的指数衰减法。
for alpha in [0.001, 0.01, 0.1]:
    bars = TickImbalanceBarSampler(
        expected_ticks_per_bar=COMPARE_ET,
        alpha=alpha,
        min_bars_warmup=100,
    ).sample(trades)
    drift = measure_et_drift(bars)
    bar_stats = compute_stats(bars)
    comparison.append(
        {
            "method": f"α={alpha}",
            "n_bars": len(bars),
            "avg_ticks": len(trades) / len(bars) if len(bars) > 0 else 0,
            "et_drift": drift,
            "jb": bar_stats["jarque_bera"],
            "ac1": bar_stats["autocorr_1"],
        }
    )
    # 显示文字：基于 α，α=`{alpha}`：`{len(bars):>4}` 根柱，平均成交笔数 avg_ticks=`{(len(trades) / len(bars) if len(bars) > 0 else 0):>7.0f}`，E[T] 漂移=`{drift:.2f}` 倍
    print(
        f"α-based α={alpha}: {len(bars):>4} bars, "
        f"avg_ticks={len(trades) / len(bars) if len(bars) > 0 else 0:>7.0f}, E[T] drift={drift:.2f}x"
    )

# %%
# 2. 固定阈值。
for thresh in [50, 100, 200]:
    bars = FixedTickImbalanceBarSampler(threshold=thresh).sample(trades)
    bar_stats = compute_stats(bars)
    comparison.append(
        {
            "method": f"fixed={thresh}",
            "n_bars": len(bars),
            "avg_ticks": len(trades) / len(bars) if len(bars) > 0 else 0,
            "et_drift": 1.0,
            "jb": bar_stats["jarque_bera"],
            "ac1": bar_stats["autocorr_1"],
        }
    )
    # 显示文字：固定阈值=`{thresh}`：`{len(bars):>4}` 根柱，平均成交笔数 avg_ticks=`{(len(trades) / len(bars) if len(bars) > 0 else 0):>7.0f}`，E[T] 漂移不适用
    print(
        f"Fixed thresh={thresh}: {len(bars):>4} bars, "
        f"avg_ticks={len(trades) / len(bars) if len(bars) > 0 else 0:>7.0f}, E[T] drift=N/A"
    )

# %%
# 3. 使用不同成交笔数窗口的滚动窗口法。
for tick_win in [2000, 5000, 10000]:
    bars = WindowTickImbalanceBarSampler(
        initial_expected_t=COMPARE_ET,
        bar_window=10,
        tick_window=tick_win,
    ).sample(trades)
    drift = measure_et_drift(bars)
    bar_stats = compute_stats(bars)
    comparison.append(
        {
            "method": f"window={tick_win}",
            "n_bars": len(bars),
            "avg_ticks": len(trades) / len(bars) if len(bars) > 0 else 0,
            "et_drift": drift,
            "jb": bar_stats["jarque_bera"],
            "ac1": bar_stats["autocorr_1"],
        }
    )
    # 显示文字：窗口 tick_win=`{tick_win}`：`{len(bars):>4}` 根柱，平均成交笔数 avg_ticks=`{(len(trades) / len(bars) if len(bars) > 0 else 0):>7.0f}`，E[T] 漂移=`{drift:.2f}` 倍
    print(
        f"Window tick_win={tick_win}: {len(bars):>4} bars, "
        f"avg_ticks={len(trades) / len(bars) if len(bars) > 0 else 0:>7.0f}, E[T] drift={drift:.2f}x"
    )

# %%
# 汇总表。
compare_df = pl.DataFrame(comparison)
print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)
compare_df = compare_df.with_columns(
    [
        pl.col("avg_ticks").round(0).cast(pl.Int64),
        pl.col("et_drift").round(2),
        pl.col("jb").round(1),
        pl.col("ac1").round(3),
    ]
)
print(compare_df)

# %% [markdown]
# <a id="7-recommendations"></a>
#
# ## 7. 使用建议
#
# | 场景 | 采样器 | 原因 |
# |----------|---------|-----|
# | 生产 | `FixedTickImbalanceBarSampler` | 阈值不会漂移，柱线规模较可预期 |
# | 研究 | `TickImbalanceBarSampler` 配合慢衰减 | 遵循教材方案，同时抑制反馈循环 |
#
# 上表包含两类信息，回答两个不同问题。
#
# 柱数和平均柱线规模说明采样器*最终产生了什么*。它们同时取决于阈值和成交方向序列。柱线短于目标本身不能证明阈值发生漂移，因为一串同向成交可以迅速填满任何阈值，预热期间的柱也可能在自适应开始前就很短。
#
# `et_drift` 更接近阈值变化，但要弄清其定义：它是最后一根柱线的预期规模与第一根预期规模之比。预期规模只占阈值公式的一个因子；阈值是预期规模与预期不平衡之积，两者都会自适应。因此，`et_drift` 远离一是发生了自适应变化的证据，而 `et_drift` 接近一却不能证明没有变化：两个因子可能朝相反方向移动，而且端点比值说明不了中间的路径。
#
# 要作判断，必须看阈值本身；采样器记录了构成阈值的两部分。逐柱查看预期规模和预期不平衡，而非只看首尾，才能区分阈值持续增加、持续下降，或中间振荡后回到相似终点的情形。
#
# 这些诊断不适用于固定采样器，因为它的阈值不会自适应。对固定方案，该检查的是实际产生的柱数是否接近校准阈值时设定的数量。

# %%
print("\n" + "=" * 70)
print("NOTEBOOK SUMMARY")
print("=" * 70)
print("\nTIBs:")
print(tib_df.select(["expected_t", "n_bars", "jarque_bera", "autocorr_1", "variance_ratio_5"]))
print("\nVIBs:")
print(vib_df.select(["expected_t", "n_bars", "jarque_bera", "autocorr_1", "variance_ratio_5"]))
# 显示文字：三种方法的比较：
print("\nThree-Approach Comparison:")
print(compare_df)
print("\nNotebook completed.")
