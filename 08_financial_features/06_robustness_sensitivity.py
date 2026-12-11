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
# <a id="robustness-and-sensitivity-analysis"></a>
#
# # 稳健性与敏感性分析
#
# **第 8 章：特征工程**
# **对应小节**：8.6，组合特征与控制搜索范围
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 合理调整参数、更换市场状态或改变实现方式之后，稳健的信号仍能保持表现。本笔记本通过参数扫描、按市场状态分组以及信号与状态的交互来检验稳健性。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 通过参数扫描分析响应曲面。
# 2. 用**近似最优区域的宽度**定义稳健性。
# 3. 选择合适的条件变量，分析各市场状态下的信息系数（IC）。
# 4. 构造信号与状态的交互特征，包括门控、缩放和条件分析。
# 5. 用 RAS 修正参数搜索带来的偏差。
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**。

# %%
# 中文说明
# 稳健性与敏感性：扫描参数、按市场状态做条件分析，并构造交互特征。
"""Robustness and Sensitivity: parameter sweeps, regime conditioning, and interaction features."""

from __future__ import annotations

import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from ml4t.diagnostic.metrics import pooled_ic
from plotly.subplots import make_subplots

from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
    show_with_alt,
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-01-01"
SEED = 42
# 下列诊断使用的阈值在这里统一定义，使代码、打印结果和正文采用相同口径。
ROBUST_THRESHOLD_PCT = 0.90  # 参数对应的表现达到峰值的这个比例，即进入稳健区域
REGIME_IC_RANGE_MIN = 0.04  # 如果各状态间的 IC 极差低于此值，就没有必要进行条件分析

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 载入数据

# %%
from data import load_etfs

etfs = load_etfs()

# %% [markdown]
# 参数扫描和稳健性诊断属于开发阶段的决策，留出集不得参与这些决策。具体规则见 `06_strategy_definition/02_cv_foundations`。留出期的起始边界由案例自身的 `setup.yaml` 文件中的 `evaluation.holdout_start` 指定。分析窗口受该边界约束，即使覆盖 `END_DATE` 也无法将窗口延伸到留出期。下文所有 IC 计算均只使用留出期开始前的数据，包括参数扫描、参数搜索偏差修正、按市场状态进行的条件分析，以及对不同实现方式的比较。

# %%
setup = yaml.safe_load((get_case_study_dir("etfs") / "config" / "setup.yaml").read_text())
HOLDOUT_START = setup["evaluation"]["holdout_start"]
end_date = min(
    datetime.strptime(END_DATE, "%Y-%m-%d"),
    datetime.strptime(HOLDOUT_START, "%Y-%m-%d"),
)

etfs_filtered = etfs.filter(
    (pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d"))
    & (pl.col("timestamp") < end_date)
).sort(["symbol", "timestamp"])

# 显示文字：ETF 数据：`{len(etfs_filtered):,}` 行
print(f"ETF data: {len(etfs_filtered):,} rows")
print(f"Symbols: {etfs_filtered['symbol'].n_unique()}")
# 显示文字：日期范围：`{etfs_filtered['timestamp'].min()}` 至 `{etfs_filtered['timestamp'].max()}`
print(f"Date range: {etfs_filtered['timestamp'].min()} to {etfs_filtered['timestamp'].max()}")

# %%
prices_wide = (
    etfs_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
)

symbols = [c for c in prices_wide.columns if c != "timestamp"]
# 显示文字：正在为 `{len(symbols)}` 个交易标的计算特征
print(f"Computing features for {len(symbols)} symbols")

# %% [markdown]
# <a id="ic-computation-helpers"></a>
#
# ## IC 计算辅助函数
#
# 所有 IC 统计量都通过 `ml4t-diagnostic` 库计算异方差与自相关一致（HAC）标准误，以处理时间序列相关性。

# %%
from ml4t.diagnostic.metrics import compute_ic_hac_stats


def _ic_stats_with_icir(ic_series: np.ndarray, label_horizon: int | None = None) -> dict:
    # 中文说明
    # 计算经 HAC 调整的 IC 统计量，并增加 ICIR（IC 均值 / IC 标准差）。
    #
    # 将 ``label_horizon`` 传给 HAC 带宽参数，使远期收益标签在时间上重叠时，Newey–West 滞后阶数至少为 ``horizon - 1``。
    """Compute HAC-adjusted IC stats and add ICIR (mean IC / std IC).

    ``label_horizon`` is forwarded to the HAC bandwidth so overlapping
    forward-return labels get a Newey-West lag of at least ``horizon - 1``.
    """
    stats = compute_ic_hac_stats(ic_series, label_horizon=label_horizon)
    std_ic = float(np.std(ic_series[~np.isnan(ic_series)], ddof=1))
    stats["icir"] = stats["mean_ic"] / std_ic if std_ic > 0 else np.nan
    return stats


# %% [markdown]
# <a id="compute-ic-series-for-a-momentum-signal"></a>
#
# ### 计算动量信号的 IC 序列
#
# 逐个日期计算动量信号与远期收益在当日横截面上的 Spearman 秩相关系数。


# %%
def compute_momentum_ic_series(
    prices_df: pl.DataFrame,
    symbols: list[str],
    lookback: int,
    forward_horizon: int = 20,
) -> np.ndarray:
    # 中文说明
    # 计算动量信号的每日横截面 IC 序列。
    """Compute daily cross-sectional IC series for a momentum signal."""
    momentum = prices_df.select(
        pl.col("timestamp"),
        *[(pl.col(s) / pl.col(s).shift(lookback) - 1).alias(s) for s in symbols],
    )
    forward_ret = prices_df.select(
        pl.col("timestamp"),
        *[(pl.col(s).shift(-forward_horizon) / pl.col(s) - 1).alias(s) for s in symbols],
    )

    mom_long = momentum.unpivot(index="timestamp", variable_name="symbol", value_name="signal")
    fwd_long = forward_ret.unpivot(index="timestamp", variable_name="symbol", value_name="fwd_ret")

    merged = mom_long.join(fwd_long, on=["timestamp", "symbol"], how="inner").drop_nulls()

    ics = []
    for date in merged["timestamp"].unique().sort().to_list():
        day_data = merged.filter(pl.col("timestamp") == date)
        if len(day_data) >= 10:
            sig_vals = day_data["signal"].to_numpy()
            ret_vals = day_data["fwd_ret"].to_numpy()
            valid = np.isfinite(sig_vals) & np.isfinite(ret_vals)
            if np.sum(valid) >= 10:
                ic = pooled_ic(sig_vals[valid], ret_vals[valid])
                if not np.isnan(ic):
                    ics.append(ic)

    return np.array(ics)


# %% [markdown]
# <a id="parameter-sweep-response-surface"></a>
#
# ## 参数扫描与响应曲面
#
# 改变动量回看期，观察 IC 如何随之变化。目标是理解**响应曲面**并找出**稳健区域**，而非只取表现“最好”的参数。
#
# **每次只调一个参数**：扫描只改变回看期，固定收益指标、归一化方式和标签期限等其他选择。同时更改多个参数，就无法将表现变化归因于某一个选择。

# %%
LOOKBACK_RANGE = [5, 10, 21, 42, 63, 126, 189, 252]
FORWARD_HORIZON = 20

sweep_results = {}

# 显示文字：参数扫描：动量回看期
print("Parameter Sweep: Momentum Lookback")
print("-" * 60)

for lb in LOOKBACK_RANGE:
    ic_series = compute_momentum_ic_series(prices_wide, symbols, lb, FORWARD_HORIZON)

    if len(ic_series) >= 20:
        stats_result = _ic_stats_with_icir(ic_series, label_horizon=FORWARD_HORIZON)
        stats_result["ics"] = ic_series  # 保留供后续使用
        sweep_results[lb] = stats_result

        sig = (
            "***"
            if stats_result["p_value"] < 0.01
            else (
                "**"
                if stats_result["p_value"] < 0.05
                else ("*" if stats_result["p_value"] < 0.10 else "")
            )
        )

        # 显示文字：回看 `{lb:3d}` 天：IC=`{stats_result['mean_ic']:.4f}`，ICIR=`{stats_result['icir']:.2f}`，HAC t=`{stats_result['t_stat']:.2f}``{sig}`
        print(
            f"  Lookback {lb:3d}d: IC={stats_result['mean_ic']:.4f}, "
            f"ICIR={stats_result['icir']:.2f}, "
            f"HAC t={stats_result['t_stat']:.2f}{sig}"
        )

# %%
# 绘制响应曲面
if sweep_results:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Mean IC by Lookback", "ICIR by Lookback"],
        horizontal_spacing=0.13,
    )

    lbs = list(sweep_results.keys())
    mean_ics = [sweep_results[lb]["mean_ic"] for lb in lbs]
    icirs = [sweep_results[lb]["icir"] for lb in lbs]
    hac_ses = [sweep_results[lb]["hac_se"] for lb in lbs]

    fig.add_trace(
        go.Scatter(
            x=lbs,
            y=mean_ics,
            mode="lines+markers",
            name="Mean IC",
            line=dict(color=COLORS["blue"]),
            error_y=dict(type="data", array=[1.96 * se for se in hac_ses]),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=lbs,
            y=icirs,
            mode="lines+markers",
            name="ICIR",
            line=dict(color=COLORS["amber"]),
        ),
        row=1,
        col=2,
    )

    # 显示文字：ETF 动量随回看窗口变化的响应曲面（95% HAC 置信带）
    fig.update_layout(
        title="ETF momentum response surface across lookback windows (95% HAC band)",
        height=400,
        showlegend=False,
    )
    # 显示文字：回看期（天）
    fig.update_xaxes(title_text="Lookback (days)", row=1, col=1)
    fig.update_xaxes(title_text="Lookback (days)", row=1, col=2)
    # 显示文字：平均 IC
    fig.update_yaxes(title_text="Mean IC", row=1, col=1)
    fig.update_yaxes(title_text="ICIR", row=1, col=2)

    # 显示文字：两幅并排的图都扫描动量信号的回看窗口，横轴以天计，从几天延伸至约二百五十天。左图用深色折线表示平均信息系数，竖直误差棒表示百分之九十五的置信区间，虚线标出零值。曲线始于零以下，在四十天左右触底，在一百天附近上穿零线，到一百九十天左右形成较宽的高点，最右端又回落到零线。包括高点在内，每根误差棒都跨过零线。右图以琥珀色折线绘制同一组估计值的信息比率，不画误差棒，用实线标出零值，走势与左图相似。
    show_plotly_with_alt(
        fig,
        (
            "Two side-by-side panels sweeping a momentum lookback window, both with lookback "
            "in days on the horizontal axis running from a few days to about two hundred "
            "and fifty. The left panel plots mean information coefficient as a dark line "
            "with vertical error bars for a ninety-five percent band, against a dashed zero "
            "line: the line starts slightly below zero, dips to its lowest around forty "
            "days, climbs through zero near a hundred days to a broad high around a hundred "
            "and ninety, then falls back to the line at the right edge. Every error bar "
            "crosses zero, including the one at the high point. The right panel plots the "
            "information ratio of the same estimates as an amber line with no error bars, "
            "tracing the same shape against a solid zero line."
        ),
    )

# %% [markdown]
# <a id="robustness-breadth-of-near-optimal-region"></a>
#
# ## 稳健性：近似最优区域的宽度
#
# 稳健性并非均值除以标准差之类的单一分数。这里考察的是近似最优区域的宽度，即有多少个参数值的表现达到峰值的 `ROBUST_THRESHOLD_PCT`。稳健的信号具有宽阔的平台，脆弱的信号只形成狭窄的尖峰。一个孤立的高点两侧都表现很差，这种形态很难经受新数据的检验。


# %%
def compute_robust_region(
    sweep_results: dict[int, dict],
    metric: str = "icir",
    threshold_pct: float = ROBUST_THRESHOLD_PCT,
) -> dict:
    # 中文说明
    # 计算稳健区域，纳入表现达到最佳值 threshold_pct 比例的参数。
    """Compute the robust region as parameters within threshold_pct of best."""
    if not sweep_results:
        return {}

    params = list(sweep_results.keys())
    values = [sweep_results[p][metric] for p in params]

    best_idx = np.argmax(values)
    best_param = params[best_idx]
    best_value = values[best_idx]
    threshold = best_value * threshold_pct

    robust_params = [p for p, v in zip(params, values, strict=False) if v >= threshold]

    return {
        "best_param": best_param,
        "best_value": best_value,
        "threshold": threshold,
        "robust_params": robust_params,
        "robust_fraction": len(robust_params) / len(params),
        "robust_range": [min(robust_params), max(robust_params)] if robust_params else None,
    }


# %%
if sweep_results:
    robustness = compute_robust_region(
        sweep_results, metric="icir", threshold_pct=ROBUST_THRESHOLD_PCT
    )

    # 显示文字：最佳回看期：`{robustness['best_param']}` 天（ICIR = `{robustness['best_value']:.2f}`）
    print(f"Best lookback: {robustness['best_param']} days (ICIR = {robustness['best_value']:.2f})")
    # 显示文字：`{ROBUST_THRESHOLD_PCT:.0%}` 阈值：ICIR >= `{robustness['threshold']:.2f}`
    print(f"{ROBUST_THRESHOLD_PCT:.0%} threshold: ICIR >= {robustness['threshold']:.2f}")
    # 显示文字：落在稳健区域的参数：`{robustness['robust_params']}`
    print(f"Robust parameters: {robustness['robust_params']}")
    rr = robustness["robust_range"]
    # 显示文字：稳健范围：`{rr[0]}` 至 `{rr[1]}` 天
    # 显示文字：稳健范围：无
    print(f"Robust range: {rr[0]} to {rr[1]} days" if rr else "Robust range: None")
    # 显示文字：稳健参数占测试参数的比例：`{robustness['robust_fraction']:.0%}`
    print(f"Robust fraction: {robustness['robust_fraction']:.0%} of tested parameters")

    frac = robustness["robust_fraction"]
    band = ">50%" if frac >= 0.5 else "25-50%" if frac >= 0.25 else "<25%"
    # 显示文字：稳健参数占比 `{frac:.0%}`（近似最优的参数占 `{band}`）
    print(f"\nRobust fraction {frac:.0%} ({band} of parameters near-optimal)")

    # 对扫描结果排序前，先检查其中是否有任何估计值能够与零区分开来。
    T_CRIT = 1.96
    _tstats = {p_: abs(r["t_stat"]) for p_, r in sweep_results.items() if "t_stat" in r}
    if _tstats:
        _sig = [p_ for p_, t in _tstats.items() if t >= T_CRIT]
        # 显示文字：平均 IC 满足 |t| >= `{T_CRIT}` 的回看期数：`{len(_sig)}` / `{len(_tstats)}`。扫描中最大的 |t| 为 `{max(_tstats.values()):.2f}`
        print(
            f"lookbacks whose mean IC clears |t| >= {T_CRIT}: {len(_sig)} of {len(_tstats)}"
            f"; largest |t| in the sweep is {max(_tstats.values()):.2f}"
        )

# %%
# 绘制稳健区域
if sweep_results and robustness:
    fig = go.Figure()

    lbs = list(sweep_results.keys())
    icirs = [sweep_results[lb]["icir"] for lb in lbs]

    fig.add_trace(
        go.Scatter(
            x=lbs,
            y=icirs,
            mode="lines+markers",
            name="ICIR",
            line=dict(color=COLORS["blue"], width=2),
        )
    )

    fig.add_hline(
        y=robustness["threshold"],
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text=(f"{ROBUST_THRESHOLD_PCT:.0%} of peak ({robustness['threshold']:.2f})"),
        annotation_position="bottom left",
    )

    if robustness["robust_range"]:
        fig.add_vrect(
            x0=robustness["robust_range"][0],
            x1=robustness["robust_range"][1],
            fillcolor=COLORS["positive"],
            opacity=0.3,
            line_width=0,
            annotation_text="Robust region",
            annotation_position="top right",
        )

# %%
# 标记最佳点并显示图形
if sweep_results and robustness:
    fig.add_trace(
        go.Scatter(
            x=[robustness["best_param"]],
            y=[robustness["best_value"]],
            mode="markers",
            name=f"Best ({robustness['best_param']}d)",
            marker=dict(color=COLORS["negative"], size=12, symbol="star"),
        )
    )

    # 显示文字：各回看窗口的 ICIR，阴影标出稳健区域
    # 显示文字：回看期（天）
    fig.update_layout(
        title="ICIR by lookback window, with the robust region shaded",
        xaxis_title="Lookback (days)",
        yaxis_title="ICIR",
        height=450,
    )
    # 显示文字：单幅图以天数为横轴，绘制动量信号的信息比率。深色折线上每个标记代表一个测试值。折线始于零以下，在四十天左右触底，在一百天附近上穿零线，接近两百天时达到峰值，到了最长的测试窗口则回到零附近。靠近图顶的琥珀色水平虚线标出定义稳健区域时采用的峰值比例。只有峰值一个标记位于虚线上方，红星和注释将其标作稳健区域，左右两个相邻点都明显低于虚线。
    show_plotly_with_alt(
        fig,
        (
            "A single panel plotting the information ratio of a momentum signal against the "
            "lookback window in days, as a dark line with a marker at each tested value. "
            "The line starts below zero, falls to its lowest around forty days, rises "
            "steadily through zero near a hundred days, peaks just short of two hundred, "
            "then drops back to near zero at the longest window tested. A dashed amber "
            "horizontal line near the top is labelled as the fraction of the peak that "
            "defines the robust region. Exactly one marker, the peak, sits above that line, "
            "and it carries a red star and an annotation naming it the robust region; its "
            "immediate neighbours on both sides fall clearly below the dashed line."
        ),
    )

# %% [markdown]
# 将上方打印的稳健参数占比与图中的阴影区域对照。本次扫描的区域只有一个点：仅有一个回看期达到阈值，相邻回看期都未达到。这正是应当警惕的窄峰。一个回看期只在自身取值上奏效、向任一侧挪一步就失效，更可能是扫描中最幸运的结果，很难把它视为信号的固有特性。
#
# 下方打印的另一行给出了更强的判断，值得仔细读。在通常使用的显著性阈值下，扫描中没有任何一个回看期的平均 IC 能够与零区分开。响应曲面图的误差棒也表明，每个置信区间都穿过零线，峰值也一样。因此，这里的“最佳回看期”只意味着一组估计中的最大值，其中每一项单独看都与根本没有信号的情形相容。排序仍是合适的诊断方法，因为即使整体水平无法说明问题，曲面的形状仍提供信息。但不能据这个排名断言得分最高的窗口具有交易优势。下文的搜索偏差修正将量化，这个峰值中有多少可以归因于我们查看了多个窗口。

# %% [markdown]
# <a id="ras-correction-for-parameter-snooping"></a>
#
# ### 用 RAS 修正参数搜索偏差
#
# 扫描 N 种参数组合后，最高 IC 会向上偏，因为我们正是按“最高”这一条件选中了它。RAS 通过考虑相关性的多重检验修正下调这个估计。相近参数产生的 IC 估计彼此相关，因而实际相当于进行的独立检验次数少于所扫描的参数个数。

# %%
from ml4t.diagnostic.evaluation.stats import (
    rademacher_complexity,
    ras_ic_adjustment,
)

if sweep_results:
    ic_matrix = []
    for lb in LOOKBACK_RANGE:
        ic_s = compute_momentum_ic_series(prices_wide, symbols, lb, FORWARD_HORIZON)
        if len(ic_s) >= 20:
            ic_matrix.append(ic_s)

    if len(ic_matrix) >= 2:
        min_len = min(len(s) for s in ic_matrix)
        ic_matrix_aligned = np.array([s[:min_len] for s in ic_matrix])  # （N 个策略，T 个时间段）
        best_ic_values = np.array([np.mean(s) for s in ic_matrix_aligned])

        # R-hat 表示经验 Rademacher 复杂度，并非参数个数。它接收“时期 × 策略”矩阵，反映扫描得到的各组 IC 之间有多强的相关性。
        r_hat = rademacher_complexity(ic_matrix_aligned.T, random_state=SEED)
        # 搜索偏差来自挑出最高 IC，因此应下调这个特意选出的最大值。
        best_idx = int(np.argmax(best_ic_values))
        ras_adjusted = ras_ic_adjustment(
            observed_ic=best_ic_values,
            complexity=r_hat,
            n_samples=min_len,
            kappa=0.05,
        )

        # 显示文字：=== 用 RAS 修正参数搜索偏差 ===
        print("=== RAS Correction for Parameter Snooping ===\n")
        # 显示文字：未修正的最高 IC：`{best_ic_values[best_idx]:.4f}`
        print(f"Best uncorrected IC:           {best_ic_values[best_idx]:.4f}")
        # 显示文字：Rademacher 复杂度（R-hat）：`{r_hat:.4f}`
        print(f"Rademacher complexity (R-hat): {r_hat:.4f}")
        # 显示文字：经 RAS 调整的 IC（下界）：`{ras_adjusted[best_idx]:.4f}`
        print(f"RAS-adjusted IC (lower bound): {ras_adjusted[best_idx]:.4f}")
        # 显示文字：测试的参数数目：`{len(ic_matrix)}`
        print(f"Parameters tested:             {len(ic_matrix)}")
        # 显示文字：时间段数：`{min_len}`
        print(f"Time periods:                  {min_len}")

# %% [markdown]
# <a id="regime-conditional-performance"></a>
#
# ## 不同市场状态下的表现
#
# 稳健的信号在不同市场状态下仍有预测力。这里用 SPY 的 42 天已实现波动率作为预先定义且独立于信号构造的条件变量。划分三等分组时，分位点用扩展窗口估计，以免引入前视偏差。
#
# **注意**：应避免用源自信号本身的变量划分市场状态。

# %%
spy_prices = prices_wide.select(["timestamp", "SPY"])

spy_vol = spy_prices.with_columns(
    (pl.col("SPY").pct_change().rolling_std(42) * np.sqrt(252)).alias("realized_vol")
)

# 用扩展窗口估计划分三等分组的阈值
spy_vol = spy_vol.with_columns(
    pl.col("realized_vol")
    .rolling_quantile(0.33, window_size=100_000, min_samples=63)
    .alias("_q33"),
    pl.col("realized_vol")
    .rolling_quantile(0.67, window_size=100_000, min_samples=63)
    .alias("_q67"),
)

spy_vol = spy_vol.with_columns(
    pl.when(pl.col("realized_vol") < pl.col("_q33"))
    .then(pl.lit("low_vol"))
    .when(pl.col("realized_vol") > pl.col("_q67"))
    .then(pl.lit("high_vol"))
    .otherwise(pl.lit("normal_vol"))
    .alias("vol_regime")
).drop(["_q33", "_q67"])

# 显示文字：各波动率状态的分布：
print("Volatility Regime Distribution:")
spy_vol.group_by("vol_regime").len().sort("vol_regime")


# %% [markdown]
# <a id="compute-regime-conditional-ic"></a>
#
# ### 计算不同市场状态下的 IC
#
# 按波动率状态拆分 IC 序列，检查信号的稳定性。


# %%
def compute_regime_ic(
    prices_df: pl.DataFrame,
    regime_df: pl.DataFrame,
    symbols: list[str],
    lookback: int = 126,
    forward_horizon: int = 20,
) -> dict[str, dict]:
    # 中文说明
    # 按状态计算经 HAC 调整的 IC 统计量。
    """Compute HAC-adjusted IC statistics by regime."""
    momentum = prices_df.select(
        pl.col("timestamp"),
        *[(pl.col(s) / pl.col(s).shift(lookback) - 1).alias(s) for s in symbols],
    )
    forward_ret = prices_df.select(
        pl.col("timestamp"),
        *[(pl.col(s).shift(-forward_horizon) / pl.col(s) - 1).alias(s) for s in symbols],
    )

    mom_long = momentum.unpivot(index="timestamp", variable_name="symbol", value_name="signal")
    fwd_long = forward_ret.unpivot(index="timestamp", variable_name="symbol", value_name="fwd_ret")

    merged = (
        mom_long.join(fwd_long, on=["timestamp", "symbol"], how="inner")
        .join(regime_df.select(["timestamp", "vol_regime"]), on="timestamp", how="inner")
        .drop_nulls()
    )

    regime_results = {}
    for regime in merged["vol_regime"].unique().to_list():
        regime_data = merged.filter(pl.col("vol_regime") == regime)
        ics = []
        for date in regime_data["timestamp"].unique().sort().to_list():
            day_data = regime_data.filter(pl.col("timestamp") == date)
            if len(day_data) >= 10:
                sig = day_data["signal"].to_numpy()
                ret = day_data["fwd_ret"].to_numpy()
                valid = np.isfinite(sig) & np.isfinite(ret)
                if np.sum(valid) >= 10:
                    ic = pooled_ic(sig[valid], ret[valid])
                    if not np.isnan(ic):
                        ics.append(ic)

        if ics:
            stats = _ic_stats_with_icir(np.array(ics), label_horizon=forward_horizon)
            stats["ics"] = np.array(ics)
            regime_results[regime] = stats

    return regime_results


# %%
if spy_vol is not None:
    regime_ic = compute_regime_ic(prices_wide, spy_vol, symbols)

    print(f"{'Regime':<15} {'Mean IC':>10} {'ICIR':>8} {'HAC t':>10} {'p-value':>10}")
    print("-" * 60)

    for regime in ["low_vol", "normal_vol", "high_vol"]:
        if regime in regime_ic:
            r = regime_ic[regime]
            sig = "*" if r["p_value"] < 0.05 else ""
            print(
                f"{regime:<15} {r['mean_ic']:>10.4f} {r['icir']:>8.2f} "
                f"{r['t_stat']:>10.2f}{sig} {r['p_value']:>10.4f}"
            )

    if len(regime_ic) > 1:
        ic_values = [r["mean_ic"] for r in regime_ic.values()]
        ic_range = max(ic_values) - min(ic_values)
        # 显示文字：各状态间的 IC 极差：`{ic_range:.4f}`
        print(f"\nIC range across regimes: {ic_range:.4f}")
        if ic_range > REGIME_IC_RANGE_MIN:
            # 显示文字：各状态间的 IC 极差高于 `{REGIME_IC_RANGE_MIN}`，有理由构造交互特征
            print(
                f"IC range above {REGIME_IC_RANGE_MIN} across regimes; "
                "interaction features are warranted"
            )
        else:
            # 显示文字：各状态间的 IC 极差不超过 `{REGIME_IC_RANGE_MIN}`，没有足够的状态依赖性可供条件分析
            print(
                f"IC range at or below {REGIME_IC_RANGE_MIN} across regimes; "
                "no regime dependence to condition on"
            )

# %% [markdown]
# <a id="conditional-ic-distribution-by-regime"></a>
#
# ### 不同市场状态下的条件 IC 分布
#
# 在每个波动率三等分组内绘制每日 IC 的箱线图，并叠加原始的每日 IC 观测值。由此可以观察不同市场状态下整个分布的变化，既看均值，也看离散程度和偏度。

# %%
if spy_vol is not None and regime_ic:
    fig_mpl, ax = plt.subplots(figsize=(12, 5))

    regime_order = ["low_vol", "normal_vol", "high_vol"]
    regime_labels = [
        "Low Vol\n(bottom tercile)",
        "Mid Vol\n(middle tercile)",
        "High Vol\n(top tercile)",
    ]
    ic_data = [regime_ic[r]["ics"] for r in regime_order if r in regime_ic]
    positions = list(range(1, len(ic_data) + 1))

    bp = ax.boxplot(
        ic_data,
        positions=positions,
        widths=0.5,
        patch_artist=True,
        showfliers=False,  # 下方叠加的抖动散点会绘出每个观测值
        medianprops=dict(color=COLORS["blue"], linewidth=1.5),
        whiskerprops=dict(color=COLORS["neutral"]),
        capprops=dict(color=COLORS["neutral"]),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(COLORS["silver_muted"])
        patch.set_edgecolor(COLORS["blue"])
        patch.set_linewidth(0.8)

    for i, (ics, pos) in enumerate(zip(ic_data, positions, strict=False)):
        jitter = np.random.default_rng(SEED).uniform(-0.12, 0.12, size=len(ics))
        ax.scatter(pos + jitter, ics, s=8, alpha=0.3, color=COLORS["neutral"], zorder=3)

    # 在数据上方留出空间，让各状态的 IC/t 标签与箱须分开。注释必须在本单元中添加，否则 matplotlib-inline 后端会在单元结束时自动显示尚未添加注释的图。
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.22)
    label_y = ymax * 1.08
    for i, regime in enumerate(regime_order):
        if regime in regime_ic:
            r = regime_ic[regime]
            # 显示文字：信息系数 IC = `{r['mean_ic']:+.3f}`
            # （t = `{r['t_stat']:.1f}`）
            ax.text(
                i + 1,
                label_y,
                f"IC = {r['mean_ic']:+.3f}\n(t = {r['t_stat']:.1f})",
                ha="center",
                va="bottom",
                fontsize=8,
                color=COLORS["neutral"],
            )

    ax.axhline(y=0, ls="--", color=COLORS["neutral"], lw=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(regime_labels)
    # 显示文字：信息系数（秩 IC）
    ax.set_ylabel("Information Coefficient (rank IC)")
    # 显示文字：各波动率状态下的动量 IC
    ax.set_title("Momentum IC by volatility regime")
    # 显示文字：126 天动量、20 天远期收益、42 天波动率窗口
    ax.text(
        0.5,
        -0.22,
        "126d momentum, 20d fwd returns, 42d vol window",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        style="italic",
        color=COLORS["neutral"],
    )

    # 显示文字：三幅并排的箱线图分别表示低、中、高波动率三组。纵轴为动量信号的信息系数，虚线标出零值。每个箱体叠加半透明抖动散点，每个点代表一个观测值，上方标出平均 IC 和 t 统计量。低波动率组的箱体位置最高，中位数位于零线上方。中等波动率组的箱体跨越零线，中位数略高于零。高波动率组的箱体最低，且在三组中最宽，中位数低于零。图下方的斜体图注列出计算动量、远期收益和波动率所用的窗口。
    show_with_alt(
        fig_mpl,
        (
            "Three box plots side by side, one per volatility tercile, labelled low, mid and "
            "high volatility, with the information coefficient of a momentum signal on the "
            "vertical axis and a dashed line at zero. Each box is overlaid with a cloud of "
            "jittered semi-transparent points, one per observation, and annotated above "
            "with its mean IC and t-statistic. The low-volatility box sits highest, with "
            "its median above the zero line; the mid-volatility box straddles zero with its "
            "median just above it; the high-volatility box sits lowest and is the widest of "
            "the three, with its median below zero. An italic caption underneath names the "
            "momentum, forward-return and volatility windows used."
        ),
    )

# %% [markdown]
# 上方的市场状态表印证了图中的读数：低波动率状态的平均 IC 最高，正常状态下较低，高波动率状态下为负。按各自的 t 统计量判断，只有低波动率状态下的估计达到显著水平。解读时要明确证据的范围。三个状态对应三次检验，分组切点由研究者选择，IC 在不同状态间变号的结论只针对本样本。是否按状态分析取决于打印出的 IC 极差。本例的极差明显超过 `REGIME_IC_RANGE_MIN`，值得继续构造下文的交互特征。

# %% [markdown]
# <a id="signal-and-state-interaction-features"></a>
#
# ## 信号与市场状态的交互特征
#
# 下表列出三种交互方式。每种都以动量为信号、已实现波动率为状态进行演示。
#
# | 方式 | 构造方法 | 改变了什么 |
# |---|---|---|
# | **门控** | 在高波动率状态下将信号置零 | 信号活跃的样本范围（影响换手率和策略容量） |
# | **缩放** | 用信号除以波动率 | 仓位大小 |
# | **条件分析** | 在每个状态内分别计算 IC | 得到可分别检验的假设 |

# %%
if spy_vol is not None and len(spy_vol) > 252:
    interact_df = (
        spy_vol.join(
            prices_wide.select(["timestamp", "SPY"]),
            on="timestamp",
            how="inner",
            suffix="_price",
        )
        .sort("timestamp")
        .with_columns(
            (pl.col("SPY") / pl.col("SPY").shift(63) - 1).alias("momentum"),
            (pl.col("SPY").shift(-5) / pl.col("SPY") - 1).alias("fwd_return_5d"),
        )
        .drop_nulls(["momentum", "fwd_return_5d", "realized_vol"])
    )

    # 门控：在高波动率状态下将动量置零
    interact_df = interact_df.with_columns(
        (pl.col("momentum") * (pl.col("vol_regime") != pl.lit("high_vol")).cast(pl.Float64)).alias(
            "momentum_gated"
        )
    )

    # 缩放：经风险调整的动量
    interact_df = interact_df.with_columns(
        (pl.col("momentum") / pl.col("realized_vol").clip(0.01, None)).alias("momentum_scaled")
    )

    # 比较原始、门控和缩放三种信号的 IC
    # 显示文字：信号与状态的交互方式：
    print("Signal × State Interaction Templates:\n")
    for col in ["momentum", "momentum_gated", "momentum_scaled"]:
        valid = interact_df.drop_nulls([col, "fwd_return_5d"])
        if len(valid) > 100:
            corr = valid.select(pl.corr(col, "fwd_return_5d", method="spearman")).item()
            print(f"  {col:25s}: IC = {corr:+.4f}")

    # 按市场状态计算条件 IC
    print("\nConditional IC by Regime:")
    for regime in ["low_vol", "normal_vol", "high_vol"]:
        subset = interact_df.filter(pl.col("vol_regime") == regime)
        if len(subset) > 50:
            ic = subset.select(pl.corr("momentum", "fwd_return_5d", method="spearman")).item()
            # 显示文字：`{regime:15s}`：信息系数 IC = `{ic:+.4f}`（n=`{len(subset):,}`）
            print(f"  {regime:15s}: IC = {ic:+.4f}  (n={len(subset):,})")

# %% [markdown]
# **解读**：在动量历来表现较差的高波动时期，门控会抑制信号。缩放则用近期的波动率归一化动量，得到经风险调整的信号。分状态的条件 IC 可以揭示信号的作用是否因市场状态而异。

# %%
# 比较原始与门控动量的滚动 IC
if spy_vol is not None and len(interact_df) > 252:
    ROLL_IC_WINDOW = 126

    ic_raw, ic_gated = [], []
    for i in range(ROLL_IC_WINDOW, len(interact_df)):
        window = interact_df.slice(i - ROLL_IC_WINDOW, ROLL_IC_WINDOW)
        valid = window.drop_nulls(["momentum", "momentum_gated", "fwd_return_5d"])
        if len(valid) > 30:
            ic_r = valid.select(pl.corr("momentum", "fwd_return_5d", method="spearman")).item()
            ic_g = valid.select(
                pl.corr("momentum_gated", "fwd_return_5d", method="spearman")
            ).item()
            ic_raw.append(ic_r)
            ic_gated.append(ic_g)
        else:
            ic_raw.append(np.nan)
            ic_gated.append(np.nan)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=ic_raw, mode="lines", name="Raw Momentum", line=dict(color=COLORS["blue"], width=1.5)
        )
    )
    fig.add_trace(
        go.Scatter(
            y=ic_gated,
            mode="lines",
            name="Gated Momentum",
            line=dict(color=COLORS["amber"], width=1.5),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：126 天滚动 IC：原始动量与门控动量
    # 显示文字：交易日
    # 显示文字：Spearman 秩 IC
    fig.update_layout(
        title="Rolling 126-Day IC: Raw vs Gated Momentum",
        xaxis_title="Trading Days",
        yaxis_title="Spearman IC",
        height=400,
    )
    # 显示文字：折线图以交易日为横轴，展示滚动秩信息系数，两条折线分别为深蓝色的原始动量和琥珀色的门控动量，虚线标出零值。在窗口的大部分时间里，两条线都低于零，大约在负二分之一与正四分之一之间波动。琥珀色折线随深蓝色折线起落，但大部分时间位于其上方，当深蓝色折线触及最深的谷底时差距最大。琥珀色折线在抵达图的右边缘之前结束，终点早于深蓝色折线。
    show_plotly_with_alt(
        fig,
        (
            "A line chart of rolling rank information coefficient against trading days, with "
            "two series and a dashed zero line: raw momentum in dark blue and gated "
            "momentum in amber. Both series spend most of the window below zero, "
            "oscillating between about minus a half and plus a quarter. The amber series "
            "tracks the dark one but sits above it through most of the span, and the gap is "
            "widest where the dark series reaches its deepest troughs. The amber series "
            "stops short of the right edge, ending earlier than the dark one."
        ),
    )

# %% [markdown]
# 在窗口的大部分时间里，门控序列位于原始序列上方，当原始序列跌至最深的谷底时，门控带来的抬升最为明显。这符合门控的目的：剔除的恰好是信号起反作用的时期。
#
# 先看两条曲线所处的水平，再判断能否把结果视为胜利。两条线在窗口的大部分时间里都低于零。在这张图所覆盖的时段，动量信号的滚动秩 IC 为负的时间更多，所以门控只是把负值推向零，谈不上守住一个正值。如果从“避开了最严重的回撤”推断该信号在其他时候能够盈利，就连符号都解读错了。这一比较说明了信号如何依赖市场状态，无法证明它赚到了钱。
#
# 门控也减少了信号活跃的天数，因此 IC 的抬升以覆盖面缩小为代价。这一取舍是否值得，要留待建模章节用另一项数值来回答，本图并未给出该数值。

# %% [markdown]
# <a id="implementation-variants"></a>
#
# ## 不同的实现方式
#
# 实现方式也是超参数。稳健的信号不应过度依赖某一种特定选择。这里固定回看期（63 天），比较五种动量实现方式。


# %%
def _compute_variant_ic(
    signal_df: pl.DataFrame,
    fwd_long: pl.DataFrame,
    symbols: list[str],
) -> dict:
    # 中文说明
    # 计算一种信号实现方式经 HAC 调整的 IC。
    """Compute HAC-adjusted IC for a signal variant."""
    sig_long = signal_df.unpivot(
        index="timestamp", variable_name="symbol", value_name="signal"
    ).filter(pl.col("signal").is_finite())

    merged = sig_long.join(fwd_long, on=["timestamp", "symbol"], how="inner").drop_nulls()

    ics = []
    for date in merged["timestamp"].unique().sort().to_list():
        day_data = merged.filter(pl.col("timestamp") == date)
        if len(day_data) >= 10:
            sig = day_data["signal"].to_numpy()
            ret = day_data["fwd_ret"].to_numpy()
            valid = np.isfinite(sig) & np.isfinite(ret)
            if np.sum(valid) >= 10:
                ic = pooled_ic(sig[valid], ret[valid])
                if not np.isnan(ic):
                    ics.append(ic)

    return _ic_stats_with_icir(np.array(ics), label_horizon=FORWARD_HORIZON)


# %%
LOOKBACK = 63
returns = prices_wide.select(
    pl.col("timestamp"), *[(pl.col(s) / pl.col(s).shift(1) - 1).alias(s) for s in symbols]
)
forward_ret = prices_wide.select(
    pl.col("timestamp"),
    *[(pl.col(s).shift(-FORWARD_HORIZON) / pl.col(s) - 1).alias(s) for s in symbols],
)
fwd_long = forward_ret.unpivot(index="timestamp", variable_name="symbol", value_name="fwd_ret")

impl_results = {}

# %%
# 简单价格动量
mom1 = prices_wide.select(
    pl.col("timestamp"),
    *[(pl.col(s) / pl.col(s).shift(LOOKBACK) - 1).alias(s) for s in symbols],
)
impl_results["Simple"] = _compute_variant_ic(mom1, fwd_long, symbols)

# 按风险调整（除以滚动波动率）
vol = returns.select(
    pl.col("timestamp"), *[pl.col(s).rolling_std(LOOKBACK).alias(s) for s in symbols]
)
mom2 = mom1.join(vol, on="timestamp", suffix="_vol")
for s in symbols:
    mom2 = mom2.with_columns((pl.col(s) / pl.col(f"{s}_vol").clip(lower_bound=1e-6)).alias(s))
mom2 = mom2.select(["timestamp"] + symbols)
impl_results["Risk-Adjusted"] = _compute_variant_ic(mom2, fwd_long, symbols)

# 跳过最近一个月（最近 21 天）
mom3 = prices_wide.select(
    pl.col("timestamp"),
    *[(pl.col(s).shift(21) / pl.col(s).shift(LOOKBACK) - 1).alias(s) for s in symbols],
)
impl_results["Skip-1M"] = _compute_variant_ic(mom3, fwd_long, symbols)

# 对数收益
mom4 = prices_wide.select(
    pl.col("timestamp"),
    *[(pl.col(s) / pl.col(s).shift(LOOKBACK)).log().alias(s) for s in symbols],
)
impl_results["Log"] = _compute_variant_ic(mom4, fwd_long, symbols)

# 以指数移动平均（EMA）平滑
mom5_raw = prices_wide.select(
    pl.col("timestamp"),
    *[(pl.col(s) / pl.col(s).shift(LOOKBACK) - 1).alias(s) for s in symbols],
)
mom5 = mom5_raw.select(pl.col("timestamp"), *[pl.col(s).ewm_mean(span=5).alias(s) for s in symbols])
impl_results["EMA-5"] = _compute_variant_ic(mom5, fwd_long, symbols)

# %%
print(f"{'Variant':<18} {'Mean IC':>10} {'ICIR':>8} {'HAC t':>10}")
print("-" * 50)

for name, r in sorted(impl_results.items(), key=lambda x: -x[1]["icir"]):
    sig = "*" if r["p_value"] < 0.05 else ""
    print(f"{name:<18} {r['mean_ic']:>10.4f} {r['icir']:>8.2f} {r['t_stat']:>10.2f}{sig}")

icir_range = max(r["icir"] for r in impl_results.values()) - min(
    r["icir"] for r in impl_results.values()
)
# 显示文字：ICIR 极差：`{icir_range:.2f}`
print(f"\nICIR range: {icir_range:.2f}")
# 显示文字：不同实现间的 ICIR 极差：`{icir_range:.2f}`（跨实现稳定性阈值为 0.3）
print(
    f"ICIR range across implementations: {icir_range:.2f} (threshold for cross-implementation stability: 0.3)"
)

# %% [markdown]
# <a id="robustness-summary"></a>
#
# ## 稳健性分析汇总

# %%
print("\n" + "=" * 50)
print("ROBUSTNESS REPORT")
print("=" * 50)

print("\n1. PARAMETER ROBUSTNESS")
if sweep_results and robustness:
    rr = robustness["robust_range"]
    # 显示文字：最佳回看期：`{robustness['best_param']}` 天（ICIR = `{robustness['best_value']:.2f}`）
    print(f"   Best: {robustness['best_param']}d (ICIR = {robustness['best_value']:.2f})")
    # 显示文字：稳健范围：`{rr[0]}`–`{rr[1]}` 天
    # 显示文字：稳健范围：无
    print(f"   Robust range: {rr[0]}-{rr[1]}d" if rr else "   Robust range: None")
    # 显示文字：接近最优的参数占比：`{robustness['robust_fraction']:.0%}`
    print(f"   Fraction near-optimal: {robustness['robust_fraction']:.0%}")

print("\n2. REGIME ROBUSTNESS")
if spy_vol is not None and regime_ic:
    ic_vals = [r["mean_ic"] for r in regime_ic.values()]
    # 显示文字：各状态间的 IC 极差：`{max(ic_vals) - min(ic_vals):.4f}`
    print(f"   IC range across regimes: {max(ic_vals) - min(ic_vals):.4f}")

print("\n3. IMPLEMENTATION ROBUSTNESS")
if impl_results:
    # 显示文字：ICIR 极差：`{icir_range:.2f}`
    print(f"   ICIR range: {icir_range:.2f}")
    best = max(impl_results.items(), key=lambda x: x[1]["icir"])
    # 显示文字：表现最佳的实现方式：`{best[0]}`
    print(f"   Best variant: {best[0]}")

print("=" * 50)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **用宽度衡量稳健性**：考察表现达到峰值 `ROBUST_THRESHOLD_PCT` 的参数比例，而非均值与标准差之比。
# 2. **每次只调一个参数**：扫描回看期时固定其他选择，然后再组合各参数的选择结果。
# 3. **谨慎地按市场状态分组**：使用预先定义的条件变量，绝不能用从信号本身推导的变量。仅当各状态间的 IC 极差超过 `REGIME_IC_RANGE_MIN` 时，才按状态进行条件分析。
# 4. **修正搜索偏差**：扫描 N 个参数取值后，用 RAS 下调最高 IC，校正数据挖掘造成的偏差。
# 5. **交互会增加搜索次数**：必须把信号与状态的各个组合计入搜索范围，因为每个组合都是一次额外检验。
#
# **下一篇**：`07_event_studies`，学习基于事件的信号验证。
