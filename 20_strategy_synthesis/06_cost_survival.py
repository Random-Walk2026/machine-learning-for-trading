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
# <a id="friction-survival-where-the-edge-dies"></a>
#
# # 交易摩擦考验：策略优势在哪里消失
#
# **Docker 镜像**：`ml4t`
#
# 本篇按**失效方式**横向对比各案例，包括扣费前后夏普比率的损耗、盈亏平衡成本阈值、再平衡频率带来的脆弱性，以及成本模型贴近实际的程度。第 18 章建立了成本分类和各资产类别的核算方式，本篇直接读取各案例注册表中的第 18 章成本扫描回测，考察哪些策略能经受真实交易摩擦。
#
# **学习目标**：
# - 以统一尺度量化各策略对每条交易腿摩擦成本的敏感性
# - 识别不同再平衡频率下的盈亏平衡成本阈值
# - 识别通用基点扫描不适用的场景，例如单一标的期权和日内股票策略
#
# **教材对应内容**：第 20 章第 20.6 节（交易的现实约束）
#
# **先修内容**：请先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。
# 各案例注册表须包含第 18 章 `cost_sensitivity` 阶段回测。

# %%
# 中文说明
# 第 20 章交易摩擦考验：从注册表读取成本扫描，跨案例分析。
"""Ch20 Friction Survival — cross-case-study cost-sweep analysis from registry."""

import json

import matplotlib.pyplot as plt
import polars as pl
from IPython.display import Markdown, display
from matplotlib.patches import Patch

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    SHORT_NAMES,
    load_carrier_cost_curves,
)
from utils.paths import get_chapter_dir
from utils.style import show_with_alt

pl.Config.set_tbl_rows(20)

# %% tags=["parameters"]
# 0 = all
MAX_CASE_STUDIES = 0

# %%
CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS

# %% [markdown]
# <a id="load-cost-sweep-results-from-registry"></a>
#
# ## 从注册表载入成本扫描结果
#
# 第 18 章回测固定信号与配置，在一组成本水平上改变佣金和滑点。这里读取各案例**发布版本配置**的扫描，即在信号、配置及风险叠加各阶段中声明使用的同一个配置。因此，测得的盈亏平衡成本针对本章实际采用的策略，而非碰巧在零成本下最优的配置器。
#
# 案例即使有成本敏感性回测，在此也未必能画出曲线。原因是扫描必须既与主线载体来自*同一条训练链路*，又运行*载体自身的策略*。加载后会逐项打印是哪项检查排除了哪个案例，读者可以据此解释图中缺项。

# %%
loaded = load_carrier_cost_curves(CS_LIST)
costs_df = loaded.curves
_exclusions = loaded.exclusion_lines()

if costs_df.is_empty():
    # 拒绝加载时就给出原因，无须等到下一步。所有案例都被排除才是最需要解释的情况；一个没有注册表的新克隆就会如此，而加载器已掌握每项排除的理由。
    msg = "No Ch18 cost-sensitivity backtests found for any deployed carrier"
    raise RuntimeError("\n".join([msg, *_exclusions]) if _exclusions else msg)

n_cs = costs_df["case_study"].n_unique()
# 显示文字：已载入 `{n_cs}` 个案例主线载体的 `{len(costs_df)}` 条成本扫描记录
print(f"Loaded {len(costs_df)} carrier cost-sweep entries across {n_cs} case studies")
for _line in _exclusions:
    print(_line)
costs_df.head(5)

# %% [markdown]
# 每条交易腿的假定成本和再平衡频率均取自各案例的 `setup.yaml`，经 `01_aggregate_synthesis` 写出的第 20 章结果文件读回，无须在本笔记本中再次手填。
#
# `setup.yaml` 记录具体频率，例如 `monthly_month_end` 或 `daily_ny_close`。图中抽取名称的第一个词，按相应周期分组，无法识别时归在“未指定”，不擅自设定默认值。各周期的换手倍数表示相对日频策略而言，假设该频率的组合多久换手一次。这些倍数是预设值，不是从回测实测得出。
#
# <a id="gross-to-net-sharpe-degradation"></a>
#
# ## 扣费前后的夏普比率损耗
#
# 对每个案例，用零成本（扣费前）夏普比率，对照在其实际假定成本下的夏普比率。该成本来自案例的 `setup.yaml`，经由 `overview.parquet` 取得。假定成本通常不恰好落在网格点，因此在夹住它的两个相邻成本点间线性插值，得到净夏普比率，并同时报告这两个点。

# %%
gross_df = costs_df.filter(pl.col("cost_bps") == 0)
net_df = costs_df.filter(pl.col("cost_bps") > 0)

# 每个案例只用一个配置器，即入选配置的配置器，此处选取它。
best_alloc = (
    gross_df.sort("sharpe", descending=True)
    .unique(subset=["case_study"], keep="first")
    .select("case_study", "allocator")
)

# %%
_overview = pl.read_parquet(get_chapter_dir(20) / "output" / "overview.parquet")
ASSUMED_COST_BPS = dict(_overview.select("cs_id", "cost_bps").iter_rows())
_synthesis = json.loads((get_chapter_dir(20) / "output" / "all_synthesis.json").read_text())
CADENCE_BY_CS = {
    cs: (data["meta"].get("cadence") or "unspecified") for cs, data in _synthesis.items()
}

CADENCE_PERIODS = ("15min", "hourly", "8_hour", "daily", "weekly", "monthly")
TURNOVER_MULTIPLIER = {
    "15min": 26.0,
    "hourly": 6.5,
    "8_hour": 3.0,
    "daily": 1.0,
    "weekly": 1.0 / 5,
    "monthly": 1.0 / 21,
}


def _cadence_period(cadence: str) -> str:
    for period in CADENCE_PERIODS:
        if cadence.startswith(period):
            return period
    return "unspecified"


def _sharpe_at(curve: pl.DataFrame, cost_bps: float) -> tuple[float, float, float]:
    # 中文说明
    # `cost_bps` 成本下的夏普比率，通过成本网格上的线性插值得到。
    #
    # 返回插值得到的夏普比率及其两侧网格成本。若成本超出网格任一端，则取对应端点；返回的两侧网格成本相等就表明发生了端点截断。
    """Sharpe at `cost_bps`, linearly interpolated on the sweep grid.

    Returns the interpolated Sharpe and the two grid costs it sits between. A
    cost beyond either end of the grid is clamped to that end, which is reported
    by the bracket coming back equal.
    """
    grid = curve["cost_bps"].to_list()
    vals = curve["sharpe"].to_list()
    if cost_bps <= grid[0]:
        return vals[0], grid[0], grid[0]
    if cost_bps >= grid[-1]:
        return vals[-1], grid[-1], grid[-1]
    for lo, hi, v_lo, v_hi in zip(grid, grid[1:], vals, vals[1:], strict=False):
        if lo <= cost_bps <= hi:
            w = 0.0 if hi == lo else (cost_bps - lo) / (hi - lo)
            return v_lo + w * (v_hi - v_lo), lo, hi
    return vals[-1], grid[-1], grid[-1]


def _breakeven(curve: pl.DataFrame) -> tuple[float, bool]:
    # 中文说明
    # 夏普比率穿过零点时的成本，以及是否实际观测到这一穿越。
    #
    # 在最后一个正值网格点与第一个负值网格点之间插值。若网格最高成本处曲线仍为正，观测就被右删失：盈亏平衡点在上界之外，上界本身并非平衡点。
    """Cost at which Sharpe crosses zero, and whether that crossing was observed.

    Interpolates between the last positive grid point and the first negative one.
    A curve still positive at the top of the grid is censored: the breakeven is
    somewhere above the ceiling and the ceiling is not it.
    """
    grid = curve["cost_bps"].to_list()
    vals = curve["sharpe"].to_list()
    for lo, hi, v_lo, v_hi in zip(grid, grid[1:], vals, vals[1:], strict=False):
        if v_lo > 0 >= v_hi:
            w = v_lo / (v_lo - v_hi)
            return lo + w * (hi - lo), True
    return (grid[-1], False) if vals[-1] > 0 else (0.0, True)


summary_rows = []
for row in best_alloc.iter_rows(named=True):
    cs = row["case_study"]
    alloc = row["allocator"]
    curve = costs_df.filter((pl.col("case_study") == cs) & (pl.col("allocator") == alloc)).sort(
        "cost_bps"
    )
    if curve.height < 2 or curve["cost_bps"].min() > 0:
        continue

    gross_sharpe = curve["sharpe"][0]
    assumed_cost = ASSUMED_COST_BPS.get(cs)
    if assumed_cost is None:
        msg = f"No cost_bps for {cs} in overview.parquet; re-run 01_aggregate_synthesis"
        raise RuntimeError(msg)
    net_sharpe, bracket_lo, bracket_hi = _sharpe_at(curve, assumed_cost)
    breakeven_bps, breakeven_observed = _breakeven(curve)

    summary_rows.append(
        {
            "case_study": cs,
            "display_name": SHORT_NAMES.get(cs, cs),
            "cadence": CADENCE_BY_CS.get(cs, "unspecified"),
            "cadence_period": _cadence_period(CADENCE_BY_CS.get(cs, "unspecified")),
            "allocator": alloc,
            "gross_sharpe": round(gross_sharpe, 3),
            "net_sharpe": round(net_sharpe, 3),
            "sharpe_drag": round(gross_sharpe - net_sharpe, 3),
            "drag_pct": round(100 * (gross_sharpe - net_sharpe) / gross_sharpe, 1)
            if gross_sharpe != 0
            else 0.0,
            "assumed_cost_bps": assumed_cost,
            "grid_bracket": f"{bracket_lo:g}-{bracket_hi:g}",
            "breakeven_bps": round(breakeven_bps, 1),
            "breakeven_observed": breakeven_observed,
            "survives": net_sharpe > 0,
        }
    )

# %%
summary = pl.DataFrame(summary_rows).sort("drag_pct", descending=True)
# 显示文字：=== 扣费前后的夏普比率损耗 ===
print("=== Gross-to-Net Sharpe Degradation ===")
summary.select(
    "display_name",
    "cadence",
    "gross_sharpe",
    "assumed_cost_bps",
    "grid_bracket",
    "net_sharpe",
    "sharpe_drag",
    "drag_pct",
    "breakeven_bps",
    "breakeven_observed",
    "survives",
)

# %% tags=["results"]
_dead = summary.filter(~pl.col("survives"))
_censored = summary.filter(~pl.col("breakeven_observed"))
# 显示文字：`{summary.height}` 个案例具有主线载体的成本扫描。
# 显示文字：**`{', '.join(_dead['display_name'].to_list())}`**（1 个或多个案例）在自身假定的成本下夏普比率为负，因此策略未能承受自身成本模型。<!-- `{('has' if _dead.height == 1 else 'have')}` -->
# 显示文字：所有这些案例在各自假定的成本下均保持正夏普比率。
# 显示文字：成本消耗的扣费前夏普比率占比介于 `{summary['drag_pct'].min():.1f}`% 和 `{summary['drag_pct'].max():.1f}`% 之间。
# 显示文字：对于 `{', '.join(_censored['display_name'].to_list())}`，成本扫描到网格上界时夏普比率仍为正，因此盈亏平衡列只能作为下界。真正的平衡成本至少达到这个数值，网格无法说明还高出多少。
# 显示文字：所有盈亏平衡点均在扫描网格内得到观察。
display(
    Markdown(
        f"{summary.height} case studies have a carrier cost sweep. "
        + (
            f"**{', '.join(_dead['display_name'].to_list())}** "
            f"{'has' if _dead.height == 1 else 'have'} a negative Sharpe at the "
            "cost the case study assumes, so the strategy does not survive its "
            "own cost model. "
            if _dead.height
            else "All of them keep a positive Sharpe at the cost they assume. "
        )
        + f"Cost consumes between {summary['drag_pct'].min():.1f} and "
        f"{summary['drag_pct'].max():.1f} percent of gross Sharpe.\n\n"
        + (
            f"For {', '.join(_censored['display_name'].to_list())} the Sharpe is "
            f"still positive at the top of the swept grid, so the breakeven "
            "column is a lower bound rather than a measurement: it is at least "
            "that, and the grid does not say how much more."
            if _censored.height
            else "Every breakeven was observed inside the swept grid."
        )
    )
)

# %% [markdown]
# <a id="cost-drag-visualization"></a>
#
# ## 成本拖累可视化
#
# 水平条形图展示各案例的夏普比率损耗（扣费前夏普比率减去扣费后夏普比率），按损耗程度排列。再平衡越频繁的策略通常损耗越大，因为其换手成本累积得更快。

# %%
fig, ax = plt.subplots(figsize=(10, 6))

colors = [
    "#d62728" if drag > 50 else "#ff7f0e" if drag > 20 else "#2ca02c"
    for drag in summary["drag_pct"]
]

bars = ax.barh(
    range(len(summary)),
    summary["drag_pct"].to_list(),
    color=colors,
    edgecolor="none",
    height=0.6,
)
ax.set_yticks(range(len(summary)))
ax.set_yticklabels(summary["display_name"].to_list())
# 显示文字：夏普比率拖累（%）
ax.set_xlabel("Sharpe Drag (%)")
# 显示文字：成本影响：从扣费前到扣费后的夏普比率损耗
ax.set_title("Cost Impact: Gross-to-Net Sharpe Degradation")
ax.invert_yaxis()

for bar, row in zip(bars, summary.iter_rows(named=True), strict=False):
    # 显示文字：盈亏平衡：`{('' if row['breakeven_observed'] else '>')}``{row['breakeven_bps']:g}` 个基点
    ax.annotate(
        f"BE: {'' if row['breakeven_observed'] else '>'}{row['breakeven_bps']:g} bps",
        xy=(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2),
        va="center",
        fontsize=9,
        color="gray",
    )
# 为最宽条形（外汇）的盈亏平衡标注预留空间，避免被裁切。
ax.set_xlim(right=max(summary["drag_pct"]) * 1.28)

# 显示文字：水平条形按严重程度排列，展示各案例假定成本消耗了多少比例的扣费前夏普比率，并标注相应策略达到盈亏平衡的成本。
show_with_alt(
    fig,
    "Horizontal bars giving the percentage of gross Sharpe consumed by each case "
    "study's assumed cost, ordered by severity, each annotated with the cost at "
    "which that strategy breaks even.",
)

# %% [markdown]
# <a id="breakeven-cost-thresholds-by-frequency"></a>
#
# ## 不同频率下的盈亏平衡成本阈值
#
# 盈亏平衡成本指所采用的策略配置尚能保持正夏普比率时，所能承受的最高单腿成本，以基点计。它表示信号转为无利可图之前可以负担的成本预算。

# %%
freq_order = list(CADENCE_PERIODS)
freq_colors = {
    "15min": "#d62728",
    "hourly": "#e8833a",
    "8_hour": "#ff7f0e",
    "daily": "#1f77b4",
    "weekly": "#5aa469",
    "monthly": "#2ca02c",
}

fig, ax = plt.subplots(figsize=(10, 5))

for i, row in enumerate(summary.sort("breakeven_bps").iter_rows(named=True)):
    color = freq_colors.get(row["cadence_period"], "gray")
    ax.barh(i, row["breakeven_bps"], color=color, height=0.6, edgecolor="none")

ax.set_yticks(range(len(summary)))
sorted_names = summary.sort("breakeven_bps")["display_name"].to_list()
ax.set_yticklabels(sorted_names)
# 显示文字：盈亏平衡成本（每条交易腿的基点数）
ax.set_xlabel("Breakeven Cost (bps per leg)")
# 显示文字：盈亏平衡成本阈值：越高表示对成本越稳健
ax.set_title("Breakeven Cost Thresholds — Higher Is More Robust")

legend_handles = [Patch(facecolor=freq_colors[f], label=f) for f in freq_order if f in freq_colors]
ax.legend(handles=legend_handles, loc="lower right", title="Cadence")

# 显示文字：各案例每条交易腿盈亏平衡成本的水平条形图，由低到高排列，并按再平衡频率着色。
show_with_alt(
    fig,
    "Horizontal bars of the breakeven per-leg cost for each case study, ordered "
    "from lowest to highest and coloured by rebalance cadence.",
)

# %% [markdown]
# <a id="cost-drag-curves"></a>
#
# ## 成本拖累曲线
#
# 对各案例绘制夏普比率随单腿成本变化的函数曲线，以发现“成本悬崖”，即原本盈利的策略转为无利可图的位置。

# %%
best_alloc_map = dict(
    zip(best_alloc["case_study"].to_list(), best_alloc["allocator"].to_list(), strict=False)
)

fig, ax = plt.subplots(figsize=(12, 7))

for cs_id in CS_LIST:
    alloc = best_alloc_map.get(cs_id)
    if alloc is None:
        continue

    cs_data = costs_df.filter(
        (pl.col("case_study") == cs_id) & (pl.col("allocator") == alloc)
    ).sort("cost_bps")

    if cs_data.is_empty():
        continue

    ax.plot(
        cs_data["cost_bps"].to_list(),
        cs_data["sharpe"].to_list(),
        marker="o",
        markersize=4,
        label=SHORT_NAMES.get(cs_id, cs_id),
    )

ax.axhline(y=0, color="black", linestyle="--", alpha=0.3, linewidth=0.8)
# 显示文字：单腿成本（基点）
ax.set_xlabel("Per-Leg Cost (bps)")
# 显示文字：夏普比率
ax.set_ylabel("Sharpe Ratio")
# 显示文字：成本敏感性：夏普比率与单腿成本
ax.set_title("Cost sensitivity: Sharpe against per-leg cost")
ax.legend(loc="upper right", fontsize=9, ncol=2)

# 标出各案例实际假定的成本，使读者能直接读取最相关位置的曲线值。
for cs_id in best_alloc_map:
    _c = ASSUMED_COST_BPS.get(cs_id)
    if _c is not None:
        ax.axvline(_c, color="gray", alpha=0.25, linewidth=0.8, linestyle=":")

# 显示文字：夏普比率随单腿成本（基点）变化的折线图，每个案例在其扫描网格上对应一条线，夏普比率为零处有参考线，各条浅色竖线表示各案例的假定成本。
show_with_alt(
    fig,
    "Line chart of Sharpe against per-leg cost in basis points, one line per "
    "case study over the swept grid, with a reference line at zero Sharpe and "
    "faint vertical lines marking each case study's assumed cost.",
)

# %% [markdown]
# <a id="cost-survival-classification"></a>
#
# ## 按承受成本的能力分类
#
# 各案例按成本韧性分类，以盈亏平衡成本除以其假定支付的单腿成本。比值越高，实际摩擦施加后留有的余量越多。比值小于一表明盈亏平衡点低于假定成本，策略按自身假设已经亏损；这与利润微薄但仍为正不同，须单独归类。
#
# 假定成本就是 `summary` 中已有的数值，直接读取各案例自身的设置，无须在此重新声明，因此本表与前面的损耗表对成本假设的口径一致。

# %%
survival = summary.with_columns(
    cost_margin_bps=(pl.col("breakeven_bps") - pl.col("assumed_cost_bps")),
    cost_margin_ratio=(pl.col("breakeven_bps") / pl.col("assumed_cost_bps").clip(lower_bound=1)),
).with_columns(
    resilience=pl.when(pl.col("cost_margin_ratio") < 1)
    .then(pl.lit("does not survive"))
    .when(pl.col("cost_margin_ratio") >= 10)
    .then(pl.lit("very robust"))
    .when(pl.col("cost_margin_ratio") >= 3)
    .then(pl.lit("robust"))
    .when(pl.col("cost_margin_ratio") >= 1.5)
    .then(pl.lit("marginal"))
    .otherwise(pl.lit("fragile")),
)

# 显示文字：=== 成本承受能力分类 ===
print("=== Cost Survival Classification ===")
survival.select(
    "display_name",
    "cadence",
    "assumed_cost_bps",
    "net_sharpe",
    "breakeven_bps",
    "breakeven_observed",
    "cost_margin_ratio",
    "resilience",
)

# %% tags=["results"]
_res = survival.group_by("resilience").agg(cs=pl.col("display_name")).sort("resilience")
# 显示文字：。比值是否可靠取决于分子所用的盈亏平衡点。若扫描始终未越过零，只能用网格上界代表最低可承受成本，而非实际穿越点，因此这类案例的比值也只是下界。
display(
    Markdown(
        "; ".join(
            f"**{r['resilience']}**: {', '.join(sorted(r['cs']))}"
            for r in _res.iter_rows(named=True)
        )
        + ". A ratio is only as good as the breakeven behind it, and where the "
        "sweep never crossed zero the breakeven is the grid ceiling rather than "
        "a crossing, so the ratio for those is a lower bound too."
    )
)

# %% [markdown]
# <a id="sp-500-options-spread-realism-caveat"></a>
#
# ## 标普 500 期权：买卖价差的现实约束
#
# 标普 500 期权案例采用基于可成交价格标签的回测进行验证。跨式组合开仓和平仓均按实际买卖报价计价，而非套用假定的基点成本。该案例没有针对入选配置的成本扫描，因此未列入上文任何表格。
#
# 这里讨论的是该案例的成本结构，具体数值见案例自身的评估及 §18.8。对于单只股票的期权，主要执行成本来自期权金的买卖价差，而非按名义金额收取的佣金。因此，决定这项成本的是买卖报价之间的价差大小，而非交易的名义金额。这也解释了为什么案例评估用三个标签分解同一预测的表现：按中间价计价且不对冲、按中间价计价并进行 Delta 对冲，以及按交易台实际能获得的买卖报价计价。这样可以区分信号和执行各自的贡献。也正因如此，根据信号和价差联合排序与仅根据信号排序是两种不同的策略，前者并非后者的细化。
#
# 通用基点成本扫描同样会歪曲该案例的成本结构，因为它假定成本与名义金额成正比。这个案例说明，设计策略时必须同时优化信号质量和执行成本，因为对这类工具而言，信号带来的收益必须足以覆盖买卖价差。

# %% [markdown]
# <a id="cadencefrequencycost-regime"></a>
#
# ## 再平衡频率与成本环境
#
# 即便 IC 相同，交易可行性也会因再平衡频率而大不相同。15 分钟策略日内累积换手约为日频策略的 25 倍、月频策略的 500 倍，由此形成不同的成本环境：

# %%
if not summary.is_empty():
    regime = summary.with_columns(
        turnover_mult=pl.col("cadence_period").replace_strict(
            TURNOVER_MULTIPLIER,
            default=1.0,
            return_dtype=pl.Float64,
        ),
    )

# %%
if not summary.is_empty():
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # 横轴表示换手倍数（0.05→26 倍），纵轴表示盈亏平衡成本。两轴按对数刻度处理，使高频组（NQ100／加密资产）和月频组容易区分，避免在同一横坐标处堆成一列。
    assumed_floor = max(float(summary["assumed_cost_bps"].min()), 0.5)

    # 月频入选配置的横坐标相同（换手倍数约 0.05），纵坐标也两两重合：ETF 与美国企业均为 50，CME 与标普 500 股票及期权均为 30。将标签向上向下错开，使重合标记的名称仍可辨认。
    label_offsets = {
        "NQ100": (10, 4),
        "Crypto": (10, 4),
        "FX": (10, 4),
        "US Equities": (10, 4),
        "ETFs": (10, 16),
        "US Firms": (10, 2),
        "SP500 Eq+Opt": (10, -2),
        "CME Futures": (10, -16),
        "SP500 Options": (10, 4),
    }

    for row in regime.iter_rows(named=True):
        color = freq_colors.get(row["cadence_period"], "gray")
        size = max(60, min(360, row["turnover_mult"] ** 0.5 * 120))
        ax.scatter(
            row["turnover_mult"],
            max(row["breakeven_bps"], 0.5),
            s=size,
            c=color,
            edgecolors="white",
            linewidth=1.2,
            zorder=5,
        )
        dx, dy = label_offsets.get(row["display_name"], (8, 8))
        ax.annotate(
            row["display_name"],
            (row["turnover_mult"], max(row["breakeven_bps"], 0.5)),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            zorder=6,
        )

    # 显示文字：生存底线（假定成本 `{assumed_floor:.0f}` 个基点）
    ax.axhline(
        assumed_floor,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
        zorder=3,
        label=f"Survival floor ({assumed_floor:.0f} bps assumed cost)",
    )
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(0.03, 60)
    ax.set_ylim(-0.5, 600)

    # 显示文字：相对日频策略的换手倍数（对数刻度）
    ax.set_xlabel("Turnover multiplier vs daily (log)")
    # 显示文字：盈亏平衡成本——每条交易腿的基点数（对称对数刻度）
    ax.set_ylabel("Breakeven cost — bps per leg (symlog)")
    # 显示文字：成本环境：高频策略面临更陡的成本悬崖
    ax.set_title("Cost Regimes: Higher-Frequency Strategies Face Steeper Cliffs")

    legend_handles = [
        Patch(facecolor=freq_colors[f], label=f) for f in freq_order if f in freq_colors
    ]
    ax.legend(
        handles=legend_handles + [ax.get_lines()[0]],
        loc="upper right",
        title="Cadence",
        framealpha=0.9,
    )

    # 显示文字：盈亏平衡成本与假定相对换手的双对数散点图，每个标记为一个案例，按频率着色，水平线标记面板中最低的假定成本。
    show_with_alt(
        fig,
        "Log-log scatter of breakeven cost against assumed relative turnover, one "
        "marker per case study coloured by cadence, with a horizontal line at the "
        "lowest assumed cost in the panel.",
    )

# %% [markdown]
#
# %% tags=["results"]
_reg = regime.sort("turnover_mult", descending=True)
# 显示文字：标记横坐标是相对日频策略的假定日换手倍数，纵坐标是净夏普比率越过零时的成本。这些换手倍数是写入笔记本的假设，不是从回测测得的数值。它们表达给定频率组合的预期换手速度，图中用它们定位案例，并未对它们本身作检验。
# 显示文字：.
#
# 此处实际覆盖的再平衡频率，仅占图形预留范围的一小部分。高频角落为空：NASDAQ-100 的成本扫描所运行的策略与其主线不同，其他日内频率案例则没有成本扫描。由于可以帮助区分二者的案例恰好缺席，这里无法检验决定盈亏平衡点的是换手还是信号强度。
display(
    Markdown(
        "Marker x-position is assumed per-day turnover relative to a daily "
        "strategy, y is the cost at which net Sharpe crosses zero. The turnover "
        "multipliers are an assumption written into this notebook, not a "
        "measurement from the backtests: they say how often a book of a given "
        "cadence is expected to turn over, and the chart uses them to place the "
        "case studies rather than to test them.\n\n"
        + "; ".join(
            f"**{r['display_name']}** ({r['cadence']}), breakeven "
            f"{'' if r['breakeven_observed'] else 'at least '}"
            f"{r['breakeven_bps']:g} bps against an assumed "
            f"{r['assumed_cost_bps']:g}"
            for r in _reg.iter_rows(named=True)
        )
        + ".\n\nThe cadences present here span a narrow part of the range the "
        "chart is drawn for. The high-frequency corner is empty: NASDAQ-100's "
        "cost sweep ran a different strategy from its carrier, and the other "
        "sub-daily case studies have no cost sweep. Nothing here tests whether "
        "turnover or signal strength sets the breakeven, because the case "
        "studies that would separate them are the ones missing."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **只有落到策略实际假定的成本水平，成本扫描才有助于判断能否交易。** 扣费前夏普比率与网格最高成本处的夏普比率都容易读出，却都未必代表策略真实可交易性。假定成本来自案例自身的设置，上表报告该成本点的净夏普比率。
# - **盈亏平衡成本应与假定成本直接比较，不能仅并排报数。** 二者之比代表成本余量。若低于一，说明在自身假设下策略已经亏损。上方动态计算的分类展示了各案例分别处于何种状态。
# - **若盈亏平衡点在扫描网格上界之外，就没有测得具体平衡点。** 曲线达到上界时仍为正，能确认的只是零点位于更高成本处。表中将相应记录标出，避免把网格上界伪装成实测平衡点。
# - **以基点为单位的成本网格不能描述所有成本结构。** 如果主要成本是很宽的买卖价差，按比例计费的基点扫描会低估它。应使用按真实报价成交的回测，上面的标普 500 期权就是实例。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 只有*主线载体*本身具有成本扫描的案例才显示。顶部打印载入数量，并逐个说明缺席案例，以便直接从运行结果读取排除理由。即使案例有成本敏感性回测也可能缺席：扫描必须沿用实际主线载体的训练链路，并运行该主线策略。三例缺席，原因各异。ETF 的主线训练链上完全没有成本扫描；标普 500 期权的主线训练链上有八行成本记录，但都是 `equal_weight_top_k` + `score_weighted` 序列，并非主线策略。NASDAQ-100 的主线训练链上有 24 行，全部为 `equal_weight_top_k`，
#   - 即第一轮排序所用的工具，而主线却是 `slot_persistent_signal_exit` 策略。这三类缺席都由上游实际扫描了什么决定；某个载体若未接受自己的成本扫描，本章就没有相应的成本曲线可绘。
# - 扫描对每笔交易均施加相同比例的单腿成本。实际成本随规模、交易工具和订单簿状态变化，关于价差现实性的讨论正是为了检视这项假设。
# - 假定成本处的净夏普比率是从网格点间插值得到的。表中同时列出两侧的成本点，便于核查。
# - 用于在再平衡频率图上定位各案例的换手倍数，是对各频率交易次数的明确假设，并非从回测取得的实测换手。
# - 此处每个夏普比率均来自验证折，而配置本身也是按验证数据选出的，因此测得的成本余量同样继承了筛选的影响。
#
# **下一篇**：[`07_regime_risk`](07_regime_risk.ipynb) 将考察不同市场状态下的
# 稳健性与风险控制叠加。
