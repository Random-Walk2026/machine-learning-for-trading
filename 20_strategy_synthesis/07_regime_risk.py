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
# <a id="risk-overlays-and-stability-across-regimes"></a>
#
# # 风险控制规则与跨市场状态的稳定性
#
# **Docker 镜像**：`ml4t`
#
# 第 19 章介绍了可叠加到策略上的风险控制机制，包括止损、跟踪止损、单日亏损限额、回撤熔断、定时退出与目标波动率。本篇直接读取各案例在注册表中登记的风控回测，考察两个跨案例问题：哪些类型的风控规则平均而言能够增加价值？在哪些情况下，它们能*同时*改善夏普比率与回撤，而无须牺牲其中一项换取另一项？
#
# **学习目标**：
# - 对具有第 19 章风控回测的案例，比较基准夏普比率与加入风险管理后的夏普比率；载入时会打印当前包括的实际案例数
# - 按案例识别哪些类别的规则有益、哪些产生不利影响
# - 理解过紧的止损为何可能使跨资产策略付出的代价超过它避免的损失
#
# **教材对应内容**：第 20 章第 20.7 节（叠加风险控制）
#
# **先修内容**：请先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。
# 每个案例的注册表必须含有第 19 章 `risk_overlay` 阶段的回测，以及上游第 17 章的配置基准（若无，则回退到第 16 章信号阶段）。

# %%
# 中文说明
# 第 20 章风险控制：根据注册表进行跨案例比较。
"""Ch20 Risk Overlays — cross-case-study comparison from registry."""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from matplotlib.patches import Patch as QPatch

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    SHORT_NAMES,
    load_chapter_backtests,
)
from case_studies.utils.strategy_analysis import rank_one
from utils.style import show_with_alt

# %% tags=["parameters"]
# 0 = all
MAX_CASE_STUDIES = 0

# %%
CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS

# %% [markdown]
# <a id="risk-configuration-classifier"></a>
#
# ## 风险配置分类器
#
# 将回测规格中的风险配置名称映射为标准规则类别，以便跨案例比较。


# %%
def classify_overlay(name: str) -> str:
    # 中文说明
    # 将风险配置名称映射到规则类别。
    """Map risk config name to a rule category."""
    name_lower = name.lower()
    if "trailing" in name_lower:
        return "trailing_stop"
    if "mae_mfe" in name_lower or "calibrated" in name_lower:
        return "mae_mfe_calibrated"
    if "stop_loss" in name_lower or "sl_" in name_lower:
        return "stop_loss"
    if "take_profit" in name_lower or "tp_" in name_lower:
        return "take_profit"
    if "daily" in name_lower or "loss_limit" in name_lower or "period_loss" in name_lower:
        return "daily_limit"
    if "bar_loss" in name_lower:
        return "daily_limit"
    if "dd_breaker" in name_lower or "max_dd" in name_lower:
        return "dd_breaker"
    if "vol_target" in name_lower or "vol_stop" in name_lower:
        return "vol_target"
    if "combined" in name_lower or "chain" in name_lower or "full" in name_lower:
        return "combined"
    if "time_exit" in name_lower:
        return "time_exit"
    return "other"


# %%
def extract_risk_name(spec_json: str) -> str:
    # 中文说明
    # 从回测规格提取风险配置名称。
    """Extract risk config name from backtest spec."""
    spec = json.loads(spec_json)
    return spec.get("strategy", {}).get("risk", {}).get("name", "unknown")


# %% [markdown]
# <a id="load-risk-overlay-results-from-registry"></a>
#
# ## 从注册表加载风控叠加结果
#
# 每个案例仅保留风控版本中夏普比率最高的单条记录，按行选取。例如在同一案例内，`trailing_3pct` 这类名称可对应多套风险参数，因此按名称筛选会保留多行。后续若将一行视作一个案例，就会在同一标签下绘出好几个点。
#
# 第 19 章将不同风控规则应用于同一基础策略，各个回测均标有 `chapter: "ch19"`。`risk.name` 字段标识具体的风控配置。

# %%
ch19_raw = load_chapter_backtests(
    "ch19",
    case_studies=CS_LIST,
    metrics=["sharpe", "max_drawdown", "sortino", "total_return", "cagr"],
)

if ch19_raw.is_empty():
    msg = "No Ch19 backtest results found in any case study registry"
    raise RuntimeError(msg)

risk_df = ch19_raw.with_columns(
    overlay=pl.col("spec_json").map_elements(extract_risk_name, return_dtype=pl.Utf8),
).with_columns(
    category=pl.col("overlay").map_elements(classify_overlay, return_dtype=pl.Utf8),
)

# %%
# 基准取自第 17 章（配置阶段）；某案例缺少该基准时，回退到第 16 章。
_ch17_raw = load_chapter_backtests("ch17", case_studies=CS_LIST, metrics=["sharpe", "max_drawdown"])
_ch16_raw = load_chapter_backtests("ch16", case_studies=CS_LIST, metrics=["sharpe", "max_drawdown"])

_baseline_rows = []
for cs_id in CS_LIST:
    ch17_cs = (
        _ch17_raw.filter(pl.col("case_study") == cs_id)
        if not _ch17_raw.is_empty()
        else pl.DataFrame()
    )
    ch16_cs = (
        _ch16_raw.filter(pl.col("case_study") == cs_id)
        if not _ch16_raw.is_empty()
        else pl.DataFrame()
    )
    # 并列时用 backtest_hash 决定顺序：它对每行唯一，因此循环选出的基准只取决于注册表，而与数据表拼接顺序无关。不同配置的夏普比率完全相同并不罕见。
    if not ch17_cs.is_empty():
        best = rank_one(ch17_cs, by="sharpe", name="backtest_hash")
        _baseline_rows.append(best.with_columns(baseline_source=pl.lit("ch17")))
    elif not ch16_cs.is_empty():
        best = rank_one(ch16_cs, by="sharpe", name="backtest_hash")
        _baseline_rows.append(best.with_columns(baseline_source=pl.lit("ch16")))

if _baseline_rows:
    _baseline_source = pl.concat(_baseline_rows)
    source_counts = _baseline_source.group_by("baseline_source").len()
    for row in source_counts.iter_rows(named=True):
        # 显示文字：来自 `{row['baseline_source']}` 的基准：`{row['len']}` 个案例
        print(f"  Baseline from {row['baseline_source']}: {row['len']} case studies")
else:
    _baseline_source = pl.DataFrame()

baseline_sharpe = (
    _baseline_source.select(
        "case_study",
        baseline_sharpe=pl.col("sharpe"),
        baseline_max_dd=pl.col("max_drawdown"),
    )
    if not _baseline_source.is_empty()
    else pl.DataFrame(
        schema={"case_study": pl.Utf8, "baseline_sharpe": pl.Float64, "baseline_max_dd": pl.Float64}
    )
)

# %%
overlay_df = risk_df.join(baseline_sharpe, on="case_study", how="left").with_columns(
    sharpe_delta=pl.col("sharpe") - pl.col("baseline_sharpe"),
)

overlay_df = overlay_df.with_columns(
    is_best=(pl.col("sharpe").rank("ordinal", descending=True).over("case_study") == 1),
)

n_cs = overlay_df["case_study"].n_unique()
# 显示文字：已加载 `{n_cs}` 个案例的 `{len(overlay_df)}` 个风控叠加结果
print(f"Loaded {len(overlay_df)} overlay results across {n_cs} case studies")
overlay_df.group_by("case_study").agg(
    n_overlays=pl.len(),
    best_sharpe=pl.col("sharpe").max(),
    baseline_sharpe=pl.col("baseline_sharpe").first(),
).sort("case_study")

# %% [markdown]
# <a id="baseline-vs-best-managed-comparison"></a>
#
# ## 基准与最佳风控配置对比
#
# 对每个案例，用未附加风控的基准策略与夏普比率最高的风控配置比较。夏普差值为正，说明该配置胜过基准；这还不足以证明此类风控值得采用，因为这里取的是该案例全部扫描配置的最大值。下一节才会展示典型配置的表现。

# %%
best_per_cs = (
    overlay_df.filter(pl.col("is_best"))
    .with_columns(
        managed_sharpe=pl.col("sharpe"),
        managed_max_dd=pl.col("max_drawdown"),
    )
    .select(
        "display_name",
        "overlay",
        "category",
        "baseline_sharpe",
        "managed_sharpe",
        "sharpe_delta",
        "baseline_max_dd",
        "managed_max_dd",
    )
    .sort("sharpe_delta", descending=True)
)
best_per_cs

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_df = best_per_cs.drop_nulls(subset=["baseline_sharpe", "managed_sharpe"]).with_columns(
    baseline_sharpe=pl.col("baseline_sharpe").fill_nan(0.0),
    managed_sharpe=pl.col("managed_sharpe").fill_nan(0.0),
    sharpe_delta=pl.col("sharpe_delta").fill_nan(0.0),
)
cs_order = plot_df["display_name"].to_list()
baseline = [float(v) for v in plot_df["baseline_sharpe"].to_list()]
managed = [float(v) for v in plot_df["managed_sharpe"].to_list()]

x = np.arange(len(cs_order))
w = 0.35
# 显示文字：基准
axes[0].barh(x - w / 2, baseline, w, label="Baseline")
# 显示文字：最佳风控配置
axes[0].barh(x + w / 2, managed, w, label="Best Overlay")
axes[0].set_yticks(x)
axes[0].set_yticklabels(cs_order, fontsize=9)
# 显示文字：夏普比率
axes[0].set_xlabel("Sharpe Ratio")
# 显示文字：基准与最佳风控配置
axes[0].set_title("Baseline vs Best Risk Overlay")
axes[0].legend(fontsize=9)
axes[0].invert_yaxis()

deltas = [float(v) for v in plot_df["sharpe_delta"].to_list()]
colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in deltas]
axes[1].barh(x, deltas, color=colors)
axes[1].set_yticks(x)
axes[1].set_yticklabels(cs_order, fontsize=9)
# 显示文字：夏普比率差值（加入风控 − 基准）
axes[1].set_xlabel("Sharpe Delta (Managed − Baseline)")
# 显示文字：风控叠加的影响
axes[1].set_title("Risk Overlay Impact")
axes[1].axvline(0, color="gray", linewidth=0.5, linestyle="--")
axes[1].invert_yaxis()

# 显示文字：左图以成对的水平条形展示各案例的基准夏普比率和最佳风控配置的夏普比率。右图为两者的差值，正值为绿，负值为红。
show_with_alt(
    fig,
    "Left: paired horizontal bars per case study giving baseline Sharpe and the "
    "Sharpe of its highest-Sharpe overlay configuration. Right: the difference "
    "between them, coloured green where positive and red where negative.",
)

# %% [markdown]
#
# %% tags=["results"]
_helped = best_per_cs.filter(pl.col("sharpe_delta") > 0)
# 显示文字：`{best_per_cs.height}` 个案例中，有 `{_helped.height}` 个案例的最佳风控配置夏普比率高于基准
# 显示文字：。差值介于 `{best_per_cs['sharpe_delta'].min():+.3f}` 与 `{best_per_cs['sharpe_delta'].max():+.3f}` 之间。
#
# 在一轮扫描中取最大值，再问这个最大值能否超过基准，几乎等同于问“扫描规模够不够大”。判断是否值得叠加风控，更应参照下一节对全部配置的统计，因为其中也包括无法事先看到这张表的研究者可能选中的配置。
display(
    Markdown(
        f"For {_helped.height} of {best_per_cs.height} case studies the "
        "highest-Sharpe overlay configuration clears the baseline"
        + (f" ({', '.join(_helped['display_name'].to_list())})" if _helped.height else "")
        + ". Deltas run from "
        f"{best_per_cs['sharpe_delta'].min():+.3f} to "
        f"{best_per_cs['sharpe_delta'].max():+.3f}.\n\n"
        "Taking a maximum over a sweep and asking whether it clears the baseline "
        "is close to asking whether the sweep was large enough. The population "
        "statistics in the next section are the ones that say whether applying "
        "an overlay is a good idea, because they include the configurations that "
        "would have been chosen by someone without the benefit of this table."
    )
)

# %% [markdown]
# <a id="rule-category-effectiveness"></a>
#
# ## 各类规则的有效性
#
# 按规则类型对风控配置分组，并跨案例计算各类规则的平均夏普比率变化。

# %%
category_stats = (
    overlay_df.group_by("category")
    .agg(
        n_configs=pl.len(),
        n_case_studies=pl.col("case_study").n_unique(),
        mean_sharpe_delta=pl.col("sharpe_delta").mean(),
        median_sharpe_delta=pl.col("sharpe_delta").median(),
        # 字段名表示百分比，存储的却是小数比例：表中打印 0.068，而旁图标成“7% 得到改善”。
        pct_positive=(100 * (pl.col("sharpe_delta") > 0).sum() / pl.len()),
    )
    .sort("mean_sharpe_delta", descending=True)
)
category_stats

# %%
fig, ax = plt.subplots(figsize=(10, 6.5))

cat_plot = category_stats.drop_nulls(subset=["mean_sharpe_delta"]).with_columns(
    mean_sharpe_delta=pl.col("mean_sharpe_delta").fill_nan(0.0),
    pct_positive=pl.col("pct_positive").fill_nan(0.0).fill_null(0.0),
)
category_display = {
    "daily_limit": "Daily loss limit",
    "dd_breaker": "Drawdown breaker",
    "time_exit": "Time exit",
    "stop_loss": "Stop loss",
    "trailing_stop": "Trailing stop",
}
cats = cat_plot["category"].to_list()
display_cats = [category_display.get(c, c) for c in cats]
means = [float(v) for v in cat_plot["mean_sharpe_delta"].to_list()]
pct_pos = [float(v or 0) for v in cat_plot["pct_positive"].to_list()]
colors = ["#2ecc71" if m > 0 else "#e74c3c" for m in means]

bars = ax.barh(range(len(cats)), means, color=colors, height=0.65)
ax.set_yticks(range(len(cats)))
ax.set_yticklabels(display_cats, fontsize=11)
# 显示文字：相对基准的平均夏普比率变化
ax.set_xlabel("Mean Sharpe Delta vs Baseline")
# 显示文字：风险规则类别的有效性（所有案例）
ax.set_title("Risk Rule Category Effectiveness (Across All Case Studies)")
ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")

# 扩大横轴范围，避免“X% 得到改善”的标签挤在条形末端。
x_lo, x_hi = ax.get_xlim()
ax.set_xlim(x_lo - 0.1 * (x_hi - x_lo), x_hi + 0.18 * (x_hi - x_lo))

for i, (bar, pct) in enumerate(zip(bars, pct_pos, strict=False)):
    width = bar.get_width()
    ax.text(
        width + 0.02 if width >= 0 else width - 0.02,
        i,
        f"{pct:.0f}% positive",
        va="center",
        ha="left" if width >= 0 else "right",
        fontsize=9,
    )

ax.invert_yaxis()
ax.margins(y=0.08)
# 显示文字：各类风控规则相对基准的平均夏普变化以水平条形表示，旁边标注该类别中超过基准的配置占比。
show_with_alt(
    fig,
    "Horizontal bars of the mean Sharpe change against baseline for each overlay "
    "category, annotated with the share of configurations in that category that "
    "improved on the baseline.",
)

# %% [markdown]
# <a id="rule-category--case-study-heatmap"></a>
#
# ## 规则类别 × 案例热力图
#
# 对每个规则类别与案例的组合，取该格内所有配置达到的最大夏普变化。每格所扫描的配置数量不一，扫描得越多，仅凭这一点，最大值也更容易偏高。因此各格之间并非同条件对照。

# %%
heatmap_data = (
    overlay_df.group_by("category", "display_name")
    .agg(best_delta=pl.col("sharpe_delta").max())
    .pivot(on="display_name", index="category", values="best_delta")
    .sort("category")
)

cs_cols = [n for n in SHORT_NAMES.values() if n in heatmap_data.columns]
hm_matrix = heatmap_data.select(cs_cols).to_pandas()
hm_matrix.index = heatmap_data["category"].to_list()

fig, ax = plt.subplots(figsize=(12, 6))

vmax = max(abs(hm_matrix.min().min()), abs(hm_matrix.max().max()))
im = ax.imshow(
    hm_matrix.values,
    cmap="RdYlGn",
    aspect="auto",
    vmin=-vmax,
    vmax=vmax,
)

ax.set_xticks(range(len(cs_cols)))
ax.set_xticklabels(cs_cols, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(hm_matrix.index)))
ax.set_yticklabels(hm_matrix.index, fontsize=10)

for i in range(len(hm_matrix.index)):
    for j in range(len(cs_cols)):
        val = hm_matrix.iloc[i, j]
        if np.isnan(val):
            continue
        color = "white" if abs(val) > vmax * 0.6 else "black"
        ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8, color=color)

# 显示文字：最高夏普比率增量
fig.colorbar(im, ax=ax, label="Best Sharpe Delta", shrink=0.8)
# 显示文字：各规则类别在各案例中的最佳风控效果
ax.set_title("Best Risk Overlay Effect by Rule Category × Case Study")
# 显示文字：热力图展示每个风险规则类别在各案例中取得的最佳夏普变化。该案例没有扫描相应类别时留空。
show_with_alt(
    fig,
    "Heatmap of the best Sharpe change achieved by each overlay category within "
    "each case study, with blank cells where that category was not swept.",
)

# %% [markdown]
# <a id="drawdown-protection"></a>
#
# ## 回撤保护
#
# 比较不同案例的最大回撤降幅。风控配置可能以夏普比率降低为代价减少回撤，也可能两项均改善。下表同时列出两者，以区分这些情况。

# %%
dd_improvement = (
    overlay_df.filter(pl.col("is_best"))
    .with_columns(
        dd_reduction=(
            (pl.col("baseline_max_dd").abs() - pl.col("max_drawdown").abs())
            / pl.col("baseline_max_dd").abs()
            * 100
        )
    )
    .with_columns(managed_max_dd=pl.col("max_drawdown"))
    .select(
        "display_name",
        "overlay",
        "baseline_max_dd",
        "managed_max_dd",
        "dd_reduction",
        "sharpe_delta",
    )
    .drop_nulls(subset=["dd_reduction", "sharpe_delta"])
    .sort("dd_reduction", descending=True)
)
dd_improvement

# %%
dd_plot = dd_improvement.filter(
    pl.col("dd_reduction").is_not_null() & pl.col("sharpe_delta").is_not_null()
).with_columns(
    dd_reduction=pl.col("dd_reduction").fill_nan(0.0),
    sharpe_delta=pl.col("sharpe_delta").fill_nan(0.0),
)

if not dd_plot.is_empty():
    fig, ax = plt.subplots(figsize=(10, 5))
    names = dd_plot["display_name"].to_list()
    dd_red = [float(v) for v in dd_plot["dd_reduction"].to_list()]
    s_delta = [float(v) for v in dd_plot["sharpe_delta"].to_list()]

    colors = ["#2ecc71" if s > 0 else "#e74c3c" for s in s_delta]
    ax.barh(range(len(names)), dd_red, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    # 显示文字：最大回撤降幅（%）
    ax.set_xlabel("Max Drawdown Reduction (%)")
    # 显示文字：回撤降幅与夏普比率影响
    ax.set_title("Drawdown Reduction vs Sharpe Impact")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.invert_yaxis()

    for i, (dd, sd) in enumerate(zip(dd_red, s_delta, strict=False)):
        label = f"Sharpe {sd:+.2f}"
        ax.text(dd + 0.5, i, label, va="center", fontsize=8)

    # 显示文字：各案例最佳风控配置使最大回撤减少的百分比，以水平条形表示，并注明相应的夏普比率变化。
    show_with_alt(
        fig,
        "Horizontal bars of the percentage reduction in maximum drawdown achieved "
        "by the best overlay in each case study, annotated with the Sharpe change "
        "that came with it.",
    )
else:
    # 显示文字：没有可用的回撤改善数据
    print("No drawdown improvement data available")

# %% [markdown]
# <a id="quadrant-analysis-where-overlays-earn-their-keep"></a>
#
# ## 象限分析：风控规则在哪些情况下值得采用
#
# 象限图可简洁地跨案例汇总，分别以夏普变化和回撤降幅为两个坐标定位每个案例。只有两项同时改善的象限，才无须另作取舍即可为采用风控提供理由。

# %%
regime_rows = []

for cs_id in overlay_df["case_study"].unique().sort().to_list():
    cs_overlay = overlay_df.filter(pl.col("case_study") == cs_id)
    best_overlay_name = cs_overlay.filter(pl.col("is_best")).select("overlay").head(1)
    if best_overlay_name.is_empty():
        continue

    display_name = cs_overlay["display_name"].first()
    baseline_sr = cs_overlay["baseline_sharpe"].first()
    best_sr = cs_overlay.filter(pl.col("is_best")).select("sharpe").head(1).item()
    best_dd = cs_overlay.filter(pl.col("is_best")).select("max_drawdown").head(1).item()
    baseline_dd = cs_overlay["baseline_max_dd"].first()

    if baseline_sr is None or best_sr is None:
        continue

    sharpe_delta = best_sr - baseline_sr if baseline_sr is not None else 0
    dd_delta = (
        (abs(baseline_dd) - abs(best_dd)) if baseline_dd is not None and best_dd is not None else 0
    )

    regime_rows.append(
        {
            "case_study": cs_id,
            "display_name": display_name,
            "baseline_sharpe": float(baseline_sr) if baseline_sr is not None else 0,
            "managed_sharpe": float(best_sr) if best_sr is not None else 0,
            "sharpe_delta": float(sharpe_delta),
            "baseline_dd": float(abs(baseline_dd)) if baseline_dd is not None else 0,
            "managed_dd": float(abs(best_dd)) if best_dd is not None else 0,
            "dd_improvement": float(dd_delta),
            "dd_reduction_pct": float(dd_delta / abs(baseline_dd) * 100)
            if baseline_dd and abs(baseline_dd) > 0.001
            else 0,
        }
    )

regime_df = pl.DataFrame(regime_rows)

# %%
if regime_df.height >= 3:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    s_deltas = regime_df["sharpe_delta"].to_list()
    dd_improv = regime_df["dd_reduction_pct"].to_list()
    names = regime_df["display_name"].to_list()

    for sd, ddi, name in zip(s_deltas, dd_improv, names, strict=False):
        if sd > 0 and ddi > 0:
            color = "#2ecc71"
        elif sd <= 0 and ddi > 0:
            color = "#f39c12"
        elif sd > 0 and ddi <= 0:
            color = "#3498db"
        else:
            color = "#e74c3c"

        ax.scatter(sd, ddi, c=color, s=80, edgecolors="white", zorder=5)
        ax.annotate(
            name,
            (sd, ddi),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color="#475569",
        )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    # 显示文字：夏普比率差值（风控后 − 基准）
    ax.set_xlabel("Sharpe Delta (managed − baseline)")
    # 显示文字：回撤降幅（%）
    ax.set_ylabel("Drawdown Reduction (%)")
    # 显示文字：（a）风控效果象限
    ax.set_title("(a) Overlay Effectiveness Quadrants")

    quad_legend = [
        QPatch(facecolor="#2ecc71", label="Win-win (↑SR, ↓DD)"),
        QPatch(facecolor="#f39c12", label="DD reduced, SR cost"),
        QPatch(facecolor="#e74c3c", label="Over-constrained"),
    ]
    ax.legend(handles=quad_legend, fontsize=8, frameon=False, loc="lower left")

    ax = axes[1]
    base_dd = regime_df["baseline_dd"].to_list()

    colors_b = ["#2ecc71" if d > 0 else "#e74c3c" for d in s_deltas]
    ax.scatter(base_dd, s_deltas, c=colors_b, s=80, alpha=0.8, edgecolors="white", zorder=5)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    for name, x, y in zip(names, base_dd, s_deltas, strict=False):
        ax.annotate(
            name,
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color="#475569",
        )

    # 显示文字：基准最大回撤（绝对值）
    ax.set_xlabel("Baseline Max Drawdown (absolute)")
    # 显示文字：最佳风控配置的夏普比率增量
    ax.set_ylabel("Sharpe Delta from Best Overlay")
    # 显示文字：（b）基准风险越高的策略是否从风控中获益更多？
    ax.set_title("(b) Do Overlays Help More in High-Risk Strategies?")

    # 显示文字：跨数据集的风控有效性
    fig.suptitle("Cross-Dataset Overlay Effectiveness", fontsize=11, y=1.02)
    # 显示文字：面板 a 以夏普变化和回撤降幅定位各案例，并标示四种组合对应的象限。面板 b 比较夏普变化与基准回撤深度。
    show_with_alt(
        fig,
        "Panel a: each case study placed by Sharpe change against drawdown "
        "reduction, with quadrants labelled for the four combinations. Panel b: "
        "Sharpe change against the depth of the baseline drawdown.",
    )
else:
    # 显示文字：数据不足，无法进行以市场状态为条件的分析。
    print("Insufficient data for regime-conditional analysis.")

# %% [markdown]
#
# %% [markdown]
# 面板（a）按各案例最佳风控配置对夏普比率和最大回撤的影响作图。有四种可能，四个象限都已命名，无论当前注册表是否在每个象限都有案例：两项皆改善、牺牲夏普比率来降低回撤、增加回撤来提高夏普比率，或两项皆恶化。第二种是典型的保险取舍，保费体现为收益损失。
#
# 面板（b）考察基准回撤越深，风控收益是否越大。机制上说得通：会削减亏损持仓的规则，可以削减的损失也更多。但案例数有限，图中只展示坐标，不能据以定论。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾

# %% tags=["results"]
_cat = category_stats.sort("median_sharpe_delta", descending=True)
_neg_med = _cat.filter(pl.col("median_sharpe_delta") < 0)
_total_configs = int(_cat["n_configs"].sum())
_top_rate = _cat.sort("pct_positive", descending=True).row(0, named=True)
_best = best_per_cs.sort("sharpe_delta", descending=True).row(0, named=True)
_dd_change = (
    100 * (_best["managed_max_dd"] - _best["baseline_max_dd"]) / abs(_best["baseline_max_dd"])
)
# 显示文字：**`{_cat.height}` 类规则共有 `{_total_configs}` 个风控配置**，其中 `{_neg_med.height}` 类的夏普比率变化中位数为负
# 显示文字：。典型的风控规则会降低夏普比率，因为它提前结束本可反弹的交易，也增加了换手。
#
# **改善比例最高的类别**：`{_top_rate['category']}`。其 `{_top_rate['n_configs']}` 个配置中，`{_top_rate['pct_positive']:.1f}`% 超过基准。各类改善率从 `{_cat['pct_positive'].min():.1f}`% 至 `{_cat['pct_positive'].max():.1f}`%，因此没有任何一类是以改善为常见结果的。
#
# **单项改善最大者**：`{_best['display_name']}` 使用 `{_best['overlay']}`，夏普比率从 `{_best['baseline_sharpe']:.2f}` 变为 `{_best['managed_sharpe']:.2f}`（`{_best['sharpe_delta']:+.2f}`），最大回撤从 `{_best['baseline_max_dd']:.1%}` 变为 `{_best['managed_max_dd']:.1%}`，原输出报告回撤减少 `{abs(_dd_change):.0f}`%。这只是用验证数据扫描后选出的第一名配置，可作为这一轮研究的观察记录，不能据此决定部署。
display(
    Markdown(
        f"**Across {_total_configs} overlay configurations in "
        f"{_cat.height} categories**, the median Sharpe change is negative in "
        f"{_neg_med.height} of them"
        + (f" ({', '.join(_neg_med['category'].to_list())})" if _neg_med.height else "")
        + ". The typical overlay costs Sharpe: it truncates trades that would "
        "have recovered and adds turnover.\n\n"
        f"**Highest positive rate**: {_top_rate['category']}, improving on "
        f"baseline in {_top_rate['pct_positive']:.1f} percent of its "
        f"{_top_rate['n_configs']} configurations. The categories run from "
        f"{_cat['pct_positive'].min():.1f} to {_cat['pct_positive'].max():.1f} "
        "percent, so on none of them is improvement the common case.\n\n"
        f"**Largest single improvement**: {_best['display_name']} with "
        f"{_best['overlay']}, Sharpe {_best['baseline_sharpe']:.2f} to "
        f"{_best['managed_sharpe']:.2f} ({_best['sharpe_delta']:+.2f}), maximum "
        f"drawdown {_best['baseline_max_dd']:.1%} to "
        f"{_best['managed_max_dd']:.1%}, a {abs(_dd_change):.0f} percent "
        "reduction. That is one configuration selected as the top of a sweep on "
        "validation data, which is where a claim like it belongs on the evidence "
        "and not in a deployment decision."
    )
)

# %% [markdown]
# 无论载入哪些案例，以下结论都适用：
#
# - **叠加风控有代价。** 它同时截短收益分布的左尾和右尾，还会增加交易。某类规则的夏普比率变化中位数为负，是常见结果，无须据此认定扫描出了故障。
# - **扫描中夏普比率最高的配置不能代表应用该规则的预期结果。** 上文同时报告了最佳表现和全体配置的统计结果。判断是否采用风控，应参照总体统计量，因为未来选用的配置就来自这一分布。
# - **回撤降幅与夏普比率是两项独立考察的结果。** 以牺牲夏普比率为代价降低回撤，相当于购买保险。是否值得，取决于这次回撤原本会造成多大代价，这要依据投资授权的要求判断。
# - **默认方案是不额外叠加风控。** 若要采用风控，需要有证据表明某个配置能同时改善两项指标，并在样本外持续做到这一点。这里的配置均未经过样本外检验。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 这里只列入有第 19 章风控回测的案例。没有运行风控扫描的案例在结果中缺席，不计为零。实际载入的案例数见上方输出。
# - 这里的每个夏普比率都来自验证折，风控配置也是根据这些数值选出的。扫描规模会夸大最佳配置的表观改善幅度，这里未对此作折减。
# - 基准取自配置阶段的策略。若某个案例没有配置阶段的基准，就回退到信号阶段的基准。相对于回退基准测得的差值，不能与相对于配置阶段基准测得的差值直接比较。
# - 最大回撤是根据单条已实现路径计算的统计量，没有区间估计。若两个配置的回撤仅相差几个百分点，现有证据不足以区分两者。
#
# **下一篇**：[`08_recommendations`](08_recommendations.ipynb) 给出各案例的建议及供实务使用的决策矩阵。
