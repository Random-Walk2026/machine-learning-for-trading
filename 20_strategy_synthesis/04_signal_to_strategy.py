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
# <a id="translation-to-strategy-the-central-conversion-story"></a>
#
# # 从信号到策略：预测如何转化为交易业绩
#
# **Docker 镜像**：`ml4t`
#
# 从 IC 到夏普比率的差距是第 16-20 章贯穿始终的问题。第 16 章用个别示例引入概念，本篇则展示**包含留出集在内的全部 9 个案例**。同时分析入场规则、再平衡频率、持仓期限和筛选严格程度的影响，追踪 IC 如何转化为夏普比率。配置器选择另见 §05。
#
# 这是少数在第 16 章（概念引入）与第 20 章（含留出集的完整比较）均有讨论的分析。其出发点是：**IC 只有经由具体的交易实现，才能转化为夏普比率。**
#
# **学习目标**：
# - 观察 9 个案例中 IC 向夏普比率转化的全貌
# - 对比验证期和留出期夏普比率，检验这种转化能否持续
# - 理解哪些实施因素影响转化
#
# **教材对应内容**：第 20 章第 20.4 节（从信号到策略）
#
# **先修内容**：请先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。

# %%
# 中文说明
# 第 20 章从信号到策略：用留出期结果补全 IC 与夏普比率的对照。
"""Ch20 Translation to Strategy — IC-to-Sharpe gap with holdout closure."""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from IPython.display import Markdown, display
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

from utils.paths import get_chapter_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据

# %%
variant_df = pl.read_parquet(OUTPUT_DIR / "variant_analysis.parquet")
bt_df = pl.read_parquet(OUTPUT_DIR / "backtest_comparison.parquet")
ic_df = pl.read_parquet(OUTPUT_DIR / "ic_comparison.parquet")
holdout_df = pl.read_parquet(OUTPUT_DIR / "holdout_results.parquet")
mq_df = pl.read_parquet(OUTPUT_DIR / "measurement_quality.parquet")
synthesis = json.load((OUTPUT_DIR / "all_synthesis.json").open())

# 显示文字：变体：`{variant_df['case_study'].n_unique()}` 个案例，共 `{len(variant_df)}` 个
print(f"Variants: {len(variant_df)} across {variant_df['case_study'].n_unique()} case studies")
# 显示文字：留出集配置数：`{holdout_df.height}`
print(f"Holdout configurations: {holdout_df.height}")

# %% [markdown]
# <a id="ic-vs-sharpe-what-the-holdout-shows"></a>
#
# ## IC 与夏普比率：留出集揭示了什么
#
# 第 16 章展示了 IC 在验证数据上如何转化为夏普比率。本篇加入了留出集结果，比较时必须确保衡量口径一致。
#
# 早期版本的图把验证期 IC 和留出期 IC 放在同一条轴上，但两者的衡量口径不同。已有结果文件中的验证期 IC 是整轮超参数扫描所得的最大 IC，留出期 IC 则是那一个入选预测的 IC。从几十次抽样中取最大值，自然会高于一次典型抽样的结果。因此，无论是否真的发生衰减，连接两者的每一支箭头都指向左侧。这幅图人为制造了它原本要衡量的衰减。
#
# 现在改用两幅图，每幅图都采用一致的衡量口径。左图完全使用留出集衡量 IC 向夏普比率的转化，并绘出注册表为这两项指标保存的区间。右图比较同一入选配置在验证期和留出期的夏普比率，可据此讨论表现是否衰减。

# %%
selected = holdout_df.join(
    mq_df.select("cs_id", "rank1_val_sharpe"), on="cs_id", how="left"
).with_columns(label_name=pl.col("cs_id").replace_strict(DISPLAY_NAMES, default=pl.col("cs_id")))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
colors = plt.cm.tab10(np.linspace(0, 1, max(selected.height, 1)))

ax = axes[0]
for i, row in enumerate(selected.iter_rows(named=True)):
    ax.errorbar(
        row["holdout_ic"],
        row["holdout_sharpe"],
        xerr=[
            [row["holdout_ic"] - row["holdout_ic_ci_lo"]],
            [row["holdout_ic_ci_hi"] - row["holdout_ic"]],
        ]
        if row["holdout_ic_ci_lo"] is not None
        else None,
        yerr=[
            [row["holdout_sharpe"] - row["holdout_sharpe_ci_lo"]],
            [row["holdout_sharpe_ci_hi"] - row["holdout_sharpe"]],
        ]
        if row["holdout_sharpe_ci_lo"] is not None
        else None,
        fmt="D",
        color=colors[i],
        markersize=8,
        markeredgecolor="black",
        markeredgewidth=0.6,
        elinewidth=1,
        capsize=3,
        alpha=0.9,
        label=row["label_name"],
    )
ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
ax.axvline(0, color="gray", linestyle="--", alpha=0.4)
# 显示文字：留出期 IC（95% 区间）
ax.set_xlabel("Holdout IC (95% interval)")
# 显示文字：留出期夏普比率（95% 区间）
ax.set_ylabel("Holdout Sharpe (95% interval)")
# 显示文字：在留出集上测量的转化关系
ax.set_title("Translation measured on the holdout")
ax.legend(fontsize=7, loc="best")

ax = axes[1]
_paired = selected.filter(
    pl.col("rank1_val_sharpe").is_not_null() & pl.col("holdout_sharpe").is_not_null()
)
for i, row in enumerate(_paired.iter_rows(named=True)):
    ax.annotate(
        "",
        xy=(1, row["holdout_sharpe"]),
        xytext=(0, row["rank1_val_sharpe"]),
        arrowprops={"arrowstyle": "->", "color": colors[i], "lw": 1.6, "alpha": 0.85},
    )
    ax.text(
        1.03,
        row["holdout_sharpe"],
        row["label_name"],
        fontsize=8,
        va="center",
        color=colors[i],
    )
ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
ax.set_xlim(-0.15, 1.75)
ax.set_xticks([0, 1])
# 显示文字：验证期
ax.set_xticklabels(["Validation", "Holdout"])
# 显示文字：入选配置的夏普比率
ax.set_ylabel("Sharpe of the selected configuration")
# 显示文字：同一配置在验证期和留出期的表现
ax.set_title("The same configuration, before and after the holdout")

# 显示文字：左图绘制各入选配置的留出期 IC 与留出期夏普比率，两轴均有 95% 区间。区间很宽，多数点无法与零区分。右图用箭头从每个案例的验证期夏普比率指向同一配置的留出期夏普比率。
show_with_alt(
    fig,
    "Left: holdout IC against holdout Sharpe for each selected configuration, "
    "with 95 percent intervals on both axes; the intervals are wide enough that "
    "most points are not separated from zero. Right: arrows from each case "
    "study's validation Sharpe to its holdout Sharpe for the same configuration.",
)

# %% tags=["results"]
_up = _paired.filter(pl.col("holdout_sharpe") > pl.col("rank1_val_sharpe")).height
_ic_pos = selected.filter(pl.col("holdout_ic_ci_lo") > 0).height
_sh_pos = selected.filter(pl.col("holdout_sharpe_ci_lo") > 0).height
# 显示文字：`{selected.height}` 个案例进入留出期。其中，`{_ic_pos}` 个案例的留出期 IC 的 95% 区间完全高于零，`{_sh_pos}` 个案例的留出期夏普比率区间完全高于零。<!-- `{('has' if _ic_pos == 1 else 'have')}` `{('has' if _sh_pos == 1 else 'have')}` -->在 `{_paired.height}` 个具有验证期夏普比率可供对照的案例中，留出期比验证期高的有 `{_up}` 个，较低的有 `{_paired.height - _up}` 个。
#
# 夏普比率上升和下降都有，正是筛选噪声可能产生的样子。区间说明为什么要谨慎解读：同一配置在两个样本间的数值可以变化很大，却仍未必超出任一估计本身的不确定范围。
display(
    Markdown(
        f"{selected.height} case studies reached the holdout. Of those, "
        f"{_ic_pos} {'has' if _ic_pos == 1 else 'have'} a holdout IC whose 95 "
        f"percent interval lies entirely above zero, and {_sh_pos} "
        f"{'has' if _sh_pos == 1 else 'have'} a holdout Sharpe whose interval "
        "does. "
        f"Of the {_paired.height} with a validation Sharpe to compare against, "
        f"{_up} came out higher on the holdout than on validation and "
        f"{_paired.height - _up} came out lower.\n\n"
        "Sharpe moving in both directions is what selection noise looks like. "
        "The intervals are the reason to be careful here: a configuration can move a "
        "long way between the two splits without that movement being "
        "distinguishable from the width of either estimate."
    )
)

# %% [markdown]
# <a id="where-the-ic-leading-and-sharpe-leading-families-diverge"></a>
#
# ## IC 领先与夏普比率领先的模型族何时不同
#
# 平均 IC 最高的模型族，回测夏普比率未必最高。IC 评价预测值的排序，而夏普比率衡量根据这些排序建仓后，在入场规则、仓位大小、再平衡频率和成本的共同作用下，组合实际取得的风险调整收益。下文考察两项排名多常一致。
#
# 只有两种结果都存在，才能这样问。按原文所述，有四个案例登记了预测却没有回测，因此可确定 IC 领先者，无法确定夏普比率领先者。图中列出这些案例，但不将其计入分母。早期版本把 IC 领先的模型族与空字符串比较，据此记下四行“不一致”。

# %%
_ic_leaders = (
    ic_df.filter(pl.col("ic_mean").is_not_null())
    .sort("ic_mean", descending=True)
    .group_by("case_study")
    .first()
    .select("case_study", ic_leader="family", ic_lead_value="ic_mean")
)
_sharpe_leaders = pl.DataFrame(
    [
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "sharpe_leader": (
                data["pipeline_summary"].get("backtest", {}).get("best_source", "") or ""
            ).split("/")[0]
            or None,
            "val_sharpe": data["pipeline_summary"].get("backtest", {}).get("ml_sharpe"),
        }
        for cs, data in synthesis.items()
    ]
)
leader_df = (
    _ic_leaders.join(_sharpe_leaders, on="case_study", how="full", coalesce=True)
    .join(
        holdout_df.select("case_study", "holdout_sharpe"),
        on="case_study",
        how="left",
    )
    .with_columns(
        agree=pl.when(pl.col("sharpe_leader").is_null())
        .then(pl.lit("no backtest"))
        .when(pl.col("ic_leader") == pl.col("sharpe_leader"))
        .then(pl.lit("yes"))
        .otherwise(pl.lit("no"))
    )
    .sort("ic_lead_value", descending=True, nulls_last=True)
)
leader_df

# %% tags=["results"]
_comparable = leader_df.filter(pl.col("agree") != "no backtest")
_agreed = _comparable.filter(pl.col("agree") == "yes")
# 显示文字：在 `{leader_df.height}` 个案例中，有 `{_comparable.height}` 个同时能确定 IC 和夏普比率领先的模型族。其中 `{_agreed.height}` 个案例的两项指标指向同一模型族
# 显示文字：，另外 `{_comparable.height - _agreed.height}` 个指向不同模型族。其余 `{leader_df.height - _comparable.height}` 个没有已登记的回测，无法据此断言两者一致或不一致。
display(
    Markdown(
        f"Of {leader_df.height} case studies, {_comparable.height} have both an "
        f"IC leader and a Sharpe leader. They name the same family in "
        f"{_agreed.height} of those"
        + (f" ({', '.join(_agreed['case_study'].to_list())})" if _agreed.height else "")
        + f" and different families in {_comparable.height - _agreed.height}. "
        f"The remaining {leader_df.height - _comparable.height} have no "
        "registered backtests and cannot answer the question either way."
    )
)

# %% [markdown]
# 可比案例数这么少，单看次数不能定论。它能说明的是两项排名并不必然一致：从模型的排序到按排序所建组合的收益，中间隔着交易实现的各个步骤。因此流水线需要真正运行回测，不能按 IC 选完就结束；只报告 IC 的模型比较，仍没有回答究竟交易什么。

# %% [markdown]
# <a id="cadence"></a>
#
# ## 再平衡频率
#
# 再平衡频率决定信号须克服多少摩擦。15 分钟策略的换手频率比日频策略高若干数量级，日频又比月频高很多倍。因此，即使每期优势相同，持仓期不同，扣除摩擦后的结果也会相去甚远。
#
# 以上是作用机制。而下面的数字并不能将其单独验证出来：各频率分别由不同案例承载，频率差异与案例差异重合。这张表描述实际运行了哪些实验。

# %%
cadence_stats = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("cadence")
    .agg(
        n_variants=pl.len(),
        n_case_studies=pl.col("case_study").n_unique(),
        median_sharpe=pl.col("sharpe").median().round(3),
        mean_sharpe=pl.col("sharpe").mean().round(3),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100).round(1),
    )
    .sort("median_sharpe", descending=True)
)

# %% [markdown]
# <a id="signal-sharpe-by-rebalancing-cadence"></a>
#
# ### 不同再平衡频率的信号夏普比率

# %%
cadence_stats

# %% tags=["results"]
_backtested = variant_df.filter(pl.col("sharpe").is_not_null())
_by_cad = (
    _backtested.group_by("cadence")
    .agg(n_cs=pl.col("case_study").n_unique(), cs=pl.col("case_study").unique())
    .sort("n_cs", descending=True)
)
_no_bt = sorted(set(variant_df["cadence"].unique()) - set(_backtested["cadence"].unique()))
# 显示文字：存在已回测变体的再平衡频率：
# 显示文字：`{', '.join(_no_bt)}` 频率的变体均无登记回测，因此这里缺少较高频一端的对照，不能将其解读为高频表现较弱。
# 显示文字：某一频率若只由单个案例代表，就无法将频率效果与该案例本身拆开。归于这一频率的夏普比率中位数，实际上就是该案例的中位数。
display(
    Markdown(
        "Cadences with backtested variants: "
        + "; ".join(
            f"**{r['cadence']}** ({r['n_cs']} case "
            f"{'study' if r['n_cs'] == 1 else 'studies'}: {', '.join(sorted(r['cs']))})"
            for r in _by_cad.iter_rows(named=True)
        )
        + ". "
        + (
            f"No variant at {', '.join(_no_bt)} cadence has a registered "
            "backtest, so the higher-frequency end of the comparison is absent "
            "rather than weak. "
            if _no_bt
            else ""
        )
        + "Any cadence represented by a single case study cannot be separated "
        "from that case study, and the median Sharpe attributed to it is that "
        "case study's median."
    )
)

# %% [markdown]
# <a id="signal-sharpe-distribution-per-case-study"></a>
#
# ## 各案例的信号夏普比率分布
#
# 每个案例最高的夏普比率无法说明其余扫描配置的表现。从大量候选中选出的最大值按定义落在样本上尾；它深入尾部的程度，取决于尝试了多少配置以及它们有多分散。下面的箱线图展示每个最大值所来自的分布。
#
# 这正是折减夏普比率（Deflated Sharpe Ratio，DSR）要处理的多重检验问题：按最大值背后尝试过的次数对其打折。本篇不另行计算 DSR，而是展示计算时需要参照的分布。图中只包括已登记回测的案例。

# %%
cadence_colors = {
    "15min": "#d62728",
    "8h": "#ff7f0e",
    "daily": "#1f77b4",
    "monthly": "#2ca02c",
}

cs_order = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("case_study")
    .agg(best=pl.col("sharpe").max())
    .sort("best", descending=True)["case_study"]
    .to_list()
)

cs_sharpes = []
cs_labels = []
cs_colors_list = []
for cs_name in cs_order:
    sub = variant_df.filter((pl.col("case_study") == cs_name) & pl.col("sharpe").is_not_null())
    if sub.is_empty():
        continue
    cs_sharpes.append(sub["sharpe"].to_numpy())
    cs_labels.append(cs_name)
    cs_colors_list.append(cadence_colors.get(sub["cadence"][0], "gray"))

fig, ax = plt.subplots(figsize=(12, 6))
bp = ax.boxplot(
    cs_sharpes,
    tick_labels=cs_labels,
    vert=True,
    patch_artist=True,
    medianprops={"color": "black", "linewidth": 1.5},
    flierprops={"markersize": 3, "alpha": 0.3},
)
for patch, color in zip(bp["boxes"], cs_colors_list, strict=False):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.3)
# 显示文字：信号阶段夏普比率
ax.set_ylabel("Signal-stage Sharpe")
# 显示文字：各案例的信号阶段回测结果分布
ax.set_title("Distribution of signal-stage backtests per case study")
ax.tick_params(axis="x", rotation=30)

cs_medians = np.array([np.median(s) for s in cs_sharpes]) if cs_sharpes else np.array([0.0])
all_sharpes = np.concatenate(cs_sharpes) if cs_sharpes else np.array([0.0])
y_lo = float(min(cs_medians.min() - 1.5, np.quantile(all_sharpes, 0.10) - 0.2))
y_hi = float(max(cs_medians.max() + 1.5, np.quantile(all_sharpes, 0.90) + 0.2))
ax.set_ylim(max(y_lo, -5.0), min(y_hi, 4.0))

for i, (label, sharpes) in enumerate(zip(cs_labels, cs_sharpes, strict=False), start=1):
    median = float(np.median(sharpes))
    if median < ax.get_ylim()[0]:
        # 显示文字：中位数 `{median:.1f}`
        ax.annotate(
            f"median {median:.1f}",
            xy=(i, ax.get_ylim()[0]),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#a32222",
            arrowprops={"arrowstyle": "->", "color": "#a32222", "lw": 0.6},
        )

used_cadences = list(dict.fromkeys(cs_colors_list))
color_to_cadence = {v: k for k, v in cadence_colors.items()}
handles = [
    Patch(facecolor=c, alpha=0.6, label=color_to_cadence[c])
    for c in used_cadences
    if c in color_to_cadence
]
if handles:
    ax.legend(handles=handles, loc="upper right", fontsize=8, title="Cadence")
# 显示文字：各案例信号阶段夏普比率的箱线图，每个具有登记回测的案例对应一个箱体，按最佳夏普比率排序，按再平衡频率着色，以零为参考线。
show_with_alt(
    fig,
    "Box plots of signal-stage Sharpe, one box per case study with a registered "
    "backtest, ordered by best Sharpe and coloured by rebalancing cadence, with "
    "a reference line at zero.",
)

# %% tags=["results"]
_spread = (
    _backtested.group_by("case_study")
    .agg(
        n=pl.len(),
        lo=pl.col("sharpe").min(),
        med=pl.col("sharpe").median(),
        hi=pl.col("sharpe").max(),
    )
    .with_columns(width=pl.col("hi") - pl.col("lo"), gap=pl.col("hi") - pl.col("med"))
    .sort("width", descending=True)
)
_wide, _narrow = _spread.row(0, named=True), _spread.row(-1, named=True)
_between = _spread["med"].max() - _spread["med"].min()
_missing = sorted(set(variant_df["case_study"].unique()) - set(_spread["case_study"]))
# 显示文字：`{variant_df['case_study'].n_unique()}` 个案例中，有 `{_spread.height}` 个具有已回测变体
# 显示文字：，而以下案例没有已回测的变体：`{', '.join(_missing)}`
# 显示文字：。跨度最大的是 **`{_wide['case_study']}`**，其 `{_wide['n']}` 个配置的夏普比率从 `{_wide['lo']:+.2f}` 到 `{_wide['hi']:+.2f}`。跨度最小的是 **`{_narrow['case_study']}`**，其 `{_narrow['n']}` 个配置的夏普比率从 `{_narrow['lo']:+.2f}` 到 `{_narrow['hi']:+.2f}`。
#
# 各案例的夏普比率中位数跨度为 `{_between:.2f}`，而跨度最大的案例仅内部配置之间的跨度就达到 `{_wide['width']:.2f}`。就这批案例而言，在一个案例内选择配置的影响大于在案例之间作选择，而配置选择依据的是验证数据。
display(
    Markdown(
        f"{_spread.height} of {variant_df['case_study'].n_unique()} case studies "
        "have backtested variants"
        + (f"; {', '.join(_missing)} have none" if _missing else "")
        + f". Widest spread: **{_wide['case_study']}**, {_wide['lo']:+.2f} to "
        f"{_wide['hi']:+.2f} over {_wide['n']} configurations. Narrowest: "
        f"**{_narrow['case_study']}**, {_narrow['lo']:+.2f} to "
        f"{_narrow['hi']:+.2f} over {_narrow['n']}.\n\n"
        f"The medians span {_between:.2f} Sharpe across case studies, while the "
        f"widest single case study spans {_wide['width']:.2f} on its own. Choosing "
        "a configuration inside one case study is a larger decision than choosing "
        "between these case studies, and it is a decision made on validation data."
    )
)

# %% [markdown]
# <a id="variant-analysis-positive-sharpe-rate"></a>
#
# ## 变体分析：夏普比率为正的比例
#
# 已回测变体中，有多大比例在信号阶段取得正夏普比率？
#
# 分母应是实际回测的变体数。若用全部已登记变体作分母，会把四个完全没有回测过变体的案例报为零百分比。如此一来，“测得正比率占比为零”与“没有测量”会在同一张图上以相同颜色和相同柱高显示，无法辨认。

# %%
variant_stats = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("case_study")
    .agg(
        n_backtested=pl.len(),
        n_positive=(pl.col("sharpe") > 0).sum(),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100).round(1),
        best_sharpe=pl.col("sharpe").max(),
    )
    .join(
        variant_df.group_by("case_study").agg(n_registered=pl.len()),
        on="case_study",
        how="right",
    )
    .sort("pct_positive", descending=True, nulls_last=True)
)

# %% [markdown]
# <a id="positive-sharpe-rate-by-case-study"></a>
#
# ### 各案例中夏普比率为正的比例

# %%
variant_stats

# %%
_plotted = variant_stats.filter(pl.col("pct_positive").is_not_null()).sort(
    "pct_positive", descending=True
)
_unmeasured = variant_stats.filter(pl.col("pct_positive").is_null())

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(_plotted["case_study"].to_list(), _plotted["pct_positive"].to_list())
# 显示文字：已回测变体中信号阶段夏普比率为正的百分比
ax.set_xlabel("% of backtested variants with positive signal-stage Sharpe")
# 显示文字：已回测变体中夏普比率为正的占比
ax.set_title("Share of backtested variants with positive Sharpe")
ax.set_xlim(0, 110)
ax.invert_yaxis()
for i, row in enumerate(_plotted.iter_rows(named=True)):
    ax.text(
        row["pct_positive"] + 1,
        i,
        f"{row['pct_positive']:.0f}% ({row['n_positive']}/{row['n_backtested']})",
        va="center",
        fontsize=9,
    )
if _unmeasured.height:
    # 显示文字：未绘出，因无已回测变体：
    ax.set_xlabel(
        ax.get_xlabel()
        + "\nnot shown, no backtested variants: "
        + ", ".join(_unmeasured["case_study"].to_list())
    )
# 显示文字：各水平条形对应一个有已回测变体的案例，长度表示信号阶段夏普比率为正的百分比，并以正值个数／实际回测数标注。没有已回测变体的案例在轴下列名，避免误绘为零。
show_with_alt(
    fig,
    "Horizontal bars giving, for each case study with backtested variants, the "
    "percentage whose signal-stage Sharpe is positive, annotated with the count "
    "over the number backtested. Case studies with no backtested variants are "
    "named under the axis rather than drawn as zero.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **IC 本身不能直接决定夏普比率。** 二者之间还有交易实施环节，包括入场规则、仓位大小、再平衡频率和成本。只报告 IC 的模型比较仍未回答该交易什么。
# - **IC 领先的模型族和夏普比率领先的模型族未必相同**，在这个注册表中，两者也常常不同。具体次数见上文。可比案例太少，这个计数只能描述这些案例，不足以确立一般规律。
# - **入选配置的夏普比率是样本最大值。** 箱线图展示了各最大值所来自的分布。其中一个案例内部的夏普比率跨度，比各案例夏普比率中位数之间的跨度还大。折减夏普比率根据最大值背后的试验次数对其进行折减。
# - **没有测量与测得零值是两回事。** 原文指出，四个案例登记了预测却没有回测。计算比例时将它们排除，并单独列出名称，以免把它们与实际测量后表现欠佳的案例一同画在零百分比处。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 原文此处记载，九个案例中有五个进入留出期，因此这里的各项计数都只涉及少量案例，均不足以支持普遍性结论。
# - 再平衡频率与案例相互混杂。图中每种频率对应不同的一组市场，无法把频率的影响与案例本身的影响区分开来。
# - 验证期夏普比率是入选配置自身在验证期的数值，也是选中它的依据。将其与留出期夏普比率比较，所得差距反映了筛选带来的乐观偏差，也可能包含真实衰减的影响。这里无法将两者分开。
# - 留出期区间直接取自注册表。本篇沿用生成这些区间时所用的自助抽样方法，没有重新计算区间。
#
# **下一篇**：[`05_portfolio_allocation`](05_portfolio_allocation.ipynb) 比较各案例中的配置器选择，随后 [`06_cost_survival`](06_cost_survival.ipynb) 分析哪些策略在现实成本下仍可存续。
