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
# <a id="signal-evidence-is-the-chosen-signal-trustworthy"></a>
#
# # 信号的证据：选中的信号值得信赖吗？
#
# **Docker 镜像**：`ml4t`
#
# 这里不再全面复述第 11-15 章各模型族的讨论，**只**考察与后续交易决策有关的信号证据：验证期 IC、留出期 IC、稳定性、可复现性标记，以及所选信号是否足够可靠，可以据以交易。
#
# **范围说明**：第 11-15 章的分析笔记本讲解各个模型族
# 揭示了什么。本篇将每个案例选出的信号的验证与留出证据并排比较，考察信号能否经受检验。
#
# **学习目标**：
# - 评估哪些案例有可信的信号证据
# - 对照验证期 IC 与留出期 IC，考察信号的持续性
# - 识别可复现性和稳定性方面的问题
#
# **教材对应内容**：第 20 章第 20.3 节（信号质量与预测不确定性）
#
# **先修内容**：请先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。

# %%
# 中文说明
# 第 20 章信号证据：只考察影响交易决策的证据。
"""Ch20 Signal Evidence — only the signal evidence that matters for trading decisions."""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from IPython.display import Markdown, display

warnings.filterwarnings("ignore")

from utils.paths import get_chapter_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

# 显示名称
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

FAMILY_NAMES = {
    "linear": "Linear",
    "gbm": "GBM",
    "deep_learning": "Deep Learning",
    "tabular_dl": "Tabular DL",
    "latent_factors": "Latent Factors",
}

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据

# %%
ic_df = pl.read_parquet(OUTPUT_DIR / "ic_comparison.parquet")
variant_df = pl.read_parquet(OUTPUT_DIR / "variant_analysis.parquet")
synthesis = json.load((OUTPUT_DIR / "all_synthesis.json").open())

# 显示文字：IC 比较：`{ic_df['case_study'].n_unique()}` 个案例，共 `{len(ic_df)}` 条记录
print(f"IC comparison: {len(ic_df)} entries across {ic_df['case_study'].n_unique()} case studies")
# 显示文字：变体分析：`{variant_df['case_study'].n_unique()}` 个案例，共 `{len(variant_df)}` 个变体
print(
    f"Variant analysis: {len(variant_df)} variants across {variant_df['case_study'].n_unique()} case studies"
)

# %% [markdown]
# <a id="ic-landscape-heatmap"></a>
#
# ## IC 全景热力图
#
# 对不同资产类别而言，哪些模型族能产生最强的信号？
#
# 每个单元格为一个模型族在相应案例主要标签上登记的全部预测的平均信息系数，不含留出集。它对整轮超参数扫描取平均，反映模型族的一般表现。下文使用的 `ic_best` 列，则是在同一轮扫描上取最大值，表示最佳配置能做到多好。两者回答不同的问题，给模型族排出的次序也可能不同。

# %%
# 构建 IC 矩阵：案例 × 模型族
ic_matrix = ic_df.pivot(on="family", index="case_study", values="ic_mean")

# 按平均 IC 对案例排序
case_order = (
    ic_df.group_by("case_study")
    .agg(avg_ic=pl.col("ic_mean").mean())
    .sort("avg_ic", descending=True)["case_study"]
    .to_list()
)

family_order = ["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"]
family_labels = [FAMILY_NAMES.get(f, f) for f in family_order]

# 构建用于热力图的矩阵
matrix_data = []
for cs in case_order:
    row = []
    for fam in family_order:
        val = ic_matrix.filter(pl.col("case_study") == cs).select(fam)
        if len(val) > 0 and val[0, 0] is not None:
            row.append(float(val[0, 0]))
        else:
            row.append(np.nan)
    matrix_data.append(row)

matrix_arr = np.array(matrix_data)

fig, ax = plt.subplots(figsize=(10, 7))
# RdYlGn 是发散色标，必须以零为中点。若交给自动缩放，当整个数据范围为正时，弱正 IC 可能被标红；当范围为负时，负 IC 反而可能被标绿。
ic_extent = float(np.nanmax(np.abs(matrix_arr))) if np.isfinite(matrix_arr).any() else 1.0
im = ax.imshow(matrix_arr, cmap="RdYlGn", aspect="auto", vmin=-ic_extent, vmax=ic_extent)

ax.set_xticks(range(len(family_labels)))
ax.set_xticklabels(family_labels, rotation=45, ha="right")
ax.set_yticks(range(len(case_order)))
ax.set_yticklabels(case_order)

# 标注各单元格
for i in range(len(case_order)):
    for j in range(len(family_order)):
        val = matrix_arr[i, j]
        if not np.isnan(val):
            color = "white" if abs(val) > 0.75 * ic_extent else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9, color=color)

# 显示文字：对该模型族全部预测计算的平均 IC
plt.colorbar(im, ax=ax, label="Mean IC across the family's predictions", shrink=0.8)
# 显示文字：按案例与模型族比较平均 IC
ax.set_title("Mean IC by case study and model family")
# 显示文字：平均信息系数热力图，行表示案例，列表示模型族。每格标出数值，使用以零为中心、从红到绿的色标。空白格表示该案例未运行对应的模型族。
show_with_alt(
    fig,
    "Heatmap of mean information coefficient with case studies as rows and model "
    "families as columns, each cell annotated with its value and coloured on a "
    "red-to-green scale centred on zero. Blank cells are families that case "
    "study did not run.",
)

# %% [markdown]
# <a id="signal-sharpe-heatmap"></a>
#
# ## 信号夏普比率热力图
#
# 上面的 IC 热力图衡量*预测质量*。配套的这张图衡量*信号质量*，即把各模型族的预测转换为仓位后所得夏普比率的中位数。两套排名经常不一致：某个模型族可能平均 IC 领先，信号夏普中位数却没有领先，反过来也可能。这是第 20.3 节将详细研究的 IC 与夏普比率脱节现象的第一个具体例子。

# %%
sharpe_matrix = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("case_study", "family")
    .agg(median_sharpe=pl.col("sharpe").median())
    .pivot(on="family", index="case_study", values="median_sharpe")
)

sharpe_data = []
sharpe_rows = []
for cs in case_order:
    sub = sharpe_matrix.filter(pl.col("case_study") == cs)
    if sub.is_empty():
        continue
    row = []
    for fam in family_order:
        if fam in sub.columns:
            v = sub[fam].item()
            row.append(float(v) if v is not None else np.nan)
        else:
            row.append(np.nan)
    sharpe_data.append(row)
    sharpe_rows.append(cs)

sharpe_arr = np.array(sharpe_data)

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(sharpe_arr, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)

ax.set_xticks(range(len(family_labels)))
ax.set_xticklabels(family_labels, rotation=45, ha="right")
ax.set_yticks(range(len(sharpe_rows)))
ax.set_yticklabels(sharpe_rows)

for i in range(len(sharpe_rows)):
    for j in range(len(family_order)):
        val = sharpe_arr[i, j]
        if not np.isnan(val):
            color = "white" if abs(val) > 1.2 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)

# 显示文字：信号阶段夏普比率中位数
plt.colorbar(im, ax=ax, label="Median signal-stage Sharpe", shrink=0.8)
# 显示文字：按案例和模型族汇总的信号阶段夏普比率中位数
ax.set_title("Median signal-stage Sharpe by case study and model family")
# 显示文字：信号阶段夏普比率中位数热力图，行表示案例，列表示模型族，各格内标出数值。色标以零为中心，从 -2 的红色过渡到 +2 的绿色。
show_with_alt(
    fig,
    "Heatmap of the median signal-stage Sharpe with case studies as rows and "
    "model families as columns, annotated per cell and coloured red to green on "
    "a scale from -2 to +2 centred on zero.",
)

# %% [markdown]
# 结合两张热力图，可以区分两种性质。用预测构建的多空组合的夏普比率反映其排序质量，IC 反映平均预测质量。一个模型族可能平均预测较准确，却对两端资产的排序很差，反过来也可能。
#
# 模型族内部的离散程度与其中心水平同样重要。若最佳配置的表现远高于本族中位数，说明相当一部分表现依赖具体配置的选择，而这一选择是在验证数据上作出的。

# %% tags=["results"]
_sp = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("family")
    .agg(
        median_sharpe=pl.col("sharpe").median(),
        max_sharpe=pl.col("sharpe").max(),
        n=pl.len(),
    )
    .with_columns(spread=pl.col("max_sharpe") - pl.col("median_sharpe"))
    .sort("spread", descending=True)
)
_w = _sp.row(0, named=True)
_agree = (
    ic_df.filter(pl.col("ic_mean").is_not_null())
    .sort("ic_mean", descending=True)
    .group_by("case_study")
    .first()
    .join(
        variant_df.filter(pl.col("sharpe").is_not_null())
        .group_by("case_study", "family")
        .agg(median_sharpe=pl.col("sharpe").median())
        .sort("median_sharpe", descending=True)
        .group_by("case_study")
        .first()
        .select("case_study", sharpe_leader="family"),
        on="case_study",
        how="inner",
    )
)
_same = _agree.filter(pl.col("family") == pl.col("sharpe_leader")).height
# 显示文字：族内差距最大的是 **`{FAMILY_NAMES.get(_w['family'], _w['family'])}`**：`{_w['n']}` 个配置中的最佳夏普比率为 `{_w['max_sharpe']:.2f}`，中位数为 `{_w['median_sharpe']:.2f}`，相差 `{_w['spread']:.2f}`。在两项指标均有记录的 `{_agree.height}` 个案例中，平均 IC 最高的模型族同时也取得最高信号夏普中位数的有 `{_same}` 个。两项排名互相关联，却衡量不同的东西，第 20.3 节将讨论其中的脱节。
display(
    Markdown(
        f"Widest within-family spread: **{FAMILY_NAMES.get(_w['family'], _w['family'])}**, "
        f"whose best of {_w['n']} configurations reaches Sharpe "
        f"{_w['max_sharpe']:.2f} against a median of {_w['median_sharpe']:.2f}, "
        f"a gap of {_w['spread']:.2f}. Across the {_agree.height} case studies "
        "where both measurements exist, the family with the highest mean IC is "
        f"also the family with the highest median signal Sharpe in {_same} of "
        "them. The two rankings are related but not the same measurement, which "
        "is the disconnect Section 20.3 takes up."
    )
)

# %% [markdown]
# <a id="model-family-comparison"></a>
#
# ## 模型族比较
#
# 哪个模型族最能在不同资产类别中保持良好表现？

# %%
family_stats = (
    ic_df.group_by("family")
    .agg(
        n_studies=pl.col("case_study").n_unique(),
        mean_ic=pl.col("ic_mean").mean(),
        median_ic=pl.col("ic_mean").median(),
        std_ic=pl.col("ic_mean").std(),
        max_ic=pl.col("ic_mean").max(),
        min_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("mean_ic", descending=True)
)

# %% [markdown]
# <a id="model-family-summary"></a>
#
# ### 模型族汇总

# %%
family_stats

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 箱线图
ic_pandas = ic_df.to_pandas()
ic_pandas["family_label"] = ic_pandas["family"].map(FAMILY_NAMES)
sns.boxplot(
    data=ic_pandas,
    x="family_label",
    y="ic_mean",
    ax=axes[0],
    order=[FAMILY_NAMES[f] for f in family_order if f in ic_pandas["family"].values],
)
axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
axes[0].set_xlabel("")
# 显示文字：平均 IC
axes[0].set_ylabel("Mean IC")
# 显示文字：不同模型族的 IC 分布
axes[0].set_title("IC Distribution by Model Family")
axes[0].tick_params(axis="x", rotation=30)

# 条形图：正 IC 的数量
pos_counts = family_stats.with_columns(
    pct_positive=(pl.col("n_positive") / pl.col("n_studies") * 100).round(0),
)
fam_labels = [FAMILY_NAMES.get(f, f) for f in pos_counts["family"].to_list()]
axes[1].barh(fam_labels, pos_counts["pct_positive"].to_list())
# 显示文字：平均 IC 为正的案例占比（%）
axes[1].set_xlabel("% Case Studies with Positive IC")
# 显示文字：不同资产类别上的模型可靠性
axes[1].set_title("Model Reliability Across Asset Classes")
axes[1].set_xlim(0, 100)
for i, v in enumerate(pos_counts["pct_positive"].to_list()):
    axes[1].text(v + 1, i, f"{v:.0f}%", va="center")

# 显示文字：左图为各模型族在不同案例中的平均 IC 箱线图，以零为参考线。右图的水平条形表示，对于每个模型族，在它运行过的案例中有多大比例的平均 IC 为正。
show_with_alt(
    fig,
    "Left: box plots of mean IC per model family across case studies, with a "
    "reference line at zero. Right: horizontal bars giving, for each family, the "
    "percentage of the case studies it ran on where its mean IC was positive.",
)

# %% [markdown]
# <a id="ic-by-asset-class-characteristics"></a>
#
# ## 资产类别特征与 IC
#
# 投资范围规模、频率或成本环境能否预测 IC？

# %% [markdown]
# 下面的 `best_ic` 取自 `ic_comparison.parquet`，没有从 `all_synthesis.json` 的 models 区块读取。那个区块用 `ic_mean` 这一键名存储各模型族的最大值，若在此直接使用，就会把最大值画在与上方平均 IC 热力图相同的轴标签下。Parquet 文件把两者分开存放：`ic_mean` 是模型族平均值，`ic_best` 是模型族最大值。

# %%
_best_ic = (
    ic_df.filter(pl.col("ic_best").is_not_null())
    .group_by("case_study")
    .agg(best_ic=pl.col("ic_best").max())
)
meta_df = (
    pl.DataFrame(
        [
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "universe_size": data["meta"]["universe_size"],
                "frequency": data["meta"]["frequency"],
                "cost_bps": data["meta"]["cost_bps"],
                "n_families": len(data["pipeline_summary"]["models"]),
            }
            for cs, data in synthesis.items()
        ]
    )
    # 内连接会删除没有登记 IC 的案例，避免凭空给它们赋零再画入图中。
    .join(_best_ic, on="case_study", how="inner")
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# IC 与投资范围大小
meta_pd = meta_df.to_pandas()
axes[0].scatter(meta_pd["universe_size"], meta_pd["best_ic"], s=80)
for _, row in meta_pd.iterrows():
    axes[0].annotate(
        row["case_study"],
        (row["universe_size"], row["best_ic"]),
        fontsize=7,
        ha="center",
        va="bottom",
    )
# 显示文字：投资范围大小（工具数）
axes[0].set_xlabel("Universe Size (instruments)")
# 显示文字：最佳 IC
axes[0].set_ylabel("Best IC")
# 显示文字：信号质量与投资范围大小
axes[0].set_title("Signal Quality vs Universe Size")
axes[0].set_xscale("log")

# IC 与成本
axes[1].scatter(meta_pd["cost_bps"], meta_pd["best_ic"], s=80)
for _, row in meta_pd.iterrows():
    axes[1].annotate(
        row["case_study"], (row["cost_bps"], row["best_ic"]), fontsize=7, ha="center", va="bottom"
    )
# 显示文字：每条交易腿的成本（基点）
axes[1].set_xlabel("Transaction Cost (bps per leg)")
axes[1].set_ylabel("Best IC")
# 显示文字：信号质量与交易成本
axes[1].set_title("Signal Quality vs Transaction Costs")

# 显示文字：两幅散点图，每个点代表一个案例并标注名称。一幅比较最佳 IC 与按对数刻度展示的投资范围大小，另一幅比较最佳 IC 与假设的每条交易腿成本（以基点计）。
show_with_alt(
    fig,
    "Two scatter panels, each point a case study labelled by name: best IC "
    "against universe size on a log axis, and best IC against the assumed "
    "per-leg transaction cost in basis points.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 各案例中哪个模型族领先，取决于当前注册表，因此下文直接计算领先者，不把排名写成模型族的固定属性。重新运行后仍然成立的有两项结构性结论：没有一个模型族在所有案例中都领先，按投资范围规模排列案例也得不到它们按 IC 高低的排序。

# %% tags=["results"]
_leaders = (
    ic_df.filter(pl.col("ic_mean").is_not_null())
    .sort("ic_mean", descending=True)
    .group_by("case_study")
    .first()
    .select("case_study", "family", "ic_mean")
    .sort("ic_mean", descending=True)
)
_lead_counts = _leaders.group_by("family").len().sort("len", descending=True).rows(named=True)
_fam = family_stats.row(0, named=True)
_hi, _lo = _leaders.row(0, named=True), _leaders.row(-1, named=True)
# 显示文字：**各案例的最高平均 IC** 介于 `{_lo['ic_mean']:.4f}`（`{_lo['case_study']}`，`{FAMILY_NAMES.get(_lo['family'], _lo['family'])}`）和 `{_hi['ic_mean']:.4f}`（`{_hi['case_study']}`，`{FAMILY_NAMES.get(_hi['family'], _hi['family'])}`）之间。
#
# **领先的模型族及其领先次数**：
# 显示文字：总计 `{_leaders.height}` 个案例。没有模型族处处领先。
#
# **模型族平均表现最佳者**：`{FAMILY_NAMES.get(_fam['family'], _fam['family'])}`。在运行过的 `{_fam['n_studies']}` 个案例中，平均 IC 为 `{_fam['mean_ic']:.4f}`，其中 `{_fam['n_positive']}` 个为正。
display(
    Markdown(
        f"**Highest mean IC per case study** ranges from {_lo['ic_mean']:.4f} "
        f"({_lo['case_study']}, {FAMILY_NAMES.get(_lo['family'], _lo['family'])}) "
        f"to {_hi['ic_mean']:.4f} ({_hi['case_study']}, "
        f"{FAMILY_NAMES.get(_hi['family'], _hi['family'])}).\n\n"
        "**Which family leads, and how often**: "
        + ", ".join(
            f"{FAMILY_NAMES.get(r['family'], r['family'])} {r['len']}" for r in _lead_counts
        )
        + f" of {_leaders.height}. No family leads everywhere.\n\n"
        f"**Best family average**: {FAMILY_NAMES.get(_fam['family'], _fam['family'])}, "
        f"mean IC {_fam['mean_ic']:.4f} over the {_fam['n_studies']} case studies "
        f"it ran on, positive on {_fam['n_positive']} of them."
    )
)

# %% [markdown]
# IC 与投资范围规模的散点图看不出明确的排序：范围最大的案例并非 IC 最高，范围最小的案例也并非最低。即便确有这种关系，九个点也不足以确证。此图用于说明这个明显的混杂因素没有主导观察到的差距，不能将其影响完全排除。案例之间还存在标签期限、可用特征，以及市场摩擦消耗可预测变动的程度等差异，这些是 §04 接下来要讨论的内容。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 此处所有 IC 都在验证折上测得。从筛选过程看，它们属于样本内数值，因为选择配置时已经观察过这些结果。应通过 §01 的留出集比较考察这种筛选的代价。
# - 每个模型族的均值对其实际扫描过的配置求平均，不同模型族与案例的配置数可相差一个数量级。扫描 28 个配置与扫描 150 个配置，样本均值的精度不能视为相同，两者也都没有附上区间估计。
# - 案例没有运行某个模型族时，图中就没有该项结果。空白应理解为未尝试，不能直接判作尝试后失败；热力图本身也不另行标示这两种情形。
#
# **下一篇**：[`04_signal_to_strategy`](04_signal_to_strategy.ipynb) 将探讨
# IC 与夏普比率之间的差距。
