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
# <a id="portfolio-allocation-across-the-case-studies"></a>
#
# # 跨案例比较投资组合配置
#
# **Docker 镜像**：`ml4t`
#
# 上一篇追踪了从信号到策略的过程，这里单独考察配置环节。将相同的预测交给等权、波动率倒数、均值－方差优化、风险平价、信号评分加权等配置器，比较所得夏普比率之间的差距，衡量信号固定后，配置器本身还有多少增加或减损价值的空间。
#
# 案例须有可供固定的信号才能参与，即能解析出主线预测，而且在配置阶段有对应回测。符合条件的案例数取决于当前注册表，所以由下文运行时报告。
#
# **学习目标**：
# - 跨资产类别与交易频率比较配置器表现
# - 识别哪些情形下配置能放大信号作用，哪些情形下信号太弱、改变配置也无济于事
# - 考察每个案例中最佳与最差配置器的表现差距
#
# **教材对应内容**：第 20 章第 20.5 节（跨案例比较投资组合配置）
#
# **先修内容**：请先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。
# 每个案例的注册表必须含有第 17 章配置阶段的回测。

# %%
# 中文说明
# 第 20 章投资组合配置：固定主线预测后比较 8 个案例的配置器。
#
# 表 20.6 和图 20.14 采用如下口径：对每个案例，固定验证期夏普比率最高的信号载体，再只比较配置阶段的各个配置器。这样最佳减最差的差距才衡量配置器自身的贡献。风险叠加属于后续环节，见 §20.7。这与图注“固定排名第一的信号”，以及 ``case_studies.utils.strategy_analysis.build_all_synthesis`` 中锁定主线预测的逻辑一致。
"""Ch20 Portfolio Allocation — spine-pinned allocator comparison across 8 case studies.

The Table 20.6 / Figure 20.14 semantics are: hold the highest-validation-Sharpe
signal carrier fixed per case study, then compare allocators at the allocation
stage only, so the best-minus-worst spread measures what the allocator alone
contributes (risk overlays are a downstream layer covered in §20.7). This
matches the caption "rank-1 signal held fixed" and the spine-pinning logic in
``case_studies.utils.strategy_analysis.build_all_synthesis``.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    SHORT_NAMES,
    extract_allocator,
    is_unallocated,
    load_chapter_backtests,
)
from utils.paths import get_chapter_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
# 0 = all
MAX_CASE_STUDIES = 0

# %%
CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS


def extract_top_k(spec_json: str) -> int:
    # 中文说明
    # 从回测规格中提取 top_k。
    """Extract top_k from backtest spec."""
    spec = json.loads(spec_json)
    return spec.get("allocation", {}).get("top_k", 0) or spec.get("signal", {}).get("top_k", 0)


# %% [markdown]
# <a id="load-allocation-results-from-registry"></a>
#
# ## 从注册表载入配置结果
#
# 第 17 章固定信号，比较等权、波动率倒数、均值－方差优化、风险平价、评分加权及 HRP 等配置方法。这里加载 `stage: "allocation"` 阶段的运行，仅保留每个案例的主线 prediction_hash，因此比较的含义是“在验证期夏普比率最高的信号配置内部寻找最佳配置器”。
#
# 所选配置文件缺少某个案例，属于错误：`01_aggregate_synthesis` 会为遍历到的每个案例写入一行，因此若相应键缺失，说明文件已过时。若案例存在而主线值为*空*，含义不同：该注册表没有可供解析主线的回测。此时应明确列名并排除。早期检查仅确认键存在，导致空值通过，随后在筛选时悄然消失，而这正是检查本想避免的情况。
#
# 后文用投资范围大小决定气泡面积，数据来自 `overview.parquet`。此前在笔记本中手写的字典，其九条记录已全部偏离随项目提供的数据，例如 etfs 记为 64，实际为 100；sp500_options 为 480 对 627；us_equities_panel 为 311 对 3199。

# %% [markdown]
# 从 `01_aggregate_synthesis` 写出的综合筛选结果中读取每个案例的主线预测哈希。`backtest_comparison.parquet` 是第 20 章的标准结果文件，为各案例分别登记一个主线预测哈希。

# %%
_spine_df = pl.read_parquet(get_chapter_dir(20) / "output" / "backtest_comparison.parquet").select(
    "case_study_id", "spine_prediction_hash"
)
SPINE_BY_CS = dict(
    zip(
        _spine_df["case_study_id"].to_list(),
        _spine_df["spine_prediction_hash"].to_list(),
        strict=False,
    )
)

_missing_spine = [cs for cs in CS_LIST if cs not in SPINE_BY_CS]
if _missing_spine:
    msg = (
        f"No spine_prediction_hash in backtest_comparison.parquet for: "
        f"{_missing_spine}. Re-run 01_aggregate_synthesis to refresh the spine hashes."
    )
    raise RuntimeError(msg)

NO_SPINE = sorted(cs for cs in CS_LIST if SPINE_BY_CS.get(cs) is None)
if NO_SPINE:
    # 显示文字：无法解析主线，故排除在配置器比较之外：`{NO_SPINE}`
    print(f"No resolved spine, excluded from the allocator comparison: {NO_SPINE}")

# %% [markdown]
# 本节单独考察配置层：固定信号，只改变配置方法，只载入配置阶段的结果。跟踪止损等第 19 章风险规则属于后续环节。如果将相关夏普比率纳入，就会把风控完成的工作归功于配置器，违背本节想衡量的目标。基于同样原因，表 20.6 中“跨再平衡与前 K 名变体取最大值”也只在配置阶段的变体中进行。

# %%
combined_raw = load_chapter_backtests(
    "ch17",
    case_studies=CS_LIST,
    metrics=[
        "sharpe",
        "sortino",
        "total_return",
        "max_drawdown",
        "cagr",
        "volatility",
        "num_trades",
        "win_rate",
    ],
)

if combined_raw.is_empty():
    msg = "No allocation-stage backtest results found across case studies"
    raise RuntimeError(msg)

# 各案例固定在其主线 prediction_hash。
spine_filter = pl.struct(["case_study", "prediction_hash"]).map_elements(
    lambda row: row["prediction_hash"] == SPINE_BY_CS.get(row["case_study"]),
    return_dtype=pl.Boolean,
)
combined = combined_raw.filter(spine_filter)

# 从 spec_json 提取配置方法与 top_k
comparison = (
    combined.with_columns(
        allocator=pl.col("spec_json").map_elements(extract_allocator, return_dtype=pl.Utf8),
        top_k=pl.col("spec_json").map_elements(extract_top_k, return_dtype=pl.Int64),
    )
    .filter(
        pl.col("allocator").is_in(
            [
                "equal_weight",
                "inverse_vol",
                "score_weighted",
                "mvo_ledoit_wolf",
                "risk_parity",
                "hrp",
                "conformal_weighted",
            ]
        )
    )
    .select(
        "case_study",
        pl.col("case_study").replace(SHORT_NAMES).alias("display_name"),
        "label",
        "allocator",
        "top_k",
        "sharpe",
        "sortino",
        "total_return",
        "max_drawdown",
        "cagr",
        "volatility",
        "num_trades",
    )
)

# 对每个（case_study、配置器）组合压缩至一行：保留再平衡、top_k、风控等配置中夏普比率最高的一项。表 20.6 的数值为主线信号下“对该配置器最有利”的结果。
#
# 无夏普比率的回测应直接排除，因为缺少测量值并不表示表现更差。在未另作设置时，Polars 的 `descending=True` 会将空值排在最前，因此再用 `keep="first"`，下方各表反会取到没有数值的记录。每次排序还对未被此筛选覆盖的列指定 `nulls_last=True`，再次明确空值的处理方式。
comparison = comparison.filter(pl.col("sharpe").is_not_null())
comparison = comparison.sort("sharpe", descending=True, nulls_last=True).unique(
    subset=["case_study", "allocator"], keep="first"
)

n_cs = comparison["case_study"].n_unique()
# 显示文字：配置器 × 案例（固定主线）：`{n_cs}` 个案例，共 `{len(comparison)}` 行
print(
    f"Allocators × case studies (spine-pinned): {len(comparison)} rows across {n_cs} case studies"
)
comparison.head(10)

# %% [markdown]
# <a id="highest-sharpe-allocator-by-case-study"></a>
#
# ## 各案例夏普比率最高的配置器
#
# 对每个数据集，哪种配置方法取得最高夏普比率？

# %%
best_per_cs = (
    comparison.sort("sharpe", descending=True, nulls_last=True)
    .unique(subset=["case_study"], keep="first")
    .select(
        "display_name",
        "label",
        "allocator",
        "top_k",
        "sharpe",
        "sortino",
        "total_return",
        "max_drawdown",
    )
    .sort("sharpe", descending=True, nulls_last=True)
)
# 显示文字：各案例最佳配置器（按夏普比率排序）：
print("Best allocator per case study (sorted by Sharpe):\n")
best_per_cs

# %% [markdown]
# <a id="sharpe-by-allocator-bar-chart"></a>
#
# ## 不同配置器的夏普比率（条形图）
#
# 直观比较各案例最佳配置器所达到的夏普比率。

# %%
best_data = best_per_cs.to_pandas()

fig, ax = plt.subplots(figsize=(10, 5))
colors_map = {}
color_cycle = plt.cm.Set2.colors
for i, alloc in enumerate(best_data["allocator"].unique()):
    colors_map[alloc] = color_cycle[i % len(color_cycle)]

bars = ax.barh(
    best_data["display_name"],
    best_data["sharpe"],
    color=[colors_map.get(a, "steelblue") for a in best_data["allocator"]],
)
# 显示文字：夏普比率
ax.set_xlabel("Sharpe Ratio")
# 显示文字：各案例最佳配置器的夏普比率
ax.set_title("Best Allocator Sharpe by Case Study")
ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)

for bar, alloc in zip(bars, best_data["allocator"], strict=False):
    x_pos = bar.get_width()
    ax.text(
        x_pos + 0.05 if x_pos >= 0 else x_pos - 0.05,
        bar.get_y() + bar.get_height() / 2,
        alloc.replace("_", " "),
        va="center",
        ha="left" if x_pos >= 0 else "right",
        fontsize=8,
    )

# 显示文字：条形图展示各案例由任一配置器取得的最高夏普比率，按该比率排序，零为参考线。
show_with_alt(
    fig,
    "Bar chart of the highest Sharpe reached by any allocator in each case "
    "study, ordered by that Sharpe, with a reference line at zero.",
)

# %% [markdown]
# **读图方法**：每个案例对应一根水平条形，长度为该案例
# 最佳配置器的夏普比率，标签和颜色表明是哪种配置器。条形按夏普比率排序，设有零参考线。每根条形本身已对各配置器取最大值，因此这幅图比较案例之间的表现，无法说明某个案例内选择配置器究竟带来多少差异。下方热力图列出各案例的所有配置器，适合进行这种对比。

# %% [markdown]
# <a id="equal-weight-baseline-vs-best-allocator"></a>
#
# ## 等权基准与最佳配置器
#
# 相对最简单的基准，选择配置方法能带来多少改善？
#
# 基准来自**信号**阶段，并非读取某个 `equal_weight` 配置器的结果。`equal_weight` 已从所有案例的配置器菜单移除，因为等权本身就是基准，若将它列为备选，就会重跑一次基准再把它当成自身的竞争者（`reference/CASE_STUDY_PIPELINE.md` 第 4 节）。于 2026-09-18 核查时，九个注册表在 `stage='allocation'` 阶段均有零行 `equal_weight`。原来使用的筛选条件因此一个结果也匹配不到，所有案例的 `ew_sharpe`、`sharpe_diff` 和 `pct_improvement` 都为空，该节没有报告任何数值。在同一主线预测上，不另做配置工作的结果已在前一阶段登记，由 `is_unallocated` 选取。

# %%
_signal_spine = load_chapter_backtests("ch16", case_studies=CS_LIST, metrics=["sharpe"]).filter(
    spine_filter
)
ew_sharpes = (
    _signal_spine.filter(
        pl.col("sharpe").is_not_null()
        & pl.col("spec_json").map_elements(is_unallocated, return_dtype=pl.Boolean)
    )
    .group_by("case_study")
    .agg(ew_sharpe=pl.col("sharpe").max())
)

best_sharpes = (
    comparison.sort("sharpe", descending=True, nulls_last=True)
    .unique(subset=["case_study"], keep="first")
    .select("case_study", best_sharpe=pl.col("sharpe"), best_allocator=pl.col("allocator"))
)

improvement = (
    best_sharpes.join(ew_sharpes, on="case_study", how="left")
    .with_columns(
        display_name=pl.col("case_study").replace(SHORT_NAMES),
        sharpe_diff=pl.col("best_sharpe") - pl.col("ew_sharpe"),
    )
    .with_columns(
        # 没有等权运行可供比较时保留空值。记为零表示“测得配置器没有带来变化”，而缺少基准意味着没有测量。
        pct_improvement=pl.when(pl.col("ew_sharpe").abs() > 0.001)
        .then((pl.col("sharpe_diff") / pl.col("ew_sharpe").abs()) * 100)
        .otherwise(None),
    )
    .sort("sharpe_diff", descending=True)
)
# 显示文字：最佳配置器相对等权的夏普比率改善：
print("Sharpe improvement from equal-weight to best allocator:\n")
improvement.select(
    "display_name", "ew_sharpe", "best_sharpe", "best_allocator", "sharpe_diff", "pct_improvement"
)

# %% tags=["results"]
_with_ew = improvement.filter(pl.col("ew_sharpe").is_not_null())
_without = improvement.filter(pl.col("ew_sharpe").is_null())
# 显示文字：本比较的 `{improvement.height}` 个案例中，有 `{_with_ew.height}` 个在主线预测上具有信号阶段的等权基准，因此只有这些案例能与之比较
# 显示文字：。其余案例（`{', '.join(_without['display_name'].to_list())}`）虽有夏普比率最高的配置器，但没有基准可作对照，所以留空，避免误记为改善为零
# 显示文字：在这些案例中，夏普比率最高的配置器均为等权本身，没有备选方法改善了基准。
# 显示文字：可供比较的案例中，夏普比率变化介于 `{_with_ew['sharpe_diff'].min():+.3f}` 和 `{_with_ew['sharpe_diff'].max():+.3f}` 之间。
display(
    Markdown(
        f"{_with_ew.height} of {improvement.height} case studies in this "
        "comparison carry a signal-stage equal-weight baseline on the spine "
        "prediction, so only those can be measured against it"
        + (
            f". The rest ({', '.join(_without['display_name'].to_list())}) have "
            "a highest-Sharpe allocator but nothing to compare it with, and are "
            "left blank rather than credited with a zero improvement"
            if _without.height
            else ""
        )
        + "."
        + (
            (
                " In every one of them the highest-Sharpe allocator is equal "
                "weight itself, so no alternative improved on the baseline."
                if (_with_ew["sharpe_diff"].abs() < 1e-9).all()
                else f" Where the comparison can be made, the change ranges from "
                f"{_with_ew['sharpe_diff'].min():+.3f} to "
                f"{_with_ew['sharpe_diff'].max():+.3f} Sharpe."
            )
            if _with_ew.height
            else ""
        )
    )
)

# %% [markdown]
# <a id="allocator-performance-heatmap"></a>
#
# ## 配置器表现热力图
#
# 展示各案例实际使用了哪些配置器，以及它们的相对表现。

# %%
# 找出最常见的配置器
alloc_counts = comparison.group_by("allocator").agg(n=pl.len()).sort("n", descending=True)
common_allocators = alloc_counts.head(5)["allocator"].to_list()

heatmap_data = (
    comparison.filter(pl.col("allocator").is_in(common_allocators))
    .group_by("display_name", "allocator")
    .agg(sharpe=pl.col("sharpe").max())
    .pivot(on="allocator", index="display_name", values="sharpe")
)

cs_names = heatmap_data["display_name"].to_list()
alloc_cols = [c for c in heatmap_data.columns if c != "display_name"]
data_matrix = heatmap_data.select(alloc_cols).to_numpy()
mask = np.isnan(data_matrix)

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(
    np.where(mask, 0, data_matrix),
    cmap="RdYlGn",
    aspect="auto",
    vmin=-1,
    vmax=1,
)

for i in range(len(cs_names)):
    for j in range(len(alloc_cols)):
        val = data_matrix[i, j]
        if not np.isnan(val):
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)
        else:
            ax.text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=8)

ax.set_xticks(range(len(alloc_cols)))
ax.set_xticklabels([a.replace("_", " ").title() for a in alloc_cols], rotation=30, ha="right")
ax.set_yticks(range(len(cs_names)))
ax.set_yticklabels(cs_names)
# 显示文字：不同案例中各配置器的夏普比率
ax.set_title("Allocator Sharpe Ratios Across Case Studies")
# 显示文字：夏普比率
fig.colorbar(im, ax=ax, label="Sharpe Ratio", shrink=0.8)
# 显示文字：热力图每行一个案例，每列一种配置器。单元格标注该组合的夏普比率，色标在负一至正一之间从红变绿。未测试的组合标为 N/A。
show_with_alt(
    fig,
    "Heatmap with one row per case study and one column per allocator, each cell "
    "annotated with that pair's Sharpe and coloured red through green over the "
    "range minus one to one, with untested pairs marked N/A.",
)

# %% [markdown]
# **读图方法**：每行一个案例，每列一种配置器，颜色表示
# 夏普比率。缺失格（N/A）代表未在该数据集测试此方法，例如仅做多、禁止卖空等策略约束会排除某些方法。它与夏普比率接近零的有效观测含义不同。横向看一行，判断更换配置器对该案例影响多大；纵向看一列，考察同一配置器在各市场表现是否一致。

# %% [markdown]
# <a id="signal-strength-vs-allocation-impact"></a>
#
# ## 信号强度与配置的影响
#
# 基础信号较强时，选择配置方法是否更重要？这里比较各案例中最佳与最差配置器的夏普比率之差。

# %%
spread_df = (
    comparison.group_by("case_study")
    .agg(
        display_name=pl.col("display_name").first(),
        best_sharpe=pl.col("sharpe").max(),
        worst_sharpe=pl.col("sharpe").min(),
        n_allocators=pl.col("allocator").n_unique(),
    )
    .with_columns(spread=pl.col("best_sharpe") - pl.col("worst_sharpe"))
    .sort("spread", descending=True)
)
# 显示文字：各案例的配置器夏普比率跨度（最佳 − 最差）：
print("Allocator Sharpe spread (best - worst) per case study:\n")
spread_df.select("display_name", "best_sharpe", "worst_sharpe", "spread", "n_allocators")

# %% [markdown]
# **解读**：最高与最低夏普比率之差，最直接地反映了
# 对配置方法的敏感性。跨度大意味着投资组合构建对该数据集很关键；跨度小则表明，相比具体方法，上游信号质量更能主导结果。

# %% [markdown]
# <a id="summary-statistics"></a>
#
# ## 汇总统计量

# %%
positive = spread_df.filter(pl.col("best_sharpe") > 0).height
total = spread_df.height

# 显示文字：=== 跨数据集配置汇总 === 已加载案例：`{n_cs}` 个；配置器组合：`{len(comparison)}` 个
#
# --- 信号质量 ---
print(f"""
=== Cross-Dataset Allocation Summary ===
Case studies loaded:    {n_cs}
Total allocator combos: {len(comparison)}

--- Signal Quality ---""")

for row in spread_df.iter_rows(named=True):
    cs = row["display_name"]
    best = row["best_sharpe"]
    spread = row["spread"]
    # 显示文字：`{cs:20s}`  最佳夏普比率：`{best:+.2f}`  跨度：`{spread:.3f}`
    print(f"  {cs:20s}  Best SR: {best:+.2f}  Spread: {spread:.3f}")

# 显示文字：--- 主要发现 ---
print("\n--- Key Findings ---")
# 显示文字：- `{total}` 个案例中，有 `{positive}` 个的最佳夏普比率为正
print(f"- Positive best Sharpe in {positive}/{total} case studies")
if spread_df.height > 0:
    widest = spread_df.row(0, named=True)
    tightest = spread_df.sort("spread").row(0, named=True)
    # 显示文字：- 对配置最敏感：`{widest['display_name']}`（跨度=`{widest['spread']:.3f}`）
    print(
        f"- Largest allocation sensitivity: {widest['display_name']} (spread={widest['spread']:.3f})"
    )
    # 显示文字：- 对配置最不敏感：`{tightest['display_name']}`（跨度=`{tightest['spread']:.3f}`）
    print(
        f"- Smallest allocation sensitivity: {tightest['display_name']} "
        f"(spread={tightest['spread']:.3f})"
    )
# 显示文字：- 没有一种配置器在每个案例中都取得最高夏普比率
print("- No single allocator has the highest Sharpe in every case study")

# %% [markdown]
# <a id="uplift-breadth-is-allocation-improvement-broad-or-narrow"></a>
#
# ## 改善的覆盖面：配置改进是广泛还是集中？
#
# 实务上需要判断，改善来自某一个碰巧成功的组合，还是大多数配置器均优于基准。如果只有一个配置器有帮助，这种狭窄的改善通常不如多数配置器均有提升可靠。

# %%
breadth_rows = []
_EW_BY_CS = dict(zip(ew_sharpes["case_study"], ew_sharpes["ew_sharpe"], strict=True))
for cs_id in comparison["case_study"].unique().sort().to_list():
    # 和上文一样，基准来自 `ew_sharpes`（信号阶段）。没有案例将 `equal_weight` 作为配置器运行；若直接从 `comparison` 读取，会跳过所有案例，使改善覆盖面表完全为空。
    ew_sr = _EW_BY_CS.get(cs_id)
    if ew_sr is None:
        continue
    non_ew = comparison.filter(pl.col("case_study") == cs_id)
    if non_ew.is_empty():
        continue
    n_better = non_ew.filter(pl.col("sharpe") > ew_sr).height
    n_total = non_ew.height
    breadth_rows.append(
        {
            "case_study": cs_id,
            "display_name": SHORT_NAMES.get(cs_id, cs_id),
            "ew_sharpe": round(ew_sr, 3),
            "n_allocators_tested": n_total,
            "n_beat_ew": n_better,
            "pct_beat_ew": round(100 * n_better / n_total, 0) if n_total > 0 else 0,
            # 原先将零改善也归到“狭窄”类，把“仅一两个配置器超过基准”与“一个都没有”标成了同一结果。
            "breadth": "none"
            if n_better == 0
            else "broad"
            if n_better / max(n_total, 1) > 0.5
            else "moderate"
            if n_better / max(n_total, 1) > 0.25
            else "narrow",
        }
    )

breadth = (
    pl.DataFrame(breadth_rows).sort("pct_beat_ew", descending=True)
    if breadth_rows
    else pl.DataFrame()
)

# %%
if not breadth.is_empty():
    # 显示文字：=== 配置改善的覆盖面 ===
    print("=== Allocation Uplift Breadth ===")
    print(
        breadth.select(
            "display_name",
            "ew_sharpe",
            "n_beat_ew",
            "n_allocators_tested",
            "pct_beat_ew",
            "breadth",
        )
    )

    for _label in ("broad", "moderate", "narrow", "none"):
        _n = breadth.filter(pl.col("breadth") == _label).height
        if _n:
            print(f"\n{_label} uplift: {_n}/{breadth.height}")
    _n_compared = comparison["case_study"].n_unique()
    if breadth.height < _n_compared:
        _dropped = sorted(set(comparison["case_study"].unique()) - set(breadth["case_study"]))
        # 显示文字：因没有等权运行可供比较而排除（`{_n_compared}` 个中的 `{len(_dropped)}` 个）：
        print(
            f"\nExcluded for having no equal-weight run to compare against "
            f"({len(_dropped)} of {_n_compared}): "
            + ", ".join(SHORT_NAMES.get(c, c) for c in _dropped)
        )
else:
    # 显示文字：没有案例同时具备等权运行和可对照的备选配置。
    print("No case study has both an equal-weight run and an alternative to compare it with.")

# %% [markdown]
# **解读**：“广泛”表示大多数非等权配置器均能超过
# 等权基准，所以改善不依赖选中了哪一种方法。“狭窄”表示只有一两个超过基准，改善取决于具体选择。“无”则表示没有任何备选方法超过等权，这又是另一种结果。对第 20 章的判断而言，广泛改善更有可能反映真实改进；狭窄改善可能来自选择偏差。

# %% [markdown]
# <a id="when-does-allocation-optimization-help"></a>
#
# ## 何时优化配置能够发挥作用？
#
# 前文按数据集报告了配置改善，本节提出结构性问题：**什么能预测优化是否有帮助？** 我们提出两个可能的因素：
#
# - **信号强度**（等权基准夏普比率）：信号强时，大多数配置器都有正收益，优化可能难以再增加多少价值。
# - **投资范围大小**：在较广的范围中，配置决定持仓集中程度；在较小的范围中，排名前 $k$ 的筛选可能起主导作用。
#
# 如果有足够多的案例在主线预测上同时具有配置改善结果和信号阶段等权基准，下方散点图就能考察这一假设。若不足以作图，该单元会改为列出满足条件的案例。

# %% [markdown]
# 接下来为“均值－方差优化何时有帮助”整理结构性特征。衡量改善所用的等权基准是主线预测上的信号阶段，即上文使用的同一 `ew_sharpes`。因此改善相对于该案例报告配置中完全不另做配置工作的结果。如果改取所有预测中的最佳基准，差值会混入模型或标签的变化，因为下方 `best_alloc` 仍固定于主线预测，两者之差就无法单独代表配置器的贡献。

# %%
UNIVERSE_SIZES = dict(
    pl.read_parquet(get_chapter_dir(20) / "output" / "overview.parquet")
    .select("cs_id", "universe")
    .iter_rows()
)

# %%
# %%
# 从第 17 章提取每个案例的最佳配置器夏普比率
best_alloc = (
    comparison.sort("sharpe", descending=True, nulls_last=True)
    .unique(subset=["case_study"], keep="first")
    .select("case_study", best_sharpe=pl.col("sharpe"))
)

mvo_data = best_alloc.join(ew_sharpes, on="case_study", how="inner").with_columns(
    display_name=pl.col("case_study").replace(SHORT_NAMES),
    uplift=pl.col("best_sharpe") - pl.col("ew_sharpe"),
)

mvo_rows = []
for row in mvo_data.iter_rows(named=True):
    mvo_rows.append(
        {
            "case_study": row["case_study"],
            "display_name": row["display_name"],
            "ew_sharpe": float(row["ew_sharpe"]),
            "best_sharpe": float(row["best_sharpe"]),
            "uplift": float(row["uplift"]),
            "universe_size": UNIVERSE_SIZES.get(row["case_study"], 0),
        }
    )

# 显式声明数据模式，使结果为空时仍保有所需列。直接用 `pl.DataFrame([])` 会得到没有列的数据框，后续单元访问 `ew_sharpe` 将抛出 ColumnNotFoundError，无法正确报告没有符合条件的案例。
mvo_df = pl.DataFrame(
    mvo_rows,
    schema={
        "case_study": pl.Utf8,
        "display_name": pl.Utf8,
        "ew_sharpe": pl.Float64,
        "best_sharpe": pl.Float64,
        "uplift": pl.Float64,
        "universe_size": pl.Int64,
    },
)

# %%
# 散点图：信号强度与配置改善
if mvo_df.height >= 3:
    fig, ax = plt.subplots(figsize=(10, 7))

    ew_vals = mvo_df["ew_sharpe"].to_list()
    uplift_vals = mvo_df["uplift"].to_list()
    sizes = [max(30, n / 8) for n in mvo_df["universe_size"].to_list()]
    names = mvo_df["display_name"].to_list()

    # 按改善是否为正着色
    colors = ["#2ecc71" if u > 0 else "#e74c3c" for u in uplift_vals]

    ax.scatter(ew_vals, uplift_vals, s=sizes, c=colors, alpha=0.7, edgecolors="white", zorder=5)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")

    for name, x, y in zip(names, ew_vals, uplift_vals, strict=False):
        ax.annotate(
            name,
            (x, y),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
            color="#475569",
        )

    # 显示文字：信号强度（等权基准夏普比率）
    ax.set_xlabel("Signal Strength (EW Baseline Sharpe)")
    # 显示文字：配置改善（最佳配置器夏普比率 − 等权夏普比率）
    ax.set_ylabel("Allocation Uplift (Best Allocator − EW Sharpe)")
    # 显示文字：何时优化配置能够发挥作用？
    ax.set_title("When Does Allocation Optimization Help?")

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    # 显示文字：强信号，优化带来改善
    ax.text(
        xlim[1] * 0.95,
        ylim[1] * 0.9,
        "Strong signal\n+ optimization helps",
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#0f7c3a",
        bbox={"facecolor": "white", "edgecolor": "#0f7c3a", "alpha": 0.85, "pad": 3},
    )
    # 显示文字：弱信号，优化产生损害
    ax.text(
        xlim[0] + (xlim[1] - xlim[0]) * 0.05,
        ylim[0] + (ylim[1] - ylim[0]) * 0.05,
        "Weak signal\n+ optimization hurts",
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#a32222",
        bbox={"facecolor": "white", "edgecolor": "#a32222", "alpha": 0.85, "pad": 3},
    )

    from matplotlib.lines import Line2D

    size_legend = [
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=5, label="N ≈ 20"),
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=10, label="N ≈ 300"),
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=15, label="N ≈ 2000+"),
    ]
    # 显示文字：投资范围大小
    ax.legend(
        handles=size_legend,
        title="Universe Size",
        loc="lower right",
        fontsize=8,
        frameon=True,
        framealpha=0.9,
    )

    # 显示文字：配置改善相对等权基准夏普比率的散点图。每个气泡代表一个案例，大小取决于投资范围，旁边标有案例名称；各象限注明四种可能情形。
    show_with_alt(
        fig,
        "Scatter of allocation uplift against the equal-weight baseline Sharpe, "
        "one bubble per case study sized by universe size and labelled by name, "
        "with quadrant annotations naming the four possible regimes.",
    )
else:
    # 显示文字：绘制改善与基准的散点图，至少要有三个案例在主线预测上同时具有配置改善与信号阶段等权基准。本次仅 `{mvo_df.height}` 个满足条件（`{', '.join(mvo_df['display_name'].to_list()) or 'none'}`）。这表示缺少足够的测量，不能解读为负面结果。
    print(
        f"The uplift-against-baseline scatter needs at least three case studies with both an "
        f"allocation uplift and a signal-stage equal-weight baseline on the spine prediction; "
        f"{mvo_df.height} qualified "
        f"({', '.join(mvo_df['display_name'].to_list()) or 'none'}). That is an absent "
        f"measurement rather than a negative result."
    )


# %% [markdown]
#
# %%
def uplift_interpretation(mvo_df: pl.DataFrame) -> str:
    # 中文说明
    # 从数据表读取散点图实际展示的现象，不预设断言。
    #
    # 早期版本曾写道所有点落在同一区域、没有弱信号案例进入对照，且图形只是等待重建的模板。这些表述针对等权筛选出错时仅剩的单个点；在图上已有八个点后，单元仍然输出这段话。以下每一句都以产生结果的实际数据表为条件，`MAX_CASE_STUDIES` 还使这些棘手的数据情形能够被实际构造和检查：
    #
    # * 极值分别在改善和恶化的子集中计算，同一个观测不会既是最大收益也是最大损失；
    # * 改善恰为零的案例不属于这两个子集，应单独计数并列名。只有某个子集覆盖全部数据时才用“所有”；
    # * 要同时存在正负两种变化才能给出最后的判断。若两组基准的范围不重叠，还会报告究竟哪一组居高，因为下文机制预测了具体方向：排序弱时配置有害；若观察到相反方向，就会与该解释冲突。
    """What the scatter shows, read off the frame rather than asserted.

    An earlier version said every point sat in one region, that no weak-signal case study
    reached the comparison, and that the chart was a template awaiting a rebuild. That
    described the single point the broken equal-weight filter used to leave, and the cell went
    on printing it once there were eight. Each sentence here is therefore conditioned on the
    frame that produced it, and `MAX_CASE_STUDIES` makes the awkward frames reachable rather
    than hypothetical:

    * the extremes come from the helped and hurt subsets separately, so one observation is
      never both the largest gain and the largest loss;
    * an uplift of exactly zero is in neither subset, so it is counted and named rather than
      folded into one of them, and "every" is used only where a subset covers the whole frame;
    * the closing claim needs both signs present, and where the two subsets' baselines are
      disjoint it reports which way round the separation runs, because the mechanism below
      predicts one direction - allocation harmful where the ranking is weak - and the reverse
      would contradict it.
    """
    if not mvo_df.height:
        return "None qualified, so there is no range to report and the plane is empty."

    helped = mvo_df.filter(pl.col("uplift") > 0)
    hurt = mvo_df.filter(pl.col("uplift") < 0)
    unchanged = mvo_df.height - helped.height - hurt.height
    quadrants = {(row["ew_sharpe"] > 0, row["uplift"] > 0) for row in mvo_df.iter_rows(named=True)}

    tally = f"Allocation helps in {helped.height} of them and hurts in {hurt.height}"
    tally += f", and changes nothing in {unchanged}." if unchanged else "."
    lines = [
        f"Their baselines run from {mvo_df['ew_sharpe'].min():+.2f} to "
        f"{mvo_df['ew_sharpe'].max():+.2f} Sharpe and their uplifts from "
        f"{mvo_df['uplift'].min():+.2f} to {mvo_df['uplift'].max():+.2f}, "
        f"occupying {len(quadrants)} of the four quadrants.",
        tally,
    ]
    if helped.height:
        best = helped.sort("uplift", descending=True).row(0, named=True)
        lines.append(
            f"The largest gain is {best['display_name']} at {best['uplift']:+.2f} on a "
            f"{best['ew_sharpe']:+.2f} baseline."
        )
    if hurt.height:
        worst = hurt.sort("uplift").row(0, named=True)
        lines.append(
            f"The largest loss is {worst['display_name']} at {worst['uplift']:+.2f} on a "
            f"{worst['ew_sharpe']:+.2f} baseline."
        )

    if helped.height and hurt.height:
        if (
            helped["ew_sharpe"].min() <= hurt["ew_sharpe"].max()
            and hurt["ew_sharpe"].min() <= helped["ew_sharpe"].max()
        ):
            lines.append(
                "The two groups' baselines overlap, so baseline strength does not separate "
                "them and the sign of the uplift is not decided by it alone - which is what "
                "the hypothesis below would need."
            )
        elif hurt["ew_sharpe"].max() < helped["ew_sharpe"].min():
            lines.append(
                "Every case study allocation hurts has a weaker baseline than every one it "
                "helps, which is the direction the mechanism below predicts - a weak ranking "
                "is the one an allocator can only redistribute noise across; whether that is "
                "the mechanism or the small number of points is not decidable from these."
            )
        else:
            lines.append(
                "Every case study allocation hurts has a stronger baseline than every one it "
                "helps, which is the opposite of what the mechanism below predicts; these "
                "points are too few to weigh against it, but they do not support it."
            )
    else:
        if helped.height == mvo_df.height:
            seen = "helps in every case study here"
        elif hurt.height == mvo_df.height:
            seen = "hurts in every case study here"
        elif unchanged == mvo_df.height:
            seen = "changes nothing in any case study here"
        elif helped.height:
            seen = "never hurts here"
        else:
            seen = "never helps here"
        lines.append(
            f"Allocation {seen}, so these points cannot say whether the sign of the uplift "
            "depends on the strength of the baseline."
        )
    return f"{lines[0]}\n\n" + " ".join(lines[1:])


# %% tags=["results"]
# 显示文字：散点图涵盖 `{mvo_df.height}` 个案例：只有在主线预测上同时具有信号阶段等权基准和第 17 章配置回测的案例才符合条件。`{uplift_interpretation(mvo_df)}`
display(
    Markdown(
        f"The scatter carries {mvo_df.height} case studies: only those with both "
        "a signal-stage equal-weight baseline and Ch17 allocation backtests on the spine "
        f"prediction qualify. {uplift_interpretation(mvo_df)}"
    )
)

# %% [markdown]
# 这幅图要考察的机制是：配置器只能在信号产生的排序中重新分配资金。如果排序几乎没有信息，就相当于在噪声之间分配资金。自由参数越多，方法拟合噪声的途径也越多。上图是与这一解释有关的证据，`uplift_interpretation` 会从实际点位归纳哪些判断受支持、哪些超出了这些点的说明能力。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 各案例哪种配置器领先、比等权好多少，都取决于当前注册表，应在下文动态计算。早期版本将它们直接写死，甚至为六个完全没有配置阶段回测的案例指定了领先配置器。

# %% tags=["results"]
_wins = best_sharpes.group_by("best_allocator").len().sort("len", descending=True)
_spread_now = spread_df.sort("spread", descending=True)
_wide, _tight = _spread_now.row(0, named=True), _spread_now.row(-1, named=True)
# 显示文字：**哪种配置器取得最高夏普比率**：
# 显示文字：，共涵盖 `{best_sharpes.height}` 个案例。
# 显示文字：没有配置器在所有案例中领先。
# 显示文字：某一配置器在所有案例中领先；以这样的样本量，还不足以说明它通常都能领先。
# 显示文字：**配置器敏感性**（同一案例内最高减最低夏普比率）从 `{_tight['spread']:.3f}`（`{_tight['display_name']}`，`{_tight['n_allocators']}` 个配置器）到 `{_wide['spread']:.3f}`（`{_wide['display_name']}`，`{_wide['n_allocators']}` 个配置器）。跨度小时，配置器选择并非决定结果的因素；跨度大时，必须用验证数据作出选择，也要承担相应的选择风险。
display(
    Markdown(
        "**Which allocator posts the highest Sharpe**: "
        + ", ".join(f"{r['best_allocator']} ({r['len']})" for r in _wins.iter_rows(named=True))
        + f", across {best_sharpes.height} case studies. "
        + (
            "No allocator wins everywhere."
            if _wins.height > 1
            else "One allocator wins in all of them, which at this sample size is "
            "not evidence that it generally does."
        )
        + f"\n\n**Allocator sensitivity** (highest minus lowest Sharpe within a "
        f"case study) runs from {_tight['spread']:.3f} ({_tight['display_name']}, "
        f"{_tight['n_allocators']} allocators) to {_wide['spread']:.3f} "
        f"({_wide['display_name']}, {_wide['n_allocators']} allocators). Where the "
        "spread is small, the choice of allocator is not what determines the "
        "result; where it is large, it is a decision that has to be made on "
        "validation data and carries the selection risk that implies."
    )
)

# %% [markdown]
# 以下原则独立于本次注册表：
#
# - **配置无法凭空制造信号。** 每个配置器读取相同的排序；若排序不含信息，在其间重新配置资金只会改变结果的方差，不能改变期望。
# - **不同配置器之间的跨度本身就很有价值。** 如果一个案例中所有方法结果相近，便可以根据换手、容量、可解释性等因素选择配置器。若跨度大，表示配置器是看过验证结果后选出的，应把这一点纳入解读。
# - **等权是值得挑战的基准**，因为它没有需要拟合的参数，也不会因拟合这些参数而过拟合。若某种配置器未能超过它，就等于白白承担了估计风险。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 仅主线预测可解析的案例参与比较，数量见开头输出。其余案例正在重建中。
# - 所有夏普比率均在验证折上测量，选配置器时已经观察过这些数值。因此配置器之间的跨度会高估该选择在样本外的价值，高估多少并未在本篇估计。
# - 对每种配置器，均取其全部再平衡和前 k 名变体中夏普比率最高的一项。因此比较的是多个最大值，每种方法背后的变体数量都会抬高各自的最大值。
#
# **下一篇**：[`06_cost_survival`](06_cost_survival.ipynb) 将考察相同的
# 配置器选择在扣除成本后的表现。
