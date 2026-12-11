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
# <a id="case-study-insights-causal-estimation"></a>
#
# # 案例研究比较：因果估计
#
# **Docker 镜像**：`ml4t`
#
# **目的**：比较九个案例登记的正交化处理效应，同时避免将量纲不同的效应直接排名。
#
# **学习目标**
#
# - 结合 HAC 不确定性与分块置换反驳检验，解读 DML 效应。
# - 比较朴素 OLS 系数与正交化估计。
# - 区分“标签不同”与“预测期限确实不同”。
# - 将因果证据用于诊断识别假设，不直接充当交易信号。
#
# **对应章节**：第 15.6 与 15.7 节。
#
# **前置条件**：每个案例都须有完好的 `run_log/registry.db`，并且至少一个案例已登记因果分析运行。如果完整的注册表中 `causal_runs` 表为空，只会报告该案例尚未运行因果分析；如果所有注册表都为空，由于无结果可比，笔记本会停止。本笔记本仅读取注册表。

# %%
# 中文说明
# 案例研究比较：从登记的 DML 结果分析因果估计。
"""Case Study Insights: Causal Estimation from registered DML results."""

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    DATASET_META,
    PRIMARY_LABELS,
    SHORT_NAMES,
    registry_path,
)
from utils.paths import registry_readonly_uri
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
SIG_T = 1.96

# %% [markdown]
# <a id="1-registry-contract"></a>
#
# ## 1. 注册表数据约定
#
# 每个案例研究为其登记的每个标签恰好提供一条记录。加载器以不可变只读模式打开 SQLite，检查完整性，并拒绝重复标签。执行记录固定了发布时使用的九个注册表的哈希值。
#
# 译注：下一段说明，连接始终为只读，是否启用不可变模式则取决于文件在连接期间能否保持不变。

# %%
TREATMENT_LABELS = {
    "etfs": "Momentum (skip-recent 6m/1m)",
    "crypto_perps_funding": "Premium z-score (14d)",
    "cme_futures": "Carry (%)",
    "fx_pairs": "FX momentum (skip-recent)",
    "us_equities_panel": "12-1 momentum",
    "us_firm_characteristics": "12-2 momentum",
    "sp500_equity_option_analytics": "IV-RV spread",
    "nasdaq100_microstructure": "Signed volume share",
    "sp500_options": "Variance risk premium (21d)",
}

CASE_ORDER = {case_study: rank for rank, case_study in enumerate(CASE_STUDY_IDS)}

# %% [markdown]
# 加载器从每个注册表按标签返回当前有效的因果分析记录。重新拟合不会覆写旧行，而是新增一行，由其 `supersedes_hash` 指向旧行。注册表因而保留历史，查询时必须排除已被替代的所有哈希，才能做到每标签一行。如果注册表缺失、完整性检查失败，或同一个标签仍有两条当前有效记录，均说明注册表有问题，笔记本将停止。注册表完好而没有因果记录则不同，表示该案例尚未运行因果分析。此时加载器返回空数据框，让下方列出该案例，不会导致整个笔记本失败。
#
# 记录是否被替代，只是案例代码确定当前有效记录时使用的三个条件之一。当前记录还需使用现行的标识版本，并匹配所请求的执行层级。本笔记本将注册表视作文件，仅读取替代关系，因此可能纳入用旧标识版本写入的记录或预览层级的记录。就现有注册表而言，两套规则选出的是同一批行。`case_studies/utils/registry/store.py` 中的 `current_causal_identities` 是权威实现；若需要全部规则，应直接调用它，不要复制下方查询。
#
# 连接始终为只读。`registry_readonly_uri` 决定是否可进一步设为不可变。`immutable=1` 向 SQLite 保证文件打开期间不会改变，它便可跳过锁定，也不打开预写日志（WAL）。对于正在由批量运行写入的案例目录，这个保证不成立，而且在这里会造成双重错误：下方的完整性检查使用同一个连接，会认证应用 WAL 之前的主文件，而查询也会读取这个刚被认可的过期快照。下载的产物包则不同，目录树不可写，这一保证成立；对于这样的包，正是该标记使 WAL 读取器能够打开文件。


# %%
def _load_causal_runs(case_study: str) -> pl.DataFrame:
    # 中文说明
    # 从案例注册表读取每个标签当前有效的因果分析记录。
    """Load the current causal row per label from a case-study registry."""
    db_path = registry_path(case_study).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Missing registry for {case_study}: {db_path}")

    with sqlite3.connect(registry_readonly_uri(db_path), uri=True) as connection:
        connection.row_factory = sqlite3.Row
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Registry integrity failed for {case_study}: {integrity}")
        rows = connection.execute(
            "SELECT causal_hash, label, treatment, confounders_json, n_folds, "
            "embargo, n_obs, dml_effect, dml_se_hac, p_value_hac, naive_effect, "
            "confounding_bias_pct, refutation_p, created_at FROM causal_runs "
            "WHERE causal_hash NOT IN ("
            "  SELECT supersedes_hash FROM causal_runs WHERE supersedes_hash IS NOT NULL"
            ") ORDER BY label"
        ).fetchall()

    if not rows:
        return pl.DataFrame()
    frame = pl.DataFrame([dict(row) for row in rows], infer_schema_length=None)
    duplicates = frame.group_by("label").len().filter(pl.col("len") != 1)
    if not duplicates.is_empty():
        raise RuntimeError(
            f"Ambiguous causal labels for {case_study}, two rows neither of which is "
            f"superseded: {duplicates}"
        )
    return frame


# %% [markdown]
# 补充展示元数据，并直接由各登记行推导 HAC 统计量、置信区间、混杂因素数量与反驳检验分类。


# %%
def _enrich_causal(frame: pl.DataFrame, case_study: str) -> pl.DataFrame:
    # 中文说明
    # 添加展示元数据以及推导的不确定性字段。
    """Add display metadata and derived uncertainty fields."""
    return frame.with_columns(
        case_study=pl.lit(case_study),
        case_order=pl.lit(CASE_ORDER[case_study]),
        short_name=pl.lit(SHORT_NAMES[case_study]),
        frequency=pl.lit(DATASET_META[case_study]["frequency"]),
        primary_label=pl.lit(PRIMARY_LABELS[case_study]),
        treatment_label=pl.lit(TREATMENT_LABELS[case_study]),
        n_confounders=pl.col("confounders_json").map_elements(
            lambda value: len(json.loads(value or "[]")), return_dtype=pl.Int64
        ),
        t_hac=pl.when(pl.col("dml_se_hac") > 0)
        .then(pl.col("dml_effect") / pl.col("dml_se_hac"))
        .otherwise(None),
        ci_lo=pl.col("dml_effect") - SIG_T * pl.col("dml_se_hac"),
        ci_hi=pl.col("dml_effect") + SIG_T * pl.col("dml_se_hac"),
        refutation_class=pl.col("refutation_p").map_elements(
            lambda value: None if value is None else ("Passes" if value < 0.05 else "Fails"),
            return_dtype=pl.Utf8,
        ),
    )


# %% [markdown]
# 同时加载全部注册表，便于明确覆盖范围。任何已登记因果记录的案例，在主标签上都必须恰有一条记录。下方图表和文字的所有比例，分母均为实际成功加载的案例数，而非项目中存在的案例总数。两者并列打印，避免把只覆盖部分案例的图当成完整比较。

# %%
all_frames = []
missing_causal = []
for case_study in CASE_STUDY_IDS:
    raw_frame = _load_causal_runs(case_study)
    if raw_frame.is_empty():
        missing_causal.append(case_study)
        continue
    case_frame = _enrich_causal(raw_frame, case_study)
    primary_count = case_frame.filter(pl.col("label") == PRIMARY_LABELS[case_study]).height
    if primary_count != 1:
        raise RuntimeError(
            f"Expected one primary row for {case_study}/{PRIMARY_LABELS[case_study]}, "
            f"found {primary_count}"
        )
    all_frames.append(case_frame)

if not all_frames:
    raise RuntimeError("No case study has registered a causal run; nothing to compare")

all_causal = pl.concat(all_frames, how="diagonal_relaxed")
primary_df = all_causal.filter(pl.col("label") == pl.col("primary_label")).sort("case_order")
n_expected = primary_df.height
# 显示文字：因果分析覆盖：`{len(CASE_STUDY_IDS)}` 个案例中的 `{n_expected}` 个
print(f"Causal coverage: {n_expected} of {len(CASE_STUDY_IDS)} case studies")
if missing_causal:
    # 显示文字：以下案例尚未登记因果分析记录，因此不在下方任何图表与计数中：
    print(
        "No causal row registered yet, so absent from every chart and count below: "
        + ", ".join(SHORT_NAMES[case_study] for case_study in missing_causal)
    )

# %%
coverage_df = primary_df.select(
    "short_name",
    "frequency",
    "label",
    "causal_hash",
    "treatment",
    "n_confounders",
    "n_obs",
).rename({"label": "primary_label"})
coverage_df

# %% [markdown]
# 这张表既用于核对覆盖，也支持溯源：每个面板都列出入选的因果记录哈希、处理变量、样本量和主标签。

# %% [markdown]
# <a id="2-primary-label-effects-and-hac-uncertainty"></a>
#
# ## 2. 主标签效应与 HAC 不确定性
#
# 各面板效应的量纲不同，因此表格以各自原始单位报告效应及置信区间，图表则比较无量纲的 HAC 统计量。实心标记表示在常用的双侧阈值下区间排除零。

# %%
forest_df = primary_df.sort("t_hac")
forest_y = np.arange(forest_df.height)
forest_effect = forest_df["dml_effect"].to_numpy()
forest_t = forest_df["t_hac"].to_numpy()
forest_significant = np.abs(forest_t) > SIG_T
n_sig = int(forest_significant.sum())
n_pos_sig = int(((forest_effect > 0) & forest_significant).sum())
n_neg_sig = int(((forest_effect < 0) & forest_significant).sum())

# %%
forest_df.select(
    "short_name",
    "label",
    "dml_effect",
    "ci_lo",
    "ci_hi",
    "t_hac",
    "p_value_hac",
    "refutation_p",
)

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.hlines(
    forest_y,
    0,
    forest_t,
    color=COLORS["neutral"],
    linewidth=1.0,
)
ax.scatter(
    forest_t[forest_significant],
    forest_y[forest_significant],
    s=65,
    color=COLORS["blue"],
    label=f"|t| > {SIG_T:g}",
    zorder=3,
)
ax.scatter(
    forest_t[~forest_significant],
    forest_y[~forest_significant],
    s=65,
    facecolor=COLORS["bg_light"],
    edgecolor=COLORS["blue"],
    label=f"|t| <= {SIG_T:g}",
    zorder=3,
)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.axvline(SIG_T, color=COLORS["amber"], linewidth=0.8, linestyle=":")
ax.axvline(-SIG_T, color=COLORS["amber"], linewidth=0.8, linestyle=":")
ax.set_yticks(forest_y, forest_df["short_name"].to_list())
# 显示文字：HAC t 统计量（无量纲）
ax.set_xlabel("HAC t-statistic (dimensionless)")
# 显示文字：各案例主要效应的 HAC t 统计量
add_message_title(ax, "HAC t-statistic of each case study's primary effect")
ax.legend(frameon=False, loc="best")
# 显示文字：森林图每个案例一行，按 t 统计量从大到小排列。每行从零画线到标记，表示该面板主要 DML 效应的 Driscoll–Kraay t 统计量。垂直虚线位于零，另两条点线表示正负显著性阈值。实心与空心标记区分 t 统计量是否越过相应阈值，图例说明其含义。
show_with_alt(
    fig,
    "Forest plot with one row per case study, largest t-statistic at the top, plotting the "
    "Driscoll-Kraay t-statistic of that panel's primary DML effect as a stem running from "
    "zero to a marker. A dashed vertical line marks zero and two dotted lines mark the plus "
    "and minus significance threshold; a marker is filled or open according to whether the "
    "t-statistic clears it, and a legend says which is which.",
)

# %%
sig_names = forest_df.filter(pl.col("t_hac").abs() > SIG_T)["short_name"].to_list()
# 显示文字：在 **`{n_expected}` 个面板中，`{n_sig}` 个**的 HAC 区间排除零（`{n_pos_sig}` 个为正，`{n_neg_sig}` 个为负），分别是 **`{(', '.join(sig_names) if sig_names else 'none')}`**。其余面板在此阈值下仍与正交化效应为零相容。
display(
    Markdown(
        f"The HAC interval excludes zero for **{n_sig} of {n_expected}** panels "
        f"({n_pos_sig} positive and {n_neg_sig} negative): "
        f"**{', '.join(sig_names) if sig_names else 'none'}**. The other panels remain "
        "compatible with a zero orthogonalized effect at this threshold."
    )
)

# %% [markdown]
# <a id="3-naive-ols-versus-orthogonalized-effects"></a>
#
# ## 3. 朴素 OLS 与正交化效应
#
# 混杂偏差定义为
#
# $$
# \text{Bias\%}=
# \frac{\hat{\theta}_{\text{naive}}-\hat{\theta}_{\text{DML}}}
# {|\hat{\theta}_{\text{DML}}|}\times 100.
# $$
#
# 偏差的正负号只表示方向，不能据此判断偏差大小。系数符号反转会改变定性解释，因此单独报告。

# %%
bias_df = primary_df.filter(pl.col("confounding_bias_pct").is_not_null()).sort(
    pl.col("confounding_bias_pct").abs()
)
bias_values = bias_df["confounding_bias_pct"].to_numpy()
bias_y = np.arange(bias_df.height)
median_abs_bias = float(bias_df["confounding_bias_pct"].abs().median())
n_large_bias = int((bias_df["confounding_bias_pct"].abs() > 50).sum())
max_bias_row = bias_df.sort(pl.col("confounding_bias_pct").abs(), descending=True).row(
    0, named=True
)
reversal_df = primary_df.filter(
    (pl.col("naive_effect") * pl.col("dml_effect") < 0) & pl.col("naive_effect").is_not_null()
)

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.8))
bias_colors = [COLORS["copper"] if value > 0 else COLORS["blue"] for value in bias_values]
ax.barh(bias_y, bias_values, color=bias_colors, alpha=0.85, height=0.6)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
for boundary in (-50, 50):
    ax.axvline(boundary, color=COLORS["neutral"], linewidth=0.7, linestyle=":")
ax.set_yticks(bias_y, bias_df["short_name"].to_list())
# 显示文字：有符号的混杂偏差（%）
ax.set_xlabel("Signed confounding bias (%)")
# 显示文字：各主标签面板上朴素估计的有符号混杂偏差
# 显示文字：正值表示朴素估计较大
add_message_title(
    ax,
    "Signed confounding bias of the naive estimate on each primary-label panel",
    subtitle="Positive means the naive estimate is the larger one",
)
ax.legend(
    handles=[
        Patch(color=COLORS["copper"], label="Naive estimate is greater"),
        Patch(color=COLORS["blue"], label="Naive estimate is smaller"),
    ],
    frameon=False,
    loc="best",
)
# 显示文字：水平柱状图每个案例一根柱，按绝对值排序。横轴是朴素估计的有符号混杂偏差，以调整后估计的绝对值为基数换算成百分比。实线标记零，点线标记正负百分之五十。颜色区分朴素估计在两者中较大或较小，图例标明对应关系。
show_with_alt(
    fig,
    "Horizontal bar chart with one bar per case study, ordered by absolute size, giving the "
    "signed confounding bias of the naive estimate as a percentage of the adjusted one. A "
    "solid line marks zero and "
    "dotted lines mark plus and minus fifty percent; bars are coloured by whether the naive "
    "estimate is the larger or the smaller of the two, and a legend says which.",
)

# %%
reversal_df.select(
    "short_name",
    "treatment_label",
    pl.col("naive_effect").alias("naive"),
    pl.col("dml_effect").alias("dml"),
    "t_hac",
    "refutation_p",
).sort("short_name")

# %%
reversal_names = reversal_df["short_name"].to_list()
# 显示文字：绝对偏差中位数为 **`{median_abs_bias:.1f}`%**，**`{n_expected}` 个面板中的 `{n_large_bias}` 个**超过一半。最大绝对偏差为 **`{abs(max_bias_row['confounding_bias_pct']):.1f}`%**，出现在 **`{max_bias_row['short_name']}`**。**`{reversal_df.height}`** 个面板中朴素估计与 DML 的符号不同：**`{', '.join(reversal_names) or 'none'}`**。
display(
    Markdown(
        f"The median absolute bias is **{median_abs_bias:.1f} percent** and "
        f"**{n_large_bias} of {n_expected}** panels exceed half. The largest absolute bias "
        f"is **{abs(max_bias_row['confounding_bias_pct']):.1f}%** on "
        f"**{max_bias_row['short_name']}**. Naive and DML signs disagree on "
        f"**{reversal_df.height}** panels: **{', '.join(reversal_names) or 'none'}**."
    )
)

# %% [markdown]
# <a id="4-parametric-and-permutation-evidence"></a>
#
# ## 4. 参数推断与置换检验的证据
#
# HAC 区间与分块置换反驳检验回答的是不同问题，交叉表分别列出两项判断，避免压缩成单一的通过或失败。
#
# **反驳检验列继承了什么？** `refutation_p` 取自各注册表，并非在此重新计算。其质量取决于写入它的那次运行，溯源记录给出了读取时间。
#
# 如果分块置换直接比较原始效应，算术上就偏向“通过”。置换处理同时打破它与控制变量的联系，因此安慰剂估计器除以大得多的处理残余方差，不论是否真的存在效应，都会算出较小的值。`04_dml_crypto_regime` 打印了从控制变量中残差化后剩余的处理方差比例，不到十分之一；将那里的比较改为 t 统计量后，置换 p 值便从下限移至零分布中部。负责写入这些注册表的共享执行程序 `case_studies/utils/causal.py` 后来也采用了相同修正，下表的记录由修正后的程序重新拟合得出。不过本次检出的源码尚未包含这一修正：本地执行程序仍收集并比较各安慰剂的效应。因此，用当前代码树重新生成注册表，得到的是重新拟合前的这一列，而非下表所列的数值。
#
# 比较 t 统计量能消除上述单向偏差，却不保证检验得到校准。在十二个真实效应严格设为零的合成面板上，具有高度持续性的 AR(1) 混杂因素能有力预测处理，每个面板抽取四十次安慰剂。在常用的 5% 水平，比较原始效应有十一个面板拒绝置换零假设，比较 t 统计量仍有五个拒绝；在真实效应为零的情况下，十二个观测 t 统计量中有十一个为负。下方把拒绝零假设登记为 `Passes`，因此即使效应恰为零，该列也会在这些面板上显示 `Passes`。
#
# 另一种标签也不能说明更多。`Fails` 只表示观测统计量与置换分布难以区分，原因既可能是估计无偏，也可能只是样本太短。无论哪种标签，这一列反映的都是估计与其自身置换零分布之间的距离，而有偏估计同样可能与这个零分布相距很远。

# %%
HAC_SIG = "HAC clears"
HAC_NOT = "HAC overlaps zero"
TIER_ORDER = ["Passes", "Fails"]
ref_df = primary_df.filter(pl.col("refutation_class").is_not_null()).with_columns(
    hac_class=pl.when(pl.col("p_value_hac") < 0.05).then(pl.lit(HAC_SIG)).otherwise(pl.lit(HAC_NOT))
)
cross_tab = (
    ref_df.group_by(["hac_class", "refutation_class"])
    .agg(
        panels=pl.col("short_name").str.join(", "),
        n=pl.len(),
        ref_p_min=pl.col("refutation_p").min(),
        ref_p_max=pl.col("refutation_p").max(),
    )
    .sort(["hac_class", "refutation_class"])
)
cross_tab

# %%
sig_order = [HAC_SIG, HAC_NOT]
counts = {
    (hac, ref): ref_df.filter(
        (pl.col("hac_class") == hac) & (pl.col("refutation_class") == ref)
    ).height
    for hac in sig_order
    for ref in TIER_ORDER
}
panels = {
    (hac, ref): ref_df.filter((pl.col("hac_class") == hac) & (pl.col("refutation_class") == ref))[
        "short_name"
    ].to_list()
    for hac in sig_order
    for ref in TIER_ORDER
}
matrix = np.array([[counts[(hac, ref)] for ref in TIER_ORDER] for hac in sig_order])

# %%
heatmap = LinearSegmentedColormap.from_list(
    "ml4t_count", [COLORS["silver"], COLORS["amber_light"], COLORS["blue"]]
)
fig, ax = plt.subplots(figsize=(8.5, 4.5))
image = ax.imshow(matrix, cmap=heatmap, aspect="auto", vmin=0)
for row_index, hac in enumerate(sig_order):
    for column_index, refutation in enumerate(TIER_ORDER):
        count = matrix[row_index, column_index]
        names = panels[(hac, refutation)]
        label = f"{count}\n" + "\n".join(names) if names else "0"
        color = COLORS["silver"] if count == matrix.max() and count > 0 else COLORS["blue"]
        ax.text(column_index, row_index, label, ha="center", va="center", color=color)
ax.set_xticks(range(len(TIER_ORDER)), [f"Refutation {value.lower()}" for value in TIER_ORDER])
ax.set_yticks(range(len(sig_order)), sig_order)
# 显示文字：按 HAC 显著性与反驳检验结果交叉统计的面板
add_message_title(ax, "Panels by HAC significance against refutation outcome")
fig.colorbar(image, ax=ax, label="Panels")
# 显示文字：热力图以 HAC 显著性为纵轴，以反驳检验结果为横轴。每个单元格按面板数着色，并在案例名称上方标明数量，空格对应计数为零。
show_with_alt(
    fig,
    "Heatmap crossing HAC significance on the vertical axis with the refutation outcome on "
    "the horizontal one. Each cell is shaded by how many panels fall in it and prints that "
    "count above the names of the panels themselves, so a cell holding none reads zero.",
)

# %%
both_clear = panels[(HAC_SIG, "Passes")]
hac_only = panels[(HAC_SIG, "Fails")]
refutation_only = panels[(HAC_NOT, "Passes")]
neither = panels[(HAC_NOT, "Fails")]
# 显示文字：两项均达到阈值的面板有 **`{len(both_clear)}`** 个（**`{', '.join(both_clear) or 'none'}`**）。仅 HAC 达标的为 **`{', '.join(hac_only) or 'none'}`**；仅反驳检验达标的为 **`{', '.join(refutation_only) or 'none'}`**；两者均未达标的为 **`{', '.join(neither) or 'none'}`**。
display(
    Markdown(
        f"Both tracks clear their threshold for **{len(both_clear)}** panels "
        f"(**{', '.join(both_clear) or 'none'}**). HAC alone clears for "
        f"**{', '.join(hac_only) or 'none'}**; refutation alone clears for "
        f"**{', '.join(refutation_only) or 'none'}**; neither clears for "
        f"**{', '.join(neither) or 'none'}**."
    )
)

# %% [markdown]
# 通过反驳检验仅表示观测效应在已登记的分块置换零假设下不寻常，不能消除无混杂假设。标普 500 期权就是一例：其处理与结果都取决于隐含波动率曲面，通过反驳检验也不会改变这一点。

# %% [markdown]
# <a id="5-multiple-labels-versus-multiple-horizons"></a>
#
# ## 5. 多个标签与多个预测期限
#
# 两个标签可能使用同一预测期限，因此标签数不等于期限数。下方映射将每个登记标签换为交易日单位；遇到未知标签时会报错，避免将它无声地从图中删去。

# %%
HORIZON_DAYS: dict[str, float] = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_risk_adj_5d": 5.0,
    "fwd_ret_dh_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_dh_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_1m_win": 21.0,
    "ret_to_expiry": 21.0,
}

# %%
horizon_df = all_causal.with_columns(
    horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64)
)
unknown_labels = horizon_df.filter(pl.col("horizon_days").is_null())["label"].unique().to_list()
if unknown_labels:
    raise RuntimeError(f"Unmapped causal labels: {unknown_labels}")

horizon_coverage = (
    horizon_df.group_by(["case_order", "short_name"])
    .agg(n_labels=pl.len(), n_horizons=pl.col("horizon_days").n_unique())
    .sort("case_order")
)
multi_horizon_names = horizon_coverage.filter(pl.col("n_horizons") >= 2)["short_name"].to_list()
same_horizon_multi = horizon_coverage.filter(
    (pl.col("n_labels") >= 2) & (pl.col("n_horizons") == 1)
)["short_name"].to_list()
horizon_coverage

# %%
plot_horizon = horizon_df.filter(pl.col("short_name").is_in(multi_horizon_names))
n_panels = len(multi_horizon_names)
n_columns = 2
n_rows = int(np.ceil(n_panels / n_columns))
if n_panels == 0:
    # 哪些案例能加载取决于注册表内容，并非固定常数，因此完全可能出现所有已加载案例都只登记一个期限的情况。在此情况下，plt.subplots(0, 2) 会报错。
    # 显示文字：没有已加载案例登记超过一个预测期限，本节无可绘制的数据。
    print("No loaded case study registers more than one horizon; nothing to plot here.")
else:
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(10, 3.5 * n_rows), squeeze=False)
    for index, short_name in enumerate(multi_horizon_names):
        ax = axes.flat[index]
        panel = plot_horizon.filter(pl.col("short_name") == short_name).sort("horizon_days")
        x = panel["horizon_days"].to_numpy()
        effect = panel["dml_effect"].to_numpy()
        lo = panel["ci_lo"].to_numpy()
        hi = panel["ci_hi"].to_numpy()
        ax.fill_between(x, lo, hi, color=COLORS["amber"], alpha=0.2)
        ax.plot(x, effect, marker="o", color=COLORS["blue"], linewidth=1.5)
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
        ax.set_xscale("log")
        ax.set_title(short_name)
        # 显示文字：预测期限（交易日，对数刻度）
        ax.set_xlabel("Horizon (trading days, log scale)")
        # 显示文字：DML 效应（各面板自身单位）
        ax.set_ylabel("DML effect (panel units)")
    for index in range(n_panels, n_rows * n_columns):
        axes.flat[index].set_visible(False)
    # 不显式设置 y，让约束布局放置整图标题。原来设置 y=1.01 会将它推入子图标题区域，渲染时可见文字与“CME Futures”相互重叠。
    # 显示文字：多个预测期限的面板：DML 效应随标签期限的变化
    fig.suptitle("DML effect against label horizon, for panels with more than one")
    # 显示文字：小图网格中，每个登记了多个不同标签期限的案例占一个子图。横轴以对数刻度表示期限的交易日数，纵轴为 DML 效应。连线在每个期限处带有标记，周围的阴影带表示置信区间，水平虚线位于零。
    show_with_alt(
        fig,
        "A grid of small panels, one per case study that registers more than one label "
        "horizon. Each plots the DML effect against the horizon in trading days on a "
        "logarithmic axis, as a line with a marker at every horizon, inside a shaded band "
        "for the confidence interval, with a dashed horizontal line at zero.",
    )

# %%
horizon_df.sort(["case_order", "horizon_days", "label"]).select(
    "short_name",
    "label",
    "horizon_days",
    "dml_effect",
    "t_hac",
    "refutation_p",
)

# %%
# 显示文字：**`{n_panels}`** 个面板包含多个不同的预测期限：**`{', '.join(multi_horizon_names) or 'none'}`**。**`{len(same_horizon_multi)}`** 个面板有多个标签共用一个期限：**`{', '.join(same_horizon_multi) or 'none'}`**。将两类情形区分开，可以避免把风险调整后的标签误解成更长的预测期限。
display(
    Markdown(
        f"**{n_panels}** panels contain multiple distinct horizons: "
        f"**{', '.join(multi_horizon_names) or 'none'}**. Multiple labels share one "
        f"horizon on **{len(same_horizon_multi)}** panels: "
        f"**{', '.join(same_horizon_multi) or 'none'}**. Keeping those categories separate "
        "prevents a risk-adjusted label from being misread as a longer forecast horizon."
    )
)

# %% [markdown]
# <a id="6-takeaways"></a>
#
# ## 6. 要点回顾
#
# 下方的汇总与图表使用同一批数据框生成，因此更新注册表时，展示的数值和相应解读也会一起更新。

# %%
takeaway_text = f"""
- **Coverage is explicit.** The notebook loaded one primary row for **{n_expected}** of the
  **{len(CASE_STUDY_IDS)}** case studies and rejected ambiguous labels. Every count below
  divides by the first number. Absent, because no causal row is registered for them yet:
  **{", ".join(SHORT_NAMES[case_study] for case_study in missing_causal) or "none"}**.
- **HAC evidence is selective.** **{n_sig} of {n_expected}** primary effects have
  Driscoll-Kraay intervals that exclude zero: **{", ".join(sig_names) or "none"}**.
- **Orthogonalization is material.** Median absolute confounding bias is
  **{median_abs_bias:.1f}%**; naive and DML signs differ on **{reversal_df.height}** panels.
- **The two uncertainty tracks are complementary.** HAC and refutation both clear their
  threshold on **{len(both_clear)}** panels: **{", ".join(both_clear) or "none"}**.
- **Labels are not horizons.** **{n_panels}** panels have multiple distinct horizons,
  while **{len(same_horizon_multi)}** have multiple labels at one horizon.

These DML estimates diagnose identification assumptions. They do not enter the backtest
stack as predictions. Chapter 16 evaluates trading rules; Chapter 20 may use causal
evidence only after the registry-consumer hold is released.

**Book**: Sections 15.6 and 15.7.
"""
display(Markdown(takeaway_text))
