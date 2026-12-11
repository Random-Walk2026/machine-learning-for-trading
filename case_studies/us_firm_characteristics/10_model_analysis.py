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
# <a id="model-analysis-us-firm-characteristics"></a>
#
# # 模型分析：美国公司特征
#
# 此前九本笔记本在相同的美国公司特征面板上拟合模型，并将预测写入运行日志。本笔记本读回这些结果，考察哪些学得的信号既足够强，又能在不同验证窗口中保持稳定，值得投入回测。
#
# 这里采用 Gu、Kelly 和 Xiu（2020）及股票收益横截面机器学习文献所研究的横截面资产定价设定：月频美股，以会计与市场数据构造的公司特征作输入，未来一个月的收益作标签。这里拟合了五个模型族：岭回归和套索回归（[`05_linear`](05_linear.ipynb)）、梯度提升树（[`06_gbm`](06_gbm.ipynb)）、深度表格架构（[`07_tabular_dl`](07_tabular_dl.ipynb)）、四种潜在因子估计器（[`08_latent_factors`](08_latent_factors.ipynb) 及其后的四本笔记本），以及用双重机器学习估计处理效应的模型（[`09_causal_dml`](09_causal_dml.ipynb)）。
#
# **阅读后你将能够**
#
# - 根据置信区间比较模型族，并判断何时两个族的名次先后并不能证明其表现有别。
# - 区分三类都会报告外观类似信息系数的数值的证据：预测、潜在结构拟合及条件因果效应。
# - 根据验证窗口间的表现判断信号，不仅看均值。
# - 决定将哪些预测送入回测，并明确哪些因素没有构成决定的依据。
#
# **需要先运行什么**：上面九本建模笔记本。它们的
# 预测与指标从本案例的登记库读取，因此未拟合的模型族不会出现在这些表中，这并非出错。
#
# 本笔记本与 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 是本案例解读结果的两处。各建模笔记本只陈述运行所得。

# %%
# 中文说明
# 美国公司特征模型分析：跨模型族比较评估。
"""Model Analysis: US Firm Characteristics, comparative evaluation across model families."""

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr

from case_studies.research import CausalResult, open_study
from case_studies.utils.latent_factors import load_fold_extras
from case_studies.utils.model_analysis import (
    best_model_per_family_fast,
    fold_performance_matrix,
    load_all_metrics,
    load_gbm_feature_importance,
    load_predictions,
    prediction_bucket_monotonicity,
    prediction_correlation_matrix,
    regime_conditional_ic,
)
from case_studies.utils.model_viz import (
    plot_bucket_monotonicity,
    plot_correlation_matrix,
    plot_cv_timeline,
    plot_feature_importance_heatmap,
    plot_fold_boxplot,
    plot_fold_heatmap,
    plot_label_horizon_forest,
    plot_learning_curves,
    plot_regime_bars,
)
from case_studies.utils.notebook_render import (
    conformal_coverage_diagnostic,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.modeling import load_configs
from utils.paths import get_case_study_dir
from utils.style import COLORS

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY = "us_firm_characteristics"
# 空值或零表示采用声明值。传入的值会覆盖声明；不传入则复现发布时的分析。
LABEL = ""
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
# 即使下文不直接读取，这两个名称也要保留绑定。测试框架正是据此强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 明确寻找这一对。缺失它们时正式分支会就地重新生成结果，依赖 CI 检出目录没有的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析任何路径或读取登记库前打开案例。在预览层级，此举激活工作区，在整个进程内改写 `ML4T_OUTPUT_DIR`，后续 `get_case_study_dir` 调用据此解析。若先构造 `CASE_DIR`，它将指向发布版登记库，而后续全部操作会读取预览版。

# %%
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

PRIMARY_LABEL = LABEL or setup["labels"]["primary"]
n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
holdout_end = setup["evaluation"].get("holdout_end")
cost_range = setup["costs"]["per_leg_cost_bps_range"]

with open(CASE_DIR / "config" / "training" / f"{PRIMARY_LABEL}.yaml") as f:
    declared_configs = yaml.safe_load(f)
declared_lf = list(declared_configs.get("latent_factors", []))

# 显示文字：案例：`{CASE_STUDY}`
print(f"Case study: {CASE_STUDY}")
# 显示文字：标签：`{PRIMARY_LABEL}`（变体 `{', '.join(setup['labels']['variants'])}`）
print(f"  label: {PRIMARY_LABEL} (variants {', '.join(setup['labels']['variants'])})")
# 显示文字：交叉验证：`{n_splits}` 折，训练=`{train_size}`，验证=`{val_size}`
print(f"  cross-validation: {n_splits} folds, train={train_size}, validate={val_size}")
# 显示文字：留出期：`{holdout_start}` 至 `{holdout_end}`
print(f"  holdout: {holdout_start} to {holdout_end}")
# 显示文字：声明的潜在因子估计器：`{', '.join(declared_lf)}`
print(f"  declared latent-factor estimators: {', '.join(declared_lf)}")
# 显示文字：每条腿的成本区间：`{cost_range[0]}` 至 `{cost_range[1]}` 个基点
print(f"  per-leg cost range: {cost_range[0]} to {cost_range[1]} bps")

# %% [markdown]
# <a id="1-what-is-the-prediction-problem"></a>
#
# ## 1. 要解决的预测问题是什么？
#
# 每个月末用公司特征向量描述股票池中每只股票，标签是它随后一个月的收益。模型要为横截面排序，即指出哪些股票将胜过哪些股票，无需猜准下个月收益的绝对水平。因此贯穿全篇的核心指标为**信息系数**（IC）：先逐月计算预测排序与实际排序之间的秩相关，再跨月汇总。
#
# 特征涵盖异象文献所用的类别，包括估值比率、盈利能力、投资和资产增长、动量与反转、规模，以及 beta 和特质波动率等风险度量。通过滞后处理，特征向量仅使用企业截至决策日确已披露的信息。列名与数量取决于特征文件，下方会直接打印。
#
# 排名只有可用于交易才有价值，成本假设让这一约束变得具体。配置声明的每条腿成本区间足以覆盖大型高流动性股票与小型低流动性股票的差别，而多空十分位数组合每月再平衡时，两条腿都要支付成本。因此第 5 节的十分位数组间收益差图以这个区间为参照。

# %%
features_path = CASE_DIR / "features" / "financial.parquet"
feature_cols = [
    c
    for c in pl.scan_parquet(features_path).collect_schema().names()
    if c not in {DATE_COL, ENTITY_COL} and not c.startswith("fwd_")
]
# 显示文字：特征文件：`{features_path.name}`
print(f"feature file: {features_path.name}")
# 显示文字：各模型族均可使用的特征数：`{len(feature_cols)}`
print(f"characteristics available to every family: {len(feature_cols)}")
# 显示文字：前十项：`{', '.join(feature_cols[:10])}`
print(f"first ten: {', '.join(feature_cols[:10])}")

# %%
all_labels_metrics = load_all_metrics(CASE_STUDY, label=None).filter(pl.col("label").is_not_null())
all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
# 显示文字：`{all_metrics.height}` 行指标记录，标签为 `{PRIMARY_LABEL}`，跨 `{len(families_present)}` 个模型族
print(
    f"{all_metrics.height} metric rows on {PRIMARY_LABEL} across {len(families_present)} families"
)

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    # 显示文字：`{fam:16s}`：`{configs:3d}` 个配置，`{checkpoints:3d}` 个检查点
    print(f"  {fam:16s} {configs:3d} configurations {checkpoints:3d} checkpoints")

# %%
best_per_family = best_model_per_family_fast(all_metrics)
# 显示文字：各模型族中 IC 最高的配置：
print("Highest-IC configuration per family:")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"]))

# %%
# 只为各族 IC 最高的配置加载原始预测。因果模型发布的是处理效应，没有逐股打分，因此在此排除，第 7 节将读取其专表。
representative_preds = []

for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    preds = load_predictions(
        CASE_STUDY,
        family=family,
        label=PRIMARY_LABEL,
        config_name=config,
        checkpoint_value=checkpoint,
    )
    if preds.height > 0:
        representative_preds.append(preds)
        # 显示文字：`{family}`/`{config}`：`{preds.height:,}` 条预测
        print(f"  {family}/{config}: {preds.height:,} predictions")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    # 各 Parquet 写入程序所用的时间戳类型不一致，连接前先统一。
    if best_preds[DATE_COL].dtype == pl.String:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).str.to_datetime())
    elif best_preds[DATE_COL].dtype == pl.Date:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).cast(pl.Datetime("ms")))
    # 显示文字：已加载 `{best_preds.height:,}` 条预测，覆盖 `{len(representative_preds)}` 个模型族
    print(f"\n{best_preds.height:,} predictions loaded across {len(representative_preds)} families")
    # 显示文字：已评分的股票数：`{best_preds[ENTITY_COL].n_unique():,}`
    print(f"names scored: {best_preds[ENTITY_COL].n_unique():,}")
else:
    best_preds = pl.DataFrame()
    raise RuntimeError(f"No predictions could be loaded for {CASE_STUDY} / {PRIMARY_LABEL}")

# %%
fold_ranges = (
    best_preds.filter(pl.col("fold_id").is_not_null())
    .group_by("fold_id")
    .agg(
        pl.col(DATE_COL).min().cast(pl.Date).alias("val_start"),
        pl.col(DATE_COL).max().cast(pl.Date).alias("val_end"),
    )
    .sort("fold_id")
)
print(fold_ranges)

# %% [markdown]
# <a id="figure-1-cross-validation-timeline"></a>
#
# ### 图 1：交叉验证时间线

# %%
plot_cv_timeline(fold_ranges, n_splits, holdout_start)

# %% [markdown]
# 每折在固定长度的窗口上训练，再用随后一年进行验证。各窗口依次向过去回推，因此最小的折索引对应最近的一年。上表列出了每折确切的验证时段。配置中声明的留出年份没有出现在任何一折中。本案例的所有模型选择，包括本笔记本中的全部分析，都未使用该年的数据。
#
# 这条时间线有助于避免把某个窗口里碰巧出现的好表现当作普遍结果。若一个模型只有在信贷市场冻结的那一年才能排准股票的横截面收益，它所说明的是那一年的情况。十个不同的验证窗口覆盖扩张、危机和复苏时期，有了这样的覆盖，才能把模型族之间的表现差异归因于模型族本身。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了什么？
#
# 比较前先明确哪些结果可比。并非每个模型族都对所有标签进行过训练，更重要的是，它们产出的数值含义各异。本案例包含三类：
#
# - **预测型。** 线性模型、GBM 和表格深度学习都将特征映射到预期收益，并以据此得到的秩相关评分。
# - **结构型。** 潜在因子估计器旨在解释面板的协方差和定价结构，也会给出逐股分数并计算 IC，但其拟合目标并非排名。
# - **因果型。** 双重机器学习对声明的一组混杂因素进行正交化处理后，估计某个指定处理对结果的效应。输出的是带标准误的效应量，与上述数值不在同一量纲。
#
# 若强行统一排名，就会把预测、拟合的因子结构和处理效应放在一起比较。下方的覆盖图把它们区分开，第 7 节按结构与因果方法各自的评价标准报告证据。

# %%
EVIDENCE_TYPE = {
    "linear": "predictive",
    "gbm": "predictive",
    "tabular_dl": "predictive",
    "deep_learning": "predictive",
    "latent_factors": "structural",
    "causal_dml": "causal",
}
SOURCE_NOTEBOOK = {
    "linear": "05_linear",
    "gbm": "06_gbm",
    "tabular_dl": "07_tabular_dl",
    "deep_learning": "07_tabular_dl",
    "latent_factors": "08_latent_factors",
    "causal_dml": "09_causal_dml",
}

coverage = (
    all_labels_metrics.group_by(["family", "label"])
    .agg(
        pl.col("config_name").n_unique().alias("n_configs"),
        pl.col("ic_mean").max().alias("best_ic"),
    )
    .with_columns(
        notebook=pl.col("family").replace(SOURCE_NOTEBOOK),
        evidence=pl.col("family").replace(EVIDENCE_TYPE),
    )
    .sort(["family", "label"])
)

# 显示文字：各模型族分别拟合了哪些标签：
print("Which family was fitted on which label:")
print(coverage.select(["notebook", "family", "label", "evidence", "n_configs"]))

# %%
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
labels_by_family = (
    coverage.group_by("family").agg(pl.col("label").n_unique().alias("n_labels")).sort("family")
)
all_labels = sorted(coverage["label"].unique().to_list())

# 显示文字：本案例中接受过训练的所有标签：`{', '.join(all_labels)}`
print(f"labels trained anywhere in this case study: {', '.join(all_labels)}")
# 显示文字：在 {PRIMARY_LABEL} 上有指标记录的模型族：`{primary_coverage.height}`
print(f"families carrying metrics on {PRIMARY_LABEL}: {primary_coverage.height}")
print(labels_by_family)

# %% [markdown]
# 表中有两点影响后续的全部分析。
#
# 第一是哪些族出现了。某族没有记录，意味着没有在这个面板上拟合，不能据此判断方法优劣。要检查某估计器是否原计划纳入，请查笔记本开头打印的已声明潜在因子清单。
#
# 第二是标签列。某族在多个标签上拟合时，相同特征和相同折被用来回答略有不同的问题：预测原始远期收益、缩尾后削弱极端变动影响的收益，或者将涨跌作为二分类。第 6 节利用这一点区分关于模型与关于标签的结论。
#
# 因果模型完全不出现在这张图中。它将结果写入单独的数据表，而非预测指标表，正好体现其独立的评价维度。

# %% [markdown]
# <a id="3-headline-comparative-view"></a>
#
# ## 3. 主要比较结果
#
# 下方取各族在主标签上 IC 最高的配置，为其构造 HAC 置信区间。该区间比点估计更重要。月度横截面 IC 有自相关，朴素标准误会低估不确定性；HAC 校正可以给出样本所支持的较宽区间。
#
# 先看 `covers_zero` 列。某族区间若覆盖零，则无论点估计是多少，都尚未证明它在该标签上提取到信号。给这类模型排名，只是在给一个样本中的噪声排序。当区间确实分开时，排名才具有意义。

# %% tags=["results"]
family_leaders = (
    all_metrics.filter(pl.col("ic_mean_daily").is_not_null() & (pl.col("ic_se_hac") > 0))
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("family", maintain_order=True)
    .first()
    .select(
        "family",
        "config_name",
        "checkpoint_value",
        "ic_mean_daily",
        "ic_se_hac",
        "ic_t_hac",
        ci_lo=pl.col("ic_mean_daily") - 1.96 * pl.col("ic_se_hac"),
        ci_hi=pl.col("ic_mean_daily") + 1.96 * pl.col("ic_se_hac"),
    )
    .with_columns(covers_zero=(pl.col("ci_lo") <= 0) & (pl.col("ci_hi") >= 0))
    .sort("ic_mean_daily", descending=True)
)
# 显示文字：参与比较的模型族数：`{family_leaders.height}`
print(f"families compared: {family_leaders.height}")
# 显示文字：覆盖零的区间数：`{family_leaders.get_column('covers_zero').sum()}`
print(f"intervals covering zero: {family_leaders.get_column('covers_zero').sum()}")
family_leaders

# %% [markdown]
# 上表是本笔记本的核心结果，余下部分考察能在多大程度上据此外推。
#
# 如果某族区间不含零，说明它在面板中发现了横截面信号，区间宽度衡量精度。如果区间含零，就无法在此标签上区分该族最高 IC 配置与无信号的情况，名次不构成证据。结构模型同样如此，另须记住潜在因子估计器原本就没有以最大化这一指标为目标。
#
# 比较还不完全对称。各族都是按随后构造区间的同一指标，从本族全部已声明配置中选出头名。搜索的配置越多，选择越容易抬高点估计，这个区间没有为该过程校正。因此应更谨慎地解读宽网格模型族；第 2 节打印的配置数说明了搜索规模。

# %% [markdown]
# <a id="which-model-families-extract-the-most-signal"></a>
#
# ### 哪些模型族提取的信号最多？
#
# 跨折均值掩盖了它的来源。以下两图按验证窗口展开相同比较，先画出所有模型族在每折的热力图，再给出分布。

# %%
fold_ic = fold_performance_matrix(best_preds, date_col=DATE_COL)

# %% [markdown]
# <a id="figure-2-fold-by-model-performance-heatmap"></a>
#
# ### 图 2：各模型在各折的表现热力图

# %%
model_labels, fold_cols, matrix = plot_fold_heatmap(fold_ic)

# %%
family_stats = (
    fold_ic.group_by("model_label")
    .agg(
        pl.col("ic_mean").mean().alias("mean_ic"),
        pl.col("ic_mean").median().alias("median_ic"),
        pl.col("ic_mean").std().alias("std_ic"),
        pl.col("ic_mean").min().alias("worst_fold"),
        pl.col("ic_mean").max().alias("best_fold"),
        (pl.col("ic_mean") > 0).mean().alias("pct_positive"),
        pl.col("ic_mean").count().alias("n_folds"),
    )
    .sort("mean_ic", descending=True)
)
print(family_stats)

# %% [markdown]
# 先逐列读热力图。一列代表一个验证窗口；若整列一起偏深或偏浅，说明那一年所有模型族面对的市场都较难或较易。要分辨模型族，则看各行的符号能否跨窗口保持，以及表现最差的窗口会跌到多低。
#
# 表中 `pct_positive` 列更直接地回答同一个问题。某族在大多数窗口都为正，说明信号有机会跨越市场状态变化；若十折中正负各半，则无论平均值多大，看上去仍与无信号时抛硬币的结果一致。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 随时间变化的稳定性
#
# 平均 IC 与逐折记录有时会给出不同印象。后者更能体现实盘持有的体验：若平均值靠两个格外出色的窗口支撑，交易者在其余八个窗口可能大失所望。

# %% [markdown]
# <a id="figure-3-fold-performance-distribution-by-model-family"></a>
#
# ### 图 3：各模型族逐折表现的分布

# %%
plot_fold_boxplot(fold_ic)

# %% tags=["results"]
stability = (
    fold_ic.group_by("model_label")
    .agg(
        pl.col("ic_mean").median().alias("median_fold_ic"),
        (pl.col("ic_mean") > 0).sum().alias("folds_positive"),
        pl.col("ic_mean").count().alias("folds"),
        pl.col("ic_mean").min().alias("worst_fold_ic"),
    )
    .with_columns(majority_positive=pl.col("folds_positive") * 2 > pl.col("folds"))
    .sort("median_fold_ic", descending=True)
)
# 显示文字：各折 IC 中位数为正的模型族数：`{(stability['median_fold_ic'] > 0).sum()}`
print(f"families with a positive median fold IC: {(stability['median_fold_ic'] > 0).sum()}")
# 显示文字：在多数折中表现为正的模型族数：`{stability['majority_positive'].sum()}`
print(f"families positive in a majority of folds: {stability['majority_positive'].sum()}")
stability

# %% [markdown]
# 箱线图与表格分别回答稳定性的两个方面：箱体显示头寸配置规则必须吸收的波动范围，表格显示符号判断正确的频率，这关系到是否值得交易这个信号。
#
# 箱体宽而中位数为正，表示可能仍值得交易但应缩小头寸；箱体虽窄却以零为中心，则图形再整齐也看不到信号。若某族最差一折远低于其他族，它存在可能在另一个十年的回测中暴露的尾部风险，因此应把 `worst_fold_ic` 与中位数并排阅读。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 汇总 IC 表明排序好于随机，但这还不足以证明排序可用。还需做两项诊断：
#
# 1. **单调性。** 按预测分数将股票分为十组，实际收益是否随分组提高？多空十分位数组合需要这样的排序，而最高组和最低组的收益差必须足以支付交易成本。
# 2. **多样性。** 各模型族的横截面排名是不同还是接近一致？若两个模型给出几乎相同的排序，就组合预测的目的而言，它们相当于一个模型。

# %%
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask)
    if model_preds.height == 0:
        continue

    buckets = prediction_bucket_monotonicity(model_preds, N_BUCKETS, DATE_COL)
    if buckets.height > 0:
        bucket_results[family] = buckets

# %% [markdown]
# <a id="figure-4-prediction-bucket-monotonicity"></a>
#
# ### 图 4：预测分组的单调性

# %%
unconditional_mean = float(best_preds["y_true"].mean())
plot_bucket_monotonicity(
    bucket_results, N_BUCKETS, unconditional_mean=unconditional_mean, cost_range=cost_range
)

# %% tags=["results"]
round_trip_lo, round_trip_hi = 2 * cost_range[0], 2 * cost_range[1]
spread_rows = []
for family, buckets in bucket_results.items():
    top = buckets.filter(pl.col("bucket") == N_BUCKETS)["mean_return"]
    bottom = buckets.filter(pl.col("bucket") == 1)["mean_return"]
    if top.len() == 0 or bottom.len() == 0:
        continue
    spread_bps = (top[0] - bottom[0]) * 10_000
    spread_rows.append(
        {
            "family": family,
            "top_decile_bps": top[0] * 10_000,
            "bottom_decile_bps": bottom[0] * 10_000,
            "spread_bps": spread_bps,
            "clears_low_cost": spread_bps > round_trip_lo,
            "clears_high_cost": spread_bps > round_trip_hi,
        }
    )

# 显式声明模式，因为 `pl.DataFrame([])` 没有任何列，排序时会报错。上面有可能跳过每一个模型族，例如新建登记库通常没有任何分组预测。无法建表时应报告这一事实。
decile_spreads = pl.DataFrame(
    spread_rows,
    schema={
        "family": pl.Utf8,
        "top_decile_bps": pl.Float64,
        "bottom_decile_bps": pl.Float64,
        "spread_bps": pl.Float64,
        "clears_low_cost": pl.Boolean,
        "clears_high_cost": pl.Boolean,
    },
).sort("spread_bps", descending=True)
# 显示文字：往返成本假设：每次再平衡 `{round_trip_lo}` 至 `{round_trip_hi}` 个基点
print(f"round-trip cost assumption: {round_trip_lo} to {round_trip_hi} bps per rebalance")
if decile_spreads.is_empty():
    # 显示文字：有分组十分位数收益差的模型族数：0
    print("families with a bucketed decile spread: 0")
else:
    # 显示文字：收益差超过低成本端的模型族数：`{decile_spreads['clears_low_cost'].sum()}`
    print(
        f"families whose spread clears the low-cost end: {decile_spreads['clears_low_cost'].sum()}"
    )
    # 显示文字：收益差超过高成本端的模型族数：`{decile_spreads['clears_high_cost'].sum()}`
    print(
        f"families whose spread clears the high-cost end: {decile_spreads['clears_high_cost'].sum()}"
    )
decile_spreads

# %% [markdown]
# 这里的收益差是毛值，需要与成本列对照才能判断能否形成可交易策略。若只胜过低成本端，信号能否赚钱就取决于实际交易哪些股票：流动性好的大盘股对应区间的低端，而小型低流动性股票的单腿成本假设会翻倍。
#
# 中间各组是否单调与首尾差距大小是不同问题，应从图中判断。如果模型只分得清两端却打乱中部，它只学会了识别横截面尾部，这比完整排名的用途更窄，也更脆弱。将两条腿与图中无条件均值比较，可以判断收益差由多头、空头还是两者共同贡献。

# %%
corr_matrix, corr_labels = prediction_correlation_matrix(
    best_preds, date_col=DATE_COL, entity_col=ENTITY_COL
)

# %% [markdown]
# <a id="figure-5-prediction-correlation-across-models"></a>
#
# ### 图 5：模型之间的预测相关性

# %%
plot_correlation_matrix(corr_matrix, corr_labels)

# %% [markdown]
# 相关矩阵是决定是否组合模型族的依据。若两组预测相关性低，它们对同一个月提供不同判断，平均后可抵消部分误差而不太损失均值。若高度相关，则是重复表达相同判断，在较昂贵的模型上所花的代价很可能只是重复获得较便宜模型已有的信息。
#
# 各族对特征到收益的映射形状有不同假设，因而预期能产生多样性。惩罚线性模型使用一个全局线性组合；提升树利用单项特征的阈值及其交互拼出阶梯函数；表格网络在混合特征前先学习每项特征的平滑变换；潜在因子估计器则对面板拟合低维因子结构，按个股暴露打分，并不直接建模收益。相同输入上应用了不同归纳偏置，若预测仍然一致，更可能是数据促成了这种一致。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 增加模型复杂度有多大帮助？
#
# 发布中间检查点的模型族允许我们观察验证 IC 如何随训练推进，让模型容量与过拟合之间的取舍直接显现。

# %%
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
cp_families = (
    cp_data.group_by("family")
    .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
    .filter(pl.col("n_cp") > 1)["family"]
    .to_list()
    if cp_data.height > 0
    else []
)
# 显示文字：发布了多个检查点的模型族数：`{cp_families}`
print(f"families publishing more than one checkpoint: {cp_families}")

# %% [markdown]
# <a id="figure-6-learning-curves"></a>
#
# ### 图 6：学习曲线

# %%
plot_learning_curves(cp_data, cp_families)

# %% [markdown]
# 应关注三种形状，各有不同应对方式。
#
# 先升后平，表示增加容量已无收益，应保留平台上最省算力的检查点。先升后降，表示模型开始拟合特定折的噪声，应在拐点提前停止。从第一个检查点起就平坦，表示该族立即找到了它能发现的内容；以结构目标而非验证 IC 为拟合目标的估计器常出现这种形状。
#
# 不同族的检查点轴不可横向比较。一次提升迭代、一个训练轮次和一轮交替最小二乘代表不同工作量，因此要逐族读曲线。

# %% [markdown]
# <a id="which-features-drive-the-forecasts"></a>
#
# ### 哪些特征驱动预测？
#
# 单次拟合得到的特征重要性只是个例。若某项特征在十个向前滚动的折中反复表现出重要性，而每一折都用不同的十年数据拟合，这就为该特征携带持久信息提供了证据，说明这种信息并非某一种市场状态所特有。
#
# 有提升树模型文件时，可以直接从树中读取特征重要性。没有这些文件时，下面的备用方法逐折计算每项特征与领先模型族自身评分之间的秩相关。这种方法提供的证据较弱，因为它只能说明哪些特征与模型给出的排序相关，不能据此确定模型实际使用了哪些特征。若某项特征与模型真正依赖的特征高度相关，它在这项诊断中的得分也会同样高。

# %%
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)
importance_source = "gbm booster gain"

if gbm_importance is None:
    leader = family_leaders.row(0, named=True)
    leader_family, leader_config = leader["family"], leader["config_name"]
    importance_source = f"rank correlation with {leader_family}/{leader_config} scores"
    # 显示文字：未发布提升树模型文件，改用 `{importance_source}`。
    print(f"No booster files published. Falling back to {importance_source}.")

    features_df = pl.read_parquet(features_path)
    if features_df[DATE_COL].dtype == pl.String:
        features_df = features_df.with_columns(pl.col(DATE_COL).str.to_datetime())
    # 特征与预测 Parquet 文件的时间戳类型和时间单位均不一致；两个不同时间单位的日期时间列连接时会报错，因此先将特征侧统一为预测侧采用的类型和单位。
    features_df = features_df.with_columns(pl.col(DATE_COL).cast(best_preds[DATE_COL].dtype))

    leader_preds = best_preds.filter(
        (pl.col("family") == leader_family) & (pl.col("config_name") == leader_config)
    )
    merged = leader_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

    importance_rows = []
    for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
        fold_data = merged.filter(pl.col("fold_id") == fold)
        for feat in feature_cols:
            vals = fold_data[[feat, "y_score"]].drop_nulls()
            if vals.height > 50:
                corr, _ = spearmanr(vals[feat].to_numpy(), vals["y_score"].to_numpy())
                importance_rows.append(
                    {
                        "config_name": leader_config,
                        "fold_id": int(fold),
                        "feature": feat,
                        "importance": abs(float(corr)),
                    }
                )

    if importance_rows:
        gbm_importance = pl.DataFrame(importance_rows).with_columns(
            (
                pl.col("importance") / pl.col("importance").max().over(["config_name", "fold_id"])
            ).alias("importance_norm")
        )
        top_features = (
            gbm_importance.group_by("feature")
            .agg(pl.col("importance_norm").mean().alias("mean_imp"))
            .sort("mean_imp", descending=True)
            .head(TOP_N_FEATURES)["feature"]
            .to_list()
        )
        gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))

if gbm_importance is not None and gbm_importance.height > 0:
    # 显示文字：重要性来源：`{importance_source}`
    print(f"importance source: {importance_source}")
    # 显示文字：`{gbm_importance['feature'].n_unique()}` 项特征，覆盖 `{gbm_importance['fold_id'].n_unique()}` 折
    print(
        f"{gbm_importance['feature'].n_unique()} characteristics across "
        f"{gbm_importance['fold_id'].n_unique()} folds"
    )
else:
    # 显示文字：无法为本案例计算特征重要性。
    print("No feature importance could be computed for this case study.")

# %% [markdown]
# <a id="figure-7-feature-importance-stability-heatmap"></a>
#
# ### 图 7：特征重要性稳定性热力图

# %%
plot_feature_importance_heatmap(gbm_importance, TOP_N_FEATURES)

# %% tags=["results"]
if gbm_importance is not None and gbm_importance.height > 0:
    n_folds_imp = gbm_importance["fold_id"].n_unique()
    top5_per_fold = (
        gbm_importance.sort(["fold_id", "importance_norm"], descending=[False, True])
        .group_by("fold_id", maintain_order=True)
        .head(5)
    )
    persistence = (
        top5_per_fold.group_by("feature")
        .agg(pl.len().alias("folds_in_top5"))
        .with_columns(share_of_folds=pl.col("folds_in_top5") / n_folds_imp)
        .sort("folds_in_top5", descending=True)
    )
    # 显示文字：在 `{n_folds_imp}` 折中至少有一折进入前五的特征数：`{persistence.height}`
    print(
        f"characteristics reaching the top five in at least one of {n_folds_imp} folds: "
        f"{persistence.height}"
    )
    # 显示文字：每折都进入前五的特征数：`{(persistence['folds_in_top5'] == n_folds_imp).sum()}`
    print(
        f"characteristics in the top five in every fold: "
        f"{(persistence['folds_in_top5'] == n_folds_imp).sum()}"
    )
    persistence.head(10)

# %% [markdown]
# 若某特征几乎每折都进前五，说明它在十个不同的十年训练窗口中反复发挥相同作用，这已是该诊断能够给出的最强证据。仅在一折出现，则主要反映该折的情况。
#
# 曾进入前五的特征总数也有意义。数量接近五，说明各时期的排序主要由同几项特征驱动，其余特征贡献较小；若远大于五，则重要性随市场状态轮换，难以用一个很小的子集覆盖全样本。

# %% [markdown]
# <a id="6-heterogeneity-labels-and-regimes"></a>
#
# ## 6. 异质性：标签与市场状态
#
# 相同的特征与折可用于回答不同问题。下面的森林图仅展示回归标签，因为分类标签按另一维度评分。把 AUC 与 IC 画在同一面板中比较会混淆含义。

# %%
regression_labels = [
    lbl
    for lbl in [setup["labels"]["primary"], *setup["labels"]["variants"]]
    if not lbl.startswith("fwd_class")
]
multi_rows = []
for lbl in regression_labels:
    lbl_metrics = all_labels_metrics.filter(pl.col("label") == lbl)
    for fam in lbl_metrics["family"].unique().to_list():
        fam_data = lbl_metrics.filter(pl.col("family") == fam)
        rank1 = fam_data.sort("ic_mean_daily", descending=True, nulls_last=True).head(1)
        if rank1.height == 0:
            continue
        r = rank1.row(0, named=True)
        if r.get("ic_mean_daily") is None:
            continue
        multi_rows.append(
            {
                "label": lbl,
                "family": fam,
                "config_name": r["config_name"],
                "ic_mean_daily": r["ic_mean_daily"],
                "ic_ci_lo": r.get("ic_ci_lo"),
                "ic_ci_hi": r.get("ic_ci_hi"),
                "ic_t_hac": r.get("ic_t_hac"),
            }
        )

multi_label_df = pl.DataFrame(multi_rows)
multi_label_df

# %%
plot_label_horizon_forest(
    multi_label_df,
    families=sorted(all_labels_metrics["family"].unique().to_list()),
    labels=regression_labels,
    label_display={lbl: lbl for lbl in regression_labels},
    title="Winsorizing the label moves some families across zero",
)

# %% tags=["results"]
label_evidence = (
    multi_label_df.filter(pl.col("ic_ci_lo").is_not_null() & pl.col("ic_ci_hi").is_not_null())
    .with_columns(excludes_zero=(pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))
    .sort("ic_mean_daily", descending=True, nulls_last=True)
)
by_label = (
    label_evidence.group_by("label")
    .agg(
        pl.len().alias("families"),
        pl.col("excludes_zero").sum().alias("intervals_excluding_zero"),
    )
    .sort("label")
)
# 显示文字：有区间的标签与模型族组合数：`{label_evidence.height}`
print(f"{label_evidence.height} label-and-family pairs carry an interval")
# 显示文字：其中不含零的组合数：`{label_evidence['excludes_zero'].sum()}`
print(f"{label_evidence['excludes_zero'].sum()} of them exclude zero")
print(by_label)
label_evidence.select(
    "label", "family", "config_name", "ic_mean_daily", "ic_ci_lo", "ic_ci_hi", "excludes_zero"
)

# %% [markdown]
# 应在同一模型族内跨标签比较。若某族在一个标签上的区间不含零、在另一个上却覆盖零，说明标签处理完成了模型本身未能做到的事。缩尾会限制那些对平方误差目标影响过大的极端月收益，让原本受其牵制的模型族得到更干净的拟合目标。
#
# 这直接关系到交易对象。若信号只在缩尾标签上显著高于零，它主要描述横截面中的主体部分，使用它的策略也应交易这部分。把同一结果作为原始收益标签的证据，是将一个问题的可信度挪给另一个问题。
#
# 若某族在两个标签上的区间表现相似，则说明它已具有缩尾带来的稳健性，通常是因为其自身的损失函数对尾部不敏感。
#
# <a id="regime-conditional-performance"></a>
#
# ### 不同市场状态下的表现
#
# 横截面可预测性会变动。股票大致同步涨跌时难以排序；股票分化时，同一个模型有更多可用差异。下面逐月衡量实际收益的横截面离散度，将高于样本中位数的月份标为高离散期。这是对当前样本的事后划分，并非交易者当时就能使用的状态标签，因此用于诊断信号出现在哪里，不能直接据此在模型族间切换。

# %%
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask)
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_results.append(regime_ic.with_columns(pl.lit(family).alias("family")))

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="figure-8-conditional-performance-by-volatility-regime"></a>
#
# ### 图 8：各波动状态下的条件表现

# %%
plot_regime_bars(regime_df)

# %% [markdown]
# 若某个模型族在不同市场状态下的柱高相近，说明其信号不依赖市场动荡，部署起来更让人放心。若信号完全来自高离散度组，则说明该族的平均 IC 来自少数月份，基于该信号的策略在大多数月份表现平平，只在少数时候集中发挥作用。
#
# 这种状态划分还可用来核对第 4 节的逐折记录。如果某个模型族表现较弱的折恰好对应低离散度年份，那么两项诊断描述的是同一现象，按已实现收益的横截面离散度调整仓位就是自然的应对方式。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构与因果证据
#
# 潜在因子与因果模型的输出虽然都能排版在 IC 旁边，数值含义却不同。本节采用它们各自适用的标准报告。

# %% [markdown]
# <a id="latent-factors"></a>
#
# ### 潜在因子
#
# 笔记本开头列出了配置中为本面板声明的估计器。每个估计器都在横截面上拟合一个低维因子结构，再根据个股对这些因子的暴露程度打分。其中，条件自编码器和监督自编码器采用神经网络。IPCA 将公司特征线性映射为因子载荷。随机折现因子估计器拟合定价核，并报告自身的夏普比率，作为内部诊断指标。
#
# 上面的 IC 比较纳入了这些估计器的评分，因为可以用 IC 评价这些评分的排序能力，尽管 IC 并非其拟合目标。即使某个估计器的 IC 置信区间包含零，它也已经按要求拟合了因子结构，只是未能给出有面板数据支持的横截面排序。
#
# 逐折诊断以训练运行的哈希值为键，因此需要根据指标表中的配置名称，查出生成相应结果的那次训练运行的哈希值。

# %%
lf_runs = (
    all_metrics.filter(pl.col("family") == "latent_factors")
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("config_name", maintain_order=True)
    .first()
    .select("config_name", "training_hash", "ic_mean_daily")
    .sort("ic_mean_daily", descending=True, nulls_last=True)
)

lf_extras = {}
for row in lf_runs.iter_rows(named=True):
    extras = load_fold_extras(CASE_STUDY, row["training_hash"])
    if extras:
        lf_extras[row["config_name"]] = extras

# 显示文字：在此标签上拟合的潜在因子估计器：
print("Latent-factor estimators fitted on this label:")
print(lf_runs)
# 显示文字：成功取回逐折诊断的估计器：`{sorted(lf_extras)}`
print(f"\nper-fold diagnostics recovered for: {sorted(lf_extras)}")
missing_extras = sorted(set(lf_runs["config_name"]) - set(lf_extras))
if missing_extras:
    # 显示文字：未写入 fold_extras.json 的估计器：`{missing_extras}`
    print(f"no fold_extras.json written by: {missing_extras}")

# %% [markdown]
# <a id="ipca-characteristic-loadings"></a>
#
# #### IPCA 的特征载荷
#
# IPCA 估计一个矩阵，将各项特征映射为各潜在因子的载荷。沿某一因子的列向下读，就能看到它由哪些特征组成，这是潜在因子模型族对第 5 节特征重要性问题最接近的回答。

# %%
if "ipca" in lf_extras:
    last_fold = lf_extras["ipca"][-1]
    gamma = np.array(last_fold["gamma"])
    n_chars, n_factors = gamma.shape
    # 显示文字：gamma：`{n_chars}` 项特征 × `{n_factors}` 个因子，第 `{last_fold['fold_id']}` 折
    print(f"gamma: {n_chars} characteristics x {n_factors} factors, fold {last_fold['fold_id']}")
    # 显示文字：收敛：`{last_fold['converged']}`，共迭代 `{last_fold['iterations']}` 次
    print(f"converged: {last_fold['converged']} after {last_fold['iterations']} iterations")

    # 估计器拟合前会在特征矩阵前方插入截距列（ml4t.models.latent_factors.ipca._augment_chars）。因此 gamma 的行数比特征文件的列数多一，每项特征的行位置都比它在特征清单中的位置向下移一行。
    instrument_names = ["intercept", *feature_cols]
    if len(instrument_names) != n_chars:
        raise ValueError(
            f"gamma carries {n_chars} instruments but the feature file plus an intercept "
            f"gives {len(instrument_names)}; the loadings cannot be labelled"
        )

    n_top = min(10, n_chars)
    n_panels = min(3, n_factors)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5), layout="tight")
    axes = np.atleast_1d(axes)
    for k, ax in enumerate(axes):
        col = gamma[:, k]
        top_idx = np.argsort(np.abs(col))[-n_top:][::-1]
        names = [instrument_names[i][:25] for i in top_idx]
        vals = col[top_idx]
        ax.barh(
            range(n_top),
            vals,
            color=[COLORS["blue"] if v > 0 else COLORS["negative"] for v in vals],
        )
        ax.set_yticks(range(n_top))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(f"Factor {k + 1}")
        ax.invert_yaxis()
    # 显示文字：没有任何一个 IPCA 因子由少数几个特征主导
    fig.suptitle("No IPCA factor is dominated by a handful of characteristics")
    fig.tight_layout()
else:
    # 显示文字：IPCA 未为此标签发布逐折诊断。
    print("IPCA published no fold diagnostics for this label.")

# %% [markdown]
# 载荷描述 IPCA 找到的因子结构，自身不能说明该结构是否能预测收益。预测问题由第 3 节的 IPCA 区间回答，两者彼此独立：因子模型可以很好地描述面板协方差，却不比随机猜测更擅长给下月收益排序。

# %% [markdown]
# <a id="autoencoder-training-convergence"></a>
#
# #### 自编码器训练收敛情况
#
# 两种自编码器逐折记录每个训练轮次的损失。若十条曲线都下降并稳定在相近位置，说明优化器在不同的十年窗口中完成了相似的工作。只有先满足这个前提，才较有理由把 IC 的折间差异归因于数据。

# %%
for model_name in ["cae", "sae"]:
    if model_name not in lf_extras:
        continue
    fig, ax = plt.subplots(figsize=(8, 4), layout="tight")
    plotted = 0
    for fold in lf_extras[model_name]:
        # CAE 将两种记录写入同一份历史：逐轮的训练记录点，以及只含验证损失、没有训练损失的检查点记录。
        history = [point for point in (fold.get("train_history") or []) if "train_loss" in point]
        if not history:
            continue
        epochs = [point["epoch"] for point in history]
        losses = [point["train_loss"] for point in history]
        ax.plot(epochs, losses, alpha=0.4, color=COLORS["blue"])
        plotted += 1
    ax.set_xlabel("Epoch")
    # 显示文字：训练损失
    ax.set_ylabel("Training loss")
    # 显示文字：`{model_name.upper()}` 的训练损失在每一折均下降，没有发散
    ax.set_title(f"{model_name.upper()} training loss falls in every fold and none diverges")
    ax.legend([f"{plotted} folds"], loc="upper right")
    fig.tight_layout()

# %% [markdown]
# <a id="stochastic-discount-factor-sharpe-ratios"></a>
#
# #### 随机折现因子的夏普比率

# %%
if "sdf" in lf_extras:
    sharpes = [e["sdf_sharpe"] for e in lf_extras["sdf"] if e.get("sdf_sharpe") is not None]
    if sharpes:
        # 显示文字：SDF 在 `{len(sharpes)}` 折中的样本内夏普比率：
        print(f"SDF in-sample Sharpe across {len(sharpes)} folds:")
        # 显示文字：均值 `{np.mean(sharpes):.3f}`，标准差 `{np.std(sharpes):.3f}`
        print(f"  mean {np.mean(sharpes):.3f}, std {np.std(sharpes):.3f}")
        # 显示文字：范围 `{min(sharpes):.3f}` 至 `{max(sharpes):.3f}`
        print(f"  range {min(sharpes):.3f} to {max(sharpes):.3f}")
else:
    # 显示文字：SDF 未为此标签发布逐折诊断。
    print("SDF published no fold diagnostics for this label.")

# %% [markdown]
# 上述夏普比率是估计器在拟合数据上评估自身目标所得，不能作为可交易结果。它用来检查收敛：若在十折中定价核的夏普比率稳定，说明估计器每折都解决了相似的问题。至于这个核能否对下月横截面排序，要看第 3 节的 SDF 行；两种答案不同并不矛盾。

# %% [markdown]
# <a id="causal-dml"></a>
#
# ### 因果双重机器学习（DML）
#
# [`09_causal_dml`](09_causal_dml.ipynb) 回答的问题与本案例其他笔记本不同。它利用机器学习，从指定处理特征和远期收益中分别剔除一组指定混杂因素的影响，然后估计该处理对收益的效应。输出是带标准误的效应量，以及基于置换的反驳检验结果，因此存放在独立登记表中。
#
# 因果运行标识涵盖行数上限、开发窗口、折的安排和安慰剂设计。因此改变上限后重跑会新增一行。各行都是真实运行，但若干运行可以共用同一配置名称。为了明确本案例当前的因果证据，下表对每个标签仅展示当前生效的唯一标识，并单列已被取代的行数。

# %% tags=["results"]
declared_causal = load_configs(CASE_STUDY, PRIMARY_LABEL, "causal_dml")[0]
DECLARED_LABELS = [setup["labels"]["primary"], *setup["labels"].get("variants", [])]

# `causal_runs` 以因果哈希为键，标识涵盖行数上限、开发截止点、随机种子、折与安慰剂设计，远比配置名称具体。登记库在两个配置名下为同一标签保存了六行，其中四行名称与声明相同，却同时报告正效应与负效应。因此按名称选择会把旧运行和当前运行并排列出，仿佛应一并权衡。`CausalResult.one` 可解析出给定标签及层级下唯一生效的标识，这才是本表应展示的运行。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    recorded = conn.execute("SELECT count(*) FROM causal_runs").fetchone()[0]
    attempted = {r[0] for r in conn.execute("SELECT DISTINCT label FROM causal_runs")}


# 结构化模式推出前，规格将估计目标的三个字段平铺在 `params` 下；之后将相同三项嵌套在 `computation` 下。表中仍有两种格式，所以应按每行实际格式读取字段。
def _spec_field(spec, section, name):
    computation = spec.get("computation")
    if computation is not None:
        return computation.get(section, {}).get(name)
    return spec.get("params", {}).get(name, spec.get(name))


causal_rows = []
unresolved = {}
for label in [lbl for lbl in DECLARED_LABELS if lbl in attempted]:
    try:
        result = CausalResult.one(study, label=label, execution_tier=EXECUTION_TIER)
    except ValueError as exc:
        unresolved[label] = str(exc)
        continue
    causal_rows.append(
        {
            "label": label,
            "causal_hash": result.hash[:12],
            "treatment": _spec_field(result.spec, "estimand", "treatment"),
            "n_folds": _spec_field(result.spec, "cv", "n_folds"),
            "max_samples": _spec_field(result.spec, "analysis_population", "max_samples"),
            "n_obs": result.metrics["n_obs"],
            "dml_effect": result.metrics["dml_effect"],
            "dml_se_hac": result.metrics["dml_se_hac"],
            "p_value_hac": result.metrics["p_value_hac"],
            "naive_effect": result.metrics["naive_effect"],
            "confounding_bias_pct": result.metrics["confounding_bias_pct"],
            "refutation_p": result.metrics["refutation_p"],
            "refutation_class": result.metrics["refutation_class"],
        }
    )

if causal_rows:
    causal_df = pl.DataFrame(causal_rows).sort("label")
    causal_df = causal_df.with_columns(significant_hac=pl.col("p_value_hac") < 0.05)
    # 显示文字：声明的因果配置：`{declared_causal['config_name']}`
    print(f"declared causal configuration: {declared_causal['config_name']}")
    # 显示文字：有当前有效因果标识的标签：`{causal_df.height}` 个，已运行 `{len(attempted)}` 个
    print(f"labels carrying a current causal identity: {causal_df.height} of {len(attempted)} run")
    # 显示文字：表中另外已被取代的行数：`{recorded - causal_df.height}`
    print(f"superseded rows also in the table: {recorded - causal_df.height}")
    # 显示文字：通过 HAC 推断门槛的数量：`{causal_df['significant_hac'].sum()}`
    print(f"clearing the HAC inference gate: {causal_df['significant_hac'].sum()}")
    # 反驳检验的判定来自共享推导逻辑；若抽样次数未知或少到无论如何都无法拒绝原假设，就不作判定。此处若只将 p 值与阈值比较，会把检验力不足的运行报告为通过。
    for verdict, n in sorted(causal_df["refutation_class"].value_counts().rows()):
        # 显示文字：通过安慰剂反驳检验门槛的数量 — `{verdict}`：`{n}`
        print(f"clearing the placebo refutation gate - {verdict}: {n}")
    causal_df
else:
    # 显示文字：对于因果阶段已运行的所有标签，都没有当前有效的因果标识。
    print("No current causal identity for any label the causal stage ran.")
for label, why in unresolved.items():
    print(f"unresolved: {label}: {why}")

# %% [markdown]
# 作出因果主张前必须通过两道检验，它们可能因不同原因失败。
#
# 第一道直接对估计值作推断，标准误允许同月不同公司之间相关。上表将朴素估计与正交化估计之差列为混杂偏差百分比，它说明 DML 调整了多少原本应归于已声明混杂因素的表面关联。这个百分比以调整后的估计为分母，故当该估计接近零时能无限放大，单独无法说明任何一个效应的绝对大小。请同时看上表中量纲相同的两个效应量。
#
# 第二道是安慰剂检验。将处理历史置换后重新估计效应，再考察真实运行的 HAC t 统计量在置换分布中的位置。要比较 t 统计量而非效应，因为置换会解除处理与控制变量的联系，处理残差保留几乎全部方差，而该方差恰是第二阶段效应的分母。若比较效应，各安慰剂结果会除以比实际观测更大的数，压窄原假设分布，使检验更容易通过。安慰剂 p 值接近一不能证明没有效应，它表示估计落在安慰剂分布中无法作为支持证据的一端，原始笔记本对此有明确说明。两道检验不能替代对方，仅通过一道不能得出因果结论。
#
# 因果估计也不作为回测输入。交易分数由预测型模型族提供。因果估计描述在特定混杂因素集合条件下，一个特征对收益的作用；它不为横截面排序，也不参与上述排名。

# %% [markdown]
# <a id="calibration-are-prediction-intervals-honest"></a>
#
# ### 校准：预测区间的覆盖率可靠吗？
#
# IC 只告诉我们排序是否正确，不能说明模型对自身误差大小的把握。这里测量的宽度是 `conformal_weighted` 配置器用于定仓的宽度：对每家公司，以截至 `t - h` 已知的全部绝对残差进行校准；若该公司残差过少，退回所有公司混合后的分位数。若某次决策的绝对残差落入该半宽内，就算作被覆盖；`n_uncalibrated` 统计未通过任何预热期的决策数。
#
# `h` 为定仓滞后量，本案例中为一步，标签的预测跨度却为零；只有本案例存在这一区别。每行的日期标在赚取收益的那个月，因此结果并未伸展到该行之后；但取得该收益的头寸是在上月末确定的，定仓时还不能使用当行残差。
#
# 随后给出两项指标。实际覆盖率低于名义水平，表示区间过窄、模型过度自信；高于名义水平则表示相反，较安全但浪费宽度。宽度以对应实际结果的标准差为单位，所以不同尺度的模型族也可比较。若两个模型覆盖率同样准确，区间较窄者提供了更多信息。
#
# 应将它视为对残差离散程度的诊断。分割保形预测的有限样本覆盖保证（Vovk 等，2005；Lei 等，2018）要求校准残差与评估残差可交换，但收益残差不满足；配置流程也不读取区间或覆盖水平。每行代表本族在主标签上 IC 最高的配置，因为此时还没有回测，只能按模型指标排名。后续筛选流程的所有选择阶段都依据验证期回测夏普比率排名。

# %%
conformal_df = conformal_coverage_diagnostic(CASE_STUDY, label=PRIMARY_LABEL)
conformal_df

# %% tags=["results"]
if conformal_df.height > 0:
    calibration = (
        conformal_df.with_columns(
            coverage_gap_pp=(pl.col("empirical_coverage") - pl.col("nominal_level")) * 100
        )
        .select(
            "family",
            "config_name",
            "nominal_level",
            "empirical_coverage",
            "coverage_gap_pp",
            "mean_interval_width_frac_std",
        )
        .sort(["nominal_level", "coverage_gap_pp"])
    )
    under = calibration.filter(pl.col("coverage_gap_pp") < 0).height
    # 显示文字：已测量的模型族与覆盖水平组合：`{calibration.height}`
    print(f"{calibration.height} family-and-level combinations measured")
    # 显示文字：其中实际覆盖率低于名义水平的组合：`{under}`
    print(f"{under} of them cover less often than nominal")
    # 显示文字：最大不足：`{calibration['coverage_gap_pp'].min():.1f}` 个百分点，最多超出：`{calibration['coverage_gap_pp'].max():.1f}` 个百分点
    print(
        "largest shortfall: "
        f"{calibration['coverage_gap_pp'].min():.1f} pp, "
        f"largest excess: {calibration['coverage_gap_pp'].max():.1f} pp"
    )
    calibration

# %% [markdown]
# 先按族，再按水平看偏差的符号。某族若在所有水平皆覆盖不足，说明其残差尾部比校准分位数所假定的更厚，修正前不应以其区间定仓。覆盖过高的族则以更宽的区间换取了并不需要的安全余量。
#
# 各水平上的模式反映残差分布的形状。若名义水平越高，偏差越小，说明分布中心附近的残差比远端尾部更不符合校准预期，这常见于尖峰收益分布。若偏差随水平增加而扩大，问题相反且更严重，因为风险限额正是针对远端尾部设置的。

# %% [markdown]
# <a id="8-pre-backtest-judgment-and-handoff"></a>
#
# ## 8. 回测前的判断与交接
#
# 下表将每个模型族的证据合并为一行，有意不设推荐列。哪些预测能进入回测，除统计表现还取决于成本、容量与授权范围；汇集证据是为了让读者自行判断。

# %% tags=["results"]
synthesis_rows = []

for row in family_leaders.iter_rows(named=True):
    family, config = row["family"], row["config_name"]
    label_key = f"{family}/{config}"
    fam_folds = fold_ic.filter(pl.col("model_label") == label_key)

    spread = decile_spreads.filter(pl.col("family") == family)["spread_bps"]
    synthesis_rows.append(
        {
            "family": family,
            "config": config,
            "ic": row["ic_mean_daily"],
            "ci_lo": row["ci_lo"],
            "ci_hi": row["ci_hi"],
            "interval_excludes_zero": not row["covers_zero"],
            "folds_positive": int((fam_folds["ic_mean"] > 0).sum()) if fam_folds.height else None,
            "folds": fam_folds.height or None,
            "worst_fold_ic": float(fam_folds["ic_mean"].min()) if fam_folds.height else None,
            "spread_bps": float(spread[0]) if spread.len() else None,
        }
    )

# 理由与上面的 `decile_spreads` 相同：空的 `family_leaders` 产生空行列表，据此建立的数据框没有可用于排序或筛选的列。
synthesis = pl.DataFrame(
    synthesis_rows,
    schema={
        "family": pl.Utf8,
        "config": pl.Utf8,
        "ic": pl.Float64,
        "ci_lo": pl.Float64,
        "ci_hi": pl.Float64,
        "interval_excludes_zero": pl.Boolean,
        "folds_positive": pl.Int64,
        "folds": pl.Int64,
        "worst_fold_ic": pl.Float64,
        "spread_bps": pl.Float64,
    },
).sort("ic", descending=True)
if synthesis.is_empty():
    # 显示文字：有领先配置行的模型族数：0
    print("families with a leader row: 0")
else:
    # 显示文字：区间不含零的模型族数：`{synthesis['interval_excludes_zero'].sum()}`
    print(f"families with an interval excluding zero: {synthesis['interval_excludes_zero'].sum()}")
    # 显示文字：区间不含零且收益差超过低成本端往返费用的模型族数：`{synthesis.filter(pl.col('interval_excludes_zero') & (pl.col('spread_bps') > round_trip_lo)).height}`
    print(
        "families with an interval excluding zero and a spread above the low-cost round trip: "
        f"{synthesis.filter(pl.col('interval_excludes_zero') & (pl.col('spread_bps') > round_trip_lo)).height}"
    )
synthesis

# %% [markdown]
# <a id="how-to-read-the-synthesis"></a>
#
# ### 如何阅读综合结果
#
# 各列按权衡证据的顺序排列。
#
# **`interval_excludes_zero` 是必须通过的第一道筛选。** 未通过的模型族尚未在此标签上显示出横截面信号。换一个标签或许仍值得拟合，第 6 节提供了判断依据，但仅凭一个点估计不足以让它进入回测。
#
# **`folds_positive` 和 `worst_fold_ic` 决定这些结果有多可信。** 两者说明区间背后的表现是持续稳定还是集中在少数时期，以及表现最差的年份究竟有多糟。依靠两个格外出色的折通过第一道筛选，与在九个折中取得正 IC，所提供的证据不同。
#
# **`spread_bps` 决定能否据此交易。** 即使十分位组收益差小于往返成本，统计上可信的排名仍揭示了面板数据中的真实规律，但据此构建的策略扣除成本后就会亏损。到了这一列，判断信号就不再只是统计问题。
#
# **本表不列因果估计结果，也不应将其纳入。** 因果估计回答的问题不同，输出也不同，因此第 7 节单独报告。
#
# <a id="how-the-forecasts-are-used-downstream"></a>
#
# ### 下游如何使用预测
#
# - **按十分位数分组。** 每月按 `y_score` 排名，做多最高十分位组，做空最低十分位组。前面的单调性图正是为这种组合构建方式绘制的。
# - **分数加权。** 在每个十分位组内，按分数的绝对大小配置仓位。若分数能反映信号强弱，这种加权方式比等权更有利；若分数只能反映先后顺序，这样加权就会适得其反。
# - **模型组合。** 预测相关性较低的模型族适合考虑取平均。判断依据是图 5 中的实测相关性，不能只看模型架构听起来有多不同。
#
# <a id="what-this-notebook-does-not-establish"></a>
#
# ### 本笔记本尚未确定的问题
#
# - **收益差能否覆盖实际成本模型给出的成本。** 此处对十分位组收益差统一采用一个单腿成本区间。[`14_costs`](14_costs.ipynb) 使用的成本模型会根据股票和具体交易调整成本。
# - **组合是否受容量限制。** 十分位分组没有考虑在不推动股价的前提下，一只小盘股能交易多少。
# - **空头标的能否借到。** 多空收益差假定最低十分位组的每只股票都能以合理费率借来卖空，而这一假设恰恰在该组最难成立。
# - **股票池是否不受幸存者偏差影响。** 筛选遵循学术惯例，没有重建各历史时点的指数成分。
#
# **下一步：** [`11_backtest`](11_backtest.ipynb) 根据这些预测模拟交易，[`12_portfolio_management`](12_portfolio_management.ipynb) 确定头寸大小，[`17_strategy_analysis`](17_strategy_analysis.ipynb) 报告策略从头到尾的表现。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **比较模型族要比较区间。** 第 3 节的 `covers_zero` 列将确已显示信号的族与名次仅反映本次样本的族区分开来。只看点估计会得出置信区间并不支持的排名。
# 2. **配置网格中的选择有代价。** 各族头名是按随后构造区间的同一项指标选出的，搜索配置越多，头名的点估计越容易被抬高。第 2 节的配置数说明了这一效应的规模。
# 3. **平均 IC 与逐折记录回答不同的问题。** 第 4 节给出每个模型族判断对方向的频率及最差窗口的表现，这些才是部署策略后实际会经历的情况。
# 4. **标签也是模型的一部分。** 对目标缩尾会改变哪些模型族显著高于零，若信号只出现在变换后的标签上，结论就只适用于横截面主体部分，不能套在原始标签上。
# 5. **拟合好结构与排准收益，是两种成就。** 潜在因子估计器的评分维度并非其拟合目标，因此第 7 节的收敛诊断可能正常，IC 区间却仍覆盖零。
# 6. **因果估计单独评价，要通过两道门槛。** HAC 推断与安慰剂反驳检验彼此独立，两者都须通过。因果估计值或未通过检验的情况，均不决定哪些预测进入回测。
# 7. **统计可信的排名还需检验可交易性。** 十分位数收益差必须能覆盖声明区间内的往返成本，可信的排名才有机会成为值得模拟的策略。
#
# **下一步：** [`11_backtest`](11_backtest.ipynb) 将把这些预测用于模拟
# 交易。
