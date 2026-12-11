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
# <a id="etf-models-compared-which-of-these-signals-is-real"></a>
#
# # 比较 ETF 模型：哪些信号经得起检验？
#
# 前面七篇笔记本已在同一个面板上拟合模型，涉及五个模型族和两种标签期限。每篇都根据自己事先列明的候选配置报告结果。**它们都回答不了自己比其他方法表现如何**，因为当时都看不到其他方法的结果。
#
# 本篇就是为了解答这一问题。我们读取本案例登记的全部预测集，在同一尺度上展示各模型族的表现及其不确定性，并问三个问题：信号有多强？在不同滚动前推验证折中是否一致？各模型族发现的是同一种规律，还是不同的规律？
#
# **这是一个跨资产面板，因此这里的“信号”有不同的含义。** 候选 ETF 包括股票行业基金、国家或地区基金、债券基金、商品基金和货币基金。模型需要排序的不是哪些公司被错误定价，而是当前市场在为哪些宏观风险敞口提供回报。每只基金本身已经分散投资，可供模型挖掘的个体特有变动比单只股票少；与个股横截面相比，这个面板上的横截面信息系数较小，原因就在这里。
#
# **本篇不做筛选。** 选择依据是验证期回测夏普比率最高，具体在 [`14_backtest`](14_backtest.ipynb) 中对本篇描述的全部候选执行。这里的每个数都取自验证折，而案例走到这一步时，这些验证折已经被反复查阅。留出集只在 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 中打开一次。
#
# **学习目标**
#
# - 根据置信区间比较模型族，而非只看名次。
# - 区分平均信息系数与它背后的逐折一致性。
# - 判断两个模型族找到的是相同还是不同的信号，并说明结果意味着什么。
# - 说明为什么解读结构性证据和因果证据时，要与预测排名分开。
#
# **对应书中章节**：本篇承接第三部分（模型，第 11 至 15 章）与第四部分（策略实现，第 16 至 20 章）。各章的案例洞察笔记本横跨多个案例比较同一个模型族；本篇则在同一案例中比较所有模型族。
#
# **前置条件**：先运行 [`06_linear`](06_linear.ipynb) 至 [`12_causal_dml`](12_causal_dml.ipynb)，本篇读取它们登记的结果；另见 [`05_evaluation`](05_evaluation.ipynb)，其中定义了计算本篇所有数值所用的滚动前推验证折。
#
# **写出内容**：无。本篇不拟合模型、不登记运行，也不打开留出集。

# %%
# 中文说明
# 在同一面板上比较所有已登记的 ETF 模型族，不从中挑选模型。
"""Compare every registered ETF model family on one panel, without selecting among them."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import CausalResult, open_study, split_unpublished_members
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
    plot_label_horizon_forest,
    plot_learning_curves,
    plot_regime_bars,
)
from case_studies.utils.notebook_render import (
    conformal_coverage_diagnostic,
    fold_heatmap_with_ci,
    headline_forest_plot,
    holdout_decay_table,
    selection_adjusted_leader_table,
)
from case_studies.utils.registry import load_prediction_index
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
REGIME_WINDOW = 63
# 下文虽然不读取这两个名称，这里仍要保留二者的绑定：测试框架正是据此强制启用预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会明确查找这两个名称。缺少它们时，正式数据分支会就地重新生成文件，而 CI 检出的仓库并不具备所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 先打开研究实例，再解析任何路径或读取登记库。在预览模式下，打开实例会激活工作区，并在整个进程内重设 `ML4T_OUTPUT_DIR`；后续每次调用 `get_case_study_dir` 都会以此为准。若预先建立 `CASE_DIR` 或指标表，它们将指向发布版登记库，而后续操作却读取预览版登记库。

# %%
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
n_assets = setup["universe"]["n_assets"]
costs = setup["costs"]
per_share_usd = costs["per_share"]
default_half_spread_usd = costs["default_half_spread_usd"]
# 在分组单调性图上叠加成本区间需要使用基点，而本案例按每股多少美分计价。这两个数分别代表候选范围中流动性最好的大基金和行业基金两端。
COST_RANGE_BPS = [5, 15]

# 显示文字：案例研究：`{CASE_STUDY}`
print(f"Case Study: {CASE_STUDY}")
# 显示文字：投资范围：`{n_assets}` 只 ETF（股票、债券、商品、外汇、行业基金）
print(f"  Universe: {n_assets} ETFs (equities, bonds, commodities, FX, sectors)")
# 显示文字：标签：`{PRIMARY_LABEL}`（每月再平衡）
print(f"  Label: {PRIMARY_LABEL} (monthly rebalancing)")
# 显示文字：交叉验证：`{n_splits}` 个滚动窗口折，训练长度 = `{train_size}`，验证长度 = `{val_size}`
print(f"  CV: {n_splits} rolling-window folds, train={train_size}, val={val_size}")
# 显示文字：留出期：从 `{holdout_start}` 开始
print(f"  Holdout: {holdout_start} onwards")
# 显示文字：交易成本：每股 $`{per_share_usd:.4f}`，加上分层计收的半点差（超大型基金 0.5 美分、行业基金 1 美分、默认 `{default_half_spread_usd * 100:.0f}` 美分）
print(
    f"  Trading costs: ${per_share_usd:.4f}/share + tiered half-spread "
    f"(mega 0.5¢, sector 1¢, default {default_half_spread_usd * 100:.0f}¢)"
)

# %% [markdown]
# <a id="1-the-prediction-problem-and-the-shape-of-the-evidence"></a>
#
# ## 1. 预测目标与证据的构成
#
# **目标为 `fwd_ret_21d`**：即决策日之后 21 个交易日的总回报率。对每只基金做出预测，再在每次再平衡时对当期基金作横截面排序。回测将构建持有排名靠前基金并逐月再平衡的策略。因此，模型最需要预测正确的是同一日期各基金的相对次序，而非某一只基金收益率的绝对值。指标相应采用信息系数（IC）：先按日期计算预测收益与实现收益的横截面秩相关，再对各日期取平均。
#
# 这个面板的形状在本书中不常见。时间点远多于基金数，与个股横截面的情形相反，这也使潜在因子方法在这里具备应用条件。一百只基金可分为股票行业、债券、商品、货币等具有经济含义的类别，呈现出低秩结构，因此少数共同波动就有望解释它们的收益变化。
#
# 所有特征均从价格派生，包括一周至一年各期限的动量、经自身波动率调整的动量、波动率本身、技术指标和收益率曲线斜率。这里没有基本面数据，也没有另类数据；模型发现的任何规律都只涉及价格历史。
#
# 上面打印的计数来自 `config/setup.yaml` 及本次运行的产物，描述的是实际运行情况，而非照抄撰写本篇时恰好成立的数字。

# %% [markdown]
# **这里描述的是每个模型族的哪一代结果？** `prediction_metrics` 是目录表，本身不记录版本沿革。某篇模型笔记本重新拟合时，会用相同的候选集合名称发布新一代结果，被替换的旧一代仍留在表中，记录完整，在未变动的模式版本下也仍显示为有效。因此只读目录，会把同一模型族列两遍：一遍是当前发布版，一遍是旧版。下文选作模型族代表的配置，就可能误选到已经退役的版本。
#
# `split_unpublished_members` 改为查询候选集合的版本沿革，并打印排除的记录，而非悄悄丢弃；这样读者可以回到登记库核对数量。
#
# 它问的是记录是否**属于当前集合**，而非是否已经退役。前者更严格，也是 [`14_backtest`](14_backtest.ipynb) 已经用来界定扫描范围的条件。二者的差别在于那些从未被任何候选集合列入的标识：有些记录早在笔记本声明候选集合之前就已写入，没有任何集合负责将其退役。因此只按退役状态筛选会将它们放行，让它们在下文各项比较中代表整个模型族，却始终不在选择规则的视野内。本登记库实测有 60 条这样的记录；写入它们的笔记本后来均已纳入研究边界，并使用正式标识重新发布。

# %% [markdown]
# **指标表里有记录，不等于有资格参与选择。** 本节读取的 `prediction_metrics` 列出所有评过分的预测集。[`14_backtest`](14_backtest.ipynb) 扫描的是 `load_prediction_index`；后者会因指标表看不出的原因排除某些行，例如旧一代标识已被替代、某一折的预测退化成常数，或者缺少相应产物。如果某个模型族只在前者出现，本篇会报告它，却永远不会交易它。于是，读者从本篇得到的比较范围可能比选择规则实际评估的模型族更多。下面会把两个集合都打印出来，明确标出差异，无须读者自行比对名单。

# %%
# 阶段 1：读取所有标签的预计算指标，用于检查覆盖情况和比较多个标签。
all_labels_metrics = load_all_metrics(CASE_STUDY, label=None).filter(pl.col("label").is_not_null())

_generations = split_unpublished_members(study, all_labels_metrics)
all_labels_metrics = _generations.live
# 显示文字：已登记的指标行数：`{_generations.live.height + _generations.retired.height:,}`
print(f"Registered metric rows: {_generations.live.height + _generations.retired.height:,}")
if _generations.retired.is_empty():
    # 显示文字：不属于任何当前已发布集合的记录：无
    print("Not published by any current population: none")
else:
    # 显示文字：不属于任何当前已发布集合的记录数：`{_generations.retired.height:,}`
    print(f"Not published by any current population: {_generations.retired.height:,}")
    print(
        _generations.retired.group_by("family", "config_name")
        .agg(n=pl.len())
        .sort("n", descending=True)
    )

all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
# 显示文字：预计算指标：共 `{all_metrics.height}` 项，覆盖 `{len(families_present)}` 个模型族
print(f"Pre-computed metrics: {all_metrics.height} entries across {len(families_present)} families")

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    best_ic = sub["ic_mean"].max()
    best_ic_text = f"{best_ic:+.4f}" if best_ic is not None else "n/a"
    # 显示文字：`{fam:20s}`　`{configs:3d}` 个配置　`{checkpoints:3d}` 个检查点　最佳 IC = `{best_ic_text}`
    print(
        f"  {fam:20s}  {configs:3d} configs  {checkpoints:3d} checkpoints  best IC={best_ic_text}"
    )

# 检查覆盖是否完整。`causal_dml` 不在这一集合中，因为它的结果写入 `causal_runs`，从不写入 `prediction_metrics`，原因见下文的因果 DML 一节。如果把它列在这里，每次运行都会报告一处无论怎样拟合都不可能补齐的缺口。
EXPECTED_FAMILIES = {"linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"}
missing = EXPECTED_FAMILIES - set(families_present)
# 已评分并不意味着可参与选择。候选索引无法访问的模型族会在这里列出，但永远不会投入交易。
SELECTABLE_FAMILIES = set(
    load_prediction_index(CASE_STUDY, label=PRIMARY_LABEL, split="validation")["family"]
    .unique()
    .to_list()
)
reported_only = sorted(set(families_present) - SELECTABLE_FAMILIES)

if missing:
    # 显示文字：已评分：`{len(families_present)}`/`{len(EXPECTED_FAMILIES)}` 个预测模型族。缺少：`{', '.join(sorted(missing))}`
    print(
        f"\nSCORED: {len(families_present)}/{len(EXPECTED_FAMILIES)} forecasting families. "
        f"Missing: {', '.join(sorted(missing))}"
    )
    # 显示文字：补齐缺失的模型族后，下文的建议可能会改变。
    print("  Recommendations below may change when missing families are added.")
else:
    # 显示文字：下文对全部 `{len(EXPECTED_FAMILIES)}` 个预测模型族进行了评分。
    print(f"\nAll {len(EXPECTED_FAMILIES)} forecasting families are scored below.")
# 显示文字：回测阶段可参与选择的模型族：`{', '.join(sorted(SELECTABLE_FAMILIES))}`
print(f"Selectable by the backtest stages: {', '.join(sorted(SELECTABLE_FAMILIES))}")
if reported_only:
    # 显示文字：已评分但不可选：`{', '.join(reported_only)}`。这些模型族已登记并评分，但回测的任何阶段都无法访问它们，因此实际进入交易比较的是 `{len(SELECTABLE_FAMILIES)}` 个模型族，而不是 `{len(families_present)}` 个。
    print(
        f"SCORED BUT NOT SELECTABLE: {', '.join(reported_only)}. Registered, scored, and "
        "unreachable from every backtest stage, so the traded comparison is over "
        f"{len(SELECTABLE_FAMILIES)} families rather than {len(families_present)}."
    )

# %%
# 各模型族的最佳模型
best_per_family = best_model_per_family_fast(all_metrics)

print("\nBest model per family:")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"]))

# %%
# 阶段 2：仅为约 5 个最佳模型加载原始预测，不读取全部 47M+（4700 多万）条预测。
representative_preds = []

for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    # 按哈希值读取，不按属性读取。模型族、配置和检查点三个属性并不能标识是哪一代结果；重新拟合前的退役记录会与当前记录具有完全相同的三个属性，若据此读取，两代数据就会被拼到一起。
    preds = load_predictions(
        CASE_STUDY,
        prediction_hash=row["prediction_hash"],
        family=family,
        label=PRIMARY_LABEL,
        config_name=config,
        checkpoint_value=checkpoint,
    )
    if preds.height > 0:
        representative_preds.append(preds)
        # 显示文字：已加载 `{family}`/`{config}`：`{preds.height:,}` 条预测
        print(f"  Loaded {family}/{config}: {preds.height:,} predictions")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    # 将 DATE_COL 统一转换为 Datetime（不同 Parquet 文件可能以 Date 或 String 存储）
    if best_preds.height > 0 and best_preds[DATE_COL].dtype == pl.String:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).str.to_datetime())
    elif best_preds.height > 0 and best_preds[DATE_COL].dtype == pl.Date:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).cast(pl.Datetime("ms")))
    # 显示文字：各模型族代表配置的预测总数：`{best_preds.height:,}`
    print(f"\nTotal representative predictions: {best_preds.height:,}")
else:
    best_preds = pl.DataFrame()
    # 显示文字：警告：未能加载任何原始预测
    print("WARNING: No raw predictions could be loaded")

# %%
# 用于时间线图的各折日期范围
if best_preds.height > 0:
    fold_ranges = (
        best_preds.filter(pl.col("fold_id").is_not_null())
        .group_by("fold_id")
        .agg(
            pl.col(DATE_COL).min().cast(pl.Date).alias("val_start"),
            pl.col(DATE_COL).max().cast(pl.Date).alias("val_end"),
        )
        .sort("fold_id")
    )

# %% [markdown]
# <a id="figure-1-cross-validation-timeline"></a>
#
# ### 图 1：交叉验证时间线

# %%
if best_preds.height > 0 and fold_ranges.height > 0:
    plot_cv_timeline(fold_ranges, n_splits, holdout_start)

# %% [markdown]
# 每一折都用固定的 10 年滚动窗口训练，再用紧接着的一年验证。各折按时间先后编号：第 0 折验证最早的一年（2016），第 7 折验证留出期之前的最后一年（2023），10 年训练窗口随之向前滚动。留出期（从 2024 年起）从不用于模型选择。
#
# 由于窗口固定为 10 年，不是不断扩展的窗口，每一折看到的训练数据量相同。各折不同的是验证年份所处的市场状态，例如 2020 年的新冠疫情冲击、2022 年的利率冲击。若一个模型只在少数几折中有效，它学到的可能是特定市场状态的规律，而非持续存在的结构。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了哪些模型？
#
# 比较结果之前，先列清哪些结果确实可以比较。并非所有模型族都在所有标签上训练过；五个建模章节提供的证据类型也不同：第 11 至 13 章产生预测，第 14 章提取潜在结构，第 15 章估计因果效应。把三类结果排进同一张榜单，等于拿三个不同问题的答案相互排名。

# %%
# 覆盖图：模型族 × 标签 × 证据类型
EVIDENCE_TYPE = {
    "linear": "predictive",
    "gbm": "predictive",
    "tabular_dl": "predictive",
    "deep_learning": "predictive",
    "latent_factors": "structural",
    "causal_dml": "causal",
}
FAMILY_CHAPTER = {
    "linear": "Ch11",
    "gbm": "Ch12",
    "tabular_dl": "Ch12",
    "deep_learning": "Ch13",
    "latent_factors": "Ch14",
    "causal_dml": "Ch15",
}

coverage = (
    all_labels_metrics.group_by(["family", "label"])
    .agg(
        pl.col("config_name").n_unique().alias("n_configs"),
        pl.col("ic_mean").max().alias("best_ic"),
    )
    .with_columns(
        chapter=pl.col("family").replace(FAMILY_CHAPTER),
        evidence=pl.col("family").replace(EVIDENCE_TYPE),
    )
    .sort(["family", "label"])
)

# 显示文字：覆盖图：模型族 × 标签
print("Coverage Map: Families × Labels")
print(coverage.select(["chapter", "family", "label", "evidence", "n_configs", "best_ic"]))

# %%
# 主要标签的覆盖情况汇总
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
predictive_families = primary_coverage.filter(pl.col("evidence") == "predictive")[
    "family"
].to_list()
structural_families = primary_coverage.filter(pl.col("evidence") == "structural")[
    "family"
].to_list()
causal_families = primary_coverage.filter(pl.col("evidence") == "causal")["family"].to_list()
all_labels = sorted(coverage["label"].unique().to_list())

# 显示文字：主要标签（`{PRIMARY_LABEL}`）：
print(f"\nPrimary label ({PRIMARY_LABEL}):")
# 显示文字：预测模型族：`{predictive_families}`
print(f"  Predictive families: {predictive_families}")
# 显示文字：结构模型族：`{structural_families or 'none'}`
print(f"  Structural families: {structural_families or 'none'}")
# 显示文字：因果模型族：`{causal_families or 'none'}`
print(f"  Causal families: {causal_families or 'none'}")
# 显示文字：已训练过的全部标签：`{all_labels}`
print(f"\nAll labels trained: {all_labels}")

# %% [markdown]
# 在做任何比较之前，覆盖图就是第一个结果。它告诉我们哪些模型族在哪些标签上拟合过。必须读取实际记录，不能想当然：一个从未拟合的模型族，和一个拟合过却没有产生有效信号的模型族，在结果表中可能看起来一样。
#
# 这三类证据并不是同一件事的三个等级。**预测模型族**根据一行特征预测收益，比较的是它们对横截面排序的能力。**结构模型族**估计低维因子结构，并由此产生预测；对策略而言有用的是 IC，因此它们可以与预测模型族比较 IC，但两者实际估计的对象不同。**因果证据**回答现实中某项干预的影响，不回答排名问题，故在第 7 节单独报告。三个问题不能用同一份排名来回答。
#
# 案例声明两种标签：`fwd_ret_21d` 对应逐月再平衡，`fwd_ret_5d` 对应逐周再平衡；上面的覆盖图表明，两者的覆盖程度不同。除非另有说明，本篇的跨模型族比较均使用主要标签。第 6 节才直接对照两种期限。

# %% [markdown]
# <a id="3-what-each-familys-leading-configuration-achieved"></a>
#
# ## 3. 各模型族的领先配置取得了什么结果？
#
# 比较从基准而非第一名开始。对特征矩阵做普通最小二乘回归，是最简单的尝试，没有正则化，也不引入非线性。如果它连一点信息系数都测不出来，那么复杂模型比较的可能是一个根本没有信号的问题；此时恰当的结论应该针对这个面板，而非针对模型本身。

# %%
# 线性基准
linear_metrics = all_metrics.filter(pl.col("family") == "linear")
if linear_metrics.height > 0:
    for name in ["ols", "ridge_a0.001", "ridge_a0.01", "ridge"]:
        baseline = linear_metrics.filter(pl.col("config_name") == name)
        if baseline.height > 0:
            ic = baseline["ic_mean"][0]
            std = baseline["ic_std"][0] if baseline["ic_std"][0] is not None else 0
            # 显示文字：线性基准（`{name}`）：
            print(f"Linear baseline ({name}):")
            # 显示文字：IC 均值：`{ic:+.4f}`
            # 显示文字：IC 均值：不适用
            print(f"  IC mean:  {ic:+.4f}" if ic is not None else "  IC mean:  n/a")
            if std > 0:
                # 显示文字：IC 标准差：`{std:.4f}`
                print(f"  IC std:   {std:.4f}")
                t_stat = (ic if ic is not None else 0) / (std / np.sqrt(n_splits))
                # 显示文字：t 统计量：`{t_stat:.1f}`（跨 `{n_splits}` 个验证折）
                print(f"  t-stat:   {t_stat:.1f} (across {n_splits} folds)")
            break

# %% [markdown]
# 此处只展示覆盖全部验证折的配置。如果某个配置在部分折上的预测退化为常数，这些折的日度 IC 就没有定义，`ic_n_days` 也会较短。它的均值只依据较少的折，与其他配置的均值并非同一个量。

# %%
_full_days = all_metrics["ic_n_days"].max()
forest_df = (
    all_metrics.filter(
        pl.col("ic_mean_daily").is_not_null(),
        pl.col("ic_n_days") == _full_days,
    )
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("family")
    .first()
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .select(
        "family",
        "config_name",
        "ic_mean_daily",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_n_days",
    )
)
# 显示文字：验证 IC 及 HAC 95% 置信区间（每个模型族取 IC 最高的配置）：
print("Validation IC with HAC 95% CI (highest-IC config per family):")
print(
    forest_df.select(
        "family",
        "config_name",
        pl.col("ic_mean_daily").round(4).alias("ic"),
        pl.col("ic_ci_lo").round(4).alias("ci_lo"),
        pl.col("ic_ci_hi").round(4).alias("ci_hi"),
        pl.col("ic_t_hac").round(2).alias("t_hac"),
        pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
    )
)

# %%
forest_fig = headline_forest_plot(
    forest_df,
    ic_col="ic_mean_daily",
    ci_lo_col="ic_ci_lo",
    ci_hi_col="ic_ci_hi",
    label_col="config_name",
    family_col="family",
    title=f"ETFs / {PRIMARY_LABEL}: daily-pooled IC with HAC 95% intervals",
)
_ic = forest_df["ic_mean_daily"]
# 显示文字：森林图每行表示一个模型族，展示该族最高的日度汇总信息系数及其 HAC 95% 置信区间。直接按数据框统计：共有 `{forest_df.height}` 个模型族，IC 范围为 `{_ic.min():+.4f}` 至 `{_ic.max():+.4f}`，其中 `{int((forest_df['ic_ci_lo'] > 0).sum())}` 个模型族的区间完全位于零以上。
show_with_alt(
    forest_fig,
    "Forest plot of each model family's highest daily-pooled information coefficient with its "
    "HAC 95% confidence interval, one row per family. Counted from the frame: "
    f"{forest_df.height} families, IC from {_ic.min():+.4f} to {_ic.max():+.4f}, "
    f"{int((forest_df['ic_ci_lo'] > 0).sum())} with an interval entirely above zero.",
)

# %% [markdown]
# **区间是结果，点估计是对区间的概括。** 上图每一行展示一个模型族中 IC 最高的配置及其 Driscoll–Kraay 95% 置信区间。之所以这样构造区间，是因为这些 IC 是根据期限重叠的标签计算的日度相关系数，相邻各日的 IC 彼此依赖，普通标准误会严重偏小。
#
# 依次看三点：
#
# - **哪些区间不包含零。** 对这些模型族，面板数据支持其具有信号的判断。区间跨零的模型族，其点估计方向为正，但无论在表中排第几，都无法与无信号的情形区分。
# - **哪些区间彼此重叠。** 如果两个区间大幅重叠，数据就不足以确定两者的先后。把按点估计排序的表读成优劣排名，就是对两者的次序作出了区间并不支持的判断。
# - **是否有模型族明显有别于其他模型族。** 如果有，其结果就是这个面板所提供的各项证据中最强的一项，值得追问该模型族的做法有何不同。第 7 节正是从这个问题入手区分潜在因子模型的各个成员。
#
# **图中只展示覆盖完整的配置。** 有些配置在部分验证折上的预测退化为常数，典型例子是 L1 惩罚过强、所有系数都降为零的线性模型。这些折的日度 IC 无定义，因此该配置的平均 IC 只根据较少的折计算。将它与用全部验证折衡量的配置放在一起排名，就是在比较两个不同的量，所以这里直接将其排除，而非保留它并加上脚注。

# %% [markdown]
# <a id="fold-by-fold-not-on-average"></a>
#
# ### 逐折看表现，而非只看平均值
#
# 下面取每个模型族的领先配置，检查它在每一折的表现。若最高的平均 IC 只来自一两个异常出色的窗口，该配置并不会因此更可信；只看均值无法分辨这两种情况。

# %%
# 根据原始预测构建“验证折 × 模型族”的 IC 矩阵
fold_ic = (
    fold_performance_matrix(best_preds, date_col=DATE_COL)
    if best_preds.height > 0
    else pl.DataFrame()
)

# %% [markdown]
# <a id="fold-by-family-with-the-uncertain-cells-muted"></a>
#
# ### 按折和模型族展示，并将不确定的单元格置灰
#
# 当折内信息系数与零的差异缺乏可信度时，该单元格会被淡化。具体判断基于该折的 IC 及其折内离散程度，采用 5% 水平的双侧正态近似。保留颜色的格子表示 IC 相对于折内波动较大，这与平均 IC 最高的格子不是同一集合。

# %%
fold_heatmap_fig = fold_heatmap_with_ci(
    CASE_STUDY,
    label=PRIMARY_LABEL,
    title=f"ETFs / {PRIMARY_LABEL}: fold IC by family, muted where not credibly nonzero",
)
# 显示文字：折内信息系数热力图：每行一个模型族，每列一个滚动前推验证折。在 5% 水平上无法确认折内 IC 与零有差别的格子显示为灰色。
show_with_alt(
    fold_heatmap_fig,
    "Heatmap of the within-fold information coefficient, one row per model family and one column "
    "per walk-forward fold, with cells muted to grey where the within-fold IC is not credibly "
    "different from zero at the five percent level.",
)

# %%
# 各模型族的汇总统计量
if fold_ic.height > 0:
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
    # 显示文字：模型族表现汇总：
    print("Family performance summary:")
    print(family_stats)

# %% [markdown]
# **热力图回答了均值无法回答的问题。** 相同的平均 IC 可能来自两幅完全不同的图景：每一折都重复出现适度正值，或只有两折的正值很大、其余各折毫无表现。前者是面板具有的规律，后者只是两年的特征。沿一行横向阅读便能区分。
#
# 置灰的作用就是防止过度解读。如果相对于该折内部的离散程度，IC 与零并没有可信的差异，该格就变为灰色。因此，若某一行平均偏暖、绝大部分格子却是灰色，它的均值其实由少数保留颜色的格子支撑。
#
# 图下的分模型族表为同一问题提供了数值：`pct_positive` 是 IC 方向为正的频率；`worst_fold` 是最差年份的表现；`mean_ic` 与 `median_ic` 的差距可看出均值是否被某一折拉动。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 随时间变化的稳定性
#
# 由两个异常窗口支撑的平均 IC，与每个窗口都反复出现的平均 IC，可能数值相同，含义却不同。需要运行多年、又不能挑选将遇到哪种市场状态的策略，只有后者能提供确定头寸规模的依据，前者则是在押注特定年份。本节把两者区分开来。

# %% [markdown]
# <a id="the-spread-of-each-familys-fold-results"></a>
#
# ### 各模型族逐折结果的离散程度

# %%
plot_fold_boxplot(fold_ic)

# %% [markdown]
# 箱线图将每个模型族的八个折级 IC 放在同一尺度上。箱体表示四分位距，窄箱体意味着不同窗口给出的结果大致相同；下须所对应的年份，表示策略最难坚持持有的那一年。
#
# **如果必须在事先不知道市场状态的情况下部署策略，下须就是决定能否接受它的数值。** 均值很高但最差折很差的模型族，要求投资者押注会遇到哪些年份；均值适中但箱体紧凑的模型族，则在每年提供近似的表现，更能据此确定仓位。两者抽象地说并无绝对优劣；之所以要同时观察，就是因为平均 IC 会完全掩盖这个区别。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 除了总体 IC，还要检查预测的*结构*。有两个诊断问题：
#
# 1. **单调性**：更高的预测分数是否对应更高的实现收益？单调关系支持模型具有排序能力。
# 2. **多样性**：不同模型族产生的排名相似还是不同？族间相关性低意味着组合可能创造价值，相关性高则意味着继续增加复杂度的收益递减。

# %%
# 为每个模型族的最佳模型计算预测分组的单调性
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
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
plot_bucket_monotonicity(
    bucket_results,
    N_BUCKETS,
    unconditional_mean=best_preds["y_true"].mean() if best_preds.height > 0 else None,
    label_name="21-Day Return",
    cost_range=COST_RANGE_BPS,
)

# %% [markdown]
# 单调性图证实，各模型族确实具有排序能力。上文已为每一族计算最高组与最低组之间的收益差，以及优势与成本之比。实际含义是：使用该信号、选取排名前 N 只基金的策略，应倾向 ETF 候选范围中流动性较好的一端。最大规模基金的单边成本为 2–5 个基点，而主题 ETF 和国家或地区 ETF 的单边成本为 10–20 个基点。若组合不向更具流动性的工具倾斜，交易成本就会吃掉信号优势。

# %%
# 预测值的两两相关性
corr_matrix, corr_labels = (
    prediction_correlation_matrix(best_preds, date_col=DATE_COL, entity_col=ENTITY_COL)
    if best_preds.height > 0
    else (np.array([]), [])
)

# %% [markdown]
# <a id="figure-5-prediction-correlation-across-models"></a>
#
# ### 图 5：跨模型的预测相关性

# %%
plot_correlation_matrix(corr_matrix, corr_labels)

# %% [markdown]
# **预测相关矩阵能判断各模型族是否在做不同的事。** 两个模型即使架构不同，只要给出的排名几乎相同，实际就是同一种模型的两种实现，组合并无增益，保留较简单的一个即可。反之，若两者排名关联较弱，就说明它们对某些标的判断不同，组合可能优于任一单独模型。
#
# 这张矩阵是决策的输入，并非决策本身。模型组合在策略综合章节中进行，而且只会在通过信号阶段回测的模型族之间组合。即使这里的一对模型产生了看似有用的分歧，也可能只是其中一个模型没有任何信号。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 额外增加模型复杂度有多大帮助？
#
# 对于有检查点数据的模型，我们观察验证 IC 如何随训练推进而变化，据此辨认边际收益何时开始递减，以及增加训练轮次是否导致过拟合。

# %%
# 从预计算指标读取学习曲线（快速路径）
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
cp_families = (
    cp_data.group_by("family")
    .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
    .filter(pl.col("n_cp") > 1)["family"]
    .to_list()
    if cp_data.height > 0
    else []
)

# 显示文字：提供检查点数据的模型族：`{cp_families}`
print(f"Families with checkpoint data: {cp_families}")

# %% [markdown]
# <a id="figure-6-learning-curves"></a>
#
# ### 图 6：学习曲线

# %%
plot_learning_curves(cp_data, cp_families)

# %% [markdown]
# **检查点是配置标识的一部分，不只是训练过程的细节。** 曲线上的每个点都代表一套单独登记、具有自身哈希值的预测集。因此，选择检查点也是在选择模型，依据的是与选择架构相同的证据和选择规则。
#
# 看这些曲线是为了看形状。先上升后进入平台，说明额外训练的收益已递减，平台内选哪一点影响不大。先升后降，说明模型开始拟合特定训练窗口而非普遍结构，转折位置才是有用的读数。始终不离开零，则说明无论训练多久，这一配置都缺乏信号。
#
# 置信带解释了为何不能见到峰值就作选择：当置信带相对沿曲线的差异较宽时，最高的检查点与其相邻点并不能区分，只挑最大值就是在挑噪声。

# %% [markdown]
# <a id="which-features-the-forecasts-rest-on"></a>
#
# ### 预测依赖哪些特征？
#
# 单次拟合的特征重要性，只能讲述这一次拟合的情况。每个滚动前推验证折都反复出现的重要特征，才是关于面板的证据；只在一个折中重要、其他折却不重要的特征，说明模型找到的是局限在该窗口的规律。下面的热力图用于展示这个差别：整行持续为深色的特征才可信，只在某个位置颜色深并不够。

# %%
# 优先使用 GBM 提升器给出的特征重要性；不可用时，退而采用特征与预测值之间的相关性。
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)

if gbm_importance is None:
    # 备用方法：计算特征与预测之间的 IC（各特征与 y_score 的相关性）。
    # 显示文字：没有可用的 GBM 提升器文件，改算特征与预测值的相关性……
    print("No GBM booster files available. Computing feature-prediction correlation as fallback...")

    features_path = CASE_DIR / "features" / "financial.parquet"
    if features_path.exists() and best_preds.height > 0:
        features_df = pl.read_parquet(features_path)
        feat_cols = [c for c in features_df.columns if c not in [DATE_COL, ENTITY_COL]]

        # 将最佳线性模型的预测与特征表连接。
        linear_preds = best_preds.filter(pl.col("family") == "linear")
        if linear_preds.height > 0:
            # 转换为预测数据框自身的时间戳类型，不硬编码时间单位：Polars 遇到两个时间单位不同的日期时间列时会拒绝连接，不会自动扩宽其中一列的精度。
            timestamp_dtype = linear_preds.schema[DATE_COL]
            if features_df.schema[DATE_COL] == pl.String:
                features_df = features_df.with_columns(pl.col(DATE_COL).str.to_datetime())
            if features_df.schema[DATE_COL] != timestamp_dtype:
                features_df = features_df.with_columns(pl.col(DATE_COL).cast(timestamp_dtype))
            merged = linear_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

            # 按折计算每个特征与 y_score 的相关性
            importance_rows = []
            for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
                fold_data = merged.filter(pl.col("fold_id") == fold)
                for feat in feat_cols:
                    vals = fold_data[[feat, "y_score"]].drop_nulls()
                    if vals.height > 50:
                        from scipy.stats import spearmanr

                        corr, _ = spearmanr(vals[feat].to_numpy(), vals["y_score"].to_numpy())
                        importance_rows.append(
                            {
                                "config_name": "linear",
                                "fold_id": int(fold),
                                "feature": feat,
                                "importance": abs(float(corr)),
                            }
                        )

            if importance_rows:
                gbm_importance = pl.DataFrame(importance_rows)
                # 逐折归一化
                gbm_importance = gbm_importance.with_columns(
                    (
                        pl.col("importance")
                        / pl.col("importance").max().over(["config_name", "fold_id"])
                    ).alias("importance_norm")
                )
                # 筛选最重要的特征
                top_features = (
                    gbm_importance.group_by("feature")
                    .agg(pl.col("importance_norm").mean().alias("mean_imp"))
                    .sort("mean_imp", descending=True)
                    .head(TOP_N_FEATURES)["feature"]
                    .to_list()
                )
                gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))
                # 显示文字：已计算 `{len(top_features)}` 个特征在 `{merged['fold_id'].n_unique()}` 个折中的特征与预测相关性
                print(
                    f"Computed feature-prediction correlation for {len(top_features)} features across {merged['fold_id'].n_unique()} folds"
                )

if gbm_importance is not None and gbm_importance.height > 0:
    # 显示文字：特征重要性：`{gbm_importance['feature'].n_unique()}` 个特征 × `{gbm_importance['fold_id'].n_unique()}` 个折
    print(
        f"Feature importance: {gbm_importance['feature'].n_unique()} features × {gbm_importance['fold_id'].n_unique()} folds"
    )
else:
    # 显示文字：没有可用的特征重要性数据。
    print("Feature importance data not available.")

# %% [markdown]
# <a id="figure-7-feature-importance-stability-heatmap"></a>
#
# ### 图 7：特征重要性稳定性热力图

# %%
plot_feature_importance_heatmap(gbm_importance, TOP_N_FEATURES)

# %% [markdown]
# 已保存的 GBM 提升器不含特征名称，因此特征重要性热力图采用备用方法，即计算特征与预测值之间的 Spearman 秩相关。每一折的数值均归一化至 [0, 1]。在 8 个折中至少有 6 折进入前 5 名的特征，是较可信的信号来源；只出现一两次的特征很可能捕捉了特定市场状态下的噪声。
#
# 特征包括一周至一年各期限的动量、经自身波动率调整的动量、波动率本身、技术指标和收益率曲线斜率。使用备用方法时，测出的是该折中各特征与线性模型预测的吻合程度，并非模型对该特征的实际依赖程度；即使模型完全没有使用某个特征，只要它与模型确实使用的特征相关，得分也可能很高。

# %% [markdown]
# <a id="6-heterogeneity-labels-horizons-and-regimes"></a>
#
# ## 6. 异质性：标签、预测期限与市场状态
#
# 本节回答两个问题：期限缩短后，信号变强还是变弱？模型排名是否取决于市场状态？两者都影响策略设计。

# %% [markdown]
# <a id="the-same-families-at-a-shorter-horizon"></a>
#
# ### 缩短期限后比较相同的模型族
#
# 这里声明了两种标签期限：`fwd_ret_21d` 对应每月再平衡，`fwd_ret_5d` 对应每周再平衡。下图并列展示各模型族在每种期限上 IC 最高的配置及其 HAC 区间。格子标记为“no run”（未运行），表示这个模型族从未在该期限上拟合，不是拟合过却没有得到信号。
#
# 据此可以追问两点：哪个期限的横截面信号更强？两种期限下，各模型族的名次是否相同？如果某一族只在其中一个期限领先，它的优势便与该期限有关，不能归结为模型普遍更好。

# %%
multi_rows = []
for lbl in [PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL]:
    lbl_metrics = all_labels_metrics.filter(pl.col("label") == lbl)
    # 完整覆盖约束（见上方 forest_df）：排除只有部分折能够定义日度 IC 的配置，使各族在每种期限的领先者均由覆盖全部折的估计量产生，避免让部分覆盖造成的异常值胜出。
    _lbl_full = lbl_metrics["ic_n_days"].max()
    lbl_metrics = lbl_metrics.filter(pl.col("ic_n_days") == _lbl_full)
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
    families=["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors", "causal_dml"],
    labels=[PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL],
    label_display={
        "fwd_ret_21d": "fwd_ret_21d (monthly)",
        "fwd_ret_5d": "fwd_ret_5d (weekly)",
    },
    title="ETFs: highest IC per family and horizon, with HAC intervals",
)

# %% [markdown]
# **在比较表现之前，上图首先告诉我们覆盖是否完整。** 若某个期限没有对应格子，意味着该模型族从未在此期限拟合。这是有关哪些实验运行过的信息，并非有关该期限好坏的结果。这种图形布局正是为了防止把没有数据误读为表现不佳。
#
# 若一个模型族覆盖两种期限，比较时也需谨慎，因为两幅图背后的证据量并不相同。相同区间内，五日标签产生的可评分验证日期比二十一日标签更多，因此即使信号毫无差异，其区间也会更紧。某一族在短期限显得更可信，可能只因在那里测量次数更多。比较信号强弱应看点估计，比较把握程度应看区间。

# %% [markdown]
# <a id="regime-conditioning"></a>
#
# ### 按市场状态分组考察
#
# 模型的表现并非在所有环境下都固定不变。ETF 横截面受宏观状态驱动：风险偏好与避险之间的轮动、波动率突增和趋势逆转，都可能改变哪个模型族能提取到信号。这里按波动状态分析表现；状态来自收益率的横截面离散程度，可作为宏观不确定性的代理指标。

# %%
# 计算各市场状态下的条件 IC
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_ic = regime_ic.with_columns(pl.lit(family).alias("family"))
        regime_results.append(regime_ic)

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="figure-8-conditional-performance-by-volatility-regime"></a>
#
# ### 图 8：不同波动状态下的条件表现

# %%
plot_regime_bars(regime_df)

# %% [markdown]
# ETF 投资范围本身就表达了宏观敞口，因此对市场状态的敏感性是轮动策略的核心问题。高波动（避险）时期，横截面分化更明显，例如债券上涨，而商品和新兴市场遭抛售，为模型提供更大的横截面收益差。在低波动（风险偏好上升）时期，ETF 收益率趋同，横截面离散程度缩小，排序更困难。
#
# 如果一个模型族在高波动期的 IC 最高，却在低波动期失效，那么根据已实现波动率切换模型或调整仓位，所得净 IC 可能高于固定使用同一个模型。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构性证据与因果证据
#
# 并非每个建模章节都提供可比的预测分数。第 14 章的潜在因子方法提取结构，第 15 章的因果 DML 估计处理效应。它们的证据需要分别呈现。

# %% [markdown]
# <a id="latent-factors-ch14"></a>
#
# ### 潜在因子（第 14 章）
#
# ETF 是潜在因子研究流程涵盖的五个案例之一。这里在同一横截面上拟合了五种估计器：主成分分析、工具变量主成分分析、条件自编码器、随机贴现因子和有监督自编码器。[`11_latent_factors`](11_latent_factors.ipynb) 说明它们的不同之处。下面的诊断会读取各自保存的逐折补充结果，用来检查拟合过程内部，而不只看最终评分。

# %% [markdown]
# 逐折诊断保存在产生这些结果的运行的**训练哈希值**下，路径为 `run_log/training/<training_hash>/fold_extras.json`。因此，必须先将指标表中的配置名解析为对应的哈希值。若直接传入配置名，所有估计器都会返回 `None`。加载器遇到“没有文件”时返回 `None` 而非抛出异常，于是图中可能悄无声息地什么都没有，旁边的文字却仍在解读它。本篇会点名哪些估计器没有写入补充结果，以便区分面板没有数据和根本没有请求这个面板。

# %%
lf_runs = (
    all_labels_metrics.filter(
        pl.col("family") == "latent_factors", pl.col("label") == PRIMARY_LABEL
    )
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("config_name", maintain_order=True)
    .first()
    .select("config_name", "training_hash", "ic_mean_daily")
)
lf_extras = {}
for _row in lf_runs.iter_rows(named=True):
    _extras = load_fold_extras(CASE_STUDY, _row["training_hash"])
    if _extras:
        lf_extras[_row["config_name"]] = _extras
_missing_extras = sorted(set(lf_runs["config_name"]) - set(lf_extras))
if _missing_extras:
    # 显示文字：以下估计器未写出 fold_extras.json：`{', '.join(_missing_extras)}`
    print(f"no fold_extras.json written by: {', '.join(_missing_extras)}")

# 从登记库打印 IC 汇总
lf_metrics = all_labels_metrics.filter(
    pl.col("family") == "latent_factors", pl.col("label") == PRIMARY_LABEL
)
if lf_metrics.height > 0:
    lf_best = (
        lf_metrics.group_by("config_name")
        .agg(ic=pl.col("ic_mean").max())
        .sort("ic", descending=True)
    )
    # 显示文字：潜在因子模型在 `{PRIMARY_LABEL}` 上的 IC：
    print(f"Latent factor IC on {PRIMARY_LABEL}:")
    for row in lf_best.iter_rows(named=True):
        ic_text = f"{row['ic']:+.4f}" if row["ic"] is not None else "n/a"
        print(f"  {row['config_name']:6s}: {ic_text}")

# 显示文字：可用的逐折补充结果：`{list(lf_extras.keys())}`
print(f"\nFold extras available: {list(lf_extras.keys())}")

# %% [markdown]
# <a id="how-concentrated-is-the-return-panels-variance"></a>
#
# #### 收益面板的方差集中在少数成分上吗？
#
# PCA 的载荷来自训练期收益的协方差，因此，领先主成分承载了多少协方差，决定了可供模型利用的结构有多少。如果头一两个主成分之后占比急剧下降，意味着面板主要由少数共同变动驱动；如果各成分占比平坦，则方差过于分散，低秩模型可利用的结构较少。
#
# 两幅图均对各折取平均，因为每一折都会用自己的训练窗口重新估计分解，一个折的方差分布只是其中一次观测。

# %%
if "pca" not in lf_extras:
    # 显示文字：没有 PCA 的逐折补充结果，无法读回分解结果。
    print("PCA fold extras are not available, so the decomposition cannot be read back")
else:
    var_ratios = [e["explained_variance_ratio"] for e in lf_extras["pca"]]
    mean_var = np.asarray(np.mean(var_ratios, axis=0))
    components = list(range(1, len(mean_var) + 1))
    cumulative = np.cumsum(mean_var)

    scree = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Variance per component", "Cumulative variance"),
    )
    scree.add_trace(
        go.Bar(x=components, y=mean_var.tolist(), marker_color=COLORS["blue"], showlegend=False),
        row=1,
        col=1,
    )
    scree.add_trace(
        go.Scatter(
            x=components,
            y=cumulative.tolist(),
            mode="lines+markers",
            line=dict(color=COLORS["blue"]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    scree.add_hline(
        y=0.5, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2
    )
    scree.update_xaxes(title_text="Component", row=1, col=1)
    # 显示文字：保留的主成分
    scree.update_xaxes(title_text="Components retained", row=1, col=2)
    # 显示文字：占训练集方差的比例
    scree.update_yaxes(title_text="Share of training variance", row=1, col=1)
    # 显示文字：累计占比
    scree.update_yaxes(title_text="Cumulative share", row=1, col=2)
    # 显示文字：ETF 收益面板的方差分布在哪些成分上？
    scree.update_layout(
        title="Where the ETF return panel's variance sits",
        height=400,
        width=920,
        margin=dict(t=110),
    )
    # 显示文字：并列两图展示 ETF 收益面板各主成分的方差占比，并对滚动前推验证折取平均。柱形图给出每个成分的占比，折线图给出累计占比，虚线表示一半。按数组计算，共 `{len(mean_var)}` 个成分，第一个解释 `{mean_var[0]:.1%}`，全部成分合计解释 `{cumulative[-1]:.1%}`。
    show_plotly_with_alt(
        scree,
        "Two side-by-side charts of the ETF return panel's principal-component variance, averaged "
        "across walk-forward folds: a bar chart of the share each component carries, and a line "
        "chart of the cumulative share with a dashed line at half. Counted from the array: "
        f"{len(mean_var)} components, the leading one carrying {mean_var[0]:.1%}, "
        f"the whole set {cumulative[-1]:.1%}.",
    )

# %% [markdown]
# **分解能说明什么，又不能说明什么？** 方差集中表明这些基金有共同的涨跌，因此因子模型的结构适合这个面板。分解无法说明这些因子是否具有**溢价**，也就是承担相应的因子敞口能否获得回报。这是另一个问题，由上面的潜在因子 IC 表回答。
#
# 表中各估计器只有一点不同：拟合时允许利用多少关于收益的信息。PCA 只读取收益面板。IPCA 让特征决定因子敞口。条件自编码器也让特征决定敞口，但用神经网络取代线性映射。随机贴现因子和有监督自编码器都取消了两阶段划分，前者直接对横截面资产定价，后者直接预测收益。如果表中各估计器的排名遵循这个维度，而非模型复杂度，那么面板表明，带来改善的是监督信息，而非模型容量。[`11_latent_factors`](11_latent_factors.ipynb) 介绍了这个模型族，各成员的拟合结果见各自的笔记本。

# %% [markdown]
# <a id="did-the-autoencoders-converge-and-did-they-converge-to-the-same-place"></a>
#
# #### 自编码器收敛了吗？不同折收敛到相同的位置了吗？
#
# 每个模型的每一折各有一条曲线。要看的是形状，而非损失的绝对水平，因为不同折训练窗口的尺度会影响损失。曲线下降后趋平表示已经收敛；若各折以相似速度趋平，则模型找到了可复现的结构。若曲线相互分离，说明学到的表示更可能是该折的特征，而非面板本身的特征。无论 IC 多高，后续应用都应据此降低对它的信任。

# %%
for model_name in ("cae", "sae"):
    if model_name not in lf_extras:
        # 显示文字：没有可用的 `{model_name.upper()}` 逐折补充结果
        print(f"{model_name.upper()} fold extras are not available")
        continue
    curves = []
    for fold_index, fold in enumerate(lf_extras[model_name]):
        history = [h for h in fold.get("train_history", []) if "train_loss" in h]
        if history:
            curves.append(
                (fold_index, [h["epoch"] for h in history], [h["train_loss"] for h in history])
            )
    if not curves:
        # 显示文字：`{model_name.upper()}` 的逐折补充结果未包含训练历史
        print(f"{model_name.upper()} fold extras carry no training history")
        continue

    loss_fig = go.Figure()
    for fold_index, epochs, losses in curves:
        loss_fig.add_trace(
            go.Scatter(
                x=epochs,
                y=losses,
                mode="lines",
                name=f"fold {fold_index}",
                line=dict(color=COLORS["blue"], width=1.5),
                opacity=0.5,
            )
        )
    loss_fig.update_xaxes(title_text="Epoch")
    # 显示文字：训练损失
    loss_fig.update_yaxes(title_text="Training loss")
    # 显示文字：`{model_name.upper()}` 的训练损失，每条曲线代表一个折
    loss_fig.update_layout(
        title=f"{model_name.upper()} training loss, one line per fold",
        height=380,
        width=800,
        margin=dict(t=90),
    )
    _finals = [losses[-1] for _, _, losses in curves]
    # 显示文字：折线图展示 `{model_name.upper()}` 自编码器的训练损失随轮次的变化，每条线代表一个滚动前推折。根据训练历史，共 `{len(curves)}` 个折，最多训练 `{max((len(e) for (_, e, _) in curves))}` 轮，各折最终损失为 `{min(_finals):.4g}` 至 `{max(_finals):.4g}`。
    show_plotly_with_alt(
        loss_fig,
        f"Line chart of the {model_name.upper()} autoencoder's training loss against epoch, one "
        "line per walk-forward fold. Counted from the histories: "
        f"{len(curves)} folds over up to {max(len(e) for _, e, _ in curves)} epochs, "
        f"final loss from {min(_finals):.4g} to {max(_finals):.4g}.",
    )

# %% [markdown]
# <a id="causal-dml-ch15"></a>
#
# ### 因果双重机器学习（DML，第 15 章）
#
# [`12_causal_dml`](12_causal_dml.ipynb) 将结果写入 `causal_runs`，而非 `prediction_metrics`，因为它登记的并不是预测。在列明的混杂因素保持不变时，如果一只基金的动量不同，它下一期的收益会怎样变化？这是关于干预效果的问题，不是关于排序的问题。这项结果没有预测集，不进入任何候选集合，也不参与 [`14_backtest`](14_backtest.ipynb) 的回测候选选择。
#
# 读取结果时先按标签解析，而不根据某行恰好在表中的位置取值。一个标签应恰好解析到一个**当前有效**的因果结果标识；若登记库包含两个未作声明区分的标识，就会抛出异常，而不会随手挑第一个。这样读到的才是目标结果，不是刚好躺在那里的某一行。
#
# 反驳检验的 p 值按接口约定允许为空。如果成功的安慰剂抽样不到十次，就将其保留为 NULL，由它推导的分类也为 None，因为如此少的抽样不足以在任何阈值拒绝原假设。此时单元会打印“not run”（未运行），不会对缺失数值套用格式化操作，以免输出到一半时才失败。

# %% tags=["results"]
causal_study = study
try:
    causal = CausalResult.one(causal_study, label=PRIMARY_LABEL)
except ValueError as error:
    causal = None
    # 显示文字：无法为 `{PRIMARY_LABEL}` 解析出因果结果：`{error}`
    print(f"No resolvable causal result for {PRIMARY_LABEL}: {error}")

if causal is not None:
    estimand = causal.spec["computation"]["estimand"]
    metrics = causal.metrics
    interval = 1.96 * metrics["dml_se_hac"]
    # 显示文字：`{PRIMARY_LABEL}` 的因果 DML，标识为 `{causal.hash}`
    print(f"Causal DML on {PRIMARY_LABEL}, identity {causal.hash}")
    print(f"  Treatment:        {estimand['treatment']}")
    print(f"  Confounders:      {', '.join(estimand['confounders'])}")
    # 显示文字：观测数：`{metrics['n_obs']:,}`
    print(f"  Observations:     {metrics['n_obs']:,}")
    # 显示文字：调整后效应：`{metrics['dml_effect']:+.4f}`（Driscoll–Kraay 标准误 `{metrics['dml_se_hac']:.4f}`，95% 区间 `{metrics['dml_effect'] - interval:+.4f}` 至 `{metrics['dml_effect'] + interval:+.4f}`，p 值 `{metrics['p_value_hac']:.4f}`）
    print(
        f"  Adjusted effect:  {metrics['dml_effect']:+.4f} "
        f"(Driscoll-Kraay SE {metrics['dml_se_hac']:.4f}, "
        f"95% interval {metrics['dml_effect'] - interval:+.4f} to "
        f"{metrics['dml_effect'] + interval:+.4f}, p {metrics['p_value_hac']:.4f})"
    )
    # 显示文字：未调整效应（OLS）：`{metrics['naive_effect']:+.4f}`
    print(f"  Unadjusted (OLS): {metrics['naive_effect']:+.4f}")
    # 成功的安慰剂抽样不足十次时为 NULL；见单元上方的说明。
    refutation_p = metrics["refutation_p"]
    print(
        f"  Refutation:       {metrics['refutation_class'] or 'not run'}"
        + ("" if refutation_p is None else f" (p {refutation_p:.4f})")
    )

# %% [markdown]
# **因果估计与预测 IC 回答不同的问题，不能相互作证。** 信息系数为正表明模型能对横截面作出有用的排序。因果估计则说明：考虑波动率、市场状态和收益率曲线斜率后，动量与收益间的关联还剩多少。做多排名靠前者、做空靠后者的策略需要前一种能力，并不必然需要后一种证据，这就是为什么本节结果不会进入候选筛选。
#
# 因果结果确实对**解释方式**提出了警示。若调整后效应相对其标准误很小，或它与未调整效应位于零的两侧，数据就不支持把动量特征当成一种方向性下注。无论预测模型族从中提取了什么，“高动量导致高收益”都不是这里得到支持的机制；用它来描述策略，就是声称估计结果说明了它实际上没有说明的事。[`12_causal_dml`](12_causal_dml.ipynb) 解释了 Driscoll–Kraay 区间与分块置换 p 值为什么可能得出不同判断，以及两者不一致时应采信哪一个。

# %% [markdown]
# <a id="calibration-are-prediction-intervals-honest"></a>
#
# ### 校准：预测区间的覆盖率可信吗？
#
# IC 点估计告诉我们排序在平均意义上是否正确，不能说明模型对*不确定性*的估计是否校准良好。这里测量的是 `conformal_weighted` 分配器用来确定仓位的宽度：对每个代码，用截至 `t - h` 已知的所有绝对残差做校准，其中 `h` 是按数据步长计算的标签期限。若某代码自身残差太少，则改用合并所有代码后估计的分位数。某次决策的绝对残差落在该半宽之内，就计为被区间覆盖；`n_uncalibrated` 记录未达到任何预热要求的决策次数，这些决策不在任何覆盖率数字之内。
#
# 经验覆盖率若明显低于名义水平，说明残差尺度估计过于自信：模型出错的频率和幅度，比训练期的离散程度所暗示的更大。宽度以对应实现收益标准差的比例表示，因此不同收益尺度的模型族可以相互比较；覆盖率相当时，宽度越小，区间越紧、越有用。
#
# 应把它作为残差离散程度的诊断，而非覆盖保证。分割共形预测的有限样本覆盖结论（Vovk 等，2005；Lei 等，2018）要求校准分数和评估分数可交换，而收益残差不满足这一前提。实际分配流程也不读取区间或覆盖水平，只把宽度作为波动率估计的替代量。完整的共形预测工具（CQR、ACI）见第 12 章 §12.6 以及 `11_conformal_gbm`。
#
# 每行取该模型族在主要标签上 IC 最高的配置。这是模型层面的排名，不是策略筛选流程的排名；各筛选阶段按验证期回测夏普比率排序。之所以在此使用 IC，是因为运行此诊断时还没有回测结果可供排序。

# %%
conformal_etfs = conformal_coverage_diagnostic(
    CASE_STUDY,
    label=PRIMARY_LABEL,
)
conformal_etfs

# %%
if conformal_etfs.height > 0:
    pivot = conformal_etfs.pivot(
        on="nominal_level",
        index=["family", "config_name"],
        values=["empirical_coverage", "mean_interval_width_frac_std"],
    )
    # 显示文字：在名义覆盖率 80/90/95% 下的经验覆盖率和区间宽度（以收益标准差的倍数表示）：
    print("Empirical coverage and width (× std of returns) at 80/90/95% nominal:")
    print(pivot)

# %% [markdown]
# 在三个名义水平上，各模型族的经验覆盖率都相当接近目标，多数 IC 最高的配置与名义值相差在几个百分点以内。偏离本身也提供信息：覆盖不足（经验值 < 名义值）表明残差的尾部比校准窗口显示的更厚；ETF 日收益偶遇波动冲击，这一风险已有所预期。过度覆盖则意味着区间宽于必要水平。区分模型时，更有用的是以标准差为单位的宽度：覆盖率相当时，区间更窄的模型族更精确地刻画了残差分布。这个校准诊断用于第 19 章的风险管理，较宽的区间会降低仓位；ACI 扩展（第 12 章 §12.6）则在线更新区间宽度，以跟踪残差方差的状态变化。

# %% [markdown]
# <a id="8-what-this-analysis-can-and-cannot-settle"></a>
#
# ## 8. 这项分析能确定哪些问题，又有哪些问题仍未解决？
#
# 最后看两张表。第一张把上面的验证记录汇总到一处。第二张说明，将尝试过的配置数量考虑在内后，该怎样解读验证记录。后者依赖信号阶段的回测，由 [`14_backtest`](14_backtest.ipynb) 运行，因此此时可能尚无结果。
#
# **本篇不选择任何候选。** 选择依据是最高的验证期回测夏普比率，而这里没有任何单元计算这个量。本篇给出的是对候选总体的描述，后续选择将在这个总体上进行。

# %% tags=["results"]
# 显示文字：各模型族的验证 IC，按日汇总，附 HAC 95% 区间：
print("Validation IC per family, daily-pooled with HAC 95% intervals:")
print(
    forest_df.select(
        "family",
        "config_name",
        pl.col("ic_mean_daily").round(4).alias("ic"),
        pl.col("ic_ci_lo").round(4).alias("ci_lo"),
        pl.col("ic_ci_hi").round(4).alias("ci_hi"),
        pl.col("ic_t_hac").round(2).alias("t_hac"),
    )
)

# %% [markdown]
# <a id="the-cost-of-having-searched"></a>
#
# ### 搜索多个配置的代价
#
# 从许多配置中选出的领先者，部分是因为尝试机会足够多才成为领先者。下方经过选择校正的表格包含折减夏普比率、在 `k_variants` 个没有真实预测能力的配置中领先者预计能达到的夏普比率、现实检验（Reality Check）的 p 值和回测过拟合概率。它们都在信号阶段，根据真正扫描过的配置计算。
#
# 表格读取 `cohort_metrics`；整条流程具备结果后，由能同时看到各阶段的 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 计算并写入该表。因此第一次运行时这里是空的，原因值得明确说明：搜索尚未发生，就无从衡量搜索代价。本篇会解释这一点而不会报错；第二次运行时表格才填上，是正常顺序，并非修复故障。

# %% tags=["results"]
sel_adj = selection_adjusted_leader_table(CASE_STUDY, stage="signal")
if sel_adj.is_empty():
    # 显示文字：尚未登记信号阶段的候选组指标，因此选择校正视图为空。先运行 14_backtest，再重新运行本笔记本以填入数据。
    print(
        "No signal-stage cohort metrics are registered, so the selection-adjusted view is empty. "
        "Run 14_backtest and re-run this notebook to fill it."
    )
else:
    # 显示文字：各模型族经选择校正后的信号阶段领先配置：
    print("Selection-adjusted signal-stage leader per family:")
    print(
        sel_adj.select(
            "family",
            "config_name",
            pl.col("sharpe").round(3),
            pl.col("sharpe_ci95_lo").round(3).alias("sh_lo"),
            pl.col("sharpe_ci95_hi").round(3).alias("sh_hi"),
            pl.col("dsr").round(3),
            pl.col("expected_max_sharpe").round(3).alias("exp_max"),
            pl.col("reality_check_pvalue").round(3).alias("rc_p"),
            pl.col("pbo").round(2),
            pl.col("k_variants").cast(pl.Int64).alias("k"),
        )
    )

# %% [markdown]
# <a id="validation-against-holdout-for-whatever-has-been-retrained"></a>
#
# ### 对已重新训练的配置比较验证期与留出期表现
#
# 留出集只对选择流程指定的候选打开一次；这个步骤在 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 中进行。在此之前，表中的留出期一侧按设计留空，并非遗漏。某模型族没有留出期读数，表示从未为它重新训练和评估，不能等同于已经重新训练但表现不佳。
#
# 若两侧都有数据，真正值得解读的是二者的差距：案例进行到本篇时，验证折已被反复查看，而留出期读数只看过一次。

# %% tags=["results"]
decay = holdout_decay_table(CASE_STUDY, label=PRIMARY_LABEL)
if decay.is_empty():
    # 显示文字：尚未为该标签登记任何留出集评估。
    print("No holdout evaluations are registered for this label.")
else:
    print(
        decay.select(
            "family",
            "config_name",
            pl.col("val_ic").round(4),
            pl.col("val_ci_lo").round(4).alias("val_lo"),
            pl.col("val_ci_hi").round(4).alias("val_hi"),
            pl.col("ho_ic").round(4),
            pl.col("ho_ci_lo").round(4).alias("ho_lo"),
            pl.col("ho_ci_hi").round(4).alias("ho_hi"),
            pl.col("decay_pp").round(4).alias("decay"),
        )
    )
    retrained = decay.drop_nulls("ho_ic").height
    # 显示文字：`{decay.height}` 个模型族中，有 `{retrained}` 个具备留出期读数。
    print(f"{retrained} of {decay.height} families carry a holdout figure")

# %% [markdown]
# <a id="what-the-empirical-record-says"></a>
#
# ### 实证记录告诉我们什么？
#
# **先读区间，再看排名。** 第 3 节的森林图把所有模型族的领先配置及其 HAC 区间放在同一尺度上。区间重叠处，数据无法区分这些模型族，但按点估计排序的表依然不得不把一个排在另一个之前。这是排名这种表示方式的局限，并非数据出了问题。区间排除零的模型族才得到本面板的支持；其余方向上偏正，统计上却无法与零信号区分。
#
# **若名次确有支持，追问领先模型族与第二名有什么共同点。** 五个模型族不只在一个维度上不同：可表达的函数形状、是否读取特征、拟合时是否知道标签，都是区别。若领先者与第二名在某维度上处于同一位置，可以追究这一共同维度的作用；若只有领先者处于那个位置，证据更多是在说明它自身。第 7 节的潜在因子比较正按这个思路组织。
#
# **IC 排名与夏普排名不必一致；不一致并不说明任何一方算错。** 信息系数是整个横截面上的秩相关。夏普比率则反映前 k 名交易规则在换手和成本之后的实际收益表现。模型可能很擅长排中游，却排不好最前面的标的，而策略只交易前列。[`14_backtest`](14_backtest.ipynb) 负责计算后一种排名，选择依据也是后一种。
#
# **在众多配置中发现的领先者，其领先的一部分来自搜索本身。** 上方的选择校正表对这个代价进行了衡量。折减夏普比率、`k_variants` 个无真实能力配置的预期最大夏普比率，以及回测过拟合概率，从三个角度追问同一件事。经不起这些检验的领先者，领先的是这次搜索，不一定领先整个投资范围。
#
# **留出集只看过一次，或至今一次也没有。** 本篇各项验证数据出自已被反复查阅的验证折。上方留出期表格是唯一的样本外证据，只覆盖实际重新训练过的配置，而且证据量很少。[`20_strategy_analysis`](20_strategy_analysis.ipynb) 才负责打开留出集，并作出最重要的比较。
#
# <a id="how-the-predictions-are-used-downstream"></a>
#
# ### 后续如何使用预测
#
# - **按名次选择**：根据 `y_score` 排序，持有前 k 只基金。
# - **按分数加权**：用 `y_score` 的大小确定仓位。
# - **集成**：若两个模型族的预测相关性较低，说明它们在某些方面判断不同，可以考虑组合。第 5 节的相关矩阵可以找出这类模型族；高度相关的两个族对彼此增益很小。
#
# <a id="what-this-analysis-does-not-tell-you"></a>
#
# ### 这项分析无法告诉你什么？
#
# - **扣除成本后还能剩下多少。** 这里的 IC 都未扣成本。分组收益差必须覆盖一次完整往返交易的费用；费用在 [`14_backtest`](14_backtest.ipynb) 中计入。
# - **是否能事先知道投资范围。** ETF 清单是回顾历史后选定的（见 `setup.yaml` 中的资格说明）。若按当时可知的信息随时间构建投资范围，就会包含后来失败的基金，也不会包含本表中的某些基金。
# - **换一种验证折边界，排名是否保持。** 比较只基于一种滚动前推验证方案，这里没有改变边界。如果一群模型族的区间未能相互区分，哪一族第一并非此方案能确定的性质。
# - **任何有关因果效应的结论。** 第 7 节的因果结果回答动量特征是否推动收益变化，这不是任何预测模型族的评分问题。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先读置信区间，再读名次。** 第 3、4 节的森林图和逐折热力图是本篇的核心证据。如果一个模型族的区间跨零，诚实的总结是这个面板尚未证实它有信号，而不是它得了第五名。
# 2. **逐折一致性与平均 IC 回答不同的问题。** 若策略遇到什么市场状态都必须继续持有，比起表现好的折，较差的折更值得关注。第 4 节展示两者如何分开。
# 3. **区分潜在因子模型族各成员的是监督程度，而非模型容量。** 五个成员的拟合过程获准了解收益的程度不同，第 7 节按这个维度比较它们，而不按模型精巧程度排名。
# 4. **因果证据和排序能力是两种不同的主张。** 因此第 7 节将因果结果排除在预测比较之外；若把因果效应的正负读进预测排名，从而描述策略，就会对两个数都没有说明的事作出判断。
# 5. **本篇不选出任何配置。** 这里描述的是候选总体；[`14_backtest`](14_backtest.ipynb) 将对全部候选做回测，依据验证期回测夏普比率作选择。
#
# **下一篇**：[`14_backtest`](14_backtest.ipynb) 把每个已登记的预测转为策略，检验这里的哪些排名值得实际交易。
