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
# <a id="us-equities-panel-what-the-fitted-models-are-worth-before-any-of-them-is-traded"></a>
#
# # 美国股票面板：交易之前，如何判断已拟合模型的价值？
#
# 前面八本笔记本已经在这个面板上拟合模型，并保存了验证预测。它们各自独立，没有查看其他模型的结果，也没有挑选赢家。这是第一次把结果放在一起解读，但仍不会选出策略，因为排名指标与策略业绩回答不同的问题，后者要由 [`16_backtest`](16_backtest.ipynb) 的回测来判断。
#
# 对整个模型总体，依次提出以下问题：
#
# 1. **结果完整吗？** 每本模型笔记本都发布一个**具名预测集合**：先在拟合前写下固定的结果清单，再由运行过程逐项填满。如果有些结果缺失，一次失败的实验很容易看起来只是规模较小，因此第一步要核实每个具名集合是否包含它承诺的所有成员。
# 2. **每个模型给横截面排序的能力如何？** 用信息系数衡量，并给出区间，考虑前瞻收益窗口重叠产生的依赖关系。
# 3. **排名能力是否稳定，还是主要来自某一个窗口？** 如果一个配置只在一折上有效，在其余折上都失效，它的平均值就代表不了任何一个真实时期。
# 4. **两个模型真的不同吗？** 两个模型族可能得分接近，还把同样的股票排在相同位置。如果如此，第二个模型并没有提供可供组合利用的新信息。
# 5. **单个预测有多大不确定性？估计出的宽度可靠吗？** 后面的资产配置方法中有一种按该宽度确定持仓，如果宽度系统性偏窄，就会分配过大的仓位。
# 6. **因果估计说明了什么？为什么要与前面这些结果分开解读？**
#
# **关于测量对象。** **信息系数**是指在某一天获评的股票横截面上，模型预测与这些股票随后实际收益之间的秩相关系数。它衡量模型能否正确排列横截面，却不直接给出按该顺序交易能赚多少钱。对于包含三千只股票的面板，换手正是这两者之间的一项差别。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明为什么比较模型时必须预先固定成员，以及只比较碰巧顺利完成的结果会掩盖什么。
# - 结合区间解读信息系数，并说明与基于普通标准误的区间相比，这里的区间为何更宽。
# - 区分在各验证窗口中排名能力都较稳定的模型，以及平均表现主要靠单个窗口支撑的模型。
# - 判断两个得分相近的模型什么时候包含相同信息、什么时候各有不同，并解释为什么要在共同覆盖的日期上比较后取平均。
# - 说明用过去残差校准的预测区间能够和不能够保证什么，并解释这对按区间宽度确定仓位的配置方法为何重要。
# - 说明为什么不能将因果效应估计和预测评分放在一起排名。
#
# **书中对应内容**：第 11 至 15 章讲解模型解读，第 16 章介绍
# 这些结果下一步的用途。
#
# **前置条件**：从 [`06_linear`](06_linear.ipynb) 到
# [`13b_ipca`](13b_ipca.ipynb) 的建模笔记本已发布验证结果，以及下面将读取的具名集合；[`14_causal_dml`](14_causal_dml.ipynb) 已生成最后一节所用的因果估计结果。
#
# **写入内容**：无。本笔记本只读运行日志，也不作任何筛选。

# %%
# 中文说明
# 以只读方式解读各建模笔记本发布的结果集合。
"""Read-only interpretation of the result sets the modelling notebooks published."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series

from case_studies.research import (
    CandidateSet,
    CausalResult,
    OfficialPopulation,
    PredictionResult,
    Study,
    open_study,
)
from case_studies.utils.backtest_runner import normalize_prediction_columns
from case_studies.utils.insight_chapter import conformal_coverage_for_selected_prediction
from case_studies.utils.registry import canonical_json, load_prediction_metrics
from utils.style import COLORS, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE = "experiments"
PREVIEW_LABELS = []
PREVIEW_FAMILIES = []
PREVIEW_CONFIG_NAMES = []
PREVIEW_MAX_PREDICTIONS = 0
PREVIEW_MAX_DIAGNOSTICS = 0
PREDICTION_SET_NAMES = [
    "us-equities-fwd-ret-1d-linear-v1",
    "us-equities-fwd-ret-5d-linear-v1",
    "us-equities-fwd-ret-21d-linear-v1",
    "us-equities-fwd-ret-1d-gbm-v1",
    "us-equities-fwd-ret-5d-gbm-v1",
    "us-equities-fwd-ret-21d-gbm-v1",
    "us-equities-fwd-ret-1d-tabular-dl-v1",
    "us-equities-fwd-ret-1d-nlinear-v1",
    "us-equities-fwd-ret-1d-lstm-v1",
    "us-equities-fwd-ret-1d-pca-v1",
    "us-equities-fwd-ret-1d-ipca-v1",
]

# %% tags=["parameters"]
OFFICIAL_POPULATION_NAMES = [
    "us-equities-linear-checkpoints-v1",
    "us-equities-gbm-checkpoints-v1",
    "us-equities-tabular-dl-checkpoints-v1",
    "us-equities-nlinear-checkpoints-v1",
    "us-equities-lstm-checkpoints-v1",
    "us-equities-pca-checkpoints-v1",
    "us-equities-ipca-checkpoints-v1",
]

# %% tags=["parameters"]
DIAGNOSTIC_SET_NAMES = [
    "us-equities-fwd-ret-1d-linear-diagnostics-v1",
    "us-equities-fwd-ret-5d-linear-diagnostics-v1",
    "us-equities-fwd-ret-21d-linear-diagnostics-v1",
    "us-equities-fwd-ret-1d-gbm-diagnostics-v1",
    "us-equities-fwd-ret-5d-gbm-diagnostics-v1",
    "us-equities-fwd-ret-21d-gbm-diagnostics-v1",
    "us-equities-fwd-ret-1d-tabular-dl-diagnostics-v1",
    "us-equities-fwd-ret-1d-nlinear-diagnostics-v1",
    "us-equities-fwd-ret-1d-lstm-diagnostics-v1",
    "us-equities-fwd-ret-1d-pca-diagnostics-v1",
    "us-equities-fwd-ret-1d-ipca-diagnostics-v1",
]
CAUSAL_LABELS = ["fwd_ret_1d"]

# %% [markdown]
# <a id="1-opening-the-named-sets-and-checking-each-is-whole"></a>
#
# ## 1. 打开具名集合，并逐一检查完整性
#
# 结果必须在验证划分和本次运行层级下覆盖自身标识所承诺的每个“股票—日期—验证折”组合，才有资格参加比较。覆盖不足意味着它用了不同的样本，并不等于它只是较弱的候选。如果把它与其他结果并列求平均，排名就会反映谁完成了任务，而非谁排得好。

# %% tags=["results"]
preview_filters = bool(PREVIEW_LABELS or PREVIEW_FAMILIES or PREVIEW_CONFIG_NAMES)
if EXECUTION_TIER == "canonical":
    if preview_filters or PREVIEW_MAX_PREDICTIONS or PREVIEW_MAX_DIAGNOSTICS:
        raise ValueError("Canonical analysis cannot declare preview reductions")
    for names, field in (
        (PREDICTION_SET_NAMES, "PREDICTION_SET_NAMES"),
        (DIAGNOSTIC_SET_NAMES, "DIAGNOSTIC_SET_NAMES"),
        (OFFICIAL_POPULATION_NAMES, "OFFICIAL_POPULATION_NAMES"),
    ):
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{field} must contain unique names")
    # 如果同一名称同时出现在两张清单中，说明该模型族没有限定规模的子集，而是用完整集合填补，于是第 4 至 6 节会加载全体成员。该项检查只涉及两张清单，无需访问登记系统，所以在这里进行。
    shared_names = sorted(set(DIAGNOSTIC_SET_NAMES) & set(PREDICTION_SET_NAMES))
    if shared_names:
        raise ValueError(
            f"these names are declared as both the full and the bounded set: {shared_names}"
        )
    study = Study.open(CASE_STUDY_ID)
elif EXECUTION_TIER == "preview":
    if not preview_filters or PREVIEW_MAX_PREDICTIONS < 1 or PREVIEW_MAX_DIAGNOSTICS < 1:
        raise ValueError(
            "Preview analysis requires a catalog filter and explicit prediction limits"
        )
    if PREVIEW_MAX_DIAGNOSTICS > PREVIEW_MAX_PREDICTIONS:
        raise ValueError("Preview diagnostics cannot exceed the preview prediction population")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

include_preview = EXECUTION_TIER == "preview"
# 指标从对应运行层级的存储中读取。预览运行会把记录写入独立登记库，同时仍读取已发布的标签和特征，因此查找时必须指向这些记录实际写入的库。
metrics_case_dir = study.storage_root(EXECUTION_TIER)
prediction_sets = ()
diagnostic_sets = ()
official_populations = ()

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    prediction_sets = tuple(CandidateSet.one(study, name=name) for name in PREDICTION_SET_NAMES)
    diagnostic_sets = tuple(CandidateSet.one(study, name=name) for name in DIAGNOSTIC_SET_NAMES)
    official_populations = tuple(
        OfficialPopulation.one(study, name=name) for name in OFFICIAL_POPULATION_NAMES
    )
    for population in official_populations:
        if population.member_kind != "prediction":
            raise ValueError(f"{population.hash} is not a prediction population")
        population.require_complete()

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    identity_protocol_fields = {"label_artifact", "feature_artifacts", "cv"}
    for declared_set in (*prediction_sets, *diagnostic_sets):
        if declared_set.member_kind != "prediction":
            raise ValueError(f"{declared_set.hash} contains {declared_set.member_kind} results")
        comparable_fields = set(declared_set.comparison_contract.get("comparable_fields", ()))
        variable_identity_fields = identity_protocol_fields & comparable_fields
        if variable_identity_fields:
            raise ValueError(
                f"{declared_set.hash} varies identity fields {sorted(variable_identity_fields)}"
            )
        declared_protocol = declared_set.comparison_contract.get("protocol", {})
        missing_identity_fields = {
            field for field in identity_protocol_fields if not declared_protocol.get(field)
        }
        if missing_identity_fields:
            raise ValueError(
                f"{declared_set.hash} lacks identity fields {sorted(missing_identity_fields)}"
            )
        if (
            declared_protocol.get("split") != "validation"
            or declared_protocol.get("execution_tier") != "canonical"
        ):
            raise ValueError(f"{declared_set.hash} is not a canonical validation set")

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    prediction_members = tuple(
        member for declared_set in prediction_sets for member in declared_set.members
    )
    diagnostic_members = tuple(
        member for declared_set in diagnostic_sets for member in declared_set.members
    )
    prediction_set_by_member = {
        member: declared_set.name
        for declared_set in prediction_sets
        for member in declared_set.members
    }
    if len(prediction_members) != len(set(prediction_members)):
        raise ValueError("full prediction sets overlap")
    if len(diagnostic_members) != len(set(diagnostic_members)):
        raise ValueError("diagnostic prediction sets overlap")
    if not set(diagnostic_members) <= set(prediction_members):
        raise ValueError("diagnostic results must be members of the full prediction sets")
    official_members = tuple(
        member for population in official_populations for member in population.members
    )
    if len(official_members) != len(set(official_members)):
        raise ValueError("official checkpoint populations overlap")
    if set(official_members) != set(prediction_members):
        raise ValueError("official checkpoint population differs from the full prediction sets")

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    for diagnostic_set in diagnostic_sets:
        diagnostic_protocol = canonical_json(diagnostic_set.comparison_contract["protocol"])
        matching_full_sets = [
            full_set
            for full_set in prediction_sets
            if canonical_json(full_set.comparison_contract["protocol"]) == diagnostic_protocol
            and set(diagnostic_set.members) <= set(full_set.members)
        ]
        if len(matching_full_sets) != 1:
            raise ValueError(
                f"{diagnostic_set.hash} resolved {len(matching_full_sets)} matching full sets"
            )
        # 上面的 `<=` 能找出该集合来自哪个完整集合，但因为每个集合都是自身的子集，它不能证明规模确有缩减。只发布一个成员的模型族本就无从缩减，因此严格子集检查只适用于包含多个成员的完整集合。
        full_members = set(matching_full_sets[0].members)
        if len(full_members) > 1 and set(diagnostic_set.members) == full_members:
            raise ValueError(
                f"{diagnostic_set.name} bounds nothing: it is all {len(full_members)} members of "
                f"{matching_full_sets[0].name}"
            )

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    set_rows = [
        {
            "role": role,
            "name": declared_set.name,
            "set_hash": declared_set.hash,
            "members": len(declared_set.members),
        }
        for role, declared_sets in (
            ("strategy handoff", prediction_sets),
            ("bounded diagnostics", diagnostic_sets),
        )
        for declared_set in declared_sets
    ]
else:
    preview_selection = study.predictions.table(include_preview=True).filter(
        (pl.col("execution_tier") == "preview")
        & (pl.col("split") == "validation")
        & pl.col("complete")
    )
    if PREVIEW_LABELS:
        preview_selection = preview_selection.filter(pl.col("label").is_in(PREVIEW_LABELS))
    if PREVIEW_FAMILIES:
        preview_selection = preview_selection.filter(pl.col("family").is_in(PREVIEW_FAMILIES))
    if PREVIEW_CONFIG_NAMES:
        preview_selection = preview_selection.filter(
            pl.col("config_name").is_in(PREVIEW_CONFIG_NAMES)
        )
    preview_selection = preview_selection.sort(
        "label", "family", "config_name", "checkpoint_value", "prediction_hash"
    ).head(PREVIEW_MAX_PREDICTIONS)
    if preview_selection.is_empty():
        raise ValueError("Preview analysis selection is empty")

# %% tags=["results"]
if EXECUTION_TIER == "preview":
    prediction_members = tuple(preview_selection.get_column("prediction_hash"))
    diagnostic_members = prediction_members[:PREVIEW_MAX_DIAGNOSTICS]
    preview_group_by_member = {
        row["prediction_hash"]: f"preview:{row['label']}:{row['cv_identity']}"
        for row in preview_selection.iter_rows(named=True)
    }
    prediction_set_by_member = dict(preview_group_by_member)
    set_rows = [
        {
            "role": role,
            "name": name,
            "set_hash": None,
            "members": len(members),
        }
        for role, name, members in (
            ("strategy handoff", "preview-selection", prediction_members),
            ("bounded diagnostics", "preview-diagnostics", diagnostic_members),
        )
    ]

set_table = pl.DataFrame(set_rows)
set_table

# %% [markdown]
# <a id="2-every-result-complete-and-scored-where-it-said-it-would-be"></a>
#
# ## 2. 所有结果都完整，并且在所声明的数据上评分
#
# 同一模型训练 200 轮和训练到第 50 轮对应两个不同的候选，不是对一个候选测量两次。所以下文始终把检查点和配置放在一起。目录在保留这两项的同时还保存生成结果的哈希值。只有核实覆盖范围后才会评分，因为用不完整集合算出来的指标，单看数字仍可能完全正常。

# %% tags=["results"]
catalog_rows = []
prediction_results = {}
prediction_identities = set()

# %% tags=["results"]
for prediction_hash in prediction_members:
    result = study.results.open(prediction_hash, include_preview=include_preview)
    if not isinstance(result, PredictionResult):
        raise TypeError(f"{prediction_hash} is not a prediction result")
    if result.execution_tier != EXECUTION_TIER or not result.complete:
        raise ValueError(f"{prediction_hash} is not a complete {EXECUTION_TIER} result")

    record = result.registry_record()
    if record["split"] != "validation":
        raise ValueError(f"{prediction_hash} is not a validation result")
    if not record["checkpoint_kind"]:
        raise ValueError(f"{prediction_hash} has no checkpoint kind")
    coverage = result.coverage()
    if coverage is None or coverage["status"] != "complete":
        raise ValueError(f"{prediction_hash} has incomplete coverage")

    training = study.results.open(record["training_hash"], include_preview=include_preview)
    specification = training.spec()
    identity = (
        record["training_hash"],
        record["checkpoint_kind"],
        record["checkpoint_value"],
    )
    if identity in prediction_identities:
        raise ValueError("prediction set repeats a configuration-checkpoint identity")
    prediction_identities.add(identity)
    catalog_rows.append(
        {
            "prediction_hash": prediction_hash,
            "training_hash": record["training_hash"],
            "compatible_set": prediction_set_by_member[prediction_hash],
            "family": specification["family"],
            "config_name": specification["config_name"],
            "label": specification["label"],
            "checkpoint_kind": record["checkpoint_kind"],
            "checkpoint_value": record["checkpoint_value"],
            "n_predictions": coverage["n_actual"],
            "n_folds": coverage["n_folds_actual"],
        }
    )
    prediction_results[prediction_hash] = result

# %% tags=["results"]
catalog = pl.DataFrame(catalog_rows).sort(
    ["label", "family", "config_name", "checkpoint_kind", "checkpoint_value", "prediction_hash"]
)
catalog

# %% [markdown]
# <a id="3-how-well-each-model-ranks-the-cross-section"></a>
#
# ## 3. 各模型的横截面排名能力
#
# 每个决策日先按模型预测给股票排序，再按其后来的实际收益排序，求两份排名的相关系数，就得到该日的**信息系数（IC）**。对验证期所有日期取平均，使每个日期的权重相同，无论当天的横截面有多少只股票。
#
# 该平均值的区间有意比常规区间更宽。若每个交易日都计算未来五个交易日的收益，相邻两个观测会共享其中四天，因而并不独立；普通标准误会高估数据中独立信息的数量。这里采用 **HAC**（异方差与自相关一致）校正，让区间反映这种窗口重叠造成的信息损失。

# %% tags=["results"]
metric_rows = []
required_metrics = {
    "ic_mean_daily",
    "ic_ci_lo",
    "ic_ci_hi",
    "ic_t_hac",
    "ic_p_hac",
    "ic_n_days",
    "ic_pct_positive",
}

for row in catalog.iter_rows(named=True):
    metrics = load_prediction_metrics(
        CASE_STUDY_ID,
        prediction_hash=row["prediction_hash"],
        case_dir=metrics_case_dir,
    )
    if metrics.height != 1 or not required_metrics <= set(metrics.columns):
        raise ValueError(f"missing exact daily metrics for {row['prediction_hash']}")
    values = metrics.row(0, named=True)
    if any(values[name] is None or not np.isfinite(values[name]) for name in required_metrics):
        raise ValueError(f"non-finite daily metric for {row['prediction_hash']}")
    metric_rows.append({**row, **{name: values[name] for name in required_metrics}})

performance = pl.DataFrame(metric_rows).sort(
    ["label", "family", "config_name", "checkpoint_kind", "checkpoint_value", "prediction_hash"]
)
performance.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean_daily",
    "ic_ci_lo",
    "ic_ci_hi",
    "ic_n_days",
    "ic_pct_positive",
)

# %% [markdown]
# 由于每个检查点都单算一个候选，总体中有数百个候选。如果图上为每个候选都标一行，整张图就会长达数米。面对这么多候选，有两个值得看的问题，都可以用分布呈现：
#
# **各模型族处于什么位置。** 左侧面板按标签与模型族分列，将每个候选的平均日度 IC 画在所属列中。要看整列点云的高度，而不是某个点：整片点云都在零之上，说明该模型族能给横截面排序；如果点云横跨零值，就没有这种一致表现。
#
# **其中有多少差异能够分辨。** 右侧用同样的纵向尺度画出每个候选的区间半宽。如果某模型族的区间半宽与其左图点估计的离散幅度相仿，那么无论表格排序看起来多么整齐，数据都无法可靠分辨这个模型族内部的先后次序。
#
# 两张面板都不作筛选。任一候选的精确区间可从上面的数据框中读取。

# %% tags=["results"]
plot_performance = performance.with_columns(
    half_width=(pl.col("ic_ci_hi") - pl.col("ic_ci_lo")) / 2
)
columns = (
    plot_performance.select("label", "family").unique().sort("label", "family").rows(named=True)
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, column_name, axis_label in zip(
    axes,
    ("ic_mean_daily", "half_width"),
    ("Mean daily cross-sectional IC", "HAC interval half-width"),
    strict=True,
):
    for position, column in enumerate(columns):
        values = plot_performance.filter(
            (pl.col("label") == column["label"]) & (pl.col("family") == column["family"])
        ).get_column(column_name)
        # 在列内以确定性的方式横向错开各点，使重叠候选可以分辨；横坐标本身没有额外含义。
        jitter = (values.arg_sort().to_numpy() % 9 - 4) / 40
        ax.scatter(
            position + jitter,
            values.to_numpy(),
            alpha=0.45,
            s=16,
            color=COLORS["blue"],
            edgecolors="none",
        )
    ax.set_xticks(
        range(len(columns)),
        [f"{column['label']}\n{column['family']}" for column in columns],
        rotation=45,
        ha="right",
        fontsize=7,
    )
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylabel(axis_label)
zero_line(axes[0])
axes[1].set_ylim(bottom=0)
# 显示文字：按标签和模型族划分的平均日度 IC 与区间半宽
# 显示文字：每个点代表一个候选；看整列点云的高度，而非孤立的一个点
add_message_title(
    axes[0],
    "Mean daily IC and interval half-width, by label and family",
    subtitle=(
        "One point per candidate; read the height of a column's cloud rather than any single point"
    ),
)
# 替代文本使用实际计数。某个模型族的点云是否高于零可以直接由数据框判断；如果面板没有区分开各模型族，却被描述为区分开了，数据便会推翻这种说法。
_clear = plot_performance.group_by("label", "family").agg(
    above=(pl.col("ic_ci_lo") > 0).sum(), total=pl.len()
)
_n_any = int((_clear.get_column("above") > 0).sum())
# 显示文字：两张并列的条带散点图按相同顺序排列，每列代表一个标签与模型族组合。左图以候选的平均日度横截面信息系数为纵坐标，零值处有虚线；右图以相同候选的异方差与自相关一致区间半宽为纵坐标，纵轴从零起。列内各点略作水平错开，便于看清重叠的候选。根据底层数据框计数，`{_clear.height}` 个标签与模型族组合中有 `{_n_any}` 个至少包含一个区间整体高于零的候选。
show_with_alt(
    fig,
    "Two strip plots side by side, one column per label and model family, sharing that column "
    "order. The left panel places every candidate at its mean daily cross-sectional information "
    "coefficient, with a dashed line at zero; the right places the same candidates at the "
    "half-width of their heteroskedasticity-and-autocorrelation-consistent interval, on an axis "
    "starting at zero. Points are spread horizontally within a column so overlapping candidates "
    f"stay visible. Counted from the underlying frame, {_n_any} of {_clear.height} label-family "
    "columns hold at least one candidate whose interval lies entirely above zero.",
)

# %% [markdown]
# <a id="4-whether-that-ranking-ability-holds-across-windows"></a>
#
# ## 4. 这种排名能力是否能跨窗口保持
#
# 十六个窗口的平均值并不能说明这十六个窗口的表现是否一致。某个配置可能仅在某一年擅长排序，其余年份毫无能力；此时它的平均值并不对应读者真正能交易经历的任何时期，但在上表中可能与持续有效的模型完全一样。下面的分折汇总可以把两者区分开。
#
# 这里开始读取原始预测，因此采用限定规模的诊断子集，而非对整个总体读取登记指标。每本模型笔记本按标签与模型族各发布一个成员作为子集，即其诊断配置的最后一个检查点。限制规模有实在的算术原因：面板中的一张预测表就超过七百万行，内存占用约 225 MB；第 5 节要两两连接，因此所有诊断表必须同时驻留内存，而完整总体包含数百个成员。

# %% tags=["results"]
KEYS = ["symbol", "timestamp", "fold_id"]
diagnostic_frames = {}
daily_rows = []

for prediction_hash in diagnostic_members:
    result = prediction_results[prediction_hash]
    frame = normalize_prediction_columns(result.load())
    required_columns = {*KEYS, "y_true", "y_score"}
    if not required_columns <= set(frame.columns):
        raise ValueError(f"{prediction_hash} lacks canonical prediction columns")
    if frame.select(KEYS).is_duplicated().any():
        raise ValueError(f"{prediction_hash} repeats canonical prediction keys")
    if frame.select(pl.any_horizontal(pl.col("y_true", "y_score").is_null())).to_series().any():
        raise ValueError(f"{prediction_hash} contains null predictions")
    if frame.select(pl.any_horizontal(~pl.col("y_true", "y_score").is_finite())).to_series().any():
        raise ValueError(f"{prediction_hash} contains non-finite predictions")

    meta = catalog.filter(pl.col("prediction_hash") == prediction_hash).row(0, named=True)
    model_id = f"{meta['label']} | {meta['family']}/{meta['config_name']} [{prediction_hash[:8]}]"
    diagnostic_frames[prediction_hash] = frame
    for fold_id in sorted(frame["fold_id"].unique().to_list()):
        fold_frame = frame.filter(pl.col("fold_id") == fold_id)
        daily = cross_sectional_ic_series(
            fold_frame,
            fold_frame,
            pred_col="y_score",
            ret_col="y_true",
            date_col="timestamp",
            entity_col="symbol",
            method="spearman",
            min_obs=5,
        ).drop_nulls("ic")
        daily_rows.append(
            daily.with_columns(
                pl.lit(model_id).alias("model_id"),
                pl.lit(prediction_hash).alias("prediction_hash"),
                pl.lit(fold_id).alias("fold_id"),
            )
        )

# %% tags=["results"]
daily_ic = pl.concat(daily_rows, how="vertical_relaxed")
if daily_ic.select(["prediction_hash", "fold_id", "timestamp"]).is_duplicated().any():
    raise ValueError("daily IC keys are not unique")

fold_ic = (
    daily_ic.group_by("model_id", "prediction_hash", "fold_id")
    .agg(
        pl.col("ic").mean().alias("mean_daily_ic"),
        pl.len().alias("n_decision_dates"),
    )
    .sort("model_id", "fold_id")
)
fold_ic

# %% [markdown]
# <a id="5-whether-two-models-carry-the-same-information"></a>
#
# ## 5. 两个模型是否包含相同信息
#
# 如果两种得分相近的配置对相同股票给出相同排名，就不能视为两份独立证据。同时持有两个模型构造的组合，相当于把同一笔押注放大到两倍。这正是本节要识别的情况。
#
# 对同一标签下的所有配对逐一比较，也就能让各模型族相互对照。标签确定了预测目标和用于评分的验证折，同一标签下的两个结果回答同一个问题，因此可并列比较排名。不同标签之间不作比较，因为未来一天与未来二十一个交易日的收益回答不同的问题，二者之间的相关性对这里的比较没有意义。
#
# 比较时只使用两个结果实际共同覆盖的观测，先逐日计算，再跨日期取平均。求相关系数前先核实两点：连接必须为一对一，因为如果连接悄悄地倍增了行数，会让两个模型看起来比实际更相似；而且在每个共同观测上，两份结果记录的实际收益必须一致，因为连实际发生了什么都不一致时，它们根本不具有可比性。
#
# 模型族之间的覆盖范围不同，表中会列出差异大小。序列模型只能对拥有连续六十个交易日历史的股票日期评分，行数少于使用平面表的模型。因此，在把相关系数解读成整个面板的性质前，读者应先检查 `n_shared_rows`。

# %% tags=["results"]
correlation_rows = []
diagnostic_hashes = list(diagnostic_members)
label_by_member = {
    row["prediction_hash"]: row["label"]
    for row in catalog.select("prediction_hash", "label").iter_rows(named=True)
}


def prediction_display_id(prediction_hash):
    meta = catalog.filter(pl.col("prediction_hash") == prediction_hash).row(0, named=True)
    return f"{meta['label']} | {meta['family']}/{meta['config_name']} [{prediction_hash[:8]}]"


# %% tags=["results"]
def summarize_prediction_pair(left_hash, right_hash):
    left = diagnostic_frames[left_hash].select(
        *KEYS,
        pl.col("y_true").alias("y_true_left"),
        pl.col("y_score").alias("score_left"),
    )
    right = diagnostic_frames[right_hash].select(
        *KEYS,
        pl.col("y_true").alias("y_true_right"),
        pl.col("y_score").alias("score_right"),
    )
    paired = left.join(right, on=KEYS, how="inner", validate="1:1")
    if paired.is_empty() or paired.height > min(left.height, right.height):
        raise ValueError(f"invalid paired coverage for {left_hash} and {right_hash}")
    if not np.allclose(
        paired["y_true_left"].cast(pl.Float64).to_numpy(),
        paired["y_true_right"].cast(pl.Float64).to_numpy(),
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError(f"realized returns disagree for {left_hash} and {right_hash}")
    daily_correlation = paired.group_by("timestamp", "fold_id").agg(
        pl.corr(
            pl.col("score_left").rank(method="average"),
            pl.col("score_right").rank(method="average"),
        ).alias("correlation")
    )
    return {
        "left": prediction_display_id(left_hash),
        "right": prediction_display_id(right_hash),
        "mean_daily_correlation": daily_correlation["correlation"].drop_nulls().mean(),
        "n_shared_rows": paired.height,
        "n_decision_dates": daily_correlation["correlation"].drop_nulls().len(),
    }


# %% tags=["results"]
# `left_index + 1`：同一个结果与自身相比，每个日期的相关系数都为 1。
for left_index, left_hash in enumerate(diagnostic_hashes):
    for right_hash in diagnostic_hashes[left_index + 1 :]:
        if label_by_member[left_hash] != label_by_member[right_hash]:
            continue
        correlation_rows.append(summarize_prediction_pair(left_hash, right_hash))

# 预先声明表结构，是为了在诊断成员不共享任何标签时（例如预览只有一个成员），仍返回有列的空数据框。若返回连列都没有的数据框，`sort` 会报错。
correlations = pl.DataFrame(
    correlation_rows,
    schema={
        "left": pl.String,
        "right": pl.String,
        "mean_daily_correlation": pl.Float64,
        "n_shared_rows": pl.Int64,
        "n_decision_dates": pl.Int64,
    },
).sort("left", "right")
correlations

# %% [markdown]
# <a id="6-how-wide-the-uncertainty-is-and-whether-the-width-is-calibrated"></a>
#
# ## 6. 预测的不确定性有多大，区间宽度校准得如何
#
# 这里衡量的宽度供 `conformal_weighted` 配置方法确定仓位。它按股票分别校准，使用截至 `t - h` 已知的所有绝对残差，其中 `h` 是该标签按数据步数计的预测期限。若某只股票自身残差数不足，就回退到汇总所有股票得到的分位数。当某次决策的绝对残差落在该半宽之内，就计为覆盖。隔离期保证在决策之后才能确定的残差不会进入该决策之前的校准，而不依赖验证折标识的排列顺序。
#
# 应将这一结果解读为残差离散程度的诊断。分割共形预测要保证有限样本覆盖率，需要残差可交换，收益残差却不满足该条件；资产配置流程也没有任何地方读取区间或覆盖水平本身。

# %% tags=["results"]
coverage_frames = []

for prediction_hash in diagnostic_members:
    meta = catalog.filter(pl.col("prediction_hash") == prediction_hash).row(0, named=True)
    training_spec = study.results.open(
        meta["training_hash"], include_preview=include_preview
    ).spec()
    coverage_frames.append(
        conformal_coverage_for_selected_prediction(
            {
                "case_study": CASE_STUDY_ID,
                "family": meta["family"],
                "config_name": meta["config_name"],
                "prediction_hash": prediction_hash,
                "spec_json": json.dumps(training_spec),
            }
        ).with_columns(pl.lit(meta["label"]).alias("label"))
    )

conformal_coverage = pl.concat(coverage_frames, how="vertical_relaxed").sort(
    "label", "family", "config_name", "nominal_level"
)
conformal_coverage.select(
    "label",
    "family",
    "config_name",
    "prediction_hash",
    "nominal_level",
    "empirical_coverage",
    "mean_interval_width_frac_std",
)

# %% [markdown]
# <a id="7-the-causal-estimate-read-on-its-own-terms"></a>
#
# ## 7. 按照因果估计本身的问题解读
#
# 前面都在问模型给横截面排序有多好。下面则问其余部分无法回答的问题：去除已声明混杂因素能够解释的部分后，改变处理变量会不会引起结果变化？它不是给股票排序的得分，与信息系数也没有可共用的衡量尺度。因此这里单独解读，不把它纳入预测集合。

# %% tags=["results"]
causal_columns = [
    "causal_hash",
    "label",
    "treatment",
    "confounders",
    "dml_effect",
    "dml_se_hac",
    "p_value_hac",
    "naive_effect",
    "refutation_p",
    "n_obs",
]

if len(CAUSAL_LABELS) != len(set(CAUSAL_LABELS)):
    raise ValueError("causal labels must be unique")

if CAUSAL_LABELS:
    causal_rows = []
    for label in CAUSAL_LABELS:
        result = CausalResult.one(study, label=label, execution_tier=EXECUTION_TIER)
        if not result.complete or result.execution_tier != EXECUTION_TIER:
            raise ValueError(
                f"{label} does not resolve to a complete {EXECUTION_TIER} causal result"
            )
        computation = result.spec["computation"]
        estimand = computation["estimand"]
        causal_rows.append(
            {
                "causal_hash": result.hash,
                "label": result.spec["label"],
                "treatment": estimand["treatment"],
                "confounders": estimand["confounders"],
                **{name: result.metrics[name] for name in causal_columns[4:]},
            }
        )
    causal_results = pl.DataFrame(causal_rows).sort("label", "causal_hash")
else:
    causal_results = pl.DataFrame(schema={name: pl.String for name in causal_columns})

causal_results

# %% [markdown]
# <a id="what-goes-on-to-the-backtest"></a>
#
# ## 哪些结果进入回测
#
# 所有完整预测集合的所有成员都不加筛选地进入下一步。以上任何测量都不会缩减名单：即使模型在这里排序较差，仍然要回测，因为排序准确性与策略表现是两个问题，本笔记本无法解答后者。[`16_backtest`](16_backtest.ipynb) 将对每个成员运行等权回测；之后的策略笔记本再按验证回测夏普比率作出唯一一次选择。

# %% tags=["results"]
# 显示文字：用于回测的预测候选集合：`{set_table.filter(pl.col('role') == 'strategy handoff').height}`
print(
    "Prediction candidate sets for backtesting: "
    f"{set_table.filter(pl.col('role') == 'strategy handoff').height}"
)
# 显示文字：移交的成员数：`{len(prediction_members)}`
print(f"Members handed off: {len(prediction_members)}")
set_table.filter(pl.col("role") == "strategy handoff")

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **先固定总体，再进行测量。** 如果只比较登记库中碰巧存在的结果，每次重新拟合都可能改变比较范围，运行到一半失败的模型族还可能显得只是计算成本较低。预先给成员集合命名，再在这里核实，才能使“这个模型排名高于另一个模型”真正反映模型差异。
#
# **跨日期平均需要能考虑日期间依赖的区间。** 每天测量未来五个交易日收益时，每个观测都与下一观测共享其中四天。将它们当作独立观测会使区间偏窄、t 统计量偏大。该偏差同样作用于每个模型，因而模型先后次序不变，但对显著性的判断会受到影响。
#
# **平均 IC 与 IC 稳定性是两回事。** 跨折平均会遮盖哪些折贡献了结果。如果某配置只在一个窗口中排序良好，在其他窗口中毫无能力，那么这个平均值不能描述读者实际可以交易经历的任何时期。
#
# **两个模型得分相近，本身并不构成两份独立证据。** 如果在共同覆盖的日期上预测高度相关，同时持有二者就会把同一信号的权重加倍。两两比较能区分结论一致和信息冗余；必须在共同观测上计算并保留面板键。若连接悄悄将行数倍增，就会让两个模型比实际显得更相像。
#
# **校准区间描述了数据，却不能保证未来覆盖。** 分割共形预测的覆盖保证需要残差可交换，收益残差却会呈现波动集聚，并受共同市场因子影响。这里的覆盖率用于诊断残差离散程度如何变化，而这正是按宽度分配仓位的方法所暴露的风险。
#
# **因果估计回答另一个问题。** 它估计剔除已声明混杂因素所解释的部分后，处理变量变化会带来怎样的效应。它不为股票打分排序，不能与预测评分放到同一张表中，也不会进入预测集合。
#
# **这里不做筛选。** 排名准确性和策略业绩是不同问题，后者由接下来的笔记本按验证回测夏普比率判断。
#
# **已知局限。** 以上每个数字都来自验证折，而案例推进到这一步时，这些折已经反复看过多次。留出集只打开一次，用于重放验证阶段选定的策略；只有它才提供有关业绩而非选择依据的证据。
