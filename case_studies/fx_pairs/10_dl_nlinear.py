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
# <a id="nlinear---fx-pairs"></a>
#
# # NLinear - 外汇货币对
#
# NLinear 从固定长度的连续历史序列中减去最后一个观测值，再进行预测。
# 这一变换使模型聚焦于回看窗口内的变化。本笔记本只构建 NLinear 的预测请求。
# 与 TCN、TabM、树模型和线性模型的比较留到
# `12_model_analysis` 中进行，那里可以取得完整的已注册预测集合。
#
# **学习目标**
#
# - 在拟合前确定 NLinear 的回看窗口长度、归一化方式和检查点保存计划。
# - 使用共享的序列筛选规则排除跨越数据缺口的窗口，而非按行位置截取窗口。
# - 验证每个声明的训练轮次都能重新加载权重，并通过目录将检查点交给下游使用。
#
# **书中对应章节**：第 13 章，第 13.4 节
#
# **先修内容**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %%
# 中文说明
# 按已发布的 NLinear 外汇模型配置进行拟合，并将结果编入目录。
"""Fit and catalog the published NLinear FX configuration."""

import json

import polars as pl
import torch

from case_studies.research import (
    ExecutionTier,
    declared_labels,
    open_study,
    plan_models,
    population_supersedes,
    sweep_labels,
)
from utils.modeling import load_configs
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
PRIMARY_LABEL = ""
MAX_SYMBOLS = 0
MAX_FOLDS = 0
FORCE_RETRAIN = False
PREDICTION_SPLIT = "validation"
N_EPOCHS = 0
LOOKBACK = 0
BATCH_SIZE = 0
DEVICE = ""
SEED = 42
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "ddf6c474f3d8"
# 执行层级由参数指定，不能根据是否恰好设置了缩减项来推断。
# 采用这种推断方式时，即使缩小了运行范围，程序仍可能直接在原位置打开案例研究自身的产物，
# 走的仍是生产运行路径。这样一来，读者测试时就会把结果写入正式发布运行所用的位置。
# WORKSPACE 解决了问题的另一半：预览运行没有其他地方可以存放结果。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="resolve-one-forecasting-request"></a>
#
# ## 确定单个预测请求的具体配置
#
# 共享运行程序根据最终确定的标签时间线推导各折的边界。只要缺少一天的观测值，
# 所有跨过该日的回看窗口就都无效。因此，验证覆盖范围可能小于原始验证面板的范围，
# 但仍能准确对应所有符合条件的样本。

# %%
set_global_seeds(SEED)
# 程序在打开研究之前读取缩减设置，因为执行层级决定打开哪项研究，
# 而缩减设置必须与层级一致：没有缩小任何范围的预览运行，实质上是误标了层级的正式运行；
# 如果正式运行带有缩减设置，就会把范围缩小的预测集合
# 以正式名称发布。
REDUCTION_PARAMETERS = {
    "folds": list(range(MAX_FOLDS)) if MAX_FOLDS else None,
    "max_symbols": MAX_SYMBOLS or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
tier = ExecutionTier(EXECUTION_TIER)
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare at least one reduction")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")
study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)

# 本笔记本要针对哪些标签拟合模型，由训练菜单决定，不能只看遍历列表。
# `setup.yaml` 指定案例研究包含哪些标签，各标签的菜单则指定要拟合哪些模型。
# 如果某个待遍历标签的菜单没有声明 `deep_learning:` 节，本笔记本就无需为它拟合模型。
# 在本案例研究中，两者目前一致，因此照搬遍历列表只是碰巧得到了正确答案；菜单一旦改变，程序仍会沿用原列表而不作提示。
# 标签顺序沿用
# `setup.yaml` 的顺序，而不采用 `declared_labels` 读取菜单文件的顺序，因为预测集合按标签命名，
# 并将成员作为有序列表计算哈希。改变顺序就会让已发布的集合获得新标识，
# 即使拟合的模型相同，也必须指明此次运行取代的是哪个集合。
declared = declared_labels(study, "deep_learning")
labels = (
    [PRIMARY_LABEL]
    if PRIMARY_LABEL
    else [label for label in sweep_labels(study) if label in set(declared)]
)

# 如果一次运行实际拟合的标签少于菜单声明的标签，它产生的就不是正式预测集合。
# 下文已固定模型架构，因此只有标签集能缩小集合范围。这类运行必须
# 使用自己的名称发布，以免把不完整的快照注册在正式名称下。
if set(labels) != set(declared) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {len(labels)} of the {len(declared)} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

if PREDICTION_SPLIT != "validation":
    raise ValueError("model selection uses validation predictions; holdout runs start from a lock")
if FORCE_RETRAIN:
    raise ValueError("valid checkpoints are reloaded by identity; change the request to refit")

# DEVICE 为空时，程序会根据本机可用的设备确定其值。对于不支持 "cuda" 的主机，
# 运行程序会拒绝 "cuda" 请求，而不会悄悄切换到其他设备。对于结果需要注册的运行，这正是应有的行为。
# 因此，将默认值硬编码为 "cuda"，会让没有 NVIDIA 显卡的读者无法运行本笔记本，
# 也会让使用 CPU 的持续集成运行器无法运行它。在这里确定设备，仍能让程序在用户明确请求
# "cuda" 而主机不支持时拒绝执行。下文会将最终选定的设备与其他数值计算设置一并打印，
# 因此每次运行使用的设备都有明确记录。
device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
overrides = {
    "device": device,
    **({"n_epochs": N_EPOCHS} if N_EPOCHS else {}),
    **({"batch_size": BATCH_SIZE} if BATCH_SIZE else {}),
    **({"lookback": LOOKBACK} if LOOKBACK else {}),
}
ARCHITECTURE = "nlinear"
menu = {
    label: [
        config["config_name"]
        for config in load_configs(CASE_STUDY_ID, label, family="deep_learning")
    ]
    for label in labels
}
uncovered = {label: sorted(set(names) - {ARCHITECTURE}) for label, names in menu.items()}
for label, names in menu.items():
    if ARCHITECTURE not in names:
        raise RuntimeError(
            f"{ARCHITECTURE} is not in the configured deep_learning menu for {label}: {names}"
        )

requests = [
    study.model(
        family="deep_learning",
        label=label,
        config_name=ARCHITECTURE,
        execution_tier=tier,
        preview_reductions=reductions,
        overrides=overrides,
    )
    for label in labels
]
plan = plan_models(study, requests=requests)

# 本笔记本负责为每个已配置的标签运行一种模型架构。这里也明确列出该模型族菜单中的其余架构，
# 因为如果不说明覆盖范围，就无法区分缺少某个已配置模型的预测集合
# 和完整的预测集合。
configured = {(label, ARCHITECTURE) for label in labels}
planned = {(member.label, member.config_name) for member in plan.members}
if planned != configured:
    raise RuntimeError(
        f"the plan does not match this notebook's declared coverage; "
        f"missing {sorted(configured - planned)}, unexpected {sorted(planned - configured)}"
    )
specs = {member.label: json.loads(member.spec_json) for member in plan.members}
computations = {label: spec.get("computation", spec) for label, spec in specs.items()}
computation = computations[labels[0]]

print(f"Labels: {', '.join(labels)}")
# 显示文字：执行层级：`{tier.value}`
print(f"Execution tier: {tier.value}")
print(f"Device: {computation['numerics']['device']}")
# 显示文字：回看窗口：`{computation['preprocessing']['lookback']}` 个连续的日度观测值
print(f"Lookback: {computation['preprocessing']['lookback']} consecutive daily observations")
for horizon, values in computations.items():
    # 显示文字：符合条件的验证行数，`{horizon}`：`{values['expected_prediction_keys']['n_rows']:,}`
    print(f"Eligible validation rows, {horizon}: {values['expected_prediction_keys']['n_rows']:,}")
for horizon, names in uncovered.items():
    # 显示文字：已配置但本笔记本未运行的 deep_learning 模型，`{horizon}`：`{names or 'none'}`
    print(
        f"Configured deep_learning models this notebook does not run, {horizon}: {names or 'none'}"
    )

# %% [markdown]
# <a id="inspect-identity-bearing-settings"></a>
#
# ## 检查决定标识的设置
#
# 模型请求记录了架构参数、各折的精确划分、预期预测键的摘要，
# 以及必须能够从已保存权重中复现的每个训练轮次。

# %%
checkpoint_schedule = pl.DataFrame(computation["checkpoint_schedule"])
pl.DataFrame(
    {
        "label": list(computations),
        "architecture": [c["model"]["class"] for c in computations.values()],
        "gap_policy": [c["preprocessing"]["gap_policy"] for c in computations.values()],
        "validation_folds": [
            c["expected_prediction_keys"]["n_folds"] for c in computations.values()
        ],
        "key_digest": [c["expected_prediction_keys"]["digest"] for c in computations.values()],
    }
)
checkpoint_schedule

# %% [markdown]
# <a id="record-the-official-population-then-fit-or-reload-nlinear"></a>
#
# ## 记录正式预测集合，然后拟合或重新加载 NLinear
#
# 运行程序会逐折单独验证，之后下游流程才能选择检查点。
# 各检查点的秩相关系数保留作诊断之用，不会据此剔除其他训练轮次。
#
# `SUPERSEDES_POPULATION` 指定本次运行要取代的预测集合的哈希值。预测集合由该次运行发布的所有预测标识组成，
# 因此，凡是改变训练标识的改动，都会在同一名称下产生不同的预测集合。
# 如果没有指明新集合取代哪个快照，注册表就会拒绝写入。
# 这种更替关系是区分各代集合的唯一记录。
# 这里的标识变化源于模型族自身的源文件发生了改动，
# 本笔记本声明的内容并未改变。
#
# `population_supersedes` 决定是否可以传入声明的哈希值。如果该名称已经对应本次声明所生成的那一代集合，
# 就传入该哈希值，这样重新运行时就能找到先前发布的集合。如果声明指向当前生效的那一代集合，
# 也会传入该哈希值，以便重新拟合后发布下一代集合。其他情况均不传入：在读者全新克隆的仓库中，
# Git 会忽略 `run_log/`，注册表里还没有任何一代集合；调用方使用自己的
# `POPULATION_NAME` 时也不传入；预览运行同样不传入，
# 因为其独立注册表中没有以该名称登记的集合。

# %% tags=["results"]
if len(plan.expected_prediction_hashes) != checkpoint_schedule.height * len(labels):
    raise RuntimeError("the plan does not cover every declared epoch checkpoint on every label")
population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{'+'.join(labels)}:nlinear"
population = (
    plan.create_population(
        name=population_name,
        supersedes=population_supersedes(
            study, name=population_name, declared=SUPERSEDES_POPULATION
        ),
    )
    if tier is ExecutionTier.CANONICAL
    else None
)

execution = plan.run()
catalog = execution.catalog_rows.sort("label", "checkpoint_value")
if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("partial NLinear checkpoints cannot pass to backtesting")
for label in labels:
    published = catalog.filter(pl.col("label") == label).get_column("checkpoint_value").to_list()
    if published != checkpoint_schedule["value"].to_list():
        raise RuntimeError(f"catalog checkpoints for {label} differ from the resolved request")

catalog.select(
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "complete",
    "ic_mean",
    "ic_t",
    "training_hash",
    "prediction_hash",
)

# %% [markdown]
# <a id="verify-checkpoint-reload"></a>
#
# ## 验证检查点能否重新加载
#
# 再次执行同一请求会校验拟合状态的摘要，并返回相同的预测标识。
# 本笔记本绝不会从空的缓存路径重建其他模型族。

# %% tags=["results"]
replayed = plan.run()
if set(replayed.catalog_rows.get_column("prediction_hash")) != set(
    catalog.get_column("prediction_hash")
):
    raise RuntimeError("NLinear checkpoint reload changed the prediction population")

if population is not None:
    population.require_complete()
    # 显示文字：正式预测集合：`{population.hash}`
    print(f"Official prediction population: {population.hash}")
else:
    # 显示文字：预览运行生成的序列模型检查点不参与正式比较。
    print("Preview sequence checkpoints remain outside official comparisons.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - NLinear 和 TCN 使用相同的序列筛选规则，但各自保有独立的模型标识。
# - 遇到数据缺口时，程序会剔除受影响的窗口，以免按行位置索引掩盖缺口。
# - 利用已保存的权重即可复现每个声明的检查点，无需重新训练。
