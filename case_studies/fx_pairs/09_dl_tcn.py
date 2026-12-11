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
# <a id="temporal-convolutional-network---fx-pairs"></a>
#
# # 时间卷积网络 - 外汇货币对
#
# 对于每个货币对，时间卷积网络都读取固定数量的连续日度观测值。
# 如果缺少某一天的观测值，所有跨过该日的回看窗口都会失效。
# 共享的序列运行器据此确定有效窗口的端点网格，仅用此前可观测的数据行为每个验证折提供初始历史序列，
# 保存训练轮次检查点，并按同一网格发布预测结果。
#
# **学习目标**
#
# - 定义一个序列模型请求，无需在本笔记本中重新构建窗口。
# - 查看运行器依据观测频率判定的有效端点，以及它记录的检查点标识。
# - 重新加载拟合后的权重，并通过共享目录传递完整的预测结果。
#
# **书中对应章节**：第 13 章，第 13.2 节和第 13.4 节
#
# **先修内容**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %%
# 中文说明
# 按已发布的外汇 TCN 配置拟合模型，并将结果登记到目录中。
"""Fit and catalog the published TCN FX configuration."""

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
SUPERSEDES_POPULATION: str = "3cf95f3b150d"
# 执行层级由参数指定，不能根据是否恰好设置了缩减参数来推断。
# 过去采用推断方式时，即便缩小了运行范围，也可能直接在原处打开案例研究自身的产物，
# 也就是使用生产路径。这样一来，读者测试时就会把结果写到正式发布运行使用的位置。
# WORKSPACE 同样不可或缺：没有它，预览运行就没有别处可以存放结果。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="plan-the-sequence-request"></a>
#
# ## 规划序列模型请求
#
# 减少交叉验证折数或货币对数量，就会生成预览。训练轮数、回看长度和批量大小都是显式的模型覆盖参数：
# 更改其中任意一项都会产生不同的训练标识。
# 在任何训练开始之前，规划阶段就会确定该标识、有效的验证键，
# 以及所有已声明的训练轮次检查点。

# %%
set_global_seeds(SEED)
# 打开研究之前先读取缩减参数，因为执行层级决定打开哪个研究，
# 而缩减设置必须与层级一致：未缩小任何范围的预览运行，其实是层级标错了的正式运行；
# 如果正式运行带有缩减参数，就会用正式名称发布一个范围缩小的
# 预测集合。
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

# 本笔记本针对哪些标签拟合模型，由训练菜单决定，不能只看扫描列表。
# `setup.yaml` 说明本案例研究包含哪些标签，各标签的菜单说明要拟合哪些模型。
# 如果某个扫描标签的菜单没有声明 `deep_learning:` 节，本笔记本就无需为该标签拟合模型。
# 在本案例研究中，两者目前恰好一致，所以照搬扫描列表只是碰巧得到了正确答案；
# 即使菜单发生变化，这种写法仍会悄无声息地给出原来的答案。标签顺序沿用
# `setup.yaml` 中的顺序，而不采用 `declared_labels` 读取菜单文件的顺序，因为预测集合按标签命名，
# 其哈希值按有序成员列表计算。改变顺序就会赋予已发布的集合集合标识之外的新标识，
# 即使拟合的是相同的模型，也必须指明此次运行取代哪个集合。
declared = declared_labels(study, "deep_learning")
labels = (
    [PRIMARY_LABEL]
    if PRIMARY_LABEL
    else [label for label in sweep_labels(study) if label in set(declared)]
)

# 如果一次运行拟合的标签少于菜单声明的标签，它产生的就不是正式预测集合。
# 下文已固定模型架构，因此只有调整标签集才能缩小集合范围。这类运行必须使用自己的名称发布，
# 不能用正式名称登记不完整的快照。
if set(labels) != set(declared) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {len(labels)} of the {len(declared)} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

if PREDICTION_SPLIT != "validation":
    raise ValueError("model selection uses validation predictions; holdout runs start from a lock")
if FORCE_RETRAIN:
    raise ValueError("valid checkpoints are reloaded by identity; change the request to refit")

# DEVICE 为空时，程序会选用本机可用的设备。如果主机不支持 CUDA，
# 运行器会拒绝 "cuda" 请求，而不会自动回退。对于结果要写入注册表的运行，这种约定是恰当的。
# 因此，将默认值硬编码为 "cuda" 曾导致没有 NVIDIA 显卡的读者无法运行本笔记本，
# 仅使用 CPU 的持续集成运行器也无法运行它。在这里确定设备后，如果用户显式请求
# "cuda" 而主机不支持，运行器仍会拒绝该请求。下文会把最终选定的设备与其余数值计算设置一同打印，
# 因此每次运行都会明确显示所用设备。
device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
overrides = {
    "device": device,
    **({"n_epochs": N_EPOCHS} if N_EPOCHS else {}),
    **({"batch_size": BATCH_SIZE} if BATCH_SIZE else {}),
    **({"lookback": LOOKBACK} if LOOKBACK else {}),
}
ARCHITECTURE = "tcn"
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

# 本笔记本须针对每个已配置的标签拟合一种架构。这里也明确列出该模型家族菜单中的其余架构，
# 因为如果不列出，就无法区分缺少某个已配置模型的预测集合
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
# 显示文字：回看长度：`{computation['preprocessing']['lookback']}` 个连续的日度观测值
print(f"Lookback: {computation['preprocessing']['lookback']} consecutive daily observations")
for horizon, values in computations.items():
    # 显示文字：`{horizon}` 的有效验证行数：`{values['expected_prediction_keys']['n_rows']:,}`
    print(f"Eligible validation rows, {horizon}: {values['expected_prediction_keys']['n_rows']:,}")
for horizon, names in uncovered.items():
    # 显示文字：已配置但本笔记本不运行的 deep_learning 模型，`{horizon}`：`{names or 'none'}`
    print(
        f"Configured deep_learning models this notebook does not run, {horizon}: {names or 'none'}"
    )

# %% [markdown]
# <a id="inspect-the-declared-checkpoints-and-gap-policy"></a>
#
# ## 查看已声明的检查点和观测缺口处理规则
#
# 解析后的请求记录了确切的验证键，以及窗口排除规则：如果某天应有的观测缺失，所有跨过该日的窗口都会被排除。
# 下列检查点的值表示训练轮次，并非根据 IC 筛选出的汇总结果。

# %%
checkpoint_schedule = pl.DataFrame(computation["checkpoint_schedule"])
input_summary = pl.DataFrame(
    {
        "label": list(computations),
        "gap_policy": [c["preprocessing"]["gap_policy"] for c in computations.values()],
        "validation_folds": [
            c["expected_prediction_keys"]["n_folds"] for c in computations.values()
        ],
        "validation_rows": [c["expected_prediction_keys"]["n_rows"] for c in computations.values()],
        "key_digest": [c["expected_prediction_keys"]["digest"] for c in computations.values()],
    }
)
input_summary
checkpoint_schedule

# %% [markdown]
# <a id="record-the-official-population-then-fit-or-reload-the-tcn"></a>
#
# ## 记录正式预测集合，然后拟合或重新加载 TCN
#
# 本笔记本与直接通过 Python 调用的程序使用同一个解析后的请求。只要缺少任意一折、任一预测值不是有限数，
# 或预测键与符合条件的键不一致，发布就会失败。
#
# `SUPERSEDES_POPULATION` 指定本次运行所取代的预测集合的哈希值。每次运行发布的所有预测标识构成一个集合，
# 因此，任何导致训练标识改变的变动都会在同一名称下产生不同的集合。
# 如果不指明新集合取代哪个快照，注册表就会拒绝写入。
# 这种承继关系是区分各代集合的唯一记录。
# 这里的标识之所以发生变化，是因为模型家族自身的源文件有改动，
# 而本笔记本声明的内容并未改变。
#
# `population_supersedes` 决定是否传入所声明的哈希值。如果该名称下已有本项声明所产生的那一代集合，
# 就传入该哈希值，这样重新运行时就会定位到先前发布的集合。如果本项声明指明要取代的是当前生效的那一代集合，
# 也会传入该值，这样重新拟合就会发布下一代集合。
# 其他情况下均不传入该值：在读者刚克隆的仓库中，
# Git 会忽略 `run_log/`，注册表里还没有任何一代集合；调用者使用自己的
# `POPULATION_NAME` 时也不传入；预览运行同样如此，因为其独立注册表在该名称下没有任何记录。

# %% tags=["results"]
if len(plan.expected_prediction_hashes) != checkpoint_schedule.height * len(labels):
    raise RuntimeError("the plan does not cover every declared epoch checkpoint on every label")
population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{'+'.join(labels)}:tcn"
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
    raise RuntimeError("partial TCN checkpoints cannot pass to backtesting")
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
# <a id="reload-the-fitted-state"></a>
#
# ## 重新加载拟合后的状态
#
# 再次进行相同的调用，会校验已保存的权重并返回相同的预测标识。
# 与其他模型家族的比较应在所有家族都运行完毕后，在 `12_model_analysis` 中进行。

# %% tags=["results"]
replayed = plan.run()
if set(replayed.catalog_rows.get_column("prediction_hash")) != set(
    catalog.get_column("prediction_hash")
):
    raise RuntimeError("TCN checkpoint reload changed the prediction population")

if population is not None:
    population.require_complete()
    # 显示文字：正式预测集合：`{population.hash}`
    print(f"Official prediction population: {population.hash}")
else:
    # 显示文字：预览运行的序列模型检查点不参与正式比较。
    print("Preview sequence checkpoints remain outside official comparisons.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 回看窗口是否有效，取决于观测值在规定的日度频率下是否连续。
# - 为验证折准备初始历史序列时，只使用此前可观测的数据行，不引入训练目标值。
# - 每个已保存的训练轮次检查点都可供回测阶段使用。
