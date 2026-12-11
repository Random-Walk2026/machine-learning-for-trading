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
# <a id="lstm---fx-pairs"></a>
#
# # LSTM - 外汇货币对
#
# LSTM 在回看窗口内逐步传递隐藏状态，每读入一个观测值就更新一次。因此，它能够利用哪些历史信息，既不像 NLinear 减去最后一个观测值那样由运算方式预先确定，也不像 TCN 的空洞卷积堆叠那样受感受野限制。在本案例 `deep_learning` 菜单声明的三种架构中，LSTM 是循环神经网络。本笔记本仅构建 LSTM 的预测请求。与 NLinear、TCN、TabM、树模型和线性模型的比较留到 `12_model_analysis` 中进行，届时可使用完整的已注册预测集合。
#
# **学习目标**
#
# - 在拟合前确定 LSTM 的回看窗口长度、隐藏状态维度、网络深度和检查点计划。
# - 使用统一的序列筛选规则排除跨越缺口的窗口，而不按行位置划分窗口。
# - 对每个声明的训练轮次，验证其权重可以重新加载，且对应的检查点已列入目录，可供下游使用。
#
# **书中对应章节**：第 13 章，第 13.4 节
#
# **先修内容**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %%
# 中文说明
# 按已发布的配置拟合外汇 LSTM 模型，并将结果登记到目录中。
"""Fit and catalog the published LSTM FX configuration."""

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
SUPERSEDES_POPULATION: str = "2f5810edd6cd"
# 执行层级由参数指定，不能根据是否恰好设置了缩减参数来推断。
# 过去采用推断方式时，运行范围即使已经缩减，仍可能直接打开案例自身的产物，而这正是生产路径。
# 这样一来，读者在测试时就会把结果写到正式发布运行使用的位置。
# WORKSPACE 解决的是另一个问题：预览运行没有其他地方可以存放结果。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="resolve-one-forecasting-request"></a>
#
# ## 解析单个预测请求
#
# 共享运行器根据最终确定的标签时间线推导各折的边界。只要缺少一个日度观测值，所有跨越该缺口的回看窗口都会失效。因此，验证实际覆盖的范围可能小于原始验证面板，但覆盖哪些行仍可精确确定。

# %%
set_global_seeds(SEED)
# 在打开研究前先读取缩减参数，因为要打开哪项研究取决于执行层级，而层级必须与缩减设置一致。
# 不缩减任何范围的预览运行，实质上是标错了层级的标准运行；
# 反过来，如果标准运行带有缩减参数，
# 就会以标准名称发布一个范围缩小的预测集合。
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

# 本笔记本要针对哪些标签拟合模型，由训练菜单决定，不能直接照搬遍历列表。
# `setup.yaml` 列出案例包含哪些标签，训练菜单则指定针对某个标签要拟合哪些模型。
# 如果遍历列表中某个标签的菜单没有声明 `deep_learning:` 节，本笔记本就无需为它拟合模型。
# 目前本案例中两者恰好一致，因此照搬遍历列表也碰巧得到了正确结果。
# 但即使菜单发生变化，这种做法仍会悄无声息地给出原先的结果。
# 这里沿用 `setup.yaml` 的顺序，而不用 `declared_labels` 读取菜单文件的顺序，
# 因为预测集合按标签命名，计算哈希时又将成员视为有序列表。改变顺序就会改变已发布集合的标识，
# 即使一次运行拟合的模型完全相同，也必须指明它取代哪个集合。
declared = declared_labels(study, "deep_learning")
labels = (
    [PRIMARY_LABEL]
    if PRIMARY_LABEL
    else [label for label in sweep_labels(study) if label in set(declared)]
)

# 如果一次运行拟合的标签少于菜单声明的标签，所得预测集合就不是标准集合。
# 下文已固定模型架构，因此只有标签集能够缩小预测集合的范围。
# 这种运行必须用自己的名称发布，不能以标准名称注册不完整的快照。
if set(labels) != set(declared) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {len(labels)} of the {len(declared)} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

if PREDICTION_SPLIT != "validation":
    raise ValueError("model selection uses validation predictions; holdout runs start from a lock")
if FORCE_RETRAIN:
    raise ValueError("valid checkpoints are reloaded by identity; change the request to refit")

# DEVICE 留空时，程序会根据本机可用的设备作出选择。如果主机不支持 CUDA，
# 运行器会拒绝 "cuda" 请求，而不会悄然回退。对于结果需要注册的运行，这正是应有的行为。
# 因此，将 "cuda" 硬编码为默认值，会导致没有 NVIDIA 显卡的读者无法运行本笔记本，
# 仅使用 CPU 的 CI 运行器也无法运行它。在这里确定设备后，如果用户明确请求 "cuda" 而主机不支持，请求仍会被拒绝。
# 下文会将最终选定的设备与其他数值计算设置一同打印出来，
# 因此每次运行所用的设备都一目了然。
device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
overrides = {
    "device": device,
    **({"n_epochs": N_EPOCHS} if N_EPOCHS else {}),
    **({"batch_size": BATCH_SIZE} if BATCH_SIZE else {}),
    **({"lookback": LOOKBACK} if LOOKBACK else {}),
}
ARCHITECTURE = "lstm_h64"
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

# 本笔记本负责对每个已配置的标签运行一种架构。
# 这里明确列出该模型家族菜单中的其余架构，
# 否则就无法区分某个预测集合是缺少已配置的模型，还是已经完整。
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
# 显示文字：回看窗口：`{computation['preprocessing']['lookback']}` 个连续日度观测值
print(f"Lookback: {computation['preprocessing']['lookback']} consecutive daily observations")
for horizon, values in computations.items():
    # 显示文字：符合条件的验证行数，`{horizon}`：`{values['expected_prediction_keys']['n_rows']:,}`
    print(f"Eligible validation rows, {horizon}: {values['expected_prediction_keys']['n_rows']:,}")
for horizon, names in uncovered.items():
    # 显示文字：已配置但本笔记本不运行的 deep_learning 模型，`{horizon}`：`{names or 'none'}`
    print(
        f"Configured deep_learning models this notebook does not run, {horizon}: {names or 'none'}"
    )

# %% [markdown]
# <a id="inspect-identity-bearing-settings"></a>
#
# ## 检查决定标识的设置
#
# 模型请求记录架构参数、各折的确切划分、预期预测键的摘要值，以及必须能够用已保存权重复现的每个训练轮次。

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
# <a id="record-the-official-population-then-fit-or-reload-the-lstm"></a>
#
# ## 登记正式预测集合，再拟合或重新加载 LSTM
#
# 运行器会逐折验证，之后下游流程才能选择检查点。各检查点的秩相关系数保留作诊断之用，不会据此剔除其他训练轮次。
#
# `SUPERSEDES_POPULATION` 指定本次运行所取代的预测集合的哈希值。预测集合由本次运行发布的预测标识组成，因此，任何导致训练标识变化的改动都会在同一名称下产生不同的集合。此时必须指明新集合取代哪个快照，否则注册表会拒绝写入。只有这条更替记录能够区分各代集合。这里的标识变化源于模型家族自身源文件的改动，本笔记本声明的内容并未改变。
#
# `population_supersedes` 决定是否传入所声明的哈希值。有两种情况会传入该值：如果该名称下已有本次声明产生的那一代集合，重新运行时就会定位到先前发布的集合；如果声明指向当前生效的那一代集合，重新拟合时就会发布下一代。其他情况均不传入该值，包括读者刚克隆仓库时（Git 忽略 `run_log/`，注册表中还没有任何一代集合）、调用者使用自己的 `POPULATION_NAME` 时，以及执行预览运行时（其独立注册表中没有以该名称登记的集合）。

# %% tags=["results"]
if len(plan.expected_prediction_hashes) != checkpoint_schedule.height * len(labels):
    raise RuntimeError("the plan does not cover every declared epoch checkpoint on every label")
population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{'+'.join(labels)}:lstm_h64"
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
    raise RuntimeError("partial LSTM checkpoints cannot pass to backtesting")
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
# 再次执行同一请求会校验拟合状态的摘要值，并返回相同的预测标识。本笔记本绝不会从空的缓存路径重建另一个模型家族。

# %% tags=["results"]
replayed = plan.run()
if set(replayed.catalog_rows.get_column("prediction_hash")) != set(
    catalog.get_column("prediction_hash")
):
    raise RuntimeError("LSTM checkpoint reload changed the prediction population")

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
# - LSTM、NLinear 和 TCN 使用相同的序列筛选规则，但各自保留独立的模型标识，因此每个模型都只在满足自身回看窗口要求的数据行上评分。
# - 数据缺口会使受影响的窗口被剔除，不会被按行位置索引的方式掩盖。
# - 利用保存的权重即可复现每个声明的检查点，无需重新训练。
