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
# <a id="tabular-deep-learning---fx-pairs"></a>
#
# # 表格数据深度学习 - 外汇货币对
#
# TabM 用一个小型神经网络逐行处理交易决策数据，无需将历史数据转换为序列。本笔记本将已发布的模型容量配置提交给共享的 TabM 运行器。运行器在每个训练折内拟合预处理步骤，保存所有已声明的权重检查点，并为每个检查点单独发布一套完整的验证集预测。
#
# **学习目标**
#
# - 在请求中显式列出神经网络容量和检查点保存计划。
# - 验证每一折的每个训练轮次检查点都保存了可重新加载的拟合状态。
# - 使用完整的预测记录继续后续分析，无需按秩相关系数选择检查点。
#
# **书中对应章节**：第 12 章第 12.3 节
#
# **前置要求**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %%
# 中文说明
# 按已发布的 TabM 外汇模型配置进行拟合，并将结果登记到目录中。
"""Fit and catalog the published TabM FX configurations."""

import polars as pl
import torch

from case_studies.research import (
    SUPERSEDES_LIVE,
    ExecutionTier,
    declared_labels,
    narrows_declared_catalog,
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
BATCH_SIZE = 0
DEVICE = ""
SEED = 42
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
# 执行级别由参数指定，不能根据是否恰好设置了缩减项来推断。
# 过去采用推断方式时，即使缩小了运行范围，程序仍可能在原位置打开案例研究自身的产物，
# 而这个位置正是生产路径。这样一来，读者测试时就会把结果写到正式运行使用的位置。
# WORKSPACE 是另一个必要条件：没有独立工作区，预览运行就没有别处可存放结果。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="select-the-task-and-execution-tier"></a>
#
# ## 选择任务和执行级别
#
# 正式运行采用配置中的全部数据折、交易品种、训练轮次和批量设置。预览运行声明要缩减的项目，使用独立工作区，并在其中创建预览标识。预览运行可以验证执行流程能否走通，但不能加入正式模型集合。
#
# 程序在打开研究之前读取缩减项，因为执行级别决定打开哪项研究，而缩减项必须与该级别一致。没有缩减任何项目的预览运行，实际上是标错了级别的正式运行。反过来，带有缩减项的正式运行会以正式名称发布一个成员不全的集合。

# %%
set_global_seeds(SEED)
REDUCTION_PARAMETERS = {
    "folds": list(range(MAX_FOLDS)) if MAX_FOLDS else None,
    "max_symbols": MAX_SYMBOLS or None,
    "n_epochs": N_EPOCHS or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
tier = ExecutionTier(EXECUTION_TIER)
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare at least one reduction")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")
study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)

# 本笔记本针对哪些标签拟合模型，由训练菜单决定，不能只看遍历列表。
# `setup.yaml` 列出案例研究包含的标签，每个标签的菜单指定要为它拟合哪些模型。
# 即使某个标签在遍历列表中，只要它的菜单没有声明 `tabular_dl:` 节，本笔记本就无需为它拟合模型。
# 目前，本案例研究的菜单与遍历列表恰好一致，所以照抄遍历列表也碰巧得到了正确结果。
# 但菜单一旦变更，这种写法仍会沿用原来的列表，且不会给出提示。标签顺序沿用
# `setup.yaml` 中的顺序，无须改用 `declared_labels` 读取菜单文件的顺序，因为集合按标签命名，
# 计算哈希时又将成员视为有序列表。因此，调整顺序会改变已发布集合的标识，
# 即使拟合的模型完全相同，也必须声明本次运行取代哪个旧集合。
fits_tabm = set(declared_labels(study, "tabular_dl"))
labels = (
    [PRIMARY_LABEL]
    if PRIMARY_LABEL
    else [label for label in sweep_labels(study) if label in fits_tabm]
)

if PREDICTION_SPLIT != "validation":
    raise ValueError("model selection uses validation predictions; holdout runs start from a lock")
if FORCE_RETRAIN:
    raise ValueError("valid checkpoints are reloaded by identity; change the request to refit")


print(f"Labels: {', '.join(labels)}")
# 显示文字：执行级别：`{tier.value}`
print(f"Execution tier: {tier.value}")
# DEVICE 为空时，程序会根据本机可用的硬件选择设备。在不支持 CUDA 的主机上，运行器会拒绝 "cuda" 请求，
# 不会悄悄改用其他设备。对于结果要登记到注册表的运行，这种约定是合适的。因此，将默认值写死为 "cuda" 会导致
# 没有 NVIDIA 显卡的读者无法运行本笔记本，只配备 CPU 的持续集成运行器也无法运行它。
# 在这里确定设备，既能在用户明确请求 "cuda" 而主机不支持时继续拒绝该请求，
# 也能打印所选设备，让每次运行实际使用的设备都清楚可见。
device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# %% [markdown]
# <a id="build-the-published-requests"></a>
#
# ## 按已发布的配置构建请求
#
# YAML 菜单提供模型架构设置和生产运行的检查点保存计划。预览时，可以在参数单元格中减少训练轮数或调整批量大小，无需修改菜单。

# %%
overrides = {
    "device": device,
    **({"batch_size": BATCH_SIZE} if BATCH_SIZE else {}),
}
menu = [
    (label, config)
    for label in labels
    for config in load_configs(CASE_STUDY_ID, label, family="tabular_dl")
]

# `PRIMARY_LABEL` 会缩小拟合范围，因此这类运行声明的成员与正式集合的成员不同。
# 集合一经写入便不可更改，所以这类运行必须以自己的名称发布。
# 程序逐一比较 `(label, config_name)` 组合，不能只比较行数。
# 若组合不全，程序会在这里直接说明原因，无需等到几个单元格之后才看到一条关于哈希值的消息。
if (
    narrows_declared_catalog(
        study,
        "tabular_dl",
        pl.DataFrame(
            {
                "label": [label for label, _ in menu],
                "config_name": [config["config_name"] for _, config in menu],
            }
        ),
    )
    and not POPULATION_NAME
):
    raise ValueError(
        f"this run declares {len(menu)} label-configuration pairs, which is not the complete "
        "declared catalog, so it cannot publish the canonical population; pass POPULATION_NAME "
        "to give it its own"
    )
requests = [
    study.model(
        family="tabular_dl",
        label=label,
        config_name=config["config_name"],
        execution_tier=tier,
        preview_reductions=reductions,
        overrides=overrides,
    )
    for label, config in menu
]

pl.DataFrame(
    {
        "config_name": [request.config_name for request in requests],
        "label": [request.label for request in requests],
        "device": [device] * len(requests),
        "execution_tier": [request.execution_tier.value for request in requests],
    }
)

# %% [markdown]
# <a id="declare-every-epoch-checkpoint-before-training"></a>
#
# ## 在训练前声明所有要保存检查点的轮次
#
# 本笔记本需要为下游提供多少种配置，由预先声明的检查点保存轮次决定，与随后的实际运行结果无关。规划阶段无需训练即可确定每一种配置。这样，只要有成员运行失败，就能看出集合缺了哪一项，而不会只看到一份变短的目录。

# %% tags=["results"]
plan = plan_models(study, requests=requests)
if len(plan.expected_training_hashes) != len(requests):
    raise RuntimeError("each TabM configuration must plan exactly one training identity")

configured = {(label, config["config_name"]) for label, config in menu}
planned = {(member.label, member.config_name) for member in plan.members}
if planned != configured:
    raise RuntimeError(
        "the plan does not match the configured TabM menu; "
        f"missing {sorted(configured - planned)}, unexpected {sorted(planned - configured)}"
    )

pl.DataFrame(
    {
        "label": [member.label for member in plan.members],
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)

# %% [markdown]
# <a id="record-the-official-population-then-fit-or-reload-every-capacity-choice"></a>
#
# ## 登记正式集合，再逐一拟合或重新加载各容量配置的模型
#
# 兼容的 TabM 请求共用同一份已生成的基础数据折。每个候选配置各自保留缩放参数、随机状态、权重和预测标识。任何成员运行失败都会中止该单元格的执行。
#
# `SUPERSEDES_POPULATION` 声明本次运行要延续此前以该名称发布的集合的版本谱系。一个集合由它发布的所有预测标识构成，因此只要训练标识发生变化，同一名称下就会产生不同的集合。如果没有指明新集合取代哪个快照，注册表就会拒绝写入。区分各代集合的唯一记录就是这条版本谱系。本例中，引起标识变化的是模型家族自身源文件的改动，笔记本中声明的内容并未改变。
#
# `SUPERSEDES_LIVE` 无需引用具体的哈希值即可表达这一意图。如果直接引用哈希值，它就必须与注册表中的当前值一致，而注册表每次发布都会更新这个值。因此，提交到版本库的哈希值大多指向注册表已经替换的旧版本。`population_supersedes` 根据集合名称解析这项声明：重复执行同一次运行时，会找到它先前发布的集合；重新拟合时，则会发布下一代集合，取代当前生效的集合。在其他情况下均不传入替代信息：在读者刚克隆的仓库中，Git 忽略了 `run_log/`，注册表里还没有任何一代集合；调用方使用自己的 `POPULATION_NAME` 时也不传入；预览运行同样如此，因为其独立注册表中没有以该名称登记的集合。

# %% tags=["results"]
population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{'+'.join(labels)}:tabular_dl"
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
if len(execution.runs) != len(requests):
    raise RuntimeError("the TabM runner did not return every requested configuration")

catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("partial TabM checkpoints cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each configuration and epoch checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every TabM prediction must name its epoch checkpoint")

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
# <a id="reload-the-checkpoint-population"></a>
#
# ## 重新加载检查点集合
#
# 再次执行相同请求时，程序会验证已保存的检查点清单，并返回与之前相同的目录条目标识。程序不会用空的缓存摘要或按信息系数（IC）选出的单个检查点来替代完整结果。

# %% tags=["results"]
replayed = plan.run()
if set(replayed.catalog_rows.get_column("prediction_hash")) != set(
    catalog.get_column("prediction_hash")
):
    raise RuntimeError("TabM checkpoint reload changed the prediction population")

if population is not None:
    population.require_complete()
    # 显示文字：正式预测集合：`{population.hash}`
    print(f"Official prediction population: {population.hash}")
else:
    # 显示文字：预览检查点不参与正式比较，也不参与留出集评估所用配置的选择。
    print("Preview checkpoints remain outside official comparison and holdout selection.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 共享的 TabM 计算流程负责仅用训练数据拟合预处理步骤，并持久化保存检查点。
# - 回测阶段可以使用每个已声明轮次的检查点。
# - 秩相关系数是目录中的诊断字段，不用作选择检查点的规则。
