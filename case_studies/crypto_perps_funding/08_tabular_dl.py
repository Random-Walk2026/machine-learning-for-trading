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
# <a id="tabm-on-the-funding-panel-and-what-a-network-adds-that-a-tree-does-not"></a>
#
# # 在资金费率面板上使用 TabM：神经网络比树模型多了什么？
#
# [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 读取的设计矩阵与本笔记本相同：每份永续合约在每个结算时点占一行，每个特征占一列，表中没有任何信息表明各行按时间排序。这些模型的区别在于各自能表达什么。带惩罚项的线性模型为每个特征分配一个系数，可以把权重分摊到一组几乎重复的列上。树集成可以表达交互作用，即在其他特征划定的区域内判断某个特征是否满足条件。但它在每次分裂时只能选择一列，而这里有几列携带的信息几乎相同，因此选中哪一列近乎任意。
#
# 在同一张表上，神经网络用第三种方式回答同一个问题。它的第一层对所有特征做加权求和，因此与线性模型一样，无须在相关列之间做取舍。随后的非线性变换使这些加权和能够组合出线性模型无法表达的交互作用。这就是在这里拟合神经网络的原因，并非出于对神经网络的一般性偏好：前两个笔记本中难以兼顾的两种特性，在这种架构里并没有明显冲突。
#
# **TabM 是一个集成模型，关键就在于集成。** 对多个独立初始化的网络的预测取平均，是让神经网络在表格数据上拟合得更稳定的常用方法，代价通常是要训练多个网络。在 TabM 中，大部分参数只需训练一份。所有成员共享一个两层主干网络，每个成员独有的部分只有一个向量和最后一个线性层。向量为每个隐藏单元保存一个数，用来逐元素缩放主干网络的输出。最终预测取各成员预测的平均值。因此，在 `hidden_dim: 64` 下采用 `n_members: 4`，只需在一个主干网络上增加四个小向量和四个输出层，无须训练四个网络。这也解释了为什么成员数可以比隐藏层宽度增加得多。
#
# **本笔记本拟合四个已声明标签中的三个，其中两个不是收益率。**
# `fwd_ret_8h` 是回归目标。`fwd_dir_8h` 取其正负号，对应二分类任务。`fwd_dir_8h_3c` 为波动小到不值得交易的情况增设一个持平类别，构成三分类任务。由于大多数结算期内的波动都很小，这样定义的类别有意保留了不均衡性。因此，分类请求需要确定的内容比回归请求更多：用于校正类别不均衡的权重要逐折拟合，因为每折的类别比例取决于其自身的训练窗口，而非整个面板。分类请求还会确定一个*连续的*评估目标，这样就能用分类器原本要判断正负的收益率来评价其排序，而不必用它自身的离散标签来评分。
#
# **神经网络在每一轮训练结束时都有一个可供评估的拟合状态**，正如提升模型在每次迭代后都有这样的状态，而线性拟合没有。一轮训练就是遍历一次全部训练行。这些配置均训练 200 轮，每 25 轮保存一次权重，因此每个配置会产生八个可评分的模型，而非一个，每个模型都单独登记。后续环节需要统计的是配置数乘以检查点数，而不只是配置数。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明权重共享集成的成员共享哪些部分、各自保留哪些部分，以及为什么 *k* 个成员的开销远低于 *k* 个网络。
# - 区分回归、二分类和多分类请求，并说明在开始拟合前，各类请求还需要确定哪些内容。
# - 解释为什么类别权重要逐折拟合，而不能在整个面板上只拟合一次，以及跨折沿用同一组权重会产生什么问题。
# - 从已声明的配置中读出训练轮次安排，并说明一次运行会为该配置发布多少个可评分的模型。
# - 说明为什么目录中的标识除了模型和随机种子，还必须绑定设备策略。
#
# **本书参考章节：** 第 18 章，表格数据的深度学习。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定滚动前推验证的各折。标准运行使用 CUDA，持续集成中的精简运行不使用 CUDA。
#
# **写入内容：** 每个配置写入一条训练运行记录，每个检查点写入一套完整的验证预测。这些结果归入一个具名集合，供 [`13_backtest`](13_backtest.ipynb) 读取，并根据验证期回测的夏普比率从中筛选。**本笔记本不做任何排名**，下文输出的数值也不决定本案例接下来使用哪个模型。

# %%
import os

import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    OFFICIAL_POPULATION,
    declared_contracts,
    freeze_official_model_population,
    model_request_catalog,
    open_study,
    plan_model_catalog,
    plan_specs,
    run_model_plan,
)
from case_studies.research import SUPERSEDES_LIVE, supersedes_for_run

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
# 此声明表示，本次运行要延续以整个案例的正式模型集合名称发布的版本谱系。`SUPERSEDES_LIVE` 表达这一意图，无须直接指定哈希值，因为指定的哈希值必须与注册表在每次发布时更新的值一致。`supersedes_for_run` 会根据注册表解析出该值，在全新克隆的仓库中或预览运行时则不传入该值。
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
# 对本笔记本自身的检查点集合作同样的声明。该集合有独立的版本谱系：重新拟合可以让任一谱系向前推进，而不影响另一条。
SUPERSEDES_MODEL_POPULATION: str = SUPERSEDES_LIVE
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABELS = ALL_LABELS
PREVIEW_REDUCTIONS = {}
OVERRIDES = {"class_weight": "balanced", "device": "cuda"}

# %% [markdown]
# <a id="1-resolve-targets-imbalance-policy-and-checkpoints"></a>
#
# ## 1. 确定目标、不均衡处理策略和检查点
#
# 以下步骤不进行拟合。目录将每个已声明的配置与每个标签配对，解析为带有标识的请求。随后的表格列出这些请求实际要执行的内容。其中有三个字段值得留意。
#
# 三个标签的区别首先体现在 `task` 上。回归请求最小化预测值与 `fwd_ret_8h` 之间的平方误差；二分类请求拟合收益率的正负号；三分类请求则在正负之间划出一个持平区间，再拟合收益方向。它们使用相同的特征，目标却各不相同，因此跨任务比较反映的是各自被要求完成什么任务，不能据此判断哪个更好。
#
# 回归请求的 `class_weights` 为空，另外两类请求的该字段则有取值，并且是**逐折**确定的。持平结算期所占的比例取决于具体的训练窗口，而非整个面板：加密货币市场的资金费率状态往往持续较久，覆盖平静期的折与覆盖剧烈波动期的折具有不同的类别比例。如果只在整个面板上计算一组权重，那么每一折采用的校正都会部分取决于其他折的数据。
#
# `checkpoint_schedule` 决定了每个配置如何产生多个可评分的模型。训练总轮数和检查点间隔应从这张表中读取，而非从配置文件读取，因为本次运行遵循的是表中所示的冻结规约。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
official_population = (
    freeze_official_model_population(
        study,
        supersedes=supersedes_for_run(
            study,
            population_name=OFFICIAL_POPULATION,
            declared=SUPERSEDES_POPULATION or None,
            execution_tier=EXECUTION_TIER,
        ),
    )
    if EXECUTION_TIER == "canonical"
    else None
)
requests = model_request_catalog("tabular_dl", labels=LABELS, config_prefix="tabm")
requests

# %% tags=["results"]
plan = plan_model_catalog(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides=OVERRIDES,
    preview_reductions=PREVIEW_REDUCTIONS,
)
# 任务定义和类别不均衡处理方式都是已确定的输入，因此直接从冻结规约中读取，无须在此复述配置文件的内容。
resolved_tasks = [spec["computation"]["task"] for spec in plan_specs(plan)]
resolved_contracts = declared_contracts(plan).with_columns(
    pl.Series("metrics", [task.get("metrics", []) for task in resolved_tasks]),
    pl.Series("imbalance", [task.get("imbalance") for task in resolved_tasks]),
)
resolved_contracts.select(
    "label",
    "config_name",
    "task",
    "continuous_eval_label",
    "imbalance",
    "metrics",
    "checkpoint_value",
    "eligible_rows",
    "training_hash",
)

# %% [markdown]
# 整个案例的模型集合在首次拟合前就已完整登记，因此，即使某个成员后来训练失败，也不会悄然从最初声明的集合中消失。本笔记本只生成其中一个子集，该子集的所有成员都必须在声明范围内。

# %% tags=["results"]
if official_population is not None:
    outside = set(plan.expected_prediction_hashes) - set(official_population.members)
    if outside:
        raise RuntimeError(
            f"{len(outside)} declared checkpoints lie outside the official model population"
        )

# %% [markdown]
# <a id="2-execute-and-validate-the-fitted-state-population"></a>
#
# ## 2. 执行拟合并验证拟合状态集合
#
# 每个配置都在每一折上拟合。每到一个检查点轮次，就将权重连同其摘要值一起保存，并为该检查点登记一套完整的验证预测。只有摘要值匹配时才会复用缓存的拟合状态，因此恢复运行时不会在毫无提示的情况下从已因代码变更而失效的权重继续训练。
#
# 关键在于完整性检查。只有覆盖所属折声明的每一个验证键，预测集才算完整。如果只覆盖了其中大部分键，问题并非结果稍差，而是样本已经不同。回测时将这样的预测集与完整预测集并列，就等于用不同的数据来衡量两个模型。因此，一旦发现集合不完整，运行就会抛出异常，而不会发布该集合。这正是所需的行为：在这里明确报错，代价是重新运行一次；若错误悄然发生，代价则是一次后续环节无法察觉的错误比较。

# %% tags=["results"]
execution = run_model_plan(
    plan,
    supersedes=supersedes_for_run(
        study,
        population_name="crypto-tabm-validation-predictions-v1",
        declared=SUPERSEDES_MODEL_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
    population_name="crypto-tabm-validation-predictions-v1"
    if EXECUTION_TIER == "canonical"
    else None,
)
catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if (
    catalog.height != len(plan.expected_prediction_hashes)
    or catalog.filter(~pl.col("complete")).height
):
    raise RuntimeError("TabM fitted-state or prediction population is incomplete")
catalog.select(
    "label",
    "config_name",
    "task",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "complete",
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **集成的额外开销很小，这正是设计目的。** 四个成员共享一个两层主干网络，每个成员独有的部分只有一个按单元缩放的向量和最后一个线性层。对预测取平均可以让神经网络在表格数据上的拟合更稳定，这里为此付出的代价是四个小张量，而非四个网络。因此，增加成员数的成本很低，增加隐藏层宽度则不然。
# - **任务定义和类别不均衡处理方式是已确定的输入，并非笔记本中的约定。** 要最小化哪个目标、如何校正每折的类别不均衡，都从冻结规约中读取。如果由笔记本代码决定这些事项，同一声明配置的两次运行就可能在标识相同的情况下执行不同的计算。
# - **类别权重属于各折，而非整个面板。** 如果在全部历史数据上只拟合一次权重，每一折使用的校正都会部分取决于它不应看到的时间窗口。
# - **真正要统计的是配置数乘以检查点数。** 每个配置产生八个可评分的模型，各自单独登记。如果把其中的最佳得分当作单个模型的得分来报告，实际报告的就是八次取值中的最大值。正确处理这一问题的筛选步骤在 [`13_backtest`](13_backtest.ipynb) 中执行，本笔记本不做筛选。
# - **标识除了绑定模型和随机种子，还绑定设备策略。** GPU 内核会改变浮点归约运算的顺序，因此，即便权重和数据相同，在不同设备上也可能得到略有差异的数值。将设备策略纳入标识，就能确保不会把一个结果与采用不同算术运算方式得到的结果相比较。
# - **真正的限制是只有两折，而非模型架构。** 本案例的各个模型家族都面临同样的限制：可用的永续合约资金费率历史很短，模型容量再大也无法弥补这一点。
