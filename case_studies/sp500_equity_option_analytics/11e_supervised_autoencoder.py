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
# <a id="option-analytics-the-factor-model-that-is-allowed-to-see-the-target"></a>
#
# # 期权分析：在训练中使用目标变量的因子模型
#
# 这一家族此前的模型都没有直接利用评分目标训练。PCA、IPCA 及条件自编码器靠重构面板已经实现的收益拟合；[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 按无套利矩条件拟合。这些目标函数均未包含最终评分依据的前瞻收益，所以 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 可以越来越好地重构横截面，IC 却未必随之上升。
#
# **监督式自编码器把前瞻收益加入自编码器的损失函数。** 瓶颈层仍需描述横截面，现在还要承担预测任务，这就是本笔记本研究的变化。
#
# 不过，它与 [`11c`](11c_conditional_autoencoder.ipynb) 并不是一个控制充分的对比实验，要先读预设，再看结果。二者共用特征、分折、标签及训练轮次计划，但损失之外还有三项区别：这里的瓶颈为 96 个因子，另一个采用 IPCA 规模的 5 个；编码器分别为 `(896, 448, 448, 256)` 和 `(32,)`；学习率分别为 1e-4 与 1e-3。因此，在 [`13_model_analysis`](13_model_analysis.ipynb) 中看到的差距不能单独归因于监督训练。训练日志中的 `sae (K=5)` 在同一问题上也容易误导：`run_sae_fold` 直接丢弃 `n_factors`，真正确定宽度的是 `bottleneck_dim`。
#
# **它是这一家族拟合能力最强、因而也最容易过拟合的模型。** 重构目标是一项约束，要求瓶颈解释共同波动，无论这对预测有无帮助。加入目标变量后，约束向评分目标的方向放松，而数据只有两个验证折，横截面此前又已被反复研究。下表要衡量的正是：在验证划分上，放松约束究竟带来什么。
#
# **学习目标。** 完成本笔记本后，你将能：
#
# - 说出本模型与条件自编码器的四项区别，并解释为何其中只有一项是比较真正要研究的问题。
# - 说明因子模型加入监督为何意味着约束较弱，而非新增输入信息。
# - 将两本笔记本作为对照实验阅读，指出具体控制了哪些条件。
# - 说明为何这里的验证 IC 更高也不足以证明监督训练有益。
#
# **对应书中章节**：第 14 章第 14.4 节（自编码器因子模型）与第 14.5 节（监督式瓶颈改变了什么）。第 6 章第 6.7 节（搜索计数与运行日志）介绍本笔记本写入的运行日志。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 与 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已建立前向滚动分折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍整个模型家族；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 则是对此解读时使用的无监督参照。
#
# **写出内容**：每个标签一条训练运行和十套完整的验证预测，每个检查点一套；存入 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/`，归属于以本模型命名的候选总体。这个家族拆分为五本笔记本，各发布自己的总体。[`13_model_analysis`](13_model_analysis.ipynb) 将它们与其他家族比较，[`14_backtest`](14_backtest.ipynb) 再依据验证回测夏普比率做最终选择。**选择发生在回测阶段。**

# %%
# 中文说明
# 在各个前向滚动折上拟合期权分析案例已声明的监督式自编码器候选总体。
"""Fit the declared option-analytics supervised-autoencoder population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    plan_models,
    planned_model_plan,
    population_supersedes,
    primary_label,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "9d91aafd2b10"
DEVICE: str = ""

MODEL_NAME = "sae"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11e_supervised_autoencoder",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置声明了什么
#
# 训练菜单声明 `latent_factors:` 的标签都要拟合。下面直接读取清单，避免在说明里写死一个数量；一旦第六个标签声明这个家族，写死的数字就会过时。标签名称的含义如下：`fwd_ret_5d` 是决策日后五个交易日的股票总收益，`fwd_ret_10d` 是十个交易日的同类收益，`fwd_ret_risk_adj_5d` 是五日收益除以自身离散程度的某项度量。仅声明线性模型与梯度提升的 `fwd_dir_*` 分类标签原本不属于这里，并非事后被剔除。
#
# 在这一家族中，标签对本模型最重要。对其余四种模型，标签只决定以何目标为预测评分，三行对应的拟合本身相同。这里标签*直接进入目标函数*，因此三行代表三个不同模型，而不是同一模型的三种读法。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 声明 `n_factors: 5`、`n_epochs: 50`、`checkpoint_interval: 5`，`case_studies/config/cae/cae.yaml` 也声明了这三个键。训练轮次计划确实相同，但 `n_factors` 并不实际共享：`run_sae_fold` 会删除该参数，改由 `bottleneck_dim` 决定宽度，这里是 96，而条件自编码器是 5。因此不能把训练日志里的 `sae (K=5)` 当成真实因子数。
#
# 案例可在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs` 下覆盖这些设置，凡显式给出的值优先。本案例为 `sae` 声明 `batch_size` 为 10,000 行。这个值恰好等于运行器原本就采用的默认值：`run_sae_fold` 的默认值也是 10,000，`run_cae_fold` 一直以来亦如此。显式声明的意义是让批量大小进入训练身份哈希，而非隐式继承安装版本的默认值。这里最重要的还不是梯度估计方式，而是是否分批。未传值时 `SAEConfig.batch_size` 为 `None`，库会将整个训练窗口作为一批。本例约 250,000 行，24 GB 显卡无法容纳。缩减运行还可通过 `PREVIEW_REDUCTIONS` 再次覆盖，相应限制会成为预览身份的一部分。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 限定拟合的标签。缩减运行的成员与标准总体不同，而总体写入后不可变，故须以独立名称发布。否则，在新工作区会把不完整的快照登记在标准名称下；已有完整总体时，登记库会拒绝。
#
# 应与本模型自己声明的行对照，而非整个 `latent_factors` 目录。模型家族拆分为五本，每本只发布一种模型，完整目录为本笔记本发布量的五倍。若以全目录为参照，就会把每一次标准运行误报为缩减运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs"></a>
#
# ### 本模型在哪种设备上训练
#
# `config/setup.yaml` 为潜在因子家族声明使用 CUDA。设备属于参与哈希的计算设置。若省略，库会选择宿主机碰巧拥有的设备，训练身份就取决于主机。[`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 特意覆盖为 `cpu`，因为其运行器采用 NumPy 与 SciPy，根本不接受设备参数。本模型用 torch 在声明的设备上训练，直接沿用家族设置。
#
# 没有显卡的机器不能运行指定设备，库也不自动替代：声明 CUDA 却不可用时，潜在因子运行时会报错，防止静默回退到 CPU 改变拟合。`DEVICE` 可指定另一次运行实际拟合的设备，需和 `POPULATION_NAME` 一起使用。设备进入训练身份，改变它就会得到不同的成员集，须使用独立名称发布，不能写入原声明对应的总体。

# %%
overrides: dict = {"device": DEVICE} if DEVICE else {}
# 显示文字：训练设备：`{DEVICE or 'the family declaration in config/setup.yaml (cuda)'}`
print(f"training device: {DEVICE or 'the family declaration in config/setup.yaml (cuda)'}")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应起来
#
# 菜单项指定了估计器、因子数和训练轮次安排，却没有说明当前有哪些特征列、前向滚动验证的各折如何划分，也没有说明哪些证券代码与日期的组合同时具有收益率和标签。**制定计划**时，无须拟合模型，就能确定这些信息，并据此算出每次训练和每组预测的标识。需要检查四项内容：
#
# - **同一标签各行的 `feature_count` 和 `eligible_rows` 应分别一致。** 如果某行的计数与相邻行不同，说明该行标签所用的样本与相邻行不同。*不同标签之间*的可用行数会有差异，因为在样本末尾，有些决策日之后还剩足够的交易日计算五日前瞻收益，却已不足以计算十日前瞻收益。
# - **各行的 `folds` 均相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 确定的前向滚动验证折数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的范围**，留作检验的 2021 年数据全部在此范围之外。
# - **`checkpoints` 为 10**，与 [`11c`](11c_conditional_autoencoder.ipynb) 完全一致，因此可以在相同的训练轮次比较两个模型。这只控制了一个维度，还不足以构成受控比较。第 5 节列出了两套预设中另外三项不同的设置。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
)
plan = plan_models(study, requests=requests)

planned_model_plan(plan).select(
    "label",
    "config_name",
    "task",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# 规划也能发现候选总体不完整。即便实际拟合的标签少于菜单声明，运行仍会打印 IC 表并登记相应行；若不和计划比对，它不会主动报告遗漏。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded supervised-autoencoder menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签－配置组合
print(f"{len(requested_pairs)} label-configuration pairs")
# 显示文字：`{len(plan.expected_training_hashes)}` 个训练身份
print(f"{len(plan.expected_training_hashes)} training identities")
# 显示文字：`{len(plan.expected_prediction_hashes)}` 套验证预测
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选总体
#
# `run_model_population` 运行全部计划请求。对每个请求逐折执行下列步骤：
#
# 1. 将每只股票的特征送入网络，产生 `n_factors` 个因子敞口。
# 2. 求因子收益，使其与这些敞口相乘后尽可能重构训练期已实现收益。
# 3. 同时评估重构误差*以及*相对该折前瞻收益标签的预测误差，将两者反向传播到网络。
# 4. 在每个验证日期，把当日特征输入已拟合网络以生成预测。
#
# 第 3 步是目标函数与 [`11c`](11c_conditional_autoencoder.ipynb) 的区别，后者这一步只有重构项。
#
# **这里传入计划，而非单独解析好的请求；对这一家族这只影响计划表能列出什么，不改变拟合顺序。** 线性、梯度提升与 TabM 适配器都提供批量运行器，可为多个配置共用一套分折准备，而潜在因子适配器没有，因此无论走哪条路径，请求均独立拟合。实际上也没什么可共享：这里让同一模型针对三个标签拟合，每个标签对应不同的样本行，在本例中连目标函数也不同。传计划会少掉 `eligible_entities`，它需要完整资格键；但只要股票池变化，上方的 `eligible_rows` 也会变化，所以该列原先承担的检查仍保留。
#
# **这次调用发布的是一个候选总体**：在首次拟合前，就写下准备生成的各预测集，形成有名称、不可变的清单。执行后，每个成员都须存在且完整，下游比较的范围才明确定义。
#
# <a id="why-this-run-supersedes-a-population-rather-than-resolving-to-one"></a>
#
# ### 为何本次要替换一个总体，而非直接解析到现有总体
#
# 训练身份记录运行器*声明的行为版本*，并不保存运行器源码的摘要。`case_studies/utils/latent_factors/versions.py` 保存这些版本常数，`sae` 的版本为 2。早先 `run_sae_fold_with_library` 曾漏传 `batch_size`，库把缺省值解释为整个训练窗口一次性构成一批；那是另一种计算，其结果不能复用。
#
# 此处将被替代的代次使用的计算其实已经修正，只是早于版本文件出现。它在 2026-08-29 拟合时已经传入 `batch_size`，但当时距离 `versions.py` 创建还有数小时，因此登记为 `sae/v1`。所以这次重拟合并不是修正指标，而是将相同计算以代码库现已声明的版本重新登记。留出期重建会比较记录中的版本与当前版本，不一致即拒绝；完成重新登记后才能评估这个配置。
#
# `population_supersedes` 决定是否提供声明的哈希。重跑时，若该名称已承载此声明产生的代次，便提供；重新拟合时，若它指向正在生效的代次，也提供。读者的干净克隆中 `run_log/` 被 git 忽略，并无前代可替换；或调用者使用自己的 `POPULATION_NAME`，则不提供。


# %%
def catalog_labels(execution) -> int:
    # 中文说明
    # 从执行生成的目录行读取实际发布的不同标签数。
    """Number of distinct labels the execution published, read from its catalog rows."""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

# 不显示逐折计数：本家族运行器不提供该统计，若显示两个零会被误解为拟合失败。
# 显示文字：`{len(execution.runs)}` 次训练运行，覆盖 `{catalog_labels(execution)}` 个标签
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时 `reused` 不为零。各身份均由输入重新推导，若登记库已有匹配行，运行器就返回保存的结果。因此，在输入与配置不变时重跑，成本主要是读取数据。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 发布的运行日志为只读。若要增加运行，请使用工作区打开研究。工作区拥有自己的登记库和产物，但读取相同的标签及特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sae"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sae-v1")
# ```
#
# 若要调整瓶颈宽度或训练轮次计划，可编辑 `case_studies/config/sae/sae.yaml`，也可在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs.sae` 中声明覆盖值，仅影响本案例。若希望两种模型构成受控对照，也要相应修改 `cae`，否则比较条件就不一致。请明确所需范围：声明 `sae` 的所有案例共用一个预设，修改预设会改变它们各自的训练身份。两种做法的结果均在旧记录旁新增一行，而不会覆盖旧记录。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 得到了什么
#
# 每行对应一个标签和一个检查点。在某一验证日，按模型预测给股票排序，再按其随后实现的收益排序；两种排序的相关系数称为**信息系数**。
#
# `ic_mean` 是**按折汇总**的：先分别计算各折平均 IC，再对折均值等权平均（实现见 `latent_factors/cv.py`，约定见 `registry/metrics.py`）。若各折长度不同，折均值与汇集全部日期所得的均值不同，此列显示前者。
#
# `ic_n_days` 统计有明确定义的相关系数的验证日期数，决定哪些行可比。`auc_scored_against` 说明 AUC 针对何种目标评分。回归行本身没有类别，用作排序信号后针对已声明的配套方向标签评分，所以 `fwd_ret_5d` 对应 `fwd_dir_5d`，`fwd_ret_10d` 对应 `fwd_dir_10d`。`fwd_ret_risk_adj_5d` 未声明配套方向标签，因此不计算 AUC；空值表示未算，不表示零。
#
# 发布目录与拟合前规划的总体核对，而非只与其自身行数对比，避免丢失成员的运行仅显示一张较短的表而不作说明。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    pl.col("direction_label").alias("auc_scored_against"),
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label", "checkpoint_value")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial supervised-autoencoder prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若主要标签实际参加了拟合，就优先列出。若缩减运行省略了它，按实际拟合的标签排列。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：共 `{catalog.height}` 个候选模型，覆盖 `{len(ordered_labels)}` 个标签
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select(
    "label",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    "auc_scored_against",
)

# %% [markdown]
# <a id="where-each-labels-schedule-reached-its-highest-ic"></a>
#
# ### 各标签在哪一轮训练达到最高 IC
#
# 每个标签有十个检查点，逐行列表不易比较，因此对每个标签仅显示验证 IC 最高的训练轮次。`epochs_above_zero` 统计十个检查点中 IC 大于零的个数，区分从头到尾表现偏弱和偶尔越过零的模型。`ic_t` 是根据各折均值计算的 t 统计量，不是逐日序列的 Newey–West 统计量；后者另以 `ic_t_hac` 存储，才是推断用指标。无论如何，`ic_t` 是诊断指标，不能用作筛选规则。序列很短，多日收益相互重叠使相邻交易日相关，而且到这一步，验证折都已被反复查看。
#
# **从十个检查点挑选最高者，本身就是一次选择。** 这一点比在 [`11c`](11c_conditional_autoencoder.ipynb) 中更重要。后者的训练目标不曾使用预测目标，最高检查点衡量的至少是拟合未直接追求的量；这里的拟合明确以目标为方向，且训练数据与计算 IC 的验证划分相邻。因此十者最高值尤其容易美化模型，下游不继承这个选择。

# %% tags=["results"]
by_label = (
    catalog.sort("ic_mean", descending=True)
    .group_by("label", maintain_order=True)
    .agg(
        peak_epoch=pl.col("checkpoint_value").first(),
        peak_ic=pl.col("ic_mean").first(),
        ic_t=pl.col("ic_t").first(),
        epochs_above_zero=(pl.col("ic_mean") > 0).sum(),
        checkpoints=pl.len(),
        scored_dates=pl.col("ic_n_days").first(),
    )
    .sort("peak_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-supervision-does-to-the-schedule"></a>
#
# ### 监督训练如何改变各检查点的表现
#
# 在同一坐标系内为每个标签画一条曲线，横跨所有发布的训练轮次，画法与 [`11c`](11c_conditional_autoencoder.ipynb) 相同，便于并排查看。原文据相同坐标、轮次及标签，把两张图的差异描述为家族内仅改变一个损失项的对照；读图时也应结合第 5 节核对两份预设中实际不同的架构和学习率。

# %%
fig = go.Figure()
for label in ordered_labels:
    rows = catalog.filter(pl.col("label") == label).sort("checkpoint_value")
    fig.add_trace(
        go.Scatter(
            x=rows.get_column("checkpoint_value").to_list(),
            y=rows.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=label,
            line=dict(color=COLORS["blue"] if label == primary else COLORS["recede"]),
            marker=dict(color=COLORS["blue"] if label == primary else COLORS["recede"]),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：平均 IC（验证期）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：发布检查点时的训练轮次
fig.update_xaxes(title_text="Training epoch at which the checkpoint was published")
# 显示文字：沿用同一训练计划，将预测目标加入损失函数后重新拟合
fig.update_layout(
    title="The same schedule, fitted against a loss that includes the target",
    height=460,
    width=860,
    margin=dict(t=90),
)
# 各线条方向取决于实际数据框，因此替代文字会从数据计数，避免断言下一次运行未必再现的形态。
spans = "; ".join(
    f"{row['label']} spans {row['lo']:+.4f} to {row['hi']:+.4f}"
    for row in catalog.group_by("label")
    .agg(lo=pl.col("ic_mean").min(), hi=pl.col("ic_mean").max())
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示各检查点发布轮次与平均验证信息系数的关系。各标签各一条线，共用坐标轴，主要目标为深海军蓝，两种变体为浅灰蓝，零线为虚线。从实际数据框统计：`{spans}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against the training epoch at which "
    "each checkpoint was published, one line per label on one axis, the primary target in dark "
    f"navy and the two variants in light slate, with a dashed zero line. Counted from the frame: "
    f"{spans}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得留意的地方
#
# **本笔记本与 [`11c`](11c_conditional_autoencoder.ipynb) 并非一组受控对照，从预设即可看出。** 两者使用相同的特征、分折、标签、训练轮次安排和设备，拟合的面板连不齐整的程度都一样：两者均报告 `ragged train=493/475, max_N=503`。两者实际有四项差异：
#
# | 项目 | `11c` cae | `11e` sae |
# |---|---|---|
# | 瓶颈宽度／因子数 | 5 | 96 |
# | 隐藏单元 | `(32,)` | `(896, 448, 448, 256)` |
# | 学习率 | 1e-3 | 1e-4 |
# | 损失 | 重构 | 重构＋前瞻收益 |
#
# 因此，两者在 [`13_model_analysis`](13_model_analysis.ipynb) 中的结果差距不能归因于监督。宽约十九倍的瓶颈和四层编码器本身就可能造成这种差距，若将其归功于一个损失项，就会误判。要构成受控对照，必须将另外三项设置对齐。这需要修改预设，也会改变两个总体的身份，无法靠改写说明实现，因此在此明确指出。
#
# **对因子模型加入监督，放宽的是约束，输入信息并未增加。** 两个模型看到相同的特征，任何一方都没有另一方看不到的输入。改变的是对瓶颈层的要求。重构要求瓶颈层解释共同波动，无论这对预测是否有帮助。正是这项要求阻止它一味追逐目标，因此，只有当解释共同波动的约束妨碍预测时，去掉这项约束才可能有帮助。
#
# **即使这里的 IC 更高，也不足以断定监督有帮助。** 这里只有两个折、一个目标、一种因子数和一套架构，也没有使用不同的随机种子重复拟合。两个估计值的区间重叠时，两者的差值不能说明哪种目标函数更好。本家族各笔记本反复提到区间较宽的原因：验证窗口短，多日收益彼此重叠。这样的比较使问题可以研究，但单凭此次运行无法回答它。
#
# **十个检查点是对同一次拟合的十次观测，不能算作十个候选模型。** 发布这些检查点，是为了让 [`14_backtest`](14_backtest.ipynb) 将完整的训练轮次安排纳入参数扫描，再根据验证期回测的夏普比率作出选择。若读出本笔记本的最高 IC 就作决定，依据的只是排序表现，此时还没有计入成本和换手，也没有衡量实际盈亏。
#
# **已知局限。** 仅有两个折，其中一个以 2020 年为验证期。该年股票横截面的共同波动有别于样本中的其他年份，这一点对因子模型的影响比对单纯监督模型更直接，而本模型兼具两种性质。重构项与预测项的相对权重采用库的默认值，本笔记本没有声明、搜索或报告该权重。因此，“监督式”涵盖一族模型，此处只拟合了其中一种。因子数和网络结构均预先声明，未经择优。IC 未针对多日收益重叠造成的序列依赖作调整，只能用于诊断排序表现，不能充当统计检验。训练具有随机性，重跑可以复现运行身份，结果却未必能复现到小数点后三位。
#
# **下一步**：[`11_latent_factors`](11_latent_factors.ipynb) 将本家族发布的五个总体读入同一张表。[`12_causal_dml`](12_causal_dml.ipynb) 则从预测转向另一个问题：单个特征的变化对收益有何影响，而非各特征合起来能预测什么。
