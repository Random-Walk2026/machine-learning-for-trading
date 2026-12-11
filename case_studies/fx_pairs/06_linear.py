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
# <a id="fx-pairs-regularizing-when-the-cross-section-itself-is-dependent"></a>
#
# # 外汇货币对：当横截面本身存在依赖关系时，正则化有何作用
#
# 这个交易范围里的 20 个货币对并不是 20 项独立资产。它们是八种货币之间的报价，因此 `EUR_USD`、`GBP_USD` 和 `EUR_GBP` 之间存在会计恒等关系：按适当比例持有前两者，就能得到第三者的头寸。美元一有变动，所有一侧为美元的货币对都会在同一时刻、沿同一方向反映这一变动。
#
# 这与特征之间存在共线性是两个问题，值得分清。**共线特征**是设计矩阵中所含信息几乎相同的列。这里也有这样的特征：七个窗口的收益率、八个窗口的波动率、七个滚动夏普比率，以及据此计算的八个横截面排名。**横截面存在依赖关系**则是说，各行之间相互关联，因此给货币对排名，排的是相互重叠的押注，而非彼此独立的押注。模型只要发现“美元走强”，排名就能得高分，但它发现的是一个事实，而非二十个。
#
# **正则化**是在拟合目标中加入对系数大小的惩罚。它直接针对第一个问题，对第二个问题则毫无作用。本笔记本将遍历不同的惩罚强度，并据此区分两类问题，解读结果。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 查看案例为某个标签声明的一组模型，并指出每个名称对应的估计器和超参数。
# - 将这些声明与磁盘上的数据对应起来，在拟合之前检查所有配置是否都将在相同的货币对、日期和折上评估。
# - 在前推验证的各折上拟合一组模型，并为每个配置发布一套完整的验证预测。
# - 区分惩罚对相关特征集的两种作用：让相关特征的系数收缩、彼此靠近，或选出少数特征并将其余系数置零。根据结果判断哪种做法在这份数据上表现更好。
# - 区分特征之间的共线性与参与排名的资产之间的依赖关系，并说明惩罚能解决哪一个问题。
# - 运行自己的配置，将结果写入运行日志的私有副本，并按与本书所附配置相同的标准进行比较。
#
# **书中参考**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索统计与运行日志）介绍了本笔记本写入的运行日志。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定前推验证的各折。
#
# **写入内容**：每个配置产生一条训练运行记录和一套完整的验证预测，写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，并归入一个有名称的集合。[`13_backtest`](13_backtest.ipynb) 读取该集合，将每个成员与等权基准进行回测比较，再按验证期回测的夏普比率进行选择。**选择在那一步进行，不在这里进行。** 本笔记本按信息系数为配置排序，以显示正则化对相关特征集的作用。这个排名不决定选用哪个配置。

# %%
# 中文说明
# 在前推验证的各折上拟合已声明的外汇线性模型集合。
"""Fit the declared FX linear-model population on the walk-forward validation folds."""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    population_supersedes,
    primary_label,
    resolved_model_plan,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "d1b0c5a302f8"

# %%
study = open_study("fx_pairs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 预测哪些标签，拟合哪些模型
#
# 标签就是预测目标。本案例在 `config/setup.yaml` 中定义了三个标签：`fwd_ret_1d` 表示决策日期后一个交易日的收益率，`fwd_ret_5d` 和 `fwd_ret_21d` 则对应更长的期限。单日标签是主标签，对应策略章节实际交易的期限。另外两个作为变体保留，以便单独考察预测期限的影响。
#
# **本笔记本为每个已声明的标签拟合模型。** 每个标签在 `config/training/{label}.yaml` 都有自己的训练菜单，按模型类别列出该标签要拟合的具名配置。本笔记本拟合所有菜单所列配置的并集。没有菜单文件的标签没有声明任何配置，也就没有模型要拟合。下面列出的是声明了线性模型的标签。
#
# 在一次运行中为三个标签都拟合模型，才能直接比较不同期限。在特征、折和货币对都固定的前提下，把同一惩罚参数网格用于三个不同标签，就能单独考察预测期限的影响。若每次只处理一个标签，就得手动汇总三次运行才能比较；在凑齐这些运行之前，变体虽有声明，却一直没有拟合。需要时可用 `LABELS` 将运行限制在一个子集，默认则运行菜单声明的全部配置。

# %%
declared_labels(study, "linear")


# %% [markdown]
# 菜单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 中的一个预设文件，其中保存了该配置的超参数。下方的数据框列出上述所有标签的菜单，并将每个名称展开为对应的估计器类及构造该类时传入的参数。要改变运行的内容，请编辑菜单或预设，无须修改本笔记本。
#
# 网格涵盖两种形式的惩罚：
#
# - **Ridge** 惩罚系数的平方和。它使相关特征的系数收缩、彼此靠近，同时保留所有特征，收缩强度由 `alpha` 设定。网格让 `alpha` 按十的幂次取值，横跨十个数量级，因为合适的取值取决于设计矩阵的尺度和共线程度，而两者事先都未知。
# - **Lasso** 惩罚系数绝对值之和，使部分系数恰好降至零，因此它能选择特征，而不仅仅是收缩系数。**ElasticNet** 将这两种惩罚结合起来。
#
# 这里用 `alpha_frac` 为 Lasso 和 ElasticNet 设置参数，而不直接指定惩罚强度。每一折都有一个惩罚阈值 $\alpha_{\max}$，即使所有系数都归零的最小惩罚强度，由该折自身的数据计算。`alpha_frac` 表示实际采用该阈值的多大比例。因此，同一个声明的 `alpha_frac` 在每一折上的含义都相同，而固定的绝对惩罚强度在不同折上的含义会有所不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，范围缩小后，一次运行所声明的成员就与标准集合不同。集合一经写入便不可更改，因此这样的运行必须以自己的名称发布。否则，在全新的工作区中，它会以标准集合的名称登记一份不完整的快照；如果完整集合已经存在，注册表则会拒绝写入。将载入的各行与完整的声明目录对照，就能发现这两个设置中的任意一个是否缩小了范围，并在这里给出明确提示，无须等到几个单元格之后才看到一条关于哈希值的消息。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据对应起来
#
# 菜单条目指定要拟合哪个估计器，却没有说明当前有哪些特征列、前推验证的各折如何划分，或哪些货币对与日期的组合同时具备一行特征和一个标签。**解析**请求这一步就是要查明这些信息：读取标签文件和特征文件，根据 `config/setup.yaml` 中的前推验证参数计算各折边界，准确确定每次拟合后需要预测哪些行，并将依赖数据的超参数换算为实际使用的数值。以 Lasso 为例，这个值是每一折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，不拟合模型，因此在开始拟合计算之前就能检查下方的计划。需要核对三点：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 各自的取值在所有行中都应一致。** 它们分别表示设计矩阵的列数、货币对的数量，以及需要预测的货币对与日期组合的数量。这里的配置都读取同一个特征矩阵，因此某行数值不同，就意味着该配置使用的评估样本与相邻配置不同，结果无法直接比较。
# - **`folds` 在所有行中都相同**，且等于 `05_evaluation` 划定的前推验证折数。
# - **`validation_start` 和 `validation_end` 界定开发样本的起止范围。** 尾部留出集不能出现在这里：它只在案例结束时评分一次。只要其中任何一部分出现在这个窗口中，就说明它已参与了某项选择。
#
# 每行还有一个 `training_hash`，它是这次计算的标识，由所有可能改变结果的因素共同决定。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了这一标识由哪些内容生成，以及这样定义有何影响。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "config_name",
    "feature_count",
    "eligible_entities",
    "eligible_rows",
    "folds",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它遍历各折，并在每一折上：
#
# 1. 取出该折训练窗口内的各行，
# 2. 用训练窗口内各列的中位数填补该列缺失的特征值，再将各列标准化为均值为零、方差为一。两步所用的统计量都仅从训练行估计，再应用于验证行，因此验证窗口中的信息不会进入拟合过程，
# 3. 使用为该折解析出的参数拟合估计器，
# 4. 对该折的验证行进行预测。
#
# 将各折的预测拼接成覆盖整个验证期的一个序列，就得到了前推预测集：每个日期的预测都来自只见过该日期之前数据的模型。随后，程序写入一行 `training_runs` 记录及拟合得到的系数、一行 `prediction_sets` 记录及预测值本身，以及据此计算的指标。每完成一个配置就写入一次，无须等到最后统一写入，因此运行中断只会损失当前配置的工作。
#
# 所有拟合线性模型的案例都调用同一个运行程序，因此结果具有可比性。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每个配置只有一次拟合，因而也只有一个检查点，没有可绘制的学习曲线。
#
# **这个调用发布的是一个集合**，即一份有名称且不可更改的清单，列出它将生成的预测集。程序在首次拟合前就根据解析后的规格计算并记下清单，完成后每个成员都必须存在且完整。因此，只要某个配置抛出异常，整个调用就会失败，不会发布一个缺少成员的集合。
#
# **一个集合涵盖所有标签**，因为一次运行就为所有标签拟合模型，而集合反映的正是这次运行的声明。集合一经写入便不可更改：要用已有名称登记另一组成员，调用者必须指明要取代哪份快照，否则注册表会拒绝。因此，如果每次运行只为一个标签拟合模型，却始终使用同一个名称，就只能发布第一个标签的结果，到第二个就会被拒绝。在本笔记本改为一次处理所有标签之前，实际发生的正是这种情况。所有已完成的结果都会保留在注册表中，再次运行时只拟合缺失的部分。

# %% [markdown]
# `SUPERSEDES_POPULATION` 指定本次运行要取代的集合的哈希值。集合由它发布的各个预测集的标识组成，因此只要训练标识发生变化，同一名称下就会产生不同的集合。除非明确指出要取代哪份快照，否则注册表会拒绝写入。特征产物也是训练标识的组成部分：每份训练规格都通过摘要值锁定 `03` 和 `04` 的产物，因此只要阶段 04 的产物增加一折，基于该产物拟合的所有模型的标识都会改变，即使这些模型实际读取的数值并未变化。
#
# 此处填写的是已发布集合所取代的旧集合的哈希值，不能留空，因为计算快照哈希值时也会用到这个声明值。如果重新运行时将其留空，就会算出一个不同的集合，与已登记的集合冲突，因而被拒绝。沿用发布时的值，本笔记本才能在重新运行时解析出当初发布的集合。

# %%
population_name = POPULATION_NAME or "fx_pairs-linear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：拟合了 `{fitted}` 折，复用了 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序会根据输入重新推导每个标识，注册表中已经有了匹配的记录，运行程序便直接返回存储的结果，无须再次拟合。因此，原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。要添加运行记录，请指定工作区来打开本案例。工作区拥有自己的注册表和产物，读取的标签和特征则相同：
#
# ```python
# study = open_study("fx_pairs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_1d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# 通过 `CONFIG_NAMES` 可以只拟合菜单已声明的部分配置。如果指定了菜单中未声明的名称，程序会抛出异常，不会悄悄少拟合几个模型。要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并在该标签菜单的 `linear:` 下列出 `ridge_a3.0`。修改现有预设会改变该配置的标识，因此结果会登记为新的一行，与原记录并存。
#
# 为本次运行指定专属的 `population_name`：一个名称永久指向一组成员，对不同的成员集复用该名称会触发异常。后续步骤都从注册表读取结果，无须读取本笔记本，因此在你的工作区内，以这种方式生成的预测会按照与随书预测相同的标准参与选择和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余细节，包括如何先在较小的交易范围内试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从注册表读回结果，每个配置占一行。`ic_mean` 是**信息系数**：在每个验证日期，先按模型预测值对货币对排名，再按它们随后实际取得的收益率排名，计算两个排名的相关系数，最后在整个验证期内对这些每日相关系数取平均。它衡量模型能否正确排列货币对：零表示没有关联，正值表示排名方向正确，负值表示方向相反。
#
# `ic_n_days` 表示有多少个验证日期能算出有定义的相关系数，这个数字不能忽略。如果模型的非零系数只剩一两个特征对应的系数，那么在某些日期，各货币对的预测值就几乎一样。常数与任何变量的秩相关系数都没有定义，因此这些日期不计入平均值。这样一来，该模型的 `ic_mean` 就只对排名碰巧没有退化的日期取平均，所用日期少于其他配置，直接比较就等于比较两个不同的样本。`full_coverage` 标出在全部日期上得到评估的配置。列出这一列，是为了看清各配置是否覆盖全部日期，因为并非总能做到。
#
# **覆盖情况要在每个标签内部判断，不能跨标签判断。** 三个期限原本就有不同数量的可评分验证日期：临近样本末尾时，21 日标签比单日标签更早失去完整的前瞻窗口，因此在拟合任何模型之前，它可用的日期就已经更少。如果拿同一个全局最大值衡量所有配置，整个 21 日网格都会因为与模型无关的原因被标为覆盖不全。以每个标签自身的最大日期数为基准，`full_coverage` 才确实表示该标签提供的每个日期都参与了评估。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "model_class", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
catalog.select(
    "label",
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# 下表列出未纳入后续图表的配置，并将各配置实际参与评估的日期数与所属标签的最大日期数并列。若数据框为空，说明每个配置都在其标签提供的全部日期上得到了评分。

# %% tags=["results"]
catalog.with_columns(label_dates=pl.col("ic_n_days").max().over("label")).filter(
    ~pl.col("full_coverage")
).select("label", "config_name", "model_class", "ic_mean", "ic_n_days", "label_dates")

# %% [markdown]
# <a id="what-each-horizon-reached"></a>
#
# ### 各预测期限取得的结果
#
# 每个标签占一行，只统计该期限实际纳入图表的配置。下文比较不同期限时，引用的数字均来自这个数据框，所用的配置子集一致。`best_ic` 是该期限内全覆盖配置的最佳结果。如果某个覆盖不全的配置在较少日期上取得更高分，这个值就不同于该期限所有配置中的最佳结果。

# %% tags=["results"]
horizons = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        charted=pl.len(),
        scorable_dates=pl.col("ic_n_days").max(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚参数网格中各配置的排名
#
# 每个标签各占一个面板，方便查看同一网格在各期限的表现。图中只纳入在所属标签全部验证日期上都得到评估的配置。覆盖不全的配置列在上表中，`full_coverage` 为假。它们的 IC 是在另一组日期上取的平均值，因此未纳入图中。零线是最重要的参照：柱子低于零线，表示该模型在样本外的排名方向反了。
#
# **每个面板都有自己的纵轴刻度**，因为各期限的 IC 大小不同，若共用刻度，单日面板中的柱子就会被压成一条线。看单个面板时关注排名的整体形态，跨面板比较时则要看数值，不能直接比较柱高。
#
# **三个面板中的配置顺序完全相同**，都按主标签上的排名排列。如果每个面板单独排序，最左边就会是不同的配置，无论实际数值如何，各面板看起来都会很相似。固定顺序后，如果一个面板从左向右逐渐降低，就说明该期限对网格配置的排名与主标签一致。如果没有这样的走势，就说明在一个期限上奏效的惩罚强度在另一个期限上并不同样奏效。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 将已声明的参数格式化，用于图表标签：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a label: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 如果本次为主标签拟合了模型，就将它排在首位。如果只运行一个不含主标签的子集，面板就按实际拟合的标签排序，不依赖缺席的主标签。
panel_labels = [label for label in [primary] if label in charted] + [
    label for label in charted if label != primary
]
order_label = panel_labels[0]
config_order = (
    full.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)
leader = full.sort("ic_mean", descending=True).row(0, named=True)

fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"]
                if (name, label) == (leader["config_name"], leader["label"])
                else COLORS["blue"]
                for name in panel.get_column("config_name")
            ],
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：配置（按 `{order_label}` 的验证期 IC 排序）
fig_ic.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
# 显示文字：各标签下惩罚参数网格中全覆盖配置的验证期 IC
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=320 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
# 显示文字：上下排列的柱状图显示线性模型惩罚参数网格中各配置的验证期平均信息系数。每个标签各占一个面板，各面板都按配置在 `{order_label}` 上的排名排列。每个面板均以虚线标出零线。全图最高的柱子对应 `{leader['config_name']}`（`{compact(leader['params'])}`）在 `{leader['label']}` 上的结果，IC 为 `{leader['ic_mean']:+.3f}`，以琥珀色突出显示。
show_plotly_with_alt(
    fig_ic,
    f"Stacked bar charts of mean validation information coefficient across the linear penalty "
    f"grid, one panel per label and the configurations in the same order in each, that "
    f"order being their ranking on {order_label}. Each panel carries a dashed zero line. The "
    f"highest "
    f"bar anywhere is {leader['config_name']} ({compact(leader['params'])}) on {leader['label']} "
    f"at IC {leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="whether-the-ranking-transfers-between-horizons"></a>
#
# ### 配置排名能否沿用于其他期限
#
# 面板采用统一顺序，便于考察这个问题。这里进一步用数值来回答：取两个标签都纳入图表的配置，计算它们在两个标签下各自排名的秩相关系数。系数为一表示两个期限对整个网格的排名完全一致，为零则表示从一个期限的排名看不出另一个期限的排名。
#
# 每一对标签都只用这两个标签的数据进行比较。如果把三个标签放在同一个数据框中做透视，再删除含缺失值的行，每一对标签就都只剩下三个标签共同纳入图表的配置。这样，即使某两个标签的整个网格完全相同，报告也只会采用那个较小的交集。无论各对标签的覆盖情况如何，`configurations` 都会为三对标签输出相同的数量。


# %% tags=["results"]
def rank_transfer(label_a: str, label_b: str) -> dict:
    # 中文说明
    # 仅针对两个标签都纳入图表的配置，计算其在两个标签下排名的秩相关系数。
    """Rank correlation between two labels' orderings, over what both of them charted."""
    pair = (
        full.filter(pl.col("label").is_in([label_a, label_b]))
        .select("label", "config_name", "ic_mean")
        .pivot(on="label", index="config_name", values="ic_mean")
        .drop_nulls()
    )
    return {
        "label_a": label_a,
        "label_b": label_b,
        "configurations": pair.height,
        "rank_correlation": pair.select(
            pl.corr(pl.col(label_a).rank(), pl.col(label_b).rank())
        ).item(),
    }


transfer = pl.DataFrame(
    [rank_transfer(a, b) for index, a in enumerate(panel_labels) for b in panel_labels[index + 1 :]]
)
transfer

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独考察收缩的作用
#
# 柱状图包含三种估计器。只考察 IC 如何随 Ridge 的惩罚强度变化，就能分离出收缩的作用：估计器、特征和折都保持不变，只有 `alpha` 变化。alpha 直接取自每个配置声明的参数，无须从配置名称中解析，因而曲线反映的是拟合时实际使用的值。
#
# 每个标签画一条曲线，把三个期限放在同一组坐标轴上。一次运行为三个标签拟合模型，正是为了比较：效果最好的惩罚强度在各期限是否相同，甚至连曲线的形状是否相同。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(
        alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64),
    )
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    ridge_labels = [label for label in panel_labels if label in set(ridge.get_column("label"))]
    curve_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"]]
    fig_alpha = go.Figure()
    peaks = {}
    for index, label in enumerate(ridge_labels):
        series = ridge.filter(pl.col("label") == label)
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        ridge_ic = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(ridge_ic))
        peaks[label] = (float(log_alpha[peak]), float(ridge_ic[peak]))
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=ridge_ic,
                mode="lines+markers",
                name=label,
                line=dict(color=curve_colors[index % len(curve_colors)], width=2),
                marker=dict(size=7, color=curve_colors[index % len(curve_colors)]),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[ridge_ic[peak]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=curve_colors[index % len(curve_colors)],
                    line=dict(width=2, color=COLORS["neutral"]),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：各标签的 Ridge IC 随惩罚强度的变化，惩罚强度横跨十个数量级
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude, by label",
        height=520,
        width=900,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)  （Ridge 惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均横截面 IC（验证期）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    peak_text = ", ".join(
        f"{label} at 1e{int(round(peaks[label][0]))} (IC {peaks[label][1]:+.3f})"
        for label in ridge_labels
    )
    # 显示文字：折线图显示验证期平均信息系数如何随 Ridge 惩罚强度的常用对数变化，每个标签一条线，虚线为零线。惩罚较弱时，三条曲线都在零线下方。随着惩罚增强，它们先后穿过零线，过零时的惩罚强度相差不超过一个数量级，随后在网格中靠近强惩罚的一端达到峰值，再略有回落。各条曲线的峰值均用圆圈标出：`{peak_text}`。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label, against a dashed zero line. All three lines sit "
        "below zero at weak penalties, cross it within an order of magnitude of each other and "
        "peak near the strong end of the grid before easing back. The peak on each line is ringed: "
        f"{peak_text}.",
    )
else:
    # 显示文字：所有已声明的标签都未列出 Ridge 配置，因此没有可绘制的惩罚强度扫描曲线。本节能展示哪些估计器，由 config/training/*.yaml 中的菜单决定。
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **在每个预测期限上，系数收缩都使拟合模型的 IC 由负转正。** 对三个标签而言，未经正则化的模型和惩罚较弱的 Ridge 配置都把货币对的横截面排序排反了。每条曲线都在惩罚强度范围的中段穿过零线，在网格中惩罚较强的一端达到峰值。这种形状有明确的含义。在这个设计矩阵上，不加惩罚的模型会追随训练窗口内的某些关系，而这些关系到了窗口之外就会反转。负的样本外 IC 正是这种反转的表现。惩罚强度每提高一个数量级，这种影响就会进一步减弱。三个标签的曲线形状一致，比只有一个标签呈现这种形状更能支持上述解释，因为三者的预测目标各不相同，只有特征和验证折是共用的。
#
# **随着预测期限延长，最佳结果提高了数倍。** 沿预测期限汇总表向下看 `best_ic`：在特征、验证折和货币对范围都相同的情况下，21 天期限下表现最好的全覆盖配置，其 IC 达到一天期限下最佳全覆盖配置的数倍。`above_zero` 也随期限延长而上升。策略章节按一天期限交易，因此本案例把表现最弱的标签作为主标签。在解读后续任何数值之前，都值得先了解这一点。这是预测期限本身的特性，与这里的配置选择无关。
#
# 由此不能断定预测期限比惩罚强度更重要。根据表中的数值，21 天网格从 `worst_ic` 到 `best_ic` 的跨度，大于 21 天最佳配置与一天最佳配置之间的差距。无论改变期限还是惩罚强度，引起的变化都超过了结果本身的大小。这才是这些数值说明的问题，不能据此给两个因素排出主次。
#
# 上述比较的双方都只取全覆盖配置。在五天期限下，L1 惩罚最强的两种配置，其 IC 高于图中的任何配置，但计入的日期也更少，具体天数见上方的部分覆盖表。如果把这样的 IC 当作该期限的结果，就等于拿一个经过筛选的子样本与另外两个完整样本比较。
#
# **各期限的排序大方向一致，具体名次却有差异。** 第一幅子图本来就会从左到右下降，因为配置顺序正是按这幅图确定的。值得看的是，另外两幅子图在同一顺序下呈锯齿状起伏，既不平坦，也不一路下降。任意两个期限之间的秩相关系数都明显高于零，也明显低于一。预测期限汇总表中的 `best_config` 列显示，每个期限的最佳配置都不同。改变预测期限后，大方向依然成立，即每个期限上强惩罚都优于弱惩罚，但各配置的具体名次会变。因此，称某个配置为“最佳”，还须说明它在哪个标签上表现最佳。
#
# **在策略实际交易的期限上，如实说，IC 为正，但很小。** 一天网格中没有任何配置的信息系数能达到有效的股票横截面信号所能取得的水平，网格中最高与最低 IC 之间的差距也只有千分之几。如果笔记本只报告排名第一的那一行，描述的就只是这组表现相近的配置中相对没那么差的一个。真正值得比较的是它与零的距离，而它只略高于零。
#
# **各标签内部的覆盖情况一致，但标签之间并不完全相同。** 预测期限汇总表中的 `scorable_dates` 因标签而异，因为前瞻窗口越长，可用的决策日期就越早截止。在一天和 21 天的网格中，每个配置在所有可用日期上都得到了评分。因此，这两个期限的 `charted` 都等于各自菜单中的配置数，而五天期限的这一数值小于菜单中的配置数。五天期限下未入图的是 L1 惩罚最强的配置：它们把除了两列左右以外的所有特征系数都压为零，导致某些日期各货币对的预测值几乎相同。常量与任何变量的秩相关系数都没有定义，因此这些日期不计入平均值。这些配置的 `full_coverage` 标记为 false，图中将其排除，以免用较小样本上的结果进行比较。
#
# **惩罚项无法消除横截面中货币对之间的依赖关系。** 扫描 `alpha` 针对的是设计矩阵各列之间的共线性。参与排序的各行仍然是八种货币之间的 20 个报价，惩罚项改变不了这一点：如果某一天的预测把每个含美元货币对都排向同一方向，这就相当于把同一笔押注表达了 20 次，而秩相关系数也会把它计入 20 次。这种依赖关系源于货币对的构成，与模型无关，单看 IC 也看不出来。正因如此，`13_backtest` 会把这些预测用于投资组合，检验组合的实际表现，而不会直接把排序当作结果。
#
# **以上分析并未选定任何配置。** IC 衡量预测能否正确排列货币对，无法回答依据这些预测交易的策略在计入成本和换手后能否盈利。这是两个不同的问题，同一个配置可能在前者上胜出，却在后者上落败：一个排序准确的信号，如果每次再平衡都要重新调整组合持仓，就可能因交易成本而失去优势。[`13_backtest`](13_backtest.ipynb) 才会从本笔记本刚发布的全部配置中，依据验证期回测的夏普比率进行选择。
#
# **已知局限。** IC 是每日秩相关系数的平均值。一天期限不存在窗口重叠问题，但五天和 21 天的标签确实存在重叠：相邻决策日期的前瞻窗口大部分重合，因此各日的相关系数并非独立观测值。在名义日期数相同的情况下，这两个标签的 IC 不如一天标签的 IC 精确。另一方面，在每个期限上，货币对之间的依赖性都会使有效样本量大于朴素标准误估计所假定的样本量。这个网格固定了特征和验证折，只沿惩罚强度这一个维度扫描，因此无法说明惩罚强度与特征或验证折有何交互作用。此外，这里的每个数值都是在验证折上测得的，而案例进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 探讨梯度提升能否发现线性模型根本无法表示的结构，尤其是套息与动量这两列特征之间是否存在交互作用。线性模型只有在事先把这两列相乘后，才能捕捉这种交互作用。
