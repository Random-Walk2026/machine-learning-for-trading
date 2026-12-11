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
# <a id="option-analytics-an-ensemble-that-fits-in-one-network"></a>
#
# # 期权分析：在一个网络中实现集成
#
# [`06_linear`](06_linear.ipynb) 用期权衍生特征的加权和拟合模型，[`07_gbm`](07_gbm.ipynb) 则用相同的特征列拟合了树集成模型。本笔记本用相同的样本行拟合第三类模型。这里选择神经网络有具体的理由，并非因为我们普遍偏爱神经网络。这些特征反映了期权市场愿意为未来不同情形下的收益权支付怎样的价格。其中几项衡量的几乎是同一件事：平值隐含波动率、它的一阶差分、以其自身一年历史为基准的 z 分数，以及它所处的百分位，都会一起变动。决策树在每次分裂时选择一列，通过连续分裂捕捉特征间的交互作用。当几列包含的信息几乎相同时，树选中哪一列几乎是任意的。神经网络第一层的每个单元都对所有特征求加权和，无须从中挑选一列。随后的非线性变换还能将这些加权和组合起来，刻画期权曲面中线性模型无法表达的条件关系。
#
# **TabM 是一种集成模型，关键就在于集成。** 对多个独立初始化的网络的预测取平均，是让神经网络在小规模表格数据上的拟合更稳定的标准做法，代价是要训练多个网络。TabM 的训练开销则接近单个网络。全部 *k* 个成员共享一个双层主干网络，几乎所有参数都在主干中。每个成员各有一个长度等于隐藏层宽度的缩放向量，用来逐元素缩放主干的输出激活值，此外还有各自的线性输出头。最后对 *k* 个成员的预测取平均。因此，每个成员都从同一个共享表示出发，经过各自的缩放得到预测，无须单独训练一个网络。主干包含两个完整的权重矩阵，而每增加一个成员只增加一个向量和一个输出层，所以参数量随 `n_members` 缓慢增长，不会按成员数成倍增加。
#
# **神经网络每训练完一轮，都有一个可供评估的模型状态**，就像提升模型每次迭代后都可以评估一样，线性拟合则没有这样的中间状态。**一个训练轮次（epoch）**指完整遍历一次训练样本。已声明的配置都训练 200 轮，每 25 轮保存一次权重。因此，每种配置都会生成八个可评分的模型，而非仅有一个，每个模型都单独登记。后续步骤关心的模型数量等于配置数乘以检查点数。
#
# 训练菜单为三个回归标签声明了 `tabular_dl`，两个 `fwd_dir_*` 标签则没有声明它。本笔记本在一次运行中为所有声明了该模型族的标签拟合模型。数据分为两折，其中一折用 2020 年的数据验证。这份数据集的可用历史较短，因此 `05_evaluation` 设定的前向滚动方案窗口较少，每个窗口的跨度较大。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明共享权重的集成模型中，哪些部分由成员共享，哪些部分由各成员独有，并解释为什么 *k* 个成员的开销与一个网络相近。
# - 从已声明的配置中读出训练轮次和检查点安排，说明一次运行会为该配置发布多少个可评分的模型。
# - 解读样本外排序准确性随训练轮次变化的曲线，区分仍在学习的模型和已经开始过拟合训练窗口的模型。
# - 解释为什么用各个配置各自表现最好的一轮来比较它们，等于看过结果再做选择，并指出本案例应在哪个环节做出这一选择。
# - 解释为什么训练网络所用的设备也是界定拟合后模型的一部分。
#
# **书中参考**：第 12 章第 12.3 节（表格数据的深度学习方案）将 TabM 作为现代神经网络基线模型之一加以介绍。第 6 章第 6.7 节（搜索统计与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前向滚动验证的各折划分，[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已分别拟合了与本笔记本的模型集合并列比较的另外两个模型集合。
#
# **写入内容**：每种配置对应一次训练运行，配置、标签和训练轮次检查点的每种组合对应一个完整的验证预测集。这些结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录下，统一归入一个具名模型集合。[`13_model_analysis`](13_model_analysis.ipynb) 将这个模型族与其他模型族比较。[`14_backtest`](14_backtest.ipynb) 遍历本笔记本发布的集合中主标签对应的成员，根据验证期回测的夏普比率进行选择。遍历时只读取 `config/setup.yaml` 指定的那个主标签。随后，其只读评估部分会对注册表中全部五个标签的结果进行排名，因此，本笔记本另外两个标签对应的成员也会在那里被读取。**模型选择在回测环节进行，本笔记本不做选择。** 下文的排名只展示模型容量和训练轮数如何影响排序指标，不决定选用哪个模型。

# %%
# 中文说明
# 在前向滚动验证的各折上拟合已声明的期权分析 TabM 模型集合。
"""Fit the declared option-analytics TabM population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    SUPERSEDES_LIVE,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    primary_label,
    resolved_model_plan,
    run_model_population,
    supersedes_for_run,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
DEVICE: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="08_tabular_dl",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 这里使用的标签都在各自的训练菜单中声明了这个模型族。在一次运行中拟合所有这些标签，得到的模型集合就可以与线性模型和梯度提升模型的集合比较：模型族各异，预测目标相同。`fwd_ret_5d` 是股票在决策日后五个交易日内的总收益率，`fwd_ret_10d` 是十个交易日内的总收益率，`fwd_ret_risk_adj_5d` 则用五日收益率除以衡量其自身离散程度的指标。两个 `fwd_dir_*` 分类标签只声明了线性模型和梯度提升模型，因此本来就不在本次拟合范围内，并非中途被剔除。需要时，可用 `LABELS` 将运行范围限制为标签的一个子集。

# %%
declared_labels(study, "tabular_dl")

# %% [markdown]
# 菜单中的每个名称都对应 `case_studies/config/tabm/` 中的一项预设。`hidden_dim` 是共享网络的宽度，即每层的单元数。`n_members` 表示取平均时使用多少个经过不同缩放的网络输出。已声明的配置同时调高这两个参数，所以这个网格检验的是：网络更宽、参与平均的成员更多时，模型能否更好地提取曲面中的信息。网格没有把网络宽度与集成规模分开，因此不能把两行之间的差异单独归因于其中任何一项。`dropout` 是每趟训练中随机关闭的单元比例，这样可以避免网络依赖某一个单元。
#
# `n_epochs` 和 `checkpoint_interval` 随架构一同声明，而不在这里传入，因为它们决定每个配置应产生多少个预测集：训练 200 轮，每 25 轮保存一次，就有八个预测集。如果某次运行悄悄减少训练轮数，就会以相同的名称发布不同的模型集合。

# %%
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，而缩小范围后声明的成员集合就与标准模型集合不同。模型集合一经写入便不可更改，因此这类运行必须使用自己的名称发布。否则，在新工作区中，它会以标准名称注册一个不完整的快照；如果完整集合已经存在，注册表就会拒绝写入。比较时要核对标签与配置的配对，而不能只看行数，因为两个不同的子集可能有相同的行数。
#
# 同一代码单元还会检查设备。同一个网络在 GPU 和 CPU 上训练时，累加顺序不同，最终得到的权重也不同。因此，训练设备决定了拟合得到的是哪个模型，它属于计算标识本身，而非附带记录的信息。`PUBLISHED_DEVICE` 是拟合已发布模型集合时使用的设备。请求使用 GPU 时，运行器不会改用 CPU，以免用已经发布的名称发布另一个模型。因此，在没有 NVIDIA 显卡的机器上，本笔记本会停在下一个代码单元。要在这台机器上拟合同一个网格，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
# 显示文字：训练设备：`{device}`
print(f"training device: {device}")

if (
    narrows_declared_catalog(study, "tabular_dl", configs) or device != PUBLISHED_DEVICE
) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not the complete declared catalog on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据关联
#
# 菜单条目指定要拟合哪个网络，却没有说明当前有哪些特征列、各个前向滚动验证折的边界在哪里，也没有说明哪些股票代码与日期的组合同时具有特征行和标签。**解析**请求就是要确定这些信息：读取标签和特征文件，根据 `config/setup.yaml` 中的前向滚动参数计算各折边界，并准确确定每次拟合应当对哪些行给出预测。
#
# 解析只读取输入，不拟合模型，因此在开始训练前就可以检查计划。需要核对四项内容：
#
# - **对于同一标签，`feature_count`、`eligible_entities` 和 `eligible_rows` 各自的值在所有行中都应一致。**
#   它们分别是设计矩阵的宽度、股票数量和需要预测的股票代码与日期组合数。如果某行的值不同，说明该配置与相邻配置的评估样本不同，结果不可比较。这些值在不同标签*之间*会有差异，因为在样本末尾，十日远期窗口比五日远期窗口更早失去完整的未来数据。
# - **`folds` 在各行都应相同**，且等于 `05_evaluation` 确定的前向滚动划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本的范围。** 末尾的留出集不能出现在这里：它只在案例研究结束时评估一次。只要这个窗口出现了留出集的任何一部分，就意味着这部分数据已被用于某项选择。
# - **`checkpoints` 为 8**，对应上面声明的训练轮次安排。将它乘以行数，即可得到本笔记本即将创建的候选模型数。
#
# 每行还包含一个 `training_hash`。它是该次计算的标识，由所有可能改变计算结果的因素推导而来，其中也包括设备。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了这个标识由哪些因素构成，以及由此带来的影响。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "label",
    "config_name",
    "feature_count",
    "eligible_entities",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 会拟合每个已解析请求所指定的模型。对于每个请求，它依次遍历各折，在每折中执行以下步骤：
#
# 1. 取出该折训练窗口内的数据行。
# 2. 用训练窗口内各列的中位数填补相应列缺失的特征值，然后将每列标准化为均值为零、方差为一。两步都只用训练行估计参数，再将它们应用到验证行，因此验证窗口中的信息不会进入拟合过程。神经网络需要这两步处理，树则不需要，原因有两个：树可以将缺失值导向专门的分支，而网络要把每个输入乘以一个权重；此外，当输入的尺度相差多个数量级时，梯度下降在某个方向上的步子会过大，在另一个方向上又会过小。
# 3. 按声明的轮数训练，每 25 轮将权重写入磁盘。
# 4. 用保存的每组权重分别预测该折的验证行。
#
# 正是步骤 4 让一次训练运行产生八个结果。对于每个检查点，各折的预测都会拼接成一个覆盖整个验证期的序列，并单独注册为一个拥有独立标识的预测集。
#
# 对于同一标签的不同配置，步骤 2 的处理相同，因为它只取决于数据，与网络无关。但这并不意味着它只执行一次。解析请求时保存的是面板数据和各折边界，并未保存预处理好的各折数据；填补和标准化是在随后的拟合过程中完成的。本笔记本为了展示上面的计划，在调用运行器前先解析所有请求，运行器再逐一处理这些已解析的请求。因此，每个配置都用自己的面板数据副本准备各折数据。如果想只准备一套各折数据，并用它训练同一标签的所有配置，可以向 `run_model_population` 传入尚未解析的请求，从而使用 `case_studies/utils/tabular_dl.py` 中的批处理路径。当面板大到重复处理的开销不可忽略时，应使用批处理路径；这里的面板还没有这么大。
#
# **这次调用发布的是一个模型集合**，即一份列出它将产生哪些预测集的清单。清单有自己的名称，写入后不可更改。首次拟合前，程序就根据解析后的规格计算并写下清单；运行结束后，每个成员都必须存在且完整。这样便明确界定了集合的成员：它们是这里指明的 72 个标识，而不是注册表里碰巧存在的所有 tabular_dl 行。因此，只要某个配置抛出异常，整个调用就会失败，不会发布一个缺少成员的集合。已完成的结果仍保留在注册表中，再次运行时只训练缺失的部分。
#
# 需要明确这项机制目前的作用范围。模型集合记录本次运行应产生哪些预测集，并检查它们是否已经生成。目前，下游笔记本读取数据时还不会按这个集合筛选：`13_model_analysis` 会加载注册表中本案例研究的所有指标行，`14_backtest` 会加载与其标签和数据划分匹配的所有预测，因此两者都不限于这 72 个标识。这两个笔记本都在改为按名称解析模型集合。在改造完成之前，这次调用保证所有成员齐备，但不保证下游只读取这些成员。
#
# `SUPERSEDES_POPULATION` 声明本次运行要延续以该名称发布的版本谱系，使用 `SUPERSEDES_LIVE` 即可表达这一意图，无须写明哈希值。模型集合由预测标识组成，因此，任何能改变训练标识的改动，无论是调整训练轮次安排、更换设备，还是修改配置菜单，都会在同一名称下产生不同的集合。如果没有指明它取代哪个快照，注册表就会拒绝写入。只有版本谱系记录了各代快照的承继关系。这一关系写在 `official_populations.supersedes_hash` 中，无法从本源代码推断。若直接写明哈希值，它就必须与注册表每次发布时都会更新的值一致。`supersedes_for_run` 则根据注册表解析这项声明。在读者新克隆的副本中、使用调用者自己的 `POPULATION_NAME` 时，以及没有版本谱系可延续的预览运行中，它都不会传递这项声明。
#
# 下游笔记本将按默认名称查找模型集合，因此这个名称不能随意使用。这也正是缩小成员范围或更换设备的运行必须传入自己的名称、不能覆盖默认集合的原因。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-tabular_dl-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：`{len(execution.runs)}` 个配置：本次训练 `{len(execution.runs) - reused}` 个，读取已有结果 `{reused}` 个
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：模型集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个标识都根据输入重新推导，注册表中已经有匹配的记录和已保存的权重，运行器会返回已存储的结果，无须重新训练。因此，原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请指定一个工作区来打开本研究。工作区保存自己的注册表和产物，读取的标签和特征与原研究相同：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "tabular_dl", labels=["fwd_ret_5d"], config_names=["tabm_s", "tabm_xl"]
# )
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-tabm-v1")
# ```
#
# 通过 `CONFIG_NAMES` 可以只拟合菜单中已声明配置的一个子集。如果指定了菜单未声明的名称，程序会抛出异常，不会悄悄减少要拟合的模型数量。要拟合新配置，请在 `case_studies/config/tabm/tabm_xl.yaml` 添加预设，并在对应标签的菜单中将 `tabm_xl` 列在 `tabular_dl:` 下。编辑现有预设会改变配置的标识，因此结果会注册为新行，与旧行并存。这也适用于 `n_epochs` 和 `checkpoint_interval`，它们决定模型集合的成员数量。
#
# 为这次运行指定自己的 `population_name`：一个名称永久指向同一组成员，将它用于不同的成员集合会引发异常。所有下游步骤都从注册表而非笔记本读取数据，因此，在你的工作区中，这样生成的预测与这里随附的预测按相同方式参与筛选和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余细节，包括如何先缩小股票池进行试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签、配置和训练轮次检查点的组合对应一行。从注册表读回这些行后，将它们与声明的参数关联，就可以对照查看模型架构及其结果。`ic_mean` 是平均**信息系数**：在每个验证日，分别按模型预测值和随后实现的收益率对股票排序，计算两组排名的相关系数，再对验证期内的每日相关系数取平均。它衡量模型能否正确地对股票进行横截面排序，零表示两组排名没有相关性。
#
# `ic_n_days` 表示有多少个验证日能够计算出相关系数，它决定下面哪些行可以互相比较。如果网络在某一天对每只股票都给出几乎相同的预测值，当天的预测就拉不开差距，无法排序。常数与任何变量的秩相关系数都没有定义，因此该日不会计入平均值。这样一来，该配置的 `ic_mean` 就只对预测恰好没有退化为常数的日期取平均，所用样本与相邻配置不同。`full_coverage` 标出覆盖所属标签全部可用日期的行，下面所有图表都只使用这些行。
#
# **覆盖情况要在各标签内分别判断，不能跨标签判断**，这里的所有汇总也遵循同一原则。在样本末尾，十日远期窗口比五日远期窗口更早失去完整的未来数据。因此，如果统一以全局最大天数为准，就会把某个标签下的所有行都标为覆盖不完整，而原因与模型毫无关系。配置名称只在单个标签的菜单中唯一，不同标签可以重名，例如三个标签都声明了 `tabm_s`。因此，如果只按名称分组，就会把同一架构在不同标签上的结果混在一起取平均，还会把它们的学习曲线首尾相接。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "direction_label",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(configs.select("config_name", "label", "params"), on=["config_name", "label"], how="left")
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("tabular_dl execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它的面板排在首位。如果只拟合了部分标签且未包含主标签，则按实际拟合的标签排列面板。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
pairs = catalog.select("label", "config_name").unique().height
# 显示文字：`{catalog.height}` 个候选模型：`{pairs}` 个标签与配置的组合
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
# 显示文字：每个组合有 `{catalog.n_unique('checkpoint_value')}` 个检查点，共涉及 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(12)

# %% [markdown]
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 配置网格在各标签上的表现
#
# 下表之所以能进行这样的比较，是因为本笔记本在一次运行中拟合了所有声明使用该模型族的标签。所用特征和验证折始终相同，三个标签又共用同一份菜单，因此逐行比较时，唯一变化的就是预测目标。
#
# 每行都定义了 `ic_mean`，因此所有标签都可以在同一坐标轴上比较。`auc_mean_daily` 也可以这样比较，`direction_label` 指明评估所用的参照标签：回归任务本身没有类别，因此将其预测视为排序信号，并用声明的配套方向标签评分。`fwd_ret_5d` 对照 `fwd_dir_5d`，`fwd_ret_10d` 对照 `fwd_dir_10d`。计算 AUC 时使用的是配套标签的实际值，不是任何配套模型的预测。这些方向标签对应的模型在 [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 中拟合，本笔记本不拟合它们。`fwd_ret_risk_adj_5d` 没有声明配套标签，因此没有 AUC；这里的空值表示未计算，不表示零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_dates=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮数的影响
#
# 在每个标签的面板中，每条线都描绘了一个配置的样本外 IC 随训练轮数增加而发生的变化。保留检查点这一维度就是为了绘制这张图。它能区分两种情况，而只看训练结束时的单个数值无法区分它们。
#
# 先升后降的曲线在训练途中达到最优点：网络起初仍在学习，随后开始过度拟合训练窗口，验证折上的表现随之下降。如果曲线只在零附近来回波动，没有趋势，就说明从一开始便没有可学的信号，最高点只是噪声碰巧达到峰值的位置。两种曲线都可能给出一个看似不错的最大值，因此不能凭最大值评判配置。
#
# 所有面板共用同一纵轴刻度。将它们上下排列，便于比较各标签；如果分别调整刻度，让每个面板的曲线都占满所在行，三种不同的波动范围就会显得相似。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
charted = set(curves.get_column("config_name"))
# 按菜单顺序排列，与第 1 节表格的顺序一致，也是预设配置逐步增加容量的顺序。如果按格式化后的参数字符串排序，128 就会排在 64 前面。
config_order = [
    name
    for name in configs.get_column("config_name").unique(maintain_order=True)
    if name in charted
]
# 每个配置分配一种颜色，使同一配置在两张图中保持同色。第四个配置需要第四种颜色；如果循环使用调色板，两个配置就会同色，看起来像是同一个配置。
line_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["positive"]]
if len(config_order) > len(line_colors):
    raise ValueError(
        f"{len(config_order)} configurations against {len(line_colors)} distinct line colours; "
        "add colours rather than letting two configurations share one"
    )
color_of = dict(zip(config_order, line_colors, strict=False))

fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in config_order:
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        if not series.height:
            continue
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=row == 1,
                line=dict(color=color_of[config_name], width=2),
                marker=dict(size=6, color=color_of[config_name]),
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证集）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    # `shared_yaxes` 用于匹配不同列的坐标轴，因此只有一列时不起作用。将每一行的纵轴与第一行匹配，才能让所有标签共用同一纵轴刻度。
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
# 显示文字：已完成的训练轮数
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
# 显示文字：各配置和标签的验证集 IC 随训练轮次的变化
fig_curves.update_layout(
    title="Validation IC against training epoch, by configuration and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Configuration"),
)
# 每个面板的取值范围以及有多少条曲线越过零线，都由数据表决定。因此，图表说明直接读取这些数值，以免把本次曲线的形状说成下次运行也会出现的形状。
panel_facts = {
    row["label"]: row
    for row in curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
}
panel_text = ". ".join(
    "The {} panel spans {:+.3f} to {:+.3f}, with {} of its {} lines dipping below zero at some "
    "checkpoint".format(
        label,
        panel_facts[label]["lowest"],
        panel_facts[label]["highest"],
        panel_facts[label]["below"],
        panel_facts[label]["total"],
    )
    for label in panel_labels
)
# 显示文字：折线图展示验证集平均信息系数随已完成训练轮数的变化。每个配置对应一条线，分别用深藏青色、铜色和金色表示，每个保存的检查点都用标记标出。每个标签对应一个面板，所有面板共用同一纵轴刻度，各有一条表示零值的虚线。`{panel_text}`。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against the number of training epochs "
    "completed, one line per configuration in dark navy, copper and gold, with a marker at each "
    "saved checkpoint. One panel per label, sharing one vertical scale, each with a dashed zero "
    f"line. {panel_text}.",
)

# %% [markdown]
# <a id="comparing-the-configurations-at-the-same-training-length"></a>
#
# ### 在相同训练轮数下比较各配置
#
# 下图只取每个配置的最终状态，去掉了检查点这一维度，因此所有配置都在相同的训练轮数下进行比较。这种比较无需事后挑选检查点，正是设计这个配置网格时要做的比较：网络更宽、集成成员更多，能否更好地捕捉期权曲面的信息？每个面板都按训练菜单声明的顺序排列配置，网络宽度和成员数依次同步增加。因此，如果一个面板中的柱高呈单向变化，就说明容量变化带动了该标签的排序指标变化；如果没有这种趋势，就说明容量变化没有带来相应的变化。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort("label", "config_name")
)

fig_capacity = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.09,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    fig_capacity.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[color_of[name] for name in panel.get_column("config_name")],
        ),
        row=row,
        col=1,
    )
    fig_capacity.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证集）
    fig_capacity.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_capacity.update_yaxes(matches="y", row=row, col=1)
# 显示文字：配置（按训练菜单中的声明顺序排列）
fig_capacity.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    title_text="Configuration (in the order the training menu declares them)",
    row=len(panel_labels),
    col=1,
)
# 显示文字：最后一轮训练的验证集 IC，按模型容量和标签分组
fig_capacity.update_layout(
    title="Validation IC at the final epoch, by capacity and label",
    height=280 * len(panel_labels),
    width=900,
    showlegend=False,
    margin=dict(t=90),
)
capacity_text = ". ".join(
    "The {} panel runs from {:+.3f} to {:+.3f} with {} of {} bars above zero".format(
        label,
        final.filter(pl.col("label") == label).get_column("ic_mean").min(),
        final.filter(pl.col("label") == label).get_column("ic_mean").max(),
        final.filter((pl.col("label") == label) & (pl.col("ic_mean") > 0)).height,
        final.filter(pl.col("label") == label).height,
    )
    for label in panel_labels
)
# 显示文字：柱状图展示最后一轮训练的验证集平均信息系数。每根柱代表一个配置，按菜单顺序排列，配色与上一幅图一致。每个标签对应一个面板，各面板共用同一纵轴刻度，并用虚线标出零线。`{capacity_text}`。
show_plotly_with_alt(
    fig_capacity,
    "Bar charts of mean validation information coefficient at the final training epoch, one bar per "
    "configuration in menu order and coloured as in the previous figure. One panel per label on one "
    f"shared vertical scale, each with a dashed zero line. {capacity_text}.",
)

# %% [markdown]
# <a id="how-far-the-epoch-count-moves-a-configuration"></a>
#
# ### 训练轮数对单个配置的排序指标有多大影响
#
# 上面两幅图衡量的是两种不同的变化，下表用同一尺度比较两者。`across_configs` 是最后一轮训练时各配置之间的 IC 极差，也就是容量图展示的差异。`median_within_config` 的计算方法是先对每个配置求其八个检查点的 IC 极差，再取这些极差的中位数，对应的是曲线展示的变化。如果后者更大，就说明训练停止时点对排序指标的影响大于网络架构的影响。此时若只报告每个配置各自的最佳检查点，就相当于把八次取值中的最大值当作单次取值来报告。这两个量都在同一标签内计算，因为将单次训练中的极差与跨标签的极差相比，比较的会是两种不同的变化。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "config_name"])
)
epoch_against_capacity = (
    spread.group_by("label")
    .agg(
        configurations=pl.len(),
        across_configs=pl.col("ic_final").max() - pl.col("ic_final").min(),
        median_within_config=pl.col("checkpoint_range").median(),
    )
    .with_columns(checkpoint_dominates=pl.col("median_within_config") > pl.col("across_configs"))
    .sort("label")
)
epoch_against_capacity

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得关注的要点
#
# **在哪一轮取检查点是配置的一部分，并非拟合过程中的细节。** 已声明的三个配置各有八个检查点，每个标签因而有 24 个候选模型。要判断区分这些检查点是否有实际意义，可以查看 `epoch_against_capacity`，比较单个配置在训练过程中排序指标的极差与固定训练轮数下各配置之间的极差。如果两者相近，那么看过曲线后再挑选停止时点，对排名的影响就会与选择网络架构大致相当。因此，每个检查点都单独注册为一个预测集，而不是只报告每个配置各自的最佳检查点。与 [`07_gbm`](07_gbm.ipynb) 中的梯度提升配置网格相比，神经网络更容易受这种选择的影响，因为增加树的数量总会增加模型容量，而多训练一轮则可能让权重向任一方向移动。
#
# **查看排名时要结合覆盖情况这一列，否则排名会产生误导。** 如果网络在某些日期对所有股票都给出几乎相同的预测值并稳定在这种状态，这些日期就无法提供秩相关系数。此时，IC 只对预测未退化的日期取平均。`ic_n_days` 能揭示这一现象。[`06_linear`](06_linear.ipynb) 中最强的 L1 正则化设置也出现了同样的失效现象，只是机制不同。只在模型自行筛选的样本上求平均，所得数值不能充当评价指标。
#
# **模型容量并非越大越好。** 配置网格同时逐级增加网络宽度和集成规模，两者的最大值均为最小值的四倍，评估则使用较短历史数据中的两个验证折。较大的网络有更多方式精确拟合训练窗口，而这里可供它进一步发现的结构并不多。因此，阅读容量图时，值得看的是排序指标究竟有没有随容量变化，而非网格的哪一端领先。要区分网络宽度和集成规模的影响，需要将两者的取值交叉组合成网格，这与这里声明的实验不同。
#
# **这些特征预测的是离散程度而非方向，这组标签可以检验这一判断。** 隐含波动率反映市场预期的分布宽度，波动率偏斜反映预期的不对称程度，期限结构反映这些特征如何随期限变化，方差风险溢价则反映市场为承担方差风险要求多少补偿。这些指标都没有直接说明*均值*，而未来收益率所对应的正是均值。风险调整后收益率用这个均值除以一个衡量分布宽度的指标。因此，如果一组特征能很好地预测分布宽度，用它对风险调整后收益率排序，效果应该比对原始收益率排序更好。可以用 `by_label` 中的结果检验这一推断。[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 也做了同样的比较，因此，如果一个结论在三个模型家族中都成立，它反映的就是预测目标的特点，而非某一个模型家族的特点。
#
# **训练设备是模型的一部分。** 在 GPU 和 CPU 上分别运行同一配置，梯度求和的顺序不同，最终得到的权重也不同。因此，训练标识包含设备信息，换用设备后也要用独立的模型集合名称发布结果。这并非形式要求：模型集合由回测据以筛选的预测标识组成，两种设备会产生两个不同的集合。
#
# **以上分析并未选定任何模型。** IC 衡量的是预测能否正确排列同一截面上的股票，无法说明依据这些预测交易的策略在计入成本和换手影响后能否盈利。这是两个不同的问题，一个配置可能在前一项上领先，却在后一项上落败。[`14_backtest`](14_backtest.ipynb) 根据验证集回测的夏普比率，从本笔记本刚发布的模型集合中进行选择，检查点也是选择的一部分。
#
# **已知局限。** 验证只有两个折，其中一个对应 2020 年。那一年的期权曲面表现与样本中其他任何一年都不同。这里的 IC 是每日秩相关系数的平均值，未对多日收益率窗口重叠造成的序列相关性作调整，因此只能用作排序诊断，不能用作统计检验。这里也没有给出区间估计，无法据此判断这些配置彼此之间是否有差异，或它们与线性模型和梯度提升模型的配置是否有差异。配置网格固定了随机失活率、学习率和批量大小，同时调整网络宽度和集成规模。检查点按 25 轮的间隔考察不同训练轮数，最多到 200 轮，因此不能说明这个范围之外的表现。此外，这里所有数值都来自验证折，而案例研究进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`09_dl_lstm`](09_dl_lstm.ipynb) 不再将每个决策日期视为独立的一行，而是把每只股票的近期历史作为序列输入网络。这种序列信息是迄今三个模型家族都看不到的。[`10_dl_patchtst`](10_dl_patchtst.ipynb) 用 Transformer 探讨同一问题，[`11_latent_factors`](11_latent_factors.ipynb) 则考察期权曲面中是否存在监督模型不适合刻画的结构。
