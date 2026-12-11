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
# <a id="cme-futures-regularizing-a-design-matrix-built-in-blocks"></a>
#
# # CME 期货：对分块构建的设计矩阵进行正则化
#
# 这个期货品种池包含 30 个品种，用 69 个特征描述。这些特征可以分成若干族。十一列从不同角度衡量**持有收益**，即持有期货头寸、随着期货价格向现货价格收敛而获得的收益。这些角度包括持有收益的水平、百分位数、板块内排名、两个窗口下的 z 分数，以及它与动量的交互作用。另有八列衡量滚动夏普比率，七列衡量动量，七列衡量波动率。由于构造方式相近，同一族中的各列几乎是彼此的副本，不同族的列则没有这种关系。
#
# 这种分块结构改变了惩罚项需要发挥的作用。如果设计矩阵的各列都是同一信号的变体，就只有一个值得保留的方向，收缩可以找到它。这里的矩阵有好几个值得保留的方向。问题在于，当惩罚强到足以让每个族内的系数趋同时，族与族之间的差异能否完整保留。我们采用的手段是**正则化**，即在拟合目标中加入对系数大小的惩罚。本笔记本要通过实验考察应施加多强的惩罚。
#
# 这里的横截面也不同于股票池。给这些品种排名，意味着把玉米、十年期美国国债和原油放在一起比较。它们的收益率波动水平相差一个数量级，驱动因素也鲜有共同之处。在这样的品种池中，横截面信息系数的衡量能力弱于它在一组可比资产中的衡量能力。解读下文结果时应考虑这一点。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读懂案例研究为某个标签声明的模型集合，指出每个声明名称对应的估计器及其超参数。
# - 将这些声明与磁盘上的数据对应起来，在开始拟合前核实每个配置都将在相同的品种、日期和折上接受评估。
# - 在前向滚动验证的各折上拟合一组模型，并为每个配置发布一套完整的验证集预测。
# - 区分惩罚对分块特征集的两种作用：让同族成员的系数向彼此收缩，或选出一个成员并将其余成员的系数置零；根据结果判断哪种做法在这份数据上表现更好。
# - 识别因模型的评估日期少于其他配置而产生的高信息系数假象，并用预测覆盖率排除这类结果。
# - 在两个预测期限上运行同一参数网格，辨别结果随期限发生的变化。
# - 在运行日志的私有副本中运行自己的配置，并按相同标准与此处提供的配置进行比较。
#
# **书中参考章节**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索记录与运行日志）介绍了本笔记本写入的运行日志。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前向滚动验证的各折。
#
# **写入内容**：每个配置对应一次训练运行和一套完整的验证集预测，记录在 `run_log/registry.db` 中及 `run_log/training/` 和 `run_log/predictions/` 目录下，归入一个有名称的模型组。[`13_backtest`](13_backtest.ipynb) 读取该组，将每个成员与等权基准比较，并根据验证期回测的夏普比率进行选择。**选择发生在那一步，不在这里。** 本笔记本按信息系数对配置排序，以展示正则化对分块特征集的作用。这个排名不决定取舍。

# %%
# 中文说明
# 在前向滚动验证的各折上拟合已声明的 CME 期货线性模型组。
"""Fit the declared CME futures linear-model population on the walk-forward validation folds."""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.cme_futures.research_workflow import supersedes_declaration
from case_studies.research import (
    SUPERSEDES_LIVE,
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
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""

# %%
study = open_study("cme_futures", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 标签就是预测目标。本案例在 `config/setup.yaml` 中定义了两个标签：`fwd_ret_5d` 表示决策日后五个交易日的总收益率，`fwd_ret_21d` 表示随后 21 个交易日的总收益率。五日标签是主标签，策略章节按这个期限交易。21 日标签作为变体保留下来，以便单独考察预测期限的影响。
#
# **本笔记本对每个已声明的标签都拟合模型。** 每个标签在 `config/training/{label}.yaml` 都有自己的训练清单，按模型族列出要为该标签拟合的各个具名配置。本笔记本拟合这些清单的并集。没有清单文件的标签未声明任何配置，也就没有模型需要拟合。下面列出的是声明了线性模型的标签。
#
# 在一次运行中拟合两个标签，才有了并列比较两个期限的结果。这并不使两者构成一个对照实验：在 `config/setup.yaml` 中，每个标签各有自己的样本剔除缓冲期，分别为 `5D` 和 `21D`，因此各折的边界和符合条件的样本也不同。下文比较的是两个标签各自的评估方案，而非同一方案在两个期限上的表现。如果每次只运行一个标签，就连这样的比较也需要手动汇集两次运行的结果；在此之前，变体虽有声明，却始终未得到拟合。需要时可以用 `LABELS` 将运行范围限定为一个子集，默认则包含清单声明的全部内容。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 清单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 下的一个预设文件，其中保存了该配置的超参数。下方数据表列出上述每个标签的训练清单，并给出每个名称对应的估计器类及其实例化参数。要更改运行内容，应编辑清单或预设文件，无需修改本笔记本。
#
# 参数网格涵盖两种形式的惩罚：
#
# - **Ridge** 惩罚系数的平方和。它让相关特征的系数向彼此收缩，同时保留所有特征，收缩强度由 `alpha` 设定。网格让 `alpha` 按十的幂次取值，跨越十个数量级，因为合适的取值取决于设计矩阵的尺度和共线性，而两者事先都未知。
# - **Lasso** 惩罚系数的绝对值之和，使部分系数恰好为零。它由此实现特征选择，而不只是收缩系数。**ElasticNet** 结合了这两种惩罚。
#
# 这里用 `alpha_frac` 为 Lasso 和 ElasticNet 设定参数，而不直接指定惩罚强度。每一折都有一个惩罚阈值 $\alpha_{\max}$，即使所有系数都变为零的最小惩罚强度，由该折自身的数据算出。`alpha_frac` 表示实际施加的惩罚占该阈值的比例，因此同一个声明值 `alpha_frac` 在每一折上的含义相同，而固定的绝对惩罚强度在不同折上的含义各不相同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都能缩小拟合范围，而缩小范围后的运行所声明的成员集合不同于标准模型组。模型组一经写入便不可更改，因此这样的运行必须用自己的名称发布。否则，在新工作区中，不完整的快照会被登记在标准名称之下；如果完整模型组已经存在，注册表则会拒绝登记。将已加载的行与完整的声明目录对照，就能发现任一参数是否缩小了范围，并在这里给出提示，无需等到几个单元格之后才看到一条关于哈希值的消息。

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
# ## 2. 将声明与数据对应起来
#
# 清单条目指定了要拟合的估计器，却没有说明当前有哪些特征列、前向滚动验证的各折边界在哪里，也没有说明哪些品种与日期的组合同时具有特征行和标签。**解析**请求就是要确定这些信息：读取标签文件和特征文件，根据 `config/setup.yaml` 中的前向滚动参数计算各折边界，准确确定每次拟合后需要预测哪些行，并算出依赖数据的超参数在拟合时的实际取值。以 Lasso 为例，这个值就是每一折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，不拟合模型，因此可以在拟合计算开始前检查下面的计划。需要核对三项内容：
#
# **应在同一标签内逐项核对，不能把整张表的行放在一起比较。** 每个标签在 `config/setup.yaml` 中各有自己的样本剔除缓冲期，主标签为 `5D`，变体为 `21D`，因此两个期限解析出的各折边界和符合条件的样本均不相同。这就是把 `label` 放在第一列的原因：不同标签的行本就可能有差异，值得关注的是同一标签*内部*的差异。
#
# - **对于同一标签，各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 应分别一致。** 三者依次是设计矩阵的列数、品种数，以及需要预测的品种与日期组合数。同一标签的所有配置都读取相同的特征矩阵，因此，如果某一行与该标签的其他行不同，就说明该配置的评估样本与其他配置不同，结果也就不可比。不同标签之间的差异则源于设计本身：较长的缓冲期会剔除更多行。
# - **所有行的 `folds` 都应相同**，且等于 `05_evaluation` 确定的前向滚动划分次数。这一项在不同标签之间也应一致。
# - **`validation_start` 和 `validation_end` 标示开发样本的起止边界。** 末尾的留出集不能出现在这里：它只在案例研究结束时评估一次。如果其中任何数据出现在这个窗口内，就意味着选择过程用到了留出集。21 日标签的 `validation_end` 早于五日标签，因为预测窗口越长，最后一个可用预测日就必须越早，才能让对应结果落在开发期内。
#
# 每一行还包含一个 `training_hash`，即该次计算的标识，由一切可能改变计算结果的因素共同决定。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了生成这一标识所用的内容以及由此带来的影响。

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
    "label",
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
# ## 3. 拟合模型组
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它依次遍历各折，在每一折中：
#
# 1. 取出该折训练窗口内的行；
# 2. 用训练窗口内各列的中位数填补该列缺失的特征值，再将各列标准化为均值为零、方差为一。两步所用的参数都只根据训练行估计，再应用于验证行，因此验证窗口中的信息不会进入拟合过程；
# 3. 用该折解析出的参数拟合估计器；
# 4. 对该折的验证行进行预测。
#
# 各折的预测会拼接成覆盖整个验证期的序列，这就是前向滚动预测集：对每个日期做出预测的模型只见过该日期之前的数据。随后，运行程序写入一行 `training_runs` 记录及拟合所得的系数、一行 `prediction_sets` 记录及预测值本身，以及根据预测结果算出的指标。每完成一个配置就写入一次，无需等到最后统一写入，因此中断只会损失当时正在处理的那个配置的进度。
#
# 每个拟合线性模型的案例研究都调用同一个运行程序，因此结果具有可比性。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每个配置只拟合一次，因此只有一个检查点，也没有学习曲线可画。
#
# **这次调用发布的是一个模型组**，即一份有名称、不可更改的清单，列出即将生成的预测集。首次拟合前就根据解析后的规格算出并记录这份清单；拟合结束后，每个成员都必须存在且完整。因此，只要一个配置抛出异常，整个调用就会失败，不会发布缺少一个成员的模型组。
#
# **一个模型组涵盖所有标签**，因为一次运行会为所有标签拟合模型，而模型组记录的就是这次运行所声明的内容。模型组一经写入便不可更改：除非调用方指明要取代的快照，否则注册表会拒绝在已有名称下登记另一组成员。因此，如果笔记本每次运行只拟合一个标签，却始终使用同一个模型组名称，第一个标签的结果可以发布，第二个就会被拒绝。本笔记本改为在一次运行中拟合所有标签之前，遇到的正是这种情况。已完成的工作都会保留在注册表中，重新运行时只拟合缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行要取代的模型组的哈希值。模型组由一组预测标识定义，因此，凡是改变训练标识的因素，都会使同一名称下的模型组发生变化。如果没有指明要取代哪个快照，注册表就会拒绝写入。
#
# 默认值 `"live"` 指向运行开始时生效的版本，因此不会像直接填写的哈希值那样，每次发布新版本后就过时。`population_supersedes` 通过查询注册表来解析这个值；如果同名模型组尚不存在，就不提供替代声明。仓库中没有 `run_log/`，因此，读者在新检出的仓库副本中运行本笔记本时，写入的是该模型组的首个版本。下方示例缩小了运行范围，并使用调用方自行指定的 `POPULATION_NAME`，写入的同样是首个版本。`OfficialPopulation.create` 会拒绝任何声称要取代其他版本的首个版本，因此在这两种情形下省去替代声明，运行才能继续。预览运行也省去这一声明，因为预览模型组会随工作区一起丢弃，没有需要延续的版本历史。
#
# 声明也可以是直接填写的哈希值。如果它既不指向当前生效的版本，也不指向该版本所取代的上一版本，就与注册表的当前状态不符。此时程序会省去该声明，随后 `OfficialPopulation.create` 会拒绝变更后的模型组，并在消息中指明需要哪个快照。省去声明，是为了让注册表自行作出拒绝决定。
#
# **执行层级在这里判断，而非在辅助函数内部判断。** `population_supersedes` 读取 `study.root`，而维护者工作树中的预览并没有独立的根目录：`open_study` 将生成的目录链接到位，只重定向写入操作，因此查询会找到标准版本，返回一个实际存在的哈希值。接下来，`run_model_population` 会拒绝携带该哈希值的预览运行，导致它在任何拟合开始前就终止。只在能使用替代声明的执行层级提供它，预览流程才能正常运行。

# %%
population_name = POPULATION_NAME or "cme_futures-linear-validation-v1"
supersedes = population_supersedes(
    study,
    name=population_name,
    declared=supersedes_declaration(EXECUTION_TIER, SUPERSEDES_POPULATION),
)
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=supersedes
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：已拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：模型组 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序根据输入重新推导每个标识，而注册表中已经有匹配的记录，因此运行程序会直接返回已存储的结果，无需重新拟合。原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。要添加运行记录，请在指定工作区中打开案例研究。该工作区有自己的注册表和产物，读取的标签和特征则相同：
#
# ```python
# study = open_study("cme_futures", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_5d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# 通过 `CONFIG_NAMES` 可以只拟合清单中已声明的部分配置。如果指定了清单中未声明的名称，程序会抛出异常，不会悄悄少拟合几个模型。要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设文件，并将 `ridge_a3.0` 列入该标签清单的 `linear:` 项下。编辑已有预设会改变该配置的标识，因此新结果会另行登记，旧记录仍然保留。
#
# 请为本次运行指定自己的 `population_name`：一个名称永久对应一组成员，如果复用该名称指代另一组成员，就会抛出异常。所有下游步骤都从注册表读取数据，而非从笔记本读取。因此，在你的工作区中，以这种方式生成的预测与这里提供的预测按同一标准参与选择和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余细节，包括如何先在较小的品种池中试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从注册表读回的结果中，每个配置占一行。`ic_mean` 是**信息系数**：在每个验证日，先按模型预测值给品种排名，再按它们后来实际取得的收益率排名，计算两个排名的相关系数，然后对验证期内这些逐日相关系数取平均。它衡量模型能否正确排列各品种。零表示两种排名没有相关性，正值表示排名方向正确，负值表示方向相反。
#
# `ic_n_days` 表示有多少个验证日能算出有定义的相关系数，这个数字至关重要。如果收缩后只有一两个特征的系数非零，模型在某些日期对各品种的预测值就会几乎相同。常数与任何变量的秩相关系数都无定义，因此这些日期不参与计算。这样一来，该配置的 `ic_mean` 所涵盖的日期就比其他配置少，纳入的都是预测值碰巧没有退化为常数的日期。拿它与其他配置比较，比较的实际上是两个不同的样本。`full_coverage` 标出在哪些配置上评估覆盖了所有日期。
#
# **覆盖情况应在每个标签内部判断，不能跨标签判断。** 两个期限可评分的验证日数原本就不同：与五日标签相比，21 日标签会更早遇到剩余数据不足以覆盖前瞻窗口的情况，因此在拟合任何模型之前，它的可用日期就已经较少。如果把所有配置与同一个全局最大值比较，整个 21 日网格都会被标为覆盖不完整，原因却与模型无关。以每个标签自身的最大日期数为基准，`full_coverage` 才名副其实：该标签提供的每个日期都参与了评估。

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
# 下表列出未纳入后续图表的配置，并将各配置实际参与评估的日期数与其标签的最大可评估日期数并列显示。如果表为空，就表示每个配置都在其标签提供的所有日期上得到了评分。

# %% tags=["results"]
catalog.with_columns(label_dates=pl.col("ic_n_days").max().over("label")).filter(
    ~pl.col("full_coverage")
).select("label", "config_name", "model_class", "ic_mean", "ic_n_days", "label_dates")

# %% [markdown]
# <a id="what-each-horizon-reached"></a>
#
# ### 各预测期限的结果
#
# 每个标签占一行，只统计该期限实际绘入图中的配置。下文的期限比较以这张表为依据，引用的数字都来自这里，没有改用其他子集。`best_ic` 是该期限内覆盖全部日期的配置所取得的最佳结果。如果某个覆盖不完整的配置在较少的日期上得分更高，那么这个值就不同于该期限所有配置中的最佳结果。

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
# 每个标签对应一幅子图，方便查看同一网格在各期限上的表现。图中只包含在所属标签的全部验证日上都得到评估的配置。覆盖不完整的配置列在上表中，`full_coverage` 为假；它们的 IC 是在不同的日期集合上取的平均值，因此没有绘入图中。零线是重要的参照：柱子落在零线下方，表示模型在样本外的排名方向相反。
#
# **各子图采用各自的纵轴刻度**，因为两个期限所得 IC 的大小不同，共用刻度会让数值较小的那幅图几乎压成一条线。看单幅子图时，关注各配置的排名走势；跨图比较时，应看数值，不能直接比较柱高。
#
# **两幅子图中的配置顺序相同**，均按配置在主标签上的排名排列。如果每幅图单独排序，最左侧可能对应不同的配置，而且无论数值如何变化，两幅图看起来都会相似。固定顺序后，如果一幅图从左到右逐渐下降，就表示该期限对网格中各配置的排序与主标签一致；如果没有这样的走势，就说明在一个期限上有效的惩罚设置到了另一个期限未必有效。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 将声明的参数格式化为图中标签的显示文本：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a label: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 如果拟合了主标签，就把它排在首位。若只运行部分标签且未包含主标签，
# 则按实际拟合的标签排列子图，不采用缺席的主标签。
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
# 显示文字：各标签下惩罚参数网格中覆盖全部日期的配置的验证期 IC
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=320 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
# 显示文字：上下排列的柱状图展示线性模型惩罚参数网格中各配置的验证期平均信息系数。每个标签对应一幅子图，各图均按配置在 `{order_label}` 上的排名排列。每幅图都用虚线标出零线。所有子图中最高的柱子以琥珀色突出显示，对应配置 `{leader['config_name']}`（`{compact(leader['params'])}`），其在 `{leader['label']}` 上的 IC 为 `{leader['ic_mean']:+.3f}`。
show_plotly_with_alt(
    fig_ic,
    "Stacked bar charts of mean validation information coefficient across the linear penalty "
    "grid, one panel per label and the configurations in the same order in each, that order "
    f"being their ranking on {order_label}. Each panel carries a dashed zero line. The highest "
    f"bar anywhere is {leader['config_name']} ({compact(leader['params'])}) on {leader['label']} "
    f"at IC {leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="whether-the-ranking-transfers-between-horizons"></a>
#
# ### 一个期限上的排名是否也适用于另一个期限
#
# 两幅子图采用相同的配置顺序，便于考察这个问题。这里用一个数值来回答，无需依赖视觉印象：只取两幅图都包含的配置，计算它们在两个标签下排名的秩相关系数。如果系数为一，表示两个期限在整个网格上的排序完全一致；如果为零，表示一个期限上的排序无法说明另一个期限上的排序。


# %% tags=["results"]
def rank_transfer(label_a: str, label_b: str) -> dict:
    # 中文说明
    # 仅对两幅图都包含的配置，计算其在两个标签下排名的秩相关系数。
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
# ### 单看收缩的作用
#
# 柱状图包含三种估计器。单独考察 IC 如何随 Ridge 的惩罚强度变化，就能分离出收缩的作用：估计器、特征和各折均保持不变，只有 `alpha` 变化。alpha 的取值从各配置声明的参数中读取，并非从配置名称中解析，因此曲线反映的是实际拟合所用的值。
#
# 每个标签绘制一条曲线，将两个期限放在同一坐标系中。在一次运行中拟合两个标签，正是为了作这样的比较：使 IC 提升最多的惩罚强度在两个期限上是否相同，甚至两条曲线的形状是否一致。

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
    # 显示文字：各标签的 Ridge IC 随惩罚强度的变化（跨度为十个数量级）
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude, by label",
        height=520,
        width=900,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)  （Ridge 惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均横截面 IC（验证集）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    peak_text = ", ".join(
        f"{label} at 1e{int(round(peaks[label][0]))} (IC {peaks[label][1]:+.3f})"
        for label in ridge_labels
    )
    # 显示文字：折线图以 Ridge 惩罚强度的常用对数为横轴，以验证集平均信息系数为纵轴。每条线对应一个标签，虚线标出零值。惩罚较弱时，两条曲线都平坦且低于零；惩罚较强时，两条曲线都升至零以上，接近最强惩罚时又转而向下。每条曲线的峰值都用圆圈标出：`{peak_text}`。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label, against a dashed zero line. Both lines are flat "
        "and below zero at weak penalties, rise above zero at strong ones and turn down again "
        f"towards the strongest. The peak on each line is ringed: {peak_text}.",
    )
else:
    # 显示文字：已声明的标签均未列出 Ridge 配置，因此没有可绘制的惩罚强度扫描曲线。本节能展示哪些估计器，由 config/training/*.yaml 中的配置清单决定。
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 结果中值得注意的现象
#
# **在每个预测期限，网格中约有三分之一的配置取得了正 IC，但两个期限取得正 IC 的配置并不相同。** 对照预测期限表中的 `above_zero` 和 `charted`：五天期有 24 个配置，其中 9 个高于零；21 天期有 26 个配置，其中 10 个高于零。五天期领先的是 `alpha_frac=0.2` 对应的两个配置，以及惩罚强度为 `alpha=1e5` 和 `1e6` 的 Ridge 配置，成绩相近。21 天期，`alpha_frac=0.7` 对应的两个配置遥遥领先，其次是 `alpha_frac=0.5` 对应的两个配置。普通最小二乘法、惩罚强度不超过 `alpha=1e3` 的 Ridge 配置，以及惩罚最弱的两个 L1 设置，在两个期限的 IC 都低于零。按 `model_class` 筛选配置目录即可看到这一点。重要的是看 IC 能否超过零，而非配置能否胜过网格中的其他配置。按这个标准，网格中的大多数配置都不合格。
#
# **收缩只有在惩罚较强的一个区间内才有帮助，而且两个预测期限对应的强度区间不同。** 从 `alpha=1e-3` 到 `1e2`，两条 Ridge 曲线都平坦且为负，接近 OLS 的 IC，随后才升至零以上。21 天期曲线在 `alpha=1e4` 处达到峰值，到 `1e6` 时已回落至零以下。五天期曲线在 `1e6` 处达到峰值，到网格边界 `1e7` 时仍高于零。每个峰值只对应一个网格点，因此最优 Ridge 惩罚强度只能确定到数量级。弱惩罚端的结果很清楚：有了这 69 列特征，受惩罚较轻的模型可以拟合训练窗口内的关系，而这些关系在窗口外发生逆转，表现为负的样本外 IC。强惩罚端的 IC 并不收敛到零。秩相关与尺度无关。随着 `alpha` 增大，Ridge 模型的预测值沿一个逐渐固定的方向收缩，每个特征的权重取决于它与标签在训练窗口内的协方差，因此预测排序对应的 IC 会稳定在其自身的水平。到 `1e7` 时，21 天期曲线已回到接近弱惩罚时的水平。五天期，特征选择与收缩各自取得的最佳 IC 相近；21 天期，两者相距甚远，最佳 L1 设置的 IC 约为最佳 Ridge 设置的十四倍。
#
# **图中两个预测期限的差距很大，其中很大一部分来自覆盖率筛选。** 逐行比较预测期限表中的 `best_ic`，21 天期的最佳 IC 约为五天期的五倍。仔细检查后，这个解读就站不住脚了。五天期原本会排在前列的配置，恰好都被覆盖率筛选剔除了，包括 `alpha_frac=0.7` 对应的两个配置和 `alpha_frac=0.85`。它们的原始 IC 列在上方的部分覆盖配置表中。`alpha_frac=0.7` 对应的两个配置在 21 天期实现了全覆盖，领跑的正是它们。比较相同设置时，21 天期的 IC 约为五天期的三倍，而且相比较的两个配置仍是在不同的日期集合上评估的。
#
# **不能把这个差距单纯归因于预测期限。** 两个标签采用的评估方案不同：它们用于剔除重叠样本的缓冲期分别为 `5D` 和 `21D`，因此计划表中的合格样本行不同，`validation_end` 也不同。也就是说，比较时没有保持特征、交叉验证折和样本不变。可以无条件得出的结论范围更窄，但仍有价值：**无论线性模型在这里捕捉到了什么，它在 21 天期捕捉到的都比五天期多，而这一优势完全来自 L1。** 21 天期 Ridge 曲线的峰值低于五天期，因此收缩对这一优势没有贡献。`07_gbm` 会拟合同样的两个标签，检验这一解读能推广到什么程度。
#
# **两个预测期限在弱惩罚端的 IC 符号相同，除此之外鲜有共同之处。** 对两个面板都绘出的 24 个配置，`transfer` 表中的 `rank_correlation` 显示出较弱的正相关。弱惩罚设置在两个期限的 IC 均为负，但在一个期限有效的强惩罚设置，换个期限未必有效。`alpha_frac=0.2` 对应的两个配置在五天期领先，在 21 天期却低于零，惩罚强度为 `1e6` 的 Ridge 配置也是如此。`alpha_frac=0.5` 对应的两个配置在五天期的 24 个配置中排第七和第八，在 21 天期则排第三和第四。这是唯一不受覆盖率筛选扭曲的跨期限比较，因为计算只用了两个面板共同绘出的配置。
#
# **要按标签分别查看排名，并对照覆盖率列，否则排名会误导你。** 两个面板都没有 `alpha_frac=0.85`：在某些折上，这一设置把除一两个特征外的所有特征系数都压到零，在相应日期给出的预测值近乎常数，因而这些日期没有可计入的相关系数。在部分覆盖配置表中，这表现为 `ic_n_days` 远低于该标签的完整日期数。如果把它画出来，它在 21 天期的原始 IC 足以排在该面板前列，但这个 IC 所用的样本是模型自己选出来的，因为它在其他日期的预测都退化了。在模型自行选出的样本上取平均，所得指标无法衡量模型的整体表现。**五天期的 `alpha_frac=0.7` 也有同样的问题**，被排除的也是相同的日期。同一对配置在 21 天期却实现了全覆盖，并位居该面板首位。因此，筛选对两个期限的影响并不对称，这也解释了为何改为比较相同设置后，上述跨期限差距就缩小了。
#
# **对于这组期货品种，横截面排序本身可能就不是合适的问题。** 这里的特征都以各品种自身的历史为参照：用自身的 z 分数衡量持有收益，用自身的回溯窗口衡量动量。标签也是该品种自身的远期收益率。要把玉米、中期国债和原油的预测值放在一起排序，就得让模型给出一个能跨资产比较的数值，而这些资产的收益率分布并不具备可比性。正因如此，期货收益率研究大多从时间序列入手。网格中有三分之一的配置取得了正 IC，说明按当前方式提出的问题仍有希望，却不足以说明这个问题提得对。
#
# **以上分析没有选定任何配置。** IC 衡量的是预测能否正确排列各品种，而按预测交易的策略在计入成本和换手后能否赚钱，则是另一个问题。一个配置可以在前者上胜出，却在后者上失利：如果一个信号仅基于保留下来的两个特征，而且每次再平衡都会打乱投资组合原有的排序，交易成本就可能抹去它的优势。[`13_backtest`](13_backtest.ipynb) 才执行选择：它在本笔记本刚发布的全部配置中，按验证期回测的夏普比率进行筛选。
#
# **已知局限。** 这里的 IC 是每日秩相关系数的平均值，没有针对序列依赖作调整，而且两个标签各自的远期窗口都有重叠：相邻决策日期的远期窗口大部分重合，因此每日相关系数并非相互独立的观测值。在名义日期数相同的情况下，21 天期的估计精度较低。从横截面看，仅用 30 个品种计算每日秩相关系数，截面较窄，因此表中每个配置的 `ic_std` 至少都是其 `ic_mean` 的两倍。`05_evaluation` 对单个特征进行统计推断。网格固定了特征和交叉验证折，只沿惩罚强度这一个维度扫描，因此无法说明惩罚强度与特征或折之间的交互作用。这里的所有数值都来自验证折，而案例研究进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 将考察梯度提升能否发现线性模型根本无法表示的结构。特征集中已经包含两个手工构造的交互项 `carry_mom_composite` 和 `carry_mom_interaction`。之所以构造它们，是因为只有先将相应特征列相乘，线性模型才能捕捉到交互作用，而树集成模型无需预先指定这些交互项。下一篇笔记本也会拟合两个标签，因此将继续探讨这里留下的两个问题：策略实际交易的五天期，其 IC 能高出零多少？21 天期的优势究竟来自期限本身，还是来自 L1 恰好保留下来的特征？
