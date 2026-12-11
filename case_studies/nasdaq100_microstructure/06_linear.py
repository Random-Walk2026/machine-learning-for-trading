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
# <a id="nasdaq-100-microstructure-what-a-linear-map-of-order-flow-is-worth"></a>
#
# # NASDAQ-100 微观结构：订单流的线性映射有多大预测价值
#
# 这是本案例拟合的第一个模型。我们特意选用能利用全部特征的最简单模型：将某一分钟观测到的微观结构特征线性映射到随后十五分钟的收益率。
#
# 先拟合这个模型有实质意义。线性模型无法表示两个特征之间的交互作用，因此它取得的预测效果都来自特征各自提供的信息。本案例后续的每个模型表达能力都更强，计算代价也更高。只有以这个结果为基准，才能看出各模型带来了多少提升。
#
# 这些特征从多个相互重叠的角度描述同一股订单流，包括多种价差指标、多种失衡指标，以及同一指标在多个回看窗口上的取值。因此，许多列携带的信息几乎相同。这样的设计矩阵具有**共线性**，许多不同的系数向量在训练窗口内的拟合效果相差无几。普通最小二乘法无法在这些解之间作出选择，会给一个特征赋予很大的正系数，又给一个与之几乎相同的特征赋予很大的负系数，使两者相互抵消。**正则化**可以解决这个问题：通过惩罚过大的系数，让模型更倾向于把权重分摊到相关特征上，而非让它们相互抵消。惩罚多强才合适，要靠数据判断。下面的网格实验就用来回答这个问题。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 阅读本案例为某个标签声明的模型集合，并指出每个配置名称对应的估计器和超参数。
# - 将这些声明与磁盘上的数据绑定，并在拟合前确认所有配置都将在相同的证券、时间戳和折上接受评估。
# - 在前向滚动验证的各折上拟合一组模型，并为每个配置发布一套完整的验证集预测。
# - 区分惩罚项对共线特征集的两种作用：让相关特征的系数收缩并趋近，或只保留少数系数、将其余系数置零。根据结果判断哪种做法在订单流数据上表现更好。
# - 识别信息系数何时只是因为模型参与评分的决策时点少于其他模型而出现的假象，并用覆盖情况排除这种假象。
# - 运行自己的配置，将结果写入运行日志的私有副本，并按相同标准与本案例提供的配置进行比较。
#
# **Docker 镜像**：`ml4t`
#
# **书中参考**：第 11 章第 11.2 节（正则化线性模型）。第 6 章第 6.7 节（搜索过程记账与运行日志）介绍了本笔记本将结果写入的运行日志。
#
# **前提条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定前向滚动验证的各折。
#
# **写入内容**：每个配置对应一次训练运行和一套完整的验证集预测，记录在 `run_log/registry.db` 中，相关文件位于 `run_log/training/` 和 `run_log/predictions/` 下，统一归入一个命名的模型组。
# [`14_backtest`](14_backtest.ipynb) 读取该模型组，将每个成员与等权基准进行回测比较，并根据验证期回测的夏普比率进行选择。**模型选择在回测阶段进行，本笔记本不做选择。** 本笔记本按信息系数对配置排序，用于展示正则化对共线特征集的影响。这个排名不决定选用哪个配置。

# %%
# 中文说明
# 按验证折拟合已声明的 NASDAQ-100 微观结构线性模型组。
"""Fit the declared NASDAQ-100 microstructure linear population on the validation folds."""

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
    plan_models,
    primary_label,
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
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "nasdaq100_microstructure",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="06_linear",
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 预测哪些标签，使用哪些模型
#
# 标签是预测的目标。本案例在 `config/setup.yaml` 中定义了四个标签。主标签 `fwd_ret_15m` 是决策所在分钟之后十五分钟的收益率，策略章节正是按这个期限交易的。`fwd_ret_5m` 和 `fwd_ret_60m` 分别以较短和较长的期限按相同方法构造，保留它们是为了单独考察预测期限的影响。`fwd_dir_15m` 是主标签的分类形式。
#
# **`LABELS = []` 会在一次运行中对所有这些标签进行拟合**。空列表的含义并非“没有标签”，而是“训练菜单中声明了这个模型族的所有标签”。每个标签在 `config/training/{label}.yaml` 都有自己的菜单，按模型族列出要为该标签拟合的命名配置。因此，各标签的配置网格不一定相同：分类标签声明的估计器就比回归标签少。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都指向共享目录 `case_studies/config/{model_type}/` 中的一个预设文件，其中保存着该配置的超参数。下方的数据表列出所有已声明标签的菜单，并给出每个名称对应的估计器类及其实例化参数。要更改运行哪些配置，应编辑菜单或预设文件，无须修改本笔记本。
#
# 网格涵盖两种形式的惩罚项：
#
# - **Ridge** 惩罚系数的平方和。它让相关特征的系数收缩并趋近，同时保留所有特征，收缩强度由 `alpha` 决定。网格让 `alpha` 按十的幂次取值，跨越十一个数量级，因为合适的取值取决于设计矩阵的尺度和共线性，而这两者事先都不清楚。
# - **Lasso** 惩罚系数的绝对值之和，使部分系数恰好变为零，因此它不只是收缩系数，还会筛选特征。**ElasticNet** 将这两种惩罚结合起来。
#
# 这里用 `alpha_frac` 为 Lasso 和 ElasticNet 设定参数，而不直接指定惩罚强度。每一折都有一个根据该折自身数据算出的惩罚阈值 $\alpha_{\max}$，即能让所有系数变为零的最小惩罚强度。`alpha_frac` 指定实际使用该阈值的多大比例。因此，声明的同一个 `alpha_frac` 在每一折上含义相同，而固定的原始惩罚强度在各折上的含义会有所不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都能缩小拟合范围。范围缩小后，本次运行声明的成员集合就不同于标准模型组。模型组一经写入便不可更改，因此这类运行必须以自己的名称发布。无论用哪个参数缩小范围，程序都会在这里检查，无须等到几个单元格之后才从一条有关哈希值的报错中发现问题。
#
# 比较时核对的是 `(label, config_name)` 组合，而非行数，因为行数即使相同，成员也可能不同。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared configurations, so it cannot publish "
        "the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单条目指定要拟合哪个估计器，但没有说明当前有哪些特征列、前向滚动验证的各折如何划分，或哪些证券代码与时间戳的组合同时具有特征行和标签。**解析**请求就是查明这些信息：读取标签和特征文件，根据 `config/setup.yaml` 中的前向滚动参数计算各折边界，准确确定每次拟合后应对哪些行进行预测，再将所有依赖数据的超参数换算成实际使用的数值。以 Lasso 为例，这个数值是每一折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# **规划**能推导出上述信息，而无须一直将相应数据保存在内存中。`plan_models` 根据配置声明和占位折计算每次训练和预测的标识，因此在开始任何拟合前就能核算整组配置的工作量，完成后内存中只留下计划。如果逐个解析请求，做的是同样的计算，代价却高得难以承受：每个已解析请求都携带准备好的各折数据，而本案例使用分钟级面板数据。如果每个配置都保留一个已解析请求，内存中就会有十六份相同的标准化设计矩阵。实际执行时，外层循环遍历折，内层循环遍历配置，因此无论声明多少个配置，同一时间内存中都只保留一组折数据。
#
# 计划就是拟合开始前写下的模型组清单。需要核对两点：
#
# - **每个配置与检查点的组合各占一行**，与上面的目录一致。缺少一行就意味着有一个配置不会被拟合。如果运行最终生成的集合与此处声明的不同，运行就会报错，而不会悄然发布碰巧生成的结果。
# - **配置不同时，`training_hash` 也不同；配置相同时，该值也相同。** 两个配置若解析为同一项计算，就共享一个标识，只拟合一次。若对应不同的计算，标识就不能冲突。
#
# `training_hash` 是该项计算的标识，由所有可能改变其结果的因素推导而来。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了哪些因素参与生成标识，以及由此产生的影响。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="06_linear",
)
plan = plan_models(study, requests=requests)

pl.DataFrame(
    {
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "training_hash": [member.training_hash for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型组
#
# `run_model_population` 对每个已解析的请求执行拟合。处理一个请求时，它遍历各折，并在每一折上：
#
# 1. 取出该折训练窗口内的数据行，
# 2. 用训练窗口内各列的中位数填补该列缺失的特征值，再将每列标准化为均值为零、方差为一。两步所需的参数都只用训练行估计，然后应用于验证行，因此验证窗口中的信息不会进入拟合过程，
# 3. 使用为该折解析出的参数拟合估计器，
# 4. 对该折的验证行进行预测。
#
# 各折的预测拼接成一条覆盖整个验证期的序列，这就是前向滚动预测集：对每个时间戳作出预测的模型都只见过该时点之前的数据。随后，程序写入一条 `training_runs` 记录及拟合得到的系数、一条 `prediction_sets` 记录及预测值本身，以及根据预测结果计算的指标。每个配置完成时就写入结果，无须等到最后统一写入，因此中断只会影响正在处理的配置。
#
# 所有拟合线性模型的案例都调用同一套运行程序，因此结果可以相互比较。与梯度提升或神经网络不同，线性模型没有值得单独评分的中间状态：每个配置只做一次拟合，因此只有一个检查点，也没有可绘制的学习曲线。
#
# **这次调用发布的是一个模型组**，即一份有名称、不可更改的清单，列出即将生成的预测集。程序在首次拟合前根据解析后的规格计算并写下清单，执行完毕后，每个成员都必须存在且完整。这样，下游比较的范围就有了明确定义：`14_backtest` 回测的是这个模型组，而不是登记库中碰巧存在的预测结果。因此，只要有一个配置抛出异常，整次调用就会失败，不会发布一个缺少成员的模型组。已完成的结果都会保留在登记库中，重新运行时只拟合缺失的部分。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-linear-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：拟合了 `{fitted}` 折，复用了 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：模型组 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序根据输入重新推导每个标识，登记库中已有匹配的记录，因此程序直接返回存储的结果，无须重新拟合。原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请指定工作区来打开本案例。该工作区保存自己的登记库和产物，读取的标签和特征则与原来相同：
#
# ```python
# study = open_study("nasdaq100_microstructure", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_15m"], config_names=["ols", "ridge_a1.0", "ridge_a10.0"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合菜单中已声明配置的一个子集。如果指定的名称未在菜单中声明，程序会抛出异常，不会悄悄减少所拟合的模型数。要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设文件，并在该标签菜单的 `linear:` 下列出 `ridge_a3.0`。编辑已有预设会改变该配置的标识，因此新结果会另行登记，与旧记录并存，不会覆盖旧记录。
#
# 为这次运行指定专属的 `population_name`：一个名称永久指向同一成员集合，若将其用于其他集合，程序会抛出异常。所有下游步骤都从登记库读取结果，无须读取笔记本，因此这样生成的预测会与本案例自带的预测按相同标准参与筛选和回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余细节，包括如何先在较小的股票池上试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记库读回的结果中，每个配置占一行。`ic_mean` 是**信息系数**：在每个决策时点，分别按模型预测值和随后十五分钟的实际收益率对成分股排序，计算两个排名的相关系数，再对整个验证期内的这些相关系数取平均值。它衡量模型能否正确排列股票，零表示两个排名之间没有相关性。这里的日内 IC 小于本书其他部分以日为预测期限的 IC：十五分钟收益率主要是噪声，在这个期限上，稳定在千分之几的秩相关就已是真实效应。
#
# **`ic_n_days` 在这里统计的不是天数。** 这个列名沿用自日频案例，在那些案例中，每个决策日期对应一个横截面。本案例每十五分钟决策一次，因此这里记录的是*决策时点数*：整个验证期有数万个时点，而非数百个。用它比较各配置的覆盖情况仍然合适，因为所有配置都按同一方式计数，但不要把它当作交易日数。
#
# 这个计数有何用途？当模型的非零系数只剩一两个时，它在某些时间戳对所有成分股给出的预测值几乎相同。常数与任何变量的秩相关系数都无定义，因此这些时间戳不参与计算。这样一来，该模型的 `ic_mean` 就只在预测碰巧没有退化的决策时点上取平均，涵盖的时点比其他模型少。拿它与其他模型的均值比较，实际比较的是两个不同的样本。`full_coverage` 标记覆盖全部可评分时点的配置。横截面还必须足够宽才能进行排名：只有当某个时间戳至少有五只成分股的预测值和实际收益率均为有限值时，该时点才参与评分。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    # 按两个键连接：三个收益率期限声明的十六个配置名称完全相同，因此如果只按名称连接，每个标签的估计器都会匹配到所有标签的对应行，数据表的行数就会变为原来的三倍。
    .join(
        configs.select("label", "config_name", "model_class", "params"),
        on=["label", "config_name"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

# 按标签分别计算：五分钟和六十分钟期限可评分的决策时点数不同。如果统一取全局最大值，可评分时点较少的标签下的所有配置都会被标记为覆盖不完整，并从所有按此条件筛选的图表中剔除。
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
for row in (
    catalog.group_by("label")
    .agg(full_times=pl.col("ic_n_days").max())
    .sort("label")
    .iter_rows(named=True)
):
    # 显示文字：`{row['label']}`：完整覆盖对应 `{row['full_times']:,}` 个已评分的决策时点
    print(f"{row['label']}: full coverage is {row['full_times']:,} scored decision times")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，涵盖 `{len(panel_labels)}` 个标签
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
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
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 配置网格在各标签上的表现
#
# 下表之所以能作这样的比较，是因为本笔记本在一次运行中对所有已声明的标签都进行了拟合。所有标签始终使用相同的特征和折，三个收益率期限还共用一份包含十六个配置的菜单。因此，纵向比较这三行时，唯一变化的是模型要预测多远的未来。`fwd_dir_15m` 单独声明了十三个分类器，因为岭回归并不直接预测二元结果。这一行应与 `fwd_ret_15m` 对照阅读，因为该分类标签正是由这一收益率划分而来，不宜将其视为同一轮网格扫描中的第四个期限。两类网格的区别可以从 `configurations` 列看出。
#
# 每一行都定义了 `ic_mean`，因此四个标签可以放在同一坐标轴上比较：对分类器，计算的是预测概率与实际收益率的秩相关，方法与用预测收益率时完全相同。应将 `n_positive` 与 `configurations` 对照来看：如果某个标签的整个网格都落在零的同一侧，就反映出预测期限本身的影响；如果网格横跨零的两侧，则表明在该期限上，配置之间的差异大于特征本身带来的效果。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.len(),
        scored_times=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 不同惩罚配置的排名
#
# 每个标签对应一幅子图，所有子图使用相同的纵轴刻度，以便比较不同期限，而不会因子图各自缩放以填满画面而掩盖差异。图中只展示在所属标签的全部可评分决策时点上都得到评估的配置。部分覆盖的配置列在上表中，其 `full_coverage` 为假。由于这些配置的 IC 是对不同的时间戳集合取平均，这里没有将它们画出。
#
# 所有子图中的配置都按同一个顺序排列，即它们在主标签上的排名。因此，如果某幅子图的柱高没有依次递减，就说明该期限下各配置的排名有所不同。


# %%
full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 匹配的是不同列的坐标轴，因此只有一列时它不起作用，各子图仍会自行缩放以填满画面。将每一行的纵轴与第一行匹配，才能让各期限共用同一纵轴刻度，这正是把子图上下排列的目的。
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
    # 分类标签声明了自己的配置。图中保留这些配置，将它们追加在按共用顺序排列的配置之后。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    best = panel.get_column("ic_mean").max()
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"] if value == best else COLORS["blue"]
                for value in panel.get_column("ic_mean")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证集）
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_ic.update_yaxes(matches="y", row=row, col=1)
# 显示文字：配置，按在 `{panel_labels[0]}` 上的排名排列
fig_ic.update_xaxes(
    title_text=f"Configuration, ordered by rank on {panel_labels[0]}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：网格中各配置的 IC 落在零的哪一侧，取决于预测期限，而非惩罚方式或强度
fig_ic.update_layout(
    title="Which side of zero the grid sits on depends on the horizon, not the penalty",
    height=280 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 哪些标签的 IC 高于零要看表中的实际数据，因此替代文本直接读取数据，不预设结论。本笔记本过去只拟合一个标签，那时可以说有一个“排名第一的配置”，现在对整组标签这样说就不成立了。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
# 显示文字：柱状图展示每个完整覆盖的线性配置在验证集上的平均信息系数。每个已声明的标签对应一幅子图，所有子图共用同一纵轴刻度。每幅子图中最高的柱为琥珀色，其余为深藏蓝色，横向虚线标出零值。各子图均按主标签上的排名排列柱子，因此柱高未依次递减的子图表示该期限下各配置的排名有所不同。根据表中数据统计：`{side_text}`。
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label on one shared vertical scale, each panel's "
    "highest bar in amber and the rest in dark navy, with a dashed zero line across each. The "
    "bars are held in the primary label's ranking order in every panel, so a panel that does not "
    f"descend is a horizon that orders the grid differently. Counted from the frame: {side_text}.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独考察收缩的作用
#
# 柱状图同时展示了三种估计器。只考察 IC 随 Ridge 惩罚强度的变化，就能单独看出收缩的作用：估计器、特征和折都保持不变，只改变 `alpha`。alpha 的值直接读取自每个配置声明的参数，并非从配置名称中解析，因此曲线反映的是拟合时实际使用的值。每个标签画一条线，以便判断惩罚项在不同期限上的作用是否相同。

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
    # 每个标签使用一种不同的颜色，且都避开琥珀色：峰值用琥珀色圆环标记，同色曲线会让圆环难以辨认。如果颜色不足时循环使用调色板，两个标签就会共用一种颜色，图例中也会出现两个相同的色块，因此这里会直接抛出异常。
    line_colors = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
        COLORS["recede"],
    ]
    if len(panel_labels) > len(line_colors):
        raise ValueError(
            f"{len(panel_labels)} labels declared but only {len(line_colors)} distinct line "
            "colours; add colours rather than letting two labels share one"
        )
    fig_alpha = go.Figure()
    peaks: list[str] = []
    for index, label in enumerate(panel_labels):
        series = ridge.filter(pl.col("label") == label)
        if not series.height:
            continue
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        values = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(values))
        color = line_colors[index]
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=values,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=7, color=color),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[values[peak]],
                mode="markers",
                marker=dict(size=13, color=COLORS["amber"], symbol="circle-open", line_width=3),
                showlegend=False,
            )
        )
        peaks.append(f"{label} peaks at 1e{int(round(log_alpha[peak]))}")
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：Ridge 的 IC 随惩罚强度的变化，惩罚强度跨越十一个数量级
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over eleven orders of magnitude",
        height=520,
        width=950,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)  （Ridge 惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均横截面 IC（验证集）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    # 显示文字：折线图以 Ridge 惩罚强度的常用对数为横轴，以验证集上的平均信息系数为纵轴。每个标签对应一条折线，惩罚强度跨越十一个数量级。每条线的最高点用琥珀色圆环标出，横向虚线标出零值，各条线的颜色均不相同。根据表中数据读得：`{'; '.join(peaks)}`。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label over eleven orders of magnitude, each line's "
        "highest point ringed in amber, against a dashed zero line, and no two lines sharing a "
        f"colour. Read off the frame: {'; '.join(peaks)}.",
    )
else:
    # 显示文字：所有已声明的标签都没有 Ridge 配置，因此没有可绘制的惩罚强度曲线。本节可以展示哪些估计器，由 config/training/{label}.yaml 中各标签的菜单决定。
    print(
        "No declared label carries a Ridge configuration, so there is no penalty sweep to "
        "trace. Which estimators this section can show is decided by the per-label menus at "
        "config/training/{label}.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读结果时要注意什么
#
# **Ridge 曲线的转折位置反映了设计矩阵的共线性有多强。** 惩罚太弱、起不到约束作用时，每条曲线都很平坦。随着收缩开始将每组近乎重复的订单流特征压缩到各自的共同方向上，曲线随之上升。一旦惩罚强到在削弱噪声的同时也削弱了信号，曲线就会下降。峰值与未正则化的普通最小二乘法（OLS）之间的 IC 差距，反映了多重共线性原先掩盖的那部分信号。如果特征集接近正交，同样的曲线就会近乎平坦。在投入算力做网格搜索之前，值得先用自己的数据做这一比较。
#
# **同一组特征用于三个预测期限，适合各期限的惩罚强度未必相同。** 参数扫描图下方的替代文本从数据框中读取每条曲线的峰值位置。各期限使用相同的订单流特征、相同的验证折和相同的十六种配置，设计矩阵没有变化。因此，峰值位置的移动反映的是在该期限下有多少共线结构值得保留，并不意味着某个期限使用了不同的特征集。如果只拟合一个标签，再把它的最优 alpha 当作整个案例的最优值来报告，就会掩盖这一点。
#
# **解读排名时要结合覆盖情况这一列，否则排名会误导你。** 惩罚最强的 L1 配置可能得到很高的原始 IC，却无法与其余配置直接比较。在若干折中，这些配置将除一两个特征外的所有特征系数都压到了零，在相应时间戳上给各只股票的预测值几乎相同，因此这些时间戳没有为平均 IC 提供相关系数。忽略 `ic_n_days`，这张表看起来表明硬性特征选择胜出。结合这一列再看，同一张表表明这些配置在部分样本上失效了。更一般地说，如果只在模型自己选出的样本上取平均，这样算出的指标就不能作为衡量模型的尺度。
#
# **这里各个预测期限的 IC 绝对值都很小，解读日内预测时应以这个量级为参照。** 日频股票信号的 IC 在百分之几的量级，而在分钟尺度上，一个有效信号的 IC 也只有千分之几，因为五分钟或十五分钟收益率几乎全是噪声。可以查看 `by_label` 数据框，检验 IC 水平是否随预测期限延长而上升，这正是上述噪声分析所预示的方向。单凭 IC 完全无法判断这些信号中是否有任何一个可用于实际交易。在这些期限下，头寸不断换手，能否交易取决于成本，而本笔记本没有计入成本。
#
# **以上分析不用于筛选配置。** IC 衡量预测能否正确地给各只股票排序。根据这些预测进行交易的策略，在考虑成本和换手后能否盈利，则是另一个问题。一种配置可能在前一项上胜出，却在后一项上落败。[`14_backtest`](14_backtest.ipynb) 根据验证期回测的夏普比率，从本笔记本刚刚发布的模型集合中选择配置。
#
# **已知局限。** 这里的 IC 是各时间戳上秩相关系数的平均值，没有针对日内收益率区间重叠造成的序列依赖作调整，而且六十分钟期限的序列依赖比五分钟期限更强。因此，它只能用于诊断排序效果，不能充当统计检验，其保守程度也因子图而异。网格搜索固定特征和验证折，只沿惩罚强度这一个维度扫描，因此无法说明惩罚强度与特征或验证折之间有何交互作用。此外，这里的所有数值都在验证折上测得，而案例进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 将考察梯度提升能否发现订单流中线性映射完全无法表示的交互作用。
