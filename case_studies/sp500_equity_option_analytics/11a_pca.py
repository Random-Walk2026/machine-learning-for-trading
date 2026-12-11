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
# <a id="option-analytics-the-factors-the-returns-have-before-anything-is-conditioned-on"></a>
#
# # 期权分析：不引入任何条件时，收益率中有哪些因子？
#
# 此前的模型都直接根据特征预测收益率：[`06_linear`](06_linear.ipynb) 使用加权和，[`07_gbm`](07_gbm.ipynb) 使用树模型集成，[`08_tabular_dl`](08_tabular_dl.ipynb) 使用神经网络集成，[`09_dl_lstm`](09_dl_lstm.ipynb) 使用序列。它们问的都是同一个问题：一只股票自身的期权曲面能告诉我们，它在接下来五天会有怎样的表现？
#
# 潜在因子模型族首先问的是另一个问题。假设横截面上的股票会联动：任一只股票一周内的涨跌，大部分来自它所暴露的少数几种共同变动，只有其余部分是这只股票特有的。那么，值得估计的就是这些共同变动，以及每只股票对它们的暴露程度，而预测值可由这些暴露推得。
#
# **PCA 是这个模型族中的无条件模型，也是有意设计成利用信息最少的模型。** 它只读取已实现收益率面板，不读取期权曲面、个股特征或目标变量。它找出历史上股票横截面变动最大的方向，将每只股票投影到这些方向上，再根据训练窗口内的因子均值作出预测。本案例所围绕的特征，包括隐含波动率、波动率偏斜、期限结构和方差风险溢价，都没有进入 PCA 的任何环节。
#
# 这正是拟合 PCA 的目的。解读另外四个条件模型的结果时，都以它为对照：[`11b_ipca`](11b_ipca.ipynb) 将因子暴露表示为特征的线性函数，[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 用神经网络表示这个函数，而 [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 和 [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 则完全舍弃了两阶段结构。无论哪个模型取得什么结果，其增益都要看它与这个对照之间的差距。
#
# **没有训练轮次的模型也有检查点。** `config/pca/pca.yaml` 声明了 `checkpoint_interval: 0`，因为主成分分解可以直接求解，无需训练：每折得到一次因子分解和一套预测。因此，下面的计划只列出一个检查点，而 [`08_tabular_dl`](08_tabular_dl.ipynb) 列出了八个。这由估计器本身决定，并非缩减配置所致。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 区分直接预测收益率和先估计因子暴露、再将暴露与因子收益率相乘这两种做法。
# - 说明 PCA 无法利用哪些信息，以及为什么这使它适合作为对照，而非仅仅是一个表现较弱的竞争模型。
# - 解释为什么直接求解、无需训练的模型仍会发布检查点。
# - 解读涵盖所有已声明标签的已发布集合，而不只看交易所用标签。
#
# **书中参考**：第 14 章第 14.2 节（从收益率面板中提取因子）。第 6 章第 6.7 节（搜索过程的核算与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前向滚动验证的各折。[`11_latent_factors`](11_latent_factors.ipynb) 介绍了这个模型族，并说明五个成员分别由哪个笔记本发布。
#
# **写入内容**：每个标签对应一条训练运行记录和一套完整的验证集预测，分别写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，统一归入以本模型命名的集合。这个模型族分布在五个笔记本中，因此每个笔记本发布各自的集合，并不共用一个集合。[`13_model_analysis`](13_model_analysis.ipynb) 将这些结果与其他模型族比较，[`14_backtest`](14_backtest.ipynb) 则根据验证集回测的夏普比率进行选择。**选择在回测阶段进行，本笔记本不做选择。**

# %%
# 中文说明
# 在前向滚动验证的各折上拟合期权分析中声明的 PCA 集合。
"""Fit the declared option-analytics PCA population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    plan_models,
    planned_model_plan,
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
SUPERSEDES_POPULATION: str = ""

MODEL_NAME = "pca"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11a_pca",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置规定了什么
#
# 凡是在训练菜单中声明了 `latent_factors:` 的标签，都会进行拟合。具体有哪些，由下面的单元格读取；如果在这里写死数量，一旦第六个标签声明使用这个模型族，数字就会过时。这里需要解释的是各个名称的含义：`fwd_ret_5d` 是股票在决策日后五个交易日内的总收益率，`fwd_ret_10d` 是按同样方式计算的十个交易日总收益率，`fwd_ret_risk_adj_5d` 则是五日收益率除以其自身离散程度的度量。只声明使用线性模型和梯度提升模型的 `fwd_dir_*` 分类标签本就不在此列，并非中途被剔除。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/pca/pca.yaml` 只声明两项。`n_factors` 指定保留多少个主方向，仅这一个数就决定了模型可以利用面板中多少共同变动。`checkpoint_interval: 0` 表示没有可供发布的中间状态，原因如上所述。
#
# 拟合时，这两项均取自预设，但有两种方式可以覆盖它们。案例可以在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs` 下按模型指定参数，凡是指定的值都优先采用。本案例只为 `ipca` 和 `sdf` 声明了条目，因此 PCA 沿用预设值。缩减运行还可以通过 `PREVIEW_REDUCTIONS` 覆盖其中任一项，此时缩减设置会成为预览运行标识的一部分。取值时先看案例配置，再看预设，只有两者均未声明该值时才使用内置默认值。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 可以缩小拟合范围。范围缩小后，运行所声明的成员就与标准集合不同。集合一经写入便不可更改，因此这类运行必须使用自己的名称发布。否则，在新工作区中，一份不完整的快照会以标准集合的名称登记；若完整集合已经存在，注册表则会拒绝登记。
#
# 核对时以本模型自身声明的条目为准，无需与整个 `latent_factors` 目录比较。这个模型族分布在五个笔记本中，每个笔记本发布一个模型，所以完整目录的条目数是本笔记本发布数的五倍。如果用完整目录核对，每次标准运行都会被误报为缩减运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs-and-why-it-is-not-the-familys-device"></a>
#
# ### PCA 在什么设备上运行，为什么与模型族指定的设备不同
#
# `config/setup.yaml` 声明潜在因子模型族在 CUDA 上运行，这适用于其中的三个神经网络模型。PCA 不属于这三者：`run_pca_fold` 通过 numpy 和 scipy 完成分解，根本不接收设备参数。不过，设备会参与计算标识的哈希运算，并非仅作为溯源信息单独记录。如果沿用模型族的设备设置，就会记录一次实际并未发生的计算，还会让集合的标识取决于机器是否配有 GPU。因此，这里单独声明设备，在其他设备上运行时必须使用自己的集合名称发布。

# %%
PUBLISHED_DEVICE = "cpu"
overrides = {"device": PUBLISHED_DEVICE}
# 显示文字：训练设备：`{PUBLISHED_DEVICE}`
print(f"training device: {PUBLISHED_DEVICE}")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应起来
#
# 一个菜单条目指定了估计器和因子数量，却没有说明当前有哪些特征列、前向滚动验证的各折如何划分，以及哪些股票代码与日期的组合同时具有收益率和标签。**规划**会在无需拟合的情况下确定这些信息，并据此确定每次训练和每套预测的标识。需要检查四点：
#
# - **各行的 `feature_count` 和 `eligible_rows` 应一致。** 如果某行的值不同，说明该标签的测量样本与相邻行不同。*标签之间*会出现差异，因为十日前瞻窗口比五日前瞻窗口更早遇到数据截止边界。
# - **所有行的 `folds` 都相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 确定的前向滚动划分次数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的范围**，其中看不到末尾留作留出集的 2021 年数据。
# - **`checkpoints` 为 1**，原因见上文对配置的说明。
#
# 这里值得仔细看一下 `feature_count`。它统计的是请求携带的特征列数，而 PCA 一列也不用，因为它分解的是收益率面板。对这个模型有意义的是收益率列本身；上面的列数是它与同族模型共用的请求所具有的属性，并不反映实际拟合用了多少特征。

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
# 从计划中也可以看出集合是否缺少成员。即使实际拟合的标签少于菜单所声明的数量，运行仍会打印 IC 表并登记相应条目，却不会主动指出缺了哪些标签。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded PCA menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置的组合
print(f"{len(requested_pairs)} label-configuration pairs")
# 显示文字：`{len(plan.expected_training_hashes)}` 个训练标识
print(f"{len(plan.expected_training_hashes)} training identities")
# 显示文字：`{len(plan.expected_prediction_hashes)}` 套验证集预测
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合集合中的模型
#
# `run_model_population` 执行计划中的每个请求。对每个请求，它逐折执行以下步骤：
#
# 1. 取出该折训练窗口内各只股票的收益率，整理成以日期为行、股票为列的面板。
# 2. 找出面板变动最大的 `n_factors` 个方向，即将协方差矩阵的特征值从大到小排列后，取排在最前的特征值所对应的特征向量，并求出每只股票在这些方向上的载荷。
# 3. 根据这些载荷和训练窗口内各因子的平均收益率，为每个验证日期生成预测。
#
# 有了第 3 步，这才是预测，而不只是对数据的描述。载荷和因子均值都只来自训练窗口，两者均不使用验证日期的数据。这一点在这里比在监督模型中更重要，因为如果用全样本拟合分解，就会用到每只股票尚未取得的收益率来确定它在各方向上的位置。
#
# **本笔记本传入计划，而非已解析的请求。对这个模型族而言，这会影响计划表能显示哪些信息，但不会改变拟合顺序。** 线性模型、提升模型和 TabM 的适配器都提供批处理运行器，可以为多个配置准备同一组折。潜在因子模型的适配器没有批处理运行器，所以无论采用哪条路径，每个请求都会单独拟合。实际上也没有可共享的数据：本笔记本针对三个标签发布一个模型，而每个标签对应的数据行都不同。传入计划的代价是无法显示 `eligible_entities`，因为计算它需要取得符合条件的记录键。不过，只要股票池变化，上面的 `eligible_rows` 就会随之变化，因此原本设置该列要做的检查仍然可以完成。
#
# **这次调用发布的是一个集合**：它在首次拟合前就记下将要生成的各套预测，形成一份有名称、不可更改的清单。拟合结束后，每个成员都必须存在且完整，这样后续比较才有明确的对象。


# %%
def catalog_labels(execution) -> int:
    # 中文说明
    # 从本次运行的目录条目中读取已发布的不重复标签数。
    """Number of distinct labels the execution published, read from its catalog rows."""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

# 不显示逐折计数：这个模型族的运行器不报告这些计数，显示两个零会让人误以为拟合失败。
# 显示文字：`{len(execution.runs)}` 次训练运行，覆盖 `{catalog_labels(execution)}` 个标签
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 套预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个标识都会根据输入重新推导，而注册表中已有匹配的条目，因此运行器直接返回已存储的结果，无需重新拟合。原样重跑本笔记本，只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请指定工作区来打开本案例。工作区使用自己的注册表并保存自己的产物，读取的标签和特征则与原案例相同：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["pca"]
# )
# requests = model_requests(study, configs, overrides={"device": "cpu"})
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-pca-v1")
# ```
#
# 要在自己的运行中调整因子数量，可以编辑 `case_studies/config/pca/pca.yaml`，也可以在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs.pca` 下声明 `n_factors`，仅为本案例覆盖预设。选择时要注意影响范围：所有声明使用 `pca` 的案例共用同一预设，因此编辑预设会改变所有这些案例的训练标识。无论采用哪种方式，结果都会登记为新条目，旧条目也会保留。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签占一行。**信息系数**衡量的是在某个验证日期，按模型预测值对股票排序与按股票随后实际取得的收益率排序之间的秩相关性。
#
# `ic_mean` **按折汇总，而非按日汇总**：先计算每折的平均 IC，再对这些均值取等权平均（见 `latent_factors/cv.py`，`registry/metrics.py` 说明了这一约定）。各折长度不同时，各折均值的平均值与合并所有日期后计算的日均值不同，本列给出前者。
#
# `ic_n_days` 表示有多少个验证日期能够算出有定义的相关系数，并据此判断哪些行可以相互比较。`auc_scored_against` 说明 AUC 列使用哪个标签评分：回归行本身没有类别，因此将其预测作为排序信号，以声明的配套方向标签为参照计算 AUC。于是，`fwd_ret_5d` 对照 `fwd_dir_5d` 评分，`fwd_ret_10d` 对照 `fwd_dir_10d` 评分。`fwd_ret_risk_adj_5d` 未声明配套标签，因此没有 AUC；此处的空值表示未计算，并非零。
#
# 核对已发布目录时，以拟合前规划的集合为准，而不只检查目录自身的行数。否则，即使某次运行少了一个成员，也只会输出一张较短的表，不会有其他提示。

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
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial PCA prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将其排在首位。如果子集运行未包含主标签，就按实际拟合的标签排序，无需考虑缺席的标签。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，覆盖 `{len(ordered_labels)}` 个标签
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select(
    "label",
    "task",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    "auc_scored_against",
)

# %% [markdown]
# <a id="three-decompositions-three-targets"></a>
#
# ### 三次分解，三个目标
#
# **这几行并非对同一次分解采用三种方式评分，本节原来的标题却是这样说的。** `prepare_panel_data` 用 `label_col` 填充收益率矩阵（见 `latent_factors/cv.py`），因此 PCA 分解的面板*就是*相应成员自身的标签：一行是五日前瞻收益率，下一行是十日前瞻收益率，第三行是经风险调整的五日收益率。三个不同的矩阵对应三次不同的分解。
#
# 它们使用的样本也不相同：下表的 `scored_dates` 列各行取值不同，因为十日前瞻窗口比五日前瞻窗口更早遇到数据截止边界，末尾几个决策日也随之无法评分。第 1 节已经说明各标签对应不同的数据行，原来的标题与此矛盾。
#
# 因此，三者共用的只有折划分和因子数量。每一行都是针对一个标签单独进行的分解，行间差异反映的是标签不同，不能理解为同一个模型面对三个目标时的表现差异。要做到旧标题所说的受控比较，就得在共同的已实现收益率面板上只拟合一次，再用三个目标分别评价同一套预测，那就是另一个笔记本的内容了。
#
# `ic_t` 是基于各折均值计算的 t 统计量，并非对日度序列计算的 Newey-West 统计量。注册表将经过 HAC 校正的版本另存为 `ic_t_hac`，用于统计推断的是后者。无论采用哪种统计量，在这里都只用于诊断，不作为选择规则：序列很短，多日收益率的窗口重叠使相邻日期的观测相互依赖，而且案例运行到本笔记本时，这些折已经被反复查看过。

# %% tags=["results"]
by_label = catalog.select(
    "label",
    "task",
    ic_mean=pl.col("ic_mean"),
    ic_t=pl.col("ic_t"),
    scored_dates=pl.col("ic_n_days"),
    # `ic_n_days` 统计的是汇总日度统计量 `ic_mean_daily` 所用的天数，并非用于行排序的 `ic_mean` 所依据的折数。因此，这一列用来确认一项统计量的可比性，而行的排名依据的是另一项统计量。保留这一列，是因为天数不同仍会使两行不可比；特别指出这一点，是因为两者衡量的并非同一件事：注册表对各折取平均得到 `ic_mean`，另行计算日度统计量，所以 `ic_n_days` 描述的是日度统计量，排序则使用折均值。若要查看按 `ic_mean_daily` 排列的结果，`PredictionCatalog` 就需要包含这一指标。
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max(),
).sort("ic_mean", descending=True)
by_label

# %% [markdown]
# <a id="three-decompositions-one-axis"></a>
#
# ### 三次分解，共用一条坐标轴
#
# 每个标签对应一根柱，所有柱共用一条坐标轴，主目标排在首位。柱高表示后续比较使用的指标。共用坐标轴可以直接读出差距，避免各子图分别调整刻度，使柱子都占满绘图区。共用坐标轴的*目的*是便于比较，并不意味着三者等价。上一节已经说明了为什么这并非对同一次分解采用三种方式评分。

# %%
panel = catalog.with_columns(
    rank=pl.col("label").replace_strict(
        {label: index for index, label in enumerate(ordered_labels)}, return_dtype=pl.Int32
    )
).sort("rank")
fig = go.Figure(
    go.Bar(
        x=panel.get_column("label").to_list(),
        y=panel.get_column("ic_mean").to_list(),
        marker_color=[
            COLORS["blue"] if label == primary else COLORS["slate"]
            for label in panel.get_column("label")
        ],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：平均 IC（验证集）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：标签（主目标在首位）
fig.update_xaxes(title_text="Label, primary target first")
# 显示文字：收益率因子给出的股票排序取决于所预测的前瞻收益率
fig.update_layout(
    title="What the return factors rank depends on which forward return is asked for",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 每根柱位于零线上方还是下方取决于数据表中的实际值，因此替代文本直接读取这些值，以免写死下一次运行未必会重现的图形特征。
sides = "; ".join(
    f"{row['label']} {'above' if row['ic_mean'] > 0 else 'below'} zero"
    for row in panel.select("label", "ic_mean").iter_rows(named=True)
)
# 显示文字：验证集平均信息系数柱状图。每个标签对应一根柱，共用一条坐标轴。主目标排在首位，用深藏青色表示，两个变体用石板灰色表示，虚线标出零值。根据数据表统计：`{sides}`。
show_plotly_with_alt(
    fig,
    "Bar chart of mean validation information coefficient, one bar per label on one axis, with the "
    "primary target in dark navy first and the two variants in slate, and a dashed zero line. "
    f"Counted from the frame: {sides}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意的几点
#
# **估计器相同，改变的只有目标，因此可以比较这些行，但它们的测量样本并不相同。** 各行共用折划分和因子数量。收益率面板各不相同，因为 `prepare_panel_data` 用每个成员自身的标签填充面板；评分日期也不同，因为十日前瞻窗口比五日前瞻窗口更早遇到数据截止边界。`fwd_ret_10d` 的构造方式相同，期限延长至两倍；`fwd_ret_risk_adj_5d` 则是 `fwd_ret_5d` 除以其自身离散程度的度量。因此，任意两行之间的差距都同时包含目标变化和样本变化的影响，这里无法区分两者。要区分，就得在相同的数据行上对两个目标分别评分，本笔记本没有这样做。这些差距可以用来比较实际拟合结果的高低，却不能用来衡量按离散程度缩放收益率的代价。
#
# **PCA 无法利用本案例关注的特征，而这正是使用它的目的。** 隐含波动率、波动率偏斜、期限结构和方差风险溢价都没有参与分解。解读这个模型族中的每个条件模型时，都应以 PCA 为对照：[`11b_ipca`](11b_ipca.ipynb) 唯一增加的是从特征到因子暴露的线性映射，因此两者的差距实际量出了以期权曲面为条件能带来多少增益，无需预先假定。
#
# **没有训练轮次的模型也有检查点，而且这个检查点有实际作用。** 注册表使用 `(training identity, checkpoint)` 作为预测集的键。即使同一模型族的不同成员分别发布一个、五个或十个检查点，也需要遵循同一套约定，无需制定三套。PCA 在零号检查点发布结果，因为分解是直接求解的：过程中没有读者可以选择停下来的中间状态，虚构一个中间状态就等于提供一个估计器本身并不具备的选项。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 则形成对照，它确实有可供停止的位置，也会发布相应的检查点。
#
# **相对于直接预测收益率，因子模型引入的是约束，并没有扩大模型容量。** 此前的监督模型为每个特征设置一个权重，每次用一个横截面来估计这些权重。因子模型假设横截面的变动由少数几种共同变动与噪声构成，因此能用多得多的数据估计少得多的参数。这就是采用这个模型族的全部理由，也是它的局限：如果约束本身不成立，问题就不只是限制过严，而是整个横截面会同时受到错误约束。
#
# **以上步骤均不做选择。** IC 衡量的是预测能否正确地给股票排序，无法说明依据这些预测交易的策略在计入成本和换手影响后能否盈利。正因如此，每个标签的预测集都保留在已发布的集合中。模型选择在 [`14_backtest`](14_backtest.ipynb) 中进行，依据是验证集回测的夏普比率。
#
# **已知局限。** 验证只有两折，其中一折使用 2020 年的数据验证，而这一年股票的横截面联动方式与样本中的其他年份都不同。这对因子模型的影响比对监督模型更直接，因为因子模型估计的正是这种联动。因子数量是预先声明的，并未经过筛选；这里也没有检验其他因子数量能否更好地给股票横截面排序，因为这需要搜索，而本笔记本的设计正是为了避免按验证集 IC 进行搜索。此处的 IC 未针对多日收益率窗口重叠所造成的序列相关性作调整，因此只用于诊断排序表现，不能作为统计检验。PCA 还要求每只股票在整个训练窗口内始终对应同一只股票。本案例通过 `persistent_entities` 声明了这一条件，而成分股大幅更替的股票池无法满足它。
#
# **下一步**：[`11b_ipca`](11b_ipca.ipynb) 保留了因子暴露乘以因子收益率的结构，并将因子暴露表示为每只股票自身期权曲面特征的线性函数。因此，两个笔记本的差别仅在于这一个映射。
