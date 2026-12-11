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
# <a id="option-analytics-pricing-the-cross-section-instead-of-describing-it"></a>
#
# # 期权分析：从描述股票横截面到为其定价
#
# 前三个笔记本采用同一套步骤：估计因子敞口，估计因子收益率，再将两者相乘。[`11a_pca`](11a_pca.ipynb) 从收益率面板中估计敞口，[`11b_ipca`](11b_ipca.ipynb) 将敞口表示为股票特征的线性函数，[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 则用神经网络表示这个函数。三者回答的都是同一个问题：*横截面上的股票如何联动*。
#
# **随机贴现因子要回答的是另一个问题，答案也不是因子结构。** 它要找的是这样一个随机变量：用它乘以每项资产的收益率，就能为所有资产正确定价。无套利条件要求这样的变量必须存在。直接估计这个变量，事后就没有可供预测模型使用的因子收益率历史序列。因此，前面的两阶段结构在这里并非得到简化，而是根本不存在。
#
# **这个模型采用对抗训练，因此训练轮次的安排与同族模型不同。** 一个网络给出贴现因子，另一个网络构造第一个网络定价误差最大的投资组合。两个网络交替训练：贴现因子针对当前的对手改进，对手再针对当前的贴现因子改进。因此，配置分别指定三个阶段的训练轮数，而不是只设一个 `n_epochs`。发布的检查点编号将两个不同阶段的轮次合并到同一条轴上，第 1 节会说明具体做法。
#
# **它也是这个模型族中唯一读取横截面以外信息的模型。** 适配器只为 `sdf` 解析宏观数据面板，因此，贴现因子所依据的状态变量既包含各只股票自身的期权曲面，也包含宏观环境信息。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明随机贴现因子方法估计的是什么，以及它为什么不属于因子模型。
# - 解释训练的对抗性体现在哪里，以及预先指定的三项训练轮数各起什么作用。
# - 读懂将两个训练阶段合并到同一条轴上的检查点列：无条件阶段直接发布该阶段的轮次，条件阶段发布的编号则等于无条件阶段的总轮数加上条件阶段的轮次。
# - 说明为什么库会根据验证集选出若干状态，随后却将其舍弃、不予发布，以及一旦其中一个状态进入候选集合会出现什么问题。
#
# **书中参考**：第 14 章第 14.6 节（随机贴现因子与 Chen、Pelger 和 Zhu，2021 提出的对抗估计量）。第 6 章第 6.7 节（搜索记录与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前向滚动验证的各折。[`11_latent_factors`](11_latent_factors.ipynb) 介绍了这个模型族，并说明各笔记本分别发布五个成员中的哪一个。
#
# **写入内容**：每个标签对应一次训练运行，每个标签与检查点的组合对应一份完整的验证集预测结果。这些内容写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，归入以本模型命名的候选集合。这个模型族分布在五个笔记本中，因此各笔记本分别发布自己的候选集合，不共用同一个集合。[`13_model_analysis`](13_model_analysis.ipynb) 将它们与其他模型族比较，[`14_backtest`](14_backtest.ipynb) 根据验证集回测的夏普比率进行筛选。**筛选在回测环节进行，不在本笔记本进行。**

# %%
# 中文说明
# 在前向滚动验证的各折上拟合期权分析中预先声明的 SDF 候选集合。
"""Fit the declared option-analytics SDF population on the walk-forward folds."""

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
DEVICE: str = ""

MODEL_NAME = "sdf"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11d_stochastic_discount_factor",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置规定了什么
#
# 凡是在训练菜单中声明了 `latent_factors:` 的标签，都会参与拟合。下面的单元格直接读取这些标签；如果在这里写死数量，一旦第六个标签也声明使用这个模型族，数字就会过时。这里需要说明的是标签名称的含义：`fwd_ret_5d` 是股票在决策日之后五个交易日内的总收益率，`fwd_ret_10d` 是之后十个交易日内的总收益率，`fwd_ret_risk_adj_5d` 则是五日收益率除以衡量其自身离散程度的指标。只声明使用线性模型和梯度提升模型的 `fwd_dir_*` 分类标签原本就不在拟合范围内，并非中途被剔除。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# <a id="three-budgets-and-one-checkpoint-axis-across-two-phases"></a>
#
# ### 三项训练轮数，两个阶段共用一条检查点轴
#
# `case_studies/config/sdf/sdf.yaml` 声明了 `n_epochs_unc: 256`、`n_epochs_moment: 64` 和 `n_epochs_cond: 1024`。训练分阶段进行：无条件阶段针对整个横截面拟合贴现因子，矩条件阶段拟合对手网络，条件阶段则利用可用的状态变量重新拟合贴现因子。`checkpoint_epochs: [256, 512, 768, 1024]` 在**每个阶段内**分别应用。
#
# 发布时，两个阶段的检查点共用一套整数编号，因此库在给条件阶段的检查点编号时，会加上无条件阶段的总轮数：条件阶段的第 *e* 轮发布为 `256 + e`。无条件阶段总共只有 256 轮，因此恰好只有一个预定的检查点落在这一阶段。
#
# **每次拟合时，库还会保留四个不以轮次标识的状态，这些状态都不会发布。** 在两个阶段中，库都会记录验证损失最低的状态和验证集夏普比率最高的状态。同一套编号规则将这些状态映射到零和负整数，使两个训练阶段能共用一条轴。但决定登记哪些检查点的计划只依据实际训练轮次，因此这四个状态算出后便被舍弃。第 5 节会说明为什么应该舍弃它们，以及将它们并入同一条轴后为何仍容易误判。
#
# `config/setup.yaml` 在 `modeling.latent_factors.model_kwargs.sdf` 下再次声明了 `checkpoint_epochs`，同时还声明了 `beta_checkpoint_epochs` 和 `beta_default_checkpoint`。后两项控制一个独立的输出头，由它将拟合出的贴现因子转换为个股信号。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 会缩小拟合范围，缩小范围后的运行所声明的成员与标准候选集合不同。候选集合一经写入便不可更改，因此这样的运行必须以自己的名称发布。否则，在新工作区中，它会以标准集合的名称登记一份不完整的快照；如果完整集合已经存在，注册表就会拒绝登记。
#
# 比较时，以本模型自己声明的条目为准，而不是与整个 `latent_factors` 目录比较。这个模型族分布在五个笔记本中，每个笔记本发布一个模型，因此完整目录的条目数是本笔记本发布条目数的五倍。若与完整目录比较，每次标准运行都会被误报为缩小了范围。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="the-device-and-the-one-input-that-comes-from-outside-the-cross-section"></a>
#
# ### 训练设备，以及唯一来自横截面以外的输入
#
# `config/setup.yaml` 指定潜在因子模型族使用 CUDA。之所以明确指定，是因为设备参与计算哈希，而不只是作为溯源信息另行记录。如果不指定，库就会使用机器上碰巧可用的设备，训练标识也就取决于主机。[`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 将这一设置覆盖为 `cpu`，因为它们的运行器根本不接受设备参数。本笔记本使用的是在指定设备上训练的 torch 模型，因此不传入覆盖值。
#
# 适配器解析请求时，会为 `sdf` 解析宏观数据面板，对其他所有潜在因子模型则拒绝接受这一面板。宏观数据与股票特征一同计入请求的哈希值，因此，宏观面板不同的运行具有不同的训练标识，不能当作同一模型仅仅换了略有差异的输入。
#
# 没有显卡的机器无法使用指定的设备，库也不会自动替换设备。若声明使用 CUDA 但 CUDA 不可用，潜在因子运行时会抛出异常，而不会回退到 CPU，因为静默回退会改变实际拟合的结果。`DEVICE` 指明此类运行实际用于拟合的设备。它与 `POPULATION_NAME` 配合使用，因为该设备是训练标识的一部分：运行会生成一组不同的成员，必须以自己的名称发布，不能写入原声明对应的候选集合。

# %%
overrides: dict = {"device": DEVICE} if DEVICE else {}
# 显示文字：训练设备：`{DEVICE or 'the family declaration in config/setup.yaml (cuda)'}`
print(f"training device: {DEVICE or 'the family declaration in config/setup.yaml (cuda)'}")
# 显示文字：宏观背景数据：由适配器为 sdf 解析，并计入请求的哈希值
print("macro context: resolved by the adapter for sdf, and hashed into the request")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据对应起来
#
# 训练菜单中的一个条目指定估计量、因子数量和三个阶段各自的训练轮数。它没有说明当前有哪些特征列、前向滚动验证的各折如何划分，也没有说明哪些股票代码与日期的组合同时具有收益率和标签。**制定计划**时，无须拟合任何模型，就能确定这些信息，以及每次训练和每组预测的标识。需要检查四项内容：
#
# - **各行的 `feature_count` 和 `eligible_rows` 应分别一致。** 如果某一行不同，说明该标签的测量样本与相邻行不同。*不同标签之间*会有差异，因为接近样本末尾时，十日远期窗口比五日窗口更早缺少足够的后续数据。
# - **各行的 `folds` 均相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 确定的前向滚动验证折数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的起止范围**，样本末尾单独留出的 2021 年数据全部在此范围之外。
# - **`checkpoints` 的值大于 `checkpoint_epochs` 声明的条目数（四个）**，因为两个训练阶段都使用同一份列表，而条件阶段的轮次在发布时还要加上无条件阶段的总轮数。请在这里直接读取检查点数量，不要根据配置推断。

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
# 从计划中也能看出候选集合是否缺少成员。即使一次运行拟合的标签少于菜单中声明的标签，它仍会输出 IC 表并登记相应条目，却不会主动提示缺了哪些标签。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded SDF menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置组合
print(f"{len(requested_pairs)} label-configuration pairs")
# 显示文字：`{len(plan.expected_training_hashes)}` 个训练标识
print(f"{len(plan.expected_training_hashes)} training identities")
# 显示文字：`{len(plan.expected_prediction_hashes)}` 组验证集预测结果
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选集合
#
# `run_model_population` 执行计划中的每个请求。对每个请求，它逐折执行以下步骤：
#
# 1. 在训练窗口上，针对一组固定的工具变量拟合贴现因子网络，即无条件阶段。
# 2. 拟合对手网络，寻找当前贴现因子定价误差最大的投资组合，即矩条件阶段。
# 3. 针对这个对手，利用可用的状态变量和宏观数据面板重新拟合贴现因子，即条件阶段，并在计划指定的每个轮次记录状态。
# 4. 拟合一个独立的输出头，将拟合出的贴现因子映射为个股信号，再将这个输出头应用于验证窗口中的股票特征。
#
# 正是第 4 步使这里的输出能够与其他四个笔记本的输出比较。贴现因子本身是投资组合权重，并不预测收益率；输出头将其转换为一个数值，按这个数值对股票排序，就能与按远期收益率得到的排序比较。这项转换是在估计量之上额外作出的建模选择，也是 SDF 和 PCA 的结果能够列在同一张表中的原因。
#
# **本笔记本传入的是计划，而非已解析的请求。对于这个模型族，这一选择会影响计划表能展示哪些内容，但不会改变拟合顺序。** 线性模型、提升模型和 TabM 的适配器各自提供批量运行器，可以为多个配置准备一组共用的折。潜在因子适配器没有批量运行器，因此无论采用哪种方式，每个请求都单独拟合。即使有批量运行器，这里也没有可共用的数据：本笔记本针对三个标签发布同一个模型，而每个标签对应的样本行都不同。传入计划的代价是无法展示 `eligible_entities`，因为计算它需要取得符合条件的键。只要股票池变化，上面的 `eligible_rows` 也会随之变化，因此仍能完成原本要靠那一列进行的检查。
#
# **这个调用发布的是一个候选集合**：它是一份有名称、不可更改的清单，在首次拟合前就记下将要生成的各组预测结果。运行结束后，每个成员都必须存在且完整，这样后续比较才有明确的范围。


# %%
def catalog_labels(execution) -> int:
    # 中文说明
    # 从本次运行的目录条目中读取已发布的不同标签数。
    """Number of distinct labels the execution published, read from its catalog rows."""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

# 不显示逐折计数：这个模型族的运行器不报告这些计数，显示两个零会让人误以为拟合失败。
# 显示文字：`{len(execution.runs)}` 次训练运行，涵盖 `{catalog_labels(execution)}` 个标签
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
# 显示文字：候选集合 `{population.name}`：`{len(population.members)}` 组预测结果
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个标识都会根据输入重新推导，注册表中已经有了匹配的条目，运行器便直接返回已存储的结果，无须重新拟合。因此，原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请指定一个工作区来打开本案例。该工作区有自己的注册表和产物，读取的仍是同样的标签和特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sdf"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sdf-v1")
# ```
#
# 要更改自己这次运行中各阶段的训练轮数或检查点安排，可以编辑 `case_studies/config/sdf/sdf.yaml`，也可以在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs.sdf` 下声明相应的值，仅为本案例覆盖预设值。本案例已经用后一种方式覆盖了 `checkpoint_epochs`。选择时要注意作用范围：所有声明使用 `sdf` 的案例都共用同一套预设，因此编辑预设会改变所有这些案例的训练标识。无论采用哪种方式，结果都会在原有条目旁登记为新条目，旧条目会保留。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每个标签与检查点的组合占一行。**信息系数**衡量的是在某个验证日期，按模型预测对股票的排序与按随后实际取得的收益率对股票的排序之间的秩相关性。
#
# `ic_mean` **按折而非按日**汇总信息系数：先计算每一折的平均 IC，再对各折的均值取等权平均（见 `latent_factors/cv.py`，`registry/metrics.py` 中说明了这一约定）。当各折长度不同时，各折均值的平均数与合并所有日期后计算的日均值不同，这一列给出的是前者。
#
# `ic_n_days` 是能够算出有效相关系数的验证日期数，决定了哪些行可以相互比较。`auc_scored_against` 给出计算 AUC 所用的参照标签：回归任务本身没有类别，因此把回归预测作为排序信号，对照配置中与之配对的方向标签评分。`fwd_ret_5d` 对照 `fwd_dir_5d` 评分，`fwd_ret_10d` 对照 `fwd_dir_10d` 评分。`fwd_ret_risk_adj_5d` 没有声明配对标签，因此也没有 AUC；此处的空值表示未计算，不是零。
#
# 发布的每个 `checkpoint_value` 都必须是正整数轮次编号，只要有一个不符合条件，下面的单元格就会拒绝接受该目录。根据验证集选出的四个状态用零和负整数编号，因此，这里出现非正值就意味着其中一个状态已进入注册表。随后，它就会与未经该验证集筛选的轮次竞争，先比验证集 IC，再比验证集夏普比率。
#
# **这项防护检查的是当前候选集合必须满足的条件，不能用来判定检查点属于哪种类型。** 它在这里可靠，仅仅是因为这个目录只包含一个模型族，而该族计划发布的轮次按设计都是正整数。第 5 节明确指出，凡是候选集合跨越多个模型族，就不能使用同一个判断表达式。原因和它在这里适用的原因相同：零对不同估计量有不同含义。
#
# 核验已发布的目录时，参照的是拟合前计划的候选集合，而不是目录自身的行数。否则，运行中即使丢失一个成员，也只会输出一张更短的表，没有任何其他提示。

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

if catalog.filter(pl.col("checkpoint_value") <= 0).height:
    raise RuntimeError("a validation-chosen SDF state reached the published population")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial SDF prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在首位。如果只拟合部分标签且其中没有主标签，就按实际拟合的标签排序，不使用缺席的标签。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，涵盖 `{len(ordered_labels)}` 个标签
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
# <a id="where-the-schedule-went"></a>
#
# ### 各检查点的表现如何变化
#
# 每个标签对应一条线，横轴为发布的训练轮次编号。上表中的 `ic_t` 是根据每日 IC 序列计算的 Newey-West HAC 统计量。它用于诊断，不能作为筛选规则，因为序列较短，多日收益率的计算窗口重叠，使相邻日期的观测值相互依赖，而且案例运行到本笔记本时，各验证折已经被反复查看。共用坐标轴可以直接看出各标签之间的差距，避免每个子图各自缩放、让曲线占满画面。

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
# 显示文字：平均 IC（验证集）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：发布的检查点（先为无条件阶段轮次，随后为 256 + 条件阶段轮次）
fig.update_xaxes(title_text="Published checkpoint (unconditional epochs, then 256 + conditional)")
# 显示文字：对抗拟合没有唯一稳定的停止点
fig.update_layout(
    title="An adversarial fit does not settle onto one stopping point",
    height=460,
    width=880,
    margin=dict(t=90),
)
# 每条线的取值范围由当前数据表决定，因此替代文本直接统计这个范围，不预设下次运行未必能再现的曲线形状。
spans = "; ".join(
    f"{row['label']} spans {row['lo']:+.4f} to {row['hi']:+.4f}"
    for row in catalog.group_by("label")
    .agg(lo=pl.col("ic_mean").min(), hi=pl.col("ic_mean").max())
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示验证集平均信息系数随已发布检查点编号的变化。每个标签对应一条线，共用同一坐标轴。主目标用深藏蓝色表示，两个变体用浅蓝灰色表示，零线为虚线。根据数据表统计：`{spans}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against the published checkpoint number, "
    "one line per label on one axis, the primary target in dark navy "
    f"and the two variants in light slate, with a dashed zero line. Counted from the frame: {spans}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意的问题
#
# **本笔记本是这个模型族中唯一不估计因子结构的笔记本**，因此在 [`13_model_analysis`](13_model_analysis.ipynb) 中，不能像比较其他成员那样比较它与其他成员的结果。PCA、IPCA 和条件自编码器之间的区别仅在于一个映射。这里连估计对象都不同，而且从估计量到 IC 之间还多了一项建模选择，即用输出头将贴现因子转换为个股信号。
#
# **库根据验证集选出的四个状态被排除在候选集合之外，这一点至关重要。** 如果一个条目本身就定义为“验证集夏普比率最高的轮次”，再让它参加按验证集夏普比率评判的竞争，它按定义就会胜出。它的获胜分数是多次尝试中的最大值，却被当作单次结果报告。如果它胜出，随后就会在仅查看一次的留出集上重跑该配置。登记计划只依据实际训练轮次，因此不会出现这种情况。第 3 节的防护检查会核实这一条件，一旦不满足就拒绝接受目录。
#
# **把这些状态并入同一条轴仍有陷阱，不能仅凭 `checkpoint_value` 的正负来判断检查点类型。** 用一个整数为两个训练阶段编号后，其中一个根据验证集选出的状态会被标为 `0`，而 IPCA 也用同一个值正常标记其唯一一次拟合。用 `< 0` 筛除条目，会留下四个状态中最危险的一个；用 `<= 0` 筛除条目，又会丢掉同族另一模型唯一的检查点。凡是需要识别检查点类型，都应读取库中定义的具名常量，绝不能靠数值运算判断。
#
# **对抗目标没有唯一的停止点可找。** 两个网络在相互对抗中改进，因此一个网络进入平台期，并不意味着整个系统也进入了平台期。按轮次绘制的图就能体现这一点：不同检查点的表现起伏不定，是这类估计量的特性，不能据此断定拟合失败。这也解释了库为什么会提供验证表现最佳的状态，以及为什么在使用这些状态时必须认真对待上文的限制。
#
# **宏观面板是这个模型族唯一的外部信息来源，其数据会计入哈希值。** 这里的其他模型都只读取来自股票横截面自身的序列。如果重建宏观面板，本模型的训练标识就会改变，另外四个同族模型的训练标识则保持不变。在断定 SDF 相对于其他模型发生漂移之前，需要了解这一点。
#
# **已知局限。** 一共只有两折，其中一折在 2020 年验证。那一年，横截面上股票的联动方式与样本中其他任何年份都不同，这对定价核估计量的影响至少不亚于对因子模型的影响。因子数量、三个阶段的训练轮数和网络结构均为预先指定，本笔记本没有检验其他设置能否更好地对横截面上的股票排序。这样的检验需要搜索，而本笔记本的设计正是为了避免根据验证集 IC 搜索配置。IC 本身没有针对多日收益窗口重叠造成的序列相关性作调整，因此只能用来诊断排序效果，不能用作统计检验。对抗训练具有随机性，两个网络在不同运行中的相对强弱可能对调，因此即使复现同一训练标识，结果也未必能复现到小数点后第三位。整套流程也不判断是否收敛：拟合达到预定轮数就停止，因此从发布方式上看，尚未稳定的运行与已经稳定的运行完全一样。
#
# **下一步**：[`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 回到 [`11c`](11c_conditional_autoencoder.ipynb) 的自编码器，将这个模型族此前所有模型都未获准使用的一项信息加入目标函数：远期收益率本身。
