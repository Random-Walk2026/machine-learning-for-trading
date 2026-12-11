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
# <a id="option-analytics-letting-a-network-decide-what-the-exposures-depend-on"></a>
#
# # 期权分析：让神经网络决定因子敞口如何取决于股票特征
#
# [`11a_pca`](11a_pca.ipynb) 仅用收益率面板估计敞口。[`11b_ipca`](11b_ipca.ipynb) 将每只股票的敞口表示为其自身特征的线性函数，期权曲面信息由此首次进入模型。条件自编码器完整保留了后一种结构：敞口乘以因子收益率，而敞口是特征的函数。它只把线性映射换成了神经网络。
#
# **因此，本笔记本与 `11b_ipca` 的全部区别，就在于一个映射的函数形式。** 在 IPCA 中，一只股票对因子 *k* 的载荷是其各项特征按固定权重求得的加权和。在条件自编码器中，载荷由网络根据这些特征输出，关系可以是非线性的。例如，载荷可以随隐含波动率上升，到某一点后又下降。条件自编码器能表示这种关系，IPCA 则不能。其余各项，包括因子、折划分、标签和预测的构造方式，都保持不变。
#
# **模型通过重构而非预测来拟合，但两者的差别比这句话通常暗示的要小。** 模型重构的是标签面板：运行器用为该成员配置的标签列填充收益率矩阵，因此目标函数要重构的就是该成员自己的标签。主标签是 `fwd_ret_5d`，第 4 节表中另外两行的标签分别是 `fwd_ret_10d` 和 `fwd_ret_risk_adj_5d`。无论使用哪个标签，随后评估该成员的 IC 时，用的都是同一列。因此，目标函数已经用到了预测目标，相比完全不接触目标的情形，得到正 IC 就没那么出人意料。
#
# 重构与预测的区别仍在于用的是*哪些*收益率，以及*怎样*使用它们。拟合时，模型同时看到训练窗口的远期收益率和相应日期的特征，并将两者压缩为少数几个因子。需要模型随后给股票排序的那些日期，拟合时从未出现过。下文第 4 步预测时，把固定的因子平均收益率应用于验证日当天的敞口。这是一种外推，目标函数从未、也不可能针对这种外推进行优化。因此，下文的 IC 考察的是，对一个窗口的横截面所作的简洁描述，能否迁移到下一个窗口。这确实值得检验，只是事先看来成功的可能性不大。书中*第 14 章*第 14.5 节解释了原因：横截面上各股票共同变动的方向，正是它们面临*风险*的方向，而风险因子未必是收益因子。
#
# **这是该模型族中第一个真正需要决定何时停止训练的成员。** PCA 和 IPCA 都是直接求解的，每一折得到一个解。条件自编码器则需要训练，因此 `config/cae/cae.yaml` 声明了 `n_epochs: 50` 和 `checkpoint_interval: 5`，每个标签在拟合过程中会发布十个预测集，而非一个。读者确实可以选择不同的检查点，因此下表的训练轮次列有十个不同的值。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明与 IPCA 相比，条件自编码器改变了什么，又保留了什么。
# - 解释为什么即使用同一标签列衡量，重构一个窗口也不等于预测下一个窗口，以及据此对 IC 可以有什么预期。
# - 将检查点安排理解为估计器本身的一项属性，而非调参手段。
# - 说明为什么某一训练轮次即使取得了最高的验证 IC，也不会因此被选中。
#
# **书中参考章节**：第 14 章第 14.4 节（条件自编码器）和第 14.5 节（重构目标能保证什么、不能保证什么）。第 6 章第 6.7 节（搜索统计与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置准备**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前推验证的折划分，[`11_latent_factors`](11_latent_factors.ipynb) 介绍了这个模型族，[`11b_ipca`](11b_ipca.ipynb) 给出了本笔记本所推广的映射的线性版本。
#
# **写入内容**：每个标签产生一条训练运行记录和十个完整的验证预测集，每个检查点对应一个预测集。结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，归入以该模型命名的集合。这个模型族分布在五个笔记本中，因此各笔记本分别发布自己的集合，而不共用一个集合。[`13_model_analysis`](13_model_analysis.ipynb) 将它们与其他模型族比较，[`14_backtest`](14_backtest.ipynb) 根据验证期回测的夏普比率进行选择。**选择在回测阶段进行，不在这里进行。**

# %%
# 中文说明
# 在前推验证的各折上，拟合期权分析中已声明的条件自编码器集合。
"""Fit the declared option-analytics conditional-autoencoder population on the walk-forward folds."""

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

MODEL_NAME = "cae"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11c_conditional_autoencoder",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 使用哪些标签，配置如何规定
#
# 凡是在训练菜单中声明了 `latent_factors:` 的标签，都会参与拟合。下方单元格直接读取这些标签。若在正文里写死数量，一旦第六个标签声明使用这个模型族，数字就会过时。这里需要解释的是名称的含义：`fwd_ret_5d` 是股票在决策日后五个交易日的总收益率，`fwd_ret_10d` 是随后十个交易日的总收益率，`fwd_ret_risk_adj_5d` 是五日收益率除以衡量其自身离散程度的指标。只声明了线性模型和梯度提升模型的 `fwd_dir_*` 分类标签本来就不在这里的拟合范围内，并非中途被剔除。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/cae/cae.yaml` 声明了三个值。`n_factors` 是瓶颈层宽度，决定网络可以用多少种共同变动来描述横截面。`n_epochs` 是训练的总轮数，`checkpoint_interval` 是每隔多少轮暂停并发布结果。两者合起来规定，从第 5 轮到第 50 轮，每隔五轮发布一次。
#
# 正是这个间隔使本笔记本的表格比 [`11a_pca`](11a_pca.ipynb) 的表格行数更多。每个标签有十个检查点，表示在十个时点观察同一次训练，而不是要在这里从十个模型中选一个。所有检查点的结果都会发布，这样 [`14_backtest`](14_backtest.ipynb) 就能在自己的遍历评估中纳入全部检查点，无须沿用根据 IC 作出的选择。
#
# 案例研究可以在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs` 下覆盖上述任一设置，凡有指定值，均以该值为准。本案例只为 `ipca` 和 `sdf` 声明了配置项，因此条件自编码器使用预设值。缩减规模的运行还可以通过 `PREVIEW_REDUCTIONS` 再次覆盖这些值，缩减设置会成为预览运行标识的一部分。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 可以缩小拟合范围，此时运行所声明的成员集合就与标准集合不同。集合一经写入便不可更改，因此这种运行必须以自己的名称发布。否则，在新工作区中，不完整的快照会被登记在标准名称下；若完整集合已经存在，注册表就会拒绝登记。
#
# 核对时，参照的是本模型自己声明的各行，而非整个 `latent_factors` 目录。这个模型族分布在五个笔记本中，每个笔记本发布一个模型，因此完整目录的条目数是本笔记本发布数的五倍。若以完整目录为参照，每次标准运行都会被误报为缩减了范围。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs-and-why-the-familys-declaration-is-the-right-one-here"></a>
#
# ### 模型在哪种设备上运行，为什么这里应沿用模型族的设备声明
#
# `config/setup.yaml` 声明潜在因子模型族在 CUDA 上运行。之所以需要这项声明，是因为设备参与计算哈希的生成，并非只作为来源信息另行记录。如果没有声明设备，库就会使用机器上碰巧可用的设备，训练标识也就取决于主机。
#
# [`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 将设备覆盖为 `cpu`，因为它们的运行器使用 numpy 和 scipy，根本不接受设备参数。这里使用的是 torch 模型，训练确实在声明的设备上进行，因此直接沿用模型族的值，不传入覆盖设置。在没有 CUDA 的机器上改用其他设备，执行的计算就不同，结果必须以单独的名称发布。这正是设备声明的预期作用。
#
# 没有显卡的机器无法使用声明的设备，库也不会自行替换：如果声明了 CUDA 但 CUDA 不可用，潜在因子运行时就会抛出异常，而不会回退到 CPU，因为静默回退会改变实际拟合的结果。`DEVICE` 指定这种运行实际用于拟合的设备。它与 `POPULATION_NAME` 配合使用，因为指定的设备是训练标识的一部分：这次运行计算的是另一组成员，必须以自己的名称发布，不能写入原声明所描述的集合。

# %%
overrides: dict = {"device": DEVICE} if DEVICE else {}
# 显示文字：训练设备：`{DEVICE or 'the family declaration in config/setup.yaml (cuda)'}`
print(f"training device: {DEVICE or 'the family declaration in config/setup.yaml (cuda)'}")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据对应起来
#
# 一个菜单项指定估计器、因子数量和训练轮次安排。它没有指明当前有哪些特征列、前推验证各折的边界在哪里，也没有指明哪些股票代码与日期的组合同时具备收益率和标签。**规划**阶段无须拟合模型，就能确定这些信息，并据此得出每次训练和预测的标识。需要检查四项内容：
#
# - **各行的 `feature_count` 和 `eligible_rows` 应分别一致。** 如果某行不同，说明该行标签的评估样本与相邻行不同。*不同标签之间*的取值会有差异，因为越接近样本末尾，十日远期窗口会比五日窗口更早失去完整的数据覆盖。
# - **所有行的 `folds` 都相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 确定的前推验证划分数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的范围**，其中不包含样本末尾留作留出集的 2021 年数据。
# - **`checkpoints` 为 10**，与配置声明的检查点安排一致。这个值取自计划，并非事先假定。
#
# `feature_count` 在这里的含义与 [`11a_pca`](11a_pca.ipynb) 中不同。在那里，它统计的是分解过程根本没有用到的列。这里的每一列都是生成敞口的网络的输入，因此该值就是本笔记本所推广的映射的输入宽度。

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
# 查看计划还能发现集合是否缺少成员。即使实际拟合的标签少于菜单声明的数量，运行仍会输出 IC 表并登记相应的行，却不会主动指出缺了哪些标签。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded conditional-autoencoder menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置组合
print(f"{len(requested_pairs)} label-configuration pairs")
# 显示文字：`{len(plan.expected_training_hashes)}` 个训练标识
print(f"{len(plan.expected_training_hashes)} training identities")
# 显示文字：`{len(plan.expected_prediction_hashes)}` 个验证预测集
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合集合中的模型
#
# `run_model_population` 执行计划中的每个请求。对于每个请求，它遍历各折，并在每一折中执行以下步骤：
#
# 1. 将该折训练窗口内每只股票的特征输入网络，由网络为每只股票输出 `n_factors` 个敞口。
# 2. 求解因子收益率，使其与这些敞口相乘后，能尽可能准确地重构该成员自身标签列在这个窗口内的取值。第 4 节随后也用这一列评分。
# 3. 将重构误差反向传播到网络，重复训练至声明的轮数，并按检查点安排发布结果。
# 4. 对每个验证日，用拟合好的网络根据当日特征生成敞口，再将训练窗口的因子平均收益率应用于这些敞口，得到预测。
#
# 以特征为条件能否带来好处，要看第 4 步。训练结束后，网络已固定，但输入的是验证日当天的特征。因此，如果一只股票的期权曲面在拟合与预测之间发生变化，无须重新拟合，它的敞口就会随之变化。[`11a_pca`](11a_pca.ipynb) 不具备、也无法获得这一性质。
#
# **本笔记本传入计划，而非解析后的请求。对于这个模型族，这会影响计划表能显示什么，却不会改变拟合顺序。** 线性模型、提升模型和 TabM 的适配器都提供批量运行器，可为多个配置准备一套共用的折划分。潜在因子适配器没有批量运行器，因此无论采用哪条路径，各请求都单独拟合。无论如何，这里本来也没有可共享的数据：本笔记本针对三个标签发布同一种模型，而每个标签对应的数据行都不同。传入计划的代价是无法显示 `eligible_entities`，因为它需要用到符合条件的记录键。上面的 `eligible_rows` 会随股票范围的变化而变化，因此仍能完成原先设置该列所要做的检查。
#
# **这次调用发布的是一个集合**：首次拟合之前，就将要生成的各个预测集记入一份有名称、不可更改的清单。运行结束后，每个成员都必须存在且完整，下游比较才有明确的对象。


# %%
def catalog_labels(execution) -> int:
    # 中文说明
    # 从本次运行的目录记录中读取其发布的不同标签数。
    """Number of distinct labels the execution published, read from its catalog rows."""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

# 不显示分折计数：该模型族的运行器不报告这些计数，显示两个零会让人误以为拟合失败。
# 显示文字：`{len(execution.runs)}` 次训练运行，涵盖 `{catalog_labels(execution)}` 个标签
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个标识都会根据输入重新推导，而注册表中已存在匹配的行，运行器便直接返回存储的结果，无须重新拟合。因此，原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请在自己的工作区中打开本研究。该工作区保存自己的注册表和产物，并读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["cae"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-cae-v1")
# ```
#
# 要为自己的运行更改瓶颈层宽度或训练轮次安排，可以编辑 `case_studies/config/cae/cae.yaml`，也可以在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs.cae` 下声明相应的值，仅覆盖本案例研究的预设值。请选择与你希望影响的范围相符的方式：所有声明使用 `cae` 的案例研究都共用这个预设，修改它会改变所有这些案例的训练标识。无论采用哪种方式，结果都会作为新行与旧行并存，不会覆盖旧行。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签与检查点的组合对应一行。**信息系数**是同一验证日的两种股票排名之间的秩相关系数：一种按模型预测值排序，另一种按股票随后实际取得的收益率排序。
#
# `ic_mean` **按折汇总，而非按日汇总**：先算出每一折自己的平均 IC，再对各折均值取等权平均（计算见 `latent_factors/cv.py`，这一约定见 `registry/metrics.py`）。各折长度不同时，按折等权得到的均值与汇集所有日期后得到的日均值不同，本列报告的是前者。
#
# `ic_n_days` 是能够算出有效相关系数的验证日数量，它决定哪些行可以相互比较。`auc_scored_against` 指明 AUC 列的评分依据：回归任务本身没有类别，因此将其预测作为排序信号，对照已声明的配套方向标签评分。`fwd_ret_5d` 对照 `fwd_dir_5d` 评分，`fwd_ret_10d` 对照 `fwd_dir_10d` 评分。`fwd_ret_risk_adj_5d` 没有声明配套标签，因此没有 AUC；此处的空值表示未计算，并非零。
#
# 核验已发布的目录时，依据的是拟合前规划的集合，而非目录自身的行数。否则，如果运行遗漏了某个成员，输出只会是一张行数较少的表，不会有其他提示。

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
    raise RuntimeError(
        "a partial conditional-autoencoder prediction set cannot pass to backtesting"
    )
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在首位。如果一次运行只拟合了部分标签且未包含主标签，就按实际拟合的标签排序，不以缺席的标签为依据。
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
# <a id="where-each-labels-schedule-reached-its-highest-ic"></a>
#
# ### 各标签在哪一轮取得最高 IC
#
# 每个标签有十个检查点，逐行读表并不方便，因此这里只列出每个标签取得最高验证 IC 的训练轮次。另列两项指标，以免过度解读这个最高值。`epochs_above_zero` 统计十个检查点中有多少个的 IC 为正，据此可以区分始终偏弱的模型与仅有一次越过零线的模型。`ic_t` 是根据各折均值计算的 t 统计量，并非根据日度序列计算的 Newey-West 统计量。注册表将后者单独保存为 `ic_t_hac`，统计推断用的是后者。无论如何，`ic_t` 只用于诊断，不用于选择：序列很短，多日收益率的窗口重叠，使相邻日期的观测值相互依赖，而且案例研究进行到本笔记本时，这些折的数据已经被反复查看过多次。
#
# **从十个检查点中取最高值，本身就是一次选择**。报告这个值而不说明选择过程，就会夸大模型的表现。这里展示最高值，是因为值得观察 IC 随训练轮次变化的形态；下游步骤不会沿用这个选择。

# %% tags=["results"]
by_label = (
    catalog.sort("ic_mean", descending=True)
    .group_by("label", maintain_order=True)
    .agg(
        best_epoch=pl.col("checkpoint_value").first(),
        best_ic=pl.col("ic_mean").first(),
        ic_t=pl.col("ic_t").first(),
        epochs_above_zero=(pl.col("ic_mean") > 0).sum(),
        checkpoints=pl.len(),
        scored_dates=pl.col("ic_n_days").first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-training-longer-does-to-the-ranking"></a>
#
# ### 延长训练对排序有何影响
#
# 在同一坐标轴上，每条线代表一个标签，贯穿所有已发布的检查点。重构目标改善时，IC 并没有理由随之提高。这张图可以用来检验这一预期：如果一条线来回波动而没有趋势，说明模型的拟合效果与排序价值无关。这本身就是一项发现，并不意味着失败。共用坐标轴可以直接看出各标签之间的差距，避免各子图分别缩放，让每条线都占满自己的绘图区。

# %%
fig = go.Figure()
for index, label in enumerate(ordered_labels):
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
# 显示文字：发布检查点时的训练轮次
fig.update_xaxes(title_text="Training epoch at which the checkpoint was published")
# 显示文字：面板重构得更好，并不会让远期收益率的排序更准确
fig.update_layout(
    title="Reconstructing the panel better does not order the forward return better",
    height=460,
    width=860,
    margin=dict(t=90),
)
# 每条线的走势取决于当前数据表，因此替代文本给出根据表中数据统计的范围，避免断言下次运行未必能重现的形态。
spans = "; ".join(
    f"{row['label']} spans {row['lo']:+.4f} to {row['hi']:+.4f}"
    for row in catalog.group_by("label")
    .agg(lo=pl.col("ic_mean").min(), hi=pl.col("ic_mean").max())
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示验证集平均信息系数随各检查点发布时的训练轮次如何变化。各标签共用坐标轴，每个标签一条线，主目标用深藏蓝色，两个变体用浅灰蓝色，零线用虚线表示。根据数据表统计：`{spans}`。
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
# ## 5. 值得注意的现象
#
# **唯一改变的是映射，因此与 `11b_ipca` 的比较能单独检验映射形式的影响。** 两者的因子、折划分、标签和预测构造方式都相同。[`13_model_analysis`](13_model_analysis.ipynb) 中对应两行的任何差异，都只能归因于采用了线性映射还是神经网络。能这样单独比较一个因素的情形比想象中少见，这也正是将这个模型族如此拆分的原因。
#
# **重构一个窗口不等于预测下一个窗口。训练轮次图让这一区别从一句提醒变成了可衡量的结果。** 训练的目标本就是降低训练窗口内的重构误差，而且计算这一误差与计算 IC 用的正是同一列，因此两者即使表现一致，也并非两个无关量的偶然吻合。在一个窗口上降低误差，能否提高下一个窗口的 IC，是个实证问题，各检查点的结果直接给出了答案。*第 14 章*第 14.5 节解释了为什么答案常常是否定的。
#
# **模型容量比 IPCA 大，不等于掌握的信息比 IPCA 多。** 网络看到的特征与线性映射看到的完全相同。网络能表示这些特征的更多函数，但只有当真实关系是 IPCA 无法表示的函数时，这才有帮助。否则，额外的容量会捕捉到训练窗口中存在、却无法延续到验证窗口的结构。这是增加容量时惯常的权衡，而共用同一目标更容易让这种权衡得不偿失，因为额外的容量被用来更精确地拟合训练窗口自身的远期收益率。
#
# **十个检查点是对同一次拟合的十次观察，并非十个待选模型。** 发布这些检查点，是为了让 [`14_backtest`](14_backtest.ipynb) 在遍历评估时纳入全部检查点，再根据验证期回测的夏普比率进行选择。如果在本笔记本中读出最高 IC 就定下来，等于在尚未计入交易成本和换手影响时，就根据一个衡量排序而非实际盈亏的指标作出选择。
#
# **已知局限。** 验证只有两折，其中一折在 2020 年验证。该年股票在横截面上的共同变动与样本中其他任何一年都不同。这对因子模型的影响比对监督模型更直接，因为因子模型估计的正是共同变动。因子数量和网络结构都是预先声明的，没有经过筛选。这里也没有检验其他设置是否能更准确地给横截面上的股票排序。那需要进行搜索，而本笔记本的设计正是为了避免根据验证 IC 搜索。IC 没有针对多日收益率窗口重叠造成的序列依赖进行调整，因此只能用于诊断排序效果，不能用作统计检验。与前两个直接求解的模型不同，这个模型的训练具有随机性，因此在不同硬件上重跑可以得到相同的标识，但结果未必能复现到小数点后第三位。
#
# **下一步**：[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 不再采用本笔记本与 IPCA 共有的两阶段结构。它不先估计敞口再将因子收益率应用于敞口，而是直接根据无套利矩条件估计定价核。这对横截面的性质提出了不同的解释，不只是给同一种解释换个函数形式。
