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
# <a id="option-analytics-letting-the-option-surface-choose-the-exposures"></a>
#
# # 期权分析：让期权曲面决定因子暴露
#
# [`11a_pca`](11a_pca.ipynb) 只对已实现收益率面板做了分解，没有使用其他信息。它是对照基准，本笔记本首次用它来比较模型。
#
# **工具变量主成分分析保留了因子结构，并让因子暴露取决于特征。**
# PCA 根据每只股票自身的历史收益率估计其因子载荷，而 IPCA 要求股票的因子暴露是*该股票当日期权曲面特征*的线性函数。这些特征包括隐含波动率、看跌期权与看涨期权之间的波动率偏斜、期限结构的斜率，以及隐含方差与已实现方差之差。IPCA 同时拟合这一映射和因子收益率。所有股票在所有日期共用同一组映射系数，因此要用整个面板来估计这组系数，而不是逐个横截面估计。
#
# 由此可以推出两点，也说明了为什么要把本笔记本与 [`11a_pca`](11a_pca.ipynb) 对照阅读。
#
# - **特征终于参与了因子结构的估计。** 在 PCA 中，这些特征完全没有用到。两份笔记本采用相同的折划分、因子数量和评分方法，通过实测两者的差距来衡量以期权曲面为条件能带来什么，而不预先假定其效果。不过，两者的样本不同，原因见下一点，因此第 5 节将这一差距解读为一个界限，而非估计值。
# - **面板不再需要保持平衡。** PCA 要求同一只股票在整个训练窗口内都有可用的收益率历史。IPCA 只要求股票在某个日期有特征值，因为它直接用这些特征计算暴露，无须根据该股票的历史来估计。当股票池的成分发生变化时，这决定了一只股票是必须被剔除，还是仍可参与定价。
#
# **即使模型没有训练轮次，也仍有检查点。** `config/ipca/ipca.yaml` 声明了 `checkpoint_interval: 0`，因为 IPCA 通过交替最小二乘法迭代至收敛来完成拟合，而不是训练若干轮。每一折产生一个拟合好的映射和一组预测。因此，下面的计划只列出一个检查点，而 [`08_tabular_dl`](08_tabular_dl.ipynb) 列出八个。这是估计器本身的特性，并非精简了配置。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明与根据历史收益率估计因子暴露相比，让暴露取决于股票特征会带来什么变化。
# - 解释为什么 IPCA 可以使用非平衡面板，而 PCA 不行。
# - 说明交替最小二乘法在这里收敛意味着什么，以及未收敛时共用的运行程序会如何处理。
# - 解读为所有已声明标签发布的预测集合，而不只关注用于交易的那个标签。
#
# **书中对应内容**：第 14 章第 14.5 节（用高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索记录与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前推验证的折划分。[`11_latent_factors`](11_latent_factors.ipynb) 介绍这一模型族，[`11a_pca`](11a_pca.ipynb) 提供本笔记本用来对照的无条件基准。
#
# **写入内容**：每个标签各有一次训练运行和一套完整的验证预测，写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，归入以本模型命名的集合。这个模型族分布在五份笔记本中，每份都发布自己的集合，而不共用一个集合。[`13_model_analysis`](13_model_analysis.ipynb) 将它们与其他模型族比较，[`14_backtest`](14_backtest.ipynb) 根据验证期回测的夏普比率进行选择。**选择在回测环节进行，本笔记本不做选择。**

# %%
# 中文说明
# 在前推验证的各折上拟合已声明的期权分析 IPCA 模型集合。
"""Fit the declared option-analytics IPCA population on the walk-forward folds."""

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

MODEL_NAME = "ipca"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11b_ipca",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置如何规定
#
# 凡是训练菜单中声明了 `latent_factors:` 的标签，都会进行拟合。下面的单元格会读出具体有哪些标签。如果在这里写死数量，一旦第六个标签声明使用这个模型族，文字就会过时。这里需要解释的是标签名称的含义：`fwd_ret_5d` 是股票在决策日之后五个交易日的总收益率，`fwd_ret_10d` 是十个交易日的总收益率，`fwd_ret_risk_adj_5d` 则是五日收益率除以衡量其自身离散程度的指标。只声明使用线性模型和梯度提升模型的 `fwd_dir_*` 分类标签原本就不在这里的拟合范围内，并非被剔除。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/ipca/ipca.yaml` 声明了要提取的共同因子数量 `n_factors`，以及上文已说明原因的 `checkpoint_interval: 0`。`config/setup.yaml` 在 `modeling.latent_factors.model_kwargs.ipca` 下又声明了三个参数：`max_iter` 是交替最小二乘法的迭代次数上限，`factor_ridge` 和 `gamma_ridge` 分别是两个最小二乘步骤的惩罚强度。
#
# 读取这些设置时，优先级很重要，因为同一个参数可以声明两次。凡是 `config/setup.yaml` 声明的键，都以其设置为准，其余取预设值，只有两处都未声明时才使用内置默认值。这里的设置文件声明了迭代次数和岭惩罚参数，预设配置声明了 `n_factors`，彼此没有冲突。精简运行时，可通过 `PREVIEW_REDUCTIONS` 覆盖任一处的设置。这样，精简设置会成为预览运行标识的一部分，改动也就有迹可循。这对本模型尤其重要，第 3 节将说明原因。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 可以缩小拟合范围，这样的运行所声明的成员就与标准集合不同。集合一经写入便不可更改，因此缩小范围的运行必须以自己的名称发布。否则，在新的工作区中，不完整的快照会以标准集合的名称登记；如果完整集合已存在，注册表就会拒绝登记。
#
# 比较时，以本模型自己声明的条目为准，而不是以整个 `latent_factors` 目录为准。这个模型族分布在五份笔记本中，每份发布一个模型。因此，完整目录的条目数是本笔记本发布数的五倍。如果与完整目录比较，每次标准运行都会被误报为缩小了范围。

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
# ### IPCA 在哪里运行，为什么不用模型族指定的设备
#
# `config/setup.yaml` 声明潜在因子模型族在 CUDA 上运行，这适用于其中的三个神经网络模型。IPCA 不属于这三者：`run_ipca_fold` 使用 numpy 和 scipy 在面板数据上执行交替最小二乘法，根本不接受设备参数。不过，设备设置会参与计算标识的哈希运算，而不只是作为溯源信息单独保存。因此，沿用模型族的设备设置会记录一次并未发生的计算，还会导致集合的标识取决于机器是否配有 GPU。所以在这里单独声明设备，使用其他设备的运行必须以自己的名称发布。

# %%
PUBLISHED_DEVICE = "cpu"
overrides = {"device": PUBLISHED_DEVICE}
# 显示文字：训练设备：`{PUBLISHED_DEVICE}`
print(f"training device: {PUBLISHED_DEVICE}")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据对应起来
#
# 菜单条目指定了估计器和因子数量，却没有说明当前有哪些特征列、前推验证各折的边界在哪里，或哪些股票代码与日期的组合同时具有收益率和标签。**规划阶段**无需拟合任何模型，就能确定所有这些信息，以及每次训练和每套预测的标识。需要核对四点：
#
# - **各行的 `feature_count` 和 `eligible_rows` 是否一致。** 如果某行不同，就说明该标签的衡量样本与相邻行不同。*不同标签之间*会有差异，因为十日前瞻窗口比五日前瞻窗口更早到达最后一个可用日期。
# - **各处的 `folds` 相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 确定的前推验证划分数。
# - **`validation_start` 和 `validation_end` 给出开发样本的起止边界**，末尾留出的 2021 年数据完全不在其中。
# - **`checkpoints` 为 1**，原因见上文的配置说明。
#
# `feature_count` 在这里有了它在 [`11a_pca`](11a_pca.ipynb) 中不具备的含义。在那里，它只是请求的一个属性，拟合时并未使用，因为分解收益率面板不需要任何特征列。而在这里，每一列都是一个工具变量：从特征到暴露的映射为每一列的每个因子估计一个系数。因此，`feature_count` 乘以 `n_factors` 就是待估系数的数量。判断面板能否识别这些系数时，要把这个数量与 `eligible_rows` 对照来看。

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
# 从计划中也能看出集合是否缺少成员。即使一次运行实际拟合的标签少于菜单声明的数量，它仍会打印 IC 表并登记相应条目，却不会主动提示缺了哪些标签。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded IPCA menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置组合
print(f"{len(requested_pairs)} label-configuration pairs")
# 显示文字：`{len(plan.expected_training_hashes)}` 个训练标识
print(f"{len(plan.expected_training_hashes)} training identities")
# 显示文字：`{len(plan.expected_prediction_hashes)}` 套验证预测
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合集合中的模型
#
# `run_model_population` 执行计划中的每个请求。对于每个请求，它遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内各股票在各日期的观测，包括其特征和收益率。
# 2. 交替求解两个最小二乘问题，直至解不再变化：给定当前从特征到暴露的映射，求解各日期的因子收益率；再给定这些因子收益率，求解映射。两个步骤都施加岭惩罚，强度由 `config/setup.yaml` 声明。
# 3. 将拟合好的映射应用于验证日期的特征，得到每只股票在相应日期的暴露，再乘以训练窗口的因子收益率，得到预测收益率。
#
# 正是第 3 步使这个过程成为预测，而不只是分解：映射和因子收益率均只从训练窗口估计，验证日期的数据不参与两者的估计。
#
# **交替最小二乘法可能不收敛，这时共用的运行程序会拒绝该结果。** `case_studies/utils/latent_factors/cv.py` 收集每一折的收敛标志，一旦发现未收敛，就会在登记任何结果之前抛出异常，以免发布拟合尚未完成的预测。读者需要了解这一点，因为问题出在数据条件上：映射有 `feature_count` 乘以 `n_factors` 个系数需要识别，如果某日横截面中的股票数少于这个数量，迭代上限再高也无法识别这些系数。因此，本笔记本的持续集成测试配置声明了较小的 `n_factors`：每个日期只有二十多只股票，不足以识别五个因子。这项调整明确声明在 `PREVIEW_REDUCTIONS` 中，会改变预览运行的标识，而不会悄悄放宽检查条件。
#
# **本笔记本传入的是计划，而非解析后的请求。对于这个模型族，这一选择影响计划表能显示哪些内容，不影响拟合顺序。** 线性模型、提升模型和 TabM 的适配器都提供批量运行程序，能够为多套配置准备一组共用的折划分。潜在因子模型的适配器没有这样的程序，因此无论采用哪种方式，每个请求都要单独拟合。这里其实也没有可以共用的数据：本笔记本针对三个标签发布同一个模型，而每个标签对应不同的一组数据行。传入计划的代价是无法显示 `eligible_entities`，因为它需要直接取得标识合格观测的键。上面的 `eligible_rows` 会随股票池的变化而变化，因此原来设置该列所要做的检查仍然可以完成。
#
# **这次调用发布的是一个集合**：它是一份具名且不可更改的清单，在首次拟合前就记录了将要生成的各套预测。拟合结束后，清单中的每个成员都必须存在且完整，下游比较的范围由此得到明确界定。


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

# 不列出逐折计数：这个模型族的运行程序不报告这些计数，列出两个零会让人误以为拟合失败。
# 显示文字：`{len(execution.runs)}` 次训练运行，涵盖 `{catalog_labels(execution)}` 个标签
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 套预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序会根据输入重新推导每个标识，注册表中已经有了匹配的条目，因此运行程序直接返回已存储的结果，无须重新拟合。原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请在工作区中打开本研究。工作区有自己的注册表和产物，同时读取相同的标签与特征：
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
# 要更改自己这次运行的因子数量，可以编辑 `case_studies/config/pca/pca.yaml`，也可以在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs.pca` 下声明 `n_factors`，仅为本案例覆盖预设值。选择时要注意生效范围：所有声明使用 `pca` 的案例都共用这份预设，编辑它会改变所有这些案例的训练标识。无论选哪种方式，结果都会作为新行登记，旧行仍然保留。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签占一行。**信息系数**是在同一个验证日期上，股票按模型预测值的排名与按随后实际取得的收益率的排名之间的秩相关系数。
#
# `ic_mean` **按折汇总，而非按日汇总**：先计算每一折自己的平均 IC，再对各折均值取等权平均（计算见 `latent_factors/cv.py`，约定见 `registry/metrics.py`）。当各折长度不同时，各折均值的平均值与汇集所有日期后计算的日度均值不同，这一列报告的是前者。
#
# `ic_n_days` 表示有多少个验证日期能够算出有定义的相关系数，据此可以判断哪些行能够相互比较。`auc_scored_against` 给出 AUC 列的评分参照：回归标签本身没有类别，因此把回归预测当作排序信号，以声明与之配对的方向标签为参照评分。于是，`fwd_ret_5d` 以 `fwd_dir_5d` 为参照，`fwd_ret_10d` 以 `fwd_dir_10d` 为参照。`fwd_ret_risk_adj_5d` 没有声明配对标签，因此没有 AUC；这里的空值表示未计算，而非零。
#
# 核对已发布目录时，以拟合前规划的集合为准，不能只看目录自身的行数。否则，运行中即使少了一个成员，也只会得到一张更短的表，没有其他提示。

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
    raise RuntimeError("a partial IPCA prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就把它排在首位。如果一次运行只拟合标签的一个子集，其中没有主标签，就按实际拟合的标签排序，不使用缺席的标签。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，涵盖 `{len(ordered_labels)}` 个标签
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
# <a id="one-map-three-targets"></a>
#
# ### 一个映射，三个目标
#
# 这些行使用相同的特征、折划分、因子数量和岭惩罚强度。变化的是拟合暴露时所用的前瞻收益率。在 [`11a_pca`](11a_pca.ipynb) 中，目标完全不参与分解，而这里的目标直接参与拟合。因此，各行之间出现差距，说明拟合得到的映射本身就不同，而不只是对同一预测采用了三种评分方式。
#
# `ic_t` 是根据各折均值计算的 t 统计量，并非根据日度序列计算的 Newey-West 统计量。注册表另将经过 HAC 校正的版本保存为 `ic_t_hac`，用于统计推断。无论采用哪一个，这里都只把它用作诊断指标，不用作选择规则：序列较短，多日收益率窗口重叠导致相邻日期的观测相互依赖，而且到本笔记本这一步时，各折的结果已经被反复查看过。

# %% tags=["results"]
by_label = catalog.select(
    "label",
    "task",
    ic_mean=pl.col("ic_mean"),
    ic_t=pl.col("ic_t"),
    scored_dates=pl.col("ic_n_days"),
    # `ic_n_days` 统计的是汇总日度指标 `ic_mean_daily` 所用的天数，而不是计算 `ic_mean` 所用的折数；各行按后者排序。因此，这一列用一个统计量的覆盖情况来核对可比性，旁边的排名却依据另一个统计量。保留这一列，是因为天数不同仍会使两行不可比；特别指出这一点，是因为两者衡量的并非同一件事：注册表对各折取平均得到 `ic_mean`，并单独计算日度指标，所以 `ic_n_days` 描述的是日度指标的覆盖情况，排序用的则是按折汇总的指标。如果要查看按 `ic_mean_daily` 得到的排名，`PredictionCatalog` 就需要包含该指标。
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max(),
).sort("ic_mean", descending=True)
by_label

# %% [markdown]
# <a id="the-same-map-against-each-target"></a>
#
# ### 同一映射在各个目标上的表现
#
# 每个标签对应一根柱，共用同一坐标轴，主目标排在首位。柱高表示下游比较使用的指标。共用刻度可以直接看出柱高之间的差距，避免各个子图单独缩放至填满画面。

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
# 显示文字：平均 IC（验证期）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：标签（主目标在前）
fig.update_xaxes(title_text="Label, primary target first")
# 显示文字：暴露的拟合目标会改变股票的预测排名
fig.update_layout(
    title="What the exposures are fitted against changes what they rank",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 每根柱位于零线的哪一侧取决于数据表中的实际数值，因此替代文本直接读取这些数值，避免把下次运行未必能重现的图形写死。
sides = "; ".join(
    f"{row['label']} {'above' if row['ic_mean'] > 0 else 'below'} zero"
    for row in panel.select("label", "ic_mean").iter_rows(named=True)
)
# 显示文字：验证期平均信息系数柱状图。每个标签对应一根柱，共用同一坐标轴。主目标以深海军蓝显示，排在首位，另外两个变体以石板灰显示，虚线表示零线。根据数据表统计，各柱相对零线的位置为：`{sides}`。
show_plotly_with_alt(
    fig,
    "Bar chart of mean validation information coefficient, one bar per label on one axis, with the "
    "primary target in dark navy first and the two variants in slate, and a dashed zero line. "
    f"Counted from the frame: {sides}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读结果时要注意什么
#
# **估计方法相同，只有目标不同。** 各行使用相同的特征、交叉验证折、评分日期、因子数量和岭惩罚强度。`fwd_ret_10d` 的构造方式相同，只是预测期限延长为原来的两倍。`fwd_ret_risk_adj_5d` 则是将 `fwd_ret_5d` 除以衡量其自身离散程度的指标，因此后两者对应行之间的差距只反映按离散程度缩放的影响。
#
# **本笔记本与 [`11a_pca`](11a_pca.ipynb) 有两处差异，第二处限制了比较所能得出的结论。** 两者使用相同的交叉验证折、相同的因子数量、相同的评分方法和相同的三个标签。PCA 根据每只股票自身的历史收益率估计其因子载荷，完全不使用期权曲面的特征列。IPCA 则要求载荷是这些特征列的线性函数。这正是此次比较要考察的差异。
#
# 第二处差异在于样本。上一节已明确指出，PCA 需要平衡面板，IPCA 则不需要，因此两组预测用于评分的样本行并不相同。对每个标签，IPCA 覆盖的面板行数都比 PCA 多约十分之一：在 `fwd_ret_10d` 上，两者分别为 192,139 行和 175,360 行，在 `fwd_ret_5d` 上为 194,813 行和 177,682 行，在 `fwd_ret_risk_adj_5d` 上为 194,748 行和 177,769 行。多出的行来自 PCA 因收益率历史不完整而不得不剔除的股票。这些股票普遍存续时间较短，流动性也较低。
#
# 因此，两个 IC 之间的差距等于以期权曲面特征为条件所带来的影响，**加上**额外样本行带来的影响，本笔记本无法将两者分开。解读时，只能把这个差距看作一个界限，不能把它当作条件化效果的估计值，而且要考虑正反两个方向，因为施加错误约束的代价比完全不加约束更高。要估计条件化效果，就得在 PCA 的平衡子集上对 IPCA 评分。这需要另用一个笔记本，也会舍弃 IPCA 在实践中的主要优势，即处理非平衡面板的能力。
#
# **没有训练轮次的模型仍有检查点，而且这个检查点并非走过场。** 注册表以 `(training identity, checkpoint)` 为键标识预测集。因此，即使同一模型族的不同成员分别发布一个、五个和十个检查点，它们也需要遵循一个统一约定，无须各用一套。IPCA 以零作为发布时的检查点值，因为交替最小二乘法一直运行到收敛：读者没有可选择的中间停止状态，虚设一个这样的状态，就等于提供了估计方法本身并不具备的选项。
# [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 提供了一个对照，其中的停止点确实可选，也会随结果一同发布。
#
# **与直接预测收益率相比，IPCA 引入了约束，并没有增加模型容量。** 此前的监督学习模型为每个特征分配一个权重，每次用一个横截面的数据估计这些权重。IPCA 用同一个映射将特征转换为 `n_factors` 个因子敞口，所有股票在所有日期共用这个映射。给定这些敞口后，再逐日求出最能解释当日股票收益率的因子收益率。这样一来，用于估计的数据多得多，需要估计的自由参数却少得多。这就是采用这类模型的全部理由，也是它的局限所在：如果特征与敞口之间的关系并非线性，那么这个约束就不只是过严，而是设错了。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 放宽的正是这项约束。
#
# **上述分析不做任何筛选。** IC 衡量的是预测能否正确地给股票排序，无法说明根据这些预测交易的策略在计入成本和换手影响后能否盈利。因此，每个标签的预测集都保留在已发布的集合中。[`14_backtest`](14_backtest.ipynb) 根据验证期回测的夏普比率进行筛选。
#
# **已知局限。** 交叉验证只有两折，其中一折在 2020 年验证。这一年横截面上股票收益率的联动方式与样本中其他年份都不同。相比监督学习模型，这对因子模型的影响更为直接，因为因子模型估计的正是这种联动。因子数量和两项岭惩罚强度均为预先设定，本笔记本没有检验其他取值能否更好地给横截面上的股票排序。这样的检验需要搜索参数，而本笔记本的设计目的之一就是避免根据验证期 IC 搜索参数。模型假设敞口是特征的线性函数，且每只股票的敞口在同一天内保持不变。这里的 IC 未针对多日收益率窗口重叠造成的序列相关性作调整，因此只能用来诊断排序表现，不能用作统计检验。
#
# **下一步**：[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 完整保留这一结构：先将特征映射为敞口，再将敞口与因子收益率相乘。它用神经网络替代线性映射，因此两个笔记本之间唯一的差别是这个函数的形式。
