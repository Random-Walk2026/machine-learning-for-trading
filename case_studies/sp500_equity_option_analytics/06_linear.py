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
# <a id="option-analytics-can-what-the-options-market-prices-rank-the-stock"></a>
#
# # 期权分析：期权市场定价所反映的信息能否为股票排序？
#
# 本书的其他案例都从预测对象自身的历史中构建特征，例如过去的收益率、波动率和成交量。本案例的做法不同。它的特征来自以各只股票为标的的期权。期权价格并不记录已经发生的事，而是反映投资者今天愿意为一项取决于未来结果的权利支付多少钱。隐含波动率、看跌与看涨期权之间的波动率偏斜、期限结构的斜率、隐含方差与已实现方差之差，都反映了市场对未来的判断。
#
# 因此，这里要问的问题比“这些特征有用吗”更具体。这些特征本身就是预测，做出预测的人为此押上了真金白银。如果连这样的预测都无法在横截面上为股票排序，值得弄清楚的是，它预测的*究竟是什么*。
#
# 与本书其他案例一样，这里的设计矩阵也有冗余。隐含波动率既有三个期限的取值，又以排名、百分位和两个 z 分数的形式出现。方差风险溢价也有水平值、排名和 z 分数三种形式。因此，扫描惩罚强度在这里的作用与其他案例相同。**正则化**在拟合目标中加入对系数大小的惩罚。该用多强的惩罚是个实证问题，本笔记本通过尝试横跨十个数量级的惩罚强度来回答。
#
# 验证共分两折，其中一折用 2020 年的数据验证。这份期权分析数据集的可用历史较短，因此 `05_evaluation` 将前向滚动验证的两个窗口设在 2019 年和 2020 年。无论模型能否有所发现，它们面对的这段时期都包含样本中来得最快的一次波动率冲击。
#
# **学习目标。** 学完本笔记本，你将能够：
#
# - 读懂案例为某个标签声明的模型集合，并说明每个名称对应哪个估计器及哪些超参数。
# - 将这些声明与磁盘上的数据对应起来，在拟合开始前检查所有配置是否都将在相同的股票、日期和验证折上评估。
# - 在前向滚动验证的各折上拟合一组模型，并为每个配置发布一套完整的验证预测结果。
# - 说明由期权隐含量构成的特征集预测的是什么，以及这个量为何不同于本笔记本要求它排序的量。
# - 解读整个参数网格在一个标签上的结果全部位于零线一侧、在另一个标签上却全部位于另一侧的情形，说明这一现象能支持哪些判断，又不能支持哪些判断。
# - 运行自己的配置，将结果写入运行日志的私有副本，并按同一标准与随附配置进行比较。
#
# **书中参考**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索核算与运行日志）介绍了本笔记本写入的运行日志。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定前向滚动验证的各折，并逐一筛查了特征。
#
# **写入内容**：每个配置对应一条训练运行记录和一套完整的验证预测结果，写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录下，统一归入一个有名称的模型组。[`14_backtest`](14_backtest.ipynb) 读取这个模型组，用等权基准逐一回测其成员，并根据验证期回测的夏普比率进行选择。**选择在回测阶段进行，不在这里进行。** 本笔记本按信息系数为配置排序，以展示正则化对这组特征的影响。这一排名不决定取舍。

# %%
# 中文说明
# 在前向滚动验证的各折上拟合已声明的期权分析线性模型组。
"""Fit the declared option-analytics linear-model population on the walk-forward folds."""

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
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="06_linear",
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 预测哪些标签，使用哪些模型
#
# 标签就是预测对象。本案例在 `config/setup.yaml` 中定义了五个标签。主标签 `fwd_ret_5d` 是股票在决策日后五个交易日的总收益率，策略章节按这一期限交易。`fwd_ret_10d` 衡量的是更长期限的总收益率，`fwd_ret_risk_adj_5d` 将涨跌幅除以波动率估计值，`fwd_dir_5d` 和 `fwd_dir_10d` 则是分类标签，预测涨跌方向而非幅度。
#
# **本笔记本在一次运行中对所有已声明的标签分别拟合模型。** 每个标签在 `config/training/{label}.yaml` 都有自己的训练清单，按模型族列出要为该标签拟合的具名配置。没有清单文件的标签未声明任何配置，也就没有模型要拟合。下方列出的是声明了线性模型的标签。`LABELS` 可将运行范围缩小到一个子集，这样得到的模型组仅供诊断，并非标准模型组。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 清单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 中的一个预设文件，文件中保存着该配置的超参数。下面的数据框汇总了所有已声明标签的清单，列出每个名称对应的估计器类，以及构造该类实例时使用的参数。要更改运行哪些配置，请编辑清单或预设文件，无需修改本笔记本。
#
# 参数网格涵盖两种惩罚形式：
#
# - **Ridge** 惩罚系数的平方和。它使相关特征的系数向彼此靠拢，同时保留所有特征，收缩强度由 `alpha` 决定。网格按十的幂次改变 `alpha`，横跨十个数量级，因为合适的取值取决于设计矩阵的尺度和共线性，而两者都无法预先确定。
# - **Lasso** 惩罚系数的绝对值之和，使部分系数恰好变为零，因此它不只是收缩系数，还能选择特征。**ElasticNet** 结合了这两种惩罚。
#
# 这里用 `alpha_frac` 为 Lasso 和 ElasticNet 设置参数，而不直接指定惩罚强度。每一折都有一个根据该折自身数据计算的惩罚阈值 $\alpha_{\max}$，即使所有系数归零的最小惩罚强度。`alpha_frac` 指定实际采用该阈值的多大比例，因此同一个 `alpha_frac` 声明值在每一折都有相同的含义，而固定的绝对惩罚强度在不同折上的含义会有所不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都能缩小拟合范围，缩小范围后声明的成员集合与标准模型组不同。模型组一经写入便不可更改，因此这样的运行必须用自己的名称发布。否则，在新工作区中，不完整的快照会以标准模型组的名称登记；如果完整模型组已经存在，注册表则会拒绝登记。将已加载的行与完整的声明目录对照，就能发现这两种设置中任何一种造成的范围缩减，并在此处直接提示，无需等到几个单元格之后才看到有关哈希值的消息。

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
# ## 2. 将模型声明与数据对应起来
#
# 清单条目指定了要拟合的估计器，却没有说明当前有哪些特征列、前向滚动验证的各折如何划分，也没有说明哪些股票与日期的组合既有特征行又有标签。**解析**请求就是查清这些信息：读取标签文件和特征文件，根据 `config/setup.yaml` 中的前向滚动参数计算各折边界，确定每次拟合后需要预测的确切行集，并为依赖数据的超参数算出实际取值。以 Lasso 为例，这个值等于每一折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析时只读取输入，不拟合模型，因此可以在开始拟合计算之前检查下方的计划。需要检查三点：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 各自在所有行中的值都应一致。** 它们分别表示设计矩阵的列数、有可用期权曲面的股票数，以及待预测的股票与日期组合数。这里的所有配置都读取同一个特征矩阵，因此，如果某行的值不同，就意味着该配置的评估样本与其他配置不同，结果无法直接比较。
# - **`folds` 在所有行中都应相同**，且等于 `05_evaluation` 确定的前向滚动划分次数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的起止范围。** 末段的留出集绝不能出现在这里。它只在案例结束时评分一次，其中任何数据出现在这个窗口中，都意味着这些数据已经参与了某项选择。
#
# 每行还包含一个 `training_hash`，用于标识该项计算，由所有可能改变计算结果的因素共同决定。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了生成这一标识所用的信息，以及由此带来的影响。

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
# ## 3. 拟合模型组
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它依次遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内的数据行。
# 2. 用训练窗口内各列的中位数填补该列缺失的特征值，再将各列标准化为零均值、单位方差。这两步都只在训练行上估计所需参数，再将其应用于验证行，确保验证窗口中的信息不会进入拟合过程。
# 3. 用为该折解析出的参数拟合估计器。
# 4. 对该折的验证行进行预测。
#
# 将各折的预测拼接成一个覆盖整个验证期的序列，就得到了前向滚动预测集：每个日期的预测都来自只见过该日期之前数据的模型。随后，程序写入一条 `training_runs` 记录和拟合得到的系数、一条 `prediction_sets` 记录和预测结果本身，以及根据预测结果计算的指标。每个配置完成后就写入结果，无需等到最后统一写入，因此中断只会损失正在运行的那个配置的进度。
#
# 本书中所有拟合线性模型的案例都调用同一个运行程序，因此结果具有可比性。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态。每个配置拟合一次，因此只有一个检查点，也没有可绘制的学习曲线。
#
# **这次调用发布的是一个模型组**，即一份列出它将生成哪些预测集的具名、不可更改的清单。首次拟合之前，程序便根据解析后的规格生成并记录这份清单。运行结束时，每个成员都必须存在且完整。这样，下游比较的范围就很明确：`14_backtest` 回测的是这个模型组，而非注册表中碰巧已有的预测结果。因此，只要有一个配置抛出异常，整个调用就会失败，不会发布缺少一个成员的模型组。已完成的结果仍保留在注册表中，重新运行时只拟合缺失的部分。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-linear-validation-v1"
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：已拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：模型组 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序会根据输入重新推导每个标识。由于注册表中已有匹配的记录，运行程序会直接返回已保存的结果，无需再次拟合。因此，原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，可在自己的工作区中打开本案例。工作区有独立的注册表和产物，但读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_5d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合清单中已声明配置的一个子集。如果指定的名称未在清单中声明，程序会抛出异常，不会悄悄少拟合几个模型。要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设文件，并在标签清单的 `linear:` 下列出 `ridge_a3.0`。编辑已有预设会改变该配置的标识，因此新结果会作为一条新记录与旧记录并存，不会覆盖旧记录。
#
# 为这次运行指定独有的 `population_name`。一个名称永久对应同一组成员，将它用于另一组成员会引发异常。所有下游步骤都从注册表读取数据，因此在你的工作区内，以这种方式生成的预测会和随附的预测按同一标准参与选择和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余细节，包括如何先缩小股票池进行试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从注册表读回的结果中，每个配置与标签的组合占一行。`ic_mean` 是**信息系数**：在每个验证日期，先分别按模型预测值和随后实现的收益率给股票排序，计算两个排名的相关系数，再对验证期内的每日相关系数取平均。它衡量模型能否正确地为股票排序。零表示两个排名不相关，正值表示排序方向正确，负值表示排序方向相反。
#
# 将目录与清单连接时，**同时**使用 `label` 和 `config_name` 这两个键。配置名称只在单个标签的清单内唯一，不同标签可以使用同一名称。这里的每个回归标签都声明了 `ridge_a1.0`，因此，如果只按名称连接，每条结果就会重复出现，次数等于声明该名称的标签数，表中也就会充斥着 IC 完全相同的重复行。
#
# `ic_n_days` 是能够算出相关系数的验证日期数，判断覆盖是否完整时，以**每个标签自身的**最大日期数为准。各标签原本就有不同数量的可用日期：越接近样本末尾，十日前瞻窗口越早于五日前瞻窗口耗尽可用数据。如果统一采用全局最大值，某个标签下的所有配置都会被标为覆盖不完整，而原因与模型无关。在同一个标签内，这项检查就能发挥预期作用：如果模型的非零系数只剩一两个特征，在某些日期，它对所有股票的预测值就会几乎相同。一旦预测值为常数，它与任何变量的秩相关系数都无定义，这样算出的 IC 就只在模型自己筛出的样本上取了平均。`full_coverage` 标记的是在所属标签的所有日期上都得到评估的配置。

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
        "auc_mean_daily",
        "direction_label",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("label", "config_name", "model_class", "params"),
        on=["label", "config_name"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就把它排在首位。如果只运行了一个不含主标签的子集，就按实际拟合的标签排列面板，无需参照缺席的标签。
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
# ### 参数网格在各标签上的表现
#
# 下面的数据框展示了本笔记本要做的比较。能这样比较，是因为所有已声明的标签都在同一次运行中完成了拟合。所用特征和验证折始终相同。三个回归标签还共用一份含 28 个配置的清单，参数网格也相同，因此逐行比较这三行时，唯一变化的是预测对象。两个 `fwd_dir_*` 标签另行声明了一份含 10 个分类器的清单，因为岭回归并不直接预测二元类别。阅读时，应将这两行相互比较，并分别与对应的回归标签行比较，不宜将它们当作同一次参数扫描中多出的两行。通过 `configurations` 列即可区分两类清单。
#
# 将 `n_positive` 与 `configurations` 对照来看。如果某个标签的所有配置都落在零线同一侧，这就反映了标签本身的特性。如果各配置分布在零线两侧，则表明配置之间的差异大于特征本身带来的影响。
#
# 每一行都可以包含 `auc_mean_daily`，用来衡量在同一日期内，模型得分能在多大程度上区分随后上涨和未上涨的股票。`direction_label` 则指明评分参照的标签。分类行以自身标签为参照，将后一列留空。回归行本身没有类别，因此将预测收益率作为排序信号，以声明的对应方向标签为参照评分：`fwd_ret_5d` 对照 `fwd_dir_5d`，`fwd_ret_10d` 对照 `fwd_dir_10d`。这样，在相同日期、针对相同结果，用两种方法得到的回归行和对应分类行就可以用同一个指标比较。`fwd_ret_risk_adj_5d` 没有声明对应的方向标签，因此也没有 AUC。这里的空值表示未计算，并非零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.len(),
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
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 各惩罚配置的排名
#
# 每个标签占一个面板，所有面板共用纵轴刻度，方便直接比较标签，避免各面板单独缩放来填满图幅。只绘制在所属标签全部日期上都得到评估的配置。零线是重要的参照：零线下方的柱表示模型在样本外的排序方向相反。
#
# 各面板均按配置在主标签上的排名排列。因此，如果某个面板中的柱高并非依次递减，就说明该标签对这些配置的排序与主标签不同。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 在图表标签中紧凑显示声明的参数：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a label: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 匹配不同列的坐标轴，因此只有一列时它不起作用，各面板仍会单独缩放以填满图幅。将每一行的纵轴与第一行匹配，才能让各标签共用同一纵轴刻度，这也正是上下排列面板的目的。
fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    # 如果某个标签的清单声明了不同的配置（分类标签就是如此），就保留它自己的成员，将它们接在共有配置之后，避免遗漏。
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
    # 显示文字：平均 IC（验证期）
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
# 显示文字：参数网格落在零线哪一侧取决于标签，而非惩罚强度
fig_ic.update_layout(
    title="Which side of zero the grid sits on depends on the label, not the penalty",
    height=260 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 哪些标签上的 IC 高于零，要看数据框中的实际结果，因此图表的替代文本从中读取结果，不预设结论。本笔记本以前只拟合一个标签，当时说所有柱都在零线以下是准确的，但这一描述不适用于现在拟合的这组标签。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
# 各面板的取值范围是否重叠，也取决于数据框中的结果。如果直接断言“面板内的极差相对于面板间的差距很小”，下次运行时这一描述就可能失准，因此这里读取这两个量并加以比较。
leader = by_label.sort("best_ic", descending=True).row(0, named=True)
rest_best = by_label.filter(pl.col("label") != leader["label"]).get_column("best_ic").max()
if rest_best is None:
    # 当 `LABELS` 只指定一个标签时，没有第二个面板，对空选集调用 `max()` 得到的是空值而非数值。用该值比较会抛出异常，而将它格式化则会让替代文本描述一次从未进行过的比较。
    separation_text = (
        f"there is one panel: this run fitted {leader['label']} alone, whose configurations "
        f"span {leader['worst_ic']:.4f} to {leader['best_ic']:.4f}, so no comparison across "
        "labels is drawn"
    )
elif leader["worst_ic"] > rest_best:
    separation_text = (
        f"the panels do not overlap: {leader['label']}'s weakest configuration scores "
        f"{leader['worst_ic']:.4f}, above the {rest_best:.4f} that is the best any other label "
        "reaches"
    )
else:
    separation_text = (
        f"the panels overlap: {leader['label']} leads on its best configuration "
        f"({leader['best_ic']:.4f}) but its weakest ({leader['worst_ic']:.4f}) falls inside "
        f"the range other labels reach, whose best is {rest_best:.4f}"
    )
# 显示文字：柱状图展示每个覆盖完整的线性配置在验证期的平均信息系数。每个已声明的标签占一个面板，各面板共用纵轴刻度。每个面板中最高的柱为琥珀色，其余为深藏青色，零线用横向虚线标出。各面板均按配置在主标签上的排名排列，因此柱高并非依次递减的面板表示该标签对配置的排序与主标签不同。根据数据框统计：`{side_text}`。从同一数据框还可读出，`{separation_text}`。
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label sharing a vertical scale, each panel's highest "
    "bar in amber and the rest in dark navy, with a dashed zero line across each. The bars are "
    "held in the primary label's ranking order in every panel, so a panel that does not descend "
    f"is a label that orders the grid differently. Counted from the frame: {side_text}. Read "
    f"off the same frame, {separation_text}.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单看系数收缩的作用
#
# 柱状图混合展示了三种估计器。只考察 Ridge 的 IC 如何随惩罚强度变化，就能单独看出系数收缩的作用：估计器、特征和验证折都保持不变，只有 `alpha` 变化。alpha 值直接取自每个配置声明的参数，而非从配置名称中解析，因此曲线反映的是实际拟合所用的值。每个标签绘制一条线，以便观察预测对象改变时，惩罚强度的影响是否相同。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64))
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    # 每个标签使用一种颜色，但都避开琥珀色。峰值用琥珀色圆环标记，如果线条也是琥珀色，圆环就不易辨认。颜色不足时循环使用调色板，会导致两个标签的线条和图例色块同色，因此这里会抛出异常。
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
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：Ridge 的 IC 随惩罚强度的变化（横跨十个数量级）
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude",
        height=520,
        width=950,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)  （Ridge 惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均横截面 IC（验证期）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    # 这张图要检验的是标签和惩罚强度哪个影响更大，因此要用数据衡量：先找出单条曲线在整个扫描范围内最大的纵向变动幅度，再与两条曲线在共同惩罚强度下最小的垂直间距比较。
    sweep_span = float(
        ridge.group_by("label")
        .agg(span=pl.col("ic_mean").max() - pl.col("ic_mean").min())
        .get_column("span")
        .max()
    )
    shared_alpha = (
        ridge.group_by("alpha")
        .agg(
            n_labels=pl.col("label").n_unique(),
            spread=pl.col("ic_mean").sort().diff().abs().min(),
        )
        .filter(pl.col("n_labels") > 1)
    )
    if not shared_alpha.height:
        # 只有一个标签使用 Ridge 时，没有曲线间距可供测量。先前尝试计算间距得到 nan，程序随即进入 else 分支，在只有一条曲线的图上显示“两条曲线最近时相距 nan”。
        dominance = (
            f"the one line drawn covers {sweep_span:.4f} across the sweep; a second label "
            "carrying Ridge at the same penalties is what this chart would compare it against"
        )
    else:
        gap = float(shared_alpha.get_column("spread").min())
        dominance = (
            f"the closest two lines come within {gap:.4f} of each other at any shared penalty, "
            f"wider than the {sweep_span:.4f} the most penalty-sensitive line covers over the "
            "whole sweep, so the label a line belongs to matters more than where on the line "
            "it sits"
            if gap > sweep_span
            else (
                f"the most penalty-sensitive line covers {sweep_span:.4f} across the sweep "
                f"while the closest two lines come within {gap:.4f} of each other, so the "
                "penalty moves a line by as much as the label separates them"
            )
        )
    # 显示文字：折线图展示验证期平均信息系数随 Ridge 惩罚强度的常用对数（以十为底）的变化。每个标签对应一条曲线，惩罚强度横跨十个数量级。每条曲线的最高点均用琥珀色圆环标出，零线用虚线表示，各条曲线的颜色互不相同。根据数据框测得：`{dominance}`。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label over ten orders of magnitude, each line's highest "
        "point ringed in amber, against a dashed zero line, and no two lines sharing a colour. "
        f"Measured from the frame: {dominance}.",
    )
else:
    # 显示文字：已声明的标签都没有 Ridge 配置，因此没有可绘制的惩罚强度扫描曲线。本节能展示哪些估计器，由各标签在 config/training/{label}.yaml 中的清单决定。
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
# **决定整个网格的 IC 落在零值哪一侧的是预测目标，而非惩罚强度。**
# `fwd_ret_risk_adj_5d` 的所有配置都取得了正 IC，而 `fwd_ret_5d` 没有一个配置的 IC 为正。两者使用相同的配置清单、特征集和折划分方案。网格内部的配置差异不会造成这样的分化。惩罚强度扫描图下方的替代文本比较了两个量：对惩罚强度最敏感的曲线在整个扫描范围内的变幅，以及两条曲线在相同惩罚强度下的最小间距。即使收缩强度横跨十个数量级，也没有改变同一标签下整个网格的 IC 符号。这并不意味着标签之间的差距大于每个标签内部的极差。在 `by_label` 中对照 `best_ic` 和 `worst_ic` 就能看到，领先标签自身的 IC 极差就大于它与下一名标签之间的差距。这里的结论只涉及 IC 位于零值的哪一侧，不涉及幅度。如果把不同标签的配置放在一起排序，首行看似给出了模型比较的结果，实际显示的却是哪个标签最容易预测。因此，下表按标签分组，不跨标签排序。
#
# **这些特征预测的是离散程度，而非涨跌方向。用不同标签可以直接检验这一点。** 这是由期权价格本身的含义决定的。隐含波动率反映市场预期的收益分布有多宽，偏斜反映分布有多不对称，期限结构反映这些特性如何随期限变化，方差风险溢价则反映市场对承担方差风险索取多少补偿。这些特征都不描述分布的*均值*，而远期收益率对应的正是这个均值。风险调整后收益率用这个均值除以分布宽度的度量。因此，如果一组特征能较好地预测分布宽度，却不擅长预测方向，用它对股票按风险调整后收益率排序，效果应当好于按原始收益率排序。解读 `by_label` 数据框时，可以对照这一预期。根据上述机制，可以事先预测哪一行会领先。这正是要对多个标签分别拟合模型的原因，并非拟合后才补上的说法。`05_evaluation` 逐一筛查这些特征，在拟合任何模型之前就得出了相同的结论。
#
# **只有两折，其中一折的验证期是 2020 年。** 一半的验证依据来自这一年。当年所有股票的隐含波动率同步变动，变动幅度超过样本其余时期的总和。横截面排序要判断哪些股票的收益率会高于哪些股票。当同一个因子驱动所有股票时，这个问题就更难回答。上述结果无法区分究竟是特征集的预测能力弱，还是验证窗口缺乏代表性。仅凭两折也无法区分这两种情况。每个面板都受此限制，表现最好的也不例外。
#
# **这些结果尚未排除哪些可能？** 这些结果无法判断这组特征能否预测这些股票的*波动率*。波动率才是这组特征实际描述的量，风险管理章节也用它们来预测波动率。这些结果也无法说明交易期权而非标的股票的策略表现如何，那是 `sp500_options` 案例研究探讨的问题。此外，线性模型只能表示各特征列的加权和。要表达“当期限结构倒挂时，偏斜才起作用”这样的关系，必须先构造相应的特征列。
#
# **上述分析并未选定任何配置。** IC 衡量预测能否正确地给股票排序，无法说明按该排序交易的策略在计入成本和换手影响后能否盈利。[`14_backtest`](14_backtest.ipynb) 才会从本笔记本刚刚发布的全部配置中，依据验证期回测的夏普比率进行选择。
#
# **已知局限。** 这里的 IC 是每日秩相关系数的平均值，未针对多日收益率窗口重叠造成的序列相关性进行调整，因此只能用来诊断排序表现，不能用作统计检验。网格在特征和折划分固定的条件下，仅沿惩罚强度这一个维度进行扫描。这里的每个数值都来自验证折，而到案例研究进行至本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 探讨梯度提升能否发现线性模型根本无法表示的结构。上面提到的交互作用就是这个问题的具体例子。值得事先想清楚，如果梯度提升取得更好的结果，该如何解读：在特征这么多、验证只有两折的情况下，如果线性模型网格的 IC 未能超过零，而树集成模型的 IC 超过了零，那么树集成模型可能发现了真实的交互作用，也可能只是拟合了 2020 年这个窗口。区分这两种情况正是 [`13_model_analysis`](13_model_analysis.ipynb) 的目的。
