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
# <a id="short-straddles-when-the-loss-you-minimize-is-not-the-metric-you-are-judged-on"></a>
#
# # 卖出跨式组合：训练最小化的损失与评价模型的指标不同
#
# 本案例卖出约一个月后到期的平值跨式组合：同时卖出看涨和看跌期权，收取两份权利金，到期结算后留下盈余。这是典型的卖出波动率交易，其收益不对称，影响着下文所有分析。**收益最多为已收权利金，因此上方有硬上限；亏损却无界，因为标的价格变动幅度可能非常大。** 在本样本中，盈利次数多于亏损次数，典型盈利只是权利金的一部分，最坏亏损却是权利金的许多倍。
#
# 这引出了本笔记本的教学问题。线性回归通过**最小化平方误差**拟合，选择令预测收益接近实际收益的系数；某项观测的残差绝对值变为两倍，它对平方误差的贡献就变为四倍。本笔记本报告的**信息系数**却是秩相关，只问仓位排序是否正确。亏损百分之二十与亏损百分之九千，在排序中可能是紧邻的两个名次。对称且形态规则的目标分布中，两种评价通常足够接近，差别多属理论；这里不同，第 5 节将据此解读结果。
#
# 特征描述仓位和卖出期权所对应的波动率曲面，包括希腊字母敏感度、隐含波动率及其动量、五个期限的实现波动率、另外五个期限的方差风险溢价、买卖价差与行权价相对现货的位置。许多特征几乎是彼此的复制，因此和其他案例一样，要遍历惩罚强度。**正则化**在拟合目标中加入对系数大小的惩罚；应施加多大惩罚是个实证问题，这里检验跨越十个数量级的范围。
#
# 两个折分别在 2019 和 2020 年验证。第二年恰好发生了卖出波动率者收取风险补偿所要承担的那类事件。
#
# **学习目标。** 学完后应能：
#
# - 阅读某标签预先声明的模型集合，说明每个名称对应什么估计器和超参数。
# - 将声明绑定到磁盘数据，在拟合前核实所有配置将使用同样的仓位、日期和验证折评估。
# - 在前滚验证折上拟合模型集合，为每个配置发布完整的验证预测集。
# - 描述卖出期权的损益结构，并说明平方误差与秩相关为何会对同一模型给出不同评价。
# - 分辨一项建模结果何时主要反映目标本身的性质。
# - 在自己的运行日志副本中尝试配置，并按与随书配置一致的口径比较。
#
# **书中对应内容**：第 11 章《机器学习流水线》。第 6 章 §6.7（搜索核算与运行记录）介绍本笔记本写入的运行日志。
#
# **前置步骤**：[`02_labels`](02_labels.ipynb) 已构造跨式组合收益，[`03_financial_features`](03_financial_features.ipynb) 与 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前滚验证折。
#
# **写入内容**：每个配置一项训练运行和一个完整验证预测集，写入 `run_log/registry.db` 及 `run_log/training/`、`run_log/predictions/` 目录，并归入具名集合。[`12_backtest`](12_backtest.ipynb) 读取集合，以等权基准回测每个成员，并按验证期回测的夏普比率筛选成员。**选择发生在那本回测笔记本里。** 本笔记本按信息系数排列配置，只为展示正则化怎样影响这组特征，这一排名不参与选择。

# %%
# 中文说明
# 在前滚验证折上拟合卖出跨式组合的预设线性模型集合。
"""Fit the declared short-straddle linear-model population on the walk-forward folds."""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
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
from utils.cv_splits import load_evaluation_config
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
study = open_study("sp500_options", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 使用哪个标签，拟合哪些模型
#
# 标签是要预测的量。本案例只将 `ret_to_expiry` 纳入遍历，即卖出跨式组合从决策日至期权到期赚取的收益。与股票案例不同，预测期限由合约决定，不能由实验任选。这里的仓位持续到合约到期，本标的池内约为三至五周。
#
# **本笔记本拟合遍历所声明的全部标签**，此处仅此一项。集合来自 `config/setup.yaml` 的 `labels.primary` 与 `labels.variants`，其中 `variants` 为空。可用上方 `LABELS` 显式缩小拟合范围。
#
# **`config/training/` 中有五份菜单，其中四份不属于正式网格。** `fwd_ret_5d`、`fwd_ret_10d`、`fwd_ret_dh_5d` 与 `fwd_ret_dh_10d` 是固定预测期标签，[`02_labels`](02_labels.ipynb) 仍写出它们，因为 [`03_financial_features`](03_financial_features.ipynb)、[`05_evaluation`](05_evaluation.ipynb) 和 [`90_ic_diagnostic`](90_ic_diagnostic.ipynb) 都要读取。这些标签移出网格时保留了对应菜单。菜单决定*针对某个标签*拟合什么，而 `setup.yaml` 决定哪些标签参加遍历。下方单元读的是后者，打印仅含一个元素的元组。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 下的一个预设文件，文件中保存该配置的超参数。下表列出上述每个标签的菜单，并将每个名称解析为相应的估计器类及构造该类所用的参数。要改变运行内容，应编辑菜单或预设，无须改动本笔记本。
#
# 网格涵盖两种基本的惩罚形式：
#
# - **Ridge（岭回归）**惩罚回归系数的平方和。它使彼此相关的特征所对应的回归系数趋于接近，并保留所有特征。惩罚强度由 `alpha` 决定。网格按十的幂次改变 `alpha`，覆盖十个数量级，因为合适的取值取决于设计矩阵的尺度和共线性，而两者事先均未知。
# - **Lasso** 惩罚回归系数的绝对值之和，能将部分系数恰好压至零，因此除了收缩系数，还能选择特征。**ElasticNet（弹性网）**结合了这两种惩罚。
#
# 这里用 `alpha_frac` 为 Lasso 和 ElasticNet 指定惩罚强度。每一折都有一个惩罚阈值 $\alpha_{\max}$，即使所有回归系数归零所需的最小惩罚强度，由该折自身的数据计算。实际使用的惩罚强度是这一阈值的 `alpha_frac` 倍。因此，同一 `alpha_frac` 在每折都有相同的相对含义，而固定的原始惩罚值在各折中的相对含义会不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都能缩小拟合范围，缩减后的成员集不同于正式集合。集合一经写入便不可随意更改，因此这类运行须以自己的名称发布。比较已加载行和完整声明目录可捕获任一参数引起的缩减，并在此处说明，无须等到几格以后才看到哈希报错。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        f"complete declared catalog, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单只列出要拟合的估计器，不能告诉你目前磁盘有哪些特征列、前滚折在哪里切分、哪些“仓位–日期”组合同时有特征和标签。**解析请求**就是查明这些事情：读入标签和特征文件，按 `config/setup.yaml` 中的前滚参数计算折边界，确定各次拟合应预测的完整行集，并将所有依赖数据的超参数换算为实际值。例如 Lasso 使用各折自己的 $\alpha_{\max}$ 乘 `alpha_frac`。
#
# 解析只读取输入，不拟合，可在计算前检查下方计划中的三点：
#
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 应全部一致。** 三者分别为设计矩阵宽度、具有可交易跨式组合的标的数，以及待预测的仓位–日期对数。所有配置读取同一特征矩阵，某行若不同，就说明评分样本不同，不能与相邻行直接相比。
# - **`folds` 各处应一致**，等于 `05_evaluation` 确认的前滚划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本。** 末尾留出的数据不能出现，因为要等案例末尾才评估一次；若此处能看到任何部分，就意味着已经用它影响过选择。
#
# 每行还含 `training_hash`，根据所有可能改变计算结果的因素生成，用于标识该次计算。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明哪些内容参与生成，以及这一设计的含义。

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
# ## 3. 拟合整个集合
#
# `run_model_population` 拟合每个已解析请求。对单个请求按折执行：
#
# 1. 取得该折训练窗口中的记录。
# 2. 用训练窗口各列的中位数填充缺失特征，再标准化为均值零、方差一。填补值和标准化参数都仅在训练行上估计，再作用于验证行，因而验证窗口信息不会进入拟合。
# 3. 用该折解析出的参数拟合估计器。
# 4. 预测该折的验证行。
#
# 拼接各折预测，形成覆盖完整验证期的序列。这就是前滚预测集：每个日期都由只看过此前数据的模型预测。随后写入 `training_runs` 行及拟合系数、`prediction_sets` 行及预测值本身，以及基于这些预测的指标。每个配置单独落盘，故中断只损失当时正在进行的配置。
#
# 所有拟合线性模型的案例都调用同一执行器，因此结果口径可比。与梯度提升或神经网络不同，线性模型没有值得单独评分的中间状态。每个配置只拟合一次，只有一个检查点，也没有学习曲线可画。
#
# **调用发布的是一个集合。** 这是将要生成的预测集的具名、不可变清单。第一次拟合前即从已解析规范计算并写下成员，之后要求所有成员均存在且完整。这样下游比较才有明确定义：`12_backtest` 回测的是这份集合，不能改用当时登记库里碰巧存在的预测。若一项配置出错，整个调用会失败，不能发布缺少一个成员的集合。已经完成的项目仍保留登记，重跑只补缺失项。
#
# **同一名称同一时间只对应一个版本。** 训练标识有变，各预测哈希都会跟着变，本次成员便与同名旧快照不同。`SUPERSEDES_POPULATION` 指明取代哪一份快照。此处为空，因为该集合还没有前代，而此值也是集合哈希的一项输入。
#
# 如果已有名称下的成员改变，却未声明取代当前快照，`create` 会拒绝。这个参数使重新拟合能够发布；再次发布完全相同的成员表则什么都不改变。

# %%
# `11_model_analysis` 和 `12_backtest` 都按名称解析这个集合，所以默认值是与它们的接口约定。缩小成员范围后须传入另一个名称。
population_name = POPULATION_NAME or "sp500-options-linear-validation-v1"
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

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：新拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样运行第二次时，`reused` 不为零。系统根据输入重新推导每个标识，登记库中已有相匹配的记录，执行器就直接返回已存储的结果，无须再次拟合。因此，在笔记本及其输入均未改变的情况下重跑，只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志只读。要添加运行记录，请在自己的工作区中打开案例。工作区保存自己的登记库和产物，读取的标签与特征则与原案例相同：
#
# ```python
# study = open_study("sp500_options", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["ret_to_expiry"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# 用 `CONFIG_NAMES` 可以只拟合菜单已声明的部分配置。如果传入菜单未声明的名称，程序会报错，避免实际拟合的模型数悄悄少于请求数。要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并在该标签菜单的 `linear:` 下列出 `ridge_a3.0`。编辑已有预设会改变配置标识，因此新结果会另行登记，旧记录仍然保留。
#
# 为本次运行指定自己的 `population_name`。一个名称固定对应一组成员，给另一组成员使用同一名称会报错。所有下游步骤都从登记库读取结果，因此在自己的工作区中，以这种方式生成的预测会按与随书预测相同的标准参与选择和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余操作，包括如何先在缩小的标的池上试跑。

# %% [markdown]
# <a id="4-what-the-target-looks-like"></a>
#
# ## 4. 目标变量的分布
#
# 先看目标本身，因为下文的结果很大程度取决于它的分布形状。每条观测对应一个持有到期的跨式组合。频数轴用对数尺度，因为左尾事件比众数处稀少数千倍，线性频数轴几乎显示不出左尾。
#
# **只统计开发样本。** 磁盘标签文件覆盖所有日期，包含留出期。`02_labels` 已说明，文件保留封存时段，但诊断不读取它。若直接概括全部标签，就会把利用部分封存结果算出的统计量引入验证阶段。
#
# 切分依据是各跨式组合结算的日期，而非观察信号的日期。2020 年 12 月入场的跨式组合可能在翌年 1 月到期，不论多早读到信号，收益都由留出期中的价格参与决定；只按信号日期截断会错误保留它。`02_labels`、`05_evaluation` 都采用结算日规则，产物又含有 `dte_calendar`，这里也能执行同一规则。
#
# 分布有两个重要特征。上方有硬上限：最多赚回全部权利金，收益率不会超过一。下方没有底限：若标的大幅变动，亏损可达权利金的许多倍，样本最差观测确实如此。因此典型结果是小赚，少数巨亏却将总体均值拖到零以下。

# %% tags=["results"]
# 策略交易的标签从 `setup.yaml` 读取，避免另设常量，使本节描述的目标与网格发布时所用目标一致。
primary = primary_label(study)
holdout_start = (
    pl.Series([str(load_evaluation_config("sp500_options")["holdout_start"])]).str.to_date().item()
)
labels = study.labels.get(primary, execution_tier=EXECUTION_TIER).load()
if "dte_calendar" not in labels.columns or labels.get_column("dte_calendar").null_count():
    raise ValueError("the primary label artifact carries no expiry horizon to settle on")
settlement = pl.col("timestamp") + pl.duration(days=pl.col("dte_calendar"))
development = labels.with_columns(settlement.alias("settles")).filter(
    pl.col("settles") < holdout_start
)
label_values = development.get_column(primary).drop_nulls().to_numpy()
last_settlement = development.get_column("settles").max()
# 显示文字：`{len(label_values):,}` 个跨式组合在 `{holdout_start}` 留出期开始前已结算，最后一个结算于 `{last_settlement:%Y-%m-%d}`
print(
    f"{len(label_values):,} straddles settling before the {holdout_start} holdout, "
    f"the last of them on {last_settlement:%Y-%m-%d}"
)

summary = pl.DataFrame(
    {
        "statistic": ["minimum", "median", "mean", "maximum", "share positive", "share below -1"],
        "value": [
            float(label_values.min()),
            float(np.median(label_values)),
            float(label_values.mean()),
            float(label_values.max()),
            float((label_values > 0).mean()),
            float((label_values < -1).mean()),
        ],
    }
)
summary

# %%
fig_label = go.Figure(
    go.Histogram(
        x=label_values,
        nbinsx=120,
        marker_color=COLORS["blue"],
    )
)
fig_label.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：卖出跨式组合上行封顶、下行亏损无界
fig_label.update_layout(
    title="A short straddle is capped above and unbounded below",
    height=460,
    width=900,
    showlegend=False,
    margin=dict(t=70),
    bargap=0.02,
)
# 显示文字：持有到期收益
fig_label.update_xaxes(title_text="Return to expiry", type="linear")
fig_label.update_yaxes(title_text="Positions", type="log")
# 显示文字：直方图以对数频数轴显示卖出跨式组合的到期收益。大部分观测落在小幅亏损到收益率为一之间，收益率一处有硬边界，稀薄而很长的亏损尾部朝零值虚线左方延伸很远。
show_plotly_with_alt(
    fig_label,
    "Histogram of the short straddle's return to expiry on a logarithmic count axis. The mass "
    "sits between a small loss and a return of one, with a hard edge at one and a long thin tail "
    "of losses extending far to the left of a dashed line at zero.",
)

# %% [markdown]
# <a id="5-what-the-models-produced"></a>
#
# ## 5. 模型结果
#
# 从登记库读回每个配置一行。`ic_mean` 是**信息系数**：在每个验证日分别按模型预测和之后实现的收益为仓位排序，对两组名次求相关，再跨验证期取平均。零表示没有关系，正表示排序方向正确，负表示方向相反。
#
# `ic_n_days` 统计能计算有效相关系数的验证日数。若系数几乎全部压缩到一两个特征，某些日期各仓位的预测可能几乎相同；常数与任何变量的秩相关都没有定义，这些日期便不会提供观测。`full_coverage` 标记在用于比较的所有验证日期上都有可计算的相关系数的配置。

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

# %% [markdown]
# 现在目录中每个配置一行，已将网格自身声明与实测结果连接。接下来标记哪些行覆盖全部验证日期，拒绝当前图形无法表示的结构，再展示排名。

# %% tags=["results"]
# 覆盖度对照各标签本身的最大值。目前只有一个标签，采用全局或分标签最大值都会得到同一数字。但只要往 `setup.yaml` 增加一个变体，全局最大值就可能因与模型无关的区别把整个网格标为不完整，因此这里按标签计算。
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
# 下方以一个面板绘图，只适合单标签网格。若在 `setup.yaml` 增加变体，应像 `fx_pairs` 和 `cme_futures` 那样按标签分面，不应悄悄混成一个排名。
if catalog.get_column("label").n_unique() > 1:
    raise NotImplementedError(
        "this notebook charts one label; facet the figures before adding a sweep variant"
    )
catalog.select(
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 各惩罚配置如何排序
#
# 仅绘制覆盖全部 `full_days` 个验证日期的配置。零线是重要参照：柱形低于零，意味着该模型的样本外排序方向相反。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 把声明的参数格式化为图例文本：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a label: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
leader = full.row(0, named=True)

fig_ic = go.Figure(
    go.Bar(
        x=full.get_column("config_name").to_list(),
        y=full.get_column("ic_mean").to_list(),
        marker_color=[
            COLORS["amber"] if name == leader["config_name"] else COLORS["blue"]
            for name in full.get_column("config_name")
        ],
        text=[f"{value:+.3f}" for value in full.get_column("ic_mean")],
        textposition="outside",
        cliponaxis=False,
    )
)
fig_ic.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：完整覆盖验证期的惩罚参数网格之验证集 IC
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid",
    height=500,
    width=1100,
    showlegend=False,
    margin=dict(t=70),
)
# 显示文字：配置（按验证 IC 排序）
fig_ic.update_xaxes(title_text="Configuration (sorted by validation IC)", tickangle=-45)
# 显示文字：平均截面 IC（验证期）
fig_ic.update_yaxes(title_text="Mean cross-sectional IC (validation)")
# 显示文字：柱状图按降序列出所有完整覆盖验证期的线性配置及其平均验证 IC，虚线标出零。排名最高的 `{leader['config_name']}`（`{compact(leader['params'])}`）以琥珀色突出，IC 为 `{leader['ic_mean']:+.3f}`。所有柱均在零线以下。
show_plotly_with_alt(
    fig_ic,
    "Bar chart of mean validation information coefficient for every full-coverage linear "
    f"configuration, sorted descending, against a dashed zero line. {leader['config_name']} "
    f"({compact(leader['params'])}) is highlighted in amber at the top of the ranking at IC "
    f"{leader['ic_mean']:+.3f}. Every bar falls below the zero line.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独考察收缩的作用
#
# 柱状图混合了三种估计器。只沿 Ridge 的惩罚强度观察 IC，就能把收缩效应分离出来：估计器、特征、折均固定，仅 `alpha` 改变。各配置的 alpha 从实际声明的参数读取，不从名称猜测，因而曲线反映实际拟合内容。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(
        alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64),
    )
    .drop_nulls("alpha")
    .sort("alpha")
)
if ridge.height:
    log_alpha = np.log10(ridge.get_column("alpha").to_numpy())
    ridge_ic = ridge.get_column("ic_mean").to_numpy()
    peak = int(np.argmax(ridge_ic))
else:
    # 显示文字：所有已声明标签都没有 Ridge 配置，因此没有可绘制的惩罚强度遍历。此节能显示哪些估计器由 config/training/*.yaml 菜单决定。
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# 惩罚网格跨越十个数量级，采用对数轴解读。

# %%
if ridge.height:
    fig_alpha = go.Figure(
        go.Scatter(
            x=log_alpha,
            y=ridge_ic,
            mode="lines+markers",
            line=dict(color=COLORS["blue"], width=2),
            marker=dict(size=8, color=COLORS["blue"]),
        )
    )
    fig_alpha.add_trace(
        go.Scatter(
            x=[log_alpha[peak]],
            y=[ridge_ic[peak]],
            mode="markers",
            marker=dict(size=15, color=COLORS["amber"]),
            showlegend=False,
        )
    )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：岭回归 IC 随惩罚强度的变化，横跨十个数量级
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude",
        height=500,
        width=900,
        showlegend=False,
        margin=dict(t=70),
    )
    # 显示文字：log₁₀(α)（岭回归惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均截面 IC（验证期）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    # 显示文字：折线图展示平均验证 IC 随岭回归惩罚强度常用对数的变化，虚线标记零。整条曲线均低于零，惩罚增强时向零上升，在琥珀色标出的 1e`{int(round(log_alpha[peak]))}` 处达到最大值。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of the "
        "Ridge penalty, against a dashed zero line. The curve sits below zero across the grid and "
        f"rises towards zero as the penalty strengthens, reaching its maximum at "
        f"1e{int(round(log_alpha[peak]))} marked in amber.",
    )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 应关注什么
#
# **没有一个配置超过零，收缩最强的最为接近零。** Ridge 曲线随惩罚增强向零上升。这正是惩罚的剩余作用仅是抵消未惩罚拟合所学结果时应有的形状。惩罚足够大的线性模型趋向预测常数，而常数与其他变量的秩相关无定义。曲线正朝零靠近；如果“改善”只意味着这样靠近零，就没有证据支持模型原来学到的排序。
#
# **与特征相比，目标的形态能解释更多。** 回看第 4 节的直方图。最小二乘通过选择系数缩小预测收益与实现收益间的平均平方距离。因此，亏损百分之九千的仓位对目标的贡献约为亏损百分之二十时的二十万倍。拟合几乎都在描述左尾，即试图预测哪些跨式组合会惨遭巨亏。信息系数却只问仓位次序是否正确，在这个问题中，灾难性亏损和轻微亏损可能是相邻名次。平方误差和秩相关本身都是合理选择，但在这里衡量的几乎各不相干，整个网格展示了二者可能相距多远。
#
# **这是工具本身的性质。** 卖出期权收益封顶、亏损无界，正是卖出保险的经济含义。可以对标签缩尾、改用排序，或选择不对残差平方的损失函数；每一种都是意义不同的新实验，不应暗中替换。线性阶段表明，未经变换的目标与平方误差拟合在此不能组合出有用的排序模型。在让更灵活的模型处理同一组合前，先知道这一点很重要。
#
# **只有两个折，其中一个是 2020 年。** 当年卖出波动率者实际遭遇了自己收取风险补偿正为了承担的那类事件。验证证据的一半来自主导拟合目标的分布区域，仅凭两折无法分辨是特征较弱，还是窗口缺乏代表性。
#
# **这里没有选择策略。** IC 衡量仓位排序，不能推断扣除成本后是否赚钱。本例两者的差距比书中其他案例更大：无论排序对错，卖出跨式时仍收取权利金，而一个月期期权的买卖价差本身就可能决定最终盈亏。下游根据本笔记本刚发布的集合在 [`12_backtest`](12_backtest.ipynb) 中产生的验证回测夏普比率作选择。
#
# **已知局限。** IC 是逐日秩相关的均值，未校正一个月持有期造成的观测重叠。网格在固定特征和固定折的情况下仅沿惩罚强度一维遍历。所有数字都来自验证折，而案例进行到此时，这些折早已被多次查看。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 对同一目标拟合梯度提升。沿用平方误差时，它同样易受左尾影响，因此值得观察的并非排名是否更好，而是额外的拟合自由度是否主要用于更精细地描述尾部；那样可能降低损失，却丝毫改善不了排序。
