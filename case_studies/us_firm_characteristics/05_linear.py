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
# <a id="firm-characteristics-strong-features-and-a-target-that-decides-the-fit"></a>
#
# # 公司特征：特征已有预测力，拟合却取决于目标
#
# 本案例的特征并非为本书专门设计。它们是资产定价文献三十年来整理出的公司横截面特征，包括多种价值指标（`BEME`、`E2P`、`S2P`、`CF2P`）、盈利能力（`ROA`、`ROE`、`OP`、`PROF`）、投资与应计项目（`Investment`、`NOA`、`OA`）、规模（`LME`）、按不同形成窗口衡量的动量（`r2_1`、`r12_2`、`r12_7`、`r36_13`）、反转，以及一组风险和流动性指标（`IdioVol`、`Resid_Var`、`Variance`、`Spread`、`Beta`）。每项特征都有已发表的研究支持，表明它能对股票月收益作横截面排序。
#
# 这是本书各案例中特征本身已有充分依据的一个，因此本笔记本可以提出比“这些特征能否预测收益”更明确的问题。`04_evaluation` 已逐项筛查这些特征，结果与文献预期一致。**这里要问的是，把全部特征同时放进线性模型拟合，会得到什么结果？事实表明，答案取决于预测目标。**
#
# 美国个股月收益的横截面分布给回归拟合带来困难。大多数股票只涨跌几个百分点，少数股票的价格却会涨到原来的数倍。`02_labels` 直接测量了这种分布的峰度，本案例的缩尾变体也由此而来。在看结果前，值得先说明这对本笔记本的具体影响。线性模型通过**最小化平方误差**进行拟合，因此，一只取得数倍收益的股票对目标函数的贡献随其收益的平方增长。本笔记本报告的**信息系数**则是秩相关，这只股票只算数千个观测中的一个。两者衡量的目标不同，第 6 节将据此解读结果。
#
# 与本书其他案例一样，设计矩阵也存在冗余，包括四个动量窗口、三种方差指标、六个综合指标，以及四个由已有列构造的显式交互项。因此，这里也需要扫描惩罚强度。**正则化**在拟合目标中加入对系数大小的惩罚。合适的惩罚强度需要通过实验确定，本笔记本试验的强度跨越十个数量级。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 阅读案例为某个标签声明的模型集合，指出每个名称对应的估计器和超参数。
# - 将这些声明与磁盘上的数据绑定，在拟合前核实所有配置都将在相同的公司、月份和折上接受评估。
# - 在向前滚动的各折上拟合一组候选模型，为每种配置发布一套完整的验证期预测。
# - 解释平方误差拟合与秩相关为何会对同一模型给出不同判断，并识别导致分歧的分布形态。
# - 区分哪些结果反映了特征的作用，哪些反映了预测目标的作用。
# - 运行自己的配置，将结果写入运行日志的私有副本，并按与本书所附配置相同的标准进行比较。
#
# **书中对应内容：** 第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件：** [`02_labels`](02_labels.ipynb) 已构造月收益及其缩尾变体，[`03_financial_features`](03_financial_features.ipynb) 已写出公司特征，[`04_evaluation`](04_evaluation.ipynb) 已建立向前滚动的各折并逐项筛查特征。
#
# **写入内容：** 每种配置产生一项训练运行和一套完整的验证期预测，均归入一个具名候选集合。记录写入数据库 `run_log/registry.db`，训练产物和预测文件分别存放在 `run_log/training/` 和 `run_log/predictions/` 下。[`11_backtest`](11_backtest.ipynb) 读取该集合，将每个成员与等权基线进行回测比较，并按验证期回测夏普比率作出选择。**选择在回测环节进行。** 本笔记本按信息系数给配置排名，只为展示正则化对这组特征的影响，该排名不参与选择。

# %%
# 中文说明
# 在向前滚动的折上拟合已声明的公司特征线性模型候选集合。
"""Fit the declared firm-characteristics linear-model population on the walk-forward folds."""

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
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 使用哪个标签，拟合哪些模型
#
# 标签是预测对象。本案例在 `config/setup.yaml` 定义三个标签。主标签 `fwd_ret_1m` 为决策日后一个月的个股总收益，也是策略章节的交易周期。`fwd_ret_1m_win` 是按每月横截面两端缩尾的同一收益，`fwd_class_1m` 是分类变体，询问收益落入哪一组。`02_labels` 构造三者，并展示原始与缩尾收益在尾部的差距。
#
# **本笔记本在一次运行中拟合全部三个标签。** 各自的训练菜单位于 `config/training/{label}.yaml`，逐模型族列出需拟合的具名配置，三个网格一起组成候选集合。代码中三个标签地位相同；下面先读主标签，仅因为策略章节按该周期交易。

# %%
declared_labels(study, "linear")

# %%
primary = primary_label(study)
primary

# %% [markdown]
# 菜单中的各名称对应共享目录 `case_studies/config/{model_type}/` 中的预设文件，其中列有配置的超参数。下表列出各个标签的全部菜单项，将名称解析为实际估计器类及其构造参数。要更改运行内容，应编辑菜单或预设。
#
# 网格覆盖两种惩罚形状：
#
# - **岭回归（Ridge）**惩罚系数平方和，使相关特征的系数彼此靠近，保留所有特征；`alpha` 决定强度。网格让 `alpha` 按十倍步长跨越十个数量级，因为合适的值取决于设计矩阵的尺度与共线性，两者事前均未知。
# - **套索回归（Lasso）**惩罚系数绝对值之和，可将部分系数压到精确的零，从而选择特征。**弹性网（ElasticNet）**混合上述两种惩罚。
#
# 这里的 Lasso 与 ElasticNet 用 `alpha_frac` 表示惩罚，而非原始强度。各折按自己的数据计算临界惩罚 $\alpha_{\max}$，即恰好将全部系数压至零的最小惩罚。`alpha_frac` 为实际采用的临界值比例，使同一项 `alpha_frac` 声明在不同折上含义一致；固定原始强度则做不到。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 均会缩小拟合范围；缩减运行与正式集合声明的成员不同。候选集合写入后不可变，因此缩减运行必须用自己的名称发布，否则新工作区会以正式名称登记残缺快照，已有完整集合的登记库则会拒绝。比较按 `(label, config_name)` 对进行，仅比较行数无法识别行数相同但成员不同的子集。这里立即说明原因，免得数个单元格后才出现含糊的哈希错误。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared label-configuration pairs, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )


# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 菜单仅指定拟合哪种估计器，没有说明当前文件有哪些特征列、向前滚动的折如何划界，以及哪些公司–月份同时具有特征与标签。**解析**请求时会读取标签和特征文件，根据 `config/setup.yaml` 的参数计算折边界，确定每次拟合预期预测的精确行，并为数据依赖的超参数求实际值；例如 Lasso 在各折使用该折的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，因此正式拟合前便可检查下面的计划。重点核对三件事：
#
# - **各行的 `feature_count`、`eligible_entities` 与 `eligible_rows` 均应一致。** 分别是设计矩阵宽度、样本中曾出现的公司数，以及要预测的公司–月份对数。所有配置读取同一特征矩阵，某行若不同，就说明其评估样本与相邻配置不同，结果不可直接比较。`eligible_entities` 统计整个时期的公司数；公司会上市与退市，因此典型月份的公司数只是该总数的一部分。
# - **各行的 `folds` 应相同**，且与 `04_evaluation` 所建立的向前滚动划分数一致。
# - **`validation_start` 与 `validation_end` 界定开发样本范围。** 封存的末段将在案例最后只评分一次。若它在此处出现，就表示已经被用来做某种选择。
#
# 各行也带有 `training_hash`，它是根据所有能改变结果的因素推导的计算标识。[`RUN_LOG.md`](../RUN_LOG.md#identity) 介绍其组成及用途。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="05_linear",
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
# ## 3. 拟合候选集合
#
# `run_model_population` 拟合每个已解析请求。对一个请求逐折执行，在各折中：
#
# 1. 取该折训练窗口内的行；
# 2. 用训练窗口内各列中位数填补缺失特征，然后逐列标准化为均值零、方差一。两步都只在训练行上拟合，再应用于验证行，避免验证窗口的信息进入拟合；
# 3. 使用该折已解析的参数拟合估计器；
# 4. 预测该折的验证行。
#
# 各折的预测拼接成覆盖整个验证期的一条序列。向前滚动的预测集意味着每个月的预测都只由见过以往数据的模型作出。运行随后写入一行 `training_runs` 和拟合系数、一行 `prediction_sets` 和预测本身，以及由预测计算的指标。每个配置分别写入，因此中断只影响正在执行的配置。
#
# 各案例拟合线性模型时共用同一运行器，因而有助于结果比较。线性模型通常没有值得分别评分的中间状态，每种配置只拟合一次，也只有一个检查点，没有相应的学习曲线。
#
# **先解析再运行的方式决定了拟合顺序。** `run_model_population` 有两条路径。将未解析请求或据此建立的计划交给模型族的批量运行器，会以折为外层、配置为内层，一次只需保留一份已准备的折。本笔记本在下方传入已解析请求，则每次拟合一个配置，各自准备需要的折。先解析使上表可显示 `eligible_entities` 及真实边界，这些数只有读取数据后才存在。[`07_tabular_dl`](07_tabular_dl.ipynb) 作了相反取舍，并在相应位置说明。
#
# **该调用发布的是候选集合**，即一份有名称、不可变的预测集清单，
# 将要产生的预测集。首次拟合前从解析出的规格计算并记录清单，随后要求每个成员都存在且完整。这样下游比较才有明确范围：`11_backtest` 回测这一集合，而非登记库中碰巧存在的预测。因此某配置出错会使整个调用失败，避免发布少一个成员的集合。已完成的结果继续登记，重跑时只需补齐缺项。

# %%
population_name = POPULATION_NAME or "us_firm_characteristics-linear-validation-v1"
# 只有该名称下已有一个版本时，声明的哈希才有意义。对预览运行、读者在空 `run_log/` 上进行的首次正式运行，以及使用调用方自选 `POPULATION_NAME` 的运行，若仍传入该哈希，`OfficialPopulation.create` 均会拒绝。解析逻辑由共享代码负责，笔记本无需按层级分支。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=supersedes
)

# 运行器由多个模型族共用，各路径的诊断可能不同，只有每次运行都记录了折数才打印下面的分类计数。线性模型的批量拟合、单请求拟合和整体缓存读取都会记录 `fitted_folds` 与 `reused_folds`，因此本集合会打印这项分类。保护逻辑面向共享运行器：TabM 整体从缓存读取时只记录 `reused`，无折清单，潜在因子运行器则没有相关记录。直接索引会抛出 `KeyError`，默认填零则会把没记录错报成所有折均来自缓存，读者也无法将其与测量值区分。
with_folds = [item for item in execution.diagnostics if "fitted_folds" in item]
# 显示文字：已拟合或从登记库取回的配置数：`{len(execution.runs)}`
print(f"{len(execution.runs)} configurations, fitted or served from the registry")
if with_folds and len(with_folds) == len(execution.diagnostics):
    fitted = sum(len(item["fitted_folds"]) for item in with_folds)
    served = sum(len(item["reused_folds"]) for item in with_folds)
    # 显示文字：实际拟合的折数：`{fitted}`，从登记库取回的折数：`{served}`
    print(f"folds fitted: {fitted}, folds served from the registry: {served}")
else:
    # 显示文字：`{len(execution.diagnostics)}` 次运行中有 `{len(with_folds)}` 次记录折数，因此不报告拟合与从缓存取回的分类数
    print(
        f"{len(with_folds)} of {len(execution.diagnostics)} runs recorded fold counts, "
        "so the fitted-against-served split is not reported"
    )
# 显示文字：候选集合 `{population.name}`：`{len(population.members)}` 组预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时每种配置均由登记库提供。根据输入重新推导标识后，就能找到并返回已有的匹配行，无需重新拟合。因此不改动地重跑只需花读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 发布的运行日志只读。要新增运行，请在工作区打开案例；工作区有自己的登记库和产物，同时读取相同的标签与特征：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_1m"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 可拟合菜单的一个子集。给出未声明的名称时会报错，避免比要求少拟合几个模型却不作提示。新增配置时，在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并将 `ridge_a3.0` 列在标签菜单的 `linear:` 下；修改原有预设会改变配置标识，结果在旧行旁新增一行。
#
# 给运行指定自己的 `population_name`：一个名称永久对应一组成员，换成另一组成员复用同名会报错。下游直接读登记库，因此在你的工作区中，这样生成的预测与发布的预测按同等规则选择和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 还说明如何先在缩小的股票池中演练。

# %% [markdown]
# <a id="4-what-the-targets-look-like"></a>
#
# ## 4. 预测目标是什么样的
#
# 在查看模型前先看目标本身，因为下面的结果取决于它们的分布。每个观测为一家公司的单月总收益。频数轴采用对数刻度，否则为了容纳右尾，主体部分几乎会挤到同一根柱中。
#
# 原始分布不对称且为厚尾。股票最多跌光，收益下限为负一；上行没有对应的上限，样本中最大的观测是起始价格的数倍。`02_labels` 量化峰度并据此构造 `fwd_ret_1m_win`，将每月横截面的两端缩尾。
#
# 平方误差拟合中，若某个观测比另一观测离预测远十倍，对损失的贡献就是一百倍。**本次运行在相同折和网格上拟合两个目标**，所以能实际衡量缩尾的影响。

# %% tags=["results"]
regression_labels = [
    label
    for label in declared_labels(study, "linear")
    if not label.startswith("fwd_class") and (LABELS == [] or label in LABELS)
]
label_series = {
    label: study.labels.get(label, execution_tier=EXECUTION_TIER)
    .load()
    .get_column(label)
    .drop_nulls()
    .to_numpy()
    for label in regression_labels
}

summary = pl.DataFrame(
    [
        {
            "label": label,
            "observations": int(values.size),
            "minimum": float(values.min()),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "maximum": float(values.max()),
            "standard_deviation": float(values.std()),
            "share_above_1": float((values > 1).mean()),
        }
        for label, values in label_series.items()
    ]
)
summary

# %%
fig_label = go.Figure()
series_colors = [COLORS["blue"], COLORS["copper"], COLORS["slate"]]
for index, (label, values) in enumerate(label_series.items()):
    fig_label.add_trace(
        go.Histogram(
            x=values,
            nbinsx=140,
            name=label,
            marker_color=series_colors[index % len(series_colors)],
            opacity=0.6,
        )
    )
fig_label.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：两个收益目标的区别在于是否对每月横截面的两端缩尾
fig_label.update_layout(
    title="Clipping each month's tails is what separates the two return targets",
    height=460,
    width=950,
    barmode="overlay",
    margin=dict(t=70),
    bargap=0.02,
    legend=dict(title_text="Label"),
)
# 显示文字：月度总收益
fig_label.update_xaxes(title_text="Monthly total return")
fig_label.update_yaxes(title_text="Firm-months", type="log")
# 显示文字：两个回归目标的直方图叠加在对数频数轴上，以虚线标出零值。原始月收益在负一有硬下限，右侧却伸出细长的高正收益尾部。缩尾变体只将尾部压回阈值，因而两者主体部分几乎重合，仅在极端值处分开。
show_plotly_with_alt(
    fig_label,
    "Overlaid histograms of the regression targets on a logarithmic count axis, with a dashed "
    "line at zero. The raw monthly return has a hard edge at minus one and a long thin tail of "
    "large positive returns extending far to the right; the winsorized variant is the same "
    "distribution with that tail cut back to the clipping point, so the two are indistinguishable "
    "through the bulk and differ only at the extremes.",
)

# %% [markdown]
# <a id="5-what-the-models-produced"></a>
#
# ## 5. 各模型取得了什么结果
#
# 从登记库读回每种配置与标签各一行。`ic_mean` 为**信息系数**：按各验证月的模型预测与实际收益分别给公司排序，计算两种排名的相关性，再跨月取平均。零表示无关系，正值表示方向正确，负值表示排序相反。
#
# 目录与菜单应同时按 `label` 和 `config_name` 连接。名称只在同一标签的菜单中唯一；例如本案例每个标签都声明了 `ridge_a1.0`，
# - 因此只按名称连接，会使每行结果按声明该名称的标签数成倍复制，表中出现许多 IC 相同的重复项。
#
# `ic_n_days` 统计可定义相关系数的验证月份数。覆盖程度相对于**各标签自身**的最大可评分月份数判断，因此不会仅因某标签月份少而把模型误报为不完整。但在单一标签内部，该检查可识别真实问题：有些模型的系数收缩到只剩一两个特征，导致某些月份对所有公司输出近乎相同的预测；常量没有秩相关，因此最终 IC 可能只在模型自己筛出的月份上平均。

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

present = sorted(set(catalog.get_column("label")))
# 拟合了主标签时，将其排在首位；若缩减运行未包括主标签，各面板就按实际拟合的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，覆盖 `{len(panel_labels)}` 个标签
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
# <a id="the-same-grid-on-each-target"></a>
#
# ### 各目标上的同一网格
#
# 这张表就是实验。特征和折始终一致，两个回归目标也共用二十八种配置，唯一改变的是预测对象。`fwd_class_1m` 另行声明十三个分类器，因为岭回归不针对二元结果；应将这行与另两行作对照，而非视作同一网格中的第三个成员，可从 `configurations` 分辨。重点比较 `n_positive` 与 `configurations`：如果整个网格都落在零的某一侧，反映的就是目标，而非惩罚强度。
#
# 所有三个目标都可计算 `ic_mean`，因此可在同一轴上比较。`auc_monthly` 也可能可算，`auc_scored_against` 解释评分所用目标：`fwd_class_1m` 对自身标签评分，将该列留空；`fwd_ret_1m` 本身没有类别，用同一远期月份所声明的配套方向标签 `fwd_class_1m` 衡量排名信号。这样两行在同样的月份与结果上可比，一个按回归方式，一个按分类方式。`fwd_ret_1m_win` 未声明配套标签，因此无 AUC，空值表示未计算。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.len(),
        scored_months=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_monthly=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚网格的排名
#
# 每个标签一个面板，共用纵轴，便于直接比较标签。只画覆盖其标签全部验证月份的配置。零线尤为重要：柱低于零表示样本外排名方向反了。
#
# 各面板的配置排列顺序始终固定为主标签上的排名，
# - 因此若某面板并非从高到低，就说明该目标改变了网格内部的排序。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 格式化标签所声明的参数：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a label: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 在列之间匹配轴，只有一列时不起作用，各面板会各自缩放。将每行显式匹配至首行，才能使纵向排列的各目标共用同一刻度。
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
    # 若某个标签（例如分类标签）声明了不同的配置，保留这些成员，并追加在共享排序之后。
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
# 显示文字：配置，按其在 `{panel_labels[0]}` 上的排名排序
fig_ic.update_xaxes(
    title_text=f"Configuration, ordered by rank on {panel_labels[0]}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：决定网格落在零值哪一侧的是目标，而非惩罚强度
fig_ic.update_layout(
    title="The target decides which side of zero the grid sits on, not the penalty",
    height=280 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 每个面板实际落在零线哪一侧，应从数据框生成替代文本。过去只拟合一个标签时，“所有柱均为负”才是正确的描述。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
# 各面板是否重叠也应由数据框判断。每个标签覆盖区间 [worst_ic, best_ic]，这里检测任意两个此类区间是否相交。
ranges = by_label.sort("best_ic").select("label", "worst_ic", "best_ic").rows(named=True)
touching = [
    (lower, upper)
    for lower, upper in zip(ranges, ranges[1:], strict=False)
    if upper["worst_ic"] <= lower["best_ic"]
]
separation_text = (
    "no two labels' grids overlap: each label's weakest configuration still beats the best of "
    "every label below it"
    if not touching
    else "; ".join(
        # 交集的起点是两个下界中的较高者。按 `best_ic` 排序只能确定哪个上界较低，无法确定下界顺序；若直接使用 `upper["worst_ic"]`，当上方标签的区间向下延伸得更远时，就会夸大两个网格真正的重叠范围。
        f"{upper['label']} and {lower['label']} overlap between "
        f"{max(upper['worst_ic'], lower['worst_ic']):.4f} and {lower['best_ic']:.4f}"
        for lower, upper in touching
    )
)
# 显示文字：柱图显示所有覆盖完整的线性配置的平均验证期 IC。各声明标签分别成图，共用纵轴，面板中最高柱为琥珀色，其余为深海军蓝，虚线标出零值。各面板均沿用主标签上的配置顺序。数据框中的计数为 `{side_text}`。由同一数据框还可读出 `{separation_text}`。
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label on one shared vertical scale, each panel's "
    "highest "
    "bar in amber and the rest in dark navy, with a dashed zero line across each. The bars are "
    "held in the primary label's ranking order in every panel. Counted from the frame: "
    f"{side_text}. Read off the same frame, {separation_text}.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩的影响
#
# 上面的柱图混合三个估计器。单独沿岭惩罚强度绘制 IC，可以固定估计器、特征与折，只改变 `alpha`，从而分离收缩的影响。alpha 从各配置声明的参数中读取，图中展示实际拟合的数值。每标签一条线，用来判断更换预测目标后惩罚的作用是否相同。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64))
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    fig_alpha = go.Figure()
    for index, label in enumerate(panel_labels):
        series = ridge.filter(pl.col("label") == label)
        if not series.height:
            continue
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        values = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(values))
        color = series_colors[index % len(series_colors)]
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
    # 显示文字：跨十个数量级的岭惩罚强度与 IC
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude",
        height=520,
        width=950,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)（岭惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均横截面 IC（验证期）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    # 显示文字：折线图以岭惩罚的常用对数为横轴、平均验证期 IC 为纵轴，跨十个数量级，每个标签一条线，最高点用琥珀色圈标出，虚线标出零值。曲线间的差距大于任一曲线在整个惩罚范围内的波动，各线在惩罚最强时都下降。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label over ten orders of magnitude, each line's highest "
        "point ringed in amber, against a dashed zero line. The lines are separated from each "
        "other by more than any of them moves across the penalty range, and each falls away at "
        "the strongest penalties.",
    )
else:
    # 显示文字：已声明标签中没有岭回归配置，因此无法绘制惩罚扫描。可展示哪些估计器取决于 config/training/{label}.yaml 中各标签的菜单。
    print(
        "No declared label carries a Ridge configuration, so there is no penalty sweep to "
        "trace. Which estimators this section can show is decided by the per-label menus at "
        "config/training/{label}.yaml."
    )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 值得注意什么
#
# **预测目标决定 IC 的正负，惩罚强度并未改变其符号。** 先看 `by_label`。在相同的折和特征上拟合同样的二十八种配置，仅仅换用另一列远期收益作为拟合目标，两组配置的 IC 就分别落在了零线两侧。岭惩罚强度跨越十个数量级带来的指标变化，也小于更换预测目标带来的变化。
#
# **造成差异的机制在于，拟合与评分衡量的是两种不同的量。** 拟合最小化收益空间中的平方误差。一只价格涨到原来三倍的股票，其实际收益与任何预测值的距离都是普通股票的数百倍，因而主导了拟合时系数的取值。评分指标衡量每月横截面上的秩相关，这只股票只是约两千只股票中排名靠前的一只。拟合过程几乎完全受极端右尾牵引，评分所依据的排序却对尾部收益究竟有多大并不敏感。两种选择本身都没有缺陷，它们回答的是不同的问题。
#
# **`fwd_ret_1m_win` 提供了检验这一机制的对照，本次运行实际测出了它的影响。** 正因为平方误差拟合难以处理个股月收益的横截面分布，`02_labels` 才按每个月自身的横截面分布对两端缩尾。用同一网格拟合缩尾后的收益列，只改变了一个变量，因此 `by_label` 中这两行的差异就给出了上述效应的大小。第 4 节的直方图显示缩尾只触及多么少的一部分数据，表格则显示这一步使结果改变了多少。
#
# **结合 `04_evaluation` 阅读。** 那本笔记本在相同的折上逐个筛查这些特征，发现了文献所描述的横截面排序关系。特征列中确实存在信号。线性模型拟合一个目标时无法提取信号，拟合同一目标的缩尾版本时却能提取出来，这说明差异出在从特征到预测的拟合过程。
#
# **对每个目标，最强的收缩都会损害表现。** 岭回归曲线在大部分惩罚范围内都很平坦，到惩罚最强时才下降。其他案例中收缩有助于缓解共线性，这里的结果恰好相反。相关特征列并非此处拟合表现不佳的原因，因此进一步压低系数幅度，只会削弱拟合本已捕捉到的有限信号，无法解决拟合目标与评分指标不一致的问题。
#
# **这些结果不参与选择。** IC 衡量预测能否给公司正确排序，无法说明按预测交易的策略在计入成本与换手影响后能否盈利。每月对数千只股票再平衡时，换手成本的影响尤为突出。市值最小的公司在这组特征中的 `Spread` 最宽，其纸面排名也最可能难以转化成实际交易。[`11_backtest`](11_backtest.ipynb) 将在本笔记本刚发布的整个候选集合上，按验证期回测夏普比率作出选择。
#
# **已知局限。** 这里的 IC 是月度秩相关的平均值，未校正特征持续性引起的月间相依性，因此只用作排序诊断，不能充当统计检验。`04_evaluation` 对单项特征作了相应的统计推断。这里的网格固定特征和折，只沿惩罚强度这一个维度扫描。所有数值都来自验证折，而案例进行到这本笔记本时，这些验证折已经被反复查看过。
#
# **下一步：** [`06_gbm`](06_gbm.ipynb) 将对相同目标拟合梯度提升模型。它默认也最小化平方误差，因此值得观察的是，改用通过树节点分裂进行拟合的模型后，原始目标与缩尾目标之间的差距是否依然存在。[`10_model_analysis`](10_model_analysis.ipynb) 将用实测结果回答这个问题。
