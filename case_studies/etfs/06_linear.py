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
# <a id="etfs-how-much-regularization-does-a-collinear-feature-set-need"></a>
#
# # ETF：共线特征集需要多强的正则化？
#
# 这个多资产标的池中的 99 只合资格基金，由基于同一价格序列的重叠窗口构建的特征来描述。21 日、63 日和 126 日收益率都用到了相同的收盘价，动量、波动率和振荡指标这几个特征族内部也各有若干近乎重复的特征。这样的设计矩阵具有**共线性**：若干列携带几乎相同的信息，因此许多不同的系数向量对训练数据的拟合效果相近。
#
# 普通最小二乘法无法在这些解之间作出选择。它可能给一个特征很大的正系数，又给一个与之近乎重复的特征很大的负系数，结果能拟合训练窗口，在窗口外却没有预测力。**正则化**的做法是在拟合目标中对系数大小施加惩罚，使模型倾向于将权重分配给相关特征，避免用很大的正负系数相互抵消。惩罚多强才合适，要靠实验回答，这正是本笔记本的目的。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 阅读案例研究为某个标签声明的模型集，说明每个声明名称对应哪个估计器及哪些超参数。
# - 将这些声明与磁盘上的数据对应起来，在拟合之前检查每个配置是否都在相同的标的、日期和折上评估。
# - 在前滚验证折上拟合一个模型总体，为每个配置发布一套完整的验证预测。
# - 区分惩罚对共线特征集的两种作用：让相关特征的回归系数彼此靠拢，或选出少数特征并将其余特征的系数置零；再根据结果判断哪种做法在这组数据上表现更好。
# - 识别较高的信息系数何时源于某个模型可评分的日期少于其他模型，并利用预测覆盖率排除这种假象。
# - 在运行日志的私有副本中运行自己的配置，并将它们与本书提供的配置按相同口径比较。
#
# **书中对应内容**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索统计与运行记录）介绍了本笔记本写入的运行日志。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已建立前滚验证折。
#
# **写入内容**：每个配置对应一次训练运行和一套完整的验证预测，登记在 `run_log/registry.db` 中，产物存放在 `run_log/training/` 和 `run_log/predictions/` 下，共同归入一个具名总体。[`14_backtest`](14_backtest.ipynb) 读取该总体，将每个成员与等权基准进行回测比较，再根据验证期回测夏普比率作出选择。**选择在回测阶段进行。** 本笔记本按信息系数为配置排名，以展示正则化对共线特征集的作用。该排名不决定选用哪个配置。

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 线性模型总体。
"""Fit the declared ETF linear-model population on the walk-forward validation folds."""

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
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 哪些标签，哪些模型
#
# 标签是模型要预测的量。本案例在 `config/setup.yaml` 中定义了两个标签：`fwd_ret_21d` 表示决策日后 21 个交易日的总收益率，`fwd_ret_5d` 表示随后五个交易日的总收益率。策略章节采用 21 个交易日的交易期限，因此 21 日标签是主标签。保留五日标签作为变体，是为了单独考察预测期限的影响。
#
# **本笔记本拟合每个已声明标签对应的模型。** 每个标签的训练菜单位于 `config/training/{label}.yaml`，其中按模型族列出要为该标签拟合的具名配置。本笔记本拟合这些配置的并集。没有菜单文件的标签没有声明任何配置，也就没有模型要拟合。下方列出的是声明了线性模型的标签。
#
# 在同一次运行中分别为两个标签拟合模型，才能直接并列查看两个期限的结果。这仍不是一项受控实验：两个标签在 `config/setup.yaml` 中各有自己的净化缓冲期，分别为 `21D` 和 `5D`，因此折边界和合资格的数据行也不同。下文比较的是分别针对两个标签的实验方案，而非同一方案在两个期限下的结果。若每次只运行一个标签，即使这样的对照也要手工汇总两次运行的结果；在完成这项工作之前，变体仍然只是声明了，却没有相应的拟合结果。`LABELS` 可在需要时将运行范围限制为一个子集，默认涵盖菜单声明的全部内容。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的各名称都解析到共享目录 `case_studies/config/{model_type}/` 中的预设文件，其中保存相应配置的超参数。下表汇集上述每个标签的菜单，列出各名称对应的估计器类及构造该类所用的参数。若要修改实际运行内容，请编辑菜单或预设。
#
# 网格涵盖两类常见惩罚：
#
# - **Ridge 岭回归**惩罚系数平方和，使相关特征的系数相互靠拢，所有特征均保留。惩罚强度由 `alpha` 设定。在网格上让 `alpha` 以十倍为阶梯跨越十个数量级，因为合适的数值取决于设计矩阵的尺度与共线性，两者都无法预先确定。
# - **Lasso** 惩罚系数绝对值之和，使部分系数精确等于零，因而可以选择特征。**ElasticNet 弹性网**混合了两种惩罚。
#
# Lasso 和 ElasticNet 用 `alpha_frac` 表达相对惩罚强度。对于每一折，基于它自己的数据计算阈值 $\alpha_{\max}$，即恰好能使所有系数都归零的最小惩罚。`alpha_frac` 给出实际施加的阈值比例，使同一预设 `alpha_frac` 在每一折具有相同的相对含义；用固定的绝对惩罚则会因折而异。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 与 `CONFIG_NAMES` 都会限制拟合范围，因此精简运行的成员清单不同于正式总体。总体一经写入不可变，精简运行必须以独立名称发布，否则可能在空工作区中用正式名称登记不完整的快照，而已有正式总体时，登记系统会拒绝写入。将加载的行与完整的声明目录比较，可发现两个参数中任何一个造成的缩减，并即时说明，免得直到若干单元之后才收到有关哈希的报错。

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
# ## 2. 将声明与数据对应
#
# 菜单项说明拟合哪个估计器，却未说明目前有哪些特征列、前滚折边界以及哪些标的—日期对同时有特征和标签。**解析**请求会查明这些细节：读取标签和特征文件，按 `config/setup.yaml` 的前滚参数推导折边界，确定每次拟合应预测的确切记录，并将依赖数据的超参数换算为实际采用的数值。以 Lasso 为例，就是每折的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读输入，不拟合模型，因此可在计算开始前检查计划。留意以下三点：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 均一致。** 它们分别表示设计矩阵的宽度、ETF 数量和待预测的标的—日期对数量。此处各配置读同一特征矩阵，一行不同意味着该配置在不同样本上衡量，无法与相邻配置直接比较。
# - **各处的 `folds` 相同**，且等于 `05_evaluation` 设定的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 末尾留出期只在案例结束时评分一次；如在此可见，便意味着它曾参与选择。
#
# 每行还包含 `training_hash`，表示该次计算的标识，由所有能够改变结果的输入推导。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明标识包括什么及其作用。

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
# ## 3. 拟合候选总体
#
# `run_model_population` 拟合每个解析完成的请求。对一个请求，它遍历全部折，并在每折中：
#
# 1. 选取该折训练窗口内的行。
# 2. 用训练窗口内各列的中位数填补相应缺失特征，再将每列标准化到均值为零、方差为一。两种变换都只用训练行估计参数，再应用到验证行，避免验证信息进入拟合。
# 3. 使用为本折解析出的参数拟合估计器。
# 4. 对本折验证行作预测。
#
# 将分折预测拼成覆盖整个验证期的序列，即前滚预测集：每个日期都由只看过该日以前数据的模型预测。随后写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测值，以及由预测计算的指标。每完成一个配置就写入，因此中断只会损失正在计算的配置。
#
# 本书所有拟合线性模型的案例都调用同一个执行器，以保证可比性。与梯度提升或神经网络不同，线性模型没有值得分别评分的中间训练状态。每种配置只有一次拟合和一个检查点，也没有学习曲线可画。
#
# **该调用发布的是候选总体**，即一个具名、不可变的预期预测集清单。在首次拟合前便根据解析后的规格计算并记下清单，结束后各成员必须存在且完整。这样才能界定下游比较：`14_backtest` 回测这个总体，而非登记库中偶然已有的预测。某配置如抛出异常，整个调用视作失败，以免发布一个缺少成员的总体；已经完成的配置仍然登记在库中，重跑只补缺少的部分。
#
# `SUPERSEDES_POPULATION` 指明本次运行要替代的总体哈希。总体由预测标识组成，改变估计器参数或配置菜单等任何影响训练标识的事项，都会在同一名称下形成不同总体。未指明替代哪份快照时，登记库会拒绝写入。这份版本沿革是区分各代的唯一记录。
#
# 默认留空，发布本总体时则将上代哈希作为参数传入。前代哈希参与快照自身的哈希计算；总体登记系统会拒绝不合适的值。因此没有一个默认值能同时满足两种情况：重现发布版总体的运行必须收到原发布运行所用的哈希，而面对全新登记库的首次运行必须留空。`run_log/` 没有随仓库提供，读者首次运行面对空库，任何非空的替代标识都会被直接拒绝。这就是默认留空、只让需要它的那次运行携带哈希的原因。
#
# 精简运行也将该项留空。精简总体随写入它的工作区一并丢弃，没有需要延续的版本沿革。
#
# 默认名称定义了与下游笔记本的约定：`13_model_analysis` 和 `14_backtest` 都按名称解析该总体。因此缩减成员集的运行必须提供独立名称。

# %%
population_name = POPULATION_NAME or "etfs-linear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 并非零。所有标识都按输入重新推导，登记库已有匹配行，因此执行器直接返回原结果。原样重跑的耗时只是读取数据。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。如需加入自己的运行，可在工作区中打开该研究。工作区拥有独立的登记库及产物，仍使用相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_21d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 只拟合菜单已声明内容的子集；传入未声明名称会抛出异常，不会悄悄少拟合几个模型。若要添加新配置，在 `case_studies/config/ridge/ridge_a3.0.yaml` 中新增预设，并在标签菜单的 `linear:` 下列出 `ridge_a3.0`。编辑现有预设会改变其配置标识，结果将作为新行与原结果并列。
#
# 请为运行分配独立的 `population_name`：每个名称永久指向一组成员，复用于不同集合就会报错。下游环节都读取登记库，因此在自己的工作区内，新预测能够与已发布预测按相同口径入选和回测。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)，包括如何先在缩小的标的范围上预演。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记库读回，每个配置一行。`ic_mean` 表示**信息系数**：在各验证日期按模型预测与随后实现的收益分别给 ETF 排名，求两种排名的相关性，再对验证期的每日相关取平均。它衡量资产排序是否准确，零表示没有关系；就有效的股票信号而言，数值在百分之几个是很常见的量级。
#
# `ic_n_days` 表示有多少个验证日的相关系数有定义，解读时不能略过。若某模型只剩一两个非零特征系数，某些日期给各 ETF 的预测几乎相同；常量没有有定义的秩相关，这些日期也无贡献。因此，模型的 `ic_mean` 是在比其他配置更少、并且由它碰巧尚未退化的日期组成的样本上取平均，不能直接与完整样本的结果相比。`full_coverage` 标明哪些配置覆盖了所有日期。
#
# **须按标签分别判断覆盖率。** 两种期限本来就不具有相同的可评分验证日期数。21 日标签会比五日标签更早触及远期窗口末端，在拟合之前就少了一些日期。若统一与全局最大值比较，整个 21 日网格会因与模型无关的原因被误判为不完整。参照值取每个标签自身的最大值，`full_coverage` 表示在该标签提供的每个日期都得到测量。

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
# 列出下图未纳入的配置，并将实际评估日期数与其标签的最大值并列。空表表示每个配置都在其标签提供的所有日期上评分。

# %% tags=["results"]
catalog.with_columns(label_dates=pl.col("ic_n_days").max().over("label")).filter(
    ~pl.col("full_coverage")
).select("label", "config_name", "model_class", "ic_mean", "ic_n_days", "label_dates")

# %% [markdown]
# <a id="what-each-horizon-reached"></a>
#
# ### 各期限取得的最好结果
#
# 每个标签一行，只统计该期限实际绘入图中的配置。下文的期限比较读取此表，所引数字来自同一子集。`best_ic` 是该期限最高的完整覆盖结果；当该期限内覆盖不全的配置在较少日期上取得更高分时，它就低于该期限所有配置中的最高 IC。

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
# ### 不同惩罚强度的排名
#
# 每个标签单独成图，用来读同一参数网格在各期限上的表现。只绘制覆盖其标签全部验证日期的配置；覆盖不全者已在上表以 `full_coverage` 为假列出，其 IC 基于不同日期集合，故不绘制。零线是重要参照，低于零的条表示该模型的样本外排序平均指向了错误方向。
#
# **每幅图使用自己的纵轴刻度**，因为不同期限的 IC 量级有别，共用刻度会将数值较小的面板压成一条线。可在每幅图内比较排名形状，跨面板比较时则应用具体数字。
#
# **两幅图中各配置顺序相同**，都按主标签的表现排列。若分别排序，不论数据如何，两图左端都各是不同的最佳配置，看起来容易相似。同序排列后，一幅图若由左向右下降，就表示该期限与主标签的排名相似；若非如此，说明在一个期限有用的惩罚强度可能在另一期限不合适。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 将声明的参数转换为图题中的直观表述：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a title: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 若拟合了主标签，就将其放在首位。若子集运行不含主标签，就按实际拟合的标签排列面板。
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
# 显示文字：配置（按 `{order_label}` 的验证 IC 排序）
fig_ic.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
# 显示文字：完整覆盖配置的验证 IC，按标签比较惩罚网格
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=320 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
# 从数据计算跨度，以保持图表替代文字与实际结果一致。
panel_ic = {
    label: full.filter(pl.col("label") == label).get_column("ic_mean") for label in panel_labels
}
panel_spans = ", ".join(
    f"{label} from {panel_ic[label].min():+.3f} to {panel_ic[label].max():+.3f}"
    for label in panel_labels
)
# 显示文字：上下排列的条形图展示线性模型惩罚网格的平均验证信息系数，每个标签一个面板，各配置的顺序均按 `{order_label}` 的排名确定。各面板独立设定纵轴，范围为 `{panel_spans}`，零点以虚线标出。全图最高条为 `{leader['label']}` 标签上的 `{leader['config_name']}`（`{compact(leader['params'])}`），IC 为 `{leader['ic_mean']:+.3f}`，以琥珀色突出。
show_plotly_with_alt(
    fig_ic,
    "Stacked bar charts of mean validation information coefficient across the linear penalty "
    "grid, one panel per label and the configurations in the same order in each, that order "
    f"being their ranking on {order_label}. Each panel carries a dashed zero line and its own "
    f"vertical scale, spanning {panel_spans}. The highest bar anywhere is "
    f"{leader['config_name']} ({compact(leader['params'])}) on {leader['label']} at IC "
    f"{leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="whether-the-ranking-transfers-between-horizons"></a>
#
# ### 配置排名能否跨期限延续
#
# 将各面板按同一顺序排列便于提问，而这里提供数值回答：在两个标签都绘制了的配置中，计算两种排序之间的秩相关。若为一，表示两个期限在整个网格的排名相同；若为零，一个期限的排序就不能说明另一个。


# %% tags=["results"]
def rank_transfer(label_a: str, label_b: str) -> dict:
    # 中文说明
    # 两个标签的配置排名之间的秩相关，仅取两者均绘入图中的配置。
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
# ### 单独考察收缩的作用
#
# 条形图混合展示了三种估计器。单看 IC 如何随岭回归惩罚强度变化，可以隔离出收缩的影响：估计器、特征和折都保持不变，只有 `alpha` 改变。每个配置的 alpha 都从其声明的参数中读取，而非从配置名称中解析，因此曲线反映的是拟合时实际使用的参数值。
#
# 每个标签一条曲线，两个期限的结果画在同一组坐标轴上。在同一次运行中针对两个期限分别拟合模型，正是为了比较：两个期限下效果最好的惩罚强度是否相同，两条曲线的形状又是否一致。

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
    # 每个标签一种颜色。若颜色不够而循环使用，两个标签和图例色块就会同色，无法区分，因此这里会直接报错。
    curve_colors = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["amber"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
    ]
    if len(ridge_labels) > len(curve_colors):
        raise ValueError(
            f"{len(ridge_labels)} labels carry a Ridge sweep but only {len(curve_colors)} "
            "distinct line colours; add colours rather than letting two labels share one"
        )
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
                line=dict(color=curve_colors[index], width=2),
                marker=dict(size=7, color=curve_colors[index]),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[ridge_ic[peak]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=curve_colors[index],
                    line=dict(width=2, color=COLORS["neutral"]),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：分标签比较岭回归 IC 与惩罚强度，横跨十个数量级
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude, by label",
        height=520,
        width=900,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)（岭回归惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：平均截面 IC（验证期）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    peak_text = ", ".join(
        f"{label} at 1e{int(round(peaks[label][0]))} (IC {peaks[label][1]:+.3f})"
        for label in ridge_labels
    )
    # 从拟合值读取各曲线相对零点的位置，使说明与生成图表的实际运行一致。
    sides = {
        label: ridge.filter(pl.col("label") == label).get_column("ic_mean")
        for label in ridge_labels
    }
    if all((values > 0).all() for values in sides.values()):
        placement = "Every line sits above zero across the grid"
    elif all((values < 0).all() for values in sides.values()):
        placement = "Every line sits below zero across the grid"
    else:
        placement = "The lines cross zero within the grid"
    # 显示文字：折线图展示平均验证信息系数与岭惩罚的常用对数之间的关系，每个标签一条曲线，虚线标出零点。`{placement}`。每条曲线的峰值用圆圈标出：`{peak_text}`。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label, against a dashed zero line. "
        f"{placement}. The peak on each line is ringed: {peak_text}.",
    )
else:
    # 显示文字：已声明的标签均未指定 Ridge 配置，因此没有可绘制的惩罚扫描。该节可显示哪些估计器取决于 config/training/*.yaml 中的菜单。
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **岭回归曲线出现单峰，是设计矩阵存在共线性的特征。** 惩罚太弱、约束尚未起作用时，曲线平坦；随着收缩开始把成组的近重复特征归到共同方向上，曲线上升；当惩罚强到连信号也随噪声一起削弱时，曲线下降。在峰值附近，稠密收缩的作用近似于向主成分方向作软投影。峰值与无正则化 OLS 之间的 IC 差距，反映了多重共线性原先掩盖的那部分信号。如果特征集接近正交，同一条曲线就会近乎平坦。在自己的数据上投入资源进行网格搜索前，值得先作这一比较。
#
# **解读排名时要结合覆盖列，否则会受到误导。** 最强的 L1 惩罚配置在表中取得了最高的原始 IC，却无法与其余配置直接比较。它们在若干折中将除一两个特征外的所有系数置零，在相应日期给出的预测近乎恒定，因而这些日期没有相关系数计入均值。它们的 IC 仅在预测尚未退化的日期上取平均。忽略 `ic_n_days`，这张表看起来像是在说硬性特征选择胜出；结合这一列来看，表中显示的是这些配置在部分样本上失效。如果用于计算均值的样本由模型自身决定，所得指标就失去了作为比较尺度的意义。
#
# **在相同日期上评估的配置中，本例的稠密收缩优于稀疏选择。** 当特征彼此相关，而非多数特征都与目标无关时，这一结果符合预期：信息并不集中在一个很小的子集中，因此舍弃特征也会损失信号。如果设计矩阵很宽，而且真正有用的特征很稀疏，即大量无用列中只有少数列含有信息，比较结果通常会反过来。因此网格同时纳入了两种惩罚。
#
# **这些结果不决定选用哪个配置。** IC 衡量预测能否正确地给资产排序。按预测交易的策略在计入换手带来的交易成本后能否赚钱，是另一个问题。一个配置可能在排序上胜出，却在盈利上落败：即使信号排序准确，若每次再平衡都要重新调整组合，交易成本也可能耗尽其优势。[`14_backtest`](14_backtest.ipynb) 会在本笔记本刚发布的模型总体中，按验证期回测夏普比率作出选择。
#
# **已知局限。** 这里的 IC 是每日秩相关的平均值，未对 21 日重叠收益造成的序列依赖作调整，因此只能用于诊断排序表现，不能作为统计检验。`05_evaluation` 对单个特征作了相应的统计推断。网格在特征和折均固定的条件下只扫描惩罚强度，因而无法揭示惩罚强度与特征或折之间的交互作用。这里所有数字都来自验证折，而案例研究进行到本笔记本时，这些折已经被反复查看过。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 考察梯度提升能否发现线性模型无法表达的交互作用，尤其是 `04_model_based_features` 中的市场压力状态概率是否会改变动量的预测价值。
