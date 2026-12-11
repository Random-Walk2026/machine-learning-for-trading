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
# <a id="etfs-what-trees-can-find-that-a-penalty-cannot-and-what-they-give-up-to-look"></a>
#
# # ETF：树模型能发现惩罚回归找不到的什么，又为此付出什么代价？
#
# 在这组案例中，只有 [`06_linear`](06_linear.ipynb) 的线性参数网格取得了明确效果。施加强惩罚的岭回归在完整验证期对 99 只基金的排序显著优于零水平。扫描曲线也提示了原因：特征集存在**共线性**，若干列携带近乎相同的信息。将权重分散于这些近似重复特征的稠密惩罚，可恢复无正则化拟合被正负系数相互抵消所掩盖的信号。
#
# 因此，这里的问题与线性模型一无所获的案例不同。基准已经有效，梯度提升必须超过它，而影响能否超越的两项因素作用方向相反。
#
# **树的优势在于能表示线性模型无法自行表示的交互作用。** 线性模型一般需要先将两列相乘、显式加入乘积项，才能识别交互；树可以在其他特征已定义的区域内再按某个特征分裂，自行发现交互。本案例尤其可能涉及 [`04_model_based_features`](04_model_based_features.ipynb) 给出的市场压力状态概率：平静市场中值得顺势交易的动量，在市场承压时或许要反向交易。给动量设置单一系数无法同时表达两者。
#
# **不利因素在于，共线性给树带来的困难不同于岭回归。** 遇到几列近乎相同的特征，树每次分裂时都要挑一列，究竟选谁几乎随意。岭回归的优势恰好来自*无需选择*，可在相关组中摊分权重，平均掉噪声。贪心分裂则每到一个节点都得选择，还会在各折独立重做这一选择。正是让稠密惩罚适合该特征集的性质，使梯度提升在这里面临困难。
#
# 本篇同时改变三个决定拟合程度的参数维度：
#
# - **容量**由 `num_leaves` 设定，表示一棵树最多可将特征空间切成多少个区域。七片叶子可表达少数条件，63 片则可能划分得过细，只能描述训练窗口本身。对 99 只基金的截面而言，最上端的容量既是候选，也可用来观察失败形态。
# - **损失函数**规定何谓“预测错了”。`mse` 最小化平方误差，`mae` 最小化绝对误差，`huber` 在残差较小时近似平方误差，超过由各折自身标签离散程度决定的阈值后则近似绝对误差。
# - **何时停止**由树的数量决定。与线性模型不同，提升模型每次迭代都有可评估的状态。因此各配置会在训练过程中的十个检查点分别评分。
#
# 第三个维度改变了读结果的方式。**检查点是配置的一部分。** 15 个声明配置，每个测量十个检查点，就得到 150 个候选模型。如果口头上只算 15 个候选，却悄悄为每个选出最佳迭代，就等于把十次评分的最大值当成一次评分来报告。
#
# **学习目标。** 完成本篇后，你将能：
#
# - 说明树集成能够表示哪些惩罚线性模型无法表示的关系，共线特征又会给贪心分裂带来什么代价。
# - 解释提升模型为何每个检查点都有一个结果，而线性模型总共只得到一个结果，以及如何据此计算候选数。
# - 阅读样本外 IC 对树数量的学习曲线，区分仍在学习与开始过拟合训练窗口。
# - 解释损失函数如何体现对标签尾部的假设，并联系基于排名的指标实际奖励什么。
# - 识别事后为各配置挑选最佳检查点也是一种选择，找出正式选择发生的位置。
#
# **书中对应内容**：第 12 章第 12.2 节（GBM 库）及第 12.3 节（提升模型调参）。本笔记本写入的运行日志见第 6 章第 6.7 节（搜索统计与运行记录）。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已建立前滚验证折，[`06_linear`](06_linear.ipynb) 已拟合本篇用于对照的线性模型总体。
#
# **写入内容**：每个配置对应一次训练，每个配置与检查点各产生一组完整验证预测，在 `run_log/registry.db` 中登记、存放于 `run_log/training/` 和 `run_log/predictions/` 下，归入一个具名总体。[`14_backtest`](14_backtest.ipynb) 读取这个总体，再按验证期回测夏普比率筛选。**选择在那一步进行。**

# %%
# 中文说明
# 在前滚折上拟合已声明的 ETF 梯度提升总体。
"""Fit the declared ETF gradient boosting population on the walk-forward folds."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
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
from utils.artifact_specs import resolve_label_horizon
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
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 哪些标签，哪些模型
#
# 标签与线性模型笔记本相同：`fwd_ret_21d` 是决策日期之后 21 个交易日的总收益，五日变体为 `fwd_ret_5d`。两种模型族拟合同样两个目标，才能比较两个总体，前文 `06_linear` 提出的期限问题也能在树集成上复查。每个标签的训练菜单在 `config/training/{label}.yaml`，本篇拟合所有菜单的并集；如只需子集，可用 `LABELS` 限定。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 菜单在 `gbm:` 下列出 15 个具名配置，分别解析到 `case_studies/config/lgb/` 中的预设。网格由两个维度相乘而成：
#
# - **五个容量配置。** `default` 使用库自身的叶子数设置，其余四档分别固定为 7、15、31 和 63。
# - **三种目标函数**，见上文。
#
# 各配置使用相同学习率及提升迭代数，使网格能够隔离容量与损失的影响，不与训练时长混杂。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 均可缩小拟合范围，所得成员集有别于正式总体。总体写入后不可变，精简运行必须使用独立名称。将加载的记录与完整的预设目录对照，两个参数中任一个造成的缩减都可以立即指出，免得到若干单元之后才出现哈希报错。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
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
# 解析会读取标签和特征文件，推导折边界，确定每次拟合应预测的具体行，并将依赖数据的参数换算为实际值。Huber 阈值就是这种参数：它是训练标签标准差的一个比例，所以每一折都要用自身数据解析，实际数值也不同。
#
# 此处尚未拟合，可以先检查计划。请核对四项：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 一致。** 若某行不同，说明该配置使用的样本不同于相邻配置。
# - **各处的 `folds` 相同**，等于前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本**，看不到末尾留出期。
# - **`checkpoints` 是与线性模型计划不同之处。** 它表示每个配置会为多少个训练状态发布预测。乘以配置行数，就是本篇将生成的候选模型数。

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
    "checkpoints",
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
# 1. 取该折训练窗口中的记录。
# 2. 将设计矩阵转换为 LightGBM 使用的精度，保留缺失值。树会让缺失观测沿相应分支传递；若在此填中位数，模型就会看到一条无人实际观测的数值。
# 3. 按声明的迭代次数拟合提升模型。
# 4. 在每个检查点只使用截至该次迭代已建立的树，对当折验证行预测。
#
# 步骤 4 使一次拟合得到多组结果。对每个检查点，将各折预测拼接成覆盖整个验证期的序列，在登记库中以独立的预测集标识保存。
#
# 切割窗口及清理行取决于数据，多种配置可共用这部分工作。是否共享取决于请求如何交给执行器。若传入未解析请求，会走批量路径：外层遍历折、内层遍历配置，同一份处理好的折可供全部配置使用，内存中同时只保留一折。若像本篇这样先解析，以便对照真实数据展示计划，则每种配置会自行准备所需数据。对这种截面大小，额外成本以秒计算，换来拟合前可读的计划。若面板很大，以致一套处理好的折难以装入内存，取舍就可能反过来，这也是接口接受未解析请求的原因。
#
# **该调用发布的是候选总体**，即即将生成的预测集清单，具有名称、不可更改，首次拟合前就已记录。执行结束后所有成员都必须存在且完整，以此明确定义后续比较的范围。
#
# `SUPERSEDES_POPULATION` 指明本次运行要替代的总体哈希。总体由预测标识组成，改变估计器参数或配置菜单等任何影响训练标识的事项，都会在同一名称下形成不同总体。未指明替代哪份快照时，登记库会拒绝写入。这份版本沿革是区分各代的唯一记录。
#
# 默认留空，发布本总体时则将上代哈希作为参数传入。前代哈希参与快照自身的哈希计算；总体登记系统会拒绝不合适的值。因此没有一个默认值能同时满足两种情况：重现发布版总体的运行必须收到原发布运行所用的哈希，而面对全新登记库的首次运行必须留空。`run_log/` 没有随仓库提供，读者首次运行面对空库，任何非空的替代标识都会被直接拒绝。这就是默认留空、只让需要它的那次运行携带哈希的原因。
#
# 精简运行也将该项留空。精简总体随写入它的工作区一并丢弃，没有需要延续的版本沿革。
#
# 默认名称定义了与下游笔记本的约定：`13_model_analysis` 和 `14_backtest` 都按名称解析该总体。因此缩减成员集的运行必须提供独立名称。

# %%
population_name = POPULATION_NAME or "etfs-gbm-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

# 显示文字：已拟合 `{len(execution.runs)}` 个配置
print(f"{len(execution.runs)} configurations fitted")
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样重跑的开销只是读取数据。程序根据输入重新推导标识，登记库已有匹配行，执行器直接返回存储结果，无需重新拟合。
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
#     study, "gbm", labels=["fwd_ret_21d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 仅拟合菜单声明的子集。如需新增配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在标签菜单的 `gbm:` 下列出 `leaves_127_huber`。修改现有预设会改变其配置标识，新结果作为新行与旧行并列登记。进一步说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每个配置与检查点各对应一行。`ic_mean` 是**信息系数**：各验证日按模型预测与基金随后实现的收益分别排序，计算两组排名的相关，再对验证期的每日相关取平均。
#
# 表格先按标签、再按 IC 排列。各标签的首行正是本篇要描述的陷阱：它是 150 个数字的最大值，来自十五个配置各十个检查点。若把它视作单次实验结果，就会把停止时机的贡献一概归于模型。下文先衡量该贡献有多大，再解读排名。
#
# `ic_n_days` 提供第二项提示，也是 `06_linear` 所强调的情况。可评分日期较少的配置，IC 只对尚未退化的日期取平均，无法与覆盖更全面的配置直接比较。所以下方所有比较都限于完整覆盖的成员。
#
# 每个标签以自身可评分验证日期的最大数目作为覆盖参照。因为较长的远期窗口会较早触及样本末端，各期限本来就提供不同的日期数。使用全局最大值，会将整个标签因与模型无关的原因判为不完整。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "ic_mean"], descending=[False, True])

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主标签，就将其放在首位。若子集运行不含主标签，就按实际拟合的标签排列面板。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 显示文字：`{catalog.height}` 个候选模型，共 `{catalog.n_unique('config_name')}` 种配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每种有 `{catalog.n_unique('checkpoint_value')}` 个检查点，涵盖 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 每条线刻画一种配置随树的数量增加而变化的样本外 IC。设置检查点维度正是为了绘制此图，以区分单个训练结束值无法区分的两种情况。
#
# 曲线先升后降，说明最佳点在日程内部：模型先学到了东西，随后以验证折的表现为代价进一步拟合训练窗口。若曲线始终无趋势地在零附近徘徊，则可能根本没有信号可学，最高点只是噪声偶然达峰。两者都能产生看似不错的最大值，故有必要加以区分。
#
# 每个标签一个面板，因为一个期限可能有信号可学而另一个没有，共用坐标轴会把差异压成含混的一带。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    # 中文说明
    # 从声明的配置名称读取损失函数。
    """Read the loss function out of a declared configuration name."""
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for index, config_name in enumerate(members):
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每种损失函数只使用一个图例项，因为此处要比较的是颜色所代表的损失函数。若给三十条线逐一命名，反会掩盖重点。
                    showlegend=row == 1 and index == 0,
                    line=dict(color=color, width=1.5),
                    opacity=0.75,
                ),
                row=row,
                col=1,
            )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
# 显示文字：验证 IC 随提升迭代次数的变化，按损失函数及标签分组
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 各面板的取值区间及跌破零线的曲线数量都是数据表中的事实，因此让替代文字直接读取。若只写一次固定说明，重新拟合导致结果改变时就会失真。
panel_facts = (
    curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
)
panel_facts = {row["label"]: row for row in panel_facts}
panel_text = ". ".join(
    "The {} panel spans {:+.3f} to {:+.3f}, with {} of its {} lines dipping below zero at some "
    "checkpoint".format(
        label,
        panel_facts[label]["lowest"],
        panel_facts[label]["highest"],
        panel_facts[label]["below"],
        panel_facts[label]["total"],
    )
    for label in panel_labels
)
# 显示文字：折线图展示平均验证信息系数与提升迭代次数，每个配置一条线，按损失函数着色：平方误差为深藏青色，绝对误差为金色，Huber 为铜色。每个标签一个面板，各有独立纵轴和水平零点虚线。`{panel_text}`。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber. One panel per label, each with its own vertical scale and a dashed "
    f"zero line. {panel_text}.",
)

# %% [markdown]
# 一页重叠曲线不适合凭肉眼判断是否存在趋势及趋势方向。下表逐配置计算最后一个检查点与第一个检查点的 IC 之差，以及最佳检查点是否位于两端之间。仍在学习的模型族应倾向于正变化和内部峰值，过拟合的模型族倾向于负变化，无可学信号的模型族则应以零为中心变动、峰值位置各异。

# %% tags=["results"]
drift = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        change=pl.col("last_ic") - pl.col("first_ic"),
        interior_peak=pl.col("peak_checkpoint").is_between(
            pl.col("first_checkpoint"), pl.col("last_checkpoint"), closed="none"
        ),
    )
)
trees_effect = (
    drift.group_by("label")
    .agg(
        configurations=pl.len(),
        median_change=pl.col("change").median(),
        ended_lower=(pl.col("change") < 0).sum(),
        interior_peaks=pl.col("interior_peak").sum(),
    )
    .sort("label")
)
trees_effect

# %% [markdown]
# <a id="comparing-every-configuration-at-the-same-training-length"></a>
#
# ### 在相同训练长度上比较所有配置
#
# 按目标函数给曲线着色，是因为这个维度有明确的机制解释。若厚尾影响了平方误差拟合，不同颜色的曲线应该分开，而且随树数增加差距应扩大，因为每棵新增的树都要拟合此前树留下的残差。
#
# 下图固定取各配置的最终状态，消去检查点维度，于是训练长度相同，无需事后选择。所有面板均以主标签的排名次序排列；若一个面板从左向右没有下降，说明该期限对网格的排序有所不同。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

fig_obj = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.09,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[objectives[value] for value in panel.get_column("objective")],
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：配置（按 `{order_label}` 的验证 IC 排序）
fig_obj.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
# 显示文字：最终迭代的验证 IC，按损失函数和标签分组
fig_obj.update_layout(
    title="Validation IC at the final iteration, by loss function and label",
    height=320 * len(panel_labels),
    width=1000,
    showlegend=False,
    margin=dict(t=90),
)
final_text = ". ".join(
    "The {} panel runs from {:+.3f} to {:+.3f} with {} of {} bars above zero, led by {}".format(
        label,
        final.filter(pl.col("label") == label).get_column("ic_mean").min(),
        final.filter(pl.col("label") == label).get_column("ic_mean").max(),
        final.filter((pl.col("label") == label) & (pl.col("ic_mean") > 0)).height,
        final.filter(pl.col("label") == label).height,
        final.filter(pl.col("label") == label)
        .sort("ic_mean", descending=True)
        .row(0, named=True)["config_name"],
    )
    for label in panel_labels
)
# 显示文字：上下排列的条形图展示最终提升迭代的平均验证信息系数，以深藏青色表示平方误差、金色表示绝对误差、铜色表示 Huber。每个面板均按 `{order_label}` 上的配置排名排列，并用虚线标出零点。`{final_text}`。
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, coloured by loss function: dark navy for squared error, gold for absolute error, "
    "copper for Huber. The configurations are in the same order in each panel, that order being "
    f"their ranking on {order_label}, and each panel carries a dashed zero line. {final_text}.",
)

# %% [markdown]
# <a id="whether-the-horizon-does-here-what-it-did-to-the-linear-grid"></a>
#
# ### 预测期限的作用是否与在线性模型网格中相同
#
# 这是从 `06_linear` 带来的问题，这里在所有配置的训练长度相同的条件下回答：让惩罚网格产生某种排名的期限，是否对树集成也给出相同排序？`rank_correlation` 度量两标签中都绘入图的配置在各自标签下的排名关联，值为一表示二者在全部比较项上的次序一致。

# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% tags=["results"]
pair = (
    final.select("label", "config_name", "ic_mean")
    .pivot(on="label", index="config_name", values="ic_mean")
    .drop_nulls()
)
if len(panel_labels) > 1:
    # 显示文字：两个期限均绘入图中的配置：`{pair.height}` 个
    print(f"{pair.height} configurations charted at both horizons")
    for index, label_a in enumerate(panel_labels):
        for label_b in panel_labels[index + 1 :]:
            correlation = pair.select(
                pl.corr(pl.col(label_a).rank(), pl.col(label_b).rank())
            ).item()
            # 显示文字：`{label_a}` 与 `{label_b}` 的秩相关：`{correlation:+.3f}`
            print(f"rank correlation {label_a} against {label_b}: {correlation:+.3f}")
else:
    # 显示文字：只绘制了一个标签，无法作期限比较
    print("one label charted, so there is no horizon comparison to make")

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 损失函数能否解释表现差异
#
# 上图的颜色对应一个可检验的主张，这里用数字报告：在最后一次迭代时，对每个标签分别计算各损失函数的平均 IC 及其配置中得分为正的数量。若标签厚尾，预期 Huber 最高、绝对误差其次、平方误差最低。平方误差按残差平方赋予权重，一个极端观测就可能比许多普通观测的影响还大；而追逐该极端值，在按秩评分时没有相应回报。

# %% tags=["results"]
objective_summary = (
    final.group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        mean_ic=pl.col("ic_mean").mean(),
        best_ic=pl.col("ic_mean").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort(["label", "mean_ic"], descending=[False, True])
)
objective_summary

# %% [markdown]
# <a id="what-the-tails-of-each-label-look-like"></a>
#
# ### 各标签的尾部有多厚
#
# 上述机制针对标签的分布，无需拟合就可以检验。超额峰度反映罕见大幅变动对分布的影响程度。按照上述机制，在损失函数表现已经分开时，尾部较厚的标签理应让它们分得更开。这是事先的预期，第 5 节将报告两张表的实测结果。
#
# 每个标签都要按结果**完全实现**的日期截断，也使用自己的开发期边界。两个条件都重要：在开发窗口内观察到的 21 交易日标签，其远期收益可能在边界后才实现，因此本应属于留出期。若仅按观察日过滤就会误纳入，这也是 `02_labels` 声明并执行的规则。此外，两个标签最后一个验证折在不同日期才完全实现，使用同一边界可能会把 `fwd_ret_21d` 中 21 日模型从未看到的行纳入统计。

# %% tags=["results"]
development_end = {
    label: plan.filter(pl.col("label") == label).get_column("validation_end").max()
    for label in panel_labels
}
setup = yaml.safe_load((study.root / "config" / "setup.yaml").read_text())
label_horizon = {
    label: int(resolve_label_horizon("etfs", label, setup).rstrip("Dd")) for label in panel_labels
}
tails = pl.DataFrame(
    [
        {
            "label": label,
            "observations": len(values),
            "std": float(values.std(ddof=1)),
            "excess_kurtosis": float(
                ((values - values.mean()) ** 4).mean() / values.var(ddof=0) ** 2 - 3.0
            ),
            "share_beyond_4_sd": float(
                (np.abs(values - values.mean()) > 4 * values.std(ddof=1)).mean()
            ),
        }
        for label, values in (
            (
                label,
                study.labels.get(label, execution_tier=EXECUTION_TIER)
                .load()
                .with_columns(
                    pl.col("timestamp")
                    .shift(-label_horizon[label])
                    .over("symbol")
                    .alias("_label_end")
                )
                .filter(pl.col("_label_end") <= development_end[label])
                .get_column(label)
                .drop_nulls()
                .to_numpy(),
            )
            for label in panel_labels
        )
    ]
).sort("label")
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点会让同一配置的结果变化多少
#
# 对每种配置只计算一个数：其十个检查点之间的 IC 极差。这个量有助于判断停止时点是否需要慎选，还是主要受噪声影响。若一项配置在训练进程中的 IC 变化甚至大于配置彼此的差异，那么左右排名的主要是检查点。不同期限的 IC 量级不同，因此在各标签内部比较。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").sort_by("checkpoint_value").last(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
checkpoint_vs_config = (
    spread.group_by("label")
    .agg(
        across_configs=pl.col("ic_final").max() - pl.col("ic_final").min(),
        median_within_config=pl.col("checkpoint_range").median(),
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_within_config") > pl.col("across_configs"),
    )
    .sort("label")
)
checkpoint_vs_config

# %% tags=["results"]
spread

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **几乎所有配置的截面排序方向都正确，按损失函数分组则可看到清楚的顺序。** 在 `horizons` 表中，两个标签的 `above_zero` 均为 15 个配置中的 14 个，因此每个标签各有一个配置在训练结束时方向错误，偏差（`worst_ic`）则小到难以与零区分。观察 `objective_summary`：两个标签均以 Huber 的 `mean_ic` 最高，绝对误差居中，平方误差最低。平方误差也是唯一 `above_zero` 未达到 5 个中 5 个的目标。各组平均值有顺序，但个别配置存在重叠，这只能说明目标函数的总体表现，无法直接给十五个配置排出完整名次。平方误差按误差平方加权，因此大幅变动主导后续每棵树的拟合方向；IC 仅考察相对排序，额外追求极端值幅度的准确度并不能提高这一指标。**选择目标函数就是决定哪些误差重要，值得让这一选择与最终评价指标相匹配。**
#
# **尾部假设解释了排序方向，却没有解释差距大小。** 第 4 节预期厚尾标签会使不同目标的表现分得更开。`tails` 显示 `fwd_ret_5d` 的超额峰度为 10.26，`fwd_ret_21d` 为 7.00，因此五日标签尾部较厚。但在 `objective_summary` 中，Huber 相对平方误差的优势在 `fwd_ret_21d` 上为 0.0143，在 `fwd_ret_5d` 上为 0.0075，较厚尾标签的差距反而只有另一标签的一半左右。两个标签均满足预期排序，差距大小的方向却相反。因此厚尾程度不足以解释目标间差距；实际原因未在此衡量，两标签在期限、自相关与每折包含的有效数据量上均有差别，本篇没有控制这些因素。
#
# **按本节的比较，梯度提升总体没有超过线性总体。** 在相同标签、特征和折上，这里完整覆盖的最佳配置排在 [`06_linear`](06_linear.ipynb) 中完整覆盖的最佳配置之后。它符合开头关于共线性的论证，值得认真看待。岭回归通过在相关特征组间分散权重而降低噪声，无需在近似重复列中择一。树每次分裂都要选一列，每一折还会独立重选，在相同特征上所做的操作正相反。树能够表达线性模型无法表示的交互，但本数据上这一收益不足以补偿贪心分裂的代价。
#
# **报告最终结果时，几乎所有配置都已过峰。** `trees_effect` 中两标签的 `ended_lower` 均为 15 个中的 14 个，`median_change` 在两者上也都为负，因此典型配置在声明的训练长度上已不如较早时。`interior_peaks` 表明下降并非完全一致：fwd_ret_21d 有 3 个配置、fwd_ret_5d 有 5 个配置的最高 IC 落在中段而非首个检查点。因此预设时长超过了数据所支持的适宜长度，固定迭代的比较主要是在十五个模型已开始过拟合的状态中进行。这仍是如实的对照，因为所有配置接受相同训练量，且没有事后选择。但它的排名不等于按各自最佳状态所作的排名，两者都要在预先固定的选择规则下评判。
#
# **检查点对 IC 的影响几乎与模型配置本身同量级。** `checkpoint_vs_config` 比较二者：`across_configs` 是十五个配置在统一训练长度时的 IC 极差，`median_within_config` 则是单个配置在自身十个检查点间的极差中位数。在两个标签上，后者都约为前者的八分之五，因此 `checkpoint_dominates` 为假，但并不足以让人放心。看过曲线后再选停止点，影响力已接近选择模型本身。直接报告表首行，就会将 150 个数字的最大值当成一次测量来报告。
#
# **这里没有作最终选择。** IC 衡量预测能否正确给基金排序，不能说明交易策略扣除成本与换手后是否盈利。月度信号若每次调仓都重新排列组合，微弱的排序优势便可能被磨掉。最终在 [`14_backtest`](14_backtest.ipynb) 按验证期回测夏普比率对刚发布的总体作选择，检查点是被选配置的一部分。
#
# **已知局限。** IC 是日度秩相关的平均，未对 21 日重叠收益造成的序列依赖调整，因此属于诊断指标，没有区间可判断这些配置彼此或与线性模型之间的差异。本次网格在学习率和训练时长固定的条件下改变容量和损失函数，无法评价这些维度之间的取舍；上一段说明了其重要性。所有数值都来自验证折，案例进行到本篇时这些折已被多次查看。

# %% [markdown]
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 以表格神经网络再次探讨同一问题，这种模型用第三种方式表达交互。可关注它能否恢复树模型发现的结构，以及共线特征对它是否会造成与贪心分裂相似的成本。
