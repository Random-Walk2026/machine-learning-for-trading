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
# <a id="firm-characteristics-changing-the-objective-without-changing-the-target"></a>
#
# # 公司特征：固定预测目标，改变损失函数
#
# [`05_linear`](05_linear.ipynb) 最后给出了一项诊断。将所有公司特征同时用于横截面拟合，在 `fwd_ret_1m` 上未取得成效。`04_evaluation` 已经表明，单独使用这些特征可以对横截面排序，因此线性模型笔记本从预测目标入手解释这一结果。美国个股月收益的横截面分布具有极厚的尾部。多数股票只涨跌几个百分点，少数股票的价格却会涨到原来的数倍。线性模型通过**最小化平方误差**拟合，因此一只取得数倍收益的股票对损失的贡献随其收益的平方增长。**信息系数**则是秩相关，只把它算作数千个观测中的一个。主导拟合的正是那些收益幅度对评分指标无关紧要的观测。
#
# 上一本笔记本通过改变预测目标来检验这一诊断，在缩尾变体 `fwd_ret_1m_win` 上重新拟合同一网格。本笔记本用第二种方法检验它，这种方法能更直接地分辨损失函数的影响：**保持预测目标不变，改变拟合所用的损失函数。** 对声明的每种模型容量，网格都在完全相同的标签、特征和折上分别采用以下三种损失函数进行拟合：
#
# - **`mse`** 最小化平方误差，线性模型使用的就是这一目标。
# - **`mae`** 最小化绝对误差，每个观测对损失的贡献与误差的绝对值成正比。
# - **`huber`** 在残差较小时表现为平方误差，超过阈值后表现为绝对误差。阈值根据每折自身标签的离散程度确定，因此在数据较规整的范围内损失呈二次增长，在极端残差处呈线性增长。
#
# 若 `05_linear` 的诊断正确，三种损失函数在这个标签上的表现应按上述次序拉开差距，而且差距应大于收益分布较规整的案例。三者使用的特征和样本完全相同。
#
# 网格还包含两个可调维度。它们虽不是本节重点，也会影响候选模型的比较：
#
# - **容量**由 `num_leaves` 设定，决定一棵树最多可将特征空间分成多少个区域。树还能发现线性模型无法自行表示的交互作用。在其他特征划定的区域内，树可以再按某一特征分裂，无须事先由人将特征相乘并为交互项命名。
# - **何时停止**由树的数量决定。提升模型在每次迭代后都有可评估的状态，因此每种配置都沿自己的训练过程在十个检查点上评分。
#
# 停止时机直接影响结果的解读。**检查点是配置的一部分，不能当作普通的拟合细节。** 两个回归目标各声明 15 种配置，各对应 150 个候选模型。`fwd_class_1m` 声明 5 种配置，对应 50 个候选模型。若保留每种配置表现最佳的迭代，却把一个目标的 150 个候选只算作 15 个，就相当于把十个数中的最大值当成只测了一次所得的结果来报告。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 解释平方误差拟合与秩相关为何会对同一模型给出不同判断，并设计能单独检验损失函数影响的对照实验。
# - 解释为什么提升模型在每个检查点都产生一个结果，而线性模型总共只产生一个结果，以及这对候选模型计数意味着什么。
# - 阅读样本外信息系数随树的数量变化的学习曲线，区分仍在学习的模型与已开始过拟合训练窗口的模型。
# - 识别出看过结果后为每种配置挑选最佳检查点也是一次选择，并指出本案例实际在哪一步作出选择。
#
# **书中对应内容：** 第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb) 已写出公司特征矩阵，[`04_evaluation`](04_evaluation.ipynb) 已逐项筛查特征并建立向前滚动的各折，[`05_linear`](05_linear.ipynb) 已拟合本笔记本用作对照的线性模型候选集合。
#
# **写入内容：** 每种配置产生一项训练运行，每个配置与检查点的组合产生一套完整的验证期预测，均归入一个具名候选集合。记录写入数据库 `run_log/registry.db`，训练产物和预测文件分别存放在 `run_log/training/` 和 `run_log/predictions/` 下。[`11_backtest`](11_backtest.ipynb) 读取该集合，按验证期回测夏普比率作出选择。**选择在回测环节进行。**

# %%
# 中文说明
# 在向前滚动的各折上拟合已声明的公司特征梯度提升候选集合。
"""Fit the declared firm-characteristics gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import display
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
# 采用线性模型笔记本使用的标签 `fwd_ret_1m`，即决策日后一个月未经缩尾的总收益。固定标签正是本实验的设计：变化的是损失函数。案例还声明 `fwd_ret_1m_win`，即 `05_linear` 通过更改目标来检验同一问题时用的缩尾变体；另有将收益变为类别的 `fwd_class_1m`。本次运行拟合三者，各自在 `config/training/{label}.yaml` 有对应训练菜单。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个回归目标的菜单在 `gbm:` 下列出 15 个具名配置，分别解析为 `case_studies/config/lgb/` 中的预设。网格将五种容量与三个损失目标交叉：`default` 采用库的默认叶子数，其余固定为 7、15、31、63。每种配置使用同样的学习率和提升迭代次数，因此可以分辨容量和损失的影响。`fwd_class_1m` 对相同的五种容量使用二元目标，因为三种回归损失均不适用于类别标签，其菜单自然较小。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 均会缩小拟合范围；缩减运行与正式集合声明的成员不同。候选集合写入后不可变，因此缩减运行必须用自己的名称发布，否则新工作区会以正式名称登记残缺快照，已有完整集合的登记库则会拒绝。比较按 `(label, config_name)` 对进行，仅比较行数无法识别行数相同但成员不同的子集。这里立即说明原因，免得数个单元格后才出现含糊的哈希错误。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared label-configuration pairs, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )


# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 解析时读取标签与特征文件，计算各折边界，确定每次拟合必须预测的精确行，并将数据依赖的参数转换为实际数值。Huber 阈值在此尤其值得看：它取训练标签标准差的一个比例，因此每折从自身数据计算，数值各不相同。
#
# 这里尚未拟合任何模型，可以先检查规划表中的四点：
#
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 应一致。** 不一致说明该配置的评估样本与相邻配置不同。
# - **各行的 `folds` 应相同**，且等于向前滚动的划分数。
# - **`validation_start` 与 `validation_end` 界定开发样本**，封存的末段应完全不可见。
# - **`checkpoints` 有别于线性模型的计划表。** 它是每个配置将发布预测的训练状态数，乘以行数就是本笔记本即将创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="06_gbm",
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
# ## 3. 拟合候选集合
#
# `run_model_population` 拟合每个已解析请求。对一个请求逐折执行，在各折中：
#
# 1. 取该折训练窗口内的行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度并保留缺失值。树可让缺失值沿专门分支处理。若在这里用中位数填补，就会把无人观测过的数值交给模型，尤其对某些公司在某些月份未披露的特征影响明显；
# 3. 按已声明的提升迭代次数拟合；
# 4. 在每个检查点只使用截至当次迭代生成的树，预测本折验证行。
#
# 第 4 步使一次拟合产生多个结果。各折的预测按检查点拼接成覆盖整个验证期的序列，每条都以独立标识登记为预测集。
#
# **本笔记本先解析请求，后执行，这决定了拟合顺序。** `run_model_population` 有两条不同的路径。传入未解析请求或据其生成的计划，会使用该族的批量运行器，以折为外层、配置为内层循环，一次只需让一个准备好的折驻留内存。传入已解析请求（上面单元格的产物，也是前两格计划表的来源），则每次拟合一个配置，由各配置分别准备自己需要的折。
#
# 先解析的好处是计划表可显示 `eligible_entities` 和真实折边界，而不限于标识，因为只有读过数据才有这些数值；代价是每个配置都要准备自己的折。本面板足以承担这个代价。若面板太大，就传入计划，放弃实体计数。[`07_tabular_dl`](07_tabular_dl.ipynb) 正是这样取舍，并在相应位置说明。
#
# **该调用发布的是候选集合**，即一份有名称、不可变的预测集清单，
# 在首次拟合前写明。随后要求所有成员均存在且完整，这样下游比较的范围才能确定。

# %%
population_name = POPULATION_NAME or "us_firm_characteristics-gbm-validation-v1"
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

# 运行器由不同模型族共用，各路径未必记录相同诊断，所以只有每项运行均记录折数时才打印分类计数。GBM 的批量拟合、单请求拟合及整体缓存读取均提供 `fitted_folds` 和 `reused_folds`，因此本集合会打印分类结果。保护逻辑针对的是共享运行器：TabM 整体从缓存读取时只记 `reused`，无折清单；潜在因子运行器则不记录这些信息。直接索引会抛出 `KeyError`，默认填零则会让未记录看似经测量发现全部折都来自缓存，读者无法区分。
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
#     study, "gbm", labels=["fwd_ret_1m"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 只拟合声明菜单的一部分。要拟合新的配置，在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并将 `leaves_127_huber` 列入标签菜单的 `gbm:` 下。编辑既有预设会改变配置标识，从而在旧行旁登记新行。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每行对应一个配置、一个标签和一个检查点。`ic_mean` 为**信息系数**（IC）：在各个验证月份分别按预测和实际收益为公司排名，计算两组排名的相关性，再跨月取平均。
#
# **以下所有计数与汇总均以 `(label, config_name)` 为键。** 名称只在单个标签菜单内唯一，例如两个回归目标都声明了 `leaves_15_mae`。若仅按名称分组，就会混合不同目标的结果，把它们的学习曲线拼成一条从上一目标的最后检查点折返下一目标首个检查点的线。
#
# 覆盖程度以各标签自身可评分验证月份的最大数量为准，避免仅因某标签可用月份较少，就无端将模型结果标为不完整。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "direction_label",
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
# 拟合了主标签时，将其排在首位；若缩减运行未包括主标签，各面板就按实际拟合的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
pairs = catalog.select("label", "config_name").unique().height
# 显示文字：`{catalog.height}` 个候选模型：`{pairs}` 对标签与配置
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
# 显示文字：每个标签–配置对有 `{catalog.n_unique('checkpoint_value')}` 个检查点，所有组合共涉及 `{len(panel_labels)}` 个标签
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
# <a id="the-same-grid-on-each-target"></a>
#
# ### 各目标上的同一网格
#
# 各目标的特征与折完全相同，两个回归目标更共用十五种配置，因此两行只在预测对象上不同。`fwd_class_1m` 则单独声明五种配置，因为平方误差目标不用于二元结果；应将这一行与另两行对照，而不视为同一次扫描的第三个成员。查看 `configurations` 可以分辨。
#
# 三个目标均可计算 `ic_mean`，因此可在同一轴上比较。`auc_monthly` 也可能可算，`auc_scored_against` 说明评分依据：`fwd_class_1m` 根据自身标签评分，将该列留空；`fwd_ret_1m` 自身无类别，用同一远期月份所声明的配套方向标签 `fwd_class_1m` 衡量排名信号。因而对应两行可在这项指标上比较。`fwd_ret_1m_win` 没有声明配套标签，不计算 AUC，空值不代表零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_months=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        best_auc_monthly=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 在每个目标的面板中，每条曲线展示一种配置的样本外 IC 如何随树数增加而变化。设置检查点维度正是为了画出这幅图，以区分单看训练终值无法区分的两种情形。
#
# 曲线先升后平，说明该配置已经学到了它能学到的东西。若曲线在最后一个检查点仍在上升，说明配置在设定的训练长度下尚未收敛，末值只能作为其最终可达水平的下界。颜色表示损失函数，这个维度上的差异有其内在机制。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    "binary": COLORS["slate"],
}


def objective_of(name: str) -> str:
    # 中文说明
    # 从声明的配置名称中读取损失函数。
    #
    # 不认识的名称应抛错。分类目标会声明 `*_binary` 配置，若默认成 `mse`，图例明明说颜色表示损失，二元目标却会被画成平方误差的颜色。
    """Read the loss function out of a declared configuration name.

    Raising on an unrecognised name rather than defaulting is the point. The classification
    target declares `*_binary` configurations, and a default of `mse` would draw them in the
    squared-error colour under a legend saying the colour is the loss function.
    """
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


# `shared_yaxes` 在列之间匹配轴，只有一列时不起作用，各面板会各自缩放。将每行显式匹配至首行，才能使纵向排列的各目标共用同一刻度。
fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
drawn_objectives: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for config_name in members:
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每项损失函数仅用一个图例项，颜色才是图想表达的内容。列出三十五条具名曲线反而会淹没它。
                    showlegend=objective not in drawn_objectives,
                    line=dict(color=color, width=1.5),
                    opacity=0.8,
                ),
                row=row,
                col=1,
            )
            drawn_objectives.add(objective)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
# 显示文字：稳健损失很早就获得排序能力，平方误差逐步追近
fig_curves.update_layout(
    title="Robust losses have the ranking early; squared error climbs toward it",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 多少种配置到最后一个检查点仍在上升，需从实际数据框统计并写入替代文本，避免预设下次运行会有相同形状。
climbing = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        gain=pl.col("last_ic") - pl.col("first_ic"),
        peaks_at_the_end=pl.col("peak_checkpoint") == pl.col("last_checkpoint"),
    )
)
climb_text = "; ".join(
    f"{row['label']}: {row['at_end']} of {row['total']}"
    for row in climbing.group_by("label")
    .agg(total=pl.len(), at_end=pl.col("peaks_at_the_end").sum())
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：各折线为一个配置的平均验证期 IC 随提升迭代变化的轨迹。按损失着色：平方误差深海军蓝、绝对误差金色、Huber 铜色，分类标签的二元目标为石板灰。每标签一幅面板，共用坐标轴并标出零值虚线。由数据框统计，最高点出现在末次检查点的配置为 `{climb_text}`。两个回归面板中金色与铜色曲线均位于海军蓝色曲线上方。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber, slate for the binary objective the classification target declares. "
    "One panel per label on one shared pair of axes, each with a dashed zero line. Counted from "
    "the "
    f"frame, the configurations whose highest point is their last checkpoint are {climb_text}. "
    "The gold and copper lines sit above the navy ones in both regression panels.",
)

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 区分配置表现的是否是损失函数
#
# 下图只取每种配置的最后状态，所有配置都在相同训练长度下比较，无需事后选择停止点。各面板沿用主目标上的配置排名顺序；若某面板并非依次下降，就说明该目标改变了网格内的排序。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 在列之间匹配轴，只有一列时不起作用，各面板会各自缩放。将每行显式匹配至首行，才能使纵向排列的各目标共用同一刻度。
fig_obj = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    # 保留分类目标独有的配置，将它们接在共享次序的尾部，避免被漏画。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                objectives[objective_of(name)] for name in panel.get_column("config_name")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_obj.update_yaxes(matches="y", row=row, col=1)
# 显示文字：配置，按其在 `{order_label}` 上的排名排序
fig_obj.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：决定网格差异的是拟合所最小化的损失，叶子数影响很小
fig_obj.update_layout(
    title="What the fit is asked to minimize separates the grid; leaf count does not",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
# 显示文字：柱图显示最后一次提升迭代的平均验证期 IC。每个标签各占一个面板，纵轴相同，柱按损失函数着色，排列顺序均采用主目标排名。在两个回归面板中，金色和铜色柱均集中在海军蓝色柱上方；同一颜色组内，五种叶子数的柱高相近。各面板均画有零值虚线。
show_plotly_with_alt(
    fig_obj,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per label on one shared vertical scale, bars coloured by loss function and held in "
    "the "
    "primary target's ranking order in every panel. In both regression panels the gold and copper "
    "bars group together above the navy ones rather than interleaving, and within each colour "
    "group the bars are of similar height across the five leaf counts. Each panel carries a "
    "dashed zero line.",
)

# %% [markdown]
# <a id="which-of-the-two-axes-moved-the-result"></a>
#
# ### 哪个维度改变了结果
#
# 下面两个数据框直接计算图所展示的差异，放在一起便于相互对照。
#
# `by_objective` 对每个目标给出各损失函数的结果范围，并指出这些组是否重叠。完全分离比均值有差异更强，也是图形看起来支持的结论。
#
# `checkpoint_vs_grid` 将某配置在自身十个检查点上的 IC 范围，与相同训练长度下该目标整个网格中的差距比较，帮助判断停止点是否值得审慎选择，还是主要由噪声决定。两者都在同一目标内计算，避免把运行内范围与跨目标差异混在一起。

# %% tags=["results"]
by_objective = (
    final.with_columns(
        objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8)
    )
    .group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_median=pl.col("ic_mean").median(),
    )
    .sort(["label", "ic_median"], descending=[False, True])
)
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("checkpoint_range", descending=True)
)
checkpoint_vs_grid = (
    spread.group_by("label")
    .agg(median_checkpoint_range=pl.col("checkpoint_range").median())
    .join(
        final.group_by("label").agg(
            across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min()
        ),
        on="label",
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_checkpoint_range") > pl.col("across_configurations")
    )
    .sort("label")
)
# 显示文字：在第 `{final_iteration}` 次提升迭代时比较
print(f"compared at {final_iteration} boosting iterations")
display(by_objective)
checkpoint_vs_grid

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意什么
#
# **拟合所用的目标函数决定结果，`by_objective` 显示各组是否完全分离。** 先看这个数据框，再看排名。稳健损失组与平方误差组完全分离，比两组中位数有差距更能说明问题。对每个预测目标，都可以直接看出这种分离是否成立。[`05_linear`](05_linear.ipynb) 在拟合前就根据标签的分布形态作出了这个预测。这里对它作受控检验：网格中各配置使用相同的特征、折和评分月份，IC 在每种情况下都对照同一个连续收益计算，只有拟合时要求最小化的损失不同。
#
# **同时拟合两个收益目标，才使这个例子成为受控检验。** `fwd_ret_1m_win` 来自 `fwd_ret_1m`，按每个月横截面自身的尾部阈值进行双侧缩尾。如果正是尾部观测拖累了平方误差组，缩尾就应当提高该组的表现，而稳健组应保持原有水平。这是针对 `by_objective` 中两行结果的方向性预测，同一次运行拟合了两个目标，才有条件检验它。
#
# **重要的是损失函数是否稳健，具体选哪种稳健损失影响很小。** 绝对误差和 Huber 的结果交错排列，稳健组内部的差距远小于它与平方误差组的距离。Huber 在误差较小时呈二次形式，在误差较大时呈线性形式。对于尾部如此厚的目标，几乎所有对结果影响重大的观测都已落在 Huber 表现为绝对误差的区域。因此，值得慎重决定的是，是否允许极端观测左右拟合。
#
# **损失函数的选择远比容量重要。** 在任一组内，将叶子数从 7 增至 63 引起的 IC 变化，都只占更换目标函数所致变化的一小部分。在这组数据上，文献中投入最多精力调节的容量参数，其重要性比通常沿用默认值的损失函数低一个数量级。
#
# **学习曲线展示了产生这种差异的机制。** 稳健损失配置很早就达到稳定水平，此后曲线保持平坦。平方误差配置则从低位逐步上升，`climbing` 统计训练停止时有多少配置的 IC 仍处于各自的最高点。平方误差按误差的平方计入每个观测的损失，因而早期的树主要用于拟合那些股价成倍上涨的公司。秩相关并不关心这些公司的涨幅究竟有多大，平方误差配置只是在拟合过程中顺带缓慢积累排序信息。绝对误差按偏差的绝对大小计入损失，很快就能学到排序。如果曲线在最后一个检查点仍在上升，该配置在设定的训练长度下就尚未收敛，其末值是这一目标函数继续训练最终可达水平的下界。
#
# **检查点有多重要，取决于数据。** 查看 `checkpoint_dominates`。如果各次运行内部 IC 极差的中位数超过同一目标下整个网格中各配置的 IC 极差，哪个配置领先就取决于训练碰巧停在了哪里。在本案例中，不同目标函数造成的差距占主导，因此停止点几乎不改变结论。在各目标函数的结果没有拉开差距时，同一网格呈现出相反结果。两种情况都不能当作通则，因此登记配置时要保留检查点这个维度。
#
# **以上分析尚未选出任何配置。** IC 衡量预测能否正确排列公司。根据这些预测交易的策略在计入成本和换手后能否获利，则是另一个问题。在个股月度横截面中，排序优势与可交易优势之间的差距尤其大，因为在收益最难预测的公司中，小型、流动性差的公司所占比例偏高。[`11_backtest`](11_backtest.ipynb) 将按验证期回测夏普比率，从刚发布的候选集合中进行选择，检查点也是选择的一部分。
#
# **已知局限。** IC 是各月秩相关系数的平均值，未校正序列依赖，因此只是一项诊断指标。它也没有附带可用于判断绝对误差与 Huber 是否有差异的区间。上文将两者解读为没有差别，依据是组内差距的大小，并未做统计检验。网格在固定学习率和训练长度的条件下改变容量与损失函数，学习曲线说明了固定训练长度为何会影响比较。此外，这里的每个数值都来自验证折，而案例研究进行到本笔记本时，这些验证折已经被反复查看过。

# %% [markdown]
# **下一步：** [`07_tabular_dl`](07_tabular_dl.ipynb) 将同样的问题用到面向
# 表格数据的神经网络。它也优化损失函数，而且所用目标同样来自一项选择，因此要观察该目标是否出于同样的原因而影响结果。
