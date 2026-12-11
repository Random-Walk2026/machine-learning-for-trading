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
# <a id="short-straddles-three-loss-functions-against-one-rank-metric"></a>
#
# # 卖出跨式组合：用同一个排序指标检验三种损失函数
#
# [`06_linear`](06_linear.ipynb) 提出了本案例要讲的问题。卖出平值跨式组合最多只能赚到收取的权利金，亏损却没有上限，因此收益分布一端封顶，另一端开放。线性回归最小化平方误差，某次观测偏离预测越远，其误差按距离的平方计入；信息系数是秩相关，只看顺序，亏损百分之二十与亏损百分之九千可以在排序中紧挨着。在这个目标上，两种标准不一致。普通最小二乘只有一个损失函数，没有替代项可比较，所以上一篇只能提出问题。
#
# **本笔记本用实验回答。** 预定义网格对每种模型容量都拟合三种目标：平方误差、绝对误差和 Huber 损失。Huber 在分布中部类似平方误差，在尾部类似绝对误差。除此之外，特征、折、行及报告指标都相同。如果拟合损失与评估指标不匹配正是这个模型族受限的原因，那么不同目标应拉开差距，且次序应随各目标给极端值的权重而变。
#
# 这种模型还有两个可调环节：
#
# - **容量**由 `num_leaves` 决定：单棵树能把特征空间分得多细，进而多准确地区分哪些情形下仓位能保住权利金、哪些不能。
# - **何时停止**由树的数量决定。提升模型的每次迭代都是有意义的训练状态，所以每个配置的同一次训练会在十个位置评分。十五个预设配置乘十个检查点，得到 150 个候选模型。**检查点本身就是配置的一部分。**
#
# 两个验证折分别是 2019 和 2020 年；后一年的市场经历了卖出波动率所收风险补偿正为了承担的那类事件。下方数值都对这两个时期取平均，而被拿来比较损失函数的尾部特征，主要由第二年主导。
#
# **学习目标。** 学完本笔记本后，应能：
#
# - 说明一种损失函数看重哪些错误，并检查这与评价结果的指标是否一致。
# - 解读在上行封顶、下行风险无界的目标上，平方误差、绝对误差和 Huber 损失的比较及其排序含义。
# - 解释为何提升模型每个检查点都有一项结果，线性模型却总共只有一项，以及这对候选计数意味着什么。
# - 阅读以树数为横轴、样本外 IC 为纵轴的学习曲线，判断看似峰值之处是拐点，还是十个噪声读数中的最高值。
# - 结合背后的候选数和验证数据量判断结果，不仅关注表格名次。
#
# **书中对应内容**：第 12 章 §12.2（GBM 程序库）、§12.3（提升模型调参）。第 6 章 §6.7（搜索核算与运行记录）介绍本笔记本写入的运行日志。
#
# **前置步骤**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前滚验证折，[`06_linear`](06_linear.ipynb) 已拟合与本集合对照的线性模型。
#
# **写入内容**：每个配置一项训练运行，每个配置和检查点的组合一个完整验证预测集。数据写入 `run_log/registry.db`，以及 `run_log/training/`、`run_log/predictions/` 目录，并归入具名集合。[`12_backtest`](12_backtest.ipynb) 读取集合，产生据以选择策略的验证回测夏普比率。**选择留在下游，这里不作选择。**

# %%
# 中文说明
# 在前滚验证折上拟合卖出跨式组合的预设梯度提升模型集合。
"""Fit the declared short-straddle gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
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
study = open_study("sp500_options", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 拟合哪些标签和模型
#
# 标签与线性笔记本相同，来自 `config/setup.yaml` 的网格声明；本例只有 `ret_to_expiry`，即卖出跨式组合从决策日至到期的收益。固定标签是两个集合可比的前提：模型族不同，目标相同。`06_linear` 说明了为什么 `config/training/` 中有五份菜单，而网格只声明一个标签。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个已声明标签的 `config/training/{label}.yaml` 菜单在 `gbm:` 下列出 15 个具名配置，各自解析为 `case_studies/config/lgb/` 中的预设。网格由两个维度组合而成：
#
# - **五种容量设定。** `default` 使用程序库本身的叶节点数，其余分别固定为 7、15、31 和 63。叶数直接控制一棵树可以把特征空间分得多细，从而影响模型能多准确地区分哪些情况下卖出跨式能保留权利金。
# - **三种目标。** `mse` 最小化平方误差，`mae` 最小化绝对误差。`huber` 在残差较小时类似平方误差，超过按各折自身标签离散程度推导的阈值后类似绝对误差。
#
# 各配置的提升迭代次数及学习率相同，因此网格考察容量与损失函数，不会把训练时长混进比较。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
# 各行 `model_class` 为空。`case_studies/config/lgb/` 下的 LightGBM 预设在 `params` 声明目标，没有 `model_class` 键；线性预设才用该键指明估计器。展示这一列只会看到空字段。
configs.drop("model_class")

# %% [markdown]
# `LABELS` 与 `CONFIG_NAMES` 都可缩小拟合范围。缩减运行的成员集与正式集合不同，而集合一经写入就不可任意修改，故须以独立名称发布。这里先说明，以免后面数个单元才遇到一条难以理解的哈希报错。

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
# ## 2. 将声明绑定到数据
#
# 解析时读取标签和特征文件，计算折边界，确定每次拟合必须预测哪些行，并将依赖数据的参数落实为实际数值。Huber 的阈值就是其中一项：按训练标签标准差的一定比例计算，所以各折数值不同，并且只从该折自身的数据推导。
#
# 此处尚未拟合，可以先查看计划，核对四件事：
#
# - **各行的 `feature_count`、`eligible_entities` 与 `eligible_rows` 应一致。** 若某行不同，该配置就用了与其他配置不同的样本。
# - **`folds` 各处应相同**，且等于前滚验证划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本**，末尾的留出数据不能出现在其中。
# - **`checkpoints` 是相较线性计划的区别。** 它是每个配置将发布预测的训练状态数。将其乘以行数即得本笔记本将创建的候选模型总数。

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
# ## 3. 拟合整个集合
#
# `run_model_population` 拟合每项已解析请求。对单个请求逐折执行：
#
# 1. 取得训练窗口内的记录。
# 2. 将设计矩阵转换为 LightGBM 所用精度，保留缺失值。树会为缺失值选择分支，如果在这里填中位数，反而是在给模型一条实际无人观测过的记录。
# 3. 完成声明次数的提升迭代。
# 4. 在每个检查点，只用截至该迭代已经建好的树预测该折验证行。
#
# 步骤 4 让一次拟合产生多项结果。将各折预测按检查点拼接成覆盖完整验证期的序列，每个检查点都成为拥有独立标识的登记预测集。
#
# 提交拟合有两种办法，本笔记本采用第一种。先解析全部请求再提交，上方表中才能展示真实特征数、折的时间边界及合格行数；代价是每个配置都要单独准备一套折，各自保存和运行。若直接提交尚未解析的请求，则由模型族批量执行器以折为外层、配置为内层循环，一套已准备好的折可服务全部配置；相应计划表只能显示占位折。这里的取舍是在执行前看清拟合内容，还是减少同时持有的资料量。本例网格规模允许采用前者。
#
# **调用发布的是一个集合。** 在第一次拟合前即写下将产生的预测集清单，赋予名称并冻结成员。之后每一成员都必须存在且完整，下游比较才有明确定义。
#
# 默认名称是与 `11_model_analysis` 和 `12_backtest` 约定的接口，它们都按名称解析集合。缩减成员范围的运行必须自取名称。
#
# `SUPERSEDES_POPULATION` 指明新快照取代的旧快照。集合哈希同时基于成员和*所取代的版本*，所以默认值保存已发布快照当初实际取代的哈希。若留空，就会计算出不同集合，登记库会因与存档不符而拒绝。
#
# 该默认哈希仅适用于原集合的名称及确实含有该代记录的登记库。`supersedes_for_run` 负责判断何时不传它：预览集合随工作区而存在或消失，没有谱系可延续；自取名称的首次运行若声称有前代会被拒绝；读者新克隆的干净副本也没有任何旧代。原来的实现将声明与第二个硬编码哈希比较，并未核对登记库，从而让自定义名称带上从未存在过的前代。

# %%
DEFAULT_POPULATION_NAME = "sp500-options-gbm-validation-v1"

population_name = POPULATION_NAME or DEFAULT_POPULATION_NAME
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION or None,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：新拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 配置不变时重跑，耗时主要是读取数据。系统会从输入重新推导各标识，登记库已有匹配记录，执行器直接返回存档结果，无须再拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布运行日志只读。如需添加运行，指定自己的工作区。它有独立的登记库和产物，但读取相同标签及特征：
#
# ```python
# study = open_study("sp500_options", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["ret_to_expiry"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 可只拟合菜单已声明的配置子集。若要新增一种，在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并将 `leaves_127_huber` 列入该标签菜单的 `gbm:`。修改既有预设会改变配置标识，因而新结果会登记在旧行旁边，不会覆盖。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每行对应一个配置和一个检查点。`ic_mean` 是**信息系数**：在每个验证日按模型预测为仓位排名，再按实际赚到的收益排名，求两组名次的相关，然后在整个验证期平均每日相关。
#
# 表按 IC 排序；表头第一名正是本笔记本要解释的陷阱。该行是 150 个数的最大值。若将它当作一次实验的结果，就会把选停止点所带来的贡献也归功于模型。下节先测量这一贡献有多大，再讨论能从排序中得出什么。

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
).sort("ic_mean", descending=True)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

# %% [markdown]
# 每个配置都在其验证折覆盖的日期评分。若它覆盖的日期少于其他配置，使用的就是较短窗口，IC 不能直接相比。覆盖度应对照各标签自身的最大值。目前只有一个标签，与全局最大值相同；日后只要在 `setup.yaml` 增加一个变体，按全局最大值判断就可能以与模型无关的原因将整个网格判为不完整。
#
# 下方图表只有一个面板，只有在遍历单一标签时才适用。若出现第二个标签，笔记本会停止，防止把两种预测期混合排名。

# %% tags=["results"]
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
if catalog.get_column("label").n_unique() > 1:
    raise NotImplementedError(
        "this notebook charts one label; facet the figures before adding a sweep variant"
    )

# 显示文字：共 `{catalog.height}` 个候选模型，来自 `{catalog.n_unique('config_name')}` 个配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每个配置有 `{catalog.n_unique('checkpoint_value')}` 个检查点
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select(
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
# ### 增加树数会怎样
#
# 每条曲线追踪一个配置随树数增加而变化的样本外 IC。保留检查点这一维度，才能区分训练终点的单个数字所掩盖的两种情况。
#
# 曲线先升后降，意味着最佳点位于训练途中：模型起初确实在学习，后来开始牺牲验证折表现去拟合训练窗口。若曲线毫无趋势地在零附近游移，模型可能原本就没有信号可学，最高点只是噪声碰巧达峰之处。两者都可能得出看似不错的最大值，因此区分它们很重要。

# %%
curves = catalog.filter("full_coverage").sort("config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    # 中文说明
    # 从声明的配置名称中读取损失函数。
    """Read the loss function out of a declared configuration name."""
    return next((key for key in objectives if name.endswith(key)), "mse")


# %% [markdown]
# 每个配置一条曲线，颜色由其名称声明的目标决定，因此可以直接用图检查区分结果的是否确为损失函数。

# %%
fig_curves = go.Figure()
for config_name in curves.get_column("config_name").unique(maintain_order=True):
    series = curves.filter(pl.col("config_name") == config_name)
    fig_curves.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines",
            name=config_name,
            line=dict(color=objectives[objective_of(config_name)], width=1.5),
            opacity=0.75,
        )
    )
fig_curves.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：按损失函数比较验证集 IC 随提升迭代次数的变化
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function",
    height=550,
    width=1000,
    margin=dict(t=70),
    legend=dict(font=dict(size=9)),
)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)")
# 显示文字：平均截面 IC（验证期）
fig_curves.update_yaxes(title_text="Mean cross-sectional IC (validation)")
# 显示文字：折线图按配置绘出平均验证 IC 随提升迭代次数的变化。蓝色表示平方误差，琥珀色表示绝对误差，铜色表示 Huber；虚线标出零。所有蓝色曲线全程均低于零。铜色和琥珀色在大部分区间高于零，两种颜色相互交错，没有明显分开；随着树数增加，两条 Huber 和一条绝对误差曲线降到零以下。十五个配置中的十个在第一或第二个检查点即达最高值，此后逐渐漂移。
show_plotly_with_alt(
    fig_curves,
    "Line chart of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: blue for squared error, amber for absolute "
    "error, copper for Huber. A dashed line marks zero. The blue squared-error lines run below "
    "it across the whole range without exception. The copper Huber and amber absolute-error "
    "lines run above it for most of the range and are interleaved with one another rather than "
    "separated; two Huber lines and one absolute-error line dip below zero as trees are added. "
    "Ten of the fifteen reach their highest point at the first or second checkpoint and drift "
    "afterwards.",
)

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 区分各配置的是否为损失函数
#
# 按训练目标为曲线上色，是因为这个维度有机制解释。如果厚尾在主导平方误差的拟合，三种颜色应当分开，而且随树数增多而越分越开，因为每棵追加的树拟合的都是之前各树留下的残差。
#
# 下图对每个配置只取最终状态，去掉检查点维度，使训练量一致。这种比较不需要事后作任何选择。

# %%
final_iteration = int(catalog.get_column("checkpoint_value").max())
final = (
    catalog.filter(pl.col("checkpoint_value") == final_iteration)
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort("ic_mean", descending=True)
)

fig_obj = go.Figure(
    go.Bar(
        x=final.get_column("config_name").to_list(),
        y=final.get_column("ic_mean").to_list(),
        marker_color=[objectives[value] for value in final.get_column("objective")],
        text=[f"{value:+.3f}" for value in final.get_column("ic_mean")],
        textposition="outside",
        cliponaxis=False,
    )
)
fig_obj.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：最终迭代时的验证 IC，按损失函数着色
fig_obj.update_layout(
    title="Validation IC at the final iteration, coloured by loss function",
    height=500,
    width=1000,
    showlegend=False,
    margin=dict(t=70),
)
# 显示文字：配置（按验证 IC 排序）
fig_obj.update_xaxes(title_text="Configuration (sorted by validation IC)", tickangle=-45)
# 显示文字：平均截面 IC（验证期）
fig_obj.update_yaxes(title_text="Mean cross-sectional IC (validation)")
# 显示文字：柱状图展示每个完整覆盖验证期的配置在最终提升迭代的平均验证 IC，按降序排列、按损失函数着色，虚线标出零。结果按颜色而非叶数分组：蓝色平方误差柱全部位于零线下方，并且连续占据最右边的五个位置。其左侧的铜色 Huber 与琥珀色绝对误差柱交错排列，大体在零线上方，其中两根铜色和一根琥珀色略低于零。各颜色组内叶数不同，却不能按叶数排出结果的次序。
show_plotly_with_alt(
    fig_obj,
    "Bar chart of mean validation information coefficient for every full-coverage configuration "
    "at its final boosting iteration, sorted descending and coloured by loss function, against a "
    "dashed zero line. The bars divide by colour rather than by leaf count: every blue "
    "squared-error bar hangs below the line, and together they take the five rightmost places "
    "with nothing else among them. The copper Huber and amber absolute-error bars are "
    "interleaved to the left of that block, mostly above the line, with two copper and one "
    "amber bar just below it. Leaf count varies within each colour group without ordering it.",
)

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点会让同一配置的结果变动多少
#
# 每个配置一个数，即其自身十个检查点的 IC 极差。这有助于判断选择停止点是否值得认真对待，还是主要由噪声左右。若同一配置沿训练过程的 IC 波幅大于不同配置间的差距，实际上决定排名的就更像是检查点，而非模型。

# %%
spread = (
    curves.group_by("config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("checkpoint_range", descending=True)
)
across_configs = float(final.get_column("ic_mean").max() - final.get_column("ic_mean").min())
# 显示文字：最终迭代时各配置之间的 IC 极差：`{across_configs:.4f}`
print(f"IC range across configurations at the final iteration: {across_configs:.4f}")
# 显示文字：配置内部 IC 极差的中位数：`{spread.get_column('checkpoint_range').median():.4f}`
print(
    f"median IC range within one configuration: {spread.get_column('checkpoint_range').median():.4f}"
)
spread

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 应关注什么
#
# **平方误差与两种稳健目标分开，除此之外没有进一步分层。** 所有平方误差配置最终 IC 都低于零，而且全部低于每一种 Huber 和绝对误差配置；排名末五位全属平方误差。上方两种稳健目标交错排列。表现最好的 Huber 和绝对误差配置并列第一，两种 Huber 最终略低于零，五种绝对误差里的四种最终高于零。因此网格支持的是“平方误差与其余两者有区别”，尚不足以支持机制直觉所暗示的三者完整排序。容量也没有一致方向：最浅的设定既出现在前三，也出现在末位。
#
# **机制在于收益结构，线性模型的结果与此一致。** 卖出跨式最多赚取权利金，亏损却可能是其许多倍，所以大部分标签集中在窄带，一端拖着长尾。平方误差按误差平方加权，因此少数大幅亏损的到期批次会主导后续每棵树的拟合；即使把少数极端观测预测准确，也未必有助于只关注仓位排序的秩相关。Huber 限制单个观测的影响，将更多容量用于决定大多数名次的分布主体，因而在本网格中处处优于平方误差。`06_linear` 的线性模型最小化平方误差，其最终 IC 接近这里的平方误差配置，也符合这一解释。
#
# **这一教训超出本案例。** 只要目标厚尾且指标基于排序，就会遇到同样的问题，本书大多数标签都符合这些条件。**选择损失函数，就是选择奖励模型去减少哪些误差。如果损失与评估指标不一致，模型会把容量花在指标不给予回报的部分。** 对标签缩尾、将标签转为秩，或改变训练目标，都是从不同方向处理同一类错配。
#
# **解读数值大小要考虑样本。** 正 IC 数值很小，只基于 2019、2020 两个验证折，第二年又包含卖出波动率收取风险补偿正是为了承担的重大事件。一个市场状态就能明显改变两折均值。整张网格一致、有机制支持的是平方误差与另外两种目标的差异；不能据此给 Huber 和绝对误差排名，也不能为某个配置的具体数值背书。
#
# **大多数配置很早达到峰值。** 十五个中有十个在第一或第二个检查点、即计划迭代的前五分之一内获得最高 IC，随后漂移。结合目标函数的发现，这呈现出一种图景：模型很快提取可用信号，剩余迭代则更多追逐训练窗口的尾部。平方误差恰好奖励这种拟合，这也是它最终落在零下最远处的部分原因。
#
# **在这里，检查点的影响小于训练目标。** 固定训练长度时，十五个配置间的 IC 极差，约为单个配置十个检查点间极差的三倍。这是一种较少见的情形：决定答案的主要是事先声明的建模选择，而非碰巧停在何处。第一名仍然是 150 个数的最大值，不能放心地当作单一结果引用；不过第二幅图呈现的整体格局并非停止点选择制造的假象。
#
# **这一切都不负责选择策略。** IC 只回答预测能否正确排序仓位，不能回答交易这些仓位在扣除成本后是否赚钱。卖出波动率时，这种差距尤其突出：排序可能正确，但尾部仍足以毁掉策略，因为秩指标可以把巨亏与小亏当作相邻名次，而实际损益绝非如此。下游依据 [`12_backtest`](12_backtest.ipynb) 对新发布集合产生的验证回测夏普比率选择；检查点是所选配置的一部分。
#
# **已知局限。** 只有两个验证折，其中一个含有主导所比较尾部行为的波动率事件。IC 按各日存续仓位计算秩相关后取平均，没有调整同期跨式仓位重叠带来的依赖，因此是诊断而非统计检验。网格在固定学习率下改变容量和损失。成交按下一交易日收盘，因为期权链只有日终报价；这一数据限制见 [`02_labels`](02_labels.ipynb)。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 在相同记录上拟合神经网络。网络按笔记本选定的损失函数做梯度下降，因此可在另一模型类别重复上述比较；若尾部确是目标区分的原因，那里应出现相同次序。
