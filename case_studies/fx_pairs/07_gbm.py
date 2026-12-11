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
# <a id="fx-pairs-what-a-tree-can-express-that-a-weighted-sum-cannot"></a>
#
# # 外汇货币对：树能表达哪些加权和无法表达的关系
#
# [`06_linear`](06_linear.ipynb) 揭示了这个货币对集合的两个特点。这 20 个货币对是八种货币之间的报价，因此横截面上的货币对并不独立：美元一有波动，所有一侧为美元的货币对都会在同一时刻体现出同向的美元变动。惩罚项能处理特征间的共线性，却无法消除这种依赖。在这些限制下，遍历不同的惩罚设置，使排序表现从零以下提高到了略高于零的水平。
#
# 梯度提升改变的是模型能表达的关系，横截面本身的结构依然如故。线性模型给每个特征分配一个权重，并在所有情况下使用这个权重。树则可以在一个特征划定的区域内，按另一个特征继续划分。因此，即使没有人为构造相应的特征列，树也能表达“美元呈现趋势时按动量排序，否则按套息收益排序”。这种能力能否改善汇率横截面的排序，正是这里要研究的问题。提出这个问题有充分理由：货币收益率通常被建模为随市场状态而变，而所谓市场状态，恰恰是指一个变量所处的条件会改变另一个变量的表现。
#
# 模型能学到什么，取决于以下三个设置，本笔记本会逐一改变它们：
#
# - **模型容量**由 `num_leaves` 设定，它决定一棵树最多能将特征空间划分成多少个区域，进而决定树能表达多精细的条件。
# - **损失函数**决定怎样衡量“预测错了多少”。使用平方误差时，观测值的权重取决于误差的平方；绝对误差和 Huber 损失则不采用这种加权方式。汇率日收益率的尾部没有大宗商品或加密货币收益率那么厚，因此本案例可以作为对照，用来检验目标函数之所以重要，是否确实源于尾部特征所提示的机制。
# - **何时停止**由树的数量决定。提升模型每次迭代后的状态都可以用于预测，因此每种配置都会在自身训练过程中的十个位置接受评分。
#
# **检查点是配置的一部分，不能仅仅视为拟合过程中的细节。**十五种预先声明的配置，每种取十个检查点，就有 150 个候选模型。若把表中排名第一的那一行当作一次实验的结果来报告，实际报告的就是 150 个数中的最大值。
#
# **学习目标。**完成本笔记本后，你将能够：
#
# - 读懂预先声明的梯度提升参数网格，说明每种配置改变了哪些设置。
# - 解释为什么提升模型在每个检查点都会产生一个结果，而线性模型总共只产生一个结果，以及这对候选模型计数有何影响。
# - 阅读样本外信息系数随树的数量变化的学习曲线，判断表面上的峰值究竟是转折点，还是十个含噪读数中的最大值。
# - 说明树集成能表达哪些带惩罚项的线性模型无法表达的关系，并根据结果判断这种能力能否改善当前横截面的排序。
# - 区分两种情形：模型能对存在依赖关系的横截面准确排序，以及模型确实发现了许多彼此独立的事实。
#
# **书中参考章节**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索计数与运行日志）介绍了本笔记本写入的运行日志。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前推验证的各折，[`06_linear`](06_linear.ipynb) 已拟合用于与本模型总体比较的线性模型总体。
#
# **写入内容**：每种配置对应一次训练运行，每种配置的每个检查点对应一个完整的验证预测集。这些结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录下，并归入一个有名称的总体。
# [`13_backtest`](13_backtest.ipynb) 读取该总体，依据验证期回测的夏普比率进行选择。**选择在该回测笔记本中进行，当前笔记本不做选择。**

# %%
# 中文说明
# 在前推验证的各折上拟合预先声明的外汇货币对梯度提升模型总体。
"""Fit the declared FX pairs gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    population_supersedes,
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
SUPERSEDES_POPULATION: str = "23abc9ef1009"

# %%
study = open_study("fx_pairs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 这里使用与线性模型笔记本相同的标签，理由也一样：在相同的目标、验证折和特征上比较两个模型族，结果的差异就来自模型族本身。这里对全部三个预测期限进行拟合，而非只选一个期限，也是为了检验线性模型笔记本的发现：随着预测期限延长，参数网格所能达到的最佳结果和得分高于零的配置数都随之上升。

# %%
declared_labels(study, "gbm")


# %% [markdown]
# 每个标签的配置清单位于 `config/training/{label}.yaml`，其中 `gbm:` 下列出了 15 种有名称的配置，每种都对应 `case_studies/config/lgb/` 中的一项预设。网格由以下两个维度交叉组合而成：
#
# - **五种容量设置。**`default` 使用库默认的叶节点数，其余四种分别固定为 7、15、31 和 63。叶节点数直接决定一棵树能把特征空间划分得多细。它决定模型能否表达“美元呈现趋势时按动量排序，否则按套息收益排序”这样的条件，即关于一个特征的规则只在另一个特征划定的区域内成立。
# - **三种目标函数。**`mse` 最小化平方误差，`mae` 最小化绝对误差。`huber` 在残差较小时表现得像平方误差，残差幅度超过阈值后则表现得像绝对误差。阈值由每一折自身标签的离散程度确定。
#
# 所有配置都使用相同的学习率，执行相同次数的提升迭代，因此可以单独考察容量和损失函数的影响，避免与训练轮数的影响混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围。范围缩小后，本次运行声明的成员集合就与标准总体不同。总统一经写入便不可更改，因此这样的运行必须使用自己的名称发布。否则，在新的工作区中，它会把不完整的快照登记在标准总体名下；如果完整总体已经存在，注册表则会拒绝写入。将已加载的行与完整的声明目录对照，就能发现这两个设置中的任何一个是否缩小了范围，并在此处给出提示，免得几个单元格之后才出现一条关于哈希值的消息。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应起来
#
# 解析请求时，程序会读取标签和特征文件，计算各折的边界，准确确定每次拟合必须预测哪些行，并为所有依赖数据的参数算出实际使用的值。Huber 损失的阈值就是一例：它等于训练标签标准差的一定比例，因此每一折都根据自身数据计算阈值，各折的取值也不同。
#
# 这一步尚未拟合任何模型，可以先检查计划。需要核对四点：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 各自在所有行中的取值都应一致。**如果某一行不同，就意味着该配置的评估样本与相邻配置不同。
# - **`folds` 在所有行中都应相同**，且等于前推验证的划分次数。
# - **`validation_start` 和 `validation_end` 应标出开发样本的起止边界**，末尾留出的数据应完全不可见。
# - **`checkpoints` 是本计划区别于线性模型计划的地方。**它表示每种配置将为多少个训练状态发布预测。用它乘以行数，就能得到本笔记本即将创建的候选模型数。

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
# ## 3. 拟合模型总体
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内的数据行；
# 2. 将设计矩阵转换为 LightGBM 使用的数值精度，并保留缺失值。树会将缺失值送入相应的分支，如果在这里用中位数填补，就等于给模型提供了一个从未实际观测到的值；
# 3. 按预先声明的提升迭代次数进行拟合；
# 4. 在每个检查点，仅使用截至该次迭代已构建的树，对该折的验证数据行进行预测。
#
# 正是第 4 步让一次拟合产生多个结果。对每个检查点，将各折的预测拼接成一个覆盖整个验证期的序列。每个序列都单独注册为一个预测集，并拥有自己的标识。
#
# 截取窗口和清理其中的数据行只取决于数据，与模型无关，因此多种配置可以共用这部分工作。实际是否共用，取决于交给执行器的请求是什么状态。未解析的请求会进入批处理流程：外层循环遍历各折，内层循环遍历配置。这样，准备好的一折数据能供所有配置使用，内存中同时只需保留一折。如果先解析请求，每种配置就会自行准备各折的数据。本例采用后一种方式，是为了让上面的计划反映实际数据。对于这种规模的横截面，花几秒钟就能在拟合任何模型之前查看计划。如果面板数据大到内存难以容纳一整套已准备好的折数据，取舍就会反过来。因此，这个调用也接受尚未解析的请求。
#
# **调用发布的是一个总体**：在首次拟合之前，先记录一份带名称且不可更改的清单，列明将生成哪些预测集。拟合完成后，清单上的每个成员都必须存在且完整，下游比较的范围由此得到明确界定。
#
# `SUPERSEDES_POPULATION` 指明本次运行所替代的总体的哈希值。总体由一组预测标识构成，因此，只要训练标识改变，无论是估计器的参数变了，还是配置清单变了，同一名称下都会产生不同的总体。如果不指明新总体取代哪个快照，注册表就会拒绝写入。各代总体之间的这种承继关系，是区分各代的唯一记录。
#
# 默认值是已发布总体实际取代的上一代总体的哈希值，并非空值。计算快照哈希值时，这个哈希值本身也是输入之一。如果将它留空，本次运行就会算出不同的总体，因与已有记录不符而遭拒。沿用已发布运行使用的值，本笔记本再次运行时才能解析到它原先发布的总体，而不会产生新总体。
#
# 是否传入声明的哈希值，由 `population_supersedes` 判断。现在，所有发布总体的笔记本都共用这一函数。如果声明指向当前生效的一代，就传入该值，以便重新拟合时发布下一代；如果声明指向当前一代所取代的上一代，也传入该值，以便再次运行时解析到原先发布的总体。其他情况都不传入：读者刚克隆仓库时，Git 会忽略 `run_log/`，而 `OfficialPopulation.create` 不接受声称取代了其他版本的首个版本；调用者使用自己的 `POPULATION_NAME` 时，该名称下没有上一代；缩小规模运行时，其独立注册表中没有该名称的记录，而且总体最终也会随工作区一起丢弃。
#
# **一个总体涵盖所有标签**，因为一次运行会拟合所有标签。总统一经写入便不可更改。如果笔记本在同一名称下每次只拟合一个标签，那么第一个标签可以发布，到第二个标签就会被拒绝。将所有标签放在一起拟合，才能用一个名称指代声明的整个集合。

# %%
population_name = POPULATION_NAME or "fx_pairs-gbm-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

# 显示文字：已拟合 `{len(execution.runs)}` 种配置
print(f"{len(execution.runs)} configurations fitted")
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样重新运行本笔记本，只需花费读取数据的时间。每个标识都会根据输入重新推导，注册表中已有相匹配的记录，执行器会直接返回已存储的结果，无需再次拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请在工作区中打开本研究。该工作区有自己的注册表和产物，读取的标签和特征则相同：
#
# ```python
# study = open_study("fx_pairs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_1d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# 使用 `CONFIG_NAMES` 可以只拟合清单中声明的部分配置。要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在相应标签的配置清单中，把 `leaves_127_huber` 列在 `gbm:` 下。编辑现有预设会改变该配置的标识，因此结果会作为新行与旧行并存，不会替换旧行。其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每种配置的每个检查点各占一行。`ic_mean` 表示**信息系数**：在每个验证日，分别按模型预测值和随后实际取得的收益率对货币对排序，计算这两组排名之间的相关系数，再对整个验证期的每日相关系数取平均。
#
# 表格先按标签排序，再按 IC 排序。每个标签分组的首行，正是本笔记本要说明的解读陷阱。每个标签有十五种配置，每种各有十个检查点，排在首行的是这 150 个数中的最大值。若把它解读为一次实验的结果，就会将停止点选择带来的效果也归功于模型。在根据排名作出任何结论之前，下文会先衡量这部分影响有多大。
#
# 评估覆盖是否完整时，以每个标签自身可评分的验证日期数的最大值为准。各预测期限可供评分的日期数本来就不同，因为前瞻窗口越长，能算出完整收益率的最后一个决策日就越早。如果统一采用一个全局最大值，就会把某些标签下的全部结果标为覆盖不完整，而原因与任何模型都无关。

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
# 如果拟合了主标签，就把它排在首位。如果某次运行只拟合部分标签且未包含主标签，就按实际拟合的标签排列各子图，无需参照缺席的主标签。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 显示文字：`{catalog.height}` 个候选模型：`{catalog.n_unique('config_name')}` 种配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每种配置各取 `{catalog.n_unique('checkpoint_value')}` 个检查点，涵盖 `{len(panel_labels)}` 个标签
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
# ### 增加树的数量有什么影响
#
# 每条曲线都描绘了一种配置的样本外 IC 如何随树的增加而变化。设置检查点这一维度，就是为了画出这张图。它能区分两种仅凭训练结束时的一个数值无法区分的情况。
#
# 先升后降的曲线在两个端点之间有一个最优点：模型起初还在学习，随后开始为了更贴合训练窗口的数据而牺牲在验证折上的表现。如果一条曲线始终在零附近无趋势地波动，那么它从一开始就没有可学的规律，最高点只是噪声恰好达到峰值的位置。这一区别很重要，因为两种情况都能产生一个看起来不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    # 中文说明
    # 从预先声明的配置名称中读取损失函数。
    """Read the loss function out of a declared configuration name."""
    return next((key for key in objectives if name.endswith(key)), "mse")


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
legend_shown: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in panel.get_column("config_name").unique(maintain_order=True):
        series = panel.filter(pl.col("config_name") == config_name)
        objective = objective_of(config_name)
        # 每种损失函数只设一个图例项，无需为每种配置单列一项。十五个名称在三个子图中重复列出，会让图例比图本身还高，而图例只需说明颜色的含义。
        first_of_objective = objective not in legend_shown
        legend_shown.add(objective)
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines",
                name=objective,
                legendgroup=objective,
                showlegend=first_of_objective,
                line=dict(color=objectives[objective], width=1.5),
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
# 显示文字：不同损失函数和标签的验证期 IC 随提升迭代次数的变化
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function", font=dict(size=10)),
)
# 显示文字：纵向排列的折线图展示了平均验证期信息系数随提升迭代次数的变化。每个标签对应一个子图，每种配置对应一条曲线，颜色表示损失函数：蓝色为平方误差，琥珀色为绝对误差，铜色为 Huber 损失。每个子图都用虚线标出零线。在起点五十棵树处，曲线较为分散，随后反复交叉，没有一同升至某个峰值再回落。一日和 21 日子图中的曲线带随树的增加逐渐下移，五日子图中的曲线带则保持在起始水平。最初几个检查点上，有几条一日曲线位于零线上方，到最后一个检查点仍有两条高于零线。蓝色平方误差组的五种配置取平均后，其最终值在每个子图中都是最低的，但单条蓝线并非都如此：在 21 日子图中，一条蓝线起点最高，另一条蓝线的终点高于零线。
show_plotly_with_alt(
    fig_curves,
    "Stacked line charts of mean validation information coefficient against boosting iteration, "
    "one panel per label, with one line per configuration coloured by loss function: "
    "blue for squared error, amber for absolute error, copper for Huber. Each panel carries a "
    "dashed zero line. The lines start spread out at fifty trees and cross each other repeatedly "
    "rather than rising to a common peak and falling away. In the one-day and 21-day panels the "
    "band drifts downwards as trees are added; in the five-day panel it stays where it started. "
    "A few one-day curves are above the zero line at the earliest checkpoints and two are still "
    "above it at the last. Averaged over its five configurations the blue squared-error group "
    "ends lowest in every panel, but individual blue lines are not: one starts at the top of the "
    "21-day panel and another ends above zero there.",
)

# %% [markdown]
# 仅凭一页相互重叠的曲线，很难判断是否存在趋势以及趋势的方向。下表对每种配置计算最后一个检查点的 IC 与第一个检查点的 IC 之差，并检查最佳检查点是否落在两个端点之间。如果一个模型族仍在学习，IC 的变化应为正，峰值应位于两端之间；如果发生过拟合，变化应为负；如果没有可学的规律，变化应以零为中心，峰值则可能散落在任何位置。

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
# ### 在相同训练轮数下比较所有配置
#
# 曲线按目标函数着色，是因为这一维度背后有可检验的机制。如果厚尾观测主导了平方误差模型的拟合，三种颜色的曲线应当分开，而且随着树的增加，它们之间的距离应当拉大，因为每棵新增的树都在拟合此前各树留下的残差。
#
# 下图只取每种配置的最终状态，去掉了检查点这一维度，因此所有配置的训练轮数都相同。这样的比较不需要事后作任何选择。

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
    vertical_spacing=0.05,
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
# 显示文字：配置（按 `{order_label}` 上的验证期 IC 排序）
fig_obj.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
# 显示文字：不同损失函数和标签在最后一次迭代时的验证期 IC
fig_obj.update_layout(
    title="Validation IC at the final iteration, by loss function and label",
    height=320 * len(panel_labels),
    width=1000,
    showlegend=False,
    margin=dict(t=90),
)
# 显示文字：纵向排列的柱状图展示了最后一次提升迭代时的平均验证期信息系数。每个标签对应一个子图，颜色表示损失函数：蓝色为平方误差，琥珀色为绝对误差，铜色为 Huber 损失。所有子图中的配置均按其在 `{order_label}` 上的排名排列，每个子图都用虚线标出零线。在一日子图中，两根代表绝对误差的琥珀色柱高于零线，其余十三根均向下延伸；代表平方误差的蓝色柱最长，集中在右侧。21 日子图有五根柱高于零线，其中三根为代表 Huber 损失的铜色柱，一根为琥珀色，一根为蓝色。五日子图中有两根琥珀色柱略高于零线，其余均低于零线，其中一根平方误差柱远长于整张图中的任何其他柱。
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, one panel per label, coloured by loss function: blue for squared error, amber for "
    "absolute error, copper for Huber. The configurations are in the same order in each panel, "
    f"that order being their ranking on {order_label}, and each panel carries a dashed zero "
    "line. In the one-day panel two amber absolute-error bars clear the line and the other "
    "thirteen hang below it, with the blue squared-error bars longest and grouped at the right of "
    "the order. The 21-day panel puts five bars above the line, three copper Huber, one amber and "
    "one blue. The five-day panel puts two amber bars barely above it and everything else below, "
    "with one squared-error bar far longer than any other in the figure.",
)

# %% [markdown]
# <a id="whether-the-horizon-does-here-what-it-did-to-the-linear-grid"></a>
#
# ### 预测期限的影响是否与线性模型网格中相同
#
# 这个问题承接自 `06_linear`，这里让所有配置都训练相同的轮数，再作回答。在线性模型网格中，随着预测期限延长，完整覆盖验证期的配置所达到的最高 IC 和 IC 高于零的配置数都随之上升。下表显示树集成是否也呈现这一规律。

# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="whether-the-loss-function-separates-them"></a>
#
# ### 不同损失函数的表现是否有别
#
# 上图用颜色呈现了不同损失函数的表现，这里用数值来检验图中所见：对每个标签，列出最后一次迭代时采用各损失函数的配置的平均 IC，以及最终 IC 高于零的配置数。在厚尾案例中，Huber 损失排名最高，绝对误差其次，平方误差最低。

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
# ### 各标签的分布尾部有多厚
#
# 损失函数为何会改变排序指标，通常的解释与标签分布的尾部有关。采用平方误差拟合时，残差按平方计入损失，因此一个极端观测值对拟合的影响可能超过许多个普通观测值。绝对误差和 Huber 损失没有这种特性，而追逐极端值也不会得到排序指标的奖励。如果这一机制确实在起作用，那么 Huber 损失、绝对误差、平方误差从高到低的排序，在尾部最厚的标签上应该最清晰。
#
# 超额峰度可以直接衡量尾部厚度，因此值得先测量，再判断这一解释是否适用。正态分布的超额峰度为零；数值越大，说明罕见的大幅波动对方差的贡献越大。
#
# 磁盘上的标签文件一直覆盖到数据末尾，包括留出集。如果使用全部数据计算，就会把部分依据封存结果得出的统计量带入验证阶段的笔记本。因此，每个标签都只取截至其自身 `validation_end` 的数据行。这个开发期边界与解析该标签的拟合请求时所用的边界相同，直接取自计划，无需重新推导。不同标签的边界不同，下表中的 `development_end` 给出各标签对应的截止日期。

# %% tags=["results"]
# 每个标签都有自己的开发期截止日期，因为前瞻窗口越长，决策日期就必须越早截止，才能让结果落在开发期内。如果统一采用全局最晚日期，21 日标签就会按一日标签的日期截断，从而保留一些前瞻窗口终点落入留出集的决策日期。
development_end = dict(plan.group_by("label").agg(pl.col("validation_end").max()).iter_rows())
tails = pl.DataFrame(
    [
        {
            "label": label,
            "development_end": development_end[label],
            "rows": measured.height,
            "excess_kurtosis": measured.get_column(label).kurtosis(),
        }
        for label in panel_labels
        for measured in [
            pl.read_parquet(study.labels.get(label).path)
            .filter(pl.col("timestamp") <= development_end[label])
            .drop_nulls(label)
        ]
    ]
)
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点对同一配置的 IC 有多大影响
#
# 对每种配置和每个标签的组合，只看一个数：该配置在自身十个检查点上的 IC 极差。这个数值有助于判断，停止点是否值得仔细选择，还是选择实际上由噪声决定。如果一种配置在自身训练过程中的 IC 变化幅度超过不同配置之间的差异，那么主导排名的就是检查点，而非模型本身。
#
# 下表将这个问题归结为每个标签上的一项比较：一边是固定训练轮数时十五种配置之间的 IC 极差，另一边是先计算每种配置在自身各检查点上的 IC 极差，再取这些极差的中位数。两者的比值接近一，说明两项决策的影响相当，选择检查点与选择模型同样重要。随后列出每个标签下 IC 极差最大的五种配置。

# %%
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
comparison = (
    final.group_by("label")
    .agg(across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min())
    .join(
        spread.group_by("label").agg(within_one_configuration=pl.col("checkpoint_range").median()),
        on="label",
    )
    .with_columns(ratio=pl.col("across_configurations") / pl.col("within_one_configuration"))
    .sort("label")
)
comparison

# %% tags=["results"]
spread.group_by("label", maintain_order=True).head(5)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得留意的结果
#
# **在实际交易采用的预测期上，梯度提升的 IC 仅略高于零，线性模型也曾越过零线。** `06_linear` 遍历不同惩罚强度后，二十八种单日配置中有十种的 IC 高于零；这里的十五种配置中，只有两种在训练结束时高于零，且高出的幅度都不到千分之二。这是首先要仔细解读的结果，因为两类模型的表现排序恰与人们对“表达能力更强的模型类别”的预期相反。模型容量是有代价的：一棵树可以根据一个特征的取值来决定如何使用另一个特征，也就可能发现只在训练窗口内成立、过后便不再成立的条件。模型发现的关系一旦反转，就会表现为负的样本外信息系数。
#
# **考虑到截面中各货币对相互依赖，这个结果并不意外。** 这 20 个货币对是八种货币之间的报价，因此，其中可供发掘的信息很大程度上只是同一个事实——哪些货币强势——以二十种方式呈现。带惩罚项的线性模型处理这种结构的效果不佳，但其表现可以预料。面对同样的数据行，树集成有更多方式拟合这些货币在训练窗口内强弱变化的具体轨迹，而在样本外失效的恰是这些额外的拟合方式。特征之间的共线性与截面中货币对之间的依赖性是两个不同的问题，两类模型都没有解决后者。
#
# **增加树的数量没有带来改善，在三个预测期中的两个上甚至使表现变差。** `trees_effect` 数据表给出了衡量结果：在单日和 21 日预测期上，配置的 IC 变化中位数为负，三分之二的配置在终点的 IC 低于起点；在五日预测期上，精确到小数点后五位，IC 变化中位数为零。三个预测期都没有呈现出模型起初仍在学习时应有的曲线形态，即先升至峰值，再回落。
#
# `interior_peaks` 统计有多少种配置在首尾之间的检查点取得最高 IC。这里只报告计数，不据此推断。每种配置的十个读数并非十次独立测量：检查点 *k+1* 对应的是同一个模型，只是增加了树，因此同一配置的 IC 序列具有很强的序列相关性。即使完全没有趋势，这类序列的最大值也更容易出现在两端。如果不知道这些序列在无趋势时的基准水平，那么三个预测期的十五种配置中分别有七种、八种和八种在内部达到峰值，就只是一项描述，无法为任何一方提供证据。
#
# IC 从起点到终点的变化只能支持一个更有限的结论，不能说明“没有理由提前停止”。在单日和 21 日预测期上，三分之二的配置在终点的 IC 低于起点，而五日预测期的变化中位数为零。因此，在三个预测期中的两个上，按规则在第一个检查点停止，表现会优于一直训练到最后一个检查点。这说明此处的 500 棵树并非调优所得：网格固定了训练长度，以便比较模型容量和损失函数，额外的树对这项比较没有帮助。这并不说明找不到合适的停止点。如果根据这些曲线选择停止点，那就是在看过各验证折的结果后再作选择。正因如此，检查点会带入 `13_backtest`，作为选择的一部分，而不在这里确定。
#
# **线性模型网格呈现的预测期效应在这里没有完全重现。** 在 `06_linear` 中，随着三个预测期依次延长，最高 IC 和 IC 高于零的配置数都随之上升。最后一次迭代的 `horizons` 数据表显示，21 日预测期的两项指标都明显领先于另外两个预测期，而单日和五日的表现相当：五日最佳配置的 IC 略低于单日最佳配置，两者的 IC 高于零的配置数相同。因此，这一规律在长预测期上成立，但从单日延长到五日时并不成立。仅凭一个案例、每个标签十五种配置，还不足以解释原因；它能说明的是，在下一个笔记本中，不能未经检验就把“预测期越长，预测效果越好”当作规律。
#
# **平方误差在每个预测期都排在末位，另外两种损失函数则各有领先。** 查看 `objective_summary`：按最后一次迭代的平均 IC 排序，`mse` 在三个标签上都垫底，所有配置中只有一次最终取得正 IC。Huber 损失在单日和 21 日预测期上领先，绝对误差在五日预测期上领先。就这一点而言，排序与厚尾案例报告的结果一致，也是本次网格比较对损失函数效应所能支持的结论。
#
# **尾部厚度解释不了这种差距，本案例揭示了这一点。** 常见的解释是，平方误差会驱使模型追逐极端观测值，而排序指标并不奖励这种做法，因此在尾部最厚的标签上，平方误差的表现理应最为吃亏。`tails` 数据表显示，单日标签的尾部远比另外两个标签厚，因为在较长窗口内汇总收益率会平滑极端波动。然而，表现最好与最差的目标函数之间的差距在五日预测期上最大，在 21 日预测期上最小。排序依然成立，但差距并未随尾部厚度朝该机制预测的方向变化。在一次运行中对同一案例的三个预测期分别拟合，使这项检验成为可能，因为特征、交叉验证折和货币对范围都保持不变，只有标签发生变化。要弄清原因，还需做一项本网格没有做的对照：比较同一标签在剔除尾部极端值前后的结果。因此，这里将其记为待解问题。
#
# **选择检查点与选择模型的影响在同一量级。** 对照表比较了两个极差：一是固定训练长度时十五种配置之间的 IC 极差，二是每种配置在自身十个检查点上的 IC 极差，再取各配置的中位数。前者较大，约为后者的一至三倍，具体取决于标签。这个结果并不让人安心。21 日标签的比值接近一，这意味着选择何时停止几乎与选择拟合哪种模型同样重要，而停止点是在看过验证折的结果后选定的，拟合哪种模型却是事先决定的。
#
# **接近零的负 IC 所能说明的，比绝对值很大的负 IC 少。** 如果一个模型能稳定地给出与实际情况相反的截面排序，就说明它拟合出了一种关系，只是符号反了；这种结果仍有信息价值。本案例中的 IC 绝对值很小，因此更忠实的概括是，这类模型无论正向还是反向，都无法对这个截面给出可靠排序，谈不上稳定地排错。
#
# **以上分析没有选出任何模型或检查点。** IC 衡量预测能否正确排列货币对，而依据这些预测交易的策略在扣除成本后能否盈利，是另一个问题。[`13_backtest`](13_backtest.ipynb) 将根据验证期回测的夏普比率，从刚刚发布的候选集合中作出选择，检查点也是选择的一部分。一类模型如果 IC 未能高于零，参加这项比较时就没有已确立的排序优势。这是本笔记本观察到的事实，不能据此断定回测结果。
#
# **已知局限。** 这里的 IC 是每日秩相关系数的平均值，没有针对共享同一种货币的货币对之间的依赖性作调整。这正是前文所述的结构，因此，计算每日相关系数时，有效独立观测数少于货币对数量。五日和 21 日标签还存在单日标签没有的另一种依赖性：相邻决策日的前瞻窗口大部分重叠，因此各日的相关系数也不是独立观测。网格在固定学习率下改变模型容量和损失函数，而每个目标函数只有五种配置，可供比较的依据有限。此外，这里的每个数值都来自验证折，而案例进行到这个笔记本时，这些验证折的结果已经被反复查看过。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将用专为表格数据设计的神经网络考察同一个问题。到目前为止，已有两类模型在这个截面上完成拟合。接下来值得留意的是，第三类模型是否会以与树集成相同的方式失效；如果是，原因就更可能在于截面本身，而非某个特定模型。
