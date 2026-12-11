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
# <a id="cme-futures-capacity-loss-function-and-when-to-stop-adding-trees"></a>
#
# # CME 期货：模型容量、损失函数，以及何时停止增加树
#
# [`06_linear`](06_linear.ipynb) 用一组不同的惩罚参数在这 69 个特征上拟合了线性模型。对于策略章节实际交易的五日期限，模型预测与远期收益率的秩相关性很弱。线性模型只能表达以恰当形式提供给它的关系：它之所以能识别持有收益与动量的交互作用，是因为有人把这两列相乘，并将乘积命名为一个特征。梯度提升没有这种限制。它依次构建浅树，每棵树都拟合前面各棵树留下的误差。一棵树可以在其他特征划定的区域内按某个特征继续分裂，因此模型能自行发现交互作用，无须事先提供交互项。
#
# 问题恰恰在于这种自由度。什么关系都能表达的模型也能拟合噪声，而 30 个品种、69 个特征给了它充足的拟合空间。拟合能走多远由三个因素控制，本笔记本逐一改变这三个因素：
#
# - **模型容量**由 `num_leaves` 设定，决定一棵树最多能把特征空间划分为多少个区域。七个叶节点可以表达少数几种条件，63 个叶节点则可以划分得很细，但这样的划分可能只对训练窗口内的数据有描述力。
# - **损失函数**决定怎样衡量“预测错了多少”。在这里，它比在股票投资范围内更为重要。大宗商品收益率具有厚尾，平方误差下每个观测对损失的贡献等于其误差的平方，因此一次极端波动的权重可能是一次典型波动的数百倍。绝对误差和 Huber 损失不会这样放大极端误差，所以比较这三种目标函数，就是在比较它们各自允许尾部观测在多大程度上左右拟合。
# - **何时停止**由树的数量决定。与线性拟合不同，提升模型在每次迭代后都可以用于预测，因此本笔记本在每个配置自身训练过程中的十个时点评分，而不只在最后评分。
#
# 第三个因素改变了结果的解读方式。**检查点是模型配置的一部分，不能当作拟合过程中的细节。** 对声明的 15 个配置各取十个检查点评分，每个标签就有 150 个候选模型，本案例声明的两个标签合计有 300 个。如果只算作 15 个候选，却暗中保留每个配置表现最好的一次迭代，就相当于把十个数的最大值当成一次测量的结果来报告。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读懂声明的梯度提升参数网格，说明每个配置改变了哪些参数。
# - 解释为什么提升模型在每个检查点都产生一个结果，而线性模型总共只产生一个结果，以及这对候选模型的计数有何影响。
# - 解读样本外信息系数随树的数量变化的学习曲线，区分仍在学习的模型和已经开始过拟合训练窗口的模型。
# - 说明损失函数的选择如何体现对标签分布尾部的看法，并说明这与基于排名的指标所看重的预测表现有何关系。
# - 认识到看过结果后再为每个配置挑选最佳检查点也是一次选择，并指出实际在哪一步进行选择。
# - 比较同一网格在两个预测期限上的表现，说明两者表现的逆转排除了什么解释。
#
# **书中参考**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调整提升模型）。第 6 章第 6.7 节（搜索计数与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定前向滚动验证的各折，[`06_linear`](06_linear.ipynb) 已拟合用来与本组模型比较的线性模型集合。
#
# **写入内容**：每个配置对应一条训练运行记录，每个配置与检查点的组合对应一套完整的验证预测。这些结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，并归入一个有名称的集合。[`13_backtest`](13_backtest.ipynb) 读取该集合，根据验证期回测的夏普比率进行选择。**选择在那一步进行，本笔记本不做选择。**

# %%
# 中文说明
# 在前向滚动验证的各折上拟合已声明的 CME 期货梯度提升模型集合。
"""Fit the declared CME futures gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.cme_futures.research_workflow import supersedes_declaration
from case_studies.research import (
    SUPERSEDES_LIVE,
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
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE

# %%
study = open_study("cme_futures", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 这里沿用线性模型笔记本拟合的两个标签：`fwd_ret_5d` 是决策日之后五个交易日的总收益率，`fwd_ret_21d` 是之后 21 个交易日的总收益率。固定标签集使两个模型集合具有可比性：模型族不同，预测目标相同。这也让我们能继续考察预测期限的问题。`06_linear` 发现，21 日标签的最佳 IC 达到实际交易所用五日标签的五倍。只在一个标签上拟合网格，无法判断这种差异来自预测期限还是线性模型族。如有需要，可用 `LABELS` 将运行范围限制为标签的一个子集；默认使用配置菜单声明的全部标签。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个标签的配置菜单位于 `config/training/{label}.yaml`，在 `gbm:` 下列出 15 个具名配置，每个配置都对应 `case_studies/config/lgb/` 中的一个预设。两个菜单声明的是相同的十五个配置，因此整个网格拟合两遍，每个预测期限各一遍。这个网格由两个维度交叉组合而成：
#
# - **五种容量设置。** `default` 使用库默认的叶节点数，其余设置分别固定为 7、15、31 和 63。叶节点数直接控制一棵树划分特征空间的精细程度，也决定它能否表达某个板块特有的行为。
# - **三种目标函数。** `mse` 最小化平方误差，`mae` 最小化绝对误差。`huber` 在残差较小时表现得像平方误差，残差超过阈值后则表现得像绝对误差，阈值由各折自身标签的离散程度推得。
#
# 每个配置的提升迭代次数和学习率都相同，因此可以单独考察容量和损失函数的影响，避免与训练长度的影响混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都可以缩小拟合范围。缩小范围后，本次运行声明的成员就与标准集合不同。集合一经写入便不可更改，因此这类运行必须使用自己的名称发布。将载入的各行与完整的声明目录比较，就能发现任一设置是否缩小了范围，并在这里直接提示，无须等到几个单元格之后才看到一条关于哈希值的消息。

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
# 解析过程会读取标签和特征文件，计算各折的边界，确定每次拟合必须预测哪些行，并为所有依赖数据的参数算出实际取值。Huber 阈值就是其中之一：它取训练标签标准差的一定比例，因此每折的数值不同，要根据该折自身的数据确定。
#
# 这一步尚未拟合模型，可以先检查计划。需要核对四项：
#
# **按标签分别核对，不要跨整张表核对。** 每个标签在 `config/setup.yaml` 中都有自己的样本剔除缓冲期：主标签为 `5D`，变体标签为 `21D`。因此，两个预测期限解析出的折边界和符合条件的样本各不相同，这也是把 `label` 放在第一列的原因。
#
# - **同一标签的所有行中，`feature_count`、`eligible_entities` 和 `eligible_rows` 各自的值都应一致。** 如果某行与同一标签下的相邻行不同，说明这个配置与其他配置使用了不同的评估样本。不同标签之间出现差异则是设计使然。
# - **所有行的 `folds` 都相同**，其值等于前向滚动划分的次数。这一项在不同标签之间也应一致。
# - **`validation_start` 和 `validation_end` 界定开发样本的验证区间**，末尾留出的数据完全不可见。21 日标签的 `validation_end` 较早，因为远期窗口越长，可用的决策日期就必须越早截止，才能让窗口内的收益落在开发期之内。
# - **`checkpoints` 是这份计划与线性模型计划的区别。** 它表示每个配置会为多少个训练状态发布预测。将它乘以行数，就得到本笔记本即将创建的候选模型数。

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
    "label",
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
# ## 3. 拟合模型集合
#
# `run_model_population` 对每个已解析的请求执行拟合。处理一个请求时，它会遍历各折，对每一折执行以下操作：
#
# 1. 取出该折训练窗口内的数据行，
# 2. 将设计矩阵转换为 LightGBM 使用的数值精度，并保留缺失值。树会将缺失值导向相应的分支，如果在这里用中位数填补，就等于给模型提供一个从未被观测到的值，
# 3. 按声明的提升迭代次数拟合模型，
# 4. 在每个检查点预测该折的验证行，只使用截至该次迭代已构建的树。
#
# 正是第 4 步让一次拟合产生多个结果。对每个检查点，将各折的预测拼接成一个覆盖整个验证期的序列。每个序列都单独注册为预测集，拥有自己的标识。
#
# 这里每个配置都单独准备各折数据，这是先解析上述请求再运行的结果。已解析的请求会直接进入各自的拟合流程。只有未解析的请求才会交给该模型族的批处理程序，后者在外层遍历各折，在内层遍历配置，因此所有配置可以共用同一套准备好的分折数据。
#
# 本笔记本选择先解析，并为此承担额外开销，因为我们要看的正是上面的计划表。解析后的请求知道实际特征数、符合条件的行数以及各折边界，可以在拟合前将它们列出来。如果用未解析的请求制订计划，程序会根据占位折算出相同的标识，因此表中虽然能列出配置名称，却无法说明每个配置实际会读取哪些数据。对于这个面板，重复准备的开销可以接受，能事先查看计划更有价值。如果面板较大、不值得重复准备，就直接传入未解析的请求，让批处理程序每次只保留一套分折数据。`us_equities_panel` 就是编写这个程序时针对的案例。
#
# **这次调用发布的是一个集合**：在第一次拟合前，就把将要生成的预测集写入一份有名称、不可更改的清单。运行结束后，每个成员都必须存在且完整，这样后续比较才有明确的范围。
#
# **一个集合涵盖两个标签**，因为一次运行会拟合两个标签，而集合记录的就是该次运行声明的内容。集合一经写入便不可更改。如果笔记本在同一名称下每次只拟合一个标签，第一个标签可以发布，第二个则会被拒绝。本笔记本改为一起拟合两个标签之前，就遇到过这种情况。
#
# `SUPERSEDES_POPULATION` 指定本次运行要取代的集合的哈希值。集合由一组预测标识构成，因此任何会改变训练标识的改动，无论是更改估计器的一个参数，还是更改配置菜单，都会在同一名称下产生不同的集合。如果未指明它取代哪个快照，注册表就会拒绝写入。这条承继记录是区分各代集合的唯一依据。
#
# 默认值 `"live"` 指向运行开始时生效的那一代，因此不会像写死的哈希值那样，每发布一代就过时。原样重跑笔记本时，解析得到的就是它已发布的集合；重新拟合时，则会发布接替它的下一代。
#
# **不能无条件传入这项声明**。`population_supersedes` 负责判定何时必须省略它，共有三种情况。预览集合会随工作区一起丢弃，没有需要延续的承继记录，因此 `run_model_population` 会拒绝带有哈希值的预览集合。如果传入哈希值，本笔记本每次预览都会在拟合前失败，用作生产运行前置检查的小规模预览也会因与模型无关的原因报错。另外两种情况都是集合尚不存在：仓库中没有 `run_log/`，因此读者在刚检出的代码中运行本笔记本时，写入的是首个版本；缩小运行范围并使用自己的 `POPULATION_NAME` 时也是如此。`OfficialPopulation.create` 不允许首个版本声明取代任何既有版本，所以若不省略这项声明，两种运行都会失败。
#
# 如果已有一代集合，而声明既未指向这一代，也未指向它所取代的上一代，就不传入哈希值。`OfficialPopulation.create` 随即拒绝变更后的集合，并指出所需的快照。是否拒绝由注册表决定，省略哈希值正是为了把判断交给它。
#
# **预览情形在这里判断，不在辅助函数内部判断。** `population_supersedes` 会读取 `study.root`，而维护者工作树中的预览没有独立的根目录：`open_study` 就地读取通过符号链接访问的生成目录，只重定向写入操作。因此，查找会找到标准运行中生效的那一代，并返回真实的哈希值；`run_model_population` 不允许预览使用这个值，运行会在首次拟合前终止。只在能够处理这项声明的执行层级传入它，预览才能正常运行。

# %%
population_name = POPULATION_NAME or "cme_futures-gbm-validation-v1"
supersedes = population_supersedes(
    study,
    name=population_name,
    declared=supersedes_declaration(EXECUTION_TIER, SUPERSEDES_POPULATION),
)
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：已拟合 `{fitted}` 折，已复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样重跑本笔记本只需花费读取数据的时间。程序会根据输入重新推导每个标识，注册表中已有匹配的记录，因此运行程序直接返回已存储的结果，无须再次拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请指定工作区来打开本研究。工作区保存自己的注册表和产物，并读取相同的标签和特征：
#
# ```python
# study = open_study("cme_futures", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_5d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# 使用 `CONFIG_NAMES` 可以只拟合菜单中声明的部分配置。要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在相应标签菜单的 `gbm:` 下列出 `leaves_127_huber`。编辑现有预设会改变该配置的标识，因此其结果会注册为一条新记录，与旧记录并存。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每个配置与检查点的组合占一行。`ic_mean` 表示平均**信息系数**：在每个验证日，分别按模型预测值和随后实现的收益率对品种排名，计算两组排名的相关系数，再对整个验证期的每日相关系数取平均。
#
# 表格先按标签排序，再按 IC 排序。每个标签分组的第一行，就是本笔记本要说明的解读陷阱。一个标签下排名第一的值是 150 个数的最大值，来自十五个配置，每个配置各有十个检查点。如果把它读作一次实验的结果，就会把停止时点带来的贡献也归到模型身上。下文先衡量这部分贡献有多大，再根据排名得出结论。
#
# 覆盖度以每个标签自身可评分的最大验证日期数为基准。远期窗口越长，可用的决策日期就越早截止，因此各期限原本就有不同数量的可评分日期。若统一采用全局最大值，就会把某个标签下的所有结果都标记为不完整，原因却与任何模型都无关。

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
# 如果拟合了主标签，就将它排在首位。如果只运行部分标签且未包含主标签，则按实际拟合的标签排列各面板，无须参照缺席的主标签。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 显示文字：`{catalog.height}` 个候选模型：`{catalog.n_unique('config_name')}` 个配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每个配置各取 `{catalog.n_unique('checkpoint_value')}` 个检查点，涵盖 `{len(panel_labels)}` 个标签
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
# ### 增加树的数量有何影响
#
# 每条曲线展示一个配置的样本外 IC 如何随树的增加而变化。设置检查点这个维度就是为了画出这张图，区分仅凭训练结束时的单个数值无法辨别的两种情形。
#
# 先升后降的曲线在区间内部有一个最优点：模型起初仍在学习，随后开始过度拟合训练窗口，验证折上的表现随之下降。如果曲线始终在零附近无趋势地波动，就说明模型从一开始就没有什么可学，其最高点只是噪声碰巧达到峰值的位置。区分两者很重要，因为两种情形都能产生一个看起来相当不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    # 中文说明
    # 从已声明的配置名称中提取损失函数。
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
                    # 每种损失函数只设一个图例项，不为每个配置单列一项：图中要比较的是颜色所代表的损失函数，逐条标注三十条曲线反而会淹没这个重点。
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
# 显示文字：不同损失函数和标签下，验证期 IC 随提升迭代次数的变化
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 有多少条曲线曾在某个检查点跌破零，可以直接从数据表中统计，因此替代文本读取实际数值。两个五日配置在最早的检查点略低于零，与零相差不到千分之一；若将整个面板描述为全部为正，就与数据不符。
dip_text = " and ".join(
    f"{row['below']} of {row['total']} in the {row['label']} panel"
    for row in curves.group_by("label")
    .agg(
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示验证期平均信息系数随提升迭代次数的变化，每个配置一条线，按损失函数着色：深藏青色表示平方误差，金色表示绝对误差，铜色表示 Huber 损失。每个面板都用虚线标出零线。五日面板中的曲线大多位于零线上方，金色和铜色曲线最高，从 250 棵树起，有三条藏青色平方误差曲线位于零线上或略低于零线。21 日面板中的曲线位于零线下方，其中一条铜色曲线在 250 至 350 棵树之间触及零线，最低的两条藏青色曲线从 250 棵树起在 -0.035 和 -0.045 之间波动。按底层数据表统计，曾在某个检查点跌破零的曲线数为 `{dip_text}`。没有哪个停止时点明显占优：五日曲线相互交叉，而 21 日曲线大多随着树的增加逐渐走低。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber. Each panel carries a dashed zero line. The five-day panel sits "
    "mostly above that line, with gold and copper lines running highest and three navy "
    "squared-error lines at or just below it from 250 trees on; the 21-day panel sits below it, "
    "one copper line touching it between 250 and 350 trees, and its two lowest navy lines run "
    "between -0.035 and -0.045 from 250 trees on. Counted from the underlying frame, the lines "
    f"that dip below zero at some checkpoint are {dip_text}. No single stopping point stands "
    "out: the five-day lines cross one another, and most 21-day lines drift lower as trees are "
    "added.",
)

# %% [markdown]
# 仅凭一页相互重叠的曲线，很难判断它们是否有趋势，以及趋势朝哪个方向。下表对每个配置计算末个检查点与首个检查点的 IC 之差，并检查最佳检查点是否位于区间内部。仍在学习的模型族应表现为 IC 变化量为正，峰值位于区间内部；正在过拟合的模型族应表现为 IC 变化量为负；如果没有什么可学，各配置的 IC 变化量应以零为中心分布，峰值则可能出现在任意检查点。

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
# ### 在相同训练长度下比较所有配置
#
# 曲线按目标函数着色，因为这个比较维度背后有具体的机制。如果厚尾在左右平方误差模型的拟合，三种颜色的曲线应该会分开，而且随着树的增加，分离应当更加明显，因为每棵新树拟合的都是之前各棵树留下的残差。
#
# 下图只取每个配置的最终状态，省去了检查点维度，因此所有配置都在相同的训练长度下比较。这种比较无须事后挑选。各面板都按配置在主标签上的排名排列，因此，如果某个面板没有呈现降序，就说明该预测期限下的配置排名与主标签不同。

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
# 显示文字：上下排列的柱状图展示最后一次提升迭代时的验证期平均信息系数，按损失函数着色：深藏青色表示平方误差，金色表示绝对误差，铜色表示 Huber 损失。各面板中的配置顺序相同，均按其在 `{order_label}` 上的排名排列，每个面板都用虚线标出零线。五日面板的十五根柱中有十三根高于零线，数值从 0.021 降至不足 0.001，居前的是一根金色绝对误差柱和两根铜色 Huber 柱。零线下方的两根都是藏青色平方误差柱。21 日面板中的每根柱都伸向零线下方，其中最长的两根是藏青色平方误差柱，数值接近 -0.044 和 -0.040，对应的配置在上方面板中分别排第十三和第十五。
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, coloured by loss function: dark navy for squared error, gold for absolute error, "
    "copper for Huber. The configurations are in the same order in each panel, that order being "
    f"their ranking on {order_label}, and each panel carries a dashed zero line. Thirteen of the "
    "fifteen bars in the five-day panel rise above the line, from 0.021 down to under 0.001, led "
    "by a gold absolute-error bar and two copper Huber bars; the two below it are navy "
    "squared-error bars. Every bar in the 21-day panel hangs below the line, and the two longest "
    "there are navy squared-error bars near -0.044 and -0.040, thirteenth and fifteenth in the "
    "panel above.",
)

# %% [markdown]
# <a id="whether-the-horizon-does-here-what-it-did-to-the-linear-grid"></a>
#
# ### 预测期限对这个网格的影响是否与对线性模型网格的影响相同
#
# 这是本笔记本从 `06_linear` 延续下来的问题，这里让每个配置采用相同的训练长度来回答。在线性模型网格中，随着预测期限延长，覆盖完整的配置中最佳 IC 升至原来的约五倍，IC 为正的配置数却始终接近网格总数的三分之一，21 日表现领先的都是使用 L1 惩罚的模型。下表显示树集成模型是否再现了这一结果。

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
# ### 不同损失函数的表现能否区分开来
#
# 上图用颜色展示不同损失函数的表现，这里用数字呈现同一比较：对每个标签，分别统计最后一次迭代时各损失函数的平均 IC，以及每种损失函数下有多少个配置的最终 IC 高于零。厚尾案例中观察到的排序是 Huber 损失最高，绝对误差次之，平方误差最低。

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
# ### 各标签的尾部有何特征
#
# 为什么换一种损失函数会改变排名指标？通常的解释在于标签分布的尾部。用平方误差拟合时，每个残差按其平方计入损失，因此单个极端观测对拟合的影响就可能超过许多普通观测的总和。绝对误差和 Huber 损失不会如此放大极端残差，而排名指标也不会奖励对极值的追逐。如果这一机制确实起作用，那么在尾部更重的标签上，Huber 损失居首、绝对误差其次、平方误差居末的排序应该最为明显。
#
# 超额峰度直接衡量尾部的厚重程度，因此值得先测量，再用尾部特征解释结果。正态分布的超额峰度为零。数值越大，罕见的大幅波动对方差的贡献就越大。
#
# 磁盘上的标签文件一直覆盖到数据末尾，包括留出集。如果用整个文件来计算，就会把一项部分依据封存结果得出的统计量带入验证阶段的笔记本。因此，每个标签只保留截至其自身 `validation_end` 的数据行。这个截止点与解析该标签的拟合请求时采用的开发期边界相同，直接取自计划，无须重新推导。
#
# 读取标签文件时，指定本笔记本当前的执行层级，而不采用默认层级。`LabelCatalog.get` 会在解析前先激活指定的层级。预览运行激活的工作区通过链接访问 `labels`，而其正式运行的根目录是空的。因此，如果诊断单元格采用默认层级，就会读取只有正式运行才有的路径。这样一来，即使它要诊断的拟合已经成功，单元格仍会在预览时失败。

# %% tags=["results"]
# 每个标签都有自己的开发期边界，因为前瞻窗口越长，决策日期就必须越早截止，才能让结果落在开发期内。若统一采用全局最大日期，21 天标签就会在五天标签的截止日截断，从而保留一些前瞻窗口终点落入留出集的决策日期。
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
            pl.read_parquet(study.labels.get(label, execution_tier=EXECUTION_TIER).path)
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
# 每个配置在每个标签上都对应一个数值，即该配置的 IC 在自身十个检查点上的极差。这个数值有助于判断，停止点是否值得仔细选择，还是选择实际上由噪声决定。如果一个配置的 IC 在自身训练过程中的变化幅度超过了不同配置之间的差距，那么决定排名的就是检查点，而非模型本身。
#
# 下表对每个标签做一次比较：一边是训练轮数相同时十五个配置之间的 IC 极差，另一边是各配置在自身检查点上的 IC 极差的中位数。两者的比值接近一，意味着两项选择的影响相当，选择检查点和选择模型同样重要。随后列出每个标签上检查点间 IC 极差最大的五个配置。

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
# ## 5. 值得注意的结果
#
# **在策略实际交易的预测期限上，几乎所有配置的横截面排序方向都正确，其中表现最好的几个配置超过了线性网格的最佳结果。** 十五个五天期配置中，有十三个在训练结束时 IC 为正，可对照预测期限汇总表中的 `above_zero` 和 `configurations` 查看。其余两个都采用平方误差，IC 略低于零。有五个配置的 IC 超过该期限下完整覆盖验证期的最佳线性结果的一点五倍，其中最好的 `leaves_7_mae` 约为该结果的两点五倍。模型若能在一个特征划定的区域内按另一个特征分裂，就能从数据中捕捉到特征列的加权和无法表达的结构。特征集中的 `carry_mom_composite` 和 `carry_mom_interaction` 是两个手工构造的交互项，因为线性模型需要有人显式指定这种结构，而树发现的结构超出了手工指定的部分。
#
# **两个模型族对预测期限的优劣排序恰好相反，这正是本笔记本拟合两个标签的目的。** 线性网格在 21 天期的表现优于五天期，具体好多少取决于如何按覆盖率筛选，`06_linear` 对此作了详细分析。本节的网格则呈现出明确的反向结果：十五个五天期配置中有十三个 IC 高于零，而在 21 天期，IC 高于零的配置*一个也没有*，预测期限汇总表中的 `best_ic` 和 `worst_ic` 均为负值。无论比较线性模型时采用哪些限定条件，这一反转的方向都不会改变，因此它是这里的一个稳健发现。每个模型族能够表示什么结构，决定了它能在哪个期限上捕捉到信号。因此，任一笔记本中的期限排序都不能直接套用到另一本。在线性模型笔记本中，强 L1 正则化在 21 天期的优势，是该模型族在该标签上的表现，并非标签本身的属性。
#
# 由此不能推断五天是更好的预测期限。两个标签在拟合时使用不同长度的样本剔除缓冲区，因而得到不同的折划分和样本。跨标签比较，实际是在比较两套各自针对特定标签的评估方案。能够直接比较的是同一标签上的两个*模型族*，而两个标签各自的比较结果都很明确。
#
# **平方误差在两个期限上都排在末位，教科书中的排序在两者上都成立。** 从目标函数汇总表中的平均 IC 看，无论五天还是 21 天标签，都是 Huber 损失居首、绝对误差其次、平方误差居末。这个排序依据的是各损失函数下所有配置的平均表现。单看五天期的最佳配置，它采用的是绝对误差。通常用来解释这一结果的机制与标签的尾部有关。平方误差按误差的平方计入每个观测的损失，因此商品价格最大幅度的波动主导了后续每棵树的拟合。秩相关只看顺序，不看幅度，花力气把极值预测得更准，对这一指标并无好处。尾部统计表的结果与这种解释一致，但并未检验这一机制。两个标签都是重尾分布，各期限的超额峰度都接近二十，而且损失函数的排序相同，因此这里没有重尾与轻尾之间的对照。两个标签共同印证的是这一点：**选择目标函数，就是在判断哪些误差重要；如果按排名评价结果，平方误差对误差重要性的判断就不合适。**
#
# **选择模型带来的 IC 差距，只是选择检查点所带来差距的几倍。** `comparison` 表按期限比较了配置之间的 IC 极差与各配置自身检查点间 IC 极差的中位数。在两个期限上，前者都只是后者的几倍。因此，停止点并非无关紧要的细节，它是另一项选择，影响与模型选择处于同一量级。增加树的数量也不能解决这个问题。在五天期，各配置从起点到终点的 IC 变化中位数为零，15 个配置中有 7 个最终低于起点，11 个在中间检查点达到峰值。在 21 天期，15 个配置中有 13 个最终低于起点，因此增加树大多只是让模型进一步拟合训练窗口。各配置没有共同的拐点可供判断，因此，有效的比较依据是固定迭代轮数时的图表，而不是各配置表现最好的时刻。只报告表格首行，就等于取所有候选结果的最大值，却把它当作单个候选的结果来报告。
#
# **模型容量的比较结果偏向浅树。** 遍历叶节点数，通常是为了找出样本外表现由升转降的位置。本例在网格内部没有出现这样的转折：7 个叶节点的设置在两个期限上都进入前五。在五天期，它搭配三种目标函数中的两种进入前五；在 21 天期，搭配三种目标函数都能进入前五。相比之下，63 个叶节点的设置在两个期限上都未进入前五。网格的下限是 7 个叶节点，因此如果存在转折点，它就在已声明的最浅设置处，或在更浅处。
#
# **以上分析尚未选定任何模型。** IC 衡量预测能否正确排列各品种的收益顺序，而按预测交易的策略在计入成本和换手后能否盈利，是另一个问题。仅有百分之几的秩相关系数，本身不足以构成可交易的优势；五天期交易产生的换手，恰恰会抵消这点微弱的排序优势。[`13_backtest`](13_backtest.ipynb) 根据验证期回测的夏普比率，从刚刚发布的候选集合中进行选择，检查点也是选择的一部分。
#
# **已知局限。** 这里的 IC 是每日秩相关系数的平均值，没有针对收益窗口重叠造成的序列相关性作调整，因此只能用于诊断，不能用作统计检验。它也没有给出可用于判断配置之间是否存在差异的区间。用三十个品种计算每日秩相关，横截面较窄。网格在固定学习率和树数量的条件下改变容量与损失函数，因此无法说明这些设置之间可以如何权衡。此外，这里的每个数值都来自验证折，而案例研究进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将用专为表格数据构建的神经网络研究同一问题。这种网络用第三种方式表示交互作用。值得关注的是，它能否捕捉到树模型发现的结构，以及它能在哪个预测期限上捕捉到信号。如果第三个模型族给出第三种答案，那将表明预测期限的优劣排序取决于模型的表示方式，而非数据本身。
