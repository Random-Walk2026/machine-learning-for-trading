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
# <a id="etfs-a-neural-network-on-the-same-flat-table-and-what-an-ensemble-of-them-costs"></a>
#
# # ETF：用神经网络读取同一张特征表，集成多个网络要花多少成本？
#
# [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 读取相同的设计矩阵：每只基金在每个决策日期占一行，每个特征占一列，不显式考虑行的时间顺序。惩罚线性模型为每个特征赋予一个系数，可将权重分摊到一组近乎重复的列上。树集成则可在由其他特征界定的区域内，再判断某特征是否满足条件，从而表达交互。但树在每次分裂时必须选一列，本例特征又存在**共线性**：有些列携带几乎相同的信息，选中哪一个往往很偶然。
#
# 对同一张表，神经网络提供第三种解法。第一层对所有特征加权求和，因此像线性模型一样，无需在共线特征中择一；后续的非线性变换又可将这些和组合成线性模型无法表达的交互。前两篇中彼此牵制的两种性质，在这种架构上未必冲突，这才是值得试验它的原因。
#
# **TabM 是一个集成模型，关键就在集成的做法。** 为使小表格上的神经网络拟合更稳定，一种常规做法是独立初始化并训练多个网络，再将预测平均，但代价接近训练多个完整网络。TabM 的大部分计算只需训练一份网络。所有成员共用一个两层主干，每个成员只单独保留两样东西：一个按隐藏单元逐元素缩放主干输出的向量，以及将缩放后的表示变成预测的最终线性层。各成员的预测随后取平均。因此每新增一个成员，只新增一个向量及一个输出层，两层宽度均等于隐藏层宽度的主干仍然共享。相较于为每个成员训练完整网络，模型规模增长慢得多。网格同时改变主干宽度与成员数。
#
# **神经网络在每一训练轮结束时都有可评估的状态。** 这类似于提升模型在每次迭代后的状态，与只产生单次拟合的线性模型不同。一个**训练轮（epoch）**就是遍历训练行一次。本例训练 200 轮，每 25 轮保存权重，每种配置得到八个独立登记的可评分模型。下游应按配置数乘以检查点数统计候选。
#
# **学习目标。** 完成本篇后，你将能：
#
# - 说明共享权重的集成中，成员之间哪些参数共用，哪些独立，为什么 *k* 个成员的成本远小于 *k* 个完整网络。
# - 从已声明配置读取轮次安排，推算该运行将发布多少个可评分模型。
# - 阅读样本外排序准确度随训练轮数变化的曲线，区分仍在学习和开始过拟合训练窗口的网络。
# - 说明用各配置自身的最佳轮次比较为何属于看过结果后的选择，并说明本案例在哪个阶段正式作此选择。
# - 识别模型在某日给所有基金几乎相同预测的情形，解释为何该日不会对排序指标作贡献，以及如何避免把这样的配置混入比较。
#
# **书中对应内容**：第 12 章第 12.3 节（深度学习替代方法）。本笔记本写入的运行日志见第 6 章第 6.7 节（搜索统计与运行记录）。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已建立前滚折，[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已拟合本篇用作对照的两个总体。
#
# **写入内容**：每个配置一项训练运行，每个配置与训练轮检查点各有一组完整验证预测，在 `run_log/registry.db` 中登记，存放于 `run_log/training/` 和 `run_log/predictions/` 下，共同归入一个具名总体。[`13_model_analysis`](13_model_analysis.ipynb) 将该总体与其他模型族比较，[`14_backtest`](14_backtest.ipynb) 对全部成员回测，再按验证期回测夏普比率筛选。**选择在那一步进行。** 下方排名只展示容量与训练时长对排序指标的影响。

# %%
# 中文说明
# 按前滚划分，使用各折的训练窗口拟合已声明的 ETF 表格神经网络总体。
"""Fit the declared ETF tabular neural-network population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    SUPERSEDES_LIVE,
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
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
DEVICE: str = ""

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 哪些标签，哪些模型
#
# 目标沿用前几本笔记本的两个标签：`fwd_ret_21d` 是决策日期后 21 个交易日的总收益，`fwd_ret_5d` 是五日变体。两个标签分别在 `config/training/{label}.yaml` 声明训练菜单，本篇拟合两者的并集。这样本族与线性、提升模型族覆盖相同的期限，下游无需处理某个期限从未拟合的缺口。如只需子集，可用 `LABELS` 限定。

# %%
declared_labels(study, "tabular_dl")

# %% [markdown]
# 菜单列出三个配置，均解析到 `case_studies/config/tabm/` 中的预设。`hidden_dim` 是共享网络的宽度，即每层的单元数；`n_members` 是要平均的缩放后网络成员数。三个配置同时提高这两项，从 64 个单元、4 个成员到 256 个单元、16 个成员。网格要问的是：对于基金不足一百只的截面，更大、平均成员更多的模型是否表现更好？它无法分别识别宽度和集成规模的作用。`dropout` 为每个训练批次随机停用的单元比例，以免网络过度依赖某一个单元。
#
# `n_epochs` 和 `checkpoint_interval` 与网络结构一同声明，因为它们决定每种配置应发布几组预测：200 轮、每 25 轮保存一次，共八组。如果悄然少训练若干轮，就会在同一总体名称下发布一组不同成员。

# %%
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
# 本族每一行均为相同类型的网络，因此省略线性和提升模型菜单中会发生变化的估计器列，各配置差异完全体现在声明的参数上。
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 均可缩小拟合范围，所得成员集有别于正式总体。总体写入后不可变，精简运行必须使用独立名称。将加载的记录与完整的预设目录对照，两个参数中任一个造成的缩减都可以立即指出，免得到若干单元之后才出现哈希报错。
#
# 在同一单元核对设备。同一网络在 GPU 和 CPU 上训练时累加顺序不同，可能得到不同权重，因此设备是拟合模型的一部分，进入计算标识。正式总体使用 `PUBLISHED_DEVICE` 拟合。执行器会拒绝为要求 GPU 的请求自动改用 CPU，以免在原名下发布不同模型。因此无 NVIDIA 显卡的机器会在下一单元停止；要在那里拟合同一网格，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
# 显示文字：训练设备：`{device}`
print(f"training device: {device}")

if (
    narrows_declared_catalog(study, "tabular_dl", configs) or device != PUBLISHED_DEVICE
) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not the complete declared catalog on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应
#
# 菜单项只说明要拟合哪个网络，未指明当前有哪些特征列、前滚折边界在何处，以及哪些基金—日期对同时具备特征行和标签。**解析**请求会读取标签和特征文件，按 `config/setup.yaml` 中的前滚参数计算各折边界，再找出每次拟合应预测的确切记录。
#
# 解析只读输入，无需拟合模型，因而可以在启动训练前检查计划。请核对四项：
#
# - **同一标签各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 一致。** 它们分别代表设计矩阵宽度、ETF 数量及待预测的基金—日期对数量。若某行不同，该配置使用的样本就与相邻配置不同，结果不能直接比较。
# - **各处的 `folds` 相同**，等于 `05_evaluation` 设定的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 此处不得出现末尾留出期，那一段只在案例结束时评分一次；若已可见，说明它参与了某项选择。
# - **`checkpoints` 为 8**，与上文训练日程一致。把它乘以行数，即得本篇将产生的候选模型数。
#
# 每行还包含 `training_hash`，表示该次计算的标识，由所有能够改变结果的输入推导。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明标识包括什么及其作用。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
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
# 1. 取该折训练窗口内的行。
# 2. 用训练窗口内各特征列自身的中位数填补缺失值，再标准化为均值零、方差一。两种变换都只用训练行估计参数，然后应用于验证行，避免验证数据进入拟合。网络与树不同，尤其需要这一步：如果输入尺度相差多个数量级，梯度下降可能在某些方向步长过大，在其他方向又过小。
# 3. 按声明的轮数训练，每 25 轮将权重写入磁盘。
# 4. 用各套已保存权重预测该折的验证行。
#
# 步骤 4 使一次训练产生八个结果。按检查点拼接各折预测，形成覆盖整个验证期的序列，每条序列用独立标识登记为预测集。准备一折所需的切割窗口、填补缺失和标准化均只依赖数据，可供多个配置共享。若将未解析的请求传给执行器，它会外层遍历折、内层遍历配置，从而共享预处理。本篇为对照真实数据展示计划而先解析请求，因此每种配置会自行预处理各折。在这样规模的截面上，额外开销只有几秒，换来训练前可核查的计划。
#
# **该调用发布的是候选总体**，即一个具名、不可变的预期预测集清单。它根据解析后的规格在首次拟合前写定，结束后每一名成员都须存在且完整。这使下游比较有明确定义：`14_backtest` 回测这个总体，而非登记库中偶然已有的预测。若一个配置抛出异常，调用整体失败，免得发布一个缺少成员的总体。已经完成的配置照常保留，重跑只训练缺失部分。
#
# `SUPERSEDES_POPULATION` 声明本次运行希望延续同名总体的沿革，`SUPERSEDES_LIVE` 无需直接写出哈希即可表达这一意图。总体由预测标识构成，改变训练日程或配置菜单等任何影响训练标识的设置，都会让同名总体对应不同成员；若不指明替代哪份快照，登记库便拒绝写入。只有版本沿革能区分各代，它写在 `official_populations.supersedes_hash` 中，无法仅从本源码恢复。写死的哈希必须与登记库每次发布后改变的值相同；`supersedes_for_run` 则直接在当前登记库上解析声明。若提供该值会遭拒绝，就不传入，例如读者新克隆时 `run_log/` 已被 Git 忽略、没有任何前代，或调用者使用自己的 `POPULATION_NAME` 时。精简运行无论默认值如何都解析为空，因为精简总体随工作区丢弃，没有需要延续的沿革。
#
# 默认名称定义了与下游笔记本的约定：`13_model_analysis` 和 `14_backtest` 都按名称解析该总体。因此缩减成员集的运行必须提供独立名称。

# %%
population_name = POPULATION_NAME or "etfs-tabular_dl-validation-v1"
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

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：`{len(execution.runs)}` 个配置：训练 `{len(execution.runs) - reused}` 个，读取 `{reused}` 个
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 并非零。根据输入重新推导标识后，登记库已经包含匹配记录及保存的权重，执行器直接返回原结果。因此原样重跑只花读取数据的时间。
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
#     study, "tabular_dl", labels=["fwd_ret_21d"], config_names=["tabm_s", "tabm_xl"]
# )
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-tabm-v1")
# ```
#
# `CONFIG_NAMES` 拟合菜单已声明内容的子集。若指定未声明名称，程序会报错，避免悄悄少拟合请求的模型。要新增配置，可在 `case_studies/config/tabm/tabm_xl.yaml` 添加预设，在标签菜单的 `tabular_dl:` 下列出 `tabm_xl`。修改既有预设会改变其配置标识，新结果与旧结果并列。这些修改也包括决定总体成员数的 `n_epochs` 与 `checkpoint_interval`。
#
# 请为运行分配独立的 `population_name`：每个名称永久指向一组成员，复用于不同集合就会报错。下游环节都读取登记库，因此在自己的工作区内，新预测能够与已发布预测按相同口径入选和回测。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)，包括如何先在缩小的标的范围上预演。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记库读回结果，每个配置及训练轮检查点一行。`ic_mean` 是**信息系数**：每个验证日按模型预测和随后实现的收益分别给基金排序，计算两组排名的相关性，再对整个验证期的日度相关取平均。它衡量截面排序能力，零表示没有关系。
#
# `ic_n_days` 是相关系数有定义的验证日期数，决定下方哪些行可比。若网络某日给各基金的预测几乎完全相同，截面就无差异可排序，而常量的秩相关没有定义，当日会退出平均值。此时该配置的 `ic_mean` 只在恰好未退化的日期上取平均，样本与相邻配置不同。`full_coverage` 标记覆盖自身标签全部可用日期的行，下图仅使用这些行。
#
# **分别按标签判断覆盖率。** 21 日远期窗口比五日窗口更早触及数据末端，因此在模型拟合前，21 日标签就有较少可评分日期。若使用同一个全局最大值，整个 21 日网格会因与模型无关的原因被标记为不完整。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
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
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("tabular_dl execution returned a partial prediction set")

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
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(12)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 延长训练会怎样
#
# 每条线代表一种配置，追踪训练轮数增加时的样本外 IC。保留检查点维度就是为了绘制这张图，区分单个训练结束值无法区分的两种情况。
#
# 曲线先升后降，说明最优点在训练过程中间：网络先学到信息，后来以验证折的表现为代价进一步拟合训练窗口。曲线若无趋势地在零附近徘徊，可能没有信号可学，最高点只是噪声的峰值。两种情况都能得到看似体面的最大值，因此不能单凭最大值评价配置。
#
# 每个标签单独成图，各用独立纵轴。如果一个期限存在可学信号而另一个没有，共用坐标轴可能将两者压在一条难以辨识的窄带中。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
charted = set(curves.get_column("config_name"))
# 使用菜单顺序，即第 1 节表格的展示顺序，也是预设容量逐档上升的顺序。若按格式化后的参数字符串排序，128 会排在 64 之前。
config_order = [
    name
    for name in configs.get_column("config_name").unique(maintain_order=True)
    if name in charted
]
# 每种配置分配一种颜色，使它在两幅图中保持一致。三种配置配三种不同线色；若有第四种，应新增颜色，不能让调色板循环而使两种配置的图例色块相同。
line_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["positive"]]
if len(config_order) > len(line_colors):
    raise ValueError(
        f"{len(config_order)} configurations against {len(line_colors)} distinct line colours; "
        "add colours rather than letting two configurations share one"
    )
color_of = dict(zip(config_order, line_colors, strict=False))

fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in config_order:
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        if not series.height:
            continue
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=row == 1,
                line=dict(color=color_of[config_name], width=2),
                marker=dict(size=6, color=color_of[config_name]),
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：已完成的训练轮数
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
# 显示文字：验证 IC 随训练轮数的变化，按配置和标签分组
fig_curves.update_layout(
    title="Validation IC against training epoch, by configuration and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Configuration"),
)
# 从实际数据表读取每幅图的范围及穿过零线的曲线数量，以便说明能反映真实结果。
panel_facts = {
    row["label"]: row
    for row in curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
}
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
# 显示文字：折线图展示平均验证信息系数随已完成训练轮数的变化。每个配置一条线，分别为深藏青色、铜色及金色，各保存的检查点均有标记。每个标签有独立面板、纵轴刻度和零点虚线。`{panel_text}`。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against the number of training epochs "
    "completed, one line per configuration in dark navy, copper and gold, with a marker at each "
    "saved checkpoint. One panel per label, each with its own vertical scale and a dashed zero "
    f"line. {panel_text}.",
)

# %% [markdown]
# <a id="comparing-the-three-at-the-same-training-length"></a>
#
# ### 在相同训练时长下比较三种配置
#
# 下图统一取各配置的最终状态，去掉检查点维度，因此三个配置接受相同训练量，无需事后选择。两幅图按菜单声明的相同顺序排列配置，网络宽度与成员数一同递增。若某个面板的表现朝一个方向变化，说明容量影响了该期限上的排序指标，否则就看不出这种影响。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort("label", "config_name")
)

fig_capacity = make_subplots(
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
    fig_capacity.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[color_of[name] for name in panel.get_column("config_name")],
        ),
        row=row,
        col=1,
    )
    fig_capacity.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_capacity.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：配置（按训练菜单声明的顺序）
fig_capacity.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    title_text="Configuration (in the order the training menu declares them)",
    row=len(panel_labels),
    col=1,
)
# 显示文字：最终训练轮的验证 IC，按容量及标签分组
fig_capacity.update_layout(
    title="Validation IC at the final epoch, by capacity and label",
    height=300 * len(panel_labels),
    width=900,
    showlegend=False,
    margin=dict(t=90),
)
capacity_text = ". ".join(
    "The {} panel runs from {:+.3f} to {:+.3f} with {} of {} bars above zero".format(
        label,
        final.filter(pl.col("label") == label).get_column("ic_mean").min(),
        final.filter(pl.col("label") == label).get_column("ic_mean").max(),
        final.filter((pl.col("label") == label) & (pl.col("ic_mean") > 0)).height,
        final.filter(pl.col("label") == label).height,
    )
    for label in panel_labels
)
# 显示文字：条形图展示最后一个训练轮的平均验证信息系数，每种配置一条，按菜单顺序排列，配色与前图一致。每个标签一个面板，各有独立纵轴刻度与零点虚线。`{capacity_text}`。
show_plotly_with_alt(
    fig_capacity,
    "Bar charts of mean validation information coefficient at the final training epoch, one bar "
    "per configuration in menu order and coloured as in the previous figure. One panel per "
    f"label, each with its own vertical scale and a dashed zero line. {capacity_text}.",
)

# %% [markdown]
# <a id="how-far-the-epoch-count-moves-a-configuration"></a>
#
# ### 训练轮数能让同一配置的 IC 变动多少
#
# 前两幅图衡量的是不同的量，这张表把两者放在同一尺度上比较。`across_configs` 是固定在最后一轮时，三个配置之间的 IC 极差，对应容量图。计算 `median_within_config` 时，先对每个配置取其八个检查点中的最高 IC 与最低 IC 之差，再取这三个极差的中位数，对应前面的曲线。若后者较大，停止训练的时点对排序指标的影响就大于架构选择的影响。如果每个配置只报告自己的最佳检查点，就等于把八次观测的最大值当作一次观测的结果来报告。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "config_name"])
)
epoch_against_capacity = (
    spread.group_by("label")
    .agg(
        configurations=pl.len(),
        across_configs=pl.col("ic_final").max() - pl.col("ic_final").min(),
        median_within_config=pl.col("checkpoint_range").median(),
    )
    .with_columns(checkpoint_dominates=pl.col("median_within_config") > pl.col("across_configs"))
    .sort("label")
)
epoch_against_capacity

# %% [markdown]
# 每种配置一行，列出在本身各检查点中达到的最低与最高 IC、峰值位置以及最终值。峰值若位于第一个或最后一个检查点，含义不同于峰值位于中段，说明更合适的训练长度可能在已经搜索的范围之外。

# %% tags=["results"]
spread

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **训练轮检查点是配置的一部分，不能仅视为拟合细节。** 声明的三种配置各有八个检查点，因此每个标签都有 24 个候选模型。要判断这一区别是否影响结果，可以查看 `epoch_against_capacity`，比较同一配置在训练过程中的 IC 极差与固定训练轮数时各配置之间的 IC 极差。如果两者相近，看过曲线才选择停止点，对排名的影响就与选择架构大致相当。因此，每个检查点都登记为独立预测集，而不是由各配置只报告自己的最佳检查点。
#
# **解读排名时要结合覆盖列，否则排名会误导你。** 如果网络在某些日期对每只基金的预测都几乎相同，就无法为这些日期计算秩相关。它的 IC 实际上只在预测没有退化的日期上取平均。`ic_n_days` 能揭示这种情况。[`06_linear`](06_linear.ipynb) 中最强的 L1 惩罚通过另一种机制也造成了同样的问题。在模型自行筛出的样本上取平均，所得数值就失去了作为评价指标的意义。
#
# **容量并非越大越好。** 这个网格让网络宽度和集成成员数同步递增，两者的最大值分别是各自最小值的四倍，而数据截面只有不到一百只基金，特征有几百个。更大的网络有更多方式精确拟合训练窗口，但这样小的面板并没有多少额外结构可供发掘。因此，读容量图时应关注排序指标究竟有没有变化，而非哪一端胜出。在包含数千个而非几十个标的的面板上，同一网格通常会有不同表现。在投入资源扫描最大配置之前，应先用自己的数据作这一比较。
#
# **集成的实现方式让网格扫描的成本足够低。** 对 *k* 个独立训练的网络取平均，需要训练 *k* 次。让成员共享主干，每个成员只使用自己的缩放向量和输出层，成本就接近训练一次。随着 `n_members` 增加，参数量的增速也远低于为每个成员配备独立网络的做法。在其他架构中也值得留意这种设计。如果集成的收益主要来自对初始化噪声取平均，而非成员本身确实是不同的模型，那么共享大部分参数后，仍能保留大部分收益。
#
# **这里没有选定任何配置。** IC 衡量预测能否正确排列截面上的基金。依据这些预测交易的策略在计入交易成本和换手影响后能否盈利，是另一个问题。同一配置可能在前一项领先，在后一项却落后。[`14_backtest`](14_backtest.ipynb) 会从本笔记本发布的候选总体中，按验证期回测夏普比率作出选择，检查点也是选择对象的一部分。
#
# **已知局限。** IC 是每日秩相关的平均值，没有针对重叠的 21 日收益所产生的序列依赖作调整，因此只能用于排序诊断，不能用作统计检验。这里也没有给出可用于判断各配置之间、或这些配置与线性模型及提升模型之间是否有差异的区间估计。网格在固定 dropout、学习率和批大小的条件下同步改变网络宽度与集成规模，因此无法把差异单独归因于其中一项。检查点每隔 25 轮设置一次，最多搜索到 200 轮，无法说明此范围之外的情况。这里所有数值都来自验证折，而案例研究运行到本笔记本时，这些验证折已经被反复查看过。
#
# **下一步**：[`09_dl_lstm`](09_dl_lstm.ipynb) 不再将每个决策日期视作独立的一行，而是把每只基金的近期历史作为序列输入网络。这是此前三个模型族都看不到的信息。
