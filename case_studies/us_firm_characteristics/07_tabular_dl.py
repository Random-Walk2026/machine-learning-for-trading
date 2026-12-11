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
# <a id="firm-characteristics-a-neural-network-under-the-objective-that-already-failed"></a>
#
# # 公司特征：在此前表现不佳的目标函数下训练神经网络
#
# [`06_gbm`](06_gbm.ipynb) 固定预测目标、改变损失函数，发现拟合时要求最小化的损失拉开了网格中各配置的表现差距，而改变容量几乎不影响结果。本笔记本用面向表格数据的神经网络拟合相同的目标，使用相同的特征和折，但无法重复这项实验。共享的 TabM 运行器对回归目标最小化**平方误差**，对分类目标最小化交叉熵，菜单没有把损失函数列为可调维度。三个配置只在容量上有差别。
#
# 因此，本笔记本考察另一组问题。回归时固定使用 `06_gbm` 已发现与目标不匹配的损失函数，考察以下三个维度：
#
# - **容量**：三个预设同步提高隐藏层宽度和集成成员数。`tabm_s` 有 64 个单元、4 个成员，`tabm_m` 有 128 个单元、8 个成员，`tabm_l` 有 256 个单元、16 个成员。
# - **训练量**：每种配置在每个声明的训练轮次检查点都发布一个预测集，因此可以同时考察中间状态和训练终态。
# - **预测目标**：一次运行拟合全部三个标签，即 `fwd_ret_1m`、其缩尾变体 `fwd_ret_1m_win` 和分类变体 `fwd_class_1m`。分类所用的交叉熵完全不关心尾部收益的幅度。
#
# **什么是 TabM。** 常规深度集成独立训练多个网络，再对它们的预测取平均，需要承担训练多个网络的成本。TabM 共用一个主干，为每个集成成员配备一个小型适配器，也就是一个作用于主干输出的可学习缩放向量。这样，每个成员的适配器只需一行参数，无需一个矩阵。每个成员另有自己的输出头。所有成员在一次前向传播中共同训练，只通过各自的缩放向量产生差异。对预测取平均可以抵消由独立缩放产生的、各成员误差中彼此独立的部分。`n_members` 表示适配器数量，它与隐藏层宽度共同区分这三个预设。
#
# **学习目标**
#
# - 解读由运行器固定损失函数的容量网格，菜单不提供损失函数选项。
# - 将训练轮次检查点作为配置标识的一部分保留下来，不提前用验证指标筛选检查点。
# - 考察非线性模型能从月度横截面中提取哪些线性模型网格未能提取的信息。
#
# **书中对应内容：** 第 12 章第 12.3 节（适用于表格数据的深度学习方案）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`05_linear`](05_linear.ipynb)、[`06_gbm`](06_gbm.ipynb)。
#
# **写入内容：** 每个配置与标签的组合对应一次训练运行，每个配置、标签与训练轮次检查点的组合对应一个完整的验证预测集。记录写入 `run_log/registry.db`，产物保存在 `run_log/training/` 和 `run_log/predictions/` 下，统一归入一个具名候选集合。[`11_backtest`](11_backtest.ipynb) 读取该集合，依据验证期回测夏普比率进行选择。**选择在回测环节进行**，检查点也是选择的一部分。

# %%
# 中文说明
# 在向前滚动的各折上拟合已声明的公司特征 TabM 候选集合。
"""Fit the declared firm-characteristics TabM population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import (
    SUPERSEDES_LIVE,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
    run_model_population,
    supersedes_for_run,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
# 声明本次运行要延续该候选集合名称下已有的发布谱系，无需引用每次发布都会改变的哈希。`supersedes_for_run` 负责解析，首次运行、读者刚克隆的仓库或预览模式均不传入它。
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
# 拟合设备。留空表示使用 config/setup.yaml 声明的设备。
DEVICE: str = ""

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-which-models-and-on-what-hardware"></a>
#
# ## 1. 哪些标签，哪些模型，使用什么硬件
#
# 本次拟合训练菜单中声明 `tabular_dl:` 的全部标签，三个均符合。主标签 `fwd_ret_1m` 为决策日后一个月的总收益；`fwd_ret_1m_win` 为同一收益按每月横截面两端缩尾的版本；`fwd_class_1m` 将收益划为类别。各自在 `config/training/{label}.yaml` 有自己的菜单。

# %%
declared_labels(study, "tabular_dl")

# %% [markdown]
# 三个预设位于 `case_studies/config/tabm/`，保持丢弃率、批量大小及训练轮数预算固定，同时提高隐藏宽度和集成成员数。固定训练长度才能单独比较容量；下面的检查点维度可另行考察训练长度。

# %%
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都缩减拟合范围，缩减运行所声明成员与正式集合不同。集合一旦写入便不可变，因此缩减运行须另用名称发布：否则在新工作区会以正式名称登记不完整快照，已有完整集合时登记库则会拒绝。比较须按 `(label, config_name)` 对进行；子集即使行数碰巧与正式集合相同，也可能是不同成员。

# %%
if narrows_declared_catalog(study, "tabular_dl", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared label-configuration pairs, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# `config/setup.yaml` 在 `modeling.tabular_dl` 下声明两项执行设置，二者都进入训练标识。设备及主机用于归约一个批次的线程数会影响浮点计算顺序，因此同配置的 CUDA 与 CPU 结果属于不同计算，获得不同哈希。运行器若发现设备不可用会直接拒绝，防止自动回退却仍以原设备声明发布结果。没有 NVIDIA 显卡的读者可传入 `DEVICE="cpu"`，取得自己运行的标识。该标识不属于已声明的正式集合，因此更改设备同样需要用自己的 `POPULATION_NAME` 发布。

# %%
setup = yaml.safe_load(
    (get_case_study_dir("us_firm_characteristics") / "config" / "setup.yaml").read_text()
)
execution_settings = setup["modeling"]["tabular_dl"]
PUBLISHED_DEVICE = str(execution_settings["device"])
device = DEVICE or PUBLISHED_DEVICE

if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r} rather than the declared {PUBLISHED_DEVICE!r}, so "
        "it cannot publish the canonical population; pass POPULATION_NAME to give it its own"
    )

overrides = {
    "device": device,
    "num_threads": int(execution_settings["num_threads"]),
}
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 规划读取标签和特征文件，按 `config/setup.yaml` 中的向前滚动参数计算折边界，找出每次拟合须预测的精确行，推导所有训练与预测标识。此时不拟合，也不同时保存各个配置的完整预处理面板；读取同一标签的配置共享一次物化结果，每个标签只加载一次。
#
# 规划表需要检查四点：
#
# - **同一标签各行的 `feature_count` 与 `eligible_rows` 应一致。** 不一致就说明该配置测量所用的样本与相邻配置不同。
# - **各行的 `folds` 应相同**，并等于 [`04_evaluation`](04_evaluation.ipynb) 确定的向前滚动划分数。
# - **`validation_start` 与 `validation_end` 界定开发样本的起止点**，封存的末段应完全不可见。
# - **`checkpoints` 是各配置将发布预测的训练状态数。** 它取决于预设的轮次预算和检查点间隔，乘以行数即为即将创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="07_tabular_dl",
)
plan = plan_models(study, requests=requests)

planned_model_plan(plan).select(
    "label",
    "config_name",
    "task",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# 规划还可揭露候选缺项。若实际标签–配置组合比菜单声明的少，仍可打印 IC 表、登记已有行，却不会自动说明缺什么。因此拟合前先把计划中的成员与上面加载的数据框核对。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded TabM menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 对标签与配置
print(f"{len(requested_pairs)} label-configuration pairs")
# 显示文字：`{len(plan.expected_training_hashes)}` 个训练标识
print(f"{len(plan.expected_training_hashes)} training identities")
# 显示文字：`{len(plan.expected_prediction_hashes)}` 组验证预测
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选集合
#
# `run_model_population` 执行全部已规划请求。对于一个请求，它逐折操作，在每一折中：
#
# 1. 取该折训练窗口内的行；
# 2. 在这些行上拟合中位数缺失值填补器和标准化器，再应用于验证行。网络需要数值完整、尺度可比的设计矩阵，而 [`06_gbm`](06_gbm.ipynb) 的树可让缺失值沿专门分支处理；
# 3. 联合训练共享主干和各成员的适配器，达到声明的轮数，途中保存每个检查点的拟合状态；
# 4. 分别用每个保存状态预测本折的验证行。
#
# 第 4 步使一次拟合产生多个结果。各折的预测按检查点分别拼成覆盖整个验证期的序列，每一条以自己的标识登记成独立的预测集。这里不作选择。
#
# **传入计划而非已解析请求，会决定拟合的执行顺序。** `run_model_population` 有两条路径。传入计划会把尚未解析的请求交给 TabM 批量运行器，它将使用同一标签的配置归组，只为这些配置准备一次折数据。若传入已解析请求，则逐个配置拟合，每种配置自行准备各折。[`05_linear`](05_linear.ipynb) 与 [`06_gbm`](06_gbm.ipynb) 均采用后者，并在各自笔记本中说明。
#
# 代价是上面的规划表少显示一项。若先解析，可显示需要资格键本身的 `eligible_entities`；仅规划时只能从规格推导相同标识。为九个配置保存九份如此规模的预处理面板得不偿失，而且 `eligible_rows` 会随股票池改变，所以仍可完成该列原本服务的检查。
#
# **该调用发布的是候选集合**，即一份有名称、不可变的预测集清单，
# 在首次拟合前写明。随后要求所有成员均存在且完整，这样下游比较的范围才能确定。

# %%
population_name = POPULATION_NAME or "us_firm_characteristics-tabular_dl-validation-v1"
# 只有该名称下已有一个版本时，声明的哈希才有意义。对预览运行、读者在空 `run_log/` 上进行的首次正式运行，以及使用调用方自选 `POPULATION_NAME` 的运行，若仍传入该哈希，`OfficialPopulation.create` 均会拒绝。解析逻辑由共享代码负责，笔记本无需按层级分支。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=supersedes
)

# 运行器的各路径并不记录相同诊断，因此只有每项运行都记录折数时，才打印下面的分类计数。准备了各折的 TabM 运行有 `fitted_folds` 和 `reused_folds`；若整个配置从登记库取回，则只记录 `reused`，不准备折，也没有折列表。重跑时每个配置均如此读取，因此这里只打印备用说明，不像 [`05_linear`](05_linear.ipynb) 与 [`06_gbm`](06_gbm.ipynb) 那样列出分类数。命中缓存后直接索引会抛出 `KeyError`，而默认填零更糟，会让没有任何记录看起来像已测得每折都从登记库取回。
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
# configs = load_model_configs(study, "tabular_dl", labels=["fwd_ret_1m"], config_names=["tabm_s"])
# requests = model_requests(study, configs, overrides={"device": "cpu", "num_threads": 8})
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-tabm-v1")
# ```
#
# `CONFIG_NAMES` 拟合菜单所声明的一个子集。如要拟合新配置，在 `case_studies/config/tabm/tabm_xl.yaml` 增加预设，并在标签菜单的 `tabular_dl:` 下列入 `tabm_xl`。编辑已有预设也会改变配置标识，从而在旧行旁新增一行；`n_epochs` 和 `checkpoint_interval` 同样如此，它们与网络架构一起决定检查点范围。其他内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每行对应一个标签、一个配置和一个训练轮次检查点。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测值和随后实现的收益给公司排名，计算两组排名的相关系数，再对验证期内各月的相关系数取平均。
#
# **以下所有计数与汇总均以 `(label, config_name)` 为键，单用配置名不足以区分结果。** 三个标签都声明了相同的三个预设。若只按配置名分组，就会把同一配置在不同目标上的结果取平均，还会把各目标的学习曲线拼成一条线。
#
# 发布的目录要与拟合前规划的候选集合核对。如果只看目录自身的行数，运行中即使漏掉一个成员，也只会得到一张少了一行的表，看不出有成员缺失。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "direction_label",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "config_name", "checkpoint_value"])

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial TabM checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label, configuration and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every TabM prediction must name the epoch it was taken at")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 拟合了主标签时，将其排在首位；若缩减运行未包括主标签，各面板就按实际拟合的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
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
# <a id="the-same-three-presets-on-each-target"></a>
#
# ### 各个目标使用相同的三个预设
#
# 全部行的特征与折相同，三个标签也均声明同样的三种预设，变化的只是预测目标，以及在分类目标上运行器改用的损失函数。
#
# 三个目标都可计算 `ic_mean`，因此可放在同一轴上。`auc_monthly` 也可能可算，`auc_scored_against` 说明评分依据：`fwd_class_1m` 对自身标签评分，将该字段留空；`fwd_ret_1m` 自身没有类别，以同一远期月份声明的配套方向标签 `fwd_class_1m` 衡量排名信号。因此对应两行可在这项指标上比较。`fwd_ret_1m_win` 没有声明配套标签，故无 AUC，空值表示未计算。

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
# <a id="what-more-training-does"></a>
#
# ### 继续训练有什么影响
#
# 在每个目标的面板中，每条曲线展示一种配置的样本外 IC 如何随训练轮次增加而变化。设置检查点维度正是为了画出这幅图。读图时要看每条曲线在哪个检查点达到最高值。
#
# 曲线先升后平，说明模型已经学到了它能学到的东西。若曲线在最后一个检查点仍在上升，说明模型在设定的训练长度下尚未收敛，末值只能作为其最终可达水平的下界。第三种情形是曲线很早达到峰值，随后下降。平方误差目标容易产生这种走势，因为模型在后续轮次仍集中拟合收益绝对值最大的公司，而计算秩相关时，这些公司每家都只算数千个观测中的一个。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
capacities = {
    "tabm_s": COLORS["blue"],
    "tabm_m": COLORS["amber"],
    "tabm_l": COLORS["copper"],
}


def capacity_color(name: str) -> str:
    # 中文说明
    # 返回已声明容量预设的颜色；名称不在调色板中时拒绝继续。
    #
    # 设默认颜色可能将未列出的预设画成其他预设的颜色，而图例声称颜色代表容量，这会破坏图中最重要的映射。
    """Return the declared preset's colour, refusing a name the palette does not cover.

    Defaulting would draw an unlisted preset in another one's colour under a legend saying the
    colour is the capacity setting, which is the one thing the figure claims.
    """
    try:
        return capacities[name]
    except KeyError as error:
        raise ValueError(f"{name!r} is not a declared TabM preset: {sorted(capacities)}") from error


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
drawn: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in panel.get_column("config_name").unique(maintain_order=True):
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=config_name not in drawn,
                line=dict(color=capacity_color(config_name), width=1.5),
                marker=dict(size=5),
            ),
            row=row,
            col=1,
        )
        drawn.add(config_name)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
# 显示文字：已完成训练轮次
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
# 显示文字：各个容量设置均在最早检查点达到峰值
fig_curves.update_layout(
    title="Every capacity setting peaks at its earliest checkpoint",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Capacity preset"),
)
# 各条曲线的峰值来自实际数据框，替代文本应据此统计，不预设下次运行还会出现相同形状。
peaks = (
    curves.group_by("label", "config_name")
    .agg(
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        peaks_at_the_start=pl.col("peak_checkpoint") == pl.col("first_checkpoint"),
        peaks_at_the_end=pl.col("peak_checkpoint") == pl.col("last_checkpoint"),
    )
)
peak_text = "; ".join(
    f"{row['label']}: {row['at_start']} of {row['total']} at the first checkpoint and "
    f"{row['at_end']} at the last"
    for row in peaks.group_by("label")
    .agg(
        total=pl.len(),
        at_start=pl.col("peaks_at_the_start").sum(),
        at_end=pl.col("peaks_at_the_end").sum(),
    )
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示平均验证期 IC 随训练轮数的变化。每条线对应一个容量预设：tabm_s 为深海军蓝，tabm_m 为金色，tabm_l 为铜色，每一声明的轮次检查点都有标记。各标签各占一个面板，共用坐标范围，以虚线标示零值。依据实际数据，在首个检查点和末个检查点达到最高值的配置数对比为 `{peak_text}`。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against the number of training epochs "
    "completed, one line per capacity preset - dark navy for tabm_s, gold for tabm_m, copper for "
    "tabm_l - with a marker at each declared epoch checkpoint. One panel per label on one shared "
    "pair of axes, each with a dashed zero line. Counted from the frame, the configurations whose "
    f"highest point is their first checkpoint against their last are {peak_text}.",
)

# %% [markdown]
# <a id="whether-capacity-is-what-separates-them"></a>
#
# ### 结果差异是否由容量驱动
#
# 下图分别取首尾两个检查点，将检查点维度压缩两次。每对柱中左侧为首次检查点的 IC，右侧为末次检查点的 IC。因此所有配置都在相同的两个训练长度下比较，柱高之差体现追加轮次的价值。若事后为各配置选停止时点，再比较容量，就等于在三种不同的训练长度下比较三个配置。

# %%
edges = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .sort("label", "config_name")
)
first_epoch = int(edges.get_column("first_checkpoint").max())
last_epoch = int(edges.get_column("last_checkpoint").max())

fig_capacity = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = edges.filter(pl.col("label") == label)
    order = [name for name in capacities if name in set(panel.get_column("config_name"))]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    for column, color, legend in (
        ("first_ic", COLORS["blue"], f"after {first_epoch} epochs"),
        ("last_ic", COLORS["neutral"], f"after {last_epoch} epochs"),
    ):
        fig_capacity.add_trace(
            go.Bar(
                x=panel.get_column("config_name").to_list(),
                y=panel.get_column(column).to_list(),
                marker_color=color,
                name=legend,
                legendgroup=legend,
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
    fig_capacity.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_capacity.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_capacity.update_yaxes(matches="y", row=row, col=1)
# 显示文字：容量预设，从小到大
fig_capacity.update_xaxes(
    title_text="Capacity preset, smallest first", row=len(panel_labels), col=1
)
# 显示文字：哪个维度对结果影响更大，取决于目标
fig_capacity.update_layout(
    title="Which axis moves the result depends on the target",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    barmode="group",
    legend=dict(title_text="Checkpoint"),
)
# 图要比较同一对柱子的差距能否超过不同预设之间的差距。不同标签给出的答案不同，因此替代文本按实际数据分别读取。
within = (
    edges.with_columns(pair_gap=(pl.col("first_ic") - pl.col("last_ic")).abs())
    .group_by("label")
    .agg(
        median_pair_gap=pl.col("pair_gap").median(),
        across_presets=pl.col("last_ic").max() - pl.col("last_ic").min(),
    )
    .sort("label")
)
gap_text = "; ".join(
    f"{row['label']}: {'wider' if row['median_pair_gap'] > row['across_presets'] else 'narrower'}"
    for row in within.iter_rows(named=True)
)
# 显示文字：分组柱图显示平均验证期 IC，每种容量预设一对柱：深海军蓝表示第 `{first_epoch}` 轮的首次检查点，中性灰表示第 `{last_epoch}` 轮的最后检查点。每个标签一个面板，共用纵轴，预设由小到大，各面板以虚线标注零值。根据数据框，各预设两根柱的差值取中位数，再与最后一个检查点上预设间的差距比较，结果为 `{gap_text}`。这是中位数，个别预设可能与该标签的总体方向相反。
show_plotly_with_alt(
    fig_capacity,
    "Grouped bar charts of mean validation information coefficient, one pair of bars per capacity "
    f"preset: dark navy for the first checkpoint at {first_epoch} epochs and neutral grey for the "
    f"last at {last_epoch}. One panel per label on one shared vertical scale, presets ordered "
    "smallest to largest, each panel carrying a dashed zero line. Counted from the frame, the "
    "median across presets of the gap between a preset's two bars, set against the spread across "
    f"presets at the last checkpoint, is {gap_text}. It is a median, so a single preset can run "
    "against the label's direction.",
)

# %% [markdown]
# 下表直接计算两幅图所表达的比较。对每个目标，将配置内部跨检查点的范围，与相同训练长度下跨容量预设的范围对照。两者均在目标内部计算，避免把运行内的变化范围与跨目标差异混为一谈。

# %% tags=["results"]
checkpoint_vs_capacity = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .group_by("label")
    .agg(median_checkpoint_range=pl.col("checkpoint_range").median())
    .join(
        edges.group_by("label").agg(
            across_capacity_first=pl.col("first_ic").max() - pl.col("first_ic").min(),
            across_capacity_last=pl.col("last_ic").max() - pl.col("last_ic").min(),
        ),
        on="label",
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_checkpoint_range")
        > pl.max_horizontal("across_capacity_first", "across_capacity_last")
    )
    .sort("label")
)
# 显示文字：分别在第 `{first_epoch}` 及第 `{last_epoch}` 轮比较容量
print(f"capacity compared at {first_epoch} and at {last_epoch} epochs")
checkpoint_vs_capacity

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意什么
#
# **这里的目标由实现固定，正是 [`06_gbm`](06_gbm.ipynb) 发现匹配不佳的那一种。** 共享运行器对回归目标最小化平方误差，菜单没有提供替代项。这描述了当前实现，不能据此概括整个 TabM 架构。按误差平方加权的损失原可替换，但那样就改变了书中发布的候选集合。学习曲线描述同一目标在三种容量下的行为。
#
# **检查点让训练长度的影响可见，因此将其登记而不提前筛选。** 单一末值无法区别已收敛与早早见顶随后衰减，`checkpoint_vs_capacity` 说明对各目标哪条轴的影响更大。若检查点范围超过容量差距，事后选择停止点再比较三个预设，反映的就可能只是各次训练碰巧停在何处。
#
# **两个回归目标对同一诊断构成可控检验。** `fwd_ret_1m_win` 是按各月横截面尾部缩尾后的 `fwd_ret_1m`。若正是极端值把平方误差拟合拉离排名任务，缩尾应改变曲线形状，而不只是整体平移。只有同一次运行拟合两者，才能在同图的两个面板上检验这一有方向的预测。
#
# **分类目标使用另一种损失。** 针对 `fwd_class_1m` 的交叉熵只关心收益落在切分点哪一侧，不在乎具体幅度。`by_label` 以划分类别的原始连续收益让它与其他两个目标共用 IC 轴，并利用 `fwd_ret_1m` 声明的配套方向标签让两者也能在 AUC 轴上比较。
#
# **这里没有选择配置。** IC 衡量公司排序，不衡量考虑成本和换手后交易能否赚钱，所以每种配置的所有检查点都保留在发布集合中。[`11_backtest`](11_backtest.ipynb) 按验证期回测夏普比率作选择，检查点也在被选范围内。
#
# **已知局限。** IC 为月度秩相关均值，未校正序列依赖，属于诊断指标，也没有可判断两个预设是否有差别的置信区间。网格只在固定丢弃率、学习率计划及轮次预算下改变容量，不能说明调优后的网络表现如何；其中只有轮次预算的代价可由曲线观察。预处理用训练折中位数填补缺失特征，这个填充值并非真实观测，[`06_gbm`](06_gbm.ipynb) 的树则无此需要。到本笔记本时，计算各数值的验证折已经被多次查看。

# %% [markdown]
# **下一步：** [`08_latent_factors`](08_latent_factors.ipynb) 不再直接预测收益，而是先考察这 57 项特征描述了哪几个因子，再考察公司对这些因子的暴露是否包含此前直接用特征拟合的模型一直在寻找的信号。
