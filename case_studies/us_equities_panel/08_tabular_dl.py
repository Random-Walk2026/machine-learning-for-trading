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
# <a id="us-equities-panel-a-neural-network-on-the-same-flat-table-and-what-an-ensemble-of-them-costs"></a>
#
# # 美国股票面板：在同一张二维表上训练神经网络，将多个网络集成需要多少成本？
#
# [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 读取同一个设计矩阵：每只股票每个交易日占一行，每个特征占一列。这种表示本身没有体现各行的时间顺序。两类模型能表达的关系不同。带惩罚项的线性模型为每个特征赋予一个系数，如果几列包含近乎相同的信息，模型可以把权重分配到这些列上。树集成能够表达交互，即在一个特征划定的区域内判断另一个特征是否满足某个条件。但树在每次分裂时都要选定一列，如果几列近乎重复，选中哪一列几乎是任意的。
#
# 在同一张表上训练神经网络提供了第三种选择。第一层对所有特征加权求和，因此与线性模型一样，无须在相关列之间取舍。随后的非线性变换使这些加权和能够组合成线性模型无法表示的交互关系。本例采用神经网络，理由在于前两本笔记本中相互牵制的这两种性质在这种架构下未必冲突，并非出于对神经网络的一般性偏好。
#
# **TabM 是一个集成模型，集成正是这里的重点。** 对多个独立初始化的网络的预测取平均，是降低神经网络拟合结果波动的常用方法，通常需要分别训练这么多个网络。在 TabM 中，网络的大部分参数只需训练一份。所有成员共享一个两层网络，即**主干网络**。每个成员有两个独有的小部件：一个向量，每个隐藏单元对应一个数，用于逐元素缩放主干网络的输出；一个最终线性层，将缩放后的输出转换为该成员的预测。最后对各成员的预测取平均。主干网络的宽度等于隐藏层宽度，而每个成员独有的参数只包括一个向量和一个输出层。因此，增加成员时，模型规模的增长远小于分别训练同样数量的独立网络。
#
# **声明的三个配置同时改变两个参数。** `tabm_s`、`tabm_m` 和 `tabm_l` 的隐藏层宽度分别为 64、128 和 256，对应的成员数分别为 4、8 和 16。这个网格形成一系列递增的容量等级，无法分离宽度和集成规模的作用。两个等级之间的差异不能单独归因于其中任一参数。
#
# **神经网络在每个训练轮次都有可供评估的状态**，就像提升模型在每次迭代后都有这样的状态一样，线性拟合则没有。一个**训练轮次（epoch）**是指遍历全部训练行一次。这里的每个配置都训练 200 轮，每 25 轮保存一次权重，因此每个配置产生八个可评分的模型，各自以独立标识登记。下游要计算的候选数是配置数乘以检查点数，即三乘八，而不是三个。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明在共享权重的集成模型中，各成员共用哪些部分、各自保留哪些部分，并解释为什么 *k* 个成员的成本远低于 *k* 个独立网络。
# - 从声明的配置中读出训练轮次安排，并说明一次运行会为该配置发布多少个可评分的模型。
# - 解释为什么同时改变宽度和成员数的网格无法把差异归因于其中任一因素，并说明要分离两者的作用，需要固定什么。
# - 认识到模型可能在某个日期给所有股票都预测出近乎相同的值，解释为什么该日期无法为排名指标作出贡献，以及为什么一次运行即使已登记为完整，也可能没有任何一个日期得到评分。
# - 指出本案例实际选择配置和停止轮次的环节，并解释为什么不在本笔记本中作出选择。
#
# **书中对应内容**：第 12 章第 12.3 节（可供选择的深度学习模型）。第 6 章第 6.7 节（搜索次数核算与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动验证折，[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已拟合与本笔记本的模型总体并列比较的另外两个总体。
#
# **写入内容**：每个配置对应一次训练运行，每个配置与训练轮次检查点的组合对应一套完整的验证预测。结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，并归入一个具名总体。[`15_model_analysis`](15_model_analysis.ipynb) 将该总体与其他模型族比较，[`16_backtest`](16_backtest.ipynb) 对每个成员进行回测，并依据验证回测夏普比率作出选择。**筛选在回测阶段进行。**

# %%
# 中文说明
# 通过共用研究接口生成 TabM 验证预测。
"""Generate TabM validation predictions through the shared research interface."""

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import (
    SUPERSEDES_LIVE,
    candidate_set_supersedes,
    open_study,
    plan_models,
    run_model_population,
    supersedes_for_run,
)
from utils.modeling import load_configs
from utils.paths import get_case_study_dir
from utils.style import FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = ""
CONFIG_NAMES = []
COMMON_OVERRIDES = {}
CONFIG_OVERRIDES = {}
DIAGNOSTIC_CONFIG_NAMES = ["tabm_s"]
POPULATION_NAME = ""
SUPERSEDES_POPULATION = SUPERSEDES_LIVE
SUPERSEDES_SETS: dict = {}
DEVICE = "cuda"
EXECUTION_TIER = "canonical"
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_MAX_FOLDS = 0
PREVIEW_N_EPOCHS = 0
PREVIEW_CHECKPOINT_INTERVAL = 0

# %% [markdown]
# <a id="1-which-configurations-and-on-which-label"></a>
#
# ## 1. 哪些配置，以及采用哪个标签
#
# `config/training/{label}.yaml` 的菜单列出为某个标签声明的 TabM 配置，每个名称对应 `case_studies/config/tabm/` 中含完整参数的预设。下表显示整个菜单，另用一列标明本次运行选择了哪些条目。
#
# 运行时可传入的各项设置作用如下：
#
# - **`CONFIG_NAMES`** 为空则拟合整个菜单。若传入 `['tabm_s']` 这样的清单，就只拟合对应子集。首次建议从子集开始，因为在面板规模上完整菜单需要数小时，而第一轮只需确认流程能否正常运转。
# - **`COMMON_OVERRIDES`** 为所有已选配置修改模型或运行器参数；**`CONFIG_OVERRIDES`** 只修改其中一个具名配置，且优先级更高。覆盖参数会改变训练标识，因此改动后的运行会与已发布运行并列登记。
# - **`DIAGNOSTIC_CONFIG_NAMES`** 指定 [`15_model_analysis`](15_model_analysis.ipynb) 读取哪个配置的原始预测。其规模有严格上限：这项比较加载所有诊断成员的预测表并同时留在内存中，以便两两连接；该面板的一张表就有七百多万行，内存约 225 MB。下方冻结的集合只取具名配置的最后一个轮次检查点，所以该标签与模型族的组合只有一个诊断成员。
# - **`EXECUTION_TIER`** 可取 `canonical` 或 `preview`。正式运行每一折都用完整面板，按已发布的轮次安排拟合。预览至少须声明一项规模缩减，结果标识也会包含该缩减，因此不能与正式结果比较，也不能进入留出期决策。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

published_configs = load_configs(CASE_STUDY_ID, label, family="tabular_dl")
published_names = [str(config["config_name"]) for config in published_configs]
selected_names = list(CONFIG_NAMES) if CONFIG_NAMES else published_names
unknown_names = sorted(set(selected_names) - set(published_names))
unknown_overrides = sorted(set(CONFIG_OVERRIDES) - set(selected_names))
if unknown_names:
    raise ValueError(f"Unknown TabM configurations: {unknown_names}")
if unknown_overrides:
    raise ValueError(f"Overrides supplied for unselected configurations: {unknown_overrides}")
if len(selected_names) != len(set(selected_names)):
    raise ValueError("CONFIG_NAMES contains duplicates")
unknown_diagnostics = sorted(set(DIAGNOSTIC_CONFIG_NAMES) - set(selected_names))
if not DIAGNOSTIC_CONFIG_NAMES or unknown_diagnostics:
    raise ValueError(f"Invalid diagnostic configurations: {unknown_diagnostics}")

menu = pl.DataFrame(
    {
        "config_name": [config["config_name"] for config in published_configs],
        "library": [config["library"] for config in published_configs],
        "published_params": [str(config.get("params") or {}) for config in published_configs],
        "n_epochs": [config.get("n_epochs") for config in published_configs],
        "checkpoint_interval": [config.get("checkpoint_interval") for config in published_configs],
        "selected": [config["config_name"] in selected_names for config in published_configs],
    }
)
menu

# %% [markdown]
# 如果运行缩小范围、覆盖参数或换设备拟合，所得预测集合就与正式名称所指代的集合不同。仍使用该名称发布，会使它在不同时点代表不同成员。因此下方的检查要求这类运行另行给自己的总体命名，同样的原因也使它无法获得第 6 节的冻结集合名称。

# %%
is_published_population = (
    EXECUTION_TIER == "canonical"
    and selected_names == published_names
    and not COMMON_OVERRIDES
    and not CONFIG_OVERRIDES
    and DEVICE == "cuda"
)
if EXECUTION_TIER == "canonical" and not is_published_population and not POPULATION_NAME:
    raise ValueError(
        "this run narrows or overrides what the menu declares, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# 两个层级都通过 `open_study` 定位案例，就地读取标签与特征，只将写入重定向。因此预览与正式运行在相同输入上评分，且预览不会覆盖正式结果。预览必须得到一个可写的工作区；正式运行则将 `WORKSPACE` 留空，在原位置重新生成案例自身的产物。

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_MAX_FOLDS:
    preview_reductions["folds"] = list(range(int(PREVIEW_MAX_FOLDS)))
if PREVIEW_N_EPOCHS:
    preview_reductions["n_epochs"] = int(PREVIEW_N_EPOCHS)
if PREVIEW_CHECKPOINT_INTERVAL:
    preview_reductions["checkpoint_interval"] = int(PREVIEW_CHECKPOINT_INTERVAL)

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 一个**请求**把一个配置与一个标签和一个执行层级绑定，覆盖参数已经解析。规划器读取的是请求，它本身不含数据，因此任何数据载入前就可以查看下表。

# %%
requests = []
for config_name in selected_names:
    overrides = {
        "device": DEVICE,
        **COMMON_OVERRIDES,
        **dict(CONFIG_OVERRIDES.get(config_name, {})),
    }
    requests.append(
        study.model(
            family="tabular_dl",
            label=label,
            config_name=config_name,
            overrides=overrides,
            execution_tier=EXECUTION_TIER,
            preview_reductions=preview_reductions,
            notebook="08_tabular_dl",
        )
    )
requests = tuple(requests)

request_table = pl.DataFrame(
    {
        "family": [request.family for request in requests],
        "label": [request.label for request in requests],
        "config_name": [request.config_name for request in requests],
        "overrides": [str(request.overrides) for request in requests],
        "execution_tier": [request.execution_tier.value for request in requests],
        "preview_reductions": [str(request.preview_reductions) for request in requests],
    }
)
request_table

# %% [markdown]
# <a id="3-planning-then-fitting"></a>
#
# ## 3. 先规划，再拟合
#
# **在任何拟合开始之前，规划器就会确定所有标识。** 对于每个配置与训练轮次的组合，仅凭声明和各折的边界就能算出训练哈希和预测哈希。规划器将这些组合登记为一个**总体**，即一份具名且不可变的成员清单。本次运行必须产出清单中的全部成员。预先声明成员，才能明确下游比较的范围，否则一次因成员缺失而失败的运行，看起来就像一个规模较小的实验。
#
# 计划在外层遍历各折，在内层遍历各配置。因此，无论声明了多少个配置，内存中每次都只需保留一个折准备好的数据。对于涵盖三千只股票、设有十六个十年训练窗口的面板，这决定了拟合能否在内存耗尽前完成。释放当前折的数据之前，每个已声明的轮次都会保存预处理状态、权重和预测。运行即使中断，也可以从最近完成的折接着执行，无须从头开始。

# %%
plan = plan_models(study, requests=requests)

planned_population = pl.DataFrame(
    {
        "family": [member.family for member in plan.members],
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "training_hash": [member.training_hash for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)
planned_population

# %% [markdown]
# `run_model_population` 接受计划，写下总体，拟合每个成员，最后检查实际产出与声明是否相符。同一调用适用于两个运行层级：正式运行登记不可变的总体，供后续笔记本绑定；预览运行得到一份经过验证的声明，随后会随其工作区一同丢弃，因此笔记本无须按层级分别决定发布内容。
#
# `SUPERSEDES_POPULATION` 声明本次运行打算扩展在这个名称下发布的结果版本。总体由预测标识构成，任何影响训练标识的修改，包括更改预设或菜单，都会在同一名称下生成一个不同的总体；若未指明替代哪个快照，登记系统就会拒绝写入。`SUPERSEDES_LIVE` 表达替代意图，不必写死一个每次发布都会变化且必须与登记库精确匹配的哈希。若声明会被拒绝，例如首次运行、全新克隆或预览，`supersedes_for_run` 就不提供该声明。

# %%
population_name = POPULATION_NAME or "us-equities-tabular-dl-checkpoints-v1"
execution, official_population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION,
        execution_tier=EXECUTION_TIER,
    ),
)

# 显示文字：总体 `{official_population.name}`：`{len(official_population.members)}` 个预测集合
print(f"population {official_population.name}: {len(official_population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-was-actually-fitted"></a>
#
# ## 4. 实际拟合了什么
#
# 一个配置指向一个预设，预设的大部分设置采用默认值。下表列出运行器实际使用的完整规格，包括特征数、折数、设备、轮次安排和批次大小，前面未重申的默认值也在其中。读者可据此核对结果，训练哈希也由这份记录计算。

# %%
resolved_rows = []
for run in execution.runs:
    spec = run.training.spec()
    computation = spec["computation"]
    model = computation["model"]
    resolved_rows.append(
        {
            "config_name": spec["config_name"],
            "task": computation["task"]["type"],
            "features": len(computation["feature_names"]),
            "folds": computation["expected_prediction_keys"]["n_folds"],
            "device": computation["numerics"]["device"],
            "n_epochs": model["params"]["n_epochs"],
            "batch_size": model["params"]["batch_size"],
            "checkpoints": [item["value"] for item in computation["checkpoint_schedule"]],
            "training_hash": run.training.hash,
        }
    )

resolved_table = pl.DataFrame(resolved_rows).sort("config_name")
resolved_table

# %% [markdown]
# <a id="5-what-came-out"></a>
#
# ## 5. 运行结果
#
# 每个配置与每个轮次检查点的组合占一行，对应一套完整的验证预测。记录中带有产生它的训练运行哈希和预测本身的哈希，因此每行都可以追溯到背后的精确拟合状态。
#
# `ic_mean` 是**信息系数**：在每个验证日期分别按模型预测和实际后续收益给股票排序，求两份排名的相关系数，再在验证期内取每日相关系数的平均值。它衡量预测能否给横截面正确排序，无法说明按这些预测交易的策略能赚多少钱。

# %% tags=["results"]
catalog_columns = [
    "family",
    "config_name",
    "label",
    "split",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "ic_mean",
    "training_hash",
    "prediction_hash",
]
catalog_rows = execution.catalog_rows.select(
    column for column in catalog_columns if column in execution.catalog_rows.columns
).sort("config_name", "checkpoint_value", "prediction_hash")
catalog_rows

# %% [markdown]
# 预测集合即使已登记为完整，也可能没有一个日期实际得到评分。要计算横截面信息系数，同一天有报价的股票数必须达到下限，当天的排序才有意义。因此，若股票池中各只股票的报价日期互不重叠，就没有任何可评分的日期，每个检查点的 IC 都为空，即使所有覆盖检查均已通过。这样的运行看似成功，却没有给出任何评分，因此代码用断言直接检查这种情况。

# %% tags=["results"]
scored = execution.catalog_rows.select("config_name", "checkpoint_value", "ic_mean", "ic_n_days")
unscored = scored.filter(pl.col("ic_n_days").is_null() | (pl.col("ic_n_days") <= 0))
if not unscored.is_empty():
    raise RuntimeError(f"prediction sets scored no dates: {unscored.to_dicts()}")
scored

# %% [markdown]
# <a id="where-more-training-stopped-helping"></a>
#
# ### 从何时起增加训练轮次不再有益
#
# 每条线追踪一个配置随训练轮次增加时的验证集信息系数。保存多个检查点正是为了能画出这张图，区分只看训练终点的单一数字无法分辨的两种情形。
#
# 先升后降的曲线有内部最优点：模型最初还在学习，随后开始过度贴合训练窗口，损害了验证折表现。由此可以判断这组逐级增加的容量是否超出面板的支撑范围；这里也是唯一能在相同训练轮次下比较三个容量等级的地方。如果曲线在零附近无趋势地游走，可能从未有可学的信息，最高点只是噪声碰巧达到峰值的位置。两者都可能给出体面的最大值，因此应读完整曲线。
#
# 此处不选检查点。每个检查点都会作为独立候选登记，策略最终使用哪个，将由 [`16_backtest`](16_backtest.ipynb) 中的验证回测夏普比率决定。

# %%
curves = scored.sort("config_name", "checkpoint_value")
config_names = curves.get_column("config_name").unique(maintain_order=True).to_list()
# `ml4t_palette` 返回一个含指定数量颜色的列表，因此只调用一次，再按索引选取颜色。
palette = ml4t_palette(len(config_names), categorical=True)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for index, config_name in enumerate(config_names):
    series = curves.filter(pl.col("config_name") == config_name)
    ax.plot(
        series.get_column("checkpoint_value"),
        series.get_column("ic_mean"),
        marker="o",
        markersize=4,
        lw=1.4,
        color=palette[index],
        label=config_name,
    )
zero_line(ax)
# 显示文字：训练轮次
ax.set_xlabel("Training epochs")
# 显示文字：验证集平均 IC
ax.set_ylabel("Mean validation IC")
ax.legend(fontsize=8, frameon=False)
# 显示文字：不同训练轮次的验证集平均 IC
# 显示文字：每条线代表一个配置，覆盖训练计划中设有检查点的各轮次
add_message_title(
    ax,
    "Mean validation IC against training epoch",
    subtitle="One line per configuration, over the epochs the schedule checkpoints at",
)
# 替代文本使用实际计数。曲线是否在中途转折正是图要回答的问题；若没有中途峰值却被描述为见顶，便与数据不符。
_peaks = (
    curves.group_by("config_name")
    .agg(
        peak=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first=pl.col("checkpoint_value").min(),
        last=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        interior=pl.col("peak").is_between(pl.col("first"), pl.col("last"), closed="none")
    )
)
_n_interior = int(_peaks.get_column("interior").sum())
# 显示文字：折线图以训练轮次为横轴，验证集平均信息系数为纵轴，每个配置各有一条线，零值以虚线表示。由底层数据计数，`{_peaks.height}` 个配置中有 `{_n_interior}` 个在既非第一轮也非最后一轮时取得最高信息系数；这就是图中的内部最优点。
show_with_alt(
    fig,
    "A line chart of mean validation information coefficient against training epoch, one line per "
    "configuration, with a dashed line at zero. Counted from the underlying frame, "
    f"{_n_interior} of {_peaks.height} configurations reach their highest information coefficient "
    "at an epoch that is neither the first nor the last, which is what an interior optimum looks "
    "like on this chart.",
)

# %%
coverage_rows = []
for run in execution.runs:
    if not run.training.complete:
        raise RuntimeError(f"Incomplete training result: {run.training.hash}")
    for prediction in run.predictions:
        record = prediction.registry_record()
        coverage = prediction.coverage()
        if not prediction.complete or coverage is None or coverage["status"] != "complete":
            raise RuntimeError(f"Incomplete prediction result: {prediction.hash}")
        coverage_rows.append(
            {
                "config_name": run.training.spec()["config_name"],
                "checkpoint": record["checkpoint_value"],
                "training_hash": run.training.hash,
                "prediction_hash": prediction.hash,
                "coverage_status": coverage["status"],
                "expected_rows": coverage["n_expected"],
                "actual_rows": coverage["n_actual"],
                "training_artifacts": len(run.training.artifacts()),
                "prediction_artifacts": len(prediction.artifacts()),
            }
        )

coverage_table = pl.DataFrame(coverage_rows).sort("config_name", "checkpoint")
coverage_table

# %%
execution_diagnostics = pl.DataFrame(execution.diagnostics)
execution_diagnostics

# %% [markdown]
# <a id="6-naming-the-sets-the-later-notebooks-open"></a>
#
# ## 6. 为后续笔记本要打开的集合命名
#
# `16_backtest` 从不打开整个总体，而是按标签和模型族打开**具名预测集合**，因为比较只有在同一个标签的评估协议内才有意义。`15_model_analysis` 则两种都打开：通过总体核对所有承诺的成员是否齐备，再通过具名集合进行比较。冻结操作会创建这些名称。
#
# 只有未缩小范围的正式运行会发布这些名称，原因与缩小范围后不得发布正式总体相同：同一名称不应在不同时点指向两个不同的成员集合。覆盖参数、只选择部分配置，或使用与声明不同的设备运行时，结果行保留，但不发布这些名称。

# %% tags=["results"]
set_rows = []
if is_published_population:
    label_name = label.replace("_", "-")
    full_set_name = f"us-equities-{label_name}-tabular-dl-v1"
    full_set = study.predictions.freeze(
        execution.catalog_rows,
        name=full_set_name,
        supersedes=candidate_set_supersedes(
            study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
        ),
    )
    diagnostic_rows = execution.catalog_rows.filter(
        pl.col("config_name").is_in(DIAGNOSTIC_CONFIG_NAMES)
        # `.fill_null(True)` 处理完全不发布检查点值的模型族，此时比较结果为空值而非假。若不作处理，会把表中全部行都滤掉。
        & (
            pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
        ).fill_null(True)
    )
    diagnostic_set_name = f"us-equities-{label_name}-tabular-dl-diagnostics-v1"
    diagnostic_set = study.predictions.freeze(
        diagnostic_rows,
        name=diagnostic_set_name,
        supersedes=candidate_set_supersedes(
            study, name=diagnostic_set_name, declared=SUPERSEDES_SETS.get(diagnostic_set_name, "")
        ),
    )
    set_rows = [
        {
            "role": "backtest population",
            "set_name": full_set.name,
            "members": len(full_set.members),
        },
        {
            "role": "bounded diagnostics",
            "set_name": diagnostic_set.name,
            "members": len(diagnostic_set.members),
        },
    ]
compatible_sets = pl.DataFrame(
    set_rows,
    schema={"role": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# `15_model_analysis.py` 重新打开具名的可比集合与诊断集合。`16_backtest.py` 将完整集合的每行目录记录直接交给共用回测运行器。配置或检查点都不依据模型预测指标挑选。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **检查点也是配置的一部分。** 每 25 轮保存权重，会把三种配置变成二十四个可评分模型。若只当成三个候选，却暗中为每个配置选最佳轮次，就等于把八个数字的最大值当成一次测量报告。因此每个检查点都要独立登记，作为各自的候选参加比较。
#
# **运行完整不等于已有可用评分。** 要让某个日期的横截面排名有意义，当天必须至少有一定数量的股票。若股票的交易日期互不重叠，所有覆盖检查都能通过，却可能没有一个可评分日期。这样，状态显示完整，IC 却为空。上面的断言会拒绝这种情况，避免把它作为结果报告。
#
# **该网格只能衡量整体容量。** 在三个等级中，网络宽度与成员数一起增加，所以只能把差异归因于整体容量。若要分别辨认两者的影响，就须每次固定其一并改变另一项，而本案例没有声明这样的网格。
#
# **已知局限。** 特征还是前两本笔记本使用的那些按时点可得的数据列，它们缺少的信息在这里同样缺少；模型架构可以发现给定特征之间的交互，却不能创造新信息。验证结果衡量的是模型在反复查看过的验证折上的排序能力，无法说明特征分布改变时会如何。
#
# **下一步**：[`09_dl_nlinear`](09_dl_nlinear.ipynb) 舍弃平面表表示，让模型直接读取
# 按时间排列的窗口。
