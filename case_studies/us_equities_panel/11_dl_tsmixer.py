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
# <a id="us-equities-panel-mixing-along-time-and-across-features-instead-of-recurring"></a>
#
# # 美国股票面板：沿时间和特征两个方向混合信息
#
# [`06_linear`](06_linear.ipynb)、[`07_gbm`](07_gbm.ipynb) 和 [`08_tabular_dl`](08_tabular_dl.ipynb) 都读取同一种平面表：每只股票每个交易日占一行，每项特征占一列。这种表示本身没有告诉模型各行按时间排列。模型只能通过事先计算的列看到历史，例如 21 个交易日动量或滚动波动率；它看不到序列本身。
#
# **序列模型**直接接收序列。这里的每个训练样本是一个**窗口**：把一只股票最近 60 个交易日的特征按时间排列为“交易日 × 特征”矩阵，覆盖约三个月。模型读取整个窗口，输出一个数，即预测收益。
#
# **一个窗口必须由同一只股票连续 60 个交易日构成，这在本面板上确实限制了样本量。** 股票在某一折中途上市、停牌或退市，都会留下缺口。若窗口跨过缺口，就会把两侧当成相邻交易日，把跨越整段缺口的变化看成单日变动。因此只在交易日连续的地方构窗，训练样本数由此远少于面板行数，且因折而异。
#
# [`10_dl_lstm`](10_dl_lstm.ipynb) 逐个交易日遍历窗口。**TSMixer** 则没有这种遍历过程。窗口是一个“交易日 × 特征”矩阵，模型在上面交替进行两类运算：沿每项特征所在的列应用一个小型网络，**跨时间混合**信息；再沿每个交易日所在的行应用一个小型网络，**跨特征混合**信息。将几个这样的模块堆叠，即可让信息沿两条轴传播，全程不需要循环结构。
#
# **尝试它的动机来自这个面板的具体形状。** 循环模型依序处理时间窗口，所以成本随窗口长度增加，训练时梯度还必须贯穿整个序列。混合操作可以一次接触整个窗口。
#
# 另外两种模型也会组合特征：LSTM 的门在每个时间步都读取整个特征向量，NLinear 的最后一层也会对不同特征作线性组合，但两者各自仅在一个位置、用一种方式完成组合。TSMixer 把特征混合设计为显式的非线性操作，在每个模块中执行一次，并与时间混合交替。因此一组已组合的特征本身还能沿时间混合，再次与其他特征组合。这里要检验的正是这种重复操作在这个横截面特征如此密集的面板上是否有用。
#
# 这里堆叠两个模块，隐藏维数为 32，比循环模型的状态维数更小。原因相同：值得拟合的模型容量，受合格窗口数量的限制。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 描述两种混合操作，指出它们分别沿窗口的哪条轴进行，以及经过两个模块后信息可以传到哪些位置。
# - 在承认其他两种模型也会组合特征的前提下，说明 TSMixer 的特征混合有何不同。
# - 从计算成本与训练中梯度需要传播的距离两个角度，解释为何在长窗口上无循环结构可能更合适。
# - 从声明的配置中读出训练轮数和检查点安排，并说出一次运行会为该配置发布多少个可评分模型。
#
# **神经网络每完成一轮训练都有一个有意义的模型状态**，类似提升模型在每次迭代后的状态，这与一次求解的线性模型不同。一个**训练轮次（epoch）**指遍历训练窗口一次。这里每种配置训练 100 轮，每 5 轮保存一次权重，因而会发布二十个可评分模型，每个都有独立登记的标识。下游真正关心的数量是配置数乘以检查点数。
#
# **书中对应内容**：第 13 章。第 6 章第 6.7 节（搜索次数核算与运行日志）
# 介绍了本笔记本要写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动验证折。
#
# **写入内容**：每种配置对应一次训练运行；对每种配置与每个轮次检查点的组合，各生成一套完整的验证预测，
# 写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，归入一个具名总体。[`15_model_analysis`](15_model_analysis.ipynb) 将该总体与其他模型族比较，[`16_backtest`](16_backtest.ipynb) 对每个成员回测，并依据验证回测夏普比率筛选。**选择留到这一阶段。**

# %%
# 中文说明
# 通过共用研究接口生成 TSMixer 验证预测。
"""Generate TSMixer validation predictions through the shared research interface."""

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import (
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
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
DEVICE = "cuda"
EXECUTION_TIER = "canonical"
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_FOLD_IDS = []
PREVIEW_MAX_TRAIN_SEQUENCES = 0

# %% [markdown]
# <a id="1-which-configurations-and-on-which-label"></a>
#
# ## 1. 哪些配置，以及采用哪个标签
#
# `config/training/{label}.yaml` 的菜单列出某个标签已声明的序列模型配置，本笔记本选取架构为 `tsmixer` 的条目。每个名称都解析为含完整参数的预设：这里采用 60 个交易日的回看期，训练 100 轮，每 5 轮设一个检查点，并对隐藏单元使用 dropout。下面的数据框显示解析后的数值。
#
# 运行时可传入的各项设置作用如下：
#
# - **`CONFIG_NAMES`** 为空则拟合所有已声明的 `tsmixer` 配置；指定名称子集则只拟合该子集。首次尝试应从子集开始，因为完整面板运行需数小时，而第一次的目标只是确认整条流程能够正常工作。
# - **`COMMON_OVERRIDES`** 对每个选中配置修改某项参数，**`CONFIG_OVERRIDES`** 只修改某个具名配置，且优先级更高。覆盖参数会改变训练标识，因此修改后的运行会与已发布运行并列登记。
# - **`EXECUTION_TIER`** 可取 `canonical` 或 `preview`。正式运行在每折按已发布的轮次安排拟合所有合格窗口；预览运行必须至少声明一项规模缩减，并将缩减计入标识。因此预览结果不能与正式结果比较，也不能进入留出期决策。
#
# 预览可声明的缩减中有意不含缩短训练轮次。本模型族的预览约定是 `case_studies/utils/preview_fields.py` 中的 `SEQUENCE_PREVIEW_FIELDS`，可缩小股票池、选取部分验证折或限制训练序列数，但不接受训练轮数，因为训练轮数较少会得到不同模型，并非只是提前测量同一个模型。若确实想缩短训练，在 `COMMON_OVERRIDES` 中传入 `n_epochs` 即可。这会改变训练标识，使结果与已发布运行并列登记。只要含有任何覆盖参数，运行就不会发布正式总体或正式集合名称。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

all_sequence_configs = load_configs(CASE_STUDY_ID, label, family="deep_learning")
published_configs = [
    config
    for config in all_sequence_configs
    if config.get("params", {}).get("architecture") == "tsmixer"
]
published_names = [str(config["config_name"]) for config in published_configs]
selected_names = list(CONFIG_NAMES) if CONFIG_NAMES else published_names
unknown_names = sorted(set(selected_names) - set(published_names))
unknown_overrides = sorted(set(CONFIG_OVERRIDES) - set(selected_names))
if not published_names:
    raise ValueError("The published training menu has no TSMixer configuration")
if unknown_names:
    raise ValueError(f"Unknown TSMixer configurations: {unknown_names}")
if unknown_overrides:
    raise ValueError(f"Overrides supplied for unselected configurations: {unknown_overrides}")
if len(selected_names) != len(set(selected_names)):
    raise ValueError("CONFIG_NAMES contains duplicates")

menu = pl.DataFrame(
    {
        "config_name": [config["config_name"] for config in published_configs],
        "architecture": [config["params"]["architecture"] for config in published_configs],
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
if PREVIEW_FOLD_IDS:
    preview_reductions["folds"] = [int(fold) for fold in PREVIEW_FOLD_IDS]
if PREVIEW_MAX_TRAIN_SEQUENCES:
    preview_reductions["max_train_sequences"] = int(PREVIEW_MAX_TRAIN_SEQUENCES)

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 每个选中的 TSMixer 配置成为一个请求，并包含已声明的序列规模缩减。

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
            family="deep_learning",
            label=label,
            config_name=config_name,
            overrides=overrides,
            execution_tier=EXECUTION_TIER,
            preview_reductions=preview_reductions,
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
# 规划器在拟合之前解析所有训练标识和各轮检查点标识，并优先写入正式检查点总体。执行时只构建遵循已声明观测日历的序列，排除跨越预期观测缺口的窗口。每个轮次检查点会保存拟合后的预处理状态、模型权重、预测，以及合格观测键的精确记录。重试时复用有效的“候选—折”检查点，只重新计算未完成的工作。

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
# `SUPERSEDES_POPULATION` 指明本次运行将替代的总体哈希。总体由一组预测标识组成，任何改变训练标识的操作，无论更改预设还是更改菜单，都会在同一名称下生成不同总体。若不指明替代哪个快照，登记系统就会拒绝写入。首次运行或读者全新克隆后应留空；若提交声明的哈希值会被拒绝，`supersedes_for_run` 就不提供该值。

# %%
population_name = POPULATION_NAME or "us-equities-tsmixer-checkpoints-v1"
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
# 这些行显示运行器实际采用的特征、验证折、序列、运行环境、模型与检查点设置，包括未在笔记本参数中重复列出的默认值。

# %%
resolved_rows = []
for run in execution.runs:
    spec = run.training.spec()
    computation = spec["computation"]
    model = computation["model"]
    resolved_rows.append(
        {
            "config_name": spec["config_name"],
            "architecture": model["params"]["architecture"],
            "features": len(computation["feature_names"]),
            "folds": computation["expected_prediction_keys"]["n_folds"],
            "eligible_rows": computation["expected_prediction_keys"]["n_rows"],
            "lookback": model["params"]["lookback"],
            "device": computation["numerics"]["device"],
            "n_epochs": model["params"]["n_epochs"],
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
# 目录中每一行是一个训练标识和轮次对应的完整验证预测集合。下游用 Polars 筛选这些行，并将入选数据表直接交给回测。哈希值保留在表中，便于准确追溯来源和读取产物。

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
# 预测集合即使已登记为完整，也可能没有任何可评分的日期。要使某一天的横截面排名有意义，当天有报价的股票数必须达到计算横截面信息系数所需的最低数量。因此，如果股票池中各只股票的报价日期互不重叠，就不会有任何可评分日期，每个检查点的 IC 都为空，而所有覆盖检查仍会通过。这样的运行看似成功，却没有给出任何评分结果，所以代码用断言主动检查这种情况。

# %% tags=["results"]
scored = execution.catalog_rows.select("config_name", "checkpoint_value", "ic_mean", "ic_n_days")
unscored = scored.filter(pl.col("ic_n_days").is_null() | (pl.col("ic_n_days") <= 0))
if not unscored.is_empty():
    raise RuntimeError(f"prediction sets scored no dates: {unscored.to_dicts()}")
scored

# %% [markdown]
# <a id="where-more-training-stopped-helping"></a>
#
# ### 继续训练从何时起不再有益
#
# 每条曲线表示一个配置的验证集信息系数如何随训练轮次增加而变化。在多个训练轮次保存检查点，正是为了画出这张图。仅看训练结束时的一个数值，无法区分图中可以辨别的两种情形。
#
# 先升后降的曲线在首尾之间达到最优点。模型起初还在学习，随后为了进一步拟合训练窗口，牺牲了在验证折上的表现。这种走势有助于判断：在两个模块中交替沿时间轴和特征轴进行混合，是否使模型容量超出了合格窗口数量所能支撑的范围。如果曲线始终在零附近波动，没有明显趋势，就说明模型从一开始就没有可学的信号，曲线最高点也只是噪声碰巧达到的峰值。两种情形都能给出看似不错的最大值，因此要看整条曲线才能区分它们。
#
# 这里不选择检查点。每个检查点都单独登记为一个候选，策略采用哪一个，由 [`16_backtest`](16_backtest.ipynb) 中的验证回测夏普比率决定。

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
# 使用默认 CUDA 配置的正式运行会把产出冻结在两个稳定名称下。预览或自定义的正式请求均不会发布这两个名称。
#
# 第一个名称指**完整集合**，含本次运行返回的全部预测记录，供 [`16_backtest`](16_backtest.ipynb) 逐成员回测。
#
# 第二个名称指**限定规模的诊断集合**，而且规模有严格上限。[`15_model_analysis`](15_model_analysis.ipynb) 会将各诊断成员的原始预测表全部加载并保留，以便两两连接。此面板的一张表就超过七百万行，内存占用约 225 MB。若集合随检查点数量扩大，就无法和其他七个模型族的数据一起装入内存。上限取每个已发布配置的最后一个检查点；菜单只声明一个 TSMixer 配置，所以这里只有一个成员。轮次维度仍可通过上面的学习曲线检视，绘图读取的是登记指标而非原始预测表。

# %% tags=["results"]
set_rows = []
if is_published_population:
    label_name = label.replace("_", "-")
    full_set_name = f"us-equities-{label_name}-tsmixer-v1"
    full_set = study.predictions.freeze(
        execution.catalog_rows,
        name=full_set_name,
        supersedes=candidate_set_supersedes(
            study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
        ),
    )
    diagnostic_rows = execution.catalog_rows.filter(
        # `.fill_null(True)` 处理完全不发布检查点值的模型族，此时比较结果为空值而非假。若不作处理，会把表中全部行都滤掉。
        (
            pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
        ).fill_null(True)
    )
    diagnostic_set_name = f"us-equities-{label_name}-tsmixer-diagnostics-v1"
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
# `15_model_analysis` 重新打开这两个名称：用完整集合核实所有承诺的成员都已生成，用诊断集合读取原始预测。`16_backtest` 将完整集合的每条目录记录交给共用回测运行器。这里和下游的预测诊断指标都不用于选配置或检查点；选择要到 `16_backtest` 才按验证回测夏普比率进行。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **三种架构，同一窗口，同一组验证折。** NLinear 进行单次线性映射，LSTM 在遍历窗口时传递状态，TSMixer 则沿窗口的两条轴混合信息。其他条件相同，因此差异可以归因于架构。这既说明比较的意义，也是三本笔记本都不自行挑选赢家的理由。
#
# **这里检验的是反复进行的显式特征混合。** 另外两种模型都已有一次组合特征的操作。逐模块将它与时间混合交替执行，在本面板上是否另有价值，才是此处要观察的现象。判断时应当优先与 LSTM 对照，而非与 NLinear 对照。
#
# **检查点也是配置的一部分。** 每个配置有二十个检查点，分别登记，理由见 `09_dl_nlinear`。
#
# **已知局限。** 只有交易日连续时才构建窗口。此处衡量的全是已被反复查看的验证折上的排名准确性。三个模型族孰优孰劣，最终由 [`16_backtest`](16_backtest.ipynb) 中的验证回测夏普比率判断。
#
# **下一步**：[`12_dl_weekly`](12_dl_weekly.ipynb) 保留这些模型，改变采样的时间网格。
