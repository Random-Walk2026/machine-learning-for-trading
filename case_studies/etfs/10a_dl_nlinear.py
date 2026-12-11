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
# <a id="nlinear-as-a-global-etf-sequence-model"></a>
#
# # NLinear：跨 ETF 共用的序列模型
#
# NLinear 是最简单的序列模型：从回看窗口内的每个观测值中减去最后一个观测值，再拟合一个从所得差值到预测值的线性映射。它没有门控、循环结构或混合层，无法表示 [`09_dl_lstm`](09_dl_lstm.ipynb) 或 [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) 能表达的交互效应。这正是拟合 NLinear 的价值所在。两种更复杂的架构只有胜过这个基准，才值得付出额外成本。在相同的验证折和相同的合格样本行上比较之前，还无法作出判断。
#
# **学习目标**
# - 声明序列模型总体，并在开始拟合前对照数据解析该声明。
# - 在不查看留出集的前提下，利用验证折确定哪个训练轮次的检查点达到验证 IC 峰值。只比较覆盖全部应评估日期的检查点，排除在部分折上预测值退化为近似常数的检查点。
# - 在同一截面上，将最简单的序列模型与线性模型和梯度提升模型中各自表现最佳的模型进行比较。
#
# **书中对应内容**：第 13 章第 13.8 节（案例研究结果）。
#
# **准备工作**：[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 分别拟合了本篇用作比较基准的模型总体。

# %%
# 中文说明
# 在前滚折上拟合已声明的 ETF NLinear 总体。
"""Fit the declared ETF NLinear population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from case_studies.research import (
    OfficialPopulation,
    Result,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
    primary_label,
    resolved_model_plan,
    run_model_population,
    split_unpublished_members,
)
from case_studies.utils.analytics import load_best_ic_per_family, load_model_ic
from case_studies.utils.model_analysis import common_sample_daily_ic, load_predictions
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import load_prediction_metrics
from utils.style import COLORS

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "7134e61da112"
DEVICE: str = ""

# %%
study = open_study(
    CASE_STUDY_ID,
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="10a_dl_nlinear",
)
PRIMARY_LABEL = primary_label(study)

# %% [markdown]
# <a id="1-which-models-and-on-what"></a>
#
# ## 1. 哪些模型，用什么数据
#
# 训练菜单为本案例声明了三种架构，本笔记本拟合第三种。[`09_dl_lstm`](09_dl_lstm.ipynb) 拟合循环网络，[`10_dl_tsmixer`](10_dl_tsmixer.ipynb) 拟合混合器，而 `nlinear` 在本篇加入前一直只是声明、从未拟合。每篇都为自己的总体命名，因为各自只发布全族中的不同部分。
#
# 第 5 节的核对会检验上述覆盖情况。本篇是最后运行的序列模型笔记本，因此拟合完成后，系统中已登记本族所有实际拟合的内容，可以与菜单逐项核对。此前没有其他环节将声明与实际执行内容对照，才让“已经声明、从未拟合”的配置长期未被发现；现在每次运行都会打印缺口。

# %%
SEQUENCE_CONFIGS = ("nlinear",)
declared = load_model_configs(study, "deep_learning", config_names=list(SEQUENCE_CONFIGS))
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or list(SEQUENCE_CONFIGS),
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 会在本笔记本原有范围内进一步精简，因此得到的成员与发布版总体不同。总体写入后不可变，精简运行必须用独立名称发布；否则，在新工作区中它可能用正式名称冻结不完整快照，而在总体已存在时，登记系统会直接拒绝写入。比较以标签—配置对为准，因为两个不同子集可以有相同行数。
#
# 同一位置还会检查设备，原因相同。同一网络在 CPU 与 GPU 上的浮点累加顺序不同，可能得到不同权重。因此设备参与定义模型*本身*，纳入其哈希标识。如果请求 GPU，执行器会拒绝自动用 CPU 替代，以免用原发布名称登记另一个模型。没有 NVIDIA 显卡的机器将在下一单元停止；若要在该机上拟合同一网格，可设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
# 显示文字：训练设备：`{device}`
print(f"training device: {device}")

narrows = set(zip(configs["label"], configs["config_name"], strict=True)) != set(
    zip(declared["label"], declared["config_name"], strict=True)
)
if (narrows or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not this notebook's declared slice on {PUBLISHED_DEVICE!r}, so it cannot "
        "publish the sequence population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-the-baselines-this-is-measured-against"></a>
#
# ## 2. 用于比较的基准
#
# 直接从登记系统读取基准。每个基准都是其所属模型族在覆盖完整时的验证领先者，报告的是逐日汇总的 IC，与 `load_model_ic` 为各模型族返回的口径一致。
#
# 完整覆盖是在模型族内判断的，因此两个模型族即使按自身标准都覆盖完整，也可能在不同的窗口评分。单看日期*数量*相同也不够：序列模型会删去平坦特征模型保留的预热行，所以同一日的截面可能不同。第 7 节会按准确的 `(symbol, timestamp)` 键求三组预测的交集，在共享行上重新计算 IC，确保比较基于同一批记录。

# %%
prior_baselines = {}
baseline_hashes = {}
# `load_best_ic_per_family` 读取的指标目录没有版本沿革。`06_linear` 或 `07_gbm` 重新拟合后，被替代的一代仍在目录里，已有评分且记录完整，因此此处读回的模型族领先者可能其实是停用版本。这样，第 7 节便会把本网络与发布者已不再使用的基准进行比较。
#
# 要判断的是哪些标识属于已发布总体。`split_retired_members` 只问发布者是否已经淘汰某个标识，因而也会接纳从未进入任何总体的实验拟合、一次性运行，以及在笔记本首次声明总体之前写入的行。这些对象从未被显式停用，可能通过排除检查并超过正式领先者。`split_unpublished_members` 则会查询总体沿革，核对当前实际列出了哪些成员。
#
# 查询要覆盖完整清单。`load_model_ic` 默认只保留每个模型族和标签内覆盖率最高的行；已停用且覆盖窗口较短的旧版本会在划分前就被过滤掉，导致其哈希无法进入 `exclude_prediction_hashes`。`load_best_ic_per_family` 采用自己的覆盖标准时，仍可能将这条记录当成领先者返回。此处不加过滤地加载，才能获得完整的排除集。
#
# 排除记录必须发生在按模型族取最大值之前。若过滤最后返回的表，一旦该族 IC 最高的行恰好需要排除，整个族就会被去掉，因为有效的第二名已经不在表里了。第 7 节按名称查基准，因此不会自动顺延，而会直接报错。这里列明被排除的具体行，便于识别上游重新拟合造成的基准变化。
_candidates = load_model_ic(
    ["linear", "gbm"], case_studies=[CASE_STUDY_ID], require_full_coverage=False
)
_retired = split_unpublished_members(study, _candidates).retired
if not _retired.is_empty():
    # 显示文字：下列记录不属于任何当前总体，已在选取各模型族领先者前排除：
    print("Not listed by any current population, excluded before the family leaders are taken:")
    for _row in _retired.iter_rows(named=True):
        print(f"  {_row['family']}/{_row['config_name']}: {_row['prediction_hash']}")
_baselines = load_best_ic_per_family(
    ["linear", "gbm"],
    case_studies=[CASE_STUDY_ID],
    exclude_prediction_hashes=_retired["prediction_hash"].to_list(),
)
for row in _baselines.iter_rows(named=True):
    # 完整覆盖的线性领先者是一个 Ridge 配置；显式命名，以便下方能识别它。
    name = {"linear": "Ridge (Ch11)", "gbm": "GBM (Ch12)"}.get(row["family"])
    if name:
        prior_baselines[name] = row["ic_mean"]
        baseline_hashes[name] = row.get("prediction_hash")

if prior_baselines:
    for name, ic in prior_baselines.items():
        # 显示文字：`{name}`：IC 不可用
        print(f"  {name}: IC={ic:+.4f}" if ic is not None else f"  {name}: IC=n/a")
else:
    # 显示文字：未登记先前结果；请先运行 06_linear 和 07_gbm
    print("  No prior results registered - run 06_linear and 07_gbm first")

# %% [markdown]
# <a id="3-binding-the-declaration-to-the-data"></a>
#
# ## 3. 将声明与数据对应
#
# 菜单项只说明拟合哪个网络，并不指明当前有哪些特征列、前滚折边界在哪里、哪些基金—日期对同时具有特征和标签。对于序列模型，还要知道哪些行之前有完整且连续的历史窗口。**解析**请求就是逐项查明这些内容。
#
# 解析只读取输入，不做拟合，可以在占用 GPU 之前检查计划。应核对四项：
#
# - **同一标签的所有行均有一致的 `feature_count`、`eligible_entities` 和 `eligible_rows`。** 三者分别表示设计矩阵宽度、基金数量及待预测的基金—日期对数量。若某行不同，说明该配置在不同样本上评估，不能与相邻配置直接比较。
# - **`eligible_rows` 低于以平坦特征输入的模型族在同一标签上的数量。** 序列预测需要连续的回看窗口，新上市不久的基金或窗口中日历不连续的区段会被舍弃。因此即使标签相同，序列模型与表格模型也可能在不同样本上衡量。`full_coverage` 在本族内标记覆盖情况，[`13_model_analysis`](13_model_analysis.ipynb) 需要在跨族比较时处理这一点。
# - **各处的 `folds` 相同**，等于 [`05_evaluation`](05_evaluation.ipynb) 规定的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 绝不能包括末尾留出数据，否则说明留出期已参与某项选择。
#
# 每行还有 `training_hash`，即根据全部能改变结果的输入推导出的计算标识，包括设备与回看长度。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="10a_dl_nlinear",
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
# <a id="4-fitting-the-population"></a>
#
# ## 4. 拟合候选总体
#
# `run_model_population` 拟合所有已解析请求。对于每个请求，遍历各折、按预设轮次间隔保存检查点、在对应折的验证日期对各检查点评分，并将每个检查点作为独立预测集登记。该调用发布的是**总体**，即有名称且不可变的已生成预测集清单。[`14_backtest`](14_backtest.ipynb) 解析这份清单，无需自行构建查询。
#
# **计算标识由执行器统一构造。** 若笔记本为判断某配置是否已拟合而自行生成查询规格，就必须与执行器逐字段一致。执行器今后将某字段（例如设备）纳入标识时，这种一致性可能悄然失效：模型已经训练并用更完整的标识登记，笔记本却会把检查点报告为不完整。本篇不自行推导标识，因而不会使用冲突的定义。
#
# **第二次运行无需重新拟合。** 从输入推导标识后，登记库已有匹配记录和权重；下方 `reused` 统计直接从存储读取的项目数，可与实际 GPU 训练区分。
#
# `SUPERSEDES_POPULATION` 指明本次运行替代的总体哈希。此处为空，因为该名称是首次发布。如果未来在改变代码后重新拟合出不同成员集，登记库会在获知要停用哪个旧快照之前拒绝写入。

# %%
population_name = POPULATION_NAME or "etfs-nlinear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：`{len(execution.runs)}` 个配置：训练 `{len(execution.runs) - reused}` 个，读取 `{reused}` 个
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# <a id="5-what-came-out-and-which-checkpoints-are-comparable"></a>
#
# ## 5. 拟合结果与可供比较的检查点
#
# 每个训练轮检查点对应一行。**信息系数**按日计算：在每个验证日，按模型预测和随后实现的收益分别给基金排名，计算两种排名的相关性，再对验证期内的每日相关取平均。零表示没有关联。
#
# **每日 IC 应从 `prediction_metrics` 读取，而目录中的相邻列不能直接配对。** 研究目录并排列出 `ic_mean` 和 `ic_n_days`，但两者的统计口径不同。`ic_mean` 是各折的平均值，而 `ic_n_days` 统计的是 `ic_mean_daily` 背后的日期数，目录没有提供这个指标。把目录中的两者配在一起，就是为一个统计量报告了不对应的覆盖日期数。因此在目录纳入每日 IC 之前，先从其实际保存位置读出。
#
# `ic_n_days` 表示有多少验证日能计算有效相关，决定哪些行可比。若网络在某日对所有基金的预测几乎相同，缺少可排序的截面差异，该日就会退出平均值。这样，预测退化的检查点可能因只在较少且较容易的日期评分而显得更好。`full_coverage` 标记覆盖标签全部可用日期的检查点，只有这些才有选择资格。

# %%
_daily = pl.concat(
    [
        load_prediction_metrics(CASE_STUDY_ID, prediction_hash=prediction_hash).select(
            "prediction_hash", "ic_mean_daily", "ic_n_days"
        )
        for prediction_hash in execution.catalog_rows["prediction_hash"].to_list()
    ]
)
coverage = (
    execution.catalog_rows.select(
        "config_name", "label", "complete", "checkpoint_value", "n_folds", "prediction_hash"
    )
    .join(_daily, on="prediction_hash", how="inner")
    .join(
        plan.select("config_name", "label", pl.col("eligible_dates").alias("expected_days")),
        on=["config_name", "label"],
        how="left",
    )
    # 以解析后资格清单中该配置应评分的日期为准，不能只与自身网格中覆盖最好的一项比较。如果所有检查点都丢失同样的日期，连最高覆盖数都不足，用它作为完整覆盖会把截短的结果误报为完整。
    .with_columns((pl.col("ic_n_days") == pl.col("expected_days")).alias("full_coverage"))
    .sort("label", "checkpoint_value")
)
if coverage.is_empty():
    raise RuntimeError(f"no registered checkpoints for {CASE_STUDY_ID}")
if not coverage["complete"].all():
    raise RuntimeError("an incomplete checkpoint is registered; the population cannot be read")

# 对本轮拟合的所有标签都要核查覆盖率，因为总体横跨这些标签，下面的单元要重新发布总体。本节表格只展示主标签部分。
checkpoints = coverage.filter(pl.col("label") == PRIMARY_LABEL)
if checkpoints.is_empty():
    raise RuntimeError(f"no registered checkpoints for {CASE_STUDY_ID}/{PRIMARY_LABEL}")

# %% [markdown]
# 每个完整覆盖的检查点都发布为候选，此处不择优。扫描验证 IC 最高的时点，类似序列模型的提前停止，这里仅将其作为诊断，用于说明信号在哪一轮达到峰值，并作为下方学习曲线与分折表的参照。正式流程不会按 IC 排名；评估阶段在此处发布的完整网格中按验证期回测夏普比率选配置。全程未触及留出期。

# %% tags=["results"]
eligible = checkpoints.filter("full_coverage")
if eligible.is_empty():
    _short = checkpoints.select("checkpoint_value", "ic_n_days", "expected_days")
    raise RuntimeError(
        "no checkpoint scored on every date its resolved eligibility declares, so there is "
        f"nothing to publish as a full-coverage candidate:\n{_short}"
    )
peak_row = eligible.sort("ic_mean_daily", descending=True).row(0, named=True)
PEAK_EPOCH = int(peak_row["checkpoint_value"])
PEAK_IC = float(peak_row["ic_mean_daily"])
CONFIG_NAME = peak_row["config_name"]
PEAK_PHASH = peak_row["prediction_hash"]
FULL_DAYS = float(peak_row["ic_n_days"])
PUBLISHED_CHECKPOINTS = int(eligible.height)
partial_epochs = (
    checkpoints.filter(~pl.col("full_coverage"))["checkpoint_value"].cast(pl.Int64).to_list()
)

# 显示文字：配置：`{CONFIG_NAME}`；完整覆盖的验证日数 = `{int(FULL_DAYS)}`
print(f"Config: {CONFIG_NAME}   full-coverage validation days = {int(FULL_DAYS)}")
print(checkpoints.select("checkpoint_value", "ic_mean_daily", "ic_n_days", "full_coverage"))
# 显示文字：已发布为候选：`{PUBLISHED_CHECKPOINTS}` 个完整覆盖的检查点
print(f"\nPublished as candidates: {PUBLISHED_CHECKPOINTS} full-coverage checkpoints")
# 显示文字：最高验证 IC：第 `{PEAK_EPOCH}` 轮（IC=`{PEAK_IC:+.4f}`）
print(f"Highest validation IC: epoch {PEAK_EPOCH} (IC={PEAK_IC:+.4f})")
if partial_epochs:
    # 显示文字：因覆盖不全而在选择前排除：第 `{partial_epochs}` 轮
    print(f"Excluded before selection, partial coverage: epochs {partial_epochs}")

# %% [markdown]
# **将发布的总体缩小为覆盖了应有日期的成员。** 总体在首次拟合前就已声明，因此会包含原计划的全部检查点，包括事后发现实际评分日期少于自身资格清单的检查点。只有拟合后才知道覆盖率，而 [`14_backtest`](14_backtest.ipynb) 会扫描当前总体中的所有成员。若仍保留覆盖不全的检查点，在困难日期无法评分、因此显得分数更好的退化模型也会进入验证期夏普比率筛选。用原名重新发布完整覆盖的子集，取代预先声明的那一代，使移除了哪些候选及其原因反映在版本沿革中。
#
# 若所有检查点均覆盖各自应有的日期，成员清单就没有改变；登记库返回已发布快照，不写第二代。本例即如此，重跑不会增加新的沿革记录。

# %%
_full_coverage = set(coverage.filter("full_coverage")["prediction_hash"].to_list())
_declared = tuple(population.members)
_selectable = [member for member in _declared if member in _full_coverage]
if not _selectable:
    raise RuntimeError("no checkpoint covered its dates; there is nothing to publish")
if len(_selectable) != len(_declared):
    population = OfficialPopulation.create(
        study,
        name=population.name,
        member_kind="prediction",
        members=_selectable,
        supersedes=population.hash,
    )
# 显示文字：总体 `{population.name}`：声明的 `{len(_declared)}` 组预测中，`{len(_selectable)}` 组可供选择
print(
    f"population {population.name}: {len(_selectable)} of {len(_declared)} declared prediction "
    "sets are selectable"
)

# %% [markdown]
# **核对菜单声明与登记系统实际内容。** 这项检查要在拟合后进行，原因有二。本笔记本自身也是一个条目，若在第 4 节之前检查，就会在正在拟合 NLinear 的这次运行中将它报告为从未拟合。其次，`training_runs` 中有一行并不代表配置已经拟合：中断运行也会留下行，只针对一个标签的精简运行也无法说明其他标签。对于菜单中声明的每个“配置、标签”组合，须有相应预测集已经登记，并被当前生效的总体列为成员，才算拟合。这与 [`14_backtest`](14_backtest.ipynb) 的扫描标准相同。

# %%
_menu_pairs = set(
    load_model_configs(study, "deep_learning").select("config_name", "label").unique().iter_rows()
)
_registered = load_model_ic(
    ["deep_learning"], case_studies=[CASE_STUDY_ID], require_full_coverage=False
)
_in_force, _in_force_notes = prediction_members_in_force(study)
if _in_force is not None:
    _registered = _registered.filter(pl.col("prediction_hash").is_in(list(_in_force)))
for _note in _in_force_notes:
    print(f"  note: {_note}")
_fitted_pairs = set(_registered.select("config_name", "label").unique().iter_rows())
_unfitted = sorted(_menu_pairs - _fitted_pairs)
# 显示文字：deep_learning 菜单：`{len(_menu_pairs)}` 个配置与标签的组合
print(f"deep_learning menu: {len(_menu_pairs)} configuration-label pairs")
# 显示文字：已在本登记库发布并评分：`{len(_menu_pairs & _fitted_pairs)}`
print(f"published and scored in this registry: {len(_menu_pairs & _fitted_pairs)}")
# 显示文字：已声明但从未拟合：
print(
    "declared and never fitted: "
    + (", ".join(f"{config}/{label}" for config, label in _unfitted) or "none")
)

# %% [markdown]
# <a id="6-the-learning-curve"></a>
#
# ## 6. 学习曲线
#
# 查看各训练轮检查点的验证 IC。琥珀色代表峰值，铜色代表因覆盖不全而未发布的检查点。曲线先升后降，表示模型先学习、随后开始对验证折过拟合；若曲线平坦，说明训练轮数并非主要制约因素。

# %%
_epochs = checkpoints["checkpoint_value"].cast(pl.Int64).to_list()
_ics = checkpoints["ic_mean_daily"].to_list()
_days = checkpoints["ic_n_days"].to_list()
_colors = [
    COLORS["amber"]
    if epoch == PEAK_EPOCH
    else (COLORS["copper"] if epoch in partial_epochs else COLORS["blue"])
    for epoch in _epochs
]
fig_lc = go.Figure(
    go.Scatter(
        x=_epochs,
        y=_ics,
        mode="lines+markers+text",
        line=dict(color=COLORS["silver_muted"], width=1.5),
        marker=dict(
            color=_colors,
            size=[16 if epoch == PEAK_EPOCH else 11 for epoch in _epochs],
            line=dict(color="white", width=1),
        ),
        text=[
            f"{days:.0f}d" if epoch == PEAK_EPOCH or days < FULL_DAYS else ""
            for epoch, days in zip(_epochs, _days, strict=True)
        ],
        textposition="top center",
        showlegend=False,
    )
)
fig_lc.add_vline(x=PEAK_EPOCH, line=dict(color=COLORS["amber"], width=1, dash="dot"))
# 显示文字：各检查点的验证 IC；第 `{PEAK_EPOCH}` 轮达峰
# 显示文字：，已排除覆盖不全的训练轮 `{partial_epochs}`
fig_lc.update_layout(
    title=(
        f"Validation IC by checkpoint; peak at epoch {PEAK_EPOCH}"
        + (f", partial epochs {partial_epochs} excluded" if partial_epochs else "")
    ),
    height=500,
    width=1000,
    margin=dict(t=70),
    title_font=dict(size=15),
)
# 显示文字：训练轮次（检查点）
fig_lc.update_xaxes(title_text="Training epoch (checkpoint)")
# 显示文字：平均截面 IC（验证期）
fig_lc.update_yaxes(title_text="Mean cross-sectional IC (validation)")
fig_lc.show()

# %% [markdown]
# <a id="7-against-the-flat-feature-baselines"></a>
#
# ## 7. 与平坦特征基准比较
#
# 将峰值检查点与领先的线性和梯度提升模型相比。本篇就是要衡量：将历史数据作为序列读取，比把相同历史排成特征列交给模型，能增加多少价值？
#
# 各模型族保存的 IC 使用各自的样本。序列资格筛掉了平坦特征模型会保留的预热行，因此即使同一日，截面也可能不同，匹配日期数还不够。这里按准确的 `(symbol, timestamp)` 键取三组预测的交集，并仅用三者共享的行重算每日秩 IC。它比各原始样本小，却是三者能直接比较的共同样本。

# %%
_missing = [name for name, phash in baseline_hashes.items() if not phash]
if _missing:
    raise RuntimeError(
        f"no prediction_hash registered for {_missing}, so their rows cannot be intersected "
        "with this notebook's; re-run the stage that published them"
    )

_frames = {
    name: load_predictions(CASE_STUDY_ID, prediction_hash=phash)
    for name, phash in baseline_hashes.items()
}
_frames[f"NLinear ({CONFIG_NAME})"] = load_predictions(CASE_STUDY_ID, prediction_hash=PEAK_PHASH)
_empty = [name for name, frame in _frames.items() if frame.is_empty()]
if _empty:
    raise RuntimeError(f"no prediction rows on disk for {_empty}; the comparison cannot be made")

COMMON_IC, COMMON_DAYS, COMMON_ROWS = common_sample_daily_ic(_frames)
if not COMMON_IC:
    raise RuntimeError(
        "the three prediction sets share no (symbol, timestamp) rows, so there is no sample "
        "on which they can be compared"
    )
# 显示文字：共同样本：`{COMMON_DAYS:,}` 个日期共有 `{COMMON_ROWS:,}` 行
print(f"Common sample: {COMMON_ROWS:,} rows on {COMMON_DAYS:,} dates")
for _name, _ic in COMMON_IC.items():
    # 显示文字：`{_name}`：共享行上的 IC=`{_ic:+.4f}`
    print(f"  {_name}: IC={_ic:+.4f} on the shared rows")

# 按固定次序绘制，但只绘制总体实际包含的成员。精简运行（例如冒烟测试配置，或仅拟合某一个模型族）不会发布线性或 GBM 领先者。写死标签清单，会让仅用于展示的单元抛出 KeyError，而无法针对实际存在的模型比较。
_SELF = f"NLinear ({CONFIG_NAME})"
_labels = [name for name in ["Ridge (Ch11)", "GBM (Ch12)", _SELF] if name in COMMON_IC]
_missing = [name for name in ["Ridge (Ch11)", "GBM (Ch12)"] if name not in COMMON_IC]
if _missing:
    # 显示文字：本总体内没有 `{' or '.join(_missing)}` 基准，因此图中仅比较 3 个模型族中的 `{len(_labels)}` 个。跨章节比较需要正式运行结果。
    print(
        f"No {' or '.join(_missing)} baseline in this population, so the chart compares "
        f"{len(_labels)} of 3 families. The cross-chapter comparison needs a canonical run."
    )
_vals = [COMMON_IC[name] for name in _labels]
fig_cmp = go.Figure(
    go.Bar(
        x=_labels,
        y=_vals,
        marker=dict(
            color=[
                {"Ridge (Ch11)": COLORS["slate"], "GBM (Ch12)": COLORS["copper"]}.get(
                    name, COLORS["blue"]
                )
                for name in _labels
            ],
            # 琥珀色外框标记本篇自身模型，即使移除缺失的模型族后位置有变，也会标记正确。
            line=dict(color=COLORS["amber"], width=[3 if n == _SELF else 0 for n in _labels]),
        ),
        text=[f"{value:+.4f}" for value in _vals],
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    )
)
# 显示文字：在相同验证日期衡量的各模型族峰值检查点 IC
fig_cmp.update_layout(
    title="Peak-checkpoint IC by family, measured on the same validation dates",
    height=500,
    width=1000,
    margin=dict(t=70),
    title_font=dict(size=15),
)
# 显示文字：模型（各模型族的验证领先者）
fig_cmp.update_xaxes(title_text="Model (validation leader per family)")
# 显示文字：峰值检查点截面 IC（验证期）
fig_cmp.update_yaxes(title_text="Peak-checkpoint cross-sectional IC (validation)")
fig_cmp.show()

# %% [markdown]
# <a id="8-is-the-average-stable-across-time"></a>
#
# ## 8. 平均结果在时间上稳定吗？
#
# 上述汇总 IC 将所有折的验证日期合并后取平均，整体均值即使为正，某些区段仍可能不为正。下面按折重新划分同一组观测，可区分优势虽弱但较稳定的模型，与均值由一折支撑的模型。两项统计量的权重不同：各折对汇总均值贡献的日期数不同，故下方各折 IC 的简单平均不等于上方数字。

# %% tags=["results"]
folds = (
    Result.open(study, PEAK_PHASH, include_preview=EXECUTION_TIER == "preview")
    .folds()
    .select("fold_id", "ic", "n_entities")
    .sort("fold_id")
)
# 显示文字：分折验证 IC（`{CONFIG_NAME}`，第 `{PEAK_EPOCH}` 轮）：
print(f"Per-fold validation IC ({CONFIG_NAME} @ epoch {PEAK_EPOCH}):")
print(folds)
NEGATIVE_FOLDS = int(folds.filter(pl.col("ic") < 0).height)
# 显示文字：IC 为负的折数：`{folds.height}` 折中有 `{NEGATIVE_FOLDS}` 折
print(f"\n  Folds with negative IC: {NEGATIVE_FOLDS} of {folds.height}")
print(f"  Peak-IC prediction_hash: {PEAK_PHASH}")

# %% [markdown]
# <a id="9-what-to-notice"></a>
#
# ## 9. 解读结果时要注意什么

# %%
_coverage_text = (
    f"All {checkpoints.height} checkpoints cover {FULL_DAYS:.0f} validation dates."
    if not partial_epochs
    else f"Checkpoints at epochs {partial_epochs} were not published, on partial coverage."
)
# 正文中的基准名称与图表标签一样，都从实际总体读取；否则，若某次运行未拟合被点名的模型，写死的文字便会悄然失实。
_present = [
    f"{name.split(' (')[0]} **{COMMON_IC[name]:+.3f}**" for name in _labels if name != _SELF
]
_baseline_clause = (
    "against " + " and ".join(_present)
    if _present
    else "with no flat-feature baseline in this population to compare against"
)

display(
    Markdown(
        f"""
- **The simplest sequence model is measured against the flat-feature families on rows all three
  actually share** - {COMMON_ROWS:,} of them across {COMMON_DAYS:,} dates, intersected on
  `(symbol, timestamp)` and recomputed rather than assumed comparable. On that common sample the
  peak checkpoint scores **{COMMON_IC[_SELF]:+.3f}**, {_baseline_clause}. Its own
  mean daily IC over the whole validation sample is **{PEAK_IC:+.3f}** at epoch
  **{PEAK_EPOCH}**.
- **Coverage is comparable across the checkpoint choice.** {_coverage_text} The guard stays
  necessary either way: a collapsed checkpoint scores on fewer dates and can look better for it.
- **The average is not the whole story.** The peak checkpoint is negative in
  **{NEGATIVE_FOLDS} of {folds.height}** validation folds. The holdout is not read here; it is
  evaluated once, after the development-stage selection is fixed.

**Next**: [`11_latent_factors`](11_latent_factors.ipynb) tests whether explicit factor
  structure organizes the cross-section more effectively.
**Book**: Chapter 13, Section 13.8 (Case Study Results).
"""
    )
)
