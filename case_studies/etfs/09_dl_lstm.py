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
# <a id="lstm-for-etf-cross-asset-momentum"></a>
#
# # 用 LSTM 研究 ETF 跨资产动量
#
# 前面各阶段已经向每种模型提供了人工构造的回看特征。LSTM 要考察的是，学习得到的时序状态能否在这些特征之外提供额外信息。它把每只基金的特征历史作为一条序列读取，而不是将其视为一行数据。如果观测的*先后顺序*包含扁平特征向量无法表达的结构，这类模型就应当能发现它。
#
# **学习目标**
# - 声明序列模型候选总体，并在开始拟合前对照数据解析这项声明。
# - 不查看留出期数据，在验证折上调优训练轮检查点。只考虑覆盖完整的检查点，排除在部分折上预测退化的检查点。
# - 在相同截面上，将结果与验证表现最好的线性模型和梯度提升模型比较。
#
# **书中对应内容**：第 13 章第 13.8 节（案例研究结果）。
#
# **准备工作**：[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 拟合了本篇用作比较基准的候选总体。

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 序列模型总体。
"""Fit the declared ETF sequence population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from case_studies.research import (
    Result,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
    primary_label,
    resolved_model_plan,
    run_model_population,
    split_retired_members,
)
from case_studies.utils.analytics import load_best_ic_per_family, load_model_ic
from case_studies.utils.model_analysis import common_sample_daily_ic, load_predictions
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
SUPERSEDES_POPULATION: str = "live"
DEVICE: str = ""

# %%
study = open_study(
    CASE_STUDY_ID,
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="09_dl_lstm",
)
PRIMARY_LABEL = primary_label(study)

# %% [markdown]
# <a id="1-which-models-and-on-what"></a>
#
# ## 1. 哪些模型，用什么数据
#
# 本案例的训练菜单声明了整个 `deep_learning` 模型族。本篇拟合其中的循环网络，[`10_dl_tsmixer`](10_dl_tsmixer.ipynb) 拟合混合器。之所以分开，是因为运行后端不同，并非出于建模需要。
#
# **菜单还声明了第三种架构 `nlinear`，但当时没有笔记本拟合它。** 这里保留其未拟合状态，因为在迁移提交中直接添加拟合会扩大已发布总体，而且“声明却从未拟合”本身是一项发现。因此本次运行为自己的总体命名，不占用整个模型族的名称。

# %%
SEQUENCE_CONFIGS = ("lstm_h64",)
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
# 完整覆盖是在模型族内判断的。如果某族最完整的运行也中途失败，它就会因自身覆盖标准偏低而仍然产生“完整覆盖”的领先者。因此两个族可能在不同窗口评分，同时按各自标准都算完整。日期*数目*相同也不够：序列模型会舍去平坦特征模型保留的预热行，使同一日的截面可能不同。第 7 节将按确切的 `(symbol, timestamp)` 键取三组预测的交集，在共享行上重新计算 IC。

# %%
prior_baselines = {}
baseline_days = {}
baseline_hashes = {}
# `load_best_ic_per_family` 读取的指标目录没有版本沿革。`06_linear` 或 `07_gbm` 重新拟合后，被替代的版本仍有完整记录及评分。此处读回的模型族领先者可能已经停用，导致第 7 节将本网络与发布者已不再使用的基准比较。`split_retired_members` 则直接查询总体沿革。
#
# 在各模型族取最大值前先排除停用记录。若在返回的表上后过滤，名次最高的一行一旦被停用，整个模型族就会消失，因为有效的第二名已未被保留。第 7 节会按名称查找基准，这种情况只会报错，无法顺延。此处逐项列出停用行，便于识别上游重新拟合导致的基准变化。
_candidates = load_model_ic(["linear", "gbm"], case_studies=[CASE_STUDY_ID])
_retired = split_retired_members(study, _candidates).retired
if not _retired.is_empty():
    # 显示文字：下列记录被其发布者停用，已在选取各模型族领先者前排除：
    print("Retired by their publisher, excluded before the family leaders are taken:")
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
        baseline_days[name] = row["ic_n_days"]
        baseline_hashes[name] = row.get("prediction_hash")

if prior_baselines:
    for name, ic in prior_baselines.items():
        days = baseline_days[name]
        scored = f" over {days:.0f} validation dates" if days is not None else ""
        # 显示文字：`{name}`：IC 不可用
        print(f"  {name}: IC={ic:+.4f}{scored}" if ic is not None else f"  {name}: IC=n/a")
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
# `SUPERSEDES_POPULATION` 指明本次运行替代的总体快照。名称若曾发布，登记库会要求先指定旧快照才允许写入。下方声明停用的一代拟合结果来自执行器仍以源文件哈希作为自身标识的时期，后来才改为声明明确版本。
#
# 哈希写在已提交源码中，因此不适用于读者本机：`run_log/` 已被 Git 忽略，全新克隆也没有可保存这个哈希的 `official_populations` 表。`population_supersedes` 在当前登记库中核验这一声明，无记录可停用时就不传入，因此同一个已提交的值既适用于作者重新拟合，也适用于读者首次运行。

# %%
population_name = POPULATION_NAME or "etfs-lstm-validation-v1"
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
checkpoints = (
    execution.catalog_rows.select(
        "config_name", "label", "complete", "checkpoint_value", "n_folds", "prediction_hash"
    )
    .join(_daily, on="prediction_hash", how="inner")
    .filter(pl.col("label") == PRIMARY_LABEL)
    .join(
        plan.filter(pl.col("label") == PRIMARY_LABEL).select(
            "config_name", pl.col("eligible_dates").alias("expected_days")
        ),
        on="config_name",
        how="left",
    )
    # 以解析后资格清单中该配置应评分的日期为准，不能只与自身网格中覆盖最好的一项比较。如果所有检查点都丢失同样的日期，连最高覆盖数都不足，用它作为完整覆盖会把截短的结果误报为完整。
    .with_columns((pl.col("ic_n_days") == pl.col("expected_days")).alias("full_coverage"))
    .sort("checkpoint_value")
)
if checkpoints.is_empty():
    raise RuntimeError(f"no registered checkpoints for {CASE_STUDY_ID}/{PRIMARY_LABEL}")
if not checkpoints["complete"].all():
    raise RuntimeError("an incomplete checkpoint is registered; the population cannot be read")

# %% [markdown]
# 所有完整覆盖的检查点都会发布为候选，本篇不作最终选择。在网格中找验证 IC 的最高点，相当于序列模型的提前停止，此处只作为诊断，标出信号在哪一轮达峰，并作为下方学习曲线与分折表的参照。流程中没有任何环节按 IC 排名；评估阶段从本篇发布的完整网格中按验证期回测夏普比率作选择。此处未触及留出期。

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
    # 显示文字：未发布，覆盖不完整：第 `{partial_epochs}` 轮
    print(f"Not published, partial coverage: epochs {partial_epochs}")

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
# 显示文字：，覆盖不全的训练轮 `{partial_epochs}` 未发布
fig_lc.update_layout(
    title=(
        f"Validation IC by checkpoint; peak at epoch {PEAK_EPOCH}"
        + (f", partial epochs {partial_epochs} not published" if partial_epochs else "")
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
# 只有三个数字描述相同记录，这一比较才有意义，第 2 节已解释为何不能预设这一点。匹配日期数还不够：序列模型会舍去平坦特征模型保留的预热行，因此同一天各模型族的截面可能不同，而各族保存的 IC 又是基于各自样本的。
#
# 所以图中不会直接绘制已保存的数字。按准确的 `(symbol, timestamp)` 键求三组预测的交集，仅在三者共享的行上重算每日秩 IC。这一共同样本比各族自己的样本更小，但只有以此为依据，才能构成一次直接比较。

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
_frames[f"LSTM ({CONFIG_NAME})"] = load_predictions(CASE_STUDY_ID, prediction_hash=PEAK_PHASH)
_empty = [name for name, frame in _frames.items() if frame.is_empty()]
if _empty:
    raise RuntimeError(f"no prediction rows on disk for {_empty}; the comparison cannot be made")

COMMON_IC, COMMON_DAYS, COMMON_ROWS = common_sample_daily_ic(_frames)
if not COMMON_IC:
    raise RuntimeError(
        "the three prediction sets share no (symbol, timestamp) rows, so there is no sample "
        "on which they can be compared"
    )
# 显示文字：共同样本：`{COMMON_DAYS:,}` 个日期共有 `{COMMON_ROWS:,}` 行（各模型族自身的完整覆盖数为 `{FULL_DAYS:.0f}`）
print(
    f"Common sample: {COMMON_ROWS:,} rows on {COMMON_DAYS:,} dates "
    f"(each family's own full-coverage count was {FULL_DAYS:.0f})"
)
for _name, _ic in COMMON_IC.items():
    # 显示文字：`{_name}`：共享行上的 IC=`{_ic:+.4f}`
    print(f"  {_name}: IC={_ic:+.4f} on the shared rows")

_labels = ["Ridge (Ch11)", "GBM (Ch12)", f"LSTM ({CONFIG_NAME})"]
_vals = [COMMON_IC[name] for name in _labels]
fig_cmp = go.Figure(
    go.Bar(
        x=_labels,
        y=_vals,
        marker=dict(
            color=[COLORS["slate"], COLORS["copper"], COLORS["blue"]],
            line=dict(color=COLORS["amber"], width=[0, 0, 3]),
        ),
        text=[f"{value:+.4f}" for value in _vals],
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    )
)
# 显示文字：三个模型族在共同的 `{COMMON_ROWS:,}` 行、`{COMMON_DAYS:,}` 个日期上的每日 IC
fig_cmp.update_layout(
    title=f"Daily IC on {COMMON_ROWS:,} rows ({COMMON_DAYS:,} dates) all three families share",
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
# 报告的 IC 是各折 IC 的平均值。即使大多数折的 IC 都不为正，均值仍可能为正。逐折查看结果，才能区分两种情形：模型具有微弱但稳定的优势，或是均值仅靠其中一折支撑。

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
display(
    Markdown(
        f"""
- **The sequence model is measured against the flat-feature families on rows all three
  actually share** - {COMMON_ROWS:,} of them across {COMMON_DAYS:,} dates, intersected on
  `(symbol, timestamp)` and recomputed rather than assumed comparable. On that common sample the
  peak checkpoint scores **{COMMON_IC[f"LSTM ({CONFIG_NAME})"]:+.3f}**, against Ridge
  **{COMMON_IC["Ridge (Ch11)"]:+.3f}** and GBM **{COMMON_IC["GBM (Ch12)"]:+.3f}**. Its own
  full-sample IC is **{PEAK_IC:+.3f}** at epoch **{PEAK_EPOCH}**; the two differ because they
  are different samples.
- **Nothing here is chosen.** All **{PUBLISHED_CHECKPOINTS}** full-coverage checkpoints are
  published as candidates; the peak above is a diagnostic that says where training stopped
  helping. Selection happens in the evaluation stage, on validation backtest Sharpe.
- **Coverage is comparable across the checkpoint grid.** {_coverage_text} The guard stays
  necessary either way: a collapsed checkpoint scores on fewer dates and can look better for it.
- **The average is not the whole story.** The peak checkpoint is negative in
  **{NEGATIVE_FOLDS} of {folds.height}** validation folds. The holdout is not read here; it is
  evaluated once, after the development-stage selection is fixed.

**Next**: [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) fits the other sequence architecture.
**Book**: Chapter 13, Section 13.8 (Case Study Results).
"""
    )
)
