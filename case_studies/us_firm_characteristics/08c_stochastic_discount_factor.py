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
# <a id="firm-characteristics-pricing-the-cross-section-instead-of-forecasting-it"></a>
#
# # 公司特征：为横截面定价，而非直接预测收益
#
# [`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 采用相同的两阶段结构，先估计因子表示，再应用它。**随机折现因子**（SDF）模型没有这种拆分。它根据无套利条件学习一组权重，每个公司–月份对应一个权重，使由横截面资产构成的组合能为其他所有资产正确定价。训练以无套利为依据，并不直接优化预测，因此也没有因子收益历史可交给第二阶段。
#
# 模型要尽量满足的条件是，每种资产的收益经 SDF 折现后，其期望值应为零。展开写就是一组矩条件。模型分阶段拟合三个部分。无条件阶段确定不随状态变化的 SDF 权重，条件阶段允许权重随各公司的特征和市场状态变化，矩网络则寻找当前 SDF 定价误差最大的测试资产。正是这项搜索使拟合成为对抗式优化，区别于普通最小二乘问题。
#
# **预测是定价的副产物，这正是将本笔记本与前两本对照阅读的重点。** 一家公司的预测收益，是拟合后的定价对象所隐含的应得收益。训练并未直接要求模型预测准确。因此定价良好与排序较差可以同时出现。下面的 IC 衡量排序表现，训练目标优化的是定价表现。
#
# **在这个模型族中，只有本模型引入了宏观信息。** `config/setup.yaml` 在 `modeling.latent_factors.macro_series` 下声明了十一条不经修订的日频利率与波动率序列，可用时间滞后一天。只允许使用不经修订的序列，因为决策日无法看到事后定稿的季度数值。滞后一天则能防止在某次收盘时作出的预测使用该次收盘才观测到的数据。
#
# **学习目标**
#
# - 区分定价目标与预测目标，说明两者各自优化什么。
# - 读懂检查点结果，理解其中的轮次编号如何跨训练阶段累计。
# - 理解为何宏观输入必须在相应历史时点可得，以及为何这属于数据决策，而非建模偏好。
#
# **书中对应内容：** 第 14 章第 14.7 节（随机折现因子与监督自编码器模型）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`08_latent_factors`](08_latent_factors.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb)。最后一本介绍了本模型所舍弃的两阶段结构。
#
# **写入内容：** 每个标签对应一次训练运行，每个标签与训练轮次检查点的组合对应一套完整的验证预测。写入位置包括数据库 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 两个目录，结果归入以本模型命名的候选集合。这个模型族分布在四本笔记本中，每本各自发布一个集合。[`11_backtest`](11_backtest.ipynb) 读取这些集合，依据验证期回测夏普比率进行选择。**选择在回测环节进行**，检查点也是选择的一部分。

# %%
# 中文说明
# 拟合已声明的公司特征随机折现因子候选集合。
"""Fit the declared firm-characteristics stochastic discount-factor population."""

import plotly.graph_objects as go
import polars as pl
import yaml

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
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
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""
# 拟合设备。留空表示使用 config/setup.yaml 声明的设备。
DEVICE: str = ""

MODEL_NAME = "sdf"

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置如何规定
#
# 凡训练菜单声明 `latent_factors:` 的标签均进行拟合，此处三者全部符合：`fwd_ret_1m`、`fwd_ret_1m_win`（同一收益按各月横截面的尾部缩尾）和 `fwd_class_1m`（将收益转换为类别）。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sdf/sdf.yaml` 分阶段声明训练轮次预算，由此构成检查点集合。无条件阶段先执行 `n_epochs_unc` 轮，接着条件阶段执行 `n_epochs_cond` 轮，因此检查点编号**跨阶段累计**。第一个是无条件阶段结束，此后各点均是这一轮次加上条件阶段内的某个轮次。若把检查点直接当作单一阶段内的轮次，会误读它们的相对位置。
#
# `checkpoint_epochs` 明列要保存的各个轮次。两个阶段长短不同，若用统一间隔，落点会有所不同。`config/setup.yaml` 中的 `model_kwargs.sdf` 针对本案例进一步缩减该清单。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 限定拟合范围。缩减范围后，运行所声明的成员集合也就与正式候选集合不同。候选集合一经写入便不可变，因此这类运行必须使用自己的名称发布。否则，在新工作区中，不完整的快照会登记在正式名称下。如果完整集合已经存在，登记库就会拒绝此次登记。
#
# 比较时应以本模型自己声明的那些记录为准。整个 `latent_factors` 模型族分布在四本笔记本中，每本发布一个模型，因此完整目录的记录数是本笔记本发布量的四倍。若以完整目录为基准，每次正式运行都会被误报为缩减运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# 设备也是可能使运行脱离所声明候选集合的因素。GPU 和 CPU 的加法累积顺序不同，同一网络可能得到不同权重，因此二者属于不同计算，获得不同标识。`config/setup.yaml` 在 `modeling.latent_factors` 下声明该族正式发布的设备；机器缺少设备时运行器会拒绝运行。没有 NVIDIA 显卡的读者可传入 `DEVICE="cpu"`，并指定自己的 `POPULATION_NAME`。

# %%
setup = yaml.safe_load(
    (get_case_study_dir("us_firm_characteristics") / "config" / "setup.yaml").read_text()
)
PUBLISHED_DEVICE = str(setup["modeling"]["latent_factors"]["device"])
device = DEVICE or PUBLISHED_DEVICE

if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r} rather than the declared {PUBLISHED_DEVICE!r}, so "
        "it cannot publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 规划阶段读取标签与特征文件，加载所声明的宏观序列并作滞后处理，根据 `config/setup.yaml` 中的向前滚动参数计算各折边界，确定每次拟合必须预测的具体数据行，并推导所有训练与预测标识。整个过程无需拟合模型。需要检查四点：
#
# - **各行的 `feature_count` 和 `eligible_rows` 应一致。** 如果某行不同，说明该行标签使用的样本与相邻标签不同。
# - **各行的 `folds` 应相同**，且等于 [`04_evaluation`](04_evaluation.ipynb) 确定的向前滚动划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本的范围**，留作样本尾段的 2016 年数据应完全不可见。
# - **`checkpoints` 表示每个标签将为多少个训练状态发布预测**，这些状态对应上文所述的跨阶段累计轮次。
#
# 宏观面板不计入 `feature_count`。它在条件阶段提供 SDF 权重可以依赖的状态，不属于各公司自身的特征。训练标识中记录了宏观面板的数据摘要，因此使用不同版本的数据就对应不同的计算。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="08c_stochastic_discount_factor",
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
# 规划也能让读者发现集合不完整。若拟合的标签比菜单声明的少，或发布的检查点少于配置声明，即便仍能打印 IC 表、登记已有行，表格本身也不会自动报告缺口。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded stochastic discount-factor menu; "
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
# 1. 取本折训练窗口内的公司–月份观测，以及当月或此前可得的宏观观测；
# 2. 拟合无条件阶段，训练不随状态变化的 SDF 权重，使折现收益的定价矩为零；
# 3. 在此基础上拟合条件阶段，让权重依赖公司特征与宏观状态，交替训练矩网络，寻找当前 SDF 定价最差的组合；
# 4. 在每个已声明检查点保存拟合状态，并由各状态推导验证集各公司–月份的隐含收益。
#
# 第 4 步使一次拟合产生多个结果。各折的预测按检查点分别拼成覆盖整个验证期的序列，每一条以自己的标识登记成独立的预测集。这里不作选择。
#
# **本笔记本传入计划，而非已解析的请求；对这个模型族，这影响规划表能展示的内容，但不会改变拟合顺序。** 线性、提升树和 TabM 的适配器分别提供批量运行器，可为多组配置共用折集合；潜在因子适配器没有此功能，因此无论走哪条路径，都逐个请求拟合。本例本就没有可跨请求共享的折数据：只为一个模型拟合三个标签，各标签使用的行不同。传入计划的代价是不能展示需要资格键本身的 `eligible_entities`；上面的 `eligible_rows` 会随股票池变动，因此仍能完成该列原本用于执行的检查。
#
# **该调用发布的是候选集合**，即一份有名称、不可变的预测集清单，
# 在首次拟合前写明。随后要求所有成员均存在且完整，这样下游比较的范围才能确定。

# %%
population_name = POPULATION_NAME or f"us_firm_characteristics-{MODEL_NAME}-validation-v1"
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

# 显示文字：已拟合或从登记库取回的配置数：`{len(execution.runs)}`
print(f"{len(execution.runs)} configurations, fitted or served from the registry")
# 显示文字：候选集合 `{population.name}`：`{len(population.members)}` 组预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不作改动地重跑本笔记本，只需花读取数据的时间。所有标识都会根据输入重新推导，登记库中已有匹配的行，运行器会直接返回已存结果，无需再次拟合。
#
# **上面没有列出折数，是因为结果中确实没有这项记录，并非漏报。** [`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 会打印实际拟合了多少折、从登记库复用了多少折，因为线性与 GBM 运行器在每条执行路径上都记录 `fitted_folds` 和 `reused_folds`。潜在因子运行器两个数都不记录。它返回的结果没有任何诊断信息，每次运行只有状态与训练哈希两个键。若在此打印两个零，就等于宣称每一折都来自缓存，而没有记录根本无法支持这个结论。
#
# [`07_tabular_dl`](07_tabular_dl.ipynb) 的情况介于两者之间，并会在运行时说明。其运行器在拟合时记录折数，从登记库取回整个配置的结果时则不记录。因此重跑时，它会报告有多少次运行记录了折数，以免在缺少数据时仍打印拟合折数与复用折数。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 发布的运行日志只读。要新增运行，请指定工作区打开本案例。工作区有自己的登记库和产物，读取的标签与特征相同。
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["sdf"])
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sdf-v1")
# ```
#
# 各阶段的训练预算和检查点清单位于 `case_studies/config/sdf/sdf.yaml`，本案例通过 `config/setup.yaml` 中的 `model_kwargs.sdf` 缩小其范围。宏观序列及其可用时间滞后也在该配置项旁声明。更改其中任一项都会改变配置标识，因此结果会登记为新的一行，旧行仍会保留。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每行对应一个标签与轮次检查点。`ic_mean` 是**信息系数**（IC）：在各验证月分别依据模型预测及后来实现的收益为公司排序，计算两组排名的相关性，再跨月份求平均。它测量排序能力，而这并非本模型的拟合目标。
#
# **以下所有计数与汇总均以 `(label, checkpoint_value)` 为键。** 只按检查点分组会混合不同目标；只按标签分组则失去检查点编号所包含的阶段结构。
#
# 核对发布目录时应参照拟合前规划的集合。若仅看目录自身的行数，即使漏了成员，也只会得到一张更短的表格。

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
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    pl.col("direction_label").alias("auc_scored_against"),
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "checkpoint_value"])

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial stochastic discount-factor checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every checkpoint must name the cumulative epoch it was taken at")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若已拟合主标签，则首先列出；若缩减运行中没有主标签，则按实际拟合的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，覆盖 `{len(panel_labels)}` 个标签
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
# 显示文字：每个标签有 `{catalog.n_unique('checkpoint_value')}` 个检查点
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select(
    "label",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="the-ranking-across-the-two-training-phases"></a>
#
# ### 横跨两个训练阶段的排名表现
#
# 每条线给出一个标签的样本外 IC 如何随累计轮次变化。最左点是无条件阶段结束时，向右各点来自条件阶段的继续拟合。图中标注此边界，因为只有在这里变化的是模型结构，其他位置只是多训练了几轮。
#
# 图中纵轴是排名指标，模型目标却是定价，因此图形无法表明定价是否改善。若过了阶段边界后曲线下降，表示模型在被要求改进定价时，排名反而变差了。这是该模型族可能出现的情况，不等于未收敛。

# %%
curves = catalog.filter("full_coverage").sort("label", "checkpoint_value")
phase_boundary = int(curves.get_column("checkpoint_value").min())
fig = go.Figure()
for label in panel_labels:
    series = curves.filter(pl.col("label") == label).sort("checkpoint_value")
    fig.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=f"{label} ({'primary' if label == primary else 'variant'})",
            line=dict(
                color=COLORS["blue"] if label == primary else COLORS["slate"],
                width=2 if label == primary else 1.5,
            ),
            marker=dict(size=6),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(
    x=phase_boundary,
    line_width=1,
    line_dash="dot",
    line_color=COLORS["copper"],
    annotation_text="conditional stage begins",
    annotation_position="top right",
)
# 显示文字：两阶段的累计训练轮次
fig.update_xaxes(title_text="Cumulative training epochs across both phases")
# 显示文字：平均 IC（验证期）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：定价优化没有要求排准，训练轨迹展现了这种区别
fig.update_layout(
    title="A pricing objective is not asked to rank, and the path shows it",
    height=460,
    width=900,
    margin=dict(t=90),
    legend=dict(title_text="Label"),
)
# 每条曲线越过阶段边界后的方向依据实际数据框生成替代文本，避免假定下次重跑会出现相同形状。
moves = (
    curves.group_by("label")
    .agg(
        at_boundary=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        at_end=pl.col("ic_mean").sort_by("checkpoint_value").last(),
    )
    .sort("label")
)
move_text = "; ".join(
    f"{row['label']} {'rises' if row['at_end'] > row['at_boundary'] else 'falls'} across the "
    "conditional stage"
    for row in moves.iter_rows(named=True)
)
# 显示文字：折线图显示平均验证期 IC 随累计训练轮次的变化。每个标签一条线，声明的检查点均有标记；主目标为深海军蓝，两个变体为石板灰，虚线标示零值，铜色竖点线标出条件阶段起点。实际数据框的统计为：`{move_text}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against cumulative training epochs, one "
    "line per label with a marker at each declared checkpoint: the primary target in dark navy and "
    "the two variants in slate, over a dashed zero line, with a dotted copper vertical line where "
    f"the conditional stage begins. Counted from the frame: {move_text}.",
)

# %% [markdown]
# <a id="how-much-the-stopping-point-is-worth"></a>
#
# ### 停止时点有多重要
#
# 下表比较同一标签跨检查点的 IC 范围与最后一个检查点上不同标签的差距。这样可判断停止时点是否值得仔细选择，还是主要反映噪声。比较的两端都在同一模型内部计算，排除了模型差异。

# %% tags=["results"]
final_epoch = int(curves.get_column("checkpoint_value").max())
checkpoint_vs_label = (
    curves.group_by("label")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_at_boundary=pl.col("ic_mean")
        .filter(pl.col("checkpoint_value") == phase_boundary)
        .first(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_epoch).first(),
        scored_months=pl.col("ic_n_days").max(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("label")
)
across_labels = float(
    checkpoint_vs_label.get_column("ic_final").max()
    - checkpoint_vs_label.get_column("ic_final").min()
)
# 显示文字：无条件阶段结束于第 `{phase_boundary}` 轮；最后的检查点为 `{final_epoch}`
print(f"unconditional stage ends at epoch {phase_boundary}; last checkpoint is {final_epoch}")
# 显示文字：最后检查点的跨标签差距：`{across_labels:.4f}`
print(f"spread across labels at the last checkpoint: {across_labels:.4f}")
checkpoint_vs_label

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意什么
#
# **本例要理解的是优化目标与评估指标之间的距离。** 拟合最小化无套利条件下的定价误差，`ic_mean` 衡量隐含收益能否排准横截面。两者可能同向，也可能不同步。低 IC 不能证明模型在本来的任务上失败，高 IC 同样不能证明定价正确。
#
# **与前两本笔记本的关系。** [`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 都先估计因子表示，再应用它，仅在特征到暴露的映射是否线性这一点上不同。本模型直接学习定价对象，再由它导出预测，没有这种两阶段拆分。因此三者不能看作一条刻度上的三点，整个族的四个成员宜分成两对。
#
# **宏观约束属于数据决策，会缩小覆盖面。** 仅采用从不修订的日频序列，排除了多数公开的宏观总量。可用时间滞后一天，也排除了同一收盘才可获得的读数。这两点保证条件阶段的状态变量确实在决策日可见。若用经过修订的季度数据构建条件，结果可能更好看，却已不是当时所能做的预测。
#
# **本笔记本不选择配置。** IC 衡量预测能否给公司正确排序，不能说明扣除成本与换手影响后能否获利。[`11_backtest`](11_backtest.ipynb) 依据验证期回测夏普比率进行选择，检查点也在选择范围内。
#
# **已知局限。** 各阶段预算、检查点清单、因子数和网络宽度全部预设，未在此搜索。对抗式矩网络使拟合比最小二乘更依赖优化路径，即使固定种子，也不能保证不同线程数的运行在全精度下完全相同，因此运行环境纳入训练标识。IC 是月度秩相关的平均数，没有校正序列依赖，所以 `ic_t` 是诊断项。到这一步时，计算所有数值所用的验证折也已被反复查看。

# %% [markdown]
# **下一步：** [`08d_supervised_autoencoder`](08d_supervised_autoencoder.ipynb) 是另一个取消
# 两阶段结构的成员，但从相反方向入手：没有定价约束，也没有中间因子，直接从特征预测远期收益。
