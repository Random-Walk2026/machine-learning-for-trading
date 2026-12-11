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
# <a id="firm-characteristics-dropping-the-factor-structure-and-keeping-the-bottleneck"></a>
#
# # 公司特征：去除因子结构，保留瓶颈
#
# 前三本笔记本都对预测的形成方式施加了结构约束。[`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 要求预测收益等于因子暴露乘以因子收益，[`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) 则要求预测由无套利条件导出。**监督自编码器**没有这两种约束。它将特征端到端地映射为未来收益，从这个模型族保留下来的只有**瓶颈**。网络必须先将 57 项特征压缩到少量单元中，再作出预测。瓶颈宽度与其他三个模型声明的 `n_factors` 相同。
#
# 本笔记本要回答的是，发挥作用的究竟是压缩本身，还是对压缩后表示的因子解释。如果仅凭瓶颈就能达到条件因子结构的效果，说明数据并不需要这项结构约束。如果达不到，则说明结构确实发挥了作用。
#
# **在这个模型族中，它也最接近更早几本笔记本中的方法。** [`07_tabular_dl`](07_tabular_dl.ipynb) 同样训练网络将特征映射为收益，但采用不同架构，没有设置瓶颈，因此这两本也值得对照阅读。
#
# **学习目标**
#
# - 分清潜在因子模型的两项主张：低维表示存在，以及应将这种表示解释为因子暴露。
# - 读懂训练目标与评估指标衡量同类量时的检查点轨迹，并与前一本笔记本的定价模型对照。
# - 理解为何值得发布模型族中结构约束最少的成员，而不能预设结构约束较多的模型占优。
#
# **书中对应内容：** 第 14 章第 14.7 节（随机折现因子与监督自编码器模型）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`08_latent_factors`](08_latent_factors.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb)。本模型保留了最后一个模型的瓶颈，舍弃了它的因子结构。
#
# **写入内容：** 每个标签对应一次训练运行，每个标签与训练轮次检查点的组合对应一套完整的验证预测。写入位置包括数据库 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 两个目录，结果归入以本模型命名的候选集合。这个模型族分布在四本笔记本中，每本各自发布一个集合。[`11_backtest`](11_backtest.ipynb) 读取这些集合，依据验证期回测夏普比率进行选择。**选择在回测环节进行**，检查点也是选择的一部分。

# %%
# 中文说明
# 拟合已声明的公司特征监督自编码器候选集合。
"""Fit the declared firm-characteristics supervised-autoencoder population."""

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

MODEL_NAME = "sae"

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置如何规定
#
# 凡训练菜单中声明了 `latent_factors:` 的标签都会参与拟合，这里的三个标签全部符合条件。它们是 `fwd_ret_1m`、`fwd_ret_1m_win`（对同一收益按每个月横截面自身的两端缩尾）和 `fwd_class_1m`（将该收益转换为类别）。与族内其他模型相比，目标标签对这个模型尤为重要。只有它直接针对目标标签拟合，因此更换标签会改变整个网络的优化目标，影响不限于最后一个阶段依据哪个标签评分。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 用 `n_factors` 指定瓶颈宽度，并声明训练预算和检查点间隔。预算与间隔共同决定在哪些轮次设置检查点：每训练 `checkpoint_interval` 轮保存一次状态，直至 `n_epochs` 轮。每个保存的状态都对应一套单独登记的预测集，覆盖整个验证期。运行环境取自 `config/setup.yaml` 中的 `modeling.latent_factors` 配置项。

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
# 规划阶段读取标签和特征文件，根据 `config/setup.yaml` 中的向前滚动参数计算各折边界，确定每次拟合必须预测的具体数据行，并推导所有训练与预测标识。整个过程无需拟合模型。需要检查四点：
#
# - **各行的 `feature_count` 和 `eligible_rows` 应一致。** 如果某行不同，说明该行标签使用的样本与相邻标签不同。
# - **各行的 `folds` 应相同**，且等于 [`04_evaluation`](04_evaluation.ipynb) 确定的向前滚动划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本的范围**，留作样本尾段的 2016 年数据应完全不可见。
# - **`checkpoints` 表示每个标签将为多少个训练状态发布预测。** 将这个数乘以行数，就是本笔记本创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="08d_supervised_autoencoder",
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
        "the plan does not match the loaded supervised-autoencoder menu; "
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
# 1. 取该折训练窗口内的公司–月份观测；
# 2. 按声明的轮数训练网络：输入特征，经过瓶颈，输出远期收益；中途在每个检查点保存拟合状态；
# 3. 将每个保存状态应用于验证月份的特征，得到预测收益。
#
# 第 3 步让一次拟合能产出多个结果。每个检查点将各折预测拼成覆盖整个验证期的一条序列，作为具有独立标识的预测集登记。这里不从中作选择。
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
# 不作改动地重跑本笔记本，只需花费读取数据的时间。所有标识都会从输入重新推导，登记库中已有匹配的记录，运行器会直接返回已存结果，无需重新拟合。
#
# **上面没有列出折数，是因为现有记录只能支持这样的报告，并非遗漏。** [`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 会分别打印实际拟合的折数和从登记库复用的折数，因为线性模型和 GBM 的运行器在每条执行路径上都会记录 `fitted_folds` 和 `reused_folds`。潜在因子运行器两项都不记录。它的结果不含任何诊断信息，每次运行只有状态和训练哈希这两个字段。在这里打印两个零，就等于声称每一折都来自缓存，而没有记录并不能得出这个结论。
#
# [`07_tabular_dl`](07_tabular_dl.ipynb) 的情况介于两者之间，并会在运行时说明。它的运行器在拟合时记录折数，从登记库读取整个配置的结果时则不记录。因此，重跑时它只报告有多少次运行记录了折数，不会在缺少数据的情况下打印拟合与复用的折数明细。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要新增运行，请指定工作区来打开本案例。工作区有自己的登记库和产物，读取的标签与特征相同：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["sae"])
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sae-v1")
# ```
#
# 瓶颈宽度、训练预算和检查点间隔都在 `case_studies/config/sae/sae.yaml` 中设置。改变其中任何一项都会改变配置标识。检查点间隔和训练预算一样会影响标识，因为间隔决定哪些训练状态会被保存。因此，新结果会在旧记录旁另行登记，旧记录得以保留。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每行对应一个标签与训练轮次检查点。`ic_mean` 为**信息系数**（IC）：在各验证月先分别将公司按预测收益与实际收益排名，计算两组排名的相关性，再将各月相关系数取平均。
#
# **以下所有计数及汇总以 `(label, checkpoint_value)` 为键。** 只按检查点分组会将不同目标混合；只按标签分组又会折叠本笔记本所要展示的训练轨迹。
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
    raise RuntimeError("a partial supervised-autoencoder checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every checkpoint must name the epoch it was taken at")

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
# <a id="what-more-training-does"></a>
#
# ### 继续训练有什么影响
#
# 每条曲线代表一个标签的样本外 IC 随训练轮次增加的轨迹，重点观察它在哪一点达到最高。
#
# 这是族内唯一让目标与图上指标衡量同类对象的成员：网络针对收益拟合，又按其为收益排序的效果评分。因此曲线转头向下，更符合模型开始过拟合训练窗口的常见情形，不需要像 [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) 那样考虑目标与指标在构造上的差距。这使它成为族内最易解读的检查点轨迹，适合用来对照其他成员。

# %%
curves = catalog.filter("full_coverage").sort("label", "checkpoint_value")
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
# 显示文字：已完成训练轮次
fig.update_xaxes(title_text="Training epochs completed")
# 显示文字：平均 IC（验证期）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：直接拟合收益使训练轨迹更易解读
fig.update_layout(
    title="Fitting the return directly makes the training path readable",
    height=460,
    width=900,
    margin=dict(t=90),
    legend=dict(title_text="Label"),
)
# 各条线在哪里达到峰值，应从实际数据框统计并写入替代文本，避免声称一种下次运行未必能重复的形状。
peaks = (
    curves.group_by("label")
    .agg(
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .sort("label")
)
peak_text = "; ".join(
    f"{row['label']} peaks at epoch {row['peak_checkpoint']} of "
    f"{row['first_checkpoint']} to {row['last_checkpoint']}"
    for row in peaks.iter_rows(named=True)
)
# 显示文字：折线图展示平均验证期信息系数随训练轮数的变化。每个标签一条线，各声明的检查点都有标记。主目标用深海军蓝色，两个变体用石板灰，虚线标示零值。由数据框统计的结果：`{peak_text}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epochs completed, one "
    "line per label with a marker at each declared checkpoint: the primary target in dark navy and "
    f"the two variants in slate, over a dashed zero line. Counted from the frame: {peak_text}.",
)

# %% [markdown]
# <a id="how-much-the-stopping-point-is-worth"></a>
#
# ### 停止时点有多重要
#
# 下表把同一标签跨检查点的 IC 范围与固定训练轮数时不同标签间的差异比较，可据此判断停止时点值得谨慎选择，还是主要由噪声决定。比较两端都使用同一个模型，可排除模型差异的干扰。

# %% tags=["results"]
final_epoch = int(curves.get_column("checkpoint_value").max())
checkpoint_vs_label = (
    curves.group_by("label")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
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
# 显示文字：在 `{final_epoch}` 轮时比较；该处各标签的差距：`{across_labels:.4f}`
print(f"compared at {final_epoch} epochs; spread across labels there: {across_labels:.4f}")
checkpoint_vs_label

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意什么
#
# **本模型是这个模型族的对照，因此要公布它的结果，不能预先认定它会落后。** 它只保留瓶颈，既没有条件因子结构，也没有定价条件。[`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 使用同类网络，瓶颈宽度也相同。将两者对照，就能单独考察因子结构在这份数据上带来的价值。若结构模型无法胜过自己的无结构对照，就没有证据表明引入这套结构值得。
#
# **四个成员分为两对，并非一条线上的四个点。** [`08a_ipca`](08a_ipca.ipynb) 和 `08b` 都是两阶段模型，区别在于载荷映射是否为线性。`08c` 和本模型则从相反的两端打破两阶段结构：前者直接定价，后者直接预测。按同一个数值给四者排名会掩盖这一区别。这也是将排名留到 [`10_model_analysis`](10_model_analysis.ipynb)、届时再对整个候选集合一起排名的原因之一。
#
# **瓶颈是唯一保留下来的潜在因子假设，而且它是一项实质性假设。** 让 57 项特征通过少数几个单元，等于假定这些特征中的有用信息是低维的。加宽瓶颈就能检验这一点。这里没有做这项检验，因为宽度已预先声明，这样安排正是为了避免根据验证 IC 搜索宽度。
#
# **以上分析不作任何筛选。** IC 衡量预测能否正确排列各公司的收益，无法说明依预测交易的策略在考虑交易成本与换手后能否盈利。实际筛选在 [`11_backtest`](11_backtest.ipynb) 中进行，依据是验证期回测的夏普比率，检查点也是筛选内容之一。
#
# **已知局限。** 瓶颈宽度、训练预算、检查点间隔和网络形状均预先声明，未经筛选。直接拟合收益意味着本模型也面临 [`06_gbm`](06_gbm.ipynb) 指出的目标分布问题：各月个股收益的横截面分布具有厚尾，平方误差目标容易受极端观测的幅度左右，而秩相关并不在意这种幅度。这是值得对照解读 `fwd_ret_1m` 与 `fwd_ret_1m_win` 两行结果的原因之一。IC 是月度秩相关系数的平均值，未对序列依赖作校正，所以 `ic_t` 只能用作诊断，不能用来作统计检验。此外，这里的每个数值都来自验证折，而案例进行到这一步时，这些验证折已经被反复查看。

# %% [markdown]
# **下一步：** [`09_causal_dml`](09_causal_dml.ipynb) 停止做预测，转而利用相同面板询问另一个
# 问题：控制其他特征后，一项特征对远期收益有什么影响？本模型族的任何成员都不估计这种效应。
