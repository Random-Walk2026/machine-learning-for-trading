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
# # 公司特征：去除因子结构，只保留瓶颈
#
# 前三本笔记本都对预测的构成施加了结构约束。[`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 要求预测等于暴露乘以因子收益；[`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) 要求预测由无套利条件导出。**监督自编码器**没有这两种约束，它端到端地将特征映射为远期收益，只保留这一族的
# **瓶颈**：网络在预测前必须将 57 项特征压缩到少量
# 单元中。其宽度为另外三种方法声明的同一个 `n_factors`。
#
# 因此本笔记本要辨别究竟是压缩本身，还是因子解释发挥了作用。若仅用瓶颈即可达到条件因子结构的效果，说明数据并不需要额外的结构约束；若不能，则结构确实带来了一些收益。
#
# **它也是这个模型族中最接近先前笔记本的一项。** [`07_tabular_dl`](07_tabular_dl.ipynb) 也用网络将特征映射到收益，只是架构不同且不设瓶颈，因此值得将两者对照阅读。
#
# **学习目标**
#
# - 分清潜在因子模型的两项主张：存在低维表示，以及应将这种表示解读为因子暴露。
# - 阅读拟合目标与评估指标衡量同类数量时的检查点轨迹，并与之前的定价模型比较。
# - 理解为何值得发布结构约束最少的模型族成员，不能预设受约束的成员必然占优。
#
# **书中对应内容：** 第 14 章第 14.7 节（随机折现因子与监督
# 自编码器模型）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本所写入的日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb)、
# [`04_evaluation`](04_evaluation.ipynb)、[`08_latent_factors`](08_latent_factors.ipynb) 及 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb)。这里保留了后者的瓶颈，舍弃其因子结构。
#
# **写入内容：** 每个标签一项训练运行，每个标签和每个训练轮次检查点各一套完整验证预测，
# 写入 `run_log/registry.db` 的 `run_log/training/` 和 `run_log/predictions/` 下，并按本模型命名的候选集合归组。这个模型族拆为四本笔记本，每本发布自己的集合。[`11_backtest`](11_backtest.ipynb) 读回并按验证期回测夏普比率选择。**选择在下游完成**，检查点也是被选择的配置组成部分。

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
# 凡训练菜单声明 `latent_factors:` 的标签都进行拟合。这里三个标签全部符合：`fwd_ret_1m`、`fwd_ret_1m_win`（将同一收益按每月横截面自身的两端缩尾）以及把收益变成类别的 `fwd_class_1m`。目标对本模型尤其重要：它是族内唯一直接针对标签拟合的成员，改变标签会改变整个网络的优化目标，而不只影响最后一层的评分方式。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 将瓶颈宽度声明为 `n_factors`，并指定训练预算和检查点间隔。预算与间隔共同决定检查点范围：每 `checkpoint_interval` 个轮次保存一次状态，直至 `n_epochs`；每个状态都生成覆盖整个验证期的独立登记预测集。运行环境取自 `modeling.latent_factors` 下的 `config/setup.yaml`。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 限制拟合范围，缩减后的运行与正式候选集声明的成员不同。集合写入后不可变，因此缩减版必须以单独名称发布；否则在新工作区中会以正式名称登记不完整快照，而正式集合已存在时则会被登记库拒绝。
#
# 比较以本模型自身声明的行数为准，而非整个 `latent_factors` 目录。整个族分成四本笔记本，每本发布一个模型，因此完整目录是本笔记本发布量的四倍；与完整目录比较会把每次正式运行都误报成缩减版。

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
# 规划阶段读取标签和特征文件，根据 `config/setup.yaml` 的向前滚动参数计算各折边界，确定每次拟合必须预测的精确行，并推导所有训练和预测标识。此时还没有拟合模型。以下四点需要检查：
#
# - **各行的 `feature_count` 和 `eligible_rows` 应一致。** 不一致表示该行标签在不同于相邻标签的样本上测量。
# - **各行的 `folds` 应相同**，并等于 [`04_evaluation`](04_evaluation.ipynb) 确定的向前滚动划分数。
# - **`validation_start` 和 `validation_end` 界定开发样本范围**，封存的 2016 年末段应完全不可见。
# - **`checkpoints` 是每个标签会发布预测的训练状态数。** 乘以行数便得到本笔记本创建的候选模型数量。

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
# 不作改动地重跑本笔记本，只需花读取数据的时间。所有标识都会根据输入重新推导；若登记库已有匹配行，运行器就直接返回已存结果。
#
# **上面刻意没有列出各折计数。** [`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 可分别报告哪些折实际拟合、哪些从登记库取回，因为线性与 GBM 运行器在各条路径都记录 `fitted_folds` 和 `reused_folds`。潜在因子运行器两者都不记录，结果里没有诊断，只提供状态与训练哈希。若在此打印两个零，就会被解读为每一折都命中缓存，这与没有记录是不同的情况。
#
# [`07_tabular_dl`](07_tabular_dl.ipynb) 处于两者之间，并在运行时说明情况：拟合时记录折数，整组配置从登记库读取时不记录。因此重跑时它报告有多少次运行确实记录了折数，不会打印一个没有数据依据的分类计数。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 发布的运行日志只读。要新增运行，请在工作区打开案例；工作区有自己的登记库和产物，同时读取相同的标签与特征：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["sae"])
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sae-v1")
# ```
#
# 瓶颈宽度、训练预算和检查点间隔位于 `case_studies/config/sae/sae.yaml`。改变其中任何一项都会改变配置标识；间隔与预算一样重要，因为间隔决定哪些状态实际存在。因此结果在旧行旁边作为新行登记。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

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
# **本模型是族内对照，因此应发布，不能预设它一定落后。** 它只保留瓶颈，不设条件因子结构或定价约束。对照具有同类网络和相同瓶颈宽度的 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb)，便能分辨因子结构在这份数据上值多少。若结构模型不能胜过自身的无结构对照，就没有证明额外结构带来收益。
#
# **四个成员分为两对，并非一条轴上的四个刻度。** [`08a_ipca`](08a_ipca.ipynb) 和 `08b` 都是两阶段模型，区别在于载荷映射是否线性。`08c` 和本模型则从相反方向取消两阶段结构：前者直接定价，后者直接预测。只按一个数排名会掩盖这一点，因此在 [`10_model_analysis`](10_model_analysis.ipynb) 才对整个候选集合排名。
#
# **留下的唯一潜在因子假设是瓶颈，而且它是实质性假设。** 强制将 57 项特征压入少数单元，等于断言有效信息是低维的。可通过加宽瓶颈来检验，但这里预先声明宽度，不在验证 IC 上进行搜索。
#
# **这里没有选择任何预测。** IC 衡量公司排序是否正确，不能说明扣除成本、考虑换手后交易能否赚钱。选择依据是 [`11_backtest`](11_backtest.ipynb) 的验证期回测夏普比率，检查点也属于被选择的配置。
#
# **已知局限。** 瓶颈宽度、训练预算、检查点间隔与网络形状均预先声明。直接拟合收益会继承 [`06_gbm`](06_gbm.ipynb) 诊断的目标分布问题：个股月度横截面厚尾，而平方误差目标恰好容易被秩相关不在乎的极端观测拉动，因此值得比较 `fwd_ret_1m` 与 `fwd_ret_1m_win` 两行。IC 是月度秩相关的平均值，未校正序列依赖，故 `ic_t` 是诊断指标。到本笔记本时，各项数值来自的验证折已被多次查阅。

# %% [markdown]
# **下一步：** [`09_causal_dml`](09_causal_dml.ipynb) 停止做预测，转而利用相同面板询问另一个
# 问题：控制其他特征后，一项特征对远期收益有什么影响？本模型族的任何成员都不估计这种效应。
