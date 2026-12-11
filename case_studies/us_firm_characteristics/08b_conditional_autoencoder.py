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
# <a id="firm-characteristics-the-same-factor-structure-with-a-nonlinear-map"></a>
#
# # 公司特征：在同一因子结构中使用非线性映射
#
# [`08a_ipca`](08a_ipca.ipynb) 要求公司对每个潜在因子的暴露都是其当月特征的**线性**函数。有了这项约束，就可以用整个面板估计一个共享映射，无须在单个月份的横截面上估计 57 个权重。这也是最可能不成立的假设。公司的账面市值比排名与其价值因子暴露之间未必是直线关系，而两个特征的乘积对其中任一特征都不是线性的。`03_financial_features` 正是为此显式构造了特征乘积。〔译注：严格说，固定其中一个特征后，乘积对另一个特征是线性的。这里涉及的是两个特征同时变化时的关系：仅用两者各自的线性项无法表示乘积这一交互项。〕
#
# **条件自编码器**只替换这一映射，保留其余结构。神经网络将公司特征映射为因子暴露，模型的另一个线性部分则将当月各公司的横截面收益映射为当月的因子收益。与 IPCA 一样，将各项因子暴露与相应的因子收益相乘再求和，即得公司的预测收益。因此，本笔记本与上一本的差异仅在于一个函数的形式，值得对照阅读。
#
# **这里需要选择训练的停止时点，上一本笔记本则无须做这项选择。** IPCA 用交替最小二乘法迭代至收敛，每折得到一个拟合好的映射。网络则按预设轮数训练，训练 5 轮和 50 轮得到的是两个不同的模型。因此，`case_studies/config/cae/cae.yaml` 同时声明训练预算和保存间隔，每个保存状态都对应一套单独登记的预测。检查点是模型配置的一部分，不能仅将其视为拟合过程中的实现细节。
#
# **学习目标**
#
# - 区分潜在因子模型对结构的假设与对函数形式的假设。
# - 读懂各检查点上的验证 IC 轨迹，辨别模型是已经收敛、仍在学习，还是已出现过拟合训练窗口的迹象。
# - 理解为何发布所有检查点，而非只发布验证 IC 最高的检查点。
#
# **书中对应内容：** 第 14 章第 14.6 节（条件自编码器）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`08_latent_factors`](08_latent_factors.ipynb) 和 [`08a_ipca`](08a_ipca.ipynb)。最后一本介绍了本模型的线性版本。
#
# **写入内容：** 每个标签对应一次训练运行，每个标签与训练轮次检查点的组合对应一套完整的验证期预测。相关记录写入 `run_log/registry.db`，训练和预测产物分别保存在 `run_log/training/` 和 `run_log/predictions/` 下。这些预测集统一归入以本模型命名的候选集合。该模型族分布在四本笔记本中，每本各自发布一个候选集合。[`11_backtest`](11_backtest.ipynb) 读取这些集合，并按验证期回测夏普比率进行选择。**选择在回测笔记本中进行**，检查点也是选择对象之一。

# %%
# 中文说明
# 拟合已声明的公司特征条件自编码器候选集合。
"""Fit the declared firm-characteristics conditional-autoencoder population."""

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

MODEL_NAME = "cae"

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
# `case_studies/config/cae/cae.yaml` 声明因子数、训练预算和检查点间隔。预算与间隔共同决定有哪些检查点：每训练 `checkpoint_interval` 轮就保存一次状态，直至 `n_epochs` 轮。每个保存状态都对应一套覆盖整个验证期的预测，并单独登记。因此下面的计划列出十个检查点，而 [`08a_ipca`](08a_ipca.ipynb) 只列出一个。运行环境由 `config/setup.yaml` 中的 `modeling.latent_factors` 指定，这里配置为 CUDA。本模型支持 CUDA，IPCA 则不支持。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 限制拟合范围，缩减运行所声明的成员集合也随之有别于正式候选集合。候选集合一经写入即不可更改，因此缩减运行必须以自己的名称发布。否则，在新工作区中，它会以正式名称登记一份不完整的快照。如果正式集合已经存在，登记库就会拒绝此次登记。
#
# 比较时，基准是本模型所声明的那些记录。整个 `latent_factors` 目录涵盖四本笔记本，每本发布一个模型，因此完整目录的条目数是本笔记本发布量的四倍。若用完整目录作比较，每一次正式运行都会被误报为缩减运行。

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
    notebook="08b_conditional_autoencoder",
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
        "the plan does not match the loaded conditional-autoencoder menu; "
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
# 2. 将特征映射到暴露的网络，与把各月收益映射到因子收益的线性部分联合训练至声明的轮数，途中保存每个检查点状态；
# 3. 将各保存状态应用于验证月份的特征得到暴露，再乘以因子收益形成收益预测。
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
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["cae"])
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-cae-v1")
# ```
#
# 要改变因子数、训练预算或检查点间隔，请编辑 `case_studies/config/cae/cae.yaml`。更改任一项都会改变配置标识。检查点间隔和训练预算一样会影响标识，因为间隔决定了哪些训练状态会被保存。因此结果会登记为新的一行，旧行仍会保留。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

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
    raise RuntimeError("a partial conditional-autoencoder checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every checkpoint must name the epoch it was taken at")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 拟合了主标签时，将其排在首位；若缩减运行未包括主标签，各面板就按实际拟合的标签排序。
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
# 每条曲线展示一个标签的样本外 IC 随训练轮次增加的变化，读图时要看它在哪里达到最高点。
#
# 曲线先上升后趋平，说明模型已经学到了它能学到的东西。如果曲线在最后一个检查点仍在上升，说明模型在设定的训练预算内尚未收敛，末值只能视为下界，不能当作稳定水平。第三种情况是曲线较早见顶，随后回落。这表明增加训练轮次已开始损害样本外排序表现。三种轨迹都予以发布，因为出现哪种形态是数据所呈现的事实，应当保留到回测环节。
#
# 图中看不出成因。这里仅计算验证 IC，没有计算训练窗口内的重构损失。因此曲线下降能说明追加训练已无助于改善排名，却无法说明在此过程中网络是如何处理输入的。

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
# 显示文字：继续训练不再改善样本外排名
fig.update_layout(
    title="More training stops helping the out-of-sample ranking",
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
    "the two variants in slate, over a dashed zero line. Counted from the frame: "
    f"{peak_text}.",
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
# **本模型与 [`08a_ipca`](08a_ipca.ipynb) 只在一个函数上不同。** 特征、交叉验证折、评分月份、因子数及条件因子结构均相同：根据公司自身特征得到暴露，再乘以当月因子收益得到预测。唯一变化是把特征映射到暴露的函数由矩阵变为网络。两本笔记本的差异因而能说明函数形式的作用，这是案例中少数可作如此清楚解读的对照。
#
# **放宽约束有代价。** 线性映射的参数少，整个面板足以约束它们。网络参数更多，既能拟合训练窗口结构，也能拟合其中的噪声，而检查点轨迹可以显示这种现象。[`07_tabular_dl`](07_tabular_dl.ipynb) 在另一种架构下也呈现同类取舍，这就是两本笔记本都发布全部检查点的原因。
#
# **把检查点纳入配置意味着主动承担计算成本。** 每标签发布十个状态，下游回测的规模就是只选一个时的十倍。但若在此选一个，就会以验证 IC 代替策略的真实选择依据，还会把选择藏在下游看不到的位置。可看 `checkpoint_vs_label` 判断延后选择是否值得：如果同一标签跨检查点的范围大于固定轮次时跨标签的差异，则停止时点比目标选择更重要。
#
# **本笔记本不选择配置。** IC 衡量预测能否给公司正确排序，不能说明扣除成本与换手影响后能否获利。[`11_backtest`](11_backtest.ipynb) 依据验证期回测夏普比率进行选择，检查点也在选择范围内。
#
# **已知局限。** 因子数、训练预算、检查点间隔和网络宽度均预先声明，不做搜索；这正是为了避免按验证 IC 搜索。IC 为月度秩相关均值，没有校正序列依赖，因此 `ic_t` 属于诊断指标。到此阶段时，用来衡量每个数值的验证折已经被反复查看。

# %% [markdown]
# **下一步：** [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) 放弃这两种模型共有的
# 两阶段结构，直接由无套利条件学习定价对象，不再先估计因子表示然后预测，因而没有任何因子收益历史需要交给第二阶段。
