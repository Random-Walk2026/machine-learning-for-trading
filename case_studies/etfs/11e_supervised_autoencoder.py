# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     notebook_metadata_filter: -papermill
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
# <a id="etfs-a-conditioned-network-with-no-factor-structure"></a>
#
# # ETF：不预设因子结构的条件网络
#
# [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 将基金的特征行映射为少数几个因子暴露，根据截面估计各日的因子收益，再将两者相乘得到预测值。监督自编码器保留前半段，去掉后半段：网络把特征行压缩为低维表示，预测头再从这个表示直接预测远期收益，无需经过因子收益。
#
# **这是本模型族中唯一不预设因子结构的成员。** 其他成员都认为截面收益由少数共同变动驱动，基金收益来自对它们的暴露。本模型仍然提取低维表示，但并不规定它代表什么。
#
# **它与 `11c` 的比较并未控制其他变量，本篇也据此解读结果。** 除因子结构外，两个网络本身也不同。`case_studies/utils/latent_factors/cae.py` 用 `hidden_units=(32,)` 将特征行映射为五个因子，学习率为 1e-3；[`sae.py`](../utils/latent_factors/sae.py) 经 `(896, 448, 448, 256)` 将特征行映射到 96 个单元的瓶颈，学习率为 1e-4，另加 0.035 的高斯输入噪声及第二个损失项。容量、深度、宽度、学习率和目标同时改变，结果差别不能单独归属于其中任何一个。这样的配对提供了一个不用因子假设拟合的成员作为参照，却不能精确衡量该假设本身的价值。
#
# **这里的标签直接进入拟合过程，本族并非每种方法都如此。** 重构项让编码器学习压缩特征行，监督项让预测头对该折的远期收益进行学习，两项一起反向传播。因此，本篇拟合的两行是两个不同的模型。`11c` 也是如此，但标签在那里通过因子阶段重构的收益矩阵进入，而在这里直接进入训练目标。
#
# **网络需要迭代训练，发布内容也由训练日程决定。** `case_studies/config/sae/sae.yaml` 声明训练 50 轮，每 5 轮保存一次，与 `cae.yaml` 的日程相同。每个标签得到十个可评分的模型，各自登记，全部发布。若事先固定报告一个检查点，出发点是要避免事后挑选验证 IC 最高的轮次，但这样会丢弃已经付出训练成本的另外九个模型，也让下游再次作出未记录的选择。发布完整日程后，[`14_backtest`](14_backtest.ipynb) 可以在所有候选可见、规则已声明的情况下，按验证期回测夏普比率选择。**选择在那一步进行。**
#
# **学习目标。** 完成本篇后，你将能：
#
# - 说明监督自编码器从条件自编码器保留了什么，去掉了什么。
# - 解释不预设因子结构的成员与本族其他成员还有哪些共同特征。
# - 解读样本外排序准确度随训练轮次变化的曲线，区别仍在学习的模型与已经开始过拟合训练窗口的模型。
# - 解释为什么训练设备属于模型标识的一部分。
#
# **书中对应内容**：第 14 章第 14.7 节（随机贴现因子及监督自编码器模型）。本笔记本写入的运行日志见第 6 章第 6.7 节（搜索统计与运行记录）。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 与 [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 定义前滚折，[`11_latent_factors`](11_latent_factors.ipynb) 介绍本模型族，[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 则是本族另一个神经网络成员，它施加了本模型所去掉的因子结构。
#
# **写入内容**：每个标签一项训练运行，每个标签与训练轮检查点各生成一套完整验证预测，登记于 `run_log/registry.db`，存放在 `run_log/training/` 与 `run_log/predictions/` 下，归入以本模型命名的总体。该族分布在五本笔记本中，各自发布独立总体。[`13_model_analysis`](13_model_analysis.ipynb) 将其与其他模型族比较，[`14_backtest`](14_backtest.ipynb) 对全部成员回测，并按验证期回测夏普比率筛选。**选择在那一步进行。**

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 监督自编码器总体。
"""Fit the declared ETF supervised-autoencoder population on the walk-forward folds."""

# 先加载 PyTorch 随附的 CUDA 运行时，再加载其他 ML4T 库。
import torch  # noqa: F401

# isort: split
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    primary_label,
    resolved_model_plan,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""
DEVICE: str = ""

MODEL_NAME = "sae"

# %%
study = open_study(
    "etfs",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11e_supervised_autoencoder",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 哪些标签需要拟合，配置如何规定
#
# 拟合训练菜单中声明了 `latent_factors:` 的每个标签，本例两个标签均有声明：`fwd_ret_21d` 是决策日之后 21 个交易日的总收益率，`fwd_ret_5d` 是随后五个交易日的总收益率。标签直接进入目标函数，因此下列两行对应两次不同的拟合，各自有不同权重。若只想运行其中一部分，可以用 `LABELS` 限定。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 声明 `n_epochs: 50`、`checkpoint_interval: 5` 和 `n_factors: 5`，与 `cae.yaml` 的日程一致，因此可在相同训练时点评估两者。唯一没有沿用的字段是 `n_factors`：`run_sae_fold` 删除这个参数，改从 `bottleneck_dim` 获取表示宽度，本例为 96。训练日志的 `sae (K=5)` 不能解读为因子个数。该字段与 `cae.yaml` 看似一致，是由于执行器使用相同的函数签名，实际设置并未共用。
#
# 还有一个配置未显式提及的值仍会传入拟合。`run_sae_fold` 传入 `batch_size=10_000`，与同族的 `run_cae_fold` 使用相同默认值。原因是如果未传入参数，`SAEConfig.batch_size` 就是 `None`，库会将整个训练窗口当成一个批次。这一变化由 `case_studies/utils/latent_factors/versions.py` 中声明的执行器版本 2 记录：此前的拟合属于不同计算，无法复用。若案例需要其他数值，应在 `config/setup.yaml` 下的 `modeling.latent_factors.model_kwargs.sae` 中声明，它将与其他模型参数一起参与训练标识哈希。本案例没有声明，因此使用默认值。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 可缩小拟合范围，精简运行所声明的成员集与正式总体不同。总体一经写入便不可更改，因此精简运行须使用自己的名称发布。否则，空工作区中的正式名称会被不完整的快照占用；完整总体若已存在，登记系统会拒绝写入。
#
# 比较以本模型自身声明的行作参照。整个 `latent_factors` 目录分属五本笔记本，每本只发布一个模型，目录规模是本篇发布量的五倍；若以全目录为参照，每次正式运行都会被误判为精简运行。
#
# 同一单元也检查设备。同一网络分别在 GPU 和 CPU 上训练时，浮点加法累加次序不同，所得权重也不同。因此设备参与定义拟合结果，须记录在计算标识中。正式总体的训练设备为 `PUBLISHED_DEVICE`。若要求 GPU，执行器拒绝自动改用 CPU，以免以原名称发布不同的模型。因此缺少 NVIDIA 显卡的机器会在下一单元停止。若要在该机上拟合同一日程，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
# 显示文字：训练设备：`{device}`
print(f"training device: {device}")

declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
narrowed = set(configs.get_column("label")) != set(declared.get_column("label"))
if (narrowed or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels on device "
        f"{device!r}, which is not the complete declared catalog on {PUBLISHED_DEVICE!r}, so it "
        "cannot publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应
#
# 菜单项说明用哪个估计器，但没有给出哪些基金与日期同时具备特征行和标签，也没有给出前滚折的边界。**解析**请求会查明这些细节：读取标签及特征文件，按 `config/setup.yaml` 的前滚参数推导折边界，确定每次拟合应预测的确切记录。此时尚未训练模型，可以先阅读计划。
#
# 应核对四项：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 与 `11c` 的计划一致。** 它们分别表示网络输入宽度、截面基金数和待预测的基金—日期对。两本笔记本确实读取相同面板，这些条件可以保持一致，网络结构则有所不同。
# - **两行的 `folds` 相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 建立的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 末尾留出期只在整个案例结束时评分一次；若此处已能看到其中部分样本，说明留出数据参与了某项选择。
# - **`checkpoints` 为 10**，与前面声明的训练轮次日程一致，也与 `11c` 发布的数量相同。
#
# 每行还包含 `training_hash`，表示由一切能够改变结果的输入推导出的计算标识。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明其内容与作用。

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
# 计划还能揭示总体是否缺了成员。即使比菜单少拟合几个标签，程序仍会打印 IC 表、登记已有行，单看这些操作不会发现缺口。

# %%
planned_pairs = set(zip(plan["label"], plan["config_name"], strict=True))
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded SAE menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置组合
print(f"{len(requested_pairs)} label-configuration pairs")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选总体
#
# `run_model_population` 运行所有解析完成的请求。对于每个请求，它遍历各折，在每一折中：
#
# 1. 取该折训练窗口内的基金—日期记录。
# 2. 同时训练两个目标：从 96 个单元的瓶颈重构特征行，并从同一瓶颈预测这一行的远期收益。对两项误差之和使用梯度下降，每五轮将权重写入磁盘。
# 3. 对验证日期的特征行应用每一组已保存权重，读取预测头的输出作为预测值。
#
# 步骤 3 体现了与 [`11c`](11c_conditional_autoencoder.ipynb) 的结构差别：后者保存的权重先生成因子暴露，再乘以训练窗口中的因子收益得到预测；这里预测直接来自输出头，瓶颈与最终数值之间的任何变量都不作因子解释。如引言所述，二者还有其他差别。
#
# 步骤 3 也使一次训练能得到十个结果。对于每个检查点，将各折预测拼接成覆盖整个验证期的序列，各以独立标识登记为预测集。
#
# **该调用发布的是候选总体**，即有名称、不可更改的预测集清单。由解析后的规格推导，在首次拟合前就已记录。完成后每个成员都须存在且完整，从而明确定义后续比较范围。[`14_backtest`](14_backtest.ipynb) 回测这个总体，而非登记库中偶然已有的任何预测。若某配置抛出异常，整个调用便失败，以免发布缺少一名成员的总体。
#
# `SUPERSEDES_POPULATION` 指明本次运行要替代的总体哈希。总体是预测标识的集合，所以更改训练日程或标签菜单等任何影响训练标识的设置，都会使同一名称对应不同的成员集。若不指明替代哪个快照，登记系统便拒绝写入。此处为空，因为本篇是首次发布 `etfs-sae-validation-v1`。早先该成员移入统一研究接口前，登记的运行没有计算标识，也未列入任何总体，因此并无待替代的快照。若已做出改变标识的调整，希望新成员集沿用旧名，就应填写该项；尝试写入时的异常会提示要填哪个哈希。精简运行始终传入空值，因为精简总体会随相应工作区一并丢弃，没有需要延续的版本沿革。

# %%
population_name = POPULATION_NAME or f"etfs-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

published_sets = sum(len(run.predictions) for run in execution.runs)
# 显示文字：`{len(execution.runs)}` 个配置，`{published_sets}` 个预测集
print(f"{len(execution.runs)} configurations, {published_sets} prediction sets")
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个成员
print(f"population {population.name}: {len(population.members)} members")

# %% [markdown]
# 再次运行本笔记本无需重新训练。由输入重新推导各个标识后，登记库已含匹配的行与权重，执行器直接返回原结果。原样重跑只花读取数据的时间。与线性模型和提升模型族不同，潜在因子执行器不细分各折是重新拟合还是复用。因此上方计数表示总体已有的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。如需加入自己的运行，可在工作区中打开该研究。工作区拥有独立的登记库及产物，仍使用相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sae"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-sae-v1")
# ```
#
# 要改模型结构或训练日程，请编辑 `case_studies/config/sae/sae.yaml`。同步调整 `cae.yaml`，可保持二者在相同轮次读取结果；这是这对模型唯一显式对齐的比较维度。由于引言所述的其他差别，它仍不是受控对照。应先决定改动范围：此预设由所有声明 `sae` 的案例共用，编辑后会改变它们全部的训练标识；若只改 `config/setup.yaml` 中 `modeling.latent_factors.model_kwargs.sae` 下的值，则仅影响本案例。两种改动都会作为新行与原结果并列登记。请给运行分配独立的 `population_name`，一个名称永久指向一组成员，若复用名称指代另一组就会报错。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记系统读回数据，每个标签与训练轮检查点对应一行。`ic_mean` 是**信息系数**：在每个验证日期按模型预测和实际随后获得的收益分别给基金排名，计算两组排名的相关性，再对整个验证期内各日的相关取平均。
#
# `ic_n_days` 是相关系数有定义的验证日期数，决定哪些行可以直接比较。若网络在某日给所有基金几乎相同的预测值，就没有足够的截面差异可供排序，当日会从平均值中剔除，使该检查点的 `ic_mean` 与相邻检查点取自不同样本。`full_coverage` 表示覆盖该标签全部可用日期的行，下方曲线只使用这些行。**覆盖率须在每个标签内判断**：21 日远期收益比五日远期收益更早触及窗口末端，使用一个全局最大值会把整个 21 日网格因与模型无关的原因判为不完整。
#
# 检查时，将已发布目录与拟合前规划的总体相比。如果只依据目录自身行数，缺了成员只会多出一张短些的表，无法发现遗漏。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "label",
    "config_name",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label", "checkpoint_value")

if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial SAE prediction set cannot pass to backtesting")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主标签，就将其放在首位。若子集运行不含主标签，就按实际拟合的标签排列面板。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{len(panel_labels)}` 个标签共有 `{catalog.height}` 个候选模型
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
# 显示文字：每个标签有 `{catalog.n_unique('checkpoint_value')}` 个检查点
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "full_coverage").head(
    12
)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 延长训练会怎样
#
# 每条线展示一个标签的样本外 IC 随训练轮数增加而如何变化，所用坐标轴与 [`11c`](11c_conditional_autoencoder.ipynb) 为同一训练日程绘图时相同。
#
# 曲线先升后降，说明最优点位于训练日程内部：网络起初仍在学习，随后开始以牺牲验证折表现为代价拟合训练窗口。若曲线始终围绕零波动，毫无趋势，就说明从一开始便没有可学的信号，最高点只取决于噪声碰巧在哪一轮达到峰值。两种曲线都能产生看似不错的最高分，因此不能用最高分评判检查点。本篇发布全部十个检查点，不从中挑出得分最高的一个。
#
# 每个标签单独成图，各用独立的纵轴刻度。如果一个期限有可学信号，另一个没有，共用坐标轴会使两者的表现挤在同一个模糊的区间内，难以分辨。

# %%
curves = catalog.filter("full_coverage").sort("label", "checkpoint_value")
fig = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    series = curves.filter(pl.col("label") == label)
    fig.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=label,
            showlegend=False,
            line=dict(color=COLORS["blue"], width=2),
            marker=dict(size=6, color=COLORS["blue"]),
        ),
        row=row,
        col=1,
    )
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1)
    # 显示文字：平均 IC（验证期）
    fig.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：训练轮次
fig.update_xaxes(title_text="Training epoch", row=len(panel_labels), col=1)
# 显示文字：样本外排序准确度随训练轮次的变化
fig.update_layout(
    title="Out-of-sample ranking accuracy against training epoch",
    height=320 * len(panel_labels),
    width=800,
    margin=dict(t=90),
)
# 从数据表读取，以确保下次运行时图表替代文字仍与数据相符。
_spans = "; ".join(
    f"{label} from {curves.filter(pl.col('label') == label).get_column('ic_mean').min():.3f} "
    f"to {curves.filter(pl.col('label') == label).get_column('ic_mean').max():.3f}"
    for label in panel_labels
)
# 显示文字：折线图展示验证期平均信息系数与训练轮次，每个标签一个面板，使用自己的纵轴刻度并以虚线标出零点。按数据表计数：`{_spans}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epoch, one panel per "
    "label, each with its own vertical scale and a dashed zero line. Counted from the frame: "
    f"{_spans}.",
)

# %% [markdown]
# <a id="what-one-checkpoints-number-averages"></a>
#
# ### 一个检查点的数值对什么取了平均
#
# 目录中每一行是整个验证期的一个数字，背后的八个折使用不同训练窗口，在不同年份评分。下表从同一检查点发布的预测，重新计算各折的平均 IC，借此把同一模型的折间差异，与上图检查点之间的差距对比。
#
# 这里展示日程最后一个检查点，即训练结束时的状态。如果从 `ic_mean` 最高的检查点读出八个数字并当作模型的表现来报告，就会引入本篇发布全部十个检查点原本要避免的事后选择。

# %%
published = {result.hash: result for run in execution.runs for result in run.predictions}
last_checkpoint = catalog.get_column("checkpoint_value").max()


def _fold_ic(prediction_hash: str) -> pl.DataFrame:
    # 中文说明
    # 在各折内，计算预测与实现收益之间每日秩相关的平均值。
    """Mean daily rank correlation of prediction against realised return, within each fold."""
    return (
        published[prediction_hash]
        .load()
        .group_by("fold", "timestamp")
        .agg(pl.corr("prediction", "actual", method="spearman").alias("ic"))
        .group_by("fold")
        .agg(
            pl.col("ic").mean().alias("fold_ic"),
            pl.len().alias("validation_dates"),
        )
        .sort("fold")
    )


by_fold = {
    row["label"]: _fold_ic(row["prediction_hash"])
    for row in catalog.filter(pl.col("checkpoint_value") == last_checkpoint).iter_rows(named=True)
}
for label in panel_labels:
    ic = by_fold[label].get_column("fold_ic")
    # 见 11b：在 polars 中，空列的均值和单行的标准差均返回 None；缩小候选范围可能产生这两种情况。
    if ic.len() == 0:
        # 显示文字：`{label}` 在第 `{last_checkpoint}` 轮：没有折得到评分，因此没有 IC
        print(f"{label} at epoch {last_checkpoint}: no fold scored, so there is no IC")
        continue
    spread = (
        f"standard deviation across folds {ic.std():.4f}"
        if ic.len() > 1
        else "one fold only, so no spread across folds"
    )
    # 显示文字：`{label}` 在第 `{last_checkpoint}` 轮：均值 `{ic.mean():+.4f}`，`{spread}`；`{ic.len()}` 折中有 `{(ic < 0).sum()}` 折为负
    print(
        f"{label} at epoch {last_checkpoint}: mean {ic.mean():+.4f}, "
        f"{spread}, "
        f"{(ic < 0).sum()} of {ic.len()} folds negative"
    )

by_fold[panel_labels[0]]

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **这个成员处于什么位置？** 在预设日程结束时，本模型族的验证期平均 IC 如下：
#
# | | `fwd_ret_21d` | `fwd_ret_5d` |
# |---|---|---|
# | [`11c`](11c_conditional_autoencoder.ipynb) cae | +0.072 | +0.046 |
# | [`11b_ipca`](11b_ipca.ipynb) ipca | +0.041 | +0.035 |
# | [`11d`](11d_stochastic_discount_factor.ipynb) sdf | +0.037 | +0.024 |
# | [`11a_pca`](11a_pca.ipynb) pca | -0.033 | +0.010 |
# | 本篇，sae | +0.029 | -0.002 |
#
# 因此，本成员在主标签上列五者中的第四位，在五日标签上为第五位。三种**有条件**的因子模型在两个标签上都排在它前面。主标签上唯一低于它的成员 `11a_pca` 是无条件基准，不使用 71 个特征列中的任何一个；到了五日标签，该基准却胜过它。具有 96 个表示单元和四个隐藏层的网络，并未在两个期限上都战胜对收益面板做奇异值分解。这正是将简单基准纳入模型族能揭示的结果。
#
# **这一排序能支持什么解释？** 两个标签上胜过本模型的三个成员都预设了因子结构，而本成员没有。值得指出的是，差别不止这一项：如引言所述，本网络更深、更宽、正则化方式不同，学习率仅为 `11c` 的十分之一。排名是这五个拟合模型在本面板上的实测事实，与因子结构有价值的解释相容，但不能衡量结构本身值多少，也无法从各项差值中推算出来。要隔离该作用，需要固定网络结构而只切换目标；`case_studies/config/` 中目前没有声明这样的配置。
#
# **两个标签的表现不同，可从曲线看出。** 对主标签，十个检查点从第五轮的 -0.000 到第五十轮的 +0.029，最后一轮最高。这是观测到的最大值，不能证明模型持续学习：从第十轮到第十五轮、第四十轮到第四十五轮，曲线都下降过。第 50 轮仅比第 40 轮高 0.0003，而折间标准差为 0.089。这里无法证明最佳停止点，也无法证明再训练五十轮会有收获。对五日标签，第十轮的 +0.007 是最高点，自第十五轮起各检查点均为负，最终为 -0.002。同一预设日程下，只有一个标签得到正平均值。这也是按估计器而非按标签声明训练日程，并将两种标签全部发布的原因。
#
# **检查点曲线不足以证明该停在哪一轮。** 主标签十个检查点首尾 IC 相差 0.029。最后一个检查点的八折 IC 分别为 -0.045、-0.060、+0.128、+0.053、+0.101、-0.037、+0.149、-0.059；折间标准差为 0.089，达检查点跨度的三倍，八折中有四折为负。这张表无法区分哪一轮值得停下，哪一轮只是正好在八折上得分较好。因此十个检查点全部发布，下游也不能依据验证 IC 在其间择优。
#
# **没有检查点的覆盖率落后于其他检查点。** 主标签各行的 `ic_n_days` 都为 1,995，五日标签各行都为 2,011，因此发布的二十个模型的 `full_coverage` 全部为真。由此可知，没有检查点丢掉同组其他检查点保留的日期，这正是此项检查要发现的异常：若模型在某日对各基金的预测几乎相同，就缺少可排序的截面差异，该日期会单独退出这一行的平均值。由于本检查只在本次运行内比较，未与解析后验证样本对照，它无法证明计数必然等于该标签全部可用的日期数。
#
# **已知局限。** 网络结构、瓶颈宽度、训练日程取自 `case_studies/config/sae/sae.yaml` 和执行器自身的默认值，未经过搜索，因此只能说明这一特定网络的表现。训练在第五十轮停止，并无证据证明应当停在这一轮，主标签的检查点曲线也并非因日程过短而戛然而止的单调曲线。折间标准差 0.089，而平均值为 0.029，故主标签的正向结果体现在平均意义上，不能保证单折可靠。基金数量从第一折的 96 只缩至最后一折的 90 只。已发布的是 CUDA 结果，读者用 CPU 重新拟合将得到另一标识，与原结果并列登记。这里所有数字均在验证折上测得，而案例进行到本篇时这些折已被多次查看。

# %% [markdown]
# **下一步**：[`11_latent_factors`](11_latent_factors.ipynb) 检查五个成员是否完整覆盖预设菜单；[`12_causal_dml`](12_causal_dml.ipynb) 检验动量信号是否具有稳定的因果解释；[`13_model_analysis`](13_model_analysis.ipynb) 汇集完整候选总体，将本模型族与所有其他模型族比较。
