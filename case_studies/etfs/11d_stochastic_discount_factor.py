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
# <a id="etfs-a-model-that-prices-the-cross-section-instead-of-predicting-it"></a>
#
# # ETF：给整个截面定价的模型
#
# 前面三个成员的基本结构相同。[`11a_pca`](11a_pca.ipynb)、[`11b_ipca`](11b_ipca.ipynb) 和 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 都把问题分成两步：估计每只基金对什么因子有暴露，再估计这些暴露带来的收益，最后将两者相乘。三者的差别仅在于如何描述第一步，分别是不显式规定暴露映射、使用线性映射、使用神经网络。
#
# **随机贴现因子把问题作为一个整体来求解。** 它寻找一条能够同时为所有基金定价的序列：对截面加权，使所得序列与各基金收益的协方差能够解释相应基金的平均收益。这是关于*无套利*的命题；拟合目标是使定价误差趋近于零。模型训练两个网络，一个根据截面产生贴现因子权重，另一个产生各基金对该因子的暴露，两者都围绕同一定价目标训练。
#
# 模型仍会输出预测收益，因此本篇与其他成员并列、以同一方式评分。但训练时优化的量与报告的指标不同，读结果时应始终留意这点。
#
# **它也是唯一读取宏观数据的成员。** 其他四个模型读取基金面板和特征矩阵，本模型还读取十一项宏观序列，为贴现因子提供条件信息。由此产生其他模型无需回答的问题：在作出决策的那天，哪些宏观值已经可以获得？第 2 节从解析后的规格读回实际约定，供读者核查。
#
# **检查点按阶段设置，并且全部发布。** 先进行无条件训练，再进行条件训练，`case_studies/config/sdf/sdf.yaml` 规定各阶段内何时保存。事先只选最后一个检查点，看似可以规避观察验证 IC 后再挑选最高点的陷阱，但它也会丢弃已经付出训练成本的模型，让下游不得不在缺乏记录的情况下重新选择。发布整套日程后，[`14_backtest`](14_backtest.ipynb) 可以按验证期回测夏普比率筛选，候选和规则均清楚可见。**选择在那一步进行。**
#
# **学习目标。** 完成本篇后，你将能：
#
# - 说明定价目标对模型提出了哪些预测目标没有的要求。
# - 阅读分阶段训练计划，算出每个标签应产生多少组预测。
# - 从解析后的规格中读出时点数据约定，并说明它排除了什么。
# - 解释为什么宏观条件数据要进入模型标识。
#
# **书中对应内容**：第 14 章第 14.7 节（随机贴现因子及监督自编码器模型）。本笔记本写入的运行日志见第 6 章第 6.7 节（搜索统计与运行记录）。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 定义前滚验证折，[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 介绍本模型放弃的两步建模方式。
#
# **写入内容**：每个标签一项训练运行，每个标签与检查点各生成一套完整验证预测，写入 `run_log/registry.db`，并存放在 `run_log/training/` 与 `run_log/predictions/` 下，归入以本模型命名的候选总体。本模型族分散在五本笔记本中，各自发布独立的总体。

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 随机贴现因子模型总体。
"""Fit the declared ETF stochastic-discount-factor population on the walk-forward folds."""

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

MODEL_NAME = "sdf"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 哪些标签需要拟合，配置如何规定
#
# 拟合训练菜单中声明了 `latent_factors:` 的每个标签。本例两个标签均有声明：`fwd_ret_21d` 表示决策日期之后 21 个交易日的总收益率，`fwd_ret_5d` 对应接下来五个交易日。定价目标由标签所代表的收益定义，因此要独立拟合两次。若只想运行其中一部分，可以用 `LABELS` 限定。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sdf/sdf.yaml` 声明估计器和训练日程，日程比两个自编码器的更复杂。`n_epochs_unc` 用来训练无条件阶段，`n_epochs_cond` 用来训练随后开始的条件阶段，`checkpoint_epochs` 列出每个阶段内的保存时点。第 2 节的解析计划将这些设置转换为实际检查点列表，以此确定每个标签应交付多少组预测。不能直接把预设列表长度当作数量，因为无条件阶段的一个保存时点与条件阶段内同一相对位置是两个不同模型状态。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 可缩小拟合范围，精简运行所声明的成员集与正式总体不同。总体一经写入便不可更改，因此精简运行须使用自己的名称发布。否则，它可能在空工作区中占用正式名称、登记不完整的快照；若完整总体已存在，登记系统则会拒绝这次写入。
#
# 比较依据是本模型自身声明的行。整个 `latent_factors` 目录分属五本笔记本，每本只发布一个模型，因此目录规模是本篇发布量的五倍；若用完整目录作参照，每次正式运行都会被误判为精简运行。
#
# 同一单元也检查训练设备。两个网络分别在 GPU 与 CPU 上训练时，浮点加法的累加次序会不同，最终权重也不同。因此设备参与定义所拟合的模型，记录在计算标识中。本总体的训练设备是 `PUBLISHED_DEVICE`。若要求使用 GPU，执行器拒绝自动改用 CPU，以免在已发布的名称下登记不同模型。因此没有 NVIDIA 显卡的机器会在下一个单元停止。若要在那台机器上拟合同一日程，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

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
# 菜单项说明用哪个估计器，但没有给出哪些基金与日期同时具备特征行和标签，也没给出前滚折边界。**解析**请求就是查明这些细节：读取标签、特征和宏观文件，根据 `config/setup.yaml` 的前滚参数计算各折边界，列出每次拟合应预测的确切记录。此时尚未训练模型，可以先阅读计划。
#
# 应核对四项：
#
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 一致。** 它们分别表示网络的输入宽度、截面基金数和待预测的基金—日期对。某行不同，表示这个标签在不同样本上衡量。
# - **两行的 `folds` 相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 设定的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 末尾留出期只在案例结尾评分一次；若此处已经看得到其中任何部分，说明留出数据参与了某项选择。
# - **`checkpoints`** 是解析后的日程长度，将它乘以行数即可得到本篇将产生的候选模型数。
#
# 每行还包含 `training_hash`，表示该次计算的标识，由所有能够改变结果的输入推导。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明标识包括什么及其作用。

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
        "the plan does not match the loaded SDF menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置组合
print(f"{len(requested_pairs)} label-configuration pairs")

# %% [markdown]
# <a id="the-macro-contract-read-back-from-what-was-resolved"></a>
#
# ### 从实际解析结果读取宏观数据约定
#
# 贴现因子使用宏观信息，这里有一个实际的时点问题。发布机构会修订统计数字，今天所见的宏观序列并不等于多年前某个决策日当时所见的版本。用修订后数据训练，会让模型利用当时无人掌握的信息。
#
# 下列约定直接从解析后的规格读取，正是实际参与计算标识的内容：
#
# - **`source`** 表示数值为 ALFRED 的*初次发布值*，保留各序列最初公布时的版本。
# - **`availability_lag_days`** 和 **`alignment`** 表示日期 *t* 的数据到 *t+1* 才能使用，随后按向后查找方式与当时已可用的值匹配，防止当日收盘数据进入当日决策。
# - **`coverage_start`** 是面板起始日，由最晚开始的一条序列决定。
# - **`resolved_fold_digest`** 代表各折实际看到的宏观值的内容，纳入训练标识。因此，即使底层宏观面板发生变更，也会登记为不同模型。
#
# **这一约定的边界。** 金融特征矩阵中仍含以最终版 FRED 序列构建的收益率曲线变量，因此整个运行不能视作完全由当时可见版本生成的实盘估计。此处的约定只覆盖宏观条件数据；特征矩阵的确切内容由建模输入摘要固定，并未按发布政策筛选。

# %%
macro = resolved[0].spec["computation"]["macro_context"]
if macro is None:
    raise RuntimeError("the SDF request resolved without a macro context")

pl.DataFrame(
    {
        "field": ["source", "policy", "version", "availability_lag_days", "alignment"]
        + ["coverage_start", "series", "resolved_fold_digest"],
        "value": [
            str(macro["source"]),
            str(macro["policy"]),
            str(macro["version"]),
            str(macro["availability_lag_days"]),
            str(macro["alignment"]),
            str(macro["coverage_start"]),
            str(len(macro["series"])),
            str(macro["resolved_fold_digest"]),
        ],
    }
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选总体
#
# `run_model_population` 运行所有解析完成的请求。对于每个请求，它依次遍历各折，在每一折中：
#
# 1. 取该折训练窗口内的基金—日期记录，以及当时已可获得的宏观值。
# 2. 针对定价误差使用梯度下降，先训练无条件阶段，再训练加入宏观条件的阶段，并在每个预设保存时点将权重写入磁盘。
# 3. 对验证日期应用每一组已保存权重，得到各基金当时对贴现因子的暴露，并转换为预测收益。
#
# 步骤 3 使一次训练能产生多个结果。按检查点将各折预测拼接为覆盖整个验证期的序列，每条序列都以自身标识登记为独立预测集。
#
# **这个调用发布的是一个候选总体**，即有名称、不可更改的预测集清单，由解析后的规格推导，在首次拟合前就已记录。拟合后每个成员都必须存在且完整，保证下游比较的范围有明确定义。[`14_backtest`](14_backtest.ipynb) 回测这个总体，而非登记库中偶然已有的预测。这也是某个配置抛出异常会使整个调用失败的原因，避免发布缺少一个成员的总体。
#
# `SUPERSEDES_POPULATION` 指明本次运行要替代的总体哈希。总体由预测标识构成，凡是会改变训练标识的调整——例如宏观面板或训练轮次安排改变——都会让同一名称对应另一组成员。如果没有指明替代哪份快照，登记系统就会拒绝写入。此处为空，因为 `etfs-sdf-validation-v1` 仅有一代，也就是本次运行，没有旧快照要替代。原样重跑仍然留空：重现同名总体已发布的成员清单，不构成替代。若改动使标识变化且希望新集沿用旧名，才需填写；尝试写入时的异常会告知应填的哈希。精简运行无论默认值是什么都传空值，因为精简总体会与相应工作区一并丢弃，没有需要延续的版本沿革。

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
# 再次运行本笔记本无需重新训练。由输入重新推导各个标识后，登记系统已包含匹配的记录与权重，执行器直接返回原结果，原样重跑的开销只是读取数据。与线性模型和提升模型族不同，潜在因子执行器不细分各折是新拟合还是复用。因此上方计数表示总体已有的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。如需新增运行，可在工作区中打开该研究。工作区使用独立的登记库和产物，同时读取相同的标签、特征和宏观面板：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sdf"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-sdf-v1")
# ```
#
# 若要修改模型结构或训练日程，编辑 `case_studies/config/sdf/sdf.yaml`。这会改变配置标识，因此结果作为新行与旧行并列登记。阶段时长和 `checkpoint_epochs` 同样会影响标识，它们决定总体有多少成员。为运行设置独立的 `population_name`：一个名称永久指向一组成员，若将其用于不同成员集合就会报错。其余事项见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记系统读回数据，每个标签和检查点对应一行。`ic_mean` 是**信息系数**：在每个验证日按模型预测和随后实际取得的收益分别给基金排序，计算两组排名的相关性，再对整个验证期的每日相关取平均。
#
# `ic_n_days` 是能计算出有效相关系数的验证日期数，决定哪些行具有可比性。若某模型在某日给所有基金几乎相同的暴露，就没有足够的截面差异供排序，会将该日期从平均值中剔除；于是该检查点的 `ic_mean` 与相邻检查点以不同的样本计算。`full_coverage` 标明覆盖其标签全部可用日期的行，下方曲线只使用这些行。**覆盖率需要在每个标签内判断**，因为 21 日远期收益先于五日远期收益触及窗口末端。若按一个全局最大值判断，整个 21 日网格都会因与模型无关的原因被标为不完整。
#
# 应把发布目录与拟合前规划的总体进行比对。如果只看发布目录自身行数，少一个成员也只会打印一张短一点的表，无法发觉遗漏。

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
    raise RuntimeError("a partial SDF prediction set cannot pass to backtesting")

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
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "full_coverage")

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 延长训练会怎样
#
# 每条线刻画一个标签在分阶段训练日程中各点的样本外 IC。横轴为累计训练轮数，第一个点是无条件阶段的终点，其余点是条件阶段保存的状态。由第一点走向第二点时引入了宏观条件，这是横轴上唯一同时改变模型可见信息和训练时长的一步。
#
# 曲线先升后降，说明最优点在内部：模型先学到有用信息，后来对训练窗口拟合得更充分，却牺牲了验证折的表现。若曲线始终无趋势地在零附近波动，模型可能没有可学的信号，最高点只是噪声恰好达峰的位置。两者都可能给出看似不错的最大值，因此不以最大值评价某个检查点，并且发布完整日程。
#
# 每个标签单独成图并使用自己的纵轴范围。不同期限可能只有其中一个有信号可学；共用刻度会把两者挤成一带，难以分辨。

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
# 显示文字：累计训练轮数
fig.update_xaxes(title_text="Cumulative training epoch", row=len(panel_labels), col=1)
# 显示文字：分阶段训练日程中的样本外排序准确度
fig.update_layout(
    title="Out-of-sample ranking accuracy across the phased schedule",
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
# 显示文字：折线图展示平均验证信息系数随累计训练轮数的变化，每个标签一个面板，各用独立纵轴刻度，以虚线标出零点。按数据表计数：`{_spans}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against cumulative training epoch, one "
    "panel per label, each with its own vertical scale and a dashed zero line. Counted from the "
    f"frame: {_spans}.",
)

# %% [markdown]
# <a id="what-one-checkpoints-number-averages"></a>
#
# ### 一个检查点的数值对什么取了平均
#
# 目录中每行是整个验证期的一个数字，背后的八个折在不同窗口训练、在不同年份评分。下表从同一检查点发布的预测重新计算各折的平均 IC，便于把同一模型的折间差异，与上图不同检查点之间的差异对比。
#
# 这里展示日程的最后一个检查点，即训练结束的位置，没有为展示而择优。如果找到 `ic_mean` 最高的检查点，再报告它在八个折上的结果，就会重新引入本篇发布整个日程原本想避免的事后选择。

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
        # 显示文字：`{label}` 在累计第 `{last_checkpoint}` 轮：没有折得到评分，因此没有 IC
        print(f"{label} at cumulative epoch {last_checkpoint}: no fold scored, so there is no IC")
        continue
    spread = (
        f"standard deviation across folds {ic.std():.4f}"
        if ic.len() > 1
        else "one fold only, so no spread across folds"
    )
    # 显示文字：`{label}` 在累计第 `{last_checkpoint}` 轮：均值 `{ic.mean():+.4f}`，`{spread}`；`{ic.len()}` 折中有 `{(ic < 0).sum()}` 折为负
    print(
        f"{label} at cumulative epoch {last_checkpoint}: mean {ic.mean():+.4f}, "
        f"{spread}, "
        f"{(ic < 0).sum()} of {ic.len()} folds negative"
    )

by_fold[panel_labels[0]]

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **主标签的排序优势全部出现在引入宏观条件之后，五日标签的变化方向则相反。** 检查点 256 是无条件阶段的终点，此时模型在 `fwd_ret_21d` 上的得分为 **-0.0070**，截面排序略逊于随机猜测。随后四个有条件检查点的得分依次为 **+0.0132、+0.0223、+0.0379、+0.0370**。本篇报告的主标签排序优势全部出现在引入宏观信息之后。在这条训练轴上，只有这一步改变了模型能看到的信息，其余变化只涉及训练时长。对 `fwd_ret_5d`，同一步却带来损失：检查点 256 的得分为 **+0.0394**，是五个检查点中的最高值，随后四个有条件检查点的得分 +0.0091、+0.0152、+0.0233 和 +0.0238 **均低于它**。以十一项宏观序列为条件，对 21 日期限有益，对 5 日期限有害。如果只给模型报告一个平均数，这一发现就会消失。
#
# **直接对截面定价没有胜过把问题分成两步求解。** 与在同一面板、同一组折上拟合的其他成员相比，本模型主标签得分最高的检查点（**+0.0379**）低于 [`11b_ipca`](11b_ipca.ipynb) 的单一得分 **+0.0413**，也远低于 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 在训练日程结束时的 **+0.0722**。对五日标签，本模型的最佳值来自无条件阶段（+0.0394），接近 IPCA 的 +0.0349，低于自编码器的 +0.0457。在主标签上，它超过了 [`11a_pca`](11a_pca.ipynb) 的 -0.0326，可见与完全不使用条件信息相比，引入条件信息确有收获，但收获不及两个两阶段模型中的任何一个，训练量却达四倍。本模型要衡量的正是这笔额外训练是否值得，本例的答案是否定的。
#
# **检查点曲线不足以证明应停在哪一轮，数字说明了原因。** 主标签五个检查点的最高 IC 与最低 IC 相差 0.0449。最后一个检查点的八个折各自的 IC 为 +0.005、+0.027、+0.165、+0.159、+0.077、+0.021、-0.140、-0.017，折间标准差为 **0.0989**，超过上述跨度的两倍。得分最高的检查点 1024 仅比 1280 高 0.0009，按原文说法，只相当于同一模型折间差异的五十分之一（译注：若以刚给出的折间标准差 0.0989 为参照，实际约为其一百一十分之一）。这些结果无法区分哪一轮值得停下，哪一轮只是碰巧在八个折上得分较好。因此五个检查点全部发布，下游也不得依据验证 IC 在其中择优。本模型的折间离散程度也未优于相邻成员：这里为 0.0989，条件自编码器为 0.092，IPCA 为 0.099。
#
# **各检查点都没有退化到无法排序，这一点需要核实。** 主标签各行的 `ic_n_days` 均为 1,995，五日标签各行均为 2,011，均达到相应标签的全部可用日期数，因此发布的十个模型全部满足 `full_coverage`。如果某个模型在某日对所有基金给出完全相同的定价，该日便无法计算截面秩相关，会从平均值的计算中剔除。这样一来，该行与相邻行的得分就会取自不同的样本。
#
# **已知局限。** 模型结构、因子数量和两阶段训练日程均由 `case_studies/config/sdf/sdf.yaml` 预设，未经过搜索。这里的结果只能说明这个 SDF 的表现，不能证明它就是合适的 SDF。宏观数据按设计只使用各时点可得的信息，其覆盖始于 **2010-11-23**，而面板始于 2006 年。因此，早期训练窗口可用的宏观历史短于后期窗口，各折的有条件阶段据以学习的信息量也不同。主标签八个折中有两个 IC 为负，五日标签有三个。面板从第一折的 96 只基金缩至最后一折的 90 只。发布的是 CUDA 结果，读者在 CPU 上重新拟合会得到不同的数值，并以另一标识与原结果并列登记。这里所有数字均在验证折上测得，而案例进行到本篇时，这些折已被多次查看。

# %% [markdown]
# **下一步**：[`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 是模型族内部的对照，沿用 [`11c`](11c_conditional_autoencoder.ipynb) 的网络和瓶颈，但去除因子解释，以它缺少的表现考察结构的价值。[`13_model_analysis`](13_model_analysis.ipynb) 将五个成员与其他模型族放到一起比较。
