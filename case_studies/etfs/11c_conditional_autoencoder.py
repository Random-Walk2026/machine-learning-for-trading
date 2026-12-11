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
# <a id="etfs-the-same-factor-structure-with-a-network-in-place-of-the-linear-map"></a>
#
# # ETF：在相同因子结构中用网络替换线性映射
#
# [`11b_ipca`](11b_ipca.ipynb) 让基金的因子暴露成为特征行的**线性**函数。这是很强的假设：按照这一解释，基金动量若翻倍，它对动量类因子的暴露也成比例变化，两个特征只能以加法组合。条件自编码器保留其他结构——由特征推导暴露，再用暴露乘因子收益，两者都只在训练窗口拟合——仅将线性映射替换为小型神经网络。
#
# **因此，这两本笔记本所要比较的差别是一个函数的形式。** 若网络更擅长给截面排序，意味着特征与其所对应暴露的关系并非线性；若不更好，则额外容量未带来收益，限制 IPCA 的也并非线性约束。这里不预设结果，[`13_model_analysis`](13_model_analysis.ipynb) 会在全部模型族到齐后比较各总体。
#
# **网络通过迭代训练，因而要发布的结果也与直接求解的模型不同。** IPCA 使用交替最小二乘直到收敛，每折得到一个拟合状态。神经网络则按预设次数遍历训练行，每次完整遍历称为一个**训练轮（epoch）**，每轮都有可评估的状态。`case_studies/config/cae/cae.yaml` 声明训练 50 轮，每 5 轮保存一次，因此每个标签得到十个可评分的模型，各自登记。
#
# **十个检查点会全部发布，这是有意为之。** 事先固定一个报告点，本意是防止看过验证 IC 后再挑选最高的轮次；但这么做会丢弃已经付出成本训练的另外九个模型，并让下游不得不再作一次没有记录的选择。发布完整日程后，[`14_backtest`](14_backtest.ipynb) 可按验证期回测夏普比率筛选，所有候选和规则都清楚可见。**选择在那一步进行。**
#
# **学习目标。** 完成本篇后，你将能：
#
# - 说明相较于工具变量 PCA，条件自编码器放宽哪些约束，又保留哪些结构。
# - 从配置读出训练轮次安排，推算每个标签应产出几套预测。
# - 解读样本外排序准确度与训练轮次的关系，区分模型仍在学习和开始过拟合训练窗口两种情况。
# - 解释训练设备为何属于模型标识的一部分。
#
# **书中对应内容**：第 14 章第 14.6 节（条件自编码器）。本笔记本写入的运行日志见第 6 章第 6.7 节（搜索统计与运行记录）。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 定义前滚折，[`11b_ipca`](11b_ipca.ipynb) 展示将本估计器的网络替换为线性映射后的模型。
#
# **写入内容**：每个标签一项训练运行，每个标签与训练轮检查点生成一组完整验证预测，在 `run_log/registry.db` 中登记、存放于 `run_log/training/` 和 `run_log/predictions/` 下，归入以本模型命名的总体。该模型族分布于五本笔记本，各自发布独立总体。

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 条件自编码器总体。
"""Fit the declared ETF conditional-autoencoder population on the walk-forward folds."""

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

MODEL_NAME = "cae"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 哪些标签需要拟合，配置如何规定
#
# 对训练菜单中声明 `latent_factors:` 的每个标签进行拟合，本例两个标签均有声明：`fwd_ret_21d` 是决策日期之后 21 个交易日的总收益，`fwd_ret_5d` 为随后五个交易日的总收益。网络会根据标签拟合暴露，所以两个标签要分别拟合。若希望只运行其中一部分，可用 `LABELS` 限定。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/cae/cae.yaml` 声明估计器及训练日程。`n_factors` 是瓶颈的宽度，表示特征行被映射为多少个暴露；`n_epochs` 和 `checkpoint_interval` 决定每个标签应产出几组预测。训练 50 轮、每 5 轮保存一次，共十组。这些参数与模型结构一同声明，因为如果训练轮数悄然减少，就会在同名总体下发布不同成员。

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
# 同一单元也检查设备。同一网络分别在 GPU 和 CPU 上训练时，浮点加法累加次序不同，所得权重也不同。因此设备参与定义拟合结果，须记录在计算标识中。正式总体的训练设备为 `PUBLISHED_DEVICE`。若要求 GPU，执行器拒绝自动改用 CPU，以免以原名称发布不同的模型。因此缺少 NVIDIA 显卡的机器会在下一单元停止。若要在该机上拟合同一日程，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。
#
# 本族成员从此处开始使用不同的运行环境。[`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 没有 GPU 实现，均显式声明 CPU；三个神经网络成员则声明 CUDA。同一模型族有两种运行环境，设备都写入标识。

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
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 一致。** 它们分别代表网络输入宽度、截面基金数以及待预测的基金—日期对。若某行不同，说明该标签使用了不同样本。
# - **两行的 `folds` 相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 建立的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 末尾留出期只在案例结束时评分一次；若此处已能看到其中的数据，说明它参与了某项选择。
# - **`checkpoints` 为 10**，即上文声明的日程长度。用这个数乘以行数，就能算出本篇即将生成的候选模型数。
#
# 每行还包含 `training_hash`，表示该次计算的标识，由所有能够改变结果的输入推导。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明标识包括什么及其作用。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="11c_conditional_autoencoder",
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
        "the plan does not match the loaded CAE menu; "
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
# `run_model_population` 运行所有解析完成的请求。对于每个请求，它依次遍历各折，在每一折中：
#
# 1. 取该折训练窗口内的基金—日期行。
# 2. 联合训练两个网络，一个从基金特征行生成暴露，另一个从该日截面生成因子收益。在重构收益与实现收益的误差上做梯度下降，每五轮将权重写入磁盘。
# 3. 在验证日的特征行上应用每一套已保存权重，求出各基金的暴露，再乘以训练窗口内的平均因子收益，得到预测收益。
#
# 步骤 3 让一次训练运行产生十个结果。对每个检查点，拼接各折的预测得到覆盖整个验证期的序列，各条序列以独立标识登记为预测集。
#
# **这个调用发布的是一个候选总体**，即有名称、不可更改的预测集清单，由解析后的规格推导，在首次拟合前就已记录。拟合后每个成员都必须存在且完整，保证下游比较的范围有明确定义。[`14_backtest`](14_backtest.ipynb) 回测这个总体，而非登记库中偶然已有的预测。这也是某个配置抛出异常会使整个调用失败的原因，避免发布缺少一个成员的总体。
#
# `SUPERSEDES_POPULATION` 指明本次运行替代的总体哈希。总体是预测标识的集合，改变训练日程或标签菜单等任何影响训练标识的事项，都可能在同一名称下产生新的成员集。未指明新集合替代哪份快照时，登记库会拒绝写入。这里留空，因为直接运行本笔记本会重现该名称已发布的成员清单，无需替代。若已做出改变标识的调整、希望新成员集沿用旧名称，再填写这一项，写入尝试报错时会提示所需哈希。精简运行始终传空，因为精简总体会随其工作区一并清理，没有需要延续的版本沿革。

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
# 已发布的运行日志为只读。如需加入自己的运行，可在工作区中打开该研究。工作区拥有独立的登记库及产物，仍使用相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["cae"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-cae-v1")
# ```
#
# 要修改结构或训练日程，请编辑 `case_studies/config/cae/cae.yaml`。改变这些设置会改变配置标识，使新结果与旧结果并列登记；其中也包括决定成员数的 `n_epochs` 和 `checkpoint_interval`。为运行分配独立的 `population_name`，一个名称永久指向一组成员，复用于其他集合就会报错。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余事项。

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
    raise RuntimeError("a partial CAE prediction set cannot pass to backtesting")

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
# 每条线表示一个标签的样本外 IC 如何随训练轮数增加而变化。保留检查点这一维度，就是为了画出这张图，区分仅凭训练结束时的一个分数无法辨别的两种情况。
#
# 曲线先升后降，说明最优点在训练日程内部：网络起初仍在学习，后来开始以牺牲验证折表现为代价拟合训练窗口。曲线若只在零附近无趋势地波动，就说明没有可学的信号，最高点只是噪声碰巧达到峰值的位置。两种情况都能产生看似不错的最大值，因此不能凭最高验证 IC 评判检查点。本篇发布全部十个检查点，而非只发布得分最高的一个。
#
# 每个标签单独成图，各用自己的纵轴刻度。若一个预测期限有信号可学，另一个没有，共用坐标轴会使两者的表现挤在一条模糊的带状区域内，难以分辨。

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
        f"{label} at epoch {last_checkpoint}: mean {ic.mean():+.4f}, {spread}, "
        f"{(ic < 0).sum()} of {ic.len()} folds negative"
    )

by_fold[panel_labels[0]]

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **在两个标签上，网络在每个已发布检查点的截面排序都优于线性映射。** 预设训练日程在第 50 轮结束，此时主标签和五日标签的平均验证 IC 分别为 **+0.072** 和 **+0.046**。[`11b_ipca`](11b_ipca.ipynb) 的对应数值为 **+0.041** 和 **+0.035**，[`11a_pca`](11a_pca.ipynb) 则为 **-0.033** 和 **+0.010**。这一比较覆盖整个检查点序列：主标签的十个检查点介于 +0.058 与 +0.080 之间，全部高于 IPCA 的 +0.041。五日标签的领先幅度并不一致。最早的检查点在第 5 轮，IC 为 +0.035，与 IPCA 的 +0.035 无法区分；后续九个检查点则介于 +0.040 与 +0.052 之间。（译注：按原文报告的数值，五日标签在第 5 轮与 IPCA 持平，因此数据并不支持段首所说的“每个已发布检查点都优于线性映射”。）
#
# **检查点曲线不足以确定应在哪一轮停止训练。** 主标签十个检查点的最高与最低 IC 相差 0.022。最后一个检查点的八个折分别得到 +0.018、-0.023、+0.073、+0.169、+0.160、-0.079、+0.149、+0.110，折间标准差为 0.092，是上述跨度的四倍。得分最高的是第 45 轮，IC 为 +0.080，比前一个检查点高 0.019，只相当于同一检查点折间标准差的五分之一。单看这张表，无法判断某一轮确实值得停止训练，还是它碰巧在这八个折上取得了好分数。因此本篇发布全部十个检查点，下游也不得依据验证 IC 从中择优。
#
# **所有检查点都没有发生预测退化，这一点必须核查。** 主标签每一行的 `ic_n_days` 都是 1,995，五日标签每一行都是 2,011，均达到相应标签的全部可用日期数，因此二十个已发布模型的 `full_coverage` 均为真。若网络对各只基金的预测趋于相同，部分日期就会被排除在均值计算之外，使该行与相邻行使用不同的样本。两个标签在训练日程的十个检查点上都没有出现这种情况。
#
# **这些结果为本模型族的后续比较提供了什么参照？** 三个成员都在同一面板、同一组折上拟合，相邻两个模型各改变一项。PCA 不读取特征，IPCA 通过线性映射读取 71 列特征，本篇模型则通过网络读取这些特征。在主标签上，引入特征作为条件使 IC 约提高 +0.074，再用网络取代线性映射，IC 又提高约 +0.031。第二次提升确实存在，但小于第一次。为此需要设定网络架构和训练日程、保存十个检查点并使用 GPU，而线性求解器只需设定迭代次数上限和容差。[`13_model_analysis`](13_model_analysis.ipynb) 将结合其他所有模型族来衡量这一取舍。
#
# **已知局限。** 网络架构、瓶颈宽度和训练日程都在 `case_studies/config/cae/cae.yaml` 中预先声明，未经搜索，因此这里的结果只能说明这个网络表现如何，无法说明它就是合适的网络。训练在第 50 轮停止，但没有证据表明就该在这一轮停止。八个折中，主标签有两折 IC 为负，五日标签有一折为负。折间离散程度与 IPCA 基本相同（0.092 对 0.099），因此改善体现在平均值上，单个折的表现并未变得更可靠。面板从第一折的 96 只基金缩减到最后一折的 90 只。已发布的结果来自 CUDA；读者在 CPU 上重新拟合会得到不同的数值，结果以不同标识并列登记。这里的所有数值都来自验证折，而案例进行到本篇时，这些验证折已经被反复查看过。

# %% [markdown]
# **下一步**：[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 完全放弃两步结构，直接对截面定价；[`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 则去除因子解释，直接从瓶颈预测收益，是本族唯一不依赖核心因子假设拟合的成员。它与这里的网络也有区别：更深、更宽，学习率是本模型的十分之一。因此两者不构成严格的受控比较，后一本笔记本也不会如此解读。
