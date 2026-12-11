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
# <a id="sp-500-equityoptions-patched-attention"></a>
#
# # 标普 500 股票与期权：分块注意力
#
# [`09_dl_lstm`](09_dl_lstm.ipynb) 拟合了两种逐个读取窗口内观测值的序列架构：一种使用无记忆的线性映射，另一种通过门控机制沿窗口传递记忆。本笔记本拟合训练菜单中声明的第三种架构，它用另一种方式读取同一个窗口。
#
# **分块 Transformer 将窗口切成连续的数据块，把每个块视为一个词元。** 六十个观测值由此变成少数几个块，注意力在这些块之间计算，无须遍历六十个时间步。这带来两个结果。首先，注意力可以直接将每个块与其他每个块比较，因此窗口首尾之间的关系无须像在循环模型中那样逐步传递才能保留下来。其次，注意力层接收的序列很短，正因如此，在这么长的窗口上计算注意力的成本才可以接受。
#
# **分块大小是这项建模要做的选择，它决定了模型观察序列的粒度。** 每个块内的观测值在进入注意力层前就已汇总，因此，比块更精细的结构只有在汇总后仍被保留，才能被注意力层利用。较大的块能缩短序列，但会损失分辨率；较小的块能保留分辨率，同时也增加了注意力需要比较的块数。
#
# **只有一个标签声明使用这种架构，这限制了本笔记本能得出的结论。** 菜单只为主标签声明了 `patchtst`，因此，与同族其他架构不同，这个模型集合在另外两个目标上没有对应的结果行。单凭这里的结果，无法区分哪些表现源于架构，哪些表现源于这个特定目标所偏好的预测模式。第 1 节直接列出菜单的实际声明，无须预先假定。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明窗口在进入注意力层之前如何分块，以及增大块会牺牲什么。
# - 解释为什么逐个比较原始时间步的注意力计算成本难以承受，而按块计算则可行。
# - 解读样本外排序准确性随训练轮次变化的曲线，区分仍在学习的模型与已经开始过拟合训练窗口的模型。
# - 说明单标签模型集合无法证明什么，以及需要多个标签的比较在哪里进行。
#
# **书中参考**：第 13 章第 13.6 节介绍时间序列的注意力机制与 Transformer 架构；第 6 章第 6.7 节（搜索过程的核算与运行日志记录）介绍本笔记本写入的运行日志。
#
# **前置条件**：[`05_evaluation`](05_evaluation.ipynb) 确定了滚动前推验证的各折，[`09_dl_lstm`](09_dl_lstm.ipynb) 拟合了已声明的 `deep_learning` 模型族中的其余架构。本配置与它们使用相同的回看长度和训练轮次安排。
#
# **写入内容**：一条训练运行记录，以及每个训练轮次检查点对应的一套完整验证预测。结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，归入一个有名称的模型集合。该集合与 `09_dl_lstm` 的集合合在一起，覆盖了所声明的整个模型族。**模型筛选在 [`14_backtest`](14_backtest.ipynb) 中进行，本笔记本不做筛选。**

# %%
# 中文说明
# 在滚动前推验证的各折上拟合期权分析中声明的分块 Transformer 模型集合。
"""Fit the declared option-analytics patched-transformer population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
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
SUPERSEDES_POPULATION: str = "af58ce93d6d2"
DEVICE: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="10_dl_patchtst",
)

# %% [markdown]
# <a id="1-which-labels-and-which-model"></a>
#
# ## 1. 使用哪些标签和哪个模型
#
# `declared_labels` 列出训练菜单中声明了 `deep_learning` 的所有标签。下面的配置表只列出该菜单中指定 `patchtst` 的条目。两者的范围不同，这给本笔记本带来一个限制：同族其他架构在三个回归标签上都有声明，而这个架构只在其中一个标签上有声明。
#
# `patch_size` 表示多少个连续观测值组成一个词元，`d_model` 表示每个词元的嵌入表示维度，`n_heads` 表示有多少个注意力头并行执行比较，`n_layers` 表示序列要经过多少层这样的模块。`lookback` 与同族其他架构相同，因此输入窗口与 `09_dl_lstm` 读取的窗口相同，两个模型集合之间的差异来自架构，而非样本。
#
# `n_epochs` 和 `checkpoint_interval` 由预设配置给出，不在这里设定，因为它们决定了该配置应生成多少套预测：训练 100 轮，每 5 轮保存一次，就有 20 套预测。如果一次运行悄然缩短了训练轮数，就会以相同的名称发布不同的模型集合。

# %%
declared_labels(study, "deep_learning")

# %%
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=["patchtst"],
)
declared = load_model_configs(study, "deep_learning", config_names=["patchtst"])
if not configs.height:
    raise RuntimeError("no declared label names patchtst under deep_learning")
configs

# %% [markdown]
# `LABELS` 会将运行范围缩小到菜单声明范围的一部分，这样的运行所声明的成员与已发布模型集合的成员不同。模型集合一经写入便不可更改，因此，缩小范围的运行必须以自己的名称发布，不能用已发布集合的名称登记不完整的快照。
#
# 同一个单元格还会检查设备。在 GPU 和 CPU 上训练同一个网络时，求和的累加顺序不同，最终得到的权重也不同。因此，设备决定了拟合出的模型，必须计入计算标识本身，而非仅作为附加信息记录。请求使用 GPU 时，运行程序会拒绝以 CPU 替代，以免用已发布的名称发布不同的模型。因此，如果机器没有 NVIDIA 显卡，本笔记本会在下一个单元格停止；要在这台机器上拟合同一配置，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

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
        f"which is not the declared patchtst catalog on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the patched-attention population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declaration-to-the-data"></a>
#
# ## 2. 将配置声明与数据对应起来
#
# 菜单条目指定要拟合哪个网络。它没有说明当前有哪些特征列、滚动前推验证的各折如何划分，或哪些股票代码与日期的组合同时具备特征行和标签。对于序列模型，它也没有说明哪些组合具备完整的历史回看窗口。**解析**请求会查明所有这些信息，且不拟合模型，因此可以在训练开始前检查执行计划。
#
# - **`eligible_rows` 低于表格模型族在同一标签上报告的行数。** 每次预测都需要一个完整且没有缺口的历史观测窗口，因此，上市时间太短、尚未积累足够观测值的股票，以及窗口内缺少交易日观测值的时段，都会被排除。这个行数应与 `09_dl_lstm` 针对该标签报告的行数一致，因为两者使用相同的回看长度。如果行数不同，就说明两个模型集合使用了不同的评估样本，结果不能直接比较。
# - **`folds` 等于滚动前推划分的次数**，这些划分由 `05_evaluation` 确定。
# - **`validation_start` 和 `validation_end` 界定开发样本的起止日期。** 末尾的留出集不得出现在这里：它只在案例研究结束时评估一次。
# - **`checkpoints` 给出保存检查点的训练轮次**，将检查点数乘以行数，即可得到本笔记本即将创建的候选模型数。
#
# 每行的 `training_hash` 是该次计算的标识，由所有可能改变结果的因素共同确定，其中包括设备、回看长度和分块大小。[`RUN_LOG.md`](../RUN_LOG.md#identity) 列出了构成这一标识的各项要素。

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
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 依次处理各折。在每一折中，它将训练数据切成相互重叠的窗口，每个窗口只包含一只股票的数据，并在要预测的时间戳之前结束。它将缺失的特征值替换为零，并对每一列做标准化：均值和尺度都用训练行估计，再原样用于验证数据。随后，它按声明的轮数训练，每五轮保存一组权重，再用每组已保存的权重为该折的验证行生成预测。
#
# **窗口始终只包含一只股票，且只读取当时可观测的信息。** 每次预测所依据的观测值都来自该股票本身。这些观测并不限于训练窗口：每只股票都用紧邻验证期之前的数据行初始化验证所需的历史记录，较晚的验证日期也会读取较早的验证行。读取的是在预测时间戳已经可用的特征值，绝不会用到预测所覆盖区间的标签。各折为标签设置的隔离间隔始终得到遵守。
#
# 这次调用发布的是一个**模型集合**，即一份有名称、不可更改的预测集清单。清单列出将要生成的各套预测，在首次拟合前就已根据解析后的规格确定。运行结束时，每个成员都必须存在且完整。因此，只要有一个成员失败，整个调用就会失败，不会发布缺少成员的集合。已完成的结果仍保留在登记表中，重新运行时只训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行所替代的模型集合的哈希值。由于这是该名称下的第一代集合，这里为空。凡是改变训练标识的调整，包括更改训练轮次安排、回看长度、分块大小或设备，都会在同一名称下产生不同的模型集合。如果未指明新集合替代的是哪个快照，登记表就会拒绝写入。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-patchtst-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：共 `{len(execution.runs)}` 个配置：本次训练 `{len(execution.runs) - reused}` 个，读取已有结果 `{reused}` 个
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：模型集合 `{population.name}`：共 `{len(population.members)}` 套预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每行对应一个训练轮次检查点。`ic_mean` 表示**信息系数**：在每个验证日期，分别按模型预测值和随后的实际收益率对股票排序，计算两种排名的相关系数，再对验证期内的每日相关系数取平均。零表示两种排名没有相关性。
#
# `ic_n_days` 表示能够算出相关系数的验证日期数。如果网络已趋于稳定，在某一天给每只股票的预测值都几乎相同，这一天的预测就缺乏足以排序的差异，计算平均值时会剔除该日期。因此，如果某个检查点可评估的日期较少，其 `ic_mean` 所依据的样本就与相邻检查点不同。`full_coverage` 标记覆盖了该标签所有可用日期的结果行。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "direction_label",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort("label", "checkpoint_value")
    .join(configs.select("config_name", "label", "params"), on=["config_name", "label"], how="left")
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("patched-attention execution returned a partial prediction set")
if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population declared before fitting")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 显示文字：共 `{catalog.height}` 个候选模型，覆盖 `{len(present)}` 个标签
print(f"{catalog.height} candidate models across {len(present)} label(s)")
# 显示文字：本次是否拟合了主标签：`{primary in present}`
print(f"primary label fitted here: {primary in present}")
catalog.select(
    "label",
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "full_coverage",
)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮数的影响
#
# 曲线描绘了样本外 IC 随训练轮数增加而发生的变化。它能区分两种情况，而只看训练结束时的一个数值无法做到这一点。
#
# 如果曲线先升后降，最优点就位于训练过程之中：网络起初仍在学习，随后开始过拟合训练窗口，导致验证折上的表现下降。如果曲线只是在零附近无趋势地波动，就说明从一开始就没有可学的信号，最高点只是噪声碰巧达到峰值的位置。两种曲线都能产生一个看起来不错的最大值。因此，不能凭最大值评判配置，也应登记每个检查点，而非只登记表现最好的那个。

# %%
curve = catalog.filter("full_coverage").sort("label", "checkpoint_value")
fig = go.Figure()
for label in sorted(set(curve.get_column("label"))):
    rows = curve.filter(pl.col("label") == label).sort("checkpoint_value")
    fig.add_trace(
        go.Scatter(
            x=rows.get_column("checkpoint_value").to_list(),
            y=rows.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=label,
            line=dict(color=COLORS["blue"] if label == primary else COLORS["recede"], width=2),
            marker=dict(size=5),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：平均 IC（验证集）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：已完成的训练轮数
fig.update_xaxes(title_text="Training epochs completed")
# 显示文字：验证集 IC 随训练轮数的变化
fig.update_layout(
    title="Validation IC against training epoch",
    height=460,
    width=880,
    margin=dict(t=90),
)
# 曲线的取值范围及其相对零线的位置由数据表决定，因此图表说明直接给出统计结果，避免断言曲线具有下次运行未必能重现的形状。
spans = "; ".join(
    "{} spans {:+.4f} to {:+.4f} with {} of {} checkpoints above zero".format(
        row["label"], row["lo"], row["hi"], row["above"], row["total"]
    )
    for row in curve.group_by("label")
    .agg(
        lo=pl.col("ic_mean").min(),
        hi=pl.col("ic_mean").max(),
        above=(pl.col("ic_mean") > 0).sum(),
        total=pl.len(),
    )
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示验证集平均信息系数随已完成训练轮数的变化，每条线对应一个已拟合的标签，虚线表示零值。根据数据表统计：`{spans}`。
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epochs completed, one "
    f"line per fitted label with a dashed zero line. Counted from the frame: {spans}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要留意什么
#
# **单标签模型集合无法区分架构和目标各自的影响。** 同族其他架构都在三个标签上拟合，因此，如果某种规律在三个标签上都成立，它就能为判断架构本身的表现提供证据。这里只有一个标签，无论曲线如何变化，它反映的都是这个架构在这个特定目标上的表现。若将其解读为分块注意力的一般规律，就超出了单个标签所能提供的证据范围。
#
# **本笔记本没有搜索分块大小。** 配置只声明了一种分块大小，拟合时也只用了这个值，因此无法据此判断较粗或较细的分块能否更好地提取期权曲面中的信息。要让本笔记本回答这个问题，需要增加第二个预设配置，并将其列入该标签的 `deep_learning` 菜单。目前，分块大小只是一个固定假设，尚未经过检验。
#
# **本笔记本不做模型筛选。** 每个检查点都会登记，哪些能进入下一阶段，由 [`14_backtest`](14_backtest.ipynb) 根据验证期回测中扣除成本后的夏普比率决定。
#
# **下一步**：[`11_latent_factors`](11_latent_factors.ipynb) 转向潜在因子模型族，[`13_model_analysis`](13_model_analysis.ipynb) 则比较迄今已拟合的所有模型族。
