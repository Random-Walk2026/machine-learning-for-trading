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
# <a id="option-analytics-conditioning-one-forecast-on-another"></a>
#
# # 期权分析：以一个预测为条件解读另一个预测
#
# [`06_linear`](06_linear.ipynb) 指出了本案例区别于书中其他所有案例的地方。这里的特征并非记录各只股票过去发生了什么，而是反映期权市场愿意为一份收益取决于股票未来表现的合约支付多少。隐含波动率、看跌与看涨期权之间的波动率偏斜、期限结构的斜率、隐含方差与已实现方差之差，每一项本身都是预测，作出预测的人为此押上了真金白银。
#
# 带惩罚项的线性模型问的是，这些预测的加权和能否给股票做横截面排序。梯度提升问的是另一个问题，对波动率曲面而言，这个问题更自然。决策树可以在一个特征划定的区域内按另一个特征继续划分，因此能表达这样的条件关系：“期限结构向上倾斜时，对偏斜作一种解读；期限结构倒挂时，则作另一种解读。”从业者在实践中正是这样解读波动率曲面的。线性模型只有在有人预先将两列特征相乘后，才能识别这种关系。
#
# 模型能学到什么程度取决于三个设置，本笔记本会逐一改变这三项：
#
# - **模型容量**由 `num_leaves` 设定，决定一棵树能把特征空间划分得多细，从而决定它能同时表达多少个这样的条件。
# - **损失函数**决定怎样衡量“预测错了多少”。采用平方误差时，每个观测对损失的贡献等于其误差的平方；绝对误差和 Huber 损失则不采用这种计法。股票五日收益率分布有尾部，而这里的评价指标是秩相关系数，因此平方误差和评价指标对拟合的要求并不相同。
# - **何时停止**由树的数量决定。提升模型在每次迭代后都能用于预测，因此，每种配置都在自身训练过程中的十个时点评分，**检查点是配置的一部分，而非拟合过程中的一个细节。** 三个回归标签各声明十五种配置，每个标签有 150 个候选模型；两个分类标签各声明五种配置，每个标签有 50 个候选模型。
#
# 验证共分两折，其中一折使用 2020 年的数据。这个期权分析数据集的可用历史较短，因此 `05_evaluation` 设定的前推验证窗口少、跨度大。读表时要记住，几百个候选模型只在两个窗口上接受了评估。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 结合波动率曲面，具体说明树集成能表达哪些带惩罚项的线性模型无法表达的关系。
# - 解释为什么提升模型在每个检查点都会产生一个结果，而线性模型总共只产生一个结果，以及这对统计候选模型数量有何影响。
# - 解读样本外信息系数随树的数量变化的学习曲线，判断表面上的峰值是转折点，还是十个带噪声的读数中的最高值。
# - 说明为什么损失函数的选择反映了对标签分布尾部的判断，并将其与基于排名的指标所看重的表现联系起来。
# - 判断当特征本身就是预测时，用这些特征构建模型能否提供额外信息。
#
# **书中参考章节**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索计数与运行日志）介绍了本笔记本写入的运行日志。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定前推验证的各折，[`06_linear`](06_linear.ipynb) 已拟合用来与本组模型比较的线性模型组。
#
# **写入内容**：每种配置对应一次训练运行，每个配置与检查点的组合对应一套完整的验证预测。这些结果记录在 `run_log/registry.db` 中以及 `run_log/training/` 和 `run_log/predictions/` 目录下，归入一个有名称的模型组。[`14_backtest`](14_backtest.ipynb) 读取该模型组，根据验证期回测的夏普比率进行选择。**模型选择在那一步进行，本笔记本不作选择。**

# %%
# 中文说明
# 在前推验证的各折上拟合已声明的期权分析梯度提升模型组。
"""Fit the declared option-analytics gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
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
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="07_gbm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 这里沿用线性模型笔记本中的标签。两个模型组之所以可比，正是因为它们针对同一组标签进行拟合：模型族不同，预测目标相同。`fwd_ret_5d` 是股票在决策日后五个交易日内的总收益率；`fwd_ret_10d` 是十个交易日内的总收益率；`fwd_ret_risk_adj_5d` 将五日收益率除以其自身离散程度的度量；两个 `fwd_dir_*` 标签分别取五日和十日收益率的符号。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# `config/training/{label}.yaml` 的配置清单在 `gbm:` 下列出了 15 种具名配置，每种都对应 `case_studies/config/lgb/` 中的一个预设。配置网格由两个维度交叉组合而成：
#
# - **五档模型容量。** `default` 使用库默认的叶节点数，其余四档分别固定为 7、15、31 和 63。叶节点数直接决定一棵树能把特征空间划分得多细。在这里，它决定模型能否表达曲面上的条件关系：期限结构向上倾斜时，对偏斜作一种解读；不向上倾斜时，则作另一种解读。这是期权衍生信号的自然形式，线性模型只有在有人预先构造交互项列后才能表达这种关系。
# - **三种目标函数。** `mse` 最小化平方误差，`mae` 最小化绝对误差。`huber` 在残差较小时表现得像平方误差，残差超过阈值时则表现得像绝对误差，阈值由每一折自身标签的离散程度确定。
#
# 所有配置的提升迭代次数和学习率都相同，因此可以单独考察模型容量和损失函数的影响，不会与训练时长的影响混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都可以缩小拟合范围，而缩小范围的运行所声明的成员与标准模型组不同。模型组一经写入就不可更改，因此这样的运行必须使用自己的名称发布。否则，在新的工作区中，不完整的快照会以标准模型组的名称登记；如果完整模型组已经存在，注册表就会拒绝登记。将载入的各行与声明的完整目录比较，就能发现上述任一设置是否缩小了范围，并立即给出提示，无须等到几个单元格之后才看到一条关于哈希值的消息。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )


# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据绑定
#
# 解析请求时，程序读取标签和特征文件，计算各折的边界，确定每次拟合具体要预测哪些行，并为依赖数据的参数算出实际使用的数值。Huber 损失的阈值就是其中之一：它等于训练标签标准差的一定比例，因此每一折的阈值都由该折自身的数据算出，数值也各不相同。
#
# 此处尚未拟合模型，可以先检查计划。需要检查四项：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 这三列各自在所有行中的取值都一致。** 如果某一行有差异，说明该配置与相邻配置使用了不同的评估样本。
# - **`folds` 在所有行中都相同**，且等于前推验证的划分次数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的起止范围**，末尾的留出集完全不在其中。
# - **`checkpoints` 是本计划与线性模型计划的区别所在。** 它表示每种配置会在多少个训练状态下发布预测。将它乘以行数，就得到本笔记本即将创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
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
# ## 3. 拟合模型组
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它逐折执行以下步骤：
#
# 1. 取出该折训练窗口内的数据行；
# 2. 将设计矩阵转换为 LightGBM 使用的数值精度，并保留缺失值。树会把缺失值分配到相应的分支，如果在这里用中位数填补，就等于把一个从未观测到的值交给模型；
# 3. 按声明的迭代次数拟合提升模型；
# 4. 在每个检查点，仅使用截至该次迭代已建好的树，对该折的验证数据行进行预测。
#
# 正是第 4 步让一次拟合能够产生多个结果。对于每个检查点，将各折的预测拼接成一条覆盖整个验证期的序列，每条序列都单独登记为一套预测，并拥有自己的标识。
#
# 准备一折数据包括按窗口切片和清理数据行，这些操作只取决于数据，与模型无关，因此同一标签的各个配置所需的准备工作相同。何时准备取决于运行所走的路径。对于梯度提升，**各折数据是在解析请求时准备的**：`resolve_model_request` 调用 `prepare_gbm_folds_from_mds`，再将准备好的各折数据交给拟合步骤，拟合时只读取这些数据。因此，上面的单元格为了展示计划，会在调用拟合函数前解析所有请求，为每个配置分别准备一套数据折，并将所有数据折同时保存在内存中。如果改为向 `run_model_population` 传入尚未解析的请求，就会走 `case_studies/utils/gbm.py` 中的批处理路径：只准备一套数据折，用它遍历整个配置网格，内存中每次只保留一折。选择哪条路径取决于面板数据的大小。对于这里的面板，查看计划值得付出这部分内存开销。
#
# **这次调用发布的是一个模型组**：在首次拟合之前，就将即将生成的各套预测写成一份有名称、不可更改的清单。运行结束后，清单中的每个成员都必须存在且完整，这样后续比较的对象才有明确的界定。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-gbm-validation-v1"
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

# 显示文字：已拟合 `{len(execution.runs)}` 种配置
print(f"{len(execution.runs)} configurations fitted")
# 显示文字：模型组 `{population.name}`：`{len(population.members)}` 套预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不作修改而重新运行本笔记本，只需花费读取数据的时间。程序会根据输入重新推导每个标识，注册表中已有匹配的记录，因此运行程序会直接返回已存储的结果，无须再次拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行，请在工作区中打开本研究。工作区有自己的注册表和产物，但读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_5d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合配置清单中声明的一个子集。要拟合新的配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在相应标签的配置清单中将 `leaves_127_huber` 列在 `gbm:` 下。编辑已有预设会改变该配置的标识，因此其结果会登记为新的一行，与旧记录并存，不会覆盖旧记录。其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每种配置、标签和检查点的组合各占一行。`ic_mean` 是**信息系数**：在每个验证日，分别按模型预测值和随后实际取得的收益率对股票排序，计算两个排名的相关系数，再对整个验证期的每日相关系数取平均。
#
# 表格先按标签排序，再按 IC 排序。每个标签分块的首行，正是本笔记本要指出的陷阱。对任一标签而言，首行是遍历整个配置网格、每种配置各取十个检查点后得到的最大值。如果把它看成一次实验的结果，就会把停止时点对成绩的贡献也归功于模型。下文会先衡量这部分贡献有多大，再从排名中得出结论。
#
# **下文所有计数和汇总都以 `(label, config_name)` 为键，不能仅使用配置名称。** 名称只在单个标签的配置清单内唯一，跨标签就可能重名：这里的三个回归标签都声明了 `leaves_15_mae`。如果按名称分组，就会将同名配置在不同标签上的结果取平均，还会把各标签的学习曲线接成一条线，从一个标签的最后一个检查点折回到下一个标签的第一个检查点。
#
# 评估覆盖度时，以每个标签自身可评分的最大验证日期数为准。不同标签可供评分的日期数本就不同：十日前瞻窗口比五日前瞻窗口更早耗尽可用的后续数据。因此，若统一采用一个全局最大值，就会把某个标签下的所有结果都标记为不完整，而原因与模型毫无关系。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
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
).sort(["label", "ic_mean"], descending=[False, True])

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将其排在首位。如果一次子集运行没有包含主标签，则按实际拟合的标签排列子图，不用缺席的主标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
pairs = catalog.select("label", "config_name").unique().height
# 显示文字：`{catalog.height}` 个候选模型：`{pairs}` 个标签与配置组合
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
# 显示文字：每个组合有 `{catalog.n_unique('checkpoint_value')}` 个检查点，共涉及 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 配置网格在各标签上的表现
#
# 只有在同一次运行中拟合所有声明的标签，本笔记本才能进行下表中的比较。所有标签使用的特征和验证折都相同。三个回归标签还共用一份含十五种配置的清单，网格相同，因此这三行之间唯一变化的是预测目标。两个 `fwd_dir_*` 标签另有一份含五种配置的清单，因为平方误差目标并不针对二元结果。应将这两行相互比较，并分别与对应的回归标签比较，不要把它们当作同一次网格搜索中额外的两个成员。通过 `configurations` 和 `candidates` 两列可以看出区别。
#
# 每一行都有 `ic_mean`，因此所有标签都能按同一尺度比较。`auc_mean_daily` 也可以用于这样的比较，`direction_label` 标明评分所依据的标签：分类行按自身标签评分，该列留空；回归行本身没有类别，因此将其预测作为排序信号，按声明的对应方向标签评分，即 `fwd_ret_5d` 对照 `fwd_dir_5d`，`fwd_ret_10d` 对照 `fwd_dir_10d`。因此，可以用这一指标比较回归行和对应的分类行。`fwd_ret_risk_adj_5d` 没有声明对应的方向标签，也就没有 AUC；这里的空值表示未计算，不代表零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_dates=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量有何影响
#
# 每条曲线都位于其标签对应的子图内，展示一种配置的样本外 IC 如何随树的增加而变化。设置检查点这一维度就是为了画出这张图，从而区分仅凭训练结束时的一个数值无法区分的两种情况。
#
# 先升后降的曲线在首末两个检查点之间达到最优值：模型起初仍在学习，随后继续拟合训练窗口，验证折上的表现开始下降。围绕零上下波动且没有趋势的曲线，则表明模型从一开始就没有可学的信号，最高点只是噪声恰好达到峰值的位置。这一区别很重要，因为两者都能产生一个看似不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    "binary": COLORS["slate"],
}


def objective_of(name: str) -> str:
    # 中文说明
    # 从声明的配置名称中读出损失函数。
    #
    # 遇到无法识别的名称时，应抛出异常，而不是使用默认值。分类标签声明的是 `*_binary` 配置。此前使用默认值 `mse`，导致这些配置被画成了平方误差对应的颜色，而图例却标明颜色代表损失函数。
    """Read the loss function out of a declared configuration name.

    Raising on an unrecognised name rather than defaulting is the point. The classification
    labels declare `*_binary` configurations, and a default of `mse` drew them in the
    squared-error colour under a legend that said the colour was the loss function.
    """
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
drawn_objectives: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for config_name in members:
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 按损失函数设置图例项，不为每种配置单列一项：这里要用颜色区分损失函数，列出五十五条曲线的名称反而会淹没这一信息。
                    showlegend=objective not in drawn_objectives,
                    line=dict(color=color, width=1.5),
                    opacity=0.75,
                ),
                row=row,
                col=1,
            )
            drawn_objectives.add(objective)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
# 显示文字：不同损失函数和标签下，验证期 IC 随提升迭代次数的变化
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=260 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 哪些子图的数值高于零取决于表中数据，因此替代文本直接读取该表。过去本笔记本只拟合一个标签，当时把整张图描述为位于零线下方是准确的。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['candidates']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
# 显示文字：折线图展示验证期平均信息系数随提升迭代次数的变化，每条线代表一种配置，颜色表示损失函数：深藏青色代表平方误差，金色代表绝对误差，铜色代表 Huber 损失，石板灰色代表分类标签声明的二元分类目标函数。每个标签各占一幅子图，共用迭代次数轴，每幅子图都用虚线标出零线。根据数据表统计：`{side_text}`。每幅子图中的曲线都上下波动，并未一同升至某个峰值后回落。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber, slate for the binary objective the classification labels declare. "
    "One panel per label, sharing the iteration axis, each with a dashed zero line. Counted from "
    f"the frame: {side_text}. Within any one panel the lines wander up and down rather than "
    "rising to a common peak and falling away.",
)

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 结果差异是否由损失函数决定
#
# 曲线按目标函数着色，因为这个维度背后有明确的机制。如果厚尾主导了平方误差目标下的拟合，三种颜色的回归曲线就应当分开，而且随着树的增加分得越来越开，因为每棵新增的树拟合的都是此前各棵树留下的残差。
#
# 下图取每种配置的最终状态，去掉了检查点这一维度，因此各配置是在相同训练量下比较的。这种比较无须事后作任何选择。所有子图都按同一顺序排列配置，即按它们在主标签上的排名排列。因此，如果某幅子图中的数值没有依次下降，就说明该标签下各配置的排名与主标签不同。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 用于匹配不同列的坐标轴，因此只有一列时它不起作用，各子图会分别缩放以填满自身绘图区。将每一行的纵轴与第一行匹配，各标签才会使用相同的纵轴刻度，这也正是将子图上下排列的目的。
fig_obj = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    # 分类标签声明了自己的配置；绘图时保留这些配置，并将其排在按共用顺序排列的配置之后，以免漏画。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                objectives[objective_of(name)] for name in panel.get_column("config_name")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_obj.update_yaxes(matches="y", row=row, col=1)
# 显示文字：配置（按在 `{order_label}` 上的排名排列）
fig_obj.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：决定网格结果位于零线哪一侧的是标签，而非损失函数
fig_obj.update_layout(
    title="The label sets which side of zero the grid sits on, not the loss function",
    height=260 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
# `side_text` 统计了所有检查点；这张图只展示一个检查点，因此要单独计数，不能沿用更大范围内的统计结果。
final_side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in (
        final.group_by("label")
        .agg(
            configurations=pl.len(),
            n_positive=(pl.col("ic_mean") > 0).sum(),
        )
        .sort("label")
        .iter_rows(named=True)
    )
)
# 显示文字：柱状图展示最后一次提升迭代时的验证期平均信息系数，每个标签各占一幅子图，共用同一纵轴刻度。柱子的颜色表示损失函数，各子图中的柱子均按配置在主标签上的排名排列。每幅子图中，不同颜色在各个名次间交错分布，没有聚集成组，表明损失函数并不决定网格中各配置的排名。在此检查点统计：`{final_side_text}`。每幅子图都用虚线标出零线。
show_plotly_with_alt(
    fig_obj,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per label on one shared vertical scale, bars coloured by loss function and held in "
    "the primary label's ranking order in every panel. Within a panel the colours are "
    "interleaved across the ranking rather than grouped, so the loss function does not order the "
    f"grid. Counted at this checkpoint: {final_side_text}. Each panel carries a dashed zero "
    "line.",
)

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点对每种配置的 IC 有多大影响
#
# 每个标签与配置的组合对应一个数值：该组合在自身十个检查点上的 IC 极差。根据这个量，可以判断停止时点是否值得仔细选择，还是说这种选择实际上取决于噪声。如果某种配置在自身训练过程中的 IC 变化幅度超过不同配置之间的 IC 差距，那么决定其排名的是检查点，而非模型本身。这两个量都在同一标签内计算，因为将单次运行内的极差与跨标签的极差作比较，衡量的是两种不同的差异。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("checkpoint_range", descending=True)
)
checkpoint_vs_grid = (
    spread.group_by("label")
    .agg(median_checkpoint_range=pl.col("checkpoint_range").median())
    .join(
        final.group_by("label").agg(
            across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min()
        ),
        on="label",
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_checkpoint_range") > pl.col("across_configurations")
    )
    .sort("label")
)
# 显示文字：在完成 `{final_iteration}` 次提升迭代时进行比较
print(f"compared at {final_iteration} boosting iterations")
checkpoint_vs_grid

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 哪些结果值得留意
#
# **查看任何排名之前，先看 `checkpoint_dominates`。** 如果各次训练中 IC 极差的中位数超过了整个配置网格在最终检查点的 IC 极差，那么该标签下的配置之所以排名第一，取决于测量时训练恰好进行到了哪一步，而非模型本身的特性。这个排名确实给出了已登记候选模型的次序，`14_backtest` 也会从所有这些候选模型中进行选择，但它不能证明某个配置优于另一个。
#
# **网格中有多大比例的候选模型取得正 IC，取决于标签，而非网格本身。** 将 `by_label` 中的 `n_positive` 与 `candidates` 对照来看：三个回归标签共用同一份配置清单、同一组特征和相同的折划分，但各标签下 IC 为正的候选模型占比并不相同。变化的是用哪个目标来评判排序。这并不表示标签之间的差异大于网格内部的差异。对照同一张表中的 `best_ic` 和 `worst_ic` 就能看到，单是其中一个回归标签，其候选模型的 IC 极差就超过了全部五个标签各自排名第一的模型之间的 IC 极差。同一张表反映了两个不同的现象：配置网格体现的是 IC 的变化幅度，标签影响的是 IC 的正负。线性模型笔记本也得出了同样的结论。这一点很重要：两个表达能力迥异的模型族，对于这些特征能按哪个目标给股票排序，给出了一致的答案。这表明原因在于目标本身，而非其中某个模型。
#
# **这些特征预测的是离散程度，而非方向；这组标签可以检验这一判断。** 隐含波动率反映市场预期的分布宽度，偏斜反映分布的不对称程度，期限结构反映这些特性如何随期限变化，方差风险溢价则反映市场为承担这种风险要求多少补偿。这些特征都不直接预测*均值*，而远期收益率恰恰对应均值。风险调整后收益率用分布宽度的一项度量去除这个均值，因此，如果一组特征能很好地预测分布宽度，那么用它按风险调整后收益率给股票排序，效果应当优于按原始收益率排序。`by_label` 表中的数据可用来检验这一预期。
#
# **不同损失函数的结果没有明显分化，这一点值得指出。** 在标签具有厚尾的案例中，三个回归目标函数的表现有稳定的次序：Huber 最好，绝对误差其次，平方误差最后。这是因为平方误差会让模型着重拟合极端值，而排序指标并不会因此给出更高的分数。这里，代表不同目标函数的颜色在排名中交错出现。这正是对照起到的作用：这里的标签是股票数日内的收益率，相比卖出跨式期权组合或永续合约的收益率，其分布尾部较轻；当尾部较轻时，目标函数的选择就不再重要。如果读者从本书另一本笔记本中得出了“始终优先使用 Huber”的结论，那么本例说明了这条规则的适用边界。
#
# **样本只有两折，其中一折的验证期是 2020 年。** 上述每个数值都是在这段较短的数据历史中，对两个验证窗口取平均得到的。其中一个窗口覆盖的那一年，期权波动率曲面的表现与样本中的其他任何一年都不同。这足以说明效应不大，却不足以刻画该效应的特征。无论哪个标签领先，这一判断对它和其他标签都同样适用。
#
# **以上分析没有选定任何模型。** IC 衡量预测能否正确地给股票排序，并不衡量据此交易的策略在计入成本和换手影响后能否盈利。[`14_backtest`](14_backtest.ipynb) 会根据验证期回测的夏普比率，从刚刚发布的候选模型集合中进行选择，检查点也是选择的一部分。
#
# **已知局限。** 样本只有两折。这里的 IC 是每日秩相关系数的平均值，未对多日收益率窗口重叠造成的序列相关性作调整，因此只用于诊断，不能当作统计检验。配置网格固定学习率，只改变模型容量和损失函数。此外，所有数值都来自验证折，而案例研究进行到这本笔记本时，这些验证折已经被查看过多次。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 用相同的数据行拟合神经网络，[`11_latent_factors`](11_latent_factors.ipynb) 则探讨波动率曲面是否具有监督模型不适合刻画的结构。既然两个监督模型族对于它们能按哪个标签给股票排序已得出一致结论，那么在这两条研究路径中，潜在因子这条更值得探索。
