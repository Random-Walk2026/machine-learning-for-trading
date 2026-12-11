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
# <a id="etfs-factors-taken-from-the-return-panel-alone"></a>
#
# # ETF：只从收益面板提取因子
#
# 此前的模型都读取特征矩阵。[`06_linear`](06_linear.ipynb) 为每列估计一个系数，[`07_gbm`](07_gbm.ipynb) 根据特征值分裂节点，[`08_tabular_dl`](08_tabular_dl.ipynb) 在隐藏层中组合这些特征。三者回答的是同一个问题：这只基金的一行特征能告诉我们什么有关其下一期收益的信息？它们的区别仅在于可用的函数形式。
#
# 潜在因子模型先问另一个问题。假设这 100 只基金的收益由少数几种共同变动驱动，基金之间的差别在于**各自对每种共同变动有多大暴露**。那么，需要估计的就是这些共同变动及各基金对它们的暴露，随后根据暴露作出预测，而不直接根据一行特征预测收益。
#
# **PCA 是本族中完全不使用特征的成员。** 它取出训练窗口内由预测目标构成的远期收益矩阵，每列对应一只基金，再找出矩阵变动最大的方向。[`case_studies/utils/latent_factors/pca.py`](../utils/latent_factors/pca.py) 中的 `run_pca_fold` 在第一行便删除特征数组，因此估计器根本看不到 `03_financial_features` 和 `04_model_based_features` 构建的特征。这正是本篇纳入 PCA 的用意。它是本族其余四个条件模型需要胜过的基准。如果仅凭收益面板自身的协方差结构，就能像使用特征矩阵一样有效地给这些基金排序，那么在阅读更复杂的模型之前，就值得先了解这一点。
#
# **本案例可以使用 PCA，因为每只 ETF 自始至终都是同一只基金。** PCA 为收益矩阵的每一列分配一个载荷向量，因此从训练窗口的第一天到最后一天，该列都必须代表同一只基金。`config/setup.yaml` 为本案例声明了 `modeling.latent_factors.persistent_entities: true`。若该值为假，执行器会直接拒绝运行 PCA。由不断加入或退出指数的公司构成的面板无法作此保证，固定的证券代码列表则可以。
#
# **学习目标。** 完成本篇后，你将能够：
#
# - 说明收益面板因子模型估计哪些量，以及它不读取哪些输入。
# - 根据预测的构造方式判断同一折内的预测能否逐日变化，并用已发布的预测验证这一判断。
# - 解读没有训练轮次的模型，说明它为何仍会发布一个检查点。
# - 解读覆盖全部已声明标签的模型总体，其中也包括不用于交易的标签。
#
# **书中对应内容**：第 14 章第 14.2 节（用 PCA 提取潜在因子）和第 14.5 节（以高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索统计与运行记录）介绍本笔记本写入的运行日志。
#
# **准备工作**：[`02_labels`](02_labels.ipynb) 提供两个远期收益标签，[`05_evaluation`](05_evaluation.ipynb) 定义前滚验证折，[`11_latent_factors`](11_latent_factors.ipynb) 介绍本模型族，并说明各笔记本分别发布五个成员中的哪一个。
#
# **写入内容**：每个标签对应一次训练运行和一组完整的验证预测，结果登记在 `run_log/registry.db` 中，存放于 `run_log/training/` 和 `run_log/predictions/` 下，归入以本模型命名的总体。本模型族分散在五份笔记本中，每份各自发布一个总体。[`13_model_analysis`](13_model_analysis.ipynb) 将它们与其他模型族进行比较，[`14_backtest`](14_backtest.ipynb) 对每个成员进行回测，并按验证期回测夏普比率进行筛选。**模型选择在回测阶段进行。**

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 收益面板 PCA 总体。
"""Fit the declared ETF return-panel PCA population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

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

MODEL_NAME = "pca"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置如何规定
#
# 凡是训练菜单声明了 `latent_factors:` 的标签，都要拟合。本例的两个标签都符合条件：`fwd_ret_21d` 是决策日之后 21 个交易日的总收益，`fwd_ret_5d` 是决策日之后五个交易日的总收益。估计器不读取 71 个特征列中的任何一列，但拟合仍取决于标签。`prepare_panel_data`（[`panel.py`](../utils/latent_factors/panel.py)）用当前请求的标签列填充 `returns` 矩阵，`run_pca_fold` 接收的 `returns_train` 就是这个矩阵。因此，下方两行代表两次独立拟合，各有自己的载荷和溢价，并非只拟合一次再分别对照两种收益评分。切换标签时，用于拟合的收益面板、评分所对照的收益以及验证日期数都会改变。如需只拟合部分标签，可用 `LABELS` 限定运行范围。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/pca/pca.yaml` 只声明两项。`n_factors` 指明保留前几个方向，决定模型允许提取多少结构。`checkpoint_interval: 0` 表示没有要发布的中间训练状态：PCA 对训练窗口进行奇异值分解，无需逐轮训练，因此每折只产生一组拟合载荷和一组预测。这也解释了为何下方计划只有一个检查点，而 [`08_tabular_dl`](08_tabular_dl.ipynb) 有八个；这是估计器本身的性质。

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

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs"></a>
#
# ### 使用哪种计算设备
#
# `config/setup.yaml` 未给潜在因子模型族指定设备，执行器因而会取本机可用设备。若一台机器使用 GPU、另一台使用 CPU，由于设备参与标识哈希，两次拟合便属于不同计算。PCA 调用 `numpy.linalg.svd`，根本没有 GPU 实现，因此本篇显式声明 CPU。设备声明进入训练标识，改变后将产生与本结果并列登记的新运行。

# %%
overrides = {"device": "cpu"}
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应
#
# 菜单项只说明拟合哪个估计器，未指明哪些基金—日期对同时具备收益和标签，也未给出前滚折的位置。**解析**请求会从标签和特征文件中，按 `config/setup.yaml` 的前滚参数推导各折边界，确定每次拟合应预测的确切记录。此时尚未拟合任何模型，可以先检查计划。
#
# 应核对四项：
#
# - **`eligible_entities` 和 `eligible_rows` 对应估计器要分解的面板。** 实体是收益矩阵中的列，行对应待预测的基金—日期对。全族共用的 `feature_count` 不被 PCA 使用；先由特征决定哪些行有资格进入面板，实际拟合时只读收益。
# - **两行的 `folds` 相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 设定的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 末尾留出期只在案例结束时评分一次，若此处已经可见，就说明它参与了某项选择。
# - **`checkpoints` 为 1**，原因见上文配置。
#
# 每行还包含 `training_hash`，表示该次计算的标识，由所有能够改变结果的输入推导。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明标识包括什么及其作用。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="11a_pca",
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
        "the plan does not match the loaded PCA menu; "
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
# 1. 取该折训练窗口内基金对应标签的远期收益，将其排列为矩阵，每只基金一列。
# 2. 各列减去该基金自身在训练窗口内的均值，再分解剩余矩阵，保留前 `n_factors` 个方向。每只基金在每个方向上有一个固定的**载荷**，表示对该共同变动的暴露；每个训练日有一个**因子收益**，表示该方向当日的变动幅度。
# 3. 将各因子收益在训练窗口内取平均，得到因子溢价，用各基金的载荷与这些溢价的乘积之和预测其验证期收益。
#
# 步骤 3 将分解变成预测：载荷与溢价都只用训练窗口估计，验证日期不参与估计。还应留意预测式中*缺少*什么：它没有随验证日期变化的项。第 4 节将对照已发布的预测检查这一判断。
#
# **该调用发布的是候选总体**，也就是有名称、不可更改的预测集清单。清单由解析后的规格推导，在首次拟合前就已记录。拟合后每个成员都须存在且完整，从而明确定义后续比较的范围。[`14_backtest`](14_backtest.ipynb) 回测这个总体，而非登记库里偶然已有的任意预测。
#
# `SUPERSEDES_POPULATION` 指明本次运行所替代的总体哈希。总体由预测标识构成，因此任何使训练标识改变的调整，例如因子数量或标签菜单改变，都会使同一名称对应不同的成员集。若未指明所替代的快照，登记系统便拒绝写入。此处留空，因为原样执行会重现此前以这个名称发布的清单，复现无需替代。若已更改影响标识的输入且希望新集合沿用旧名，才应填写；尝试写入产生的异常会提示应填的哈希。精简运行始终传空值，因为这样的总体随工作区一同丢弃，没有需要延续的版本沿革。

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
# 再次运行本篇无需重新拟合。由输入重新推导各标识后，登记库已有匹配记录，执行器直接返回原结果。因此原样重跑的时间开销只是读取数据。与线性模型和提升模型族不同，潜在因子执行器不逐折区分新拟合与复用，所以上述计数代表总体中已有的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。如需加入自己的运行，可在工作区中打开该研究。工作区拥有独立的登记库及产物，仍使用相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["pca"])
# requests = model_requests(study, configs, overrides={"device": "cpu"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-pca-v1")
# ```
#
# 如需修改因子数量，请编辑 `case_studies/config/pca/pca.yaml`。这会改变配置标识，结果作为新行与旧结果并列登记。请给运行独立的 `population_name`：一个名称永久指向一组成员，用它指代不同集合就会报错。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记库读回每个标签的一行结果。`ic_mean` 是**信息系数**：在每个验证日按模型预测与随后实现的收益分别给基金排名，计算两组排名的相关性，再对整个验证期的每日相关取平均。它衡量模型对截面排序的准确程度，零表示没有关联。
#
# `ic_n_days` 是能够计算出有效相关的验证日期数；只覆盖部分日期的一行无法直接与覆盖全部日期的行相比，因此在均值旁也列出计数。两个标签即使尚未拟合任何模型，可评分日期数也已不同，因为 21 日远期收益比五日远期收益更早触及样本末端。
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
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial PCA prediction set cannot pass to backtesting")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若主标签参加拟合就将其放在首位，子集运行若未拟合主标签，就按实际拟合的标签排序。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{len(ordered_labels)}` 个标签共有 `{catalog.height}` 个候选模型
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "n_folds")

# %% [markdown]
# <a id="the-prediction-does-not-move-within-a-fold"></a>
#
# ### 同一折内的预测保持不变
#
# 回看第 3 节的步骤 3。一只基金的预测收益等于其各因子载荷与训练窗口内相应因子溢价的乘积之和。载荷和溢价在每折中都只拟合一次，均与验证日期无关。因此，每只基金在一折的整个验证窗口内都只有一个预测值，基金的截面排名也固定不变，直到下一折重新拟合。
#
# 这是从预测的构造方式推得的结论，可以用实际发布的结果核实。下方单元统计每一折内每只基金有多少个不同的预测值。只要其中任何一个计数大于一，就抛出异常。如果估计器在后续版本中加入随时间变化的项，这项检查就会提示变化，本节随后关于固定排名的论述也将同时失效。

# %%
published = {result.hash: result for run in execution.runs for result in run.predictions}
# 显式命名本节后续分析其排名的标签。`execution.runs` 按请求提交次序排列，不能根据位置判断哪个是主标签。
charted_label = ordered_labels[0]
charted_hash = catalog.filter(pl.col("label") == charted_label).get_column("prediction_hash")[0]
charted = published[charted_hash]
predictions = pl.read_parquet(
    charted.root / "run_log" / "predictions" / charted.hash / "predictions.parquet"
)
per_fund_values = predictions.group_by("fold", "symbol").agg(
    pl.col("prediction").n_unique().alias("distinct_predictions")
)
moving = per_fund_values.filter(pl.col("distinct_predictions") > 1)
if moving.height:
    raise RuntimeError(
        f"{moving.height} fund-fold pairs carry more than one predicted value; the forecast is no "
        "longer constant within a fold and the reading below no longer describes it"
    )
# 显示文字：`{per_fund_values.height}` 个基金与折的组合，`{predictions.n_unique('timestamp')}` 个验证日期，每个组合只有一个预测值
print(
    f"{per_fund_values.height} fund-fold pairs, "
    f"{predictions.n_unique('timestamp')} validation dates, one predicted value each"
)

# %% [markdown]
# <a id="how-much-the-ranking-changes-between-folds"></a>
#
# ### 排名在不同折之间变动多大
#
# 既然折内排名固定，值得考察的是训练窗口追加一段历史、进入下一折重新拟合时，排名移动多远。若相邻折的结果基本相同，模型在整个验证期始终作同一种判断，其 IC 就近似对一个固定顺序作长期押注。若名次大幅改变，说明新增历史改变了在收益面板中占主导地位的方向。
#
# 使用的指标是相邻两折的预测截面之间的秩相关，只纳入两折均有预测的基金。指标刻画拟合模型本身，而非预测准确度。高值或低值本身均不能证明预测是否正确。

# %%
fold_view = (
    predictions.group_by("fold", "symbol")
    .agg(pl.col("prediction").first())
    .with_columns(rank=pl.col("prediction").rank().over("fold"))
)
folds = sorted(fold_view.get_column("fold").unique().to_list())
turnover = []
for earlier, later in zip(folds, folds[1:], strict=False):
    pair = (
        fold_view.filter(pl.col("fold") == earlier)
        .select("symbol", earlier_rank="rank")
        .join(
            fold_view.filter(pl.col("fold") == later).select("symbol", later_rank="rank"),
            on="symbol",
            how="inner",
        )
    )
    turnover.append(
        {
            "fold_pair": f"{earlier}→{later}",
            "funds": pair.height,
            "rank_correlation": pair.select(pl.corr("earlier_rank", "later_rank")).item(),
        }
    )
# 显式声明数据模式。精简运行可能不足两折，使这个列表为空；此时 `pl.DataFrame([])` 将彻底没有列，下图就会因为缺少 `fold_pair` 而失败。但真正的问题只是没有可画的相邻折对。这项指标本来就至少需要两折。
turnover = pl.DataFrame(
    turnover,
    schema={"fold_pair": pl.String, "funds": pl.Int64, "rank_correlation": pl.Float64},
)
turnover

# %%
if turnover.height == 0:
    # 显示文字：本总体有 `{len(folds)}` 折，没有连续的折对可供比较，无法绘制排名变动图。
    print(
        f"{len(folds)} fold(s) in this population, so there is no consecutive pair to compare "
        "and no turnover to chart."
    )
fig = go.Figure(
    go.Bar(
        x=turnover.get_column("fold_pair").to_list(),
        y=turnover.get_column("rank_correlation").to_list(),
        marker_color=COLORS["blue"],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：相邻折预测截面的秩相关
fig.update_yaxes(title_text="Rank correlation of consecutive folds' predicted cross-sections")
# 显示文字：折对
fig.update_xaxes(title_text="Fold pair")
# 显示文字：重新拟合改变排名的程度（`{charted_label}`）
fig.update_layout(
    title=f"How much refitting changes the ordering ({charted_label})",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 范围从数据表读取，使图表替代文字能反映下次运行的实际结果。
_values = turnover.get_column("rank_correlation")
_range = (
    f"values from {_values.min():.2f} to {_values.max():.2f}"
    if turnover.height
    else "no fold pairs, so the chart is empty"
)
# 显示文字：条形图展示相邻前滚折预测截面之间的秩相关，每对折一条，以虚线标出零点。按数据表计数：`{turnover.height}` 对折，`{_range}`。
show_plotly_with_alt(
    fig,
    "Bar chart of the rank correlation between the predicted cross-sections of consecutive "
    "walk-forward folds, one bar per fold pair, with a dashed zero line. Counted from the frame: "
    f"{turnover.height} fold pairs, {_range}.",
)

# %% [markdown]
# <a id="the-eight-folds-behind-each-average"></a>
#
# ### 每个平均值背后的八折
#
# 上方的 `ic_mean` 是八个分折相关系数的等权平均，第 5 节关注它们的分散程度。复用已发布拟合时，拟合步骤不会打印输出，因此这里从登记系统读回当初用于计算均值的折级记录。第 5 节引用的各折数字均来自此表。
#
# `n_entities` 是该折实际**评分**的基金数。拟合用的训练窗口比验证区间向前延伸更远，还包含一些后来已离开面板的基金，因此训练与评分的数量有别。

# %% tags=["results"]
folds_charted = charted.folds()
# 显示文字：`{charted_label}`：`{folds_charted.height}` 折，`{folds_charted.filter(pl.col('ic') < 0).height}` 折为负，均值 `{folds_charted.get_column('ic').mean():+.4f}`
print(
    f"{charted_label}: {folds_charted.height} folds, "
    f"{folds_charted.filter(pl.col('ic') < 0).height} negative, "
    f"mean {folds_charted.get_column('ic').mean():+.4f}"
)
folds_charted

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **仅凭远期收益面板自身的协方差结构，无法有效地为这些基金排序。** 主标签的平均验证 IC 为 **-0.033**，五日变体为 **+0.010**。两者都不能证明模型具有预测能力，负值也不能视为反向信号。主标签背后的八个分折 IC 依次为 -0.076、-0.025、-0.003、+0.116、-0.104、+0.065、-0.182、-0.051，符号改变了四次，折间波动幅度是均值绝对值的数倍。这是一个围绕零波动的量所呈现的形态。
#
# **模型重新拟合时，排名本身会出现逆转。** 七对相邻折中，有两对的预测截面秩相关为负（-0.45 和 -0.60），另有两对高于 +0.5。一只在某折排名靠前的基金，到下一折跌至靠后与保持原位的可能性相当。主成分的符号不确定性无法解释这一点。溢价是对与载荷来自同一次拟合的因子收益取平均得到的，主成分变号会使载荷和溢价同时变号，两者的乘积不变。因此，随着训练窗口向前滚动，基金的相对次序确实发生了更替。
#
# **每日 IC 的独立观测数远少于 `ic_n_days` 所暗示的数量。** 上文已验证，每只基金在每折内只有一个预测值。因此，在 1,995 个验证日中，模型总共只给出了**八组**排名，并非 1,995 组。同一折中的每个日期都在用不同一天的收益给同一组排名评分。因此，`ic_std / sqrt(ic_n_days)` 会严重低估 `ic_mean` 的不确定性，这里也就没有据此计算区间。任何折内预测恒定的模型都有这一性质。阅读后续笔记本时也应记住这一点，届时预测会发生变化，日期数也就更有信息量。
#
# **这为同族其他成员确立了什么基准。** PCA 完全不读取 71 列特征，为四个使用条件信息的成员提供了比较基准。这个基准为零。如果某个成员引入条件信息后，给这些基金排序的能力有实质改善，改善就应归功于条件信息，而非因子结构本身。[`13_model_analysis`](13_model_analysis.ipynb) 将所有模型族放在一起，正是为了进行这项比较。
#
# **已知局限。** 被分解的矩阵由标签对应的远期收益构成，而这些收益的时间窗口相互重叠。21 日收益列的相邻两行在二十一个交易日中共享二十天。因此，PCA 识别出的协方差结构很大一部分来自窗口重叠，而非基金在同一天的共同变动。它与日收益协方差矩阵刻画的对象不同。本族中引入条件信息的各成员分解的都是同一个目标，因此 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 比较的是条件化方式，分解目标保持一致。`n_factors` 是预先声明的，这里并未检验其他因子数能否更好地对截面排序。那样做就要按验证 IC 进行搜索，而本篇有意避免这种搜索。随着窗口向前滚动，截面逐渐收窄，上表 `n_entities` 列从第一折的 92 只基金降至最后一折的 77 只，因此八个分折 IC 并非同一实验的八次测量。这里的所有数字都取自验证折，而案例进行到本篇时，这些验证折已经被反复查看过。

# %% [markdown]
# **下一步**：[`11b_ipca`](11b_ipca.ipynb) 保留因子结构，放宽基金暴露恒定的假设，改由本篇忽略的基金特征决定暴露。
