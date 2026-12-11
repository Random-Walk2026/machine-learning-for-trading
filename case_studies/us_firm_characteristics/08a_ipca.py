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
# <a id="firm-characteristics-letting-the-characteristics-choose-the-factors"></a>
#
# # 公司特征：让特征决定因子
#
# 此前的方法都直接根据特征预测收益，包括 [`05_linear`](05_linear.ipynb) 的线性模型、[`06_gbm`](06_gbm.ipynb) 的提升树和 [`07_tabular_dl`](07_tabular_dl.ipynb) 的神经网络。57 列特征各有一个权重，模型每次都要用一个月的横截面估计这些权重。
#
# 潜在因子模型族先问另一个问题。假设收益横截面由少数共同因子驱动，而公司特征反映的是**公司对这些因子的暴露程度**。这样一来，需要估计的就是从特征到暴露的映射。所有公司、所有月份共享这一映射，因此可以用整个面板估计它。
#
# **工具变量主成分分析**（IPCA）是该族的线性成员。普通 PCA 从收益中寻找解释方差最多的方向，完全不涉及公司特征。它还要求能在整个样本中识别同一家公司，而本面板的匿名标识仅在各数据划分内部有效。IPCA 要求每家公司的暴露是该公司当月特征的线性函数，并联合拟合因子收益与这一线性映射。本案例指定 IPCA 作为基于特征排序的线性基准，因此 `config/training/{label}.yaml` 没有声明 `pca`。
#
# **学习目标**
#
# - 区分直接估计收益与先估计暴露、再将暴露乘以因子收益这两种方法。
# - 理解没有训练轮次的模型为何仍有检查点，以及该检查点代表什么。
# - 解读为所有已声明标签发布的候选集合，其中也包括实际交易标签以外的标签。
#
# **书中对应内容：** 第 14 章第 14.5 节（以高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索次数统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件：** [`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb) 和 [`08_latent_factors`](08_latent_factors.ipynb)。最后一本介绍这个模型族，并说明四个成员各由哪本笔记本发布。
#
# **写入内容：** 每个标签对应一次训练运行和一套完整的验证预测。相关记录写入 `run_log/registry.db`，产物保存在 `run_log/training/` 和 `run_log/predictions/` 下，统一归入以本模型命名的候选集合。该模型族分布在四本笔记本中，每本各自发布一个候选集合。[`11_backtest`](11_backtest.ipynb) 读取这些集合，并按验证期回测夏普比率进行选择。**选择在回测笔记本中进行。**

# %%
# 中文说明
# 在向前滚动的各折上，拟合已声明的美国公司特征 IPCA 候选集合。
"""Fit the declared firm-characteristics IPCA population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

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
from case_studies.us_firm_characteristics.research_workflow import MODEL_RUNTIME_OVERRIDES
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

MODEL_NAME = "ipca"

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 拟合哪些标签，配置如何规定
#
# 所有在训练菜单中声明 `latent_factors:` 的标签都拟合，这里三个都符合：`fwd_ret_1m` 为决策日后一个月的总收益，`fwd_ret_1m_win` 将同一收益按每月横截面两端缩尾，`fwd_class_1m` 把收益转换为类别。分类标签无需特殊处理，仍由特征估计因子结构，变化的是拟合暴露所用的目标。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/ipca/ipca.yaml` 仅声明两项。`n_factors` 为提取的共同因子数，决定允许模型寻找多少结构。`checkpoint_interval: 0` 表示不发布中间训练状态：IPCA 用交替最小二乘迭代至收敛，不按固定轮数训练，因此每折产生一个拟合映射和一组预测。下面计划表只有一个检查点，而 [`07_tabular_dl`](07_tabular_dl.ipynb) 有八个，这是估计器自身特性。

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
# <a id="where-this-one-runs-and-why-it-is-the-exception"></a>
#
# ### 本模型在哪里运行，为何是例外
#
# `config/setup.yaml` 指定潜在因子族在 CUDA 上运行，适用于三个神经网络成员。IPCA 使用面板上的交替最小二乘，没有 GPU 实现，因此单独声明 CPU 和有上限的折并行数。两者都纳入计算哈希，所以属于结果标识的一部分。
#
# 该声明放在 `research_workflow.py`，因为面向读者的工作流需要与本笔记本得到相同答案，保留一份定义即可避免两处不一致。

# %%
overrides = MODEL_RUNTIME_OVERRIDES[("latent_factors", MODEL_NAME)]
overrides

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
# - **`checkpoints` 等于 1**，原因见上面的配置说明。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="08a_ipca",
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
# 规划能显示候选集合是否缺项。实际拟合的标签少于声明时，IC 表仍可生成，已有行也能登记，却不会主动报告少了哪些标签。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded IPCA menu; "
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
# 2. 交替求解两个最小二乘问题，直至结果稳定：给定当前特征到暴露的映射，求出每个月的因子收益；再给定这些因子收益，求解映射。两步都施加岭惩罚，各自的强度在 `config/setup.yaml` 文件的 `model_kwargs.ipca` 配置项下声明；
# 3. 把拟合映射应用于验证月份的公司特征，得到个股暴露，再与因子收益相乘以预测收益。
#
# 第 3 步使它成为预测而非单纯的分解：映射和因子收益均仅从训练窗口取得，验证月份不参与二者的估计。
#
# **本笔记本传入计划而非已解析的请求；对这个模型族，这影响计划表能显示什么，不会改变拟合顺序。** 线性、提升树和 TabM 适配器的批量运行器可为多个配置准备一套折；潜在因子适配器无此功能，因而无论如何都逐请求拟合。本例只为三个标签各拟合一个模型，各标签的行不同，也没有可复用的折数据。传入计划意味着无法显示要求资格键本身的 `eligible_entities`，但上面的 `eligible_rows` 会随股票池变化，因此原本要做的核查仍然有效。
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
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["ipca"])
# requests = model_requests(study, configs, overrides={"device": "cpu", "fold_workers": 4})
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-ipca-v1")
# ```
#
# 要修改因子数，编辑 `case_studies/config/ipca/ipca.yaml`；要修改岭惩罚强度，编辑 `config/setup.yaml` 中的 `model_kwargs.ipca`。二者都会改变配置标识，结果在旧行旁边新增一行。更多说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签一行。`ic_mean` 为**信息系数**的均值。每个验证月先按模型预测值给公司排名，再按公司随后实现的收益排名，计算两组排名的相关系数，最后在整个验证期内对各月的相关系数取平均。
#
# `auc_scored_against` 说明 AUC 列是对照哪个标签计算的。`fwd_class_1m` 对照自身标签计算 AUC，因此该字段留空。`fwd_ret_1m` 本身没有类别，计算 AUC 时将其预测值作为排序信号，对照同一远期月份声明的配套方向标签 `fwd_class_1m` 评分。`fwd_ret_1m_win` 没有声明配套标签，因此没有 AUC 值。这里的 AUC 空值表示未计算，并非得分为零。
#
# 核对已发布的目录时，参照的是拟合前规划的候选集合。如果只看目录自身的行数，漏掉一个成员的运行只会给出一张较短的表，不会提示缺项。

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
    "ic_t_hac",
    "ic_n_days",
    "auc_mean_daily",
    pl.col("direction_label").alias("auc_scored_against"),
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial IPCA prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若已拟合主标签，则首先列出；若缩减运行中没有主标签，则按实际拟合的标签排序。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{catalog.height}` 个候选模型，覆盖 `{len(ordered_labels)}` 个标签
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select(
    "label",
    "task",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_t_hac",
    "ic_n_days",
    "auc_mean_daily",
    "auc_scored_against",
)

# %% [markdown]
# <a id="one-model-three-targets"></a>
#
# ### 一个模型，三个目标
#
# 各行使用相同的特征、折与评分月份，只有暴露的拟合目标有变化。`ic_n_days` 为可以计算横截面 IC 的验证月份数。若一行使用的月份较少，就不能与使用全部月份的行直接比较，因此要将计数和均值并列。
#
# 表中有两个 t 统计量。`ic_t` 根据每折一个的平均 IC 计算，`registry/metrics.py` 明确将其称为诊断指标。`ic_t_hac` 则是对月度 IC 序列计算的 Newey–West 统计量，适合用于推断与引用，所用分母也较大。两者都不是选择规则：月度序列较短，同一公司反复出现，且这些验证折到此已被反复查看。

# %% tags=["results"]
by_label = catalog.select(
    "label",
    "task",
    ic_mean=pl.col("ic_mean"),
    ic_t_fold=pl.col("ic_t"),
    ic_t_hac=pl.col("ic_t_hac"),
    scored_months=pl.col("ic_n_days"),
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max(),
).sort("ic_mean", descending=True)
by_label

# %% [markdown]
# <a id="the-same-estimator-against-each-target"></a>
#
# ### 同一估计器针对不同目标的结果
#
# 每标签一根柱，共用坐标轴，主目标列首。柱高为下游比较使用的指标，统一坐标使标签之间的差距可以直接读出。

# %%
panel = catalog.with_columns(
    rank=pl.col("label").replace_strict(
        {label: index for index, label in enumerate(ordered_labels)}, return_dtype=pl.Int32
    )
).sort("rank")
fig = go.Figure(
    go.Bar(
        x=panel.get_column("label").to_list(),
        y=panel.get_column("ic_mean").to_list(),
        marker_color=[
            COLORS["blue"] if label == primary else COLORS["slate"]
            for label in panel.get_column("label")
        ],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：平均 IC（验证期）
fig.update_yaxes(title_text="Mean IC (validation)")
# 显示文字：标签，主目标在首位
fig.update_xaxes(title_text="Label, primary target first")
# 显示文字：暴露的拟合目标会改变模型对公司的排序
fig.update_layout(
    title="What the exposures are fitted against changes what they rank",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 各柱位于零的哪一侧应从数据框读取并写入替代文本，避免预设下次运行仍出现相同形状。
sides = "; ".join(
    f"{row['label']} {'above' if row['ic_mean'] > 0 else 'below'} zero"
    for row in panel.select("label", "ic_mean").iter_rows(named=True)
)
# 显示文字：柱状图在同一轴上展示各标签的平均验证期 IC。主目标为首根深海军蓝色柱，两个变体为石板灰，虚线标出零值。依据数据框统计：`{sides}`。
show_plotly_with_alt(
    fig,
    "Bar chart of mean validation information coefficient, one bar per label on one axis, with the "
    "primary target in dark navy first and the two variants in slate, and a dashed zero line. "
    f"Counted from the frame: {sides}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意什么
#
# **三行使用同一个估计器，只有目标变化，因此可比。** 它们共用相同的特征、折、评分月份与因子数。`fwd_ret_1m_win` 是按各月横截面两端缩尾后的 `fwd_ret_1m`，所以这两行之差只反映尾部影响。[`06_gbm`](06_gbm.ipynb) 通过变更损失而保持目标不变，做过同类受控比较。`fwd_class_1m` 提供第三个角度：暴露以类别为拟合目标，而 IC 仍对划分类别所依据的连续收益计算。
#
# **没有训练轮次的模型也需要有意义的检查点。** 登记库以 `(training identity, checkpoint)` 标识预测集，一个族的不同成员分别发布 1、5 和 10 个检查点，因而需要统一约定。IPCA 在 0 发布，因为交替最小二乘一直运行至收敛，没有可提前选择的中间状态，没必要凭空制造一个选择。[`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 的停止时点则确实可选，也会公布。
#
# **IPCA 相比直接预测收益的优势来自约束。** [`05_linear`](05_linear.ipynb) 中的线性模型要从一个月的横截面中确定 57 个自由权重。IPCA 则将 57 个特征映射至 `n_factors` 个暴露，映射由所有公司与所有月份共享，再确定给定这些暴露时最能解释各月横截面的因子收益。用更多数据约束相对更少的自由参数，正是这一族的依据，也是其限制：若特征与暴露的关系并非线性，约束本身就有误，[`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 放宽的正是这一点。
#
# **本笔记本不作选择。** IC 只说明能否为公司正确排序，不能说明考虑换手和成本后策略能否赚钱，因此所有标签的预测集均保留在发布集合中。[`11_backtest`](11_backtest.ipynb) 将按验证期回测夏普比率选择。
#
# **已知局限。** 因子数预先声明，未测试其他数量能否改善排序，以避免按验证 IC 搜索。两个最小二乘步骤的岭惩罚也按此方式预设。IPCA 假设暴露是公司特征的线性函数，且月内不变。本面板的匿名公司标识只在划分内部有效，不能跨区块重建股票池，以核对个股暴露的长期历史。所有数值也来自已被反复查阅的验证折。

# %% [markdown]
# **下一步：** [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 完整保留这一
# 结构，即先由特征得到暴露，再将暴露乘以因子收益，只用神经网络替换线性映射。因此两者仅在一个函数的形状上不同。
