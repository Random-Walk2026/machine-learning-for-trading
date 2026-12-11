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
# <a id="us-equities-panel-loadings-that-depend-on-what-a-stock-is"></a>
#
# # 美国股票面板：让因子载荷取决于股票特征
#
# [`13a_pca`](13a_pca.ipynb) 为每只股票拟合其在每种共同变动上的**载荷**，即一个表明该股票承受这种变动多少的数值。给每只股票单独拟合载荷，会直接带来两项实质性局限。
#
# **为一只股票拟合出来的数值无法用于从未见过的股票。** 在一个跨越三十年、不断有股票上市和退市的面板中，这种情况涉及相当大的一部分股票。
#
# **为个股拟合的数值无法随股票特征改变。** 一家公司十年前规模小且估值低，如今规模大且估值高，却仍沿用整个训练窗口所决定的一个载荷。
#
# **工具变量主成分分析（IPCA）则将载荷写成股票可观测特征的函数。** 它在整个面板上共同拟合一个从特征到载荷的映射，无需为每只股票单独拟合一个数。因此即使是从未见过的股票，也能根据自身特征计算载荷。股票特征改变时，载荷随之变化，无需重新拟合模型。
#
# **获得这项能力的代价，是额外的假设。** 不同股票共用同一映射，且整个训练窗口都固定不变，意味着假设股票特征与其变动方式之间的关系具有稳定性和普适性。如果某个特征在不同年代有不同的含义，这个假设就会失效，条件化载荷也会犯一种无条件载荷不会犯的错误。
#
# **所有拟合都只使用训练行**，也包括上述映射。理由见 [`13a_pca`](13a_pca.ipynb)：如果根据全样本估计关系，那就已经使用了一部分之后要预测的收益。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 指出逐只股票估计载荷的两个局限，并说明在成分股和公司本身都会变化的面板上，为什么两点都构成问题。
# - 解释把载荷看作特征的函数，与给每只股票指定一个数，在含义上有何差别。
# - 说明条件化模型为此承担了什么假设，并描述一个应当怀疑该假设的情形。
# - 说明为什么必须在训练窗口内估计这种映射关系。
#
# **书中对应内容**：第 13 章。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`02_labels`](02_labels.ipynb) 已写入标签，[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动验证折。
#
# **写入内容**：每个标签产生一次训练运行和一套完整的验证预测，分别记录于
# `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，并按标签分别命名冻结。[`13_latent_factors`](13_latent_factors.ipynb) 为其建立索引，[`15_model_analysis`](15_model_analysis.ipynb) 将其与其他模型族比较，[`16_backtest`](16_backtest.ipynb) 则逐一回测。**筛选发生在后面的回测阶段。**

# %%
# 中文说明
# 通过共用研究接口生成 IPCA 验证预测。
"""Generate IPCA validation predictions through the shared research interface."""

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import (
    candidate_set_supersedes,
    open_study,
    plan_models,
    run_model_population,
    supersedes_for_run,
)
from utils.modeling import ConfigError, load_configs
from utils.paths import get_case_study_dir
from utils.style import FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
LABELS = []
OVERRIDES = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
EXECUTION_TIER = "canonical"
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_FOLD_IDS = []
PREVIEW_N_FACTORS = 0
PREVIEW_MAX_ITER = 0

# %% [markdown]
# <a id="1-which-labels-and-how-many-factors"></a>
#
# ## 1. 采用哪些标签和多少个因子
#
# 运行时可传入的各项设置作用如下：
#
# - **`LABELS`** 为空时，会拟合所有在 `config/training/{label}.yaml` 菜单中声明了潜在因子模型的标签。本案例中只有主标签符合条件。传入标签子集时，只拟合其中的标签。
# - **因子数**决定提取多少种共同变动。该值从 `case_studies/config/ipca/ipca.yaml` 中的预设读取，因此查看和修改都在同一处。因子数由预设直接声明，未经过搜索。数量过少会迫使不同的共同变动挤进同一个方向，数量过多则会使靠后的因子拟合样本外不会重现的噪声。本案例没有调优因子数，这里的结果只说明指定数量会产生什么结果，不能证明该数量合适。
# - **`OVERRIDES`** 修改解析后的模型参数。覆盖参数会改变训练标识，因此新的运行会与已发布的运行并列登记，原有记录得以保留。
# - **`EXECUTION_TIER`** 可取 `canonical` 或 `preview`。正式运行在每一折都使用整个面板拟合。预览运行须声明缩减了哪些范围，并将这些缩减记录在运行标识中。因此，预览结果不能与正式运行的结果比较，也不能用于留出期决策。
# - **`PREVIEW_FOLD_IDS`** 和 **`PREVIEW_MAX_SYMBOLS`** 指定预览运行声明的范围缩减。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
# 这里所说的“已发布”标签，只指声明了潜在因子模型的标签。范围小于案例声明的全部标签：`config/training/{label}.yaml` 只对主标签声明 `latent_factors`，所以正式运行只拟合该标签，发布的总体与声明精确相符。若此处改为读取更宽泛的标签清单，每次正式运行都会显得缩小了自己的范围，并因下面的保护条件而失去发布总体的资格。


def declares_latent_factors(label: str) -> bool:
    # 当某个标签的菜单里没有这个模型族时，load_configs 会抛出异常，而非返回空列表，所以代码通过异常识别缺项。
    try:
        return bool(load_configs(CASE_STUDY_ID, label, family="latent_factors"))
    except ConfigError:
        return False


published_labels = [
    label
    for label in [setup["labels"]["primary"], *setup["labels"].get("variants", [])]
    if declares_latent_factors(label)
]
if not published_labels:
    raise ValueError("no label in this case study declares a latent_factors model")
selected_labels = list(LABELS) if LABELS else published_labels
unknown_labels = sorted(set(selected_labels) - set(published_labels))
if unknown_labels:
    raise ValueError(f"Unknown labels: {unknown_labels}")
if len(selected_labels) != len(set(selected_labels)):
    raise ValueError("LABELS contains duplicates")

declared_factors = set()
for label in selected_labels:
    configured = {
        config["config_name"]: config
        for config in load_configs(CASE_STUDY_ID, label, family="latent_factors")
    }
    if "ipca" not in configured:
        raise ValueError(f"IPCA is not configured for {label}")
    declared_factors.add(int(configured["ipca"]["params"]["n_factors"]))
# 只保留一处声明，其他地方读取即可。如果这里也手填一次数量，就会多出一个可能与预设冲突的声明，让预设失去决定作用。
if len(declared_factors) != 1:
    raise ValueError(f"the selected labels declare different factor counts: {declared_factors}")
N_FACTORS = declared_factors.pop()

label_menu = pl.DataFrame(
    {
        "label": published_labels,
        "selected": [label in selected_labels for label in published_labels],
        "n_factors": [N_FACTORS] * len(published_labels),
    }
)
label_menu

# %% [markdown]
# 缩小标签范围或覆盖参数后，产生的预测集合将不同于正式名称所代表的集合。若仍以该名发布，同一个名称就会在不同时点指向不同成员。下方的保护条件因此要求该类运行另行指定自己的总体名称，第 6 节的冻结集合名称也不会提供给它。

# %%
is_published_population = (
    EXECUTION_TIER == "canonical" and selected_labels == published_labels and not OVERRIDES
)
if EXECUTION_TIER == "canonical" and not is_published_population and not POPULATION_NAME:
    raise ValueError(
        "this run narrows the declared labels or overrides a parameter, so it cannot publish the "
        "canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# 两个层级都通过 `open_study` 定位案例，就地读取标签与特征，只将写入重定向。因此预览与正式运行在相同输入上评分，且预览不会覆盖正式结果。预览必须得到一个可写的工作区；正式运行则将 `WORKSPACE` 留空，在原位置重新生成案例自身的产物。

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_FOLD_IDS:
    preview_reductions["folds"] = [int(fold) for fold in PREVIEW_FOLD_IDS]
if PREVIEW_N_FACTORS:
    preview_reductions["n_factors"] = int(PREVIEW_N_FACTORS)
if PREVIEW_MAX_ITER:
    preview_reductions["max_iter"] = int(PREVIEW_MAX_ITER)

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 每个标签各对应一个请求。**请求**把声明绑定到一个标签和一个执行层级，并解析好覆盖参数。它不包含实际数据，因此可以在载入数据前先检查下表。
#
# 各标签分别提出请求，因为标签决定了哪些行可以评分，以及评分的预测期限。如果只拟合一次，再用多种方式评分，各标签就会共用一个估计，而这一估计有一部分来自只有其中某个标签能看到的行。这里只有 `fwd_ret_1d` 声明了潜在因子模型，所以本次运行构建一个请求。

# %%
requests = tuple(
    study.model(
        family="latent_factors",
        label=label,
        config_name="ipca",
        # 因子数由预设给出。在此传入的值会覆盖预设，这就是 OVERRIDES 的用途，也正是这类运行不能按正式名称发布的原因。
        overrides=dict(OVERRIDES),
        execution_tier=EXECUTION_TIER,
        preview_reductions=preview_reductions,
        notebook="13b_ipca",
    )
    for label in selected_labels
)

request_table = pl.DataFrame(
    {
        "family": [request.family for request in requests],
        "label": [request.label for request in requests],
        "config_name": [request.config_name for request in requests],
        "overrides": [str(request.overrides) for request in requests],
        "execution_tier": [request.execution_tier.value for request in requests],
        "preview_reductions": [str(request.preview_reductions) for request in requests],
    }
)
request_table

# %% [markdown]
# <a id="3-planning-then-fitting"></a>
#
# ## 3. 先规划，再拟合
#
# **规划阶段会在任何拟合开始前解析所有标识**，并将完整名单写为一个总体。运行必须逐项填满名单，因此缺项会被识别为失败，不会伪装成规模较小的实验。
#
# 拟合本身采用迭代方法：交替估计因子以及从特征到载荷的映射，直到两者不再变化。每折会记录是否收敛，这反映估计是否稳定，却不能据此判断找到的映射是否合适。
#
# 规划器先解析每个标签的训练与检查点标识，优先写下正式检查点总体。随后每一折只在本折的训练面板上拟合 IPCA。运行器核实收敛情况，保存拟合出的因子状态，并从这些产物重构每个已登记的预测集合后，才会接受缓存工作结果。

# %%
plan = plan_models(study, requests=requests)

planned_population = pl.DataFrame(
    {
        "label": [member.label for member in plan.members],
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "training_hash": [member.training_hash for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)
planned_population

# %% [markdown]
# `run_model_population` 接受计划，写下总体，拟合每个成员，最后检查实际产出与声明是否相符。同一调用适用于两个运行层级：正式运行登记不可变的总体，供后续笔记本绑定；预览运行得到一份经过验证的声明，随后会随其工作区一同丢弃，因此笔记本无须按层级分别决定发布内容。
#
# `SUPERSEDES_POPULATION` 指明本次运行将替代的总体哈希。总体由一组预测标识组成，任何改变训练标识的操作，无论更改预设还是更改菜单，都会在同一名称下生成不同总体。若不指明替代哪个快照，登记系统就会拒绝写入。首次运行或读者全新克隆后应留空；若提交声明的哈希值会被拒绝，`supersedes_for_run` 就不提供该值。

# %%
population_name = POPULATION_NAME or "us-equities-ipca-checkpoints-v1"
execution, official_population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION,
        execution_tier=EXECUTION_TIER,
    ),
)

# 显示文字：总体 `{official_population.name}`：`{len(official_population.members)}` 个预测集合
print(f"population {official_population.name}: {len(official_population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-was-actually-fitted"></a>
#
# ## 4. 实际拟合了什么
#
# 这里列出完全解析后的规格，包含前面未重复列出的每个默认设置：因子数、特征数、折数和交叉验证标识。结果依据这份记录核查，训练哈希也由它计算得出。因此哈希相同的两行在相同声明下拟合，哈希不同则所用声明也有差别。

# %%
resolved_rows = []
for run in execution.runs:
    spec = run.training.spec()
    computation = spec["computation"]
    resolved_rows.append(
        {
            "label": spec["label"],
            "features": len(computation["feature_names"]),
            "folds": computation["expected_prediction_keys"]["n_folds"],
            "eligible_rows": computation["expected_prediction_keys"]["n_rows"],
            "n_factors": computation["model"]["n_factors"],
            "max_iter": computation["model"]["params"]["max_iter"],
            "fold_workers": computation["runtime"]["fold_workers"],
            "training_hash": run.training.hash,
        }
    )

resolved_table = pl.DataFrame(resolved_rows).sort("label")
resolved_table

# %% [markdown]
# <a id="5-what-came-out"></a>
#
# ## 5. 运行结果
#
# 每个标签各占一行，对应一套完整的验证预测。每行同时保留背后训练运行及预测本身的哈希，因此可以追溯到产生它的拟合状态。
#
# 精确检查覆盖率，而非仅作近似比较。因子模型应对载荷覆盖的每个“股票—日期”都重构一个预测；缺少任何记录，都意味着重构未能覆盖某只股票或某个交易日，这是拟合的实际情况，不能归为四舍五入误差。

# %% tags=["results"]
catalog_columns = [
    "family",
    "config_name",
    "label",
    "split",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "ic_mean",
    "training_hash",
    "prediction_hash",
]
catalog_rows = execution.catalog_rows.select(
    column for column in catalog_columns if column in execution.catalog_rows.columns
).sort("label", "checkpoint_value", "prediction_hash")
catalog_rows

# %%
coverage_rows = []
for run in execution.runs:
    if not run.training.complete:
        raise RuntimeError(f"Incomplete training result: {run.training.hash}")
    for prediction in run.predictions:
        coverage = prediction.coverage()
        if not prediction.complete or coverage is None or coverage["status"] != "complete":
            raise RuntimeError(f"Incomplete prediction result: {prediction.hash}")
        coverage_rows.append(
            {
                "label": run.training.spec()["label"],
                "training_hash": run.training.hash,
                "prediction_hash": prediction.hash,
                "coverage_status": coverage["status"],
                "expected_rows": coverage["n_expected"],
                "actual_rows": coverage["n_actual"],
                "training_artifacts": len(run.training.artifacts()),
                "prediction_artifacts": len(prediction.artifacts()),
            }
        )

coverage_table = pl.DataFrame(coverage_rows).sort("label", "prediction_hash")
coverage_table

# %%
execution_diagnostics = pl.DataFrame(execution.diagnostics)
execution_diagnostics

# %% [markdown]
# <a id="how-the-ranking-held-across-the-walk-forward-folds"></a>
#
# ### 各向前滚动验证折中的排名能力
#
# 上面的主要信息系数取各折平均值，平均数无法说明各折是否一致。每折对应市场中不同的一年，参与报价的股票也不同。因子模型可能只在少数年份能给横截面排好序，在其他年份完全失效，却仍取得看似不错的均值。
#
# 分折结果直接读取登记库：每折的信息系数都随预测集合登记，所以只需一次查询，无需加载七百万行原始预测。这里的载荷是股票自身特征的函数，无须按股票分别拟合，所以应当优先查看横截面与训练窗口不同的那些折。

# %%
fold_rows = []
for run in execution.runs:
    run_label = run.training.spec()["label"]
    for prediction in run.predictions:
        fold_rows.append(prediction.folds().with_columns(label=pl.lit(run_label)))
folds_frame = pl.concat(fold_rows, how="vertical_relaxed").sort("label", "fold_id")

fold_labels = folds_frame.get_column("label").unique(maintain_order=True).to_list()
# `ml4t_palette` 返回一个含指定数量颜色的列表，因此只调用一次，再按索引选取颜色。
palette = ml4t_palette(len(fold_labels), categorical=True)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for index, fold_label in enumerate(fold_labels):
    series = folds_frame.filter(pl.col("label") == fold_label)
    ax.plot(
        series.get_column("fold_id"),
        series.get_column("ic"),
        marker="o",
        markersize=4,
        lw=1.4,
        color=palette[index],
        label=fold_label,
    )
zero_line(ax)
# 显示文字：向前滚动验证折
ax.set_xlabel("Walk-forward fold")
# 显示文字：验证集平均 IC
ax.set_ylabel("Mean validation IC")
ax.legend(fontsize=8, frameon=False)
# 显示文字：各向前滚动验证折的验证集平均 IC
# 显示文字：每条线代表一个已声明的标签，横跨评估阶段确定的各折
add_message_title(
    ax,
    "Mean validation IC by walk-forward fold",
    subtitle="One line per declared label, over the folds the evaluation stage established",
)
# 替代文本使用实际计数。有多少折的值高于零可以直接从数据框中得知；若曲线并不稳定，却被描述为稳定，数据会推翻这种说法。
_signs = (
    folds_frame.group_by("label").agg(above=(pl.col("ic") > 0).sum(), total=pl.len()).sort("label")
)
_sign_text = " and ".join(
    f"{row['above']} of {row['total']} for {row['label']}" for row in _signs.iter_rows(named=True)
)
# 显示文字：折线图显示验证集平均信息系数与向前滚动验证折的关系，每个已声明标签各有一条线，零值由虚线标出。根据底层数据框计数，信息系数高于零的验证折为 `{_sign_text}`。
show_with_alt(
    fig,
    "A line chart of mean validation information coefficient against walk-forward fold, one line "
    "per declared label, with a dashed line at zero. Counted from the underlying frame, the folds "
    f"whose information coefficient is above zero are {_sign_text}.",
)

# %% [markdown]
# <a id="6-naming-the-sets-the-later-notebooks-open"></a>
#
# ## 6. 为后续笔记本要打开的集合命名
#
# 每个标签冻结一个集合，后续笔记本按名称读取。只有未缩小范围的正式运行才会发布，因为一个名称不能在不同时点代表两个成员集合。覆盖了参数、缩小了标签范围或以预览层级执行的运行，会保留自己的结果行，但不会发布该名称。
#
# 每个标签有两个名称，与其他模型笔记本发布的一对名称相同：一个是供 [`16_backtest`](16_backtest.ipynb) 逐成员回测的**完整集合**，另一个是供 [`15_model_analysis`](15_model_analysis.ipynb) 加载原始预测的**限定规模诊断集合**。本模型族只声明一个配置，且仅拟合一次，不设置多个检查点，没有成员需要缩减，所以这里两者都只包含同一个成员。仍然使用两个名称，是为了让下游可以按同一方式打开任何模型族；登记系统实际保存一个集合，并将两个名称绑定到它。

# %% tags=["results"]
set_rows = []
if is_published_population:
    for selected_label in selected_labels:
        label_name = selected_label.replace("_", "-")
        label_rows = execution.catalog_rows.filter(pl.col("label") == selected_label)
        full_set_name = f"us-equities-{label_name}-ipca-v1"
        full_set = study.predictions.freeze(
            label_rows,
            name=full_set_name,
            supersedes=candidate_set_supersedes(
                study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
            ),
        )
        diagnostic_set_name = f"us-equities-{label_name}-ipca-diagnostics-v1"
        diagnostic_set = study.predictions.freeze(
            label_rows,
            name=diagnostic_set_name,
            supersedes=candidate_set_supersedes(
                study,
                name=diagnostic_set_name,
                declared=SUPERSEDES_SETS.get(diagnostic_set_name, ""),
            ),
        )
        set_rows.extend(
            [
                {
                    "role": "backtest population",
                    "set_name": full_set.name,
                    "members": len(full_set.members),
                },
                {
                    "role": "bounded diagnostics",
                    "set_name": diagnostic_set.name,
                    "members": len(diagnostic_set.members),
                },
            ]
        )
compatible_sets = pl.DataFrame(
    set_rows,
    schema={"role": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# `15_model_analysis` 再次打开每个标签的两个名称：用完整集合确认运行填满了所有承诺的成员，用诊断集合读取原始预测。`16_backtest` 将完整集合中的每一行目录记录传给共用回测运行器。这里和下游的预测诊断指标都不用来选择配置或检查点；选择要到 `16_backtest` 才按验证回测夏普比率进行。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **请与 [`13a_pca`](13a_pca.ipynb) 对照解读。** 两种方法在同一面板、同一组折上提取相同数量的因子。区别在于载荷是逐只股票拟合的，还是根据股票特征计算的。比较两者所衡量的只有这一项差异。
#
# **载荷取决于股票特征，因此声明了哪些特征很重要。** 特征集未包含的特征无法为估计载荷提供信息，已纳入但数据过时的特征则会提供错误信息。在本案例的所有模型中，这个模型对第 03 阶段选择计算哪些特征最为敏感。
#
# **收敛检查不能判断拟合质量。** 拟合时交替估计因子和映射，直到两者都不再变动。某一折始终未收敛时，运行器会拒绝该折，不报告其结果。因此，读者看到的每项结果都已收敛。这说明估计值已经稳定，无法据此判断所得映射是否正确。
#
# **已知局限。** 因子数由预设声明，未经过搜索。模型假设所有股票共用同一个从特征到载荷的映射，并且该映射在一个训练窗口内保持不变。整个方法都依赖这项假设，本笔记本没有对它进行检验。所有评估都使用验证折，而案例推进到这里时，这些验证折已经被反复查看过多次。
