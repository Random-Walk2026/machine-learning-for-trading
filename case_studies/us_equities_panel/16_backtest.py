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
# <a id="us-equities-panel-from-a-ranking-to-a-book-at-equal-weight"></a>
#
# # 美国股票面板：从股票排名到等权持仓
#
# 前面的笔记本都只产生**预测**：每个交易日为每只股票给出一个数，表示预期排名。迄今为止还没有建立任何头寸。本笔记本把排序变成投资组合，也是本案例首次可以用实际盈亏而非相关系数衡量结果的地方。
#
# **有意选用最简单的规则。** 在每个调仓日按模型预测给股票排序，做多前 *k* 只，做空后 *k* 只，给每个头寸分配相同金额。此处不按预测信心加权，也不设风险目标或叠加风控。后面两本笔记本才引入这些做法，并逐一与本笔记本的结果比较。
#
# **为什么等权是一项合适而且有力的基准？** 仓位配置规则既可能让一个排名显得格外出色，也可能埋没它。若在复杂的配置规则下衡量模型，就会混淆两种影响。等权引入的额外因素最少：只要其他条件相同，两个模型的表现差异就来自排序。想靠偶然因素战胜这个基准也很难，因此 [`17_portfolio_management`](17_portfolio_management.ipynb) 中的比较才值得做。
#
# **各模型总体中的每个成员都进入回测。** 即使某个模型的信息系数排名较差，也照样回测，因为排序准确性和策略业绩回答的是不同问题。模型可以准确排列股票，却因为交易过于频繁，全部收益都被换手吃掉；另一个模型的排序平平，却可能持有一个没有这种问题的组合。若在回测前按排序指标初筛，就等于用第一个问题的答案替第二个问题作决定。
#
# **策略选择从这里才真正开始。** 之前的每本笔记本都说“选择在 `16_backtest` 进行”。本笔记本生成选择所依据的验证回测，并冻结候选总体。真正作出选择的是接下来的策略笔记本。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 描述如何把横截面排名变成多空组合，并列出每次调仓需要作出的所有决定。
# - 说明为什么最简单的仓位规则最适合作为基准，以及用复杂的资产配置方法比较模型会混淆哪些因素。
# - 解释为什么要回测整个模型总体，而不是先按排名准确性挑选候选名单。
# - 解读由多个模型与前 *k* 名选项组成的网格中的验证集夏普比率，并说明沿各轴分别改变了什么。
#
# **书中对应内容**：第 16 章，第 16.4 至 16.8 节。
#
# **前置条件**：从 [`06_linear`](06_linear.ipynb) 到
# [`13b_ipca`](13b_ipca.ipynb) 的模型笔记本已经冻结下列具名预测集合，且 [`15_model_analysis`](15_model_analysis.ipynb) 已确认每个集合均完整。
#
# **写入内容**：对每个预测集合成员和每个前 *k* 名选项的组合各运行一次验证回测，结果写到
# `run_log/registry.db`，并按标签分别冻结为具名的基准集合。[`17_portfolio_management`](17_portfolio_management.ipynb) 在此处胜出的策略上改变仓位，[`18_risk_management`](18_risk_management.ipynb) 叠加风控，[`19_costs`](19_costs.ipynb) 则对所得结果计收交易成本。

# %%
# 中文说明
# 生成完整的美国股票等权验证基准。
"""Generate the complete US-equities equal-weight validation baseline."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    CandidateSet,
    OfficialPopulation,
    candidate_set_supersedes,
    open_study,
    plan_backtests,
    population_supersedes,
    run_backtests,
)
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.sweep_config import get_entry_schemes_for
from utils.style import COLORS, add_message_title, show_with_alt, zero_line

# %% [markdown]
# <a id="which-prediction-sets-enter-the-pool"></a>
#
# ### 哪些预测集合进入候选池
#
# 每本模型笔记本都按标签和模型族为结果命名并冻结。下列集合构成本等权基准要评比的候选池。如果名单里缺少一个名称，对应的模型族就完全没有参赛机会，因此名单本身界定了后续策略流程可以选择的范围。
#
# **这里有意排除了周频实验。** [`12_dl_weekly`](12_dl_weekly.ipynb) 只用周五的决策时间网格拟合 `fwd_ret_5d`，其预测却与下面的日频模型采用相同的标签。若将二者一同排序，便是在比较不同决策日期集合上的评分：一组覆盖每个交易日，另一组只覆盖约五分之一，然后把差异误读成模型差异。周频实验仍会执行并登记，但不在此处入选。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PREDICTION_SET_NAMES = [
    "us-equities-fwd-ret-1d-linear-v1",
    "us-equities-fwd-ret-5d-linear-v1",
    "us-equities-fwd-ret-21d-linear-v1",
    "us-equities-fwd-ret-1d-gbm-v1",
    "us-equities-fwd-ret-5d-gbm-v1",
    "us-equities-fwd-ret-21d-gbm-v1",
    "us-equities-fwd-ret-1d-tabular-dl-v1",
    "us-equities-fwd-ret-1d-nlinear-v1",
    "us-equities-fwd-ret-1d-lstm-v1",
    "us-equities-fwd-ret-1d-pca-v1",
    "us-equities-fwd-ret-1d-ipca-v1",
]
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# 留空表示把本次运行的结果写入案例自身的存储，这也是正式生产运行应当采用的位置。无论哪个运行层级，只要填写其他值，写入就会转向指定位置。这样可以全规模演练并与已发布结果比较，同时避免损坏已发布结果。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_FAMILIES = []
PREVIEW_CONFIG_NAMES = []
PREVIEW_MAX_PREDICTIONS = 0
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="2-every-model-no-shortlist"></a>
#
# ## 2. 所有模型都参加，不预先筛选
#
# 打开上面列出的具名集合并核对成员，每个成员都会进入回测。两个层级都通过 `open_study` 定位案例。它就地读取标签和特征，仅将写入重定向，因此预览与正式运行会在相同输入上评分，预览也不会覆盖正式结果。
#
# 如开头所述，此处不会按预测指标筛选。模型即使能很好地给整个横截面排序，过多交易也能让它在扣除换手成本后毫无所得；排序普通的模型也可能持有表现不错的组合。整套设计就是为了避免拿排序表现替代策略表现做判断。

# %%
preview_filters = bool(PREVIEW_LABELS or PREVIEW_FAMILIES or PREVIEW_CONFIG_NAMES)
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if preview_filters or PREVIEW_MAX_PREDICTIONS or MAX_SYMBOLS:
        raise ValueError("Canonical execution cannot declare preview reductions")
    if not PREDICTION_SET_NAMES or len(PREDICTION_SET_NAMES) != len(set(PREDICTION_SET_NAMES)):
        raise ValueError("Canonical execution requires unique named prediction sets")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if not preview_filters or PREVIEW_MAX_PREDICTIONS < 1 or MAX_SYMBOLS < 1:
        raise ValueError(
            "Preview execution requires a catalog filter, prediction limit, and symbol limit"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="3-which-rows-can-be-backtested-at-all"></a>
#
# ## 3. 哪些预测记录具备回测资格
#
# 预测记录必须完整、在验证数据划分上评分，并且出自本次运行所选的执行层级。任何一项不符，都意味着纳入该行会改变所声明的总体含义，而不只是多了一个较弱的候选项。因此程序会明确报错，避免悄悄丢弃该行。

# %%
prediction_catalog = study.predictions.table(include_preview=True)
if EXECUTION_TIER == "canonical":
    prediction_sets = tuple(CandidateSet.one(study, name=name) for name in PREDICTION_SET_NAMES)
    if any(result_set.member_kind != "prediction" for result_set in prediction_sets):
        raise ValueError("Every declared input set must contain predictions")
    prediction_members = tuple(
        member for result_set in prediction_sets for member in result_set.members
    )
    if len(prediction_members) != len(set(prediction_members)):
        raise ValueError("Declared prediction sets overlap")
    predictions = prediction_catalog.filter(pl.col("prediction_hash").is_in(prediction_members))
    if predictions.height != len(prediction_members):
        raise ValueError("The prediction catalog does not contain every declared member")
else:
    predictions = prediction_catalog.filter(pl.col("execution_tier") == "preview")
    if PREVIEW_LABELS:
        predictions = predictions.filter(pl.col("label").is_in(PREVIEW_LABELS))
    if PREVIEW_FAMILIES:
        predictions = predictions.filter(pl.col("family").is_in(PREVIEW_FAMILIES))
    if PREVIEW_CONFIG_NAMES:
        predictions = predictions.filter(pl.col("config_name").is_in(PREVIEW_CONFIG_NAMES))
    predictions = predictions.sort("prediction_hash").head(PREVIEW_MAX_PREDICTIONS)

ineligible = predictions.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | ~pl.col("complete")
)
if predictions.is_empty() or not ineligible.is_empty():
    raise ValueError(
        "The baseline requires complete validation predictions from one execution tier"
    )

# %% [markdown]
# 入选记录列出进入基准的模型族、配置、标签、检查点和确切结果标识。

# %% tags=["results"]
prediction_population = predictions.select(
    "family",
    "config_name",
    "label",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
).sort("label", "family", "config_name", "checkpoint_value", "prediction_hash")
prediction_population

# %% [markdown]
# <a id="4-planning-the-backtests-before-running-any"></a>
#
# ## 4. 先规划全部回测，再开始运行
#
# 将每行预测与每个已声明的 top-*k* 取值配对，每个组合对应一项计划回测。在首项回测启动前，先记下每项回测的标识。这样，只要缺少一项结果，就能判定本次运行未能完成，不会将其误认作一次规模较小的实验。运行中断后，也只需补跑缺项即可完成原计划。
#
# **选择 top-*k* 网格中的各个取值，是在确定要回测哪些策略，而不是在调参。** 多空两侧各持有 20 只股票与各持有 50 只股票是两种策略，持仓集中度和换手率都不同。两种策略都要回测，不预先选定其中一种。#
# `SUPERSEDES_POPULATION` 和 `SUPERSEDES_SETS` 指明本次运行要取代哪一版结果。总体和候选集合一经确定便不可更改，因此重跑时若纳入不同成员，就必须指明要取代哪个快照，否则登记库会拒绝写入。两项设置默认均为空，适用于首次运行，也适用于读者刚克隆的仓库。如果提交已声明的哈希值会被登记库拒绝，`population_supersedes` 和 `candidate_set_supersedes` 就不提交该值。

# %%
backtest_config = get_backtest_config(CASE_STUDY_ID)
planned_requests = []
plan_rows = []


def plan_baseline_member(label, prices, scheme, prediction_row):
    selected_prediction = predictions.filter(
        pl.col("prediction_hash") == prediction_row["prediction_hash"]
    )
    signal = {key: value for key, value in scheme.items() if key != "name"}
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        prices=prices,
        chapter="ch16",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One prediction and signal request must plan one backtest")
    expected_hash = plan.expected_hashes[0]
    request = {
        "label": label,
        "prediction_hash": prediction_row["prediction_hash"],
        "selection": selected_prediction,
        "signal_name": scheme["name"],
        "signal": signal,
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "family": prediction_row["family"],
        "config_name": prediction_row["config_name"],
        "checkpoint_kind": prediction_row["checkpoint_kind"],
        "checkpoint_value": prediction_row["checkpoint_value"],
        "signal": scheme["name"],
        "prediction_hash": prediction_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
for label in predictions.get_column("label").unique().sort().to_list():
    label_predictions = predictions.filter(pl.col("label") == label)
    prices = load_backtest_prices_for(
        CASE_STUDY_ID,
        label,
        split="validation",
        max_symbols=MAX_SYMBOLS,
    )
    n_assets = prices.get_column("symbol").n_unique()
    schemes = get_entry_schemes_for(
        CASE_STUDY_ID,
        label,
        n_assets,
        long_short=backtest_config.long_short,
    )
    if not schemes or any(scheme["method"] != "equal_weight_top_k" for scheme in schemes):
        raise ValueError(f"{label} does not declare only equal-weight baseline schemes")
    for prediction_row in label_predictions.iter_rows(named=True):
        for scheme in schemes:
            request, row = plan_baseline_member(label, prices, scheme, prediction_row)
            planned_requests.append(request)
            plan_rows.append(row)
    del prices

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "family", "config_name", "checkpoint_value", "signal", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The baseline plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-baseline-v1"
    official_population = OfficialPopulation.create(
        study,
        name=population_name,
        supersedes=population_supersedes(
            study, name=population_name, declared=SUPERSEDES_POPULATION
        ),
        member_kind="backtest",
        members=tuple(planned_population.get_column("backtest_hash")),
    )

planned_population

# %% [markdown]
# <a id="5-running-them"></a>
#
# ## 5. 运行回测
#
# 每项计划回测相互独立。一项失败只影响该成员，其余结果仍然可用；声明的成员名单保持完整，以便重跑时补齐。

# %%
execution_rows = []
failure_rows = []


def execute_baseline_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        prices=prices,
        chapter="ch16",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Baseline execution changed its planned identity")
    return {
        "label": request["label"],
        "prediction_hash": request["prediction_hash"],
        "signal": request["signal_name"],
        "backtest_hash": execution.results[0].hash,
        "status": execution.diagnostics[0]["status"],
    }


# %% tags=["results"]
for label in predictions.get_column("label").unique().sort().to_list():
    prices = load_backtest_prices_for(
        CASE_STUDY_ID,
        label,
        split="validation",
        max_symbols=MAX_SYMBOLS,
    )
    for request in (item for item in planned_requests if item["label"] == label):
        try:
            execution_rows.append(execute_baseline_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "prediction_hash": request["prediction_hash"],
                    "signal": request["signal_name"],
                    "backtest_hash": request["expected_hash"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
    del prices

# %% tags=["results"]
execution_diagnostics = pl.DataFrame(
    execution_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "signal": pl.String,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "signal": pl.String,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Baseline population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="6-naming-the-baseline-sets"></a>
#
# ## 6. 为基准集合命名
#
# 每个标签对应一个冻结集合，后面的笔记本会按名称打开它。只有未缩小范围的正式运行才可发布这类集合，因为同一个名字不能在两个时点指代两个不同的成员集合。
#
# **冻结也是可比性检查。** 这里没有另行声明哪些差异仍可视为可比，因此 `CandidateSet.create` 要求评估协议的每个字段在成员间都完全相同。如果两行的夏普比率来自不同验证折，就不能拿它们给同一对象排序，这项检查会阻止它们被一起冻结。

# %% tags=["results"]
set_rows = []
completed = study.backtests.table(include_preview=True).filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed.height != planned_population.height
    or completed.filter(~pl.col("complete")).height
    or completed.filter(pl.col("stage") != "signal").height
    or completed.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The baseline catalog is incomplete or mis-staged")
if EXECUTION_TIER == "canonical":
    for label in completed.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-baseline-v1"
        result_set = study.backtests.freeze(
            completed.filter(pl.col("label") == label),
            name=result_set_name,
            supersedes=candidate_set_supersedes(
                study, name=result_set_name, declared=SUPERSEDES_SETS.get(result_set_name, "")
            ),
        )
        set_rows.append(
            {"label": label, "set_name": result_set.name, "members": len(result_set.members)}
        )

compatible_sets = pl.DataFrame(
    set_rows,
    schema={"label": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="7-what-came-out"></a>
#
# ## 7. 运行结果
#
# 每个模型、检查点与前 *k* 名选项的组合各占一行。分别沿两个方向读取：固定 *k* 比较模型，可以观察排序本身的价值；固定模型比较各 *k* 值，则可观察持仓集中度如何影响结果。
#
# **这些结果还没有扣除交易成本。** 此处每个数字都是在为组合换手付出任何费用之前赚得的收益。对一个覆盖三千只股票、每日调仓的面板而言，这是一个有意留出的重大缺项；[`19_costs`](19_costs.ipynb) 将把成本计回。

# %% tags=["results"]
groups = completed.select("label", "family").unique().sort("label", "family").rows(named=True)
fig, ax = plt.subplots(figsize=(9, 5))
for position, group in enumerate(groups):
    values = completed.filter(
        (pl.col("label") == group["label"]) & (pl.col("family") == group["family"])
    ).get_column("sharpe")
    jitter = (values.arg_sort().to_numpy() % 9 - 4) / 40
    ax.scatter(
        position + jitter,
        values.to_numpy(),
        alpha=0.45,
        s=18,
        color=COLORS["blue"],
        edgecolors="none",
    )
zero_line(ax)
ax.set_xticks(
    range(len(groups)),
    [f"{group['label']}\n{group['family']}" for group in groups],
)
ax.set_xlim(-0.5, len(groups) - 0.5)
# 显示文字：验证集夏普比率
ax.set_ylabel("Validation Sharpe")
# 显示文字：按标签和模型族划分的等权回测验证集夏普比率
# 显示文字：每个点代表一次完整的等权验证回测，尚未扣除交易成本
add_message_title(
    ax,
    "Validation Sharpe of the equal-weight backtests, by label and family",
    subtitle="One point per complete equal-weight validation backtest, gross of costs",
)
# 显示文字：条带散点图中，每个标签与模型族的组合各占一列。每个点代表一次完整等权验证回测，纵坐标是夏普比率，在所属列内略微横向分散，使原本重叠的点仍可分辨。水平虚线标出零值。
show_with_alt(
    fig,
    "A strip plot with one column per label and model family. Each point is one complete "
    "equal-weight validation backtest, placed at its Sharpe ratio on the vertical axis and "
    "spread horizontally within its column so overlapping points stay visible. A dashed "
    "horizontal reference line marks zero.",
)

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **排序能力与策略表现的差别在这里显现。** 此前，各模型都按横截面排序的准确性评分。策略收益既取决于排序本身，*也*取决于排名变动的频率，因为持仓每变动一次就需要交易。即使模型排序准确，组合也可能换手过于频繁，以至于换手成本耗尽排序带来的收益。前面的笔记本无法揭示这一点。
#
# **等权使比较聚焦于模型。** 除了预测值本身，这里没有再从数据中估计其他量。因此，在相同的持仓数量下，两条模型记录之间的表现差异来自预测排序。后续加入的每一种仓位配置规则，都要与这个基准比较，证明自身的价值。
#
# **top-*k* 是策略设计的一个维度，不是调参维度。** 多空两侧各持有二十只股票与各持有五十只股票是两种策略，持仓集中度、换手率和策略容量都不同。两种策略都要回测，不预先选定其中一种。
#
# **这里的结果均未扣除交易成本。** 回测没有计入佣金、买卖价差或空头仓位的借券成本。对于在三千只股票中选股、每日调仓的多空组合，省略这些成本对结果影响很大。[`19_costs`](19_costs.ipynb) 会计入这些成本。在此之前，本页的数字都不代表投资者实际能拿到的结果。
#
# **已知局限。** 案例推进到这本笔记本时，各验证折的结果已经过反复查看，因此验证集夏普比率是用于筛选策略的统计量，不能作为未来业绩的估计。评估未来表现要看留出集，它只在最后启用一次。组合按固定时间表调仓，没有容量约束，因此无论一只股票的成交量能否承接相应头寸，回测都会按规则给出的规模建仓。
#
# **下一步**：[`17_portfolio_management`](17_portfolio_management.ipynb) 将保留入选的股票，改变资金在这些股票之间的分配方式。
