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
# <a id="us-equities-panel-the-same-names-sized-differently"></a>
#
# # 美国股票面板：同样的股票，不同的仓位
#
# [`16_backtest`](16_backtest.ipynb) 给每个持仓投入相同的金额。这是最简单的规则，其中却有一个值得点明的假设：模型排名第一与第五十的股票应当分得同样多的资本，价格平稳和价格剧烈波动的股票也应如此。
#
# 本笔记本保留所选股票，只改变投入金额。模型、检查点、调仓日期和持有的股票全部固定，唯一的变量是每只股票分得多少钱。我们逐一应用 `config/setup.yaml` 声明的配置方法。它们从三个不同的角度回答这个问题：
#
# - **依据预测。** `score_weighted` 给模型信心较高的股票分配更多资本，因而既相信预测的排序，也相信预测值的大小。`conformal_weighted` 则考察预测的不确定性，用各股票预测区间宽度的倒数加权，模型把握越小，投入的资本就越少。取倒数前，以当日本身的横截面第 1 百分位数作为宽度下限。这样能防止某一只预测区间异常窄的股票独占组合的整个多头或空头侧，同时无需借用未来日期的宽度。[`15_model_analysis`](15_model_analysis.ipynb) 检验过的正是这些区间宽度的校准情况，因此那项检查在这里很重要。
# - **依据各股票自身的波动率。** `inverse_vol` 给波动较大的股票投入较少资金，让各持仓贡献的波动大致相当，而投入金额可以各不相同。这里的 `risk_parity` 采用相同思路，但给波动率使用更高的幂次，在不估计股票联动关系的情况下近似实现等风险贡献。
# - **依据股票之间的联动。** `mvo_ledoit_wolf` 和 `hrp` 都读取协方差矩阵。因此，只有这两种方法能识别出两只总是同涨同跌的股票相当于把同一个赌注下了两次。前面的规则都看不见这种关系，而它恰好又需要估计。这两种方法须先有历史数据才能决策，各自需要多长的历史分别声明。
#
# **这里不再运行等权，因为它已有回测结果。** 每一行都以等权结果为比较基准，[`16_backtest`](16_backtest.ipynb) 已经运行过这项回测。
#
# **先列入围名单，这一步本身就是实质性的选择。** 若对整个模型总体中的每个成员应用所有配置方法，原本已很大的参数网格还会扩大到七倍。因此，每个不同模型配置仅保留验证集夏普比率最高的一行。配置方法只在等权规则原本就看好的策略上进行比较。若某种配置方法能挽救一个被等权规则排到末尾的模型，这个实验设计发现不了它。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 指出等权组合对各持仓作了什么假设，并说明每类配置方法用什么来替代这一假设。
# - 说明读取协方差矩阵的方法能发现哪些单只股票的配置规则看不到的关系，它为此需要什么数据，以及所声明的方法中哪些确实读取协方差矩阵。
# - 解释为什么要为每种配置方法单独声明回看窗口，以及共用一个窗口会在不知不觉中怎样影响那些只需较短历史的方法。
# - 说明按基准夏普比率筛选入围名单后，这项比较就无法发现哪一类机会。
#
# **书中对应内容**：第 17 章，第 17.2 至 17.8 节。
#
# **前置条件**：[`16_backtest`](16_backtest.ipynb) 已冻结等权基准集合，
# 本笔记本将从中选取配置。
#
# **写入内容**：为每个入围配置与配置方法的组合生成一次验证集回测，保存到
# `run_log/registry.db`，并按标签分别冻结为具名的配置集合。接下来由 [`18_risk_management`](18_risk_management.ipynb) 读取。

# %%
# 中文说明
# 生成美国股票案例在资产配置阶段的验证集回测总体。
"""Generate the US-equities allocation-stage validation population."""

import json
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
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
)
from case_studies.utils.notebook_contracts import degenerate_prediction_hashes
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_n_predictions,
    top_n_cap,
)
from utils.style import add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
BASELINE_SET_NAMES = [
    "us-equities-fwd-ret-1d-baseline-v1",
]
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# 留空表示把本次运行的结果写入案例自身的存储，这也是正式生产运行应当采用的位置。无论哪个运行层级，只要填写其他值，写入就会转向指定位置。这样可以全规模演练并与已发布结果比较，同时避免损坏已发布结果。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_MAX_BASELINE_ROWS = 0
PREVIEW_MAX_ALLOCATORS = 0
MAX_SYMBOLS = 0
# None 表示采用 `setup.yaml` 声明的宽度，整数会覆盖它。之所以在这里声明，是因为 papermill 只会为参数单元中已有的名称绑定值。如果给没有这个名称的笔记本传入 TOP_N_PREDICTIONS，它仍按原先声明的宽度进行扫描，并以退出码 0 结束。
TOP_N_PREDICTIONS = None

# %% [markdown]
# <a id="2-the-baseline-this-notebook-varies"></a>
#
# ## 2. 本笔记本要改变的基准
#
# 打开各个等权集合，检查其是否完整。下面的实验都只改变基准的一个方面。如果这里有缺口，配置方法实际比较的范围就会悄悄缩小。

# %% [markdown]
# 两个层级均通过 `open_study` 定位案例。它就地读取标签和特征，仅将写入重定向，因此预览与正式运行会在相同输入上评分，预览也不会覆盖正式结果。

# %%
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_BASELINE_ROWS or PREVIEW_MAX_ALLOCATORS or MAX_SYMBOLS:
        raise ValueError("Canonical execution cannot declare preview reductions")
    if not BASELINE_SET_NAMES or len(BASELINE_SET_NAMES) != len(set(BASELINE_SET_NAMES)):
        raise ValueError("Canonical execution requires unique named baseline sets")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if (
        not PREVIEW_LABELS
        or PREVIEW_MAX_BASELINE_ROWS < 1
        or PREVIEW_MAX_ALLOCATORS < 1
        or MAX_SYMBOLS < 1
    ):
        raise ValueError(
            "Preview execution requires labels and explicit row, allocator, and symbol limits"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="3-which-baseline-rows-can-be-re-sized"></a>
#
# ## 3. 哪些基准行可以重新配置仓位
#
# 记录必须完整、属于验证数据划分，并且由本次运行所选层级生成。若有任何一项不符，就明确报错，避免静默删行。这样下文确实是从所声明的总体中选出入围名单。

# %%
backtest_catalog = study.backtests.table(include_preview=True)
if EXECUTION_TIER == "canonical":
    baseline_sets = tuple(CandidateSet.one(study, name=name) for name in BASELINE_SET_NAMES)
    if any(result_set.member_kind != "backtest" for result_set in baseline_sets):
        raise ValueError("Every declared baseline set must contain backtests")
    baseline_members = tuple(
        member for result_set in baseline_sets for member in result_set.members
    )
    if len(baseline_members) != len(set(baseline_members)):
        raise ValueError("Declared baseline sets overlap")
    baseline = backtest_catalog.filter(pl.col("backtest_hash").is_in(baseline_members))
    if baseline.height != len(baseline_members):
        raise ValueError("The backtest catalog does not contain every baseline member")
else:
    baseline = (
        backtest_catalog.filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("stage") == "signal")
            & pl.col("label").is_in(PREVIEW_LABELS)
        )
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(PREVIEW_MAX_BASELINE_ROWS)
    )

ineligible = baseline.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | (pl.col("stage") != "signal")
    | ~pl.col("complete")
    | pl.col("sharpe").is_null()
    | ~pl.col("sharpe").is_finite()
)
if baseline.is_empty() or not ineligible.is_empty():
    raise ValueError("Allocation requires complete finite equal-weight validation rows")

# %% [markdown]
# <a id="3b-the-rows-that-rank-but-do-not-forecast"></a>
#
# ## 3b. 能排出顺序却没有预测能力的记录
#
# 如果正则化线性模型在某一折中把所有系数都压缩为零，它在这一折上就只预测同一个常数。回测仍能运行：常数分数无法区分股票，因此前 k 名规则会持有打破平局后排在前面的股票，组合也就变成很少换仓的买入持有策略。这里它的夏普比率*看起来不错*，因为交易笔数只有 5,761 笔，而非 121,521 笔。因此，那些主导每个有效成员表现的交易成本，它几乎没有承担。
#
# **这里是将这些记录排除在比较之外，而非因记录无效而报错。** 上述记录都是基准总体的有效成员，生成它们的扫描本身没有筛除退化预测；`nasdaq100_microstructure/14_backtest` 同样是在实际使用时才补上这项检查。必须防止的是它们进入排行榜。`selectable_validation_candidates` 在确定承载策略的配置时已经拒绝使用它们，因此若这里漏掉筛选，配置方法比较与策略候选池就会对哪些配置有资格参加给出不同的答案。

# %%
degenerate = degenerate_prediction_hashes(study.root)
excluded = baseline.filter(pl.col("prediction_hash").is_in(degenerate))
baseline = baseline.filter(~pl.col("prediction_hash").is_in(degenerate))
if baseline.is_empty():
    raise ValueError("Every baseline row is a constant-prediction set")
# 显示文字：共 `{excluded.height + baseline.height}` 行基准记录，其中 `{excluded.height}` 行属于常数预测集合，排除后剩余 `{baseline.height}` 行。
print(
    f"{excluded.height} of {excluded.height + baseline.height} baseline rows excluded as "
    f"constant-prediction sets, leaving {baseline.height}"
)
excluded.select("label", "family", "config_name", "prediction_hash", "sharpe", "max_drawdown")

# %% [markdown]
# <a id="4-the-shortlist-and-what-it-costs"></a>
#
# ## 4. 入围名单及其代价
#
# 每个不同的模型配置按基准夏普比率选取一行。省略这一步，就需要对整个模型总体的每个成员应用所有配置方法，使原本已很大的网格再乘以配置方法的数量。
#
# **这项选择会遮蔽什么，需要说清楚。** 配置方法的比较只涉及等权规则本来就排名靠前的策略。如果一种配置方法的价值恰好在于挽救等权下排名靠后的模型，此设计就无法发现它。后面任何结果都不足以否定这类方法的存在。

# %% tags=["results"]
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
top_n = TOP_N_PREDICTIONS
label_cap = top_n_cap(top_n)
checkpoints_per_config = get_checkpoints_per_config(CASE_STUDY_ID)
if checkpoints_per_config != 1:
    raise ValueError(
        "backtest.sweep.checkpoints_per_config is "
        f"{checkpoints_per_config}; this notebook advances one checkpoint per "
        "model configuration"
    )
shortlist_parts = []
for label in baseline.get_column("label").unique().sort().to_list():
    ranked = baseline.filter(pl.col("label") == label).sort(
        "sharpe", "backtest_hash", descending=[True, False]
    )
    per_label = ranked.unique(
        subset=["family", "config_name"],
        keep="first",
        maintain_order=True,
    )
    # `top_n` 设为 0 表示请求所有配置，本 setup.yaml 中的 `top_n_predictions.signal` 就采用这个约定。直接把 0 传给 `.head` 却会得到相反的结果。这样产生的空名单曾使后面的流程报出“等权基准没有留下可用于配置的候选项”，把调用方声明的宽度错归因于基准。
    if label_cap is not None:
        per_label = per_label.head(label_cap)
    shortlist_parts.append(per_label)
shortlist = pl.concat(shortlist_parts).sort("label", "sharpe", descending=[False, True])
if shortlist.is_empty():
    raise RuntimeError("The equal-weight baseline produced no allocation survivors")

shortlist.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "prediction_hash",
    "backtest_hash",
    "sharpe",
)

# %% [markdown]
# <a id="5-planning-one-backtest-per-allocator"></a>
#
# ## 5. 为每种配置方法规划回测
#
# 将每个入围配置与每个已声明的配置方法组合，在运行第一次回测之前先记下所有组合的标识。
#
# **每种配置方法分别声明需要的历史长度。** 使用协方差矩阵的方法必须先积累足够多的行情条才能估计矩阵，而且不同方法的需求各异。这里的均值–方差方法声明了更长的窗口，因为观测值过少时，收缩估计会把矩阵几乎完全拉回目标矩阵，最终得到一个名义不同却接近等权的结果。因此，各方法分别按自身所需的历史长度运行和接受评估。
#
# `SUPERSEDES_POPULATION` 和 `SUPERSEDES_SETS` 指明本次运行将替代哪一版结果。总体和候选集合都不可更改，因此重跑时若纳入不同的成员，就须说明取代的是哪个快照，否则登记系统会拒绝写入。两者默认均为空，适用于首轮运行以及读者全新克隆后的环境。若提交声明的哈希值会遭拒绝，`population_supersedes` 和 `candidate_set_supersedes` 就不提供该值。

# %% [markdown]
# **按标签与预热长度的组合缓存价格。** 不同配置方法在首次决策前所需的历史长度不同：只读取预测的方法无需预热，逐只股票计算的方法需要一个波动率窗口，估计协方差矩阵的方法则需更长的回看期。传给成员的价格数据框会被计算摘要并纳入成员标识，所以每个成员必须收到与自身预热要求相符的数据。采用上述缓存键既能保证这一点，也能让每份不同的价格数据只载入一次。

# %%
_price_cache: dict[tuple[str, int], object] = {}


def prices_for(label, warmup_periods):
    key = (str(label), int(warmup_periods))
    if key not in _price_cache:
        _price_cache[key] = load_backtest_prices_for(
            CASE_STUDY_ID,
            label,
            split="validation",
            max_symbols=MAX_SYMBOLS,
            warmup_periods=int(warmup_periods),
        )
    return _price_cache[key]


allocators = [
    config for config in get_allocators(CASE_STUDY_ID) if config["method"] != "equal_weight"
]
if EXECUTION_TIER == "preview":
    allocators = allocators[:PREVIEW_MAX_ALLOCATORS]
if not allocators or any(config["method"] == "equal_weight" for config in allocators):
    raise ValueError("Allocation requires at least one non-baseline sizing method")

prediction_catalog = study.predictions.table(include_preview=True)
backtest_config = get_backtest_config(CASE_STUDY_ID)
planned_requests = []
plan_rows = []


# %%
def plan_allocation_member(label, prices, allocation, baseline_row):
    selected_prediction = prediction_catalog.filter(
        pl.col("prediction_hash") == baseline_row["prediction_hash"]
    )
    if selected_prediction.height != 1:
        raise ValueError("A baseline survivor must resolve one prediction catalog row")
    baseline_spec = json.loads(baseline_row["spec_json"])
    signal = dict(baseline_spec["strategy"]["signal"])
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        allocation=allocation,
        prices=prices,
        chapter="ch17",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One allocation request must plan one backtest")
    expected_hash = plan.expected_hashes[0]
    request = {
        "label": label,
        "selection": selected_prediction,
        "signal": signal,
        "allocation": allocation,
        "prediction_hash": baseline_row["prediction_hash"],
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "family": baseline_row["family"],
        "config_name": baseline_row["config_name"],
        "checkpoint_kind": baseline_row["checkpoint_kind"],
        "checkpoint_value": baseline_row["checkpoint_value"],
        "allocation": allocation["method"],
        "prediction_hash": baseline_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
for label in shortlist.get_column("label").unique().sort().to_list():
    for baseline_row in shortlist.filter(pl.col("label") == label).iter_rows(named=True):
        for allocation in allocators:
            prices = prices_for(
                label, strategy_warmup_periods({"strategy": {"allocation": allocation}})
            )
            request, row = plan_allocation_member(label, prices, allocation, baseline_row)
            planned_requests.append(request)
            plan_rows.append(row)

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "family", "config_name", "checkpoint_value", "allocation", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The allocation plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-allocation-v1"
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
# <a id="6-running-them"></a>
#
# ## 6. 运行回测
#
# 每个成员独立运行。某个配置与某种方法的组合失败，只会损失该次回测，其余结果仍然可用。

# %%
execution_rows = []
failure_rows = []


def execute_allocation_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        allocation=request["allocation"],
        prices=prices,
        chapter="ch17",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Allocation execution changed its planned identity")
    return {
        "label": request["label"],
        "prediction_hash": request["prediction_hash"],
        "allocation": request["allocation"]["method"],
        "backtest_hash": execution.results[0].hash,
        "status": execution.diagnostics[0]["status"],
    }


# %% tags=["results"]
for label in shortlist.get_column("label").unique().sort().to_list():
    for request in (item for item in planned_requests if item["label"] == label):
        try:
            prices = prices_for(
                label,
                strategy_warmup_periods({"strategy": {"allocation": request["allocation"]}}),
            )
            execution_rows.append(execute_allocation_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "prediction_hash": request["prediction_hash"],
                    "allocation": request["allocation"]["method"],
                    "backtest_hash": request["expected_hash"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

# %% tags=["results"]
execution_diagnostics = pl.DataFrame(
    execution_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "allocation": pl.String,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "allocation": pl.String,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Allocation population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="7-naming-the-allocation-sets"></a>
#
# ## 7. 为配置集合命名
#
# 每个标签对应一个冻结集合，只有未缩小范围的正式运行才可发布。原因见 [`16_backtest`](16_backtest.ipynb)。
#
# **冻结也是可比性检查。** 这里没有另外声明哪些差异仍可视为可比，因此 `CandidateSet.create` 要求所有成员的评估协议逐字段一致。如果两行的夏普比率来自不同的验证折，就不能拿它们给同一对象排序，这项检查会阻止它们被一起冻结。

# %% tags=["results"]
set_rows = []
completed = study.backtests.table(include_preview=True).filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed.height != planned_population.height
    or completed.filter(~pl.col("complete")).height
    or completed.filter(pl.col("stage") != "allocation").height
    or completed.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The allocation catalog is incomplete or mis-staged")
if EXECUTION_TIER == "canonical":
    for label in completed.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-allocation-v1"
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
# <a id="8-what-came-out"></a>
#
# ## 8. 运行结果
#
# 将每种方法与其出发点，即对应的等权基准行比较。两边使用相同的模型、检查点、股票和日期，只有所投资金不同。
#
# **差异小也是结果。** 在股票众多的横截面上，等权之所以是很强的基准，恰恰因为它无需作任何可能出错的估计。使用协方差矩阵的方法要胜过它，就必须把矩阵估计得足够好。如果差异很小，说明在此处估计带来的收益不足以抵偿误差，不能据此推断仓位大小无关紧要。
#
# **此处尚未扣除成本。** 不同方法的交易量不同，换手要到 [`19_costs`](19_costs.ipynb) 中才计费。因此，在这里表现更好的方法未必能在扣费后维持优势。

# %% tags=["results"]
allocation_results = planned_population.select("label", "allocation", "backtest_hash").join(
    completed.select("backtest_hash", "sharpe"),
    on="backtest_hash",
    how="inner",
    validate="1:1",
)
if allocation_results.height != planned_population.height:
    raise RuntimeError("The plotted allocation population differs from the planned population")

fig, ax = plt.subplots(figsize=(10, 5))
allocator_order = allocation_results.get_column("allocation").unique().sort().to_list()
labels = allocation_results.get_column("label").unique().sort().to_list()
# `ml4t_palette` 返回一个含指定数量颜色的列表，因此只调用一次，再按索引选取颜色。
palette = ml4t_palette(len(labels), categorical=True)
for index, label in enumerate(labels):
    label_rows = allocation_results.filter(pl.col("label") == label)
    positions = [allocator_order.index(name) for name in label_rows.get_column("allocation")]
    # 每个标签加上少量固定的水平偏移，让同一配置方法的三个点可以分别数清，而不会完全重叠。横向位置本身没有额外含义。
    offset = (index - (len(labels) - 1) / 2) * 0.14
    ax.scatter(
        [position + offset for position in positions],
        label_rows["sharpe"],
        alpha=0.6,
        s=22,
        color=palette[index],
        edgecolors="none",
        label=label,
    )
zero_line(ax)
ax.set_xticks(range(len(allocator_order)), allocator_order, rotation=25, ha="right")
ax.set_xlim(-0.5, len(allocator_order) - 0.5)
# 显示文字：验证集夏普比率
ax.set_ylabel("Validation Sharpe")
# 显示文字：入围配置按资产配置方法划分的验证集夏普比率
# 显示文字：每个点代表一个入围配置与一种配置方法的组合，颜色表示标签
add_message_title(
    ax,
    "Validation Sharpe by allocator, for the shortlisted configurations",
    subtitle="One point per shortlisted configuration and allocator, coloured by label",
)
ax.legend(fontsize=8, frameon=False)
# 图像替代文本依据计数描述结果。从数据框中可以直接数出有多少种方法在至少一个配置上超过零。某个面板若没有跑赢基准，却被描述为跑赢了基准，这种说法会被数据直接推翻。
_above = allocation_results.group_by("allocation").agg(best=pl.col("sharpe").max())
_n_positive = int((_above.get_column("best") > 0).sum())
# 显示文字：散点图每列代表一种配置方法，零值用虚线表示。每个点是由该方法重新分配资金后的一个入围配置，纵坐标是其验证集夏普比率。三个标签采用不同颜色，横向略作错开。根据底层数据框计数，`{_above.height}` 种配置方法中有 `{_n_positive}` 种至少在一个配置上取得正的夏普比率。
show_with_alt(
    fig,
    "A scatter plot with one column per allocator and a dashed line at zero. Each point is one "
    "shortlisted configuration re-sized by that allocator, placed at its validation Sharpe, with "
    "the three labels offset slightly from one another and coloured separately. Counted from the "
    f"underlying frame, {_n_positive} of {_above.height} allocators reach a positive Sharpe on at "
    "least one configuration.",
)

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **此处每一行与基准都恰好只有一项差别。** 模型、检查点、各日期的持仓股票全部相同，改变的只有投入金额。因此观察到的差异才可以归因于仓位配置规则。
#
# **在广泛的股票横截面中，等权难以战胜，原因在于估计误差。** 使用协方差矩阵的方法只能用有限窗口估计矩阵。在有三千只股票的横截面上，每个参数能分到的观测值远少于小型股票池。某种方法在这里未能跑赢等权，说明它所依赖的估计还不够准确，带来的收益不足以补偿估计代价。单凭这一点无法断言仓位无关紧要。
#
# **入围名单限定了实验的发现范围。** 配置方法只在等权已经排在前列的策略上比较，因此无法发现那些能挽救等权下排名靠后的模型的配置方法。
#
# **结果仍未扣除成本，各方法的换手率也不同。** 更积极调整权重的规则交易更多，所以在 [`19_costs`](19_costs.ipynb) 对交易计费后，当前的排名可能发生改变。
#
# **已知局限。** 使用协方差矩阵的方法对回看长度敏感。这里每种方法只声明一个窗口，没有扫描多个窗口，因此无法区分方法本身与所选窗口的影响。到这个阶段，验证折已经反复使用了许多次。
#
# **下一步**：[`18_risk_management`](18_risk_management.ipynb) 将叠加一层规则，使组合可以
# 在下一次调仓前提前平仓。
