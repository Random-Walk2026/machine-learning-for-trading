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
# <a id="us-equities-panel-how-much-friction-the-strategy-can-absorb"></a>
#
# # 美国股票面板：策略能承受多大的交易摩擦
#
# 此前有三本笔记本在这个面板上构建策略，并在不另计交易费用的情况下衡量表现。[`16_backtest`](16_backtest.ipynb) 将各模型的预测排序，等权做多靠前股票、做空靠后股票；[`17_portfolio_management`](17_portfolio_management.ipynb) 改变这些股票之间的资金分配方式；[`18_risk_management`](18_risk_management.ipynb) 在其上加入止损与退出规则。本篇接过这些结果，回答前几步未能回答的问题：交易成本高到什么程度，这个策略就不再值得做？
#
# **这里做敏感性分析，不再进行策略筛选。** 先为每种标签固定一个配置，即前三个阶段所产生策略中验证期夏普比率最高的一个，再把所有声明的成本水平分别施加于同一固定策略。已选配置不可替换；如果成本扫描可以改变候选排名，就变成按成本假设选策略，而非检验既定策略能否承受成本。
#
# **两种收费方式，代表两种不同假设。** 按**基点**计费时，费用是交易金额的一定比例。所以，同样交易一百美元，股价五美元和五百美元的股票费用相同。按**每股**计费时，每股收费固定，因此同样金额下，低价股的交易费是高价股的一百倍。这个面板同时包含两者，而该策略持仓众多的区域，恰是两种假设差异最明显之处。因此两套网格都要扫描并并列报告。
#
# **本面板以基点成本为主要结果，每股成本仅作探索。** 原因在于样本的股价下限为五美元，上至数百美元；而历史 K 线价格已因拆股和股息复权。在复权价格上扣固定每股费用，并不等于当时实际支付的费用。`config/setup.yaml` 记录了两类结果的定位。
#
# **学习目标。** 完成本篇后，你应能：
#
# - 说明为什么成本扫描必须先固定策略，以及如果允许重新排列候选，实际会依据什么选策略。
# - 根据流程推导可供重算成本的策略来源阶段，而不手写固定清单，并指出手写清单会悄然遗漏什么。
# - 解释按金额比例计费与按每股计费的区别，识别二者何种投资范围内最容易分歧。
# - 解读净业绩与成本水平的关系曲线，说明过零点对实际可交易性能够支持怎样的判断、还有哪些限制。
#
# **教材对应内容**：第 18 章第 18.2-18.5 节
#
# **先修内容**：[`16_backtest`](16_backtest.ipynb)、
# [`17_portfolio_management`](17_portfolio_management.ipynb) 和 [`18_risk_management`](18_risk_management.ipynb) 发布本篇要重新计价的三个策略阶段。

# %%
# 中文说明
# 生成美国股票交易成本敏感性分析所用的验证回测集合。
"""Generate the US-equities cost-sensitivity validation population."""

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
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_per_share_commission,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from utils.style import add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
BASELINE_SET_NAMES = [
    "us-equities-fwd-ret-1d-baseline-v1",
]
ALLOCATION_SET_NAMES = [
    "us-equities-fwd-ret-1d-allocation-v1",
]
RISK_SET_NAMES = [
    "us-equities-fwd-ret-1d-risk-overlay-v1",
]
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# 留空表示写入本案例自己的存储，这是正式运行所需的行为。填写其他值会将任何层级的运行写入重定向至该位置。通过这种方式可按完整规模演练并与正式发布结果比较，而不会损坏后者。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_MAX_SOURCE_ROWS = 0
PREVIEW_MAX_COST_VALUES = 0
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="1-which-strategies-get-re-priced"></a>
#
# ## 1. 哪些策略会被重新计价
#
# 成本扫描应以已选定的策略为起点，衡量其在不同交易成本下的价值。因此候选来源应包括所有能产生最终可继续使用配置的阶段。这里从流程推导该集合，因为增加新阶段时，手写清单会立即过时。
#
# `STAGE_SEQUENCE` 给出各回测阶段顺序：信号、配置、风控叠加，最后是成本敏感性。最后阶段以前的所有阶段都可能产出策略，因此来源池等于整个序列去掉终末阶段。
#
# **如果遗漏一个来源阶段，程序不会自动报错。** 风控叠加与它所基于的配置共用预测哈希，因此即使来源池漏掉 `risk_overlay`，程序仍会为每个标签找到一个来源，只是找到的是未加风控的版本。画出的成本曲线名义上属于一种策略，实际却来自另一种。通过推导来源池，后续增设阶段也能自动纳入，无须有人记得回来修改本篇。
#
# 两个运行层都用 `open_study` 解析案例。标签、特征及此前结果在原位置读取，只有写入被重定向。因此预览扫描与正式运行使用相同输入，同时不会意外覆盖正式结果。

# %%
PRE_COST_STAGES = tuple(stage for stage in STAGE_SEQUENCE if stage != "cost_sensitivity")

declared_set_names = [*BASELINE_SET_NAMES, *ALLOCATION_SET_NAMES, *RISK_SET_NAMES]
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_SOURCE_ROWS or PREVIEW_MAX_COST_VALUES or MAX_SYMBOLS:
        raise ValueError("Canonical execution cannot declare preview reductions")
    if not declared_set_names or len(declared_set_names) != len(set(declared_set_names)):
        raise ValueError("Canonical execution requires unique named strategy sets")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if (
        not PREVIEW_LABELS
        or PREVIEW_MAX_SOURCE_ROWS < 1
        or PREVIEW_MAX_COST_VALUES < 1
        or MAX_SYMBOLS < 1
    ):
        raise ValueError(
            "Preview execution requires labels and explicit row, cost, and symbol limits"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="2-the-rows-this-run-will-sweep"></a>
#
# ## 2. 本轮扫描的记录
#
# 正式运行按名称取得冻结集合。预览运行则从已声明标签中选取夏普比率最高的若干行，最多不超过其声明的数量上限。这样可低成本完成缩小规模的验证，又不会写入正式发布结果。

# %%
backtest_catalog = study.backtests.table(include_preview=True)
if EXECUTION_TIER == "canonical":
    declared_sets = tuple(CandidateSet.one(study, name=name) for name in declared_set_names)
    if any(result_set.member_kind != "backtest" for result_set in declared_sets):
        raise ValueError("Every declared input set must contain backtests")
    source_members = tuple(member for result_set in declared_sets for member in result_set.members)
    if len(source_members) != len(set(source_members)):
        raise ValueError("Declared baseline and allocation sets overlap")
    eligible = backtest_catalog.filter(pl.col("backtest_hash").is_in(source_members))
    if eligible.height != len(source_members):
        raise ValueError("The backtest catalog does not contain every declared strategy member")
else:
    eligible = (
        backtest_catalog.filter(
            (pl.col("execution_tier") == "preview")
            & pl.col("stage").is_in(PRE_COST_STAGES)
            & pl.col("label").is_in(PREVIEW_LABELS)
        )
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(PREVIEW_MAX_SOURCE_ROWS)
    )

ineligible = eligible.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | ~pl.col("stage").is_in(PRE_COST_STAGES)
    | ~pl.col("complete")
    | pl.col("sharpe").is_null()
    | ~pl.col("sharpe").is_finite()
)
if eligible.is_empty() or not ineligible.is_empty():
    raise ValueError("Cost analysis requires complete finite selection-eligible validation rows")

# %% [markdown]
# <a id="3-fixing-the-strategy-that-will-be-re-priced"></a>
#
# ## 3. 固定要重新计价的策略
#
# 每种标签保留一个配置，按前述来源池中的验证夏普选取。`setup.yaml` 声明保留数量为 `cost_sensitivity: 1`。这正是本节设计的核心：如果同时扫描多种策略与多档成本，最后的表将难以区分成本效应与策略自身的差异。
#
# 至此，决定策略身份的每个要素都已固定：由哪个模型及其哪个检查点产生预测，信号如何将预测转换为仓位，各股票如何分配资金，以及是否叠加了风控。从这里开始只改变成本。
#
# **“是否叠加风控”要有意识地随配置一并保留。** 信号或配置阶段的策略没有叠加规则，回测运行器把缺省的风控当作没有风控。因此，若给风控策略重算成本时遗漏其风险规格，回测会顺利执行，却把未加风控策略的成本曲线冠以风控策略的名称。这与从来源池遗漏 `risk_overlay` 是从两端走向同一种错误。第 4 节保留相应区块；若来源标为风控阶段而规格不含风险区块，则拒绝运行。
#
# **每个标签只留一个配置，因此有些汇总不会表现出宽度。** 对配置求中位数、范围或置信带时，输入仅一行，所以三者重合。这是候选缩减至一个的结果，不能理解为稳定性的证据。
#
#
# **价格要按标签和预热期一起缓存。** 策略会记录实际收到的价格数据表摘要，而各配置器在首次决策前需要的历史长度不同：简单加权无需预热，波动率倒数与风险平价需要波动率窗口，均值－方差方法则有更长回看期。如果只给每个标签建一张足以覆盖最长预热要求的表，按各成员自身预热期重算时将无法复现同一摘要，而后续笔记本和留出评估都会专门核对这一点。

# %% tags=["results"]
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


top_n = get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
selected_parts = []
for label in eligible.get_column("label").unique().sort().to_list():
    selected_parts.append(
        eligible.filter(pl.col("label") == label)
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(top_n)
    )
selected_sources = pl.concat(selected_parts).sort("label", "backtest_hash")
if selected_sources.is_empty():
    raise RuntimeError("No cost-sensitivity source configuration was selected")

selected_sources.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "stage",
    "prediction_hash",
    "backtest_hash",
    "sharpe",
)

# %% [markdown]
# <a id="4-the-two-cost-grids"></a>
#
# ## 4. 两套成本网格
#
# **基点网格**按成交金额的一定比例收费，并将它平均分到两项交易成本：佣金与跨越买卖价差造成的滑点。等分是一项声明的假设，未做实测；扫描变化的是成本总额。
#
# **每股成本网格**收取设定的每股佣金，再加每股固定、以美分计的半价差。**半价差**代表一次往返交易中一条交易腿跨越买卖报价所付的价差成本，因此完整往返要支付两次。
#
# 第一次回测运行前，即应记录所有身份标识，理由与预先确定模型候选集合相同。否则扫描若只完成一部分，看上去容易被误认为原计划规模较小，而非部分失败。
#
# `SUPERSEDES_POPULATION` 和 `SUPERSEDES_SETS` 指明本次运行替代的版本。候选总体和候选集均不可变，因此若重跑导致成员变化，必须指出替代哪份快照，否则注册表拒绝写入。首次运行或读者使用干净克隆时，两者默认留空正合适。`population_supersedes` 与 `candidate_set_supersedes` 在提交某个声明哈希会遭拒时，就不会提供该哈希。

# %%
bps_values = get_cost_grid_bps(CASE_STUDY_ID)
half_spread_values = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
if EXECUTION_TIER == "preview":
    bps_values = bps_values[:PREVIEW_MAX_COST_VALUES]
    half_spread_values = half_spread_values[:PREVIEW_MAX_COST_VALUES]
if not bps_values or not half_spread_values:
    raise ValueError("Both configured cost regimes require at least one value")

per_share_commission = get_per_share_commission(CASE_STUDY_ID)

# %%
cost_requests = [
    {
        "regime": "bps",
        "cost_value": total_bps,
        "costs": {
            "model": "percentage",
            "commission_bps": total_bps / 2,
            "slippage_bps": total_bps / 2,
        },
    }
    for total_bps in bps_values
]
cost_requests.extend(
    {
        "regime": "per_share",
        "cost_value": half_spread,
        "costs": {
            "model": "per_share_plus_spread",
            "per_share": per_share_commission,
            "minimum": 0.0,
            "default_half_spread_usd": half_spread,
            "spread_convention": "half_spread",
        },
    }
    for half_spread in half_spread_values
)

prediction_catalog = study.predictions.table(include_preview=True)
planned_requests = []
plan_rows = []


# %%
def cost_member_records(
    label, source_row, selection, signal, allocation, risk, cost_request, expected_hash
):
    request = {
        "label": label,
        "selection": selection,
        "signal": signal,
        "allocation": allocation,
        "risk": risk,
        "costs": cost_request["costs"],
        "regime": cost_request["regime"],
        "cost_value": cost_request["cost_value"],
        "prediction_hash": source_row["prediction_hash"],
        "source_backtest_hash": source_row["backtest_hash"],
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "source_stage": source_row["stage"],
        "source_backtest_hash": source_row["backtest_hash"],
        "regime": cost_request["regime"],
        "cost_value": cost_request["cost_value"],
        "prediction_hash": source_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
def plan_cost_member(label, prices, cost_request, source_row):
    selected_prediction = prediction_catalog.filter(
        pl.col("prediction_hash") == source_row["prediction_hash"]
    )
    if selected_prediction.height != 1:
        raise ValueError("A cost source must resolve one prediction catalog row")
    source_spec = json.loads(source_row["spec_json"])
    signal = dict(source_spec["strategy"]["signal"])
    allocation = source_spec["strategy"].get("allocation")
    # 信号和配置阶段的来源没有风险区块，两个规划器都将其默认为 None。因此，重算成本时可能悄然从风控策略中丢掉风险区块。下文用断言检查。
    risk = source_spec["strategy"].get("risk")
    if source_row["stage"] == "risk_overlay" and not risk:
        raise ValueError(
            f"backtest {source_row['backtest_hash']} is staged risk_overlay and its spec carries "
            "no risk block, so re-pricing it would drop the overlay it is named for"
        )
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        allocation=allocation,
        risk=risk,
        costs=cost_request["costs"],
        prices=prices,
        chapter="ch18",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One cost request must plan one backtest")
    return cost_member_records(
        label,
        source_row,
        selected_prediction,
        signal,
        allocation,
        risk,
        cost_request,
        plan.expected_hashes[0],
    )


# %%
for label in selected_sources.get_column("label").unique().sort().to_list():
    for source_row in selected_sources.filter(pl.col("label") == label).iter_rows(named=True):
        for cost_request in cost_requests:
            prices = prices_for(
                label,
                # 来源的配置方法保存在其 spec_json 中，不是目录的一列。因此 source_row.get("allocation") 总会返回 None，导致所有配置阶段来源都悄然只预热 0 根 K 线。
                strategy_warmup_periods(json.loads(source_row["spec_json"])),
            )
            request, row = plan_cost_member(label, prices, cost_request, source_row)
            planned_requests.append(request)
            plan_rows.append(row)

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "regime", "cost_value", "source_backtest_hash", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The cost plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-cost-sensitivity-v1"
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
# <a id="5-running-the-sweep"></a>
#
# ## 5. 运行扫描
#
# 每档成本单独回测同一固定策略。各档互相独立，因此一档失败只会使曲线缺一个点，其余结果仍可复用。预先声明的成员清单也仍在，重跑可补齐缺失点。

# %%
execution_rows = []
failure_rows = []


def execute_cost_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        allocation=request["allocation"],
        risk=request["risk"],
        costs=request["costs"],
        prices=prices,
        chapter="ch18",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Cost execution changed its planned identity")
    return {
        "label": request["label"],
        "source_backtest_hash": request["source_backtest_hash"],
        "regime": request["regime"],
        "cost_value": request["cost_value"],
        "backtest_hash": execution.results[0].hash,
        "status": execution.diagnostics[0]["status"],
    }


# %% tags=["results"]
for label in selected_sources.get_column("label").unique().sort().to_list():
    for request in (item for item in planned_requests if item["label"] == label):
        try:
            prices = prices_for(
                label,
                strategy_warmup_periods({"strategy": {"allocation": request["allocation"]}}),
            )
            execution_rows.append(execute_cost_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "source_backtest_hash": request["source_backtest_hash"],
                    "regime": request["regime"],
                    "cost_value": request["cost_value"],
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
        "source_backtest_hash": pl.String,
        "regime": pl.String,
        "cost_value": pl.Float64,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "source_backtest_hash": pl.String,
        "regime": pl.String,
        "cost_value": pl.Float64,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Cost population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="6-naming-the-curves"></a>
#
# ## 6. 为曲线命名
#
# 每个标签对应一个同时包含两套成本制度的集合，按 [`22_strategy_analysis`](22_strategy_analysis.ipynb) 所读取的名称保存。这些行只描述已经选好的策略，须留在任何选择所用的候选池之外。如果成本记录赢得选择，就意味着成本假设参与了策略筛选。
#
# **冻结集合时也检查可比性。** 未另行声明比较约定，意味着协议的所有字段都必须在成员之间恒定。两个成员若有不同的交叉验证设计，就在不同验证折上衡量了夏普，不能直接排名；这里只靠这一项检查识别这种情况。

# %% tags=["results"]
set_rows = []
completed = study.backtests.table(include_preview=True).filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed.height != planned_population.height
    or completed.filter(~pl.col("complete")).height
    or completed.filter(pl.col("stage") != "cost_sensitivity").height
    or completed.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The cost catalog is incomplete or mis-staged")
if EXECUTION_TIER == "canonical":
    for label in completed.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-cost-sensitivity-v1"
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
# <a id="7-reading-the-curves"></a>
#
# ## 7. 解读曲线
#
# 每个标签在每种收费制度下各有一条曲线。沿同一条曲线，决定策略身份的所有要素都已固定，只有成本发生变化。因此，斜率反映交易摩擦对该策略的影响，过零点则给出策略不再盈利的成本水平。
#
# 两种收费制度代表两种假设，并非对同一件事的两次测量。它们对股票池中各只股票的交易成本给出的排序不同。分歧最大的是面板中的低价股，而在持股广泛的多空组合中，低价股占所持股票只数的很大一部分。

# %% tags=["results"]
cost_results = planned_population.select("label", "regime", "cost_value", "backtest_hash").join(
    completed.select("backtest_hash", "sharpe"),
    on="backtest_hash",
    how="inner",
    validate="1:1",
)
if cost_results.height != planned_population.height:
    raise RuntimeError("The plotted cost population differs from the planned population")

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
regime_labels = {
    "bps": "Proportional cost (basis points per leg)",
    "per_share": "Per-share half-spread (USD)",
}
curve_labels = cost_results.get_column("label").unique().sort().to_list()
# `ml4t_palette` 返回包含指定数量颜色的列表，因此只调用一次，再按索引取色。
palette = ml4t_palette(len(curve_labels), categorical=True)
for ax, regime in zip(axes, ("bps", "per_share"), strict=True):
    regime_rows = cost_results.filter(pl.col("regime") == regime)
    for index, label in enumerate(curve_labels):
        curve = regime_rows.filter(pl.col("label") == label).sort("cost_value")
        ax.plot(
            curve["cost_value"],
            curve["sharpe"],
            marker="o",
            markersize=4,
            lw=1.4,
            color=palette[index],
            label=label,
        )
    zero_line(ax)
    ax.set_xlabel(regime_labels[regime])
# 显示文字：验证期夏普比率
axes[0].set_ylabel("Validation Sharpe")
axes[1].legend(fontsize=8, frameon=False)
# 显示文字：分收费制度比较验证期夏普比率随交易成本的变化
# 显示文字：验证期夏普比率与成本：按比例收费及按每股收费
add_message_title(
    axes[0],
    "Validation Sharpe against trading cost, by cost regime",
    subtitle="Validation Sharpe against cost, under a proportional and a per-share schedule",
)
# 图的替代文字直接从数据表读取过零情况，避免预设过零点。若一条曲线从未穿过零，文字却称其已穿过，便与数据相矛盾，而它在哪里穿过零正是本篇的中心问题。
_crossings = []
for regime in ("bps", "per_share"):
    for label in curve_labels:
        curve = (
            cost_results.filter((pl.col("regime") == regime) & (pl.col("label") == label))
            .sort("cost_value")
            .filter(pl.col("sharpe") <= 0)
        )
        if curve.height:
            _crossings.append((regime, label, curve.get_column("cost_value")[0]))
if _crossings:
    _crossing_text = "; ".join(
        f"{label} first reaches zero or below at {value:g} on the {regime} axis"
        for regime, label, value in _crossings
    )
else:
    _crossing_text = (
        "no curve reaches zero at any declared cost, so the sweep does not bracket a break-even"
    )
# 显示文字：两幅并排的折线图共享纵轴，每个标签一条线，零处画有虚线。左图为验证期夏普比率与每条交易腿按基点收取的比例成本，右图则对照每股以美元计的半价差。两根横轴均从左端零成本开始。直接从数据表读得：`{_crossing_text}`。
show_with_alt(
    fig,
    "Two line charts side by side sharing a vertical axis, one line per label with a dashed line "
    "at zero. The left panel plots validation Sharpe against a proportional cost in basis points "
    "per leg, the right against a per-share half-spread in dollars; both start at zero cost on "
    f"the left of their axis. Read from the underlying frame: {_crossing_text}.",
)

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 读图时应留意什么
#
# **扫描必须先固定策略，再改变所考察的因素。** 上述每条曲线上的各行都是对同一策略重新计价，模型和检查点相同，在相同日期持有的股票也相同。若允许扫描重新排列候选策略，进入下一阶段的就会是碰巧适合该成本假设的策略。这等于依据假设挑选策略，而非用该假设检验既定策略。因此，这些记录登记在供筛选的候选总体之外。
#
# **两种收费制度代表两种假设，并非对同一件事的两次测量。** 按比例收费时，无论股价多少，收取的都是成交金额的相同比例。按股收费时，五美元的股票和五百美元的股票每股支付相同的美分数。两种制度在面板的低价股一端分歧最大，而低价股占广泛持股的多空组合所持股票只数的很大一部分。因此，一种收费制度下成立的排序，在另一种制度下未必成立。
#
# **曲线的过零点是盈亏平衡点，单凭它无法断定策略能否实盘交易。** 它说明在验证期夏普比率转负之前，策略能承受多高的统一交易摩擦。实际摩擦随股票、交易规模和日内时段而异，仓位相对于该股成交量越大，摩擦也越高。即使盈亏平衡成本远高于任何合理的收费水平，也只表明策略达到了一项最低要求，实盘可行性仍有待验证。
#
# **已知局限。** 每个标签只对一种配置重新计价，因此这里无法说明采用其他交易方式的策略会有怎样的成本曲线。两套收费标准都是固定的，对所有股票一视同仁。本面板的按股收费仅作探索，原因见前言：价格已经过拆股和股息复权，据此按每股固定金额计算的费用与当时实际应付的费用不同。此外，计入成本后考察的是验证期夏普比率，而案例进行到本篇时，这些验证折已经被反复查看。
