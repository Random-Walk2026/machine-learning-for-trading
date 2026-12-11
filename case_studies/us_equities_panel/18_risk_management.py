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
# <a id="us-equities-panel-rules-that-close-a-position-early"></a>
#
# # 美国股票面板：提前平仓的规则
#
# 前两本笔记本决定了持有哪些股票，以及每只股票投入多少钱。两者从一个调仓日持有到下一个调仓日，无论期间发生什么。**叠加风控规则**则可以在下次调仓前提前平仓。
#
# 这里声明三类规则，差别在于观察的对象：
#
# - **固定止损**在持仓相对开仓时的亏损超过某个固定比例时平仓。它关注相对于入场水平的亏损。
# - **跟踪止损**在持仓收益相对持仓以来的最佳水平回吐超过某个固定比例时平仓。它观察的是回吐幅度，因此即使持仓相对入场时仍然盈利，只要先上涨再回落足够多，也会平仓。
# - **定时退出**在持有指定数量的行情条后平仓，无论持仓表现如何。它完全不看价格，因此可作对照，用来单独检验问题是否出在持有期本身，而与任何价格阈值无关。
#
# **叠加规则只能把持仓移出组合。** 对于原策略没有建立的头寸，它无法主动开仓，所以可能提前截断亏损，也可能提前截断盈利；哪种作用占主导，正是本次扫描要衡量的问题。三类规则共有十四项设置，每一类都从其声明的最紧阈值扫到最宽阈值，因此可以观察效果如何随阈值变化，而不仅是某个选定阈值是否有用。
#
# **首先要检查叠加规则到底有没有改变任何结果。** 从不触发的规则会使未经保护组合的各位数字原封不动；规则声明的格式若与引擎读取时所需的格式不一致，也会如此。仅凭一项结果无法区分两者，因为都会产生与原策略完全相同的一行。如果十四种规则从最紧的止损到最长的定时退出，在同一个组合上全都毫无动作，而且数字分毫不差，就应怀疑后面这种接入问题，可它在结果页上却很容易被误读为一条风控结论。
#
# 因此结果部分分别将每个叠加规则与其所施加的原策略比较，避免孤立地报告业绩。**有差异能证明规则采取过行动；统计值相同却不能证明它有没有触发。** 止损可能只是提前平掉下一次调仓本就会平掉的持仓，两个统计量仍可能不动。如果*所有*声明的设置都产生相同结果，就应查明规则是否传到了引擎，尚不能下结论。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明三类叠加规则分别观察什么，并解释哪一种可作对照以及原因。
# - 说明叠加规则为什么只能移除持仓，以及这对它改变收益分布的方式有何影响。
# - 说明结果的两项汇总指标均与未经保护的基准相同时，可以就规则是否触发得出哪些判断、哪些仍无法判断，以及什么证据能解决这个问题。
# - 说明为什么扫描多个阈值比只考察一个选定阈值信息更多。
#
# **书中对应内容**：第 19 章，第 19.3 至 19.6 节。
#
# **前置条件**：[`16_backtest`](16_backtest.ipynb) 和
# [`17_portfolio_management`](17_portfolio_management.ipynb) 已经冻结本笔记本将使用的基准集合与资产配置集合。
#
# **写入内容**：对每个固定配置和每个已声明的风控设置各运行一次验证回测，结果写入
# `run_log/registry.db`，按标签分别冻结为具名的叠加风控集合。此外还会保存三个阶段的并集，作为依据验证集表现进行选择的总体。[`19_costs`](19_costs.ipynb) 随后向选中的策略计收交易成本。

# %%
# 中文说明
# 生成叠加风控回测，并冻结美国股票案例的正式验证集。
"""Generate risk overlays and freeze the official US-equities validation set."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.style import add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
BASELINE_SET_NAMES = [
    "us-equities-fwd-ret-1d-baseline-v1",
]
ALLOCATION_SET_NAMES = [
    "us-equities-fwd-ret-1d-allocation-v1",
]
VALIDATION_SET_NAME_TEMPLATE = "us-equities-{label}-validation-strategies-v1"
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# 留空表示把本次运行的结果写入案例自身的存储，这也是正式生产运行应当采用的位置。无论哪个运行层级，只要填写其他值，写入就会转向指定位置。这样可以全规模演练并与已发布结果比较，同时避免损坏已发布结果。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_MAX_SOURCE_ROWS = 0
PREVIEW_MAX_RISK_CONTROLS = 0
# 指定每个标签要在几个基础策略上运行叠加风控网格。`None` 表示读取 `backtest.sweep.top_n_predictions.risk_overlay`，本案例声明为 1。直到 2026-09-20，程序都无条件读取这个声明，且没有绑定相应参数，启动器因而无法改变筛选宽度，只能编辑私有配置副本。其他四本绑定了该参数的笔记本正是为了避免这种用法。
TOP_N_COMBOS = None
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="2-the-strategies-an-overlay-may-be-laid-on"></a>
#
# ## 2. 哪些策略可以叠加风控规则
#
# 打开基准和资产配置集合并检查其完整性。两个阶段都可入选：叠加规则决定何时平仓，无论持仓采用等权还是由某种方法配置资金，它都适用。

# %%
declared_set_names = [*BASELINE_SET_NAMES, *ALLOCATION_SET_NAMES]
# 两个层级都通过 `open_study` 定位案例。它就地读取标签和特征，只将写入重定向，所以预览与正式运行在相同输入上评分，预览不会覆盖正式结果。
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_SOURCE_ROWS or PREVIEW_MAX_RISK_CONTROLS or MAX_SYMBOLS:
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
        or PREVIEW_MAX_RISK_CONTROLS < 1
        or MAX_SYMBOLS < 1
    ):
        raise ValueError(
            "Preview execution requires labels and explicit row, risk, and symbol limits"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="3-which-rows-can-carry-an-overlay"></a>
#
# ## 3. 哪些记录可以承载叠加规则
#
# 记录必须完整，属于验证数据划分，由本次运行所选层级生成，并且夏普比率为有限值。任何一项不符，就明确报错，避免静默删行。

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
            & pl.col("stage").is_in(["signal", "allocation"])
            & pl.col("label").is_in(PREVIEW_LABELS)
        )
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(PREVIEW_MAX_SOURCE_ROWS)
    )

ineligible = eligible.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | ~pl.col("stage").is_in(["signal", "allocation"])
    | ~pl.col("complete")
    | pl.col("sharpe").is_null()
    | ~pl.col("sharpe").is_finite()
)
if eligible.is_empty() or not ineligible.is_empty():
    raise ValueError("Risk overlays require complete finite selection-eligible validation rows")

# %% [markdown]
# <a id="4-fixing-the-strategy-the-overlays-are-applied-to"></a>
#
# ## 4. 固定接受叠加规则的策略
#
# 每个标签依据前两个阶段所有策略的验证集夏普比率选取一个配置。随后固定模型、检查点、信号和仓位配置等所有策略要素，因此下文各行之间仅有叠加的风控规则不同。
#
# **同时在多种不同策略上扫描风控规则，会让两方面的作用混在一起。** 如果表中策略和风控设置都在变化，就无法判断差异是来自规则，还是来自应用规则的组合。
#
#
# **按标签与预热长度的组合缓存价格。** 策略标识包含传入价格数据框的摘要，而各叠加规则所依赖的资产配置方法需要不同长度的历史才能首次决策：只看预测的方法无需预热，逐只股票处理的方法需要一个波动率窗口，估计协方差矩阵的方法需要更长的回看期。因此每个成员都必须收到与自身预热要求相符的价格序列，上述缓存键能保证这一点，同时让每份不同的数据只载入一次。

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


top_n = (
    TOP_N_COMBOS
    if TOP_N_COMBOS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
)
if top_n < 1:
    raise ValueError("the risk overlay needs at least one parent per label")
selected_parts = []
for label in eligible.get_column("label").unique().sort().to_list():
    selected_parts.append(
        eligible.filter(pl.col("label") == label)
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(top_n)
    )
selected_sources = pl.concat(selected_parts).sort("label", "backtest_hash")
if selected_sources.is_empty():
    raise RuntimeError("No risk-overlay source configuration was selected")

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
# <a id="5-the-controls-and-the-check-that-they-bound"></a>
#
# ## 5. 风控规则及其接入检查
#
# 三类风控共有十四项已声明的设置，每项各安排一次回测，与固定的策略对照。
#
# **在执行完毕后检查叠加规则是否改变了结果。** 在报告结果的章节里，将每项规则的交易笔数与夏普比率分别同原策略比较。任一有差异即可证明规则采取过行动。两项相同则仅能说明这两个统计量未变，其他结果如何仍未知。
#
# `SUPERSEDES_POPULATION` 和 `SUPERSEDES_SETS` 指明本次运行将替代哪一版结果。总体和候选集合都不可更改，因此重跑时若纳入不同成员，就须说明取代的是哪个快照，否则登记系统会拒绝写入。两者默认均为空，适用于首轮运行和读者全新克隆后的环境。若提交已声明的哈希值会遭拒绝，`population_supersedes` 和 `candidate_set_supersedes` 就不提供它。

# %%
risk_requests = []
for control in get_position_risk_controls(CASE_STUDY_ID):
    if control["type"] == "time_exit":
        rule = {"type": control["type"], "bars": control["bars"]}
    else:
        rule = {"type": control["type"], "threshold": control["threshold"]}
    risk_requests.append(
        {
            "name": control["name"],
            "spec": {"name": control["name"], "position_rules": [rule]},
        }
    )
for control in get_portfolio_risk_controls(CASE_STUDY_ID):
    risk_requests.append(
        {
            "name": control["name"],
            "spec": {
                "name": control["name"],
                "portfolio_limits": [{"type": control["type"], "threshold": control["threshold"]}],
            },
        }
    )
if EXECUTION_TIER == "preview":
    risk_requests = risk_requests[:PREVIEW_MAX_RISK_CONTROLS]
if not risk_requests or len({request["name"] for request in risk_requests}) != len(risk_requests):
    raise ValueError("Risk controls must be non-empty and uniquely named")

prediction_catalog = study.predictions.table(include_preview=True)
planned_requests = []
plan_rows = []


# %%
def risk_member_records(
    label, source_row, selection, signal, allocation, risk_request, expected_hash
):
    request = {
        "label": label,
        "selection": selection,
        "signal": signal,
        "allocation": allocation,
        "risk": risk_request["spec"],
        "risk_name": risk_request["name"],
        "prediction_hash": source_row["prediction_hash"],
        "source_backtest_hash": source_row["backtest_hash"],
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "source_stage": source_row["stage"],
        "source_backtest_hash": source_row["backtest_hash"],
        "risk": risk_request["name"],
        "prediction_hash": source_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
def plan_risk_member(label, prices, risk_request, source_row):
    selected_prediction = prediction_catalog.filter(
        pl.col("prediction_hash") == source_row["prediction_hash"]
    )
    if selected_prediction.height != 1:
        raise ValueError("A risk source must resolve one prediction catalog row")
    source_spec = json.loads(source_row["spec_json"])
    signal = dict(source_spec["strategy"]["signal"])
    allocation = source_spec["strategy"].get("allocation")
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        allocation=allocation,
        risk=risk_request["spec"],
        prices=prices,
        chapter="ch19",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One risk request must plan one backtest")
    return risk_member_records(
        label,
        source_row,
        selected_prediction,
        signal,
        allocation,
        risk_request,
        plan.expected_hashes[0],
    )


# %%
for label in selected_sources.get_column("label").unique().sort().to_list():
    for source_row in selected_sources.filter(pl.col("label") == label).iter_rows(named=True):
        for risk_request in risk_requests:
            prices = prices_for(
                label,
                # 来源策略的资产配置记录在其 spec_json 中，目录里没有独立的配置列。因此 source_row.get("allocation") 总是返回 None，若据此处理，所有来源于配置阶段的策略都会在没有提示的情况下只预热 0 根行情条。
                strategy_warmup_periods(json.loads(source_row["spec_json"])),
            )
            request, row = plan_risk_member(label, prices, risk_request, source_row)
            planned_requests.append(request)
            plan_rows.append(row)

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "risk", "source_backtest_hash", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The risk plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-risk-overlay-v1"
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
# 每项规则独立运行，某一项失败只影响它本身，其余结果仍可使用。

# %%
execution_rows = []
failure_rows = []


def execute_risk_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        allocation=request["allocation"],
        risk=request["risk"],
        prices=prices,
        chapter="ch19",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Risk execution changed its planned identity")
    return {
        "label": request["label"],
        "source_backtest_hash": request["source_backtest_hash"],
        "risk": request["risk_name"],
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
            execution_rows.append(execute_risk_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "source_backtest_hash": request["source_backtest_hash"],
                    "risk": request["risk_name"],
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
        "risk": pl.String,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "source_backtest_hash": pl.String,
        "risk": pl.String,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Risk population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="7-naming-the-overlay-sets-and-the-population-selection-is-made-over"></a>
#
# ## 7. 为叠加风控集合命名，并确定筛选总体
#
# 每个标签各冻结一个叠加风控集合，再将基准、资产配置和叠加风控三个阶段取并集，作为依据验证集进行选择的总体。
#
# **取并集正是目的所在。** 三个阶段都可能产生合格策略。如果只给最后一个阶段排名，就可能排除一个优于所有风控版本的无叠加策略。[`19_costs`](19_costs.ipynb) 出于同样的理由，从相同的阶段序列构造候选池。
#
# **冻结也是可比性检查。** 这里没有另行声明哪些差异仍可视为可比，因此 `CandidateSet.create` 要求各成员的评估协议逐字段一致。如果两行的夏普比率来自不同验证折，就不能拿这两行给同一对象排序，这项检查会阻止它们被一起冻结。

# %%
post_sweep_catalog = study.backtests.table(include_preview=True)
completed_risk = post_sweep_catalog.filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed_risk.height != planned_population.height
    or completed_risk.filter(~pl.col("complete")).height
    or completed_risk.filter(pl.col("stage") != "risk_overlay").height
    or completed_risk.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed_risk.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The risk catalog is incomplete or mis-staged")

# 本次扫描刚发布的记录中，有两个任何信号或配置阶段的记录都没有的末级字段：`strategy.risk.name` 和 `strategy.risk.position_rules`。`study.backtests.table()` 会根据登记系统现有的规格生成列，所以扫描前读取的 `backtest_catalog` 比上面重新读取的结果少两列。若分别取这两次读取的数据框拼接，只要风险阶段起初为空（首次运行总是如此），就会引发 ShapeError。用本次读取结果重新导出符合选择条件的记录，便能使拼接的两侧天然具有相同的结构。使用 `how="diagonal"` 也可以通过，因为它会把这两列补成空值；但将来若两侧因为某个真正重要的原因发生结构分歧，它也会继续悄无声息地通过。
eligible_post_sweep = post_sweep_catalog.filter(
    pl.col("backtest_hash").is_in(eligible.get_column("backtest_hash"))
)
if eligible_post_sweep.height != eligible.height:
    raise RuntimeError("The post-sweep catalog lost a declared strategy member")

# %% [markdown]
# **规则是否触发？指标是否发生变化？** 这是两个不同的问题，目录都能回答。
#
# `risk_triggers` 记录回测中已安装的规则实际采取行动的次数。这是引擎为每个安装的规则登记的计数。它有三种状态，可以区分本页其他信息无法分辨的情况：
#
# - **正数**表示规则触发过。是否因此产生可测量的变化，是下面要回答的第二个问题。
# - **零**表示规则已安装，却一直没有达到阈值。这本身就是一个结果：如果组合回撤从未达到宽松止损的幅度，止损自然无需动作。
# - **空值**说明压根没有安装规则。引擎会给它创建的每条规则登记计数，所以若已声明规则却读到空值，意味着该声明没有传到引擎。
#
# 本阶段必须读取这个计数。如果十四项设置全都报告相同数字，在已安装的情况下，这可以是一项风控研究结果；如果根本没有安装，则是接入缺陷。
#
# 第二个问题是指标有没有变。将每项结果与它所基于的策略按目录提供的两个维度比较，即交易笔数和夏普比率。任一指标有差异，说明规则采取过行动；两项都相同，仅能说明这两项统计量没有变化，不能扩大为“什么都没变”。不同的收益路径可以有相同的夏普比率和交易笔数，却有不同的总收益或回撤。它尤其不能证明“从未触发”：止损可以提前替代下一次调仓本要执行的平仓，而交易笔数不变。触发次数正好补上这个证据缺口。
#
# **所以变化检查有三种结果。** 只要任一比较为真，就标记为 CHANGED，因为一个差异就足以证明规则有动作。只有两项都可比较且比较结果都为假时，才标记为 UNCHANGED。其余一律为 UNKNOWN。无法比较并非相同的证据，把它们合并就会人为制造本检查原本要识别的异常现象。

# %% tags=["results"]
overlay_effect = (
    completed_risk.select("label", "backtest_hash", "sharpe", "num_trades", "risk_triggers")
    .join(
        planned_population.select("backtest_hash", "risk", "source_backtest_hash"),
        on="backtest_hash",
        how="inner",
    )
    .join(
        backtest_catalog.select(
            pl.col("backtest_hash").alias("source_backtest_hash"),
            pl.col("num_trades").alias("source_num_trades"),
            pl.col("sharpe").alias("source_sharpe"),
        ),
        on="source_backtest_hash",
        how="left",
    )
    .with_columns(
        # 任一侧为空，结果就应是未知。如果来源策略从未登记交易笔数，它就无法回答交易笔数有没有变化；解读为“未变”会人为制造这项检查本来要识别的异常现象。
        trades_moved=pl.when(pl.col("num_trades").is_null() | pl.col("source_num_trades").is_null())
        .then(None)
        .otherwise(pl.col("num_trades") != pl.col("source_num_trades")),
        sharpe_moved=pl.when(pl.col("sharpe").is_null() | pl.col("source_sharpe").is_null())
        .then(None)
        .otherwise(pl.col("sharpe") != pl.col("source_sharpe")),
    )
    .select(
        "label",
        "risk",
        "risk_triggers",
        "num_trades",
        "source_num_trades",
        "trades_moved",
        "sharpe_moved",
    )
    .sort("label", "risk")
)
_changed = overlay_effect.get_column("trades_moved").fill_null(False) | overlay_effect.get_column(
    "sharpe_moved"
).fill_null(False)
_comparable_both = (
    overlay_effect.get_column("trades_moved").is_not_null()
    & overlay_effect.get_column("sharpe_moved").is_not_null()
)
_unchanged = _comparable_both & ~_changed
n_changed, n_unchanged = int(_changed.sum()), int(_unchanged.sum())
n_unknown = overlay_effect.height - n_changed - n_unchanged
# 显示文字：共 `{overlay_effect.height}` 个叠加风控结果，其中 `{n_changed}` 个与原策略不同，`{n_unchanged}` 个的两项比较指标都与原策略相同，`{n_unknown}` 个无法完整比较。
print(
    f"{n_changed} of {overlay_effect.height} overlay results differ from the strategy they were "
    f"laid on; {n_unchanged} match it on both compared statistics; {n_unknown} could not be "
    "fully compared"
)
_triggers = overlay_effect.get_column("risk_triggers")
n_fired = int((_triggers.fill_null(0) > 0).sum())
n_silent = int((_triggers == 0).sum())
n_uninstalled = int(_triggers.is_null().sum())
# 显示文字：共 `{overlay_effect.height}` 项规则，其中 `{n_fired}` 项至少触发过一次，`{n_silent}` 项已安装但从未达到阈值，`{n_uninstalled}` 项根本没有安装规则。
print(
    f"{n_fired} of {overlay_effect.height} controls fired at least once; {n_silent} were installed "
    f"and never reached their threshold; {n_uninstalled} installed no rule at all"
)
# 引擎会为它创建的每个规则登记计数。若一行声明了规则却没有登记计数，就意味着该声明从未传到引擎。这是 C17 指明的故障，也是三种状态中唯一不能作为研究结果报告的状态。
if n_uninstalled:
    raise RuntimeError(
        f"{n_uninstalled} of {overlay_effect.height} overlay results registered no trigger count, "
        "so their declared control was never installed and the row is named for behaviour that "
        "did not run"
    )
if n_unchanged and not n_changed and not n_unknown:
    # 显示文字：所有声明的规则都没有改变交易笔数或夏普比率。组合平稳时确实可能两项指标都不动，规则根本没有被引擎安装时也会如此。因此，无论倾向于哪一种解释，都应先确认规则已传到引擎。
    print(
        "  No declared control moved either the trade count or the Sharpe. Neither statistic "
        "moving is possible on a calm book, and is also what a control the engine never installed "
        "looks like, so confirm the controls reach the engine before reading it either way."
    )
print(overlay_effect)

set_rows = []
if EXECUTION_TIER == "canonical":
    for label in completed_risk.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-risk-overlay-v1"
        result_set = study.backtests.freeze(
            completed_risk.filter(pl.col("label") == label),
            name=result_set_name,
            supersedes=candidate_set_supersedes(
                study, name=result_set_name, declared=SUPERSEDES_SETS.get(result_set_name, "")
            ),
        )
        set_rows.append(
            {"label": label, "set_name": result_set.name, "members": len(result_set.members)}
        )

        # 该标签选择留出期策略时使用的候选池，包括它的基准与配置阶段成员，以及刚发布的叠加风控结果。此处没有单独的合同：一个标签意味着一个 label_artifact，其他所有协议字段都要求保持一致，以此作为把关。
        validation_candidates = pl.concat(
            [
                eligible_post_sweep.filter(pl.col("label") == label),
                completed_risk.filter(pl.col("label") == label),
            ]
        ).sort("backtest_hash")
        if (
            validation_candidates.get_column("backtest_hash").n_unique()
            != validation_candidates.height
        ):
            raise ValueError(f"Selection-eligible strategy sets overlap for {label}")
        validation_set_name = VALIDATION_SET_NAME_TEMPLATE.format(label=label_name)
        validation_set = study.backtests.freeze(
            validation_candidates,
            name=validation_set_name,
            supersedes=candidate_set_supersedes(
                study,
                name=validation_set_name,
                declared=SUPERSEDES_SETS.get(validation_set_name, ""),
            ),
        )
        set_rows.append(
            {
                "label": label,
                "set_name": validation_set.name,
                "members": len(validation_set.members),
            }
        )


compatible_sets = pl.DataFrame(
    set_rows,
    schema={"label": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="what-the-threshold-does"></a>
#
# ### 阈值起什么作用
#
# 进行扫描的出发点是，单个选定阈值说明不了多少问题，而上面的数据框也看不出曲线形状。下图每条线描绘一个标签在某类规则逐渐放宽时的夏普比率：固定止损沿着相对入场水平的亏损阈值变化，跟踪止损沿着盈利回吐阈值变化，定时退出则沿着持有期上限变化。
#
# 各面板的虚线基准是叠加规则所依附的未经保护策略，曲线须超过它，才能说明规则有益。声明的最宽松设置仍不等于这个基准，例如 20% 的跟踪止损虽然宽松，但它依然会管控头寸。
#
# 曲线形状各有其含义。如果曲线一直上升到最宽松设置，却始终位于基准之下，那么组合为这项规则付出了代价却没得到好处。如果峰值在中间，说明这个样本偏好某一阈值，但证据远没有表面上那么强：这里只有一个样本，每个标签只有一个策略，而且考察过十四项设置却没有做多重比较校正。如果曲线水平，则测得的夏普比率在已声明的设置间未变。这个结论在两方面都很有限：不同阈值可以触发相同平仓，不同的收益路径也可以具有相同的夏普比率。它并不能证明规则从未触发，必须读取上面的 `risk_triggers` 列才能确定，不能从图中任一曲线的形状反推。

# %%
control_axes = {
    control["name"]: (control["type"], float(control.get("threshold", control.get("bars"))))
    for control in get_position_risk_controls(CASE_STUDY_ID)
}
# 代码明确检查每个标签是否只有一个来源：`top_n` 取自扫描配置，而含两个来源的标签就需要两条基准线。
_sources_per_label = selected_sources.group_by("label").len()
if (_sources_per_label.get_column("len") != 1).any():
    raise ValueError(
        "the overlay sweep is drawn against one source strategy per label; this run selected "
        f"{_sources_per_label.to_dicts()}"
    )
unprotected = dict(selected_sources.select("label", "sharpe").iter_rows())
sweep = (
    completed_risk.select("label", "backtest_hash", "sharpe")
    .join(planned_population.select("backtest_hash", "risk"), on="backtest_hash", how="inner")
    .with_columns(
        kind=pl.col("risk").replace_strict(
            {name: kind for name, (kind, _) in control_axes.items()}, default=None
        ),
        setting=pl.col("risk").replace_strict(
            {name: value for name, (_, value) in control_axes.items()},
            default=None,
            return_dtype=pl.Float64,
        ),
    )
    .drop_nulls(["kind", "setting"])
    .sort("kind", "setting")
)
kinds = sweep.get_column("kind").unique().sort().to_list()
sweep_labels = sweep.get_column("label").unique().sort().to_list()
axis_names = {
    "stop_loss": "Loss from entry",
    "trailing_stop": "Give-back from peak",
    "time_exit": "Bars held",
}
# `ml4t_palette` 返回一个含指定数量颜色的列表，因此只调用一次，再按索引选取颜色。
palette = ml4t_palette(len(sweep_labels), categorical=True)

fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 4), sharey=True)
axes = np.atleast_1d(axes)
for ax, kind in zip(axes, kinds, strict=True):
    for index, label in enumerate(sweep_labels):
        curve = sweep.filter((pl.col("kind") == kind) & (pl.col("label") == label)).sort("setting")
        ax.plot(
            curve.get_column("setting"),
            curve.get_column("sharpe"),
            marker="o",
            markersize=4,
            lw=1.4,
            color=palette[index],
            label=label,
        )
    for index, label in enumerate(sweep_labels):
        if label in unprotected:
            ax.axhline(
                unprotected[label],
                color=palette[index],
                lw=1.0,
                ls="--",
                alpha=0.7,
            )
    zero_line(ax)
    ax.set_xlabel(axis_names.get(kind, kind))
# 显示文字：验证集夏普比率
axes[0].set_ylabel("Validation Sharpe")
axes[-1].legend(fontsize=8, frameon=False)
# 显示文字：各项风控阈值与验证集夏普比率
# 显示文字：各项风控自身阈值与验证集夏普比率的关系；每个标签一条线，虚线为未经保护的策略
add_message_title(
    axes[0],
    "Validation Sharpe against each risk control's threshold",
    subtitle=(
        "Validation Sharpe against each control's own threshold, one line per label, with the "
        "unprotected strategy dashed"
    ),
)
# 替代文本依据实际计数。曲线是否先升后降，正是扫描要回答的问题；如果图中没有峰值却被说成见顶，这种描述就会被数据推翻。
_peaks = (
    sweep.group_by("kind", "label")
    .agg(
        peak=pl.col("setting").sort_by("sharpe", descending=True).first(),
        low=pl.col("setting").min(),
        high=pl.col("setting").max(),
    )
    .with_columns(interior=pl.col("peak").is_between(pl.col("low"), pl.col("high"), closed="none"))
)
_n_interior = int(_peaks.get_column("interior").sum())
_above = sum(
    1
    for row in sweep.group_by("kind", "label")
    .agg(best=pl.col("sharpe").max())
    .iter_rows(named=True)
    if row["label"] in unprotected and row["best"] > unprotected[row["label"]]
)
_pairs = sweep.select("kind", "label").unique().height
# 显示文字：并排的折线图，每种规则各占一个面板，共用表示夏普比率的纵轴。每个面板以该规则自身的阈值为横轴，每个标签各有一条曲线和一条水平虚线，后者表示其未经保护的原策略，零值也以虚线表示。底层数据表明，`{_peaks.height}` 条标签与规则类别的组合曲线中有 `{_n_interior}` 条在介于最紧与最宽阈值之间的设置上取得最高夏普比率；`{_pairs}` 条曲线中有 `{_above}` 条曾在至少一项设置上超过其未经保护的基准。
show_with_alt(
    fig,
    "Line charts side by side, one panel per kind of control, sharing a vertical Sharpe axis. "
    "Every panel plots that control's own threshold on the horizontal axis with one line per "
    "label, a dashed horizontal line per label marking the unprotected strategy it was laid on, "
    "and a dashed line at zero. Counted from the underlying frame, "
    f"{_n_interior} of {_peaks.height} label-and-kind curves reach their highest Sharpe at a "
    "setting that is neither the tightest nor the loosest declared, and "
    f"{_above} of {_pairs} beat their unprotected reference at any setting.",
)

# %% [markdown]
# `22_strategy_analysis.py` 重新打开按标签冻结的集合之一，即 `us-equities-<label>-validation-strategies-v1`，并在该标签内执行唯一的正式规则：选验证回测夏普比率最高者，若并列，用回测哈希值以确定性的方式打破平局。随后直接进入留出期：将选定配置在留出期开始前的全部数据上重新训练，预测留出窗口，再对这些预测运行相同的回测配置。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 解读要点
#
# **先查叠加规则是否改变了指标，再解读影响。** 若两项指标都与未经保护组合相同，就还没有证据表明指标发生了变化；如果所有设置都相同，就应检查规则是否传到引擎，暂不能形成风控结论。两列比较指标本身不能确定规则是否触发，`risk_triggers` 的计数可以。某行若声明规则却没有安装，笔记本会停止执行，避免将其当成结果报告。安装成功但从未触发则是一个真正的结果，说明这个组合从未达到阈值。
#
# **叠加规则只能移除持仓，因此它改变收益分布的形状。** 提前平掉亏损持仓会截断左尾，提前平掉盈利持仓会截断右尾。哪个效应更强，取决于策略的实际收益是怎样产生的。如果组合的大部分收益来自少数一路走高的持仓，提前退出就会伤害它。
#
# **阈值扫描比单个选定阈值更有信息量，且须有未经保护组合作为参照。** 如果某一设置有益，而在其两侧都有害，找到的更可能是本样本的特点，尚不足以认定为策略本身的性质。如果随着规则放宽，表现越来越好，它是在趋近未经保护的组合，却还没有到达，因为最宽松设置依然是一项约束。因此要判断叠加规则是否得不偿失，得看基准线，单凭趋势无法判断。
#
# **定时退出是最值得先看的对照。** 它完全不看价格。如果它对结果的影响与止损差不多，这里的止损实际发挥的作用就是缩短持有期，而非针对亏损本身作出反应。
#
# **已知局限。** 每个标签只在一个固定配置上评估叠加规则，因此无法由此推出同一规则能否改善另一种策略。规则只在行情条收盘时生效，条内触及阈值不会被发现。此外，这里仍是扣成本前的结果，频繁触发的规则会增加交易笔数，相应费用将在 [`19_costs`](19_costs.ipynb) 中计入。
#
# **下一步**：[`19_costs`](19_costs.ipynb) 研究选定策略能够承受多少交易摩擦。
