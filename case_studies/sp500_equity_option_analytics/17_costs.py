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
# <a id="sp-500-equityoptions-transaction-costs"></a>
#
# # 标普 500 股票与期权：交易成本
#
# 本笔记本用两种执行成本计价方法，对符合资格且排名领先的仓位配置做压力测试。主曲线按成交名义金额的百分比收费；配套曲线则采用每股佣金加固定美元半价差。两者均是在验证数据上计算的诊断结果。
#
# **学习目标**
#
# 1. 让一条覆盖完整的仓位配置沿革进入受控的成本扫描。
# 2. 区分相对于成交名义金额的单边成本与往返成本。
# 3. 比较按百分比和按股计费的两种方法，注意两者横轴不能互换。
# 4. 结合分块自助法衡量的不确定性解读点估计。
#
# **对应书中章节：** 第 18 章，第 18.2–18.5 节。
#
# **先修要求：** `15_portfolio_management` 及其登记的仓位配置结果。信号在周五收盘后形成，在下一次可交易的开盘时执行，通常为周一。股票池采用当前标普 500 成份股，因此保留了幸存者偏差。

# %%
# 中文说明
# 标普 500 股票与期权：交易成本敏感性。
"""S&P 500 Equity+Options: transaction-cost sensitivity."""

import json
import sqlite3
import time

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    Study,
    open_selection_field,
    open_study,
)
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    set_backtest_costs_bps,
    set_backtest_costs_per_share,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    model_source,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_per_share_commission,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
MAX_SYMBOLS = 0
TOP_N_COMBOS = 1

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求了哪些参数，实际解析出什么
#
# 以上参数是调用请求。笔记本将解析后的运行值存于不同名称下，以免覆盖相应的原始请求。显式传入的参数优先，否则采用案例自身声明。

# %%
# 若指定了工作区，本次运行就在其中读取并登记；`open_study` 会激活该根目录。激活会为进程余下部分改写 `ML4T_OUTPUT_DIR`，因此必须在第一次 `get_case_study_dir` 前完成，不能推迟至下方读取登记表时。到那时 `CASE_DIR` 就应已经指向工作区。
#
# 两个执行层级均读取 `WORKSPACE`。若仅在预览分支读取，即使标准运行提供了工作区，也会转到 `Study.regenerate`，把回测写入发布库，而调用者却从所指定的工作区读取。过程中没有异常或警告，退出状态却表示运行遭拒。带工作区的标准运行应以完整规格执行同一套扫描，只改变写入的根目录，这正是私有登记库演练所需的行为。预览依然必须提供工作区，否则没有独立位置可供写入。
_workspace_study = None
if EXECUTION_TIER == "preview" and not WORKSPACE:
    raise ValueError("preview execution requires WORKSPACE")
if WORKSPACE or EXECUTION_TIER == "preview":
    _workspace_study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=WORKSPACE or None,
        entry_point="17_costs",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_COMBOS
    if TOP_N_COMBOS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
)
# 本阶段使用哪个标签取决于筛选结果，因此在下方解析。`labels.primary` 恰好是胜出者的标签只是巧合：候选集覆盖所有已声明标签，而筛选后的各环节，包括价格窗口、决策计划抽稀以及收益计算约定，都必须按获胜标签确定。
REQUESTED_LABEL = LABEL

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)
COST_GRID_HALF_SPREAD_USD = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
PER_SHARE_COMMISSION = get_per_share_commission(CASE_STUDY_ID)
DEFAULT_ONE_WAY_BPS = bt_config.commission_bps + bt_config.slippage_bps

# 显示文字：案例：`{CASE_STUDY_ID}`；选中配置沿革数：`{TOP_N}`；配置的单边成本：`{DEFAULT_ONE_WAY_BPS:.1f}` 个基点
print(
    f"Case study: {CASE_STUDY_ID}; selected lineages: {TOP_N}; "
    f"configured one-way cost: {DEFAULT_ONE_WAY_BPS:.1f} bps"
)

# `Study.at` 只需一个根目录，无须激活，适合只读访问。这些笔记本读候选总体，回测则经各自路径写入登记库。其他入口最终都会调用 `activate()`，改写整个进程的 `ML4T_OUTPUT_DIR`。在标准层级且未指定工作区时，`open_study` 会转到 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 都是符号链接，否则会拒绝执行。维护者的工作树符合，干净克隆和 CI 则不符合。指定工作区时会转到 `Study.open`，所以上方只要设置了 `WORKSPACE` 就打开工作区，不局限于预览。`CASE_DIR` 已是本笔记本解析出的正确目录（包括工作区），直接使用它能读到与后文一致的登记库。
_study = (
    _workspace_study
    if _workspace_study is not None
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="17_costs")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members

# %% [markdown]
# <a id="1-advance-the-single-configuration-the-pipeline-selected"></a>
#
# ## 1. 让研究流程选中的唯一配置进入成本检验
#
# 成本敏感性是留出期之前的最后阶段，仅对一个配置施压。此处不另作选择。[`16_risk_management`](16_risk_management.ipynb) 将其参与排序的候选范围冻结为不可变集合；这里与 [`18_holdout_predictions`](18_holdout_predictions.ipynb)、[`19_holdout_backtest`](19_holdout_backtest.ipynb) 和 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 一样，从该集合读取验证夏普比率最高的配置。
#
# 今天重新查询实时登记库并排序可能也会得到正确答案。但上游改变后它仍会给出一个答案，于是成本测试和留出回测可能跑在两种不同配置上。共同读取冻结集让两者按构造对应同一策略，无须寄望四本笔记本始终分别正确执行同一规则。
#
# 冻结候选集包含所有三个参与排序的阶段，因此“没有分配方法带来改善”和“没有风险控制层带来改善”都是可能且会如实报告的结果。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
# 若已有冻结集就读取，否则按相同方法实时构造。16_risk_management 通过打开研究来写出该集合，而标准重建要求生成目录是符号链接，因此在读者的干净克隆和测试夹具中均会拒绝。发布的运行日志中保存了集合，其他环境则没有。读取冻结集的证据更强，因为集合不可变，不会跟随上游变化。实时推导使用相同规则，却察觉不了上游是否发生变化。程序会打印采用的路径。
#
# 两条路径都经过 `open_selection_field`，这也是第 16 本冻结集合所用的函数。以前分别维护的两份实现并不一致：冻结路径覆盖所有已声明标签，回退路径只覆盖一个。读者最终选中的配置，竟会取决于登记库是否有 `candidate_sets` 表。
FIELD = open_selection_field(
    _study,
    case_study=CASE_STUDY_ID,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=_members,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
SELECTED = FIELD.selected
FIELD_HASHES = list(FIELD.members)
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source

# 筛选后的各阶段采用胜出配置的标签，案例的主标签不决定这些阶段使用哪个标签。显式传入 LABEL 表示请求改用指定标签，该值必须与胜出标签一致，否则成本扫描就会按另一配置的收益约定计算当前配置的成本。
COST_LABEL = FIELD.label
if REQUESTED_LABEL and REQUESTED_LABEL != COST_LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {COST_LABEL!r}. Costs price the configuration the selection "
        "names; running it under another label's contract would report a different strategy."
    )
# 显示文字：所选配置使用的标签：`{COST_LABEL}`
print(f"Label carried by the selection: {COST_LABEL}")
# 显示文字：筛选结果读取自 `{SELECTION_SOURCE}`
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
SELECTED_SPEC = SELECTED.spec()
_view = strategy_view(SELECTED_SPEC)
SELECTED_PREDICTION_HASH = SELECTED.registry_record()["prediction_hash"]

with sqlite3.connect(REGISTRY_DB) as db:
    _source = db.execute(
        "SELECT t.family, t.config_name FROM prediction_sets p "
        "JOIN training_runs t USING(training_hash) WHERE p.prediction_hash = ?",
        (SELECTED_PREDICTION_HASH,),
    ).fetchone()
    _selected_sharpe = db.execute(
        "SELECT sharpe FROM backtest_metrics WHERE backtest_hash = ?", (SELECTED.hash,)
    ).fetchone()
if _source is None or _selected_sharpe is None:
    raise RuntimeError(f"the selected backtest {SELECTED.hash} has no lineage or no metrics")

RISK_NAME = (_view.get("risk") or {}).get("name")
RISK_HELPED = RISK_NAME is not None
top_combos = pl.DataFrame(
    [
        {
            "backtest_hash": SELECTED.hash,
            "prediction_hash": SELECTED_PREDICTION_HASH,
            "spec_json": json.dumps(SELECTED_SPEC),
            "sharpe": _selected_sharpe[0],
            "source": model_source(*_source),
            "allocator": (_view.get("allocation") or {}).get("method", "equal_weight"),
            "top_k": (_view.get("signal") or {}).get("top_k"),
            "risk": RISK_NAME,
        }
    ]
)
winner = top_combos.row(0, named=True)
# 显示文字：`{FIELD_NAME}` 包含 `{len(FIELD_HASHES)}` 个成员，选中 `{winner['source']}`，采用 `{winner['allocator']}` 分配方法，取前 `{winner['top_k']}` 个，
# 显示文字：风险控制层为 `{RISK_NAME}`
# 显示文字：无风险控制层
# 显示文字：，验证夏普比率 `{winner['sharpe']:.3f}`
print(
    f"{FIELD_NAME} with {len(FIELD_HASHES)} members selects "
    f"{winner['source']} with {winner['allocator']} allocation, top-{winner['top_k']}, "
    + (f"risk overlay {RISK_NAME}" if RISK_HELPED else "no risk overlay")
    + f", validation Sharpe {winner['sharpe']:.3f}"
)

# %% [markdown]
# 上方输出说明本次压力测试对应哪套策略，列出来源、分配器、集中度及按案例配置的单边费率算出的仓位配置阶段夏普比率。每次单边成交均需付费，买入再卖出的往返会付两次。下方网格检验结论是否依赖这一成本假设。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    COST_LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
# 显示文字：可用价格：`{len(prices):,}` 行，涉及 `{prices['symbol'].n_unique()}` 个历史证券代码
print(
    f"Price support: {len(prices):,} rows across {prices['symbol'].n_unique()} historical symbols"
)

# %% [markdown]
# <a id="2-build-the-two-cost-surfaces"></a>
#
# ## 2. 构建两条成本敏感性曲面
#
# 百分比网格将每档单边费用平均分给佣金和滑点。按股计费的网格将每股佣金固定为声明的 `PER_SHARE_COMMISSION`，改变对所有股票统一使用的半价差。它省略了每笔订单的最低佣金，也不估计个股价差，因此这项约定仅供探索，不能提供第二份实盘成本估计。
#
# **网格覆盖多大范围，声明的估计值落在哪里。** 百分比轴覆盖往返 0 至 50 个基点。`config/setup.yaml` 根据每边 3 至 10 个基点的范围，将策略自身的往返成本定为 13 个基点。扫描上限因此约为估计值的四倍，远超估计值附近的狭窄区间。这是有意为之。只问“在我们认定的成本下，结果还能成立吗”，查看一个点就够了。成本扫描要回答的是“成本超过该估计值多少，结果仍能成立”。网格若在估计值附近就截止，便回答不了这个问题。
#
# **佣金与滑点各占一半是一项假设，没有实测依据。** 现有数据无法区分两者，回测扣除的也是两者之和，因此如何拆分不影响这里的任何结果。之所以说明这项假设，是因为读者若把这些数字用于佣金可协商而价差不可协商的交易场所，拆分方式就会影响应用。
#
# **为何还需要第二条曲面。** 按百分比收取的费用与成交名义金额成正比，因此只要名义金额相同，交易大量低价股与交易少量高价股支付的费用就相同。按股计费则取决于股数。这两种计费方式的差异在本策略交易的股票中尤其明显。标普 500 成份股的股价跨度很大，同样是几美分的半价差，对于股价 20 美元和 500 美元的股票，相对成本相差很大。第二条曲面让读者直接看到这种差异。

# %%
base_specs = []
for combo in top_combos.iter_rows(named=True):
    prediction_hash = combo["prediction_hash"]
    base_spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(combo["spec_json"]),
        prices=prices,
        prediction_hash=prediction_hash,
        initial_cash=bt_config.initial_cash,
    )
    base_specs.append((combo, prediction_hash, base_spec))

# %% [markdown]
# 下方十一个网格点各运行一次回测，规格与预测集完全一致，只改变计入的成本。因此曲线变化可以归因于成本。

# %%
plans = []
for combo, prediction_hash, base_spec in base_specs:
    for cost_bps in COST_GRID_BPS:
        spec = set_backtest_costs_bps(
            clone_backtest_spec(base_spec),
            commission_bps=cost_bps / 2,
            slippage_bps=cost_bps / 2,
        )
        spec["chapter"] = "ch18"
        plans.append(
            {
                "regime": "bps",
                "cost_value": float(cost_bps),
                "source": combo["source"],
                "allocator": combo["allocator"],
                "prediction_hash": prediction_hash,
                "spec": spec,
                "backtest_hash": backtest_hash_from_parts(prediction_hash, spec),
            }
        )

# %% [markdown]
# 配套敏感性分析固定每股佣金，改变以美元计的统一半价差。

# %%
for combo, prediction_hash, base_spec in base_specs:
    for half_spread_usd in COST_GRID_HALF_SPREAD_USD:
        spec = set_backtest_costs_per_share(
            clone_backtest_spec(base_spec),
            per_share=PER_SHARE_COMMISSION,
            default_half_spread_usd=half_spread_usd,
        )
        spec["chapter"] = "ch18"
        plans.append(
            {
                "regime": "per_share",
                "cost_value": float(half_spread_usd),
                "source": combo["source"],
                "allocator": combo["allocator"],
                "prediction_hash": prediction_hash,
                "spec": spec,
                "backtest_hash": backtest_hash_from_parts(prediction_hash, spec),
            }
        )

# %% [markdown]
# 预先计划的哈希使发布时的重放具有幂等性：已完成的点从登记库读取，仅计算缺失点。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    existing_hashes = {row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")}

cached = sum(plan["backtest_hash"] in existing_hashes for plan in plans)
# 显示文字：计划了 `{len(plans)}` 项成本回测，其中 `{cached}` 项已完成
print(f"Planned {len(plans)} cost backtests; {cached} already complete")

# %% [markdown]
# 正式运行中，任何计划点失败都会使整次运行失败。复用缓存哈希；最终发布重放不应改变登记库。

# %%
prediction_cache = {}
failures = []
started = time.monotonic()

# %%
for index, plan in enumerate(plans, start=1):
    if plan["backtest_hash"] in existing_hashes:
        continue
    prediction_hash = plan["prediction_hash"]
    if prediction_hash not in prediction_cache:
        prediction_cache[prediction_hash] = read_predictions(CASE_STUDY_ID, prediction_hash)
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            prediction_hash,
            plan["spec"],
            prices=prices,
            predictions=prediction_cache[prediction_hash],
            label=COST_LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        existing_hashes.add(plan["backtest_hash"])
        # 显示文字：[`{index}`/`{len(plans)}`] `{plan['regime']}` 成本=`{plan['cost_value']:.4g}`，夏普比率=`{result.metrics['sharpe']:.3f}`
        print(
            f"[{index}/{len(plans)}] {plan['regime']} cost={plan['cost_value']:.4g}: "
            f"Sharpe={result.metrics['sharpe']:.3f}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{plan['backtest_hash']} {plan['regime']}: {exc}")

# %%
if failures:
    raise RuntimeError("Cost-sweep failures:\n" + "\n".join(failures))
# 显示文字：成本敏感性计算完成，耗时 `{time.monotonic() - started:.1f}` 秒
print(f"Cost surfaces complete in {(time.monotonic() - started):.1f}s")

# %% [markdown]
# <a id="3-compare-the-selected-lineage"></a>
#
# ## 3. 比较所选配置的结果
#
# 查询只以先前计划的哈希为键。因此图表和结论均不会混入其他标签、其他预测沿革、已移除的分配器或旧扫描的行。

# %%
plan_meta = pl.DataFrame(
    [
        {
            "backtest_hash": plan["backtest_hash"],
            "regime": plan["regime"],
            "cost_value": plan["cost_value"],
            "source": plan["source"],
            "allocator": plan["allocator"],
        }
        for plan in plans
    ]
)
placeholders = ",".join("?" for _ in plans)
with sqlite3.connect(REGISTRY_DB) as db:
    metrics = pl.read_database(
        f"""
        SELECT b.backtest_hash, b.stage, bm.sharpe, bm.sharpe_ci95_lo,
               bm.sharpe_ci95_hi, bm.max_drawdown, bm.num_trades
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({placeholders})
        """,
        connection=db,
        execute_options={"parameters": [plan["backtest_hash"] for plan in plans]},
    )

# %%
cost_results = plan_meta.join(metrics, on="backtest_hash", how="inner")
if len(cost_results) != len(plans):
    raise RuntimeError(f"Expected {len(plans)} cost rows, found {len(cost_results)}")
if cost_results.filter(pl.col("stage") != "cost_sensitivity").height:
    raise RuntimeError("A planned cost hash was registered under the wrong stage")
# 显示文字：已载入全部 `{len(cost_results)}` 个计划成本结果
print(f"Loaded all {len(cost_results)} planned cost results")

# %% [markdown]
# **值得关注的是性能随成本衰减的形状。** 若曲线在整个网格平稳下降，说明表现逐步随成本恶化，无须某个单独的成本假设恰好正确才能成立；若曲线出现断崖，则说明相反。
#
# 下方区间带是以所选配置的收益路径为条件的诊断。它未纳入此前从信号及分配器扫描中挑出这条路径时引入的不确定性，因此区间界限及其与零线的交点都无法证明整个选择程序的效果。输出交点仅为描述这条路径的敏感性。

# %%
bps_results = cost_results.filter(pl.col("regime") == "bps").sort("cost_value")
per_share_results = cost_results.filter(pl.col("regime") == "per_share").sort("cost_value")


def first_zero_cost(column: str) -> float | None:
    # 中文说明
    # 返回 `column` 达到零的最低网格成本；若整个网格均未达到，则返回 None。
    """Lowest grid cost at which `column` reaches zero, or None if it never does."""
    reached = bps_results.filter(pl.col(column) <= 0)
    return reached["cost_value"].min() if reached.height else None


def _crossing(column: str) -> str:
    cost = first_zero_cost(column)
    return f"{cost:.0f} bps" if cost is not None else "not within the grid"


# 显示文字：条件区间下界首次触零：`{_crossing('sharpe_ci95_lo')}`；夏普比率点估计首次触零：`{_crossing('sharpe')}`；网格单边成本上限为 `{bps_results['cost_value'].max():.0f}` 个基点
print(
    f"Conditional lower bound first reaches zero: {_crossing('sharpe_ci95_lo')}; "
    f"point Sharpe first reaches zero: {_crossing('sharpe')}; "
    f"grid runs to {bps_results['cost_value'].max():.0f} bps one-way"
)

fig, (ax_bps, ax_ps) = plt.subplots(
    2, 1, figsize=FIGSIZE["dual_v"], sharey=True, constrained_layout=True
)

ax_bps.plot(
    bps_results["cost_value"],
    bps_results["sharpe"],
    marker="o",
    color=COLORS["blue"],
    linewidth=2,
)
ax_bps.fill_between(
    bps_results["cost_value"],
    bps_results["sharpe_ci95_lo"],
    bps_results["sharpe_ci95_hi"],
    color=COLORS["blue"],
    alpha=0.14,
)
ax_bps.axhline(0, color=COLORS["neutral"], linewidth=1, linestyle="--")
ax_bps.axvline(DEFAULT_ONE_WAY_BPS, color=COLORS["amber"], linewidth=1.2, linestyle=":")
# 显示文字：单边成本（相对成交名义金额的基点数）
ax_bps.set_xlabel("One-way cost per traded notional (bps)")
# 显示文字：验证期年化夏普比率
ax_bps.set_ylabel("Annualized validation Sharpe")
# 显示文字：所选验证配置对成本的敏感性
# 显示文字：琥珀色线为配置的 `{DEFAULT_ONE_WAY_BPS:.1f}` 个基点；色带为条件自助法区间
add_message_title(
    ax_bps,
    "Cost sensitivity for the selected validation lineage",
    f"Amber line: configured {DEFAULT_ONE_WAY_BPS:.1f} bps; band: conditional bootstrap",
)

ax_ps.plot(
    per_share_results["cost_value"] * 100,
    per_share_results["sharpe"],
    marker="s",
    color=COLORS["copper"],
    linewidth=2,
)
ax_ps.fill_between(
    per_share_results["cost_value"] * 100,
    per_share_results["sharpe_ci95_lo"],
    per_share_results["sharpe_ci95_hi"],
    color=COLORS["copper"],
    alpha=0.14,
)
ax_ps.axhline(0, color=COLORS["neutral"], linewidth=1, linestyle="--")
# 显示文字：统一半价差（美分/股）加每股 `{PER_SHARE_COMMISSION:.4f}` 美元佣金
ax_ps.set_xlabel(
    f"Uniform half-spread (cents/share) + ${PER_SHARE_COMMISSION:.4f}/share commission"
)
# 显示文字：同一配置采用固定每股费用时的表现
# 显示文字：探索性固定金额计费；色带为条件自助法区间
add_message_title(
    ax_ps,
    "The same lineage under a flat per-share convention",
    "Exploratory flat-dollar convention; band: conditional bootstrap",
)

# 显示文字：两幅图均以验证期年化夏普比率对成本作图。折线附 95% 自助法阴影带，水平虚线表示零。左图是以基点计的单边成本，并标出配置值；右图是统一的每股半价差。
show_with_alt(
    fig,
    "Two panels of annualized validation Sharpe against a cost axis, each a line with a shaded "
    "95% bootstrap band and a dashed line at zero: one-way cost in basis points on the left with "
    "the configured level marked, a uniform per-share half-spread on the right.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **成本研究中的选择只用验证数据。** 合格配置凭验证证据进入本阶段，整本笔记本均未查看留出期。
#
# 2. **配置费用只是曲线上的一点。** 竖线标明案例声明的单边成本；买卖两边均需付费，因此往返成本为其两倍。声明值本身是一项假设，更该关注两侧曲线下降得多快，而非只盯住该点的夏普比率。
#
# 3. **自助法区间以所选配置为条件。** 它描述这条收益路径在各成本下的不确定性，并没有重复模型与分配器选择。因此曲线属于敏感性诊断，不能充当经选择调整的证据。
#
# 4. **按股计费在此仅供探索，不能当作独立的实际成本估计。** 在拆股调整后的历史价格上套用固定美元半价差，会把复权与实际成交摩擦混在一起。它显示的是对不同成本函数的敏感性，要衡量这个股票池真实的执行成本仍需个股级成交数据。
#
# 5. **整条网格上保持正值并不证明样本外有效。** 它能够支持的较窄结论是，本次验证结果并非单一成本假设的产物。
#
# **下一步：** 原文将 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 列为下一步，并称将在同一条合格验证配置上测试风险控制层。关于风险控制框架，见第 19 章。
