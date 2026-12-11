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
# <a id="sp-500-equityoptions-risk-controls"></a>
#
# # 标普 500 股票与期权：风险控制
#
# 本笔记本将预先声明的持仓级风险规则，应用于覆盖完整的候选中验证夏普比率排名第一的仓位配置。以同一套未叠加规则的策略为基准，检验固定止损、追踪止损或按时间退出能否改善验证夏普比率与回撤。这里的每个指标都来自验证期，直到 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 才读取 2021 年留出数据。
#
# **学习目标**
#
# 1. 将评分最高且覆盖完整的仓位配置推进至受控风险扫描。
# 2. 比较固定止损、追踪止损和按时间退出规则。
# 3. 把每项规则与完全对应的无规则基准配对，用分块自助法构建夏普比率差值区间。
# 4. 区分验证期调参与样本外有效性的证据。
#
# **对应书中章节：** 第 19 章，第 19.3–19.6 节。
#
# **先修要求：** `15_portfolio_management` 和 `17_costs` 中的成本诊断。信号于周五收盘后形成，在下一次可交易的开盘时执行，通常为周一。当前成份股名单保留了幸存者偏差；结果描述的是开发期内对今天名单的回溯研究，无法推广至指数历史成份调整过程或未来的标普 500 股票池。

# %%
# 中文说明
# 标普 500 股票与期权：持仓级风险控制扫描。
"""S&P 500 Equity+Options: position-level risk-control sweep."""

import json
import sqlite3
import time

import matplotlib.pyplot as plt
import polars as pl

# %% [markdown]
# 共用辅助函数使策略构造、交易执行、登记库访问及配对不确定性测量与此前研究阶段一致。
# %%
from case_studies.research import (
    PLAN_STAGE_KEYS,
    SUPERSEDES_LIVE,
    CandidateSet,
    OfficialPopulation,
    Study,
    attest_sweep,
    candidate_set_supersedes,
    open_study,
    open_sweep_attempt,
    planned_backtests,
    population_supersedes,
    predictions_identity,
    resolve_field_members,
    sweep_labels,
    sweep_plan_name,
    unfinished_sweep_plans,
    upstream_plan_hashes,
)
from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    model_source,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_position_risk_controls,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import (
    compute_paired_uncertainty,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
MAX_SYMBOLS = 0
MAX_RISK_VARIANTS = 0
TOP_N_COMBOS = None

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
        entry_point="16_risk_management",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_COMBOS
    if TOP_N_COMBOS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
)
RISK_LABEL = LABEL or bt_config.primary_label
if CASE_STUDY_ID in VECTORIZED_CASE_STUDIES:
    raise RuntimeError("This notebook requires engine-level position rules")

# 显示文字：案例：`{CASE_STUDY_ID}`；标签：`{RISK_LABEL}`；选中的配置沿革数：`{TOP_N}`；模式：引擎
print(f"Case study: {CASE_STUDY_ID}; label: {RISK_LABEL}; selected lineages: {TOP_N}; mode: engine")

# %% [markdown]
# <a id="1-advance-the-highest-ranked-eligible-strategy"></a>
#
# ## 1. 推进排名最高的合格策略
#
# 依据验证夏普比率与最大预测覆盖范围，在等权基准和目前生效的其他分配器之间进行比较。已移除分配器的历史记录没有资格进入修正后的风险阶段。

# %% [markdown]
# **选择依据是策略行的排名，因此候选池的构成决定风险规则究竟叠加在哪套策略上。** 每个候选总体不可变，登记库保留其所有代次。若直接从 `backtest_runs` 建池，新旧成员会一同进入；读取路径没有过滤已被取代的记录（`case_studies/utils/registry/queries.py` 中甚至没有出现 `supersed`）。若某个已退役版本的排名高于替代它的新版本，风险比较便会施加于退役策略，报告的也会是案例已不再发布的策略。`prediction_hashes` 要传入查询本身，因为它还限定判定完整覆盖的参照范围。否则，如果某条退役记录在窗口内的观测计数更高，它就会把完整覆盖的门槛抬到取代它的现行版本无法达到的水平。

# %%
# `Study.at` 只需一个根目录，无须激活，适合只读访问。这些笔记本读候选总体，回测则经各自路径写入登记库。其他入口最终都会调用 `activate()`，改写整个进程的 `ML4T_OUTPUT_DIR`。在标准层级且未指定工作区时，`open_study` 会转到 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 都是符号链接，否则会拒绝执行。维护者的工作树符合，干净克隆和 CI 则不符合。指定工作区时会转到 `Study.open`，所以上方只要设置了 `WORKSPACE` 就打开工作区，不局限于预览。`CASE_DIR` 已是本笔记本解析出的正确目录（包括工作区），直接使用它能读到与后文一致的登记库。
_study = (
    _workspace_study
    if _workspace_study is not None
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="16_risk_management")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members
if CURRENT_MEMBERS is not None:
    # 显示文字：当前生效的候选总体中共有 `{len(CURRENT_MEMBERS):,}` 个预测集
    print(f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force")

# %%
active_allocators = {item["method"] for item in get_allocators(CASE_STUDY_ID)}
# 所选配置来自基准网格与仓位配置网格，两者在排名前都必须就绪。各自的计划说明当前网格应有哪些回测，执行证明表明填充网格的运行已完成。若不作限制就对登记库排序，实际上是在历史上恰好留存的记录中挑选，回答的是另一个问题。
UPSTREAM_PLANS = upstream_plan_hashes(
    _study,
    case_study=CASE_STUDY_ID,
    label=RISK_LABEL,
    stage="risk_overlay",
    prediction_hashes=CURRENT_MEMBERS,
)
_stage_grids = {
    stage: planned_backtests(
        _study,
        case_study=CASE_STUDY_ID,
        label=RISK_LABEL,
        stage=stage,
        prediction_hashes=CURRENT_MEMBERS,
    )
    for stage in ("signal", "allocation")
}


def _within_plan(rows: pl.DataFrame, stage: str) -> pl.DataFrame:
    # 中文说明
    # 返回本阶段当前计划允许进入的行；无计划记录时返回全部。
    """The rows the current plan for this stage admits, or all of them where none is recorded."""
    grid = _stage_grids[stage]
    if grid is None:
        return rows
    return rows.filter(pl.col("backtest_hash").is_in(list(grid)))


baseline_pool = _within_plan(
    resolve_best_backtest_runs(
        CASE_STUDY_ID,
        RISK_LABEL,
        split="validation",
        stage="signal",
        top_n=9999,
        prediction_hashes=CURRENT_MEMBERS,
    ),
    "signal",
)
allocation_pool = _within_plan(
    resolve_best_backtest_runs(
        CASE_STUDY_ID,
        RISK_LABEL,
        split="validation",
        stage="allocation",
        top_n=9999,
        prediction_hashes=CURRENT_MEMBERS,
    ),
    "allocation",
)
candidate_pool = pl.concat([baseline_pool, allocation_pool], how="diagonal_relaxed").unique(
    "backtest_hash"
)
candidate_hashes = candidate_pool["prediction_hash"].unique().to_list()
if not candidate_hashes:
    raise RuntimeError("No full-coverage baseline or allocation candidates found")

# %% [markdown]
# 从预测来源解析模型标签，再按生效的分配器配置过滤策略行。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    source_rows = db.execute(
        f"""
        SELECT p.prediction_hash, t.family, t.config_name
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.prediction_hash IN ({",".join("?" for _ in candidate_hashes)})
        """,
        candidate_hashes,
    ).fetchall()
source_by_hash = {
    prediction_hash: model_source(family, config_name)
    for prediction_hash, family, config_name in source_rows
}

eligible_rows = []
for row in candidate_pool.iter_rows(named=True):
    strategy = strategy_view(json.loads(row["spec_json"]))
    allocator = strategy.get("allocation", {}).get("method", "equal_weight")
    if allocator == "equal_weight" or allocator in active_allocators:
        eligible_rows.append(
            {
                **row,
                "source": source_by_hash[row["prediction_hash"]],
                "allocator": allocator,
                "top_k": strategy.get("signal", {}).get("top_k"),
            }
        )

if len(eligible_rows) < TOP_N:
    raise RuntimeError(f"Expected {TOP_N} eligible strategy lineages, found {len(eligible_rows)}")
top_combos = pl.DataFrame(eligible_rows).sort("sharpe", descending=True).head(TOP_N)
carrier = top_combos.row(0, named=True)
# 显示文字：选中 `{carrier['source']}`，采用 `{carrier['allocator']}` 分配方法，取前 `{carrier['top_k']}` 个，验证夏普比率为 `{carrier['sharpe']:.3f}`
print(
    f"Selected {carrier['source']} with {carrier['allocator']} allocation, "
    f"top-{carrier['top_k']}, validation Sharpe {carrier['sharpe']:.3f}"
)

# %% [markdown]
# 上方单元指出本次运行解析到了哪条配置沿革。保持基准不变，只更换风险规则，因此每次比较都是对同一策略的配对调整，无须重新竞争选模型。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    RISK_LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
# 显示文字：可用价格：`{len(prices):,}` 行，涉及 `{prices['symbol'].n_unique()}` 个历史证券代码
print(
    f"Price support: {len(prices):,} rows across {prices['symbol'].n_unique()} historical symbols"
)

# %% [markdown]
# <a id="2-build-the-risk-control-surface"></a>
#
# ## 2. 构建风险控制的比较面
#
# 仅扫描 `setup.yaml` 已声明的规则。早期版本曾利用整个验证期的价格面板推导额外的 MAE 阈值，又在同一面板评估它们。这些根据验证结果调过的规则没有资格参加修正后的 v3.1 筛选。

# %%
position_controls = get_position_risk_controls(CASE_STUDY_ID)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
if not position_controls:
    raise RuntimeError("No position-level risk controls configured")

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
# 每项已声明规则仅改变配置的策略规格中负责持仓风险控制的部分。

# %%
plans = []
for combo, prediction_hash, base_spec in base_specs:
    for control in position_controls:
        spec = clone_backtest_spec(base_spec)
        spec["chapter"] = "ch19"
        rule = {"type": control["type"]}
        if control["type"] == "time_exit":
            rule["bars"] = control["bars"]
        else:
            rule["threshold"] = control["threshold"]
        spec["strategy"]["risk"] = {
            "name": control["name"],
            "position_rules": [rule],
        }
        plans.append(
            {
                "risk_name": control["name"],
                "risk_type": control["type"],
                "source": combo["source"],
                "allocator": combo["allocator"],
                "prediction_hash": prediction_hash,
                "baseline_hash": combo["backtest_hash"],
                "spec": spec,
                "backtest_hash": backtest_hash_from_parts(prediction_hash, spec),
            }
        )

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    existing_hashes = {row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")}
cached = sum(plan["backtest_hash"] in existing_hashes for plan in plans)
# 显示文字：已计划 `{len(plans)}` 项风险回测，其中 `{cached}` 项已完成
print(f"Planned {len(plans)} risk backtests; {cached} already complete")

# %% [markdown]
# 所有规则都在事件驱动引擎内，沿同一条预先算好的仓位配置路径执行。正式运行若缺少记录就失败，已有哈希则复用。
#
# 各个风险变体共用权重路径，使同一配置的变体之间只有持仓规则这一项差异。


# %%
def execute_risk_plans(combo: dict, combo_plans: list[dict]) -> list[str]:
    combo_failures = []
    predictions = read_predictions(CASE_STUDY_ID, combo["prediction_hash"])
    weights = precompute_weights(
        predictions,
        combo_plans[0]["spec"],
        prices,
        label=RISK_LABEL,
        case_study=CASE_STUDY_ID,
        prediction_hash=combo["prediction_hash"],
    )
    for index, plan in enumerate(combo_plans, start=1):
        try:
            result = run_backtest(
                CASE_STUDY_ID,
                combo["prediction_hash"],
                plan["spec"],
                prices=prices,
                predictions=predictions,
                label=RISK_LABEL,
                register=True,
                initial_cash=bt_config.initial_cash,
                calendar=bt_config.calendar,
                precomputed_weights=weights,
            )
            existing_hashes.add(plan["backtest_hash"])
            # 显示文字：[`{index}`/`{len(combo_plans)}`] `{plan['risk_name']}`：夏普比率=`{result.metrics['sharpe']:.3f}`，最大回撤=`{result.metrics['max_drawdown']:.1%}`
            print(
                f"[{index}/{len(combo_plans)}] {plan['risk_name']}: "
                f"Sharpe={result.metrics['sharpe']:.3f}; "
                f"max drawdown={result.metrics['max_drawdown']:.1%}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            combo_failures.append(f"{plan['backtest_hash']} {plan['risk_name']}: {exc}")
    return combo_failures


# %% [markdown]
# <a id="record-the-grid-before-running-it"></a>
#
# ### 运行前先记录网格
#
# `plans` 列出本轮准备登记的所有风险控制回测，并在任何项目执行前确定各自身份。下方循环遇到失败会抛出异常，不会略过。只有将计划发布为正式候选总体，后面的冻结步骤才能区分扫描已完成还是执行中断。仅看已登记行无法区分：中断后留下的记录，与完整执行一个更小网格完全相同，无论按行、按模型配置，还是按出现过的阶段来计数都一样。
#
# 扫描前发布计划，结束后用 `require_complete` 检查，理由与 `15_portfolio_management` 相同。若到最后才写，新扫描的变更在进行期间仍由已完成的上一代计划代表；新网格已扩展却中途停止时，就可能按已被替换的旧计划误报为完成。

# %%
# 名称写入扫描所针对的预测集，原因见 `15_portfolio_management` 对其计划的说明。
RISK_POPULATION = sweep_plan_name(
    CASE_STUDY_ID, RISK_LABEL, "risk_overlay", predictions_identity(CURRENT_MEMBERS)
)
# 按候选总体名称列示本次运行将停用的代次。若有新配置晋级，或声明了新的风险控制项，扩大的计划就是在现行名称下更改候选总体，必须点明替代哪一代；拒绝执行时会打印当前哈希。
# 这五个总体都随着上游分配计划改变。风险网格建在 15_portfolio_management 选出的策略上，而有些标签的前十名在基准扫描结束前便已排序，这些标签的选择随后发生变化。
# 这里与 `SUPERSEDES_ALLOCATION_POPULATIONS` 一样保持空值。如果预先写入正在生效的代次，就等于事先允许以后在该名称下改动成员，而不是如实记录已经发生的替换。只有运行遭拒时才应添加，使用拒绝信息打印的哈希。
SUPERSEDES_RISK_POPULATIONS: dict[str, str] = {
    # 2026-09-18 扫描的计划在清理成对重复行时被删除，随后于 2026-09-19 重新发布。此次停用的那一代早于该扫描，清理时得以保留，所以在名称已有当前版本的情况下，成员发生了变化。这里使用 `live`，而不使用拒绝信息打印的哈希。哈希标识当时的最新版本，这三项每次重新运行时，最新版本都会变化，因此从下一次运行起，先前抄录的哈希便不再正确。
    "sp500_equity_option_analytics-risk-fwd_ret_5d-fe0f6ceeb71c": SUPERSEDES_LIVE,
    "sp500_equity_option_analytics-risk-fwd_ret_10d-fe0f6ceeb71c": SUPERSEDES_LIVE,
    "sp500_equity_option_analytics-risk-fwd_ret_risk_adj_5d-fe0f6ceeb71c": SUPERSEDES_LIVE,
}

_risk_plan = None
try:
    _risk_writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="16_risk_management")
    )
except PermissionError as exc:
    # 显示文字：此处未记录风险计划：`{exc}`
    print(f"Not recording the risk plan here: {exc}")
else:
    # `storage_root` 是本次运行实际写入的登记库，并非总是 `root`。预览的 `root` 仍为案例目录，但会写入 `<workspace>/.preview/<case>`。标准运行无论是否指定工作区，均写入自身根目录。两种情况下，保护检查都将实际写入位置与上方扫描读取的目录比较；若读取一个登记库却把计划写入另一个，就拒绝操作。
    if _risk_writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"16 ran its sweep against {CASE_DIR} but opened a study rooted at "
            f"{_risk_writable.root}. Recording the plan there would describe a registry this "
            "run did not write."
        )
    if EXECUTION_TIER != "canonical":
        # `OfficialPopulation.create` 会合理地拒绝预览：已发布的候选总体是对案例公开成员的持久声明，预览则会随工作区丢弃。风险扫描仍会执行并登记，`_risk_plan` 保持 None，下方的执行证明逻辑已检查该情况。
        # 显示文字：`{EXECUTION_TIER}` 层级：风险扫描会执行并登记，但不会以 `{RISK_POPULATION}` 名称发布正式候选总体。
        print(
            f"{EXECUTION_TIER} tier: the risk sweep executes and registers, and publishes no "
            f"official population under {RISK_POPULATION}."
        )
    else:
        _risk_plan = OfficialPopulation.create(
            _risk_writable,
            name=RISK_POPULATION,
            member_kind="backtest",
            members=[plan["backtest_hash"] for plan in plans],
            supersedes=population_supersedes(
                _risk_writable,
                name=RISK_POPULATION,
                declared=SUPERSEDES_RISK_POPULATIONS.get(RISK_POPULATION),
            ),
        )
        # 在任一成员执行之前，见 `sweep_attestation_name`。
        _attempt = open_sweep_attempt(_risk_writable, _risk_plan, UPSTREAM_PLANS)
        # 显示文字：风险计划 `{RISK_POPULATION}`：`{_risk_plan.hash}`，计划 `{len(plans)}` 项，尝试编号 `{_attempt}`
        print(
            f"Risk plan {RISK_POPULATION}: {_risk_plan.hash}, {len(plans)} planned, attempt {_attempt}"
        )

# %%
failures = []
started = time.monotonic()
for combo in top_combos.iter_rows(named=True):
    combo_plans = [
        plan
        for plan in plans
        if plan["prediction_hash"] == combo["prediction_hash"]
        and plan["backtest_hash"] not in existing_hashes
    ]
    if combo_plans:
        failures.extend(execute_risk_plans(combo, combo_plans))

# %%
if failures:
    raise RuntimeError("Risk-sweep failures:\n" + "\n".join(failures))
# 显示文字：风险控制比较面计算完成，耗时 `{time.monotonic() - started:.1f}` 秒
print(f"Risk surface complete in {(time.monotonic() - started):.1f}s")
if _risk_plan is not None:
    _risk_plan.require_complete()
    # 只有未抛出任何异常的运行才会到达此处。见 `sweep_attestation_name`。
    _attestation = attest_sweep(_risk_writable, _risk_plan, _attempt, UPSTREAM_PLANS)
    # 显示文字：风险计划 `{RISK_POPULATION}` 已完成：`{len(plans)}` 项回测
    print(f"Risk plan {RISK_POPULATION} complete: {len(plans)} backtests")
    # 显示文字：本轮扫描的执行证明为 `{_attestation.name}`
    print(f"Sweep attested as {_attestation.name}")

# %% [markdown]
# <a id="3-measure-paired-overlay-effects"></a>
#
# ## 3. 配对测量各项风险控制的效果
#
# 登记库查询仅接受上文计划的哈希。将每项风险控制的收益序列按时间戳与其确切的仓位配置基准对齐，再用同一组平稳自助法抽样索引对两条路径重采样。

# %%
plan_meta = pl.DataFrame(
    [
        {
            "backtest_hash": plan["backtest_hash"],
            "baseline_hash": plan["baseline_hash"],
            "risk_name": plan["risk_name"],
            "risk_type": plan["risk_type"],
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
        SELECT b.backtest_hash, b.stage, bm.sharpe, bm.max_drawdown, bm.num_trades
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({placeholders})
        """,
        connection=db,
        execute_options={"parameters": [plan["backtest_hash"] for plan in plans]},
    )

risk_results = plan_meta.join(metrics, on="backtest_hash", how="inner")
if len(risk_results) != len(plans):
    raise RuntimeError(f"Expected {len(plans)} risk rows, found {len(risk_results)}")
if risk_results.filter(pl.col("stage") != "risk_overlay").height:
    raise RuntimeError("A planned risk hash was registered under the wrong stage")

# %% [markdown]
# 配对比较将各项风险控制与自身未加控制的父配置对齐，移除两者共同未启用的前缀，然后同步重采样。


# %%
def paired_overlay_metrics(row: dict) -> dict:
    baseline = load_daily_returns_with_timestamp(CASE_STUDY_ID, row["baseline_hash"])
    challenger = load_daily_returns_with_timestamp(CASE_STUDY_ID, row["backtest_hash"])
    if baseline is None or challenger is None:
        raise RuntimeError(f"Missing daily returns for {row['risk_name']}")
    aligned = (
        baseline.rename({"ret": "baseline_ret"})
        .join(challenger.rename({"ret": "challenger_ret"}), on="timestamp", how="inner")
        .sort("timestamp")
    )
    if aligned.is_empty():
        raise RuntimeError(f"Degenerate return pair for {row['risk_name']}")
    # `compute_paired_uncertainty` 内部对两条序列同时剔除开头共同不活跃的交易日。以前分别裁剪会使本单元失败：基准已经交易时，风险规则可能选择空仓，两条序列会被裁成不同长度，配对自助法因此把每一组都拒绝了。
    #
    # `challenger_overlays_baseline` 说明配对的性质，本例是在同一配置上叠加一条风险规则。两条路径从基准配置第一次交易起都已生效，之后规则选择空仓的交易日也应保留，因为空仓正是要测量的规则作用。默认设置会删除这些行；这适合在首个信号前有预热期的独立策略，不适用于以下任何一项规则。
    paired = compute_paired_uncertainty(
        aligned["challenger_ret"],
        aligned["baseline_ret"],
        periods_per_year=periods_per_year_from_setup(CASE_STUDY_ID),
        case_study=CASE_STUDY_ID,
        label=RISK_LABEL,
        n_boot=2000,
        seed=42,
        challenger_overlays_baseline=True,
    )
    if not paired:
        raise RuntimeError(
            f"Paired uncertainty failed for {row['risk_name']}: the overlay and its carrier "
            f"share {aligned.height} sessions, and too few of them fall after the first one "
            "either side traded. A bootstrap needs at least four."
        )
    return {
        "backtest_hash": row["backtest_hash"],
        "sharpe_diff": paired["sharpe_diff"],
        "sharpe_diff_ci_lo": paired["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci_hi": paired["sharpe_diff_ci95_hi"],
        "prob_overlay_wins": paired["prob_challenger_wins"],
    }


# %%
paired_rows = [paired_overlay_metrics(row) for row in risk_results.iter_rows(named=True)]

risk_results = risk_results.join(pl.DataFrame(paired_rows), on="backtest_hash").sort(
    "sharpe", descending=True
)

# %% [markdown]
# 下图按每项规则相对于自身未加规则父配置的配对夏普差值排序。判断规则是否值得进入下一阶段时，要看自助法区间是否整体高于零。所有预先声明的规则都在同一条验证路径上评分，因此即使点差很大，只要区间跨过零，仍可能只是挑选候选带来的噪声。

# %%
plot_risk = risk_results.sort("sharpe_diff")
fig_delta, ax_delta = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)

points = plot_risk["sharpe_diff"].to_list()
lo = plot_risk["sharpe_diff_ci_lo"].to_list()
hi = plot_risk["sharpe_diff_ci_hi"].to_list()
colors = [COLORS["positive"] if point > 0 else COLORS["neutral"] for point in points]
y = list(range(len(plot_risk)))
ax_delta.barh(y, points, color=colors, alpha=0.82)
ax_delta.errorbar(
    points,
    y,
    xerr=[
        [point - lower for point, lower in zip(points, lo, strict=True)],
        [upper - point for point, upper in zip(points, hi, strict=True)],
    ],
    fmt="none",
    ecolor=COLORS["slate"],
    capsize=2,
    linewidth=1,
)
ax_delta.axvline(0, color=COLORS["neutral"], linewidth=1, linestyle="--")
ax_delta.set_yticks(y, plot_risk["risk_name"].to_list(), fontsize=8)
# 显示文字：相对无风险控制基准的配对年化夏普比率差
ax_delta.set_xlabel("Paired annualized Sharpe difference vs no overlay")
# 显示文字：哪些规则改变夏普比率，哪些区间整体高于零
# 显示文字：条形表示点差；误差线表示 95% 平稳分块自助法区间
add_message_title(
    ax_delta,
    "Which overlays move Sharpe, and which intervals clear zero",
    "Bars: point difference; whiskers: 95% stationary-block bootstrap",
)
# 显示文字：水平条形显示各控制层与无控制基准的配对年化夏普比率差，附 95% 平稳分块自助法误差线，虚线表示零。
show_with_alt(
    fig_delta,
    "Horizontal bars of the paired annualized Sharpe difference between each overlay and no "
    "overlay, with 95% stationary-block bootstrap whiskers and a dashed line at zero.",
)

# %%
fig_tradeoff, ax_tradeoff = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
type_colors = {
    "stop_loss": COLORS["amber"],
    "trailing_stop": COLORS["blue"],
    "time_exit": COLORS["copper"],
}
for risk_type, color in type_colors.items():
    subset = risk_results.filter(pl.col("risk_type") == risk_type)
    ax_tradeoff.scatter(
        -subset["max_drawdown"],
        subset["sharpe"],
        s=52,
        color=color,
        label=risk_type.replace("_", " ").title(),
    )
top_overlay = risk_results.row(0, named=True)
ax_tradeoff.annotate(
    top_overlay["risk_name"],
    (-top_overlay["max_drawdown"], top_overlay["sharpe"]),
    xytext=(7, -12),
    textcoords="offset points",
    fontsize=8,
    va="top",
)
# 显示文字：最大回撤的绝对幅度
ax_tradeoff.set_xlabel("Maximum drawdown magnitude")
# 显示文字：验证期年化夏普比率
ax_tradeoff.set_ylabel("Annualized validation Sharpe")
ax_tradeoff.legend(frameon=False)
# 显示文字：各项规则在夏普比率与回撤深度上的位置
# 显示文字：越高表示夏普比率越好，越靠左表示回撤越浅
add_message_title(
    ax_tradeoff,
    "Where each rule lands on Sharpe against drawdown depth",
    "Higher is better; farther left means a shallower drawdown",
)

# 显示文字：散点图比较验证期年化夏普比率与最大回撤幅度，各种颜色代表不同风险规则。
show_with_alt(
    fig_tradeoff,
    "Scatter of annualized validation Sharpe against maximum drawdown magnitude, with a separate "
    "colour for each overlay rule.",
)

# %% [markdown]
# <a id="4-freeze-the-field-the-holdout-will-choose-from"></a>
#
# ## 4. 冻结可供留出阶段选择的候选集
#
# 这是最后一个进行排序的阶段。此后的成本敏感性分析、留出重拟合和留出回测都基于一个配置。应在这里确定它，避免随后四次从不断变化的登记库重新推导。因此把候选范围写成不可变候选集，让 `18_holdout_predictions`、`19_holdout_backtest` 与 `20_strategy_analysis` 直接读取结果，无须它们分别执行排序并期待四个结果一致。
#
# 成员包括实际参与竞争的三个阶段：等权基准、其他仓位配置，以及叠加于这些配置的风险控制层；仅限当前生效的预测集。三个阶段缺一不可。只从带风险规则的变体中选，即使每一项规则都降低表现，也会被迫加上某项规则，因为本阶段每个具名控制有一条登记，但不为其底层策略另登记一条。如果候选池中遗漏基准，又永远选不到单纯等权的 top-k，而当分配和风险规则都没带来足以抵偿复杂度的好处时，这恰是合理答案。
#
# 比较约定明确列出各成员必须一致的条件，避免用不同标签、特征或分折拟合的回测悄悄进入留出阶段要选择的集合。
#
# **候选范围涵盖所有已声明的标签。** 上方风险扫描按标签运行，只对某个标签策略中选出的一个配置施加变化；最终选择却要在整个案例中找验证回测夏普比率最高的唯一配置。若某标签从未进入集合，分数再高也无法被选。按 `RISK_LABEL` 解析范围，会使候选资格取决于最后碰巧运行了哪个标签，同一个固定名称下的集合还会随标签变化，导致第二个标签根本无法发布。

# %%
# 候选集一经以某名称发布即不可变，因此成员变化后，必须明确本次替换哪一代。以完整集合名为键，因为拒绝信息会给出这个名称。通过 `candidate_set_supersedes` 解析，不直接把值交给 `create`：读者的干净克隆无旧代可替代，而 `create` 会拒绝声称取代旧代的首个版本。
#
# `"live"` 指向整条沿革，而不锁定某个代次。`create` 只接受当前最新代，而最新代在每次发布后都会移动，因此直接粘贴的哈希最多只在下次冻结前有效。此前写死在这里的 `57cb9eb3133c`，到本笔记本下一次运行时已不在登记库保有的任何沿革中。旧代仍能按自身哈希读取，因此关联其任一代次的留出评估都能追溯到当时所见的候选范围。见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "sp500_equity_option_analytics:holdout-candidates": "live",
}

# %% [markdown]
# 冻结会写登记库，需要以可写方式打开研究。这是维护者工作流程。读者的干净克隆中没有可供冻结的 `run_log/`，因此单元会说明未执行的原因，无须报错。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
candidate_stages = ("signal", "allocation", "risk_overlay")
CANDIDATE_LABELS = sweep_labels(_study)
# 先查询计划，再构造候选范围。`resolve_field_members` 按已登记的计划为当前生效预测构造各下游阶段，若缺计划就抛错。因为某阶段若尚未针对这些预测完成扫描，已有行属于其他代次，并不存在可以正确返回的候选集。读者实时重建时需要这样的保护。但若此处直接构造，正常的顺序执行也会失败：第 15 和 16 本按标签依次运行，只有最后一个标签才能看到其他所有标签的计划。先查计划就能识别这种情况，暂缓冻结。
#
# 要询问每个已声明标签，不能仅根据现有行猜测哪些已经晋级。尚未开始的标签与刻意止步于基准的标签会留下相同的登记状态；若从现有行推断等待名单，第一个运行的标签就可能封存集合，把其他标签锁在外面。本流程没有需要特殊兼容的逐级淘汰：第 15 本若晋级配置少于声明数会直接报错，所以不会有标签只跑到基准便停止。
unfinished = unfinished_sweep_plans(
    _study,
    case_study=CASE_STUDY_ID,
    labels=CANDIDATE_LABELS,
    prediction_hashes=CURRENT_MEMBERS,
)
if unfinished:
    # 分母应推导而不是写死。每个（标签，计划阶段）都有一项计划，而这段消息写成之后，基准也成了计划阶段。若固定按每个标签两项计数，分子可能超过分母，还会给出错误的待运行笔记本清单。
    # 显示文字：此处暂不冻结候选集：`{len(PLAN_STAGE_KEYS) * len(CANDIDATE_LABELS)}` 份应记录的扫描计划中，`{len(unfinished)}` 份缺失或未完成，候选集仍在生成。对每个已声明的标签运行第 14、15 和 16 本；最后一次运行会冻结集合。暂缓不代表失败：本笔记本已经完成所属标签的工作，集合最终仅写入一次。
    print(
        f"Not freezing a candidate set here: {len(unfinished)} of "
        f"{len(PLAN_STAGE_KEYS) * len(CANDIDATE_LABELS)} recorded sweep plans are absent or "
        "incomplete, so the field is still being produced. Run 14, 15 and 16 for each declared "
        "label; the last of those runs freezes the set. Declining is not a failure - this "
        "notebook has done its own label's work either way, and the set is written exactly "
        "once.\n  " + "\n  ".join(unfinished)
    )

# 此处使用同一套构造逻辑，供后续四个读取该候选集的阶段共用。每个已声明标签都必须有可排名的基准行，因为所有标签都应有等权回测，缺少任何标签都说明基准扫描尚未完成。
frozen_pool = (
    None
    if unfinished
    else resolve_field_members(
        _study,
        case_study=CASE_STUDY_ID,
        prediction_hashes=CURRENT_MEMBERS,
        resolve_best_backtest_runs=resolve_best_backtest_runs,
        stages=candidate_stages,
    )
)
if frozen_pool is not None:
    # 显示文字：待冻结的候选集：`{frozen_pool.height}` 项合格验证回测，涵盖的阶段为 `{candidate_stages}`，涉及 `{len(CANDIDATE_LABELS)}` 个标签
    print(
        f"Field to freeze: {frozen_pool.height} eligible validation backtests "
        f"across {candidate_stages} and {len(CANDIDATE_LABELS)} labels"
    )

try:
    if unfinished:
        raise PermissionError(
            "the sweep plans reported above are not all complete for the predictions in force"
        )
    writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="16_risk_management")
    )
except PermissionError as exc:
    holdout_candidates = None
    # 显示文字：此处未冻结候选集：`{exc}`。这是维护者在当前登记库旁写入的产物，干净克隆中两者都没有；留出笔记本找不到集合时会点名说明。
    print(
        f"Not freezing a candidate set here: {exc}. The set is a maintainer artifact written "
        "alongside the registry this notebook reads; a clean clone has neither, and the "
        "holdout notebooks name it when they cannot find it."
    )
else:
    # `open_study` 会激活研究，从而确定本进程读写哪个案例目录。如果它与上方解析候选池的目录不同，集合就会被写到第 17 至 20 本找不到的地方，而成员的打开位置也会不同于后续读取的位置。这会导致冻结时完整的成员，重读时却不完整。应拒绝这种操作，而不应写出无人读取的集合。
    # `storage_root` 是此运行实际写入的登记库，并不总与 `root` 相同：预览的 `root` 保持为案例目录，写入位置却是 `<workspace>/.preview/<case>`。标准运行无论是否使用工作区，都写入自身根目录。两种情况下，保护检查都会将它与之前扫描读取的目录比较，若读取一个登记库却向另一个登记计划，就拒绝写入。
    if writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"16 resolved its candidate field from {CASE_DIR} but opened a study rooted at "
            f"{writable.root}. Freezing here would write the set where the holdout notebooks "
            "will not find it, and check its members against different artifacts than they "
            "will read."
        )
    members = [
        writable.results.open(backtest_hash)
        for backtest_hash in frozen_pool["backtest_hash"].to_list()
    ]
    # 在这里点明问题，因为若交给 `create`，它只报告第一个不完整成员就停止。无法冻结的集合意味着留出阶段无法从中选择。读者真正需要的是有多少成员不可用、各因何不可用，而非只知道按字母排序的第一个。
    incomplete = [
        (member.hash, reason) for member in members if (reason := member.completeness()) is not None
    ]
    if incomplete:
        raise RuntimeError(
            f"{len(incomplete)} of {len(members)} eligible backtests are incomplete, so the "
            "field cannot be frozen: "
            + "; ".join(f"{hash_} ({reason})" for hash_, reason in incomplete[:5])
            + ("" if len(incomplete) <= 5 else f"; and {len(incomplete) - 5} more")
        )
    holdout_candidates = CandidateSet.create(
        writable,
        name=CANDIDATE_SET_NAME,
        members=members,
        comparison_contract={"comparable_fields": ["label_artifact", "feature_artifacts", "cv"]},
        supersedes=candidate_set_supersedes(
            writable,
            name=CANDIDATE_SET_NAME,
            declared=SUPERSEDES_CANDIDATE_SETS.get(CANDIDATE_SET_NAME),
        ),
    )
    frozen_selection = holdout_candidates.best_validation_sharpe()
    # 显示文字：已冻结候选集 `{holdout_candidates.hash}`，共有 `{len(holdout_candidates.members)}` 个成员
    print(
        f"Frozen candidate set {holdout_candidates.hash}: {len(holdout_candidates.members)} members"
    )
    # 显示文字：验证期选中的回测：`{frozen_selection.hash}`
    print(f"Validation-selected backtest: {frozen_selection.hash}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 风险控制筛选仅用验证期。按验证夏普比率推进排名第一的合格配置，不参考留出结果。
# 2. 每项风险控制都与其自身父配置的无规则路径配对评估，因此每对之间只有持仓规则一项不同。
# 3. 只有配对自助法区间排除零时，才有证据支持规则确实产生影响。仅按点差排序无法确立结论。
# 4. 修正后的 v3.1 排除了按全验证期 MAE 校准的阈值，因为阈值是从随后用来评分的同一批验证路径学习的。
# 5. 预先声明的风险规则共同构成选择候选组。胜出只是验证期结果，能否延续须由留出期说明。留出期只评估最终配置，不用于在规则之间挑选。
# 6. 在此把候选范围冻结为不可变集合，使后续四个阶段无须分别重建选择。留出评估针对哪个配置有记录可查，不必依靠四本笔记本始终恰好作出相同决定。
# 7. 风险控制扫描按标签分别运行，而汇入的候选集跨越所有标签。每个标签有自己的配置与规则，各标签的策略最终在同一集合内竞争，因为整个案例仅选一个配置进入留出评估。
#
# **下一步：** [`17_costs`](17_costs.ipynb) 在各成本水平上对本阶段晋级的配置施压。它可能是最佳风险控制变体；若无规则有益，也可能是未叠加规则的父配置。策略综合评估框架见第 20 章。
