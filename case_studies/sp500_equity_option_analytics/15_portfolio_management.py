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
# <a id="sp-500-equityoptions-portfolio-allocation"></a>
#
# # 标普 500 股票与期权：投资组合配置
#
# 本笔记本从等权基准中选取主要标签下排名最高的模型配置，检验 `setup.yaml` 已声明、仅使用当时可得信息的仓位分配方法。要回答的问题是：保持预测模型不变、完全不参考留出期，调整仓位大小能否改善验证期表现？
#
# **学习目标**
#
# 1. 应用前十名筛选流程，每个配置最多取一个检查点。
# 2. 在同一批验证预测上比较得分加权、保形区间加权、逆波动率、风险平价、均值－方差优化（MVO）及层次风险平价（HRP）。
# 3. 测量入选股票数的变化如何影响配置表现。
# 4. 区分验证期改善与样本外有效性的证据。
#
# **对应书中章节：** 第 17 章，第 17.2–17.8 节。
#
# **先修要求：** `14_backtest` 及其已登记的等权基准。信号在周五收盘后形成，下一次可交易的开盘时执行，通常为周一。这里所有结果均来自验证数据。采用现有成份股名单带来幸存者偏差，因此结果仅描述对今天这份名单的回溯，不能代表历史上的标普 500 成份股或未来的指数总体。

# %%
# 中文说明
# 标普 500 股票与期权：投资组合分配方法扫描。
"""S&P 500 Equity+Options: portfolio allocation sweep."""

import sqlite3
import time

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    OfficialPopulation,
    Study,
    attest_sweep,
    open_study,
    open_sweep_attempt,
    planned_backtests,
    population_supersedes,
    predictions_identity,
    sweep_plan_name,
    upstream_plan_hashes,
)
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.conformal import ensure_conformal_calibration_identity
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    read_predictions,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_k_values_for,
    get_top_n_predictions,
    top_n_cap,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
MAX_SYMBOLS = 0
SKIP_EXPENSIVE_ALLOC = False
TOP_N_PREDICTIONS = None
SUPERSEDES_ALLOCATION_POPULATIONS: dict[str, str] | None = None

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求了哪些参数，实际解析出什么
#
# 上方参数是请求，实际运行所用的值在此用不同的名称解析，避免覆盖产生它的请求。显式传入的参数优先，否则采用案例自身声明。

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
        entry_point="15_portfolio_management",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_PREDICTIONS
    if TOP_N_PREDICTIONS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "allocation")
)
TOP_N_CAP = top_n_cap(TOP_N)
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
ALLOCATION_LABEL = LABEL or bt_config.primary_label

# 显示文字：案例：`{CASE_STUDY_ID}`；标签：`{ALLOCATION_LABEL}`；选取配置数：`{TOP_N}`；每个配置的检查点数：`{CHECKPOINTS_PER_CONFIG}`
print(
    f"Case study: {CASE_STUDY_ID}; label: {ALLOCATION_LABEL}; "
    f"top configs: {TOP_N}; checkpoints/config: {CHECKPOINTS_PER_CONFIG}"
)

# `Study.at` 只需一个根目录，无须激活，适合只读访问。这些笔记本读候选总体，回测则经各自路径写入登记库。其他入口最终都会调用 `activate()`，改写整个进程的 `ML4T_OUTPUT_DIR`。在标准层级且未指定工作区时，`open_study` 会转到 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 都是符号链接，否则会拒绝执行。维护者的工作树符合，干净克隆和 CI 则不符合。指定工作区时会转到 `Study.open`，所以上方只要设置了 `WORKSPACE` 就打开工作区，不局限于预览。`CASE_DIR` 已是本笔记本解析出的正确目录（包括工作区），直接使用它能读到与后文一致的登记库。
_study = (
    _workspace_study
    if _workspace_study is not None
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="15_portfolio_management")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members

# %% [markdown]
# <a id="1-advance-the-leading-baselines"></a>
#
# ## 1. 推进排名领先的基准配置
#
# 根据验证夏普比率选择，以各不相同的 `(family, config_name)` 组合计数。每个配置仅通过其覆盖完整且表现最佳的检查点入围，因此某个家族即使提供很长的检查点网格，也不能靠数量挤掉其他模型家族。

# %% [markdown]
# 必须先完成将要排序的基准扫描。计划声明当前网格包含哪些回测，执行证明确认实际填充网格的运行已经结束。若两项未齐就排序，所谓领先者只能是登记库碰巧已有的记录。以前就出现过这种情况：十个配置中有三个依据当时尚未完成的基准扫描结果获得了晋级资格。

# %%
UPSTREAM_PLANS = upstream_plan_hashes(
    _study,
    case_study=CASE_STUDY_ID,
    label=ALLOCATION_LABEL,
    stage="allocation",
    prediction_hashes=CURRENT_MEMBERS,
)
BASELINE_GRID = planned_backtests(
    _study,
    case_study=CASE_STUDY_ID,
    label=ALLOCATION_LABEL,
    stage="signal",
    prediction_hashes=CURRENT_MEMBERS,
)

# %%
top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    ALLOCATION_LABEL,
    split="validation",
    stage="signal",
    top_n=TOP_N,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
    prediction_hashes=CURRENT_MEMBERS,
    backtest_hashes=BASELINE_GRID,
)
# 此处计数的单位是配置。`resolve_best_predictions` 为每个晋级配置返回 `checkpoints_per_config` 条记录，只有这个值为 1 时，`len(top_preds)` 才等于配置数量。宽度 0 表示请求所有配置，本案例 setup.yaml 的 `top_n_predictions.signal` 就是如此。这时无法承诺固定数量，只需确认确实有配置晋级。
advancing_configs = top_preds.select("family", "config_name").n_unique()
if TOP_N_CAP is None:
    if not advancing_configs:
        raise RuntimeError("No configuration advanced to the allocation stage")
elif advancing_configs != TOP_N_CAP:
    raise RuntimeError(f"Expected {TOP_N} advancing configurations, found {advancing_configs}")

selected_hashes = top_preds["prediction_hash"].to_list()
top_preds.select("source", "prediction_hash", "sharpe")

# %% [markdown]
# 以上表格为准：每行是一种当前配置覆盖完整且最佳的检查点。这些是比较仓位分配时的输入，不能当成比较的结论。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    ALLOCATION_LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
n_assets = prices["symbol"].n_unique()
# 显示文字：可用价格：`{len(prices):,}` 行，共 `{n_assets}` 个历史证券代码
print(f"Price support: {len(prices):,} rows across {n_assets} historical symbols")

# `MAX_SYMBOLS` 会缩减价格面板；以前若不在运行规格中声明，这种缩减就不会反映在 `backtest_hash`。对同一预测做缩减运行与全量运行会得到相同哈希，后者因而复用前者的结果，缩减并未得到独立检验。在计算任何哈希前于此声明，就能让缩减运行拥有自己的身份。`run_backtest` 核对面板与声明，并将预测限制在对应股票中，保证扫描排序的横截面就是声明的集合，上方的 `n_assets` 也描述同一集合。全量运行不添加声明，和此前逐字节一致。
# 缩减只允许在预览层级。标准层级会拒绝，以免窄股票池的结果进入书中指标使用的登记库，更不能让大小股票池的结果在同一登记库一同排名。`resolve_best_predictions` 在一个预测的全部回测中取 MAX(sharpe)，若混放，凭少数股票取得的夏普比率可能超过整个面板上的候选而晋级。`us_equities_panel` 的第 16 至 19 本已以同样方法拒绝这个参数。`canonically_refused_parameters` 从源代码读取拒绝规则，标准测试夹具因而会丢弃该参数，不把首个单元必定报错的值传给笔记本。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None


# %% [markdown]
# <a id="2-sweep-alternative-allocators"></a>
#
# ## 2. 扫描其他分配器
#
# 等权是 `14_backtest` 阶段已确立的基准，因此不列为本阶段的备选分配方法。扫描对已声明的每个集中度和每个其他分配器取全组合，二者均从 `setup.yaml` 读取，保证网格随声明变化。已有哈希直接复用，仅执行缺失的组合。

# %%
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, ALLOCATION_LABEL, n_assets)
ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)
if SKIP_EXPENSIVE_ALLOC:
    ALLOC_CONFIGS = [
        alloc for alloc in ALLOC_CONFIGS if alloc["method"] not in {"mvo_ledoit_wolf", "hrp"}
    ]

allocation_methods = [alloc["method"] for alloc in ALLOC_CONFIGS]
if "equal_weight" in allocation_methods:
    raise RuntimeError("Equal weight is the baseline and cannot enter the allocation sweep")

# 显示文字：TOP_K 网格：`{TOP_K_VALUES}`；备选分配器：`{allocation_methods}`
print(f"TOP_K grid: {TOP_K_VALUES}; alternative allocators: {allocation_methods}")

# %% [markdown]
# 每个计划行与自身的父基准使用同一预测集和执行约定，仅改变分配方法与集中度。

# %%
planned = []
for pred_row in top_preds.iter_rows(named=True):
    for top_k in TOP_K_VALUES:
        for alloc in ALLOC_CONFIGS:
            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_row["prediction_hash"],
                initial_cash=bt_config.initial_cash,
                chapter="ch17",
                signal={
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "long_short": bt_config.long_short,
                },
                allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
                label=ALLOCATION_LABEL,
            )
            # run_backtest 登记前会把保形校准身份解析进规格，因此必须对解析后的规格计算哈希，否则缓存永远不会命中。
            spec = ensure_conformal_calibration_identity(spec)
            planned.append(
                {
                    "prediction_hash": pred_row["prediction_hash"],
                    "source": pred_row["source"],
                    "top_k": top_k,
                    "allocator": alloc["method"],
                    "spec": spec,
                    "backtest_hash": backtest_hash_from_parts(pred_row["prediction_hash"], spec),
                }
            )

# %% [markdown]
# <a id="record-the-grid-before-running-it"></a>
#
# ### 运行前先记录网格
#
# `planned` 列出本次扫描准备登记的所有回测，在任何项目执行前确定其身份。下方循环遇到失败会抛错，不会悄悄略过。将清单发布为正式候选总体，`16_risk_management` 的冻结步骤才有办法区分中断与完整完成。仅凭已登记行无法判断：中断后留下的行，与更小网格完整运行的结果看起来相同，无论按行、模型配置或出现的阶段计数都一样。
#
# 它在扫描*之前*发布，结束后用 `require_complete` 检查。若只在末尾登记，更改后的扫描在进行时仍由上一代已完成的计划代表：扩大网格后重新运行，即使中断，也会因已经被取代的旧计划是完整的而误报为完成。先发布，名称就始终代表正在进行的扫描；中断时，当前候选总体内仍有成员未登记，`require_complete` 能报告此事，冻结阶段也能读取。
#
# 写入会激活研究，并在进程范围改写 `ML4T_OUTPUT_DIR`，因此若研究根目录与本轮扫描的解析目录不同，下方检查会拒绝。先在这里检查，目录不符时还未付出执行成本；拖到末尾才发现会浪费整轮扫描。读者的干净克隆没有可写登记库，会如实报告，不会报错；也不会有待冻结的候选范围。

# %%
# 名称包含扫描所针对的预测集，因此“是否已针对当前生效预测进行扫描”能直接查询，无须从成员反推。从成员推断只能发现一个方向的问题：与当前预测对照能看出重新拟合时删了哪一项，却看不出新增了哪一项，因为新预测对应的回测要到本笔记本下次运行时才会出现。
ALLOCATION_POPULATION = sweep_plan_name(
    CASE_STUDY_ID, ALLOCATION_LABEL, "allocation", predictions_identity(CURRENT_MEMBERS)
)
# 按候选总体名称列出这次运行要停用的代次。若有新配置晋级或 top-k 网格扩大，等于在现行名称下修改总体，必须明确取代的是哪一代；拒绝信息会打印当前哈希。若登记库从未见过该名称，便不应填写，干净克隆及每个标签的首次运行都属于这种情形。
#
# 五项计划均在 2026-09-01 发生变化。被替换的各代次都是在 UTC 21:40 规划的，早于 14_backtest 在 22:34–22:46 发布基准扫描，也早于 tabm_m、tabm_s 和 sae 基准在 22:42 登记。这样挑出的前十名来自尚在生成的基准集，十个中有三个与全量网格的前十名不同。16_risk_management 对这种状态会暂缓冻结。
# 这里为空：本次运行复现各名称已有的网格，若成员清单相同，`create` 将返回原登记总体。如果声明直接点名当前仍在生效的代次，就变成允许今后随时更改其成员的常设授权，而非记录一次实际停用；被它绕过的拒绝恰好是让网格变更可见的唯一机制。实际运行遭拒之后，再按提示中的哈希添加一条。
_DECLARED_SUPERSEDES_ALLOCATION_POPULATIONS: dict[str, str] = {}

# 解析结果另用名称，遵循参数单元所述约定：显式传入值优先，否则使用案例自身声明。直到 2026-09-18，上方提交的映射*就是*参数名，却在此处而非参数单元赋值，导致下方 `population_supersedes` 尚未读取，该映射便覆盖了 papermill 注入的值。于是，即使运行已声明按要求替代某代次，也会被当成什么都没声明而遭拒。受同一冻结机制保护的两本配套笔记本已把它作为参数：cme_futures 中叫 SUPERSEDES_ALLOCATION_POPULATION，crypto_perps_funding 中叫 SUPERSEDES_ALLOCATION。
_supersedes_allocation_populations = (
    _DECLARED_SUPERSEDES_ALLOCATION_POPULATIONS
    if SUPERSEDES_ALLOCATION_POPULATIONS is None
    else SUPERSEDES_ALLOCATION_POPULATIONS
)

_plan = None
try:
    _writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="15_portfolio_management")
    )
except PermissionError as exc:
    # 显示文字：此处未记录仓位配置计划：`{exc}`
    print(f"Not recording the allocation plan here: {exc}")
else:
    # `storage_root` 是本次运行实际写入的登记库，并非总是 `root`。预览的 `root` 仍为案例目录，但会写入 `<workspace>/.preview/<case>`。标准运行无论是否指定工作区，均写入自身根目录。两种情况下，保护检查都将实际写入位置与上方扫描读取的目录比较；若读取一个登记库却把计划写入另一个，就拒绝操作。
    if _writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"15 ran its sweep against {CASE_DIR} but opened a study writing to {_writable.storage_root(EXECUTION_TIER)}. "
            "Recording the plan there would describe a registry this run did not write."
        )
    if EXECUTION_TIER != "canonical":
        # `OfficialPopulation.create` 会合理拒绝预览：已发布的候选总体是对案例公开成员的持久声明，而预览会随工作区一起丢弃。扫描仍会执行并登记。`_plan` 保持 None，下方的执行证明逻辑已检查这种情况，与研究完全不可写时的状态相同。
        # 显示文字：`{EXECUTION_TIER}` 层级：扫描执行并登记，但不会以 `{ALLOCATION_POPULATION}` 名称发布正式候选总体。
        print(
            f"{EXECUTION_TIER} tier: the sweep executes and registers, and publishes no "
            f"official population under {ALLOCATION_POPULATION}."
        )
    else:
        _plan = OfficialPopulation.create(
            _writable,
            name=ALLOCATION_POPULATION,
            member_kind="backtest",
            members=[row["backtest_hash"] for row in planned],
            supersedes=population_supersedes(
                _writable,
                name=ALLOCATION_POPULATION,
                declared=_supersedes_allocation_populations.get(ALLOCATION_POPULATION),
            ),
        )
        # 在任一成员执行之前，见 `sweep_attestation_name`。
        _attempt = open_sweep_attempt(_writable, _plan, UPSTREAM_PLANS)
        # 显示文字：仓位配置计划 `{ALLOCATION_POPULATION}`：`{_plan.hash}`，计划 `{len(planned)}` 项，尝试编号 `{_attempt}`
        print(
            f"Allocation plan {ALLOCATION_POPULATION}: {_plan.hash}, {len(planned)} planned, "
            f"attempt {_attempt}"
        )

# %% [markdown]
# 正式运行中，任一计划回测失败都会导致整轮失败。笔记本不会依据已耗时间悄悄跳过计算较贵的分配器。

# %%
with sqlite3.connect(CASE_DIR / "run_log" / "registry.db") as db:
    existing_hashes = {row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")}

n_cached = sum(row["backtest_hash"] in existing_hashes for row in planned)
failures = []
started = time.monotonic()
# 显示文字：计划 `{len(planned)}` 项仓位配置回测，其中 `{n_cached}` 项已完成
print(f"Planned {len(planned)} allocation backtests; {n_cached} already complete")

for index, row in enumerate(planned, start=1):
    if row["backtest_hash"] in existing_hashes:
        continue
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            row["prediction_hash"],
            row["spec"],
            prices=prices,
            predictions=read_predictions(CASE_STUDY_ID, row["prediction_hash"]),
            label=ALLOCATION_LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        existing_hashes.add(row["backtest_hash"])
        # 显示文字：[`{index}`/`{len(planned)}`] `{row['source']}`，k=`{row['top_k']}`，`{row['allocator']}`：夏普比率=`{result.metrics['sharpe']:.3f}`
        print(
            f"[{index}/{len(planned)}] {row['source']} k={row['top_k']} "
            f"{row['allocator']}: Sharpe={result.metrics['sharpe']:.3f}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{row['backtest_hash']} {row['source']} {row['allocator']}: {exc}")

if failures:
    raise RuntimeError("Allocation sweep failures:\n" + "\n".join(failures))
# 显示文字：仓位配置比较面计算完成，耗时 `{time.monotonic() - started:.1f}` 秒
print(f"Allocation surface complete in {(time.monotonic() - started):.1f}s")
if _plan is not None:
    _plan.require_complete()
    # 只有未抛出任何异常的运行才会到达此处。见 `sweep_attestation_name`。
    _attestation = attest_sweep(_writable, _plan, _attempt, UPSTREAM_PLANS)
    # 显示文字：仓位配置计划 `{ALLOCATION_POPULATION}` 已完成：`{len(planned)}` 项回测
    print(f"Allocation plan {ALLOCATION_POPULATION} complete: {len(planned)} backtests")
    # 显示文字：本轮扫描的执行证明为 `{_attestation.name}`
    print(f"Sweep attested as {_attestation.name}")

# %% [markdown]
# <a id="3-compare-the-active-allocation-surface"></a>
#
# ## 3. 比较当前有效的仓位配置结果
#
# 本分析只包括主要标签、覆盖最大的预测集和上文晋级的十个配置。其他标签或更早筛选流程中累积的记录不会进入这些汇总。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)
alloc_comparison = explorer.compare_allocators(
    label=ALLOCATION_LABEL,
    prediction_hashes=selected_hashes,
).filter(pl.col("allocator").is_in(allocation_methods))
alloc_comparison

# %% [markdown]
# 表中并列给出每种分配器在所有“预测 × 集中度”组合上的平均夏普比率，以及表现最佳单一组合的数值。两列应一起看：平均领先者未必拥有最高单点，而且若组合数量很少，其中一项就可能显著拉动平均数。

# %%
plot_alloc = alloc_comparison.sort("avg_sharpe")
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
y = range(len(plot_alloc))
_ALLOCATOR_NAMES = {
    "inverse_vol": "Inverse volatility",
    "mvo_ledoit_wolf": "MVO (Ledoit-Wolf)",
    "hrp": "HRP",
}


def allocator_label(method: str) -> str:
    # 中文说明
    # 为 `setup.yaml` 中声明的分配器生成图表标签。
    """Chart label for an allocator declared in `setup.yaml`."""
    return _ALLOCATOR_NAMES.get(method, method.replace("_", " ").capitalize())


labels = [allocator_label(name) for name in plot_alloc["allocator"].to_list()]
# 显示文字：均值
ax.barh(y, plot_alloc["avg_sharpe"], color=COLORS["blue"], alpha=0.82, label="Mean")
ax.scatter(plot_alloc["best_sharpe"], y, color=COLORS["amber"], s=48, zorder=3, label="Best")
ax.set_yticks(list(y), labels)
# 显示文字：验证期年化夏普比率
ax.set_xlabel("Annualized validation Sharpe")
ax.legend(frameon=False, loc="lower right")
# 显示文字：各已声明分配器的平均与最高夏普比率
# 显示文字：条形为主要标签各组合的均值；标记点为最佳单一组合
add_message_title(
    ax,
    "Mean and peak Sharpe for each declared allocator",
    "Bars: mean across primary-label combinations; points: strongest single one",
)
# 显示文字：水平条形按各分配器的验证夏普比率均值排序，另用标记指出每种分配器表现最佳的单一配置。
show_with_alt(
    fig,
    "Horizontal bars of mean validation Sharpe for each allocator, ordered by that mean, with a "
    "separate marker for the allocator's best single configuration.",
)

# %% [markdown]
# <a id="4-inspect-the-leading-allocation"></a>
#
# ## 4. 检查领先的仓位配置
#
# 表格显示夏普比率最高的行，后方图形检验这种优势是否仅来自某一集中度。**请把表和图结合起来读。** 如果某项配置在一个 `top_k` 档位领先，到了紧邻的下一档就不见踪影，这种领先就是该集中度造成的表象，不能据此判断分配器适合这个信号。逐档扫描正是为了让读者能直接观察这种变化。

# %%
top_rows = explorer.best(
    stage="allocation",
    top_n=10,
    label=ALLOCATION_LABEL,
    prediction_hashes=selected_hashes,
)
winner = explorer.inspect(top_rows["backtest_hash"][0])
winner_strategy = winner.spec["strategy"]
winner_allocator = winner_strategy["allocation"]["method"]
winner_top_k = winner_strategy["signal"]["top_k"]
baseline_sharpe = top_preds.filter(pl.col("prediction_hash") == winner.prediction_hash)["sharpe"][0]
allocation_delta = winner.metrics["sharpe"] - baseline_sharpe

# 显示文字：所选配置：`{winner.source}`；分配器=`{winner_allocator}`；top_k=`{winner_top_k}`；验证夏普比率=`{winner.metrics['sharpe']:.3f}`
print(
    f"Selected allocation: {winner.source}; allocator={winner_allocator}; "
    f"top_k={winner_top_k}; validation Sharpe={winner.metrics['sharpe']:.3f}"
)
# 显示文字：等权基准=`{baseline_sharpe:.3f}`；仓位配置带来的差值=`{allocation_delta:+.3f}`
print(f"Equal-weight baseline={baseline_sharpe:.3f}; allocation delta={allocation_delta:+.3f}")
top_rows.select("source", "prediction_hash", "sharpe", "cagr", "max_drawdown")

# %% [markdown]
# 此点估计以从完整配置扫描中选出这一行为条件。只对它自身的收益路径构造普通区间会忽略搜索，因此不将其当作所选分配方法的不确定性报告。

# %% [markdown]
# 下图检验仓位配置结果是否取决于持股数量。篮子越宽，夏普比率若越低，说明横截面排名的优势被稀释；若曲线平坦，更可能是分配器在起作用，而非集中度。

# %%
winner_curve = explorer.concentration_curve(winner.prediction_hash).filter(
    pl.col("allocator").is_in(allocation_methods)
)
palette = [
    COLORS["blue"],
    COLORS["amber"],
    COLORS["positive"],
    COLORS["copper"],
    COLORS["slate"],
    COLORS["neutral"],
][: len(allocation_methods)]

fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
for color, method in zip(palette, allocation_methods, strict=True):
    curve = winner_curve.filter(pl.col("allocator") == method).sort("top_k")
    ax.plot(
        curve["top_k"],
        curve["sharpe"],
        marker="o",
        linewidth=1.8,
        color=color,
        label=allocator_label(method),
    )
ax.axhline(baseline_sharpe, color=COLORS["neutral"], linestyle="--", linewidth=1.2)
ax.set_xticks(TOP_K_VALUES)
# 显示文字：每次调仓选中的股票数
ax.set_xlabel("Selected stocks per rebalance")
# 显示文字：验证期年化夏普比率
ax.set_ylabel("Annualized validation Sharpe")
ax.legend(
    frameon=False,
    ncol=3,
    fontsize=8,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
)
# 显示文字：股票篮子扩大时，各分配器的夏普比率如何变化
# 显示文字：虚线：等权基准夏普比率 `{baseline_sharpe:.3f}`
add_message_title(
    ax,
    "How each allocator's Sharpe moves as the basket widens",
    f"Dashed line: equal-weight baseline Sharpe {baseline_sharpe:.3f}",
)
# 显示文字：每条线代表一种分配器，横轴为每次调仓选中的股票数，纵轴为验证期年化夏普比率；水平虚线为等权基准。
show_with_alt(
    fig,
    "One line per allocator of annualized validation Sharpe against the number of stocks selected "
    "per rebalance, with a dashed horizontal line at the equal-weight baseline.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **等权是比较基准。** 它已是信号阶段的加权规则，因此排除在分配器菜单之外；如果又出现在菜单里，笔记本就报错。这里的每个夏普比率都以它为对照，等权不参加其他分配器之间的排名。
#
# 2. **要跨多个集中度评估分配器。** 各方法的平均值和逐 `top_k` 的图回答不同问题：哪个分配器平均而言更适合这个信号，以及持股数变化时，其领先行能否保持优势。
#
# 3. **配置增益相对于这条沿革自身的基准计算。** 在同一条策略沿革内，从各分配方案中最高的夏普比率减去该沿革等权基准的夏普比率，所得差值就是仓位配置的贡献。比较时固定预测结果，才能把分配器的作用与信号本身的作用区分开。
#
# 4. **已声明的分配器读取三类不同信息。** 得分加权读取点预测，`conformal_weighted` 读取预测区间宽度，逆波动率、风险平价、MVO 和 HRP 则依据收益分布的矩来加权。若保形区间在后续时段覆盖不足（由 `13_model_analysis` 测量），只有按区间宽度加权的方法会继承这种校准偏差，应结合覆盖率解读其结果。
#
# 5. **这里得到的是基于当前成份股名单的筛选阶段结果。** 它们带有幸存者偏差，不能证明样本外优势。本阶段未查看留出期。
#
# **下一步：** 原文将 [`16_risk_management`](16_risk_management.ipynb) 列为下一步，称将对领先的验证配置施加交易摩擦。有关交易成本框架，见第 18 章。
