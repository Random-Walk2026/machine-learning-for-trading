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
# <a id="etf-costs-where-the-edge-runs-out"></a>
#
# # ETF 交易成本：策略优势何时耗尽
#
# 迄今为止，每个夏普比率都是按 `config/setup.yaml` 所设的同一成本水平计算的。一个数字掩盖了读者真正要问的问题：除了“赚了多少”，还要问**“交易摩擦多大时收益会归零？”** 即使今天报告的数字相同，一种策略在成本升至设定值四倍时夏普比率仍不变，另一种在成本略高于设定值时就只能保本，两者的意义截然不同。
#
# 本笔记本逐一将不同成本水平应用于资金分配阶段表现领先的组合，并登记每次回测。因此，衰减曲线由一系列已登记的测量结果构成，无需从单点外推。
#
# **这里扫描两种成本机制，它们各有不同的经济含义。** 本案例设定的模型按股收取佣金，另加按美分计的买卖价差的一半，符合 ETF 实际交易方式：每股的交易成本并不与其价格成正比。文献和本书大多数其他案例按基点计费，这里也扫描基点成本，以便参照。两种机制本来就会有差异——按原文举例，500 美元的基金每股 1 美分的半价差约为一个基点，20 美元的基金约为五个。（译注：1 个基点等于万分之一。按每股 1 美分计算，500 美元时为 0.01 ÷ 500 × 10,000 = 0.2 个基点；20 美元时为 5 个基点。）因此，阅读这两幅图时应比较斜率及盈亏平衡点，而非逐点对照。
#
# **学习目标**
#
# - 读懂成本衰减曲线，找到策略停止盈利的成本水平。
# - 解释为什么同一组标的按股与按基点计费会得到不同结果，并指出本案例采用的计费方式。
# - 说明当策略原本按不同标的各自的价差计价时，统一成本扫描能够回答什么，又有哪些问题无法回答。
#
# **书中对应内容**：第 18 章，第 18.2 至 18.5 节。
#
# **准备工作**：[`16_risk_management`](16_risk_management.ipynb)，以及它依赖的 [`15_portfolio_management`](15_portfolio_management.ipynb) 与 [`14_backtest`](14_backtest.ipynb)。这是最后一个作选择的阶段，须在三者完成后运行，并使用三者的结果。
#
# **写入内容**：在两种机制下，每一种组合、每一个成本水平都会在 `backtest_runs` 中写入一行，阶段为 `stage='cost_sensitivity'`。

# %%
# 中文说明
# 在两套成本模型的参数网格上，重新核算领先 ETF 分配组合的表现。
"""Re-price the leading ETF allocation combinations across two cost-model grids."""

import json
import sqlite3
import time
import warnings

import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    set_backtest_costs_bps,
    set_backtest_costs_per_share,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from utils.paths import get_case_study_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
MAX_SYMBOLS = 0
# None 表示采用案例配置的数量，整数表示设定上限。
TOP_N_COMBOS = None
# 尽管下方没有读取这两个名字，仍须在此绑定：`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 专门检测这一对标识，据此要求测试框架强制预览并提供工作区。缺少它们，正式分支会在原位置重新生成结果，而 CI 检出的副本没有这一步需要的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-what-is-being-re-priced-and-under-what"></a>
#
# ## 1. 重新核算哪些组合，依据什么成本
#
# 领先组合来自所有可能提供最终配置的阶段，按验证期夏普比率筛选，包括等权基准、资金分配扫描和风险叠加。后续阶段都是前一阶段的备选，并不保证有所改进。如果所有分配器都弱于其等权母策略，只选资金分配阶段就会把一个此前已证实不如保持原状的策略带入后续评估；如果每一种风险控制都有损表现，只选风险叠加阶段就会给刚被扫描证实无益的叠加策略核算成本。哪个阶段胜出应由测量决定，结果打印在下方，查询如何列举阶段不应预先决定答案。
#
# 这里重新核算成本，沿用已登记的预测、持仓集中度和分配器，变化的只有成本模型。因此下方曲线衡量的是成本敏感性，无需在每种摩擦水平下重新选择表现最好的策略。
#
# 从 `setup.yaml` 读取每股佣金，不设默认值。在其他案例中，这个键可能只用于探索，缺省时可以采用备用值；这里它却决定主要的计费机制，所以缺失就必须明确报错，以免在未察觉的情况下按别处的默认值为整个扫描定价。

# %%
# 此处只读取配置。读取登记系统的操作都在调用时解析目录，因为 `Study.activate()` 会在预览运行中移动输出根目录，而此处绑定发生在那之前。
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
if not LABEL:
    LABEL = bt_config.primary_label

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)
COST_GRID_HALF_SPREAD_USD = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
PER_SHARE_COMMISSION = float(
    yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())["costs"]["per_share"]
)

# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")
# 显示文字：每股佣金：每股 `{PER_SHARE_COMMISSION}` 美元
print(f"Per-share commission: ${PER_SHARE_COMMISSION}/share")
# 显示文字：基点网格：`{COST_GRID_BPS}`
print(f"Basis-point grid:     {COST_GRID_BPS}")
# 显示文字：半价差网格（美分）：`{[round(v * 100, 2) for v in COST_GRID_HALF_SPREAD_USD]}`
print(f"Half-spread grid (¢): {[round(v * 100, 2) for v in COST_GRID_HALF_SPREAD_USD]}")

# %% [markdown]
# **领先者来自哪个候选总体？** 重新拟合会沿用总体名称发布第二代预测，上一代连同全部回测仍保留在登记系统中。若读取领先者时不查总体的版本沿革，已停用的标识，甚至从未列入任何总体的标识，都可能在此重新核价并传向后续阶段，仿佛它就是模型笔记本实际发布的结果。

# %%
LIVE_PREDICTIONS = (
    split_unpublished_members(
        open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None),
        load_prediction_index(CASE_STUDY_ID, label=LABEL, split="validation"),
    )
    .live["prediction_hash"]
    .to_list()
)
if not LIVE_PREDICTIONS:
    raise RuntimeError(
        f"no live prediction sets for {CASE_STUDY_ID}/{LABEL}/validation; run 14_backtest first"
    )
# 显示文字：当前有效的预测集：`{len(LIVE_PREDICTIONS):,}`
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")

# %%
# 本次扫描从下列阶段中选取要叠加成本模型的配置。候选阶段的范围已由 `resolve_canonical_rank1_lineage` 确定：扫描必须使用与该函数筛选配置时完全相同的阶段集合。若扫描使用的范围更窄，两者就可能选出不同的配置。这样一来，下方曲线描述的策略不会出现在 `20_strategy_analysis` 的报告中，而该笔记本也找不到它实际选中的配置所对应的成本记录。
#
# 足够宽的候选范围还能确保风险控制成效由实测决定。风险阶段为每种具名控制登记一行，却不登记未叠加控制的策略。只纳入 `risk_overlay`，等于无论控制是否有害都强制给最终配置加上控制，让查询的写法替代了测量。保留 `signal` 和 `allocation`，没加风险控制的配置表现更好时就能胜出。
#
# 排除 `cost_sensitivity`，否则一次已计入成本的运行又会进入产生它的选择过程。它同时也是末阶段，因此取它之前的所有阶段就是完整候选池。`STAGE_SEQUENCE` 给出各回测阶段的执行顺序，`STAGE_CARRIER_BLOCK` 记录成本扫描之上不再叠加其他阶段。直接由该序列推导，今后流水线增加阶段时便会自动进入候选池。
#
# 解析器列表中唯有 `holdout` 未出现在上述两组内，原因在于数据接口。解析器用原始 SQL 读取 `backtest_runs`，此处走 `registry.store._stage_filter_clause`，而它的 `VALID_STAGES` 会对 {signal, allocation, risk_overlay, cost_sensitivity} 以外的输入抛出异常。在此列入该阶段不会扩大候选池，只会在读取第一个阶段之前报错。两种选择仍然一致，因为解析器要求验证划分的记录，留出阶段的回测不属于这类记录。
PRE_COST_STAGES = tuple(stage for stage in STAGE_SEQUENCE if stage != "cost_sensitivity")


def resolve_pre_cost_runs(top_n: int) -> pl.DataFrame:
    # 中文说明
    # 在可能提供最终配置的所有阶段中，取验证期夏普比率最高的运行。
    #
    # 每个阶段均取完整排名，再汇总排序。若先从各阶段取 `top_n` 后合并，一个阶段的首名就可能占据本应属于另一阶段更优运行的名额；在 `top_n=1` 时甚至会使整个阶段被排除，无法顺延至下一个候选。
    #
    # 这里没有偿付能力过滤。`us_firm_characteristics/14_costs` 则会在扫描前剔除权益曾降至零的运行，因为其多空组合没有追加保证金机制，净值可能穿越零点后继续复利，夏普比率仍按已不存在的余额计算。这一界限应由采用它的阶段定义，而本案例的回测阶段都没采用。2026-08-30 实际查看本登记库：1,289 次回测中，`max_drawdown` 均未达到或跌破 -100%，也无缺失。因此引入该过滤不会排除任何运行，却会增加一个原阶段从未使用的标准。
    """The highest-Sharpe validation runs across every stage the selected configuration may come from.

    Each stage is asked for its whole ranked list and the pool is sorted afterwards, rather than
    taking `top_n` from each and merging them: truncating first lets one stage's leader hold a
    slot that a better run in another stage should have had, and at `top_n=1` that drops a whole
    stage from consideration instead of falling through to the next candidate.

    No solvency filter, unlike `us_firm_characteristics/14_costs`, which drops runs whose equity
    reached zero before sweeping them - its long-short book has no margin call, so a run can
    compound through zero and carry a Sharpe computed on a balance that no longer exists. That
    boundary belongs with the stages that apply it, and this case study's backtest stages apply
    none. Measured on this registry 2026-08-30: 1,289 backtests, none with `max_drawdown` at or
    past -100% and none missing it, so the filter would exclude nothing here while introducing a
    criterion the stages it draws from never used.
    """
    ranked = [
        frame.with_columns(pl.lit(stage).alias("pool_stage"))
        for stage, frame in (
            (
                stage,
                resolve_best_backtest_runs(
                    CASE_STUDY_ID,
                    LABEL,
                    split="validation",
                    stage=stage,
                    top_n=1_000_000,
                    prediction_hashes=set(LIVE_PREDICTIONS),
                ),
            )
            for stage in PRE_COST_STAGES
        )
        if not frame.is_empty()
    ]
    if not ranked:
        return pl.DataFrame()
    return (
        pl.concat(ranked)
        .sort("sharpe", descending=True)
        .unique("backtest_hash", maintain_order=True)
        .head(top_n)
    )


# %% tags=["results"]
top_combos = resolve_pre_cost_runs(TOP_N_COMBOS)
if top_combos.is_empty():
    raise RuntimeError(
        "no backtests are registered at any of "
        f"{', '.join(PRE_COST_STAGES)}, so there is nothing to re-price; run 14_backtest, "
        "15_portfolio_management and 16_risk_management first"
    )
# `resolve_best_backtest_runs` 返回存储的规格和夏普比率，不含背后模型的信息，模型族和配置不在所选字段中。另从查询接口读取模型，并用双方共有的 `backtest_hash` 合并。
sources: dict[str, str] = {}
for _stage in PRE_COST_STAGES:
    sources.update(
        BacktestExplorer(CASE_STUDY_ID)
        .best(stage=_stage, top_n=100000, label=LABEL, prediction_hashes=LIVE_PREDICTIONS)
        .select("backtest_hash", "source")
        .iter_rows()
    )
# 打印每次入选运行来自哪个阶段。建立这个候选池，就是要保留哪个阶段最终胜出这一实证问题。
for row in top_combos.iter_rows(named=True):
    allocator = strategy_view(json.loads(row["spec_json"])).get("allocation", {}).get("method")
    # 显示文字：夏普比率=`{row['sharpe']:+.3f}`  阶段=`{row['pool_stage']}`  `{sources.get(row['backtest_hash'], 'unknown source')}`  分配器=`{allocator}`  回测=`{row['backtest_hash'][:8]}`
    print(
        f"  Sharpe={row['sharpe']:+.3f}  stage={row['pool_stage']}  "
        f"{sources.get(row['backtest_hash'], 'unknown source')}  "
        f"alloc={allocator}  backtest={row['backtest_hash'][:8]}"
    )

# 报告实测结果，以确定风险叠加是否值得保留。风险阶段每种具名控制有一行，未叠加的策略没有记录，因此需要分别读取两边，再计算差值。若差值为负，表示该阶段的风险控制无益，这也是一项有效结果。
#
# 两侧均限定为选择依据的同一批当前有效候选。否则任一侧的夏普比率都可能来自停用或未发布的版本；比较就会在一个扫描根本不会采用的数字和一个可能采用的数字之间进行。
_best: dict[str, float | None] = {}
for _stage in ("risk_overlay", "allocation"):
    _frame = resolve_best_backtest_runs(
        CASE_STUDY_ID,
        LABEL,
        split="validation",
        stage=_stage,
        top_n=1,
        prediction_hashes=set(LIVE_PREDICTIONS),
    )
    _best[_stage] = None if _frame.is_empty() else _frame["sharpe"][0]
if _best["risk_overlay"] is None:
    # 显示文字：风险叠加：尚未登记运行，因此上方选定配置未叠加风险控制。
    print("  Risk overlay: no run registered, so the selected configuration above is un-overlaid.")
elif _best["allocation"] is None:
    # 显示文字：风险叠加：`{_best['risk_overlay']:+.3f}`；没有可用于比较的资金分配运行。
    print(f"  Risk overlay: {_best['risk_overlay']:+.3f}, with no allocation run to compare it to.")
else:
    _delta = _best["risk_overlay"] - _best["allocation"]
    # 显示文字：最佳叠加策略 `{_best['risk_overlay']:+.3f}`，最佳未叠加策略 `{_best['allocation']:+.3f}`，差值 `{_delta:+.3f}`
    print(
        f"  Best overlaid {_best['risk_overlay']:+.3f} vs best un-overlaid "
        f"{_best['allocation']:+.3f}, difference {_delta:+.3f}"
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique()}` 只可交易基金
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} tradeable funds")

# %% [markdown]
# <a id="2-sweeping-both-grids"></a>
#
# ## 2. 扫描两组成本网格
#
# **扫描对所有基金使用同一费率，正式回测则按基金区别计价。** 信号、分配及风险阶段使用 `setup.yaml` 中按标的分层的半价差：规模最大的基金为半美分，行业基金为一美分，默认两美分。下文测量全体标的在统一成本水平下的单维敏感性，并未按实际成本结构重新定价。请关注斜率及过零点；单个点不能直接解释为策略本该取得的收益。


# %%
# 在两种机制的扫描中累计，供下方曲线读取函数使用。
SWEPT_COST_HASHES: set[str] = set()


def _stage_of(backtest_hash: str) -> str | None:
    # 中文说明
    # 从登记系统读回单次回测实际归属的阶段。
    #
    # 在调用时解析目录，而不复用 `CASE_DIR`，因为后者在首次调用 `open_study` 之前就已绑定。预览运行中，`Study.activate()` 会把输出根目录指向 `<workspace>/.preview`，于是预览扫描的登记库与 `CASE_DIR` 所指的不同。若仍使用旧值，本检查会去正式库里查找刚写入的哈希，一个都找不到，并错误地报告全部归类有误。`resolve_best_backtest_runs` 和 `load_existing_backtest_hashes` 已在调用时解析，这里采用同一做法以确保全篇读取同一数据库。
    """The stage one backtest was actually registered under, read back from the registry.

    The directory is resolved here rather than reused from `CASE_DIR`, which is bound above
    the first `open_study` call. `Study.activate()` re-points the output root at
    `<workspace>/.preview` for a preview run, so a preview sweep registers into a registry
    that `CASE_DIR` does not name - and this check would then read the canonical database,
    find none of the hashes it just wrote, and report every one of them misfiled. Resolving
    at call time is what `resolve_best_backtest_runs` and `load_existing_backtest_hashes`
    already do, so this reads the same database the rest of the notebook does.
    """
    registry = get_case_study_dir(CASE_STUDY_ID) / "run_log" / "registry.db"
    with sqlite3.connect(str(registry)) as conn:
        row = conn.execute(
            "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,)
        ).fetchone()
    return None if row is None else row[0]


def sweep_costs(regime: str, grid, apply_costs) -> tuple[int, list[dict]]:
    # 中文说明
    # 在一个成本网格的每个水平上重新核算所有领先组合。
    #
    # 同时打印运行开始前已有的阶段记录，以及本次执行实际完成的工作。`run_backtest` 以相同调用返回缓存结果或新计算的结果。因此，如果只报总数，缓存已热的重跑会显示几乎在零时间内完成整个扫描，看似合理却歪曲了计算量。若只报告本次新算的内容，同一次重跑又会显得整个阶段空无一物。
    #
    # 失败记录须携带具体异常。单一计数无法区分只缺一个成本水平，还是一种计费机制的所有水平都失败；这两种情况对曲线含义的影响截然不同。
    """Re-price every leading combination at every level of one cost grid.

    Prints two facts a reader needs both of: what the stage held before this run, and what this
    execution did. `run_backtest` returns a cached result and a fresh fit through the same call,
    so a warm re-run would otherwise report a completed sweep in no time at all - a wrong number
    that looks exactly like a right one - while reporting only what this run computed would make
    that same re-run look like an empty stage.

    Failures carry the exception that caused them. A count on its own cannot distinguish a sweep
    that lost one level from one that lost every level of a regime, and the two mean very
    different things about the curve.
    """
    registered, served, failures = 0, 0, []
    started = time.time()
    total = len(top_combos) * len(grid)
    # 收集本次扫描所覆盖的每一行，包含缓存命中。登记系统亦保留由其他领先者产生的旧成本敏感性结果；把它们一起用于下方曲线的平均，会把本轮从未选中的组合也计入。
    swept: set[str] = SWEPT_COST_HASHES
    registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="cost_sensitivity")
    # 显示文字：`{regime}`：已登记 `{len(registered_before):,}` 次成本敏感性回测
    print(f"{regime}: {len(registered_before):,} cost-sensitivity backtests already registered")

    for combo_row in top_combos.iter_rows(named=True):
        pred_hash = combo_row["prediction_hash"]
        base_spec = ensure_backtest_spec(
            CASE_STUDY_ID,
            bt_config,
            json.loads(combo_row["spec_json"]),
            prices=prices,
            prediction_hash=pred_hash,
            initial_cash=bt_config.initial_cash,
        )
        allocator = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
        predictions = read_predictions(CASE_STUDY_ID, pred_hash)

        for level in grid:
            spec = apply_costs(clone_backtest_spec(base_spec), level)
            spec["chapter"] = "ch18"
            try:
                result = run_backtest(
                    CASE_STUDY_ID,
                    pred_hash,
                    spec,
                    prices=prices,
                    predictions=predictions,
                    label=LABEL,
                    register=True,
                    initial_cash=bt_config.initial_cash,
                    calendar=bt_config.calendar,
                )
            except Exception as error:
                failures.append(
                    {
                        "regime": regime,
                        "allocator": allocator,
                        "level": level,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            swept.add(result.backtest_hash)
            if result.backtest_hash in registered_before:
                served += 1
            registered += 1
            # 显示文字：[`{registered}`/`{total}`] `{regime}` `{allocator}`，成本 `{level}`：夏普比率=`{result.metrics.get('sharpe', 0):+.3f}`
            print(
                f"  [{registered}/{total}] {regime} {allocator} @ {level}: "
                f"Sharpe={result.metrics.get('sharpe', 0):+.3f}"
            )

    # 显示文字：`{regime}` 扫描耗时 `{time.time() - started:.0f}` 秒：`{reuse_disclosure(registered - served, served, len(failures))}`
    print(
        f"{regime} sweep in {time.time() - started:.0f}s: "
        f"{reuse_disclosure(registered - served, served, len(failures))}"
    )
    return registered, failures


bps_done, bps_failures = sweep_costs(
    "bps",
    COST_GRID_BPS,
    lambda spec, level: set_backtest_costs_bps(
        spec, commission_bps=level / 2, slippage_bps=level / 2
    ),
)
ps_done, ps_failures = sweep_costs(
    "per-share",
    COST_GRID_HALF_SPREAD_USD,
    lambda spec, level: set_backtest_costs_per_share(
        spec, per_share=PER_SHARE_COMMISSION, default_half_spread_usd=level
    ),
)

# %%
# 本次扫描登记的所有哈希都应归入 `cost_sensitivity`。阶段由规格推断，而待核价的规格从选定配置复制而来：若选自风险阶段，它就带有风险设置。倘若分类逻辑在章节标签前先读取风险设置，整条曲线都会被归为新的风险叠加。后续回读只会报告阶段无数据，容易让人以为是扫描出错。本检查会明确指出实际归类问题。
_misfiled = {
    _hash: _stage
    for _hash, _stage in ((_hash, _stage_of(_hash)) for _hash in sorted(SWEPT_COST_HASHES))
    if _stage != "cost_sensitivity"
}
if _misfiled:
    raise RuntimeError(
        f"{len(_misfiled)} of {len(SWEPT_COST_HASHES)} cost-sweep backtests were registered "
        f"under the wrong stage, e.g. {sorted(_misfiled.items())[:3]}; they carry chapter='ch18' "
        "so `registry.store._infer_stage` should classify them as cost_sensitivity"
    )

# %%
failures = bps_failures + ps_failures
if failures:
    failure_frame = pl.DataFrame(failures)
    # 显示文字：`{failure_frame.height}` 次回测抛出异常。不同原因如下：
    print(f"{failure_frame.height} backtests raised. Distinct causes:")
    print(failure_frame.group_by("regime", "error").len().sort("len", descending=True))
else:
    # 显示文字：两种机制的回测均未抛出异常
    print("no backtest raised in either regime")

# %% [markdown]
# <a id="3-the-decay-curves"></a>
#
# ## 3. 成本衰减曲线
#
# 从登记系统读回结果，续跑与全新运行会显示相同的内容。每一行的成本水平和分配器取自该行已登记的规格，回测哈希也由同一规格生成。

# %%
COST_REGIMES = {"percentage": "bps per leg", "per_share": "cents of half-spread per share"}


def load_cost_curve(commission_model: str) -> pl.DataFrame:
    # 中文说明
    # 读取一种佣金模型在登记系统中的成本敏感性记录。
    """Read the registered cost-sensitivity rows for one commission model."""
    rows = resolve_best_backtest_runs(
        CASE_STUDY_ID,
        LABEL,
        split="validation",
        stage="cost_sensitivity",
        top_n=100000,
        prediction_hashes=set(LIVE_PREDICTIONS),
    )
    if rows.is_empty():
        return pl.DataFrame()
    # 对当前有效预测集而言，也有一些成本敏感性记录来自以往的扫描：曾经领先且目前仍有效的组合也留下过曲线。只保留本轮产生的记录。
    rows = rows.filter(pl.col("backtest_hash").is_in(list(SWEPT_COST_HASHES)))
    if rows.is_empty():
        return pl.DataFrame()
    parsed = []
    for row in rows.iter_rows(named=True):
        spec = json.loads(row["spec_json"])
        config = spec.get("backtest_config", {})
        commission, slippage = config.get("commission", {}), config.get("slippage", {})
        if commission.get("model") != commission_model:
            continue
        level = (
            round((commission.get("rate", 0.0) + slippage.get("rate", 0.0)) * 10_000.0, 4)
            if commission_model == "percentage"
            else round(slippage.get("spread", 0.0) * 100.0, 4)
        )
        parsed.append(
            {
                "level": level,
                "sharpe": row["sharpe"],
                "allocator": strategy_view(spec)
                .get("allocation", {})
                .get("method", "equal_weight"),
            }
        )
    if not parsed:
        return pl.DataFrame()
    return (
        pl.DataFrame(parsed)
        .group_by("allocator", "level")
        .agg(pl.col("sharpe").mean())
        .sort("allocator", "level")
    )


bps_curve = load_cost_curve("percentage")
ps_curve = load_cost_curve("per_share")
if bps_curve.is_empty() and ps_curve.is_empty():
    raise RuntimeError("the cost-sensitivity stage registered no readable rows")
# 显示文字：按基点计费：`{bps_curve.height}` 个分配器与成本水平组合点
print(f"basis-point regime: {bps_curve.height} allocator-level points")
# 显示文字：按股计费：`{ps_curve.height}` 个分配器与成本水平组合点
print(f"per-share regime:   {ps_curve.height} allocator-level points")

# %% [markdown]
# <a id="where-each-regime-crosses-zero"></a>
#
# ### 两种机制分别在哪里穿过零点
#
# 盈亏平衡点是平均夏普比率过零时的成本水平，在零点两侧相邻网格点之间插值得出。如果在网格范围内从未过零，就没有可以报告的盈亏平衡点；这一结果本身表明网格没有延伸到足以找到零点的位置。


# %% tags=["results"]
def breakeven(curve: pl.DataFrame) -> tuple[str, float | None]:
    # 中文说明
    # 找出平均夏普比率首次过零的位置，并判断曲线属于下列三类中的哪一类。
    #
    # 返回 "crosses" 时附带插值得到的成本水平；"never_positive" 表示在网格最便宜处曲线就已不高于零；"stays_positive" 表示到最贵处仍没有穿过零点。三者传达不同发现，若一概写成“没有盈亏平衡点”，从未盈利和始终盈利的策略就会被说成同一种情况。
    """Where the mean Sharpe first crosses zero, and which of three cases the curve is.

    Returns one of "crosses" with the interpolated level, "never_positive" when the curve is
    already at or below zero at the cheapest level on the grid, or "stays_positive" when it
    has not crossed by the most expensive. The three are different findings and collapsing
    them into "no breakeven" would report a strategy that never paid and one that always paid
    with the same sentence.
    """
    if curve.is_empty():
        return "empty", None
    mean_curve = curve.group_by("level").agg(pl.col("sharpe").mean()).sort("level")
    levels = mean_curve["level"].to_list()
    sharpes = mean_curve["sharpe"].to_list()
    if sharpes[0] <= 0:
        return "never_positive", levels[0]
    for (low, low_sharpe), (high, high_sharpe) in zip(
        zip(levels, sharpes, strict=True), zip(levels[1:], sharpes[1:], strict=True), strict=False
    ):
        if low_sharpe >= 0 > high_sharpe:
            return "crosses", low + (high - low) * low_sharpe / (low_sharpe - high_sharpe)
    return "stays_positive", levels[-1]


for name, curve, unit in [
    ("basis points per leg", bps_curve, "bps"),
    ("cents of half-spread", ps_curve, "¢"),
]:
    case, level = breakeven(curve)
    if case == "empty":
        # 显示文字：`{name}`：无已登记记录
        print(f"{name}: no registered rows")
    elif case == "never_positive":
        # 显示文字：`{name}`：网格最低成本 `{level}``{unit}` 处的平均夏普比率已经不高于零，没有可供成本消耗的策略优势
        print(
            f"{name}: mean Sharpe is already at or below zero at {level}{unit}, the cheapest "
            "level on the grid, so there is no edge for cost to consume"
        )
    elif case == "stays_positive":
        # 显示文字：`{name}`：网格最高成本 `{level}``{unit}` 处的平均夏普比率仍高于零，网格未达到盈亏平衡点
        print(
            f"{name}: mean Sharpe is still above zero at {level}{unit}, the most expensive "
            "level on the grid, so the grid does not reach the breakeven"
        )
    else:
        # 显示文字：`{name}`：平均夏普比率在 `{level:.2f}``{unit}` 处过零
        print(f"{name}: mean Sharpe crosses zero at {level:.2f}{unit}")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=("Basis points per leg (comparator)", "Cents of half-spread (declared regime)"),
)
allocators = sorted(
    set(bps_curve["allocator"].to_list() if not bps_curve.is_empty() else [])
    | set(ps_curve["allocator"].to_list() if not ps_curve.is_empty() else [])
)
palette = ml4t_palette(max(len(allocators), 1), categorical=True)
for column, curve in ((1, bps_curve), (2, ps_curve)):
    if curve.is_empty():
        continue
    for index, allocator in enumerate(allocators):
        subset = curve.filter(pl.col("allocator") == allocator).sort("level")
        if subset.is_empty():
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["level"].to_list(),
                y=subset["sharpe"].to_list(),
                mode="lines+markers",
                name=allocator,
                legendgroup=allocator,
                showlegend=column == 1,
                line=dict(color=palette[index % len(palette)]),
            ),
            row=1,
            col=column,
        )
    fig.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=1, col=column
    )
# 显示文字：每一交易方向的总成本（基点）
fig.update_xaxes(title_text="Total cost, bps per leg", row=1, col=1)
# 显示文字：半价差（美分/股）
fig.update_xaxes(title_text="Half-spread, cents per share", row=1, col=2)
# 显示文字：净夏普比率
fig.update_yaxes(title_text="Net Sharpe ratio", row=1, col=1)
# 显示文字：两种成本模型对同一策略给出的结果不同
fig.update_layout(
    title="Two cost models disagree about the same strategy",
    height=460,
    width=980,
    margin=dict(t=110),
)
_all_sharpes = pl.concat(
    [curve["sharpe"] for curve in (bps_curve, ps_curve) if not curve.is_empty()]
)
# 显示文字：两幅并排折线图均以净夏普比率对交易成本作图，每个分配器一条线，共用纵轴，各有一条水平零点虚线。左图横轴为每个交易方向的基点成本，右图为每股半价差的美分数。按数据表计数：左侧 `{bps_curve.height}` 个点，右侧 `{ps_curve.height}` 个点，覆盖 `{len(allocators)}` 种分配器；净夏普比率介于 `{_all_sharpes.min():+.2f}` 与 `{_all_sharpes.max():+.2f}` 之间。
show_plotly_with_alt(
    fig,
    "Two side-by-side line charts of net Sharpe ratio against transaction cost, one line per "
    "allocator, sharing a y-axis, each with a dashed line at zero. The left panel's x-axis is "
    "basis points per leg and the right panel's is cents of half-spread per share. Counted from "
    f"the frames: {bps_curve.height} points on the left and {ps_curve.height} on the right, across "
    f"{len(allocators)} allocators, net Sharpe from {_all_sharpes.min():+.2f} to "
    f"{_all_sharpes.max():+.2f}.",
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 阅读结果时要注意什么
#
# **策略能够承受多少成本，很大程度上取决于调仓频率，而频率是设计时确定的。** 持仓一个月只需支付一次往返交易成本，可用一个月的收益抵偿；同一头寸若只持有一天，一个月内大约要支付二十次。所以，过零点的位置，甚至网格能否触及零点，早在 [`02_labels`](02_labels.ipynb) 选定标签期限时就已大致决定，那时还没有计入任何成本。
#
# **即使网格未达零点，也提供了答案。** 它给出了策略能承受的摩擦水平的下界，只是没有定位确切的盈亏平衡点。应如实报告这一下界，不宜在曲线末端之外外推。如需定位零点，可以扩大网格；这取决于多大的摩擦值得建模，不能据此认定扫描有缺陷。
#
# **两种机制回答不同问题；本案例声明采用的是按股计费，即右侧面板所示的机制。** 按基点计费假定摩擦与成交金额成正比。按股计费假定摩擦与成交股数成正比，ETF 的买卖价差正是这样运作。同一半价差对高价基金相对便宜，对低价基金相对昂贵；同一组标的若兼含两类基金，统一套用任一模型都会偏离真实成本。两个面板的差距刻画了计费约定对这组标的的影响程度。
#
# **盈亏平衡点不是安全边际。** 它表示在统一成本、没有市场冲击、没有容量限制的假设下，由验证折得到的曲线上平均夏普比率归零的位置。声明成本到过零点之间的距离值得了解，却不构成保证。
#
# **已知局限。** 扫描对每只基金收取同一费率，正式阶段则按分层映射逐一计价，因此这里反映成本水平的敏感性。没有对市场冲击建模；若资金规模超过设定的初始资金，就可能承担曲线未计入的成本。重新核价的组合都是所在候选池的领先者，曲线描述此前表现较好的策略如何随成本衰减，不能代表所有候选。每个点都在验证折测得，未使用留出期。

# %% [markdown]
# **下一步**：[`18_holdout_predictions`](18_holdout_predictions.ipynb) 在留出窗口开启前的历史数据上，重新拟合本次扫描核价的选定配置；[`19_holdout_backtest`](19_holdout_backtest.ipynb) 在留出期交易；[`20_strategy_analysis`](20_strategy_analysis.ipynb) 报告整个过程。此处是最后一个作选择的阶段，后续全部沿用已确定的选择。
