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
# <a id="nasdaq-100-microstructure-costs"></a>
#
# # 纳斯达克 100 微观结构：成本
#
# **第 18 章：交易成本与执行**
#
# 这是纳斯达克 100 案例的主要成本分析笔记本。
#
# 策略每成交一笔就付一次成本，一年下来被扣掉多少，取决于交易多频繁，也取决于每只股票的交易费用有多高。按 15 分钟再平衡时，每个持仓每天可能反复跨越买卖价差，而每个间隔内的预期收益只有一个基点的几分之一。两者的量级足够接近，因此成本假设会左右结果。
#
# 本笔记本分别测量两种改变，便于确定各自的贡献：
#
# 1. **交易哪些股票。** 将范围收窄至交易最便宜的股票，既会改变每笔费用，也会改变排名变动所引起的交易量，因为交易昂贵的股票往往也是排名最不稳定的股票。
# 2. **交易多频繁。** 降低再平衡频率，可用更长的持有期分摊每次入场的成本。信号没有改变，改变的是采取行动的次数。
#
# 本笔记本分三部分：
# - **第 1–3 节**：对尚未施加成本压力的领先运行扫描标准基点费率网格，描绘夏普随成本衰减的曲线。本案例纳入的是基准阶段已经过投资范围筛选的策略分支；第 1 节解释为何配置和风险叠加阶段均无运行入选。
# - **第 4 节**：比较完整投资范围与按成本可行性筛选后的范围，这是第一种改变。不重跑回测，而从登记表读取两个范围共同拥有的等权 top-k 策略分支。
# - **第 5 节**：扫描再平衡频率与每股成本的组合，衡量第二种改变，也是本案例对外报告的主要发现。使用对股票更现实的按股收费模型（美元/股，不按基点），在不同再平衡频率下比较。
#
# **学习目标**
# 1. 在已有回测上扫描成本，找出策略由盈利转为不盈利的成本水平。
# 2. 每次只改变一个条件，区分缩小投资范围与降低再平衡频率的效果。
# 3. 阅读再平衡频率和每股成本的二维扫描结果，说明各区域隐含怎样的成交质量。
#
# **书中位置**：第 18 章，第 18.2–18.5 节
#
# **先修条件**：[`16_risk_management`](16_risk_management.ipynb)，以及它所依赖的 [`15_portfolio_management`](15_portfolio_management.ipynb) 和 [`14_backtest`](14_backtest.ipynb)。这是最后一个仍需选择策略的阶段，必须在三者之后运行，从全部三个阶段取得候选。

# %%
# 中文说明
# 纳斯达克 100 微观结构：成本。
"""NASDAQ-100 Microstructure: Costs."""

import json
import sqlite3
import time

import polars as pl

from case_studies.research import open_study
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    clone_backtest_spec,
    ensure_backtest_spec,
    prediction_age_declaration,
    set_backtest_costs_bps,
    strategy_view,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.notebook_contracts import excluded_families
from case_studies.utils.registry import read_predictions, resolve_best_backtest_runs
from case_studies.utils.sweep_config import (
    get_cadence_sweep,
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_top_n_predictions,
    get_universe_filters_for,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from utils.paths import get_case_study_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
MAX_SYMBOLS = 0
TOP_N_COMBOS = None
# 后续虽然不读取这两个名称，但必须保留绑定，测试框架才能强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 恰好查找这两个参数。缺少它们会使正式分支在原处重新生成结果，而持续集成的检出目录没有生成文件所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
# 缩减运行属于预览。正式层级禁用缩减，使局部结果无法写入本书数字所依据的登记表，也就不会与全量结果在同一张表中竞争。`resolve_best_backtest_runs` 会在某阶段全部回测中取最高夏普，仅在少数股票上获得的高夏普可能压过整份面板上的结果。`us_equities_panel` 的 16 至 19 已按此规则拒绝参数，`canonically_refused_parameters` 会从源码识别该拒绝条件。因此正式测试夹具会移除这个参数名，避免把首个单元必然拒绝的值传给笔记本。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )

# %% [markdown]
# 在解析任何路径或读取登记表之前，先打开研究对象。打开操作会激活一个根目录，并改写整个进程的 `ML4T_OUTPUT_DIR`。此后每次调用 `get_case_study_dir`、读取预测和写入登记表，都按这个变量解析路径。如果在这行代码之前就绑定 `CASE_DIR`，它会指向已发布的登记表，而本笔记本会把结果写入工作区。两处数据互不相通：扫描找不到已登记的结果，凡是用另一根目录中的哈希限定查询范围的读取操作，也都会返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
if not LABEL:
    LABEL = bt_config.primary_label

# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)

if excluded_families(CASE_STUDY_ID):
    # 显示文字：当前模型过滤：排除 `{', '.join(sorted(excluded_families(CASE_STUDY_ID)))}`，等待修正后重跑
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-load-the-leading-pre-cost-runs"></a>
#
# ## 1. 加载施加成本压力之前的领先运行
#
# 在本案例视为正式范围的股票中，加载验证夏普最高的回测，观察施加两种改善机制之前，夏普会怎样随成本变化。这两种机制分别是第 4 节的筛选和第 5 节的频率调整。
#
# **候选池涵盖所有可能产生最终入选配置的阶段，不只 `allocation`。** 风险叠加本身也是独立策略。`16_risk_management` 将其以 `stage='risk_overlay'` 登记，拥有自己的夏普，也可能成为本案例最终采用的策略。若只对配置阶段各行计价，一旦叠加策略排名高于父策略，正文中的成本曲线就会属于另一个未被选中的策略。这很常见：已完成的七个案例中，有四个的验证第一名是 `risk_overlay`。阶段清单来自 `STAGE_SEQUENCE`，没有在这里手写元组，因此公共库新增阶段时，候选池也能保持一致。
#
# 唯独排除 `cost_sensitivity`，因为这是本笔记本写入的阶段；若也纳入，就会为已经带成本模型的行重复计价。
#
# **候选池还固定在正式投资范围内。** `setup.yaml` 声明 `universe_filter: cost_feasible`，同时明确表示全范围变体不能作为正式第一名、组别或 DSR 候选。如果只扩大阶段而不限定投资范围，基准阶段同时有筛选后和全范围运行，其他地方又没有过滤全范围运行，就会刚好把这一明确排除的变体纳入，给不应入选的策略生成成本曲线。此过滤条件从各运行自身的 `spec_json` 中读取，位置与 `derived_tables_off_canonical_universe` 相同，因此候选池与原扫描的一致性得以保证。
#
# 第 4 节不受影响，也必须保持如此。全范围与筛选范围的对照是排除变体唯一应当出现的地方；那里通过专门的查询读取 `universe_filter`，不经由本候选池。
#
# 这也解释为何本笔记本排列在 `16_risk_management` 之后。若颠倒运行顺序，风险叠加行尚不存在，候选池无论怎样声明都会是 `allocation`。
#
# **在本案例中，上述两个理由指向相反，最终以范围限制为准。** `15_portfolio_management` 构造的资产配置规格没有 `universe_filter`，而 `16_risk_management` 复制这些规格，因此登记表中的每条配置及风险叠加记录都属于完整投资范围，全部被范围限定排除。进入成本网格的是基准阶段筛选后股票上的结果。这是设计安排：15 用来说明资产配置救不了在完整范围内逐根行情柱交易的策略，而一个表现不佳的结果不作为贯穿整个案例的主策略。因此上文关于风险叠加可入选的论点，在另外八个案例中适用，在本案例却不产生候选。

# %%
PRE_COST_STAGES = tuple(stage for stage in STAGE_SEQUENCE if stage != "cost_sensitivity")
CANONICAL_UNIVERSE = get_universe_filters_for(CASE_STUDY_ID)[0]


def _on_canonical_universe(frame: pl.DataFrame, stage: str = "upstream") -> pl.DataFrame:
    # 中文说明
    # 剔除在本案例不视为正式范围的投资范围上选出的运行。
    #
    # `None` 表示本案例未固定投资范围，此时所有运行合格，过滤器应原样放行。投资范围成为可变维度之前写下的规格，本来就没有任何对应过滤字段，不能因此全部剔除。
    """Drop runs selected under a universe this case study does not treat as canonical.

    `None` means the case study pins no universe, and then every run qualifies - the filter
    has to be a no-op there rather than dropping everything, because a spec that predates the
    universe axis carries no filter at all.
    """
    if CANONICAL_UNIVERSE is None:
        return frame
    # 解析结果为空时，连列都没有。直接读取 `spec_json` 曾触发 `ColumnNotFoundError: "spec_json" not found`，只点出某列，却没说明真正的问题是缺少行。直接返回空表同样不对：它会让本笔记本在未登记任何东西时以状态 0 退出，把相同的缺失伪装成成功。2026-09-09 在冒烟测试链上实测，已有 202 项信号回测，却无一带有 `universe_filter`，本笔记本竟未报错。
    if frame.is_empty():
        raise RuntimeError(
            f"no {stage} backtests are registered for {CASE_STUDY_ID}, so there is nothing "
            "to price. Run 14_backtest through 16_risk_management against this registry first."
        )
    keep = [
        strategy_view(json.loads(spec)).get("signal", {}).get("universe_filter")
        == CANONICAL_UNIVERSE
        for spec in frame["spec_json"]
    ]
    return frame.filter(pl.Series(keep, dtype=pl.Boolean))


def resolve_pre_cost_runs(top_n: int) -> pl.DataFrame:
    # 中文说明
    # 从所有可能产生入选配置的阶段，获取验证夏普最高的运行。
    #
    # 每个阶段均取完整排名，再汇总排序。若先从各阶段取 `top_n` 后合并，一个阶段的首名就可能占据本应属于另一阶段更优运行的名额；在 `top_n=1` 时甚至会使整个阶段被排除，无法顺延至下一个候选。
    """The highest-Sharpe validation runs across every stage a selected configuration may come from.

    Each stage is asked for its whole ranked list and the pool is sorted afterwards, rather
    than taking `top_n` from each and merging them: truncating first lets one stage's leader
    hold a slot that a better run in another stage should have had, and at `top_n=1` that
    drops a whole stage from consideration instead of falling through to the next candidate.
    """
    ranked = [
        frame.with_columns(pl.lit(stage).alias("pool_stage"))
        for stage, frame in (
            (
                stage,
                _on_canonical_universe(
                    resolve_best_backtest_runs(
                        CASE_STUDY_ID, LABEL, split="validation", stage=stage, top_n=1_000_000
                    ),
                    stage,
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


top_combos = resolve_pre_cost_runs(TOP_N_COMBOS)

if top_combos.is_empty():
    # 空候选池必须报错。池为空时下方所有单元都会什么也不做，最终笔记本登记零项却以退出码 0 结束，本章没有成本曲线，也没有错误说明原因。
    msg = (
        f"No {CANONICAL_UNIVERSE or 'full'}-universe validation backtests at any of "
        f"{', '.join(PRE_COST_STAGES)} for {CASE_STUDY_ID}/{LABEL}. The stages hold rows or "
        "`_on_canonical_universe` would have raised first, so what is missing is the "
        f"universe: nothing registered declares `signal.universe_filter = "
        f"{CANONICAL_UNIVERSE!r}`. Re-run 14_backtest, whose baseline pass is what registers "
        "them."
    )
    raise RuntimeError(msg)
for row in top_combos.iter_rows(named=True):
    spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(row["spec_json"]),
        prices=load_backtest_prices_for(
            CASE_STUDY_ID,
            LABEL,
            split="validation",
            warmup_periods=warmup_periods_for(CASE_STUDY_ID),
            max_symbols=MAX_SYMBOLS,
        ),
        prediction_hash=row["prediction_hash"],
        initial_cash=bt_config.initial_cash,
    )
    alloc = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
    # 打印阶段，因为它正是发生变化的字段。`risk_overlay` 配置与其 `allocation` 父策略具有相同预测哈希；若不列出阶段，这行中就没有别的内容能区分已叠加风控的运行和它所基于的原运行。
    # 显示文字：夏普=`{row['sharpe']:.3f}`，阶段=`{row['pool_stage']}`，配置器=`{alloc}`，bt_hash=`{row['backtest_hash'][:8]}`
    print(
        f"  Sharpe={row['sharpe']:.3f}  stage={row['pool_stage']}  alloc={alloc}  "
        f"bt_hash={row['backtest_hash'][:8]}"
    )

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique()}` 项资产
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} assets")

# %% [markdown]
# <a id="2-cost-grid-sweep"></a>
#
# ## 2. 扫描成本网格
#
# 对每个领先组合，在不同总成本（佣金加滑点）下重跑回测。网格从接近零一直延伸到成本完全盖过信号的水平，以描绘完整的衰减曲线。
#
# 以 15 分钟为周期时，每个交易日有 20 个决策时点（第 5 节会测量各频率的时点网格），所以哪怕每一交易侧只有 1 个基点，积累一年也会造成明显拖累。实际盈亏平衡点见下图；预期它偏低只是算术推断，不能代替结果。本章其余部分测量两种移动平衡点的手段：减少交易的股票数量，以及降低交易频率。

# %%
n_total = len(top_combos) * len(COST_GRID_BPS) if not top_combos.is_empty() else 0
n_done = 0
t0 = time.time()
# 保存本次运行所登记的行，以便第 3 节只绘制自己的曲线，不把 `cost_sensitivity` 阶段曾有过的所有行一起画出。哈希要等运行返回才知道，所以在这里收集。
swept_hashes: list[str] = []
# 收集未能生成回测的网格点。成本曲线缺点后，就成了另一条曲线；从中读出的平衡费率可能根本没有被测试。不只打印失败，还要集中记录，使后续渲染能在必要时拒绝出图，避免跨越缺口插值。
failed_points: list[str] = []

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
    alloc_method = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
    predictions = read_predictions(CASE_STUDY_ID, pred_hash)

    for cost_bps in COST_GRID_BPS:
        n_done += 1
        spec = set_backtest_costs_bps(
            clone_backtest_spec(base_spec),
            commission_bps=cost_bps / 2,
            slippage_bps=cost_bps / 2,
        )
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
            if result.backtest_hash:
                swept_hashes.append(result.backtest_hash)
            if cost_bps % 10 == 0:
                # 显示文字：[`{n_done}`/`{n_total}`] `{alloc_method}`，成本 `{cost_bps}` 基点：夏普=`{result.metrics.get('sharpe', 0):.3f}`
                print(
                    f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps}bps: "
                    f"Sharpe={result.metrics.get('sharpe', 0):.3f}"
                )
        except Exception as e:
            failed_points.append(f"{alloc_method} @ {cost_bps}bps: {e}")
            # 显示文字：[`{n_done}`/`{n_total}`] `{alloc_method}`，成本 `{cost_bps}` 基点：失败，`{e}`
            print(f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps}bps: FAILED — {e}")

# %%
elapsed = time.time() - t0
# 显示文字：成本扫描完成：`{n_done}` 项回测，耗时 `{elapsed:.0f}` 秒
print(f"Cost sweep complete: {n_done} backtests in {elapsed:.0f}s")
if failed_points:
    raise RuntimeError(
        f"{len(failed_points)} of {n_total} cost-grid points did not produce a backtest, so "
        "the decay curve below would be drawn through the gaps and the breakeven read off it "
        "would name a cost level nothing was tested at. Fix the failures and re-run; the "
        "points that succeeded are registered and will be reused.\n  " + "\n  ".join(failed_points)
    )

# %% [markdown]
# <a id="3-cost-sensitivity-analysis"></a>
#
# ## 3. 成本敏感性分析
#
# 本节**只读取数据**：查询登记表中的成本敏感性结果并计算盈亏平衡水平。
#
# 最值得带走的是**盈亏平衡成本**，即夏普穿过零点的费率。它说明策略对执行质量的要求，比只报某个假设下的利润更可比较。下面在网格点之间插值并打印。不事先预告某个范围，因为把预测写在计算旁边，容易让读者误以为计算已经证实了预测。
#
# 此外还要读曲线的两个形状特征。零成本端往下掉得多陡，反映交易前的毛表现究竟有多少可以转化为净表现；若成本只到 1 个基点就让夏普减半，原本可用的优势就不大。若曲线有一段平坦，该区间内成交质量改变也不会改变结论，这也是横轴上即使成本假设有误但影响不大的区域。
#
# 网格为 `backtest.sweep.cost_grid_bps`，每一交易侧 0 至 50 个基点。正式参照却不是一个基点数字：本登记表中每条基准阶段记录采用 `commission.model = "per_share"`，每股 0.0035 美元；旁边的 `rate` 属于当前并未启用的百分比模型。`cost_sensitivity` 只返回本笔记本按百分比模型重新运行的各行，因此才能把它们放在同一条成本轴上比较。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %% [markdown]
# **曲线仅使用本次刚登记的各行。** 若不限定范围，`cost_sensitivity()` 返回该阶段历来保存的每一行，包括早先选中的配置、被取代的批次，以及第 4 节有意登记的完整投资范围结果。把它们混在一幅图，就会为每个配置器画出一条同时穿过多项策略的线，实际上不对应任何策略的夏普成本关系。`backtest_explorer.cost_sensitivity` 自身的文档字符串曾点名本案例必须限制范围，而旧实现恰恰没有做。

# %%
if not swept_hashes:
    # 此时回退到无范围查询会两头落空：上面根本没有登记结果、本来无曲线可画的那些运行，反而又“出现”一条混入所有历史批次的曲线。空表如实说明本次扫描没有产生结果。
    # 显示文字：上面的扫描没有登记成本结果，本次运行无曲线可画。
    print("The sweep above registered no cost rows, so there is no curve for this run to plot.")
    cost_df = pl.DataFrame()
else:
    cost_df = explorer.cost_sensitivity(backtest_hashes=swept_hashes)

if not cost_df.is_empty():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    for alloc in cost_df["allocator"].unique().sort().to_list():
        subset = cost_df.filter(pl.col("allocator") == alloc).sort("cost_bps")
        ax.plot(subset["cost_bps"].to_list(), subset["sharpe"].to_list(), marker="o", label=alloc)

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    # 显示文字：总成本（每一交易侧的基点数）
    ax.set_xlabel("Total Cost (bps per leg)")
    # 显示文字：净夏普比率
    ax.set_ylabel("Net Sharpe Ratio")
    # 显示文字：交易成本导致的夏普衰减
    ax.set_title("Sharpe Decay Under Transaction Costs")
    ax.legend()
    # `utils/style` 与 `matplotlibrc` 都设置了 `figure.constrained_layout.use`，因此 `tight_layout()` 会与现有布局引擎冲突并报警。`fig.show()` 也会警告非交互画布无法展示，且不会发布替代文本。实测每幅图产生两条 UserWarning。本案例已进入 `done` 的六本笔记本采用 `show_with_alt`，都没有使用另外两种调用。
    # 显示文字：折线图显示净夏普与交易成本的关系。横轴为每一交易侧的总成本（基点），纵轴为净夏普比率。每个配置器画一条带圆点的线并在图例命名，表示成本升高时夏普如何变化。两条水平参照线分别标记零夏普（虚线）与 0.5（点线），可读出各曲线越过对应水平时的成本。
    show_with_alt(
        fig,
        "Line chart of net Sharpe against transaction cost. The horizontal axis is total "
        "cost in basis points per leg and the vertical axis is net Sharpe ratio. One line "
        "with circular markers per allocator, named in the legend, tracing that allocator's "
        "Sharpe as cost rises. Two horizontal reference lines mark zero Sharpe (dashed) and "
        "0.5 (dotted), so the cost at which a line crosses each can be read off.",
    )
else:
    # 显示文字：登记表中没有成本敏感性数据
    print("No cost sensitivity data in registry")

# %%
# 在夹住零点的两个网格点之间插值得到盈亏平衡成本。网格较粗（0、1、2、3、5、7、10、15、20、30、50），所以同时报告交点估计和值所在的区间。若需要更紧的区间，应增加网格点，单纯多显示几位小数无济于事。
if not cost_df.is_empty():
    # `cost_sensitivity` 返回 cost_bps、sharpe、max_drawdown 和 allocator，不含身份标识。因此仅当每个 (allocator, cost_bps) 点只由一个配置提供时，画出的才是一条真正可读的曲线。本案例 `top_n_predictions.cost_sensitivity` 为 1，条件成立；若增至 1 以上，共用一个配置器的两个入选配置会被并入同一条线，对它们插值将无法描述任何一者。这里显式核查，因为碰撞在图上看不出来。
    _dupes = (
        cost_df.group_by(["allocator", "cost_bps"])
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") > 1)
        .sort("n", descending=True)
    )
    if not _dupes.is_empty():
        msg = (
            f"{_dupes.height} (allocator, cost) point(s) carry more than one backtest, so "
            "these curves pool configurations that share an allocator and no breakeven "
            f"read off them belongs to a single strategy. Worst: {_dupes.row(0)}. Scope "
            "the cost sweep to one configuration, or extend `cost_sensitivity` to return "
            "the identity so the curves can be split by it."
        )
        raise RuntimeError(msg)

    _breakeven_rows = []
    for _alloc in cost_df["allocator"].unique().sort().to_list():
        _curve = cost_df.filter(pl.col("allocator") == _alloc).sort("cost_bps")
        _x = _curve["cost_bps"].to_list()
        _y = _curve["sharpe"].to_list()
        if not _y or _y[0] <= 0:
            _breakeven_rows.append(
                {
                    "allocator": _alloc,
                    "breakeven_bps": "at or below the lowest grid point",
                    "bracket": f"<= {_x[0]:g}" if _x else "n/a",
                }
            )
            continue
        _cross = next((i for i in range(1, len(_y)) if _y[i] <= 0), None)
        if _cross is None:
            _breakeven_rows.append(
                {"allocator": _alloc, "breakeven_bps": "above the grid", "bracket": f"> {_x[-1]:g}"}
            )
            continue
        _x0, _x1, _y0, _y1 = _x[_cross - 1], _x[_cross], _y[_cross - 1], _y[_cross]
        _be = _x0 + (_x1 - _x0) * (_y0 / (_y0 - _y1)) if _y0 != _y1 else _x1
        _breakeven_rows.append(
            {"allocator": _alloc, "breakeven_bps": f"{_be:.2f}", "bracket": f"{_x0:g}-{_x1:g}"}
        )
    # 显示文字：每一交易侧的盈亏平衡成本（夏普穿过零点）：
    print("Breakeven cost per leg (Sharpe crosses zero):")
    print(pl.DataFrame(_breakeven_rows))

# %% [markdown]
# <a id="4-full-universe-vs-the-cost-feasible-screen"></a>
#
# ## 4. 完整投资范围与成本可行性筛选
#
# 第一种调节手段是选择交易哪些股票。一笔交易跨越买卖价差的成本是价差的一半，这项成本因股票而异。同一策略交易流动性最差的股票时，每笔成本是交易流动性最好的股票时的数倍。成本可行性筛选只保留交易成本最低的股票，并为每个数据划分预先固定名单，以免筛选使用评估窗口内的信息。
#
# 本节直接从登记表读取两个投资范围中等权 top-k 策略分支的回测结果，并列比较策略表现和交易笔数，无须另做回测。这里选用等权分支，是因为重点展示的持仓槽位设计只在筛选后的投资范围中有记录，而衡量筛选效果需要两边都有可供比较的结果。各投资范围包含哪些策略分支，由 `config/setup.yaml` 中的 `baseline_schemes` 和 `reference_schemes` 决定。
#
# 策略表现和交易笔数需要一起报告。筛选改变了可持有的股票范围，因而既会改变按排名调仓所产生的交易笔数，也会改变每笔交易的成本。仅凭策略表现无法区分这两种影响。

# %%
# 读取等权分支而非槽位设计，并逐对匹配。
#
# 哪个投资范围中实际存在哪些分支由 `config/setup.yaml` 决定：`baseline_schemes` 在 `baseline_universe: cost_feasible` 上对第一轮的每个预测运行 ew_top5/10/20，`reference_schemes` 则只对第二轮预测在 `reference_universe: full` 上运行相同三个分支。本节以前查询的槽位设计仅在筛选范围上登记，所以旧查询只返回一行，下方派生结果也被跳过。正文讲双侧比较，表格却只有一侧。
#
# 按分支逐一匹配，因为两侧涵盖的预测不一样：筛选范围包含第一轮所有预测，完整范围只有通过第二轮的成员。若两侧都在自身总体上取平均，就会拿 510 项回测与 10 项回测比较，将差异归因于筛选，而其中大部分其实来自两个总体原有的差异。
#
# 匹配键是移除 `universe_filter` 后的完整信号规格，不能只用 `(prediction_hash, top_k)`。那两个字段不能唯一确定分支：第二轮在筛选范围上同时按 `long_short: true` 以及另一种 `long_only` 变体登记 `equal_weight_top_k`，而完整范围的参照只有多空版本。只按预测与持仓集中度连接，就会使一条完整范围记录配对两条筛选记录，所得差值将筛选与交易方向的变化混为一谈。信号字典中的项目先排序再作键，匹配就不会受 SQLite 序列化字段顺序影响。
#
# 进一步限制为不含配置器的分支，因为信号阶段有两类行，此处只需要一类。`15_portfolio_management` 将 `equal_weight` 作为三个配置器之一进行评估；对 top-k 篮子做等权配置与信号分支选择了相同对象，所以这些网格点按 `stage: signal` 登记，不会另写资产配置行。它们并非第 16 章各行的副本。2026-09-14 实测全部 18 个碰撞对，双方的 `num_trades` 相同，夏普却不同：完整范围内 ew_top5 在第 16 章为 -4.007，第 17 章为 -4.056；ew_top10 分别为 -8.821 与 -8.893，ew_top20 分别为 -12.667 与 -12.754。进出场相同，仓位权重却有别。配置行是一项真实且独立的回测，正确做法是把它留给产生它的资产配置阶段，而非合并两行或从中任选一行。
#
# 若不施加这一限制，下方连接就不是一对一，随后的断言会失败。这个问题正是这样发现的。
conn = sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db"))
_arms = pl.read_database(
    """
    SELECT
        COALESCE(json_extract(br.spec_json, '$.strategy.signal.universe_filter'),
                 'full')                                                  AS universe,
        br.prediction_hash                                                AS prediction_hash,
        tr.family                                                         AS family,
        json_extract(br.spec_json, '$.strategy.signal')                   AS signal_json,
        bm.sharpe                                                         AS sharpe,
        bm.num_trades                                                     AS num_trades
    FROM backtest_runs br
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON tr.training_hash = ps.training_hash
    WHERE br.stage = 'signal' AND ps.split = 'validation'
      AND json_extract(br.spec_json, '$.strategy.signal.method') = 'equal_weight_top_k'
      AND json_extract(br.spec_json, '$.strategy.allocation.method') IS NULL
      AND bm.sharpe IS NOT NULL
    """,
    connection=conn,
    schema_overrides={"sharpe": pl.Float64, "num_trades": pl.Float64},
)
conn.close()


def _arm_key(signal_json: str) -> str:
    # 中文说明
    # 提取回测实际运行的策略分支，并移除投资范围字段。
    """The arm a backtest ran, with the universe taken out of it."""
    signal = json.loads(signal_json)
    signal.pop("universe_filter", None)
    return json.dumps(signal, sort_keys=True)


_arms = _arms.with_columns(
    pl.col("signal_json").map_elements(_arm_key, return_dtype=pl.String).alias("arm"),
)


def _pairs_on_both(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 该数据框在完整范围和筛选范围上分别包含的（预测，分支）组合。
    """The (prediction, arm) pairs this frame carries on the full universe and on the screen."""
    return (
        frame.filter(pl.col("universe") == "full")
        .select("prediction_hash", "arm")
        .join(
            frame.filter(pl.col("universe") == "cost_feasible").select("prediction_hash", "arm"),
            on=["prediction_hash", "arm"],
            how="inner",
        )
    )


# 本节讨论的是筛选效果，不局限于某个模型族。选哪个族只是决定发布哪项对照，不决定对照是否有效。优先请求 gbm，是因为每次渲染若换一个模型族，说明下面的数字也会改变。这是偏好，不应在上方查询里用 `tr.family = 'gbm'` 将它写成硬性要求。若一次运行根本未拟合 gbm（拉取请求的测试夹具只在每周层级运行 06_linear 和 07_gbm，普通运行会跳过），硬性要求会导致查询无匹配，下文还会误称扫描尚未到第二轮。实际上只是这个模型族不存在。只要某模型族在两种投资范围上有相同的（预测，分支），它就能回答同一个问题。
_candidate_families = ["gbm"] + sorted(set(_arms["family"].unique()) - {"gbm"})
_family = next(
    (
        f
        for f in _candidate_families
        if not _pairs_on_both(_arms.filter(pl.col("family") == f)).is_empty()
    ),
    "gbm",
)
_arms = _arms.filter(pl.col("family") == _family)
# 显示文字：第 4 节在两种投资范围间比较 `{_family}` 模型族
print(f"Section 4 compares the {_family} family across the two universes")

_full = _arms.filter(pl.col("universe") == "full").select(
    "prediction_hash", "arm", "sharpe", "num_trades"
)
_screened = _arms.filter(pl.col("universe") == "cost_feasible").select(
    "prediction_hash", "arm", "sharpe", "num_trades"
)
# 按登记表的标识设计，每个（预测，分支，投资范围）只能有一项回测。这里用断言核实，因为一条重复记录就会让下文某个预测被赋予双倍权重，而且不会报错。
for _side_name, _side in (("full", _full), ("cost_feasible", _screened)):
    _dupes = _side.group_by("prediction_hash", "arm").len().filter(pl.col("len") > 1)
    if not _dupes.is_empty():
        msg = (
            f"{_dupes.height} (prediction, arm) pairs appear more than once on the "
            f"{_side_name} universe, so the match would not be one to one"
        )
        raise RuntimeError(msg)

_matched = _full.join(_screened, on=["prediction_hash", "arm"], how="inner", suffix="_screened")
screen_compare = (
    pl.concat(
        [
            _matched.select(
                pl.lit("full").alias("universe"),
                pl.col("sharpe"),
                pl.col("num_trades"),
            ),
            _matched.select(
                pl.lit("cost_feasible").alias("universe"),
                pl.col("sharpe_screened").alias("sharpe"),
                pl.col("num_trades_screened").alias("num_trades"),
            ),
        ]
    )
    .group_by("universe")
    .agg(
        n_arms=pl.len(),
        avg_sharpe=pl.col("sharpe").mean().round(3),
        min_sharpe=pl.col("sharpe").min().round(3),
        max_sharpe=pl.col("sharpe").max().round(3),
        avg_trades=pl.col("num_trades").mean().round(0),
    )
    .sort("universe", descending=True)
)
# 显示文字：两种投资范围均登记了 `{_matched.height}` 个（预测，分支）组合
print(f"{_matched.height} (prediction, arm) pairs registered on both universes")
print(screen_compare)

# %%
# 本节的结论涉及两个投资范围之差，只有一侧时根本无法比较，不能简单跳过派生差值。原来的查询恰好留下过一张只有一行的表，旁边的说明却还描述双侧对照，拒绝继续正是为防止这种情况。
_universes = set(screen_compare["universe"].to_list())
if _universes != {"full", "cost_feasible"}:
    msg = (
        "section 4 compares one arm across two universes and the matched set offers "
        f"{sorted(_universes) or 'none'}. It reads stage='signal', split='validation', "
        f"family={_family!r} (chosen from {_candidate_families}), "
        "signal.method='equal_weight_top_k', and needs the same (prediction, arm) pair "
        "registered on both the full universe and cost_feasible. `baseline_schemes` and "
        "`reference_schemes` in config/setup.yaml decide that; they currently agree on "
        "ew_top5/10/20, so an empty match means the sweep did not reach pass 2."
    )
    raise RuntimeError(msg)

full_row = screen_compare.filter(pl.col("universe") == "full")
screened_row = screen_compare.filter(pl.col("universe") == "cost_feasible")
d_sharpe = screened_row["avg_sharpe"][0] - full_row["avg_sharpe"][0]
# 用筛选后交易笔数除以完整范围交易笔数，可以直接从比值读方向：大于 1 表示筛选后交易更多。过去用相反的比值，措辞容易无论交易数升降都读成“减少”。
trade_ratio = screened_row["avg_trades"][0] / max(full_row["avg_trades"][0], 1)
# 显示文字：筛选使平均夏普变化 `{d_sharpe:+.2f}`（从 `{full_row['avg_sharpe'][0]:+.2f}` 到 `{screened_row['avg_sharpe'][0]:+.2f}`），交易笔数变为原来的 `{trade_ratio:.2f}` 倍（从 `{full_row['avg_trades'][0]:.0f}` 到 `{screened_row['avg_trades'][0]:.0f}`）。
print(
    f"Screen moves avg Sharpe by {d_sharpe:+.2f} "
    f"({full_row['avg_sharpe'][0]:+.2f} to {screened_row['avg_sharpe'][0]:+.2f}) "
    f"and multiplies trades by {trade_ratio:.2f} "
    f"({full_row['avg_trades'][0]:.0f} to {screened_row['avg_trades'][0]:.0f})."
)

# %% [markdown]
# <a id="reading-the-screens-effect"></a>
#
# ### 解读筛选效果
#
# 两边使用相同的策略分支、模型族、验证窗口与预测，唯一的差异是可交易股票范围。因此，两行之差反映筛选造成的变化，而非模型改变。
#
# 夏普之差与交易笔数之比要一起看。筛选改变可以持有哪些股票，因而既改变排序引发多少交易，也改变每笔费用；只看夏普差，无法分开这两种影响。上面输出的一行从表格实时计算两者。用文字手写谁高谁低，会随下一次重建而过期，计算生成则不会。

# %% [markdown]
# <a id="5-cadence--per-share-cost-analysis"></a>
#
# ## 5. 再平衡频率与每股成本联合分析
#
# 上方按基点扫描时，固定每 15 分钟再平衡一次。成本与优势的比值既依赖于策略交易多频繁，也依赖于每笔成本；改变再平衡频率就是改变前一项。
#
# `resolve_decision_schedule` 在该标签受评分的时段 10:31 至 15:43 内，用时钟对齐各个频率。实测每天的决策时点数如下：每五分钟 62 次，每十五分钟 20 次，每三十分钟 10 次，每六十分钟 5 次。若使用完整的 9:30 至 16:00 交易时段，则会是 78、26、13 和 7 次。实际评分窗口两端都较短，因为开头要给特征回看留数据，末尾要给十五分钟远期标签留数据。延长持有，使固定的单笔成本可以由更大的每期预期收益分摊。
#
# 本节扫描**再平衡频率 × 每股价差**，这是本案例最重要的图表。选用**每股成本模型**，因为股票的执行成本（半个买卖价差加佣金）可用每股美元金额表示，不用名义本金的基点比例表示：
#
# 成本轴以美分/股表示。一只股价约一百美元的股票，每股一美分接近名义金额的一个基点。因此，该轴从低端的直接市场接入成交质量，经过大盘股通常的有效价差，一直到高端的零售成交质量。以美分而不是基点标注，更便于在股价不同的股票间比较每股费用。
#
# **成本轴表示什么。** 网格值 `cost_ps` 表示每股往返总成本，平均分配给引擎的佣金和滑点字段，使全部成本能沿一维变化。信号与配置笔记本则设定固定的每股佣金，再加上从流动性画像中测得的各资产半价差。这两项是不同尺度上的两个量。此处使用单轴，是为了在同一图中看清频率与成本的交互；它是在简化成本结构下比较各频率，不是复现产生正式登记结果所用的成本模型。

# %%
from case_studies.utils.backtest_runner import normalize_prediction_columns
from case_studies.utils.registry import read_predictions

# 按夏普排序的引擎基准阶段最佳预测
db_path = CASE_DIR / "run_log" / "registry.db"
conn = sqlite3.connect(str(db_path))
cur = conn.cursor()
# 投资范围筛选与第 1 节对候选配置池的限定相同。这里必须重复应用，因为这条查询会自行选择一行。若不限定，作为本笔记本主要发表结果的频率图就会采用夏普最高的那一行信号，可能是 `setup.yaml` 明确排除在正式候选之外的全范围变体，只要它碰巧领先就会误入。
cur.execute(
    """
SELECT br.prediction_hash, tr.family, tr.config_name, bm.sharpe
FROM backtest_runs br
JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
JOIN training_runs tr ON ps.training_hash = tr.training_hash
WHERE br.stage = 'signal'
AND json_extract(br.spec_json, '$.strategy.rebalance.mode') = 'engine'
AND tr.family != 'deep_learning'
AND (? IS NULL OR json_extract(br.spec_json, '$.strategy.signal.universe_filter') = ?)
ORDER BY bm.sharpe DESC
LIMIT 1
""",
    (CANONICAL_UNIVERSE, CANONICAL_UNIVERSE),
)
_row = cur.fetchone()
conn.close()

if _row is None:
    # 显示文字：`{CANONICAL_UNIVERSE or 'full'}` 投资范围内没有基准阶段引擎回测，跳过频率扫描。
    print(
        f"No baseline-stage engine backtest on the {CANONICAL_UNIVERSE or 'full'} universe. "
        "Skipping cadence sweep."
    )
    best_pred_hash = None
else:
    best_pred_hash = _row[0]
    best_source = f"{_row[1]}/{_row[2]}"
    # 显示文字：频率扫描所用预测：`{best_source}`（引擎夏普=`{_row[3]:.3f}`）
    print(f"Cadence sweep prediction: {best_source} (engine Sharpe={_row[3]:.3f})")

if best_pred_hash is not None:
    predictions_raw = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, best_pred_hash))

    # 默认频率下，将分钟预测抽稀到 15 分钟
    predictions_15m = predictions_raw.filter(
        (pl.col("timestamp").dt.minute() % 15 == 0) & (pl.col("timestamp").dt.second() == 0)
    )
    # 保留分钟级数据，供后续对更低频率进行向后就近匹配
    predictions_minute = predictions_raw
    # 显示文字：预测数：`{len(predictions_raw):,}`（分钟），`{len(predictions_15m):,}`（15 分钟）
    print(f"  Predictions: {len(predictions_raw):,} (minute), {len(predictions_15m):,} (15m)")
else:
    predictions_raw = predictions_15m = predictions_minute = None

# %% [markdown]
# <a id="aligning-predictions-to-target-bar-frequency"></a>
#
# ### 将预测对齐到目标行情柱频率
#
# 预测的频率为每分钟一次。按小时再平衡时，通过 asof 连接，为每根价格柱选取在该柱时间戳当时或之前的**最新可用预测**。这符合实际操作：到达再平衡时点时，组合管理人使用最近一次信号。
#
# 向后 asof 连接只有在某只证券的预测序列开始*之前*才会产生空值，因此删除空值只会裁掉开头。预测序列*结束*后，直至面板末尾，每根后续行情柱都会沿用最后一个得分。再平衡频率越低，这类匹配在结果中的占比就越大。在本登记表的 `fwd_dir_15m` 预测中，113 只证券有十一只在样本中途停止提供预测，其中十只同时止于 2020-12-18 的交叉验证折边界，`UAL` 则只提供了一个交易日的预测。在间隔最长的一次匹配中，行情柱沿用的是 252 个交易日前的预测，间隔相当于整个面板的时间跨度。在 30 分钟频率下，303,641 行对齐结果中有 19,667 行所用的预测已超过一个交易日；在四小时频率下，55,355 行中有 3,593 行如此。
#
# 因此，需要为预测的使用期限设定上限，并按交易日计算。隔夜或跨周末沿用预测是合理的，按分钟计算却可能相隔 5,600 分钟；对于已退出投资范围的证券，即使按*交易日*计算，其预测也可能已经过时数月。在同一组预测上实测，预测年龄为 0 或 1 个交易日的匹配覆盖了所有一直留在投资范围内的证券。所有年龄超过这一范围的行都来自十二只中途退出或预测数据有缺口的证券。`MAX_PREDICTION_AGE_SESSIONS` 规定这一上限，程序会统计并打印因此删除的行数。如果对齐时悄无声息地丢掉一只证券，数据缺失仍会无人察觉，这正是设置上限要解决的问题。

# %% [markdown]
# 扫描的再平衡频率来自 `setup.yaml` 中的 `backtest.sweep.cadence_sweep`，频率标记也从这些名称推导，因此扫描与配置始终一致。遇到不认识的频率就终止执行；若默默跳过，热力图会留下一块缺口，被误以为是没有任何可行成本水平的区域。

# %%
CADENCES = get_cadence_sweep(CASE_STUDY_ID)
_CADENCE_TO_FREQ = {
    "15_minute": "15m",
    "30_minute": "30m",
    "1_hour": "1h",
    "2_hour": "2h",
    "4_hour": "4h",
    "daily_close": "1d",
}
_unknown_cadences = [c for c in CADENCES if c not in _CADENCE_TO_FREQ]
if _unknown_cadences:
    raise ValueError(
        f"cadence_sweep contains unknown cadence(s) {_unknown_cadences!r}; "
        f"valid tokens: {sorted(_CADENCE_TO_FREQ)}"
    )
CADENCE_LABELS = {c: _CADENCE_TO_FREQ[c] for c in CADENCES}
FREQ_MAP = dict(CADENCE_LABELS)

# 每股成本网格：按美元/股表示的半价差加佣金。唯一依据是 setup.yaml 中的 ``backtest.sweep.cost_grid_half_spread_usd``；各标签从网格生成，确保始终对应实际取值。
COST_PER_SHARE_GRID = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
COST_LABELS = [f"{v * 100:g}¢" for v in COST_PER_SHARE_GRID]

cadence_results = []


# 最多回看一个交易日，因此一根行情柱只能采用当天或上一交易日的预测。后者可发生在隔夜或跨周末时，不能再向前沿用。
MAX_PREDICTION_AGE_SESSIONS = 1


def align_predictions_to_bars(
    preds: pl.DataFrame,
    bar_timestamps: pl.Series,
    *,
    max_age_sessions: int = MAX_PREDICTION_AGE_SESSIONS,
    label: str = "",
) -> pl.DataFrame:
    # 中文说明
    # 将分钟预测对齐至更低频行情柱，拒绝超出年龄上限的匹配。
    #
    # 交易日取自预测面板本身的日期，因此按交易日而非日历时长计数。周五预测匹配周一行情柱，年龄是一个交易日，而不是三个日历日。
    #
    # 返回对齐后的数据框；若年龄上限删掉了行，也返回需要随它传给 `backtest_hash` 的声明。没有第二个值，这项修复对登记表将不可见。仅在对齐结果中过滤不会改变 `prediction_hash` 或策略规格，有限制与无限制的运行便会得到相同哈希，后运行者会直接拿到先运行者的结果。这与过去按 MAX_SYMBOLS 截断价格面板的问题相同。
    """Align minute predictions to coarser bars, refusing a match older than the bound.

    Sessions come from the prediction panel's own dates, so the bound counts trading days
    rather than calendar time: a Friday prediction matched to a Monday bar is one session
    old, not three days.

    Returns the aligned frame and, when the bound removed rows, the declaration that has to
    reach `backtest_hash` with them. Without that second value the fix would be invisible to
    the registry: `prediction_hash` and the strategy spec are unchanged by a filter on the
    aligned frame, so a bounded run and an unbounded one hash alike and the later one is
    served the earlier one's result - the shape a MAX_SYMBOLS cut of the price panel had.
    """
    bar_df = pl.DataFrame({"timestamp": bar_timestamps}).unique().sort("timestamp")
    sessions = preds.select(
        pl.col("timestamp").dt.date().unique().sort().alias("session")
    ).with_row_index("session_index")
    symbols = preds["symbol"].unique().sort().to_list()

    aligned = []
    for sym in symbols:
        sym_preds = preds.filter(pl.col("symbol") == sym).sort("timestamp")
        sym_bars = bar_df.with_columns(pl.lit(sym).alias("symbol"))
        joined = sym_bars.join_asof(
            sym_preds.drop("symbol").with_columns(pl.col("timestamp").alias("prediction_ts")),
            on="timestamp",
            strategy="backward",
        )
        aligned.append(joined.drop_nulls("y_score"))

    if not aligned:
        return pl.DataFrame(), None

    matched = pl.concat(aligned)
    dated = (
        matched.with_columns(pl.col("timestamp").dt.date().alias("session"))
        .join(sessions, on="session", how="left")
        .drop("session")
        .with_columns(pl.col("prediction_ts").dt.date().alias("session"))
        .join(sessions, on="session", how="left", suffix="_prediction")
        .drop("session")
        .with_columns(
            (pl.col("session_index") - pl.col("session_index_prediction")).alias("age_sessions")
        )
    )
    fresh = dated.filter(pl.col("age_sessions") <= max_age_sessions)
    stale = dated.filter(pl.col("age_sessions") > max_age_sessions)
    # 每种频率都打印，即使没有删掉任何行。如果只在出问题时打印，正常时就与函数根本未运行无法区分，而这类静默正是年龄上限要防的缺陷。
    summary = (
        f"  {label or 'alignment'}: match age {dated['age_sessions'].median():.0f} session(s) "
        f"median, {dated['age_sessions'].max()} max, bound {max_age_sessions}"
    )
    declaration = None
    if stale.height:
        names = sorted(stale["symbol"].unique().to_list())
        summary += (
            f" - dropped {stale.height:,} of {dated.height:,} on "
            f"{len(names)} of {dated['symbol'].n_unique()} symbols "
            f"({', '.join(names[:6])}{' ...' if len(names) > 6 else ''})"
        )
        # 只有实际上删除了数据时才作声明。若这种频率下限制没有任何影响，就继续生成与引入上限前相同的规格，保持已有登记标识。
        declaration = prediction_age_declaration(
            max_age_sessions=max_age_sessions,
            dropped=stale.height,
            kept=fresh.height,
            symbols_dropped=len(names),
        )
    else:
        summary += " - nothing dropped"
    print(summary)
    aligned = fresh.drop(
        "session_index", "session_index_prediction", "age_sessions", "prediction_ts"
    )
    return aligned, declaration


# %% [markdown]
# <a id="run-one-cadence--cost-backtest"></a>
#
# ### 运行一项频率与成本组合的回测
#
# 辅助函数构造每股成本规格，执行单个频率的回测。结果追加至 `cadence_results`，用于下方热力图。


# %%
def run_cadence_cost_backtest(
    cadence, cadence_label, cost_ps, cadence_prices, aligned_preds, state, prediction_age=None
):
    # 中文说明
    # 对一个再平衡频率与成本组合执行回测并记录结果。
    """Run one cadence × cost backtest and record results."""
    state["n_done"] += 1
    n_done = state["n_done"]

    spec = build_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        prices=cadence_prices,
        prediction_hash=best_pred_hash,
        initial_cash=bt_config.initial_cash,
        chapter="ch18",
        label=LABEL,
        # `MAX_SYMBOLS` 缩小了 `cadence_prices`，但在规格尚未明确声明之前，这种缩减不会反映在 `backtest_hash` 中。使用同一组预测，缩减运行和全量运行的哈希相同。现在根据当前规格所用的面板构造范围声明，也就是下方传给 `run_backtest` 的同一面板。全量运行无须声明，哈希保持原样。
        traded_universe=(traded_universe_declaration(cadence_prices) if MAX_SYMBOLS else None),
        # 该信息随规格传递，与投资范围相同：它改变本次运行用于计算的输入，而 `prediction_hash` 本身看不到这个变化。
        prediction_age=prediction_age,
        # 投资范围必须跟随规格，而不仅用于上方查询。未写入范围的记录会被所有下游读者视作全范围，包括第 4 节的全范围对照查询以及 `derived_tables_off_canonical_universe`；这样不同频率的行就会错误归入本不应参与的比较。
        signal={
            "method": "equal_weight_top_k",
            "top_k": 20,
            "long_short": bt_config.long_short,
            **({} if CANONICAL_UNIVERSE is None else {"universe_filter": CANONICAL_UNIVERSE}),
        },
    )
    spec["strategy"]["rebalance"]["cadence"] = cadence
    spec["backtest_config"]["metadata"]["cadence"] = cadence

    if cost_ps > 0:
        spec["backtest_config"]["commission"]["model"] = "per_share"
        spec["backtest_config"]["commission"]["per_share"] = cost_ps / 2
        spec["backtest_config"]["commission"]["rate"] = 0.0
        spec["backtest_config"]["slippage"]["model"] = "fixed"
        spec["backtest_config"]["slippage"]["fixed"] = cost_ps / 2
        spec["backtest_config"]["slippage"]["rate"] = 0.0
    else:
        set_backtest_costs_bps(spec, commission_bps=0.0, slippage_bps=0.0)

    spec["cadence_sweep"] = True

    try:
        result = run_backtest(
            CASE_STUDY_ID,
            best_pred_hash,
            spec,
            prices=cadence_prices,
            predictions=aligned_preds,
            label=LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        sharpe = result.metrics.get("sharpe", 0)
        n_trades = result.metrics.get("num_trades", 0)

        cadence_results.append(
            {
                "cadence": cadence_label,
                "cost_per_share": cost_ps,
                "cost_label": COST_LABELS[COST_PER_SHARE_GRID.index(cost_ps)],
                "sharpe": sharpe,
                "num_trades": n_trades,
                "cagr": result.metrics.get("cagr", 0),
                "max_drawdown": result.metrics.get("max_drawdown", 0),
            }
        )
        # 显示文字：[`{n_done}`/`{state['n_total']}`] `{cadence_label}`，`{cost_ps * 100:.1f}` 美分/股：夏普=`{sharpe:.3f}`，交易数=`{n_trades:,}`
        print(
            f"  [{n_done}/{state['n_total']}] {cadence_label} @ {cost_ps * 100:.1f}¢/sh: "
            f"Sharpe={sharpe:.3f}, trades={n_trades:,}"
        )
    except Exception as e:
        # 显示文字：[`{n_done}`/`{state['n_total']}`] `{cadence_label}`，`{cost_ps * 100:.1f}` 美分/股：失败，`{e}`
        print(
            f"  [{n_done}/{state['n_total']}] {cadence_label} @ {cost_ps * 100:.1f}¢/sh: FAILED — {e}"
        )


# %%
sweep_state = {
    "n_total": len(CADENCES) * len(COST_PER_SHARE_GRID) if best_pred_hash else 0,
    "n_done": 0,
}
t0 = time.time()

for cadence in CADENCES if best_pred_hash else []:
    freq = FREQ_MAP[cadence]
    cadence_label = CADENCE_LABELS[cadence]

    cadence_prices = load_backtest_prices_for(
        CASE_STUDY_ID,
        LABEL,
        split="validation",
        frequency=freq,
        max_symbols=MAX_SYMBOLS,
    )
    bar_ts = cadence_prices["timestamp"].unique().sort()

    if freq == "15m":
        # 15 分钟的频率就是预测网格本身，所以不做 asof 匹配，也没有需要限制的预测年龄。
        aligned_preds, prediction_age = predictions_15m, None
    else:
        aligned_preds, prediction_age = align_predictions_to_bars(
            predictions_minute, bar_ts, label=cadence_label
        )
    if aligned_preds.is_empty():
        # 显示文字：`{cadence_label}`：没有对齐的预测，跳过
        print(f"  {cadence_label}: no aligned predictions — skipping")
        continue

    # 显示文字：`{cadence_label}` 频率：`{len(bar_ts)}` 根行情柱，`{len(aligned_preds)}` 个对齐的预测
    print(
        f"\n--- {cadence_label} cadence: {len(bar_ts)} bars, {len(aligned_preds)} aligned predictions ---"
    )
    for cost_ps in COST_PER_SHARE_GRID:
        run_cadence_cost_backtest(
            cadence,
            cadence_label,
            cost_ps,
            cadence_prices,
            aligned_preds,
            sweep_state,
            prediction_age=prediction_age,
        )

# %%
elapsed_cadence = time.time() - t0
# 显示文字：频率扫描：`{sweep_state['n_done']}` 项回测，耗时 `{elapsed_cadence:.0f}` 秒
print(f"Cadence sweep: {sweep_state['n_done']} backtests in {elapsed_cadence:.0f}s")

# %% [markdown]
# <a id="cadence--cost-heatmap"></a>
#
# ### 再平衡频率 × 成本热力图
#
# 最主要的发现是：同一信号在每 15 分钟再平衡时没有交易价值，但改为每小时再平衡并具备机构级执行质量（有效价差 $\leq$ 2 美分/股）时变得可行。表中列出每个频率与成本组合的夏普比率。

# %%
import matplotlib.pyplot as plt
import numpy as np

cadence_df = pl.DataFrame(cadence_results) if cadence_results else pl.DataFrame()

if not cadence_df.is_empty():
    pivot = cadence_df.pivot(on="cost_label", index="cadence", values="sharpe")
    cadence_order = ["15m", "30m", "1h", "4h"]
    cadences_present = [c for c in cadence_order if c in pivot["cadence"].to_list()]
    costs_present = [c for c in COST_LABELS if c in pivot.columns]

    matrix = np.zeros((len(cadences_present), len(costs_present)))
    for i, cad in enumerate(cadences_present):
        row = pivot.filter(pl.col("cadence") == cad)
        for j, cost_col in enumerate(costs_present):
            if cost_col in row.columns:
                val = row[cost_col][0]
                matrix[i, j] = val if val is not None else np.nan

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)
    ax.set_xticks(range(len(costs_present)))
    ax.set_xticklabels(costs_present)
    ax.set_yticks(range(len(cadences_present)))
    ax.set_yticklabels(cadences_present)
    # 显示文字：有效价差（每股）
    ax.set_xlabel("Effective Spread (per share)")
    # 显示文字：再平衡频率
    ax.set_ylabel("Rebalancing Cadence")
    # 显示文字：夏普比率：再平衡频率 × 每股成本
    ax.set_title("Sharpe Ratio: Cadence × Per-Share Cost")

    for i in range(len(cadences_present)):
        for j in range(len(costs_present)):
            val = matrix[i, j]
            color = "white" if abs(val) > 1.0 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=11)

    # 显示文字：夏普比率
    fig.colorbar(im, ax=ax, label="Sharpe Ratio")
    # 显示文字：热力图将再平衡频率与每股有效价差交叉，行为频率、列为价差。每格显示保留两位小数的夏普比率，红黄绿色阶在 -2 和 +2 截断，红色最差，绿色最好；右侧色条使用相同尺度。数值本身就是图中数据，颜色只是重复编码，并无另藏的信息。
    show_with_alt(
        fig,
        "Heatmap of Sharpe over rebalancing cadence against per-share effective spread. "
        "Rows are cadences and columns are spreads, each cell holding one Sharpe printed to "
        "two decimals over a red-yellow-green colour scale clipped at -2 and +2, so red is "
        "the worst and green the best. A colour bar to the right carries the same scale. The "
        "cell values are the figure's data: the colour repeats them rather than adding "
        "anything a reader would otherwise miss.",
    )
else:
    # 显示文字：无再平衡频率扫描结果
    print("No cadence sweep results")

# %%
if not cadence_df.is_empty():
    # 显示文字：再平衡频率与成本汇总
    print("=== Cadence × Cost Summary ===")
    print(
        cadence_df.sort("cadence", "cost_per_share").select(
            "cadence", "cost_label", "sharpe", "num_trades"
        )
    )

# %% [markdown]
# <a id="trade-count-by-cadence"></a>
#
# ### 各再平衡频率下的交易笔数
#
# 降低再平衡频率会大幅减少交易笔数，这正是夏普改善的机制：交易越少，累积成本拖累越小。代价在于信号衰减，因为 15 分钟的预测在较长持有期下逐渐过时。在本数据集上，每小时一次最为合适，信号仍保有足够优势，可覆盖每股 1–2 美分的执行成本。

# %%
if not cadence_df.is_empty():
    zero_cost = cadence_df.filter(pl.col("cost_per_share") == 0.0)
    if not zero_cost.is_empty():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        cadences = zero_cost["cadence"].to_list()
        trades = zero_cost["num_trades"].to_list()
        sharpes = zero_cost["sharpe"].to_list()

        axes[0].barh(cadences, trades)
        # 显示文字：交易笔数
        axes[0].set_xlabel("Number of Trades")
        # 显示文字：各再平衡频率的交易笔数（零成本）
        axes[0].set_title("Trade Count by Cadence (Zero Cost)")

        axes[1].barh(cadences, sharpes)
        axes[1].axvline(0, color="gray", linestyle="--")
        # 显示文字：夏普比率
        axes[1].set_xlabel("Sharpe Ratio")
        # 显示文字：各再平衡频率的毛夏普
        axes[1].set_title("Gross Sharpe by Cadence")

        # 显示文字：两幅横向条形图并排，每一行在两图中对应同一再平衡频率。两图均假设交易成本为零。左图显示各频率下已平仓的交易笔数，右图显示相应的毛夏普比率，并在夏普比率为零处画有一条垂直虚线。横向对照同一行，就能同时看到按该频率再平衡产生了多少笔交易，以及扣除成本前的收益表现。
        show_with_alt(
            fig,
            "Two horizontal bar charts side by side, sharing one cadence per row. The left "
            "panel gives the number of trades each cadence closes and the right panel its "
            "gross Sharpe, both at zero assumed cost, with a dashed vertical line at zero "
            "Sharpe on the right. Reading a row across both panels is what the pair is for: "
            "it puts the trading a cadence provokes beside the return it earns before any "
            "cost is charged.",
        )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **成本按笔收取，因此交易频率决定成本会扣走多少收益。** 相对于多日收益微不足道的一笔费用，对十五分钟收益却可能有决定性影响。仅此差别就足以决定同一策略能否盈利。报告策略结果时若未注明成本假设，信息便不完整。
#
# 2. **缩小投资范围与降低再平衡频率是两种不同的手段。** 前者改变每笔交易的成本以及可按排名交易的股票范围，后者改变交易笔数。这里分别衡量两者，因为若同时改变两项条件，就无法判断结果改善应归因于哪一项。
#
# 3. **按可交易性筛选并不等于按信号筛选。** 只保留交易成本最低的股票，无须使用任何收益信息。每个数据划分的股票名单都预先固定，筛选时接触不到评估窗口的数据。因此，这是一项成本决策，不涉及根据收益表现选股。
#
# 4. **后续分析应沿用的数值是盈亏平衡成本。** 它说明策略需要达到怎样的执行质量，而非策略在某个成本假设下取得了多少利润。可以将这一要求与给定交易场所和订单规模实际达到的执行水平相对照。
#
# **已知局限**：再平衡频率扫描将成本均分到引擎的佣金和滑点两项设置中，以便沿一条以美元/股计量的成本轴进行扫描。生产成本模型采用固定的每股佣金，再加上为每项资产实测的半价差，两者是尺度不同的两个量。因此，这项扫描比较的是同一简化成本结构下不同再平衡频率的表现，并未复现生产成本模型。
