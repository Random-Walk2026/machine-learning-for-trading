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
# <a id="etf-rotation-from-a-predicted-ranking-to-a-traded-strategy"></a>
#
# # ETF 轮动：从预测排名到实际交易策略
#
# 截至 [`13_model_analysis`](13_model_analysis.ipynb)，我们衡量的都是模型对截面标的**排序**的能力。把排名转化为仓位后会发生什么，是另一个问题，本篇开始检验它。
#
# 秩相关表明排名靠前的基金通常跑赢靠后的基金。策略却必须选定持有多少只，在下次调仓前持续持有，还要支付进出成本。信息系数相同的两个模型，夏普比率可以相差很远，因为 IC 是在整个截面上衡量的，而取前 k 名的规则只持有排名最靠前的部分。因此，预测分数彼此如何分布，与它们和实际结果的相关性同样重要。
#
# **本篇回测整个已登记的候选总体。** 每个验证预测集与每个预设入场方案交叉组合，各按自身哈希登记。**这里不筛选优胜者。** 选择依据是验证期最佳回测夏普比率，须等扫描产生一组可供选择的结果后才进行。
#
# **学习目标**
#
# - 说明为什么要先用不含信息的信号检查回测引擎，之后真实信号的结果才有解释价值。
# - 通过调度同一个回测调用完成扫描，无需建立第二条代码路径。
# - 解读预测 IC 与回测夏普比率的关系，说明关系较弱时用 IC 筛选有何问题。
# - 将折减夏普比率解释为搜索大量备选策略所付出的代价。
#
# **书中对应内容**：第 16 章，第 16.4 至 16.8 节。
#
# **准备工作**：建模笔记本 [`06_linear`](06_linear.ipynb) 至 [`12_causal_dml`](12_causal_dml.ipynb) 提供本篇扫描的预测集；[`13_model_analysis`](13_model_analysis.ipynb) 展示这些预测进入交易前的性质。
#
# **写入内容**：每组预测集与入场方案在 `backtest_runs` 写入一行，阶段为 `stage='signal'`，此外还写入由此得到的分折及分组指标。[`15_portfolio_management`](15_portfolio_management.ipynb) 将领先配置带入资金分配阶段。

# %%
# 中文说明
# 对登记系统内的 ETF 预测总体，逐一采用所有声明的入场方案回测。
"""Backtest the registered ETF prediction population across every declared entry scheme."""

import time

import plotly.graph_objects as go
import polars as pl

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    print_stage_dsr_summary,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    serializable_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import (
    normalize_prediction_columns,
    run_backtest,
    run_plumbing_test,
)
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
)
from case_studies.utils.sweep_config import (
    get_entry_schemes_for,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
SPLIT = "validation"
# 零表示取 setup.yaml 的 backtest.sweep.top_k_grid 中最小的可行 k。
TOP_K = 0
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False
# None 表示使用所有当前有效预测集，整数可限制候选名单长度。
TOP_N_PREDICTIONS = None
# 尽管下方没有读取这两个名字，仍须在此绑定：`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 专门检测这一对标识，据此要求测试框架强制预览并提供工作区。缺少它们，正式分支会在原位置重新生成结果，而 CI 检出的副本没有这一步需要的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-the-protocol-and-a-test-of-the-engine"></a>
#
# ## 1. 回测约定与引擎检查
#
# 在任何步骤读取登记系统前先打开研究。以预览层级打开时，会启用一个工作区并在整个进程内改写 `ML4T_OUTPUT_DIR`，后续每次 `get_case_study_dir` 都将依据它解析。若在这之前就构造目录、查询接口或候选索引，它们会指向发布版登记库，而扫描会写进预览登记库；两边永远对不上。扫描找不到已登记结果，按另一根目录哈希限定的读取也全部为空。先打开研究，以确保整个笔记本使用同一根目录。
#
# 下方条款表集中展示执行模型：策略使用哪份交易日历、多久调仓一次、单边成本多少，以及能否做空。这些设置都已在 `config/setup.yaml` 中声明，此处将其读回，便于理解下文的夏普比率是在何种条件下取得的。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "signal")
if not LABEL:
    LABEL = bt_config.primary_label

print(f"""=== Protocol term sheet ===
  Case study:    {CASE_STUDY_ID}
  Label:         {LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence_for(LABEL)}
  Initial cash:  {bt_config.initial_cash:,.0f}
  Share type:    {bt_config.share_type}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""")

# %% [markdown]
# <a id="a-signal-that-knows-nothing"></a>
#
# ### 一个不含信息的信号
#
# 交易任何真实预测之前，先用**随机**信号运行引擎。随机排名不含未来收益的信息，接线正确的回测应给出统计上难以与零区分的夏普比率。若结果明显偏离零，引擎可能从信号以外的环节产生了利润，例如提前一根 K 线读价、收益连接到错误的日期，或成本模型从未生效；下文的每个结果都会继承这一问题。
#
# 阈值有意设得较宽。在本标签的决策频率与验证窗口长度下，实际调仓次数不多，随机策略夏普比率本身就有较大的抽样噪声。阈值过紧，仅靠偶然波动就会失败。这项检查要发现的是会让夏普比率远超正常噪声的流程错误。

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 会缩减价格面板。过去，运行规格未显式声明这一变化，`backtest_hash` 就无法辨识：同一组预测的精简运行和完整运行会得到相同哈希，后运行者直接收到先运行者的结果，精简参数便失去意义。现在在哈希之前声明缩减，使精简运行具有独立标识。`run_backtest` 根据声明核对面板，并将预测缩减到同一范围，所以扫描实际排序的截面与声明相符，上面的 `n_assets` 也是针对这同一组标的。完整运行不作新声明，字节内容与以前相同。
# 精简运行只用于预览。正式层级会拒绝它，确保范围缩小的结果不会进入产生书中数字的登记库，也就不可能在同一库内与完整运行混排。`resolve_best_predictions` 对每组预测的全部回测取 MAX(sharpe)，用少数标的赚取的夏普比率可能让某配置领先于在整个面板上评估的配置。`us_equities_panel` 的 16 至 19 已用此方式拒绝该参数；`canonically_refused_parameters` 从源代码读取拒绝逻辑，所以正式测试夹具会移除该参数名，避免向笔记本传入一个在首个单元就会报错的值。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

n_assets = prices["symbol"].n_unique()
if TOP_K == 0:
    _feasible_top_k = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
    if not _feasible_top_k:
        raise ValueError(
            f"top_k_grid for {LABEL!r} in {CASE_STUDY_ID} has no value < "
            f"n_assets={n_assets}; declare a feasible k in setup.yaml"
        )
    TOP_K = _feasible_top_k[0]
# 显示文字：价格：`{len(prices):,}` 行，`{n_assets}` 只可交易基金；流程检查 TOP_K=`{TOP_K}`
print(f"Prices: {len(prices):,} rows, {n_assets} tradeable funds; plumbing-test TOP_K={TOP_K}")

# %%
PLUMBING_SHARPE_LIMIT = 1.5

strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
    signal={
        "method": "score_weighted_top_k",
        "top_k": TOP_K,
        "long_short": bt_config.long_short,
    },
    label=LABEL,
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        top_k=TOP_K,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )
except ValueError as error:
    if "zero variance" not in str(error).lower():
        raise
    # 缩减数据范围后，剩余基金可能太少，以至于持有前 k 只基金的轮动策略根本无法换仓。这是缩减范围所致，不能据此判断引擎的表现。指出这一限制并不等于检查通过。
    # 显示文字：流程检查未能运行：`{error}`
    print(f"Plumbing test could not run: {error}")
    random_sharpe = None

if random_sharpe is not None:
    # 显示文字：随机信号的夏普比率：`{random_sharpe:+.3f}`（界限 `{PLUMBING_SHARPE_LIMIT}`）
    print(f"Random-signal Sharpe: {random_sharpe:+.3f} (limit {PLUMBING_SHARPE_LIMIT})")
    if abs(random_sharpe) >= PLUMBING_SHARPE_LIMIT:
        raise RuntimeError(
            f"a random signal earned Sharpe {random_sharpe:+.3f}, outside the "
            f"{PLUMBING_SHARPE_LIMIT} limit; the engine is producing return from something "
            "other than the signal and every backtest below would inherit it"
        )

# %% [markdown]
# <a id="2-the-sweep"></a>
#
# ## 2. 参数扫描
#
# 将每个已登记的验证预测集与每种声明的入场方案交叉。各方案唯一的区别是持有基金的数量，这也是本阶段唯一改变的组合构建决策。所有方案使用相同的日历、成本和调仓规则，因此两行夏普比率之间的差异可归因于预测或集中度，执行模型保持一致。
#
# **参数扫描通过调度同一回测入口实现。** 每个组合都调用 `run_backtest`，此处登记的结果与读者直接调用得到的计算相同。每次根据预测标识和序列化规格计算哈希，登记库已有的组合会跳过计算。因此中断后可以从停下的位置续跑。
#
# **索引提供什么，又缺少什么？** `load_prediction_index` 返回该标签和数据划分下所有已登记的预测集。这份目录没有版本沿革：模型笔记本重新拟合时沿用同一总体名称发布第二代结果，第一代的记录仍保留，内容完整，仍符合未变化的模式版本，在这张表中无法与替代它们的记录区分。两代都扫不会报错，却会重复回测，让已停用的标识与当前有效标识相互竞争，胜出的那一方则会进入所有下游阶段。
#
# `split_unpublished_members` 查询候选总体的沿革。此处直接打印被排除的对象，读者除了数量，还能看到哪些配置退出扫描以及原因。
#
# 这里核对的是是否属于当前总体。若仅排除已停用的记录，就分辨不出从未被任何总体列过的记录。一次实验性拟合不会有人主动停用，因而可逃过排除过滤，有机会超过正式发布的标识并进入所有下游阶段。实测该登记库有 682 组验证预测，其中 134 组已被取代，498 组属于已发布总体，另有 50 组仅因未被显式排除而显得有效，实际上没有任何总体列出它们。若登记库没有声明任何总体，比如测试夹具或早于这套机制的研究，就无法核对成员资格；此时退回排除式划分，免得一概删空。

# %%
pred_index = load_prediction_index(CASE_STUDY_ID, label=LABEL, split=SPLIT)
if pred_index.is_empty():
    raise RuntimeError(f"no predictions registered for {CASE_STUDY_ID}/{LABEL}/{SPLIT}")

candidates = split_unpublished_members(study, pred_index)
pred_index = candidates.live
if pred_index.is_empty():
    raise RuntimeError(
        f"no registered prediction set for {CASE_STUDY_ID}/{LABEL}/{SPLIT} is listed by a "
        "current population, so there is nothing published to sweep"
    )
# 显示文字：已登记预测集：`{candidates.live.height + candidates.retired.height:,}`
print(f"Registered prediction sets: {candidates.live.height + candidates.retired.height:,}")
if candidates.retired.is_empty():
    # 显示文字：不属于任何当前已发布总体：无
    print("Not published by any current population: none")
else:
    # 显示文字：不属于任何当前已发布总体：`{candidates.retired.height:,}`
    print(f"Not published by any current population: {candidates.retired.height:,}")
    print(
        candidates.retired.group_by("family", "config_name")
        .agg(n=pl.len(), ic_max=pl.col("ic_mean").max())
        .sort("n", descending=True)
    )

if TOP_N_PREDICTIONS > 0:
    pred_index = pred_index.head(TOP_N_PREDICTIONS)

# 下方所有读取操作均限于这个候选总体。以往扫描登记的旧回测仍在库中，因此即使本轮扫描跳过了它们，若读取时不指定总体，报表仍会包含旧结果。
LIVE_PREDICTIONS = pred_index["prediction_hash"].to_list()

entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, LABEL, n_assets, long_short=bt_config.long_short
)
n_predictions, n_schemes = len(pred_index), len(entry_schemes)
total_backtests = n_predictions * n_schemes

ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
# 显示文字：待扫描预测集：`{n_predictions}`
print(f"Prediction sets to sweep: {n_predictions}")
# 显示文字：IC 范围：`{ic_min:+.4f}` 至 `{ic_max:+.4f}`
# 显示文字：IC 范围：尚未计算
print(
    f"  IC range: {ic_min:+.4f} to {ic_max:+.4f}"
    if ic_min is not None
    else "  IC range: not yet computed"
)
# 显示文字：入场方案（`{n_schemes}`）：
print(f"Entry schemes ({n_schemes}):")
for scheme in entry_schemes:
    print(f"  {scheme['name']}: {scheme['method']} (top_k={scheme.get('top_k', '-')})")
# 显示文字：网格：`{n_predictions}` × `{n_schemes}` = `{total_backtests}` 次回测
print(f"Grid: {n_predictions} x {n_schemes} = {total_backtests} backtests")

# 网格中没有入场方案，意味着扫描根本无法执行。此时，下方循环会立即结束，并报告“0 computed, 0 served, 0 failed”。单看这行输出，无法区分这次扫描和所有组合都已登记后的重跑。随后，每个下游笔记本都会因缺少回测结果而失败，报错的位置与真正的原因已相隔数个阶段。
#
# `get_entry_schemes_for` 会排除大于或等于交易标的总数的集中度，因为从 k 只基金中持有全部 k 只等于等权基准，无法检验排名。如果缩减后的标的数低于最小预设 k，所有方案就会同时消失。若设置精简运行的标的数上限时不参考 `backtest.sweep.top_k_grid`，就可能发生这种情况。
#
# 上方的可行性检查仅在 `TOP_K` 保持为 0 时触发。若运行显式指定供流程检查使用的持仓数量，就会跳过它，来到此处时可能已经没有可扫描内容。本检查针对扫描本身，在两种情况下都会执行。
if not entry_schemes:
    raise RuntimeError(
        f"no entry scheme is feasible for {CASE_STUDY_ID}/{LABEL}: every concentration declared "
        f"in backtest.sweep.top_k_grid is at or above the {n_assets} funds this run trades, so "
        "each of them would hold the whole universe rather than a ranked selection. Raise the "
        "symbol cap above the smallest declared concentration, or declare a smaller one."
    )

# %% [markdown]
# 回测抛出异常时要记录具体原因。若只报告一个数字，无法从中区分是某一行失败还是每一行都失败，也看不到原因。
#
# 汇总分别统计**本次计算**与**从登记库直接返回**的数量。重跑时若发现全部组合已登记，就会立即从缓存返回。若把这一数字报成完成扫描的工作量，表面正确，却会随着反复重跑越来越失真。程序在循环前保存已登记哈希的快照，并据此对每个结果分类，无需根据调用是否很快来猜测。

# %%
results = []
failures = []
skipped = 0
served = 0
registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
existing_hashes = set(registered_before)
# 显示文字：先前已登记的信号阶段回测：`{len(registered_before):,}`
print(f"Signal-stage backtests already registered: {len(registered_before):,}")

started = time.time()
completed = 0
for i, pred_row in enumerate(pred_index.iter_rows(named=True)):
    pred_hash = pred_row["prediction_hash"]

    pending = []
    for j, scheme in enumerate(entry_schemes):
        signal = {
            "method": scheme["method"],
            "top_k": scheme.get("top_k", 20),
            "long_short": bt_config.long_short,
        }
        signal.update({k: v for k, v in scheme.items() if k not in ("name", "method")})
        spec = build_backtest_spec(
            CASE_STUDY_ID,
            bt_config,
            prices=prices,
            traded_universe=TRADED_UNIVERSE,
            prediction_hash=pred_hash,
            initial_cash=bt_config.initial_cash,
            chapter="ch16",
            signal=signal,
            label=LABEL,
        )
        already = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))
        if already in existing_hashes and not FORCE_REBACKTEST:
            skipped += 1
            continue
        # 将网格位置随任务一起传递。内层循环会先构造完整任务清单，若事后读取循环变量，整批所有方案报告的都将是最后一个位置。
        pending.append((i * n_schemes + j + 1, scheme, spec))

    if not pending:
        continue

    predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))
    for position, scheme, spec in pending:
        try:
            result = run_backtest(
                CASE_STUDY_ID,
                pred_hash,
                spec,
                prices=prices,
                predictions=predictions,
                label=LABEL,
                register=True,
                force_rebacktest=FORCE_REBACKTEST,
                initial_cash=bt_config.initial_cash,
                calendar=bt_config.calendar,
            )
        except Exception as error:
            failures.append(
                {
                    "prediction_hash": pred_hash,
                    "family": pred_row["family"],
                    "config_name": pred_row["config_name"],
                    "signal_method": scheme["name"],
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            continue

        results.append(
            {
                "prediction_hash": pred_hash,
                "source": pred_row["source"],
                "ic_mean": pred_row["ic_mean"],
                "family": pred_row["family"],
                "config_name": pred_row["config_name"],
                "signal_method": scheme["name"],
                "backtest_hash": result.backtest_hash,
                "sharpe": result.metrics["sharpe"],
                "total_return": result.metrics["total_return"],
                "max_drawdown": result.metrics["max_drawdown"],
                "cagr": result.metrics.get("cagr", 0.0),
                "volatility": result.metrics.get("volatility", 0.0),
                "num_trades": result.metrics.get("num_trades", 0),
            }
        )
        if result.backtest_hash in registered_before:
            served += 1
        if result.backtest_hash:
            existing_hashes.add(result.backtest_hash)
        completed += 1
        if completed % 50 == 0:
            elapsed = time.time() - started
            # 显示文字：[`{position}`/`{total_backtests}`] `{elapsed:.0f}` 秒（`{completed / elapsed:.1f}` 次回测/秒）｜失败：`{len(failures)}`
            print(
                f"  [{position}/{total_backtests}] {elapsed:.0f}s "
                f"({completed / elapsed:.1f} bt/s) | failed: {len(failures)}"
            )

elapsed = time.time() - started
# 显示文字：扫描耗时 `{elapsed:.0f}` 秒：`{reuse_disclosure(len(results) - served, served + skipped, len(failures))}`
print(
    f"\nSweep complete in {elapsed:.0f}s: "
    f"{reuse_disclosure(len(results) - served, served + skipped, len(failures))}"
)

# %%
if failures:
    failure_frame = pl.DataFrame(failures)
    # 显示文字：`{failure_frame.height}` 次回测抛出异常。不同原因如下：
    print(f"{failure_frame.height} backtests raised. Distinct causes:")
    print(failure_frame.group_by("error").len().sort("len", descending=True))
    print(failure_frame.head(10))
else:
    # 显示文字：网格中的每项回测均已执行或此前已经登记
    print("every backtest in the grid either ran or was already registered")

# %% [markdown]
# <a id="3-reading-the-sweep"></a>
#
# ## 3. 解读扫描结果
#
# 从此处起，笔记本以**只读**方式通过 `BacktestExplorer` 查询登记系统，不依赖扫描刚构造的清单。下方内容不要求本次会话实际跑过扫描，因此，直接打开已有登记库的读者与刚填完登记库的读者会看到相同表格。中断后续跑也会报告整个总体。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# %% [markdown]
# <a id="the-leading-configurations"></a>
#
# ### 领先配置
#
# 按验证窗口内扣除条款表所列成本后的夏普比率排序。`source` 列标明该行交易的预测来自哪个模型族及配置，`signal_method` 标明入场方案。同一模型族配合不同方案多次出现时，可以看到集中度选择给结果带来的变化。

# %% [markdown]
# 第二张表按模型族汇总整个阶段，考察按预测质量排序是否会延续为按交易表现排序。除了平均值，还应看同族配置间的分散程度：若同一模型族内不同配置差异很大，其领先夏普比率就更多取决于选中了哪个配置。

# %% tags=["results"]
top = explorer.best(stage="signal", top_n=10, prediction_hashes=LIVE_PREDICTIONS)
# 显示文字：信号阶段的领先回测：
print("Leading signal-stage backtests:")
print(top.select("source", "signal_method", "sharpe", "cagr", "max_drawdown"))
# 显示文字：按模型族汇总：
print("\nBy model family:")
print(explorer.compare_families(stage="signal", prediction_hashes=LIVE_PREDICTIONS))

# %% [markdown]
# <a id="does-a-better-ranking-make-a-better-strategy"></a>
#
# ### 排名更好，策略就更好吗？
#
# 左图为本次扫描全部夏普比率的分布，并标出零点。右图将每次回测的夏普比率与其交易预测集的信息系数对应起来。如果呈现紧密的上升关系，IC 就足以作为选择标准；若点云分散，单凭 IC 就不够，两个 IC 相同的配置也可能产生很不同的交易表现。

# %%
all_signal = explorer.best(stage="signal", top_n=100000, prediction_hashes=LIVE_PREDICTIONS)
if all_signal.is_empty():
    raise RuntimeError("no signal-stage backtests are registered, so there is nothing to read")

sharpes = all_signal["sharpe"].drop_nulls()
paired = all_signal.select("ic_mean", "sharpe").drop_nulls()

fig = go.Figure(
    go.Histogram(x=sharpes.to_list(), nbinsx=30, marker_color=COLORS["blue"], showlegend=False)
)
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：验证窗口内扣除成本后的夏普比率
fig.update_xaxes(title_text="Sharpe ratio over the validation window, net of costs")
fig.update_yaxes(title_text="Backtests")
# 显示文字：扫描中各次回测的夏普比率分布
fig.update_layout(
    title="Where the sweep's Sharpe ratios fall",
    height=380,
    width=800,
    margin=dict(t=90),
)
# 显示文字：直方图展示扫描中每次信号阶段回测的净夏普比率，虚线标出零点。按数据表计数：共 `{sharpes.len()}` 次回测，夏普比率介于 `{sharpes.min():+.2f}` 与 `{sharpes.max():+.2f}`，中位数 `{sharpes.median():+.2f}`，其中 `{(sharpes > 0).sum()}` 次高于零。
show_plotly_with_alt(
    fig,
    "Histogram of the net Sharpe ratio of every signal-stage backtest in the sweep, with a dashed "
    f"line at zero. Counted from the frame: {sharpes.len()} backtests, Sharpe from "
    f"{sharpes.min():+.2f} to {sharpes.max():+.2f}, median {sharpes.median():+.2f}, "
    f"{(sharpes > 0).sum()} above zero.",
)

# %%
rank_corr = (
    paired.select(pl.corr("ic_mean", "sharpe", method="spearman")).item()
    if paired.height > 2
    else None
)
fig = go.Figure(
    go.Scatter(
        x=paired["ic_mean"].to_list(),
        y=paired["sharpe"].to_list(),
        mode="markers",
        marker=dict(color=COLORS["blue"], size=6, opacity=0.4),
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：预测集在验证期的信息系数
fig.update_xaxes(title_text="Validation information coefficient of the prediction set")
# 显示文字：交易该预测集所得的回测夏普比率
fig.update_yaxes(title_text="Sharpe ratio of the backtest that traded it")
# 显示文字：排名更好，仍不足以确定策略的交易表现
fig.update_layout(
    title="A better ranking does not settle how the strategy trades",
    height=440,
    width=800,
    margin=dict(t=90),
)
# 显示文字：散点图展示每次信号阶段回测的净夏普比率与其预测集信息系数的关系，两个坐标轴均在零点绘制虚线。按数据表计数：共 `{paired.height}` 次回测，IC 从 `{paired['ic_mean'].min():+.3f}` 到 `{paired['ic_mean'].max():+.3f}`，夏普比率从 `{paired['sharpe'].min():+.2f}` 到 `{paired['sharpe'].max():+.2f}`，两者的秩相关为
# 显示文字：未计算
show_plotly_with_alt(
    fig,
    "Scatter of each signal-stage backtest's net Sharpe ratio against the information coefficient "
    "of the prediction set it traded, with dashed lines at zero on both axes. Counted from the "
    f"frame: {paired.height} backtests, IC from {paired['ic_mean'].min():+.3f} to "
    f"{paired['ic_mean'].max():+.3f}, Sharpe from {paired['sharpe'].min():+.2f} to "
    f"{paired['sharpe'].max():+.2f}, rank correlation between the two "
    + ("not computed" if rank_corr is None else f"{rank_corr:+.2f}")
    + ".",
)

# %% tags=["results"]
# 显示文字：同时具有 IC 和夏普比率的回测数：`{paired.height}`
print(f"backtests with both an IC and a Sharpe: {paired.height}")
# 显示文字：预测 IC 与回测夏普比率的秩相关：
# 显示文字：未计算
print(
    "rank correlation between prediction IC and backtest Sharpe: "
    + ("not computed" if rank_corr is None else f"{rank_corr:+.3f}")
)

# %% [markdown]
# **前 k 名规则只持有排名头部的基金。** 信息系数在整个截面上衡量排序，排对中部和排对头部都得到同等认可，但只有头部进入投资组合。IC 相同的两组预测，最靠前的几只基金与其余基金的得分距离可能不同，头部更替频率也可能不同；因此调仓并支付换手成本后，排名留下的收益价值可能不同。这就是上图散点分开背后的机制，也是按回测夏普比率而非 IC 选择的原因。

# %% [markdown]
# <a id="the-price-of-having-searched"></a>
#
# ### 搜索大量备选的代价
#
# 即使所有配置都没有预测能力，这样规模的扫描也会产生一个排名最高的夏普比率，原因与多次抽样的最大值通常超过均值相同。折减夏普比率据此追问：考虑到尝试过这么多变体，且收益明显偏离正态分布，领先者真实夏普比率超过基准的概率是多少？
#
# $$DSR = \Phi\left[\frac{(\hat{SR} - SR^*) \sqrt{T-1}}
# {\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \hat{SR}^2}}\right]$$
#
# $SR^*$ 是 $K$ 个相互独立且不具备预测能力的变体中，领先者预期能达到的夏普比率，因此会随扫描规模扩大而上升。本策略频率较低，得到的收益观测比日频策略少，这会使 $T$ 较小，修正值也相应较大。相比更高频的策略，这组标的为搜索付出的统计代价更高。

# %% tags=["results"]
print_stage_dsr_summary(explorer, top_n=20, head=10, prediction_hashes=LIVE_PREDICTIONS)

# %% [markdown]
# <a id="where-the-leading-prediction-goes-next"></a>
#
# ### 领先预测随后会去往哪里
#
# 后续阶段加入组合构建、成本、风险叠加，各自为同一预测登记回测。沿各阶段跟踪一组预测，就能判断后续环节在哪里创造价值、又在哪里消耗价值。目前只有信号阶段已有结果。下方各行将随着 [`15_portfolio_management`](
# 15_portfolio_management.ipynb)、[`17_costs`](17_costs.ipynb) 和 [`16_risk_management`](16_risk_management.ipynb) 的运行而填入。

# %%
best_prediction = top["prediction_hash"][0]
progression = explorer.progression(best_prediction)
# 显示文字：`{top['source'][0]}` 在各阶段的夏普比率变化：
print(f"Sharpe progression for {top['source'][0]}:")
# 显示文字：本预测尚无已登记的阶段
progression.select("stage", "sharpe", "cagr", "max_drawdown") if not progression.is_empty() else (
    print("no stages registered for this prediction yet")
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 阅读结果时要注意什么
#
# **先检查引擎，再采信回测结果。** 随机信号得到接近零的夏普比率，本身并不能说明 ETF 投资范围有何特性。通过这项检查，是我们有理由相信后续结果反映的是这些 ETF 的表现、而非数据连接错误的前提。每次运行本笔记本都会重复这项检查，以防后续改动引入错误。
#
# **本阶段不做筛选。** 每个已登记的预测集都经过了回测，即使某些预测集的验证期 IC 并未显示出值得期待的优势。登记库中可以按哈希值查到所有这些预测集。因此，后续阶段可以按照明确的规则，从已知的候选总体中作出选择，候选范围不会取决于碰巧运行过哪些回测。
#
# **这里用折减夏普比率解读整次扫描，并未用它筛选排名第一的策略。** 折减程度随尝试的变体数量而变。它回答的是“考虑到试过这么多变体，第一名的表现还有多大意义”，无法据此判断策略本身是否可靠。读者若缩小扫描网格，同一策略会得到不同的折减结果，两个数值各自在对应的网格下都是正确的。
#
# **已知局限。** 每笔单边交易的成本按预设佣金和滑点计算，未采用基于实测数据的市场冲击模型。因此，持有基金较少的方案虽然单只基金的仓位更大，每笔交易适用的费率仍与持有较多基金的方案相同。回测使用本案例已生成的价格数据，未计入借券成本，也未设置策略容量限制。这里的夏普比率均在验证折上计算，而案例进行到这一步时，这些验证折已经被反复查看过。本笔记本全程未使用留出集。

# %% [markdown]
# **下一步**：[`15_portfolio_management`](15_portfolio_management.ipynb) 将领先配置带入资金分配阶段，进一步分辨这里的夏普比率有多少来自预测，有多少来自交易时采用的等权分配。
