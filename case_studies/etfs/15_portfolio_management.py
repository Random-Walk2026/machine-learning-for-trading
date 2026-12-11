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
# <a id="etf-allocation-how-much-is-the-signal-and-how-much-is-the-weighting"></a>
#
# # ETF 资金分配：多少表现来自信号，多少来自权重？
#
# [`14_backtest`](14_backtest.ipynb) 对所有预测集使用同一交易规则：按预测得分选出前 k 只基金并等权持有。这条规则决定了**持有哪些基金**，而对**每只持有多少**一律等量处理。本笔记本基于同一批预测，用六种方法决定第二个问题，并衡量这项决定有多大价值。
#
# 值得追问的是，这两项决定的影响是否相当。加权方法只能在信号已选中的基金间重新分配资金，无法投资被排名排除在外的基金。因此，我们要考察分配器带来的改善与不同模型族之间的差异是否同量级，还是要低一个数量级。
#
# **集中度和分配器一起扫描，因为两者存在交互。** 只取前 5 名时，分配器发挥的余地很小，各方法会趋于相似；取前 20 名时，组合中各基金的波动率确有差异，不同方法的结果才会拉开。若只改变其中一个维度，会把交互作用都归到这个维度上。
#
# **学习目标**
#
# - 说明基于排名构建策略时，投资组合分配器能改变什么，还有哪些决定超出其作用范围。
# - 在同一组预测上比较等权、得分加权、波动率倒数加权、风险平价、均值方差和层次风险平价六种方法。
# - 将分配器间的表现差距与不同预测来源间的差距对照。
# - 说明为何集中度和分配器必须一起扫描。
#
# **书中对应内容**：第 17 章，第 17.2 至 17.8 节。
#
# **准备工作**：[`14_backtest`](14_backtest.ipynb)，其信号阶段的结果决定此次扫描从哪些预测集出发。
#
# **写入内容**：在 `backtest_runs` 中，每组预测、每档集中度和每种分配器的组合写入一行，阶段为 `stage='allocation'`。[`16_risk_management`](16_risk_management.ipynb) 对领先组合叠加风险规则，随后 [`17_costs`](17_costs.ipynb) 为这两个阶段的优胜者核算成本。

# %%
# 中文说明
# 在领先的 ETF 预测上扫描投资组合分配器与集中度水平。
"""Sweep portfolio allocators and concentration levels over the leading ETF predictions."""

import json
import time
import warnings

import plotly.graph_objects as go
import polars as pl

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    strategy_view,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_backtest_runs,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
MAX_SYMBOLS = 0
# None 表示使用所有当前有效预测集，整数可限制候选名单长度。
TOP_N_PREDICTIONS = None
# 尽管下方没有读取这两个名字，仍须在此绑定：`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 专门检测这一对标识，据此要求测试框架强制预览并提供工作区。缺少它们，正式分支会在原位置重新生成结果，而 CI 检出的副本没有这一步需要的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-which-predictions-the-sweep-starts-from"></a>
#
# ## 1. 从哪些预测开始扫描
#
# 晋级的是**按信号阶段夏普比率排名**领先的预测集。案例明确采用这一选择规则，信息系数不作为排名依据。[`14_backtest`](14_backtest.ipynb) 已经展示了这两种排序并不一致：即使某个排名在整个截面上与收益高度相关，排在前列的基金也未必值得持有。
#
# `checkpoints_per_config` 限制单个配置可晋级的检查点数量。没有这项限制，某个模型族若为同一网络保存八个检查点，就会用同一模型的八个近乎相同的变体填满候选名单，下文对分配器的比较也就几乎完全基于同一组预测。

# %%
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
if not LABEL:
    LABEL = bt_config.primary_label
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

# %% [markdown]
# **排名覆盖哪个候选总体？** 模型笔记本重新拟合时会沿用同一总体名称发布第二代预测。被替代的版本仍留在登记系统中，记录完整、仍符合未变化的模式版本，还带着先前扫描为它登记的回测。把两代一起排名，会让发布者已经停用的标识占掉当前有效标识的一个名额。这一后果不只影响报表：其后所有阶段都将基于那条已停用的记录继续。`split_unpublished_members` 读取总体沿革，下方各处读取均限于筛选后仍然有效的成员。
#
# 此处保留目前仍被某总体列出的标识。若仅排除已被总体停用的旧标识，就会纳入从未被任何总体列出的标识，因为也没有人曾将它们停用。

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
top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="signal",
    top_n=TOP_N_PREDICTIONS,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
    prediction_hashes=set(LIVE_PREDICTIONS),
)
if top_preds.is_empty():
    raise RuntimeError(
        "no signal-stage backtests are registered, so there is nothing to advance; "
        "run 14_backtest first"
    )
# 显示文字：共 `{len(top_preds)}` 组预测晋级，按等权持有前 k 只基金时的夏普比率排序：
print(f"{len(top_preds)} prediction sets advance, ranked by equal-weight top-k Sharpe:")
top_preds.select("source", "sharpe")

# %% [markdown]
# <a id="2-the-sweep"></a>
#
# ## 2. 参数扫描
#
# 将每组晋级预测与每档集中度、每种分配器交叉组合。与信号阶段一样，这里统一调度 `run_backtest` 调用：分配器随策略规格传入，因而参与回测哈希的计算，已经登记的组合无需重复计算。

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
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)
n_total = len(top_preds) * len(TOP_K_VALUES) * len(ALLOC_CONFIGS)

# 显示文字：价格：`{len(prices):,}` 行，`{n_assets}` 只可交易基金
print(f"Prices: {len(prices):,} rows, {n_assets} tradeable funds")
# 显示文字：集中度网格：top_k 取值于 `{TOP_K_VALUES}`
print(f"Concentration grid: top_k in {TOP_K_VALUES}")
print(f"Allocators ({len(ALLOC_CONFIGS)}): {', '.join(a['method'] for a in ALLOC_CONFIGS)}")
# 显示文字：网格：`{len(top_preds)}` 组预测 × `{len(TOP_K_VALUES)}` 档集中度 × `{len(ALLOC_CONFIGS)}` 种分配器 = `{n_total}` 次回测
print(
    f"Grid: {len(top_preds)} predictions x {len(TOP_K_VALUES)} concentrations x "
    f"{len(ALLOC_CONFIGS)} allocators = {n_total} backtests"
)

# %% [markdown]
# 均值方差优化是唯一一种单次计算开销不能只由网格大小确定的分配器。每次调仓都需要对协方差矩阵求逆；持仓较多时，这是扫描耗时的主要来源。循环测量首次拟合的耗时，推算余下部分的时间。若预计超出预算，便从剩余网格中移除此方法并说明原因。否则，读者看到比较表里没有它，可能误以为它已经参加比较但落败了。

# %% [markdown]
# 读者要区分两个事实：**该阶段**运行之前有何结果，**本次执行**又做了哪些工作。`run_backtest` 用同一个调用返回已缓存结果或新拟合结果。若只报总数，缓存命中的重跑会显得在零时间内完成扫描，令人误信；若只报新计算的工作，同一次重跑又会显得整个阶段没有结果。

# %%
BUDGET_SECONDS = 3600
MVO_METHODS = ("mvo", "mvo_ledoit_wolf")

n_done = 0
served = 0
failures = []
skip_mvo = False
sweep_start = time.monotonic()
registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="allocation")
# 显示文字：先前已登记的资金分配阶段回测：`{len(registered_before):,}`
print(f"Allocation-stage backtests already registered: {len(registered_before):,}")

for top_k in TOP_K_VALUES:
    print(f"\n--- top_k = {top_k} ---")
    for pred_row in top_preds.iter_rows(named=True):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]
        predictions = read_predictions(CASE_STUDY_ID, pred_hash)

        for alloc in ALLOC_CONFIGS:
            alloc_name = alloc["method"]
            if skip_mvo and alloc_name in MVO_METHODS:
                continue
            n_done += 1

            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_hash,
                initial_cash=bt_config.initial_cash,
                chapter="ch17",
                signal={
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "long_short": bt_config.long_short,
                },
                allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
                label=LABEL,
            )

            started = time.monotonic()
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
                        "top_k": top_k,
                        "source": source,
                        "allocator": alloc_name,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            elapsed = time.monotonic() - started
            if result.backtest_hash in registered_before:
                served += 1

            if alloc_name in MVO_METHODS and not skip_mvo:
                remaining = len(top_preds) * len(TOP_K_VALUES) - 1
                projected = (time.monotonic() - sweep_start) + elapsed * remaining
                if projected > BUDGET_SECONDS:
                    skip_mvo = True
                    # 显示文字：从剩余网格移除 `{alloc_name}`：预计耗时 `{projected / 60:.0f}` 分钟，预算为 `{BUDGET_SECONDS / 60:.0f}` 分钟
                    print(
                        f"    dropping {alloc_name} from the rest of the grid: "
                        f"projected {projected / 60:.0f} minutes against a "
                        f"{BUDGET_SECONDS / 60:.0f} minute budget"
                    )

            # 显示文字：[`{n_done}`/`{n_total}`] k=`{top_k}`，`{source}` × `{alloc_name}`：夏普比率=`{result.metrics.get('sharpe', 0):+.3f}`
            print(
                f"  [{n_done}/{n_total}] k={top_k} {source} x {alloc_name}: "
                f"Sharpe={result.metrics.get('sharpe', 0):+.3f}"
            )

# 显示文字：扫描耗时 `{(time.monotonic() - sweep_start) / 60:.1f}` 分钟：`{reuse_disclosure(n_done - served - len(failures), served, len(failures))}`
print(
    f"\nSweep complete in {(time.monotonic() - sweep_start) / 60:.1f} minutes: "
    f"{reuse_disclosure(n_done - served - len(failures), served, len(failures))}"
)

# 仅保留本次扫描实际晋级的预测，范围小于所有当前有效的预测。资金分配阶段还存有以往扫描的行；某组预测即使这次没有晋级，只要仍然有效，就可能还留着历史分配记录。若将其一起报告，未参与本轮扫描的预测也可能左右预测来源间的差距、集中度对照表和领先者名单。
ADVANCED_PREDICTIONS = top_preds["prediction_hash"].to_list()

# 扫描中途退出的分配器，只在部分网格单元有结果，计算平均值的子集比完整分配器所覆盖的网格更容易。若直接比较，就会误把提前截断带来的差异看作方法本身的性质。
INCOMPLETE_ALLOCATORS = sorted(MVO_METHODS) if skip_mvo else []
if INCOMPLETE_ALLOCATORS:
    # 显示文字：已从分配器比较中排除，原因是网格未完成：`{', '.join(INCOMPLETE_ALLOCATORS)}`
    print(
        f"Excluded from the allocator comparison, incomplete grid: "
        f"{', '.join(INCOMPLETE_ALLOCATORS)}"
    )
if failures:
    failure_frame = pl.DataFrame(failures)
    # 显示文字：`{failure_frame.height}` 次回测抛出异常。不同原因如下：
    print(f"{failure_frame.height} backtests raised. Distinct causes:")
    print(failure_frame.group_by("error").len().sort("len", descending=True))
else:
    # 显示文字：所有回测均未抛出异常
    print("no backtest raised")

# %% [markdown]
# <a id="3-what-the-allocator-bought"></a>
#
# ## 3. 分配器带来了什么
#
# 从这里开始，笔记本查询登记系统，而非仅使用刚执行的扫描，因此表格涵盖整个已经登记的资金分配阶段，不限于本次会话恰好计算的部分。
#
# 比较只使用本笔记本的标签和晋级的预测集，二者都必须限定范围。登记系统会累计案例扫描过的各类标签，也有此前候选名单不同的扫描结果；若混入这些数据，就会在从未作过同组比较的候选总体上为分配器排名。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
alloc_comparison = explorer.compare_allocators(
    label=LABEL,
    prediction_hashes=ADVANCED_PREDICTIONS,
)
if INCOMPLETE_ALLOCATORS:
    alloc_comparison = alloc_comparison.filter(~pl.col("allocator").is_in(INCOMPLETE_ALLOCATORS))
if alloc_comparison.is_empty():
    raise RuntimeError("the allocation stage registered no comparable rows")

# %% [markdown]
# <a id="against-what-the-allocator-changed-and-what-the-prediction-changed"></a>
#
# ### 分配器带来的变化与预测来源带来的变化
#
# 条形图给出各分配器的平均夏普比率。单看这张图能判断哪种加权方案平均表现最好，只回答了较浅的一层问题。请将其与下方的数字一起读：不同分配器的平均夏普比率极差有多大，而它们所应用的不同预测集之间的极差又有多大？若后者较大，负责产生排名的模型就比为排名配置权重的方法更加重要。若预测原本没有有用信息，分配器也无法挽救。

# %% tags=["results"]
alloc_comparison

# %%
ordered = alloc_comparison.sort("avg_sharpe")
fig = go.Figure(
    go.Bar(
        x=ordered["avg_sharpe"].to_list(),
        y=ordered["allocator"].to_list(),
        orientation="h",
        marker_color=COLORS["blue"],
        showlegend=False,
    )
)
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：整个分配扫描的平均夏普比率
fig.update_xaxes(title_text="Mean Sharpe ratio across the allocation sweep")
fig.update_yaxes(title_text="Allocator")
# 显示文字：按加权方法比较平均夏普比率
fig.update_layout(
    title="Mean Sharpe by weighting scheme",
    height=380,
    width=800,
    # 显式设定左边距，因为纵轴刻度标签是分配器名称，最长的名称会超出画布。此前生成的 PNG 中仅显示 "ormal_weighted" 和 "score_weighted"。Plotly 在排布标签之前就确定默认边距。
    margin=dict(t=90, l=150),
)
_span = ordered["avg_sharpe"]
# 显示文字：水平条形图展示本轮晋级预测集的资金分配回测。每种分配器一条横条，按该加权方法的平均夏普比率排序，零点用虚线标明。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of mean Sharpe by weighting scheme, one bar per allocator, over the "
    "allocation backtests for the prediction sets this sweep advanced, ordered by that mean, "
    "with a dashed line at zero.",
)

# %% [markdown]
# 这里读取该标签的整个资金分配阶段，从每一行存储的规格中取回集中度和加权方法。二者并非登记表的列，而是计算回测哈希时使用的内容。所以从规格读取就是读取当初确定运行标识的那份声明，无需维护第二份副本。
#
# 要调两个读取接口，因为每个都只提供一部分。`resolve_best_backtest_runs` 返回存储的规格却不包含模型，`BacktestExplorer.best` 返回模型却不含规格。两者均有 `backtest_hash`，故以其作为合并键。


# %%
def _strategy_field(spec_json: str, section: str, field: str):
    # 中文说明
    # 从已登记的回测规格中读取一个声明字段。
    """Read one declared field out of a registered backtest specification."""
    return strategy_view(json.loads(spec_json)).get(section, {}).get(field)


specs = resolve_best_backtest_runs(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="allocation",
    top_n=100000,
    prediction_hashes=set(ADVANCED_PREDICTIONS),
)
if specs.is_empty():
    raise RuntimeError("the allocation stage registered no rows for this label")
allocation_rows = (
    specs.with_columns(
        pl.Series(
            "allocator",
            [_strategy_field(spec, "allocation", "method") for spec in specs["spec_json"]],
        ),
        pl.Series(
            "top_k",
            [_strategy_field(spec, "signal", "top_k") for spec in specs["spec_json"]],
            dtype=pl.Int64,
        ),
    )
    .drop("spec_json", "sharpe")
    .join(
        explorer.best(
            stage="allocation",
            top_n=100000,
            label=LABEL,
            prediction_hashes=ADVANCED_PREDICTIONS,
        ).select("backtest_hash", "source", "sharpe"),
        on="backtest_hash",
        how="inner",
    )
)
# 在统一入口排除中途退出的分配器，避免各处单独处理。上方比较之所以排除这些分配器，是因为它们只在较容易的子集上取平均，这一理由同样适用于其他分析。若只在集中度表中过滤，下方的预测来源极差仍会受这些不完整记录影响，却要拿去与过滤后计算的极差比较；不完整的组合还可能进入最后的领先者名单。
if INCOMPLETE_ALLOCATORS:
    allocation_rows = allocation_rows.filter(~pl.col("allocator").is_in(INCOMPLETE_ALLOCATORS))
if allocation_rows.is_empty():
    raise RuntimeError("no allocation row carries both a stored specification and a source")

# %% [markdown]
# 在极差对比下方，把相同的记录换一个方向交叉排列：每一行是一档集中度，每一列是一种分配器。持仓篮子很小时，权重方法几乎没有重新分配的空间。因此，在最集中的情况下各列数值应当趋近，随着篮子扩大应逐渐分开。若并非如此，说明分配器响应的因素不只是持仓之间有多大差异。

# %% tags=["results"]
by_source = allocation_rows.group_by("source").agg(pl.col("sharpe").mean().alias("avg_sharpe"))
allocator_span = _span.max() - _span.min()
source_span = by_source["avg_sharpe"].max() - by_source["avg_sharpe"].min()
# 显示文字：`{ordered.height}` 种分配器之间的平均夏普比率极差：`{allocator_span:.3f}`
print(f"spread in mean Sharpe across {ordered.height} allocators:         {allocator_span:.3f}")
# 显示文字：`{by_source.height}` 个预测来源之间的平均夏普比率极差：`{source_span:.3f}`
print(f"spread in mean Sharpe across {by_source.height} prediction sources: {source_span:.3f}")
# 显示文字：预测来源对表现的影响大于分配器
# 显示文字：分配器对表现的影响大于预测来源
print(
    "the prediction moved performance more than the allocator did"
    if source_span > allocator_span
    else "the allocator moved performance more than the prediction did"
)

concentration = (
    allocation_rows.drop_nulls(["top_k", "allocator"])
    .group_by("top_k", "allocator")
    .agg(pl.col("sharpe").mean().alias("avg_sharpe"))
    .sort("top_k", "allocator")
)
if concentration.is_empty():
    raise RuntimeError("no allocation row declares both a concentration and an allocator")
# 显示文字：按集中度和分配器分组的平均夏普比率：
print("\nMean Sharpe by concentration and allocator:")
print(concentration.pivot(on="allocator", index="top_k", values="avg_sharpe"))

# %% [markdown]
# <a id="the-leading-combinations"></a>
#
# ### 领先组合

# %% tags=["results"]
# 先从整个晋级分配阶段取得较长的排名，再限定为已完成全部网格的分配器，避免提前截断的分配器凭较容易的已完成子集登顶。过滤后再取前十；若先取十条再过滤，前十中每有一条遭排除，最终结果就会少一条。
#
# 合并后重新排序，因为半连接不保证顺序。它按连接操作产生的顺序返回左表中匹配的行，若直接对未排序的结果取 `head(10)`，只能得到任意十条合资格记录，无法保证是表现最好的十条。
_leaders = explorer.best(
    stage="allocation", top_n=100000, label=LABEL, prediction_hashes=ADVANCED_PREDICTIONS
)
if INCOMPLETE_ALLOCATORS:
    _leaders = _leaders.join(
        allocation_rows.select("backtest_hash"), on="backtest_hash", how="semi"
    ).sort("sharpe", descending=True, nulls_last=True)
_leaders.head(10).select("source", "signal_method", "sharpe", "cagr", "max_drawdown")

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 阅读结果时要注意什么
#
# **分配器不能选择资产。** 这里的每种方案都为同一预测排名选出的前 k 只基金分配权重，并按同一日程调仓。上表中两行结果之间的差异完全来自资金如何在信号已选中的基金之间分配。因此，篮子里的基金彼此有多大差异，决定了分配器所能发挥作用的上限。
#
# **集中度是在分配器介入之前做出的投资组合决策。** 持有五只基金还是二十只基金，会改变入选的基金、排名信息的利用程度，以及加权方案能够在多大程度上改变结果。这里对集中度进行扫描，因为“分配器是否重要”这个问题在各档集中度下的答案不同。
#
# **均值方差是唯一一种计算开销随篮子规模增长的方案。** 扫描的主要耗时在于利用滚动窗口估计协方差矩阵并对其求逆。矩阵的估计误差也解释了为何这种方法相对简单方案的理论优势往往未能实现。上文的预算检查用于控制运行开销，不评价方法优劣。
#
# **已知局限。** 这里的夏普比率均未扣除各方案之间的成本差异。即使篮子成分稳定，重新平衡内部权重的方案也比不做这种再平衡的方案交易得更多。本阶段尚未计入这部分额外交易的成本，相关核算在 [`17_costs`](17_costs.ipynb) 中进行。波动率窗口已预先设定，未做调优。所有测量均使用验证折，全程未查看留出集。

# %% [markdown]
# **下一步**：[`16_risk_management`](16_risk_management.ipynb) 为本阶段的领先组合叠加持仓级和组合级风险规则。随后，[`17_costs`](17_costs.ipynb) 根据实测结果，在叠加风控的版本与未叠加风控的版本之间选出表现较好的一方，对其扫描成本参数网格。
