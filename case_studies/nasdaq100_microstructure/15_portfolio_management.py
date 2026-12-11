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
# <a id="nasdaq-100-microstructure-portfolio-allocator-sweep"></a>
#
# # NASDAQ-100 微观结构：投资组合：配置方法遍历比较
#
# **第 17 章 — 投资组合构建**
#
# 本笔记本在**全股票池**上遍历**排名靠前的预测 × TOP_K 集中度 × 配置方法**的组合，探讨一个具体问题：第 16 章（第一幕）已经表明，每根 K 线都调仓的策略无法抵消交易成本，投资组合构建能挽救它吗？每种组合都针对基线阶段排名靠前的预测，用 `equal_weight`、`score_weighted` 或 `inverse_vol` 重新确定头寸大小，每根 15 分钟 K 线都在全部 113 只股票中重新调仓。
#
# 下文的结果表明，答案是否定的：每种配置方法的夏普比率都远低于零。与换手问题相比，配置方法和持仓集中度的影响都是**次要的**。真正制约策略的是交易频率，而非持仓权重的分配方式。成本可行的策略载体（第 16 章第 4 节）在*信号*阶段通过持仓槽位机制控制换手。该机制本身就是确定头寸大小的规则，因此不参与本次配置方法比较。本笔记本由此说明常规配置方法为何无法解决这里的问题，并引出第 18 章的成本可行性筛选和调仓频率分析。
#
# 第 1–2 节生成全股票池的配置回测结果（写入注册表）。第 3 节通过 `BacktestExplorer` 查询注册表，可独立重跑。
#
# **学习目标：**
# 1. 遍历基线阶段排名靠前的预测 × 集中度水平 × 配置方法的组合
# 2. 在计入日内交易成本的条件下，比较等权、得分加权和波动率倒数加权三种头寸配置方法
# 3. 说明在 15 分钟的调仓间隔下，配置方法的影响小于交易频率的影响
#
# **对应书中章节：** 第 17 章，第 17.2–17.8 节
#
# **前提条件：** 已完成第 16 章的回测，并已将结果存入 `registry.db`。

# %%
# 中文说明
# NASDAQ-100 微观结构：投资组合：配置方法遍历比较。
"""NASDAQ-100 Microstructure: Portfolio: Allocator Sweep."""

import time

from case_studies.research import open_study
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
from case_studies.utils.notebook_contracts import excluded_families
from case_studies.utils.registry import read_predictions, resolve_best_predictions
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_expensive_allocators_skip,
    get_top_k_values_for,
    get_top_n_predictions,
    get_universe_filters_for,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
MAX_SYMBOLS = 0
# 设置 CASE_STUDY_ID 后，从 setup.yaml::backtest.sweep.expensive_allocators_skip 读取默认值。
# papermill 仍可在注入参数时覆盖该值。
SKIP_EXPENSIVE_ALLOC = None
TOP_N_PREDICTIONS = None
# 这两个变量都要在这里绑定，尽管下文不会读取它们。测试框架据此强制使用预览模式并提供工作区，
# 因为 `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 查找的正是这对变量。
# 缺少它们时，正式运行分支会在原处重新生成产物，
# 而这需要指向生成产物的符号链接，CI 检出的代码中没有这些链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 先打开本案例，再解析任何路径或读取注册表。打开案例会启用一个根目录，并在整个进程内重设 `ML4T_OUTPUT_DIR`。此后，所有 `get_case_study_dir` 调用、预测读取和注册表写入都根据该变量解析路径。如果在这一行之前绑定 `CASE_DIR`，它会指向已发布的注册表，而本笔记本却写入工作区，读写路径始终对不上。这样一来，遍历时查不到任何已登记的结果，凡是按另一个根目录中的哈希值读取数据，也都会得到空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
if SKIP_EXPENSIVE_ALLOC is None:
    SKIP_EXPENSIVE_ALLOC = get_expensive_allocators_skip(CASE_STUDY_ID)
if not LABEL:
    LABEL = bt_config.primary_label

# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")
if excluded_families(CASE_STUDY_ID):
    # 显示文字：启用模型筛选：暂时排除 `{', '.join(sorted(excluded_families(CASE_STUDY_ID)))}`，等待修正后重跑
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-load-top-predictions-from-the-baseline-stage"></a>
#
# ## 1. 加载基线阶段排名靠前的预测
#
# 排名必须指定股票池，因为基线阶段包含两个股票池。`backtest.sweep.signal_passes` 在第 1 轮中，对每个符合条件的预测在成本可行股票池上评分，再在第 2 轮中，将得分最高的 `mechanism_top_n` 个预测放到全股票池上重跑。如果排名不指定股票池，就会对每个预测的所有回测结果取 `MAX(sharpe)`。这样，大多数预测按成本可行股票池上的得分排名，少数预测则按两个股票池中较高的得分排名，任取两行都未必是同一口径的度量。
#
# 这里指定成本可行股票池。`backtest.sweep.
# universe_filter` 将其指定为正式股票池，`17_costs` 和 `20_strategy_analysis` 也固定使用它。另一种做法是使用第 2 轮的结果，但这样只是缩小了问题的范围，并没有让比较更可靠。第 2 轮只涵盖 `mechanism_top_n` 个预测，因此排名只涉及八个预测，而且预筛选本来就是在成本可行股票池上进行的。在成本可行股票池上排名沿用同样的预筛选条件，并对所有符合条件的预测排序。
#
# **因此，这里有意用不同的股票池筛选预测和比较配置方法。** 先在本案例实际交易的股票池中选出排名最高的预测，再用这些预测在全股票池上遍历配置方法，因为本章研究的正是全股票池情形。这样做允许两个步骤使用不同的股票池，同时避免在同一排名中，把一个预测的全股票池结果与另一个预测的成本可行股票池结果相比较。
#
# 遍历配置方法时，使用 `equal_weight_top_k` 选股，每根 K 线都调仓，并重新回测这些预测。这里有意去掉槽位机制的换手控制，以便在朴素的逐 K 线调仓基线上比较配置方法。
#
# 去掉这项控制，本笔记本才能回答一个新问题。槽位机制为每个槽位分配固定权重，并按遍历参数 `hold_bars` 指定的时长持有。因此，用遍历配置本身的话说，槽位本身就是配置：同一条规则决定持有什么、持有多少以及持有多久。如果再对它遍历配置方法，就相当于在已经兼管权重的换手控制机制上再调整权重，解释各配置方法的差异时，所用基线也已经处理了换手问题。改在朴素的逐 K 线调仓基线上比较，就能单独考察权重分配，而这正是配置方法所做的唯一决策。

# %%
# 排名所用的股票池从 `17_costs` 和 `20_strategy_analysis` 共用的声明中读取，
# 无需在此手动填写，从而确保三处一致。本笔记本自身回测时交易的是另一个股票池：
# 下方的 `build_backtest_spec` 没有收到 `universe_filter` 参数，
# 因此它登记的每一行都是全股票池的结果。
# 上方的 Markdown 说明了两者不同的原因。
SELECTION_UNIVERSE = get_universe_filters_for(CASE_STUDY_ID)[0]

top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="signal",
    universe_filter=SELECTION_UNIVERSE,
    top_n=TOP_N_PREDICTIONS,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
)
if top_preds.is_empty():
    msg = (
        f"No baseline-stage backtests on the {SELECTION_UNIVERSE or 'full'} universe for "
        f"{CASE_STUDY_ID}/{LABEL}/validation, so there is nothing to allocate over. "
        "Every cell below is a no-op on an empty selection, which would register nothing "
        "and report a clean run. `backtest.sweep.signal_passes.baseline_universe` is what "
        "registers these rows; re-run 14_backtest."
    )
    raise RuntimeError(msg)
# 显示文字：在 `{SELECTION_UNIVERSE or 'full'}` 股票池上，按等权基线夏普比率排名前 `{len(top_preds)}` 的预测来源：
print(
    f"Top {len(top_preds)} prediction sources by equal-weight baseline Sharpe on the "
    f"{SELECTION_UNIVERSE or 'full'} universe:"
)
print(top_preds.select(["source", "sharpe"]))

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
n_assets = prices["symbol"].n_unique()
# 显示文字：价格数据：`{len(prices):,}` 行，`{n_assets}` 项资产
print(f"Prices: {len(prices):,} rows, {n_assets} assets")

# `MAX_SYMBOLS` 会缩小价格面板。此前，运行规格未声明这一变化，因此 `backtest_hash` 也没有反映它：
# 对同一组预测，缩小面板和使用完整面板得到的运行哈希相同，
# 后一次运行就会直接拿到前一次的结果，缩小面板也就失去了作用。
# 现在，在计算任何哈希之前先声明交易范围，缩小面板的运行就有了独立标识。
# `run_backtest` 根据声明核对价格面板，并将预测限制在该面板内，
# 因此遍历时实际排名的横截面与声明一致，
# 上方的 `n_assets` 描述的也是同一组资产。完整运行不作这项声明，
# 与此前逐字节一致。
# 缩小面板的运行属于预览运行。正式运行层级拒绝这种运行，以免缩小范围的结果进入本书数据所用的注册表，
# 也避免两种结果进入同一注册表后被放在一起排名。
# `resolve_best_predictions` 对一个预测的所有回测取 MAX(sharpe)，
# 只用少数股票得到的夏普比率可能会让某个配置排在用完整面板评估的配置之前。
# `us_equities_panel` 的第 16 至 19 个笔记本已经以这种方式拒绝该参数。
# `canonically_refused_parameters` 从源码中识别这一限制，
# 因此正式运行的测试夹具会移除这个参数，
# 以免将一个会在首个单元格触发异常的参数传入笔记本。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None


# %% [markdown]
# <a id="2-allocation-sweep"></a>
#
# ## 2. 遍历配置方法
#
# 对每个（预测 × TOP_K × 配置方法）组合，将资产配置参数加入策略规格，再调用 `run_backtest()`。规格哈希会自动将这些回测与基线阶段的回测区分开来。
#
# **本组合同时持有多头和空头头寸，这决定了下述每种配置方法的运作方式。**
# `get_backtest_config("nasdaq100_microstructure").long_short` 的值为 `True`，笔记本将它同时传入信号规格和配置规格。因此，每个决策时点都会选出**两组**股票，每组 `TOP_K` 只：做多排名最高的一组，做空排名最低的一组。这里的每种配置方法都对多空两侧**分别**归一化：多头权重之和为 +1，空头权重之和为 -1。下文所说的“入选股票”均指其中一侧。
#
# **本次比较的三种配置方法及其各自的决策。** 三种方法接收的都是排名两端相同的两组股票，区别仅在于为每只股票分配的权重：
#
# - **`equal_weight`** 直接传递权重：配置分支原样返回收到的权重。该方法名称所指的等权配置在前一阶段就已完成。本次遍历采用 `equal_weight_top_k` 选股规则重新回测预测，该规则将每一侧的权重平均分给该侧的各只股票。因此，这一组对应的就是字面意义上的原假设：组合未经任何配置方法调整，排名第一和排名第 `TOP_K` 的股票头寸一样大。
# - **`score_weighted`** 按预测得分的绝对值成比例地确定每只股票的头寸大小，因此起作用的除了得分顺序，还有得分大小。这比 `equal_weight` 对模型提出了更强的要求：除了排序正确，预测值还须校准得足够好，使两倍的得分值得投入两倍的资金。取各只股票得分的绝对值，在多空各侧内分别归一化，得到权重。如果某一决策时点某侧的得分绝对值之和为零，该侧就回退到等权配置。
# - **`inverse_vol`** 按每只股票自身近期已实现波动率的倒数确定头寸大小，因此波动较小的股票比波动较大的股票分得更多资金。除了股票是否入选，这种方法不使用预测的任何信息，读取的量来自价格序列。`config/setup.yaml` 中的 `allocator_lookback` 设置估计波动率的窗口，其单位是价格数据表的行数，而非用于决策的 K 线根数。价格表每分钟一行，配置方法直接按行滚动计算，不做重采样，因此 520 表示 **520 分钟，约 1.3 个交易日**，而按十五分钟一根 K 线来理解则会误以为是一个月。这是唯一决定个股头寸对其自身波动率反应速度的设置；取 1.3 个交易日时，反应很快。
#
# 因此，这三种方法在信息使用上确有区别：一种完全不使用信号的大小，一种充分利用信号的大小，还有一种以价格序列的特征取而代之。
#
# 另有两种配置方法需要上述三种方法都不需要的信息：它们需要持仓股票之间完整的协方差矩阵或相关矩阵，仅有各只股票自身的指标并不足够。`mvo_ledoit_wolf` 用 Ledoit-Wolf 收缩法估计矩阵，`hrp` 则利用滚动窗口内的相关性进行聚类。估计矩阵所用的正是策略交易的短周期收益率，而待估计的矩阵元素远多于收益率序列所提供的独立观测值。因此，这类矩阵估计存在个股波动率估计所没有的噪声，而且在完整历史区间内反复计算的开销很大。
#
# `risk_parity` 因名称而被归入这组，实际上并不属于这一类。`compute_risk_parity_weights` 按波动率倒数的 1.5 次幂加权，完全不读取协方差，而是用该指数近似反映波动率与相关性之间的经验关系。它与 `inverse_vol` 一样，只使用个股层面的量，因此计算成本也很低。基于上述两点，本案例没有声明这些额外的方法。`config/setup.yaml` 中的 `backtest.sweep.allocators` 只列出了前述三种方法，因此下方的 `SKIP_EXPENSIVE_ALLOC` 所筛选的列表本来就不含这些额外方法。这项筛选供确实声明了相应方法的案例使用，在这里不起作用。
#
# **`TOP_K` 是另一个比较维度，它决定集中度，而非加权方式。** 它表示每一侧的股票数量，因此组合最多持有 `2 * TOP_K` 只股票。`TOP_K` 较小时，多空两侧都集中于排名的极端位置，此时模型最有把握，持仓也最不分散。取值较大时，两侧都向横截面的中部延伸，到了那里，排名已很难区分各只股票。
#
# 将这一参数与配置方法一起遍历，是因为两者存在交互作用，但作用方向无法预先断定。`score_weighted` 与 `equal_weight` 的差异取决于**同一侧内**入选股票的得分有多分散，仅凭该侧的持股数量无法确定：五只得分接近的股票获得的权重也接近，而纳入较低分股票、将持股数扩大到二十只后，得分就更分散了。`TOP_K` 会扩大还是缩小两种方法的差距，要看下文的结果。
#
# 这个参数网格比较的是同一交易规则下的不同配置方法，比较范围仅限于此。这里的每种配置都在每个决策时点对全股票池重新调仓，因此它们都承担相同的换手。加权方案会在头寸之间重新分配资金，但不会改变这些头寸的换手频率。

# %%
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
# 显示文字：TOP_K 参数网格：`{TOP_K_VALUES}`（股票池：`{n_assets}` 项资产）
print(f"TOP_K grid: {TOP_K_VALUES} (universe: {n_assets} assets)")

_ALL_ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)

_EXPENSIVE = {"mvo_ledoit_wolf", "hrp"}
if SKIP_EXPENSIVE_ALLOC:
    ALLOC_CONFIGS = [a for a in _ALL_ALLOC_CONFIGS if a["method"] not in _EXPENSIVE]
    # 显示文字：跳过计算开销大的配置方法（`{', '.join(_EXPENSIVE)}`）：基于 `{len(prices):,}` 行价格数据（`{n_assets}` 只股票）估计协方差，计算成本过高
    print(
        f"Skipping expensive allocators ({', '.join(_EXPENSIVE)}): covariance "
        f"estimation over {len(prices):,} price rows ({n_assets} symbols) is prohibitive"
    )
else:
    ALLOC_CONFIGS = _ALL_ALLOC_CONFIGS

n_total = len(top_preds) * len(TOP_K_VALUES) * len(ALLOC_CONFIGS)
# 显示文字：回测总数：`{len(top_preds)}` 组预测 × `{len(TOP_K_VALUES)}` 个 top_k 取值 × `{len(ALLOC_CONFIGS)}` 种配置方法 = `{n_total}`
print(
    f"Total backtests: {len(top_preds)} preds × {len(TOP_K_VALUES)} top_k × "
    f"{len(ALLOC_CONFIGS)} allocs = {n_total}"
)

# %% [markdown]
# <a id="run-allocation-backtest-for-a-single-configuration"></a>
#
# ### 对单个配置运行资产配置回测
#
# 辅助函数负责构建回测规格并运行回测。成功时返回 (sharpe, elapsed)，失败时返回 None。跟踪 MVO 的时间预算，以便跳过运行缓慢的配置方法。


# %%
def run_alloc_backtest(pred_hash, source, top_k, alloc, predictions, state):
    # 中文说明
    # 运行一次资产配置回测，并更新记录遍历状态的计数器。
    """Run one allocation backtest and update sweep state counters."""
    alloc_name = alloc["method"]
    if state["skip_mvo"] and alloc_name in ("mvo", "mvo_ledoit_wolf"):
        return

    state["n_done"] += 1
    n_done = state["n_done"]

    spec = build_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        prices=prices,
        traded_universe=TRADED_UNIVERSE,
        prediction_hash=pred_hash,
        initial_cash=bt_config.initial_cash,
        chapter="ch17",
        label=LABEL,
        signal={"method": "equal_weight_top_k", "top_k": top_k, "long_short": bt_config.long_short},
        allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
    )

    is_mvo = alloc_name in ("mvo", "mvo_ledoit_wolf")
    t0 = time.monotonic()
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
        elapsed = time.monotonic() - t0

        if is_mvo and not state["skip_mvo"]:
            projected = (time.monotonic() - state["sweep_start"]) + elapsed * (
                len(top_preds) * len(TOP_K_VALUES) - 1
            )
            if projected > BUDGET_SECONDS:
                # 显示文字：>> 跳过后续 MVO 回测 — 预计耗时 `{projected / 60:.0f}` 分钟，超出预算
                print(f"    >> Dropping MVO — projected {projected / 60:.0f}m exceeds budget")
                state["skip_mvo"] = True

        sharpe = result.metrics.get("sharpe", 0)
        # 显示文字：[`{n_done}`/`{n_total}`] k=`{top_k}` `{source}` × `{alloc_name}`：夏普比率=`{sharpe:.3f}`
        print(f"  [{n_done}/{n_total}] k={top_k} {source} × {alloc_name}: Sharpe={sharpe:.3f}")
    except Exception as e:
        state["n_failed"] += 1
        # 显示文字：[`{n_done}`/`{n_total}`] k=`{top_k}` `{source}` × `{alloc_name}`：失败 — `{e}`
        print(f"  [{n_done}/{n_total}] k={top_k} {source} × {alloc_name}: FAILED — {e}")


# %%
BUDGET_SECONDS = 3600
state = {"n_done": 0, "n_failed": 0, "skip_mvo": False, "sweep_start": time.monotonic()}

for top_k in TOP_K_VALUES:
    print(f"\n--- TOP_K = {top_k} ---")
    for pred_row in top_preds.iter_rows(named=True):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]
        predictions = read_predictions(CASE_STUDY_ID, pred_hash)
        for alloc in ALLOC_CONFIGS:
            run_alloc_backtest(pred_hash, source, top_k, alloc, predictions, state)

elapsed_min = (time.monotonic() - state["sweep_start"]) / 60
# 显示文字：遍历完成，耗时 `{elapsed_min:.1f}` 分钟（已执行 `{state['n_done']}` 次，失败 `{state['n_failed']}` 次）
print(
    f"\nSweep completed in {elapsed_min:.1f} minutes ({state['n_done']} done, {state['n_failed']} failed)"
)

# %% [markdown]
# <a id="3-allocation-analysis"></a>
#
# ## 3. 配置分析
#
# 本节为**只读**操作，通过 `BacktestExplorer` 查询注册表，可独立重跑，无需重新遍历。
#
# 核心问题是：在全股票池上，配置方法的选择能否改变结果，还是所有方法都会面临同样的结局？对于高换手的日内策略，持有期的影响远大于加权方案。因此，与逐 K 线调仓和槽位机制之间的差距相比，各配置方法之间的差异很小。成本分析笔记本会量化这一点。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %% [markdown]
# <a id="allocator-comparison"></a>
#
# ### 配置方法比较
#
# 下图给出每种配置方法在所有 TOP_K 取值和所有预测上的平均夏普比率。每个条形都远在零值左侧，区别仅在于负值的大小。这些方法的排序（得分加权相对最好，波动率倒数加权最差）影响有限，主因是它们都在全股票池上逐 K 线换手。这证实，一旦某个交易频率下的成本已高到策略无法抵消，调整配置方法也无济于事。

# %%
alloc_comparison = explorer.compare_allocators()
print(alloc_comparison)

# %%
import matplotlib.pyplot as plt

from utils.style import show_with_alt

if not alloc_comparison.is_empty():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(alloc_comparison["allocator"].to_list(), alloc_comparison["avg_sharpe"].to_list())
    # 显示文字：平均夏普比率
    ax.set_xlabel("Average Sharpe")
    # 显示文字：`{CASE_STUDY_ID}`：各配置方法的平均夏普比率
    ax.set_title(f"{CASE_STUDY_ID}: Mean Sharpe by Allocator")
    # 不调用 `tight_layout()`：`utils/style` 和 `matplotlibrc` 都已设置
    # `figure.constrained_layout.use`，调用该函数会触发警告，并与正在运行的布局引擎冲突。
    # 使用 `show_with_alt` 代替 `fig.show()`，因为后者在非交互式后端上
    # 会警告无法显示画布，而且发布的图没有替代文本。
    # 本案例中已标记为 `done` 的六个笔记本都采用这两项做法。
    #
    # 替代文本描述图表结构，不写具体排名。哪种配置方法领先取决于注册表中的结果，
    # 重建注册表可能使排名逆转，而重建过程不会更新替代文本。
    # 如果在这里写明排序，它可能悄然过时，
    # 而无法看到图表的读者恰恰只能依靠这段文字。
    # 显示文字：各配置方法平均夏普比率的水平条形图。纵轴列出配置方法，每种方法对应一个条形。条形长度表示该方法在所有采用它的配置中的平均夏普比率，数值从横轴读取。零值左侧的条形表示该方法的平均夏普比率为负。
    show_with_alt(
        fig,
        "Horizontal bar chart of mean Sharpe by allocator. One bar per allocator named on "
        "the vertical axis; bar length is that allocator's average Sharpe across the "
        "configurations it was run on, read on the horizontal axis. Bars left of zero are "
        "allocators whose average is negative.",
    )

# %% [markdown]
# <a id="the-strongest-allocation-combinations"></a>
#
# ### 表现最好的配置组合
#
# 以下是得分最高的预测、持仓数量和配置方法组合。成本分析笔记本将以这些组合作为输入，遍历不同的调仓间隔，考察按同一排名以不同频率交易的结果。本节不做选择。

# %%
top10 = explorer.best(stage="allocation", top_n=10)
print(top10.select("source", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **配置方法决定头寸大小，不决定换手频率。** 网格中的所有配置都在相同的时点调仓，因此它们的差别在于资金如何分配到各个头寸。当换手成本主导结果时，重新分配头寸权重无法弥补这项成本，比较配置方法所衡量的只是次要影响。
#
# 2. **基于协方差的配置依赖矩阵估计，而数据未必足以支撑这种估计。** 均值–方差方法和层次风险平价方法都需要资产之间的相关矩阵。用短周期收益率估计的矩阵噪声很大。基于这种相关性估计来加权，并不比等权更有依据，只是误差的形式不同，计算开销也更大。
#
# 3. **持仓数量决定集中度。** 持有更多股票，会将同样的资金摊薄。无论对某个头寸的判断是否正确，该头寸对组合的影响都会减小，同时产生交易成本的头寸数量也会增加。持仓数量会改变结果，却没有解决主导结果的问题。
#
# 4. **配置决策位于成本问题的下游。** 确定头寸大小只能分配信号和交易规则留下的部分。直接影响成本的是策略的交易频率，成本分析笔记本遍历的正是这一变量。
#
# **已知局限**：这里的所有结果都基于全股票池和同一个调仓频率计算，因此只能说明这些条件下的配置效果。默认排除基于协方差的配置方法；将其纳入只需更改配置，所比较的问题仍然相同。
