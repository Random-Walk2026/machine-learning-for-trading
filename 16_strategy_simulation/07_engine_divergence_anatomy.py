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
# <a id="anatomy-of-engine-divergence"></a>
#
# # 回测引擎结果差异剖析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 两个回测引擎即使收到相同的信号，也会得出不同的业绩记录，原因很少出在信号上。差异来自交易执行中的选择：调仓时先处理买单还是卖单，持仓股数能否有小数，是否预留现金支付佣金。大多数库都替你做了这些决定，却很少明说。
#
# `BacktestConfig` 为每项选择都提供了具名字段，因此本笔记本可以固定策略，每次只改变其中一项。这样就能量化“两个引擎的结果不同”：多少差异来自股数取整，多少来自现金缓冲，多少来自两者的相互作用，还有多少无法由这些因素解释。
#
# 四项结果中，有一项测得的影响为零，其价值并不亚于另外三项：即使配置允许更改某个设置，也可能根本触发不了它，因为它所控制的事项已经由经纪商模块上游的组件决定了。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 建立一套用于对照的基准配置，逐一明确指定执行字段，确保日后库的默认值发生变化时，实验不会在你不知情的情况下随之改变。
# - 每次只改变一个执行字段，用期末价值的美元差额和实际成交笔数衡量其影响。
# - 在把结果归因于某个设置之前，检查它是否确实作用于预期的代码路径。
# - 解读各项效应之和与总效应不一致的分解结果：既分别测量各项效应，也测量它们的合并效应，并量化残差，而非将其视为错误。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 16 章第 16.3 节（回测引擎比较）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - [`06_linear`](../case_studies/etfs/06_linear.ipynb) 生成本笔记本读取的 ETF 预测结果。这里不重新拟合模型，所用信号均已预先算好，并在整个实验中保持固定。
# - `06_framework_parity` 展示了同样两种实现之间的差距，但未对其进行分解。

# %%
# 中文说明
# 回测引擎结果差异剖析——执行机制如何改变回测结果。
"""Anatomy of Engine Divergence - how execution mechanics change backtest results."""

import copy
from datetime import datetime

import matplotlib.pyplot as plt
import polars as pl
from ml4t.backtest import BacktestConfig, DataFeed, Engine
from ml4t.backtest.config import (
    CommissionType,
    ExecutionMode,
    ExecutionPrice,
    FillOrdering,
    RebalanceMode,
    ShareType,
    SlippageType,
)
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from validation.adapters.ml4t_adapter import (
    PrecomputedWeightStrategy,
    _align_prices_to_weight_window,
    _convert_result,
    _filter_late_assets,
)
from validation.adapters.vectorbt_adapter import run_vectorbt
from validation.weights import load_case_study_data

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY = "etfs"
LABEL = "fwd_ret_21d"
INITIAL_CASH = 1_000_000

# %% [markdown]
# <a id="1-load-the-shared-signal"></a>
#
# ## 1. 加载共用信号
#
# 预测结果来自 ETF 线性模型流程的验证窗口，直接读取，无需重新计算。在构建任何投资组合之前，先把可交易资产范围限定为在首个信号日已有历史价格的资产。这样，后续所有配置都不会中途增加或移除资产，各次回测之间的差异也就不可能来自资产范围。
#
# 本笔记本固定以下设置：
#
# **案例研究与标签。** 两者决定读取哪份预测结果。这一选择会影响下文每个数值的大小，却不会影响各项比较，因为所有配置读取的都是同一份预测结果。
#
# **初始资金。** 这是唯一会改变比较结论的设置。对每笔交易而言，整股取整造成的美元偏差是固定的，账户规模越大，这项偏差占账户价值的比例就越小。因此，账户规模决定了按整股确定仓位究竟只是取整细节，还是实际约束。

# %%
prices, signals, initial_weights, meta = load_case_study_data(CASE_STUDY, LABEL)
cost_rate = meta["cost_bps"] / 10_000

if initial_weights.empty:
    raise RuntimeError(
        "No validation weights were produced for this case study. "
        "Run the prerequisite prediction pipeline before executing this notebook."
    )

# 显示文字：案例研究：`{meta['case_study']}`
print(f"Case Study: {meta['case_study']}")
# 显示文字：标签：`{meta['label']}`（线性模型预先计算的验证集预测值）
print(f"Label: {meta['label']} (pre-computed linear validation predictions)")
# 显示文字：信号覆盖范围：`{meta['n_assets']}` 项资产，`{meta['n_signal_dates']}` 个信号日
print(f"Signal universe: {meta['n_assets']} assets, {meta['n_signal_dates']} signal dates")
# 显示文字：成本：`{meta['cost_bps']}` 个基点（`{cost_rate:.4f}`）
print(f"Cost: {meta['cost_bps']} bps ({cost_rate:.4f})")
# 显示文字：期间：`{initial_weights.index[0].date()}` 至 `{initial_weights.index[-1].date()}`
print(f"Period: {initial_weights.index[0].date()} to {initial_weights.index[-1].date()}")

# %% [markdown]
# <a id="turn-predictions-into-target-weights"></a>
#
# ### 将预测值转换为目标权重
#
# 对横截面资产排序时，需要明确规定在排名无法区分资产时如何处理。若不明确这项规则，同一段代码运行两次就可能持有不同的投资组合。有两种情况需要处理。
#
# 如果某个横截面上所有资产的预测值都相同，就根本没有排名可言。排序结果只会保留各行碰巧出现的顺序，因此选取排在最前面的部分资产，选到哪些完全取决于文件中的行序。本笔记本在这些日期等权持有全部可交易资产，并统计这样的日期有多少，让读者了解它们在样本中占多大比重。
#
# 如果有资产并列在最高五分位组的入选边界两侧，排名本身有意义，只是边界不明确。将 `symbol` 作为第二排序键，按升序排列，每次运行就能以相同方式处理并列。


# %%
def select_cross_section(cross_section, tradable_assets):
    # 中文说明
    # 按前述确定性并列处理规则，在一个横截面中选择资产。
    """Select one cross-section using the disclosed deterministic tie policy."""
    ranked = cross_section.sort(["prediction", "symbol"], descending=[True, False])
    top_n = max(1, ranked.height // 5)
    if ranked["prediction"].n_unique() == 1:
        return tradable_assets, True, False

    cutoff = ranked["prediction"][top_n - 1]
    above = ranked.filter(pl.col("prediction") > cutoff).height
    at_or_above = ranked.filter(pl.col("prediction") >= cutoff).height
    cutoff_tie = above < top_n < at_or_above
    return ranked["symbol"].head(top_n).to_list(), False, cutoff_tie


# %%
def form_tie_aware_weights(signals, tradable_assets, min_assets):
    # 中文说明
    # 应用不受输入排列顺序影响的横截面资产选择规则。
    """Apply a permutation-invariant cross-sectional selection policy."""
    selections = []
    all_equal_dates = 0
    cutoff_tie_dates = 0
    for timestamp in signals["timestamp"].unique().sort():
        cross_section = signals.filter(pl.col("timestamp") == timestamp)
        if cross_section.height < min_assets:
            continue
        selected, all_equal, cutoff_tie = select_cross_section(cross_section, tradable_assets)
        all_equal_dates += int(all_equal)
        cutoff_tie_dates += int(cutoff_tie)
        weight = 1.0 / len(selected)
        selections.append(
            pl.DataFrame(
                {"timestamp": [timestamp] * len(selected), "symbol": selected}
            ).with_columns(pl.lit(weight).alias("weight"))
        )
    selected_long = pl.concat(selections)
    weights = selected_long.pivot(on="symbol", index="timestamp", values="weight").sort("timestamp")
    missing = [symbol for symbol in tradable_assets if symbol not in weights.columns]
    weights = weights.with_columns(*(pl.lit(0.0).alias(symbol) for symbol in missing))
    weights_pd = weights.select("timestamp", *tradable_assets).to_pandas().set_index("timestamp")
    return weights_pd.fillna(0.0), all_equal_dates, cutoff_tie_dates


# %% [markdown]
# `build_tradable_weights` 在应用选择规则之前固定可交易资产范围，随后消除用一除以资产数量所留下的浮点残差。残差只有 10^16 分之几，在其他场合无关紧要，但如果某行权重之和略小于一，引擎的实际持仓就会略低于目标。这里比较的是引擎之间几个基点的差异，因此必须消除这点残差。做法是将残差加到一项已持有资产的权重上，并按资产代码排序选定该资产，保证每次运行选到同一项。


# %%
def build_tradable_weights(prices, signals, seed_weights, min_assets):
    # 中文说明
    # 在构建投资组合之前固定可交易资产范围，并将每行权重归一化。
    """Fix the tradable universe before portfolio formation and normalize each row."""
    prices_f, seed_weights_f = _filter_late_assets(prices, seed_weights)
    tradable_assets = sorted(prices_f["symbol"].unique().to_list())
    signals_f = signals.filter(pl.col("symbol").is_in(tradable_assets))
    weights_f, all_equal_dates, cutoff_tie_dates = form_tie_aware_weights(
        signals_f, tradable_assets, min_assets
    )
    weights_f = weights_f.div(weights_f.sum(axis=1), axis=0)

    residual = 1.0 - weights_f.sum(axis=1)
    for timestamp, adjustment in residual.items():
        anchor = weights_f.loc[timestamp][weights_f.loc[timestamp] > 0].index[0]
        weights_f.at[timestamp, anchor] += adjustment

    removed_assets = sorted(set(seed_weights.columns) - set(seed_weights_f.columns))
    prices_f, weights_f = _align_prices_to_weight_window(prices_f, weights_f)
    tie_policy = {"all_equal": all_equal_dates, "cutoff_ties": cutoff_tie_dates}
    return prices_f, weights_f, removed_assets, tie_policy


# %% [markdown]
# 下面用代码实际检查这一条件：基准配置中每行权重之和都必须恰好等于一，只要有一行不满足，运行就会停止。还要看输出中预测值全部相等的日期数。在这些日期，模型未能区分任何资产，组合持有全部可交易资产。如果这样的日期占比很高，下面的比较就有一部分是在比较等权调仓的结果。

# %%
prices_f, weights_f, removed_assets, tie_policy = build_tradable_weights(
    prices, signals, initial_weights, meta["min_assets"]
)
baseline_weight_sums = weights_f.sum(axis=1)
if not baseline_weight_sums.eq(1.0).all():
    raise RuntimeError("Tradable-universe target weights are not fully invested")

# 显示文字：参与比较的资产：`{weights_f.shape[1]}` 项
print(f"Comparison universe: {weights_f.shape[1]} assets")
# 显示文字：因价格历史起始较晚而排除的资产：`{(', '.join(removed_assets) if removed_assets else 'none')}`
print(f"Excluded late starters: {', '.join(removed_assets) if removed_assets else 'none'}")
# 显示文字：可执行交易的窗口：`{weights_f.index[0].date()}` 至 `{weights_f.index[-1].date()}`
print(f"Executable window: {weights_f.index[0].date()} to {weights_f.index[-1].date()}")
# 显示文字：预测值全部相等、持有全部资产的日期数：`{tie_policy['all_equal']}`
print(f"All-equal dates using the full universe: {tie_policy['all_equal']}")
# 显示文字：入选边界出现并列并按资产代码确定次序的日期数：`{tie_policy['cutoff_ties']}`
print(f"Cutoff ties resolved by symbol: {tie_policy['cutoff_ties']}")
# 显示文字：基准配置的总权重范围：`{baseline_weight_sums.min():.6f}` 至 `{baseline_weight_sums.max():.6f}`
print(
    f"Baseline allocation range: {baseline_weight_sums.min():.6f} "
    f"to {baseline_weight_sums.max():.6f}"
)


# %% [markdown]
# `run_with_config` 使用 `BacktestConfig` 运行采用预计算权重的策略，并返回标准化结果。后续单元格以不同配置调用它，每次单独考察一种执行机制。


# %%
def run_with_config(config, target_weights=weights_f):
    # 中文说明
    # 使用显式指定的 BacktestConfig 运行 ml4t-backtest，并返回 BacktestResult。
    """Run ml4t-backtest with explicit BacktestConfig and return BacktestResult."""
    allow_frac = config.share_type == ShareType.FRACTIONAL
    rebalance_cfg = RebalanceConfig(
        allow_fractional=allow_frac,
        min_trade_value=0.0,
        min_weight_change=0.0,
        rebalance_mode=config.rebalance_mode,
    )

    weight_dict: dict[datetime, dict[str, float]] = {}
    for ts in target_weights.index:
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        row = target_weights.loc[ts]
        w = {c: float(row[c]) for c in target_weights.columns if row[c] > 0}
        if w:
            weight_dict[ts_dt] = w

    executor = TargetWeightExecutor(config=rebalance_cfg)
    strategy = PrecomputedWeightStrategy(weight_dict, executor)
    feed = DataFeed(prices_df=prices_f)
    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()
    return _convert_result(result, config.preset_name or "custom", config.initial_cash)


# %% [markdown]
# `metrics_row` 从 `BacktestResult` 中提取可比较的字段，用于生成每次比较后的 DataFrame 汇总表。


# %%
def metrics_row(r):
    # 中文说明
    # 从 BacktestResult 中提取关键指标。
    """Extract key metrics from a BacktestResult."""
    return {
        "final_value": round(r.final_value),
        "return_pct": round(r.total_return * 100, 2),
        "sharpe": round(r.metrics.get("sharpe", 0), 3),
        "max_dd_pct": round(abs(r.metrics.get("max_drawdown", 0)) * 100, 2),
        "trades": r.n_trades,
        "commission": round(r.metrics.get("total_commission", 0)),
    }


# %% [markdown]
# <a id="2-the-controlled-reference"></a>
#
# ## 2. 用于对照的基准配置
#
# 下文所有测量都以同一套配置为基准。每个字段都显式赋值，即使取值与库的默认值相同也不例外。这样做是因为预设配置可能变化，继承预设配置的实验会在库发生变化时悄然改变。
#
# 基准配置按下一根 K 线的开盘价成交，允许交易零股，先处理退出订单再处理入场订单，根据同一份交易前快照计算调仓目标，并按成交金额的一定比例收取佣金。实验关闭了滑点，因此每项比较的成本都只有佣金，变体的结果不会同时受两种成本因素影响。


# %%
def make_reference():
    # 中文说明
    # 创建各字段均显式指定的对照基准配置。
    """Create the explicit controlled-reference configuration."""
    config = BacktestConfig.from_preset("default")
    config.initial_cash = INITIAL_CASH
    config.commission_type = CommissionType.PERCENTAGE
    config.commission_rate = cost_rate
    config.slippage_type = SlippageType.NONE
    config.slippage_rate = 0.0
    config.execution_mode = ExecutionMode.NEXT_BAR
    config.execution_price = ExecutionPrice.OPEN
    config.share_type = ShareType.FRACTIONAL
    config.fill_ordering = FillOrdering.EXIT_FIRST
    config.rebalance_mode = RebalanceMode.SNAPSHOT
    return config


baseline_config = make_reference()
r_baseline = run_with_config(baseline_config)
eq_base = r_baseline.equity_curve

# 显示文字：对照基准：
print("Controlled reference:")
# 显示文字：期末价值：  $`{r_baseline.final_value:,.0f}`
print(f"  Final Value:  ${r_baseline.final_value:,.0f}")
# 显示文字：总收益率： `{r_baseline.total_return:.2%}`
print(f"  Total Return: {r_baseline.total_return:.2%}")
# 显示文字：夏普比率：       `{r_baseline.metrics.get('sharpe', 0):.3f}`
print(f"  Sharpe:       {r_baseline.metrics.get('sharpe', 0):.3f}")
# 显示文字：最大回撤： `{r_baseline.metrics.get('max_drawdown', 0):.2%}`
print(f"  Max Drawdown: {r_baseline.metrics.get('max_drawdown', 0):.2%}")
# 显示文字：成交笔数：       `{r_baseline.n_trades:,}`
print(f"  Trades:       {r_baseline.n_trades:,}")

# %% [markdown]
# <a id="3-share-type-fractional-or-whole-shares"></a>
#
# ## 3. 股数类型：零股或整股
#
# 允许交易零股的账户可以精确达到目标权重，因为任意金额都可以换算成相应的持仓股数。只允许交易整股的账户做不到这一点，产生的偏差也不只是对称噪声。这里有两种不同的效应。
#
# 第一种是取整。每笔订单的股数都取整，因此实际仓位会略高于或略低于目标。偏差最多为一股，对应的美元金额固定，因此账户规模越大，偏差所占的比例就越小。
#
# 第二种是订单消失，这种效应不会缩小。当达到目标所需的调整不足半股时，订单股数取整后为零，也就不会提交订单。仓位不会逐步接近目标，而是保持原样，直到目标变动大到足以交易一整股。除了组合价值，也要看成交笔数：这两种效应体现在不同的列中。

# %%
integer_config = make_reference()
integer_config.share_type = ShareType.INTEGER

r_integer = run_with_config(integer_config)

table = pl.DataFrame(
    [
        {"config": "Fractional (reference)", **metrics_row(r_baseline)},
        {"config": "Whole shares", **metrics_row(r_integer)},
    ]
)
table

# %%
eq_int = r_integer.equity_curve
common_int = eq_base.index.intersection(eq_int.index)

diff_int = (eq_base.loc[common_int] - eq_int.loc[common_int]) / eq_base.loc[common_int] * 100
val_diff_int = r_baseline.final_value - r_integer.final_value
integer_gap_bps = val_diff_int / r_baseline.final_value * 10_000

# %% [markdown]
# 两条组合价值曲线画在同一坐标轴上。两者的差距相对于组合价值太小，难以看清，因此下图将差距放大显示。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], height_ratios=[2, 1], sharex=True)

axes[0].plot(
    eq_base.loc[common_int].index,
    eq_base.loc[common_int].values,
    color=COLORS["blue"],
    label="Fractional",
)
# 显示文字：整股
axes[0].plot(
    eq_int.loc[common_int].index,
    eq_int.loc[common_int].values,
    label="Whole shares",
    color=COLORS["neutral"],
    linewidth=1,
    linestyle="--",
)
# 显示文字：投资组合价值（美元）
axes[0].set_ylabel("Portfolio value (USD)")
axes[0].legend()
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
# 显示文字：按零股和整股确定仓位时的账户净值
# 显示文字：使用 ETF 线性模型信号，相对于基准仅更改一个配置字段
add_message_title(
    axes[0],
    "Equity under fractional and whole-share sizing",
    subtitle="ETF linear-model signals, one configuration field changed from the reference",
)

axes[1].fill_between(common_int, diff_int.values, alpha=0.5, color=COLORS["amber"])
zero_line(axes[1])
# 显示文字：零股与整股的净值差（占零股净值的 %）
axes[1].set_ylabel("Fractional minus whole (%)")
# 显示文字：日期
axes[1].set_xlabel("Date")

# 显示文字：上下两图共用日期轴。上图用藏蓝色线绘制按零股确定仓位时的组合价值，用灰色虚线绘制按整股确定仓位时的组合价值。下图显示零股净值减去整股净值的差额占零股净值的百分比，并在零处画有基准线。两次回测只有一个配置字段不同，因此下图单独显示了将订单股数取整的代价。
show_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis. The upper panel plots portfolio value under "
        "fractional sizing in navy and under whole-share sizing as a dashed grey line. The "
        "lower panel is fractional minus whole as a percentage of the fractional run, with a "
        "line at zero. The two runs differ in one configuration field and nothing else, so "
        "the lower panel isolates what rounding an order to whole shares costs."
    ),
)

# 显示文字：期末价值之差：$`{val_diff_int:,.0f}`（`{val_diff_int / r_baseline.final_value:.3%}`）
print(
    f"\nFinal value difference: ${val_diff_int:,.0f} ({val_diff_int / r_baseline.final_value:.3%})"
)
# 显示文字：成交笔数：`{r_baseline.n_trades:,}` 对 `{r_integer.n_trades:,}`（差值：`{r_baseline.n_trades - r_integer.n_trades:,}`）
print(
    f"Trade count: {r_baseline.n_trades:,} vs {r_integer.n_trades:,} "
    f"(delta: {r_baseline.n_trades - r_integer.n_trades:,})"
)

# %% [markdown]
# <a id="4-fill-ordering-and-a-setting-that-never-takes-effect"></a>
#
# ## 4. 成交顺序与一个始终未生效的设置
#
# 一次调仓如果既卖又买，就必须先处理其中一方。对于不使用融资的纯多头账户，先后顺序很重要。`FillOrdering.EXIT_FIRST` 要求经纪商先执行卖单，再执行买单，这样卖出所得的资金就可用于买入。`FillOrdering.FIFO` 要求按提交顺序成交，因此靠前的买单可能用掉后续买单所需的现金，导致后者因资金不足而被拒绝。
#
# 这说明了设置的含义。它是否真的起作用，则是另一个问题，在将任何结果归因于它之前，必须先弄清这一点。这里对两种股数类型都做了测试，因为对零股回测不受影响的一个直观解释是它从不耗尽现金，而这个解释对整股回测给出了一个可以检验的预测。

# %%
fifo_config = make_reference()
fifo_config.fill_ordering = FillOrdering.FIFO
r_fifo = run_with_config(fifo_config)

integer_fifo_config = make_reference()
integer_fifo_config.share_type = ShareType.INTEGER
integer_fifo_config.fill_ordering = FillOrdering.FIFO
r_integer_fifo = run_with_config(integer_fifo_config)

table = pl.DataFrame(
    [
        {"config": "Fractional, EXIT_FIRST (reference)", **metrics_row(r_baseline)},
        {"config": "Fractional, FIFO", **metrics_row(r_fifo)},
        {"config": "Whole shares, EXIT_FIRST", **metrics_row(r_integer)},
        {"config": "Whole shares, FIFO", **metrics_row(r_integer_fifo)},
    ]
)
table

# %%
val_diff = r_baseline.final_value - r_fifo.final_value
integer_val_diff = r_integer.final_value - r_integer_fifo.final_value
ordering_gap_bps = val_diff / r_baseline.final_value * 10_000
integer_ordering_gap_bps = integer_val_diff / r_integer.final_value * 10_000

# 显示文字：零股：   EXIT_FIRST 减 FIFO = $`{val_diff:,.0f}`（`{ordering_gap_bps:.2f}` 个基点）
print(f"Fractional:   EXIT_FIRST minus FIFO = ${val_diff:,.0f} ({ordering_gap_bps:.2f} bps)")
# 显示文字：整股： EXIT_FIRST 减 FIFO = $`{integer_val_diff:,.0f}`（`{integer_ordering_gap_bps:.2f}` 个基点）
print(
    f"Whole shares: EXIT_FIRST minus FIFO = ${integer_val_diff:,.0f} "
    f"({integer_ordering_gap_bps:.2f} bps)"
)
# 显示文字：零股成交笔数：   `{r_baseline.n_trades:,}` 对 `{r_fifo.n_trades:,}`
print(f"Trades, fractional:   {r_baseline.n_trades:,} vs {r_fifo.n_trades:,}")
# 显示文字：整股成交笔数： `{r_integer.n_trades:,}` 对 `{r_integer_fifo.n_trades:,}`
print(f"Trades, whole shares: {r_integer.n_trades:,} vs {r_integer_fifo.n_trades:,}")

# %% [markdown]
# 两项差值都为零。正是第二项结果，使这个问题值得单列一节，而不只是加个脚注。如果零股回测不受影响是因为现金从不耗尽，那么整股账户的买入确实受限于可用余额，改变成交顺序就应该使结果出现差异。实际却没有。
#
# 原因在经纪商模块的上游。`TargetWeightExecutor` 在提交任何订单之前就自行排好了调仓顺序：先汇总需要降低敞口的资产，提交这些资产的减仓订单，然后才提交加仓订单。`ml4t/backtest/execution/rebalancer.py` 中的注释称之为构建确定性的执行顺序。等到经纪商模块应用队列规则时，卖单已经先于买单到达，因此两种设置对应的次序相同，成交结果也相同。
#
# `FillOrdering` 并非永远不会执行的代码。对于按自身顺序直接提交订单的策略，它会决定成交顺序。大多数不使用目标权重执行器的策略都是如此。只是通过这里的执行器无法触发它。这个结论也适用于其他场景：配置字段表达的是一项请求，而这项请求是否到达预期的代码路径，是可以验证的。更改字段，确认确有变化之后，再将结果归因于它。第 7 节将展示其中一个因素不起作用时，效应分解会得到怎样的结果。

# %% [markdown]
# <a id="5-the-cash-a-fully-invested-portfolio-does-not-have"></a>
#
# ## 5. 满仓组合没有余钱支付佣金
#
# 一行目标权重之和等于一，就是要求账户把每一美元都投出去。但佣金还得另外支付，此时已无现金可用。包括 Backtrader 在内的一些引擎会拒绝订单，以免余额变成负数。订单被拒绝比缩小订单规模更糟，因为仓位根本不会变化。
#
# 通常的做法是把每行目标权重都按比例略微调低，以便始终留出少量现金。这确实解决了问题，也确实有代价，因为这部分现金没有投入市场。乘数作用于整行，因此各持仓在已投资部分中的相对占比不变，变化的只是总配置比例。下面用代码逐项验证，每个非零权重都精确按该比例缩放。

# %%
HEADROOM = 0.998
weights_headroom = weights_f * HEADROOM
active_headroom_ratio = weights_headroom.where(weights_f > 0).div(weights_f).stack()
headroom_ratio_error = (active_headroom_ratio - HEADROOM).abs().max()
if headroom_ratio_error > 1e-15:
    raise RuntimeError("Commission headroom is not an exact target-weight multiplier")
headroom_weight_sums = weights_headroom.sum(axis=1)

# 显示文字：目标配置比例：基准=`{baseline_weight_sums.min():.3f}`-`{baseline_weight_sums.max():.3f}`，预留现金后=`{headroom_weight_sums.min():.3f}`-`{headroom_weight_sums.max():.3f}`，非零权重缩放比=`{active_headroom_ratio.min():.3f}`
print(
    f"Target allocation: baseline={baseline_weight_sums.min():.3f}-"
    f"{baseline_weight_sums.max():.3f}, headroom={headroom_weight_sums.min():.3f}-"
    f"{headroom_weight_sums.max():.3f}, active-weight ratio={active_headroom_ratio.min():.3f}"
)

r_headroom = run_with_config(make_reference(), target_weights=weights_headroom)

table = pl.DataFrame(
    [
        {"config": "Full allocation (baseline)", **metrics_row(r_baseline)},
        {"config": f"Headroom multiplier ({HEADROOM})", **metrics_row(r_headroom)},
    ]
)
table

# %%
eq_hd = r_headroom.equity_curve
common_hd = eq_base.index.intersection(eq_hd.index)

diff_hd_bps = (eq_base.loc[common_hd] - eq_hd.loc[common_hd]) / eq_base.loc[common_hd] * 10_000
val_diff_hd = r_baseline.final_value - r_headroom.final_value
headroom_gap_bps = val_diff_hd / r_baseline.final_value * 10_000

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.fill_between(common_hd, diff_hd_bps.values, alpha=0.5, color=COLORS["copper"])
zero_line(ax)
# 显示文字：净值曲线之差（基点）
ax.set_ylabel("Equity-curve gap (bps)")
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：预留现金支付费用造成的净值差
# 显示文字：基准净值减去预留现金后的净值，以基准净值的基点数表示
add_message_title(
    ax,
    "Equity gap from holding cash back for fees",
    subtitle="Reference equity minus headroom equity, in basis points of reference equity",
)
# 统计差值反转次数时可以剔除零值，但定位反转时不能这样做：
# 剔除零值后的位置与图中原序列的位置不同。应通过索引映射回原位置。
# 显示文字：填充面积图按日期显示基准净值减去预留现金后的净值，以基准净值的基点数表示，零处画有虚线。预留现金的回测留出一部分资金支付费用，其余设置都相同，因此填充区域表示相对于不预留现金的回测，这部分现金缓冲带来的成本。
show_with_alt(
    fig,
    (
        "Filled area chart of the reference equity minus the headroom equity, in basis points "
        "of reference equity, against date, with a dashed line at zero. The headroom run "
        "holds a fraction of capital back to cover fees and is otherwise identical, so the "
        "area is the cost of that buffer expressed against the run that does not hold it."
    ),
)

# 显示文字：期末价值之差：$`{val_diff_hd:,.0f}`（`{val_diff_hd / r_baseline.final_value:.3%}`）
print(f"\nFinal value difference: ${val_diff_hd:,.0f} ({val_diff_hd / r_baseline.final_value:.3%})")

# %% [markdown]
# 收益拖累并不等于缓冲资金的规模。组合长期少配置一部分敞口，就会在此后的每一期少获得相应比例的收益，而这些放弃的收益会按复利累积。因此，八年下来的成本大于缓冲资金本身，具体大小取决于期间的市场走势。把这项差距理解为“留多少现金就只损失多少”，会低估它的代价。
#
# 对于需要现金缓冲的引擎，这笔资金也不能省。在比较时，这项成本应归于要求预留现金的引擎，而非策略。

# %% [markdown]
# <a id="6-the-same-choices-bundled-the-way-real-engines-bundle-them"></a>
#
# ## 6. 按实际引擎的方式组合相同的执行选项
#
# 前几节每次只改变一个字段，目的是弄清该字段的作用。实际回测通常不会这样运行。每个库都自带一整套设置：Backtrader 按整股交易，按提交顺序成交，现金约束迫使账户预留缓冲资金。向量化库允许持有零股，而且除非另行指定，否则会按生成信号所用的同一个收盘价成交。
#
# `BacktestConfig` 为这两套设置都提供了预设配置，因此同一个引擎可以模拟其中任意一种。第四行使用相同的筛选后价格和权重，运行真正的 VectorBT，以检验模拟结果究竟有多少参考价值。
#
# | 配置方案 | 成交时点 | 股数类型 | 成交顺序 | 现金缓冲 |
# |---|---|---|---|---|
# | 对照基准 | 下一根 K 线开盘时 | 零股 | 退出优先 | 无 |
# | `backtrader` 预设 | 下一根 K 线开盘时 | 整股 | 按提交顺序 | 有 |
# | `vectorbt` 预设 | 同一根 K 线收盘时 | 零股 | 退出优先 | 无 |
# | VectorBT 本身 | 同一根 K 线收盘时 | 零股 | 按自身规则 | 无 |
# %%
# Backtrader 预设配置
bt_config = BacktestConfig.from_preset("backtrader")
bt_config.initial_cash = INITIAL_CASH
bt_config.commission_rate = cost_rate
bt_config.slippage_type = SlippageType.NONE
bt_config.slippage_rate = 0.0

r_bt = run_with_config(bt_config, target_weights=weights_headroom)

# VectorBT 预设配置（ml4t 引擎模拟 VBT 的行为）
vbt_config = BacktestConfig.from_preset("vectorbt")
vbt_config.initial_cash = INITIAL_CASH
vbt_config.commission_type = CommissionType.PERCENTAGE
vbt_config.commission_rate = cost_rate
vbt_config.slippage_type = SlippageType.NONE
vbt_config.slippage_rate = 0.0

r_vbt_preset = run_with_config(vbt_config)

# %%
# 实际的 VectorBT 引擎
r_vbt = run_vectorbt(prices_f, weights_f, initial_cash=INITIAL_CASH, commission_rate=cost_rate)
all_results = [r_baseline, r_bt, r_vbt_preset, r_vbt]
all_labels = ["controlled reference", "backtrader profile", "vectorbt profile", "VectorBT"]
styles = [
    {"color": COLORS["blue"], "linewidth": 1.8},
    {"color": COLORS["neutral"], "linestyle": "--"},
    {"color": COLORS["amber"], "linestyle": "-."},
    {"color": COLORS["copper"], "linestyle": ":"},
]

# %%
table = pl.DataFrame(
    [{"config": label, **metrics_row(r)} for r, label in zip(all_results, all_labels, strict=True)]
)
table

# %%
profile_values = [r.final_value for r in all_results]
profile_spread_pct = (max(profile_values) - min(profile_values)) / max(profile_values) * 100
# 显示文字：各配置中最高与最低期末价值之差：占最高期末价值的 `{profile_spread_pct:.2f}`%
print(f"Spread between the highest and lowest profile: {profile_spread_pct:.2f}% of final value")

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for r, label, style in zip(all_results, all_labels, styles, strict=True):
    ax.plot(r.equity_curve.index, r.equity_curve.values, label=label, **style)

# 显示文字：投资组合价值（美元）
ax.set_ylabel("Portfolio value (USD)")
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：四种执行配置下的投资组合价值
# 显示文字：各次回测的信号和佣金费率均相同，只有执行假设不同
add_message_title(
    ax,
    "Portfolio value under four execution profiles",
    subtitle="Same signals and same commission rate throughout; only execution assumptions differ",
)
ax.legend()
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
# 显示文字：折线图在同一坐标轴上展示 `{len(all_results)}` 种执行配置（`{', '.join(all_labels)}`）下的组合价值，以藏蓝色、琥珀色和不同线型区分。每种配置都对相同的信号和价格应用一套不同的成交与成本规则。将这些曲线画在一起，既可比较不同配置，也可对照组合价值的整体水平判断差距的相对大小。
show_with_alt(
    fig,
    (
        f"Line chart of portfolio value under {len(all_results)} execution profiles - "
        f"{', '.join(all_labels)} - drawn in navy and amber with different dash patterns on "
        "one axis. Each profile is a different set of fill and cost conventions applied to "
        "the same signals and the same prices. Drawn together so the profiles can be compared "
        "against each other and against the level they are all a fraction of."
    ),
)

# %% [markdown]
# 四种配置中，有两种按生成信号所用的同一个收盘价成交。任何账户都无法按这种时序交易，因为在必须提交订单的那一刻，收盘价还未知。这正是这两条曲线更高的原因，它们不能与按下一开盘价成交的两条曲线直接比较。应将其解读为对同一根 K 线内成交所带来好处的量化，读者需要这个数值来判断为何应否定采用这种做法的回测。
#
# `vectorbt` 预设配置与 VectorBT 本身之间的差距，是这项实验如实留下的残差：尽管两个引擎的配置力求一致，结果依然不同，因为预设配置只能明确列出设计者想到要开放的那些假设。

# %% [markdown]
# <a id="7-a-decomposition-that-does-not-add-up"></a>
#
# ## 7. 各项效应之和不等于总效应的分解
#
# Backtrader 配置同时在三个明确的方面与基准不同。上文已分别测量了这三项差异，自然的下一步就是将它们相加，再将总和与 Backtrader 配置和基准之间的实际差距比较。
#
# 两者不会相等，而差额本身就有意义。三个因素中有两个会改变账户的持仓，从而改变下次调仓需要进行的交易，进而改变第三个因素的作用。会改变彼此输入的效应无法简单相加。残差并非需要辩解的误差项，它衡量了交互作用的大小。报告残差，才能避免读者误将某根条形的数值当成该因素在整套配置中的贡献。

# %%
# 计算各因素的单独效应，以基准期末价值的百分比表示
baseline_val = r_baseline.final_value
effects = {
    "Fill ordering\n(EXIT_FIRST → FIFO)": (r_baseline.final_value - r_fifo.final_value)
    / baseline_val
    * 100,
    "Share rounding\n(fractional → whole)": (r_baseline.final_value - r_integer.final_value)
    / baseline_val
    * 100,
    "Commission headroom\n(100% → 99.8%)": (r_baseline.final_value - r_headroom.final_value)
    / baseline_val
    * 100,
}

# 合并效应：对照基准与 Backtrader 配置之比较
combined = (r_baseline.final_value - r_bt.final_value) / baseline_val * 100

labels = list(effects.keys()) + ["Combined\n(reference to Backtrader)"]
values = list(effects.values()) + [combined]
colors = [COLORS["blue"]] * 3 + [COLORS["slate"]]

# %% [markdown]
# 水平条形图分别展示三个单因素效应及三者合并后的配置效应，随后计算交互作用。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
bars = ax.barh(labels, values, color=colors, edgecolor=COLORS["silver_muted"], linewidth=0.5)

# 在条形上标注数值
for bar, val in zip(bars, values, strict=True):
    x = bar.get_width()
    ax.text(
        x + 0.05 * max(abs(v) for v in values),
        bar.get_y() + bar.get_height() / 2,
        f"{val:+.2f}%",
        va="center",
        fontweight="bold",
    )

# 显示文字：对期末价值的影响（占基准期末价值的 %）
ax.set_xlabel("Impact on final value (% of reference)")
# 显示文字：逐一改变配置字段对期末价值的影响
# 显示文字：每根条形表示基准期末价值减去某一变体的期末价值，差额以基准期末价值的百分比表示
add_message_title(
    ax,
    "Impact on final value, one configuration field at a time",
    subtitle="Each bar is the reference minus one variant, as a percentage of reference final value",
)
zero_line(ax, axis="x")
# 显示文字：水平条形图显示各项设置对组合期末价值的影响，以基准回测期末价值的百分比表示。每个单独改变的配置字段对应一根条形，所有字段一起改变另用一根条形表示，每根条形都标有相应数值。单字段效应和合并效应采用相同的计算方式，因此可以将合并效应与各项单独效应之和直接比较。
show_with_alt(
    fig,
    (
        "Horizontal bar chart of the impact on final portfolio value as a percentage of the "
        "reference run, one bar per configuration field changed on its own plus one for all "
        "of them changed together, each bar labelled with its own value. The single-field "
        "bars and the combined bar are computed the same way, which is what allows the "
        "combined effect to be read against the sum of the parts."
    ),
)

# %%
sum_individual = sum(effects.values())
interaction = combined - sum_individual

# 显示文字：各项单独效应之和： `{sum_individual:+.2f}`%
print(f"Individual effects sum: {sum_individual:+.2f}%")
# 显示文字：合并效应：        `{combined:+.2f}`%
print(f"Combined effect:        {combined:+.2f}%")
# 显示文字：交互项：       `{interaction:+.2f}`%
print(f"Interaction term:       {interaction:+.2f}%")

# %% [markdown]
# 三个条形中有一个恰好为零。第 4 节已查明原因：在经纪商模块的队列规则介入之前，执行器就已将调仓订单排好序，因此改变队列规则不会产生任何影响。即使某个因素未生效，分解时仍可正确求和，毕竟任何数加零都不变。但这容易让读者以为，实验已检验成交顺序，并发现其影响很小。实际上，成交顺序并未得到检验，因为这项设置根本无法触发。如果要将策略移植到执行器不负责排序的引擎，这一区别就很重要，因为同一个字段在那里会生效。

# %% [markdown]
# <a id="8-rebalance-mode-what-a-multi-asset-rebalance-knows-while-it-runs"></a>
#
# ## 8. 调仓模式：多资产调仓过程中可用的信息
#
# 调整一百个仓位涉及一百笔订单，不能当作一个决定。引擎必须明确每笔订单可以使用哪些信息。第五十笔订单的规模，是按调仓开始前的组合价值确定，还是按前四十九笔订单成交、现金余额变动后的组合价值确定？
#
# 这两种答案对应着经纪商在现实中的不同做法，并非单纯的实现偏好。第三种做法则兼取两者：
#
# | 模式 | 目标价值 | 成交处理 | 对应实例 |
# |---|---|---|---|
# | 快照 | 在任何订单成交前计算一次 | 先全部提交，再处理 | Backtrader、Zipline |
# | 增量 | 每笔成交后重新计算 | 逐笔成交 | 每次都重新核查账户的经纪商 |
# | 混合 | 计算一次 | 逐笔成交，实时检查现金 | VectorBT |
#
# `BacktestConfig.rebalance_mode` 将这一选择明确列为配置项，使其不再隐藏在实现细节中。

# %% [markdown]
# 下面三次回测使用同一套配置，并刻意选用与基准不同的设置：按整股交易、按提交顺序成交、按同一根 K 线的收盘价执行，并预留现金缓冲。在这组条件下，调仓模式才有发挥作用的空间，因为允许交易零股且按下一开盘价成交的账户在调仓过程中不会出现现金不足。三次回测之间只有调仓模式不同。


# %%
def run_rebalance_mode(mode: RebalanceMode):
    # 中文说明
    # 在固定的整股交易、同一根 K 线收盘价成交并预留现金缓冲的配置下，运行一种调仓模式。
    """Run one rebalance mode under a fixed whole-share, same-bar-close, buffered profile."""
    config = make_reference()
    config.share_type = ShareType.INTEGER
    config.fill_ordering = FillOrdering.FIFO
    config.execution_mode = ExecutionMode.SAME_BAR
    config.execution_price = ExecutionPrice.CLOSE
    config.rebalance_mode = mode

    rebal_cfg = RebalanceConfig(
        allow_fractional=False,
        min_trade_value=0.0,
        min_weight_change=0.0,
        rebalance_mode=mode,
    )

    weight_dict: dict = {}
    for ts in weights_f.index:
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        row = weights_headroom.loc[ts]
        w = {c: float(row[c]) for c in sorted(weights_headroom.columns) if row[c] > 0}
        if w:
            weight_dict[ts_dt] = w

    executor = TargetWeightExecutor(config=rebal_cfg)
    strategy = PrecomputedWeightStrategy(weight_dict, executor)
    feed = DataFeed(prices_df=prices_f)
    engine = Engine.from_config(feed, strategy, copy.deepcopy(config))
    result = engine.run()
    return _convert_result(result, mode.value, config.initial_cash)


r_snapshot = run_rebalance_mode(RebalanceMode.SNAPSHOT)
r_incremental = run_rebalance_mode(RebalanceMode.INCREMENTAL)
r_hybrid = run_rebalance_mode(RebalanceMode.HYBRID)

# %%
table = pl.DataFrame(
    [
        {"mode": "Snapshot (Backtrader-style)", **metrics_row(r_snapshot)},
        {"mode": "Incremental (live value)", **metrics_row(r_incremental)},
        {"mode": "Hybrid (VectorBT-style)", **metrics_row(r_hybrid)},
    ]
)
table

# %%
eq_snap = r_snapshot.equity_curve
eq_incr = r_incremental.equity_curve
eq_hybr = r_hybrid.equity_curve
common_rb = eq_snap.index.intersection(eq_incr.index).intersection(eq_hybr.index)
rebalance_values = [r_snapshot.final_value, r_incremental.final_value, r_hybrid.final_value]
rebalance_spread_bps = (
    (max(rebalance_values) - min(rebalance_values)) / max(rebalance_values) * 10_000
)
# 显示文字：三种调仓模式的期末价值极差：相当于最高期末价值的 `{rebalance_spread_bps:.1f}` 个基点
print(f"Spread across the three rebalance modes: {rebalance_spread_bps:.1f} bps of final value")

# %% [markdown]
# 上图比较三条组合价值曲线。下图按相同日期放大显示增量模式与快照模式的价值之差，差值为前者减后者。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], height_ratios=[2, 1], sharex=True)

axes[0].plot(common_rb, eq_snap.loc[common_rb].values, color=COLORS["blue"], label="Snapshot")
axes[0].plot(
    common_rb,
    eq_incr.loc[common_rb].values,
    color=COLORS["neutral"],
    label="Incremental",
    linestyle="--",
)
axes[0].plot(
    common_rb,
    eq_hybr.loc[common_rb].values,
    color=COLORS["amber"],
    label="Hybrid",
    linestyle=":",
)
# 显示文字：投资组合价值（美元）
axes[0].set_ylabel("Portfolio value (USD)")
axes[0].legend()
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
# 显示文字：三种调仓模式下的投资组合价值
# 显示文字：均按同一根 K 线的收盘价成交，实际交易无法遵循这种时序
add_message_title(
    axes[0],
    "Portfolio value under three rebalance modes",
    subtitle="Same-bar close fills throughout, which is not a tradable chronology",
)

# 显示增量模式与快照模式的差距
diff_is = (eq_incr.loc[common_rb] - eq_snap.loc[common_rb]) / eq_snap.loc[common_rb] * 100
# 显示文字：增量 − 快照
axes[1].fill_between(
    common_rb, diff_is.values, alpha=0.5, color=COLORS["copper"], label="Incremental − Snapshot"
)
zero_line(axes[1])
# 显示文字：净值差（%）
axes[1].set_ylabel("Equity gap (%)")
# 显示文字：日期
axes[1].set_xlabel("Date")
axes[1].legend(fontsize=9)

# 显示文字：上下两图共用日期轴。上图分别用藏蓝色实线、藏蓝色虚线和琥珀色点线绘制快照、增量和混合调仓模式下的组合价值。下图显示增量模式净值减去快照模式净值的差额占快照模式净值的百分比。三种模式的区别在于何时根据账户持仓重新计算目标权重。由于净值差比上图的组合价值小几个数量级，下图使用独立的纵轴刻度。
show_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis. The upper panel plots portfolio value under "
        "the snapshot, incremental and hybrid rebalance modes in navy, dashed navy and dotted "
        "amber. The lower panel is the incremental-minus-snapshot gap as a percentage of the "
        "snapshot run. The three modes differ in when the target weights are recomputed "
        "against the book, and the lower panel is drawn on its own scale because the gap is "
        "orders of magnitude smaller than the level above it."
    ),
)


# %% [markdown]
# 三条曲线十分接近，也都犯了同一个错误：权重根据第 $t$ 天的收盘价计算，订单又按第 $t$ 天的收盘价成交。任何账户都做不到这一点，因为在必须下单的那一刻，收盘价还未知。本节的结果都不能当作策略业绩，三条曲线中最高的一条也不能说明对应的模式更好。
#
# 固定这种无法实际交易的时序，确实能让我们单独看清调仓模式本身的影响，因为无论同一根 K 线内成交带来多少好处，三种模式得到的都一样。结果是，选择哪种调仓模式的影响远小于第 3 节和第 5 节所考察的选择。这本身就是实验发现，也是应优先关注成交时点和仓位大小的原因。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **先确认回测有效，再衡量影响大小。** 根据收盘价得到信号后，订单不可能再以该收盘价成交，
#    任何再平衡模式、成本模型或仓位规则都无法弥补这一点。先理清决策、提交订单和成交的先后顺序，
#    此后衡量各项设置的影响才有意义。
# 2. **归因之前，先检查相应设置能否生效。** 无论允许交易零股还是只允许交易整股，成交顺序在这里的影响都恰好为零，
#    因为在经纪商应用订单排队规则之前，目标权重执行器就已经排好了再平衡订单的顺序。
#    能设置的字段未必会生效。
#    先修改字段，确认它确实引起了变化，再把变化归因于它。
# 3. **整股取整的影响首先体现在成交笔数上。** 股数取整后为零的订单根本不会提交，
#    因此持仓不再跟随目标调整。取整误差占账户价值的比例会随账户规模增大而缩小，
#    但订单消失的影响不会随之缩小。
# 4. **为支付费用而预留现金，意味着此后每天都少了一部分市场敞口。** 由此损失的收益会按复利累积，
#    最终超过预留的现金本身。这项成本应归于要求预留现金的引擎，
#    不应归于策略。
# 5. **单因素效应不能简单相加。** 当两项设置都会改变账户持仓时，每一项都会改变另一项设置下所需的交易。
#    既要衡量各项设置的单独效应，也要衡量它们的组合效应，
#    并报告残差的具体数值。
# 6. **显式设置每个执行字段，即使取值与默认值相同。** 预设配置会变。
#    如果实验沿用预设配置，它就可能随着库的更新悄然改变，
#    而笔记本中不会留下任何变更记录。
# 7. **公布结果时一并列出假设。** 这些假设包括成交时点、股数类型、成交顺序、再平衡模式
#    和成本模型。缺少这些信息，谁也无法复现回测，
#    半年后的作者本人也不例外。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 信号来自一个案例研究中线性模型在单个验证窗口内的预测。这里每项效应的大小
#   都取决于该策略的换手率。交易频率较低的策略成交笔数会更少，
#   为这些执行机制造成的影响付出的代价也会更小。
# - 各项效应都是相对于同一个基准配置逐一衡量的。这回答的是“这个字段对当前配置有什么影响”，
#   无法回答“这个字段一般有多大影响”。第 7 节的交互项量化了
#   这一区别在本例中有多重要。
# - 全程关闭了滑点，因此下文的测量均未考察执行选择与价格朝不利于订单的方向变动之间的相互作用。
#   第 18 章将成本模型纳入成交过程。
# - 第 8 节有意采用实盘无法实现的交易时序，其中的数值不能当作收益率。
#
# **接下来：** 外部引擎一致性检验笔记本使用标准基准，核对相同字段下的结果与实际引擎的结果是否一致：
# [`15_lean_engine_parity`](15_lean_engine_parity.ipynb)、
# [`17_backtrader_zipline_engine_parity`](17_backtrader_zipline_engine_parity.ipynb) 和
# [`18_vectorbt_engine_parity`](18_vectorbt_engine_parity.ipynb)。第 16.3 节介绍如何通过配置对齐引擎行为，
# 以及如何验证回测框架。
