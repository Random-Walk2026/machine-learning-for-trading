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
# <a id="etf-risk-overlays-what-a-stop-costs-when-the-holding-period-is-a-month"></a>
#
# # ETF 风险叠加：持有期为一个月时，止损要付出什么代价
#
# 风险叠加是指按规则在策略原定的平仓时点之前结束持仓。固定止损在亏损达到规定幅度时平仓，移动止损在已有收益回吐规定幅度时平仓，时间退出则在持仓达到规定时长后平仓。这些规则在理念上都没有什么争议，对收益分布也有相同的影响：它们削去左尾，但由于触发时无法区分后续走势，也会削去一部分右尾。
#
# **调仓频率使止损的作用成为一个需要实际检验的问题。** 本策略持有一只基金一个月，然后重新排名。第九天触发止损，并不意味着避开了整整一个月的亏损。按原文的说法，这笔持仓提前九天结束，资金随后闲置，直至原本就会平仓的调仓日。提前退出是否有利，完全取决于基金在剩余持有期内的表现，而这一点在止损触发时无人知晓。
#
# 因此，风险叠加网格涵盖了从很紧到很宽的阈值。预计在阈值最紧的一端，普通的月内波动就足以触发规则，即使策略本来无需作出反应。本笔记本要找出阈值放宽到何处时，规则从损害策略表现变为不再造成损害。
#
# **学习目标**
#
# - 说明持仓级风险规则如何影响收益分布的左右两尾。
# - 说明为何必须结合策略持有期解读规则的触发频率。
# - 根据观测到的不利变动分布校准移动止损阈值，并说明这与凭经验取一个整齐的数值相比会带来什么变化。
# - 对照策略自身未叠加风控时的基准表现评估风险叠加效果，而非与零比较。
#
# **书中对应内容**：第 19 章，第 19.3 至 19.6 节。
#
# **准备工作**：[`15_portfolio_management`](15_portfolio_management.ipynb)，其资金分配阶段提供待叠加风险控制的组合。
#
# **写入内容**：每个组合与每项风险控制的搭配在 `backtest_runs` 中写入一行，阶段为 `stage='risk_overlay'`。此处不写入未叠加风控的策略，因此 [`17_costs`](17_costs.ipynb) 会合并读取本阶段与 `allocation`、`signal` 阶段的结果。[`20_strategy_analysis`](20_strategy_analysis.ipynb) 读取包括本阶段在内的完整流程。

# %%
# 中文说明
# 在领先的 ETF 资金分配组合上应用单笔持仓和投资组合两个层面的风险控制。
"""Apply position and portfolio risk overlays to the leading ETF allocation combinations."""

import json
import time
import warnings

import plotly.graph_objects as go
import polars as pl

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    get_backtest_config,
    load_backtest_prices_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.registry import (
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    calibrate_trailing_stops,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
MAX_SYMBOLS = 0
# 零表示使用所有已声明控制；正数则分别限制单笔持仓和组合控制的数量。
MAX_RISK_VARIANTS = 0
# None 表示采用案例配置的数量，整数表示设定上限。
TOP_N_COMBOS = None
# 尽管下方没有读取这两个名字，仍须在此绑定：`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 专门检测这一对标识，据此要求测试框架强制预览并提供工作区。缺少它们，正式分支会在原位置重新生成结果，而 CI 检出的副本没有这一步需要的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-what-the-overlays-are-applied-to"></a>
#
# ## 1. 在哪些组合上叠加风控
#
# 这里使用资金分配阶段领先的组合，不做重新选择。预测、集中度和分配器都与登记记录完全一致，唯一新增的就是规则。因此，每种叠加策略的夏普比率可以与它自身的基准直接比较。后续的 [`17_costs`](17_costs.ipynb) 也能按实测结果决定是否采用风险叠加，无需由流程顺序预设选择。
#
# **持仓级规则需要逐根 K 线的引擎。** 要知道是否触发止损，必须在持有期的每根 K 线上检查。若回测仅用向量化的权重乘以收益计算，就无法表达这一过程。本案例使用逐根 K 线的引擎，因此两类规则都可用；下方检查会报告实际情况。

# %%
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if not LABEL:
    LABEL = bt_config.primary_label
IS_VECTORIZED = CASE_STUDY_ID in VECTORIZED_CASE_STUDIES
# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")
# 显示文字：回测模式：`{('vectorized' if IS_VECTORIZED else 'engine')}`
print(f"Backtest mode: {'vectorized' if IS_VECTORIZED else 'engine'}")

# %% [markdown]
# **基准来自哪个候选总体？** 重新拟合会沿用总体名称发布第二代预测，第一代及其所有回测仍留在登记系统中。若对已经停用的基准叠加控制，得到的是规则相对于发布者已经放弃的策略的测量，表面看起来却与有效比较完全相同。从未被任何总体列入的基准也有此问题：没有人将它标为停用，只有检查总体成员资格才能排除它。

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

# %% tags=["results"]
top_combos = resolve_best_backtest_runs(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="allocation",
    top_n=TOP_N_COMBOS,
    prediction_hashes=set(LIVE_PREDICTIONS),
)
if top_combos.is_empty():
    raise RuntimeError(
        "no allocation-stage backtests are registered, so there is nothing to overlay; "
        "run 15_portfolio_management first"
    )
# `resolve_best_backtest_runs` 返回存储的规格和夏普比率，不含背后模型的信息，模型族和配置不在所选字段中。另从查询接口读取模型，并用双方共有的 `backtest_hash` 合并。
explorer = BacktestExplorer(CASE_STUDY_ID)
sources = dict(
    explorer.best(stage="allocation", top_n=100000, label=LABEL, prediction_hashes=LIVE_PREDICTIONS)
    .select("backtest_hash", "source")
    .iter_rows()
)
for row in top_combos.iter_rows(named=True):
    allocator = strategy_view(json.loads(row["spec_json"])).get("allocation", {}).get("method")
    # 显示文字：基准夏普比率=`{row['sharpe']:+.3f}`  `{sources.get(row['backtest_hash'], 'unknown source')}`  分配器=`{allocator}`  回测=`{row['backtest_hash'][:8]}`
    print(
        f"  baseline Sharpe={row['sharpe']:+.3f}  "
        f"{sources.get(row['backtest_hash'], 'unknown source')}  "
        f"alloc={allocator}  backtest={row['backtest_hash'][:8]}"
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique()}` 只可交易基金
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} tradeable funds")

# %% [markdown]
# <a id="2-the-grid-and-where-the-thresholds-come-from"></a>
#
# ## 2. 参数网格与阈值的来源
#
# 预设网格采用方便取用的整数：固定止损为百分之三、五、十和十五；移动止损从百分之一到二十；时间退出为十、二十或四十根 K 线。这些数值恰是读者容易想到的，所以值得检验。对一只日常波动就在百分之一左右的基金，百分之一的移动止损即使在没有特殊行情时也容易触发。
#
# 另一种做法是校准阈值。**最大不利变动**衡量从建仓到平仓期间价格向不利方向移动的最大幅度，样本取自本策略实际持有过的头寸。使用该分布的分位数，阈值就以这组标的实际波动的尺度定义。比如，第 25 百分位的规则会作用于相对信号走势最不利的四分之一持仓，其他持仓则留到调仓日处理。两种阈值放在同一网格，便于直接比较。

# %%
declared_position = get_position_risk_controls(CASE_STUDY_ID)
position_controls = list(declared_position)
if not IS_VECTORIZED and "close" in prices.columns:
    calibrated = calibrate_trailing_stops(prices)
    declared_thresholds = {rc.get("threshold") for rc in declared_position}
    added = [rc for rc in (calibrated or []) if rc["threshold"] not in declared_thresholds]
    position_controls = declared_position + added
    # 显示文字：MAE 校准在预设的 `{len(declared_position)}` 个阈值之外新增 `{len(added)}` 个
    # 显示文字：MAE 校准没有产生预设网格之外的新阈值
    print(
        f"MAE calibration added {len(added)} thresholds to the {len(declared_position)} declared"
        if added
        else "MAE calibration produced no threshold the declared grid does not already carry"
    )
else:
    # 显示文字：已跳过 MAE 校准：缺少用于测量不利变动的逐根 K 线收盘价
    print("MAE calibration skipped: no bar-level close prices to measure excursions on")

portfolio_controls = get_portfolio_risk_controls(CASE_STUDY_ID)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
    portfolio_controls = portfolio_controls[:MAX_RISK_VARIANTS]
    # 显示文字：精简运行：每类最多 `{MAX_RISK_VARIANTS}` 种控制
    print(f"Reduced run: at most {MAX_RISK_VARIANTS} controls of each kind")

# 显示文字：持仓级控制：`{len(position_controls)}`
print(f"Position controls:  {len(position_controls)}")
# 显示文字：组合级控制：`{len(portfolio_controls)}`
print(f"Portfolio controls: {len(portfolio_controls)}")
if not portfolio_controls:
    # 明确说明为何该小节没有结果。若读者在下面只看到持仓级规则，应当知道这是 setup.yaml 的设置。
    # 显示文字：本案例未声明组合级控制，因此只扫描持仓级规则
    print("  none declared for this case study, so only position rules are swept")
# 显示文字：网格：`{len(top_combos)}` 个组合 × `{len(position_controls) + len(portfolio_controls)}` 种控制
print(
    f"Grid: {len(top_combos)} combinations x "
    f"{len(position_controls) + len(portfolio_controls)} controls"
)

# %% [markdown]
# <a id="3-the-sweep"></a>
#
# ## 3. 参数扫描
#
# **每个组合只计算一次**分配权重，各风险变体复用。权重取决于预测、集中度和分配器，而风险规则不会改变这三者。若不复用，每条规则都得重新求解一次计算成本较高的分配器。

# %%
n_done = 0
served = 0
failures = []
sweep_start = time.monotonic()
# 同时打印本轮运行之前阶段中已有的结果，以及本轮实际完成的工作。缓存命中的重跑无需计算，否则它会显得在零耗时内完成了整轮扫描；只报告本轮新计算的部分，又会让人以为该阶段没有任何结果。
registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="risk_overlay")
# 显示文字：先前已登记的风险叠加回测：`{len(registered_before):,}`
print(f"Risk-overlay backtests already registered: {len(registered_before):,}")


def run_overlay(pred_hash, base_spec, predictions, weights, risk_block, name):
    # 中文说明
    # 为一个组合登记一项风险控制，并记录失败时的具体原因。
    """Register one risk overlay on one combination, recording the cause of any failure."""
    global n_done, served
    spec = clone_backtest_spec(base_spec)
    spec["chapter"] = "ch19"
    spec["strategy"]["risk"] = risk_block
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
            precomputed_weights=weights,
        )
    except Exception as error:
        failures.append({"control": name, "error": f"{type(error).__name__}: {error}"})
        return
    if result.backtest_hash in registered_before:
        served += 1
    n_done += 1
    # 显示文字：`{name}`：夏普比率=`{result.metrics.get('sharpe', 0):+.3f}`，最大回撤=`{result.metrics.get('max_drawdown', 0):.2%}`
    print(
        f"    {name}: Sharpe={result.metrics.get('sharpe', 0):+.3f}, "
        f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
    )


for index, combo_row in enumerate(top_combos.iter_rows(named=True)):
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

    weights_started = time.monotonic()
    combo_weights = precompute_weights(
        predictions,
        base_spec,
        prices,
        label=LABEL,
        case_study=CASE_STUDY_ID,
        prediction_hash=pred_hash,
    )
    # 显示文字：组合 `{index + 1}`/`{len(top_combos)}`（`{allocator}`）：计算权重用时 `{time.monotonic() - weights_started:.0f}` 秒
    print(
        f"  combination {index + 1}/{len(top_combos)} ({allocator}): weights computed in "
        f"{time.monotonic() - weights_started:.0f}s"
    )

    if not IS_VECTORIZED:
        for rc in position_controls:
            rule = (
                {"type": rc["type"], "bars": rc["bars"]}
                if rc["type"] == "time_exit"
                else {"type": rc["type"], "threshold": rc["threshold"]}
            )
            run_overlay(
                pred_hash,
                base_spec,
                predictions,
                combo_weights,
                {"name": rc["name"], "position_rules": [rule]},
                rc["name"],
            )

    for rc in portfolio_controls:
        run_overlay(
            pred_hash,
            base_spec,
            predictions,
            combo_weights,
            {
                "name": rc["name"],
                "portfolio_limits": [{"type": rc["type"], "threshold": rc["threshold"]}],
            },
            rc["name"],
        )

# 显示文字：风险控制扫描耗时 `{(time.monotonic() - sweep_start) / 60:.1f}` 分钟：`{reuse_disclosure(n_done - served, served, len(failures))}`
print(
    f"\nRisk sweep in {(time.monotonic() - sweep_start) / 60:.1f} minutes: "
    f"{reuse_disclosure(n_done - served, served, len(failures))}"
)
if failures:
    failure_frame = pl.DataFrame(failures)
    # 显示文字：`{failure_frame.height}` 项风险叠加失败。不同原因如下：
    print(f"{failure_frame.height} overlays failed. Distinct causes:")
    print(failure_frame.group_by("error").len().sort("len", descending=True))
else:
    # 显示文字：所有风险叠加均成功
    print("no overlay failed")

# %% [markdown]
# <a id="4-what-each-rule-cost-and-what-it-bought"></a>
#
# ## 4. 每项规则付出什么，又换来了什么
#
# `sharpe_delta` 表示相对原资金分配基准的变化，只有这种比较能单独识别规则的影响。若只与零比较，每行看起来都会不错，因为策略在未添加规则前就已经表现为正。
#
# 值得采用的风险控制应该降低回撤，**并且**无需牺牲夏普比率。仅仅减少持仓也能降低回撤。因此真正的问题是，规则是否识别出了值得避免的亏损，抑或只是平掉了一些头寸。

# %% tags=["results"]
# 按本轮晋级的资金分配母策略限定范围。一个预测集可以对应多种分配组合，由分配器及 `top_k` 区分。若只按预测集筛选，就会引入 `top_combos` 以外组合的风险叠加，它们甚至可能进入所报告的领先者名单。
_parents = []
for _row in top_combos.iter_rows(named=True):
    _view = strategy_view(json.loads(_row["spec_json"]))
    _parents.append(
        (
            _row["prediction_hash"],
            _view.get("allocation", {}).get("method", "equal_weight"),
            _view.get("signal", {}).get("top_k"),
        )
    )
risk_df = explorer.risk_impact(parents=_parents)
if risk_df.is_empty():
    raise RuntimeError("the risk-overlay stage registered no readable rows")
# 若登记系统中不存在对应的资金分配母策略，该风险叠加便没有可计算变化的基准。此处列明这类情况，不使用其他策略的基准给它排名。
_orphans = risk_df.filter(pl.col("baseline_sharpe").is_null())
if not _orphans.is_empty():
    # 显示文字：已排除，找不到相符的资金分配母策略：`{', '.join(sorted(set(_orphans['risk_name'].to_list())))}`
    print(
        f"Excluded, no matching parent allocation: "
        f"{', '.join(sorted(set(_orphans['risk_name'].to_list())))}"
    )
    risk_df = risk_df.filter(pl.col("baseline_sharpe").is_not_null())
if risk_df.is_empty():
    raise RuntimeError("no risk overlay could be matched to the allocation it modified")
risk_df.select("risk_name", "risk_type", "sharpe", "max_drawdown", "sharpe_delta").sort(
    "sharpe_delta", descending=True
)

# %% tags=["results"]
for risk_type in risk_df["risk_type"].unique().sort().to_list():
    subset = risk_df.filter(pl.col("risk_type") == risk_type).sort("sharpe_delta", descending=True)
    leader = subset.row(0, named=True)
    # 显示文字：`{subset.height}` 中表现最佳的 `{risk_type:15s}`：`{leader['risk_name']}`（夏普比率 `{leader['sharpe']:+.3f}`，变化 `{leader['sharpe_delta']:+.3f}`）
    print(
        f"{risk_type:15s} best of {subset.height}: {leader['risk_name']} "
        f"(Sharpe {leader['sharpe']:+.3f}, change {leader['sharpe_delta']:+.3f})"
    )
improving = risk_df.filter(pl.col("sharpe_delta") > 0)
# 显示文字：`{risk_df.height}` 个风险叠加中，有 `{improving.height}` 个提高了各自基准的夏普比率
print(f"\n{improving.height} of {risk_df.height} overlays raised the Sharpe of their baseline")

# %% [markdown]
# <a id="sharpe-against-drawdown-one-point-per-overlay"></a>
#
# ### 夏普比率变化与回撤：每项风险叠加对应一个点
#
# 纵轴是相对基准的夏普比率变化，横轴是应用规则后的回撤。位于左上方的规则在降低回撤时没有牺牲夏普比率；左下方的规则以收益为代价换取回撤下降；右侧的规则两者都没有做到。水平虚线代表基准，其下各点均表明规则在此处所关注的指标上使策略变差。

# %%
fig = go.Figure()
for risk_type in risk_df["risk_type"].unique().sort().to_list():
    subset = risk_df.filter(pl.col("risk_type") == risk_type)
    fig.add_trace(
        go.Scatter(
            x=subset["max_drawdown"].to_list(),
            y=subset["sharpe_delta"].to_list(),
            mode="markers",
            name=risk_type,
            text=subset["risk_name"].to_list(),
            hovertemplate="%{text}<br>drawdown %{x:.1%}<br>Sharpe change %{y:+.3f}<extra></extra>",
            marker=dict(size=9, opacity=0.8),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：风险叠加后的最大回撤
fig.update_xaxes(title_text="Maximum drawdown under the overlay")
# 显示文字：相对未叠加基准的夏普比率变化
fig.update_yaxes(title_text="Change in Sharpe against the un-overlaid baseline")
# 显示文字：夏普比率变化与回撤，每项风险叠加对应一个点
fig.update_layout(
    title="Sharpe change against drawdown, one point per overlay",
    height=460,
    width=880,
    margin=dict(t=90),
)
_delta = risk_df["sharpe_delta"]
_dd = risk_df["max_drawdown"]
# 显示文字：散点图展示各风险控制引起的夏普比率变化及其产生的最大回撤。每类规则为一组，虚线表示没有变化。从数据表计得：共 `{risk_df.height}` 项风险叠加，夏普比率变化范围为 `{_delta.min():+.3f}` 至 `{_delta.max():+.3f}`，回撤范围为 `{_dd.min():.1%}` 至 `{_dd.max():.1%}`，有 `{int((_delta > 0).sum())}` 项优于基准。
show_plotly_with_alt(
    fig,
    "Scatter of each risk overlay's change in Sharpe against the maximum drawdown it produced, one "
    "series per rule family, with a dashed line at no change. Counted from the frame: "
    f"{risk_df.height} overlays, Sharpe change from {_delta.min():+.3f} to {_delta.max():+.3f}, "
    f"drawdown from {_dd.min():.1%} to {_dd.max():.1%}, and "
    f"{int((_delta > 0).sum())} overlays above the baseline.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **止损是在押注当前走势将延续，但原策略的判断周期是一个月。** 原信号认为这些基金值得在接下来一个月持有。规则若在第九天关闭头寸，相当于用另一信号——建仓后的价格走势——推翻原判断。上述网格衡量在各个阈值下，这个新信号是否值得听从。
#
# **低于这些基金日常月内波幅的阈值，最容易损害策略。** 它几乎会在每个仓位上触发，把月度策略变成一连串提前结束的持仓，每次都支付往返交易成本。将表中最紧与最宽的阈值对照：若表现随阈值单向变化，网格可能主要在测量规则的触发频率，以及早退次数的影响，而非它选择退出哪些头寸的能力。
#
# **很少触发的规则依然可能发挥作用。** 应用表中数据检验，不宜预先认定罕见规则无关紧要。即使只有少数持仓触及阈值，这些持仓仍会被移除；若它们随后本会持续亏损，少量触发也可能比一项频繁触发的规则更能改变夏普比率。区别在于规则拦下了哪些持仓。这需要结合夏普比率旁边的回撤列观察。
#
# **用不利变动分布校准，才能让阈值反映所交易的标的。** 百分之三对债券基金和杠杆商品基金含义迥异。将同一个整数阈值用于两者，实际上等于使用两种规则；以实测不利变动的分位数为标准，才是同一种相对规则。
#
# **关注指标的变化。** 每种叠加都继承了原本就表现为正的基准，一条夏普比率不错的记录，也可能说明该规则损害了基础策略。判断是否值得使用该规则，要看 `sharpe_delta` 列。
#
# **已知局限。** 这些阈值在最初选策略的同一组验证折上评估，因此在此胜出的风险叠加相当于用同一份数据选择了两遍，本阶段没有对这种偏差作修正。MAE 校准从整段价格历史中提取不利变动，而非仅用各折之前的训练窗口。本案例声明的组合级限制为空，因而本节不能说明这些限制的效果。过程中也没有使用留出期。

# %% [markdown]
# **下一步**：[`17_costs`](17_costs.ipynb) 为基准、资金分配扫描及本风险叠加阶段共同竞争后的优胜组合核算成本；[`20_strategy_analysis`](20_strategy_analysis.ipynb) 随后读回整个过程，并打开留出窗口。
