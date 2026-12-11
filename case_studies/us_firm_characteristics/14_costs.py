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
# <a id="us-firm-characteristics-cost-sensitivity"></a>
#
# # 美国公司特征：交易成本敏感性
#
# **第 18 章：交易成本与执行**
#
# 到目前为止，所有夏普比率都已扣除同一成本假设：每次再平衡按换手量收取 `setup.yaml` 声明的佣金与滑点。一个数值代表了整个交易执行过程，而且是在这些策略诞生之前设定的。本笔记本考察如果这个数值有误，结果会怎样。
#
# 问题在于成本上升时，结果衰减得*有多快*。若夏普比率在网格上缓慢下滑，说明策略优势相对交易支出较大，即使估错执行成本也能承受。若夏普比率陡降，则原先的成绩高度依赖成本假设，真正需要关注的正是这项假设。
#
# 声明的成本水平位于扫描范围内部，所以曲线同时展示了成本低于和高于其他笔记本收费水平的情形。
#
# 第 1–2 节将成本敏感性回测写入登记库。第 3 节仅从中读取结果。
#
# **书中对应内容：** 第 18 章，第 18.2–18.5 节。
#
# **前置条件：** 第 16 章的回测、第 17 章的配置笔记本，以及 [`13_risk_management`](13_risk_management.ipynb)。成本敏感性是选择流程的最后一个阶段：它扫描本案例最终报告的配置，该配置从基线、资产配置和风险叠加三个阶段共同选出，因而必须先完成风险管理。

# %%
# 中文说明
# 美国公司特征：成本。
"""US Firm Characteristics: Costs."""

import json
import time
from collections import Counter

import polars as pl

from case_studies.research import open_study, reuse_disclosure
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    set_backtest_costs_bps,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    backtest_dir,
    load_existing_backtest_hashes,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.sweep_config import get_cost_grid_bps
from utils.paths import get_case_study_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
MAX_SYMBOLS = 0
# 即使下文不直接读取，这两个名称也要保留绑定。测试框架正是据此强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 明确寻找这一对。缺失它们时正式分支会就地重新生成结果，依赖 CI 检出目录没有的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取登记库前先打开案例。在预览层级中，打开案例会激活工作区，在整个进程内改写 `ML4T_OUTPUT_DIR`，随后所有 `get_case_study_dir` 调用均据此解析。若事先构造了 `CASE_DIR`、候选索引或 `BacktestExplorer`，它们就会指向发布版登记库，而本笔记本写入预览登记库，读写便落在了不同位置。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if not LABEL:
    LABEL = bt_config.primary_label

# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)

# %% [markdown]
# <a id="1-which-run-is-swept"></a>
#
# ## 1. 扫描哪项运行
#
# 本次只扫描一个配置，即本案例报告的配置。它是 `resolve_canonical_rank1_lineage` 选出的验证期第一名，这里通过 `resolve_solvent_carrier` 读取，不再排名。
#
# 本笔记本原来会自行重新排名。即使列出的阶段相同，另一种排名也可能得出不同的选择。标准解析器在完全相同的一组时间戳上为 `walk_forward_v2` 保形候选重新排名，并应用 `LABEL_RESTRICTIONS`、`UNIVERSE_RESTRICTIONS` 和 `CARRIER_PINS`；简单按夏普比率排序则不具备这些处理。两者不一致时，这里就会扫描案例没有报告的策略，[`17_strategy_analysis`](17_strategy_analysis.ipynb) 也找不到实际入选策略的成本记录。
#
# `resolve_solvent_carrier` 还会拒绝权益一度归零的入选配置。该多空组合不触发追加保证金，净值可能跌穿零后仍继续复利计算，在已不存在的余额上得出夏普比率，甚至排名第一。解析器会报错，不能悄悄改扫第二名；避免不同笔记本擅自替换配置正是共享解析器的目的。
#
# 打印入选配置的实际来源阶段。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)

# 标签取自入选配置。在本案例中它与声明的主标签相同。读取配置本身的标签，可以确保下面载入的价格、预测以及扫描配置拟合和排名时所用的标签一致。
if carrier["label"] != LABEL:
    # 显示文字：入选配置使用 `{carrier['label']}`，与声明的主标签 `{LABEL}` 不同。
    print(f"Carrier is on {carrier['label']}, not the declared primary label {LABEL}.")
    LABEL = carrier["label"]

# 显示文字：夏普比率=`{carrier['val_sharpe']:.3f}`  阶段=`{carrier['val_stage']}`  模型族=`{carrier['family']}`  配置=`{carrier['config_name']}`  max_drawdown=`{carrier['max_drawdown']:.3f}`  bt_hash=`{carrier['val_backtest_hash'][:8]}`
print(
    f"  Sharpe={carrier['val_sharpe']:.3f}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"max_drawdown={carrier['max_drawdown']:.3f}  bt_hash={carrier['val_backtest_hash'][:8]}"
)

# 风险叠加是否值得采用，由实际结果判断。风险阶段为每项有名称的控制各登记一行，没有给未叠加策略登记行，因此需分别读取两组结果后求差。差值为负说明风险控制未能改善表现，这也是有效的研究结果。
_best = {}
for _stage in ("risk_overlay", "allocation"):
    _frame = resolve_best_backtest_runs(
        CASE_STUDY_ID, LABEL, split="validation", stage=_stage, top_n=1
    )
    _best[_stage] = None if _frame.is_empty() else _frame["sharpe"][0]
if _best["risk_overlay"] is None:
    # 显示文字：风险叠加：没有登记运行，因此上述入选配置未叠加控制。本案例只声明了头寸层面的控制，并使用向量化路径，这些控制在该路径中都无法生效。
    print(
        "  Risk overlay: no run registered, so the carrier above is un-overlaid. This "
        "case study declares position-level controls only and runs the vectorized "
        "path, where none of them can act."
    )
else:
    _delta = _best["risk_overlay"] - _best["allocation"]
    # 显示文字：最佳叠加结果 `{_best['risk_overlay']:.3f}` 与最佳未叠加结果 `{_best['allocation']:.3f}`，差值 `{_delta:+.3f}`
    print(
        f"  Best overlaid {_best['risk_overlay']:.3f} vs best un-overlaid "
        f"{_best['allocation']:.3f}, difference {_delta:+.3f}"
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique()}` 个资产
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} assets")

# %% [markdown]
# <a id="2-cost-grid-sweep"></a>
#
# ## 2. 扫描成本网格
#
# 各入选运行在所声明网格的每个成本水平上重新执行，佣金与滑点各占一半。策略的其他方面保持一致，因此各行的差异完全来自交易收费。
#
# 成本网格通过换手率影响策略。本面板每月才再平衡，因此换手率较低：同样的成本每月支付一次，而日频策略每天要付一次，故相同基点数对月频策略的影响小得多。原因是再平衡频率，而非信号本身更优。这也说明了下面的曲线为何能在足以摧毁高频策略的成本范围内仍保持平坦。
#
# 回测哈希涵盖完整的策略规格。如果某个水平已按相同规格登记，则从登记库取回结果，无需重算。下面分别报告两件事：阶段中包含多少结果（冷启动和缓存重跑相同，读者关心），以及此次实际执行了多少工作（维护者关心）。若只给一个数，两者便无从区分，缓存重跑也会声称自己执行了实际上没跑的十一次回测。
#
# 三项执行计数之和等于尝试的成本水平数。`n_done` 统计尝试次数，因此计算成功数必须扣掉失败数，否则会重复计算失败项。
#
# 是否复用由 `backtest_run_status` 判断，与 `run_backtest` 作决定时的调用相同。若仅将哈希与循环前的登记库快照比较，遇到已登记但缺少 `daily_returns.parquet` 的行就会出错：运行器实际会重算，而快照会错报为复用，掩盖真实工作量。
#
# `run_backtest` 在调用内部填入配置器默认值，因此由本笔记本持有的规格计算出的哈希未必是登记的哈希。集合使用运行器实际返回的哈希作为键。

# %% tags=["results"]
n_total = len(COST_GRID_BPS)
n_done = 0
n_failed = 0
n_reused = 0
failures: Counter[str] = Counter()
swept_hashes: list[str] = []
reusable_before = {
    _hash
    for _hash in load_existing_backtest_hashes(CASE_STUDY_ID, stage="cost_sensitivity")
    if (backtest_dir(CASE_STUDY_ID, _hash) / "daily_returns.parquet").exists()
}
t0 = time.time()

pred_hash = carrier["val_prediction_hash"]
base_spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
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

        swept_hashes.append(result.backtest_hash)
        if result.backtest_hash in reusable_before:
            n_reused += 1
        # 显示文字：[`{n_done}`/`{n_total}`] `{alloc_method}`，成本 `{cost_bps:g}` 个基点：夏普比率=`{result.metrics.get('sharpe', 0):.3f}`
        print(
            f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps:g} bps: "
            f"Sharpe={result.metrics.get('sharpe', 0):.3f}"
        )
    except Exception as error:
        # 记录失败次数，下面的汇总会报告；循环后的检查若发现未登记任何结果，将拒绝继续。
        n_failed += 1
        failures[f"{type(error).__name__}: {error}"] += 1
        # 显示文字：[`{n_done}`/`{n_total}`] `{alloc_method}`，成本 `{cost_bps:g}` 个基点：失败 — `{type(error).__name__}`：`{error}`
        print(
            f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps:g} bps: "
            f"FAILED - {type(error).__name__}: {error}"
        )

elapsed = time.time() - t0
stage_total = len(load_existing_backtest_hashes(CASE_STUDY_ID, stage="cost_sensitivity"))
# 显示文字：成本敏感性阶段：已登记 `{stage_total}` 次回测。
print(f"\nCost-sensitivity stage: {stage_total} backtests registered.")
# 显示文字：本次执行：`{reuse_disclosure(n_done - n_reused - n_failed, n_reused, n_failed)}`，尝试了 `{n_done}` 个水平，共声明 `{n_total}` 个，用时 `{elapsed:.0f}` 秒。
print(
    f"This execution: {reuse_disclosure(n_done - n_reused - n_failed, n_reused, n_failed)}, "
    f"over {n_done} of {n_total} declared levels "
    f"attempted in {elapsed:.0f}s."
)
for reason, count in failures.most_common():
    print(f"  {count:>3} x {reason[:150]}")

# %% [markdown]
# 第 3 节读取登记库；从它看来，没有写入任何结果的扫描和写入全部结果的扫描可能毫无区别：两者都能用早先留下的行绘图。因此不能只统计失败，还必须按计数决定停止。
#
# 只要有一次失败就停止。第 3 节承诺打印每个水平，并依据网格上限判断曲线是否在范围内触零，因此缺失的那个水平恰好可能决定结论。缺一个格子不能简单视为缩小了网格。

# %%
if n_failed:
    raise RuntimeError(
        f"{n_failed} of {n_total} cost levels failed, so the grid section 3 renders is "
        "incomplete. Its prose tells the reader every level is shown and that the top of "
        "the grid decides whether the curve reaches zero inside it, and a missing level "
        "may be exactly that one - so a partial sweep is not a partial result here."
    )

# %% [markdown]
# <a id="3-cost-sensitivity-analysis"></a>
#
# ## 3. 成本敏感性分析
#
# 本节**只读**，从登记库读回成本敏感性记录。
#
# 读这条曲线要看斜率。其高度是前面笔记本已报告的夏普比率，继承了前序选择的影响。斜率提供了新信息，说明原先的夏普比率在多大程度上依赖执行假设。若曲线在网格范围内降至零，即可指出策略不再值得交易的成本水平；若未触零，只能说该水平超出了测试范围。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %% [markdown]
# 读取范围限定为上述扫描登记的回测。成本敏感性表会跨运行和标签积累记录，而上游阶段每次重跑都可能改变入选策略。若不限定范围，便会将当前曲线和所有旧曲线混在一起，按每个配置器各画成一条序列。
#
# 预测不等于策略，因此只按预测限定还不够。已弃用的 `walk_forward_v2` 保形扫描与后来取代它的 `walk_forward_v3` 扫描均使用同一预测集，都已登记，也都属于 `conformal_weighted`。按预测筛选会在同一个配置器名称下得到二十二行，把两次扫描画成一条线。

# %%
cost_df = explorer.cost_sensitivity(backtest_hashes=swept_hashes)

# %% [markdown]
# 下图展示斜率，下面先列出绘图所用的数据。要把衰减速度与自己的执行成本估计相比较，读者需要各水平的实际数值。这里打印全部水平，覆盖 Polars 默认只显示十行的设置，确保决定曲线是否在网格内触零的最高成本行不会被省略。

# %% tags=["results"]
if cost_df.is_empty():
    # 显示文字：登记库中没有成本敏感性数据
    print("No cost sensitivity data in registry")
else:
    with pl.Config(tbl_rows=cost_df.height):
        print(cost_df.sort("allocator", "cost_bps"))

# %%
import matplotlib.pyplot as plt

if not cost_df.is_empty():
    fig, ax = plt.subplots(figsize=(10, 4))

    for alloc in cost_df["allocator"].unique().sort().to_list():
        subset = cost_df.filter(pl.col("allocator") == alloc).sort("cost_bps")
        ax.plot(subset["cost_bps"].to_list(), subset["sharpe"].to_list(), marker="o", label=alloc)

    ax.axhline(0, color=COLORS["recede"], linestyle="--", alpha=0.7)
    # 标出所声明的成本水平，方便读者判断曲线上哪个位置是本案例其余分析实际使用的水平，哪些是假设情景。
    declared_bps = bt_config.commission_bps + bt_config.slippage_bps
    ax.axvline(declared_bps, color=COLORS["amber"], linestyle=":", alpha=0.8)
    ax.annotate(
        "declared",
        xy=(declared_bps, ax.get_ylim()[0]),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=8,
        color=COLORS["amber"],
    )
    # 显示文字：每条腿收取的佣金与滑点之和（基点）
    ax.set_xlabel("Commission plus slippage charged per leg (bps)")
    # 显示文字：扣费后夏普比率
    ax.set_ylabel("Sharpe, net of the charge")
    # 显示文字：在最高达 50 个基点的网格中，没有任何水平使优势转负
    # 显示文字：验证期各月；策略相同，只改变交易费率
    add_message_title(
        ax,
        "No level in the 50 bps grid turns the edge negative",
        subtitle="Validation months; the strategy is unchanged, only what it pays to trade",
    )
    ax.legend(frameon=False)
    # 不调用 tight_layout()：仓库的 matplotlibrc 已全局设置 `figure.constrained_layout.use: True`。若再调用 tight_layout()，Matplotlib 会切换布局引擎，并在图下方的标准错误输出块中显示提示。
    # 显示文字：折线图展示每条腿所收佣金和滑点合计从零至五十个基点时的验证期夏普比率。曲线从略低于 3.66 开始，几乎沿直线降至右端约 3.36，整个网格内均远高于零值虚线。左侧附近的竖点线标出案例其余部分实际使用的成本，绝大部分扫描范围位于其右侧。
    show_with_alt(
        fig,
        "Line chart of validation Sharpe against the total commission and slippage "
        "charged per leg, from zero to fifty basis points. The line starts just under "
        "3.66 and falls almost straight to about 3.36 at the right edge, staying far "
        "above the dashed zero reference across the whole grid. A dotted vertical "
        "marker near the left shows the cost level the rest of the case study was "
        "charged at, with most of the swept range lying to its right.",
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能确立什么，又有哪些问题仍待回答
#
# 曲线描述的是单一策略：在各个成本水平下，重新执行验证期夏普比率最高的那项运行。因此它回答的是，若执行定价不同，*这一项*成绩会如何变化。至于成本假设不同时是否会选出别的策略，则是更广的问题，因为产生当前入选运行的选择本身也基于声明成本下的结果。
#
# 曲线高度包含此前各阶段选择的影响，不应将它解读为策略未来收益的估计。本笔记本新增的信息是斜率，策略分析笔记本用的也是这部分。
#
# 所有数据均来自验证期月份。这里既不读取留出期，也不依据留出期作选择；它留待策略分析笔记本处理。
#
# **下一步：** [`15_holdout_predictions`](15_holdout_predictions.ipynb) 用留出窗口开始前的历史数据重新拟合上述配置，[`16_holdout_backtest`](16_holdout_backtest.ipynb) 用它交易，[`17_strategy_analysis`](17_strategy_analysis.ipynb) 再将本次扫描与留出期结果一并读回。风险管理已经先于本笔记本完成，其结果是上述选择的候选来源之一。
