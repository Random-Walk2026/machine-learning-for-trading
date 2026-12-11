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
# <a id="crypto-perpetuals-how-much-friction-the-surviving-configuration-absorbs"></a>
#
# # 加密货币永续合约：最终入选的配置能承受多大的交易摩擦
#
# 到目前为止，所有回测都按 `config/setup.yaml` 中规定的同一套费率计费。本笔记本将通过全部筛选的配置固定下来：模型、检查点、入场规则、资金分配器和风险控制措施全部保持不变，只改变交易成本。
#
# **本阶段不做筛选。** 前后共有三个阶段逐步缩小候选范围：基线回测运行全部配置，资金分配阶段运行排名前十的配置，风险叠加阶段只运行排名第一的配置。成本敏感性分析也只运行排名第一的配置，但它要回答的是有关已选配置的问题，无须在候选配置间取舍。因此，答案是一条曲线，而不是一份排名。后续阶段也不会从这里读取排名。
#
# 之所以用曲线来呈现结果，是因为单一的成本假设只是一种估计。规定的费率方案只是曲线上的一个点。如果结果只在这一点成立，它反映的就是这项估计，而不是策略本身。曲线展示的是：在结论改变之前，成本假设还有多大的变动空间。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 将以基点表示的成本水平理解为按成交名义金额收取的费用，并说明为什么给定费率对夏普比率的影响取决于换手率，而非费率本身。
# - 区分逐笔收取的执行费用与持仓产生的资金费用现金流：前者随交易费率同比例变化，后者不随之变化。
# - 从成本上升导致表现衰减的曲线中找出盈亏平衡点，而不只看单个点估计。
# - 说明为什么统一的成本网格是衡量敏感性的坐标轴，并不能原样复现规定的费用结构。
#
# **书中对应章节**：第 18 章（交易成本）。
#
# **前置条件**：[`15_risk_management`](15_risk_management.ipynb) 已为每个标签冻结一个候选集。
#
# **写入内容**：为每个标签与成本水平的组合写入一次 `stage='cost_sensitivity'` 回测。不写入候选集，因为本阶段不从任何结果中做选择。

# %%
# 中文说明
# 对最终入选的加密货币永续合约配置，逐一测试规定网格中的各个成本水平。
"""Sweep the declared cost grid across the surviving crypto perpetuals configuration."""

import sqlite3
from contextlib import closing
from copy import deepcopy
from typing import Any

import plotly.graph_objects as go
import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    selected_final_result,
)
from case_studies.research import open_study, run_backtests
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.sweep_config import get_cost_grid_bps
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v1"

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行写入和读回自身结果的位置取决于运行层级：正式运行使用已发布的案例目录，其他运行使用独立的预览目录。在两个层级中，`study.root` 都指向已发布的目录，因此预览运行若从这里读取，读到的就是其他运行的注册表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
# 正式运行读取筛选流程中已冻结的集合，并发布自己的集合；预览运行只读写自己生成的内容。决定这一行为的是运行层级，与工作区无关：为正式运行指定工作区，只是让整套计算将结果写到别处，因此它仍读取正式层级的记录，并将结果发布到指定的注册表。过去在这里检查 WORKSPACE，会让这样的运行把自己当成预览运行，因而看不到自己的笔记本 14 刚写入的正式分配记录，随后报错停止：'no preview baseline or allocation backtest ... traded in this workspace'。
CANONICAL_RUN = EXECUTION_TIER == "canonical"
case_config = get_backtest_config("crypto_perps_funding")

# %% [markdown]
# <a id="1-the-configuration-under-test"></a>
#
# ## 1. 接受测试的配置
#
# **测试对象是本案例最终交付的配置，也就是风险管理阶段的优胜者。** 筛选按顺序进行，成本测试是最后一个阶段。因此，值得衡量成本敏感性的，是经过此前所有阶段筛选的配置：先做基线回测，再确定仓位大小，最后测试叠加风控。
#
# 过去，这里读取的是倒数第二阶段选出的资金分配优胜者。只有在没有任何叠加风控改善无保护组合表现时，它才与风险管理阶段的优胜配置相同。一旦有风控改善了表现，按各个成本档位测得的策略表现就属于一个最终并未交付的配置。由于成本测试记录不进入候选池，后续阶段也不会揭示这种不一致。在 `cme_futures` 上，两者确有差异：叠加风控前的优胜配置夏普比率为 1.209，风险管理后排名第 1 的配置则为 1.274。
#
# **未叠加风控的配置也可以胜出。**
# [`15_risk_management`](15_risk_management.ipynb) 将基线、资金分配结果和叠加风控结果按标签分别冻结为一个候选集。如果某个标签下的最佳配置没有风控模块，说明没有风控改善该标签下的表现，并非风险管理阶段运行失败。
#
# 从冻结的候选集读回所选配置很重要，因为候选集不可变，重新查询注册表的结果却可能改变。注册表会不断增长。后续运行只要新增一项结果，再次查询“最佳结果”时就可能得到不同的答案，成本曲线描述的配置也就可能偏离上一阶段选定的配置。`CandidateSet.one` 将名称解析为唯一标识，无法唯一解析时就抛出异常。

# %%
chosen_by_label = {
    label: selected_final_result(study, label=label, canonical=CANONICAL_RUN) for label in labels
}

# %% [markdown]
# 每个标签一行。`stage` 表明最终入选的配置来自此前三个阶段中的哪一个：基线回测、资金分配网格或风险叠加。等权配置仍有资格入选。如果它在某个标签下胜出，说明没有分配器能超过它。如果某个标签对应的阶段为 `risk_overlay`，说明有一项风控措施通过了筛选，下面的成本测试会保留该措施。

# %% tags=["results"]
backtests = study.backtests.table(include_preview=not CANONICAL_RUN)
selected = backtests.filter(
    pl.col("backtest_hash").is_in([result.hash for result in chosen_by_label.values()])
).select(
    "label",
    "stage",
    "family",
    "config_name",
    "signal_method",
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
    "sharpe",
    "avg_turnover",
    "prediction_hash",
)
if selected.height != len(chosen_by_label):
    raise RuntimeError("a selected result is absent from the backtest catalog")
selected.sort("label")

# %% [markdown]
# <a id="2-the-grid-and-what-a-level-on-it-means"></a>
#
# ## 2. 成本网格及各档位的含义
#
# `config/setup.yaml` 在 `backtest.sweep.cost_grid_bps` 中规定了各个档位。每一档表示**按成交名义金额计算的往返交易成本，以基点计**，其中佣金和滑点各占一半。所有案例的成本测试都沿用这一拆分方式，因此可以将这里的曲线与其他案例的曲线对照解读。
#
# **网格是衡量敏感性的坐标轴，并不复现规定的费用结构。** 本案例依据交易所的吃单费率档，为这些合约设定的生产费率方案是 4 个基点的佣金，加上 1 个基点的预估滑点。合计 5 个基点。网格中也有 5 个基点这一档，但它将总成本均分。因此，名义上的摩擦总量相同，分配方式却不同，并非按已登记的生产参数重跑一次。滑点会改变成交价，佣金则按成交价所对应的名义金额收取，因此精确到美元，两者不能等额互换。解读这条曲线时，应将它视为策略对统一成本水平的响应。
#
# 网格上限刻意设得比这些交易场所实际收取的任何费率都高。在主流交易所，交易永续合约用不了 50 个基点。之所以仍测试这一档，是因为从合理成本水平延伸到不合理成本水平的这段曲线，能显示策略究竟有没有承受成本上升的余地。

# %%
cost_grid = get_cost_grid_bps("crypto_perps_funding")
if not cost_grid:
    raise RuntimeError("crypto_perps_funding declares no backtest.sweep.cost_grid_bps")
declared_total = case_config.commission_bps + case_config.slippage_bps
# 显示文字：共规定 `{len(cost_grid)}` 个成本档位：`{', '.join((f'{level:g}' for level in cost_grid))}` 个基点。
# 生产费率方案：`{case_config.commission_bps:g}` 个基点的佣金 + `{case_config.slippage_bps:g}` 个基点的滑点 = 合计 `{declared_total:g}` 个基点
# 显示文字：(属于网格中的一个档位)
# 显示文字：(不属于网格中的任何档位)
print(
    f"{len(cost_grid)} declared levels: {', '.join(f'{level:g}' for level in cost_grid)} bps.\n"
    f"Production schedule: {case_config.commission_bps:g} bps commission + "
    f"{case_config.slippage_bps:g} bps slippage = {declared_total:g} bps total"
    + (" (a level on the grid)" if declared_total in cost_grid else " (not a level on the grid)")
)

# %% [markdown]
# <a id="3-running-the-sweep"></a>
#
# ## 3. 逐档运行成本测试
#
# 对于每个标签，从所选结果已登记的规格中读取其策略，在每个成本档位各重跑一次。这里不重建策略的任何部分：入场规则和资金分配器直接读自此前两个阶段已经确定的字段，无须重新构造。这样，即使配置这些字段的方式改变，也不会悄然为另一个策略生成成本曲线。
#
# 加载价格数据时一并载入分配器预热所需的历史数据，窗口与资金分配阶段完全相同。如果基于统计矩的分配器在这里看到的历史更短，它算出的权重就会不同，而这一差异会被误归因于成本水平。
#
# 随后，将每个成本档位的回测与其来源结果逐项核对。核对时只剔除两个成本字段和章节标签，其余字段必须完全一致。从原记录读回策略保证了成本测试针对正确的配置，逐项核对则让错误的测试结果无法发布：漏掉一个配置模块不会改变结果行数，若不核对就无从察觉。


# %%
def _non_cost_projection(spec: dict[str, Any]) -> dict[str, Any]:
    # 中文说明
    # 回测中所有不应随测试成本档位而改变的内容。
    #
    # 传入 `risk` 才能让各档回测沿用正确的风控配置，比较投影后保留的字段则能阻止错误结果发布。即使漏掉一个策略模块，回测仍能成功运行，登记的行数也符合预期，测算的却是另一个配置的成本影响。因此必须检查规格，不能只检查行数。
    """Everything about a backtest that sweeping the cost level must not change.

    Passing `risk` is what makes the sibling right; comparing the projections is what makes
    getting it wrong impossible to publish. A dropped strategy block leaves a run that
    succeeds, registers the expected number of rows and prices a different configuration, so
    the check has to be on the specification rather than on the count.
    """
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    config = projected.get("backtest_config", {})
    config.pop("commission", None)
    config.pop("slippage", None)
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是执行回测的机器上预设文件的绝对路径。它不参与标识回测。如果保留该路径，那么只要检出的代码位于不同目录，即使策略毫无变化，核对也会失败。
        metadata.pop("preset_path", None)
    return projected


cost_runs = []
for label in labels:
    chosen = chosen_by_label[label]
    strategy = chosen.spec()["strategy"]
    allocation = strategy.get("allocation")
    # 保留风控配置，不可丢弃。风险管理在本阶段之前运行，因此所选配置可能带有风险叠加措施。如果去掉该措施再测算成本，逐档测试的就会是一个与上一阶段所选策略不同的策略，而两者的差异会被报告为成本的影响。
    risk = strategy.get("risk")
    warmup = strategy_warmup_periods({"allocation": allocation} if allocation else {})
    prices = load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=warmup
    )
    predictions = study.predictions.table(include_preview=not CANONICAL_RUN).filter(
        pl.col("prediction_hash") == chosen.spec()["backtest_config"]["metadata"]["prediction_hash"]
    )
    if predictions.height != 1:
        raise RuntimeError(f"{label}: the selected prediction set is not uniquely resolvable")
    for level in cost_grid:
        execution = run_backtests(
            study,
            predictions=predictions,
            signal=strategy["signal"],
            allocation=allocation,
            risk=risk,
            costs={
                "model": "percentage",
                "commission_bps": level / 2,
                "slippage_bps": level / 2,
            },
            prices=prices,
            chapter="ch18",
            population_name=(
                f"crypto-cost-{label}-{level:g}bps-{POPULATION_SUFFIX}" if CANONICAL_RUN else None
            ),
        )
        for result in execution.results:
            if _non_cost_projection(result.spec()) != _non_cost_projection(chosen.spec()):
                raise RuntimeError(
                    f"{label} @ {level:g} bps: a cost sibling changed a non-cost strategy field"
                )
        cost_runs.extend(result.hash for result in execution.results)
        # 显示文字：`{label}` @ `{level:g}` 个基点：已登记 `{len(execution.results)}` 次回测
        #   本次执行情况：`{execution.disclosure()}`
        print(
            f"{label} @ {level:g} bps: {len(execution.results)} backtests registered\n"
            f"  this execution: {execution.disclosure()}"
        )

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 测试结果
#
# 从注册表读回结果。`cost_bps` 从每份已登记的规格中还原，不沿用循环中的值，因此表中列出的是实际运行的设置，而非原本打算运行的设置。


# %%
def funding_metrics(study_root) -> pl.DataFrame:
    # 中文说明
    # 每次已登记回测的资金费用结算金额。
    #
    # 预测目录和回测目录列出的是流程中各案例共用的指标。资金费用不在其中，因为只有采用资金费用结算机制的品种才有这一项。在这里单独读取即可使用这一列，无须为了一个案例特有的收支项目扩充共享目录。
    """Settled funding per registered backtest.

    The prediction and backtest catalogs project the metrics the pipeline shares across
    case studies, and funding is not one of them - it exists only where the instrument
    settles it. Reading it here keeps the column available without widening a shared
    catalog for one case study's economics.
    """
    with closing(
        sqlite3.connect(f"file:{study_root / 'run_log' / 'registry.db'}?mode=ro", uri=True)
    ) as db:
        rows = db.execute(
            "SELECT backtest_hash, funding_pnl, funding_events, funding_settlements "
            "FROM backtest_metrics"
        ).fetchall()
    return pl.DataFrame(
        rows,
        schema=["backtest_hash", "funding_pnl", "funding_events", "funding_settlements"],
        orient="row",
    )


# %%
commission_rate = pl.col("spec_json").str.json_path_match("$.backtest_config.commission.rate")
slippage_rate = pl.col("spec_json").str.json_path_match("$.backtest_config.slippage.rate")
# 按哈希值指定要读回的记录，不笼统读取“这些标签下的所有 cost_sensitivity 记录”。注册表保留每一代结果。如果原候选集被取代，导致本次运行选中的配置发生变化，旧配置的各档成本记录仍会保留。如果按标签全读，下面的行数检查就会让一次有效的重跑报错，即便画出曲线，也会混入两个配置的结果。
curve = (
    study.backtests.table(include_preview=not CANONICAL_RUN)
    .filter(pl.col("backtest_hash").is_in(cost_runs))
    .with_columns(
        ((commission_rate.cast(pl.Float64) + slippage_rate.cast(pl.Float64)) * 10_000)
        .round(6)
        .alias("cost_bps")
    )
    .join(funding_metrics(STORAGE_ROOT), on="backtest_hash", how="left")
    .sort("label", "cost_bps")
)
if curve.filter(pl.col("funding_pnl").is_null()).height:
    raise RuntimeError("a registered cost cell has no settled funding recorded")
if curve.filter(~pl.col("complete")).height:
    raise RuntimeError("the cost sweep registered an incomplete result")
expected = len(labels) * len(cost_grid)
if curve.height != expected:
    raise RuntimeError(f"expected {expected} cost cells, the registry holds {curve.height}")

# %% [markdown]
# 每个标签与成本档位的组合占一行。`total_commission` 和 `total_slippage` 是引擎实际计入的佣金和滑点成本，单位为美元。`funding_pnl` 是同期结算的资金费用，不受成本档位影响。

# %% tags=["results"]
curve.select(
    "label",
    "cost_bps",
    "sharpe",
    "total_return",
    "num_trades",
    "avg_turnover",
    "total_commission",
    "total_slippage",
    "funding_pnl",
)

# %% [markdown]
# <a id="the-decay-and-where-it-crosses-zero"></a>
#
# ### 夏普比率如何衰减，在何处穿过零线
#
# 盈亏平衡点是曲线穿过夏普比率零线时的成本水平。其数值通过在零线交点两侧的两个成本档位之间插值得到，而不是直接取最近的网格点。如果某个标签的曲线始终未穿过零线，就明确说明没有可报告的盈亏平衡点，不填入推测值：一个在零成本时夏普比率就已为负的策略，无法再靠降低成本变得可行；一个在 50 个基点时夏普比率仍为正的策略，其成本余量则超过了网格可测的范围。


# %%
def breakeven_bps(panel: pl.DataFrame) -> float | None:
    # 中文说明
    # 验证期夏普比率穿过零线时的成本水平，通过在交点两侧的成本档位之间线性插值得到。
    """Cost level where validation Sharpe crosses zero, linearly between bracketing levels."""
    rows = panel.sort("cost_bps").select("cost_bps", "sharpe").rows()
    for (low_cost, low_sharpe), (high_cost, high_sharpe) in zip(rows, rows[1:], strict=False):
        if (low_sharpe > 0) != (high_sharpe > 0):
            span = low_sharpe - high_sharpe
            if span == 0:
                return low_cost
            return low_cost + (high_cost - low_cost) * low_sharpe / span
    return None


# %%
breakevens = {label: breakeven_bps(curve.filter(pl.col("label") == label)) for label in labels}
for label in labels:
    panel = curve.filter(pl.col("label") == label).sort("cost_bps")
    crossing = breakevens[label]
    at_zero = panel.item(0, "sharpe")
    if crossing is not None:
        # 显示文字：`{label}`：零成本时夏普比率为 `{at_zero:.2f}`，在 `{crossing:.1f}` 个基点附近穿过零线
        print(f"{label}: Sharpe {at_zero:.2f} at no cost, crossing zero near {crossing:.1f} bps")
    elif at_zero > 0:
        # 显示文字：`{label}`：零成本时夏普比率为 `{at_zero:.2f}`，在 `{max(cost_grid):g}` 个基点时仍高于零
        print(
            f"{label}: Sharpe {at_zero:.2f} at no cost, still above zero at {max(cost_grid):g} bps"
        )
    else:
        # 显示文字：`{label}`：零成本时夏普比率为 `{at_zero:.2f}`，在网格的所有档位均低于零
        print(f"{label}: Sharpe {at_zero:.2f} at no cost, below zero across the whole grid")

# %% [markdown]
# 每条线对应一个标签。竖线标出生产费率方案规定的总成本，水平线标出夏普比率为零的位置。如果一条曲线在图的最左端就已低于水平线，那么该配置的问题并不出在成本水平上。

# %%
fig = go.Figure()
palette = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]]
for index, label in enumerate(labels):
    panel = curve.filter(pl.col("label") == label).sort("cost_bps")
    fig.add_trace(
        go.Scatter(
            x=panel.get_column("cost_bps").to_list(),
            y=panel.get_column("sharpe").to_list(),
            mode="lines+markers",
            name=label,
            line={"color": palette[index % len(palette)]},
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(
    x=declared_total,
    line_width=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text=f"declared {declared_total:g} bps",
    annotation_position="top",
)
# 显示文字：按成交名义金额计算的往返成本（基点）
# 显示文字：验证期年化夏普比率
fig.update_layout(
    title={
        "text": "Validation Sharpe against round-trip cost"
        "<br><sup>One line per label, each holding its surviving configuration fixed</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Round-trip cost on traded notional (bps)",
    yaxis_title="Annualized validation Sharpe",
    height=520,
    width=1000,
)
# 显示文字：折线图展示验证期年化夏普比率随往返交易成本（以基点计）的变化，每条线对应一个标签。水平虚线标出夏普比率为零的位置，竖直点线标出生产费率方案规定的总成本。随着成本上升，每条线都向下倾斜。图左端各条线之间的间距，大于其中任何一条线在整个网格范围内的降幅。
show_plotly_with_alt(
    fig,
    "Line chart of annualized validation Sharpe against round-trip trading cost in basis points, "
    "one line per label. A dashed horizontal line marks zero Sharpe and a dotted vertical line "
    "marks the declared production cost total. Every line slopes downward as cost rises, and the "
    "spacing between the lines at the left edge is larger than the amount any of them falls "
    "across the whole grid.",
)

# %% [markdown]
# <a id="what-the-cost-level-moves-and-what-it-does-not"></a>
#
# ### 哪些费用随成本水平变化，哪些不变
#
# 这个组合承担两类费用，上图的横轴只涉及其中一类。佣金和滑点成本按笔发生，因此既与费率成正比，也与组合的换手规模成正比。资金费用则每 8 小时按结算时点持有的头寸结算，属于持仓成本，而非建仓成本，完全不受这里的成本档位影响。
#
# 因此，在下面的表中，资金费用一列的数值在各档位保持不变，执行成本各列的数值却会变化。同样因为这一点，永续合约成本测试所回答的问题比股票组合成本测试更窄：执行成本只是永续合约策略所承担的交易摩擦的一部分。

# %% tags=["results"]
curve.group_by("label").agg(
    levels=pl.len(),
    sharpe_at_zero=pl.col("sharpe").filter(pl.col("cost_bps") == 0).first(),
    sharpe_at_max=pl.col("sharpe").filter(pl.col("cost_bps") == max(cost_grid)).first(),
    execution_cost_range=(
        (pl.col("total_commission") + pl.col("total_slippage")).max()
        - (pl.col("total_commission") + pl.col("total_slippage")).min()
    ),
    funding_range=pl.col("funding_pnl").max() - pl.col("funding_pnl").min(),
    median_turnover=pl.col("avg_turnover").median(),
).sort("label")

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读要点
#
# **换手率决定成本的放大程度。** 成本档位表示费率，只有发生交易才会产生费用。即使成本档位相同，两个配置的夏普比率降幅也会不同，差别在于每次再平衡时各自换掉了多大比例的持仓。这就联系到上一阶段：资金分配得越均匀，组合的换手就越多。因此，如果根据某个成本档位下测得的夏普比率来选择仓位配置，也就在一定程度上押注该成本假设成立。
#
# **盈亏平衡点要从曲线上确定，单个点估计无法给出。** 规定的费率方案只是读者可能采用的多种假设之一。如果只报告这一假设下的夏普比率，读者就无从判断，交易台的执行表现稍差一些时，结果是否仍然成立。规定的成本档位到零线交点的距离就是成本余量。如果策略毫无余量，它所公布的结果就有赖于成本模型完全准确。
#
# **资金费用不在这条坐标轴上。** 每个档位都按相同方式重新结算资金费用，因为资金费用每 8 小时按结算时点的持仓计收，与交易费率无关。因此，永续合约策略有两个独立的摩擦成本项，本笔记本只改变其中一项。一个策略即使经得起执行成本变化，也仍可能被维持持仓所支付的资金费用拖垮。
#
# **已知局限。** 网格对所有合约采用相同档位，而这些交易场所的实际买卖价差因合约而异：主流币合约的成交价差远小于其他币种的合约。因此，统一的成本档位会高估组合中流动性较好部分的成本，低估其余部分的成本。此外，测试改变成本时固定了再平衡频率，而调仓频率涉及另一面权衡：降低交易频率能减少摩擦成本，也会放慢策略对模型信号的反应。这里既没有改变合约间的成本差异，也没有改变调仓频率，两者都涉及代价。
#
# **下一步**：[`19_strategy_analysis`](19_strategy_analysis.ipynb) 将作出本案例旨在完成的那项最终选择，并说明根据整个筛选过程，可以对这一选择有多大把握。
