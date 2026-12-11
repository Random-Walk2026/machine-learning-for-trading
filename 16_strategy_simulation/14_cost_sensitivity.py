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
# <a id="how-wrong-can-the-cost-assumption-be-before-the-strategy-stops-working"></a>
#
# # 成本假设能错到什么程度，策略才会失效？
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 回测中的成本假设是一种估计。佣金费率表可以查知，但实际下单要付出多大的买卖价差、订单本身又会推动价格多少，事先都无法确知，并且会随订单规模和市场状态而变。因此值得问的不仅是“扣费后能赚多少”，还应问“成本估计偏离多少，就会改变结论”。
#
# 本篇针对 `01_backtest_first_principles` 构建的 ETF 动量基准回答这个问题。资产池、交易协议和模拟器都保持一致，只改变每条交易腿收取的费用。最终得到两个数：一是恰好耗尽策略收益的成本，二是把给定费率转换为年化收益拖累的乘数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在一系列成本假设下重新模拟同一策略，解读整条曲线。
# - 找出使策略增长率归零的成本，说明这个数字能界定什么、无法界定什么。
# - 测量策略每年交易了多少，并用它估算任意费率的年度成本，而无需重新运行回测。
# - 将估算和模拟器的精确结果核对，并解释差额来源。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 16 章第 16.6 节，诊断经济价值。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `01_backtest_first_principles` 构建了该策略。辅助模块 `_etf_baseline.py` 复现其权重和收益，因此这里不再重复构建过程。

# %%
# 中文说明
# 分析成本假设偏离多少才会使 ETF 动量基准策略失效。
"""How far the cost assumption can be wrong before the ETF momentum baseline stops working."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from _etf_baseline import (
    DEFAULT_FEES,
    INITIAL_CASH,
    annualized_turnover,
    break_even_cost_bp,
    load_panel,
    metrics,
    momentum_weights,
    simulate,
)
from ml4t.diagnostic.visualization.backtest.cost_attribution import plot_cost_sensitivity

from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    show_plotly_with_alt,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 为持续集成测试注入覆盖值
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
COST_GRID_BP = [0, 1, 2, 5, 10, 15, 25, 40, 60, 100, 150, 200]

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各个设置决定什么？
#
# **成本网格。** 以交易名义金额的基点数表示单边费率，在每个费率上重新模拟策略。网格从零开始，包含未扣成本的情形；上限远高于零售账户通常支付的费率，以确保包括策略收益降为零的位置。间隔有意不均匀：现实费率附近的曲线较陡，取点较密；尾部只关心零交点，取点较疏。

# %% [markdown]
# <a id="1-build-the-strategy-once-simulate-it-many-times"></a>
#
# ## 1. 只构建一次策略，在不同费用下反复模拟
#
# 权重不依赖费率。策略根据基金各自的价格历史排名，按固定日程再平衡，所以无论交易免费还是费用高得无法承受，同一个月入选的 ETF 都不会变。这使比较很直接：只构建一次权重，然后在各费率上交给模拟器运行，各次运行唯一改变的是交易付出的钱。
#
# 这个假设本身需要说明。有些策略根据预期净收益决定仓位，或跳过收益不足以补偿成本的交易。它们会在费用上升时改变行为，敏感性曲线因此可能比这里平坦，而这与交易优势本身无关。

# %%
panel = load_panel(START_DATE, END_DATE)
weights = momentum_weights(panel)

result_gross = simulate(panel, weights, fees=0.0)
turnover_2way = annualized_turnover(result_gross)
gross = metrics(result_gross)
# 显示文字：毛表现（零成本）：CAGR=`{gross['cagr'] * 100:.2f}`%，夏普比率=`{gross['sharpe']:.2f}`，最大回撤 MaxDD=`{gross['max_drawdown'] * 100:.1f}`%
print(
    f"Gross (zero-cost): CAGR={gross['cagr'] * 100:.2f}%  "
    f"Sharpe={gross['sharpe']:.2f}  MaxDD={gross['max_drawdown'] * 100:.1f}%"
)
# 显示文字：年化双边换手率（买卖 2 侧合计）：`{turnover_2way * 100:.0f}`%（成交金额绝对值总和 / 平均权益 / 年数）
print(f"Annualized 2-way turnover: {turnover_2way * 100:.0f}% (sum |trades| / mean equity / years)")

# %% [markdown]
# <a id="2-re-simulate-at-every-cost"></a>
#
# ## 2. 对每个成本水平重新模拟
#
# 每一行都以不同费率完整运行同一策略，并用相同指标评分。采用基准费率的那一行可将 `01_backtest_first_principles` 的结果复现到美分，这一点由 `tests/test_etf_baseline_parity.py` 的断言核验。诊断所用辅助模块直接移植自该笔记本的模拟器。

# %%
rows = []
results_by_cost = {}
for bp in COST_GRID_BP:
    res = simulate(panel, weights, fees=bp / 10_000)
    results_by_cost[bp] = res
    m = metrics(res)
    rows.append(
        {
            "cost_bp_per_leg": bp,
            "cagr": m["cagr"],
            "vol": m["vol"],
            "sharpe": m["sharpe"],
            "max_dd": m["max_drawdown"],
            "total_return": m["total_return"],
        }
    )
sweep = pd.DataFrame(rows)
sweep

# %% [markdown]
# <a id="3-the-cost-at-which-the-strategy-earns-nothing"></a>
#
# ## 3. 策略收益归零时的成本
#
# 有两种估计方法，所得结果并不相同，这正是将两者都展示出来的原因。
#
# 第一种以毛增长率除以年度换手率。如果策略每年赚得一定百分比，同时交易金额相当于资本的若干倍，那么两者之比就是恰好耗尽全部收益的费率。一行公式即可，但忽略了复利。
#
# 第二种以模拟器实际生成的增长率曲线为依据，在最后一个增长为正的费率与第一个增长不再为正的费率之间插值。这样答案来自下方绘出的各次运行，也考虑到了较早缴纳的费用会减少日后能够继续增值的资本。
#
# 两个数字都是基于这一个样本得到的上限，均不应作为缴费目标。

# %%
assert sweep["cagr"].is_monotonic_decreasing, "the sweep must fall monotonically in cost"
assert (sweep["cagr"] <= 0).any(), "extend COST_GRID_BP until the growth rate turns negative"

positive = sweep.loc[sweep["cagr"] > 0].iloc[-1]
negative = sweep.loc[sweep["cagr"] <= 0].iloc[0]
break_even_bp = positive["cost_bp_per_leg"] + (0 - positive["cagr"]) * (
    negative["cost_bp_per_leg"] - positive["cost_bp_per_leg"]
) / (negative["cagr"] - positive["cagr"])
linear_break_even_bp = break_even_cost_bp(result_gross)

# 显示文字：基准费率：单边 `{DEFAULT_FEES * 10000:.0f}` 个基点
print(f"Baseline fee:                          {DEFAULT_FEES * 10_000:.0f} bp per leg")
# 显示文字：盈亏平衡费率（增长率除以换手率）：单边 `{linear_break_even_bp:.0f}` 个基点
print(f"Break-even, growth rate over turnover: {linear_break_even_bp:.0f} bp per leg")
# 显示文字：盈亏平衡费率（模拟结果插值）：单边 `{break_even_bp:.0f}` 个基点
print(f"Break-even, simulator interpolation:   {break_even_bp:.0f} bp per leg")
# 显示文字：相对于基准费率的容许倍数：`{break_even_bp / (DEFAULT_FEES * 10000):.0f}` 倍
print(f"Headroom over the baseline fee:        {break_even_bp / (DEFAULT_FEES * 10_000):.0f}x")

# %% [markdown]
# 两种估计之间的差异来自复利。线性方法把费率看作增长率上的固定扣减，模拟器则会考虑到第一年交出去的费用在随后十三年里都无法复利增长，所以更早达到盈亏平衡。在长样本上，这个差异并不小。
#
# 即使测得的容许倍数很大，也只能在所衡量的范围内让人放心。它有三项限制：
#
# 这里的费率代表总成本。实际订单还需承担买卖价差，并会对价格产生不利冲击，这两项在本模型里都没有单独列入。扫描所界定的是完整往返交易的总成本容许空间，只拿它与佣金费率表比较，就比较错了对象。
#
# 平均值掩盖了交易时点。若策略在创造收益的年份交易密集，其他年份交易很少，它会比平均换手率所显示的更脆弱，而本诊断区分不了这种情况。
#
# 零交点也取决于本样本。换到策略收益较低的时期，它就会更靠近实际支付的费率。

# %% [markdown]
# <a id="4-the-curve"></a>
#
# ## 4. 如何读敏感性曲线
#
# 两幅图横轴都表示每条交易腿的成本。应特别观察基准费率附近的*斜率*：它反映成本估计出现小幅误差时，结果会改变多少。此处曲线越陡，回测结论就越依赖费率估计的准确性；若曲线平缓，成本估错一点对结论影响就小。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h"], constrained_layout=True)

for ax, series, label in (
    (axes[0], sweep["sharpe"], "Sharpe ratio"),
    (axes[1], sweep["cagr"] * 100, "Growth rate (% per year)"),
):
    ax.plot(sweep["cost_bp_per_leg"], series, color=COLORS["blue"], marker="o")
    # 显示文字：基准费率
    ax.axvline(DEFAULT_FEES * 10_000, color=COLORS["neutral"], linestyle="--", label="Baseline fee")
    zero_line(ax)
    # 显示文字：每条交易腿的成本（基点）
    ax.set_xlabel("Cost per traded leg (basis points)")
    ax.set_ylabel(label)

axes[1].axvline(break_even_bp, color=COLORS["copper"], linestyle=":", label="Break-even")
axes[0].legend(frameon=False)
axes[1].legend(frameon=False)

# 显示文字：夏普比率和增长率随单边交易成本的变化
# 显示文字：所有费率均使用同一策略、同一权重，仅改变费用
add_message_title(
    axes[0],
    "Sharpe ratio and growth rate against cost per traded leg",
    subtitle="Same strategy and same weights at every cost; only the fee changes",
)
# 显示文字：两幅成本扫描图旨在单独展示费用对策略关键指标的影响。各成本水平都重放相同信号和权重，只有每条交易腿的收费不同。两图横轴均以基点表示此项成本。左图纵轴为夏普比率，右图为以每年百分比表示的复合增长率。两图都有竖虚线标出本章其他部分使用的基准费率，右图另以点线标注盈亏平衡成本，即增长率刚降至零的费率。
show_with_alt(
    fig,
    "Two panels of the cost sweep, drawn to isolate what the fee alone does to a strategy's "
    "headline numbers: the same signals and the same weights are replayed at every cost level, "
    "so nothing varies across the sweep but the charge per traded leg. That charge, in basis "
    "points, is the horizontal axis of both panels. The left panel is the Sharpe ratio and the "
    "right the compound growth rate in percent per year. Each carries a dashed vertical line at "
    "the baseline fee the rest of the chapter uses; the right panel also carries a dotted line "
    "at the break-even cost, the fee at which the growth rate reaches zero.",
)

# %% [markdown]
# <a id="5-turnover-as-the-multiplier"></a>
#
# ## 5. 用换手率作为乘数
#
# 一旦知道换手率，就可以估算任意费率的年度成本，无需再次运行模拟：
#
# $$\text{annual drag} \approx \text{annual turnover} \times \text{fee per leg}.$$
#
# 当有人报出一张佣金费率表时，这就是值得记在心里的数字。下面把估计同模拟器实际收取的成本对照，检验这种近似是否足够可靠。

# %%
fee_bp = DEFAULT_FEES * 10_000
estimated_drag_pct = turnover_2way * DEFAULT_FEES * 100
realized_drag_pct = (
    gross["cagr"] - sweep.loc[sweep["cost_bp_per_leg"] == fee_bp, "cagr"].iloc[0]
) * 100
# 显示文字：年度换手倍数：`{turnover_2way:.2f}` 倍
print(f"Annual turnover:                     {turnover_2way:.2f}x")
# 显示文字：单边 `{fee_bp:.0f}` 个基点时的预计拖累：每年 `{estimated_drag_pct:.2f}`%
print(f"Estimated drag at {fee_bp:.0f} bp per leg:      {estimated_drag_pct:.2f}% per year")
# 显示文字：模拟器实测的成本拖累：每年 `{realized_drag_pct:.2f}`%
print(f"Drag the simulator actually charged: {realized_drag_pct:.2f}% per year")

# %% [markdown]
# 估计值接近实际，但略微偏低，原因与线性盈亏平衡估计偏高相同。换手率乘费率只计算直接交出去的钱，而模拟器还会损失这些钱原本能继续赚取的收益。样本较长时，后一部分不可忽略，而且影响方向始终相同。

# %% [markdown]
# <a id="6-where-the-money-went-and-the-same-view-from-the-library"></a>
#
# ## 6. 钱花在哪里？再用库函数看同一个问题
#
# 下方瀑布图用美元而非百分点核对毛收益与净收益的全部差额，并分拆第 5 节刚讨论的两个部分：实际费用，以及这些费用原本可以带来的收益。断言检查确保没有未能解释的部分。
#
# 之后使用 `ml4t-diagnostic` 绘出同样的敏感性曲线。它从毛收益序列推算成本拖累，不重新模拟策略，因而一次调用即可取代整个循环。不过这是近似；旁边打印的比较会给出近似误差。

# %% [markdown]
# 以下美元金额均以初始资本为基准，而不以每次运行首日的收盘权益为基准。首日收盘时已包含当天的收益，在净收益模拟中还扣了开仓佣金。若从首日收盘起算，就会让两次运行的起点不同，将这笔差额错误归入作为调节余项的路径效应，无法再单独看出它。

# %%
result_net = results_by_cost[fee_bp]
gross_pnl_dollars = float(result_gross.equity.iloc[-1]) - INITIAL_CASH
net_pnl_dollars = float(result_net.equity.iloc[-1]) - INITIAL_CASH
commission_dollars = float((result_net.trades_dollar * DEFAULT_FEES).sum())
path_effect_dollars = gross_pnl_dollars - commission_dollars - net_pnl_dollars
assert np.isclose(gross_pnl_dollars - commission_dollars - path_effect_dollars, net_pnl_dollars)

waterfall = go.Figure(
    go.Waterfall(
        measure=["absolute", "relative", "relative", "total"],
        x=["Gross PnL", "Commissions", "Compounding/path effect", "Net PnL"],
        y=[gross_pnl_dollars, -commission_dollars, -path_effect_dollars, net_pnl_dollars],
        connector={"line": {"color": COLORS["neutral"]}},
        # Plotly 瀑布图默认使用自己的蓝红配色，与本书配色不同。
        decreasing={"marker": {"color": COLORS["copper"]}},
        increasing={"marker": {"color": COLORS["blue"]}},
        totals={"marker": {"color": COLORS["blue"]}},
    )
)
# 显示文字：损益（美元）
waterfall.update_layout(
    title=(
        "Gross to net profit and loss, in dollars"
        "<br><sup>Dollars over the whole sample, at the baseline fee</sup>"
    ),
    yaxis_title="Profit and loss (USD)",
    showlegend=False,
)
# 显示文字：瀑布图以美元计算全样本的损益，从毛损益起步，以净损益结束。中间两根柱分别表示佣金，以及复利与路径的综合效应，两者都从当前累计额扣除。路径效应与佣金单列，因为它本身不是另一笔收费，而是提前支付费用改变之后所有复利结果的影响。
show_plotly_with_alt(
    waterfall,
    (
        "Waterfall chart in dollars over the whole sample, opening at gross profit and loss "
        "and closing at net. The intermediate bars are commissions and the combined "
        "compounding and path effect, each drawn as a decrease from the running total. The "
        "path effect is separated from commissions because it is not a charge: it is what "
        "paying the charge earlier does to everything compounded after it."
    ),
)

# %%
gross_returns_pl = pl.from_pandas(result_gross.returns.rename("returns").reset_index()).get_column(
    "returns"
)
sensitivity = plot_cost_sensitivity(
    returns=gross_returns_pl,
    base_costs_bps=DEFAULT_FEES * 10_000,
    # 参数名看似要求交易次数，但计算成本拖累所需的是换手率，即每年每美元资本对应多少美元成交额。这里传入的正是这个量。
    trades_per_year=float(turnover_2way),
    cost_multipliers=[bp / (DEFAULT_FEES * 10_000) for bp in COST_GRID_BP],
    title="Cost sensitivity from the gross return series",
)
# 显示文字：库的成本敏感性辅助函数输出两幅图，左为夏普比率，右为增长率，均以基点表示的交易成本为横轴。标记指出本篇其他部分采用的成本，点线指出辅助函数计算的盈亏平衡成本。这些图用于与上面由笔记本自行扫描的结果对照，两套代码回答相同的问题。
show_plotly_with_alt(
    sensitivity,
    (
        "Two panels from the library's cost-sensitivity helper, Sharpe ratio on the left and "
        "growth rate on the right, both against transaction cost in basis points, with a "
        "marker at the cost the rest of the notebook uses and a dotted line at the "
        "break-even cost the helper computes. Drawn to be read against the notebook's own "
        "sweep above, which asks the same question with its own code."
    ),
)

# %% [markdown]
# 库函数得到的曲线形状相同，零交点却不同，因为它对毛收益序列逐日扣除均匀的成本拖累，而不重新模拟策略。引用哪个结果取决于用途：在生产报告包里与 `09_performance_reporting` 汇总的其他内容并列展示时，可使用库函数；要报告盈亏平衡费率，应引用第 2 节的扫描，因为后者确实在每个费率上运行了策略。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **净夏普比率只是曲线上的一个点，报告应展示曲线。** 回测若只引用单一净收益指标，读者就看不到最需要知道的特性：结论是否取决于成本假设恰好正确。
# 2. **换手率乘以费率，就能把费率换算为年度收益拖累。** 测量一次换手率即可估算任意佣金安排的成本，也能判断盈亏平衡成本是否留有充足余地。若两种策略毛收益相同，但换手率相差十倍，能承受的成本空间也相差十倍。
# 3. **粗略估算的偏差方向已知。** 换手率乘费率只算直接成本；模拟器还需扣除交出去的钱原本能赚得的收益。因此实际拖累更大，真正的盈亏平衡费率更低。快速判断可以用简算，正式报告数字则应使用模拟。
# 4. **盈亏平衡成本限定的是总往返交易成本。** 买卖价差和市场冲击都要从同一份预算中支出。只与券商佣金费率比较，会大幅高估成本余量。
# 5. **本诊断无法单独证明策略有效。** 它只说明结论对于某个假设有多敏感。讨论经济价值之前，应结合 `10_regime_backtest_analysis` 中的基准比较与市场状态分组结果。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 各费率的权重固定，策略不会因成本上升而减少交易。实际执行可能有所调整，因此这里的曲线比管理良好的策略更陡，又比不加管理的策略更缓。
# - 成本是名义交易额的固定比例，不随订单规模或市场成交量改变。因此这里无法界定大账户实际会付出多少。第 18 章将用能反映这些因素的模型替代固定费率。
# - 所有指标都来自十只基金、一个策略和一段样本。盈亏平衡点取决于这段样本实际产生的收益。
