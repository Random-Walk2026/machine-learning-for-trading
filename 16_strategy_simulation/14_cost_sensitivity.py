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
# # 成本假设可以偏离多少，策略才会失效？
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 回测中的成本假设是一种估计。佣金费率表可以查到，但实际订单要付出多少买卖价差、订单本身会推动价格变动多少，都无法事先确定，而且两者都会随订单规模和市场状况变化。因此，值得问的不是“这个策略扣除成本后能赚多少”，而是“成本估计偏离多少才会改变结论”。
#
# 本笔记本针对 `01_backtest_first_principles` 中构建的 ETF 动量基准策略回答这个问题。资产池、回测协议和模拟器均保持不变，只改变每条交易腿收取的费率。由此得到两个数：使策略收益归零的成本，以及将任意给定费率换算为年度收益拖累的乘数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在一系列成本假设下重新模拟同一策略，解读由此得到的整条曲线，而非只看一个净收益数字。
# - 找出使策略增长率归零的成本，并说明这个数字能界定什么、不能界定什么。
# - 衡量策略每年的交易量，据此估算任意费率带来的年度成本，无需重新运行模拟。
# - 将模拟器的精确结果与估计值核对，并解释两者的差额。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 16 章第 16.6 节（诊断经济价值）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `01_backtest_first_principles` 构建了该策略。辅助模块 `_etf_baseline.py` 复现其权重与收益，因此本笔记本不再重复说明。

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
# 两种估计的差距来自复利。线性估计把费用视为从增长率中扣除的固定数额。模拟器则考虑到，第一年付掉的费用在随后十三年里都无法继续产生复利，因此在更低的费率下，模拟所得的增长率就会降至零。样本期较长时，这一差距并不小。
#
# 即使相对于基准费率的容许倍数很大，也只能就其实际衡量的内容让人放心。这个数字有三项局限。
#
# 这里把收取的费用当作全部成本。实际订单还要承担买卖价差，订单本身也会使价格向不利方向移动，这两项都未计入该数字。费率扫描所界定的是一笔往返交易所能承受的总成本，仅拿佣金费率表与之比较，就用错了比较对象。
#
# 平均换手率掩盖了交易量在不同年份的差异。如果策略在贡献收益的年份交易频繁，在其他年份很少交易，它就比平均换手率所显示的更脆弱，而这项诊断无法识别这种差异。
#
# 增长率曲线的零点也取决于这个样本。若样本期内策略赚得更少，盈亏平衡费率就会更接近实际支付的费率。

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
# 1. **净夏普比率只是曲线上的一个点，报告应展示整条曲线。** 如果回测只给出一个成本假设下的扣费后表现，读者就无法判断结论在多大程度上依赖成本估计的准确性。
# 2. **换手率乘以费率，就能估算该费率每年对收益的拖累。** 换手率只需测量一次，此后就能估算任意佣金方案的年度成本，无需重跑回测。换手率也能帮助判断盈亏平衡费率留出的余地是否充足。若两种策略的毛收益相同，而其中一种的换手率是另一种的十倍，那么后者能承受的费率就是前者的十倍。
# 3. **粗略估算的偏差方向已知。** 换手率乘以费率只计入直接支付的费用。模拟器还反映了这笔钱若继续投资本可赚取的收益，因此实际拖累更大，实际盈亏平衡费率更低。快速判断时可以用简算法，正式引用数值时应使用模拟结果。
# 4. **盈亏平衡成本给出的是往返交易总成本的上限。** 佣金、买卖价差和市场冲击共用这份成本预算。只拿券商的佣金费率作比较，会大幅高估策略可承受的成本余量。
# 5. **这项诊断无法证明策略有效。** 它只说明结论对一项假设有多敏感。判断策略的经济价值之前，应结合基准比较和 `10_regime_backtest_analysis` 中按市场状态拆分的结果。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 在各个费率下，策略都使用同一套目标权重，因此不会因费率升高而减少交易。实际执行时会作出这种调整，所以这里的成本敏感性曲线比管理良好的策略更陡，又比简单执行的策略更平缓。
# - 成本按名义交易额的固定比例计算。费率不会随订单规模增大而上升，也不取决于市场成交量，因此这里的结果无法给出大账户实际交易成本的上限。第 18 章将用考虑这两项因素的模型取代固定费率。
# - 所有指标都来自同一策略在十只基金上的一段样本。盈亏平衡点取决于这段样本实际产生的收益。
