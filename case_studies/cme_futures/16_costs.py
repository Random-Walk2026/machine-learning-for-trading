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
# <a id="cme-futures-transaction-cost-sensitivity"></a>
#
# # CME 期货：交易成本敏感性
#
# 本笔记本只评估一个配置的交易成本，即本案例最终采用的配置。它从信号、配置和风险叠加三个阶段结果的不可变并集中跨标签选出，并保留原有的风险叠加设置。随后，在这个固定配置上逐一测试预先声明的总成本网格值。佣金和滑点各占每个网格值的一半。
#
# 只有一条曲线，并非每个预测期限各有一条。所选配置只对应一个标签，因此另一个标签没有成本记录。这符合预期，并非漏跑了回测。
#
# 成本敏感性分析不参与筛选，其结果不进入最终候选集。在整个成本网格上，合约乘数、最小价格变动单位、保证金率、近月合约头寸、展期调整和品种标识均保持不变。

# %% [markdown]
# <a id="why-a-strategy-is-priced-rather-than-costed"></a>
#
# ## 为什么要测试策略能承受多高的成本，而不是给成本定一个数
#
# 此前的每次回测都没有收取交易成本。这并非要在此处纠正的疏忽。只有这样，此前的比较才有意义。如果在筛选时引入成本假设，就会在无形中选出最适合*该假设*的策略。由于没人能预先知道真实成本，最终配置就成了针对一个猜测调优的结果。先在无摩擦条件下筛选，再评估交易成本，两项决策就能清楚地区分开来。
#
# 因此，本笔记本不问“扣除成本后策略能赚多少？”，仿佛这个问题只有一个答案。它问的是一个更有用的问题：**成本达到什么水平时，策略优势会消失？** 之所以遍历整个网格，是因为读者可以拿自己实际要支付的成本与这个盈亏平衡点比较，而无法与某个单独的净夏普比率比较。
#
# <a id="what-the-number-covers"></a>
#
# ### 成本数值包含哪些项目
#
# 每个网格值表示以基点计的每笔交易总成本，由佣金和滑点均分。两者含义不同，只有前者能事先确定：
#
# - **佣金**是经纪商和交易所收取的费用。费率公开，对流动性好的期货而言较低，也不取决于策略如何交易。
# - **滑点**是触发交易决策的价格与实际成交价之间的差额。它取决于订单相对于可用市场深度的大小、建仓速度，以及这笔交易是消耗还是提供流动性。在这两项成本中，滑点通常较大，也难预测得多。正因如此，需要测试一系列成本值，而不能只假定一个数值。
#
# 两项费用各占一半只是一种约定，并非测量结果，这一点值得说明。这里没有分别估算佣金和滑点，回测扣除的是总成本，因此如何拆分不影响结果。这项约定能让读者把网格值理解为总成本，直接与自己的总成本比较，以免误以为网格值只是佣金，又加上滑点，造成重复计算。
#
# 对三十个品种采用统一费率是有意作出的简化，确定实际头寸规模时，读者应了解其偏差方向。品种之间的市场深度相差若干个数量级。股指合约可以吸收的交易量，放在牲畜或木材期货合约上，足以让价格移动好几个最小价格变动单位。因此，统一费率对市场深度较小的品种偏乐观，对深度较大的品种偏悲观。在这里采用统一费率是合适的，因为如果逐个品种建模，结果将更多地取决于假设，而非实测数据。
#
# <a id="why-turnover-is-what-the-cost-multiplies"></a>
#
# ### 为什么成本率要乘以换手量
#
# 成本按实际交易量收取，而不是按持仓量收取，因此每个网格值最终对应多少成本，完全取决于策略调仓的幅度。即便两个配置的毛收益相同，只要其中一个频繁换手，两者的成本敏感性曲线就可能相距甚远。
#
# 因此，这个阶段除了确定盈亏平衡点，还有另一层用途。如果一个信号在现实成本下仍有优势，说明它的排名足够稳定，昨天的头寸大多能持有到今天。如果区区几个基点就能让优势消失，说明它此前是靠不停交易才获得毛收益的。前者是一种策略，后者描述的是数据中的假象。单看扣费前的夏普比率，无法区分两者。
#
# <a id="why-the-risk-overlay-is-carried-rather-than-cleared"></a>
#
# ### 为什么要保留风险叠加设置
#
# 评估所选配置的成本时，要保留风险叠加设置，因为它会改变头寸，进而改变实际交易。若先评估单独使用信号时的成本，再加上风险叠加，算出的就是一个没人实际运行的策略的成本。这一点在本案例中尤为重要：风险叠加若在市场波动剧烈时缩小头寸，也会恰好在滑点最严重时减少换手。因此，剔除它会扭曲成本估算，使策略显得比实际更好。

# %%
# 中文说明
# 对固定配置运行 CME 期货交易成本敏感性分析。
"""Run CME futures transaction-cost sensitivity on fixed configurations."""

import json

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    open_study,
    product_universe_table,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.research.population import SUPERSEDES_LIVE, supersedes_for_run
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.sweep_config import get_cost_grid_bps

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []

# 同一名称下的成本回测集合不可更改，因此，如果本次运行的成员发生变化，就必须指明它取代的是哪一代。任何改变回测标识的上游变动都会改变集合成员，例如修正标签、更改核算字段，或在注册表重置后重新运行。`OfficialPopulation.create` 会拒绝在已有名称下写入不同的成员列表。`"live"` 指运行开始时生效的那一代，因此，即使某次运行发布了新一代，已提交的设置值也不会过时。对于刚检出的工作副本，还没有已有版本，也就不指定要取代哪一代，本次运行会写入第一份快照。
COST_POPULATION = "cme_futures-cost-validation-v1"
SUPERSEDES_COST_POPULATION: str = SUPERSEDES_LIVE

# %% [markdown]
# <a id="fixed-inputs"></a>
#
# ## 固定输入
#
# 只需评估一个配置的成本，由下方的共享选择器确定它对应哪个标签。这里仍会校验 `PREVIEW_LABELS`。尽管这里不遍历这个集合，如果预览运行指定了本案例未声明的标签，也应当报错并停止。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS:
        raise ValueError("canonical execution cannot declare preview reductions")
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_LABELS")
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
universe = product_universe_table()
universe

# %%
cost_grid = get_cost_grid_bps("cme_futures")
if not cost_grid:
    raise ValueError("the configured cost grid is empty")

# 本案例报告的配置由共享选择器一次选定，此处不再重新排名。`resolve_solvent_carrier` 调用 `resolve_canonical_rank1_lineage`，后者将信号、配置和风险叠加三个阶段的结果放在一起排名，仅使用各候选共有且精确匹配的时间戳对保形候选配置重新排名，并应用 LABEL_RESTRICTIONS、UNIVERSE_RESTRICTIONS 和 CARRIER_PINS。另行按夏普比率简单排名不会执行上述任何操作。一旦两种排名不一致，本笔记本评估的就会是本章并未报告的策略，而 `19_strategy_analysis` 也会找不到其所选配置的成本记录。选择器还会排除权益曾降至零的配置，否则就得基于已不存在的账户余额计算夏普比率。
#
# 如果遍历各个标签，基于风险叠加前的资产配置结果逐一测试成本网格，评估对象就会在两个方面出错：策略总共只有一个，并非每个标签各有一个；风险管理前一阶段保存的是叠加风险控制前胜出的配置，并非最终实际采用的配置。
carrier = resolve_solvent_carrier("cme_futures")
strategy = json.loads(carrier["spec_json"])["strategy"]
selected_label = carrier["label"]
prediction_hash = carrier["val_prediction_hash"]
# 显示文字：正在评估正式验证排名第 1 的配置的成本：`{carrier['val_backtest_hash']}`（`{carrier['family']}`/`{carrier['config_name']}`），对应标签 `{selected_label}`，来自 `{carrier['val_stage']}` 阶段，验证集夏普比率为 `{carrier['val_sharpe']:.3f}`，最大回撤为 `{carrier['max_drawdown']:.3f}`。
print(
    f"Pricing the canonical validation rank-1: {carrier['val_backtest_hash']} "
    f"({carrier['family']}/{carrier['config_name']}) on {selected_label}, "
    f"from the {carrier['val_stage']} stage, validation Sharpe {carrier['val_sharpe']:.3f}, "
    f"max drawdown {carrier['max_drawdown']:.3f}."
)
# 显示文字：该配置的风险叠加情况为 `{('a' if strategy.get('risk') else 'no')}`，下文沿用这部分设置，不予清除。
print(
    f"  It carries {'a' if strategy.get('risk') else 'no'} risk overlay, and that block "
    "travels with it below rather than being cleared."
)

request_rows = []
for total_cost_bps in cost_grid:
    request_rows.append(
        {
            "request_name": f"{carrier['val_backtest_hash']}-cost-{total_cost_bps:g}",
            "prediction_hash": prediction_hash,
            "label": selected_label,
            "signal": strategy["signal"],
            "allocation": strategy.get("allocation"),
            # 保留风险叠加设置，不予清除。这里评估的是经过风险管理后得到的配置。如果在此剔除风险叠加，评估的就会是一个从未被选中的策略。
            "risk": strategy.get("risk"),
            "costs": {
                "commission_bps": total_cost_bps / 2,
                "slippage_bps": total_cost_bps / 2,
            },
            "chapter": "ch18",
        }
    )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "costs")

# %% [markdown]
# <a id="execute-the-declared-grid"></a>
#
# ## 运行预先声明的成本网格
#
# 执行前先为预期的回测标识保存快照。若输入为空、某个网格点的回测失败、缺少配套文件或回测的来源记录不完整，笔记本就会报错停止，而不会只报告一个成员减少的集合。
#
# 上一句的重点在于：宁可报错停止，也不报告缩水的结果集。成本曲线即使缺了一个点也画得出来，却可能在本不该弯折的位置出现弯折。读者用来判断盈亏平衡点的那张图，恰好会掩盖运行不完整的问题。对于这个问题，部分结果没有参考价值。
#
# 与基准网格测试一样，结果会写入一个具名集合，理由也相同。重新运行时，通过上方的 `SUPERSEDES_COST_POPULATION` 指明要取代哪一代。本章引用了成本曲线，因此，即便数值后来发生变化，也必须能够找回被引用数值所依据的那组回测。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=COST_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=COST_POPULATION,
        declared=SUPERSEDES_COST_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)

# %% [markdown]
# `source` 表明每个成员是由本次运行计算得出，还是因为注册表中已有相同标识而直接从中读取。对已登记的网格测试重新运行时，所有结果都会标为 `reused`，几秒钟即可完成。如果没有这一列，就无法区分这些结果是复用的，还是逐行重新计算的。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# `19_strategy_analysis` 可以描述成本曲线，但这些回测不参与配置筛选。
#
# <a id="reading-the-curve"></a>
#
# ## 如何解读成本曲线
#
# 阅读本笔记本时，应关注净夏普比率降至零时的成本水平，而不是某个特定成本水平下的净夏普比率。这个盈亏平衡点是策略本身的特性。每位读者实际支付的成本则取决于其经纪商、交易规模和执行方式，只有读者自己清楚。
#
# 解读曲线时，要区分策略优势消失的两种情形。如果盈亏平衡点远高于任何合理的成本水平，策略就确实能承受交易摩擦。如果盈亏平衡点仅略高于合理成本区间，就不能简单地说策略“有利可图，只是利润微薄”。它的结果取决于一个谁都无法准确确定的假设。如实描述策略，就应明确指出这一点，而不是引用无摩擦条件下的结果，再附上一条脚注。
#
# 这一阶段无法告诉你，交易规模大到足以影响市场时，成本会是多少。这里的每项成本都与换手量成正比：头寸翻倍，成本也翻倍。一旦订单相对于可用市场深度足够大，实际滑点的增长速度就会超过这一线性关系。因此，这条曲线给出的只是扩大交易规模所需成本的下限。对于进行大额交易的人来说，曲线与零线的交点偏乐观。本案例没有衡量市场冲击，若把盈亏平衡点当作策略容量上限，就是从曲线中读出了它并未提供的信息。
