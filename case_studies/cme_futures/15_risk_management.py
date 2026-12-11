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
# <a id="cme-futures-risk-overlays"></a>
#
# # CME 期货：叠加风控
#
# 对于每个收益期限，本笔记本都从信号与配置两个阶段的结果并集中选出验证集夏普比率最高的策略，再逐一应用案例配置中声明的每条头寸级风控规则。该并集一经确定便不可更改。止损、跟踪止损和定时平仓的参数都在验证回测前固定，不使用随后评估这些规则的同一条验证期价格路径来校准。
#
# 以品种为键的目标持仓决策通过有明确类型约束的接口后，风控规则就在现有期货引擎内执行。每条已声明的规则都必须运行完毕，由此生成的各标签候选集仍可参与基于验证结果的最终筛选。

# %% [markdown]
# <a id="what-a-risk-overlay-is-and-why-it-is-a-separate-stage"></a>
#
# ## 什么是叠加风控，为什么要把它作为独立阶段
#
# 前面的阶段决定*持有什么*：信号给品种排序，配置规则决定每个品种持有多少。叠加风控决定*何时平仓*：它作用于已有头寸，在满足信号未曾考虑的条件时平仓。
#
# 这里采用三种常见规则。**止损**在头寸自建仓以来的亏损超过设定值时平仓。**跟踪止损**在头寸从最有利水平回吐的收益达到设定值时平仓，因此保护的不只是入场价，还有浮盈。**定时平仓**在固定持有期届满时平仓，无论头寸当时表现如何。其依据是，信号有自己的预测期限，无法对超出期限的走势作出判断。
#
# <a id="the-asymmetry-these-introduce-which-is-the-point-and-the-danger"></a>
#
# ### 规则引入的不对称性，既是其用意，也是风险所在
#
# 信号对自身预测两侧的偏差一视同仁：它对一个方向的预测误差与对另一个方向的预测误差同样宽容。止损则不同。它截断收益分布中亏损的一侧，让盈利的一侧保持原样，这正是它的吸引力所在。
#
# 止损也会在当时最不利的时刻把浮亏变成实际亏损，并放弃随后原本可能出现的任何回升。这与均值回归信号直接冲突，本案例交易的持有收益信号就属于这一类：恰恰在信号所押注的均值回归机会最具吸引力时，头寸却被平掉了。对均值回归策略而言，加上止损并非无需付出代价就能降低风险。它改变了策略本身，而且很容易使策略变差。
#
# 正因如此，止损的效果必须实测，不能想当然。在策略的各个环节中，风险管理最不能依赖直觉，却也最容易未经检验就采用那些看似“显然审慎”的做法。
#
# <a id="why-the-parameters-are-fixed-before-the-backtest-and-not-after"></a>
#
# ### 为什么在回测前而非回测后固定参数
#
# 止损距离和持有期取自 `config/setup.yaml`，在验证回测运行前就已固定。这里刻意**不**使用随后评估这些参数的价格路径来校准它们。
#
# 原因在于，这个阶段特别容易在不知不觉中取巧。如果尝试多个止损位，只保留验证集夏普比率最高的一个，选出的就是最能避开那段历史中恰好出现的几次特定回撤的止损位，而报告却会把结果说成风险有所改善。这样的结果无法推广，输出表中也看不出发生了什么，只会显得收益更好。只有在配置中事先固定参数，有无叠加风控的比较才有意义。
#
# <a id="why-every-declared-rule-must-finish"></a>
#
# ### 为什么每条已声明的规则都必须运行完毕
#
# 如果某条规则运行失败后被跳过，候选集实际上就悄悄变成了“碰巧运行成功的规则”，下游却仍会把它当成声明的完整集合来筛选。此时，只有让笔记本运行失败，才能保证候选总体与配置一致。
#
# <a id="these-candidates-stay-eligible"></a>
#
# ### 这些候选策略仍可参与最终筛选
#
# 与成本参数扫描的结果不同，叠加风控的结果属于最终候选池。`19_strategy_analysis` 从信号、配置和叠加风控三类回测结果的并集中筛选。因此，真正提高验证集夏普比率的叠加风控策略可能成为本案例最终交付的策略。如果叠加风控没有带来改善，把结果与应用规则前的配置并列，就能看出来。

# %%
# 中文说明
# 运行 CME 期货案例中声明的全部叠加风控候选策略。
"""Run the declared CME futures risk-overlay population."""

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    create_label_candidate_sets,
    open_study,
    pre_overlay_results,
    product_universe_table,
    rank_by_validation_sharpe,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.research.population import SUPERSEDES_LIVE, supersedes_for_run
from case_studies.utils.sweep_config import get_position_risk_controls, get_top_n_predictions

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []

# 同一名称下的风控候选总体不可更改，因此，如果本次运行的成员发生变化，就必须指明要取代哪一代。上游凡是改变回测标识的操作都会改变成员，例如更正标签、修改核算字段，或在注册表重置后重新运行。`OfficialPopulation.create` 拒绝在已有名称下写入不同的成员列表。`"live"` 指运行开始时生效的那一代，因此，提交到代码库中的这个值不会因某次运行发布了新一代而过时。在刚检出的副本中，还没有任何一代，因此不会传入要取代的代次，本次运行会写入首份快照。
RISK_POPULATION = "cme_futures-risk-validation-v1"
SUPERSEDES_RISK_POPULATION: str = SUPERSEDES_LIVE

# 此参数决定每个标签选取多少个基础配置来测试整组叠加风控规则。设为 `None` 时，读取 `backtest.sweep.top_n_predictions.risk_overlay`，所有案例都将其声明为 1。只选一个是有意限制搜索范围：叠加风控是在相同的验证折上再次搜索，因此本书要回答的是，风控措施能否改善此前逐步筛选出的配置。在 2026-09-20 之前，这个 1 是通过下方写死的 `[0]` 实现的，并未从声明中读取数值。因此，其他四个案例可以改变搜索宽度来回答这个问题，本案例却做不到。扩大搜索宽度会改变本笔记本发布的每个名称所对应的成员列表，因此，与缩小搜索宽度的运行一样，这种运行也需要自己的 `RISK_POPULATION` 和 `SUPERSEDES_CANDIDATE_SETS`。
TOP_N_COMBOS = None

# 本笔记本为各标签冻结的候选集在各自名称下也不可更改，原因与上述候选总体相同：`CandidateSet.create` 拒绝在已有名称下写入变更后的成员列表。此前没有任何值传给那个参数，因此，只要成员发生变化，运行就会在拟合后的冻结步骤中止，且没有参数可以指定要取代哪一代。扩大扫描范围必然会引起这种成员变化。
#
# 每个名称都映射到本次运行要取代的那一代。`"live"` 指定版本谱系，再据此查出相应代次，这种写法不会过时。如果直接指定当前最新一代，则只在下次发布前有效，因为 `create` 只接受最新一代。这项声明先由 `candidate_set_supersedes` 解析，再传入相应代次。因此，读者在全新克隆的副本上运行时，即使没有可取代的代次，甚至像通常那样连 `candidate_sets` 表都没有，也能发布第一代，而不会被拒绝。如果没有变化，重新运行时根本不会读取这项声明：集合的哈希值由其成员和契约计算得出，已有的名称绑定便足以确定结果。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-pre-overlay-fwd_ret_5d-v1": "live",
    "cme_futures-pre-overlay-fwd_ret_21d-v1": "live",
    "cme_futures-risk-fwd_ret_5d-v1": "live",
    "cme_futures-risk-fwd_ret_21d-v1": "live",
}

# %% [markdown]
# <a id="fixed-per-label-inputs-and-risk-rules"></a>
#
# ## 各标签的固定输入与风控规则
#
# 不得设置候选数量上限，也不得根据运行情况跳过任何候选项。配置中的列表就是候选总体。
#
# **叠加风控应用于什么策略。** 叠加风控需要以已有策略为基础，每个标签各有一个基础策略：从信号与配置两个阶段不可更改的结果并集中，选取验证集夏普比率最高的策略。之所以要从两个阶段中择优，而不能只看信号阶段，是因为如果选用较弱的基础策略，衡量风控效果时所用的比较基准就会是一个本案例原本就不会交付的策略。
#
# **为什么按标签分别选取，而不统一选取一个。** 每个收益期限对应不同的预测问题，最佳配置也在各自期限内选取。如果跨所有标签只选一个基础配置，就会让表现最强的期限所对应的配置代替其他期限的配置，尽管它从未针对那些期限拟合。这样一来，基础配置来自哪个标签就成了比较风控效果时的混杂因素。每条已配置的规则都在每个标签自己的基础配置上运行，因此同一标签内的比较有共同的基准。
#
# **为什么以完整的配置列表为候选总体，不设上限。** 如果在运行时设限，候选集就会取决于运行耗时。这意味着重新运行时可能会从另一个集合中筛选，却没有任何记录反映这一变化。之所以在配置中声明规则，正是为了让候选总体由配置决定，而不随执行情况变化。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_LABELS")
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions("cme_futures", "risk_overlay")
if TOP_N_COMBOS < 1:
    raise ValueError("the risk overlay needs at least one parent per label")
universe = product_universe_table()
universe

# %%
risk_controls = get_position_risk_controls("cme_futures")
if not risk_controls:
    raise ValueError("the configured position-risk population is empty")

request_rows = []
for label in labels:
    ranked = rank_by_validation_sharpe(
        study,
        pre_overlay_results(
            study,
            label=label,
            execution_tier=EXECUTION_TIER,
            supersedes_by_set=SUPERSEDES_CANDIDATE_SETS,
        ),
    )
    for selected in ranked[:TOP_N_COMBOS]:
        strategy = selected.spec()["strategy"]
        prediction_hash = selected.registry_record()["prediction_hash"]
        for control in risk_controls:
            rule = {key: value for key, value in control.items() if key != "name"}
            request_rows.append(
                {
                    "request_name": f"{selected.hash}-risk-{control['name']}",
                    "prediction_hash": prediction_hash,
                    "label": label,
                    "signal": strategy["signal"],
                    "allocation": strategy.get("allocation"),
                    "risk": {"position_rules": [rule]},
                    "costs": None,
                    "chapter": "ch19",
                }
            )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "risk")

# %% [markdown]
# <a id="execute-and-freeze-risk-candidates"></a>
#
# ## 运行并冻结风控候选策略
#
# 每项请求都包含拟合好的预测模型检查点、各品种的交易决策、验证折切换策略、合约与换月所需的输入，以及一条风控规则。只要缺少成员，运行就会在候选集创建之前失败。
#
# 每项请求都是将一条规则应用于一个基础策略，因此判断规则的效果时，要与它自己的基础策略比较，而非与所有候选策略比较。两条规则即使各自都能提高夏普比率，也不能据此断定可以组合使用：它们可能在同一段行情中触发平仓，联合效果并不等于各自效果之和。这里没有估计联合效果，如果读者仅凭这张表就叠加多条规则，就是在假定效果可以相加，而表中并未检验这一点。
#
# 结果会冻结为一个有名称的候选总体。重新运行时，通过参数单元格中的 `SUPERSEDES_RISK_POPULATION` 指定要取代的那一代。被取代的快照仍保留在注册表中，不会删除，因此引用先前某一代的夏普比率时，仍可追溯到计算该比率时所用的候选总体。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=RISK_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=RISK_POPULATION,
        declared=SUPERSEDES_RISK_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
candidate_sets = (
    create_label_candidate_sets(
        study, execution, stage="risk", supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
    )
    if EXECUTION_TIER == "canonical"
    else {}
)

# %% [markdown]
# `source` 表明每个成员的结果是本次运行计算得出的，还是因注册表中已有相同标识的记录而直接从中取出的。重新运行已登记的参数扫描时，所有行都会标为 `reused`，几秒内即可完成。如果没有这一列，就无法区分这些结果与逐行重新计算的结果。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# `19_strategy_analysis` 从信号、配置和叠加风控三个阶段的结果并集中进行最终筛选。成本敏感性分析的结果行不参与筛选。
#
# 阅读 `16_costs` 时要记住一点：叠加风控只会增加交易。每次触发止损都会产生一次信号本未要求的平仓，之后往往还要重新建仓。因此，即使叠加风控在这里提高了夏普比率，计入交易摩擦后，采用它的策略仍可能表现更差。这两份笔记本必须对照阅读，不能只是按顺序读完。这也是为什么在估算所选配置的成本时，要保留其叠加风控规则，而不能只对基础策略估算成本。
