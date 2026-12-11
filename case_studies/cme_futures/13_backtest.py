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
# <a id="cme-futures-equal-weight-signal-backtests"></a>
#
# # CME 期货：等权重信号回测
#
# 本笔记本用同一套信号基线回测每个完整的模型配置及其各个检查点。每周决策时，信号根据所选预测记录对品种排序，并针对每种设定的持仓集中度分别构建多头组和空头组，各组内部等权持仓。这里执行的是 `stage='signal'`。等权重不属于下一阶段的资产配置方法。
#
# 向读者展示的价格和决策使用 `product`。共享接口先记录近月合约在到期序列中的位置、原始价格到调整后价格的换月标识、累计调整比率的变化、到期参考信息、合约规格、预测的来源沿革以及状态转换策略，再将 `product` 转换为现有引擎的内部键 `symbol`。

# %% [markdown]
# <a id="what-this-stage-is-for-and-what-it-deliberately-does-not-do"></a>
#
# ## 本阶段要解决什么问题，又刻意把哪些问题留到以后
#
# 即使模型能准确预测收益率，它本身也还不是策略。量化投资中，大多数令人失望的结果都出在从预测到策略的这段距离上。一个预测只是与某个品种和日期关联的数值。要把它转化为头寸，还要决定持有多少个品种、每个品种持有多少、何时调仓，以及调仓要付出多少成本。每一项决定都可能抹去真实的优势，也可能制造出虚假的优势。
#
# 本阶段只回答其中第一个问题，而且采用最简单的办法。每周决策时，按预测收益率对品种排序，做多排名最高的 `k` 个品种，做空排名最低的 `k` 个品种，多头和空头各自内部的头寸规模相同。这里不做任何优化，也不使用协方差矩阵、风险目标、头寸限额或成本模型。
#
# 保持简单正是目的。这是衡量后续每个阶段的**基线**，因此组合的表现必须完全由预测决定。当组合构建阶段报告更高的夏普比率时，读者应当可以追问“比什么高？”，而答案必须是一个没有暗含我们任何建模选择的数值。
#
# 由此可以得出两点，后文解读结果时都容易误读：
#
# - **这里的等权重并不是一种配置方法。** 它表示尚未采用任何配置方法。下一阶段的配置方法都以此为参照。如果某种方法得出的权重接近等权重，那是下一阶段的结果，并非重复本阶段的做法。
# - **这些夏普比率并不是本案例研究的结果。** 它们是报告结果时使用的参照。把其中一个夏普比率当作策略业绩来报告，就相当于把对照组的表现当作研究发现。

# %%
# 中文说明
# 运行完整的 CME 期货等权重验证基线回测。
"""Run the complete CME futures equal-weight validation baseline."""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    MODEL_POPULATION_NAMES,
    create_label_candidate_sets,
    load_futures_price_path,
    official_prediction_catalog,
    open_study,
    preview_prediction_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.research.population import SUPERSEDES_LIVE, supersedes_for_run
from case_studies.utils.sweep_config import get_top_k_values_for

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_PREDICTIONS = 0

# 基线总体一经命名，其成员便不可更改，因此，如果本次运行的成员发生变化，就必须声明要替代哪一代。上游任何改变回测标识的操作都会改变成员：更正标签、修改核算字段，或在重置注册表后重新运行，都会在同一名称下产生不同的成员列表。如果未指明要替代哪一代，`OfficialPopulation.create` 就会拒绝写入。`"live"` 指运行开始时生效的那一代，因此，即使某次运行发布了新一代，提交到代码库中的这个值也不会过时。在刚检出的工作副本中，还没有任何一代可供替代，因此不会传入替代对象，运行时会写入第一份快照。
BASELINE_POPULATION = "cme_futures-signal-validation-v1"
SUPERSEDES_BASELINE_POPULATION: str = SUPERSEDES_LIVE

# 本笔记本为各个标签冻结的候选集一经命名，其成员同样不可更改，原因与上述总体相同：`CandidateSet.create` 拒绝在已有名称下写入变更后的成员列表。此前没有给这个参数传值，因此，只要成员发生变化，运行就会在拟合完成后的冻结步骤停下，因为没有参数可以指明要替代哪一代。扩大遍历范围必然会触发这个问题。
#
# 每个名称都映射到本次运行要替代的那一代。`"live"` 指定版本谱系，并据此查找当前代，因此这种写法不会过时。如果直接写明当前的最新一代，这个值就只在下次发布前有效，因为 `create` 只接受最新一代。程序会通过 `candidate_set_supersedes` 解析这项声明，而非直接传入声明值。因此，读者在全新克隆的副本中运行时，即使没有可替代的代次，往往连 `candidate_sets` 表都没有，也能发布第一代，不会遭到拒绝。原样重新运行时，程序根本不会读取这项声明：集合的哈希值由成员及其约定计算得出，已有的名称绑定就足以确定该集合。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-signal-fwd_ret_5d-v1": "live",
    "cme_futures-signal-fwd_ret_21d-v1": "live",
}

# %% [markdown]
# <a id="futures-data-used-by-the-strategy"></a>
#
# ## 策略使用的期货数据
#
# 模型预测近月连续合约的收益率。`raw_close` 是实际交易合约的收盘价，`adj_close` 是按比例向历史回溯调整后的收盘价，用于计算连续收益率。`cum_ratio` 的变化标志着换月。回测使用调整后的开盘价、最高价、最低价和收盘价（OHLC），同时保留这张审计表和各品种的到期规则，作为回测标识的一部分。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_PREDICTIONS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
price_paths = {label: load_futures_price_path(label) for label in labels}
market_rows = []
for label, path in price_paths.items():
    roll_counts = path.roll_transitions.group_by("product").len().rename({"len": "rolls"})
    market_rows.append(
        path.audit.group_by("product")
        .agg(
            pl.col("timestamp").min().alias("first_session"),
            pl.col("timestamp").max().alias("last_session"),
        )
        .join(roll_counts, on="product", how="left")
        .join(path.expiry_rules, on="product", how="left")
        .with_columns(pl.lit(label).alias("label"), pl.col("rolls").fill_null(0))
    )
market_contract = pl.concat(market_rows).sort("label", "product")

# %% tags=["results"]
market_contract

# %% [markdown]
# <a id="complete-baseline-requests"></a>
#
# ## 完整的基线回测请求
#
# 源记录来自六个正式模型总体。只有每个总体的成员都齐全，本单元格才能构建请求。注册表中的排序方式、行数上限、缓存的指标或被捕获的异常都不能导致任何候选项被剔除。
#
# **为什么必须检查完整性，不能假定数据齐全。** 即使批量回测悄无声息地跳过某个配置，仍然能生成一份看似合理的排行榜。但这份榜单已无法支持原本要做的比较：如果总体只包含碰巧运行完毕的成员，那么从中选出验证期夏普比率最高的成员就失去了意义。问题在于，算出的数值看似正确，却没有人能重建计算所用的集合。因此，完整性检查必须在构建任何请求之前执行。
#
# **一个请求包含什么。** 这里每一行都对应一次待运行的回测，包含由哈希值标识的预测集、拟合时使用的目标标签，以及信号规格。`allocation`、`risk` 和 `costs` 字段的值都是 None，这正是这些回测能作为基线的原因。后续章节会填入这些字段，再按同一流程运行回测。
#
# **为什么要测试 `top_k` 的多个取值。** `top_k` 表示多头和空头各持有多少个品种，也是本阶段唯一调整的参数。它决定持仓集中度，而集中度涉及两方面的权衡：`k` 较小时，模型最有把握的预测获得更高的权重；`k` 较大时，权重平摊到更多预测上，单个品种特有的价格波动影响就更小。哪种选择更好，取决于信号的强度，以及预测优势随排名下降而衰减的速度，这两点在运行前都无从得知。遍历 `get_top_k_values_for` 根据可交易品种范围推导出的各个取值，就能用数据回答这个问题，而不必随手选个整数。如果某个配置只在一种集中度下有效，遍历也能揭示这一点，不至于只展示它表现最好的情形。

# %%
if EXECUTION_TIER == "canonical":
    predictions = official_prediction_catalog(study, MODEL_POPULATION_NAMES)
else:
    predictions = preview_prediction_candidates(study, labels=labels, limit=PREVIEW_MAX_PREDICTIONS)
request_rows = []
for label in labels:
    label_catalog = predictions.filter(pl.col("label") == label)
    n_products = price_paths[label].prices.get_column("product").n_unique()
    for row in label_catalog.iter_rows(named=True):
        for top_k in get_top_k_values_for("cme_futures", label, n_products):
            request_rows.append(
                {
                    "request_name": f"{row['prediction_hash']}-equal-weight-k{top_k}",
                    "prediction_hash": row["prediction_hash"],
                    "label": label,
                    "signal": {"method": "equal_weight_top_k", "top_k": top_k},
                    "allocation": None,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch16",
                }
            )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "signal")

# %% [markdown]
# <a id="execute-and-freeze-the-comparable-sets"></a>
#
# ## 执行回测并冻结可供比较的集合
#
# 目标权重以类型明确的标准决策记录表示，每条记录的 `product,timestamp` 键唯一，并严格限定哪些预测可用于该决策。引擎运行前，先为预期的回测标识保存快照。所有成员的回测都必须完成，才能为各个标签创建验证候选集。
#
# <a id="a-population-is-named-and-a-name-means-one-thing"></a>
#
# ### 为总体命名，每个名称都有确定的含义
#
# 本次遍历的结果以**正式总体**的形式写入注册表，即一份有名称且已冻结的列表，明确列出哪些回测参与比较。下游笔记本按名称找到总体，再从中选择成员，因此同一名称必须始终指向同一集合。否则，上个月的选择和今天的选择看似在回答同一个问题，实际回答的却是不同的问题。
#
# 正因如此，注册表拒绝在已有名称下写入不同的成员列表，重新运行时也必须指明要替代哪一代。更正标签、修改核算字段、在注册表重置后重新运行，凡是会改变回测标识的操作，都会改变总体成员。参数单元格中的 `SUPERSEDES_BASELINE_POPULATION` 用于声明本次运行替代哪一代，但不会删除被替代的那一代。旧快照仍保存在注册表中，因此引用其中的结果时，仍可追溯到当初计算该结果所用的总体。
#
# 预览运行不发布任何总体。预览结果随工作区一同丢弃，也没有可延续的版本谱系。如果允许预览运行替代已有代次，就等于让无人保留的结果取代正式发布的一代。
#
# <a id="what-happens-at-a-fold-boundary-and-what-it-costs-to-read"></a>
#
# ### 验证折交界处如何处理头寸，解读结果时有何影响
#
# 五个验证折在日历时间上首尾相接。本次回测以一系列连续的每周决策贯穿各折，并不拆成五次独立模拟。跨过折边界时，头寸**延续到下一折**，不作平仓处理。声明的策略为 `StateTransitionPolicy(fold_boundary="continue")`。
#
# 这样处理有两个原因，第二个更难理解。划分各折的四个日期没有对应的市场事件，只是本案例为评估而选取的分界点，在这些日期平仓只会人为引入样本划分的影响。况且，按这里的交易安排也无法在边界平仓：策略在周五收盘时决策，到周一开盘时成交，因此边界处没有可供引擎对齐重置操作的权重记录。引擎也拒绝将重置顺延到下一条记录，否则旧状态已经跨过边界延续下来，风险敞口没有变化，却要计入一次往返交易的成本。
#
# **因此，本流程中每一折的指标并非从空仓起点计算。** 每一折从前一折继承的风险敞口最多持续一周。在大约 260 次每周决策中，这只涉及四次，约占 1.5%。正因如此，解读本阶段或后续阶段的分折夏普比率时，不能把单折当成一段独立的业绩记录。另一种做法是在作出决策的同一根 K 线上成交，虽然能让各折从空仓开始，却会损害期货回测的可信度。为了四次决策而付出这样的代价并不值得。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=BASELINE_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=BASELINE_POPULATION,
        declared=SUPERSEDES_BASELINE_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
# 候选集同样属于正式运行的结果，`CandidateSet.create` 会拒绝预览成员（research/comparison.py:50-51）。因此，预览运行不会改动筛选流程中已命名的候选池，下游笔记本会直接读取该次预览运行的回测目录。
candidate_sets = (
    create_label_candidate_sets(
        study, execution, stage="signal", supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
    )
    if EXECUTION_TIER == "canonical"
    else {}
)

# %% [markdown]
# `source` 标明每个成员是由本次运行计算得出，还是因为注册表中已有相同标识而从中直接读取。重新运行已登记的整批回测时，所有行都会标为 `reused`，几秒钟即可完成。如果没有这一列，就无法区分这种情况与逐行重新计算的情况。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# `14_portfolio_management` 按验证期回测的夏普比率，对各标签的不可变候选集中的成员排序。
# `19_strategy_analysis` 对经过验证的策略结果进行解读。
