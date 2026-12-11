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
# <a id="cme-futures-double-machine-learning"></a>
#
# # CME 期货：双重机器学习
#
# 本笔记本针对每个收益期限，按配置估计处理效应。每个请求都在拟合前确定结果变量、处理变量、混杂变量、时序、隔离期、辅助模型和安慰剂检验方案。缺少混杂变量应当报错，不能据此更改待估量。
#
# 辅助模型使用留出集之前各时间戳的完整面板数据训练。HAC 不确定性估计采用预先声明的时间顺序，安慰剂反驳检验则按品种内的连续区块进行。`12_model_analysis` 报告因果诊断结果。交易配置依据验证集回测的夏普比率筛选。
#
# 这里的估计结果均不参与筛选。因果结果不是候选配置：它不生成预测集，不具备回测资格，也从不进入筛选流程。读者在排行榜上找不到它，这是有意的设计，并非遗漏。两个阶段回答的问题无法相互比较。
#
# 解读结果时要注意：这里的效应很小或不显著，都不能否定交易策略；效应很大，也不能证明策略有效。无论哪种情况，策略成败都取决于样本外夏普比率。这项估计影响的是本章能如何解释策略*为什么*有效。
#
# 前置笔记本：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="the-question-and-why-this-case-study-in-particular-has-to-ask-it"></a>
#
# ## 本笔记本要回答什么问题，为什么本案例尤其需要回答它
#
# 这里的处理变量是 `carry_pct`，即最近到期合约与下一到期合约之间的期限结构价差。选择这个变量来研究并非随意之举。**整个案例都以持有收益为交易信号。** 阶段 06 至 10 的每个模型，都以某种形式学习如何根据持有收益及其衍生特征预测收益率。
#
# 因此，本笔记本要问的是，支撑上述工作的前提是否成立：究竟是持有收益本身影响后续收益率，还是它仅仅与真正起作用的其他因素一同变化？预测模型并不在意这种区别，只要关联持续存在，无论哪种情形都能从中获利。但要解释策略*为什么*有效，这一区别就至关重要，因为即使策略能够盈利，基于错误机制的解释依然是错的。
#
# 这也是回测无法给出答案的原因。基于持有收益的回测取得正夏普比率，表明持有收益在那段历史时期预测了收益率。它并不能说明持有收益是否为成因，样本外表现再好，也无法将预测关系变成因果关系。
#
# <a id="what-is-being-adjusted-for-and-why-each-one-is-a-candidate-explanation"></a>
#
# ### 控制哪些变量，它们为何都可能解释这一现象
#
# 双重机器学习以灵活的方式，分别从处理变量和结果变量中剔除混杂变量能够解释的部分，再估计处理效应。具体而言，它仅用混杂变量分别预测处理变量和结果变量，所用模型无需对任何变量呈线性，然后根据两者各自的残差估计效应。预测采用交叉拟合，因此用于计算某个观测值残差的模型在拟合时从未使用过该观测值。
#
# 以下三个混杂变量分别对应一种值得认真考虑的替代解释：
#
# - **`vol_21d`。** 近月价格高于远月价格的合约往往面临供应紧张，而供应紧张会加大波动。如果高波动合约仅仅因为波动大就能获得更高收益，表面上看持有收益信号得到了回报，真正原因却在别处。
# - **`momentum_composite`。** 在期货市场中，持有收益与动量相关：近月持续升水的合约，其价格往往也一直在上涨。未经调整的持有收益效应，可能实际上是被归到持有收益名下的动量效应。
# - **`carry_rank`。** 这一项较为微妙，也说明了为何不能简单地把混杂变量列为“其他特征”。`carry_rank` 表示一个品种的持有收益在横截面中的排名，`carry_pct` 表示其持有收益水平。两者可以不同：当所有合约的持有收益都很高时，某个合约即便持有收益很高，也可能仅排在中游。控制排名，是为了检验持有收益的*水平*能否提供超出该品种相对排名的信息，而横截面策略本就利用了这种相对排名。
#
# <a id="why-the-standard-error-is-hac"></a>
#
# ### 为什么采用 HAC 标准误
#
# 效应估计的不确定性采用异方差与自相关一致（HAC）估计量计算，因为常规估计量假设残差相互独立且离散程度相同，而这两个假设在期货面板数据中都不成立。波动具有集聚性，因此某些时期的残差比其他时期更分散。结果变量的观测期彼此重叠，又使相邻残差相互关联，各自携带有关对方的信息。在这两种因素的影响下，按常规标准误计算会高估样本的有效信息量，导致置信区间过窄、t 统计量过大。HAC 估计量并不改变效应估计值，它校正的是根据该估计值所能作出的推断。
#
# <a id="why-the-label-buffer-sizes-the-placebo-block-here-and-not-the-treatment"></a>
#
# ### 为什么这里的安慰剂区块长度由标签缓冲期决定，而非由处理变量决定
#
# 反驳检验以连续区块为单位置换处理变量，并重新运行整个估计过程，从而构建处理无效假设下的效应分布。区块必须足够长，才能保留数据中原有的序列依赖，否则安慰剂检验就比真实数据所要求的更容易通过，每个 p 值都会显得显著。
#
# 这种依赖来自两个不同的时间尺度，区块长度取两者中较长的一个：`block_size = max(label_buffer, treatment_window)`。重叠标签覆盖的时间由标签期限决定，处理变量覆盖的时间则由其自身的构造窗口决定。
#
# 本案例中，`causal.treatment_window` 为 1，这是由构造方式决定的，并非主观判断。`carry_pct` 的计算公式为 `(c0_price - c1_price) / c0_price * 12`，仅用到同一时间戳的两个价格。计算不涉及滚动或取平均，也不跨越时间窗口。因此，在这里决定区块长度的是标签缓冲期：`fwd_ret_5d` 登记的区块长度为 5 期，`fwd_ret_21d` 为 21 期。每行都记录各自的 `block_size`，同时将 `block_size_basis` 记为 `label_buffer`，以说明究竟由哪个尺度决定区块长度。
#
# **构造窗口只有一根 K 线，并不意味着该列在时间上相互独立**，这两个概念应当区分。声明的窗口说明公式读取多少根 K 线；该列在实际数据中表现出的持续性是另一个量，在这里持续的时间要长得多。`12_model_analysis` 直接从特征面板测量这种持续性。由于区块按每个品种的交易日计数，面板中每个品种每个交易日占一行；计算时先对每个品种分别去均值，再汇总各品种内部的自相关。将各区块长度与相应滞后阶数的自相关对照：`fwd_ret_5d` 采用 5 个交易日，该阶自相关为 0.52；`fwd_ret_21d` 采用 21 个交易日，该阶自相关为 0.14；到滞后 63 期时，自相关已与零无显著差异。长度为 5 个交易日的区块未能完整保留实际存在的依赖关系，使该标签的安慰剂分布变窄，两个笔记本都没有量化变窄的程度。长度为 21 个交易日的区块则覆盖了大部分依赖关系。分布变窄主要影响这里两项反驳检验中的一项，对两者的影响并不相同。
#
# 值得记住它与滚动构造的处理变量之间的区别，因为这里最容易出错。如果处理变量用 252 个交易日的窗口构造，相邻观测的窗口就有 251 个交易日重叠。若按 21 天的标签缓冲期划分区块，就会破坏这种重叠，使安慰剂分布变窄，无论效应是否真实，p 值都会急剧趋近于零。`max` 正是为这种情形设置的。处理变量的窗口长度根据该列的构造方式确定，并在 `setup.yaml` 中声明，因为从窗口列表推断长度，很可能得到一个看似合理、实则错误的数值。

# %%
# 中文说明
# 按已声明的请求，对 CME 期货数据进行双重机器学习拟合。
"""Fit the declared CME futures double-machine-learning requests."""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    open_study,
    product_universe_table,
)
from case_studies.research import causal_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 本次运行取代的旧估计值均拟合于以下两项变更之前：
# 按到期顺序读取数据来计算持有收益，以及在日频面板中采用修正后的展期因子。
# 两项变更都改变了拟合所用的特征和标签，因此所有因果估计的标识也随之改变。
# 下列标识读取自注册表中各标签在 2026-12-02 的当前正式标识。
SUPERSEDES_CAUSAL: str = '{"fwd_ret_5d": "a50a55ef32e8", "fwd_ret_21d": "8d7cc0d7a423"}'

# %% [markdown]
# <a id="resolve-the-estimands"></a>
#
# ## 确定待估量
#
# 预览运行的行数和折数限制必须在 `PREVIEW_REDUCTIONS` 中明确指定。这些限制会纳入计算标识，因此预览估计不会与正式因果估计混淆。
#
# **缺少混杂变量应当报错，不能据此更改待估量**。值得把这一点明确列为规则，因为直接丢弃缺失变量的做法太有诱惑力。删去一个无法解析的混杂变量后，请求仍能运行，也仍会返回一个数值。但这个数值回答的是另一个问题：估计没有控制缺失的变量，结果中也没有任何标记说明这一点。待估量由完整的设定共同定义，包括结果变量、处理变量、混杂变量集、时序和隔离期。改变其中任何一项，得到的都是另一个量，而非同一待估量的降级版本。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "preview" and (WORKSPACE is None or not PREVIEW_REDUCTIONS):
    raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
universe = product_universe_table()
universe

# %%
requests = tuple(
    study.causal(
        method="dml",
        label=label,
        execution_tier=EXECUTION_TIER,
        preview_reductions=PREVIEW_REDUCTIONS,
        supersedes=causal_supersedes(
            study,
            SUPERSEDES_CAUSAL,
            label,
            labels=list(ALL_LABELS),
            execution_tier=EXECUTION_TIER,
        ),
    ).resolve()
    for label in ALL_LABELS
)
request_rows = []
for request in requests:
    computation = request.spec["computation"]
    estimand = computation["estimand"]
    population = computation["analysis_population"]
    request_rows.append(
        {
            "label": request.spec["label"],
            "treatment": estimand["treatment"],
            "outcome": estimand["outcome"],
            "outcome_horizon": estimand["outcome_horizon"],
            "confounders": ", ".join(estimand["confounders"]),
            "analysis_rows": population["n_rows"],
            "analysis_timestamps": population["n_timestamps"],
            "request_hash": request.identity,
        }
    )
request_table = pl.DataFrame(request_rows)
request_table

# %% [markdown]
# <a id="execute-and-verify-restart"></a>
#
# ## 执行请求并验证重启
#
# 共用的因果估计执行程序采用确定性的随机种子，并为每个已解析的请求持久化保存一份不可变的结果。重新打开同一请求时，必须返回相同的标识和完整的结果。
#
# 重启检查将请求运行两次，要求两次返回相同的哈希值。由于第二次调用直接从注册表读取结果，这项检查的成本很低。它值得做，因为因果估计没有可供核对的外部基准。样本外表现能够暴露预测模型的问题，却无法检验效应估计，因此能依靠的主要是可复现性。如果同一设定运行两次得到的估计值不同，就意味着随机种子没有控制拟合所依赖的全部因素，而这个数值只是从一个特性尚无人描述的分布中抽到的一个样本。
#
# 上面的 `SUPERSEDES_CAUSAL` 用于在重新运行时逐个标签指明要取代的旧标识。按变更后的设定重新拟合，会为同一标签生成第二个当前标识，而 `CausalResult.one` 必须将一个标签解析为唯一的标识。因此，本次运行必须指明它取代哪个标识，旧估计值仍保存在注册表中，不会删除。

# %%
results = []
for request in requests:
    label = request.spec["label"]
    result = request.run()
    restarted = request.run()
    if not result.complete or restarted.hash != result.hash:
        raise RuntimeError(f"causal request for {label} did not persist completely")
    results.append(
        {
            "label": label,
            "execution_tier": result.execution_tier,
            "complete": result.complete,
            "causal_hash": result.hash,
        }
    )

# %% tags=["results"]
pl.DataFrame(results).sort("label")
