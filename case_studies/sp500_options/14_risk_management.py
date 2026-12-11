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
# <a id="sp-500-options-the-risk-overlay-boundary"></a>
#
# # 标普 500 期权：风险叠加的适用边界
#
# 在其他案例中，这个阶段会增加一层风险控制，在配置器给出的权重之上限制单个仓位、在回撤后缩减整个组合，或将波动率调整到目标水平。这层控制通过变换目标权重来实现。在那些案例中，一个仓位对应某种工具的一定数量，风险随数量变化，因此这种做法可行。
#
# 本例中的空头跨式组合采用了不同的仓位表示。调整合约张数，确实会使各期权腿、对冲仓位、成本以及按金额计的希腊字母敞口一起变化。困难在于期权引擎根本不接收合约数量。它同时持有五个按周建立的批次，每批固定占用五分之一的资金，批次内部的权重则归一化为总和等于一。如果风险叠加统一调低这些权重，下一次归一化就会把它们放大回去，因为组合中没有可以转入的现金仓位。因此，执行路径会直接拒绝带风险区块的请求，以免接受后又悄悄丢弃该区块。实际控制这套策略的变量包括 delta 对冲阈值、结算惯例、入场成本模型和同时持有的周度批次数。它们都是策略规范的字段，在 `12_backtest` 中固定。随后，`15_costs` 会改变其中一项，测量结果对它的依赖程度。
#
# 因此，本案例未声明任何风险叠加变体，本笔记本负责核实这一点。它解析 `13_portfolio_management` 传来的候选集，显示配置中的风险请求集为空，演示即使配置了风险请求也会被拒绝，并确认整个过程没有写入任何记录。
#
# 这是四个回测阶段中的第三个，也是最后一个可能向候选池添加回测的阶段。它没有登记任何新回测，因此，`15_costs` 据以测算成本、`18_strategy_analysis` 据以报告结果的候选池，就是 `13_portfolio_management` 留下的候选池。成本阶段安排在本笔记本之后运行，两者不并行，这样，最后一个需要进行选择的阶段也就排在最后运行。
#
# **学习目标**
#
# - 辨认通用组合控制何时不适用于某种工具，并说明该工具的什么特征造成了这一限制。
# - 阅读一个刻意不产生结果的阶段，并对照登记库核实这一点，不能只凭笔记本自身的说明下结论。
#
# **书中对应内容**：第 19 章
#
# **前置步骤**：[`13_portfolio_management`](13_portfolio_management.ipynb) 发布的最终候选集，以及该笔记本所依赖的 [`12_backtest`](12_backtest.ipynb)。

# %%
# 中文说明
# 验证标普 500 期权不接受风险叠加请求的边界条件。
"""Validate the empty S&P 500 options risk-overlay request boundary."""

import polars as pl

from case_studies.research import CandidateSet, Result
from case_studies.sp500_options.research_workflow import (
    open_study,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
)

CASE_STUDY = "sp500_options"
STRATEGY_CANDIDATES = "sp500-options-strategy-candidates-v1"

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="the-candidate-set-that-passes-through"></a>
#
# ## 原样通过本阶段的候选集合
#
# 只有每个成员都是完整回测，集合才能继续流转。一个只完成部分的结果不能借道这个没有实际写入的阶段进入选择环节。

# %%
if EXECUTION_TIER != "canonical":
    raise ValueError("risk-boundary validation requires the canonical candidate set")
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
candidates = CandidateSet.one(study, name=STRATEGY_CANDIDATES)
if candidates.member_kind != "backtest":
    raise TypeError("the finalized strategy candidate set must contain backtests")
backtests_before = study.backtests.table()
members = backtests_before.filter(pl.col("backtest_hash").is_in(candidates.members))
if members.height != len(candidates.members) or members.filter(~pl.col("complete")).height:
    raise RuntimeError("the finalized strategy candidate set is incomplete")

# %% tags=["results"]
pl.DataFrame(
    {
        "candidate_set": [candidates.name],
        "candidate_set_hash": [candidates.hash],
        "member_count": [len(candidates.members)],
        "stages": [", ".join(sorted(members.get_column("stage").unique().to_list()))],
    }
)

# %% [markdown]
# <a id="the-configured-risk-requests"></a>
#
# ## 配置中的风险请求
#
# 仓位级控制作用于单个持仓，组合级控制作用于整个账簿。两份清单都来自 `config/setup.yaml`，在本案例中都为空。这里从配置中读取而不预先写死为空，所以确实是一项检查：一旦有人在配置加入控制项，下方单元会抛错，而不会悄悄运行期权路径无法表达的风险叠加。

# %%
risk_rows = [
    {"scope": "position", **request} for request in get_position_risk_controls(CASE_STUDY)
] + [{"scope": "portfolio", **request} for request in get_portfolio_risk_controls(CASE_STUDY)]
risk_requests = (
    pl.DataFrame(risk_rows)
    if risk_rows
    else pl.DataFrame(schema={"scope": pl.String, "name": pl.String, "method": pl.String})
)
if not risk_requests.is_empty():
    raise RuntimeError("risk variants require an implemented typed options path before execution")
risk_requests

# %% [markdown]
# <a id="what-happens-to-a-risk-request-that-is-submitted-anyway"></a>
#
# ## 如果仍然提交风险请求会怎样
#
# 拒绝逻辑位于执行路径中，因此读者自行编写的请求也受它约束。下方单元以夏普比率最高的候选为基础构造一项请求，并确认在进行任何拟合或写入之前，该请求就被拒绝了。
#
# 探测代码打开该候选并原样复制其策略，因此请求中唯一新增的部分是风险区块。如果换成本笔记本另行构造的信号，这次探测就只能证实使用替代信号的请求会被拒绝，无法据此验证流水线实际生成的候选也受这一限制。

# %%
probe_member = members.sort("sharpe", "backtest_hash", descending=[True, False]).row(0, named=True)
probe_strategy = Result.open(study, probe_member["backtest_hash"]).spec()["strategy"]
probe = strategy_request_frame(
    [
        {
            "request_name": "risk-overlay-probe",
            "prediction_hash": probe_member["prediction_hash"],
            "label": probe_member["label"],
            "signal": probe_strategy["signal"],
            "allocation": probe_strategy.get("allocation"),
            "risk": {"name": "position_cap", "method": "max_weight", "max_weight": 0.1},
            "costs": probe_strategy.get("costs"),
            "chapter": "ch19",
        }
    ]
)
try:
    run_official_backtest_requests(study, probe, population_name=None)
except ValueError as refusal:
    # 拒绝原因必须明确指出风险叠加。请求同时带有候选的成本区块，执行路径也可能因成本区块单独拒绝；如果接受任意 ValueError，就可能把成本方面的拒绝误报为风险边界验证成功。
    if "risk overlay" not in str(refusal):
        raise RuntimeError(
            f"the request was refused for something other than risk: {refusal}"
        ) from refusal
    # 显示文字：风险请求已被拒绝：`{refusal}`
    print(f"risk request refused: {refusal}")
else:
    raise RuntimeError("the option execution path accepted a risk overlay it cannot represent")

# %% [markdown]
# <a id="nothing-was-written"></a>
#
# ## 未写入任何结果
#
# 重新读取登记库，与探测之前的快照比较。既然这是本阶段作出的声明，就应检查持久化存储中的实际内容，不能只看笔记本自己维护的计数器。

# %% tags=["results"]
backtests_after = study.backtests.table()
if backtests_after.height != backtests_before.height:
    raise RuntimeError("the empty risk boundary wrote a backtest result")
if set(backtests_after.get_column("backtest_hash")) != set(
    backtests_before.get_column("backtest_hash")
):
    raise RuntimeError("the empty risk boundary changed the published backtest set")
pl.DataFrame(
    {
        "check": ["configured risk requests", "backtests before", "backtests after"],
        "value": [
            str(risk_requests.height),
            str(backtests_before.height),
            str(backtests_after.height),
        ],
    }
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 组合控制依赖特定的仓位表示。如果引擎持有满仓组合，且批次权重会被归一化，那么无论交易哪类工具，目标权重叠加都没有可直接调节的实际数量。
# - 即使阶段不产生任何东西，也须举证；证据是操作前后存储的内容。
# - 把不受支持的请求挡在共享执行路径上，读者自己提交请求时也会受相同边界约束。
#
# **已知局限**：这里回答不了卖出波动率组合是否应该控制风险，只说明通用目标权重形式在此无法表达所需控制。若要实现，必须针对期权设计控制规则，改变批次成员、合约选择或对冲规则；这些改动属于策略规范自身。
