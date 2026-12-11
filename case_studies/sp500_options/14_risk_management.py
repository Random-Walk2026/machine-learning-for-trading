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
# 其他案例在这个阶段增加风险叠加：在配置器给出的权重之上再加一层规则，例如限制单个仓位、出现回撤后缩减整体持仓，或瞄准特定波动率。规则表达为对目标权重的变换。在那些案例里，一个仓位就是某种工具的一定数量，风险会随数量变化，所以这样做可行。
#
# 本例卖出的跨式组合在引擎中的表示方式不同。若能缩放合约张数，期权各腿、对冲、成本和以金额计的希腊字母敞口确实都会一起缩放；问题在于期权风险是否随数量变化吗？它当然会，但这个引擎根本没有接收数量。引擎同时持有五个按周建立的批次，每批固定占五分之一资金，并将批次内部权重归一化到总和为一。即使风险叠加把这些权重调小，引擎也会立即将其重新放大，组合内没有可以转入的现金仓位。因此执行路径会拒绝带风险区块的请求，避免接受后又悄悄忽略。真正控制这套策略风险的变量，包括 delta 对冲阈值、结算惯例、入场成本模型及并存的每周批次数，都是策略规范自身的字段，已在 `12_backtest` 固定。之后 `15_costs` 会改变其中一项，测量结果对它的依赖程度。
#
# 本案例因此未声明任何风险叠加变体，本笔记本负责验证这一点。它解析 `13_portfolio_management` 传下来的候选集合，显示配置中的风险请求集确实为空，演示即使有人添加风险请求也会被拒绝，并确认整个过程没有写入记录。
#
# 这是四个回测阶段中的第三个，也是最后一个有资格往候选池添加运行的阶段。它没有登记运行，因此 `15_costs` 测算成本、`18_strategy_analysis` 报告结果时，候选池仍是 `13_portfolio_management` 留下的那一个。成本阶段排在本笔记本之后，不能与它并列运行，这样最后一个可能参与选择的阶段就已经完成，才开始成本评估。
#
# **学习目标**
#
# - 辨认通用组合控制何时不适用于一种工具，并说明这种工具的哪种表示特征限制了它的使用。
# - 阅读一个刻意不产生结果的阶段，通过查验登记库来验证这项声明。
#
# **书中对应内容**：第 19 章。
#
# **前置步骤**：[`13_portfolio_management`](13_portfolio_management.ipynb) 发布的最终候选集合，以及它先前依赖的 [`12_backtest`](12_backtest.ipynb)。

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
# 拒绝逻辑位于执行路径中，因此也适用于读者自行构造的请求。下方单元针对夏普比率最高的候选创建一项请求，确认在拟合或写入任何东西以前它就已被拒绝。
#
# 探测代码打开该候选并逐字复制其策略，因此请求中仅风险区块是新增的。若改用本笔记本另造的信号，拒绝结果说明的将是替代信号的问题，无法说明流水线产生的候选本身存在这条适用边界。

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
