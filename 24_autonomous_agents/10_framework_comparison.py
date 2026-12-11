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
# <a id="framework-comparison-native-sdk-vs-crewai-vs-langgraph"></a>
#
# # 框架比较：原生 SDK、CrewAI 与 LangGraph
#
# **Docker 镜像**：`ml4t`
#
# 笔记本 04 至 08 从头到尾只用普通 Python 类搭建流水线。这样，每次状态转换都清晰可见，每份中间产物都可检查，读者也得亲手编写编排逻辑。智能体框架提供了另一种做法：接受框架的约定，由框架代办一部分编排工作。
#
# 本笔记本用三种方式表达同一套四阶段预测流程，其中两种可以直接比较：
#
# 1. **原生 Python SDK**：直接组合本章的 `ResearchAgent`、`DebateAgent` 和 `SupervisorAgent` 类，结构与 [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) 的 `AIAForecaster` 相同。
# 2. **LangGraph**：将流水线表示为带类型化状态的 `StateGraph`，四个节点委托给原生版本所用的同一组专用类。两个版本调用完全相同的研究、汇总、辩论和监督函数，因此差别限于编排方式，证据的采纳规则完全相同。
# 3. **CrewAI**：只给出**配置草案**。原样展示 CrewAI 的基本组成部分（`Agent`、`Task`、`Crew`）如何编写，本例不执行这些代码。早先的版本为这种写法列过固定概率，却拿不出可以检查的运行记录；一个无从核查的数字还不如没有数字，所以现在只保留语法示例。
#
# 比较对象是两个共用内部实现的版本的**编排层**：如何表达四阶段流程、状态存在哪里，以及执行中途失败时会怎样。这是一个教学实现。用两个版本分别对同一个问题跑一次，无法评价哪个框架预测得更好。
#
# **学习目标**：
#
# - 分别用直接组合类和类型化状态图实现同一个“专家研究、汇总、辩论、监督”流程，并从中辨认状态图增加了什么。
# - 说明各实现把一次运行的状态存在哪里，并找出某个阶段中途失败时可以接入调试器的位置。
# - 根据框架接管的工作，以及经由框架检查一次运行需要付出的代价，判断项目是否应采用编排框架。
#
# **书中对应内容**：§24.5《工程技术栈：框架与迁移》。
#
# **前置笔记本**：[`04_research_agent`](04_research_agent.ipynb) 至 [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb)。它们构建了这里两个可执行版本共同使用的专用类和流水线。
#
# **回放与实时运行**：默认设置（`RUN_LIVE = False`）回放固定的 2026-06-09 原生版和 LangGraph 版运行记录，内含真实的模型交互以及当天测得的耗时。两次运行都使用本章较早的汇总方法，因此出现相应数值时会注明旧版。回放不调用 API，在各台机器上的输出相同。设置 `RUN_LIVE = True` 后，两个版本会通过本章的 `LLMClient` 针对当前问题实时运行；这会产生费用，也不能复现存档结果。需要确定性客户端时使用 `LLM_PROVIDER=mock`。

# %%
# 中文说明
# 框架比较：同一条四阶段流水线的原生写法与 LangGraph 写法。
"""Framework comparison: one four-phase pipeline, native and as a LangGraph."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import math
import time
from datetime import date
from typing import TypedDict

import polars as pl
from agent_fixtures import get_chapter_contested_question
from agent_observability import TRACES_DIR, RunTrace, replay_llm_calls, trace_llm
from agent_pipeline import logodds_extremize, validate_probabilities
from agent_providers import TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary
from agent_schemas import AggregationResult, ForecastQuestion, ForecastResult
from agent_specialists import DebateAgent, SupervisorAgent
from agent_tools import create_search_client

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `RUN_LIVE` 保持 `False` 会回放固定的 2026-06-09 运行：重新载入原生版和 LangGraph 版的轨迹，不调用 API，报告的都是当天测得的数字。改为 `True` 会让两个可执行版本针对当前问题实时运行，产生费用，而且不能复现原结果。
#
# `N_AGENTS`、`MAX_STEPS`、`DEBATE_ROUNDS` 和 `SUPERVISOR_QUERIES` 用于配置本章的专用类。原生版与 LangGraph 版都组合这些类，所以参数的影响完全相同。因此应比较的是编排语句数和“状态存放位置”这一栏，而非两个输出概率。
#
# 这里的轮次预算尤其重要：轮次耗尽的智能体根本不会返回概率。如果某个版本的所有智能体都用尽轮次，看上去会像是实现失败，实际不足的是预算。
#
# `LLM_PROVIDER` 留空，工厂函数会选择第一个已设置密钥的供应商。CrewAI 部分只打印配置，不会调用模型；CrewAI 自己使用 LiteLLM，这也是本章跟踪工具没有可捕获记录的原因之一。

# %% tags=["parameters"]
RUN_LIVE = False
LLM_PROVIDER = ""
N_AGENTS = 3
MAX_STEPS = 5
DEBATE_ROUNDS = 2
SUPERVISOR_QUERIES = 2
PINNED_TRACES = {
    "Native Python": "10_framework_comparison_20260609T150909Z_ba1855847f4c.json",
    "LangGraph": "10_framework_comparison_20260609T151202Z_c8cba3007562.json",
}


# %% [markdown]
# <a id="shared-stages"></a>
#
# ## 共用的处理阶段
#
# 状态中保留每一次研究尝试。只有得到证据支持的概率才计入平均值。一旦弃权或某阶段失败，后续模型调用就会停止，已收集的部分证据仍会保留。置信度由模型自行报告，未经校准，不能当作可靠性评分。


# %%
class ForecastState(TypedDict, total=False):
    question: ForecastQuestion
    artifacts: list
    aggregation: object
    debate: object
    supervisor: object
    final_probability: float | None
    status: str
    failure_reason: str


def research_node(state, llm, search):
    artifacts = [
        ResearchAgent(llm, search, agent_id=f"agent_{i}", max_steps=MAX_STEPS).run(
            state["question"], market_price=None
        )
        for i in range(N_AGENTS)
    ]
    return {"artifacts": artifacts}


def aggregate_node(state):
    probs = [a.p_yes for a in state["artifacts"] if a.status == "accepted" and a.p_yes is not None]
    if not probs:
        return {"status": "abstained", "failure_reason": "No supported research forecasts"}
    validate_probabilities(probs)
    return {
        "aggregation": AggregationResult("mean", sum(probs) / len(probs), input_probabilities=probs)
    }


def summaries(state):
    return "\n\n".join(
        format_agent_summary(a) for a in state["artifacts"] if a.status == "accepted"
    )


def debate_node(state, llm):
    agent = DebateAgent(llm, max_rounds=DEBATE_ROUNDS)
    try:
        debate = agent.run(
            state["question"].question, summaries(state), state["aggregation"].raw_probability
        )
    finally:
        state["debate"] = agent.artifact
    return {"debate": debate}


def supervise_node(state, llm, search):
    q = state["question"]
    agent = SupervisorAgent(llm, search, max_queries=SUPERVISOR_QUERIES)
    try:
        sup = agent.run(
            q.question,
            summaries(state),
            date.fromisoformat(q.cutoff_date) if q.cutoff_date else None,
        )
    finally:
        state["supervisor"] = agent.artifact
    probability = state["aggregation"].raw_probability
    debate = state["debate"]
    if debate.consensus_reached:
        probability = (debate.bull_final_probability + debate.bear_final_probability) / 2
    if sup.confidence == "high" and sup.p_yes is not None:
        probability = sup.p_yes
    return {"supervisor": sup, "final_probability": logodds_extremize(probability, math.sqrt(3))}


def apply_stage(state, function, *args):
    if state.get("status") != "accepted":
        return state
    try:
        return {**state, **function(state, *args)}
    except Exception as exc:
        return {**state, "status": "failed", "failure_reason": str(exc), "final_probability": None}


def forecast_result(state):
    total = TokenUsage()
    for artifact in [*state.get("artifacts", []), state.get("debate"), state.get("supervisor")]:
        if artifact is not None:
            total += artifact.token_usage
    return ForecastResult(
        question=state["question"],
        agents=state.get("artifacts", []),
        aggregation=state.get("aggregation"),
        debate=state.get("debate"),
        supervisor=state.get("supervisor"),
        final_probability=state.get("final_probability"),
        status=state["status"],
        failure_reason=state.get("failure_reason"),
        total_token_usage=total,
    )


# %% [markdown]
# <a id="native-python"></a>
#
# ## 原生 Python
#
# 普通函数调用保存状态，并按顺序执行各个阶段。在 Python 调用栈中可以直接看到调试入口以及失败的处理过程。


# %%
def native_sdk_pipeline(question, llm, search):
    state = {"question": question, "status": "accepted"}
    for function, args in [
        (research_node, (llm, search)),
        (aggregate_node, ()),
        (debate_node, (llm,)),
        (supervise_node, (llm, search)),
    ]:
        state = apply_stage(state, function, *args)
    return forecast_result(state)


# %% [markdown]
# ## LangGraph
#
# 图中声明了相同的四个阶段和连接它们的边。各节点委托给相同的函数，也保留相同的产物。本例展示的是执行图；状态持久化和检查点机制需要另外配置。


# %%
def langgraph_pipeline(question, llm, search):
    from langgraph.graph import END, StateGraph

    graph = StateGraph(ForecastState)
    graph.add_node("research", lambda s: apply_stage(s, research_node, llm, search))
    graph.add_node("aggregate", lambda s: apply_stage(s, aggregate_node))
    graph.add_node("debate", lambda s: apply_stage(s, debate_node, llm))
    graph.add_node("supervise", lambda s: apply_stage(s, supervise_node, llm, search))
    graph.set_entry_point("research")
    graph.add_edge("research", "aggregate")
    graph.add_edge("aggregate", "debate")
    graph.add_edge("debate", "supervise")
    graph.add_edge("supervise", END)
    state = graph.compile().invoke({"question": question, "status": "accepted"})
    return forecast_result(state)


# %% [markdown]
# <a id="exercise-both-orchestrators-with-a-failure-fixture"></a>
#
# ## 用一个故意失败的测试情景检验两种编排实现
#
# 这里明确使用合成客户端，尝试提交一项没有证据支持的预测。两种编排实现都不应产生汇总概率或最终概率。这个测试不能用来评价耗时或准确率。


# %%
class UnsupportedForecastFixture:
    model_name = "synthetic-unsupported-forecast"

    def complete_with_usage(self, messages, json_mode=True):
        return '{"action":"forecast","p_yes":0.9,"rationale":"No evidence"}', TokenUsage()


for pipeline in (native_sdk_pipeline, langgraph_pipeline):
    result = pipeline(
        ForecastQuestion("Synthetic unsupported question?"), UnsupportedForecastFixture(), None
    )
    assert result.status == "abstained" and result.final_probability is None
    assert result.aggregation is None
    # 显示文字：`{pipeline.__name__}`：`{result.status}`；保留了 `{len(result.agents)}` 次尝试
    print(f"{pipeline.__name__}: {result.status}; {len(result.agents)} attempts retained")

# %% [markdown]
# <a id="crewai-syntax-example"></a>
#
# ## CrewAI 语法示例
#
# CrewAI 用智能体、任务和执行流程组织工作。下方显示的是配置源代码，不会执行。它尚未接入研究工具或轨迹记录，因此无法作为一条有证据可查的预测流水线参与比较。要把输出用作经过研究的预测，须先实现这些接口约定。
#
# 示例中智能体的角色是“研究分析师”，目标是“审阅所提供的证据”，背景是“预测分析师”。任务描述传入附有证据的问题，要求输出“概率，以及能够链接回来源的理由”；任务按顺序执行。

# %%
CREWAI_EXAMPLE = """from crewai import Agent, Task, Crew, Process
analyst = Agent(role="Research analyst", goal="Review supplied evidence", backstory="Forecasting analyst", llm=model)
task = Task(description=question_with_evidence, expected_output="Probability and source-linked rationale", agent=analyst)
crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential)
# A live application would attach tools, validate outputs and retain actual messages.
"""
print(CREWAI_EXAMPLE)
# 显示文字：CrewAI：仅展示语法，没有概率、耗时或性能测量结果
print("CrewAI: syntax only; no probability, timing or performance measurement")

# %% [markdown]
# <a id="inspect-measured-captures-or-run-live"></a>
#
# ## 检查测量记录或实时运行
#
# 默认表格给出当初实测的耗时和概率，不会把它们当作今天重新运行实现所得的结果。新的实时运行会保留全部研究过程、各阶段输出、实际消息及耗时。不同的随机模型调用不能用作检验框架效应的受控实验。

# %%
rows, records = [], []
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()
    question = get_chapter_contested_question()
    for label, pipeline in [
        ("Native Python", native_sdk_pipeline),
        ("LangGraph", langgraph_pipeline),
    ]:
        tracer = trace_llm(llm, label=label)
        started = time.perf_counter()
        result = pipeline(question, tracer, search)
        result.duration_seconds = time.perf_counter() - started
        run = RunTrace.from_result(
            result,
            notebook="10_framework_comparison",
            provider=llm.model_name,
            params={
                "variant": label,
                "n_agents": N_AGENTS,
                "max_steps": MAX_STEPS,
                "debate_rounds": DEBATE_ROUNDS,
                "supervisor_queries": SUPERVISOR_QUERIES,
                "statistical_correction_a": math.sqrt(3),
            },
            llm_calls=tracer.calls,
        )
        print(f"Saved {run.save().name}")
        records.append(run)
        rows.append(
            {
                "variant": label,
                "mode": run.execution_mode,
                "status": result.status,
                "duration_s": result.duration_seconds,
                "final_p": result.final_probability,
            }
        )
else:
    for label, filename in PINNED_TRACES.items():
        run = RunTrace.load(TRACES_DIR / filename)
        records.append(run)
        rows.append(
            {
                "variant": label,
                "mode": "replay",
                "status": "legacy_capture",
                "duration_s": run.params["elapsed_s"],
                "final_p": run.params["result"]["final_p"],
            }
        )
        # 显示文字：`{label}`：`{run.created_at}`；实际捕获 `{len(run.llm_calls)}` 次模型调用
        print(f"{label}: {run.created_at}; {len(run.llm_calls)} actual captured model calls")
print(pl.DataFrame(rows))
# 显示文字：略去 CrewAI：没有可供核查的实测记录
print("CrewAI omitted: no inspectable measured capture")

# %%
print(replay_llm_calls(records[0].call_log()[:2], content_chars=600))
# 显示文字：完整消息保存在 JSON 中；这里节选显示。
print("Full messages remain in the saved JSON; display excerpts are abbreviated.")

# %% [markdown]
# 语句数统计的是编排层，专用智能体类的代码不在其中。CrewAI 的编排代码最多，因为每个智能体都要说明角色、目标和背景，每项任务都要给出描述、预期输出（expected_output）及上下文列表。LangGraph 额外需要类型化状态模式和四个短小的节点函数；定义好模式后，每个节点只需几条语句。原生 SDK 用一个函数就能表达。
#
# 两个 `final_p` 不必相同，它们的差距也不能衡量编排差异：原生版与 LangGraph 版使用相同的专用类和证据规则，两次概率是随机模型的两次抽样。因此应该比较实现的结构：需要写多少条语句、状态存在哪里、调试器接在哪里，而不是比较预测是否一致。
#
# <a id="comparison-matrix"></a>
#
# ## 比较矩阵
#
# | 维度 | 原生 SDK | CrewAI | LangGraph |
# |---|---|---|---|
# | **编排形式** | 函数调用栈 | `Crew` 中按角色组织的智能体 | 含类型化节点的 `StateGraph` |
# | **状态存放位置** | 局部变量 | 框架在任务间传递的输出 | 显式 `TypedDict` |
# | **并行处理** | 自行实现（线程或 asyncio） | 按需启用异步任务 | 条件边或并行边 |
# | **检查点** | 自行编写，见笔记本 03 | 未作为核心抽象提供 | 核心抽象（`BaseCheckpointSaver`） |
# | **LLM 层** | 本章的 `LLMClient` | LiteLLM（自动识别供应商） | 直接使用各节点选择的客户端 |
# | **调试入口** | 抛出异常的那一行 | CrewAI 内部循环 | `app.get_state(thread)` 状态快照 |
# | **完整轨迹采集** | 一层客户端包装 | 框架回调或详细日志 | 一层客户端包装 |
# | **可视化调试** | 打印或 pdb | 详细日志 | 渲染图并检查状态 |
# | **依赖负担** | 只需 LLM SDK | crewai 及 langchain 的传递依赖 | langgraph 及 langchain 的传递依赖 |
# | **学习难度** | 低（只需 Python） | 中（角色、任务、流程） | 中高（图和状态） |
#
# 对第 24 章这种流水线，实际重要的差异主要体现在两种实现上：LangGraph 提供显式检查点抽象，原生 Python 不引入编排依赖。书中 §24.5 进一步讨论迁移路径、可观测性方案、框架生态发展势头的取舍，以及何种持久化、并行处理或条件流程需求足以让项目采用框架。
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **这种流水线可以从普通 Python 起步。** 调用方编写的编排代码最少，失败也能定位到触发它的具体代码行。这是对本例结构的观察，不能据此给框架排名。
# 2. **选择框架须有明确的工程需求。** LangGraph 的检查点抽象用于运行中途崩溃后的恢复；CrewAI 的角色和目标字段适合为职责各异的角色明确分工。如果没有这些需要，付出的就只有额外依赖和间接调用的代价。
# 3. **采用框架前，先问运行状态存在哪里。** 这决定了运行出错时可以查看什么：可打印的局部变量、框架的任务输出，或可保存快照的类型化状态对象。
# 4. **掌管模型客户端的框架也掌管模型调用的可观测性。** CrewAI 直接驱动 LiteLLM，本章的跟踪工具看不到其调用。因此这里只展示语法：没有可检查的运行记录；采集边界一旦移到框架内部，现有跟踪工具就无法生成这种记录。
# 5. **运行两次得到的两个概率不能用作基准测试。** 原生版和 LangGraph 版共用内部实现，数值差异来自抽样。比较框架需要结构指标，这正是统计语句数和列出状态位置的目的。
#
# **本实现的局限。** 只有一个问题、一个模型，每个版本只跑一次，三个版本中只有两个能实际执行。语句数近似反映调用方要写多少代码，无法衡量需要理解多少内容：框架可能用更多概念换取更少语句。耗时来自同一台机器上两条不同调用路径各一次的测量，使用的是本章较早的汇总方法。矩阵所描述的框架版本也会变化。
#
# **下一步**：[`11_research_operator`](11_research_operator.ipynb) 在真实案例的登记库上回放一个采用生产工作方式的研究操作员循环。
#
# **书中对应内容**：§24.5 讨论迁移路径、何种持久化、并行或条件流程需求足以采用框架，以及框架生态的版本说明。
