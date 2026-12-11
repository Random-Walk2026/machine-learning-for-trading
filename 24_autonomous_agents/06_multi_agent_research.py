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
# <a id="multi-agent-research"></a>
#
# # 多智能体研究
#
# **Docker 镜像**：`ml4t`
#
# 一个研究智能体只给一个答案，无法据此区分深思熟虑的概率与碰巧搜到合适材料的结果。多运行几个是成本最低的检查方式，但前提是它们确实有所不同。如果三个智能体给出同一个数值，就可能只是为同一名智能体付了三次费用。
#
# 本笔记本针对同一个问题，并行运行 [`04_research_agent`](04_research_agent.ipynb) 中的三个智能体副本，检查它们返回什么。三者除了标识符之外完全相同，没有分配不同角色或设置，也没有刻意制造差异。不过，它们仍可能因两种机制而不同：模型回复有采样随机性，每个智能体的搜索也会取回不同文档。本次运行无法分离这两种影响。
#
# **本次运行能说明什么、又不能说明什么。**下方数据来自 2026-06-09 的一次真实在线采集（`claude-sonnet-4`，Tavily 搜索），默认回放这份存档，所以每次运行看到的图都相同。对一个问题的一次采集，能展示配置相同的智能体构成的小组并非必然给出完全相同的答案；但这不是受控实验，没有单独改变温度、检索或问题措辞，因此不能把分歧归因于其中任何一项。此外，每条提示都包含市场自身的概率，模型接近市场并不能视为预测能力的证据。
#
# **学习目标**
#
# - 并发运行多个智能体，并让每个智能体的对话都能单独归属到自身。
# - 阅读预测小组的时间线，区分真正的判断分歧和同一智能体运行三次的重复结果。
# - 在聚合前排除从未给出预测的智能体。
# - 对比相关性假设使聚合概率移动的幅度与各智能体预测本身的间距。
# - 说明一次有日期的多智能体存档能够证明什么，还有哪些问题无法回答。
#
# **书中位置**：第 24 章第 24.7 节（多智能体预测系统：智能体集成）。
#
# **预备知识**：[`04_research_agent`](04_research_agent.ipynb)（研究智能体）、[`05_aggregation_math`](05_aggregation_math.ipynb)（聚合规则）。

# %%
# 中文说明
# 多智能体研究：多个智能体并行回答同一问题。
"""Multi-Agent Research - parallel agents on one shared question."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl
from agent_fixtures import get_chapter_clear_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    merge_calls,
    replay_llm_calls,
    show_agents,
    trace_llm,
)
from agent_pipeline import neyman_extremize, neyman_extremize_weighted
from agent_providers import TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary
from agent_schemas import AgentForecastArtifact
from agent_tools import create_search_client

# %% tags=["parameters"]
# RUN_LIVE=False (the default) replays the pinned trace named in PINNED_TRACE:
# 笔记本重新加载已保存的运行记录，不调用 API，因此输出稳定且与章节一致。将 RUN_LIVE=True 可在线预测当前问题，这一模式需要 API 密钥，并将产生不同的数值。
RUN_LIVE = False
PINNED_TRACE = "06_multi_agent_research_20260609T141413Z_9fc4a2655471.json"

# 在线设置（RUN_LIVE=False 时忽略）。留空会从 .env 读取提供方（LLM_PROVIDER 与 LLM_API_KEY）；存档运行使用 claude-sonnet-4。若要改用开放模型，可设 LLM_PROVIDER="openrouter" 和 LLM_MODEL="deepseek/deepseek-chat-v3.1"。开放模型预测前往往进行更多搜索，应提高 MAX_STEPS。LLM_PROVIDER="mock" 仅供持续集成进行确定性的冒烟测试，不能复现存档预测。
LLM_PROVIDER = ""
N_AGENTS = 3
MAX_STEPS = 5
MAX_SEARCH_RESULTS = 5

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 三个智能体共用一个模型客户端和一个搜索客户端，唯一不同是各自有不同的 `agent_id`。它们的提示、工具与采样温度均相同，设计中没有强迫它们产生分歧。差异仍可经两个途径产生：模型自身采样，以及每个智能体的搜索所返回的不同文档。下面的时间线呈现了后者，但无法分离二者的作用。
#
# 问题来自 `agent_fixtures.py` 中的 `CHAPTER_CLEAR_QUESTION`，即*“美国是否会在 2026 年底之前陷入衰退？”*，附带 2026-06-09 记录的预测市场概率。
#
# **每条提示都包含这个市场概率。**下方将它作为 `market_price` 传给 `agent.run`，所以智能体在搜索前就看到了市场的答案。用模型接近市场的程度评价模型会构成循环论证。因此，下图中的市场线标为背景参照，而非基准。如果想测试智能体相对市场的能力，就应像 [`04_research_agent`](04_research_agent.ipynb) 那样不向其提供该值。

# %%
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()
    question = get_chapter_clear_question()
    provider_name = llm.model_name
    n_agents = N_AGENTS
else:
    # 回放：加载固定轨迹，重建当时预测的问题。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    question = pinned_run.question_obj()
    provider_name = pinned_run.provider
    n_agents = len(pinned_run.agents)

print(f"Mode:         {'LIVE' if RUN_LIVE else 'REPLAY (pinned 2026-06-09 trace)'}")
print(f"Provider:     {provider_name}")
print(f"Question:     {question.question}")
print(f"Market p_yes: {question.current_market_price}")
print(f"Agents:       {n_agents}")

# %% [markdown]
# <a id="running-agents-in-parallel"></a>
#
# ## 并行运行智能体
#
# `ThreadPoolExecutor` 并发运行多个智能体。每个智能体独立决定搜索什么以及何时提交预测。


# %%
def run_agent(agent_id: str):
    # 中文说明
    # 在专属追踪器下运行一个研究智能体。
    #
    # 线程池让各工作线程共享一个 `llm` 和一个 `search` 客户端，因此线程安全取决于这些提供方是否支持安全并发调用。Anthropic 和 Tavily 的客户端满足此条件；若换用不满足的提供方，应在本函数内部构造客户端。
    #
    # 每个智能体用自己的 `TracingLLMClient` 包装共享客户端，并以 `agent_id` 标记。这样可记录它发送的每条提示与收到的全部原始回复，即完整对话，而不仅是已解析的预测结果。专属追踪器让捕获过程线程安全、归属清晰，最后再合并各自的调用日志。
    """Run a single research agent under its own tracer.

    The pool shares one `llm` and one `search` client across worker threads,
    so thread safety here depends on those providers being safe under
    concurrent calls. Anthropic and Tavily clients are; if you swap in a
    provider that is not, construct the client inside this function.

    Each agent wraps the shared client in its own `TracingLLMClient` labeled
    with the `agent_id`. That records every prompt the agent sent and every
    raw response it received - the full conversation, not just the parsed
    forecast - and a per-agent tracer keeps the capture thread-safe and
    correctly attributed. We merge the call logs afterward.
    """
    tracer = trace_llm(llm, label=agent_id)
    agent = ResearchAgent(
        llm=tracer,
        search=search,
        agent_id=agent_id,
        max_steps=MAX_STEPS,
        max_search_results=MAX_SEARCH_RESULTS,
    )
    return agent.run(question, market_price=None), tracer


artifacts: list[AgentForecastArtifact] = []

if RUN_LIVE:
    tracers = []
    with ThreadPoolExecutor(max_workers=N_AGENTS) as pool:
        futures = {pool.submit(run_agent, f"agent_{i}"): i for i in range(N_AGENTS)}
        for future in as_completed(futures):
            artifact, tracer = future.result()
            artifacts.append(artifact)
            tracers.append(tracer)
    llm_calls = merge_calls(*tracers)
else:
    # 回放：恢复保存的预测记录与原始模型对话。从下方用于展示的单元看，它们与在线运行产生的输出具有相同结构。
    artifacts = pinned_run.agent_artifacts()
    llm_calls = pinned_run.call_log()

# 按 agent_id 排序，以保持展示顺序一致
artifacts.sort(key=lambda a: a.agent_id)

# %% [markdown]
# <a id="what-each-agent-returned"></a>
#
# ## 每个智能体返回了什么？
#
# 这里列出各智能体的概率、置信度、倾向，以及为得出结果收集了多少证据。最后两列和第一列同样值得阅读：一个智能体搜索两次，另一个搜索六次，即使落在相同概率上，做过的工作也不同。

# %%
total_tokens = TokenUsage()
for a in artifacts:
    total_tokens = total_tokens + a.token_usage

panel_df = pl.DataFrame(
    [
        {
            "agent_id": a.agent_id,
            "status": a.status,
            "p_yes": round(a.p_yes, 3) if a.p_yes is not None else None,
            "confidence": round(a.confidence, 3),
            "sentiment": a.sentiment.value,
            "queries": a.search_queries_made,
            "sources": a.sources_consulted,
        }
        for a in artifacts
    ]
)
# 显示文字：市场“是”的概率 p_yes（Polymarket）：`{question.current_market_price:.2f}`
print(f"Market p_yes (Polymarket):  {question.current_market_price:.2f}")
# 显示文字：全部智能体的词元总数：`{total_tokens.total_tokens:,}`
print(f"Total agent tokens:         {total_tokens.total_tokens:,}\n")
panel_df

# %% [markdown]
# <a id="reading-the-agents-not-the-aggregate"></a>
#
# ## 先读各智能体的记录，再读聚合值
#
# 表格只给出答案，没有展示各智能体的推理。`show_agents` 完整呈现三名智能体的存档时间线：每条查询、返回文档的标题、日期、URL 和摘要片段，以及未截断的理由、主要发现与不确定性。这些数据保存在每份预测记录的 `traces` 中，由 [`04_research_agent`](04_research_agent.ipynb) 所构造的 `AgentTrace` 记录承载。
#
# 并排阅读时间线，可以回答柱状图回答不了的问题。三名智能体经不同搜索路径得到相似概率，形成三份观测；若取回的文档完全相同、推理也步调一致，就只是同一份观测被打印三次，聚合会制造没有依据的信心。相同配置的智能体容易向后一种情况靠拢，所以在相信聚合值之前应先核查这一点。

# %%
print(show_agents(artifacts))

# %% [markdown]
# <a id="aggregating-the-panel"></a>
#
# ## 聚合预测小组的意见
#
# [`05_aggregation_math`](05_aggregation_math.ipynb) 给出了三种将三个概率合为一个的方法：
#
# | 方法 | 假设 |
# |---|---|
# | 简单平均 | 除预测本身外，无需其他假设 |
# | Neyman 聚合 | 需要指定一个两两相关系数，方法本身不估计该系数 |
# | 加权 Neyman 聚合 | 除上述相关系数外，还假定置信度数值具有实际意义 |
#
# 三种方法都只允许实际给出预测的记录参与聚合。智能体若耗尽步数预算，其记录就会带有循环提供的回退概率。若将这个值计入平均，一个从未作答的智能体也会把小组预测拉向五五开。

# %%
forecast_artifacts = [a for a in artifacts if a.p_yes is not None]
if not forecast_artifacts:
    run = RunTrace.capture(
        notebook="06_multi_agent_research",
        provider=provider_name,
        question=question,
        agents=artifacts,
        llm_calls=llm_calls,
        status="abstained",
    )
    raise RuntimeError(f"All researchers abstained. Diagnostic trace: {run.save()}")
probs = [a.p_yes for a in forecast_artifacts]
weights = [a.confidence for a in forecast_artifacts]

simple_mean = sum(probs) / len(probs)
result_neyman = neyman_extremize(probs, base=0.5, correlation=0.3)
result_weighted = neyman_extremize_weighted(probs, weights, base=0.5, correlation=0.3)

agg_df = pl.DataFrame(
    [
        {
            "method": "Simple mean",
            "aggregate": round(simple_mean, 3),
            "d": None,
            "n_eff": None,
        },
        {
            "method": "Neyman (ρ=0.3)",
            "aggregate": round(result_neyman.extremized_probability, 3),
            "d": round(result_neyman.extremization_factor, 3),
            "n_eff": round(result_neyman.effective_n, 2),
        },
        {
            "method": "Weighted Neyman",
            "aggregate": round(result_weighted.extremized_probability, 3),
            "d": round(result_weighted.extremization_factor, 3),
            "n_eff": round(result_weighted.effective_n, 2),
        },
    ]
)
agg_df

# %% [markdown]
# 两种 Neyman 变体都比均值更加偏离基础发生率，这正是极端化的作用。两种变体之间的全部差距都来自置信度权重，而这些权重只是各概率离五五开有多远的函数，并非实测所得。因此，两条线很接近也不能令人更放心。

# %% [markdown]
# <a id="how-much-the-correlation-assumption-decides"></a>
#
# ## 相关性假设对结果有多大影响？
#
# $\rho$ 是 Neyman 极端化中本次运行完全没有测量的输入，却也是结果最敏感的那个输入。固定三项预测，只扫描一系列相关系数，就能看到聚合值有多少来自证据、又有多少取决于假设。

# %%
correlation_rows = []
for rho in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
    r = neyman_extremize(probs, base=0.5, correlation=rho)
    rw = neyman_extremize_weighted(probs, weights, base=0.5, correlation=rho)
    correlation_rows.append(
        {
            "correlation": rho,
            "neyman": round(r.extremized_probability, 3),
            "weighted_neyman": round(rw.extremized_probability, 3),
            "shift_from_mean": round((r.extremized_probability or 0) - simple_mean, 3),
        }
    )
correlation_df = pl.DataFrame(correlation_rows)
correlation_df

# %% [markdown]
# 在高度相关的一端，小组的有效观测数仅略大于一，聚合值趋近均值。在相互独立的一端，小组计作三份观测，公式将聚合值推到远低于基础发生率的位置，甚至跌出单位区间，因此图上显示的是截断下限。沿这些曲线移动时，三个智能体各自给出的预测始终不变，改变的输入只有相关性假设。
#
# 当截断直接决定答案时，就应明确指出它的作用。截断不属于理论本身，设置它是为了让函数总能返回一个可供下游当作概率使用的值。凡是截断实际起作用的地方，都说明该方法未能为这个小组给出有效答案。图的左侧表明，三人小组的平均预测偏离五五开如此之远时，若假设三者相互独立，公式就会把聚合值映射到单位区间之外，因而无法给出有效答案。不能把人为设定的下限当作聚合概率，也不能据此断定这三个智能体实际上存在相关性。
#
# 本次运行没有估计 $\rho$。加权变体所用的置信度来自 [`04_research_agent`](04_research_agent.ipynb) 中按预测概率的极端程度取值的启发式规则，并非对预测能力的实测。因此应报告均值，而曲线展示了准确估计相关性可能对聚合结果产生多大影响。

# %% [markdown]
# <a id="what-the-next-stages-receive"></a>
#
# ## 下一阶段接收什么？
#
# 辩论与监督者协调阶段不直接读取完整预测记录，而使用这里的摘要：智能体 ID、概率、置信度、理由开头，以及模型若有逐条列举时的前几项主要发现。这三个理由都是连续行文，没有枚举，因此下方不会出现主要发现区块。正如 [`04_research_agent`](04_research_agent.ipynb) 所说，该字段只记录模型选择如何呈现理由。其他内容，包括完整搜索轨迹、证据和不确定性，仍留在存档中，不进入下一条提示。这既是设计选择，也受上下文预算约束。

# %% [markdown]
# 相关系数是说明性的假设，不是这些模型依赖关系的实测值。置信度权重由模型报告或启发式规则推断，没有校准为可靠性估计。应使用敏感性扫描了解假设如何改变算术结果，而不能据此确立性能优势。

# %%
all_summaries = "\n\n---\n\n".join(format_agent_summary(a) for a in forecast_artifacts)
print(all_summaries)

# %% [markdown]
# <a id="search-execution-audit"></a>
#
# ## 搜索执行审计
#
# 将各智能体的全部搜索步骤汇入一张表，可以一眼看到研究小组如何取证：谁问了什么、取回多少结果。多个智能体行中出现同一查询，表明共享检索，这是能够解释意见一致的两个因素之一。表格显示重叠情况，单凭它不能把预测差异归因于这种重叠。

# %%
audit_df = pl.DataFrame(
    [
        {
            "agent_id": a.agent_id,
            "step": t.step,
            "query": t.query,
            "results": len(t.results),
        }
        for a in artifacts
        for t in a.traces
        if t.action == "search"
    ]
)
audit_df

# %% [markdown]
# 两项计数界定了本次运行可以说明什么。每条提示都包含市场价格，所以智能体搜索前就知道市场给出的答案，接近市场不能证明它的能力。返回结果也没有发布日期，因此无法证明某个文档在提问前已经可读。轨迹能复现智能体读到了什么，却不能为这些材料确定日期。

# %% [markdown]
# <a id="persisting-the-full-run-trace"></a>
#
# ## 持久保存完整运行轨迹
#
# 审计智能体需要精确重建它看到什么、说了什么。`RunTrace.capture` 将问题、参数、各智能体的结构化记录、聚合结果以及完整的原始模型对话打包到一个对象中。对话位于 `llm_calls`，包含各自的 `TracingLLMClient` 捕获的每条提示和每次回复。`save()` 将该对象以 JSON 写入 `forecast_traces/`。这份文件正是上方回放路径重新加载的内容，也是该历史时点运行的持久记录。即使在线市场和网页证据早已变化，审阅者仍能重新打开检查。在线运行（`RUN_LIVE = True`）在此写入新轨迹；默认回放仅报告加载了哪一份固定轨迹，保留原文件。

# %%
if RUN_LIVE:
    run = RunTrace.capture(
        notebook="06_multi_agent_research",
        provider=provider_name,
        question=question,
        params={
            "n_agents": N_AGENTS,
            "max_steps": MAX_STEPS,
            "max_search_results": MAX_SEARCH_RESULTS,
        },
        agents=artifacts,
        aggregation=result_neyman,
        final_probability=result_neyman.extremized_probability,
        notes="Parallel research agents on the pinned one-directional question.",
        llm_calls=llm_calls,
    )
    trace_path = run.save()
    # 显示文字：已保存 `{len(run.llm_calls)}` 次模型调用（`{run.total_tokens():,}` 个词元）→ `{trace_path.relative_to(trace_path.parents[1])}`
    print(
        f"Saved {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) → {trace_path.relative_to(trace_path.parents[1])}"
    )
else:
    # 回放：报告已加载的固定轨迹，无须另写文件。
    run = pinned_run
    trace_path = TRACES_DIR / PINNED_TRACE
    # 显示文字：从 `{trace_path.name}` 回放了 `{len(run.llm_calls)}` 次模型调用（`{run.total_tokens():,}` 个词元）
    print(
        f"Replayed {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) from {trace_path.name}"
    )

# %% [markdown]
# <a id="the-raw-conversation"></a>
#
# ## 原始对话
#
# 上方时间线来自解析后的轨迹，这里展示模型实际接收和发送的内容。对第一名智能体，`replay_llm_calls` 逐条按顺序打印系统提示、问题以及反馈的每个工具结果，并在旁边展示每一步返回的完整、未截断 JSON。
#
# 当预测看起来有误时，审计最终要回到这里。解析后的理由、查询和概率全都出自这些回复；摘要与源记录不一致时，应回到原始回复判定。传入 `content_chars=None` 可查看完整消息内容。

# %%
agent_0_calls = [c for c in llm_calls if c.label == "agent_0"]
print(replay_llm_calls(agent_0_calls, content_chars=600))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **相同配置的智能体仍可产生分歧，这正是小组的价值。**三者使用相同提示、工具、客户端和采样温度，却得到三个不同答案。差异来自模型采样和各智能体取回的材料，本次运行没有分离两者所占比例。
# 2. **只有各成员确实带来可分别考察的信息，聚合才有意义。**先读时间线，再看聚合值。不同路径汇合是一种证据；若各自取回完全相同的文档，推理也步调一致，就相当于同一智能体运行三次，聚合会报告虚假的信心。
# 3. **极端化带来的移动比小组意见间的差距更大。**固定三个预测，改变相关性假设，聚合值的变化范围超过原预测彼此的间距。在没有相关系数估计时，应报告均值，把 Neyman 结果作为围绕均值的敏感性分析。
# 4. **已获知市场概率的智能体不能独立核验它。**该存档把市场价格放入每条提示，所以智能体接近市场不能说明预测能力。
# 5. **并行机制由线程池和每个智能体的专属追踪器组成。**智能体共享模型客户端和搜索客户端，两者必须支持安全并发调用。各自独立的追踪器确保能够准确识别每段对话所属的智能体。
#
# **当前实现的已知局限。**一次采集、一道问题、三名智能体：这个离散程度没有误差线，也不能证明再次运行还会出现。加权聚合的置信度来自 [`04_research_agent`](04_research_agent.ipynb) 中的概率极端程度启发式规则，并非实测能力。检索结果没有发布日期，不能据此作为严格历史时点预测进行评分。智能体在设计上仅因抽样而不同；若有意打造多样化小组，就应改变模型、搜索索引或问题表述。
#
# **下一步**：[`07_adversarial_debate`](07_adversarial_debate.ipynb) 选择意见不一致的小组，让智能体分别为两方辩论，检查分歧能发挥什么作用。
#
# **书中位置**：第 24.7 节介绍多智能体预测系统。
