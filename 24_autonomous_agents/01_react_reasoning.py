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
# <a id="llm-providers-and-the-react-loop"></a>
#
# # 大语言模型服务提供方与 ReAct 循环
#
# **Docker 镜像**：`ml4t`
#
# **预测智能体**自行决定要查什么，阅读查到的结果，再给出一个确定的概率。这与前面各章的模型有不同的程序结构：那些模型接收准备好的特征矩阵，再据此产生预测。本笔记本构建一个最小可用的智能体。它在思考“还缺什么”与采取行动获取信息之间循环。底层语言模型可以替换，无须修改循环。
#
# **学习目标**
#
# - 通过只有两个方法的统一接口调用五种语言模型后端中的任意一种，让同一套智能体代码既能使用免费的本地模型，也能调用商业 API。
# - 编写交替进行推理和工具调用的循环（**ReAct** 模式），在收到预测或达到预设步数上限时停止。
# - 在采取行动之前，用已声明的动作模式校验模型回复；将格式错误的回复退回给模型纠正。
# - 阅读保存的运行记录，找出发出了哪些搜索、返回了什么，以及循环如何处理每个结果。
#
# **书中位置**：第 24 章第 24.1–24.2 节（从预测函数到智能体工作流；认知架构）。
#
# **预备条件**：无。这是第 24 章实作课程的第一本笔记本。

# %%
# 中文说明
# 大语言模型服务提供方与 ReAct 循环：在多个后端上运行智能体推理。
"""LLM Providers and the ReAct Loop - multi-provider agent reasoning."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
from datetime import date

from agent_fixtures import get_live_question
from agent_observability import TRACES_DIR, RunTrace, trace_llm
from agent_pipeline import validate_probabilities
from agent_providers import ChatMessage, MockLLMClient, TokenUsage, create_llm_client
from agent_schemas import AgentForecastArtifact, AgentTrace, ForecastQuestion
from agent_tools import ToolExecutor, create_search_client, format_search_results

# %% tags=["parameters"]
# RUN_LIVE=False (the default) replays a pinned claude-sonnet + Tavily run: the
# 笔记本重新加载下方指定的存档轨迹，不发出 API 调用，复现当时捕获的 ReAct 会话，因此输出稳定且与文字说明一致。将 RUN_LIVE=True，并在 .env 中配置 LLM_PROVIDER、LLM_API_KEY 和 TAVILY_API_KEY，便可获取一个新的在线问题并运行智能体。该路径会发出真实请求，结果不可复现。
RUN_LIVE = False
PINNED_TRACE = "01_react_reasoning_20260615T191047Z_04eb6e7c603d.json"

LLM_PROVIDER = ""  # 留空则读取 .env；选择“mock”会使用合成测试样例
MAX_STEPS = 6

# %% [markdown]
# <a id="the-llm-provider-protocol"></a>
#
# ## 语言模型提供方协议
#
# 本章的每本笔记本都通过同一份 `LLMClient` **协议**访问语言模型。协议仅规定提供方类必须实现的两个方法签名，无须继承共同的基类，调用方也接触不到任何厂商专属 SDK。
#
# - `complete(messages) → str` 返回回复文本。
# - `complete_with_usage(messages) → (str, TokenUsage)` 同时返回文本、提示词元数和生成词元数，从而能够计量一次运行的成本。
#
# 只设置两个方法是刻意保留的最低要求。流式传输、原生工具调用、思考预算等额外功能在不同厂商之间各异，一旦智能体依赖它们，就无法再直接迁移。
#
# 下方单元发送一道算术题。答案本身无关紧要，目的是在循环开始花钱发送正式提示前，确认客户端能够构造、密钥被接受，并能收到回复。回放路径不会创建客户端，所见回复来自存档记录。

# %% [markdown]
# **可选依赖**（用于真实语言模型与网络搜索；本章的离线回放无须安装）：
#
# ```bash
# uv pip install anthropic openai httpx        # cloud providers
# # Ollama (free, local) - install from https://ollama.com, then:
# #   ollama serve && ollama pull qwen3:8b
# ```
#
# <!-- ml4t-zh-fence:b827ef1947d01eb0 -->
# **代码注释（中文对照）**
#
# - 第 1 行：适用于云端模型服务商。
# - 第 2 行：Ollama 可免费在本地运行。从 https://ollama.com 安装后执行下一行。
# - 第 3 行：启动 Ollama 服务并下载 qwen3:8b 模型；完整命令见原行。
# <!-- /ml4t-zh-fence -->
#
# 接着在仓库根目录的 `.env` 中指定提供方。先运行 `cp .env.example .env` 复制配置样例。配置下列提供方、凭据和可选模型信息，**不要另设基础 URL**：
#
# - `LLM_PROVIDER`：`deepseek` | `openrouter` | `openai` | `anthropic` | `google` | `ollama` | `mock`。
# - `LLM_API_KEY`：所选提供方的密钥。
# - `LLM_MODEL`：*可选*；留空使用提供方默认模型。
# - `TAVILY_API_KEY`：网络搜索密钥（[tavily.com](https://tavily.com)）。
#
# 在线模式自动加载 `.env`。缺少在线凭据时会明确报错。只有在运行已标明为合成数据的测试样例时才选择 `mock`。运行 `uv run python check_env.py`，可确认将使用哪个模型。

# %%
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    provider_name = llm.model_name
    response = llm.complete(
        [ChatMessage(role="user", content="What is 2 + 2? Reply with just the number.")]
    )
else:
    # 回放：重新加载固定轨迹。提供方名称和预热请求的回复均来自已保存的运行记录，不创建在线客户端。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    llm = None
    provider_name = pinned_run.provider
    response = pinned_run.params.get("warmup_response", "")

print(f"Mode:     {'LIVE' if RUN_LIVE else 'REPLAY (pinned trace)'}")
print(f"Provider: {provider_name}")
print(f"Response: {response[:200]}")

# %% [markdown]
# <a id="the-forecasting-question"></a>
#
# ## 预测问题
#
# 智能体处理的是一个**预测市场**问题：如果某个已说明的事件在指定日期前发生，合约便支付收益，因此合约价格反映市场认为事件会发生的概率。Polymarket 公开发布这类问题。在评估语言模型的预测能力时，选用尚未结算的问题很重要。如果训练数据里已经有答案，测试衡量的是记忆能力；对于这里所说的开放问题，训练数据中没有现成的问题与答案，要给出有根据的判断就得另行查找证据。
#
# 回放时，问题来自已保存的运行记录。在线模式下，`get_live_question` 调用 Polymarket API；若调用失败，则退回到固定演示问题，因此这一取题步骤在没有网络时也能继续。

# %%
question = get_live_question() if RUN_LIVE else pinned_run.question_obj()
print(f"Question: {question.question}")
if question.resolution_date:
    print(f"Resolves: {question.resolution_date}")
if question.current_market_price is not None:
    print(f"Market:   {question.current_market_price:.0%}")
if question.resolved_outcome is not None:
    print(f"Outcome:  {'YES' if question.resolved_outcome == 1.0 else 'NO'}")
else:
    # 显示文字：状态：开放（尚未结算）
    print("Status:   OPEN (unresolved)")

# %% [markdown]
# <a id="building-the-react-agent"></a>
#
# ## 构建 ReAct 智能体
#
# ReAct 模式在循环中交替进行**推理**（决定要做什么）与**行动**（调用工具）。本例的两项主要动作是：
#
# - `{"action": "search", "query": "..."}`：搜索网络，收集证据。
# - `{"action": "forecast", "p_yes": 0.XX, "rationale": "..."}`：提交一个预测概率。
#
# 下文完整列出提示词，因为告诉模型什么，与调用模型的循环同样是程序的一部分。AIA Forecaster（Alur 等，2025）也采用同样的两种主要动作模式，本章后续会逐步重构该系统。
#
# 下方英文系统提示要求模型充当多智能体预测系统中的一名预测员：需要时通过网络或新闻搜索获取证据，随后就二元问题给出概率。它必须严格遵循动作模式，只输出有效 JSON。除非上下文已明确提供，否则不得浏览预测市场价格。理由中必须引用一项保留来源的网址或标题；证据不足时应弃权。

# %%
SYSTEM_PROMPT = """\
You are a forecasting agent in a multi-agent forecasting system.

Your job:
1) Gather evidence by issuing web/news search queries when needed.
2) Then produce a binary probability forecast for the question.

You must follow the action schema exactly and output valid JSON only.
You must not browse prediction market prices unless they are explicitly provided."""
SYSTEM_PROMPT += (
    "\nCite a retained source URL or title in the rationale. Abstain if evidence is insufficient."
)

# %% [markdown]
# <a id="step-prompt"></a>
#
# ### 逐步提示词
#
# 每一步的提示给出问题、可选市场背景和允许的动作模式，要求智能体每次只输出一个 JSON 动作。若有市场隐含概率，提示会将它作为单独一项提供。只有缺少某个具体事实时才应搜索，不得把已执行的查询换个说法再搜；一旦掌握基础发生率和当前信号，就应预测。若需要更多信息，返回带查询的搜索动作；若能预测，返回“是”的概率及基于证据和基础发生率的简短理由；若证据仍不足，返回弃权及原因。上述动作三选一。


# %%
def build_step_prompt(q: ForecastQuestion, market_price: float | None = None) -> str:
    # 中文说明
    # 用问题及其上下文填充逐步提示词。
    """Format the step prompt with question context."""
    prompt = f"QUESTION:\n{q.question}\n\n"
    if q.description:
        prompt += f"MARKET CONTEXT:\n{q.description}\n\n"
    if market_price is not None:
        prompt += f"MARKET IMPLIED PROBABILITY (p_yes):\n{market_price}\n\n"
    prompt += (
        "SEARCH BUDGET: search only when a specific fact is missing; do not "
        "reformulate a query you already ran. Once you have a base rate and the "
        "current signal, forecast.\n\n"
        "NEXT ACTION SCHEMA (output JSON only):\n"
        'If you need more info:\n{"action":"search","query":"..."}\n'
        "If you are ready to forecast:\n"
        '{"action":"forecast","p_yes":0.XX,"rationale":"short explanation '
        'grounded in evidence and base rates"}\n\n'
        'If evidence is insufficient: {"action":"abstain","rationale":"why"}\n'
        "Pick exactly one action."
    )
    return prompt


# %% [markdown]
# <a id="session-setup"></a>
#
# ### 初始化会话
#
# 每次会话以三项状态开始。**截止日期**界定搜索工具可返回哪一天以前的文档，以免智能体在回顾历史预测问题时读到答案。工具执行器持有搜索客户端，是循环访问外部世界的唯一途径。消息列表初始包含系统提示与第一步提示，每一轮增加两条：模型说了什么，以及工具返回了什么。


# %%
def _init_react_session(
    question: ForecastQuestion,
    search_client,
    market_price: float | None,
) -> tuple[date | None, ToolExecutor, list[ChatMessage]]:
    # 中文说明
    # 为 ReAct 运行构建截止日期、工具执行器与初始消息。
    """Build the cutoff date, tool executor, and initial messages for a ReAct run."""
    cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None
    executor = ToolExecutor(search=search_client)
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=build_step_prompt(question, market_price)),
    ]
    return cutoff, executor, messages


# %% [markdown]
# <a id="the-react-loop"></a>
#
# ### ReAct 循环
#
# 每次迭代先由语言模型决定下一步是搜索还是预测，再执行动作并把观测反馈给模型。当智能体发出 `forecast` 动作或达到步数限制时，循环结束。`p_yes` 必须是 [0, 1] 内的有限数值，且理由必须指出保留下来的证据。无效或缺少支持的输出会被驳回。预算用完也可以弃权，并非一定要输出概率。若还有一次最终综合机会，英文提示会明确告知：不能再搜，请引用已有证据给出预测，或选择弃权。


# %%
def run_react_agent(
    llm,
    search_client,
    question: ForecastQuestion,
    max_steps: int = 5,
    market_price: float | None = None,
) -> tuple[float | None, str, list[AgentTrace], TokenUsage]:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    cutoff, executor, messages = _init_react_session(question, search_client, market_price)
    traces, sources = [], []
    total_tokens = TokenUsage()
    reason = "Budget exhausted without a supported forecast"
    for step in range(max_steps + 1):
        synthesis_only = step == max_steps
        if synthesis_only:
            if not sources:
                break
            messages.append(
                ChatMessage(
                    role="user",
                    content="No more searches. Cite retained evidence and forecast, or abstain.",
                )
            )
        try:
            raw, usage = llm.complete_with_usage(messages, json_mode=True)
        except Exception as exc:
            reason = f"Model call failed ({type(exc).__name__})"
            traces.append(AgentTrace(step=step, action="provider_error", llm_raw=reason))
            break
        total_tokens += usage
        messages.append(ChatMessage(role="assistant", content=raw))
        try:
            action = json.loads(raw)
            if not isinstance(action, dict):
                raise ValueError("Action must be an object")
        except (ValueError, TypeError):
            action = {}
        kind = action.get("action", "invalid")
        if kind == "search" and not synthesis_only:
            query = action.get("query", "")
            results = executor.execute_search(query, max_results=5, cutoff_date=cutoff)
            sources.extend(results)
            traces.append(
                AgentTrace(step=step, action="search", query=query, results=results, llm_raw=raw)
            )
            messages.append(ChatMessage(role="tool", content=format_search_results(results)))
            # 显示文字：第 `{step}` 步：搜索 → `{len(results)}` 条符合条件的结果
            print(f"Step {step}: search -> {len(results)} eligible results")
            continue
        traces.append(AgentTrace(step=step, action=str(kind), llm_raw=raw))
        if kind == "abstain":
            reason = str(action.get("rationale") or "Insufficient evidence")
            break
        try:
            if kind != "forecast":
                raise ValueError("Invalid action or exhausted search budget")
            if isinstance(action["p_yes"], bool):
                raise ValueError("Probability must be a number, not a boolean")
            probability = float(action["p_yes"])
            validate_probabilities([probability])
            rationale = action.get("rationale")
            if not isinstance(rationale, str) or not any(
                (s.url and s.url in rationale) or (s.title and s.title in rationale)
                for s in sources
            ):
                raise ValueError("Forecast needs a rationale identifying retained evidence")
        except (KeyError, TypeError, ValueError) as exc:
            reason = str(exc)
            messages.append(ChatMessage(role="tool", content=reason))
            continue
        return probability, rationale, traces, total_tokens
    return None, reason, traces, total_tokens


# %% [markdown]
# <a id="running-the-agent"></a>
#
# ## 运行智能体
#
# 智能体每一轮都要选择，是再次搜索，还是提交概率。下面按每轮一行显示保存的会话。
#
# 默认回放中没有产生预测。模型一再查找能证明 2026 年利率路径已经确定的证据，却同时找到支持两方观点的报道，最后耗尽全部轮数。这是智能体在预算约束下常见的失败方式，也解释了 `run_react_agent` 为什么显式返回没有答案的值，而不是某个概率：如果调用方把该值误当预测，就会在智能体实际没有表态时，将一次看似明确的五五开判断记入记录。文末的模拟运行会走另一条分支并提交预测。

# %%
if RUN_LIVE:
    search_client = create_search_client()
    search_name = type(search_client).__name__
    # 封装客户端，将每条提示与回复完整收入运行轨迹。
    tracer = trace_llm(llm, label="react_agent")
    print(f"Search: {search_name}\n")
    print(f"Question: {question.question}\n")
    p_yes, rationale, traces, tokens = run_react_agent(
        tracer, search_client, question, max_steps=MAX_STEPS
    )
else:
    # 回放：恢复固定存档中的智能体记录，并重建 run_react_agent 在在线运行时输出的逐步日志。
    artifact = pinned_run.agent_artifacts()[0]
    p_yes, rationale, traces, tokens = (
        artifact.p_yes,
        artifact.rationale,
        artifact.traces,
        artifact.token_usage,
    )
    if not any(t.action == "forecast" for t in traces):
        p_yes = None
        rationale = "No forecast action in this capture; the saved 0.5 is a legacy sentinel"
    search_name = pinned_run.params.get("search_client", "replay (pinned trace)")
    print(f"Search: {search_name}\n")
    print(f"Question: {question.question}\n")
    for t in traces:
        if t.action == "search":
            # 显示文字：第 `{t.step}` 步：搜索“`{t.query}`” → `{len(t.results)}` 条结果
            print(f'  Step {t.step}: search("{t.query}") → {len(t.results)} results')
        elif t.action == "forecast":
            # 显示文字：第 `{t.step}` 步：预测 → p_yes=`{p_yes:.2f}`
            print(f"  Step {t.step}: forecast → p_yes={p_yes:.2f}")

# %%
# 显示文字：--- 预测 ---
print("--- Forecast ---" if p_yes is not None else "--- Abstention ---")
# 显示文字：“是”的概率 p(YES) = `{p_yes}`
print(f"p(YES) = {p_yes}")
print(f"Rationale: {rationale}")
print(f"Tokens: {tokens.total_tokens:,}")

# %% [markdown]
# <a id="inspecting-the-execution-trace"></a>
#
# ## 检查执行轨迹
#
# 每一步都保存为一条 `AgentTrace`。这对**可审计性**很重要：在生产中，需要知道发出了哪些查询、取回哪些结果，以及语言模型如何走到最终预测。

# %%
# 显示文字：总步数：`{len(traces)}`
print(f"Total steps: {len(traces)}")
# 显示文字：词元用量：`{tokens.total_tokens:,}` 个词元
print(f"Token usage: {tokens.total_tokens:,} tokens\n")

for t in traces:
    if t.action == "search":
        # 显示文字：第 `{t.step}` 步 [搜索] 查询：“`{t.query}`”
        print(f'Step {t.step} [SEARCH] query="{t.query}"')
        for r in t.results[:3]:
            print(f"  → {r.title[:70]}")
    elif t.action == "forecast":
        data = json.loads(t.llm_raw) if t.llm_raw else {}
        # 显示文字：第 `{t.step}` 步 [预测] p_yes=`{data.get('p_yes', '?')}`
        print(f"Step {t.step} [FORECAST] p_yes={data.get('p_yes', '?')}")
    print()

# %% [markdown]
# <a id="persisting-the-run"></a>
#
# ## 保存运行记录
#
# 一次在线运行依赖三样明天可能就会改变的东西：当时仍未结算的市场问题、搜索 API 当天返回的文档，以及特定模型版本。将问题、智能体的步骤和完整的提示—回复对话写入 `forecast_traces/` 下的一个 JSON 文件，就能固定这三者。`RUN_LIVE = False` 读取的正是这个文件。因此无论读者配置了哪个模型或搜索后端，前面输出的会话都相同，几个月后仍可重新检查当时的运行。

# %%
if RUN_LIVE:
    artifact = AgentForecastArtifact(
        agent_id="react_agent",
        p_yes=p_yes,
        rationale=rationale,
        traces=traces,
        token_usage=tokens,
        status="accepted" if p_yes is not None else "abstained",
        failure_reason=rationale if p_yes is None else None,
        execution_mode="synthetic" if "mock" in llm.model_name else "live",
        search_queries_made=sum(1 for t in traces if t.action == "search"),
        sources_consulted=sum(len(t.results) for t in traces),
    )
    run = RunTrace.capture(
        notebook="01_react_reasoning",
        provider=provider_name,
        question=question,
        params={
            "max_steps": MAX_STEPS,
            "warmup_response": response,
            "search_client": search_name,
        },
        agents=[artifact],
        llm_calls=tracer.calls,
        notes="ReAct agent on a live prediction-market question.",
    )
    trace_path = run.save()
    # 显示文字：已保存 `{len(run.llm_calls)}` 次模型调用（`{run.total_tokens():,}` 个词元）→ `{trace_path.name}`
    print(
        f"Saved {len(run.llm_calls)} model calls ({run.total_tokens():,} tokens) → {trace_path.name}"
    )
else:
    # 显示文字：从 `{PINNED_TRACE}` 回放了 `{len(pinned_run.llm_calls)}` 次模型调用（`{pinned_run.total_tokens():,}` 个词元）
    print(
        f"Replayed {len(pinned_run.llm_calls)} model calls "
        f"({pinned_run.total_tokens():,} tokens) from {PINNED_TRACE}"
    )

# %% [markdown]
# <a id="swapping-the-backend"></a>
#
# ## 更换后端
#
# `run_react_agent` 中没有指定提供方名称，它只在传入的对象上调用 `complete_with_usage`。因此，任何符合双方法协议的类都可替换进来，包括这里的 `MockLLMClient`、本地 Ollama 模型或商业 API。下方单元对返回预设回复的模拟客户端运行同一循环。它只给三轮而非五轮，因为模拟客户端只搜索一次便提交预测。
#
# 在线模式中，`create_llm_client("")` 会选择第一个已配置密钥的提供方；从环境读取的 `LLM_PROVIDER` 可以覆盖该选择。因此，持续集成运行无须修改笔记本即可强制使用确定性的模拟回复：
#
# ```bash
# LLM_PROVIDER=mock uv run python 24_autonomous_agents/01_react_reasoning.py
# ```
#
# 只有 `RUN_LIVE = True` 时这个变量才生效；回放路径根本不会构造客户端。

# %% [markdown]
# 六月采集的存档保留了真实搜索与模型消息。它早于新的验收检查，因此应查看理由与来源，不能假设存档中的结果已经通过验证。当前循环会拒绝格式错误或证据不足的概率，且只在已保留证据时允许最后一次综合。智能体也可以弃权。有引用能让读者检查证据是否支持结论，但不能自动保证结论正确。
#
# 下方模拟示例明确是使用合成数据检验控制流程，并非评估模型性能。

# %%
mock_llm = MockLLMClient()
mock_search = create_search_client("mock")

p_mock, _, mock_traces, mock_tokens = run_react_agent(mock_llm, mock_search, question, max_steps=3)

# 显示文字：模拟提供方：`{mock_llm.model_name}`
print(f"Mock provider: {mock_llm.model_name}")
# 显示文字：模拟运行步数：`{len(mock_traces)}`
print(f"Mock steps: {len(mock_traces)}")
# 显示文字：模拟运行词元数：`{mock_tokens.total_tokens:,}`
print(f"Mock tokens: {mock_tokens.total_tokens:,}")
# 显示文字：合成示例中“是”的概率：`{p_mock}`
print(f"Synthetic p(YES): {p_mock}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **一个接口，可以更换后端。**只调用 `complete_with_usage` 的智能体，不改代码就能在免费本地模型和商业 API 之间迁移。应针对协议编写循环，避免依赖特定厂商的 SDK。
# 2. **小型动作空间便于审计循环。**只有两种主要动作时，每一轮要么产生可以重新执行的查询，要么产生可以评分的概率。增加动作也会增加运行出错的方式，而现有记录未必足以解释它们。
# 3. **把模型输出当作未经验证的输入。**按声明的模式解析，格式有误就退回纠正，不能直接传给工具。
# 4. **预算用尽要返回可区分的值。**若成功和失败都返回概率，调用方无法区分判断与超时。应当返回调用方必须分支处理的值，并在类型或运行记录中明确表达。
# 5. **记录完整对话。**提示、回复和工具结果存放在同一文件中，市场结算、模型退役之后，运行才仍可复现。
#
# **当前实现的已知局限。**循环将每条消息保留在上下文窗口中，长会话最终会超出窗口，现阶段没有摘要或淘汰机制。搜索结果不带发布日期，因此无法证明一次运行完全排除了事后信息。这里只运行一个智能体、得到一个样本，无法据此衡量概率的离散程度。此外，这里没有给预测打分。要判断智能体好坏，必须查看它过去给出的概率与最终结果如何对应，为此需要已经结算的问题以及适当的评分规则。
#
# **下一步**：[`02_tool_contracts`](02_tool_contracts.ipynb) 为搜索工具加入有类型的契约、发布日期过滤器与来源策略。
