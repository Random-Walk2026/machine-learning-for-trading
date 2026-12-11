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
# # 大语言模型提供方与 ReAct 循环
#
# **Docker 镜像**：`ml4t`
#
# **预测智能体**通过以下方式回答问题：自行决定要查什么，阅读返回的结果，最后给出一个数值作为预测。前面各章的模型采用另一种程序结构，它们接收准备好的特征矩阵，再据此生成预测。本笔记本构建一个最小可用版本：智能体在循环中交替判断还需要什么信息，并采取行动获取这些信息。可以替换底层语言模型，无须修改循环。
#
# **学习目标**：
#
# - 通过仅含两个方法的统一接口调用五种语言模型后端中的任意一种，使同一套智能体代码既能使用免费的本地模型，也能调用商业 API。
# - 编写交替进行推理和工具调用的循环（**ReAct** 模式），在给出预测或达到设定的步数上限时停止。
# - 在执行动作前，按已声明的动作模式校验模型回复，并将格式错误的回复退回给模型纠正。
# - 阅读保存的运行记录，查看智能体发起了哪些搜索、搜索返回了什么，以及循环如何处理每个结果。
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
# 智能体要回答的是一个**预测市场**问题。对应的合约约定，如果指定事件在截止日期当天或之前发生，合约便支付收益，因此合约价格反映了市场对事件发生概率的判断。Polymarket 公开发布这类问题。用尚未揭晓结果的问题来评估语言模型的预测能力，有一个重要原因：如果训练数据里已经有了答案，测到的就是模型回忆答案的能力。对于训练数据中从未出现、结果仍未揭晓的问题，模型要作出判断，就得去查找证据。
#
# 回放时，笔记本从保存的运行记录中读取问题，无须联网也能运行。在线运行时，`get_live_question` 调用 Polymarket API。如果调用失败，就改用一个固定的演示问题，笔记本仍有问题可用。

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
# ReAct 模式在循环中交替进行**推理**（思考该做什么）与**行动**（调用工具）。本例中的智能体只有两项动作：
#
# - `{"action": "search", "query": "..."}`：上网搜索证据。
# - `{"action": "forecast", "p_yes": 0.XX, "rationale": "..."}`：给出预测概率。
#
# 下文完整列出提示词，没有将其隐藏在辅助函数中，因为给模型的指令与调用模型的循环同样是程序的一部分。AIA Forecaster（Alur 等，2025）采用的也是这套仅含两项动作的模式。本章后续将重构该系统。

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
# 逐步提示词给出问题、可选的市场背景以及动作模式。智能体每一步都必须输出恰好一个 JSON 动作。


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
# 会话开始时有三项状态。**截止日期**限定了搜索工具可以返回哪些文档：最晚可以返回截止日期当天发布的文档，以免智能体在针对历史问题作预测时提前读到答案。工具执行器持有搜索客户端，是循环访问外部世界的唯一途径。消息列表起初包含系统提示词和第一步的提示词，随后每轮增加两条消息，分别记录模型的回复和工具返回的结果。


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
# 每次迭代时，大语言模型先决定搜索还是预测，随后我们执行该动作，并将观测结果反馈给模型。当智能体发出 `forecast` 动作或达到步数上限时，循环结束。`p_yes` 必须是 [0, 1] 内的有限数值，预测理由必须指出所依据的已保留证据。无效或缺乏证据支持的输出会被拒绝。预算耗尽时，智能体可以弃权，无须给出概率。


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
# 一次在线运行依赖三项明天就无法原样取得的条件：一个仍未结算的市场问题、搜索 API 当天返回的文档，以及某个特定版本的模型。将问题、智能体的各个步骤和完整的提示与回复写入 `forecast_traces/` 下的同一个 JSON 文件，就能把这三者固定下来。`RUN_LIVE = False` 读取的正是这个文件。因此，无论读者配置了哪家模型服务提供方或哪个搜索后端，看到的都是上面同一份会话记录，几个月后也能重新审查这次运行。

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
# 1. **一个接口可对接任意后端。** 只调用 `complete_with_usage` 的智能体，无须修改代码就能在免费本地模型与商业 API 之间切换。应按照协议编写循环，避免依赖某家厂商的 SDK。
# 2. **动作空间小，循环才易于审计。** 只有两种动作时，每一轮要么产生可以重新执行的查询，要么给出可以评分的概率。增加动作也会增加运行出错而记录无法解释的情形。
# 3. **模型输出是不可信输入。** 按声明的模式解析输出，将格式错误的回复退回纠正，避免将其传给工具。
# 4. **预算耗尽时须返回可区分的值。** 如果循环无论成功还是失败都返回概率，调用方就无法区分预测判断与超时。应返回一个调用方必须分支处理的值，并在类型或记录中明确说明。
# 5. **记录完整对话，包括最终答案。** 将提示、回复和工具结果保存在同一文件中，才能在市场停止交易、模型退役后复现这次运行。
#
# **当前实现的已知局限。** 循环将每条消息都保留在上下文窗口中，长会话最终会超出窗口容量，也没有生成摘要或移除旧消息的机制。搜索结果缺少发布日期，因此无法证明运行排除了事后信息。这里只有一个智能体和一个样本，无法据此衡量概率估计的离散程度。此外，预测并未得到评分。评价智能体要看它过去给出的概率与最终结果如何对应，这需要已有定局的问题，以及能使如实报告概率获得最优期望得分的适当评分规则（proper scoring rule）。
#
# **下一步**：[`02_tool_contracts`](02_tool_contracts.ipynb) 为搜索工具加入带类型的契约、发布日期过滤器和来源策略。
