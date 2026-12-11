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
# <a id="the-research-agent"></a>
#
# # 研究智能体
#
# **Docker 镜像**：`ml4t`
#
# 前三本笔记本分别构建了模型客户端、带截止日与来源策略的搜索工具，以及可对状态执行检查的记录结构。本节将它们组合成一个对象：输入问题，返回概率，并附上产生这一结果的全部记录。本章后续笔记本都以它为基本单元。
#
# **学习目标**
#
# - 将模型客户端、搜索工具和轮数预算组装成一个能从头到尾回答问题的智能体。
# - 解析和验证模型回复，包括包在代码围栏里、带前缀或结构错误的回复；有问题时要求纠正，使运行能够继续。
# - 用代码从预测中推导置信度、倾向、证据类别和主要发现，统一所有智能体元数据的生成方法。
# - 区分已提交概率和已用尽轮数的智能体，汇总平均时排除后者。
# - 读取保存的记录，无须调用 API 即可复现数月前作出的预测。
#
# **书中位置**：第 24 章第 24.6 节（设计预测流程核心的研究智能体）。
#
# **预备知识**：[`01_react_reasoning`](01_react_reasoning.ipynb)（模型提供方）、[`02_tool_contracts`](02_tool_contracts.ipynb)（工具）、[`03_state_and_memory`](03_state_and_memory.ipynb)（状态与质量检查）。

# %%
# 中文说明
# 研究智能体：结合 ReAct 循环与详细输出提取。
"""The Research Agent - ReAct loop with rich output extraction."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
import re
from datetime import date

import polars as pl
from agent_fixtures import get_chapter_contested_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    merge_calls,
    show_agent_timeline,
    trace_llm,
)
from agent_pipeline import validate_probabilities
from agent_providers import ChatMessage, LLMClient, TokenUsage, create_llm_client
from agent_schemas import (
    AgentForecastArtifact,
    AgentTrace,
    EvidenceQuality,
    ForecastQuestion,
    SearchResult,
    Sentiment,
)
from agent_tools import (
    MockSearchClient,
    SearchClient,
    ToolExecutor,
    create_search_client,
    eligible_results,
    format_search_results,
)

# %% tags=["parameters"]
# RUN_LIVE=False (the default) replays the pinned 2026-06-09 trace named below:
# 笔记本重新加载已保存的运行记录，不发出 API 调用，因此智能体输出稳定且与章节一致。将 RUN_LIVE=True 并提供 API 密钥，可在线预测当前问题，这条路径会产生不同的数值。
RUN_LIVE = False
PINNED_TRACE = "04_research_agent_20260609T141730Z_b694ab4d0453.json"

LLM_PROVIDER = ""  # 留空则读取 .env；选择“mock”会使用合成测试样例
MAX_STEPS = 5
MAX_SEARCH_RESULTS = 5

# %% [markdown]
# <a id="prompt-templates"></a>
#
# ## 提示模板
#
# 系统提示确定智能体的角色及两项硬约束：输出有效 JSON，不得自行查找预测市场给出的价格。第二项关系到评估质量。若让智能体读取用于衡量其表现的市场价格，它只须照抄即可得高分。因此除了将限制写进提示，下文还会对照保存的提示检查，而不盲信模型遵守。
#
# 下方英文系统提示让模型充当多智能体系统中的预测员，需要时搜索网络或新闻，收集证据后对二元问题给出概率。它必须严格遵循动作结构，仅输出有效 JSON；除非提示已提供市场价格，否则不能查阅。预测理由须引用保留下来的来源网址或标题。证据不足时，返回弃权动作，并在理由中写明尚缺什么。

# %%
AGENT_SYSTEM_PROMPT = """\
You are a forecasting agent in a multi-agent forecasting system.

Your job:
1) Gather evidence by issuing web/news search queries when needed.
2) Then produce a binary probability forecast for the question.

You must follow the action schema exactly and output valid JSON only.
You must not browse prediction market prices unless they are explicitly provided.
Cite a retained source URL or title in your rationale. If evidence is insufficient,
return {"action":"abstain","rationale":"what is missing"}."""

# %% [markdown]
# <a id="step-prompt"></a>
#
# ### 逐步提示词
#
# 提示包括问题、可选的市场背景和动作结构。智能体每一步必须恰好输出一个 JSON 动作。如果已有市场隐含概率，会单独列出。给定步数预算时，英文提示要求只在明确缺少某个具体事实时搜索，不得改写已执行的查询重复搜索；拿到基础发生率与当前信号后就应预测。需要更多资料时返回带查询的搜索动作，准备完成时则返回“是”的概率及基于证据和基础发生率的简短解释，每次只选一种动作。


# %%
def build_step_prompt(
    question: ForecastQuestion,
    market_price: float | None = None,
    max_steps: int | None = None,
) -> str:
    # 中文说明
    # 用问题上下文填充逐步提示。
    #
    # 给定 ``max_steps`` 时，智能体会获知搜索预算，并被提醒证据充分时及时作出预测。搜索有成本，知道预算有助于减少对同一查询的反复改写，转而提交预测。
    """Format the step prompt with question context.

    When ``max_steps`` is given, the agent is told its search budget and is
    nudged to commit once it has enough evidence - searching is not free, and an
    agent that knows its budget stops reformulating the same query and forecasts.
    """
    prompt = f"QUESTION:\n{question.question}\n\n"
    if question.description:
        prompt += f"MARKET CONTEXT:\n{question.description}\n\n"
    if market_price is not None:
        prompt += f"MARKET IMPLIED PROBABILITY (p_yes):\n{market_price}\n\n"
    if max_steps is not None:
        prompt += (
            f"SEARCH BUDGET: you have at most {max_steps} steps. Search only when a "
            "specific, named fact is missing - do not reformulate a query you already "
            "ran. As soon as you have a base rate and the current signal, forecast.\n\n"
        )
    prompt += (
        "NEXT ACTION SCHEMA (output JSON only):\n"
        'If you need more info:\n{"action":"search","query":"..."}\n'
        "If you are ready to forecast:\n"
        '{"action":"forecast","p_yes":0.XX,"rationale":"short explanation '
        'grounded in evidence and base rates"}\n\n'
        "Pick exactly one action."
    )
    return prompt


# %% [markdown]
# <a id="json-parsing"></a>
#
# ## 解析 JSON
#
# 语言模型有时会用 Markdown 代码块包住 JSON，或者在后面附加其他文字。稳健的解析先尝试 `json.loads`，失败时再提取第一个 `{...}` 块。


# %%
def parse_json(raw: str) -> dict:
    # 中文说明
    # 解析语言模型输出中的 JSON，必要时回退到花括号提取。
    """Parse JSON from LLM output with fallback bracket extraction."""
    raw = raw.strip()
    try:
        parsed = json.loads(raw)
        return (
            parsed
            if isinstance(parsed, dict)
            else {"action": "invalid", "error": "Expected JSON object"}
        )
    except json.JSONDecodeError:
        pass

    # 移除 Markdown 代码围栏
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        return (
            parsed
            if isinstance(parsed, dict)
            else {"action": "invalid", "error": "Expected JSON object"}
        )
    except json.JSONDecodeError:
        pass

    # 提取第一个 {...} 块
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            return (
                parsed
                if isinstance(parsed, dict)
                else {"action": "invalid", "error": "Expected JSON object"}
            )
        except json.JSONDecodeError:
            pass

    return {"action": "invalid", "error": "JSON parse failure"}


# %% [markdown]
# <a id="rich-output-extraction"></a>
#
# ## 提取详细输出
#
# 智能体完成预测后，进一步从语言模型的原始输出中提取元数据，给 `AgentForecastArtifact` 补充置信度、倾向、主要发现、不确定性与证据质量。

# %% [markdown]
# <a id="confidence-extraction"></a>
#
# ### 提取置信度
#
# 若预测 JSON 包含 `confidence` 字段，直接采用其值，并截断至 $[0, 1]$。否则根据概率偏离中性的程度推算置信度：$\text{confidence} = 2 \cdot |p_{\text{yes}} - 0.5|$。


# %%
def extract_confidence(action: dict) -> float:
    # 中文说明
    # 从动作字典提取置信度，若没有则依据概率推算。
    """Extract confidence from action dict or infer from probability."""
    if "confidence" in action:
        try:
            return max(0.0, min(1.0, float(action["confidence"])))
        except (TypeError, ValueError):
            pass
    p = float(action.get("p_yes", 0.5))
    return round(abs(p - 0.5) * 2, 3)


# %% [markdown]
# <a id="parsing-and-validating-the-models-reply"></a>
#
# ## 解析并验证模型回复
#
# 要求模型输出 JSON 时，它多数时候会照做。其余情况下，它可能用 Markdown 围栏包住对象，在前面加一句解释，也可能返回格式正确却不属于动作的内容。这些都是日常情况，不应把它们当成使程序崩溃的异常；遇到它们就中止的智能体无法无人值守运行。
#
# `parse_json` 接受恰好一个 JSON 对象，无论外面有无围栏，其他情况转成明确的解析失败动作。`validate_action` 再对照两种文档化模式检查对象：搜索需要非空字符串查询；预测需要有限的数值 `p_yes` 和字符串形式的理由，概率在被使用前限制到 $[0, 1]$。任一项验证失败都会消耗一轮，回复会退还模型纠正。
#
# 这两个函数取自 `agent_research.py`，没有在此另行定义，因为本章所有智能体都应该以同样方式拒绝相同结构的错误。如果各笔记本的解析器不同，解析造成的差异就容易被误读为判断差异。


# %% [markdown]
# <a id="derived-fields"></a>
#
# ## 派生字段
#
# 模型返回概率与理由；记录中的其他内容均由下方函数从这两项计算。将推导逻辑写入代码，可以统一所有智能体元数据的产生方式，使智能体可比较。这也意味着每个字段的质量取决于它的具体定义，其中几项有意使用粗略的规则。因此，输出时会明确标记为启发式指标。

# %% [markdown]
# <a id="confidence"></a>
#
# ### 置信度
#
# 如果模型自行提供 `confidence` 字段，就直接使用并截断至 $[0, 1]$。否则将置信度定义为概率离五五开的距离，即 $\text{confidence} = 2\,\lvert p_{\text{yes}} - \tfrac{1}{2} \rvert$。等概率时为零，任一方向完全确定时为一。
#
# 这个数描述概率位于什么位置，无法说明其证据有多充分。一个智能体读了四十份文档后判断正反确实相当，会得到零；什么都没读、直接猜五五开的智能体也会得到零。该数值计算便宜，而且对每个智能体含义相同，这正是它的用途。真正能回答概率是否可信的问题，是校准：那些被报为七成概率的事件，最后是否约有七成发生。[`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) 将实现相应计算并用合成输入演示。真实测量需要在问题揭晓前已经记录、又能对照实际结果的一组预测，本章的存档不具备这样的评估数据。


# %% [markdown]
# <a id="sentiment-extraction"></a>
#
# ### 提取倾向
#
# 将 $p_{\text{yes}}$ 机械映射到五级倾向量表。


# %%
def extract_sentiment(p_yes: float) -> Sentiment:
    # 中文说明
    # 由预测概率推导倾向。
    """Infer sentiment from probability."""
    if p_yes > 0.8:
        return Sentiment.STRONGLY_BULLISH
    if p_yes > 0.6:
        return Sentiment.BULLISH
    if p_yes > 0.4:
        return Sentiment.NEUTRAL
    if p_yes > 0.2:
        return Sentiment.BEARISH
    return Sentiment.STRONGLY_BEARISH


# %% [markdown]
# <a id="key-findings"></a>
#
# ### 主要发现
#
# 要求模型给简短理由时，它通常会枚举依据，但排版由模型决定：有时每行一条，前面加连字符或数字；有时在同一句中写成 `(1) ... (2) ...`。函数支持两者，优先提取行首列表项，找不到时才识别行内序号。至少要有两个标记，避免把正常行文中的一个括号数字误认作列表。
#
# 若理由没有枚举，就不返回条目。这是忠实的结果：该字段记录的是模型选择如何呈现理由，不能据此判断它究竟有几个理由。
#
# 最后一个行内条目需要特别处理，因为最后一个序号后的文字会自然延续到模型接下来写的内容，必须在本条句末截断。确定句界时需区分句号和缩写中的点。例如 *U.S. inflation remains elevated*（美国通胀仍处于高位）是完整的一句。若逢点即断，就只会返回 `U.S`。此处只在句点前一个字母不是大写、且下一词以大写字母开头时，才把该处视为条目结束。


# %%
def extract_key_findings(rationale: str) -> list[str]:
    # 中文说明
    # 从预测理由中提取项目符号和编号列表项。
    """Extract bullet points and numbered items from rationale."""
    findings = []
    for line in rationale.split("\n"):
        line = line.strip()
        if re.match(r"^[-•*]\s+", line):
            findings.append(re.sub(r"^[-•*]\s+", "", line).strip())
        elif re.match(r"^\d+[.)]\s+", line):
            findings.append(re.sub(r"^\d+[.)]\s+", "", line).strip())
    return findings[:10]


# %% [markdown]
# <a id="uncertainty-extraction"></a>
#
# ### 提取不确定性表述
#
# 识别理由中带有不确定性措辞的句子。


# %%
def extract_uncertainties(rationale: str) -> list[str]:
    # 中文说明
    # 识别提到不确定性的句子。
    """Identify sentences mentioning uncertainty."""
    uncertainty_words = {
        "uncertain",
        "unclear",
        "unknown",
        "risk",
        "caveat",
        "however",
        "but",
        "although",
    }
    sentences = re.split(r"[.!?]+", rationale)
    return [
        s.strip() for s in sentences if s.strip() and any(w in s.lower() for w in uncertainty_words)
    ][:5]


# %% [markdown]
# <a id="evidence-quality-assessment"></a>
#
# ### 评估证据质量
#
# 这里的数量启发式指标只看查询和结果计数，不验证来源的可信度、相互独立性或历史时点可得性。


# %%
def assess_evidence_quality(sources_consulted: int, queries_made: int) -> EvidenceQuality:
    # 中文说明
    # 依据搜索指标评估证据质量。
    """Assess evidence quality from search metrics."""
    if sources_consulted >= 10 and queries_made >= 3:
        return EvidenceQuality.HIGH
    if sources_consulted >= 5 or queries_made >= 2:
        return EvidenceQuality.MEDIUM
    return EvidenceQuality.LOW


# %% [markdown]
# <a id="react-step-handlers"></a>
#
# ## ReAct 单步处理函数
#
# ReAct 循环的每一步处理三类动作中的一类：搜索、预测或无法识别的动作。将每个分支提取成小型独立函数，可让智能体类专注于迭代和组装结果。


# %%
# 检查返回来源，包括上下文中已提供的来源。


# %% [markdown]
# <a id="the-researchagent-class"></a>
#
# ## ResearchAgent 类
#
# 智能体持有语言模型、搜索执行器和迭代预算。其 `run()` 方法运行 ReAct 循环，把各步分派给上面的处理函数，再返回包含累积元数据的 `AgentForecastArtifact`。同一个类直接复用于笔记本 06（多智能体）和 08（完整流程）。
#
# 搜索预算用尽后，如已有可用来源，最终综合提示要求只使用保留的证据，引用其网址或标题后预测，证据不足则弃权，而且禁止继续搜索。若搜索没有合格材料，工具消息会报告缺少可用证据，并附搜索状态及结果预览。


# %%
class ResearchAgent:
    # 中文说明
    # 使用 ReAct、生成可关联到证据的概率预测的研究智能体。
    #
    # 实现与 AIA Forecaster 研究智能体相同的循环：先搜索证据，再预测并输出丰富的元数据。
    """ReAct research agent producing evidence-linked probability forecasts.

    Implements the same loop as the AIA Forecaster's research agent:
    search for evidence, then forecast with rich metadata.
    """

    def __init__(
        self,
        llm: LLMClient,
        search: SearchClient | None = None,
        agent_id: str = "agent_0",
        max_steps: int = 6,
        max_search_results: int = 5,
    ) -> None:
        self.llm = llm
        self.executor = ToolExecutor(search=search)
        self.agent_id = agent_id
        self.max_steps = max_steps
        self.max_search_results = max_search_results

    def run(
        self,
        question: ForecastQuestion,
        market_price: float | None = None,
        evidence: list[SearchResult] | None = None,
    ) -> AgentForecastArtifact:
        # 中文说明
        # 在预算内开展研究；保留证据不足的尝试，并记为弃权。
        """Research within the budget; retain unsupported attempts as abstentions."""
        if self.max_steps < 1 or self.max_search_results < 1:
            raise ValueError("Research budgets must be positive")
        cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None
        messages = [
            ChatMessage(role="system", content=AGENT_SYSTEM_PROMPT),
            ChatMessage(
                role="user", content=build_step_prompt(question, market_price, self.max_steps)
            ),
        ]
        traces: list[AgentTrace] = []
        sources = eligible_results(evidence or [], cutoff)
        if sources:
            traces.append(AgentTrace(step=0, action="supplied_evidence", results=sources))
            messages.append(ChatMessage(role="user", content=format_search_results(sources)))
        total_tokens = TokenUsage()
        queries_made = 0
        p_yes = None
        rationale = ""
        raw_action = {}
        reason = "Budget exhausted without a supported forecast"
        status = "abstained"

        for step in range(1, self.max_steps + 2):
            synthesis_only = step > self.max_steps
            if synthesis_only:
                if not sources:
                    break
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "Search budget exhausted. Use only the retained evidence to forecast, "
                            "citing its URL or title. If it is insufficient, abstain. No further search."
                        ),
                    )
                )
            try:
                response, usage = self.llm.complete_with_usage(messages, json_mode=True)
            except Exception as exc:
                reason = f"Model call failed ({type(exc).__name__})"
                status = "failed"
                traces.append(AgentTrace(step=step, action="provider_error", llm_raw=reason))
                break
            total_tokens = total_tokens + usage
            messages.append(ChatMessage(role="assistant", content=response))
            action = parse_json(response)
            action_type = action.get("action", "invalid")
            if action_type == "search" and not synthesis_only:
                query = action.get("query", "")
                results = self.executor.execute_search(query, self.max_search_results, cutoff)
                log = self.executor.execution_log[-1]
                queries_made += int(log.status in {"success", "error"})
                sources.extend(results)
                traces.append(
                    AgentTrace(
                        step=step, action="search", query=query, results=results, llm_raw=response
                    )
                )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=(
                            format_search_results(results)
                            if results
                            else f"No eligible evidence. Search status: {log.status}. {log.result_preview}"
                        ),
                    )
                )
                continue
            traces.append(AgentTrace(step=step, action=str(action_type), llm_raw=response))
            if action_type == "abstain":
                reason = str(action.get("rationale") or "Model reported insufficient evidence")
                break
            if action_type == "forecast":
                try:
                    if isinstance(action["p_yes"], bool):
                        raise ValueError("Probability must be a number, not a boolean")
                    candidate = float(action["p_yes"])
                    validate_probabilities([candidate])
                except (KeyError, TypeError, ValueError):
                    reason = "Invalid probability; forecast rejected"
                else:
                    explanation = action.get("rationale")
                    if not sources:
                        reason = "No eligible evidence; forecast rejected"
                    elif not isinstance(explanation, str) or not explanation.strip():
                        reason = "Missing rationale; forecast rejected"
                    elif not any(
                        (r.url and r.url in explanation) or (r.title and r.title in explanation)
                        for r in sources
                    ):
                        reason = "Rationale must identify a retained source URL or title"
                    else:
                        p_yes, rationale, raw_action = candidate, explanation, action
                        status = "accepted"
                        break
            else:
                reason = "Invalid action or search requested after the budget was exhausted"
            messages.append(ChatMessage(role="tool", content=reason))

        return AgentForecastArtifact(
            agent_id=self.agent_id,
            p_yes=p_yes,
            rationale=rationale,
            traces=traces,
            status=status,
            failure_reason=None if status == "accepted" else reason,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            execution_mode=(
                "synthetic"
                if isinstance(self.executor.search, MockSearchClient)
                or any(
                    label in getattr(self.llm, "model_name", "").lower()
                    for label in ("mock", "synthetic")
                )
                else "live"
            ),
            confidence=extract_confidence(raw_action) if p_yes is not None else 0.0,
            sentiment=extract_sentiment(p_yes) if p_yes is not None else Sentiment.NEUTRAL,
            key_findings=extract_key_findings(rationale),
            evidence_quality=assess_evidence_quality(len(sources), queries_made),
            uncertainties=extract_uncertainties(rationale),
            token_usage=total_tokens,
            search_queries_made=queries_made,
            sources_consulted=len(sources),
        )


# %% [markdown]
# <a id="running-the-research-agent"></a>
#
# ## 运行研究智能体
#
# 使用的问题来自 `agent_fixtures.py` 中的 `CHAPTER_CONTESTED_QUESTION`：*“美联储会在 2026 年加息吗？”*这里的“有争议”有具体含义：同一个智能体运行两次便得出相反结论。因此本章凡是讨论意见分歧，都使用此题。[`07_adversarial_debate`](07_adversarial_debate.ipynb) 让智能体围绕它辩论，[`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) 则对它运行完整流程。[`06_multi_agent_research`](06_multi_agent_research.ipynb) 使用配套的 `CHAPTER_CLEAR_QUESTION`，智能体对后者看法一致，因而可以对照。
#
# 默认情况下，笔记本回放固定的存档，不调用外部服务。下方单元报告的提供方、搜索工具和采集日期均来自所读取的记录。将 `RUN_LIVE = True` 并配置 `ANTHROPIC_API_KEY`、`TAVILY_API_KEY`，会改为预测一个当下的问题，不能复现下方的数值。

# %%
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()

    # 用 TracingLLMClient 封装客户端，将所有提示和原始回复收入笔记本末尾持久保存的运行轨迹。
    tracer_0 = trace_llm(llm, label="agent_0")
    agent = ResearchAgent(
        llm=tracer_0,
        search=search,
        agent_id="agent_0",
        max_steps=MAX_STEPS,
        max_search_results=MAX_SEARCH_RESULTS,
    )

    question = get_chapter_contested_question()
    provider_name = llm.model_name
    search_name = type(search).__name__
    artifact = agent.run(question)
else:
    # 回放：重新加载固定轨迹，恢复其中保存的两个智能体。第一个是此处检查的单智能体预测，第二个用于后面的双智能体预览。显示单元直接读取这些原始记录。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    question = pinned_run.question_obj()
    provider_name = pinned_run.provider
    search_name = "replay (pinned trace)"
    replayed_artifacts = pinned_run.agent_artifacts()
    artifact = replayed_artifacts[0]

print(f"Mode: {'LIVE' if RUN_LIVE else 'REPLAY (pinned 2026-06-09 trace)'}")
print(f"Provider: {provider_name}")
print(f"Search: {search_name}")
print(f"Question: {question.question}\n")

# %% [markdown]
# <a id="inspecting-the-forecast-artifact"></a>
#
# ## 检查预测记录
#
# 一个对象保存本次运行产生的全部内容。前三个字段是模型实际提交的判断，其余字段由上文的提取函数推算。打印时标为启发式指标，以免读者把派生类别当成实测值。

# %%
# 显示文字：=== 预测 ===
print("=== Forecast ===")
print(f"Agent:       {artifact.agent_id}")
print(f"Status:      {artifact.status}")
# 显示文字：“是”的概率：`{artifact.p_yes}`
print(f"p(YES):      {artifact.p_yes}")
if artifact.failure_reason:
    print(f"Reason:      {artifact.failure_reason}")
# 显示文字：置信度：`{artifact.confidence:.2f}`
print(f"Confidence:  {artifact.confidence:.2f}")
print(f"Sentiment:   {artifact.sentiment.value}")
print(f"Evidence:    {artifact.evidence_quality.value}")
print(f"Queries:     {artifact.search_queries_made}")
print(f"Sources:     {artifact.sources_consulted}")
print(f"Tokens:      {artifact.token_usage.total_tokens:,}")

# %%
print(f"\nRationale:\n{artifact.rationale[:400]}")

# %%
if artifact.key_findings:
    # 显示文字：主要发现：
    print("\nKey Findings:")
    for f in artifact.key_findings:
        print(f"  • {f}")

if artifact.uncertainties:
    print("\nUncertainties:")
    for u in artifact.uncertainties:
        print(f"  • {u}")

# %% [markdown]
# <a id="execution-trace"></a>
#
# ## 执行轨迹
#
# 轨迹保存每条搜索查询及其结果。`agent_observability` 中的 `show_agent_timeline` 按顺序展示整个运行过程：每条查询、返回的文档（标题、日期、URL 和摘要片段），以及概率预测与未经截断的完整理由。这套逐智能体的可观测视图将在后续多智能体笔记本中重复使用。

# %%
print(show_agent_timeline(artifact))

# %% [markdown]
# <a id="tool-execution-audit"></a>
#
# ## 工具执行审计
#
# 上方时间线根据智能体自身轨迹整理，反映模型对运行的记录。`ToolExecutor` 则独立记录实际收到的工具调用请求。在线运行时日志包含逐次调用的 `duration_ms`；固定存档未保存实际耗时，因为一台机器测到的持续时间无法在另一台机器复现。回放时改为依据已存轨迹重建查询、状态和结果数。
#
# 这里用表格而非对齐文本展示同样三个字段，方便直接排序、过滤和连接，无须另行解析字符串。

# %%
if RUN_LIVE:
    audit_df = (
        pl.DataFrame(
            [
                {
                    "query": entry.args.get("query", "?"),
                    "status": entry.status,
                    "duration_ms": round(entry.duration_ms, 1),
                }
                for entry in agent.executor.execution_log
            ]
        )
        if agent.executor.execution_log
        else pl.DataFrame({"query": [], "status": [], "duration_ms": []})
    )
else:
    # 回放：根据保存的智能体轨迹重建搜索审计记录。
    search_steps = [t for t in artifact.traces if t.action == "search"]
    audit_df = (
        pl.DataFrame(
            [
                {
                    "query": t.query or "?",
                    "status": "ok",
                    "results": len(t.results),
                }
                for t in search_steps
            ]
        )
        if search_steps
        else pl.DataFrame({"query": [], "status": [], "results": []})
    )
audit_df

# %% [markdown]
# 新鲜度检查通过，一致性检查则报告没有可执行的截止日约束，这说明的是问题本身的特性。`CHAPTER_CONTESTED_QUESTION` 的 `cutoff_date=""`，因为存档时该问题尚未结算：它问的是 2026 年剩余时间，当天可获得的文档不可能包含最终答案，无须按日期剔除。因此该检查无事可做正是正确结果。`agent_fixtures.py` 中已结算的问题均有截止日，这时检查才会真正发挥约束作用；读到截止日后的信息会使预测结果失真。
#
# 覆盖性检查是另一回事。它的失败更多说明适配器的局限：上面的每项证据均标为 `search_results`，因为轨迹记录的是智能体搜索了什么，没有记录它当时如何判断每个结果的证据类型。覆盖规则要求 `base_rate` 类型，却没有找到。无论智能体的研究做得多好，这样重建的记录里都不可能找到该类型。若解读为“智能体没有考虑基础发生率”，就是把重建方法的局限误判为运行的实质发现。
#
# 这从另一方向印证了 [`03_state_and_memory`](03_state_and_memory.ipynb) 的论点：证据类型是收集时的判断，事后按轨迹重建的记录无法恢复它。若要用覆盖性检查约束智能体，就需要让它边运行边写入状态，每收到一项结果就分类，不能指望最后从日志反推出分类。

# %% [markdown]
# <a id="agent-summary-format"></a>
#
# ## 智能体摘要格式
#
# 多个智能体并行运行时，需要将它们的预测汇总给监督者和辩论阶段使用。下方就是后续流程使用的格式：列出智能体、事件为真的概率、状态、置信度与理由，随后附最多三条主要发现，以及各项来源的标题、网址和摘录。


# %%
def format_agent_summary(a: AgentForecastArtifact) -> str:
    # 中文说明
    # 将智能体的预测记录整理为监督者与辩论提示所需的摘要。
    """Format an agent artifact as a summary for supervisor/debate prompts."""
    lines = [
        f"Agent: {a.agent_id}",
        f"Probability (p_yes): {a.p_yes}",
        f"Status: {a.status}",
        f"Confidence: {a.confidence:.2f}",
        f"Rationale: {a.rationale}",
    ]
    if a.key_findings:
        lines.append("Key findings:")
        for f in a.key_findings[:3]:
            lines.append(f"  - {f}")
    for trace in a.traces:
        for source in trace.results:
            lines.append(f"Source: {source.title} | {source.url}")
            lines.append(f"Excerpt: {(source.snippet or '')[:400]}")
    return "\n".join(lines)


# %%
print(format_agent_summary(artifact))

# %% [markdown]
# <a id="two-agents-one-question"></a>
#
# ## 两个智能体，同一个问题
#
# 给相同的类换一个 ID，便得到第二个样本。除此之外没有区别：问题、提示、搜索工具和模型都相同。即便如此，下面的两个概率仍然不同，本章后续内容便从这一观察出发。差异来自搜索返回的文档，还是模型本身的抽样，在此无法识别；[`06_multi_agent_research`](06_multi_agent_research.ipynb) 同样无法单独识别。后者的做法是运行足够多个副本，让分散程度值得观察。

# %%
if RUN_LIVE:
    tracer_1 = trace_llm(llm, label="agent_1")
    agent_b = ResearchAgent(llm=tracer_1, search=search, agent_id="agent_1", max_steps=MAX_STEPS)
    artifact_b = agent_b.run(question)
else:
    # 回放：固定轨迹中保存的第二个智能体就是此处预览的这次运行。
    artifact_b = replayed_artifacts[1]

for a in [artifact, artifact_b]:
    print(f"{a.agent_id}: status={a.status}, p_yes={a.p_yes}")
if artifact.p_yes is not None and artifact_b.p_yes is not None:
    print(f"Difference: {abs(artifact.p_yes - artifact_b.p_yes):.2f}")

# %% [markdown]
# **解读**：存档中的智能体搜索了不同材料，对证据的权衡也不同。概率差异可能来自检索、采样、提示和模型偏差。仅凭这两次运行无法分离这些影响，也无法证明它们拥有独立信息。笔记本 06 与 07 在其他问题上研究集成和辩论；要评估任一做法是否改善预测，还需要已有实际结果且彼此可比的一组运行。

# %% [markdown]
# <a id="persisting-the-run-trace"></a>
#
# ## 持久保存运行轨迹
#
# 预测记录保存结构化判断，包裹在各智能体外层的 `TracingLLMClient` 保存原始对话。`RunTrace.capture` 将问题、两个智能体的预测记录以及每条提示与回复打包成一条 JSON 记录，放在 `forecast_traces/` 下。笔记本 06–08 的多智能体示例使用同一可审计格式。用 `RunTrace.load` 重新加载后，可以精确回放智能体当时看到和说过什么，这正是上方默认 `RUN_LIVE = False` 路径所做的事。在线运行在此写入新轨迹；默认回放只报告已加载的固定记录，保留原有文件。

# %%
if RUN_LIVE:
    run = RunTrace.capture(
        notebook="04_research_agent",
        provider=provider_name,
        question=question,
        params={"max_steps": MAX_STEPS, "max_search_results": MAX_SEARCH_RESULTS},
        agents=[artifact, artifact_b],
        notes="Single research agent plus a two-agent preview on the contested question.",
        llm_calls=merge_calls(tracer_0, tracer_1),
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
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **ResearchAgent** 将 ReAct 循环与详细字段提取结合，每次预测都附有置信度、倾向、证据质量与不确定性。
# 2. **结构化记录**：`AgentForecastArtifact` 捕获完整运行，包括概率、推理说明、轨迹和词元用量。
# 3. **稳健解析**：JSON 提取能处理 Markdown 代码块和格式错误的模型输出。
# 4. **可复用**：本类是多智能体研究（笔记本 06）、辩论（07）以及完整流程（08）的基础组件。
# 5. **词元跟踪**：每次语言模型调用都计量用量，供成本分析。
#
# **下一步**：[`aggregation`](05_aggregation_math.ipynb) 介绍合并多个概率估计的数学基础，包括 Neyman 极端化和加权聚合。
#
# **书中位置**：第 24.6 节讨论智能体设计模式，包括复杂度与预测校准之间的取舍。

# %% [markdown]
# <a id="failure-test-a-probability-without-evidence"></a>
#
# ### 失败测试：没有证据却提交概率
#
# 脚本化模型会故意在尚未获得证据时预测，给出的“是”概率为 0.9，理由是“没有查阅任何来源”。实际研究循环必须记录这次尝试并弃权。测试不涉及在线模型，也没有虚构任何业绩结果。


# %%
class UnsupportedForecastFixture:
    model_name = "synthetic-failure-fixture"

    def complete_with_usage(self, messages, **kwargs):
        return '{"action":"forecast","p_yes":0.9,"rationale":"No sources consulted"}', TokenUsage()


unsupported = ResearchAgent(UnsupportedForecastFixture(), max_steps=1).run(
    ForecastQuestion("Deliberately unsupported teaching forecast")
)
assert unsupported.status == "abstained" and unsupported.p_yes is None
print(unsupported.status, unsupported.failure_reason)

# %% [markdown]
# <a id="fresh-verification-of-the-current-loop"></a>
#
# ## 用新采集的记录验证当前循环
#
# 这份 2026 年 10 月 2 日的记录对当时尚未揭晓的 10 月 FOMC 问题进行了真实的 Sonnet 4.6 与 Tavily 调用。可以将其保留的证据与模型输入输出，同上面的六月原始记录并列检查。预测没有结果评分；被接受意味着概率有效、理由齐备，并且引用了合格证据。

# %%
verified_run = RunTrace.load(TRACES_DIR / "verified_research_20261002T193656Z_f169a52a0918.json")
print(verified_run.question_obj().question)
# 显示文字：状态：`{verified_run.status}`；概率：`{verified_run.final_probability}`
print(f"Status: {verified_run.status}; p={verified_run.final_probability}")
# 显示文字：模型调用次数：`{len(verified_run.llm_calls)}`；词元用量：`{verified_run.total_tokens():,}`
print(f"Model calls: {len(verified_run.llm_calls)}; tokens: {verified_run.total_tokens():,}")
print(verified_run.agent_artifacts()[0].rationale)
print(show_agent_timeline(verified_run.agent_artifacts()[0]))
