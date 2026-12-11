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
# <a id="full-forecasting-pipeline"></a>
#
# # 完整预测流程
#
# **Docker 镜像**：`ml4t`
#
# 前四本笔记本各构建一个部件，本节将它们依次运行：先由研究智能体小组取证和预测，再聚合概率，让正反双方围绕聚合结果展开辩论，最后由监督者阅读各智能体的结果，针对分歧补充搜索，再决定是否覆盖原预测。这就是 **AIA Forecaster** 架构。将四个阶段组合起来的价值，在于预测有误时能逐段追查，不能仅凭阶段更复杂就断言预测更好。
#
# 采集时，两道问题均未揭晓。流程可以产生概率，但不能评分，因此也不能证明后面某个阶段比前一个阶段做得更好。如何对照已知结局评分见 [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb)。
#
# **学习目标**
#
# - 构建监督者，识别小组的分歧、针对分歧进行搜索，再返回自己的概率。
# - 依据监督者自报的置信度限制其影响，使它能够调整集成结果，并且在替换原判断时有明确规则可循。
# - 将四个阶段组合成一个类，将其设置集中声明。
# - 按阶段阅读概率的变化路径，看出哪个阶段改变了答案。
# - 以之后评分流程可读取的形式保存运行记录。
#
# **书中位置**：第 24 章第 24.7 节（多智能体预测系统）与第 24.9 节（准备投入生产）。
#
# **预备知识**：[`04_research_agent`](04_research_agent.ipynb)、[`05_aggregation_math`](05_aggregation_math.ipynb)、[`06_multi_agent_research`](06_multi_agent_research.ipynb)、[`07_adversarial_debate`](07_adversarial_debate.ipynb)。

# %%
# 中文说明
# 完整预测流程：从研究智能体经辩论到监督者的端到端实现。
"""Full Forecasting Pipeline - agent-debate-supervisor end-to-end."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import math
import re
import time
from datetime import date

import polars as pl
from agent_fixtures import get_chapter_clear_question, get_chapter_contested_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    show_agents,
    show_debate_transcript,
    show_supervisor,
    trace_llm,
)
from agent_pipeline import logodds_extremize, validate_probabilities
from agent_providers import ChatMessage, TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary, parse_json
from agent_schemas import (
    AgentForecastArtifact,
    AggregationResult,
    DebateArtifact,
    DebateRound,
    ForecastQuestion,
    ForecastResult,
    SearchResult,
    SupervisorArtifact,
)
from agent_tools import (
    SearchClient,
    ToolExecutor,
    create_search_client,
)

# %% tags=["parameters"]
# 默认回放包括当前实现的一份新存档和六月的两次原始运行。每次都保留问题、证据及模型输入输出，回放期间不调用 API。设 RUN_LIVE=True 可通过已配置的提供方启动新运行。
RUN_LIVE = False
PINNED_TRACES = [
    "verified_pipeline_20261002T193817Z_e82b1cdb9bbb.json",  # 当前实现
    "08_forecasting_pipeline_20260609T141954Z_ef5bca7b95bd.json",  # 衰退问题（意见一致）
    "08_forecasting_pipeline_20260609T142158Z_24e083e7fe54.json",  # 加息问题（存在争议）
]

LLM_PROVIDER = ""  # 留空则读取 .env；选择“mock”会使用合成测试样例
N_AGENTS = 3
DEBATE_ROUNDS = 3
MAX_STEPS = 5
MAX_SEARCH_RESULTS = 5

# %% [markdown]
# 最终判断提示接收原始问题、研究智能体小组的结果，以及限量提供的补充证据。它要求给出一个概率、一个置信度标签和判断理由。

# %%
SUPERVISOR_DISAGREEMENTS_PROMPT = """\
You are the SUPERVISOR agent.

You receive M agent forecasts and rationales for the same question.
Your job is NOT to average them directly.

Step 1: Identify key disagreements, ambiguities, missing base rates, or claims that should be fact-checked.
Step 2: Propose up to {max_queries} clarifying search queries that would resolve these disagreements.

Output JSON only with:
{{"disagreements": ["..."], "queries": ["..."]}}

AGENT INPUTS:
{agent_summaries}"""

SUPERVISOR_FINALIZE_PROMPT = """\
You are the SUPERVISOR agent.

Given:
1) The original question
2) The set of agent forecasts and rationales
3) Additional evidence from your follow-up searches

You must output:
1) Updated forecast p_yes in [0,1]
2) Confidence in whether your update direction is correct: "high" | "medium" | "low"
3) A short rationale citing a source URL from the supplied evidence

Output JSON only:
{{"p_yes": 0.0, "confidence": "high", "rationale": "..."}}

QUESTION:
{question}

AGENT INPUTS:
{agent_summaries}

SUPERVISOR SEARCH EVIDENCE:
{supervisor_evidence}"""


# %% [markdown]
# <a id="supervisor-phase-helpers"></a>
#
# ## 监督者三个阶段的辅助函数
#
# 监督者的三个阶段（识别、搜索、定稿）自然适合拆成独立函数。类只负责持有语言模型与搜索客户端，并将它们传递给这些函数。


# %%
def _supervisor_identify_disagreements(
    llm,
    agent_summaries: str,
    max_queries: int,
    artifact: SupervisorArtifact,
) -> tuple[list[str], list[str], TokenUsage]:
    # 中文说明
    # 第 1 阶段：调用语言模型，要求列出分歧及澄清用的查询。
    """Phase 1: LLM call asking for disagreements and clarifying queries."""
    prompt = SUPERVISOR_DISAGREEMENTS_PROMPT.format(
        max_queries=max_queries, agent_summaries=agent_summaries
    )
    raw, tokens = llm.complete_with_usage(
        [ChatMessage(role="user", content=prompt)], json_mode=True
    )
    artifact.token_usage = artifact.token_usage + tokens
    parsed = parse_json(raw)
    disagreements = [str(x) for x in parsed.get("disagreements", [])][:20]
    queries = [str(x) for x in parsed.get("queries", [])][:max_queries]
    return disagreements, queries, tokens


def _supervisor_run_searches(
    search,
    queries: list[str],
    max_search_results: int,
    cutoff_date: date | None,
) -> dict[str, list[SearchResult]]:
    # 中文说明
    # 第 2 阶段：通过 ToolExecutor 执行澄清查询。
    """Phase 2: execute the clarifying-search queries via ToolExecutor."""
    if search is None:
        return {}
    executor = ToolExecutor(search=search)
    return {
        q: executor.execute_search(q, max_results=max_search_results, cutoff_date=cutoff_date)
        for q in queries
    }


def _format_supervisor_evidence(sr: dict[str, list[SearchResult]]) -> str:
    # 中文说明
    # 将搜索结果字典整理成监督者最终提示中的证据区块。
    """Render the search-result dict into the supervisor-finalize prompt's evidence block."""
    lines: list[str] = []
    for q, results in sr.items():
        lines.append(f"QUERY: {q}")
        for i, r in enumerate(results, start=1):
            lines.append(f"{i}. {r.title}")
            if r.url:
                lines.append(f"   URL: {r.url}")
            if r.snippet:
                lines.append(f"   {r.snippet}")
            if r.published:
                lines.append(f"   Published: {r.published}")
        lines.append("")
    return "\n".join(lines) if lines else "No additional search evidence."


def _supervisor_finalize(
    llm,
    question: str,
    agent_summaries: str,
    search_results: dict[str, list[SearchResult]],
    artifact: SupervisorArtifact,
) -> tuple[float | None, str | None, str | None, TokenUsage]:
    # 中文说明
    # 第 3 阶段：调用语言模型，要求返回最终的 p_yes、置信度与理由。
    """Phase 3: LLM call asking for final p_yes / confidence / rationale."""
    evidence_text = _format_supervisor_evidence(search_results)
    prompt = SUPERVISOR_FINALIZE_PROMPT.format(
        question=question,
        agent_summaries=agent_summaries,
        supervisor_evidence=evidence_text,
    )
    raw, tokens = llm.complete_with_usage(
        [ChatMessage(role="user", content=prompt)], json_mode=True
    )
    artifact.token_usage = artifact.token_usage + tokens
    parsed = parse_json(raw)
    confidence = str(parsed.get("confidence", "")).lower()
    rationale = parsed.get("rationale")
    try:
        if isinstance(parsed["p_yes"], bool):
            raise ValueError("Probability must be a number, not a boolean")
        p_yes = float(parsed["p_yes"])
        validate_probabilities([p_yes])
        references = re.findall(r"https?://[^\s|]+", agent_summaries + "\n" + evidence_text)
        if not isinstance(rationale, str) or not any(
            ref.rstrip(".,)") in rationale for ref in references
        ):
            raise ValueError("Supervisor must cite retained evidence")
        if confidence not in ("high", "medium", "low"):
            raise ValueError("Invalid confidence")
    except (KeyError, TypeError, ValueError):
        return None, "low", "Supervisor output rejected; retain the ensemble", tokens
    return p_yes, confidence, rationale, tokens


# %% [markdown]
# <a id="the-supervisoragent-class"></a>
#
# ## SupervisorAgent 类
#
# 三个阶段依次为：（1）识别分歧，（2）运行澄清性搜索，（3）依据证据给出最终判断。监督者只有在自报置信度为“高”时才能覆盖集成结果，默认保留小组原先的多样意见。


# %%
class SupervisorAgent:
    # 中文说明
    # 通过补充检索澄清分歧、协调智能体小组判断的监督者。
    """Supervisor that reconciles agent ensemble via clarifying searches."""

    def __init__(
        self,
        llm,
        search: SearchClient | None = None,
        max_queries: int = 3,
        max_search_results: int = 5,
    ) -> None:
        self.llm = llm
        self.search = search
        self.max_queries = max_queries
        self.max_search_results = max_search_results
        self.token_usage = TokenUsage()

    def run(
        self,
        question: str,
        agent_summaries: str,
        cutoff_date: date | None = None,
    ) -> SupervisorArtifact:
        # 中文说明
        # 运行监督者协调过程，返回 SupervisorArtifact。
        """Run supervisor reconciliation. Returns SupervisorArtifact."""
        self.token_usage = TokenUsage()
        self.artifact = SupervisorArtifact()
        disagreements, queries, t1 = _supervisor_identify_disagreements(
            self.llm, agent_summaries, self.max_queries, self.artifact
        )
        self.token_usage = self.token_usage + t1
        self.artifact.token_usage = self.token_usage
        self.artifact.disagreements = disagreements
        self.artifact.queries = queries

        search_results = _supervisor_run_searches(
            self.search, queries, self.max_search_results, cutoff_date
        )

        self.artifact.search_results = search_results

        p_yes, confidence, rationale, t2 = _supervisor_finalize(
            self.llm, question, agent_summaries, search_results, self.artifact
        )
        self.token_usage = self.token_usage + t2

        self.artifact.p_yes = p_yes
        self.artifact.confidence = confidence
        self.artifact.rationale = rationale
        self.artifact.token_usage = self.token_usage
        return self.artifact


# %% [markdown]
# <a id="debate-prompts-bull-from-nb07"></a>
#
# ## 辩论提示：正方（取自笔记本 07）
#
# 为使本笔记本可独立用于教学，这里有意重复笔记本 07 的提示。在生产环境中，这些提示会放在共享配置模块中。

# %%
BULL_PROMPT_TEMPLATE = """\
You are the BULL debater in a structured forecasting debate.

Your role is to argue for a HIGHER probability of YES for the question below.
You must present the strongest possible case for YES, backed by evidence.

QUESTION:
{question}

AGENT SUMMARIES:
{agent_summaries}

CURRENT AGGREGATE PROBABILITY: {aggregate_p_yes}

{bear_section}

Output JSON only:
{{"argument": "Your strongest case for a higher probability of YES", "p_yes": 0.XX, "key_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]}}"""


# %% [markdown]
# <a id="debate-prompts-bear-from-nb07"></a>
#
# ## 辩论提示：反方（取自笔记本 07）

# %%
BEAR_PROMPT_TEMPLATE = """\
You are the BEAR debater in a structured forecasting debate.

Your role is to argue for a LOWER probability of YES for the question below.
You must present the strongest possible case for NO (or lower probability), backed by evidence.

QUESTION:
{question}

AGENT SUMMARIES:
{agent_summaries}

CURRENT AGGREGATE PROBABILITY: {aggregate_p_yes}

BULL'S ARGUMENT:
{bull_argument}
Bull's probability: {bull_probability}

You must directly address the Bull's points and explain why the probability should be lower.

Output JSON only:
{{"argument": "Your strongest case for a lower probability of YES", "p_yes": 0.XX, "key_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]}}"""


# %% [markdown]
# <a id="pipeline-helpers"></a>
#
# ## 流程辅助函数
#
# 运行研究智能体时不以市场价格为锚点，随后可选择围绕它们保留下来的证据展开辩论。接着应用监督者的高置信度覆盖规则，最后对对数赔率进行固定缩放。这里采用的辩论共识规则是我们为示例选定的，本例没有证明它能改善预测表现。


# %%
def _run_research_agents(
    llm,
    search,
    question: ForecastQuestion,
    n_agents: int,
    max_steps: int,
) -> list[AgentForecastArtifact]:
    # 中文说明
    # 第 1 阶段：运行 N 个配置相同的 ResearchAgent，收集各自的预测记录。
    """Phase 1: run N identical ResearchAgents and collect their artifacts."""
    artifacts: list[AgentForecastArtifact] = []
    for i in range(n_agents):
        agent = ResearchAgent(llm=llm, search=search, agent_id=f"agent_{i}", max_steps=max_steps)
        artifacts.append(agent.run(question, market_price=None))
    return artifacts


def _run_pipeline_debate(
    llm,
    question: str,
    agent_summaries: str,
    aggregate_p_yes: float,
    debate_rounds: int,
    consensus_threshold: float,
    artifact: DebateArtifact | None = None,
) -> DebateArtifact:
    # 中文说明
    # 第 3 阶段：围绕辩论前的聚合概率运行多轮正反辩论。
    """Phase 3: run bull/bear debate rounds against the pre-debate aggregate."""
    artifact = artifact if artifact is not None else DebateArtifact()
    rounds = artifact.rounds
    bear_argument: str | None = None
    bear_probability: float | None = None

    for round_num in range(1, debate_rounds + 1):
        bear_section = ""
        if bear_argument is not None:
            bear_section = (
                f"BEAR'S PREVIOUS ARGUMENT:\n{bear_argument}\n"
                f"Bear's probability: {bear_probability:.4f}\n\n"
                "You must directly address the Bear's points."
            )
        bull_prompt = BULL_PROMPT_TEMPLATE.format(
            question=question,
            agent_summaries=agent_summaries,
            aggregate_p_yes=f"{aggregate_p_yes:.4f}",
            bear_section=bear_section,
        )
        bull_raw, bull_tokens = llm.complete_with_usage(
            [ChatMessage(role="user", content=bull_prompt)], json_mode=True
        )
        artifact.token_usage = artifact.token_usage + bull_tokens
        bull_parsed = parse_json(bull_raw)
        bull_argument = bull_parsed.get("argument", "")
        if isinstance(bull_parsed["p_yes"], bool):
            raise ValueError("Probability must be a number, not a boolean")
        bull_p = float(bull_parsed["p_yes"])
        validate_probabilities([bull_p])
        bull_evidence = [str(e) for e in bull_parsed.get("key_evidence", [])]

        bear_prompt = BEAR_PROMPT_TEMPLATE.format(
            question=question,
            agent_summaries=agent_summaries,
            aggregate_p_yes=f"{aggregate_p_yes:.4f}",
            bull_argument=bull_argument,
            bull_probability=f"{bull_p:.4f}",
        )
        bear_raw, bear_tokens = llm.complete_with_usage(
            [ChatMessage(role="user", content=bear_prompt)], json_mode=True
        )
        artifact.token_usage = artifact.token_usage + bear_tokens
        bear_parsed = parse_json(bear_raw)
        bear_argument = bear_parsed.get("argument", "")
        if isinstance(bear_parsed["p_yes"], bool):
            raise ValueError("Probability must be a number, not a boolean")
        bear_probability = float(bear_parsed["p_yes"])
        validate_probabilities([bear_probability])
        bear_evidence = [str(e) for e in bear_parsed.get("key_evidence", [])]

        consensus = abs(bull_p - bear_probability) < consensus_threshold
        rounds.append(
            DebateRound(
                round_number=round_num,
                bull_argument=bull_argument,
                bull_probability=bull_p,
                bear_argument=bear_argument,
                bear_probability=bear_probability,
                consensus_reached=consensus,
                bull_key_evidence=bull_evidence,
                bear_key_evidence=bear_evidence,
            )
        )
        artifact.bull_final_probability = bull_p
        artifact.bear_final_probability = bear_probability
        artifact.consensus_reached = consensus
        artifact.early_termination = consensus and len(rounds) < debate_rounds
        if consensus:
            break

    return artifact


def _blend_final_probability(
    post_debate: float,
    supervisor_artifact: SupervisorArtifact,
) -> tuple[float, float]:
    # 中文说明
    # 第 4 阶段至最终结果：由置信度控制监督者是否覆盖。返回 (final_p, final_confidence)。
    """Phase 4 → final: confidence-gated supervisor override. Returns (final_p, final_confidence)."""
    final_p = post_debate
    final_confidence = 0.5
    if supervisor_artifact.p_yes is not None and supervisor_artifact.confidence == "high":
        final_p = supervisor_artifact.p_yes
        final_confidence = 0.8
    validate_probabilities([final_p])
    # 论文采用的固定统计修正，系数并非在此拟合。
    return logodds_extremize(final_p, math.sqrt(3)), final_confidence


# %% [markdown]
# <a id="the-aiaforecaster-class"></a>
#
# ## AIAForecaster 类
#
# 核心步骤可以直接依次读出：研究、求均值、可选辩论、监督者、固定缩放。弃权保留在运行记录中，但不计入均值。如果所有研究员都弃权，就没有最终概率。示例按顺序运行各研究员，应用本身也支持并行执行。


# %%
class AIAForecaster:
    # 中文说明
    # 完整的 AIA Forecaster 流程：智能体 → 聚合 → 辩论 → 监督者。
    """Complete AIA Forecaster pipeline: agents → aggregate → debate → supervisor."""

    def __init__(
        self,
        llm,
        search: SearchClient | None = None,
        n_agents: int = 3,
        max_steps: int = 5,
        debate_rounds: int = 3,
        consensus_threshold: float = 0.05,
    ) -> None:
        self.llm = llm
        self.search = search
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.debate_rounds = debate_rounds
        self.consensus_threshold = consensus_threshold

    def forecast(self, question: ForecastQuestion) -> ForecastResult:
        # 中文说明
        # 针对一个问题运行完整流程。
        """Run the full pipeline on a single question."""
        start_time = time.time()
        total_tokens = TokenUsage()
        cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None

        # 第 1 阶段：研究智能体
        artifacts = _run_research_agents(
            self.llm, self.search, question, self.n_agents, self.max_steps
        )
        for a in artifacts:
            total_tokens = total_tokens + a.token_usage
        accepted = [a for a in artifacts if a.status == "accepted" and a.p_yes is not None]
        if not accepted:
            return ForecastResult(
                question=question,
                agents=artifacts,
                status="abstained",
                failure_reason="No accepted research forecasts",
                total_token_usage=total_tokens,
                duration_seconds=round(time.time() - start_time, 2),
            )
        probs = [a.p_yes for a in accepted]
        agent_summaries = "\n\n---\n\n".join(format_agent_summary(a) for a in accepted)

        # 第 2 阶段：聚合
        validate_probabilities(probs)
        agg_p = sum(probs) / len(probs)
        aggregation = AggregationResult(
            method="mean",
            raw_probability=agg_p,
            input_probabilities=probs,
        )

        # 可选教学改动：辩论。阶段无效时会保留失败尝试的记录。
        debate_artifact = None
        supervisor_artifact = None
        supervisor = None
        try:
            post_debate = agg_p
            if self.debate_rounds:
                debate_artifact = DebateArtifact()
                debate_artifact = _run_pipeline_debate(
                    self.llm,
                    question.question,
                    agent_summaries,
                    agg_p,
                    self.debate_rounds,
                    self.consensus_threshold,
                    artifact=debate_artifact,
                )
                total_tokens = total_tokens + debate_artifact.token_usage
                if debate_artifact.consensus_reached:
                    post_debate = (
                        debate_artifact.bull_final_probability
                        + debate_artifact.bear_final_probability
                    ) / 2

            supervisor = SupervisorAgent(
                llm=self.llm,
                search=self.search,
                max_queries=3,
            )
            supervisor_artifact = supervisor.run(
                question=question.question, agent_summaries=agent_summaries, cutoff_date=cutoff
            )
            total_tokens = total_tokens + supervisor_artifact.token_usage
        except Exception as exc:
            supervisor_artifact = supervisor.artifact if supervisor is not None else None
            total_tokens = TokenUsage()
            for artifact in [*artifacts, debate_artifact, supervisor_artifact]:
                if artifact is not None:
                    total_tokens = total_tokens + artifact.token_usage
            return ForecastResult(
                question=question,
                agents=artifacts,
                aggregation=aggregation,
                debate=debate_artifact,
                supervisor=supervisor_artifact,
                status="failed",
                failure_reason=str(exc),
                total_token_usage=total_tokens,
                duration_seconds=round(time.time() - start_time, 2),
            )

        # 最终步骤：依据置信度决定是否覆盖结果
        final_p, final_confidence = _blend_final_probability(post_debate, supervisor_artifact)
        duration = time.time() - start_time

        return ForecastResult(
            question=question,
            agents=artifacts,
            aggregation=aggregation,
            debate=debate_artifact,
            supervisor=supervisor_artifact,
            final_probability=round(final_p, 4),
            final_confidence=round(final_confidence, 3),
            total_token_usage=total_tokens,
            duration_seconds=round(duration, 2),
        )


# %% [markdown]
# <a id="the-two-questions"></a>
#
# ## 两道预测问题
#
# 在本章固定的两道问题上分别从头到尾运行流程。`CHAPTER_CLEAR_QUESTION` 是衰退问题，研究智能体在 [`06_multi_agent_research`](06_multi_agent_research.ipynb) 中给出的答案彼此接近；`CHAPTER_CONTESTED_QUESTION` 是加息问题，在 [`07_adversarial_debate`](07_adversarial_debate.ipynb) 中出现明显分歧。两个问题都运行，可以比较原小组意见已一致与有分歧时，各阶段分别会做什么。
#
# 采集时两道题均未结算，因此属真实的事前预测，同时也还不能评分。回放单元从记录中报告每次采集的日期。默认走回放路径；设 `RUN_LIVE = True` 并配置 `ANTHROPIC_API_KEY` 与 `TAVILY_API_KEY`，则改为在线预测当前问题。

# %%
questions = [get_chapter_clear_question(), get_chapter_contested_question()]

# 显示文字：正在预测 `{len(questions)}` 道问题：
print(f"Forecasting {len(questions)} questions:")
for q in questions:
    market = f"{q.current_market_price:.0%}" if q.current_market_price is not None else "?"
    print(f"  • {q.question}")
    if q.resolution_date:
        # 显示文字：结算日期：`{q.resolution_date}` | 市场概率：`{market}`
        print(f"    Resolves: {q.resolution_date} | Market: {market}")
    else:
        print(f"    Market: {market}")

# %% [markdown]
# <a id="running-the-pipeline"></a>
#
# ## 运行完整流程

# %% [markdown]
# 在线执行被单独封装于一个辅助函数中。只要 `RUN_LIVE` 保持为假，下方用于发布和展示的路径就不会调用它。


# %%
results: list[ForecastResult] = []
run_traces = []

if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()

    # 每道题使用一个专属追踪器包装共享客户端，使四阶段的完整对话（含研究、辩论与监督者调用）都被捕获，为每道题独立持久保存为可回放的运行轨迹。
    for q in questions:
        tracer = trace_llm(llm, label="pipeline")
        forecaster = AIAForecaster(
            llm=tracer,
            search=search,
            n_agents=N_AGENTS,
            max_steps=MAX_STEPS,
            debate_rounds=DEBATE_ROUNDS,
        )
        result = forecaster.forecast(q)
        results.append(result)

        run = RunTrace.from_result(
            result,
            notebook="08_forecasting_pipeline",
            provider=llm.model_name,
            params={
                "n_agents": N_AGENTS,
                "max_steps": MAX_STEPS,
                "debate_rounds": DEBATE_ROUNDS,
                "aggregation": "mean",
                "statistical_correction_a": math.sqrt(3),
            },
            llm_calls=tracer.calls,
            notes="Teaching pipeline: research, mean, optional debate, high-only supervisor, fixed sqrt(3) scaling.",
        )
        trace_path = run.save()
        run_traces.append(run)
        # 显示文字：✓ `{q.question[:50]}`…… → `{result.final_probability}`（`{result.status}`）（`{result.duration_seconds:.1f}` 秒）| `{len(run.llm_calls)}` 次调用 → `{trace_path.name}`
        print(
            f"  ✓ {q.question[:50]}... → {result.final_probability} ({result.status}) "
            f"({result.duration_seconds:.1f}s) | {len(run.llm_calls)} calls → {trace_path.name}"
        )
else:
    # 回放：每道题重新加载一份固定流程轨迹，恢复完整的 ForecastResult。下方展示单元直接读取这些结果。
    for pinned_name in PINNED_TRACES:
        run = RunTrace.load(TRACES_DIR / pinned_name)
        result = run.forecast_result()
        results.append(result)
        run_traces.append(run)
        # 显示文字：✓ `{result.question.question[:50]}`…… → `{result.final_probability}`（`{result.status}`）（回放）| 从 `{pinned_name}` 读取 `{len(run.llm_calls)}` 次调用
        print(
            f"  ✓ {result.question.question[:50]}... → {result.final_probability} ({result.status}) "
            f"(replay) | {len(run.llm_calls)} calls from {pinned_name}"
        )

# %% [markdown]
# <a id="results-summary"></a>
#
# ## 结果汇总

# %%
grand_total = TokenUsage()
for r in results:
    grand_total = grand_total + r.total_token_usage

summary_df = pl.DataFrame(
    [
        {
            "question": r.question.question[:80],
            "final": round(r.final_probability, 3) if r.final_probability is not None else None,
            "status": r.status,
            "market": (
                round(r.question.current_market_price, 3)
                if r.question.current_market_price is not None
                else None
            ),
            "confidence": round(r.final_confidence, 2),
            "duration_s": (
                round(r.duration_seconds, 1) if r.duration_seconds is not None else None
            ),
        }
        for r in results
    ]
)
# 显示文字：`{len(results)}` 道问题合计词元数：`{grand_total.total_tokens:,}`
print(f"Total tokens across {len(results)} questions: {grand_total.total_tokens:,}\n")
summary_df

# %% [markdown]
# <a id="the-full-trace-one-question"></a>
#
# ## 一道问题的完整轨迹
#
# 使用本章各处共用的 `agent_observability` 辅助函数，逐阶段展示第一道问题未经截断的完整记录：各研究智能体的查询、文档与理由；包含双方完整论点的辩论实录；以及监督者如何协调，包括它标记了哪些分歧、进行了哪些澄清搜索、返回了什么概率。所有内容均保存在 JSON 中，运行很久之后也可以通过 `RunTrace.load` 从磁盘恢复这份展示。

# %%
r = results[0]
print(f"Question: {r.question.question}\n")
print(show_agents(r.agents))

# %%
print("Aggregation:")
if r.aggregation:
    print(f"  method: {r.aggregation.method}")
    # 显示文字：输入概率：`{r.aggregation.input_probabilities}`
    print(f"  inputs: {r.aggregation.input_probabilities}")
    # 显示文字：原始均值：`{r.aggregation.raw_probability:.4f}`
    print(f"  raw mean: {r.aggregation.raw_probability:.4f}")
    print(f"  extremized: {r.aggregation.extremized_probability}")

# %% [markdown]
# <a id="debate"></a>
#
# ### 辩论

# %%
if r.debate:
    print(show_debate_transcript(r.debate))

# %%
if r.supervisor:
    print(show_supervisor(r.supervisor))

print("\n── Final ──")
# 显示文字：概率：`{r.final_probability}`（`{r.status}`）
print(f"  probability: {r.final_probability} ({r.status})")
# 显示文字：置信度：`{r.final_confidence:.2f}`
print(f"  confidence:  {r.final_confidence:.2f}")
if r.duration_seconds is not None:
    # 显示文字：耗时：`{r.duration_seconds:.1f}` 秒
    print(f"  duration:    {r.duration_seconds:.1f}s")
else:
    # 显示文字：耗时：不适用（从固定轨迹回放）
    print("  duration:    n/a (replayed from pinned trace)")

# %% [markdown]
# <a id="pipeline-flow-visualization"></a>
#
# ## 流程图示

# %%
for r in results:
    q_short = r.question.question[:50]
    phases = []

    if r.question.current_market_price is not None:
        phases.append(("Market", r.question.current_market_price))

    for a in r.agents:
        phases.append((a.agent_id, a.p_yes))

    if r.aggregation:
        phases.append(
            ("Aggregate", r.aggregation.extremized_probability or r.aggregation.raw_probability)
        )

    if r.debate and r.debate.bull_final_probability is not None:
        mid = (r.debate.bull_final_probability + r.debate.bear_final_probability) / 2
        phases.append(("Debate", mid))

    if r.supervisor and r.supervisor.p_yes is not None:
        phases.append(("Supervisor", r.supervisor.p_yes))

    phases.append(("Final", r.final_probability))

    print(f"\n{q_short}...")
    for name, p in phases:
        if p is None:
            print(f"  {name:<12s} abstained")
            continue
        bar = "█" * int(p * 40) + "░" * (40 - int(p * 40))
        print(f"  {name:<12s} {bar} {p:.2f}")

# %% [markdown]
# <a id="token-cost-analysis"></a>
#
# ## 词元成本分析

# %%
# 显示文字：存档运行的用量：
print("Usage from the captured run:")
print(f"  Questions: {len(results)}")
# 显示文字：输入词元：`{grand_total.input_tokens:,}`
print(f"  Input tokens: {grand_total.input_tokens:,}")
# 显示文字：输出词元：`{grand_total.output_tokens:,}`
print(f"  Output tokens: {grand_total.output_tokens:,}")
# 显示文字：回放不发起付费调用。美元成本取决于存档所用模型及其价格。
print("Replay makes no paid calls. Dollar cost depends on the recorded model and its pricing.")

# %% [markdown]
# <a id="state-persistence"></a>
#
# ## 持久保存状态
#
# 完整轨迹保留问题、截止日、证据、模型消息、组件输出、状态及可取得的用量。回放结果复现的是当时保存的运行，不会重新执行今天的算法，也不能验证事件最终结果。

# %%
# 上方保存的完整 RunTrace 保留证据、理由及真实模型输入输出。
print(run_traces[0].to_json()[:1200])
# 显示文字：其余消息和来源可在 forecast_traces/ 中查看完整 JSON。
print("Inspect the complete JSON in forecast_traces/ for the remaining messages and sources.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **流程的价值在于每个阶段都可检查，并不意味着每个阶段都会改善答案。** 预测出错时，四个阶段提供了四处可追查的位置。要判断其中某个阶段是否改善了预测，需要评分，而评分需要结果已经揭晓的问题。
# 2. **覆盖集成结果需要设定条件，并明确判定规则。** 只有当监督者自报的置信度为高时，它给出的概率才能取代集成概率。置信度为中等时，混合两者的概率；置信度为低时，忽略监督者的判断。缺少这条规则，一个模型给出的第二意见就会在不知不觉间压过三个智能体收集的证据。
# 3. **自报置信度不等于实测置信度。** 监督者自报的置信度标签和流程附加给最终概率的置信度数值，都是人为约定。它们只给结果排序，不估计任何量。
# 4. **集中声明每一个影响最终数值的常数。** 混合权重、相关系数和覆盖阈值决定了输出。读者如果找不到这些常数，就无法评估流程。
# 5. **逐阶段记录就是应交付的成果。** 每道题对应一个 JSON 文件，其中保存了每条提示、每份文档和每个中间概率。有了这份记录，数月后仍可复核当时的预测。
#
# **本示例的已知局限。** 采集记录时，两道题的结果都尚未揭晓，因此本笔记本中的预测均无法评分，也无法据此对准确性作出判断。每个研究智能体都会收到市场价格，因此，流程给出的概率与市场隐含概率之间的差距不能作为独立比较的依据。混合权重和置信度数值都是人为约定，本例没有实验表明四阶段流程的输出优于三个智能体预测概率的均值。
#
# **下一步**：[`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) 将构建评分规则、校准曲线和安全控制措施。任何人依据此类流程的预测采取行动之前，都需要具备这些条件。
#
# **书中位置**：第 24.7 节介绍流程架构，第 24.9 节讨论这一架构在生产部署中需要考虑的问题。
