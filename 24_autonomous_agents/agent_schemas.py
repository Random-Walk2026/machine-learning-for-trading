# 中文说明
# 多智能体预测流水线的数据模式。
#
# 使用标准数据类，无需依赖 Pydantic，
# 使教学代码清晰易读，便于检查。
"""Data schemas for the multi-agent forecasting pipeline.

Plain dataclasses — no Pydantic dependency — so the teaching code stays
transparent and inspectable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum, StrEnum
from uuid import uuid4

# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------


class Sentiment(StrEnum):
    # 中文说明
    # 智能体对 YES 结果的倾向。
    """Agent sentiment towards YES outcome."""

    STRONGLY_BULLISH = "strongly_bullish"
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"
    STRONGLY_BEARISH = "strongly_bearish"


class EvidenceQuality(StrEnum):
    # 中文说明
    # 研究过程中找到的证据的质量。
    """Quality of evidence found during research."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# ---------------------------------------------------------------------------
# 词元用量跟踪
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TokenUsage:
    # 中文说明
    # 累计各次大语言模型调用的词元用量。
    """Accumulates token counts across LLM calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


# ---------------------------------------------------------------------------
# 搜索结果
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SearchResult:
    # 中文说明
    # Tavily 或模拟搜索服务返回的一条搜索结果。
    """A single search result from Tavily or mock provider."""

    title: str
    url: str | None = None
    snippet: str | None = None
    published: str | None = None
    score: float | None = None


# ---------------------------------------------------------------------------
# 智能体的执行轨迹与产物
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AgentTrace:
    # 中文说明
    # 智能体 ReAct 循环中的一个步骤。
    """One step in the agent's ReAct loop."""

    step: int
    action: str  # "search" 或 "forecast"
    query: str | None = None
    results: list[SearchResult] = field(default_factory=list)
    llm_raw: str | None = None


@dataclass(slots=True)
class AgentForecastArtifact:
    # 中文说明
    # 研究智能体单次运行的详细输出。
    #
    # 保存预测概率、得出该概率的推理轨迹、启发式置信度、
    # 倾向性元数据，以及用于跟踪成本的词元用量。
    #
    # 通过 `status` 可以区分哪些智能体给出了明确的概率，
    # 哪些用尽了可用轮次、运行失败或拒绝回答。只有状态为 `accepted` 时才记录
    # `p_yes`，其余状态下该字段为 `None`，因为一旦将默认值计入平均，
    # 每个下游聚合结果都会计入一个缺乏依据的 0.5。
    """Rich output from a single research agent run.

    Holds the probability, the reasoning trace behind it, heuristic
    confidence and sentiment metadata, and token usage for cost tracking.

    `status` separates an agent that committed to a probability from one that
    ran out of turns, failed, or declined to answer. Only `accepted` carries a
    `p_yes`; the others leave it `None`, because averaging a fallback value
    puts an unearned 0.5 into every aggregate downstream.
    """

    agent_id: str
    p_yes: float | None
    rationale: str
    traces: list[AgentTrace] = field(default_factory=list)
    status: str = "accepted"
    failure_reason: str | None = None
    messages: list[dict[str, str]] = field(default_factory=list)
    execution_mode: str = "unspecified"

    # 详细输出字段
    confidence: float = 0.5
    sentiment: Sentiment = Sentiment.NEUTRAL
    key_findings: list[str] = field(default_factory=list)
    evidence_quality: EvidenceQuality = EvidenceQuality.MEDIUM
    uncertainties: list[str] = field(default_factory=list)

    # 词元用量
    token_usage: TokenUsage = field(default_factory=TokenUsage)

    # 搜索元数据
    search_queries_made: int = 0
    sources_consulted: int = 0


# ---------------------------------------------------------------------------
# 监督智能体
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SupervisorArtifact:
    # 中文说明
    # 监督智能体在协调分歧阶段的输出。
    #
    # 流程分为两个阶段：(1) 找出分歧，提出有助于澄清分歧的查询，
    # (2) 执行搜索并确定最终预测，只有置信度达到要求时才覆盖原预测。
    """Output from the supervisor reconciliation phase.

    Two-phase process: (1) identify disagreements and propose clarifying
    queries, (2) search and finalize with confidence-gated override.
    """

    disagreements: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    search_results: dict[str, list[SearchResult]] = field(default_factory=dict)
    p_yes: float | None = None
    confidence: str | None = None  # "high" / "medium" / "low"
    rationale: str | None = None
    resolved_disagreements: list[str] = field(default_factory=list)
    unresolved_uncertainties: list[str] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)


# ---------------------------------------------------------------------------
# 辩论
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DebateRound:
    # 中文说明
    # 多空双方的一轮辩论。
    """A single bull-vs-bear debate round."""

    round_number: int
    bull_argument: str
    bull_probability: float
    bear_argument: str
    bear_probability: float
    consensus_reached: bool = False
    bull_key_evidence: list[str] = field(default_factory=list)
    bear_key_evidence: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DebateArtifact:
    # 中文说明
    # 完整的辩论记录，同时跟踪双方观点的收敛情况。
    """Complete debate transcript with convergence tracking."""

    rounds: list[DebateRound] = field(default_factory=list)
    bull_final_probability: float | None = None
    bear_final_probability: float | None = None
    consensus_reached: bool = False
    early_termination: bool = False
    token_usage: TokenUsage = field(default_factory=TokenUsage)


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AggregationResult:
    # 中文说明
    # 概率聚合的详细结果。
    """Detailed result from probability aggregation."""

    method: str  # mean, median, neyman, neyman_weighted
    raw_probability: float
    extremized_probability: float | None = None
    extremization_factor: float | None = None
    input_probabilities: list[float] = field(default_factory=list)
    input_weights: list[float] = field(default_factory=list)
    effective_n: float | None = None


# ---------------------------------------------------------------------------
# 预测问题与结果
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ForecastQuestion:
    # 中文说明
    # 预测市场中的一个二元问题，附有结果判定数据。
    """A binary prediction market question with resolution data."""

    question: str
    description: str = ""
    resolution_date: str = ""
    cutoff_date: str = ""
    current_market_price: float | None = None
    resolved_outcome: float | None = None  # 1.0 = YES, 0.0 = NO
    outcome_sources: list[str] = field(default_factory=list)
    outcome_note: str = ""
    known_before_cutoff: bool = False
    market_price_provenance: str = "Unverified illustrative value"


@dataclass(slots=True)
class ForecastResult:
    # 中文说明
    # 预测流水线单次运行的完整输出。
    """Complete output from a forecasting pipeline run."""

    question: ForecastQuestion

    # 智能体研究阶段
    agents: list[AgentForecastArtifact] = field(default_factory=list)

    # 聚合阶段
    aggregation: AggregationResult | None = None

    # 辩论阶段
    debate: DebateArtifact | None = None

    # 监督智能体协调阶段
    supervisor: SupervisorArtifact | None = None

    # 最终输出
    final_probability: float | None = None
    final_confidence: float = 0.5
    status: str = "accepted"
    failure_reason: str | None = None

    # 运行指标
    total_token_usage: TokenUsage = field(default_factory=TokenUsage)
    duration_seconds: float | None = None


# ---------------------------------------------------------------------------
# 智能体状态（用于 NB03 的状态管理教学）
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class QualityGateResult:
    # 中文说明
    # 单项质量检查的结果。
    """Result from a single quality gate check."""

    gate_name: str
    passed: bool
    reason: str
    details: dict = field(default_factory=dict)


@dataclass(slots=True)
class AgentState:
    # 中文说明
    # 用于保存检查点和回放的显式智能体状态。
    #
    # 在大语言模型的上下文窗口之外，单独保存智能体在运行到某一时刻时已确定的信息，
    # 包括问题及其截止日期、已收集的证据、
    # 收集这些证据时的工具调用、各项质量检查的判定结果，
    # 以及是否已执行综合分析。`to_json` / `from_json` 可将整条记录序列化并还原，
    # 使运行可以从检查点继续，也降低了消融实验的成本。
    """Explicit agent state for checkpoint/replay.

    Holds what the agent has established at a point in the run, separate from
    the LLM's context window: the question and its cutoff, the evidence
    gathered, the tool calls that gathered it, the quality-gate verdicts, and
    whether synthesis has run. `to_json` / `from_json` round-trip the whole
    record, which is what makes a run resumable and an ablation cheap.
    """

    question: str = ""
    cutoff_date: str = ""
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    evidence: list[dict] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    tool_trace: list[dict] = field(default_factory=list)
    quality_gates: list[QualityGateResult] = field(default_factory=list)
    synthesis_status: str = "pending"

    def to_json(self) -> str:
        # 中文说明
        # 将状态序列化为 JSON，以保存检查点。
        """Serialize state to JSON for checkpointing."""
        return json.dumps(asdict(self), indent=2, default=_json_default)

    @classmethod
    def from_json(cls, json_str: str) -> AgentState:
        # 中文说明
        # 从 JSON 检查点恢复状态。
        """Restore state from JSON checkpoint."""
        data = json.loads(json_str)
        quality_gates = [QualityGateResult(**item) for item in data.get("quality_gates", [])]
        return cls(
            question=data.get("question", ""),
            cutoff_date=data.get("cutoff_date", ""),
            run_id=data.get("run_id", uuid4().hex[:12]),
            evidence=data.get("evidence", []),
            open_questions=data.get("open_questions", []),
            tool_trace=data.get("tool_trace", []),
            quality_gates=quality_gates,
            synthesis_status=data.get("synthesis_status", "pending"),
        )


# ---------------------------------------------------------------------------
# 针对 AgentState 的质量检查
# ---------------------------------------------------------------------------


def parse_iso_date(value: str) -> date | None:
    # 中文说明
    # 解析 ISO 日期，值缺失或格式有误时返回 None。
    """Parse an ISO date, returning None for missing or malformed values."""
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def check_coverage_gate(
    state: AgentState,
    min_items: int = 3,
    required_types: list[str] | None = None,
) -> QualityGateResult:
    # 中文说明
    # 检查证据是否涵盖所有必需类型，且条目数是否达到最低要求。
    """Check that evidence covers the required types and meets the minimum count."""
    required_types = required_types or ["search_results", "base_rate"]
    present_types = {item["type"] for item in state.evidence}
    missing = set(required_types) - present_types

    if missing:
        return QualityGateResult(
            gate_name="coverage",
            passed=False,
            reason=f"Missing evidence types: {', '.join(sorted(missing))}",
            details={"required": required_types, "present": sorted(present_types)},
        )
    if len(state.evidence) < min_items:
        return QualityGateResult(
            gate_name="coverage",
            passed=False,
            reason=f"Only {len(state.evidence)} evidence items (need {min_items})",
            details={"count": len(state.evidence), "min_required": min_items},
        )
    return QualityGateResult(
        gate_name="coverage",
        passed=True,
        reason=f"{len(state.evidence)} items covering {len(present_types)} types",
        details={"count": len(state.evidence), "types": sorted(present_types)},
    )


def check_freshness_gate(
    state: AgentState,
    *,
    as_of: datetime,
    max_age_hours: int = 24,
) -> QualityGateResult:
    # 中文说明
    # 检查每条证据的检索时间是否都在允许的时间窗口内。
    """Check that no evidence was retrieved outside the allowed age window."""
    stale_items = []

    for item in state.evidence:
        ts_str = item.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str)
            age = as_of - ts
            if age < timedelta(0):
                stale_items.append({"type": item["type"], "age_hours": "future"})
            elif age > timedelta(hours=max_age_hours):
                stale_items.append(
                    {"type": item["type"], "age_hours": round(age.total_seconds() / 3600, 1)}
                )
        except (ValueError, TypeError):
            stale_items.append({"type": item["type"], "age_hours": "unknown"})

    if stale_items:
        return QualityGateResult(
            gate_name="freshness",
            passed=False,
            reason=f"{len(stale_items)} evidence items exceed {max_age_hours}h age limit",
            details={"stale_items": stale_items, "max_age_hours": max_age_hours},
        )
    return QualityGateResult(
        gate_name="freshness",
        passed=True,
        reason=f"All evidence within {max_age_hours}h window",
        details={"max_age_hours": max_age_hours, "item_count": len(state.evidence)},
    )


def check_consistency_gate(state: AgentState) -> QualityGateResult:
    # 中文说明
    # 检查每条搜索结果是否都标有发布日期，且该日期早于截止日期。
    """Check that every search result is dated and published before the cutoff."""
    issues = []
    cutoff = parse_iso_date(state.cutoff_date)
    if cutoff is None:
        return QualityGateResult(
            gate_name="consistency",
            passed=False,
            reason="Cutoff date is missing or invalid",
            details={"cutoff_date": state.cutoff_date},
        )

    for item in state.evidence:
        content = item.get("content", {})
        if isinstance(content, dict):
            for r in content.get("results", []):
                pub = r.get("published", "")
                if not pub:
                    issues.append(f"Missing publication date: '{r.get('title', '')[:50]}'")
                    continue
                published = parse_iso_date(pub)
                if published is None:
                    issues.append(f"Invalid publication date: '{r.get('title', '')[:50]}'")
                    continue
                if published >= cutoff:
                    issues.append(
                        f"Post-cutoff result: '{r.get('title', '')[:50]}' "
                        f"(published {published}, cutoff {cutoff})"
                    )

    if issues:
        return QualityGateResult(
            gate_name="consistency",
            passed=False,
            reason=f"{len(issues)} cutoff violations found",
            details={"issues": issues},
        )
    return QualityGateResult(
        gate_name="consistency",
        passed=True,
        reason="All result dates precede the cutoff",
        details={"checks_run": ["date_presence", "date_parse", "cutoff_enforcement"]},
    )


def run_quality_gates(state: AgentState, *, as_of: datetime) -> list[QualityGateResult]:
    # 中文说明
    # 执行所有质量检查，将结果存入智能体状态并返回这些结果。
    """Run every gate, store the outcomes on the state, and return them."""
    gates = [
        check_coverage_gate(state),
        check_freshness_gate(state, as_of=as_of),
        check_consistency_gate(state),
    ]
    state.quality_gates = gates
    return gates


def _json_default(value: object) -> object:
    # 中文说明
    # 用于枚举和数据类的 JSON 序列化钩子。
    """JSON serialization hook for enums and dataclasses."""
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
