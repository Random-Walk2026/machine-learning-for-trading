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
# <a id="bull-vs-bear-debate"></a>
#
# # 正方与反方的预测辩论
#
# **Docker 镜像**：`ml4t`
#
# 一个有分歧的小组比意见完全一致的小组能提供更多线索，但直接平均会丢掉分歧。**对抗式辩论**提供了另一种利用分歧的办法：让一个模型提出支持“是”的最强论证，另一个提出支持“否”的最强论证，让双方看到对方的观点，再观察几轮之后两者的距离如何变化。
#
# 双方距离的变化是主要输出。如果彼此靠近，可能是一方提供了对方原先没有权衡的证据，辩论产生了简单平均无法提供的信息。如果分歧持续，可能是双方读了相同证据仍得出相反结论，这时中点应该连同分歧范围一并解读，不能视为更精确的预测。这两种情形可能得到相同的混合概率，所以本笔记本先绘制轨迹，再计算混合值。
#
# 不过，距离缩小本身只能证明距离缩小。双方可能交换了证据，也可能是一方被说服后放弃了原来正确的立场，或者双方都犯了相同错误。要区分这些情况，需要核对逐轮原文与来源。轨迹本身做不到，轨迹与原文也都不能证明辩论比平均更准。
#
# **学习目标**
#
# - 运行多轮辩论，让每一方回应对方先前的立场。
# - 当双方概率差缩小到声明的阈值内就停止辩论，无须硬性跑完固定轮数。
# - 通过距离轨迹，区分改变了分歧的辩论与没有改变分歧的辩论。
# - 按明确的权重将辩论中点合回聚合值，说明该权重意味着什么。
# - 根据原小组的意见分歧及辩论后的差距判断辩论是否值得，不把公式必然带来的混合值移动当作成效。
# - 说明要宣称辩论改善了预测，需要已揭晓的结果以及有无辩论的配对运行，本笔记本均不具备。
#
# **书中位置**：第 24 章第 24.7 节（多智能体预测系统：辩论模式）。
#
# **预备知识**：[`04_research_agent`](04_research_agent.ipynb)（研究智能体）、[`05_aggregation_math`](05_aggregation_math.ipynb)（聚合）、[`06_multi_agent_research`](06_multi_agent_research.ipynb)（运行预测小组）。
#
# **为什么这次换了笔记本 06 中的问题？**本节预测 `CHAPTER_CONTESTED_QUESTION`，即*“美联储会在 2026 年加息吗？”*。可信证据对两边都有支持，因此研究智能体的答案有所分散。[`06_multi_agent_research`](06_multi_agent_research.ipynb) 用的是 `CHAPTER_CLEAR_QUESTION`，证据主要指向一方，智能体给出的概率彼此接近。两本笔记本的智能体相同，差别在问题；已经一致的小组没有多少分歧可供辩论。
#
# 和笔记本 06 一样，数值来自一次真实在线采集，默认使用回放，因此在每台机器上都能看到相同的表格、逐轮记录和图。设置单元报告采集所用的提供方及时间。设 `RUN_LIVE = True` 并配置 `ANTHROPIC_API_KEY` 与 `TAVILY_API_KEY`，可改为对当下问题在线辩论，但不会复现下方数值。

# %%
# 中文说明
# 正方与反方的预测辩论：通过相反立场对预测进行压力检验。
"""Bull vs Bear Debate - adversarial stress-testing of forecasts."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))


import matplotlib.pyplot as plt
import polars as pl
from agent_fixtures import get_chapter_contested_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    merge_calls,
    replay_llm_calls,
    show_agents,
    show_debate_transcript,
    trace_llm,
)
from agent_pipeline import neyman_extremize, validate_probabilities
from agent_providers import ChatMessage, TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary, parse_json
from agent_schemas import AgentForecastArtifact, DebateArtifact, DebateRound
from agent_tools import create_search_client

from utils.style import show_with_alt

# %% tags=["parameters"]
# RUN_LIVE=False (the default) replays the pinned 2026-06-09 trace named below:
# 笔记本加载已保存的运行记录，不进行 API 调用。将 RUN_LIVE=True 并配置密钥，可在线辩论当下的问题，那条路径会产生不同数值。
RUN_LIVE = False
PINNED_TRACE = "07_adversarial_debate_20260609T141631Z_cf1ad76cf379.json"

# 空字符串会自动识别提供方（见笔记本 06 的说明）；存档运行使用 claude-sonnet-4。LLM_PROVIDER="mock" 仅供在线执行路径做持续集成冒烟测试。
LLM_PROVIDER = ""
N_AGENTS = 3
DEBATE_ROUNDS = 3
CONSENSUS_THRESHOLD = 0.05
MAX_STEPS = 5

# 决定最终预测采用多少辩论中点的权重。这里显式声明，不把它埋在混合公式里，因为这是约定，并非拟合值，读者可以自行修改。设为 0.3，使三次独立开展取证的研究运行所得聚合值仍占主导，辩论仅负责调整。
DEBATE_WEIGHT = 0.3

# %% [markdown]
# <a id="debate-prompts-bull"></a>
#
# ## 辩论提示：正方
#
# 正方要主张事件为“是”的概率应当更高。在第 1 轮，`{bear_section}` 为空，正方先独立陈述，无从看到反方立场。后续轮次在该位置插入反方上一轮论点，要求正方直接回应。
#
# 下方英文提示将模型指定为结构化预测辩论的正方，给出问题、智能体摘要、当前聚合概率及可选的反方意见，让它提出最有证据支持的正方论证；只输出 JSON，写入最强论点、建议的“是”概率，以及三项关键证据。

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
# <a id="debate-prompts-bear"></a>
#
# ## 辩论提示：反方
#
# 反方要主张事件为“是”的概率应当更低。每轮都将正方当轮的论证与概率放入模板，反方总是回应最新的正方立场。
#
# 下方英文提示让模型根据给定问题、智能体摘要及当前聚合概率，提出最有证据支持的“否”或较低概率论证。它必须直接回应正方刚提出的理由与概率，解释为什么概率应当降低；也只输出 JSON，写入自身最强论点、建议的“是”概率和三项关键证据。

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
# <a id="single-round-driver"></a>
#
# ## 单轮驱动函数
#
# 将每轮“正方发言 → 反方回应 → 检查共识”的过程提取为独立函数，使 DebateAgent 类保持简洁。该函数调用两次语言模型，解析两份回复，返回一个 `DebateRound` 以及当轮词元用量。


# %%
def _run_debate_round(
    llm,
    round_num: int,
    question: str,
    agent_summaries: str,
    aggregate_p_yes: float,
    prev_bear_argument: str | None,
    prev_bear_probability: float | None,
    consensus_threshold: float,
    artifact: DebateArtifact,
) -> tuple[DebateRound, TokenUsage]:
    # 中文说明
    # 运行一轮“正方 → 反方”辩论，返回 (DebateRound, round_token_usage)。
    """Run one bull→bear round. Returns (DebateRound, round_token_usage)."""
    round_tokens = TokenUsage()

    bear_section = ""
    if prev_bear_argument is not None:
        bear_section = (
            f"BEAR'S PREVIOUS ARGUMENT:\n{prev_bear_argument}\n"
            f"Bear's probability: {prev_bear_probability:.4f}\n\n"
            "You must directly address the Bear's points and explain "
            "why the probability should be higher."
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
    round_tokens = round_tokens + bull_tokens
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
    round_tokens = round_tokens + bear_tokens
    artifact.token_usage = artifact.token_usage + bear_tokens
    bear_parsed = parse_json(bear_raw)
    bear_argument = bear_parsed.get("argument", "")
    if isinstance(bear_parsed["p_yes"], bool):
        raise ValueError("Probability must be a number, not a boolean")
    bear_probability = float(bear_parsed["p_yes"])
    validate_probabilities([bear_probability])
    bear_evidence = [str(e) for e in bear_parsed.get("key_evidence", [])]

    consensus = abs(bull_p - bear_probability) < consensus_threshold
    debate_round = DebateRound(
        round_number=round_num,
        bull_argument=bull_argument,
        bull_probability=bull_p,
        bear_argument=bear_argument,
        bear_probability=bear_probability,
        consensus_reached=consensus,
        bull_key_evidence=bull_evidence,
        bear_key_evidence=bear_evidence,
    )
    return debate_round, round_tokens


# %% [markdown]
# <a id="the-debateagent-class"></a>
#
# ## DebateAgent 类
#
# 该类负责正反双方的多轮辩论，持有模型、轮数预算和共识阈值。`run()` 调用上面的驱动函数逐轮推进，组装含完整辩论实录的 `DebateArtifact`。


# %%
class DebateAgent:
    # 中文说明
    # 在正反两种立场间进行结构化的对抗辩论。
    """Structured adversarial debate between bull and bear positions."""

    def __init__(
        self,
        llm,
        max_rounds: int = 3,
        consensus_threshold: float = 0.05,
    ) -> None:
        self.llm = llm
        self.max_rounds = max_rounds
        self.consensus_threshold = consensus_threshold
        self.token_usage = TokenUsage()

    def run(
        self,
        question: str,
        agent_summaries: str,
        aggregate_p_yes: float,
    ) -> DebateArtifact:
        # 中文说明
        # 运行辩论，返回含完整实录的 DebateArtifact。
        """Run the debate. Returns a DebateArtifact with full transcript."""
        self.token_usage = TokenUsage()
        self.artifact = DebateArtifact()
        rounds = self.artifact.rounds
        prev_bear_argument: str | None = None
        prev_bear_probability: float | None = None

        for round_num in range(1, self.max_rounds + 1):
            debate_round, round_tokens = _run_debate_round(
                self.llm,
                round_num,
                question,
                agent_summaries,
                aggregate_p_yes,
                prev_bear_argument,
                prev_bear_probability,
                self.consensus_threshold,
                self.artifact,
            )
            self.token_usage = self.token_usage + round_tokens
            rounds.append(debate_round)
            if debate_round.consensus_reached:
                break
            prev_bear_argument = debate_round.bear_argument
            prev_bear_probability = debate_round.bear_probability

        final_bull = rounds[-1].bull_probability if rounds else None
        final_bear = rounds[-1].bear_probability if rounds else None
        consensus_reached = rounds[-1].consensus_reached if rounds else False

        return DebateArtifact(
            rounds=rounds,
            bull_final_probability=final_bull,
            bear_final_probability=final_bear,
            consensus_reached=consensus_reached,
            early_termination=consensus_reached and len(rounds) < self.max_rounds,
            token_usage=self.token_usage,
        )


# %% [markdown]
# <a id="setup-run-research-agents"></a>
#
# ## 设置：运行研究智能体
#
# 先运行 [`06_multi_agent_research`](06_multi_agent_research.ipynb) 中的研究智能体，得到将由辩论进行压力检验的基准估计。本次回答固定存档中的争议问题，预计各智能体会产生分歧。

# %%
artifacts: list[AgentForecastArtifact] = []

if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()
    question = get_chapter_contested_question()
    provider_name = llm.model_name

    # 运行 N 个智能体，每一个都使用自己的追踪器，从而能完整捕获发送的每条提示和收到的每次原始回复，并归属到具体智能体。
    agent_tracers = []
    for i in range(N_AGENTS):
        tracer = trace_llm(llm, label=f"agent_{i}")
        agent = ResearchAgent(llm=tracer, search=search, agent_id=f"agent_{i}", max_steps=MAX_STEPS)
        artifacts.append(agent.run(question, market_price=None))
        agent_tracers.append(tracer)
else:
    # 回放：加载固定轨迹，恢复其中的智能体小组和辩论记录。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    question = pinned_run.question_obj()
    provider_name = pinned_run.provider
    artifacts = pinned_run.agent_artifacts()

artifacts.sort(key=lambda a: a.agent_id)
forecast_artifacts = [a for a in artifacts if a.p_yes is not None]
if not forecast_artifacts:
    run = RunTrace.capture(
        notebook="07_adversarial_debate",
        provider=provider_name,
        question=question,
        agents=artifacts,
        status="abstained",
        llm_calls=merge_calls(*agent_tracers),
    )
    raise RuntimeError(f"All researchers abstained. Diagnostic trace: {run.save()}")
probs = [a.p_yes for a in forecast_artifacts]
aggregate = neyman_extremize(probs, base=0.5, correlation=0.3)

print(f"Mode:         {'LIVE' if RUN_LIVE else 'REPLAY (pinned 2026-06-09 trace)'}")
print(f"Provider:     {provider_name}")
print(f"Question:     {question.question}")
print(f"Market p_yes: {question.current_market_price}\n")
# 显示文字：辩论前的智能体估计：
print("Pre-debate agent estimates:")
for a in artifacts:
    # 显示文字：`{a.agent_id}`：“是”的概率 p_yes=`{a.p_yes}`，置信度=`{a.confidence:.2f}`
    print(f"  {a.agent_id}: p_yes={a.p_yes}, confidence={a.confidence:.2f}")
# 显示文字：聚合概率（Neyman 法，ρ=0.3）：`{aggregate.extremized_probability:.2f}`
print(f"\nAggregate (Neyman ρ=0.3): {aggregate.extremized_probability:.2f}")

# %% [markdown]
# <a id="where-the-agents-started"></a>
#
# ### 智能体的起始立场
#
# 辩论开始之前，先检查每名研究智能体的完整存档：包括所有查询、取得的文档和未经截断的理由，由 [`06_multi_agent_research`](06_multi_agent_research.ipynb) 采用的同一个 `show_agents` 辅助函数展示。这几名智能体在进入辩论前已经存在分歧，时间线有助于观察哪些证据把各自的判断引向哪个方向。

# %%
print(show_agents(artifacts))

# %% [markdown]
# <a id="running-the-debate"></a>
#
# ## 运行辩论
#
# 在线运行时，`DebateAgent` 每轮都发出真实的模型调用。正反双方的提示均包含研究智能体摘要，使双方从相同的证据基础出发。
#
# 两方都以小组的聚合概率为锚点，下方单元从 `AggregationResult` 读取它。若没有可以聚合的预测，该字段是 `None`，这才是应退回普通均值的情形。若用 `or` 做判断，合法的零概率也会被当成空值，意义却完全不同。当前 `neyman_extremize` 将输出截断在单位区间内部，因而不会返回零；但这只是眼下截断实现的性质，不是字段本身的保证。显式检查 `None` 才能在未来截断逻辑改变时仍表达正确意图。

# %%
agg_p = aggregate.extremized_probability or aggregate.raw_probability

if RUN_LIVE:
    agent_summaries = "\n\n---\n\n".join(format_agent_summary(a) for a in forecast_artifacts)
    debate_tracer = trace_llm(llm, label="debate")
    debate = DebateAgent(
        llm=debate_tracer,
        max_rounds=DEBATE_ROUNDS,
        consensus_threshold=CONSENSUS_THRESHOLD,
    )
    try:
        result = debate.run(
            question=question.question,
            agent_summaries=agent_summaries,
            aggregate_p_yes=agg_p,
        )
    except Exception as exc:
        failed_run = RunTrace.capture(
            notebook="07_adversarial_debate",
            provider=provider_name,
            question=question,
            agents=artifacts,
            aggregation=aggregate,
            debate=debate.artifact,
            status="failed",
            failure_reason=str(exc),
            execution_mode="live",
            llm_calls=merge_calls(*agent_tracers, debate_tracer),
        )
        failed_path = failed_run.save()
        raise RuntimeError(f"Debate failed: {exc}. Inspect {failed_path}") from exc
    debate_tokens = debate.token_usage.total_tokens
else:
    # 回放：以下所有单元都由已保存的逐轮辩论实录驱动。
    result = pinned_run.debate_obj()
    debate_tokens = result.token_usage.total_tokens

# 显示文字：辩论完成：`{len(result.rounds)}` 轮
print(f"Debate completed: {len(result.rounds)} rounds")
# 显示文字：是否达成共识：`{result.consensus_reached}`
print(f"Consensus reached: {result.consensus_reached}")
# 显示文字：正方最终概率：`{result.bull_final_probability:.2f}`
print(f"Bull final: {result.bull_final_probability:.2f}")
# 显示文字：反方最终概率：`{result.bear_final_probability:.2f}`
print(f"Bear final: {result.bear_final_probability:.2f}")
# 显示文字：辩论词元数：`{debate_tokens:,}`
print(f"Debate tokens: {debate_tokens:,}")

# %% [markdown]
# <a id="round-by-round-analysis"></a>
#
# ## 逐轮分析

# %%
rounds_df = pl.DataFrame(
    [
        {
            "round": r.round_number,
            "bull": round(r.bull_probability, 3),
            "bear": round(r.bear_probability, 3),
            "gap": round(abs(r.bull_probability - r.bear_probability), 3),
            "consensus": r.consensus_reached,
        }
        for r in result.rounds
    ]
)
rounds_df

# %% [markdown]
# 表格展示辩论的形状，下方实录展示其实质内容。`show_debate_transcript` 完整打印各轮双方的论证及所引关键证据，不作截断。表格能说明差距是否始终存在，只有实录能说明双方是凭什么维持原有立场的。它相当于研究小组逐智能体时间线在辩论阶段的对应视图。

# %%
print(show_debate_transcript(result))

# %% [markdown]
# <a id="the-gap-across-rounds"></a>
#
# ## 各轮的概率差距
#
# 一张图回答全本的核心问题：对抗式压力会使双方靠近，还是让它们大致停在起点？阴影带直接表示分歧，点线是双方发言前研究智能体已经得出的聚合概率。

# %%
if len(result.rounds) >= 2:
    rounds_x = [r.round_number for r in result.rounds]
    bull_probs = [r.bull_probability for r in result.rounds]
    bear_probs = [r.bear_probability for r in result.rounds]
    midpoints = [(b + r) / 2 for b, r in zip(bull_probs, bear_probs, strict=False)]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds_x, bull_probs, "g^-", markersize=10, label="Bull", linewidth=2)
    ax.plot(rounds_x, bear_probs, "rv-", markersize=10, label="Bear", linewidth=2)
    ax.plot(rounds_x, midpoints, "ko--", markersize=6, label="Midpoint", alpha=0.6)

    ax.fill_between(rounds_x, bull_probs, bear_probs, alpha=0.15, color="gray")

    # 显示文字：辩论前聚合概率（`{agg_p:.2f}`）
    ax.axhline(
        agg_p,
        color="blue",
        linestyle=":",
        alpha=0.5,
        label=f"Pre-debate aggregate ({agg_p:.2f})",
    )

    # 显示文字：辩论轮次
    ax.set_xlabel("Debate Round")
    # 显示文字：概率
    ax.set_ylabel("Probability")
    # 显示文字：正反双方的概率轨迹
    ax.set_title("Bull-Bear Probability Trajectory")
    ax.legend(loc="best")
    y_min = min(bear_probs + bull_probs + [agg_p])
    y_max = max(bear_probs + bull_probs + [agg_p])
    pad = max(0.05, (y_max - y_min) * 0.15)
    ax.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))
    # 显示文字：图中按已保存的辩论轮次绘出正方概率、反方概率、两者中点和初始聚合值。意见趋同不足以证明预测准确。
    show_with_alt(
        fig,
        "Bull and bear probabilities, their midpoint and the initial aggregate are plotted across the retained debate rounds. Agreement does not establish forecasting accuracy.",
    )

# %% [markdown]
# 差距缩小是有可能产生价值的情形：如果双方确实各自接受了对方最有力的依据，最终中点就体现了单纯平均研究智能体无法得到的协调结果。若差距宽度未变，即使双方都移动了，也说明分歧没有调和；双方完全可以同向漂移，使中点改变而分歧仍与原先一样宽。
#
# 因此单独一个中点不能说明双方分歧多大。只要中心相同，两项相距甚远的预测和两项十分接近的预测也会产生相同的中点。图中阴影画出的差距才表示分歧。若只报告中点，就掩盖了问题还有多少尚无定论。

# %% [markdown]
# <a id="folding-the-debate-back-in"></a>
#
# ## 将辩论结果合回原预测
#
# 辩论提供了一个中点。要把它转成预测，就得决定相对于研究智能体聚合值，应赋予该中点多大权重。对此没有拟合得出的答案；`DEBATE_WEIGHT` 是明确声明的约定。这里给它较低权重，因为聚合值来自三次独立开展的证据搜集，而中点只是两个提示根据这些研究的摘要进行论辩的结果。因此辩论仅调整原聚合值，不取代它。
#
# 这样所得数值的质量受背后辩论质量的限制，所以下一节会在使用前先检查辩论情况。

# %% [markdown]
# **解读**：图中追踪逐轮正反概率差。达成一致只表明本次讨论内判断收敛，不能证明准确度、证据质量或置信度已获校准。存档中三个回合均保持较大差距，因此没有形成可据以更新的共识。

# %% [markdown]
# <a id="post-debate-probability"></a>
#
# ## 辩论后概率
#
# 下方以 70/30 混合原聚合值与本次存档辩论的中点，只是一种示例选择。它并非 AIA 论文的规则，也不用于修订后的综合示例；后者只在辩论真正达成共识时采用该共识。

# %%
pre_debate = agg_p
debate_midpoint = (result.bull_final_probability + result.bear_final_probability) / 2

blended = (1 - DEBATE_WEIGHT) * pre_debate + DEBATE_WEIGHT * debate_midpoint

pct = f"{round((1 - DEBATE_WEIGHT) * 100)}/{round(DEBATE_WEIGHT * 100)}"
# 显示文字：辩论前聚合值：`{pre_debate:.2f}`
print(f"Pre-debate aggregate:  {pre_debate:.2f}")
# 显示文字：辩论中点：`{debate_midpoint:.2f}`
print(f"Debate midpoint:       {debate_midpoint:.2f}")
print(f"Blended ({pct}):       {blended:.2f}")
# 显示文字：辩论带来的变化：`{blended - pre_debate:+.2f}`
print(f"Shift from debate:     {blended - pre_debate:+.2f}")

if result.consensus_reached:
    # 显示文字：辩论达成共识；准确性仍未经检验。
    print("\nDebate reached consensus; accuracy remains untested.")
else:
    # 显示文字：本次运行未达成共识。
    print("\nNo consensus was reached in this run.")

# %% [markdown]
# <a id="probability-changes-and-debate-cost"></a>
#
# ## 概率变化与辩论成本
#
# 下方单元报告辩论前的分歧以及所选混合规则带来的变化。这些都是描述性诊断。要衡量准确性与增量价值，需要有已揭晓的结果，并对照有无辩论的可比运行。

# %%
agent_range = max(probs) - min(probs)
debate_shift = abs(blended - pre_debate)

# 显示文字：智能体之间的分歧：`{agent_range:.2f}`（`{agent_range:.0%}`）
print(f"Agent disagreement: {agent_range:.2f} ({agent_range:.0%})")
# 显示文字：辩论带来的概率变化：`{debate_shift:.2f}`（`{debate_shift:.0%}`）
print(f"Debate probability shift: {debate_shift:.2f} ({debate_shift:.0%})")

if agent_range > 0.15 and debate_shift > 0.03:
    # 显示文字：→ 原本分歧较大，概率发生变化；准确性尚未检验
    print("→ High disagreement and a probability shift; accuracy is untested")
elif agent_range < 0.05:
    # 显示文字：→ 智能体原本已经达成一致；应检查辩论是否增加了证据
    print("→ Agents already agreed; examine whether debate adds evidence")
else:
    # 显示文字：→ 在这种混合方式下，概率仅小幅移动
    print("→ A small probability shift under this blend")

# %% [markdown]
# <a id="persisting-the-full-run-trace"></a>
#
# ## 持久保存完整运行轨迹
#
# 使用与小组研究笔记本相同的记录，但现在覆盖研究与辩论两个阶段。`RunTrace` 将问题、研究智能体记录、完整辩论实录，以及每次研究和辩论调用的原始模型对话（由各智能体及辩论所用的 `TracingLLMClient` 捕获）打包至 `forecast_traces/` 下的一个 JSON 记录中。重新加载即可逐轮精确回放每个辩手看到了什么、又如何回答。

# %%
if RUN_LIVE:
    llm_calls = merge_calls(*agent_tracers, debate_tracer)
    run = RunTrace.capture(
        notebook="07_adversarial_debate",
        provider=provider_name,
        question=question,
        params={
            "n_agents": N_AGENTS,
            "debate_rounds": DEBATE_ROUNDS,
            "consensus_threshold": CONSENSUS_THRESHOLD,
            "max_steps": MAX_STEPS,
        },
        agents=artifacts,
        aggregation=aggregate,
        debate=result,
        final_probability=blended,
        notes="Bull/bear debate on the pinned contested question.",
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
    llm_calls = pinned_run.call_log()
    run = pinned_run
    trace_path = TRACES_DIR / PINNED_TRACE
    # 显示文字：从 `{trace_path.name}` 回放了 `{len(run.llm_calls)}` 次模型调用（`{run.total_tokens():,}` 个词元）
    print(
        f"Replayed {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) from {trace_path.name}"
    )

# %% [markdown]
# <a id="replaying-the-debate-calls"></a>
#
# ## 回放辩论调用
#
# 这里是辩论的原始审计视图：逐条显示正反方收到的提示，包括每轮反馈给它的对方上次论点，以及辩手返回的未经截断的 JSON。上方的辩论实录与轨迹图均由这些原始回复生成。

# %%
debate_calls = [c for c in llm_calls if c.label == "debate"]
print(replay_llm_calls(debate_calls, content_chars=700))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先把辩论当作诊断，再考虑是否将其用于聚合。**差距是否缩小提供了平均值不能给出的信息。若双方因补充了对方未权衡的证据而靠近，分歧可归因于信息不足；若双方读着相同材料仍坚持不同结论，分歧就仍存在。只有前一种情形能为更新提供理由。
# 2. **中点不动也值得报告。**将不变的中点混回聚合值，会生成一个看似更新的数字，却没有新的辩论判断。与其如此，不如把原聚合值和仍然存在的差距并列报告。
# 3. **对抗角色是提示所分配的。**两名辩手是同一个模型，根据同样的证据分别为相反立场辩护。差距收窄说明两个提示的输出趋同，不能等同于两位独立分析师互相说服。这种方法是低成本压力检验，不能充当独立的第二意见。
# 4. **按差距终止。**一旦双方落入共识阈值内，继续争论的空间已经很小，额外轮次却仍要付费。
# 5. **在小组原本有分歧时，辩论才可能值得付出成本。**若大家本就一致，运行辩论只会花费词元重新确认这种一致。
#
# **当前实现的已知局限。**一次采集、一个问题、三轮辩论，不能证明下次还会出现同样的差距轨迹。正反方阅读智能体摘要，无法直接核查底层证据，因此也不能独立核验对方所提的主张。混合权重是声明的约定，未经拟合；这里也没有评分能证明混合预测优于被调整的原聚合值。
#
# **下一步**：[`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) 将研究、聚合、辩论与监督者阶段连接为一套可运行的流程。
#
# **书中位置**：第 24.7 节结合桥水（Bridgewater）的 AIA 系统和预测市场设计讨论辩论模式。
