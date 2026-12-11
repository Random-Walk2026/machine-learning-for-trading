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
# <a id="agent-state-memory-and-quality-gates"></a>
#
# # 智能体状态、记忆与质量检查
#
# **Docker 镜像**：`ml4t`
#
# [`01_react_reasoning`](01_react_reasoning.ipynb) 中的智能体将自己所知的一切都保存在消息历史里。这足以生成答案，却不足以为答案提供可核查的依据：对话结束后，没有结构化记录表明它考虑过哪些证据，不能从分析出错的地方重新运行，比较两次运行也只能通读两份对话。本笔记本让智能体把状态写入有类型的记录，增加检查规则，使证据薄弱的运行无法给出自信的答案，并展示拥有这份记录后还能够做什么。
#
# **学习目标**
#
# - 将一次研究运行依赖的状态写入有类型的记录，并与模型当前能看到的内容分开。
# - 当证据不足、过旧或发布日期晚于问题截止时间时拒绝回答，并记录哪项检查拒绝了运行。
# - 在运行中途将状态保存为 JSON 再恢复，使运行可以接续，而无须从头开始。
# - 恢复已保存的状态，去掉一类证据后重新运行，检查这类证据原本是否发挥作用。
#
# **书中位置**：第 24 章第 24.3 节（智能体记忆：状态、持久化与回放）。
#
# **预备知识**：[`01_react_reasoning`](01_react_reasoning.ipynb)（模型提供方）、[`02_tool_contracts`](02_tool_contracts.ipynb)（工具）。

# %%
# 中文说明
# 智能体状态、记忆与质量检查：显式记录可检查的运行状态。
"""Agent State, Memory, and Quality Gates: explicit, inspectable run state."""

import json
from datetime import date, datetime, timedelta

from agent_fixtures import get_demo_question
from agent_schemas import (
    AgentState,
    check_consistency_gate,
    check_coverage_gate,
    check_freshness_gate,
    run_quality_gates,
)

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `AS_OF_ISO` 是本次运行假定自己所处的时间。所有时间相关指标都以它而非系统时钟为准，因此今天与明年运行本笔记本都能得到同一输出。该值设在演示问题截止日 2025-02-20 的前一天，使运行处于预测者当时回答问题的时间位置。
#
# `RUN_ID` 用来标识运行。只有可以区分不同运行的检查点才有用。本例将其固定以稳定打印输出；实际部署则每次生成一个，当未显式给出时，`AgentState` 正是这样做的。

# %% tags=["parameters"]
AS_OF_ISO = "2025-02-19T12:00:00"
RUN_ID = "ch24-state-demo"

# %%
as_of = datetime.fromisoformat(AS_OF_ISO)

# %% [markdown]
# <a id="why-a-trace-is-not-state"></a>
#
# ## 为什么轨迹不能代替状态
#
# [`01_react_reasoning`](01_react_reasoning.ipynb) 已经会写入持久记录：`RunTrace` 将问题、每条提示与回复以及每个搜索结果保存到 JSON 文件中，回放路径再读取它。因此运行可以复现，读者可以清楚地看到发生过什么。
#
# 但这份记录本身无法参与运行。它由外部在运行结束时写入，保存的是模型的对话，而不是智能体自己整理出的结论。研究流程还缺四样东西：
#
# - **容纳推导所得知识的位置。**哪些证据被判为相关、哪些问题仍未解决、迄今已作何决定，这些都不等于某条提示或回复。
# - **回答之前可以检查的东西。**质量检查需要读取结构化的证据说明，并且要在智能体仍有机会据此行动时执行。
# - **可恢复的中间点。**对话日志能回放运行，却无法让你从中途改变设置后接着执行。
# - **可以比较的对象。**两次运行产生两段对话，简单比较文字差异不等于测量。两个 `AgentState` 记录则可以逐字段比较。
#
# 因此本章同时保留轨迹与状态，它们有不同用途。`RunTrace` 记录从外部观察运行是什么样子，`AgentState` 则记录智能体内部当时知道什么。

# %% [markdown]
# <a id="the-agentstate-schema"></a>
#
# ## AgentState 的结构
#
# `agent_schemas.py` 中的 `AgentState` 包含八个字段，分为四组：
#
# - **身份**：`run_id`、`question`、`cutoff_date` 分别标明是哪次运行、它在回答什么问题，以及证据的发布日期不得晚于哪一天。
# - **证据**：`evidence` 保存收集到的文档，`open_questions` 记录智能体尚未解决的问题。
# - **溯源**：`tool_trace` 记录这次运行发起的每一次工具调用，包括未返回任何结果的调用。
# - **检查**：`quality_gates` 保存下文定义的检查及其结果。`synthesis_status` 从 `pending` 经 `in_progress` 变为 `complete`，若检查未通过，则变为 `abstained`。
#
# 这是一个普通的数据类，提供 `to_json` 和 `from_json` 方法，已经满足检查点的需要。

# %%
question = get_demo_question()
state = AgentState(
    question=question.question,
    cutoff_date=question.cutoff_date,
    run_id=RUN_ID,
)
# 显示文字：运行 ID：`{state.run_id}`
print(f"Run ID:         {state.run_id}")
print(f"Question:       {state.question}")
print(f"Cutoff:         {state.cutoff_date}")
print(f"Status:         {state.synthesis_status}")
# 显示文字：证据条目数：`{len(state.evidence)}`
print(f"Evidence items: {len(state.evidence)}")
# 显示文字：质量检查数：`{len(state.quality_gates)}`
print(f"Quality gates:  {len(state.quality_gates)}")
# %% [markdown]
# <a id="collecting-evidence"></a>
#
# ## 收集证据
#
# 智能体每次搜索都会追加两类记录：证据条目保存返回内容，工具轨迹条目保存这次调用确实发生过。两者都要保留。搜索若没有结果，证据列表不会改变，轨迹却会多一条记录。只有轨迹能够区分“没查过”和“查过但什么也没找到”。
#
# 证据条目包含 `type`、产生该证据的 `source`、检索时间 `timestamp`、引出该结果的 `query` 以及 `content` 本身。下面三个条目代表示范中的一次简短研究，逐条写出，以便观察各自的结构。真实运行时，它们来自 [`02_tool_contracts`](02_tool_contracts.ipynb) 的搜索客户端。

# %% [markdown]
# 第一项直接搜索问题本身，查找目前关于待预测事件有哪些说法。

# %%
search_evidence: list[dict] = []

search_evidence.append(
    {
        "type": "search_results",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA Q4 FY2025 earnings expectations",
        "content": {
            "results": [
                {
                    "title": "NVIDIA suppliers signal continued AI server demand",
                    "url": "https://wsj.com/nvidia-supply-chain",
                    "snippet": "Supply-chain checks point to resilient GPU demand ahead of earnings report.",
                    "published": "2025-02-17",
                },
                {
                    "title": "Analysts raise NVIDIA targets ahead of earnings",
                    "url": "https://nasdaq.com/nvidia-targets",
                    "snippet": "Street revisions remain constructive ahead of the Feb 26 report.",
                    "published": "2025-02-18",
                },
            ]
        },
    }
)

# %% [markdown]
# 第二项缩小查询范围，聚焦于将决定结果的业务线。它与第一项具有同样的 `search_results` 类型。类型说明这是哪类证据，不用来标识是哪条查询产生的。

# %%
search_evidence.append(
    {
        "type": "search_results",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA data center revenue growth",
        "content": {
            "results": [
                {
                    "title": "Data center revenue expected to exceed $30B",
                    "url": "https://reuters.com/nvidia-data-center",
                    "snippet": "Consensus estimates point to another record quarter for data center.",
                    "published": "2025-02-15",
                },
            ]
        },
    }
)

# %% [markdown]
# 第三项是**基础发生率**：不考虑本季度的具体情况，该事件过去发生的频率。它被单独标记为一种类型，因为下方的覆盖性检查要求必须有它，理由值得说清：如果只根据当前报道作预测，模型容易沿着眼前的叙事推理而忽视发生频率。历史基准为概率估计提供了起点，新信息应当在这个起点上进行调整。

# %%
search_evidence.append(
    {
        "type": "base_rate",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA historical earnings beat rate",
        "content": {
            "results": [
                {
                    "title": "NVIDIA has beaten earnings estimates 8 of last 8 quarters",
                    "url": "https://nasdaq.com/nvidia-earnings-history",
                    "snippet": "Strong track record of exceeding consensus, with average surprise of 12%.",
                    "published": "2025-02-10",
                },
            ]
        },
    }
)

# %% [markdown]
# 追加到状态时，将每项证据与其对应的工具轨迹条目配对。

# %%
for item in search_evidence:
    state.evidence.append(item)
    state.tool_trace.append({"tool": "search", "query": item["query"], "status": "success"})

# 显示文字：已收集证据：`{len(state.evidence)}` 项
print(f"Evidence collected: {len(state.evidence)} items")
# 显示文字：已执行搜索：`{len(state.tool_trace)}` 次
print(f"Search calls made: {len(state.tool_trace)}")
for item in state.evidence:
    n_results = len(item["content"].get("results", []))
    # 显示文字：[`{item['type']}`] “`{item['query'][:45]}`” → `{n_results}` 条结果
    print(f'  [{item["type"]}] "{item["query"][:45]}" -> {n_results} results')
# %% [markdown]
# <a id="quality-gates"></a>
#
# ## 质量检查
#
# **质量检查**是在允许智能体生成答案之前对运行状态执行的检查。它用代码订立证据契约，说明一次运行必须收集到哪些材料，其输出才值得阅读。某项检查失败时，智能体会继续收集证据或弃权，失败也会记入记录。这样，读者就能看出哪些运行证据薄弱，不会被貌似自信的答案误导。
#
# 三项检查分别针对证据可能存在的三种问题：
#
# 1. **覆盖性**检查所需类型的证据是否齐备、数量是否充足。
# 2. **新鲜度**检查智能体是在多久以前检索到各项证据的。
# 3. **一致性**检查智能体读到的材料中是否有内容发布于截止时间之后。

# %% [markdown]
# <a id="coverage-gate"></a>
#
# ### 覆盖性检查
#
# 需要同时满足两项条件。规定必需的类型，是在说明预测需要*什么种类*的证据：`search_results` 表示当前发生的事情，`base_rate` 表示过去发生的频率。只提供当下报道，模型容易追随叙事、忽略频率，这是典型的忽视基础发生率；要求两者兼有，是成本很低的结构性防护。`min_items` 则单独规定数量：本章以三条为工作下限，正常运行不难达到，而一次搜索不能独自过关。


# %% [markdown]
# <a id="freshness-gate"></a>
#
# ### 新鲜度检查
#
# 该检查读取每项证据的 `timestamp`，即智能体何时取回文档，区别于文档发布日期。两种时间在两个方向上都可能不同：一小时前刚查阅一篇 2019 年的论文，从检索行为看是新鲜的；即使材料被描述为今天早上的新闻，但运行记录的是三天前检索，也不能算新鲜。本章问题往往在新闻周期内揭晓，因此默认窗口为二十四小时；若问题围绕季度申报文件，则适合用更宽的窗口。
#
# 未来的时间戳会被判为失败，不能因为离现在“更近”就算最新。未来时间意味着时钟、样例或检查点有误；若视其为新鲜，恰恰会在记录不可信时让运行通过。


# %% [markdown]
# <a id="consistency-gate"></a>
#
# ### 一致性检查
#
# 新鲜度针对运行行为，一致性针对文档。每条搜索结果都必须附带可解析的发布日期，且早于问题截止日。三种失败分别报告，因为意义不同：没有日期表示工具无法为证据定年，日期无法解析意味着服务商数据有误，而晚于截止日的日期则表明事后信息已经进入运行。
#
# [`02_tool_contracts`](02_tool_contracts.ipynb) 在检索时已做过滤，正常情况下不应有会在此处失败的结果。这里在流程另一端再次检查同一性质，因为第一道检查可能被绕过：证据也可能来自测试样例、检查点，或在过滤器之后才编写的新工具。

# %% [markdown]
# 三个函数在 `agent_schemas.py` 中与 `AgentState` 一起定义，使 [`04_research_agent`](04_research_agent.ipynb) 中的智能体能严格按本例演示的定义核对证据。截止日和所有结果日期共用一个解析器，避免同一日期在截止日比较中被接受，在结果比较中却遭拒。每项检查都会收集全部失败，而不会遇到第一处就停止，因此一次运行便能报告问题的完整范围。

# %% [markdown]
# <a id="running-the-gates"></a>
#
# ### 执行检查
#
# `run_quality_gates` 执行三项检查，将结果存入状态并返回。因此检查点既包含证据，也保留当时对证据所作的判断。检查失败后怎么办由调用方决定。[`04_research_agent`](04_research_agent.ipynb) 对一次已结束的智能体运行执行同样的三项检查，再报告它们如何评价该运行。

# %%
gates = run_quality_gates(state, as_of=as_of)

# 显示文字：质量检查结果：
print("Quality gate results:")
for g in gates:
    status = "PASS" if g.passed else "FAIL"
    print(f"  [{status}] {g.gate_name}: {g.reason}")

all_passed = all(g.passed for g in gates)
# 显示文字：是否全部通过：`{all_passed}`
print(f"\nAll gates passed: {all_passed}")

# %% [markdown]
# 三项都通过。该运行的三条记录包含了两类必需证据，检索发生在声明的参照时刻，所读文档也都在截止日之前发布。通过只意味着证据满足准入条件：这些检查并未阅读文档中任何具体论断。

# %% [markdown]
# <a id="what-each-gate-catches"></a>
#
# ## 每项检查能发现什么？
#
# 一项从未被观察到会失败的检查不值得轻信。下方每个状态都刻意只违反一项契约，因此可将失败明确归因于对应规则，而无须猜测。

# %% [markdown]
# <a id="too-few-evidence-types"></a>
#
# ### 证据类型不足
#
# 一次搜索、一个结果，没有历史基准。覆盖性检查先看所需类型，再查数量，因此这里报告缺少类型。

# %%
sparse_state = AgentState(question="one search only", cutoff_date="2025-02-20")
sparse_state.evidence.append(
    {
        "type": "search_results",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA Q4 FY2025 earnings expectations",
        "content": {"results": [{"title": "Single result", "published": "2025-02-15"}]},
    }
)

sparse_gates = run_quality_gates(sparse_state, as_of=as_of)
# 显示文字：只有一次搜索的状态，检查结果如下：
print("Gates on the one-search state:")
for g in sparse_gates:
    print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.reason}")

# %% [markdown]
# <a id="both-types-too-little-of-either"></a>
#
# ### 类型齐全，数量仍不足
#
# 覆盖性包含两个条件。这个状态满足类型要求却仍失败，因为两条记录少于规则设定的最低数量。

# %%
thin_state = AgentState(question="both types, two records", cutoff_date="2025-02-20")
thin_state.evidence.extend(
    [
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA Q4 FY2025 earnings expectations",
            "content": {"results": [{"title": "Supply chain check", "published": "2025-02-17"}]},
        },
        {
            "type": "base_rate",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA historical earnings beat rate",
            "content": {"results": [{"title": "Beat history", "published": "2025-02-10"}]},
        },
    ]
)

thin_gates = run_quality_gates(thin_state, as_of=as_of)
# 显示文字：只有两条记录的状态，检查结果如下：
print("Gates on the two-record state:")
for g in thin_gates:
    print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.reason}")

# %% [markdown]
# <a id="a-document-published-after-the-cutoff"></a>
#
# ### 有文档发布于截止日之后
#
# 这是最重要、也最不容易显露的失败。状态中有足够数量的两类证据，取回时间合规，却有一条搜索结果发布于 2025-02-27，即 NVIDIA 公布业绩的次日。智能体若读取它，便已无需预测，而表现反倒会看起来非常出色。

# %%
bad_state = AgentState(question="reads past the cutoff", cutoff_date="2025-02-20")
bad_state.evidence.extend(
    [
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA Q4 FY2025 earnings expectations",
            "content": {
                "results": [
                    {"title": "Pre-cutoff article", "published": "2025-02-18"},
                    {"title": "Earnings beat confirmed", "published": "2025-02-27"},
                ]
            },
        },
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA data center revenue growth",
            "content": {"results": [{"title": "Data center outlook", "published": "2025-02-15"}]},
        },
        {
            "type": "base_rate",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA historical earnings beat rate",
            "content": {"results": [{"title": "Base rate data", "published": "2025-02-10"}]},
        },
    ]
)

bad_gates = run_quality_gates(bad_state, as_of=as_of)
# 显示文字：读取了截止日后资料的状态，检查结果如下：
print("Gates on the state that read past its cutoff:")
for g in bad_gates:
    print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.reason}")
    for issue in g.details.get("issues", []) if not g.passed else []:
        print(f"    -> {issue}")

# %% [markdown]
# <a id="stale-evidence"></a>
#
# ### 证据过旧
#
# 新鲜度与一致性回答不同问题。一致性询问文档是否发布于截止日之前，新鲜度询问智能体上一次查询是多久以前。一个运行若两天前才是最后一次收集证据，却在现在发布预测，它使用的是已经陈旧的世界快照，不论文档上写着什么发布日期。
#
# 下方状态包含两类必需证据，而且所有文档日期均明显早于截止日，因此覆盖性与一致性检查通过。检索时间戳却比声明的参照时刻早 48 小时，超过新鲜度检查默认的 24 小时窗口。

# %%
stale_ts = (as_of - timedelta(hours=48)).isoformat()
stale_state = AgentState(question="gathered two days ago", cutoff_date="2025-02-20")
stale_state.evidence.extend(
    [
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": stale_ts,
            "query": "NVIDIA earnings (stale)",
            "content": {"results": [{"title": "Old article", "published": "2025-02-12"}]},
        },
        {
            "type": "base_rate",
            "source": "web_search",
            "timestamp": stale_ts,
            "query": "NVIDIA beat rate (stale)",
            "content": {"results": [{"title": "Historical beats", "published": "2025-02-10"}]},
        },
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": stale_ts,
            "query": "NVIDIA guidance (stale)",
            "content": {"results": [{"title": "Guidance recap", "published": "2025-02-11"}]},
        },
    ]
)
stale_gates = run_quality_gates(stale_state, as_of=as_of)
# 显示文字：证据过旧的状态，检查结果如下：
print("Stale state gates:")
for g in stale_gates:
    status = "PASS" if g.passed else "FAIL"
    print(f"  [{status}] {g.gate_name}: {g.reason}")

# %% [markdown]
# <a id="checkpointing"></a>
#
# ## 保存检查点
#
# `AgentState` 是由普通列表和字符串组成的数据类，因此序列化只需 `json.dumps(asdict(self))`，恢复时调用构造函数即可。这样简单正是设计目的：检查点格式一旦依赖自定义编码器，哪天有人新增字段，编码器就会悄无声息地漏掉它。
#
# 记录采用 JSON 而非 pickle，理由与将记录保存在上下文窗口之外相同。要读取这个 pickle，必须具备这套代码库的这一版本。JSON 检查点则可以用文本编辑器打开，可以与另一次运行的记录比较差异，也可以在不加载 Python 的情况下查询。即使到了五年后，一个从未听说过 `AgentState` 的程序仍能读取它。

# %%
checkpoint = state.to_json()
# 显示文字：检查点大小：`{len(checkpoint):,}` 字节
print(f"Checkpoint size: {len(checkpoint):,} bytes")

data = json.loads(checkpoint)
# 显示文字：顶层字段：`{list(data.keys())}`
print(f"Top-level fields: {list(data.keys())}")
# 显示文字：证据条目数：`{len(data['evidence'])}`
print(f"Evidence items:   {len(data['evidence'])}")
# 显示文字：质量检查数：`{len(data['quality_gates'])}`
print(f"Quality gates:    {len(data['quality_gates'])}")

# %% [markdown]
# 恢复后要拿回相同的记录，而不仅是大致相似的记录。比较两份序列化结果可一次核对所有字段，包括人工编写逐项对照时容易遗漏的字段。

# %%
restored = AgentState.from_json(checkpoint)
# 显示文字：恢复的运行 ID：`{restored.run_id}`
print(f"Restored run ID:   {restored.run_id}")
# 显示文字：恢复的证据：`{len(restored.evidence)}` 项
print(f"Restored evidence: {len(restored.evidence)} items")
# 显示文字：恢复的检查结果：`{len(restored.quality_gates)}` 项
print(f"Restored gates:    {len(restored.quality_gates)} results")

assert restored.to_json() == checkpoint, "checkpoint did not survive the round trip"
# 显示文字：往返序列化：逐字节一致
print("Round trip: byte-identical")

# %% [markdown]
# <a id="replay-what-happens-without-the-historical-anchor"></a>
#
# ## 回放：去掉历史基准会发生什么？
#
# 检查点不只用来恢复运行。保存的状态也可以作为实验输入：恢复它，只改一项，再执行检查，观察哪里变化。下面要检验基础发生率证据是真的影响结果，还是仅起装饰作用。

# %%
# 显示文字：=== 原始运行 ===
print("=== Original run ===")
for g in state.quality_gates:
    print(f"  [{('PASS' if g.passed else 'FAIL')}] {g.gate_name}")

ablation = AgentState.from_json(checkpoint)
ablation.evidence = [e for e in ablation.evidence if e["type"] != "base_rate"]
ablation_gates = run_quality_gates(ablation, as_of=as_of)

# 显示文字：=== 移除基础发生率证据 ===
print("\n=== Without base-rate evidence ===")
# 显示文字：证据条目：`{len(ablation.evidence)}` 项（原为 `{len(state.evidence)}` 项）
print(f"Evidence items: {len(ablation.evidence)} (was {len(state.evidence)})")
for g in ablation_gates:
    print(f"  [{('PASS' if g.passed else 'FAIL')}] {g.gate_name}")

# %%
if not all(g.passed for g in ablation_gates):
    ablation.synthesis_status = "abstained"
    # 显示文字：综合状态：`{ablation.synthesis_status}`
    print(f"Synthesis status: {ablation.synthesis_status}")
    # 显示文字：没有生成预测：证据覆盖要求未满足。
    print("No forecast is produced: the coverage contract is not satisfied.")
else:
    # 显示文字：所有检查仍然通过；覆盖性并未要求基础发生率。
    print("All gates still pass; the base rate was not required for coverage.")

# %% [markdown]
# 移除基础发生率后，覆盖性检查缺少必需的证据类型，运行选择弃权。真正值得讨论的是这一行为：找不到历史发生频率时是否应拒绝预测，属于研究决策。把它写成明确的规则，其他人就能指出并讨论这个决定，而不是让结果取决于智能体碰巧搜到了什么。

# %% [markdown]
# <a id="where-this-sits-in-the-memory-hierarchy"></a>
#
# ## 它位于记忆层次的哪一层？
#
# 通常区分三种记忆，但语言模型把它们都作为同一个提示中的文本呈现，很容易混淆。**工作记忆**是上下文窗口，即模型本轮能看到的内容，见 [`01_react_reasoning`](01_react_reasoning.ipynb)。**短期记忆**是运行自身的持久记录，即上文的 `AgentState`，对话结束后仍然存在，还能被模型以外的程序读取。**长期记忆**是跨运行保留的知识，按需检索，不会一直占据提示，这正是第 22 章通过检索增强生成构建的记忆。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **用于审计智能体的状态必须保存在上下文窗口之外。** 消息历史只是一份对话实录，无法像状态记录那样查询、比较差异或回放，对话结束时也就消失了。
# 2. **质量检查是在综合答案之前核验的证据契约。** 它用代码规定一次运行必须收集哪些证据才有资格给出答案，使智能体在证据不足时弃权，避免自信地猜测。
# 3. **分开记录证据的检索时间和发布时间。** 前者回答本次运行使用的证据是否陈旧，后者回答本次运行是否读到了未来信息。混淆二者会使一个问题掩盖另一个。
# 4. **弃权是一种结果，并非失败。** 缺乏证据支持的预测仍会被当作认真作出的判断来评分，因此其代价高于不给预测。
# 5. **有了检查点，一行代码就能完成消融实验。** 恢复状态，移除一类证据，重新执行检查，即可看到发生了什么变化。
#
# **当前实现的已知局限。** 这些检查只核验证据是否存在、检索时间是否足够近、发布时间是否早于截止日。它们不评估证据质量，不辨别五条结果究竟来自五个来源还是同一篇通讯社报道被转载了五次，也不检查来源之间是否相互矛盾。新鲜度以声明的参照时刻为准，而非以当前时刻为准，这使回放成为可能，也意味着如今已经过时的运行在回放时仍会被判为新鲜。此外，检查只在综合答案前执行一次，综合过程中到达的证据不会经过检查。
#
# **下一步**：[`04_research_agent`](04_research_agent.ipynb) 将模型提供方、搜索工具和本节的状态记录组合成一个智能体，由它收集证据、执行这些检查，然后给出预测或弃权。
#
# **书中位置**：第 24.3 节深入讨论记忆层次，包括向量存储以及由检索增强生成支持的长期记忆。
