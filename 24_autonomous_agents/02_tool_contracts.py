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
# <a id="tool-contracts-and-provenance"></a>
#
# # 工具契约与证据溯源
#
# **Docker 镜像**：`ml4t`
#
# 智能体表现的上限取决于其工具返回的内容。本章构建的预测系统只有一种工具：搜索。因此，搜索契约决定了哪些证据能到达模型、这些证据在预测当日是否真的可读，以及最终理由中的某项主张能否追溯到文档。本笔记本编写这份契约，并实现施加在它之上的控制措施。
#
# **学习目标**
#
# - 通过协议定义搜索工具，使替换服务提供方时无须修改智能体。
# - 按截止日期过滤结果，使针对已结算问题评分的智能体无法通过搜索直接读到答案，并单独处理缺少日期、过滤器无法判定的结果。
# - 限定智能体可以查阅的发布者，并在执行日志中记录来源策略排除了多少证据。
# - 用同一个工具定义生成 Anthropic 和 OpenAI 两种模式格式。
# - 阅读执行日志，区分一次运行实际发出了哪些调用，以及模型自己声称在做什么。
#
# **书中位置**：第 24 章第 24.4 节（工具集成：契约、控制与上下文工程）。
#
# **预备知识**：[`01_react_reasoning`](01_react_reasoning.ipynb)（语言模型提供方与 ReAct 模式）。

# %%
# 中文说明
# 工具契约与证据溯源：搜索协议、审计轨迹与域名策略。
"""Tool Contracts and Provenance - search protocol, audit trails, and domain policy."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
from datetime import date
from urllib.parse import urlparse

import polars as pl
from agent_fixtures import get_demo_question
from agent_schemas import SearchResult
from agent_tools import (
    DEFAULT_ALLOWED_DOMAINS,
    SEARCH_TOOL,
    ToolExecutor,
    create_search_client,
    format_search_results,
)

# %% tags=["parameters"]
SEARCH_PROVIDER = "mock"  # 明确标注为合成的契约测试样例，在线检索使用“tavily”
MAX_RESULTS = 5

# %% [markdown]
# <a id="the-searchclient-protocol"></a>
#
# ## SearchClient 协议
#
# 本章所建智能体只有一个工具，即网络搜索。无论 Tavily、会给出确定性结果的模拟工具，还是未来接入的后端，都通过同一个方法签名提供服务：
#
# ```python
# class SearchClient(Protocol):
#     def search(
#         self, query: str, max_results: int = 5, cutoff_date: date | None = None
#     ) -> list[SearchResult]: ...
# ```
#
# 签名中的两项设计比抽象形式本身更重要。其一，返回带类型的 `SearchResult` 对象，避免下游依赖某一厂商原始 JSON 的字段名。其二，将 `cutoff_date` 直接纳入契约，而非事后拼接，于是按历史时点过滤就成为工具本身的职责，调用方无须各自实现。

# %% [markdown]
# <a id="what-a-result-carries"></a>
#
# ### 每条搜索结果携带什么？
#
# `SearchResult` 既记录证据说了什么，也记录证据来自哪里。**来源信息**就是可追溯的来历记录：URL 标明发布者，使一项主张能够追溯到原网页；`published` 记录发布日期，是下文过滤的依据。`score` 是服务商自己的相关性评分，用于排序，不能证明结果属实。

# %%
example = SearchResult(
    title="Fed officials signal patience on rate cuts",
    url="https://federalreserve.gov/press-releases",
    snippet="Multiple FOMC members indicate no urgency to cut rates.",
    published="2025-03-05",
    score=0.96,
)
print(f"Title:     {example.title}")
print(f"URL:       {example.url}")
print(f"Published: {example.published}")
# 显示文字：相关性评分：`{example.score}`
print(f"Score:     {example.score}")

# %% [markdown]
# <a id="running-a-search"></a>
#
# ## 执行搜索
#
# 结果来源由 `SEARCH_PROVIDER` 明确指定，程序不会自行猜测。保留默认的 `mock` 时，会构建 `MockSearchClient`；它的结果来自 `agent_tools.py` 中的固定字典，所以本笔记本在每台机器上都能免费产生相同输出。若指定真实提供方（本章使用 `tavily`），程序就需要对应的密钥。缺少密钥时明确报错，避免静默退回测试样例、让读者把合成数据误当成实际检索结果。
#
# 演示问题询问 NVIDIA 的 2025 财年第四季度盈利是否超过预期。公司在 2025-02-26 发布业绩时给出了答案。题目的**截止日期**为 2025-02-20，搜索工具会剔除当日及之后发布的所有内容，因此智能体只能看到该日以前已有的证据。

# %%
search = create_search_client(SEARCH_PROVIDER)
# 显示文字：模式：合成契约测试样例
# 显示文字：模式：在线检索
print("Mode: SYNTHETIC contract fixture" if SEARCH_PROVIDER == "mock" else "Mode: LIVE retrieval")
print(f"Provider: {type(search).__name__}\n")

question = get_demo_question()
cutoff = date.fromisoformat(question.cutoff_date)
print(f"Question: {question.question}")
print(f"Cutoff:   {cutoff}\n")

results = search.search(
    "NVIDIA Q4 earnings expectations", max_results=MAX_RESULTS, cutoff_date=cutoff
)
# 显示文字：结果数：`{len(results)}`
print(f"Results: {len(results)}")
for r in results:
    print(f"  [{r.published or '?'}] {r.title}")
    if r.snippet:
        print(f"    {r.snippet[:100]}")

# %% [markdown]
# <a id="point-in-time-filtering"></a>
#
# ## 按历史时点过滤
#
# 上面的问题已经有了最终结果，预测智能体只有在这类问题上才能接受评分。但这类问题也特别容易意外答对：如果今天在公开网络搜索“NVIDIA 的 2025 财年第四季度盈利是否超预期”，第一条结果可能就给出答案。这种评估衡量的是搜索索引中是否收录了结果，而不是预测能力。
#
# `cutoff_date` 提供保护。客户端剔除发布日期在截止当日及以后的一切结果，只把日期严格早于截止日的材料交给智能体。该问题自身的 `cutoff_date` 为 2025-02-20，而 NVIDIA 在 2025-02-26 公布业绩，因此智能体依据最晚 2025-02-19 发布的内容工作，约一周后答案才出现。
#
# 过滤器只保留能解析出发布日期且早于截止日的条目，缺少日期的结果会被剔除。它无法证明某个网页在其自报日期上到底写了什么，也不能抹掉模型在预训练中已经获得的知识。截止日可以约束检索使用当时可得的资料，却不足以证明预测完全基于当时可得的信息。

# %%
# 不设置截止日期进行搜索，返回全部结果
all_results = search.search("NVIDIA Q4 earnings", max_results=MAX_RESULTS)
# 显示文字：未设截止日期：`{len(all_results)}` 条结果
print(f"Without cutoff: {len(all_results)} results")
for r in all_results:
    print(f"  [{r.published or '?'}] {r.title}")

print()

# 设置截止日期进行搜索，排除未来发布的结果
filtered_results = search.search("NVIDIA Q4 earnings", max_results=MAX_RESULTS, cutoff_date=cutoff)
# 显示文字：设定截止日期（`{cutoff}`）：`{len(filtered_results)}` 条结果
print(f"With cutoff ({cutoff}): {len(filtered_results)} results")
for r in filtered_results:
    print(f"  [{r.published or '?'}] {r.title}")

# %% [markdown]
# <a id="formatting-results-for-the-agent"></a>
#
# ## 将结果整理成智能体可用的格式
#
# 结果以工具消息中的文本形式传给模型，因此格式也是契约的一部分。`format_search_results` 给结果逐项编号，并将标题、URL、摘要片段与发布日期分行列出。有了 URL 和日期，模型可以权衡第一手来源与博客、近期报道与过时报道的差异，最终理由中的引文也能追溯到原始文档。

# %% [markdown]
# **观察结果**：合成样例的过滤器确实排除了不符合日期边界的记录。历史模拟还需要证明证据在预测截止时已经可得，并评估模型原有的知识。这些测试结果检验的是过滤器，不能衡量历史预测能力。

# %%
formatted = format_search_results(filtered_results)
print(formatted[:500])

# %% [markdown]
# <a id="execution-audit-trail"></a>
#
# ## 执行审计轨迹
#
# `ToolExecutor` 包装搜索客户端，记录每次调用的查询内容、是否成功、耗时和实际响应请求的客户端。这份记录刻意与智能体的推理轨迹分开：推理轨迹是模型对自己所做事情的描述，执行日志记录的是实际发生的事。排查糟糕的预测时，通常从两者的差异入手。

# %%
executor = ToolExecutor(search=search)

# 执行数次搜索
r1 = executor.execute_search("NVIDIA earnings Q4 2025", max_results=3, cutoff_date=cutoff)
r2 = executor.execute_search("semiconductor demand AI servers", max_results=3, cutoff_date=cutoff)
r3 = executor.execute_search("NVIDIA valuation risk", max_results=3, cutoff_date=cutoff)

# 显示文字：已执行的搜索次数：`{len(executor.execution_log)}`
print(f"Searches executed: {len(executor.execution_log)}\n")

pl.DataFrame(
    {
        "query": [entry.args.get("query", "?")[:38] for entry in executor.execution_log],
        "status": [entry.status for entry in executor.execution_log],
        "duration_ms": [round(entry.duration_ms, 1) for entry in executor.execution_log],
        "result_preview": [entry.result_preview for entry in executor.execution_log],
    }
)

# %% [markdown]
# 耗时四舍五入后为零，是因为模拟客户端直接从内存中的字典取值。换成在线提供方，同一列就包含网络往返时间，这是智能体实际耗时的主要来源，也正是需要为每次调用设置超时的环节。

# %% [markdown]
# <a id="source-policy"></a>
#
# ## 来源策略
#
# 允许智能体阅读哪些发布者，是研究设计上的决定。允许名单列出哪些域名的报道可作证据，阻止名单则列出哪些不能。`agent_tools.py` 中的 `apply_domain_policy` 同时实现两者：去掉域名前缀 `www.` 后，按注册域名及其子域名匹配，因此 `reuters.com` 也涵盖 `uk.reuters.com`。先应用阻止名单，再应用允许名单。
#
# `DEFAULT_ALLOWED_DOMAINS` 是本章采用的初始允许集合，包括通讯社、金融报刊，以及发布这些媒体所引用数据的第一手来源。

# %% [markdown]
# **观察结果**：这些合成调用展示了审计记录的内容，不能反映服务商延迟。若要找出慢查询，应查阅真实在线采集记录中的实测耗时，测试样例的计时无法预测在线服务的速度。

# %% [markdown]
# <a id="domain-policy"></a>
#
# ## 域名策略
#
# 工具执行器会先按主机名过滤返回的 URL，再将其交给智能体。这是一项访问约束，来源被保留不意味着其内容真实。下面的本地示例是明确标记的合成域名过滤测试样例。

# %%
assert len(DEFAULT_ALLOWED_DOMAINS) == 11, "DEFAULT_ALLOWED_DOMAINS count drifted"
pl.DataFrame({"allowed_domain": sorted(DEFAULT_ALLOWED_DOMAINS)})

# %% [markdown]
# <a id="custom-domain-policy---observable-enforcement"></a>
#
# ### 自定义域名策略：观察规则如何落实
#
# 此处的策略在**检索之后**执行：搜索服务返回所有匹配结果，工具层在交给智能体之前，过滤注册域名不在允许名单中或位于阻止名单上的结果。本例给模拟搜索预置了同时包含 `reddit.com` 和 `wsj.com` URL 的结果。分别建立两种策略，就可以看到被禁止的那个来源消失。

# %%
mixed_results = [
    SearchResult(
        title="Synthetic Fed reaction on rates",
        url="https://www.reuters.com/markets/fed-reaction",
        snippet="...",
        published="2025-03-04",
        score=0.91,
    ),
    SearchResult(
        title="Synthetic WSJ analysis: NVIDIA earnings setup",
        url="https://www.wsj.com/articles/nvidia",
        snippet="...",
        published="2025-03-05",
        score=0.88,
    ),
    SearchResult(
        title="Synthetic r/wallstreetbets: NVDA hot take",
        url="https://www.reddit.com/r/wallstreetbets/x",
        snippet="...",
        published="2025-03-05",
        score=0.40,
    ),
]


def apply_domain_policy(
    items: list[SearchResult],
    *,
    allowed: set[str] | None = None,
    blocked: set[str] | None = None,
) -> list[SearchResult]:
    # 中文说明
    # 剔除主机不在 `allowed` 中或位于 `blocked` 中的结果。
    """Drop results whose host is not on `allowed`, or is on `blocked`."""
    keep: list[SearchResult] = []
    for r in items:
        host = urlparse(r.url).netloc.removeprefix("www.")
        if blocked and host in blocked:
            continue
        if allowed and host not in allowed:
            continue
        keep.append(r)
    return keep


financial_only = apply_domain_policy(
    mixed_results, allowed={"reuters.com", "wsj.com", "ft.com", "bloomberg.com"}
)
no_social = apply_domain_policy(mixed_results, blocked={"reddit.com", "twitter.com"})

pl.DataFrame(
    {
        "policy": ["raw retrieval", "allowlist (financial)", "blocklist (social)"],
        "n_results": [len(mixed_results), len(financial_only), len(no_social)],
        "hosts_kept": [
            ", ".join(urlparse(r.url).netloc for r in mixed_results),
            ", ".join(urlparse(r.url).netloc for r in financial_only),
            ", ".join(urlparse(r.url).netloc for r in no_social),
        ],
    }
)

# %% [markdown]
# <a id="tool-schema-translation"></a>
#
# ## 转换工具模式
#
# `ToolDefinition` 类可将搜索工具的模式生成为 Anthropic 和 OpenAI 两种格式。语言模型由此知道有哪些工具可用，以及怎样调用它们。同一份定义，按提供方转换表示形式。

# %%
print(f"Tool: {SEARCH_TOOL.name}")
print(f"Description: {SEARCH_TOOL.description}")
print(f"Parameters: {json.dumps(SEARCH_TOOL.parameters, indent=2)}")
print(f"Required: {SEARCH_TOOL.required}")

# %% [markdown]
# <a id="anthropic-format"></a>
#
# ### Anthropic 格式
#
# Anthropic 在顶层使用 `input_schema`。

# %%
print(json.dumps(SEARCH_TOOL.to_anthropic_schema(), indent=2))

# %% [markdown]
# <a id="openai-format"></a>
#
# ### OpenAI 格式
#
# OpenAI 将模式放入 `function` 对象，再用 `type: "function"` 外层结构封装。

# %%
print(json.dumps(SEARCH_TOOL.to_openai_schema(), indent=2))

# %% [markdown]
# **观察结果**：两种结构只有细微区别，Anthropic 使用 `input_schema`，OpenAI 封装在 `function` 对象中。使用与提供方无关的工具定义，可以避免专属格式不匹配。

# %% [markdown]
# <a id="when-the-tool-is-unavailable"></a>
#
# ## 工具不可用时怎么办？
#
# 智能体可能部署在禁止外连的网络中，也可能在服务商宕机期间运行，这时仍需要给出可处理的结果。`ToolExecutor` 将缺少客户端视为应当记录的状态：在日志中记为 `disabled`，并返回空结果。这样智能体循环可以继续，记录也能说明证据为何缺失。若在此抛出异常，运行会中止，无法留下完整审计轨迹。

# %%
disabled_executor = ToolExecutor(search=None)
empty = disabled_executor.execute_search("test query")
# 显示文字：禁用时的结果数：`{len(empty)}`
print(f"Results when disabled: {len(empty)}")
# 显示文字：日志条目：`{disabled_executor.execution_log[0].status}`
print(f"Log entry: {disabled_executor.execution_log[0].status}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **工具契约决定智能体可以知道什么。**包括预测在内的一切下游结果都取决于搜索返回什么，因此工具契约值得与提示词同等认真地设计。
# 2. **发布日期过滤关系到能否进行历史回测。**没有它，在已经结算的问题上接受评估的智能体可能直接读到答案，使案例只剩演示意义。
# 3. **缺少日期不代表早于截止日。**在记录中应区分两种情况，并明确规定处理方式。静默将无日期的证据计入历史时点可得材料，会使“没有使用事后信息”的结论失效。
# 4. **在工具层落实来源策略。**即使提示要求不要阅读社交媒体，模型仍可能接触这类内容；如果相应来源根本不会抵达模型，就不会发生这种情况。
# 5. **执行日志记录实际运行了什么。**它独立于模型对自己正在做什么的叙述。两者矛盾时，应以执行日志为准。
# 6. **只维护一份工具定义，再按服务商生成格式。**Anthropic 与 OpenAI 的模式差异属于机械转换，同一个 `ToolDefinition` 可以避免两套定义分别演变而产生偏差。
#
# **当前实现的已知局限。**来源策略在检索之后才生效，因此被阻止的文档实际上仍已获取并产生费用。如果服务商 API 支持域名过滤，在提供方一侧执行会更省钱。允许名单只是发布者列表，用它代表证据质量相当粗略：同一篇通讯社报道分别转载于允许与禁止的域名，仍然是同一条证据。这里不会去重那些重复转述同一来源的结果，所以智能体可能误把同一报道的五份副本当成五次独立验证。
#
# **下一步**：[`03_state_and_memory`](03_state_and_memory.ipynb) 显式表示智能体状态，便于保存检查点、回放运行，并根据证据质量控制是否继续。
#
# **书中位置**：第 24.4 节涵盖工具契约设计、模型上下文协议和沙箱模式。
